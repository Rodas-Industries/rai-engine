//! Embeddings, reranking and decisions.

use super::RunCtx;
use super::prompt::{self, Prompt};
use super::spec::{Pooling, TaskSpec};
use crate::nn::{Logits, Transformer};
use crate::ops;
use crate::tensor::Mat;
use crate::{Error, Result};
use rayon::prelude::*;
use serde_json::{Value, json};

pub(crate) fn forward_hidden(lm: &Transformer, p: &Prompt) -> Result<Mat> {
    let mut cache = lm.new_cache(p.len())?;
    Ok(lm.forward(p.to_input(lm)?, &mut cache, Logits::None)?.hidden)
}

pub(crate) fn pool(h: &Mat, pooling: Pooling) -> Vec<f32> {
    match pooling {
        Pooling::Last => h.row(h.rows - 1).to_vec(),
        Pooling::Mean => {
            let mut v = vec![0f32; h.cols];
            for r in 0..h.rows {
                for (a, b) in v.iter_mut().zip(h.row(r)) {
                    *a += b;
                }
            }
            v.iter_mut().for_each(|x| *x /= h.rows as f32);
            v
        }
    }
}

pub(crate) fn inputs(req: &Value, key: &str, max: usize) -> Result<Vec<String>> {
    let v = req.get(key).ok_or_else(|| Error::request(format!("missing '{key}'")))?;
    let out: Vec<String> = match v {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a
            .iter()
            .map(|x| match x {
                Value::String(s) => Ok(s.clone()),
                Value::Object(o) => o
                    .get("text")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .ok_or_else(|| Error::request(format!("'{key}' objects need a 'text' field"))),
                _ => Err(Error::request(format!("'{key}' must contain strings"))),
            })
            .collect::<Result<_>>()?,
        _ => return Err(Error::request(format!("'{key}' must be a string or an array of strings"))),
    };
    if out.is_empty() || out.len() > max {
        return Err(Error::request(format!("'{key}' must have 1..={max} entries")));
    }
    Ok(out)
}

pub fn embed(ctx: &RunCtx, spec: &TaskSpec, req: &Value) -> Result<Value> {
    let lm = ctx.model.transformer(&spec.lm)?;
    let texts = inputs(req, "input", ctx.limits.max_inputs)?;
    let head = spec.head.as_ref().and_then(|h| ctx.model.heads.get(h));
    let normalize = ctx.param_bool("normalize").unwrap_or(true);
    let dims = ctx.param_usize("dimensions");
    let pooling = match ctx.param_str("pooling") {
        Some("last") => Pooling::Last,
        Some("mean") => Pooling::Mean,
        _ => spec.pooling,
    };
    let rows: Vec<Result<(Vec<f32>, usize)>> = texts
        .par_iter()
        .map(|t| {
            let mut p = Prompt::default();
            let sub = json!({ "input": t });
            prompt::render(ctx, spec, &spec.template, &sub, &mut p)?;
            let n = p.len();
            let mut v = pool(&forward_hidden(lm, &p)?, pooling);
            if let Some(h) = head {
                v = h.forward(&Mat::from_vec(1, v.len(), v)).data;
            }
            if let Some(d) = dims {
                v.truncate(d.max(1)); // Matryoshka-style truncation
            }
            if normalize {
                ops::l2_normalize(&mut v);
            }
            Ok((v, n))
        })
        .collect();
    let mut data = Vec::new();
    let mut total = 0;
    for (i, r) in rows.into_iter().enumerate() {
        let (v, n) = r?;
        total += n;
        data.push(json!({ "index": i, "embedding": v }));
    }
    Ok(json!({ "data": data, "dimensions": data.first().map(|d| d["embedding"].as_array().map_or(0, |a| a.len())),
        "usage": { "prompt_tokens": total, "total_tokens": total } }))
}

/// Σ log p(target | context) and token count.
pub fn continuation_logprob(lm: &Transformer, context: &Prompt, target: &[u32]) -> Result<(f32, usize)> {
    if target.is_empty() {
        return Ok((0.0, 0));
    }
    let mut full = Prompt::default();
    for piece in &context.pieces {
        match piece {
            prompt::Piece::Tokens(t) => full.push_ids(t),
            prompt::Piece::Embeds(m) => full.push_embeds(m.clone()),
        }
    }
    full.push_ids(target);
    let n_ctx = context.len();
    if full.len() > lm.cfg.max_seq_len {
        return Err(Error::request("context + option exceed the context window"));
    }
    let mut cache = lm.new_cache(full.len())?;
    let out = lm.forward(full.to_input(lm)?, &mut cache, Logits::All)?;
    let logits = out.logits.expect("logits");
    let mut lp = 0.0;
    for (i, &t) in target.iter().enumerate() {
        lp += ops::log_prob(logits.row(n_ctx - 1 + i), t as usize);
    }
    Ok((lp, target.len()))
}

pub(crate) fn render_with(ctx: &RunCtx, spec: &TaskSpec, template: &str, req: &Value) -> Result<Prompt> {
    let mut p = Prompt::default();
    prompt::render(ctx, spec, template, req, &mut p)?;
    Ok(p)
}

pub fn rerank(ctx: &RunCtx, spec: &TaskSpec, req: &Value) -> Result<Value> {
    let lm = ctx.model.transformer(&spec.lm)?;
    let query = crate::json::str_field(req, "query")?.to_string();
    let docs = inputs(req, "documents", ctx.limits.max_inputs)?;
    let head = spec.head.as_ref().and_then(|h| ctx.model.heads.get(h));
    let method = if head.is_some() { "head" } else { "query_likelihood" };
    let scores: Vec<Result<f32>> = docs
        .par_iter()
        .map(|d| {
            let sub = json!({ "query": query, "document": d });
            match head {
                Some(h) => {
                    let p = render_with(ctx, spec, &spec.template, &sub)?;
                    let hid = forward_hidden(lm, &p)?;
                    Ok(h.forward(&hid.slice_rows(hid.rows - 1, hid.rows)).data[0])
                }
                None => {
                    // Zero-shot fallback: mean log p(query | document).
                    let ctx_t = spec.score_template.as_deref().unwrap_or("{document}\n");
                    let p = render_with(ctx, spec, ctx_t, &sub)?;
                    let mut tp = Prompt::default();
                    prompt::render(ctx, spec, spec.target_template.as_deref().unwrap_or(" {query}"), &sub, &mut tp)?;
                    let (lp, n) = continuation_logprob(lm, &p, &tp.token_ids())?;
                    Ok(lp / n.max(1) as f32)
                }
            }
        })
        .collect();
    let mut results: Vec<(usize, f32)> = Vec::with_capacity(docs.len());
    for (i, s) in scores.into_iter().enumerate() {
        results.push((i, s?));
    }
    results.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top_n = ctx.param_usize("top_n").unwrap_or(results.len()).min(results.len());
    let return_docs = ctx.param_bool("return_documents").unwrap_or(false);
    let out: Vec<Value> = results[..top_n]
        .iter()
        .map(|&(i, s)| {
            let relevance = if method == "head" { 1.0 / (1.0 + (-s).exp()) } else { s.exp() };
            json!({ "index": i, "score": s, "relevance_score": relevance,
                "document": if return_docs { json!(docs[i]) } else { Value::Null } })
        })
        .collect();
    Ok(json!({ "results": out, "method": method }))
}

/// Log-likelihood of each option as a continuation of `context`.
pub(crate) fn zero_shot_scores(
    ctx: &RunCtx,
    spec: &TaskSpec,
    lm: &Transformer,
    context: &Prompt,
    options: &[String],
    target_template: &str,
    length_norm: bool,
) -> Result<Vec<f32>> {
    options
        .par_iter()
        .map(|o| {
            let mut tp = Prompt::default();
            prompt::render(ctx, spec, target_template, &json!({ "option": o }), &mut tp)?;
            let (lp, n) = continuation_logprob(lm, context, &tp.token_ids())?;
            Ok(if length_norm { lp / n.max(1) as f32 } else { lp })
        })
        .collect()
}

/// Embeddings of `texts` rendered through the spec template (field `input`).
pub(crate) fn embed_texts(ctx: &RunCtx, spec: &TaskSpec, texts: &[String], pooling: Pooling) -> Result<Vec<Vec<f32>>> {
    let lm = ctx.model.transformer(&spec.lm)?;
    let head = spec.head.as_ref().and_then(|h| ctx.model.heads.get(h));
    texts
        .par_iter()
        .map(|t| {
            let p = render_with(ctx, spec, &spec.template, &json!({ "input": t }))?;
            let mut v = pool(&forward_hidden(lm, &p)?, pooling);
            if let Some(h) = head {
                v = h.apply(&v)?;
            }
            ops::l2_normalize(&mut v);
            Ok(v)
        })
        .collect()
}

pub fn decision(ctx: &RunCtx, spec: &TaskSpec, req: &Value) -> Result<Value> {
    let lm = ctx.model.transformer(&spec.lm)?;
    let options = inputs(req, "options", ctx.limits.max_inputs)?;
    let context = render_with(ctx, spec, &spec.template, req)?;
    let target_t = spec.target_template.clone().unwrap_or_else(|| " {option}".into());
    let length_norm = ctx.param_str("normalize").unwrap_or("mean") != "sum";
    let scores = zero_shot_scores(ctx, spec, lm, &context, &options, &target_t, length_norm)?;
    let temp = ctx.param_f32("temperature").unwrap_or(1.0).max(1e-3);
    let mut probs: Vec<f32> = scores.iter().map(|s| s / temp).collect();
    ops::softmax_inplace(&mut probs);
    let mut ranked: Vec<usize> = (0..options.len()).collect();
    ranked.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    let best = ranked[0];
    Ok(json!({
        "choice": options[best],
        "index": best,
        "confidence": probs[best],
        "ranking": ranked.iter().map(|&i| json!({ "option": options[i], "index": i,
            "probability": probs[i], "logprob": scores[i] })).collect::<Vec<_>>(),
    }))
}
