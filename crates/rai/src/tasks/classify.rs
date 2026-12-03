//! Classification (text / media), token classification, perplexity, similarity.

use super::RunCtx;
use super::prompt::Prompt;
use super::score::{continuation_logprob, embed_texts, forward_hidden, inputs, pool, render_with, zero_shot_scores};
use super::spec::{Pooling, TaskSpec};
use crate::{Error, Result, ops};
use serde_json::{Value, json};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Labels → probabilities, from a head (logits) or zero-shot likelihood.
pub fn classify(ctx: &RunCtx, spec: &TaskSpec, req: &Value) -> Result<Value> {
    let model = ctx.model;
    let lm = model.transformer(&spec.lm)?;
    let head = spec.head.as_ref().and_then(|h| model.heads.get(h));
    let multi = ctx.param_bool("multi_label").unwrap_or(spec.multi_label);
    let context = render_with(ctx, spec, &spec.template, req)?;
    let (labels, scores, probs, method) = match head {
        Some(h) if !h.labels().is_empty() => {
            let hidden = forward_hidden(lm, &context)?;
            let logits = h.apply(&pool(&hidden, spec.pooling))?;
            let probs = if multi {
                logits.iter().map(|&x| sigmoid(x)).collect()
            } else {
                let mut p = logits.clone();
                ops::softmax_inplace(&mut p);
                p
            };
            (h.labels().to_vec(), logits, probs, "head")
        }
        _ => {
            let labels = match req.get("labels") {
                Some(_) => inputs(req, "labels", ctx.limits.max_inputs)?,
                None if !spec.labels.is_empty() => spec.labels.clone(),
                None => return Err(Error::request("send 'labels' (no trained classifier head for this task)")),
            };
            let target = spec.target_template.clone().unwrap_or_else(|| " {option}".into());
            let scores = zero_shot_scores(ctx, spec, lm, &context, &labels, &target, true)?;
            let mut probs = scores.clone();
            ops::softmax_inplace(&mut probs);
            (labels, scores, probs, "zero_shot")
        }
    };
    let threshold = ctx.param_f32("threshold").unwrap_or(0.5);
    let mut ranked: Vec<usize> = (0..labels.len()).collect();
    ranked.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    let top_k = ctx.param_usize("top_k").unwrap_or(labels.len()).min(labels.len());
    let mut out = json!({
        "label": labels[ranked[0]],
        "confidence": probs[ranked[0]],
        "labels": ranked[..top_k].iter().map(|&i| json!({ "label": labels[i], "score": probs[i], "logit": scores[i] }))
            .collect::<Vec<_>>(),
        "method": method,
        "multi_label": multi,
    });
    if multi {
        out["selected"] =
            json!(ranked.iter().filter(|&&i| probs[i] >= threshold).map(|&i| &labels[i]).collect::<Vec<_>>());
    }
    Ok(out)
}

/// Per-token labels from a head over the hidden states of `text`, merged into
/// spans. BIO labels (`B-PER`, `I-PER`, `O`) and plain labels are supported.
pub fn token_classify(ctx: &RunCtx, spec: &TaskSpec, req: &Value) -> Result<Value> {
    let model = ctx.model;
    let lm = model.transformer(&spec.lm)?;
    let head = model.head(spec.head.as_deref().ok_or_else(|| Error::model("token classification needs a head"))?)?;
    if head.labels().is_empty() {
        return Err(Error::model("token classification head has no labels"));
    }
    let text = crate::json::str_field(req, "text")?;
    let prefix = spec
        .template
        .strip_suffix("{text}")
        .ok_or_else(|| Error::model("token classification templates must end with {text}"))?;
    let mut p = render_with(ctx, spec, prefix, req)?;
    let ids = model.tokenizer.encode(text, false);
    if ids.is_empty() {
        return Ok(json!({ "entities": [], "tokens": [] }));
    }
    p.push_ids(&ids);
    let hidden = forward_hidden(lm, &p)?;
    let rows = hidden.slice_rows(hidden.rows - ids.len(), hidden.rows);
    let logits = head.forward(&rows);
    let labels = head.labels();
    // Byte offsets of every token in `text`.
    let mut offsets = Vec::with_capacity(ids.len());
    let mut pos = 0usize;
    for &id in &ids {
        let len = model.tokenizer.id_bytes(id, false, false).len();
        offsets.push((pos, pos + len));
        pos += len;
    }
    let mut tokens = Vec::with_capacity(ids.len());
    let mut entities: Vec<Value> = Vec::new();
    let mut current: Option<(String, usize, usize, f32, usize)> = None; // label, start, end, score sum, count
    let close = |cur: &mut Option<(String, usize, usize, f32, usize)>, out: &mut Vec<Value>| {
        if let Some((label, s, e, sum, n)) = cur.take() {
            let t = String::from_utf8_lossy(&text.as_bytes()[s..e.min(text.len())]).trim().to_string();
            out.push(json!({ "label": label, "text": t, "start": s, "end": e, "score": sum / n as f32 }));
        }
    };
    for (t, &(s, e)) in offsets.iter().enumerate() {
        let mut pr = logits.row(t).to_vec();
        ops::softmax_inplace(&mut pr);
        let (best, score) = pr.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        let label = &labels[best];
        tokens.push(json!({ "start": s, "end": e, "label": label, "score": score }));
        let (tag, kind) = match label.split_once('-') {
            Some((b, k)) if b == "B" || b == "I" => (b, k.to_string()),
            _ => ("", label.clone()),
        };
        if kind == "O" || label == "O" {
            close(&mut current, &mut entities);
            continue;
        }
        let continues = matches!(&current, Some((k, ..)) if *k == kind) && tag != "B";
        if continues {
            let c = current.as_mut().unwrap();
            c.2 = e;
            c.3 += score;
            c.4 += 1;
        } else {
            close(&mut current, &mut entities);
            current = Some((kind, s, e, score, 1));
        }
    }
    close(&mut current, &mut entities);
    Ok(json!({ "entities": entities, "tokens": tokens, "offsets": "bytes" }))
}

/// Log-likelihood of `text` (optionally given `context`).
pub fn score(ctx: &RunCtx, spec: &TaskSpec, req: &Value) -> Result<Value> {
    let model = ctx.model;
    let lm = model.transformer(&spec.lm)?;
    let mut context = render_with(ctx, spec, &spec.template, req)?;
    if context.is_empty() {
        context.push_ids(&[model.tokenizer.require_special("<|endoftext|>")?]);
    }
    let mut target = Prompt::default();
    super::prompt::render(ctx, spec, spec.target_template.as_deref().unwrap_or("{text}"), req, &mut target)?;
    let ids = target.token_ids();
    if ids.is_empty() {
        return Err(Error::request("'text' is empty"));
    }
    let (lp, n) = continuation_logprob(lm, &context, &ids)?;
    let mean = lp / n as f32;
    Ok(json!({ "logprob": lp, "mean_logprob": mean, "perplexity": (-mean).exp(), "tokens": n }))
}

/// Cosine similarity: `{"a", "b"}` or `{"source", "targets": [...]}`.
pub fn similarity(ctx: &RunCtx, spec: &TaskSpec, req: &Value) -> Result<Value> {
    let pooling = match ctx.param_str("pooling") {
        Some("last") => Pooling::Last,
        Some("mean") => Pooling::Mean,
        _ => spec.pooling,
    };
    let (source, targets, single) = match (req.get("a"), req.get("b")) {
        (Some(Value::String(a)), Some(Value::String(b))) => (a.clone(), vec![b.clone()], true),
        _ => {
            (crate::json::str_field(req, "source")?.to_string(), inputs(req, "targets", ctx.limits.max_inputs)?, false)
        }
    };
    let mut all = vec![source];
    all.extend(targets);
    let embs = embed_texts(ctx, spec, &all, pooling)?;
    let sims: Vec<f32> = embs[1..].iter().map(|e| ops::dot(&embs[0], e)).collect();
    if single {
        return Ok(json!({ "similarity": sims[0] }));
    }
    let mut ranked: Vec<usize> = (0..sims.len()).collect();
    ranked.sort_by(|&a, &b| sims[b].total_cmp(&sims[a]));
    Ok(json!({ "similarities": sims, "ranking": ranked.iter().map(|&i| json!({ "index": i, "similarity": sims[i] }))
        .collect::<Vec<_>>() }))
}
