//! `custom` tasks: declarative multi-input / multi-output pipelines.
//!
//! Every output is computed from the same rendered prompt (`template` with
//! typed `inputs`): heads on the pooled hidden state (choices, vectors,
//! scores, embeddings), zero-shot choices, generated text / JSON / numbers,
//! or generated media. This covers game agents (frame + state → action),
//! robots (sensors → continuous controls), recommenders, graders, …

use super::RunCtx;
use super::generate::{GenOptions, extract_json, extract_numbers, generate, text_mask};
use super::media::generate_media;
use super::prompt::{self, Prompt};
use super::score::{forward_hidden, pool, zero_shot_scores};
use super::spec::{MediaLength, OutputSpec, OutputType, Pooling, TaskSpec};
use crate::rng::Rng;
use crate::sampling::{Sampler, SamplingParams};
use crate::tensor::Mat;
use crate::{Error, Result, ops};
use serde_json::{Map, Value, json};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Activation, then per-dimension (or broadcast) scale/offset, then clamping.
fn post_process(out: &OutputSpec, mut v: Vec<f32>) -> Vec<f32> {
    match out.activation.as_deref() {
        Some("tanh") => v.iter_mut().for_each(|x| *x = x.tanh()),
        Some("sigmoid") => v.iter_mut().for_each(|x| *x = sigmoid(*x)),
        Some("softmax") => ops::softmax_inplace(&mut v),
        _ => {}
    }
    let pick = |a: &[f32], i: usize, d: f32| if a.is_empty() { d } else { a[i.min(a.len() - 1)] };
    for (i, x) in v.iter_mut().enumerate() {
        *x = *x * pick(&out.scale, i, 1.0) + pick(&out.offset, i, 0.0);
        if let Some(lo) = out.min {
            *x = x.max(lo);
        }
        if let Some(hi) = out.max {
            *x = x.min(hi);
        }
    }
    v
}

fn output_sampling(ctx: &RunCtx, out: &OutputSpec, name: &str) -> Result<SamplingParams> {
    let mut v = serde_json::to_value(ctx.sampling()?)?;
    crate::json::merge(&mut v, &out.defaults);
    if let Some(over) = ctx.params.get("output_params").and_then(|o| o.get(name)) {
        crate::json::merge(&mut v, over);
    }
    let mut p: SamplingParams =
        serde_json::from_value(v).map_err(|e| Error::request(format!("output '{name}': invalid parameters: {e}")))?;
    p.max_tokens = p.max_tokens.min(ctx.limits.max_new_tokens);
    Ok(p)
}

fn with_prefix(ctx: &RunCtx, spec: &TaskSpec, base: &Prompt, prefix: &str, req: &Value) -> Result<Prompt> {
    let mut p = Prompt::default();
    for piece in &base.pieces {
        match piece {
            prompt::Piece::Tokens(t) => p.push_ids(t),
            prompt::Piece::Embeds(m) => p.push_embeds(m.clone()),
        }
    }
    prompt::render(ctx, spec, prefix, req, &mut p)?;
    Ok(p)
}

/// Pick one label from probabilities: argmax, or sampled when `sample` is set.
fn choose(probs: &[f32], sample: bool, rng: &mut Rng) -> usize {
    if !sample {
        return probs.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).map_or(0, |(i, _)| i);
    }
    let mut r = rng.next_f32() * probs.iter().sum::<f32>();
    for (i, p) in probs.iter().enumerate() {
        r -= p;
        if r <= 0.0 {
            return i;
        }
    }
    probs.len() - 1
}

pub fn run(ctx: &RunCtx, spec: &TaskSpec, req: &Value) -> Result<Value> {
    let model = ctx.model;
    let lm = model.transformer(&spec.lm)?;
    if spec.outputs.is_empty() {
        return Err(Error::model("custom task without 'outputs'"));
    }
    let wanted: Option<Vec<String>> = req.get("outputs").and_then(|o| serde_json::from_value(o.clone()).ok());
    if let Some(w) = &wanted {
        if let Some(bad) = w.iter().find(|n| !spec.outputs.contains_key(*n)) {
            return Err(Error::request(format!("unknown output '{bad}'")));
        }
    }
    let started = std::time::Instant::now();
    let base = super::score::render_with(ctx, spec, &spec.template, req)?;
    let mut hidden: Option<Mat> = None;
    let mut rng = ctx.param_usize("seed").map(|s| Rng::new(s as u64)).unwrap_or_else(Rng::from_entropy);
    let mut results = Map::new();
    let default_pooling =
        |o: &OutputSpec| o.pooling.unwrap_or(if spec.pooling == Pooling::Mean { Pooling::Last } else { spec.pooling });

    for (name, out) in &spec.outputs {
        if wanted.as_ref().is_some_and(|w| !w.contains(name)) {
            continue;
        }
        let head = out.head.as_ref().map(|h| model.head(h)).transpose()?;
        let mut pooled = || -> Result<Vec<f32>> {
            if hidden.is_none() {
                hidden = Some(forward_hidden(lm, &base)?);
            }
            Ok(pool(hidden.as_ref().unwrap(), default_pooling(out)))
        };
        let value = match (out.kind, head) {
            (OutputType::Choice | OutputType::Choices, h) => {
                let labels: Vec<String> = match h {
                    Some(h) if !h.labels().is_empty() => h.labels().to_vec(),
                    _ if !out.labels.is_empty() => out.labels.clone(),
                    _ => return Err(Error::model(format!("output '{name}' needs labels"))),
                };
                let mut logits = match h {
                    Some(h) => {
                        let l = h.apply(&pooled()?)?;
                        if l.len() != labels.len() {
                            return Err(Error::model(format!(
                                "output '{name}': head gives {} values for {} labels",
                                l.len(),
                                labels.len()
                            )));
                        }
                        l
                    }
                    None if out.kind == OutputType::Choice => {
                        let prefix = out.prefix.clone().unwrap_or_else(|| format!("\n{name}:"));
                        let context = with_prefix(ctx, spec, &base, &prefix, req)?;
                        zero_shot_scores(ctx, spec, lm, &context, &labels, " {option}", true)?
                    }
                    None => return Err(Error::model(format!("output '{name}' (choices) needs a head"))),
                };
                // Request-side masks: {"masks": {"action": ["forward", "jump"]}} keeps only those labels.
                if let Some(allowed) = req.get("masks").and_then(|m| m.get(name)).and_then(Value::as_array) {
                    let allowed: Vec<&str> = allowed.iter().filter_map(Value::as_str).collect();
                    for (l, x) in labels.iter().zip(logits.iter_mut()) {
                        if !allowed.contains(&l.as_str()) {
                            *x = f32::NEG_INFINITY;
                        }
                    }
                }
                if out.kind == OutputType::Choices {
                    let thr = out.threshold.unwrap_or(0.5);
                    let probs: Vec<f32> = logits.iter().map(|&x| sigmoid(x)).collect();
                    json!({
                        "selected": labels.iter().zip(&probs).filter(|(_, p)| **p >= thr).map(|(l, _)| l).collect::<Vec<_>>(),
                        "probabilities": labels.iter().zip(&probs).map(|(l, p)| (l.clone(), json!(p))).collect::<Map<_, _>>(),
                    })
                } else {
                    let temp = out.defaults.get("temperature").and_then(Value::as_f64).unwrap_or(1.0).max(1e-3) as f32;
                    let mut probs: Vec<f32> = logits.iter().map(|x| x / temp).collect();
                    ops::softmax_inplace(&mut probs);
                    let sample = req
                        .get("sample")
                        .and_then(Value::as_bool)
                        .or_else(|| out.defaults.get("sample").and_then(Value::as_bool))
                        .unwrap_or(false);
                    let i = choose(&probs, sample, &mut rng);
                    json!({
                        "label": labels[i],
                        "index": i,
                        "probability": probs[i],
                        "probabilities": labels.iter().zip(&probs).map(|(l, p)| (l.clone(), json!(p))).collect::<Map<_, _>>(),
                    })
                }
            }
            (OutputType::Vector, Some(h)) => {
                let v = post_process(out, h.apply(&pooled()?)?);
                let mut o = json!({ "values": v });
                if !out.labels.is_empty() {
                    o["named"] =
                        json!(out.labels.iter().zip(&v).map(|(l, x)| (l.clone(), json!(x))).collect::<Map<_, _>>());
                }
                o
            }
            (OutputType::Score, Some(h)) => {
                let v = post_process(out, h.apply(&pooled()?)?);
                json!({ "value": v.first().copied().unwrap_or(0.0) })
            }
            (OutputType::Vector | OutputType::Score, None) => {
                return Err(Error::model(format!("output '{name}' needs a head")));
            }
            (OutputType::Embedding, h) => {
                let mut v = pooled()?;
                if let Some(h) = h {
                    v = h.apply(&v)?;
                }
                ops::l2_normalize(&mut v);
                json!({ "embedding": v })
            }
            (OutputType::Text | OutputType::Json | OutputType::Numbers, _) => {
                let p = with_prefix(ctx, spec, &base, out.prefix.as_deref().unwrap_or(""), req)?;
                let sampling = output_sampling(ctx, out, name)?;
                let mut stops = sampling.stop.clone();
                stops.extend(spec.stop.iter().cloned());
                let stop_ids: Vec<u32> = model
                    .manifest
                    .chat_template
                    .stop
                    .iter()
                    .chain(std::iter::once(&"<|endoftext|>".to_string()))
                    .filter_map(|s| model.tokenizer.special(s))
                    .collect();
                let mut sampler = Sampler::new(sampling.clone());
                let g = generate(
                    ctx,
                    lm,
                    &p,
                    &mut sampler,
                    GenOptions {
                        max_new: sampling.max_tokens,
                        min_new: 0,
                        mask: text_mask(ctx, false),
                        stop_ids,
                        stop_strings: &stops,
                        stream_text: true,
                        progress_every: 0,
                        hold_after: None,
                        tag: Some(name),
                    },
                )?;
                if g.finish_reason == "cancelled" {
                    return Err(Error::Cancelled);
                }
                match out.kind {
                    OutputType::Json => json!({ "text": g.text, "json": extract_json(&g.text) }),
                    OutputType::Numbers => json!({ "text": g.text, "values": extract_numbers(&g.text) }),
                    _ => json!({ "text": g.text, "finish_reason": g.finish_reason }),
                }
            }
            (OutputType::Media, _) => {
                let modality =
                    out.modality.as_deref().ok_or_else(|| Error::model(format!("output '{name}' needs 'modality'")))?;
                let codec =
                    spec.codecs.get(modality).ok_or_else(|| Error::model(format!("no codec for {modality}")))?;
                let default_prefix = format!("<|{modality}_start|>");
                let p = with_prefix(ctx, spec, &base, out.prefix.as_deref().unwrap_or(&default_prefix), req)?;
                let (length, end) = if modality == "audio" {
                    (MediaLength::Variable, Some("<|audio_end|>"))
                } else {
                    (MediaLength::Fixed, None)
                };
                let mut m = generate_media(ctx, &spec.lm, &p, modality, codec, length, end)?;
                m.get_mut(modality).map(Value::take).unwrap_or(Value::Null)
            }
        };
        if ctx.streaming() && !ctx.emit(json!({ "type": "output", "name": name, "value": value })) {
            return Err(Error::Cancelled);
        }
        results.insert(name.clone(), value);
    }
    Ok(json!({ "outputs": results, "usage": { "prompt_tokens": base.len() },
        "timing": { "seconds": started.elapsed().as_secs_f64() } }))
}
