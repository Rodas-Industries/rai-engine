//! Utility tasks: tokenize, detokenize, logits, preprocess.

use super::RunCtx;
use super::spec::TaskSpec;
use crate::modality;
use crate::nn::Logits;
use crate::{Error, Result};
use serde_json::{Value, json};

pub fn tokenize(ctx: &RunCtx, req: &Value) -> Result<Value> {
    let text = crate::json::str_field(req, "text")?;
    let allow = req.get("allow_special").and_then(Value::as_bool).unwrap_or(false);
    let ids = ctx.model.tokenizer.encode(text, allow);
    Ok(json!({ "ids": ids, "count": ids.len() }))
}

pub fn detokenize(ctx: &RunCtx, req: &Value) -> Result<Value> {
    let ids: Vec<u32> = serde_json::from_value(req.get("ids").cloned().unwrap_or(Value::Null))
        .map_err(|_| Error::request("'ids' must be an array of token ids"))?;
    let render = req.get("render_special").and_then(Value::as_bool).unwrap_or(false);
    Ok(json!({ "text": ctx.model.tokenizer.decode(&ids, render) }))
}

/// Logits after `ids` (last position, or all with `"all": true`). Optional
/// `top` returns only the k best (id, logit) pairs.
pub fn logits(ctx: &RunCtx, spec: &TaskSpec, req: &Value) -> Result<Value> {
    let lm = ctx.model.transformer(&spec.lm)?;
    let ids: Vec<u32> = match (req.get("ids"), req.get("text")) {
        (Some(v), _) => serde_json::from_value(v.clone()).map_err(|_| Error::request("'ids' must be token ids"))?,
        (None, Some(Value::String(t))) => ctx.model.tokenizer.encode(t, true),
        _ => return Err(Error::request("send 'ids' or 'text'")),
    };
    let all = req.get("all").and_then(Value::as_bool).unwrap_or(false);
    let mut cache = lm.new_cache(ids.len())?;
    let out = lm.forward(lm.embed(&ids)?, &mut cache, if all { Logits::All } else { Logits::Last })?;
    let l = out.logits.expect("logits");
    match req.get("top").and_then(Value::as_u64) {
        Some(k) => {
            let rows: Vec<Value> = (0..l.rows)
                .map(|r| {
                    let mut idx: Vec<usize> = (0..l.cols).collect();
                    idx.sort_by(|&a, &b| l.row(r)[b].total_cmp(&l.row(r)[a]));
                    json!(idx[..(k as usize).min(l.cols)].iter().map(|&i| json!([i, l.row(r)[i]])).collect::<Vec<_>>())
                })
                .collect();
            Ok(json!({ "top": rows }))
        }
        None => Ok(json!({ "rows": l.rows, "vocab": l.cols, "logits": l.data })),
    }
}

/// Run the exact preprocessing the engine uses, for training pipelines.
/// `{"modality": "image", "data": <b64>, "target": "encoder" | "codec", "component": ".."}`.
/// Returns features as base64 little-endian f32 (`[rows, cols]` per item) or codec tokens.
pub fn preprocess(ctx: &RunCtx, spec: &TaskSpec, req: &Value) -> Result<Value> {
    let modality = crate::json::str_field(req, "modality")?;
    let data = req.get("data").ok_or_else(|| Error::request("missing 'data'"))?;
    let bytes = crate::json::decode_media(data, ctx.limits.max_media_bytes)?;
    let target = req.get("target").and_then(Value::as_str).unwrap_or("encoder");
    let table = if target == "codec" { &spec.codecs } else { &spec.encoders };
    let comp = req
        .get("component")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| table.get(modality).cloned())
        .ok_or_else(|| Error::request(format!("no {target} for '{modality}'")))?;
    let items = if target == "codec" {
        let codec = ctx.model.codec(&comp)?;
        modality::codec_patches(codec.geometry(), modality, &bytes, ctx.param_usize("frames").unwrap_or(8))?
    } else {
        let enc = ctx.model.transformer(&comp)?;
        let input = enc.cfg.input.as_ref().ok_or_else(|| Error::request(format!("'{comp}' is not an encoder")))?;
        modality::encoder_features(input, modality, &bytes)?
    };
    let tokens = target == "codec" && req.get("tokens").and_then(Value::as_bool).unwrap_or(true);
    let out: Vec<Value> = items
        .iter()
        .map(|m| {
            if tokens {
                let codec = ctx.model.codec(&comp).expect("checked above");
                json!({ "codes": codec.encode(m) })
            } else {
                json!({ "rows": m.rows, "cols": m.cols, "f32_b64": crate::json::b64_encode(bytemuck::cast_slice(&m.data)) })
            }
        })
        .collect();
    Ok(json!({ "component": comp, "items": out }))
}
