//! Autoregressive generation (text and, through masks, media tokens).

use super::RunCtx;
use super::prompt::{self, Prompt};
use super::spec::TaskSpec;
use crate::nn::{Logits, Transformer};
use crate::sampling::{Mask, Sampler};
use crate::tokenizer::StreamDecoder;
use crate::{Error, Result};
use serde_json::{Value, json};

pub struct GenOut {
    pub ids: Vec<u32>,
    pub text: String,
    pub finish_reason: &'static str,
    pub prompt_tokens: usize,
}

pub struct GenOptions<'a> {
    pub max_new: usize,
    pub min_new: usize,
    pub mask: Mask,
    pub stop_ids: Vec<u32>,
    pub stop_strings: &'a [String],
    /// Emit `{"type":"token"}` events with decoded text.
    pub stream_text: bool,
    /// Emit `{"type":"progress"}` every N tokens (media).
    pub progress_every: usize,
}

pub fn generate(
    ctx: &RunCtx,
    lm: &Transformer,
    prompt: &Prompt,
    sampler: &mut Sampler,
    opts: GenOptions,
) -> Result<GenOut> {
    let tok = &ctx.model.tokenizer;
    let plen = prompt.len();
    if plen == 0 {
        return Err(Error::request("empty prompt"));
    }
    if plen >= lm.cfg.max_seq_len {
        return Err(Error::request(format!("prompt has {plen} tokens; the context window is {}", lm.cfg.max_seq_len)));
    }
    let max_new = opts.max_new.min(lm.cfg.max_seq_len - plen);
    let mut cache = lm.new_cache(plen + max_new.max(1))?;
    let mut out = lm.forward(prompt.to_input(lm)?, &mut cache, Logits::Last)?;
    let mut history = prompt.token_ids();
    let hist_start = history.len();
    let mut ids = Vec::new();
    let mut text = String::new();
    let mut dec = StreamDecoder::default();
    let mut finish = "length";
    let stream = ctx.streaming();
    let mut mask = opts.mask.clone();
    while ids.len() < max_new {
        // Forbid stopping before `min_new` tokens.
        if ids.len() < opts.min_new {
            mask.ban = opts.stop_ids.clone();
        } else {
            mask.ban.clear();
        }
        let logits = out.logits.as_ref().expect("logits requested");
        let id = sampler.sample(logits.row(0), &history[hist_start..], &mask);
        if opts.stop_ids.contains(&id) && ids.len() >= opts.min_new {
            finish = "stop";
            break;
        }
        ids.push(id);
        history.push(id);
        if opts.stream_text {
            let piece = dec.push(tok, id);
            text.push_str(&piece);
            if let Some((cut, _)) = opts.stop_strings.iter().filter_map(|s| text.find(s.as_str()).map(|p| (p, s))).min()
            {
                text.truncate(cut);
                finish = "stop";
                break;
            }
            if stream && !piece.is_empty() && !ctx.emit(json!({ "type": "token", "text": piece, "id": id })) {
                finish = "cancelled";
                break;
            }
        } else if opts.progress_every > 0
            && ids.len() % opts.progress_every == 0
            && stream
            && !ctx.emit(json!({ "type": "progress", "generated": ids.len(), "total": max_new }))
        {
            finish = "cancelled";
            break;
        }
        if ids.len() >= max_new || cache.remaining() == 0 {
            break;
        }
        out = lm.forward(lm.embed(&[id])?, &mut cache, Logits::Last)?;
    }
    if opts.stream_text && finish != "stop" {
        text.push_str(&dec.finish());
    }
    Ok(GenOut { ids, text, finish_reason: finish, prompt_tokens: plen })
}

/// Text tasks may only sample text ids and specials (never codec ids or
/// vocabulary padding); timestamps only when the task parses them.
pub fn text_mask(ctx: &RunCtx, timestamps: bool) -> Mask {
    let tok = &ctx.model.tokenizer;
    let first_range = tok.ranges().values().map(|r| r.start).min().unwrap_or(tok.vocab_size() as u32);
    let mut allow = vec![(0, first_range)];
    if timestamps {
        if let Some(r) = tok.range("timestamp") {
            allow.push((r.start, r.end()));
        }
    }
    Mask::only(allow)
}

fn stop_ids(ctx: &RunCtx, extra: &[String]) -> Vec<u32> {
    let tok = &ctx.model.tokenizer;
    let mut ids: Vec<u32> = ctx
        .model
        .manifest
        .chat_template
        .stop
        .iter()
        .chain(extra.iter())
        .chain(std::iter::once(&"<|endoftext|>".to_string()))
        .filter_map(|s| tok.special(s))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Render `messages` with the model chat template. Content may be a string or
/// a list of parts: `{"type":"text","text":..}`, `{"type":"image","image":..}`
/// (also `image_url: {url}` OpenAI style), `video`, `audio` (`input_audio`), `mesh`.
pub fn render_chat(ctx: &RunCtx, spec: &TaskSpec, req: &Value, p: &mut Prompt) -> Result<()> {
    let model = ctx.model;
    let tpl = &model.manifest.chat_template;
    let msgs =
        req.get("messages").and_then(Value::as_array).ok_or_else(|| Error::request("'messages' must be an array"))?;
    if msgs.is_empty() {
        return Err(Error::request("'messages' is empty"));
    }
    p.push_text(model, &tpl.prefix, true);
    let (before, after) = tpl.message.split_once("{content}").unwrap_or((&tpl.message, ""));
    let has_system = msgs.iter().any(|m| m.get("role").and_then(Value::as_str) == Some("system"));
    let mut all: Vec<Value> = Vec::new();
    if !has_system && !tpl.default_system.is_empty() {
        all.push(json!({ "role": "system", "content": tpl.default_system }));
    }
    all.extend(msgs.iter().cloned());
    let mut media_count = 0;
    for m in &all {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        if !tpl.roles.iter().any(|r| r == role) {
            return Err(Error::request(format!("unsupported role '{role}'")));
        }
        p.push_text(model, &before.replace("{role}", role), true);
        match m.get("content") {
            Some(Value::String(s)) => p.push_text(model, s, false),
            Some(Value::Array(parts)) => {
                for part in parts {
                    let kind = part.get("type").and_then(Value::as_str).unwrap_or("text");
                    let (modality, value) = match kind {
                        "text" => {
                            p.push_text(model, part.get("text").and_then(Value::as_str).unwrap_or(""), false);
                            continue;
                        }
                        "image_url" => ("image", part.get("image_url").map(|u| u.get("url").unwrap_or(u))),
                        "input_audio" => ("audio", part.get("input_audio")),
                        "image" | "video" | "audio" | "mesh" => (kind, part.get(kind).or_else(|| part.get("data"))),
                        other => return Err(Error::request(format!("unsupported content part '{other}'"))),
                    };
                    let value = value.ok_or_else(|| Error::request(format!("{kind} part has no data")))?;
                    media_count += 1;
                    if media_count > ctx.limits.max_media_items {
                        return Err(Error::request("too many media items in one request"));
                    }
                    prompt::push_media_embeds(ctx, spec, p, modality, value)?;
                }
            }
            None | Some(Value::Null) => {}
            Some(_) => return Err(Error::request("message content must be a string or an array of parts")),
        }
        p.push_text(model, &after.replace("{role}", role), true);
    }
    if !req.get("continue_final_message").and_then(Value::as_bool).unwrap_or(false) {
        p.push_text(model, &tpl.generation_prefix, true);
    }
    Ok(())
}

/// `<|t:x|>` timestamp tokens → segments.
fn timestamp_segments(ctx: &RunCtx, ids: &[u32], offset: f32) -> (String, Vec<Value>) {
    let tok = &ctx.model.tokenizer;
    let ts = tok.range("timestamp").cloned();
    let mut segments = Vec::new();
    let mut cur: Vec<u32> = Vec::new();
    let mut start: Option<f32> = None;
    let mut full = String::new();
    for &id in ids {
        if let Some(r) = ts.as_ref().filter(|r| r.contains(id)) {
            let t = (id - r.start) as f32 * r.step.unwrap_or(0.02) + offset;
            match start {
                None => start = Some(t),
                Some(s) => {
                    let text = tok.decode(&cur, false);
                    if !text.trim().is_empty() {
                        full.push_str(&text);
                        segments.push(json!({ "start": s, "end": t, "text": text.trim() }));
                    }
                    cur.clear();
                    start = if text.trim().is_empty() { Some(t) } else { None };
                }
            }
        } else if !tok.is_special(id) {
            cur.push(id);
        }
    }
    if !cur.is_empty() {
        let text = tok.decode(&cur, false);
        full.push_str(&text);
        if !text.trim().is_empty() {
            segments.push(json!({ "start": start.unwrap_or(offset), "end": Value::Null, "text": text.trim() }));
        }
    }
    (full, segments)
}

/// Approximate word timings by spreading each segment over its characters.
fn words_from_segments(segments: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    for s in segments {
        let (Some(start), Some(end)) = (s["start"].as_f64(), s["end"].as_f64()) else { continue };
        let text = s["text"].as_str().unwrap_or("");
        let words: Vec<&str> = text.split_whitespace().collect();
        let total: usize = words.iter().map(|w| w.chars().count()).sum::<usize>().max(1);
        let mut t = start;
        for w in words {
            let d = (end - start) * w.chars().count() as f64 / total as f64;
            out.push(json!({ "word": w, "start": t, "end": t + d, "approximate": true }));
            t += d;
        }
    }
    out
}

pub fn run(ctx: &RunCtx, spec: &TaskSpec, req: &Value) -> Result<Value> {
    let lm = ctx.model.transformer(&spec.lm)?;
    let sampling = ctx.sampling()?;
    let mut stop_strings = sampling.stop.clone();
    stop_strings.extend(spec.stop.iter().cloned());
    let sids = stop_ids(ctx, &stop_strings);
    let started = std::time::Instant::now();

    // Long audio is transcribed window by window with shifted timestamps.
    if spec.timestamps {
        return transcribe(ctx, spec, req, lm, sampling, &sids, &stop_strings);
    }

    let mut p = Prompt::default();
    prompt::render(ctx, spec, &spec.template, req, &mut p)?;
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
            stop_ids: sids,
            stop_strings: &stop_strings,
            stream_text: true,
            progress_every: 0,
        },
    )?;
    let secs = started.elapsed().as_secs_f64();
    Ok(json!({
        "text": g.text,
        "finish_reason": g.finish_reason,
        "usage": { "prompt_tokens": g.prompt_tokens, "completion_tokens": g.ids.len(),
                   "total_tokens": g.prompt_tokens + g.ids.len() },
        "timing": { "seconds": secs, "tokens_per_second": if secs > 0.0 { g.ids.len() as f64 / secs } else { 0.0 } },
        "token_ids": if ctx.param_bool("return_token_ids").unwrap_or(false) { json!(g.ids) } else { Value::Null },
    }))
}

fn transcribe(
    ctx: &RunCtx,
    spec: &TaskSpec,
    req: &Value,
    lm: &Transformer,
    sampling: crate::sampling::SamplingParams,
    sids: &[u32],
    stop_strings: &[String],
) -> Result<Value> {
    use crate::modality::audio;
    let enc_name = spec.encoders.get("audio").ok_or_else(|| Error::model("transcription needs an audio encoder"))?;
    let enc = ctx.model.transformer(enc_name)?;
    let Some(crate::nn::EncoderInput::Audio { sample_rate, max_seconds, .. }) = enc.cfg.input.clone() else {
        return Err(Error::model("transcription encoder must take audio input"));
    };
    let bytes = crate::json::decode_media(
        req.get("audio").ok_or_else(|| Error::request("missing 'audio'"))?,
        ctx.limits.max_media_bytes,
    )?;
    let (pcm, sr) = audio::decode_wav(&bytes)?;
    let pcm = audio::resample(&pcm, sr, sample_rate);
    let duration = pcm.len() as f32 / sample_rate as f32;
    let window = ((max_seconds * sample_rate as f32) as usize).max(1);
    let mut all_segments = Vec::new();
    let mut text = String::new();
    let mut usage = (0usize, 0usize);
    for (wi, piece) in pcm.chunks(window).enumerate() {
        let offset = wi as f32 * max_seconds;
        let wav = audio::encode_wav(piece, sample_rate)?;
        let mut sub = req.clone();
        sub["audio"] = json!(crate::json::b64_encode(&wav));
        let mut p = Prompt::default();
        prompt::render(ctx, spec, &spec.template, &sub, &mut p)?;
        let mut sampler = Sampler::new(sampling.clone());
        let g = generate(
            ctx,
            lm,
            &p,
            &mut sampler,
            GenOptions {
                max_new: sampling.max_tokens,
                min_new: 0,
                mask: Mask::default(),
                stop_ids: sids.to_vec(),
                stop_strings,
                stream_text: false,
                progress_every: 0,
            },
        )?;
        usage.0 += g.prompt_tokens;
        usage.1 += g.ids.len();
        let (t, mut segs) = timestamp_segments(ctx, &g.ids, offset);
        let window_end = offset + piece.len() as f32 / sample_rate as f32;
        for s in segs.iter_mut() {
            if s["end"].is_null() {
                s["end"] = json!(window_end);
            }
        }
        if segs.is_empty() && !t.trim().is_empty() {
            segs.push(json!({ "start": offset, "end": window_end, "text": t.trim() }));
        }
        if ctx.streaming() {
            for s in &segs {
                if !ctx.emit(json!({ "type": "segment", "segment": s })) {
                    return Err(Error::Cancelled);
                }
            }
        }
        if !text.is_empty() && !t.starts_with(' ') {
            text.push(' ');
        }
        text.push_str(t.trim_end());
        all_segments.extend(segs);
    }
    for (i, s) in all_segments.iter_mut().enumerate() {
        s["id"] = json!(i);
    }
    let words = if ctx.param_str("timestamp_granularity") == Some("word") {
        json!(words_from_segments(&all_segments))
    } else {
        Value::Null
    };
    Ok(json!({
        "text": text.trim(),
        "language": ctx.param_str("language"),
        "duration": duration,
        "segments": all_segments,
        "words": words,
        "usage": { "prompt_tokens": usage.0, "completion_tokens": usage.1 },
    }))
}
