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
    /// Stop streaming text once this id is sampled (tool-call JSON is not chat text).
    pub hold_after: Option<u32>,
    /// Name added to streamed events (`"output"`), for multi-output tasks.
    pub tag: Option<&'a str>,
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
    let mut held = false;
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
        if opts.hold_after == Some(id) {
            held = true;
        }
        if opts.stream_text {
            let piece = dec.push(tok, id);
            text.push_str(&piece);
            if let Some((cut, _)) = opts.stop_strings.iter().filter_map(|s| text.find(s.as_str()).map(|p| (p, s))).min()
            {
                text.truncate(cut);
                finish = "stop";
                break;
            }
            let mut ev = json!({ "type": "token", "text": piece, "id": id });
            if let Some(t) = opts.tag {
                ev["output"] = json!(t);
            }
            if stream && !held && !piece.is_empty() && !ctx.emit(ev) {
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
    // Tool descriptions and JSON-mode instructions extend the system message.
    let tools = req.get("tools").and_then(Value::as_array).filter(|t| !t.is_empty());
    let json_mode = json_requested(req);
    let extra_system = tools.is_some() || json_mode;
    if extra_system && !all.iter().any(|m| m.get("role").and_then(Value::as_str) == Some("system")) {
        all.insert(0, json!({ "role": "system", "content": "" }));
    }
    let system_index = all.iter().position(|m| m.get("role").and_then(Value::as_str) == Some("system"));
    let mut media_count = 0;
    for (index, m) in all.iter().enumerate() {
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
        if Some(index) == system_index && extra_system {
            if let Some(tools) = tools {
                let list: Vec<Value> =
                    tools.iter().map(|t| t.get("function").cloned().unwrap_or_else(|| t.clone())).collect();
                p.push_text(model, "\n\n", true);
                push_with_slot(model, p, &tpl.tools_prompt, "{tools}", &serde_json::to_string_pretty(&list)?);
            }
            if json_mode {
                let schema = req
                    .get("response_format")
                    .and_then(|r| r.get("json_schema"))
                    .map(|s| format!("\nJSON schema: {}", s.get("schema").unwrap_or(s)))
                    .unwrap_or_default();
                p.push_text(model, "\n\n", true);
                push_with_slot(model, p, &tpl.json_prompt, "{schema}", &schema);
            }
        }
        // Tool calls made earlier in the conversation (ours or OpenAI-style).
        if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
            for c in calls {
                let f = c.get("function").unwrap_or(c);
                let args = match f.get("arguments") {
                    Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(json!(s)),
                    Some(v) => v.clone(),
                    None => json!({}),
                };
                p.push_text(model, "<|tool_call|>", true);
                p.push_text(model, &json!({ "name": f.get("name"), "arguments": args }).to_string(), false);
            }
        }
        p.push_text(model, &after.replace("{role}", role), true);
    }
    if !req.get("continue_final_message").and_then(Value::as_bool).unwrap_or(false) {
        p.push_text(model, &tpl.generation_prefix, true);
    }
    Ok(())
}

/// Trusted template text with one slot filled by untrusted text.
fn push_with_slot(model: &crate::model::Model, p: &mut Prompt, template: &str, slot: &str, value: &str) {
    let (a, b) = template.split_once(slot).unwrap_or((template, ""));
    p.push_text(model, a, true);
    p.push_text(model, value, false);
    p.push_text(model, b, true);
}

/// `response_format: {"type": "json_object" | "json_schema"}` (OpenAI style) or `"json": true`.
pub fn json_requested(req: &Value) -> bool {
    req.get("json").and_then(Value::as_bool).unwrap_or(false)
        || matches!(
            req.get("response_format").and_then(|r| r.get("type")).and_then(Value::as_str),
            Some("json_object" | "json_schema")
        )
}

/// First JSON value in `text` (code fences and surrounding prose are ignored).
pub fn extract_json(text: &str) -> Option<Value> {
    let start = text.find(['{', '['])?;
    let mut it = serde_json::Deserializer::from_str(&text[start..]).into_iter::<Value>();
    match it.next() {
        Some(Ok(v)) => Some(v),
        _ => {
            // Try later opening brackets (e.g. prose containing "[" before the JSON).
            let rest = &text[start + 1..];
            rest.find(['{', '[']).and_then(|i| extract_json(&rest[i..]))
        }
    }
}

/// Every number in `text`, in order.
pub fn extract_numbers(text: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<f64>| {
        if let Ok(v) = cur.trim_end_matches(['.', 'e', 'E', '-', '+']).parse::<f64>() {
            out.push(v);
        }
        cur.clear();
    };
    for c in text.chars() {
        let continues = c.is_ascii_digit()
            || (c == '.' && !cur.contains('.') && !cur.is_empty())
            || ((c == '-' || c == '+') && (cur.is_empty() || cur.ends_with(['e', 'E'])))
            || ((c == 'e' || c == 'E') && !cur.is_empty() && cur.chars().any(|d| d.is_ascii_digit()));
        if continues {
            cur.push(c);
        } else {
            flush(&mut cur, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// Split generated ids into chat content and `<|tool_call|>{json}` calls.
fn split_tool_calls(ctx: &RunCtx, ids: &[u32], tc: u32) -> (String, Vec<Value>) {
    let tok = &ctx.model.tokenizer;
    let mut parts = ids.split(|&i| i == tc);
    let content = tok.decode(parts.next().unwrap_or(&[]), false);
    let calls = parts
        .enumerate()
        .filter_map(|(n, seg)| {
            let v = extract_json(&tok.decode(seg, false))?;
            let name = v.get("name")?.as_str()?.to_string();
            Some(json!({ "id": format!("call_{n}"), "type": "function", "name": name,
                "arguments": v.get("arguments").cloned().unwrap_or(json!({})) }))
        })
        .collect();
    (content, calls)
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
    let tool_call_id = req
        .get("tools")
        .and_then(Value::as_array)
        .filter(|t| !t.is_empty())
        .and_then(|_| ctx.model.tokenizer.special("<|tool_call|>"));
    let parse = if json_requested(req) { Some("json") } else { spec.parse.as_deref() };
    let attempts = if parse == Some("json") { 1 + ctx.param_usize("json_retries").unwrap_or(2).min(8) } else { 1 };
    let mut g = None;
    let mut parsed = Value::Null;
    for attempt in 0..attempts {
        let mut s = sampling.clone();
        if attempt > 0 {
            s.seed = s.seed.map(|x| x.wrapping_add(attempt as u64));
            s.temperature = s.temperature.max(0.3);
        }
        let mut sampler = Sampler::new(s);
        let out = generate(
            ctx,
            lm,
            &p,
            &mut sampler,
            GenOptions {
                max_new: sampling.max_tokens,
                min_new: 0,
                mask: text_mask(ctx, false),
                stop_ids: sids.clone(),
                stop_strings: &stop_strings,
                stream_text: true,
                progress_every: 0,
                hold_after: tool_call_id,
                tag: None,
            },
        )?;
        parsed = match parse {
            Some("json") => extract_json(&out.text).unwrap_or(Value::Null),
            Some("numbers") => json!(extract_numbers(&out.text)),
            Some("boxes") => match extract_json(&out.text) {
                Some(Value::Array(a)) => Value::Array(a),
                Some(Value::Object(o)) => o.get("objects").cloned().unwrap_or(json!([o])),
                _ => json!([]),
            },
            _ => Value::Null,
        };
        let done = parse != Some("json") || !parsed.is_null() || out.finish_reason == "cancelled";
        g = Some(out);
        if done {
            break;
        }
    }
    let g = g.expect("at least one attempt");
    let secs = started.elapsed().as_secs_f64();
    let (text, tool_calls, finish) = match tool_call_id {
        Some(tc) if g.ids.contains(&tc) => {
            let (content, calls) = split_tool_calls(ctx, &g.ids, tc);
            let finish = if calls.is_empty() { g.finish_reason } else { "tool_calls" };
            (content, calls, finish)
        }
        _ => (g.text.clone(), Vec::new(), g.finish_reason),
    };
    let mut out = json!({
        "text": text,
        "finish_reason": finish,
        "usage": { "prompt_tokens": g.prompt_tokens, "completion_tokens": g.ids.len(),
                   "total_tokens": g.prompt_tokens + g.ids.len() },
        "timing": { "seconds": secs, "tokens_per_second": if secs > 0.0 { g.ids.len() as f64 / secs } else { 0.0 } },
        "token_ids": if ctx.param_bool("return_token_ids").unwrap_or(false) { json!(g.ids) } else { Value::Null },
    });
    if !tool_calls.is_empty() {
        out["tool_calls"] = json!(tool_calls);
    }
    match parse {
        Some("json") => {
            out["json_valid"] = json!(!parsed.is_null());
            out["json"] = parsed;
        }
        Some("numbers") => out["values"] = parsed,
        Some("boxes") => out["objects"] = parsed,
        _ => {}
    }
    Ok(out)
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
    let (pcm, sr) = audio::decode_audio(&bytes)?;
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
                mask: text_mask(ctx, true),
                stop_ids: sids.to_vec(),
                stop_strings,
                stream_text: false,
                progress_every: 0,
                hold_after: None,
                tag: None,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_and_numbers() {
        assert_eq!(extract_json("Voici: ```json\n{\"a\": [1, 2]}\n``` fin"), Some(json!({ "a": [1, 2] })));
        assert_eq!(extract_json("bad [ then [3, 4]"), Some(json!([3, 4])));
        assert_eq!(extract_json("rien"), None);
        assert_eq!(extract_numbers("1, -2.5, 3e2 et 4."), vec![1.0, -2.5, 300.0, 4.0]);
        assert!(json_requested(&json!({ "response_format": { "type": "json_schema" } })));
        assert!(!json_requested(&json!({ "response_format": { "type": "text" } })));
    }
}
