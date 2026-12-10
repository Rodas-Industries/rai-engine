//! Template rendering: turns a task template + request into a sequence of
//! token ids and media embeddings.

use super::{
    RunCtx,
    spec::{InputSpec, InputType, TaskSpec},
};
use crate::modality;
use crate::model::Model;
use crate::tensor::Mat;
use crate::{Error, Result};
use serde_json::Value;

#[derive(Clone, Debug, PartialEq)]
pub enum Seg {
    Lit(String),
    Field { name: String, optional: bool },
}

/// `{name}` / `{name?}` placeholders; `{{` and `}}` are literal braces.
pub fn parse_template(t: &str) -> Vec<Seg> {
    let mut out = Vec::new();
    let mut lit = String::new();
    let mut chars = t.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                lit.push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                lit.push('}');
            }
            '{' => {
                let mut name = String::new();
                let mut closed = false;
                for d in chars.by_ref() {
                    if d == '}' {
                        closed = true;
                        break;
                    }
                    name.push(d);
                }
                let valid = closed
                    && !name.is_empty()
                    && name.trim_end_matches('?').chars().all(|c| c.is_alphanumeric() || c == '_');
                if valid {
                    if !lit.is_empty() {
                        out.push(Seg::Lit(std::mem::take(&mut lit)));
                    }
                    let optional = name.ends_with('?');
                    out.push(Seg::Field { name: name.trim_end_matches('?').to_string(), optional });
                } else {
                    lit.push('{');
                    lit.push_str(&name);
                    if closed {
                        lit.push('}');
                    }
                }
            }
            c => lit.push(c),
        }
    }
    if !lit.is_empty() {
        out.push(Seg::Lit(lit));
    }
    out
}

pub enum Piece {
    Tokens(Vec<u32>),
    Embeds(Mat),
}

#[derive(Default)]
pub struct Prompt {
    pub pieces: Vec<Piece>,
}

impl Prompt {
    pub fn push_ids(&mut self, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        if let Some(Piece::Tokens(t)) = self.pieces.last_mut() {
            t.extend_from_slice(ids);
        } else {
            self.pieces.push(Piece::Tokens(ids.to_vec()));
        }
    }

    pub fn push_text(&mut self, model: &Model, text: &str, allow_special: bool) {
        let ids = model.tokenizer.encode(text, allow_special);
        self.push_ids(&ids);
    }

    pub fn push_embeds(&mut self, m: Mat) {
        if m.rows > 0 {
            self.pieces.push(Piece::Embeds(m));
        }
    }

    pub fn len(&self) -> usize {
        self.pieces
            .iter()
            .map(|p| match p {
                Piece::Tokens(t) => t.len(),
                Piece::Embeds(m) => m.rows,
            })
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn token_ids(&self) -> Vec<u32> {
        self.pieces
            .iter()
            .flat_map(|p| match p {
                Piece::Tokens(t) => t.clone(),
                Piece::Embeds(_) => Vec::new(),
            })
            .collect()
    }

    /// Input embeddings for the LM.
    pub fn to_input(&self, lm: &crate::nn::Transformer) -> Result<Mat> {
        let mut parts = Vec::with_capacity(self.pieces.len());
        for p in &self.pieces {
            match p {
                Piece::Tokens(t) => parts.push(lm.embed(t)?),
                Piece::Embeds(m) => {
                    if m.cols != lm.cfg.dim {
                        return Err(Error::model(format!(
                            "media embeddings are {} wide but '{}' expects {} (set the encoder's output_dim)",
                            m.cols, lm.name, lm.cfg.dim
                        )));
                    }
                    parts.push(m.clone());
                }
            }
        }
        Ok(Mat::vstack(&parts))
    }
}

pub const MEDIA: [&str; 5] = ["image", "video", "audio", "mesh", "midi"];

fn wrap_tokens(modality: &str) -> (String, String) {
    (format!("<|{modality}_start|>"), format!("<|{modality}_end|>"))
}

/// Encoder embeddings of one media value, wrapped in its start/end tokens.
pub fn push_media_embeds(
    ctx: &RunCtx,
    spec: &TaskSpec,
    prompt: &mut Prompt,
    modality: &str,
    value: &Value,
) -> Result<()> {
    let enc_name =
        spec.encoders.get(modality).ok_or_else(|| Error::model(format!("task has no encoder for {modality}")))?;
    push_media_embeds_with(ctx, prompt, modality, enc_name, value)
}

/// Encoder embeddings through a specific encoder component.
pub fn push_media_embeds_with(
    ctx: &RunCtx,
    prompt: &mut Prompt,
    modality: &str,
    enc_name: &str,
    value: &Value,
) -> Result<()> {
    let model = ctx.model;
    let enc = model.transformer(enc_name)?;
    let input =
        enc.cfg.input.as_ref().ok_or_else(|| Error::model(format!("component '{enc_name}' is not an encoder")))?;
    let bytes = crate::json::decode_media(value, ctx.limits.max_media_bytes)?;
    let mut items = modality::encoder_features(input, modality, &bytes)?;
    if modality == "video" {
        let max = ctx.param_usize("max_frames").unwrap_or(16);
        if items.len() > max && max > 0 {
            let n = items.len();
            items = (0..max).map(|i| items[i * n / max].clone()).collect();
        }
    }
    let (start, end) = wrap_tokens(modality);
    prompt.push_text(model, &start, true);
    let frame = model.tokenizer.special("<|frame|>");
    for (i, feats) in items.iter().enumerate() {
        if i > 0 && modality == "video" {
            if let Some(f) = frame {
                prompt.push_ids(&[f]);
            }
        }
        prompt.push_embeds(enc.encode(feats)?);
    }
    prompt.push_text(model, &end, true);
    Ok(())
}

/// Codec tokens of one media value (as LM ids), wrapped in start/end tokens.
pub fn media_token_ids(ctx: &RunCtx, spec: &TaskSpec, modality: &str, value: &Value) -> Result<Vec<u32>> {
    let codec_name =
        spec.codecs.get(modality).ok_or_else(|| Error::model(format!("task has no codec for {modality}")))?;
    media_token_ids_with(ctx, modality, codec_name, value)
}

/// Codec tokens through a specific codec component.
pub fn media_token_ids_with(ctx: &RunCtx, modality: &str, codec_name: &str, value: &Value) -> Result<Vec<u32>> {
    let model = ctx.model;
    let codec = model.codec(codec_name)?;
    let range =
        model.tokenizer.range(&codec.range_name()).ok_or_else(|| Error::model("codec token range missing"))?.clone();
    let bytes = crate::json::decode_media(value, ctx.limits.max_media_bytes)?;
    let max_frames = ctx.param_usize("frames").unwrap_or(8);
    let items = modality::codec_patches(codec.geometry(), modality, &bytes, max_frames)?;
    let (start, end) = wrap_tokens(modality);
    let mut ids = model.tokenizer.encode(&start, true);
    for item in items {
        ids.extend(codec.encode(&item).into_iter().map(|c| c + range.start));
    }
    ids.extend(model.tokenizer.encode(&end, true));
    Ok(ids)
}

/// Render `template` against the request.
pub fn render(ctx: &RunCtx, spec: &TaskSpec, template: &str, req: &Value, prompt: &mut Prompt) -> Result<()> {
    let model = ctx.model;
    for seg in parse_template(template) {
        match seg {
            Seg::Lit(s) => prompt.push_text(model, &s, true),
            Seg::Field { name, optional } => {
                if name == "messages" {
                    super::generate::render_chat(ctx, spec, req, prompt)?;
                    continue;
                }
                if let Some(input) = spec.inputs.get(&name) {
                    render_input(ctx, spec, &name, input, optional, req, prompt)?;
                    continue;
                }
                let (modality, tokens) = match name.strip_suffix("_tokens") {
                    Some(m) if MEDIA.contains(&m) => (m, true),
                    _ => (name.as_str(), false),
                };
                if MEDIA.contains(&modality) {
                    match req.get(modality) {
                        Some(v) if !v.is_null() => {
                            if tokens {
                                let ids = media_token_ids(ctx, spec, modality, v)?;
                                prompt.push_ids(&ids);
                            } else {
                                push_media_embeds(ctx, spec, prompt, modality, v)?;
                            }
                        }
                        _ if optional => {}
                        _ => return Err(Error::request(format!("missing '{modality}' (base64 or data URL)"))),
                    }
                    continue;
                }
                match ctx.field(req, &name) {
                    Some(text) => prompt.push_text(model, &text, false),
                    None if optional => {}
                    None => return Err(Error::request(format!("missing field '{name}'"))),
                }
            }
        }
    }
    Ok(())
}

/// A typed input of a custom task (see [`InputSpec`]).
fn render_input(
    ctx: &RunCtx,
    spec: &TaskSpec,
    name: &str,
    input: &InputSpec,
    optional: bool,
    req: &Value,
    prompt: &mut Prompt,
) -> Result<()> {
    let model = ctx.model;
    let value = req
        .get(name)
        .filter(|v| !v.is_null())
        .or_else(|| ctx.params.get(name).filter(|v| !v.is_null()))
        .or(input.default.as_ref());
    let Some(value) = value else {
        if optional || input.optional {
            return Ok(());
        }
        return Err(Error::request(format!("missing input '{name}'")));
    };
    match input.kind {
        InputType::Text | InputType::Number | InputType::Json => {
            let text = match value {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            prompt.push_text(model, &text, false);
        }
        InputType::Image | InputType::Video | InputType::Audio | InputType::Mesh => {
            let modality = match input.kind {
                InputType::Image => "image",
                InputType::Video => "video",
                InputType::Audio => "audio",
                _ => "mesh",
            };
            if input.as_tokens {
                let codec = input
                    .codec
                    .as_ref()
                    .or_else(|| spec.codecs.get(modality))
                    .ok_or_else(|| Error::model(format!("input '{name}': no codec for {modality}")))?;
                let ids = media_token_ids_with(ctx, modality, codec, value)?;
                prompt.push_ids(&ids);
            } else {
                let enc = input
                    .encoder
                    .as_ref()
                    .or_else(|| spec.encoders.get(modality))
                    .ok_or_else(|| Error::model(format!("input '{name}': no encoder for {modality}")))?;
                push_media_embeds_with(ctx, prompt, modality, enc, value)?;
            }
        }
        InputType::Vector => {
            let proj_name =
                input.projector.as_ref().ok_or_else(|| Error::model(format!("input '{name}' needs a projector")))?;
            let head = model.head(proj_name)?;
            let v: Vec<f32> = serde_json::from_value(value.clone())
                .map_err(|_| Error::request(format!("input '{name}' must be an array of numbers")))?;
            let out = head.apply(&v)?;
            let dim = model.transformer(&spec.lm)?.cfg.dim;
            if out.len() % dim != 0 {
                return Err(Error::model(format!(
                    "projector '{proj_name}' outputs {} values, not a multiple of the LM width {dim}",
                    out.len()
                )));
            }
            prompt.push_embeds(Mat::from_vec(out.len() / dim, dim, out));
        }
        InputType::Tokens => {
            let ids: Vec<u32> = serde_json::from_value(value.clone())
                .map_err(|_| Error::request(format!("input '{name}' must be an array of token ids")))?;
            let vocab = model.tokenizer.vocab_size() as u32;
            if let Some(bad) = ids.iter().find(|&&i| i >= vocab) {
                return Err(Error::request(format!("input '{name}': token id {bad} out of vocabulary")));
            }
            prompt.push_ids(&ids);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses() {
        let s = parse_template("a {x} {y?} {{lit}} {bad space}");
        assert_eq!(
            s,
            vec![
                Seg::Lit("a ".into()),
                Seg::Field { name: "x".into(), optional: false },
                Seg::Lit(" ".into()),
                Seg::Field { name: "y".into(), optional: true },
                Seg::Lit(" {lit} {bad space}".into()),
            ]
        );
    }
}
