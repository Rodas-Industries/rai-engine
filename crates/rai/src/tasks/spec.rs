//! Declarative task specs. Every built-in task is just one of these; models
//! (manifest `tasks`) and engines (config `tasks`) override any field or add
//! brand-new tasks without touching code.

use crate::model::Model;
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    /// Text out (chat, completion, vision/audio/3D understanding, STT).
    Generate,
    /// Media out through a codec (image/video/audio/3D generation and editing).
    Media,
    /// Pooled hidden states.
    Embed,
    /// Query/document relevance.
    Rerank,
    /// Pick among options.
    Decision,
    Tokenize,
    Detokenize,
    /// Raw next-token logits (debugging, parity tests).
    Logits,
    /// Media → features / codec tokens exactly as the engine computes them.
    Preprocess,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pooling {
    #[default]
    Mean,
    Last,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaLength {
    /// Exactly one item (image, mesh) or `frames` items (video).
    #[default]
    Fixed,
    /// `duration` seconds of audio.
    Duration,
    /// Until the end token or `max_seconds`.
    Variable,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskSpec {
    pub kind: TaskKind,
    #[serde(default)]
    pub description: String,
    /// Language-model component.
    #[serde(default = "default_lm")]
    pub lm: String,
    /// Encoder component per input modality (`image`, `video`, `audio`, `mesh`).
    #[serde(default)]
    pub encoders: BTreeMap<String, String>,
    /// Codec per media modality, used both for `{x_tokens}` inputs and outputs.
    #[serde(default)]
    pub codecs: BTreeMap<String, String>,
    /// Prompt template. `{field}` inserts a request string field (never parsed
    /// as special tokens), `{field?}` is optional, `{image}`/`{audio}`/... insert
    /// encoder embeddings, `{image_tokens}`/... insert codec tokens and
    /// `{messages}` renders a chat with the model's chat template.
    #[serde(default)]
    pub template: String,
    /// Media tasks: output modality.
    #[serde(default)]
    pub output: Option<String>,
    #[serde(default)]
    pub length: MediaLength,
    /// Special token ending variable-length media.
    #[serde(default)]
    pub end_token: Option<String>,
    /// Generate tasks: parse `<|t:..|>` timestamp tokens into segments.
    #[serde(default)]
    pub timestamps: bool,
    /// Embed / rerank head component (optional: falls back when missing).
    #[serde(default)]
    pub head: Option<String>,
    #[serde(default)]
    pub pooling: Pooling,
    /// Likelihood scoring (rerank fallback, decision): context + target templates.
    #[serde(default)]
    pub score_template: Option<String>,
    #[serde(default)]
    pub target_template: Option<String>,
    /// Extra stop strings.
    #[serde(default)]
    pub stop: Vec<String>,
    /// Default request parameters (sampling and task options).
    #[serde(default)]
    pub defaults: Value,
}

fn default_lm() -> String {
    "lm".into()
}

const ENC: &str = r#"{"image": "vision", "video": "vision", "audio": "audio_encoder", "mesh": "mesh_encoder"}"#;
const COD: &str = r#"{"image": "image_codec", "video": "image_codec", "audio": "audio_codec", "mesh": "mesh_codec"}"#;

const USER: &str = "<|im_start|>user\n";
const ASSIST: &str = "<|im_end|>\n<|im_start|>assistant\n";

/// The built-in tasks as JSON (so they merge with overrides field by field).
pub fn builtin_specs() -> BTreeMap<String, Value> {
    let enc: Value = serde_json::from_str(ENC).unwrap();
    let cod: Value = serde_json::from_str(COD).unwrap();
    let mut m = BTreeMap::new();
    let mut add = |name: &str, v: Value| {
        let mut v = v;
        let o = v.as_object_mut().unwrap();
        o.entry("encoders").or_insert(enc.clone());
        o.entry("codecs").or_insert(cod.clone());
        m.insert(name.to_string(), v);
    };
    let understand = |media: &str, default_prompt: &str, desc: &str| {
        json!({ "kind": "generate", "description": desc,
            "template": format!("{USER}{{{media}}}\n{{prompt}}{ASSIST}"),
            "defaults": { "prompt": default_prompt, "temperature": 0.2 } })
    };
    add(
        "chat",
        json!({ "kind": "generate", "description": "Multi-turn chat (text + image/video/audio/3D parts)", "template": "{messages}" }),
    );
    add("completion", json!({ "kind": "generate", "description": "Raw text completion", "template": "{prompt}" }));
    add("image_vision", understand("image", "Describe this image.", "Answer questions about an image"));
    add("video_vision", understand("video", "Describe this video.", "Answer questions about a video"));
    add("audio_understanding", understand("audio", "Describe this audio.", "Answer questions about audio"));
    add("mesh_vision", understand("mesh", "Describe this 3D object.", "Answer questions about a 3D object"));
    add(
        "transcription",
        json!({ "kind": "generate", "description": "Speech to text with timestamps",
        "template": "{audio}<|transcribe|>{language?}", "timestamps": true,
        "defaults": { "temperature": 0.0, "max_tokens": 448 } }),
    );
    add(
        "tts",
        json!({ "kind": "media", "description": "Text to speech", "output": "audio",
        "template": "<|tts|>{voice?}{text}<|audio_start|>", "length": "variable", "end_token": "<|audio_end|>",
        "defaults": { "max_seconds": 30.0, "temperature": 0.9, "top_k": 100 } }),
    );
    add(
        "music_generation",
        json!({ "kind": "media", "description": "Music from a prompt", "output": "audio",
        "template": "<|music|>{prompt}<|audio_start|>", "length": "duration",
        "defaults": { "duration": 10.0, "temperature": 1.0, "top_k": 250 } }),
    );
    add(
        "audio_edit",
        json!({ "kind": "media", "description": "Edit audio from an instruction", "output": "audio",
        "template": "{audio_tokens}<|edit|>{instruction}<|audio_start|>", "length": "variable", "end_token": "<|audio_end|>",
        "defaults": { "max_seconds": 30.0, "temperature": 0.9 } }),
    );
    add(
        "image_generation",
        json!({ "kind": "media", "description": "Text to image", "output": "image",
        "template": format!("{USER}{{prompt}}{ASSIST}<|image_start|>"),
        "defaults": { "n": 1, "temperature": 1.0, "top_k": 200 } }),
    );
    add(
        "image_edit",
        json!({ "kind": "media", "description": "Edit an image from an instruction", "output": "image",
        "template": format!("{USER}{{image_tokens}}<|edit|>{{instruction}}{ASSIST}<|image_start|>"),
        "defaults": { "n": 1, "temperature": 0.9, "top_k": 200 } }),
    );
    add(
        "video_generation",
        json!({ "kind": "media", "description": "Text to video", "output": "video",
        "template": format!("{USER}{{prompt}}{ASSIST}<|video_start|>"),
        "defaults": { "frames": 8, "fps": 8.0, "temperature": 1.0, "top_k": 200 } }),
    );
    add(
        "video_edit",
        json!({ "kind": "media", "description": "Edit a video from an instruction", "output": "video",
        "template": format!("{USER}{{video_tokens}}<|edit|>{{instruction}}{ASSIST}<|video_start|>"),
        "defaults": { "frames": 8, "fps": 8.0, "temperature": 0.9, "top_k": 200 } }),
    );
    add(
        "mesh_generation",
        json!({ "kind": "media", "description": "Text to 3D", "output": "mesh",
        "template": format!("{USER}{{prompt}}{ASSIST}<|mesh_start|>"),
        "defaults": { "temperature": 1.0, "top_k": 100, "threshold": 0.5 } }),
    );
    add(
        "mesh_edit",
        json!({ "kind": "media", "description": "Edit a 3D object from an instruction", "output": "mesh",
        "template": format!("{USER}{{mesh_tokens}}<|edit|>{{instruction}}{ASSIST}<|mesh_start|>"),
        "defaults": { "temperature": 0.9, "top_k": 100, "threshold": 0.5 } }),
    );
    add(
        "image_to_mesh",
        json!({ "kind": "media", "description": "Image to 3D", "output": "mesh",
        "template": format!("{USER}{{image}}{{prompt?}}{ASSIST}<|mesh_start|>"),
        "defaults": { "temperature": 0.9, "top_k": 100, "threshold": 0.5 } }),
    );
    add(
        "embeddings",
        json!({ "kind": "embed", "description": "Text embeddings", "template": "<|embed|>{input}",
        "head": "embed_head", "pooling": "mean", "defaults": { "normalize": true } }),
    );
    add(
        "rerank",
        json!({ "kind": "rerank", "description": "Rank documents by relevance to a query",
        "template": "<|rerank|>{query}<|sep|>{document}", "head": "rerank_head",
        "score_template": "Document: {document}\nQuery:", "target_template": " {query}" }),
    );
    add(
        "decision",
        json!({ "kind": "decision", "description": "Choose among options (zero-shot, likelihood based)",
        "template": "<|decision|>{prompt}\nAnswer:", "target_template": " {option}",
        "defaults": { "normalize": "mean" } }),
    );
    add("tokenize", json!({ "kind": "tokenize", "description": "Text → token ids" }));
    add("detokenize", json!({ "kind": "detokenize", "description": "Token ids → text" }));
    add("logits", json!({ "kind": "logits", "description": "Next-token logits for given ids" }));
    add("preprocess", json!({ "kind": "preprocess", "description": "Media → encoder features / codec tokens" }));
    m
}

/// Accepted alternative names.
pub fn canonical(task: &str) -> &str {
    match task {
        "chat_completions" | "chat.completions" | "chat_completion" => "chat",
        "completions" | "text_completion" => "completion",
        "embedding" | "embed" => "embeddings",
        "stt" | "speech_to_text" | "asr" => "transcription",
        "speech" | "text_to_speech" => "tts",
        "music" => "music_generation",
        "image" | "text_to_image" => "image_generation",
        "vision" => "image_vision",
        "video" | "text_to_video" => "video_generation",
        "3d_generation" | "text_to_3d" => "mesh_generation",
        "3d_edit" | "3d_edition" => "mesh_edit",
        "3d_vision" => "mesh_vision",
        "image_to_3d" => "image_to_mesh",
        "image_edition" => "image_edit",
        "video_edition" => "video_edit",
        "audio_edition" | "music_edit" => "audio_edit",
        "classify" | "classification" => "decision",
        other => other,
    }
}

pub fn resolve_specs(overrides: &BTreeMap<String, Value>) -> Result<BTreeMap<String, TaskSpec>> {
    let mut all = builtin_specs();
    for (name, over) in overrides {
        let name = canonical(name).to_string();
        match all.get_mut(&name) {
            Some(base) => crate::json::merge(base, over),
            None => {
                if over.get("kind").is_none() {
                    return Err(Error::model(format!("custom task '{name}' needs a 'kind'")));
                }
                let mut v = json!({ "encoders": serde_json::from_str::<Value>(ENC).unwrap(),
                                    "codecs": serde_json::from_str::<Value>(COD).unwrap() });
                crate::json::merge(&mut v, over);
                all.insert(name, v);
            }
        }
    }
    all.into_iter()
        .filter(|(_, v)| !v.get("disabled").and_then(Value::as_bool).unwrap_or(false))
        .map(|(k, v)| {
            let spec: TaskSpec =
                serde_json::from_value(v).map_err(|e| Error::model(format!("task '{k}' spec is invalid: {e}")))?;
            Ok((k, spec))
        })
        .collect()
}

impl TaskSpec {
    fn template_fields(&self) -> Vec<String> {
        let mut out = Vec::new();
        for t in [Some(&self.template), self.score_template.as_ref()].into_iter().flatten() {
            for seg in super::prompt::parse_template(t) {
                if let super::prompt::Seg::Field { name, .. } = seg {
                    out.push(name);
                }
            }
        }
        out
    }

    /// Components this spec needs that `model` lacks (empty = runnable).
    pub fn missing_components(&self, model: &Model) -> Vec<String> {
        let mut missing = Vec::new();
        let needs_lm = !matches!(self.kind, TaskKind::Tokenize | TaskKind::Detokenize | TaskKind::Preprocess);
        if needs_lm && !model.transformers.contains_key(&self.lm) {
            missing.push(self.lm.clone());
        }
        for f in self.template_fields() {
            let (modality, tokens) = match f.strip_suffix("_tokens") {
                Some(m) => (m.to_string(), true),
                None => (f.clone(), false),
            };
            if !["image", "video", "audio", "mesh"].contains(&modality.as_str()) {
                continue;
            }
            let table = if tokens { &self.codecs } else { &self.encoders };
            match table.get(&modality) {
                Some(c) if tokens && model.codecs.contains_key(c) => {}
                Some(c) if !tokens && model.transformers.contains_key(c) => {}
                Some(c) => missing.push(c.clone()),
                None => missing.push(format!("<{} for {modality}>", if tokens { "codec" } else { "encoder" })),
            }
        }
        if let Some(out) = &self.output {
            match self.codecs.get(out) {
                Some(c) if model.codecs.contains_key(c) => {}
                Some(c) => missing.push(c.clone()),
                None => missing.push(format!("<codec for {out}>")),
            }
        }
        missing
    }
}
