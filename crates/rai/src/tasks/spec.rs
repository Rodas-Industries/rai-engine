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
    /// Labels for a text or media input: a classifier head, or zero-shot
    /// likelihood over `labels` (single- or multi-label).
    Classify,
    /// One label per token (NER, POS, …) merged into spans; needs a head.
    TokenClassify,
    /// Log-likelihood / perplexity of a text (anomaly detection, filtering).
    Score,
    /// Cosine similarity between embeddings.
    Similarity,
    /// Declarative multi-input / multi-output pipeline (`inputs`, `outputs`):
    /// game agents, robots, recommenders, anything "hyper custom".
    Custom,
    /// Code registered by the embedding application (`Engine::register_pipeline`
    /// in Rust, `rai_engine_register_pipeline` through the C ABI).
    Plugin,
}

/// Type of a named input of a `custom` task.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputType {
    /// Plain text (never parsed as special tokens).
    Text,
    /// Number or any JSON value, rendered as text.
    Number,
    Json,
    Image,
    Video,
    Audio,
    Mesh,
    /// Numeric vector projected into LM embeddings by a `projector` head
    /// (`out_dim = tokens × lm.dim`).
    Vector,
    /// Raw token ids.
    Tokens,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InputSpec {
    #[serde(rename = "type")]
    pub kind: InputType,
    /// Media: encoder component (default: the task's `encoders[modality]`).
    #[serde(default)]
    pub encoder: Option<String>,
    /// Media: feed codec tokens instead of encoder embeddings.
    #[serde(default)]
    pub as_tokens: bool,
    /// Media as tokens: codec component (default: the task's `codecs[modality]`).
    #[serde(default)]
    pub codec: Option<String>,
    /// Vector: head component mapping the vector to embedding rows.
    #[serde(default)]
    pub projector: Option<String>,
    #[serde(default)]
    pub optional: bool,
    #[serde(default)]
    pub default: Option<Value>,
    #[serde(default)]
    pub description: String,
}

/// Type of a named output of a `custom` task.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputType {
    /// Generated text.
    Text,
    /// Generated text parsed as JSON.
    Json,
    /// Generated text parsed as a list of numbers.
    Numbers,
    /// One label among `labels` (head logits, or zero-shot likelihood).
    Choice,
    /// Any subset of `labels` (head with sigmoid).
    Choices,
    /// Continuous values from a head (actions, regression, control).
    Vector,
    /// One scalar from a head (value, reward, rating).
    Score,
    /// Pooled hidden state (optionally through a head), L2-normalized.
    Embedding,
    /// Generated image / video / audio / mesh (needs `modality`).
    Media,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OutputSpec {
    #[serde(rename = "type")]
    pub kind: OutputType,
    #[serde(default)]
    pub labels: Vec<String>,
    /// Head component computing this output from the pooled hidden state.
    #[serde(default)]
    pub head: Option<String>,
    /// Template appended to the prompt for generated / zero-shot outputs.
    #[serde(default)]
    pub prefix: Option<String>,
    /// Vector / score post-processing: `none` | `tanh` | `sigmoid` | `softmax`.
    #[serde(default)]
    pub activation: Option<String>,
    /// Per-dimension (or broadcast) scale and offset applied after the activation.
    #[serde(default)]
    pub scale: Vec<f32>,
    #[serde(default)]
    pub offset: Vec<f32>,
    #[serde(default)]
    pub min: Option<f32>,
    #[serde(default)]
    pub max: Option<f32>,
    /// Choices: probability threshold (default 0.5).
    #[serde(default)]
    pub threshold: Option<f32>,
    /// Media outputs: `image` | `video` | `audio` | `mesh`.
    #[serde(default)]
    pub modality: Option<String>,
    #[serde(default)]
    pub pooling: Option<Pooling>,
    /// Output-specific defaults (sampling for generated outputs, `sample` for choices).
    #[serde(default)]
    pub defaults: Value,
    #[serde(default)]
    pub description: String,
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
    /// Classify: label set (a head's own labels win; requests may pass `labels`).
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default)]
    pub multi_label: bool,
    /// Generate: post-processing of the text: `json`, `numbers`, `boxes`.
    #[serde(default)]
    pub parse: Option<String>,
    /// Custom: typed named inputs (placeholders of the same name in `template`).
    #[serde(default)]
    pub inputs: BTreeMap<String, InputSpec>,
    /// Custom: named outputs, all computed from the rendered prompt.
    #[serde(default)]
    pub outputs: BTreeMap<String, OutputSpec>,
    /// Plugin: name of the registered pipeline (default: the task name).
    #[serde(default)]
    pub plugin: Option<String>,
    /// Free-form configuration handed to plugins.
    #[serde(default)]
    pub config: Value,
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

    // ---- text ----------------------------------------------------------------
    let chat_task = |desc: &str, body: &str, defaults: Value| json!({ "kind": "generate", "description": desc, "template": format!("{USER}{body}{ASSIST}"), "defaults": defaults });
    add(
        "translation",
        chat_task(
            "Translate text",
            "Translate the following text into {target_language}.\n\n{text}",
            json!({ "target_language": "English", "temperature": 0.2 }),
        ),
    );
    add(
        "summarization",
        chat_task(
            "Summarize text",
            "Summarize the following text.{instructions?}\n\n{text}",
            json!({ "temperature": 0.3, "max_tokens": 512 }),
        ),
    );
    add(
        "question_answering",
        chat_task(
            "Answer a question, optionally from a context",
            "{context?}\n\nQuestion: {question}",
            json!({ "temperature": 0.2 }),
        ),
    );
    add(
        "code_generation",
        chat_task(
            "Write code",
            "Write {language?} code for the following request. Answer with code only.\n\n{prompt}",
            json!({ "temperature": 0.2, "max_tokens": 1024 }),
        ),
    );
    let mut extraction = chat_task(
        "Extract structured data as JSON",
        "Extract the following information from the text and answer with JSON only.\nSchema: {schema}\n\nText:\n{text}",
        json!({ "temperature": 0.0, "json_retries": 2 }),
    );
    extraction["parse"] = json!("json");
    add("extraction", extraction);
    let mut forecasting = chat_task(
        "Forecast the next values of a numeric series",
        "Series: {series}\nPredict the next {horizon} values. Answer with numbers only, separated by commas.",
        json!({ "horizon": 5, "temperature": 0.0 }),
    );
    forecasting["parse"] = json!("numbers");
    add("forecasting", forecasting);
    add(
        "classification",
        json!({ "kind": "classify", "description": "Classify a text among labels (head or zero-shot)",
        "template": "<|decision|>{text}\nCategory:", "head": "classify_head", "pooling": "last" }),
    );
    add(
        "sentiment",
        json!({ "kind": "classify", "description": "Sentiment of a text",
        "template": "<|decision|>{text}\nSentiment:", "head": "sentiment_head", "pooling": "last",
        "labels": ["negative", "neutral", "positive"] }),
    );
    add(
        "ner",
        json!({ "kind": "token_classify", "description": "Named entities (token classification, BIO labels)",
        "template": "<|embed|>{text}", "head": "ner_head" }),
    );
    add(
        "perplexity",
        json!({ "kind": "score", "description": "Log-likelihood and perplexity of a text",
        "template": "{context?}", "target_template": "{text}" }),
    );
    add(
        "similarity",
        json!({ "kind": "similarity", "description": "Cosine similarity between texts",
        "template": "<|embed|>{input}", "head": "embed_head", "pooling": "mean" }),
    );

    // ---- vision / audio / 3D understanding ----------------------------------
    add("image_captioning", understand("image", "Describe this image in one sentence.", "Caption an image"));
    let mut ocr = understand(
        "image",
        "Transcribe all the text visible in this image, preserving line breaks.",
        "Read text in an image (OCR)",
    );
    ocr["defaults"]["temperature"] = json!(0.0);
    add("ocr", ocr);
    let mut det = understand(
        "image",
        "List every object in this image as JSON: [{\"label\": \"...\", \"box\": [x0, y0, x1, y1]}] with coordinates between 0 and 1.",
        "Detect objects (JSON boxes)",
    );
    det["parse"] = json!("boxes");
    det["defaults"]["temperature"] = json!(0.0);
    add("object_detection", det);
    add("video_captioning", understand("video", "Describe this video in one sentence.", "Caption a video"));
    add("audio_captioning", understand("audio", "Describe this sound in one sentence.", "Caption audio"));
    let classify_media = |m: &str, desc: &str| {
        json!({ "kind": "classify", "description": desc, "template": format!("{{{m}}}<|decision|>Category:"),
            "head": format!("{m}_classify_head"), "pooling": "last" })
    };
    add("image_classification", classify_media("image", "Classify an image among labels"));
    add("video_classification", classify_media("video", "Classify a video among labels"));
    add("audio_classification", classify_media("audio", "Classify audio among labels"));
    add("mesh_classification", classify_media("mesh", "Classify a 3D object among labels"));

    // ---- speech --------------------------------------------------------------
    add(
        "speech_translation",
        json!({ "kind": "generate", "description": "Speech in any language to text in another",
        "template": "{audio}<|transcribe|>Translate to {target_language}:", "timestamps": false,
        "defaults": { "target_language": "English", "temperature": 0.0, "max_tokens": 448 } }),
    );
    add(
        "speech_to_speech",
        json!({ "kind": "media", "description": "Speech to speech (translation or restyling)", "output": "audio",
        "template": "{audio_tokens}<|tts|>{target_language?}<|audio_start|>", "length": "variable", "end_token": "<|audio_end|>",
        "defaults": { "max_seconds": 30.0, "temperature": 0.8 } }),
    );
    add(
        "voice_conversion",
        json!({ "kind": "media", "description": "Change the voice of a recording", "output": "audio",
        "template": "{audio_tokens}<|edit|>voice: {voice}<|audio_start|>", "length": "variable", "end_token": "<|audio_end|>",
        "defaults": { "max_seconds": 30.0, "temperature": 0.8 } }),
    );

    // ---- image editing variants ---------------------------------------------
    add(
        "image_inpainting",
        json!({ "kind": "media", "description": "Fill a masked region of an image", "output": "image",
        "template": format!("{USER}{{image_tokens}}{{mask?}}<|edit|>Fill the masked area: {{instruction}}{ASSIST}<|image_start|>"),
        "inputs": { "mask": { "type": "image", "as_tokens": true, "optional": true,
                              "description": "white = area to repaint" } },
        "defaults": { "temperature": 0.9, "top_k": 200 } }),
    );
    add(
        "style_transfer",
        json!({ "kind": "media", "description": "Redraw an image in another style", "output": "image",
        "template": format!("{USER}{{image_tokens}}<|edit|>Style: {{style}}{ASSIST}<|image_start|>"),
        "defaults": { "temperature": 0.9, "top_k": 200 } }),
    );
    add(
        "image_variation",
        json!({ "kind": "media", "description": "A variation of an image", "output": "image",
        "template": format!("{USER}{{image_tokens}}<|edit|>variation{ASSIST}<|image_start|>"),
        "defaults": { "temperature": 1.0, "top_k": 200 } }),
    );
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
        "classify" | "text_classification" => "classification",
        "function_calling" | "tool_call" | "tool_calls" => "chat",
        "structured_output" | "json" | "information_extraction" => "extraction",
        "vqa" | "visual_question_answering" => "image_vision",
        "caption" | "captioning" => "image_captioning",
        "token_classification" | "named_entity_recognition" => "ner",
        "anomaly_detection" | "log_likelihood" => "perplexity",
        "semantic_similarity" | "sts" => "similarity",
        "speech_translation_to_text" | "audio_translation" => "speech_translation",
        "s2st" | "speech_to_speech_translation" => "speech_to_speech",
        "inpainting" => "image_inpainting",
        "time_series_forecasting" | "forecast" => "forecasting",
        "detection" => "object_detection",
        "qa" => "question_answering",
        "code" => "code_generation",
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
        let needs_lm =
            !matches!(self.kind, TaskKind::Tokenize | TaskKind::Detokenize | TaskKind::Preprocess | TaskKind::Plugin);
        if needs_lm && !model.transformers.contains_key(&self.lm) {
            missing.push(self.lm.clone());
        }
        for f in self.template_fields() {
            let (modality, tokens) = match f.strip_suffix("_tokens") {
                Some(m) => (m.to_string(), true),
                None => (f.clone(), false),
            };
            if !["image", "video", "audio", "mesh"].contains(&modality.as_str()) || self.inputs.contains_key(&f) {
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
        for (name, i) in &self.inputs {
            let modality = match i.kind {
                InputType::Image | InputType::Video | InputType::Audio | InputType::Mesh => {
                    serde_json::to_value(i.kind).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
                }
                InputType::Vector => {
                    match &i.projector {
                        Some(p) if model.heads.contains_key(p) => {}
                        Some(p) => missing.push(p.clone()),
                        None => missing.push(format!("<projector for input '{name}'>")),
                    }
                    continue;
                }
                _ => continue,
            };
            let comp = if i.as_tokens {
                i.codec.clone().or_else(|| self.codecs.get(&modality).cloned())
            } else {
                i.encoder.clone().or_else(|| self.encoders.get(&modality).cloned())
            };
            match comp {
                Some(c) if i.as_tokens && model.codecs.contains_key(&c) => {}
                Some(c) if !i.as_tokens && model.transformers.contains_key(&c) => {}
                Some(c) => missing.push(c),
                None => missing.push(format!("<component for input '{name}'>")),
            }
        }
        for o in self.outputs.values() {
            if let Some(h) = &o.head {
                if !model.heads.contains_key(h) {
                    missing.push(h.clone());
                }
            }
            if o.kind == OutputType::Media {
                let m = o.modality.clone().unwrap_or_default();
                match self.codecs.get(&m) {
                    Some(c) if model.codecs.contains_key(c) => {}
                    Some(c) => missing.push(c.clone()),
                    None => missing.push(format!("<codec for {m}>")),
                }
            }
        }
        if self.kind == TaskKind::TokenClassify {
            match &self.head {
                Some(h) if model.heads.contains_key(h) => {}
                Some(h) => missing.push(h.clone()),
                None => missing.push("<head>".into()),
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
