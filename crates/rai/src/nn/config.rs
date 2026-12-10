use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum NormKind {
    #[default]
    RmsNorm,
    LayerNorm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Activation {
    /// silu(w1 x) * (w3 x), then w2.
    #[default]
    SwiGlu,
    /// gelu(w1 x) * (w3 x), then w2.
    GeGlu,
    /// gelu(w1 x), then w2.
    Gelu,
    /// silu(w1 x), then w2.
    Silu,
    /// relu(w1 x), then w2.
    Relu,
}

impl Activation {
    pub fn gated(self) -> bool {
        matches!(self, Activation::SwiGlu | Activation::GeGlu)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Positional {
    #[default]
    Rope,
    Learned,
    None,
}

/// Input of a modality encoder: how raw media becomes a feature sequence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "modality", rename_all = "lowercase")]
pub enum EncoderInput {
    /// Square RGB/gray image, split in `patch × patch` patches.
    /// Videos are encoded frame by frame with the image encoder.
    Image { size: usize, patch: usize, channels: usize },
    /// Log-mel spectrogram; `stack` consecutive frames become one input vector.
    Audio { sample_rate: u32, n_mels: usize, n_fft: usize, hop: usize, stack: usize, max_seconds: f32 },
    /// Voxel grid of `grid³` occupancies split in `patch³` blocks.
    Mesh { grid: usize, patch: usize },
}

impl EncoderInput {
    /// Width of one input feature vector.
    pub fn feature_dim(&self) -> usize {
        match self {
            EncoderInput::Image { patch, channels, .. } => patch * patch * channels,
            EncoderInput::Audio { n_mels, stack, .. } => n_mels * stack,
            EncoderInput::Mesh { patch, .. } => patch * patch * patch,
        }
    }

    pub fn modality(&self) -> &'static str {
        match self {
            EncoderInput::Image { .. } => "image",
            EncoderInput::Audio { .. } => "audio",
            EncoderInput::Mesh { .. } => "mesh",
        }
    }
}

/// A transformer stack: decoder-only LM (`vocab_size > 0`, causal) or a
/// bidirectional encoder fed by `input` features and projected to `output_dim`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    #[serde(default)]
    pub n_kv_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub ffn_dim: usize,
    #[serde(default)]
    pub vocab_size: usize,
    pub max_seq_len: usize,
    #[serde(default)]
    pub norm: NormKind,
    #[serde(default = "default_eps")]
    pub norm_eps: f32,
    #[serde(default)]
    pub activation: Activation,
    #[serde(default)]
    pub positional: Positional,
    #[serde(default = "default_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_true")]
    pub causal: bool,
    #[serde(default)]
    pub tie_embeddings: bool,
    #[serde(default)]
    pub qkv_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    /// Encoders: what raw input they take.
    #[serde(default)]
    pub input: Option<EncoderInput>,
    /// Encoders: projection to the language model width.
    #[serde(default)]
    pub output_dim: Option<usize>,
}

fn default_eps() -> f32 {
    1e-5
}
fn default_theta() -> f32 {
    10_000.0
}
fn default_true() -> bool {
    true
}

impl TransformerConfig {
    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads.unwrap_or(self.n_heads)
    }
    pub fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(self.dim / self.n_heads)
    }
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim()
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads() * self.head_dim()
    }

    pub fn validate(&self, name: &str) -> crate::Result<()> {
        let bad = |m: &str| Err(crate::Error::model(format!("component '{name}': {m}")));
        if self.dim == 0 || self.n_layers == 0 || self.n_heads == 0 || self.ffn_dim == 0 {
            return bad("dim, n_layers, n_heads and ffn_dim must be > 0");
        }
        if self.n_heads % self.n_kv_heads() != 0 {
            return bad("n_heads must be a multiple of n_kv_heads");
        }
        if self.positional == Positional::Rope && self.head_dim() % 2 != 0 {
            return bad("rope needs an even head_dim");
        }
        if self.vocab_size == 0 && self.input.is_none() {
            return bad("a transformer needs either vocab_size (language model) or input (encoder)");
        }
        Ok(())
    }
}

/// Vector-quantized patch codec: turns media into discrete tokens that a
/// language model can generate, and back.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodecConfig {
    pub geometry: CodecGeometry,
    pub codebook_size: usize,
    pub code_dim: usize,
    /// Tokenizer range holding the codebook ids (defaults to the modality name).
    #[serde(default)]
    pub range: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "modality", rename_all = "lowercase")]
pub enum CodecGeometry {
    Image {
        size: usize,
        patch: usize,
        channels: usize,
    },
    Audio {
        sample_rate: u32,
        frame: usize,
    },
    Mesh {
        grid: usize,
        patch: usize,
    },
    /// Symbolic MIDI: no weights, one token per event (see `modality::midi`). The codebook size
    /// must be `midi::vocab_size(shift_steps)`.
    Midi {
        #[serde(default = "default_midi_step_ms")]
        step_ms: u32,
        #[serde(default = "default_midi_shift_steps")]
        shift_steps: u32,
    },
}

fn default_midi_step_ms() -> u32 {
    10
}
fn default_midi_shift_steps() -> u32 {
    100
}

impl CodecGeometry {
    pub fn modality(&self) -> &'static str {
        match self {
            CodecGeometry::Image { .. } => "image",
            CodecGeometry::Audio { .. } => "audio",
            CodecGeometry::Mesh { .. } => "mesh",
            CodecGeometry::Midi { .. } => "midi",
        }
    }
    /// Values per token.
    pub fn patch_dim(&self) -> usize {
        match self {
            CodecGeometry::Image { patch, channels, .. } => patch * patch * channels,
            CodecGeometry::Audio { frame, .. } => *frame,
            CodecGeometry::Mesh { patch, .. } => patch * patch * patch,
            CodecGeometry::Midi { .. } => 1,
        }
    }
    /// Tokens for one item (image / mesh), or per second for audio.
    pub fn tokens_per_item(&self) -> usize {
        match self {
            CodecGeometry::Image { size, patch, .. } => (size / patch) * (size / patch),
            CodecGeometry::Audio { sample_rate, frame } => (*sample_rate as usize).div_ceil(*frame),
            CodecGeometry::Mesh { grid, patch } => (grid / patch).pow(3),
            // About 4 events per note and 4 notes per second of typical music.
            CodecGeometry::Midi { .. } => 16,
        }
    }
}

/// Activation between the layers of an MLP head.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HeadActivation {
    #[default]
    Gelu,
    Relu,
    Silu,
    Tanh,
}

/// Head on hidden states: a linear layer, or an MLP when `hidden` is set.
/// Used for embeddings, rerank scores, classifiers, action/value/regression
/// outputs (custom tasks) and as *projectors* that turn a numeric vector into
/// `tokens` embedding rows for the LM (`out_dim = tokens × lm.dim`).
///
/// Tensors: linear → `p.weight [out, in]`, `p.bias [out]`; MLP →
/// `p.layers.{i}.weight` / `.bias` for `i in 0..=hidden.len()`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeadConfig {
    pub in_dim: usize,
    pub out_dim: usize,
    #[serde(default)]
    pub bias: bool,
    /// Hidden layer widths (empty = a single linear layer).
    #[serde(default)]
    pub hidden: Vec<usize>,
    #[serde(default)]
    pub activation: HeadActivation,
    /// Optional label names for classifier heads (`labels.len() == out_dim`).
    #[serde(default)]
    pub labels: Vec<String>,
}

impl HeadConfig {
    /// `(in, out)` of every layer.
    pub fn layer_dims(&self) -> Vec<(usize, usize)> {
        let mut dims = Vec::with_capacity(self.hidden.len() + 1);
        let mut prev = self.in_dim;
        for &h in &self.hidden {
            dims.push((prev, h));
            prev = h;
        }
        dims.push((prev, self.out_dim));
        dims
    }
}

/// Free-form component for hyper-custom models: named tensors (shapes
/// declared here, stored as `p.<tensor>`) and an arbitrary `config` object,
/// both handed to plugins (`kind = "plugin"` tasks).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CustomComponentConfig {
    #[serde(default)]
    pub tensors: std::collections::BTreeMap<String, Vec<usize>>,
    #[serde(default)]
    pub config: serde_json::Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ComponentConfig {
    Transformer(TransformerConfig),
    VqCodec(CodecConfig),
    Head(HeadConfig),
    Custom(CustomComponentConfig),
}
