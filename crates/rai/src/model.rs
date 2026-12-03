//! A loaded model: manifest + tokenizer + named components (transformers,
//! codecs, heads) + resolved task specs.

use crate::device::{DeviceConfig, DeviceMode};
use crate::format::model_file::ModelFile;
use crate::modality::codec::VqCodec;
use crate::nn::Head;
use crate::nn::{ComponentConfig, Transformer};
use crate::tasks::spec::{TaskSpec, resolve_specs};
use crate::tensor::Tensor;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// How chat messages become a prompt.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ChatTemplate {
    /// Text placed once before the conversation.
    pub prefix: String,
    /// Per message; `{role}` and `{content}` are substituted.
    pub message: String,
    /// Appended after the last message to make the model answer.
    pub generation_prefix: String,
    /// System prompt used when the conversation has none (empty = none).
    pub default_system: String,
    /// Roles accepted in `messages`.
    pub roles: Vec<String>,
    pub stop: Vec<String>,
    /// Appended to the system message when a request has `tools`; `{tools}`
    /// becomes the JSON list of tools. Tool calls are `<|tool_call|>{json}`.
    pub tools_prompt: String,
    /// Appended to the system message in JSON mode (`response_format`); `{schema}` is optional.
    pub json_prompt: String,
}

impl Default for ChatTemplate {
    fn default() -> Self {
        ChatTemplate {
            prefix: String::new(),
            message: "<|im_start|>{role}\n{content}<|im_end|>\n".into(),
            generation_prefix: "<|im_start|>assistant\n".into(),
            default_system: String::new(),
            roles: vec!["system".into(), "user".into(), "assistant".into(), "tool".into()],
            stop: vec!["<|im_end|>".into(), "<|endoftext|>".into()],
            tools_prompt: "You can call tools. To call one, answer with <|tool_call|> followed by a JSON object \
                           {\"name\": \"...\", \"arguments\": {...}}; you may call several in a row. \
                           Available tools:\n{tools}"
                .into(),
            json_prompt: "Answer with a single valid JSON value and nothing else.{schema}".into(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    #[serde(default = "default_format")]
    pub format: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub license: String,
    pub tokenizer: Value,
    pub components: BTreeMap<String, ComponentConfig>,
    /// Task overrides / custom tasks (merged over the built-in specs).
    #[serde(default)]
    pub tasks: BTreeMap<String, Value>,
    #[serde(default)]
    pub chat_template: ChatTemplate,
    /// Model-wide default request parameters (sampling etc.).
    #[serde(default)]
    pub defaults: Value,
    #[serde(default)]
    pub metadata: Value,
}

fn default_format() -> String {
    "rai-model".into()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LoadOptions {
    /// Device placement for this model (defaults to the engine's).
    pub device: Option<DeviceConfig>,
    /// Memory-map the weights (fast load, shared page cache) instead of reading them.
    pub mmap: bool,
    /// Extra task overrides for this model only.
    pub tasks: BTreeMap<String, Value>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions { device: None, mmap: true, tasks: BTreeMap::new() }
    }
}

pub struct CustomComponent {
    pub config: Value,
    pub tensors: BTreeMap<String, Tensor>,
}

pub struct Model {
    pub name: String,
    pub path: PathBuf,
    pub manifest: Manifest,
    pub tokenizer: Tokenizer,
    pub transformers: BTreeMap<String, Transformer>,
    pub codecs: BTreeMap<String, VqCodec>,
    pub heads: BTreeMap<String, Head>,
    /// `kind = "custom"` components: their config and tensors (for plugins).
    pub customs: BTreeMap<String, CustomComponent>,
    pub tasks: BTreeMap<String, TaskSpec>,
    pub placement: Value,
}

impl Model {
    pub fn load(
        name: &str,
        path: &Path,
        opts: &LoadOptions,
        device: &DeviceConfig,
        engine_tasks: &BTreeMap<String, Value>,
    ) -> Result<Self> {
        let mf = ModelFile::open(path, opts.mmap)?;
        let manifest: Manifest = serde_json::from_value(mf.manifest.clone())
            .map_err(|e| Error::model(format!("invalid manifest in {}: {e}", path.display())))?;
        let tokenizer = Tokenizer::from_json(&manifest.tokenizer)?;
        let mut transformers = BTreeMap::new();
        let mut codecs = BTreeMap::new();
        let mut heads = BTreeMap::new();
        let mut customs = BTreeMap::new();
        for (cname, c) in &manifest.components {
            match c {
                ComponentConfig::Transformer(cfg) => {
                    if cfg.vocab_size > 0 && cfg.vocab_size < tokenizer.vocab_size() {
                        return Err(Error::model(format!(
                            "component '{cname}' has vocab_size {} but the tokenizer uses {} ids",
                            cfg.vocab_size,
                            tokenizer.vocab_size()
                        )));
                    }
                    transformers.insert(cname.clone(), Transformer::load(cname, cfg.clone(), &mf.tensors)?);
                }
                ComponentConfig::VqCodec(cfg) => {
                    let codec = VqCodec::load(cname, cfg.clone(), &mf.tensors)?;
                    let range = tokenizer.range(&codec.range_name()).ok_or_else(|| {
                        Error::model(format!("codec '{cname}' needs tokenizer range '{}'", codec.range_name()))
                    })?;
                    if range.len as usize != cfg.codebook_size {
                        return Err(Error::model(format!(
                            "codec '{cname}': codebook {} != token range {}",
                            cfg.codebook_size, range.len
                        )));
                    }
                    codecs.insert(cname.clone(), codec);
                }
                ComponentConfig::Head(cfg) => {
                    heads.insert(cname.clone(), Head::load(cname, cfg.clone(), &mf.tensors)?);
                }
                ComponentConfig::Custom(cfg) => {
                    let mut tensors = BTreeMap::new();
                    for (t, shape) in &cfg.tensors {
                        let full = format!("{cname}.{t}");
                        let tensor = mf
                            .tensors
                            .get(&full)
                            .cloned()
                            .ok_or_else(|| Error::model(format!("missing tensor '{full}'")))?;
                        if &tensor.shape != shape {
                            return Err(Error::model(format!(
                                "tensor '{full}' has shape {:?}, config says {shape:?}",
                                tensor.shape
                            )));
                        }
                        tensors.insert(t.clone(), tensor);
                    }
                    customs.insert(cname.clone(), CustomComponent { config: cfg.config.clone(), tensors });
                }
            }
        }
        let device = opts.device.clone().unwrap_or_else(|| device.clone());
        let placement = place(&mut transformers, &device)?;
        let mut overrides = manifest.tasks.clone();
        for (k, v) in engine_tasks.iter().chain(opts.tasks.iter()) {
            let slot = overrides.entry(k.clone()).or_insert_with(|| json!({}));
            crate::json::merge(slot, v);
        }
        let tasks = resolve_specs(&overrides)?;
        Ok(Model {
            name: name.to_string(),
            path: path.to_path_buf(),
            manifest,
            tokenizer,
            transformers,
            codecs,
            heads,
            customs,
            tasks,
            placement,
        })
    }

    pub fn transformer(&self, name: &str) -> Result<&Transformer> {
        self.transformers
            .get(name)
            .ok_or_else(|| Error::model(format!("model '{}' has no transformer component '{name}'", self.name)))
    }

    pub fn head(&self, name: &str) -> Result<&Head> {
        self.heads
            .get(name)
            .ok_or_else(|| Error::model(format!("model '{}' has no head component '{name}'", self.name)))
    }

    pub fn codec(&self, name: &str) -> Result<&VqCodec> {
        self.codecs
            .get(name)
            .ok_or_else(|| Error::model(format!("model '{}' has no codec component '{name}'", self.name)))
    }

    /// Tasks this model can actually run (all referenced components exist).
    pub fn supported_tasks(&self) -> Vec<String> {
        self.tasks.iter().filter(|(_, s)| s.missing_components(self).is_empty()).map(|(n, _)| n.clone()).collect()
    }

    pub fn info(&self) -> Value {
        let comps: BTreeMap<_, _> = self
            .manifest
            .components
            .iter()
            .map(|(k, v)| (k.clone(), serde_json::to_value(v).unwrap_or(Value::Null)))
            .collect();
        json!({
            "name": self.name,
            "model": self.manifest.name,
            "description": self.manifest.description,
            "version": self.manifest.version,
            "path": self.path.display().to_string(),
            "vocab_size": self.tokenizer.vocab_size(),
            "components": comps,
            "tasks": self.supported_tasks(),
            "placement": self.placement,
        })
    }
}

fn place(transformers: &mut BTreeMap<String, Transformer>, device: &DeviceConfig) -> Result<Value> {
    let mut out = serde_json::Map::new();
    let want_gpu = match device.mode {
        DeviceMode::Cpu => false,
        DeviceMode::Auto => crate::device::cuda_available(),
        DeviceMode::Gpu | DeviceMode::Hybrid => {
            if !crate::device::cuda_available() {
                if device.fallback_to_cpu {
                    out.insert("warning".into(), json!("GPU requested but unavailable (no CUDA device or engine built without the `cuda` feature); running on CPU"));
                    false
                } else {
                    return Err(Error::device(
                        "GPU requested but no CUDA device is available (build with --features cuda)",
                    ));
                }
            } else {
                true
            }
        }
    };
    for (name, t) in transformers.iter_mut() {
        let total = t.cfg.n_layers;
        let gpu_layers = if !want_gpu {
            0
        } else {
            #[cfg(feature = "cuda")]
            {
                let is_encoder = t.cfg.vocab_size == 0;
                if is_encoder && !device.encoders_on_gpu {
                    0
                } else {
                    let req = match device.mode {
                        DeviceMode::Hybrid if !is_encoder => device.gpu_layers,
                        DeviceMode::Gpu => Some(total),
                        _ => None,
                    };
                    t.attach_gpu(device.gpu, req, device.gpu_memory_fraction)?
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                0
            }
        };
        out.insert(
            name.clone(),
            json!({ "layers": total, "gpu_layers": gpu_layers, "cpu_layers": total - gpu_layers }),
        );
    }
    let _ = &transformers;
    Ok(Value::Object(out))
}
