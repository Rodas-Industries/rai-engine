//! Build models from a manifest with randomly initialized weights. Used by
//! tests, by `rai init`, and as the canonical list of tensor names/shapes
//! for every component kind (the training code mirrors it).

use crate::format::model_file::ModelWriter;
use crate::nn::{CodecConfig, CodecGeometry, ComponentConfig, EncoderInput, HeadConfig, Positional, TransformerConfig};
use crate::rng::Rng;
use crate::tensor::DType;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Init {
    Normal(f32),
    Ones,
    Zeros,
}

/// Every tensor a component needs: (name, shape, init).
pub fn component_tensors(name: &str, c: &ComponentConfig) -> Vec<(String, Vec<usize>, Init)> {
    let mut v = Vec::new();
    let p = name;
    match c {
        ComponentConfig::Transformer(t) => transformer_tensors(p, t, &mut v),
        ComponentConfig::VqCodec(cfg) if matches!(cfg.geometry, crate::nn::CodecGeometry::Midi { .. }) => {}
        ComponentConfig::VqCodec(cfg) => {
            let pd = cfg.geometry.patch_dim();
            v.push((format!("{p}.codebook"), vec![cfg.codebook_size, cfg.code_dim], Init::Normal(1.0)));
            v.push((format!("{p}.enc.weight"), vec![cfg.code_dim, pd], Init::Normal(1.0 / (pd as f32).sqrt())));
            v.push((format!("{p}.enc.bias"), vec![cfg.code_dim], Init::Zeros));
            v.push((
                format!("{p}.dec.weight"),
                vec![pd, cfg.code_dim],
                Init::Normal(1.0 / (cfg.code_dim as f32).sqrt()),
            ));
            v.push((format!("{p}.dec.bias"), vec![pd], Init::Zeros));
        }
        ComponentConfig::Head(h) => {
            let dims = h.layer_dims();
            let single = h.hidden.is_empty();
            for (i, (inp, out)) in dims.iter().enumerate() {
                let l = if single { p.to_string() } else { format!("{p}.layers.{i}") };
                v.push((format!("{l}.weight"), vec![*out, *inp], Init::Normal(0.02)));
                // Hidden layers always have a bias; the last layer follows `bias`.
                if h.bias || i + 1 < dims.len() {
                    v.push((format!("{l}.bias"), vec![*out], Init::Zeros));
                }
            }
        }
        ComponentConfig::Custom(c) => {
            for (t, shape) in &c.tensors {
                v.push((format!("{p}.{t}"), shape.clone(), Init::Normal(0.02)));
            }
        }
    }
    v
}

fn transformer_tensors(p: &str, t: &TransformerConfig, v: &mut Vec<(String, Vec<usize>, Init)>) {
    let std = 0.02;
    let d = t.dim;
    let ln_bias = t.norm == crate::nn::NormKind::LayerNorm;
    let norm = |v: &mut Vec<(String, Vec<usize>, Init)>, n: String| {
        v.push((format!("{n}.weight"), vec![d], Init::Ones));
        if ln_bias {
            v.push((format!("{n}.bias"), vec![d], Init::Zeros));
        }
    };
    if t.vocab_size > 0 {
        v.push((format!("{p}.tok_embeddings.weight"), vec![t.vocab_size, d], Init::Normal(std)));
    }
    if let Some(inp) = &t.input {
        v.push((format!("{p}.input_proj.weight"), vec![d, inp.feature_dim()], Init::Normal(std)));
        v.push((format!("{p}.input_proj.bias"), vec![d], Init::Zeros));
    }
    if t.positional == Positional::Learned {
        v.push((format!("{p}.pos_embed"), vec![t.max_seq_len, d], Init::Normal(std)));
    }
    let out_std = std / (2.0 * t.n_layers as f32).sqrt();
    for i in 0..t.n_layers {
        let l = format!("{p}.layers.{i}");
        norm(v, format!("{l}.attn_norm"));
        for (w, rows, cols, s) in [
            ("attn.wq", t.q_dim(), d, std),
            ("attn.wk", t.kv_dim(), d, std),
            ("attn.wv", t.kv_dim(), d, std),
            ("attn.wo", d, t.q_dim(), out_std),
        ] {
            v.push((format!("{l}.{w}.weight"), vec![rows, cols], Init::Normal(s)));
            if t.qkv_bias && w != "attn.wo" {
                v.push((format!("{l}.{w}.bias"), vec![rows], Init::Zeros));
            }
        }
        norm(v, format!("{l}.ffn_norm"));
        let mut ffn = vec![("ffn.w1", t.ffn_dim, d, std), ("ffn.w2", d, t.ffn_dim, out_std)];
        if t.activation.gated() {
            ffn.push(("ffn.w3", t.ffn_dim, d, std));
        }
        for (w, rows, cols, s) in ffn {
            v.push((format!("{l}.{w}.weight"), vec![rows, cols], Init::Normal(s)));
            if t.mlp_bias {
                v.push((format!("{l}.{w}.bias"), vec![rows], Init::Zeros));
            }
        }
    }
    norm(v, format!("{p}.norm"));
    if t.vocab_size > 0 && !t.tie_embeddings {
        v.push((format!("{p}.output.weight"), vec![t.vocab_size, d], Init::Normal(std)));
    }
    if let Some(od) = t.output_dim {
        v.push((format!("{p}.output_proj.weight"), vec![od, d], Init::Normal(std)));
        v.push((format!("{p}.output_proj.bias"), vec![od], Init::Zeros));
    }
}

/// Write a model with random weights. `manifest` must contain `components`;
/// a missing `tokenizer` gets a bytes-only tokenizer with default specials,
/// timestamp tokens and one token range per codec.
pub fn init_model(path: &Path, mut manifest: Value, seed: u64, dtype: DType) -> Result<Value> {
    let comps: BTreeMap<String, ComponentConfig> = serde_json::from_value(
        manifest.get("components").cloned().ok_or_else(|| Error::request("manifest needs 'components'"))?,
    )?;
    let mut tok = match manifest.get("tokenizer") {
        Some(t) if !t.is_null() => Tokenizer::from_json(t)?,
        _ => {
            let mut t = Tokenizer::bytes_only();
            t.add_range("timestamp", 1501, Some(0.02));
            t
        }
    };
    for c in comps.values() {
        if let ComponentConfig::VqCodec(cc) = c {
            let r = cc.range.clone().unwrap_or_else(|| cc.geometry.modality().to_string());
            tok.add_range(&r, cc.codebook_size as u32, None);
        }
    }
    let vocab = tok.vocab_size().div_ceil(64) * 64;
    let mut comps_fixed = BTreeMap::new();
    for (n, c) in comps {
        let c = match c {
            ComponentConfig::Transformer(mut t) if t.vocab_size > 0 || t.input.is_none() => {
                t.vocab_size = t.vocab_size.max(vocab);
                ComponentConfig::Transformer(t)
            }
            other => other,
        };
        comps_fixed.insert(n, c);
    }
    manifest["tokenizer"] = tok.to_json();
    manifest["components"] = serde_json::to_value(&comps_fixed)?;
    if manifest.get("name").is_none() {
        manifest["name"] = json!("random");
    }
    let mut w = ModelWriter::new(manifest.clone());
    let mut rng = Rng::new(seed);
    let mut count = 0usize;
    for (n, c) in &comps_fixed {
        for (tname, shape, init) in component_tensors(n, c) {
            let numel: usize = shape.iter().product();
            let data: Vec<f32> = match init {
                Init::Normal(s) => (0..numel).map(|_| rng.normal() * s).collect(),
                Init::Ones => vec![1.0; numel],
                Init::Zeros => vec![0.0; numel],
            };
            count += numel;
            let td =
                if shape.len() == 2 && tname.ends_with(".weight") && shape[1] % 32 == 0 { dtype } else { DType::F32 };
            w.add_f32(&tname, shape, &data, td)?;
        }
    }
    w.write(path)?;
    Ok(json!({ "path": path.display().to_string(), "parameters": count, "vocab_size": vocab }))
}

/// Ready-made manifests. `tiny-*` are for tests; `small-*` are reasonable
/// starting points for real training on one consumer GPU.
pub fn preset(name: &str) -> Result<Value> {
    let lm = |dim: usize, layers: usize, heads: usize, kv: usize, ffn: usize, ctx: usize| {
        ComponentConfig::Transformer(TransformerConfig {
            dim,
            n_layers: layers,
            n_heads: heads,
            n_kv_heads: Some(kv),
            head_dim: None,
            ffn_dim: ffn,
            vocab_size: 0,
            max_seq_len: ctx,
            norm: Default::default(),
            norm_eps: 1e-5,
            activation: Default::default(),
            positional: Positional::Rope,
            rope_theta: 10_000.0,
            causal: true,
            tie_embeddings: true,
            qkv_bias: false,
            mlp_bias: false,
            input: None,
            output_dim: None,
        })
    };
    let enc = |dim: usize, layers: usize, heads: usize, input: EncoderInput, ctx: usize, out: usize| {
        ComponentConfig::Transformer(TransformerConfig {
            dim,
            n_layers: layers,
            n_heads: heads,
            n_kv_heads: None,
            head_dim: None,
            ffn_dim: dim * 4,
            vocab_size: 0,
            max_seq_len: ctx,
            norm: crate::nn::NormKind::LayerNorm,
            norm_eps: 1e-5,
            activation: crate::nn::Activation::Gelu,
            positional: Positional::Learned,
            rope_theta: 10_000.0,
            causal: false,
            tie_embeddings: false,
            qkv_bias: true,
            mlp_bias: true,
            input: Some(input),
            output_dim: Some(out),
        })
    };
    let codec = |geometry: CodecGeometry, k: usize, d: usize| {
        ComponentConfig::VqCodec(CodecConfig { geometry, codebook_size: k, code_dim: d, range: None })
    };
    let head = |i: usize, o: usize| {
        ComponentConfig::Head(HeadConfig {
            in_dim: i,
            out_dim: o,
            bias: true,
            hidden: vec![],
            activation: Default::default(),
            labels: vec![],
        })
    };
    let omni = |d: usize,
                layers: usize,
                heads: usize,
                ctx: usize,
                enc_dim: usize,
                enc_layers: usize,
                img: usize,
                codebook: usize| {
        let mut c = BTreeMap::new();
        c.insert("lm".to_string(), lm(d, layers, heads, (heads / 2).max(1), d * 8 / 3 / 32 * 32 + 32, ctx));
        c.insert(
            "vision".into(),
            enc(enc_dim, enc_layers, 4, EncoderInput::Image { size: img, patch: img / 8, channels: 3 }, 64, d),
        );
        c.insert(
            "audio_encoder".into(),
            enc(
                enc_dim,
                enc_layers,
                4,
                EncoderInput::Audio {
                    sample_rate: 16_000,
                    n_mels: 80,
                    n_fft: 400,
                    hop: 160,
                    stack: 4,
                    max_seconds: 30.0,
                },
                760,
                d,
            ),
        );
        c.insert("mesh_encoder".into(), enc(enc_dim, enc_layers, 4, EncoderInput::Mesh { grid: 32, patch: 4 }, 512, d));
        c.insert(
            "image_codec".into(),
            codec(CodecGeometry::Image { size: img, patch: img / 8, channels: 3 }, codebook, 64),
        );
        c.insert("audio_codec".into(), codec(CodecGeometry::Audio { sample_rate: 16_000, frame: 320 }, codebook, 64));
        c.insert("mesh_codec".into(), codec(CodecGeometry::Mesh { grid: 32, patch: 4 }, codebook.min(1024), 32));
        c.insert(
            "midi_codec".into(),
            codec(
                CodecGeometry::Midi { step_ms: 10, shift_steps: 100 },
                crate::modality::midi::vocab_size(100) as usize,
                0,
            ),
        );
        c.insert("embed_head".into(), head(d, d.min(512)));
        c.insert("rerank_head".into(), head(d, 1));
        c
    };
    let comps = match name {
        "tiny-text" => {
            let mut c = BTreeMap::new();
            c.insert("lm".to_string(), lm(64, 2, 4, 2, 128, 512));
            c
        }
        "tiny-omni" => {
            let mut c = BTreeMap::new();
            c.insert("lm".to_string(), lm(64, 2, 4, 2, 128, 2048));
            c.insert("vision".into(), enc(32, 1, 2, EncoderInput::Image { size: 32, patch: 8, channels: 3 }, 16, 64));
            c.insert(
                "audio_encoder".into(),
                enc(
                    32,
                    1,
                    2,
                    EncoderInput::Audio {
                        sample_rate: 8_000,
                        n_mels: 16,
                        n_fft: 256,
                        hop: 160,
                        stack: 4,
                        max_seconds: 4.0,
                    },
                    64,
                    64,
                ),
            );
            c.insert("mesh_encoder".into(), enc(32, 1, 2, EncoderInput::Mesh { grid: 16, patch: 4 }, 64, 64));
            c.insert("image_codec".into(), codec(CodecGeometry::Image { size: 32, patch: 8, channels: 3 }, 64, 16));
            c.insert("audio_codec".into(), codec(CodecGeometry::Audio { sample_rate: 8_000, frame: 400 }, 64, 16));
            c.insert("mesh_codec".into(), codec(CodecGeometry::Mesh { grid: 16, patch: 4 }, 64, 16));
            c.insert(
                "midi_codec".into(),
                codec(
                    CodecGeometry::Midi { step_ms: 10, shift_steps: 100 },
                    crate::modality::midi::vocab_size(100) as usize,
                    0,
                ),
            );
            c.insert("embed_head".into(), head(64, 32));
            c.insert("rerank_head".into(), head(64, 1));
            c.insert(
                "ner_head".into(),
                ComponentConfig::Head(HeadConfig {
                    in_dim: 64,
                    out_dim: 5,
                    bias: true,
                    hidden: vec![],
                    activation: Default::default(),
                    labels: ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"].map(String::from).to_vec(),
                }),
            );
            c
        }
        "small-text" => {
            let mut c = BTreeMap::new();
            c.insert("lm".to_string(), lm(768, 12, 12, 4, 2048, 2048));
            c
        }
        "small-omni" => omni(768, 12, 12, 4096, 384, 6, 256, 8192),
        "base-omni" => omni(2048, 24, 16, 8192, 768, 12, 256, 16384),
        other => {
            return Err(Error::request(format!(
                "unknown preset '{other}' (tiny-text, tiny-omni, small-text, small-omni, base-omni)"
            )));
        }
    };
    Ok(json!({ "format": "rai-model", "name": name, "description": format!("{name} (randomly initialized)"),
        "components": serde_json::to_value(comps)? }))
}
