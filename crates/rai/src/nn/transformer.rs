//! Pre-norm transformer stack used for language models and encoders.
//!
//! Tensor names (prefix `p` = component name):
//! ```text
//! p.tok_embeddings.weight [vocab, dim]          (language models)
//! p.input_proj.weight     [dim, feature_dim]    (+ .bias)  (encoders)
//! p.pos_embed             [max_seq_len, dim]    (positional = learned)
//! p.layers.{i}.attn_norm.weight / .bias
//! p.layers.{i}.attn.wq.weight [q_dim, dim]  (+ .bias with qkv_bias)
//! p.layers.{i}.attn.wk.weight [kv_dim, dim]
//! p.layers.{i}.attn.wv.weight [kv_dim, dim]
//! p.layers.{i}.attn.wo.weight [dim, q_dim]
//! p.layers.{i}.ffn_norm.weight / .bias
//! p.layers.{i}.ffn.w1.weight [ffn, dim]  gate (+ .bias with mlp_bias)
//! p.layers.{i}.ffn.w3.weight [ffn, dim]  up (gated activations only)
//! p.layers.{i}.ffn.w2.weight [dim, ffn]  down
//! p.norm.weight / .bias
//! p.output.weight          [vocab, dim]   (unless tie_embeddings)
//! p.output_proj.weight     [output_dim, dim] (+ .bias) (encoders)
//! ```

use super::config::{Activation, NormKind, Positional, TransformerConfig};
use crate::ops;
use crate::tensor::{Mat, Tensor};
use crate::{Error, Result};
use std::collections::BTreeMap;

pub type TensorMap = BTreeMap<String, Tensor>;

pub fn take(map: &TensorMap, name: &str) -> Result<Tensor> {
    map.get(name).cloned().ok_or_else(|| Error::model(format!("missing tensor '{name}'")))
}

pub fn take_f32(map: &TensorMap, name: &str) -> Result<Vec<f32>> {
    Ok(take(map, name)?.to_f32_vec())
}

pub fn opt_f32(map: &TensorMap, name: &str) -> Option<Vec<f32>> {
    map.get(name).map(Tensor::to_f32_vec)
}

#[derive(Clone, Debug)]
pub struct Linear {
    pub w: Tensor,
    pub b: Option<Vec<f32>>,
}

impl Linear {
    pub fn load(map: &TensorMap, prefix: &str) -> Result<Self> {
        Ok(Linear { w: take(map, &format!("{prefix}.weight"))?, b: opt_f32(map, &format!("{prefix}.bias")) })
    }

    pub fn try_load(map: &TensorMap, prefix: &str) -> Result<Option<Self>> {
        if map.contains_key(&format!("{prefix}.weight")) { Ok(Some(Self::load(map, prefix)?)) } else { Ok(None) }
    }

    pub fn out_dim(&self) -> usize {
        self.w.rows()
    }
    pub fn in_dim(&self) -> usize {
        self.w.cols()
    }

    pub fn forward(&self, x: &Mat) -> Mat {
        let mut y = ops::matmul(x, &self.w);
        if let Some(b) = &self.b {
            ops::add_bias(&mut y, b);
        }
        y
    }
}

#[derive(Clone, Debug)]
pub struct Norm {
    pub kind: NormKind,
    pub w: Vec<f32>,
    pub b: Option<Vec<f32>>,
    pub eps: f32,
}

impl Norm {
    pub fn load(map: &TensorMap, prefix: &str, kind: NormKind, eps: f32) -> Result<Self> {
        Ok(Norm {
            kind,
            w: take_f32(map, &format!("{prefix}.weight"))?,
            b: opt_f32(map, &format!("{prefix}.bias")),
            eps,
        })
    }

    pub fn forward(&self, x: &Mat) -> Mat {
        match self.kind {
            NormKind::RmsNorm => ops::rmsnorm(x, &self.w, self.eps),
            NormKind::LayerNorm => ops::layernorm(x, &self.w, self.b.as_deref(), self.eps),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Block {
    pub attn_norm: Norm,
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    pub ffn_norm: Norm,
    pub w1: Linear,
    pub w2: Linear,
    pub w3: Option<Linear>,
}

/// What logits to compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Logits {
    None,
    Last,
    All,
}

pub struct ForwardOut {
    /// Final hidden states (after the final norm), `[n, dim]`.
    pub hidden: Mat,
    /// `[1, vocab]` for `Last`, `[n, vocab]` for `All`.
    pub logits: Option<Mat>,
}

/// Per-request key/value cache.
pub struct KvCache {
    pub len: usize,
    pub capacity: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    #[cfg(feature = "cuda")]
    pub(crate) gpu: Option<super::cuda::CudaKv>,
}

impl KvCache {
    pub fn remaining(&self) -> usize {
        self.capacity - self.len
    }
}

pub struct Transformer {
    pub name: String,
    pub cfg: TransformerConfig,
    pub tok_embeddings: Option<Tensor>,
    pub input_proj: Option<Linear>,
    pub pos_embed: Option<Vec<f32>>,
    pub blocks: Vec<Block>,
    pub norm: Norm,
    pub output: Option<Linear>,
    pub output_proj: Option<Linear>,
    /// Layers `[0, gpu_layers)` run on the GPU when present.
    #[cfg(feature = "cuda")]
    pub(crate) gpu: Option<super::cuda::CudaStack>,
}

impl Transformer {
    pub fn load(name: &str, cfg: TransformerConfig, map: &TensorMap) -> Result<Self> {
        cfg.validate(name)?;
        let p = name;
        let tok_embeddings =
            if cfg.vocab_size > 0 { Some(take(map, &format!("{p}.tok_embeddings.weight"))?) } else { None };
        if let Some(t) = &tok_embeddings {
            if t.rows() != cfg.vocab_size || t.cols() != cfg.dim {
                return Err(Error::model(format!("{p}.tok_embeddings has shape {:?}", t.shape)));
            }
        }
        let input_proj = if cfg.input.is_some() { Some(Linear::load(map, &format!("{p}.input_proj"))?) } else { None };
        let pos_embed = if cfg.positional == Positional::Learned {
            let t = take(map, &format!("{p}.pos_embed"))?;
            if t.cols() != cfg.dim || t.rows() < cfg.max_seq_len {
                return Err(Error::model(format!("{p}.pos_embed has shape {:?}", t.shape)));
            }
            Some(t.to_f32_vec())
        } else {
            None
        };
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let l = format!("{p}.layers.{i}");
            let b = Block {
                attn_norm: Norm::load(map, &format!("{l}.attn_norm"), cfg.norm, cfg.norm_eps)?,
                wq: Linear::load(map, &format!("{l}.attn.wq"))?,
                wk: Linear::load(map, &format!("{l}.attn.wk"))?,
                wv: Linear::load(map, &format!("{l}.attn.wv"))?,
                wo: Linear::load(map, &format!("{l}.attn.wo"))?,
                ffn_norm: Norm::load(map, &format!("{l}.ffn_norm"), cfg.norm, cfg.norm_eps)?,
                w1: Linear::load(map, &format!("{l}.ffn.w1"))?,
                w2: Linear::load(map, &format!("{l}.ffn.w2"))?,
                w3: if cfg.activation.gated() { Some(Linear::load(map, &format!("{l}.ffn.w3"))?) } else { None },
            };
            let shapes_ok = b.wq.out_dim() == cfg.q_dim()
                && b.wk.out_dim() == cfg.kv_dim()
                && b.wv.out_dim() == cfg.kv_dim()
                && b.wo.out_dim() == cfg.dim
                && b.w1.out_dim() == cfg.ffn_dim
                && b.w2.out_dim() == cfg.dim;
            if !shapes_ok {
                return Err(Error::model(format!("{l}: weight shapes do not match the config")));
            }
            blocks.push(b);
        }
        let norm = Norm::load(map, &format!("{p}.norm"), cfg.norm, cfg.norm_eps)?;
        let output = if cfg.vocab_size > 0 && !cfg.tie_embeddings {
            Some(Linear::load(map, &format!("{p}.output"))?)
        } else {
            None
        };
        let output_proj = Linear::try_load(map, &format!("{p}.output_proj"))?;
        Ok(Transformer {
            name: name.to_string(),
            cfg,
            tok_embeddings,
            input_proj,
            pos_embed,
            blocks,
            norm,
            output,
            output_proj,
            #[cfg(feature = "cuda")]
            gpu: None,
        })
    }

    /// Width of what this stack hands to the next component.
    pub fn out_dim(&self) -> usize {
        self.output_proj.as_ref().map_or(self.cfg.dim, Linear::out_dim)
    }

    pub fn gpu_layers(&self) -> usize {
        #[cfg(feature = "cuda")]
        {
            self.gpu.as_ref().map_or(0, |g| g.n_layers())
        }
        #[cfg(not(feature = "cuda"))]
        {
            0
        }
    }

    pub fn new_cache(&self, capacity: usize) -> Result<KvCache> {
        let capacity = capacity.min(self.cfg.max_seq_len).max(1);
        let kv = self.cfg.kv_dim();
        let first_cpu = self.gpu_layers();
        let k = (0..self.cfg.n_layers)
            .map(|i| if i >= first_cpu { vec![0f32; capacity * kv] } else { Vec::new() })
            .collect();
        let v = (0..self.cfg.n_layers)
            .map(|i| if i >= first_cpu { vec![0f32; capacity * kv] } else { Vec::new() })
            .collect();
        Ok(KvCache {
            len: 0,
            capacity,
            k,
            v,
            #[cfg(feature = "cuda")]
            gpu: match &self.gpu {
                Some(g) => Some(g.new_cache(capacity)?),
                None => None,
            },
        })
    }

    /// Token embeddings for `ids`.
    pub fn embed(&self, ids: &[u32]) -> Result<Mat> {
        let emb = self
            .tok_embeddings
            .as_ref()
            .ok_or_else(|| Error::model(format!("component '{}' has no token embeddings", self.name)))?;
        let d = self.cfg.dim;
        let mut out = Mat::zeros(ids.len(), d);
        for (r, &id) in ids.iter().enumerate() {
            if id as usize >= self.cfg.vocab_size {
                return Err(Error::request(format!("token id {id} out of vocabulary")));
            }
            emb.row_to_f32(id as usize, out.row_mut(r));
        }
        Ok(out)
    }

    fn block_forward(&self, i: usize, b: &Block, x: &mut Mat, cache: &mut KvCache) {
        let cfg = &self.cfg;
        let (hd, nh, nkv, kv_dim) = (cfg.head_dim(), cfg.n_heads, cfg.n_kv_heads(), cfg.kv_dim());
        let pos0 = cache.len;
        let n = x.rows;
        let a = b.attn_norm.forward(x);
        let mut q = b.wq.forward(&a);
        let mut k = b.wk.forward(&a);
        let v = b.wv.forward(&a);
        if cfg.positional == Positional::Rope {
            ops::rope(&mut q, nh, hd, pos0, cfg.rope_theta);
            ops::rope(&mut k, nkv, hd, pos0, cfg.rope_theta);
        }
        cache.k[i][pos0 * kv_dim..(pos0 + n) * kv_dim].copy_from_slice(&k.data);
        cache.v[i][pos0 * kv_dim..(pos0 + n) * kv_dim].copy_from_slice(&v.data);
        let att = ops::attention(&q, &cache.k[i], &cache.v[i], nh, nkv, hd, pos0, pos0 + n, cfg.causal);
        let o = b.wo.forward(&att);
        ops::add_inplace(x, &o);
        let m = b.ffn_norm.forward(x);
        let mut h = b.w1.forward(&m);
        match cfg.activation {
            Activation::SwiGlu | Activation::GeGlu => {
                let up = b.w3.as_ref().expect("gated ffn has w3").forward(&m);
                let f: fn(f32) -> f32 = if cfg.activation == Activation::SwiGlu { ops::silu } else { ops::gelu };
                for (g, u) in h.data.iter_mut().zip(&up.data) {
                    *g = f(*g) * u;
                }
            }
            Activation::Gelu => h.data.iter_mut().for_each(|v| *v = ops::gelu(*v)),
            Activation::Silu => h.data.iter_mut().for_each(|v| *v = ops::silu(*v)),
            Activation::Relu => h.data.iter_mut().for_each(|v| *v = v.max(0.0)),
        }
        let d = b.w2.forward(&h);
        ops::add_inplace(x, &d);
    }

    fn lm_head(&self, h: &Mat) -> Result<Mat> {
        match (&self.output, &self.tok_embeddings) {
            (Some(o), _) => Ok(o.forward(h)),
            (None, Some(e)) if self.cfg.tie_embeddings => Ok(ops::matmul(h, e)),
            _ => Err(Error::model(format!("component '{}' has no LM head", self.name))),
        }
    }

    /// Run `x` (`[n, dim]` input embeddings) through the stack, appending to `cache`.
    pub fn forward(&self, mut x: Mat, cache: &mut KvCache, logits: Logits) -> Result<ForwardOut> {
        let n = x.rows;
        if x.cols != self.cfg.dim {
            return Err(Error::model(format!("{}: input width {} != dim {}", self.name, x.cols, self.cfg.dim)));
        }
        if n == 0 {
            return Err(Error::request("empty input sequence"));
        }
        if n > cache.remaining() {
            return Err(Error::request(format!(
                "sequence too long: {} + {} tokens exceeds the context window of {}",
                cache.len, n, cache.capacity
            )));
        }
        let pos0 = cache.len;
        if let Some(pe) = &self.pos_embed {
            let d = self.cfg.dim;
            for t in 0..n {
                let row = &pe[(pos0 + t) * d..(pos0 + t + 1) * d];
                for (a, b) in x.row_mut(t).iter_mut().zip(row) {
                    *a += b;
                }
            }
        }
        #[cfg(feature = "cuda")]
        let mut head_done: Option<ForwardOut> = None;
        #[cfg(feature = "cuda")]
        let first_cpu = if let Some(g) = &self.gpu {
            let gcache = cache.gpu.as_mut().ok_or_else(|| Error::device("cache was created without GPU buffers"))?;
            let (h, out) = g.forward(x, gcache, pos0, logits)?;
            x = h;
            head_done = out;
            g.n_layers()
        } else {
            0
        };
        #[cfg(not(feature = "cuda"))]
        let first_cpu = 0;
        for (i, b) in self.blocks.iter().enumerate().skip(first_cpu) {
            self.block_forward(i, b, &mut x, cache);
        }
        cache.len += n;
        #[cfg(feature = "cuda")]
        if let Some(out) = head_done {
            return Ok(out);
        }
        let hidden = self.norm.forward(&x);
        let logits = match logits {
            Logits::None => None,
            Logits::Last => Some(self.lm_head(&hidden.slice_rows(n - 1, n))?),
            Logits::All => Some(self.lm_head(&hidden)?),
        };
        Ok(ForwardOut { hidden, logits })
    }

    /// Encoder path: raw features `[n, feature_dim]` → `[n, out_dim]`.
    pub fn encode(&self, features: &Mat) -> Result<Mat> {
        let proj = self
            .input_proj
            .as_ref()
            .ok_or_else(|| Error::model(format!("component '{}' is not an encoder", self.name)))?;
        if features.cols != proj.in_dim() {
            return Err(Error::request(format!(
                "{}: features are {} wide, encoder expects {}",
                self.name,
                features.cols,
                proj.in_dim()
            )));
        }
        let n = features.rows.min(self.cfg.max_seq_len);
        let x = proj.forward(&features.slice_rows(0, n));
        let mut cache = self.new_cache(n)?;
        let out = self.forward(x, &mut cache, Logits::None)?;
        Ok(match &self.output_proj {
            Some(p) => p.forward(&out.hidden),
            None => out.hidden,
        })
    }
}
