//! Vector-quantized patch codec.
//!
//! Tensors (prefix = component name): `codebook [K, D]`, `enc.weight [D, P]`
//! (+ `enc.bias`), `dec.weight [P, D]` (+ `dec.bias`), where `P` is the patch
//! width. Encoding projects patches and picks the nearest code; decoding maps
//! codes back to patch values. Train it as a VQ-VAE (see rodasai training).

use crate::nn::transformer::{Linear, TensorMap, take};
use crate::nn::{CodecConfig, CodecGeometry};
use crate::ops;
use crate::tensor::{Mat, Tensor};
use crate::{Error, Result};

pub struct VqCodec {
    pub name: String,
    pub cfg: CodecConfig,
    codebook: Tensor,
    norms: Vec<f32>,
    enc: Linear,
    dec: Linear,
}

impl VqCodec {
    pub fn load(name: &str, cfg: CodecConfig, map: &TensorMap) -> Result<Self> {
        let codebook = take(map, &format!("{name}.codebook"))?;
        if codebook.rows() != cfg.codebook_size || codebook.cols() != cfg.code_dim {
            return Err(Error::model(format!("{name}.codebook has shape {:?}", codebook.shape)));
        }
        let enc = Linear::load(map, &format!("{name}.enc"))?;
        let dec = Linear::load(map, &format!("{name}.dec"))?;
        let p = cfg.geometry.patch_dim();
        if enc.in_dim() != p || enc.out_dim() != cfg.code_dim || dec.in_dim() != cfg.code_dim || dec.out_dim() != p {
            return Err(Error::model(format!("{name}: enc/dec shapes do not match patch_dim {p}")));
        }
        let cb = codebook.to_f32_vec();
        let norms = cb.chunks_exact(cfg.code_dim).map(|c| ops::dot(c, c)).collect();
        Ok(VqCodec { name: name.to_string(), cfg, codebook, norms, enc, dec })
    }

    pub fn geometry(&self) -> &CodecGeometry {
        &self.cfg.geometry
    }

    pub fn range_name(&self) -> String {
        self.cfg.range.clone().unwrap_or_else(|| self.cfg.geometry.modality().to_string())
    }

    /// Patches `[N, P]` → code indices.
    pub fn encode(&self, patches: &Mat) -> Vec<u32> {
        let z = self.enc.forward(patches);
        // argmin ||z - c||² = argmax (2 z·c - ||c||²)
        let sims = ops::matmul(&z, &self.codebook);
        (0..sims.rows)
            .map(|r| {
                let row = sims.row(r);
                let mut best = (f32::NEG_INFINITY, 0u32);
                for (k, s) in row.iter().enumerate() {
                    let score = 2.0 * s - self.norms[k];
                    if score > best.0 {
                        best = (score, k as u32);
                    }
                }
                best.1
            })
            .collect()
    }

    /// Code indices → patches `[N, P]`.
    pub fn decode(&self, codes: &[u32]) -> Result<Mat> {
        let d = self.cfg.code_dim;
        let mut z = Mat::zeros(codes.len(), d);
        for (r, &c) in codes.iter().enumerate() {
            if c as usize >= self.cfg.codebook_size {
                return Err(Error::model(format!("code {c} outside codebook")));
            }
            self.codebook.row_to_f32(c as usize, z.row_mut(r));
        }
        Ok(self.dec.forward(&z))
    }
}
