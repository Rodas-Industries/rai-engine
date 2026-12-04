//! Tensors: storage dtypes (f32, f16, bf16, q8_0, q4_k), zero-copy mmap-backed
//! weights, and the dense `Mat` used for activations.

use crate::{Error, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub use crate::quant::{Q4K_BLOCK_BYTES, QK_K};

/// Elements per Q8_0 block.
pub const Q8_BLOCK: usize = 32;
/// Bytes per Q8_0 block: one little-endian f16 scale + 32 signed bytes.
pub const Q8_BLOCK_BYTES: usize = 34;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    F32,
    F16,
    Bf16,
    /// Symmetric 8-bit blocks of 32 values with an f16 scale (rows must be a
    /// multiple of 32 wide).
    #[serde(rename = "q8_0")]
    Q8_0,
    /// 4.5 bits per weight: super-blocks of 256 values (GGUF `Q4_K` layout, see `quant`); rows
    /// must be a multiple of 256 wide.
    #[serde(rename = "q4_k")]
    Q4K,
}

impl DType {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "float32" => Ok(DType::F32),
            "f16" | "float16" | "half" => Ok(DType::F16),
            "bf16" | "bfloat16" => Ok(DType::Bf16),
            "q8_0" | "q8" | "int8" => Ok(DType::Q8_0),
            "q4_k" | "q4" | "int4" => Ok(DType::Q4K),
            other => Err(Error::format(format!("unknown dtype '{other}'"))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::Bf16 => "bf16",
            DType::Q8_0 => "q8_0",
            DType::Q4K => "q4_k",
        }
    }

    pub fn storage_bytes(self, numel: usize) -> usize {
        match self {
            DType::F32 => numel * 4,
            DType::F16 | DType::Bf16 => numel * 2,
            DType::Q8_0 => numel / Q8_BLOCK * Q8_BLOCK_BYTES,
            DType::Q4K => numel / QK_K * Q4K_BLOCK_BYTES,
        }
    }

    /// Values per storage block (rows must be a multiple of it wide).
    pub fn block(self) -> usize {
        match self {
            DType::Q8_0 => Q8_BLOCK,
            DType::Q4K => QK_K,
            _ => 1,
        }
    }

    /// Quantized to integers (multiplied through int8 activations).
    pub fn is_quantized(self) -> bool {
        matches!(self, DType::Q8_0 | DType::Q4K)
    }
}

/// Raw bytes of a tensor: owned (8-byte aligned) or borrowed from an mmap.
#[derive(Clone)]
pub enum Storage {
    Owned { buf: Arc<Vec<u64>>, len: usize },
    Mapped { map: Arc<Mmap>, offset: usize, len: usize },
}

impl Storage {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut buf = vec![0u64; bytes.len().div_ceil(8)];
        bytemuck::cast_slice_mut::<u64, u8>(&mut buf)[..bytes.len()].copy_from_slice(bytes);
        Storage::Owned { buf: Arc::new(buf), len: bytes.len() }
    }

    pub fn bytes(&self) -> &[u8] {
        match self {
            Storage::Owned { buf, len } => &bytemuck::cast_slice::<u64, u8>(buf)[..*len],
            Storage::Mapped { map, offset, len } => &map[*offset..*offset + *len],
        }
    }
}

#[derive(Clone)]
pub struct Tensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    storage: Storage,
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tensor({:?}, {:?})", self.dtype, self.shape)
    }
}

impl Tensor {
    pub fn new(dtype: DType, shape: Vec<usize>, storage: Storage) -> Result<Self> {
        let numel: usize = shape.iter().product();
        let cols = *shape.last().unwrap_or(&1);
        if dtype.block() > 1 && cols % dtype.block() != 0 {
            return Err(Error::format(format!("{} rows must be a multiple of {} wide", dtype.name(), dtype.block())));
        }
        let want = dtype.storage_bytes(numel);
        if storage.bytes().len() != want {
            return Err(Error::format(format!(
                "tensor {:?} {:?} needs {want} bytes, got {}",
                dtype,
                shape,
                storage.bytes().len()
            )));
        }
        Ok(Tensor { dtype, shape, storage })
    }

    pub fn from_f32(shape: Vec<usize>, data: &[f32]) -> Self {
        let numel: usize = shape.iter().product();
        assert_eq!(numel, data.len(), "shape/data mismatch");
        Tensor { dtype: DType::F32, shape, storage: Storage::from_bytes(bytemuck::cast_slice(data)) }
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Number of rows when seen as a 2-D matrix (product of all but the last dim).
    pub fn rows(&self) -> usize {
        if self.shape.len() <= 1 { 1 } else { self.shape[..self.shape.len() - 1].iter().product() }
    }

    /// Width of a row (last dim).
    pub fn cols(&self) -> usize {
        *self.shape.last().unwrap_or(&1)
    }

    pub fn bytes(&self) -> &[u8] {
        self.storage.bytes()
    }

    /// Zero-copy view of an f32 tensor.
    pub fn f32_slice(&self) -> Option<&[f32]> {
        if self.dtype != DType::F32 {
            return None;
        }
        bytemuck::try_cast_slice(self.bytes()).ok()
    }

    /// Storage bytes of row `r`.
    #[inline]
    pub fn row_bytes(&self, r: usize) -> &[u8] {
        let n = self.dtype.storage_bytes(self.cols());
        &self.bytes()[r * n..(r + 1) * n]
    }

    /// Row `r` · `x` (len == cols), read straight from the storage dtype (SIMD when available).
    #[inline]
    pub fn dot_row(&self, r: usize, x: &[f32]) -> f32 {
        let w = self.row_bytes(r);
        match self.dtype {
            DType::F32 => match bytemuck::try_cast_slice::<u8, f32>(w) {
                Ok(f) => crate::simd::dot_f32(f, x),
                Err(_) => {
                    let mut buf = vec![0f32; x.len()];
                    self.row_to_f32(r, &mut buf);
                    crate::simd::dot_f32(&buf, x)
                }
            },
            DType::F16 => crate::simd::dot_f16(w, x),
            DType::Bf16 => crate::simd::dot_bf16(w, x),
            DType::Q8_0 => crate::simd::dot_q8(w, x),
            DType::Q4K => crate::quant::dot_q4k_f32(w, x),
        }
    }

    /// Decode row `r` into `out` (len == cols), whatever the storage dtype.
    pub fn row_to_f32(&self, r: usize, out: &mut [f32]) {
        let cols = self.cols();
        debug_assert_eq!(out.len(), cols);
        let bytes = self.bytes();
        match self.dtype {
            DType::F32 => {
                let src = &bytes[r * cols * 4..(r + 1) * cols * 4];
                match bytemuck::try_cast_slice::<u8, f32>(src) {
                    Ok(s) => out.copy_from_slice(s),
                    Err(_) => {
                        for (o, c) in out.iter_mut().zip(src.chunks_exact(4)) {
                            *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        }
                    }
                }
            }
            DType::F16 => crate::simd::decode_f16(&bytes[r * cols * 2..(r + 1) * cols * 2], out),
            DType::Bf16 => {
                let src = &bytes[r * cols * 2..(r + 1) * cols * 2];
                for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                    *o = bf16::from_le_bytes([c[0], c[1]]).to_f32();
                }
            }
            DType::Q8_0 => {
                let blocks = cols / Q8_BLOCK;
                let src = &bytes[r * blocks * Q8_BLOCK_BYTES..(r + 1) * blocks * Q8_BLOCK_BYTES];
                for (b, blk) in src.chunks_exact(Q8_BLOCK_BYTES).enumerate() {
                    let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let dst = &mut out[b * Q8_BLOCK..(b + 1) * Q8_BLOCK];
                    for (o, &q) in dst.iter_mut().zip(&blk[2..]) {
                        *o = (q as i8) as f32 * scale;
                    }
                }
            }
            DType::Q4K => {
                let n = DType::Q4K.storage_bytes(cols);
                crate::quant::dequantize_q4k(&bytes[r * n..(r + 1) * n], out);
            }
        }
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        if let Some(s) = self.f32_slice() {
            return s.to_vec();
        }
        let cols = self.cols();
        let mut out = vec![0f32; self.numel()];
        for (r, chunk) in out.chunks_exact_mut(cols).enumerate() {
            self.row_to_f32(r, chunk);
        }
        out
    }

    /// Re-encode to another dtype (always produces an owned tensor).
    pub fn convert(&self, dtype: DType) -> Result<Tensor> {
        if dtype == self.dtype {
            return Ok(self.clone());
        }
        let data = self.to_f32_vec();
        let bytes = encode_f32(&data, self.cols(), dtype)?;
        Tensor::new(dtype, self.shape.clone(), Storage::from_bytes(&bytes))
    }
}

/// Encode f32 values into the byte layout of `dtype`.
pub fn encode_f32(data: &[f32], cols: usize, dtype: DType) -> Result<Vec<u8>> {
    Ok(match dtype {
        DType::F32 => bytemuck::cast_slice(data).to_vec(),
        DType::F16 => data.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect(),
        DType::Bf16 => data.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()).collect(),
        DType::Q8_0 => {
            if cols % Q8_BLOCK != 0 || data.len() % Q8_BLOCK != 0 {
                return Err(Error::format("q8_0 needs rows that are a multiple of 32 wide"));
            }
            par_encode(data, Q8_BLOCK, |part| {
                let mut out = Vec::with_capacity(part.len() / Q8_BLOCK * Q8_BLOCK_BYTES);
                for blk in part.chunks_exact(Q8_BLOCK) {
                    let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let scale = amax / 127.0;
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
                    for v in blk {
                        out.push(((v * inv).round().clamp(-127.0, 127.0) as i8) as u8);
                    }
                }
                out
            })
        }
        DType::Q4K => {
            if cols % QK_K != 0 || data.len() % QK_K != 0 {
                return Err(Error::format("q4_k needs rows that are a multiple of 256 wide"));
            }
            par_encode(data, QK_K, crate::quant::quantize_q4k)
        }
    })
}

/// Encode `data` in parallel pieces of whole blocks (quantizing is CPU-bound), then concatenate.
fn par_encode(data: &[f32], block: usize, f: impl Fn(&[f32]) -> Vec<u8> + Sync + Send) -> Vec<u8> {
    use rayon::prelude::*;
    let parts: Vec<Vec<u8>> = data.par_chunks(block * 256).map(&f).collect();
    parts.concat()
}

/// Dense row-major f32 matrix used for activations.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Mat { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(rows * cols, data.len(), "Mat shape mismatch");
        Mat { rows, cols, data }
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        &mut self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// Stack matrices with the same width.
    pub fn vstack(parts: &[Mat]) -> Mat {
        let cols = parts.first().map(|m| m.cols).unwrap_or(0);
        let mut data = Vec::with_capacity(parts.iter().map(|m| m.data.len()).sum());
        let mut rows = 0;
        for m in parts {
            assert_eq!(m.cols, cols, "vstack width mismatch");
            data.extend_from_slice(&m.data);
            rows += m.rows;
        }
        Mat { rows, cols, data }
    }

    pub fn slice_rows(&self, start: usize, end: usize) -> Mat {
        Mat { rows: end - start, cols: self.cols, data: self.data[start * self.cols..end * self.cols].to_vec() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_roundtrip_close() {
        let data: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 10.0).collect();
        let t = Tensor::from_f32(vec![2, 32], &data);
        let q = t.convert(DType::Q8_0).unwrap();
        let back = q.to_f32_vec();
        for (a, b) in data.iter().zip(&back) {
            assert!((a - b).abs() < 0.03, "{a} vs {b}");
        }
        let h = t.convert(DType::F16).unwrap().to_f32_vec();
        for (a, b) in data.iter().zip(&h) {
            assert!((a - b).abs() < 1e-2);
        }
    }
}
