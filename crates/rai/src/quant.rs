//! Quantized weights and activations.
//!
//! * **q4_k** weights: super-blocks of 256 values in 144 bytes (4.5 bits per weight), the layout of
//!   GGUF's `Q4_K`: f16 `d`, f16 `dmin`, 12 bytes of 6-bit sub-block scales and mins (8 sub-blocks
//!   of 32), then 128 bytes of 4-bit quants. Value = `d * scale[j] * q - dmin * min[j]`.
//! * **Activations** are quantized to int8 once per matrix product, so weight rows are multiplied
//!   with integer instructions (as llama.cpp does): blocks of 32 ([`XBlock`]) for q8_0 rows, blocks
//!   of 256 with sums of 16 ([`XBlockK`], llama.cpp's `q8_K`) for q4_k rows, whose sub-block sums
//!   are then accumulated in integers and converted to float once per super-block.
//!
//! The scalar functions here are the reference; `simd` has the AVX2 versions.

use crate::tensor::{Q8_BLOCK, Q8_BLOCK_BYTES};
use half::f16;

/// Values per q4_k super-block.
pub const QK_K: usize = 256;
/// Bytes per q4_k super-block.
pub const Q4K_BLOCK_BYTES: usize = 144;

/// 32 activations as int8 with their scale and `d * Σq` (used by the min term of q4_k).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct XBlock {
    pub d: f32,
    pub s: f32,
    pub qs: [i8; 32],
}

/// 256 activations as int8 with one scale and the sums of each 16.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XBlockK {
    pub d: f32,
    pub bsums: [i16; 16],
    pub qs: [i8; QK_K],
}

impl Default for XBlockK {
    fn default() -> Self {
        XBlockK { d: 0.0, bsums: [0; 16], qs: [0; QK_K] }
    }
}

/// Quantize one activation row (len a multiple of 256) into `out` (len / 256 blocks).
pub fn quantize_xk(x: &[f32], out: &mut [XBlockK]) {
    for (blk, o) in x.chunks_exact(QK_K).zip(out.iter_mut()) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for (q, v) in o.qs.iter_mut().zip(blk) {
            *q = (v * inv).round() as i8;
        }
        for (s, q) in o.bsums.iter_mut().zip(o.qs.chunks_exact(16)) {
            *s = q.iter().map(|&v| v as i16).sum();
        }
        o.d = d;
    }
}

/// Quantize one activation row (len a multiple of 32) into `out` (len / 32 blocks).
pub fn quantize_x(x: &[f32], out: &mut [XBlock]) {
    for (blk, o) in x.chunks_exact(Q8_BLOCK).zip(out.iter_mut()) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut sum = 0i32;
        for (q, v) in o.qs.iter_mut().zip(blk) {
            *q = (v * inv).round() as i8;
            sum += *q as i32;
        }
        o.d = d;
        o.s = d * sum as f32;
    }
}

/// 6-bit scale and min of sub-block `j` (GGUF `get_scale_min_k4`).
#[inline]
pub fn scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

#[inline]
fn f16_at(b: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([b[i], b[i + 1]]).to_f32()
}

/// Decode q4_k super-blocks into `out` (len = blocks × 256).
pub fn dequantize_q4k(w: &[u8], out: &mut [f32]) {
    for (blk, o) in w.chunks_exact(Q4K_BLOCK_BYTES).zip(out.chunks_exact_mut(QK_K)) {
        let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
        let (scales, qs) = (&blk[4..16], &blk[16..]);
        for g in 0..4 {
            let q = &qs[g * 32..g * 32 + 32];
            let (s0, m0) = scale_min(2 * g, scales);
            let (s1, m1) = scale_min(2 * g + 1, scales);
            let (d0, d1) = (d * s0 as f32, d * s1 as f32);
            let (n0, n1) = (dmin * m0 as f32, dmin * m1 as f32);
            for i in 0..32 {
                o[g * 64 + i] = d0 * (q[i] & 0xF) as f32 - n0;
                o[g * 64 + 32 + i] = d1 * (q[i] >> 4) as f32 - n1;
            }
        }
    }
}

/// Scale and min of 32 values on `nmax + 1` levels, minimizing the weighted squared error over a
/// few candidate scales (GGUF `make_qkx2_quants`). Returns `(scale, -min)`; `l` gets the levels.
fn fit_scale_min(x: &[f32], w: &[f32], nmax: i32, l: &mut [u8]) -> (f32, f32) {
    let (mut min, max) = x.iter().fold((x[0], x[0]), |(a, b), &v| (a.min(v), b.max(v)));
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        l.fill(0);
        return (0.0, -min);
    }
    let sum_w: f32 = w.iter().sum();
    let sum_x: f32 = x.iter().zip(w).map(|(x, w)| x * w).sum();
    let level = |v: f32, iscale: f32, min: f32| ((iscale * (v - min)).round() as i32).clamp(0, nmax);
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best = 0f32;
    for i in 0..x.len() {
        l[i] = level(x[i], iscale, min) as u8;
        let diff = scale * l[i] as f32 + min - x[i];
        best += w[i] * diff * diff;
    }
    let mut aux = [0u8; 32];
    for step in 0..=20 {
        iscale = (-1.0 + 0.1 * step as f32 + nmax as f32) / (max - min);
        let (mut sl, mut sl2, mut sxl) = (0f32, 0f32, 0f32);
        for i in 0..x.len() {
            let q = level(x[i], iscale, min);
            aux[i] = q as u8;
            let q = q as f32;
            sl += w[i] * q;
            sl2 += w[i] * q * q;
            sxl += w[i] * q * x[i];
        }
        let det = sum_w * sl2 - sl * sl;
        if det <= 0.0 {
            continue;
        }
        let mut this_scale = (sum_w * sxl - sum_x * sl) / det;
        let mut this_min = (sl2 * sum_x - sl * sxl) / det;
        if this_min > 0.0 {
            this_min = 0.0;
            this_scale = sxl / sl2;
        }
        let mut err = 0f32;
        for i in 0..x.len() {
            let diff = this_scale * aux[i] as f32 + this_min - x[i];
            err += w[i] * diff * diff;
        }
        if err < best {
            best = err;
            l[..x.len()].copy_from_slice(&aux[..x.len()]);
            scale = this_scale;
            min = this_min;
        }
    }
    (scale, -min)
}

/// Encode values (len a multiple of 256) as q4_k super-blocks.
pub fn quantize_q4k(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / QK_K * Q4K_BLOCK_BYTES);
    for x in data.chunks_exact(QK_K) {
        let mut l = [0u8; QK_K];
        let mut scales = [0f32; 8];
        let mut mins = [0f32; 8];
        let av = (x.iter().map(|v| v * v).sum::<f32>() / QK_K as f32).sqrt();
        for j in 0..8 {
            let xs = &x[32 * j..32 * j + 32];
            let w: Vec<f32> = xs.iter().map(|v| av + v.abs()).collect();
            (scales[j], mins[j]) = fit_scale_min(xs, &w, 15, &mut l[32 * j..32 * j + 32]);
        }
        let max_scale = scales.iter().fold(0f32, |m, &v| m.max(v));
        let max_min = mins.iter().fold(0f32, |m, &v| m.max(v));
        let inv_s = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
        let inv_m = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
        let mut packed = [0u8; 12];
        for j in 0..8 {
            let ls = ((inv_s * scales[j]).round() as i32).clamp(0, 63) as u8;
            let lm = ((inv_m * mins[j]).round() as i32).clamp(0, 63) as u8;
            if j < 4 {
                packed[j] = ls;
                packed[j + 4] = lm;
            } else {
                packed[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                packed[j - 4] |= (ls >> 4) << 6;
                packed[j] |= (lm >> 4) << 6;
            }
        }
        let d = f16::from_f32(max_scale / 63.0);
        let dmin = f16::from_f32(max_min / 63.0);
        // Levels again with the scales as stored.
        for j in 0..8 {
            let (s, m) = scale_min(j, &packed);
            let dj = d.to_f32() * s as f32;
            if dj == 0.0 {
                continue;
            }
            let dm = dmin.to_f32() * m as f32;
            for i in 0..32 {
                l[32 * j + i] = (((x[32 * j + i] + dm) / dj).round() as i32).clamp(0, 15) as u8;
            }
        }
        out.extend_from_slice(&d.to_le_bytes());
        out.extend_from_slice(&dmin.to_le_bytes());
        out.extend_from_slice(&packed);
        for g in 0..4 {
            for i in 0..32 {
                out.push(l[g * 64 + i] | (l[g * 64 + 32 + i] << 4));
            }
        }
    }
    out
}

// ------------------------------------------------------------------ scalar reference dot products

/// q8_0 row · quantized activations (same length).
pub fn dot_q8_0_x_scalar(w: &[u8], x: &[XBlock]) -> f32 {
    let mut total = 0f32;
    for (blk, xb) in w.chunks_exact(Q8_BLOCK_BYTES).zip(x) {
        let sum: i32 = blk[2..].iter().zip(&xb.qs).map(|(&q, &v)| (q as i8) as i32 * v as i32).sum();
        total += f16_at(blk, 0) * xb.d * sum as f32;
    }
    total
}

/// q4_k row · quantized activations (one [`XBlockK`] per super-block).
pub fn dot_q4k_xk_scalar(w: &[u8], x: &[XBlockK]) -> f32 {
    let mut total = 0f32;
    for (blk, xb) in w.chunks_exact(Q4K_BLOCK_BYTES).zip(x) {
        let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
        let (scales, qs) = (&blk[4..16], &blk[16..]);
        let (mut sum, mut mins) = (0i32, 0i32);
        for g in 0..4 {
            let q = &qs[g * 32..g * 32 + 32];
            let (xa, xh) = (&xb.qs[g * 64..g * 64 + 32], &xb.qs[g * 64 + 32..g * 64 + 64]);
            let lo: i32 = q.iter().zip(xa).map(|(&q, &v)| (q & 0xF) as i32 * v as i32).sum();
            let hi: i32 = q.iter().zip(xh).map(|(&q, &v)| (q >> 4) as i32 * v as i32).sum();
            let (s0, m0) = scale_min(2 * g, scales);
            let (s1, m1) = scale_min(2 * g + 1, scales);
            sum += s0 as i32 * lo + s1 as i32 * hi;
            let bs = |j: usize| xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32;
            mins += m0 as i32 * bs(2 * g) + m1 as i32 * bs(2 * g + 1);
        }
        total += xb.d * (d * sum as f32 - dmin * mins as f32);
    }
    total
}

/// q4_k row · f32 activations (decodes a super-block at a time).
pub fn dot_q4k_f32(w: &[u8], x: &[f32]) -> f32 {
    let mut buf = [0f32; QK_K];
    let mut total = 0f32;
    for (blk, xs) in w.chunks_exact(Q4K_BLOCK_BYTES).zip(x.chunks_exact(QK_K)) {
        dequantize_q4k(blk, &mut buf);
        total += crate::simd::dot_f32(&buf, xs);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vals(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).max(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s % 20001) as f32 / 10000.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn q4k_roundtrip_is_close() {
        let x = vals(4 * QK_K, 3);
        let q = quantize_q4k(&x);
        assert_eq!(q.len(), 4 * Q4K_BLOCK_BYTES);
        let mut back = vec![0f32; x.len()];
        dequantize_q4k(&q, &mut back);
        let rmse = (x.iter().zip(&back).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / x.len() as f32).sqrt();
        // 16 levels over [-1, 1]: a uniform step of ~0.13, so an RMS error well under 0.05.
        assert!(rmse < 0.045, "rmse {rmse}");
    }

    #[test]
    fn integer_dots_match_float_dots() {
        let (w, x) = (vals(2 * QK_K, 5), vals(2 * QK_K, 9));
        let mut xq = vec![XBlock::default(); x.len() / 32];
        quantize_x(&x, &mut xq);
        let mut xk = vec![XBlockK::default(); x.len() / QK_K];
        quantize_xk(&x, &mut xk);
        let q4 = quantize_q4k(&w);
        let mut wd = vec![0f32; w.len()];
        dequantize_q4k(&q4, &mut wd);
        let exact: f32 = wd.iter().zip(&x).map(|(a, b)| a * b).sum();
        let int = dot_q4k_xk_scalar(&q4, &xk);
        assert!((int - exact).abs() < 0.02 * exact.abs().max(1.0), "{int} vs {exact}");
        assert!((dot_q4k_f32(&q4, &x) - exact).abs() < 1e-3);
        let q8 = crate::tensor::encode_f32(&w, w.len(), crate::tensor::DType::Q8_0).unwrap();
        let exact8: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot_q8_0_x_scalar(&q8, &xq) - exact8).abs() < 0.02 * exact8.abs().max(1.0));
    }

    #[test]
    fn scales_pack_like_gguf() {
        // Every 6-bit scale/min pair survives the 12-byte packing.
        let x: Vec<f32> = (0..QK_K).map(|i| ((i / 32) as f32 + 1.0) * if i % 2 == 0 { 0.1 } else { -0.05 }).collect();
        let q = quantize_q4k(&x);
        let s: Vec<(u8, u8)> = (0..8).map(|j| scale_min(j, &q[4..16])).collect();
        assert!(s.windows(2).all(|p| p[1].0 >= p[0].0), "scales grow with the sub-block range: {s:?}");
        assert_eq!(s[7].0, 63);
    }
}
