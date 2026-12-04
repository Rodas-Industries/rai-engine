//! SIMD kernels picked at run time: AVX2 + FMA + F16C on x86-64 CPUs that have them (any build,
//! no `target-cpu=native` needed), portable scalar code elsewhere. Weight rows are read straight
//! from their storage bytes (f16, bf16, q8_0), so no row is decoded into a buffer first.

use crate::tensor::{Q8_BLOCK, Q8_BLOCK_BYTES};
use half::{bf16, f16};

#[cfg(target_arch = "x86_64")]
fn fast() -> bool {
    use std::sync::OnceLock;
    static FAST: OnceLock<bool> = OnceLock::new();
    *FAST.get_or_init(|| {
        std::env::var_os("RAI_NO_SIMD").is_none()
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    })
}

/// Whether the AVX2/FMA/F16C kernels are in use (shown by `rai info`).
pub fn active() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        fast()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ------------------------------------------------------------------ scalar reference kernels

fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let mut ca = a.chunks_exact(16);
    let mut cb = b.chunks_exact(16);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        s += x * y;
    }
    s
}

fn dot_f16_scalar(w: &[u8], x: &[f32]) -> f32 {
    w.chunks_exact(2).zip(x).map(|(c, xi)| f16::from_le_bytes([c[0], c[1]]).to_f32() * xi).sum()
}

fn dot_bf16_scalar(w: &[u8], x: &[f32]) -> f32 {
    w.chunks_exact(2).zip(x).map(|(c, xi)| bf16::from_le_bytes([c[0], c[1]]).to_f32() * xi).sum()
}

fn dot_q8_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut s = 0f32;
    for (blk, xs) in w.chunks_exact(Q8_BLOCK_BYTES).zip(x.chunks_exact(Q8_BLOCK)) {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let mut b = 0f32;
        for (&q, xi) in blk[2..].iter().zip(xs) {
            b += (q as i8) as f32 * xi;
        }
        s += d * b;
    }
    s
}

fn decode_f16_scalar(w: &[u8], out: &mut [f32]) {
    for (o, c) in out.iter_mut().zip(w.chunks_exact(2)) {
        *o = f16::from_le_bytes([c[0], c[1]]).to_f32();
    }
}

// ------------------------------------------------------------------ AVX2 + FMA + F16C

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        // SAFETY: every load reads 8 floats at i < n - 7 (or 31) of both slices.
        unsafe {
            while i + 32 <= n {
                for (k, a_k) in acc.iter_mut().enumerate() {
                    *a_k =
                        _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8 * k)), _mm256_loadu_ps(pb.add(i + 8 * k)), *a_k);
                }
                i += 32;
            }
            while i + 8 <= n {
                acc[0] = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc[0]);
                i += 8;
            }
            let mut s = hsum(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])));
            while i < n {
                s += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            s
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16(w: &[u8], x: &[f32]) -> f32 {
        let n = (w.len() / 2).min(x.len());
        let (pw, px) = (w.as_ptr(), x.as_ptr());
        let mut acc = [_mm256_setzero_ps(); 2];
        let mut i = 0;
        // SAFETY: 8 halves (16 bytes) of `w` and 8 floats of `x` from i, with i + 8 <= n.
        unsafe {
            while i + 16 <= n {
                for (k, a_k) in acc.iter_mut().enumerate() {
                    let h = _mm_loadu_si128(pw.add(2 * (i + 8 * k)) as *const __m128i);
                    *a_k = _mm256_fmadd_ps(_mm256_cvtph_ps(h), _mm256_loadu_ps(px.add(i + 8 * k)), *a_k);
                }
                i += 16;
            }
            while i + 8 <= n {
                let h = _mm_loadu_si128(pw.add(2 * i) as *const __m128i);
                acc[0] = _mm256_fmadd_ps(_mm256_cvtph_ps(h), _mm256_loadu_ps(px.add(i)), acc[0]);
                i += 8;
            }
            let mut s = hsum(_mm256_add_ps(acc[0], acc[1]));
            s += dot_f16_scalar(&w[2 * i..2 * n], &x[i..n]);
            s
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_bf16(w: &[u8], x: &[f32]) -> f32 {
        let n = (w.len() / 2).min(x.len());
        let (pw, px) = (w.as_ptr(), x.as_ptr());
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        // SAFETY: as in dot_f16.
        unsafe {
            while i + 8 <= n {
                let h = _mm_loadu_si128(pw.add(2 * i) as *const __m128i);
                let f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
                acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(px.add(i)), acc);
                i += 8;
            }
            hsum(acc) + dot_bf16_scalar(&w[2 * i..2 * n], &x[i..n])
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8(w: &[u8], x: &[f32]) -> f32 {
        let blocks = (w.len() / Q8_BLOCK_BYTES).min(x.len() / Q8_BLOCK);
        let mut total = _mm256_setzero_ps();
        // SAFETY: block b covers w[34b..34b+34] and x[32b..32b+32], both in bounds.
        unsafe {
            for b in 0..blocks {
                let blk = w.as_ptr().add(b * Q8_BLOCK_BYTES);
                let d = _mm256_set1_ps(f16::from_bits(u16::from_le_bytes([*blk, *blk.add(1)])).to_f32());
                let q = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let px = x.as_ptr().add(b * Q8_BLOCK);
                let lo = _mm256_castsi256_si128(q);
                let hi = _mm256_extracti128_si256(q, 1);
                let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
                let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
                let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
                let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
                let mut s = _mm256_mul_ps(q0, _mm256_loadu_ps(px));
                s = _mm256_fmadd_ps(q1, _mm256_loadu_ps(px.add(8)), s);
                s = _mm256_fmadd_ps(q2, _mm256_loadu_ps(px.add(16)), s);
                s = _mm256_fmadd_ps(q3, _mm256_loadu_ps(px.add(24)), s);
                total = _mm256_fmadd_ps(d, s, total);
            }
            hsum(total)
        }
    }

    #[target_feature(enable = "avx2,f16c")]
    pub unsafe fn decode_f16(w: &[u8], out: &mut [f32]) {
        let n = (w.len() / 2).min(out.len());
        let mut i = 0;
        // SAFETY: 8 halves read and 8 floats written from i, i + 8 <= n.
        unsafe {
            while i + 8 <= n {
                let h = _mm_loadu_si128(w.as_ptr().add(2 * i) as *const __m128i);
                _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_cvtph_ps(h));
                i += 8;
            }
        }
        decode_f16_scalar(&w[2 * i..2 * n], &mut out[i..n]);
    }

    /// One weight row against four activation rows: the row is loaded once for the four.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot4_f32(w: &[f32], x: [&[f32]; 4]) -> [f32; 4] {
        let n = x.iter().fold(w.len(), |m, r| m.min(r.len()));
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        // SAFETY: 8 floats of w and of each x row from i, i + 8 <= n.
        unsafe {
            while i + 8 <= n {
                let wv = _mm256_loadu_ps(w.as_ptr().add(i));
                for k in 0..4 {
                    acc[k] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x[k].as_ptr().add(i)), acc[k]);
                }
                i += 8;
            }
            let mut out = [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])];
            for k in 0..4 {
                for j in i..n {
                    out[k] += w[j] * x[k][j];
                }
            }
            out
        }
    }
}

// ------------------------------------------------------------------ dispatch

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if fast() {
        // SAFETY: the CPU supports AVX2 and FMA (checked once in `fast`).
        return unsafe { avx2::dot_f32(a, b) };
    }
    let n = a.len().min(b.len());
    dot_f32_scalar(&a[..n], &b[..n])
}

/// `w` (little-endian f16 bytes) · `x`.
#[inline]
pub fn dot_f16(w: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if fast() {
        // SAFETY: AVX2, FMA and F16C are available.
        return unsafe { avx2::dot_f16(w, x) };
    }
    dot_f16_scalar(w, x)
}

#[inline]
pub fn dot_bf16(w: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if fast() {
        // SAFETY: AVX2 and FMA are available.
        return unsafe { avx2::dot_bf16(w, x) };
    }
    dot_bf16_scalar(w, x)
}

/// `w` (q8_0 blocks) · `x` (len = blocks × 32).
#[inline]
pub fn dot_q8(w: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if fast() {
        // SAFETY: AVX2, FMA and F16C are available.
        return unsafe { avx2::dot_q8(w, x) };
    }
    dot_q8_scalar(w, x)
}

/// Decode little-endian f16 bytes into `out`.
#[inline]
pub fn decode_f16(w: &[u8], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if fast() {
        // SAFETY: AVX2 and F16C are available.
        return unsafe { avx2::decode_f16(w, out) };
    }
    decode_f16_scalar(w, out)
}

/// `w · x[k]` for four activation rows at once.
#[inline]
pub fn dot4_f32(w: &[f32], x: [&[f32]; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if fast() {
        // SAFETY: AVX2 and FMA are available.
        return unsafe { avx2::dot4_f32(w, x) };
    }
    [dot_f32(w, x[0]), dot_f32(w, x[1]), dot_f32(w, x[2]), dot_f32(w, x[3])]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vals(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
            })
            .collect()
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-3 * (1.0 + b.abs())
    }

    #[test]
    fn kernels_match_the_scalar_reference() {
        for n in [1usize, 7, 8, 31, 32, 33, 96, 100, 1000] {
            let (a, b) = (vals(n, 1), vals(n, 2));
            assert!(close(dot_f32(&a, &b), dot_f32_scalar(&a, &b)), "f32 n={n}");
            let h: Vec<u8> = a.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect();
            assert!(close(dot_f16(&h, &b), dot_f16_scalar(&h, &b)), "f16 n={n}");
            let mut dec = vec![0f32; n];
            decode_f16(&h, &mut dec);
            let mut want = vec![0f32; n];
            decode_f16_scalar(&h, &mut want);
            assert_eq!(dec, want, "decode n={n}");
            let bf: Vec<u8> = a.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()).collect();
            assert!(close(dot_bf16(&bf, &b), dot_bf16_scalar(&bf, &b)), "bf16 n={n}");
            let (c, d, e) = (vals(n, 3), vals(n, 4), vals(n, 5));
            let four = dot4_f32(&a, [&b, &c, &d, &e]);
            for (k, x) in [&b, &c, &d, &e].iter().enumerate() {
                assert!(close(four[k], dot_f32_scalar(&a, x)), "dot4 n={n}");
            }
        }
        for blocks in [1usize, 3, 10] {
            let x = vals(blocks * Q8_BLOCK, 6);
            let w =
                crate::tensor::encode_f32(&vals(blocks * Q8_BLOCK, 7), blocks * Q8_BLOCK, crate::tensor::DType::Q8_0)
                    .unwrap();
            assert!(close(dot_q8(&w, &x), dot_q8_scalar(&w, &x)), "q8 blocks={blocks}");
        }
    }
}
