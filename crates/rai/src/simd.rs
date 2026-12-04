//! SIMD kernels picked at run time: AVX2 + FMA + F16C on x86-64 CPUs that have them (any build,
//! no `target-cpu=native` needed), portable scalar code elsewhere. Weight rows are read straight
//! from their storage bytes (f16, bf16, q8_0), so no row is decoded into a buffer first.

use crate::quant::{Q4K_BLOCK_BYTES, XBlock, XBlockK};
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

fn silu_mul_scalar(g: &mut [f32], u: &[f32]) {
    for (g, u) in g.iter_mut().zip(u) {
        *g = *g / (1.0 + (-*g).exp()) * u;
    }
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

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn f16_at(p: *const u8) -> f32 {
        // SAFETY: the caller points at two readable bytes.
        unsafe { f16::from_bits(u16::from_le_bytes([*p, *p.add(1)])).to_f32() }
    }

    /// Sum of 32 products of unsigned `u` (0..=127) and signed `s` bytes, as 8 i32 lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_u8_i8(u: __m256i, s: __m256i) -> __m256i {
        _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1))
    }

    /// e^x for 8 floats (Cephes-style: 2^n · polynomial on [-ln2/2, ln2/2], ~1 ulp on float range).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn exp8(x: __m256) -> __m256 {
        let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3)), _mm256_set1_ps(88.3));
        let n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)), 0);
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
        let mut p = _mm256_set1_ps(1.987_569_1e-4);
        for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5] {
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
        }
        let p = _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, _mm256_add_ps(r, _mm256_set1_ps(1.0)));
        let e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
        _mm256_mul_ps(p, _mm256_castsi256_ps(e))
    }

    /// `g = silu(g) * u`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn silu_mul(g: &mut [f32], u: &[f32]) {
        let n = g.len().min(u.len());
        let mut i = 0;
        // SAFETY: 8 floats of g and u from i, i + 8 <= n.
        unsafe {
            while i + 8 <= n {
                let x = _mm256_loadu_ps(g.as_ptr().add(i));
                let e = exp8(_mm256_sub_ps(_mm256_setzero_ps(), x));
                let s = _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0), e));
                _mm256_storeu_ps(g.as_mut_ptr().add(i), _mm256_mul_ps(s, _mm256_loadu_ps(u.as_ptr().add(i))));
                i += 8;
            }
        }
        silu_mul_scalar(&mut g[i..n], &u[i..n]);
    }

    /// q8_0 row · int8 activations for `K` activation rows (the row is unpacked once for all).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8_0_x<const K: usize>(w: &[u8], x: [&[XBlock]; K]) -> [f32; K] {
        let blocks = x.iter().fold(w.len() / Q8_BLOCK_BYTES, |m, r| m.min(r.len()));
        let mut acc = [_mm256_setzero_ps(); K];
        // SAFETY: block b covers w[34b..34b+34] and x[k][b], all in bounds; XBlock is repr(C) with qs at 8.
        unsafe {
            for b in 0..blocks {
                let blk = w.as_ptr().add(b * Q8_BLOCK_BYTES);
                let wd = f16_at(blk);
                let q = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let aq = _mm256_sign_epi8(q, q);
                for k in 0..K {
                    let xb = x[k].as_ptr().add(b);
                    let xq = _mm256_loadu_si256((xb as *const u8).add(8) as *const __m256i);
                    let p = dot_u8_i8(aq, _mm256_sign_epi8(xq, q));
                    acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(wd * (*xb).d), acc[k]);
                }
            }
            let mut out = [0f32; K];
            for k in 0..K {
                out[k] = hsum(acc[k]);
            }
            out
        }
    }

    /// q4_k row · int8 activations (256-blocks) for `K` rows: nibbles and scales unpacked once for
    /// all, sub-block sums kept in integers, one float conversion per super-block (llama.cpp's
    /// `ggml_vec_dot_q4_K_q8_K` scheme).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4k_xk<const K: usize>(w: &[u8], x: [&[XBlockK]; K]) -> [f32; K] {
        const M1: u32 = 0x3f3f_3f3f;
        const M2: u32 = 0x0f0f_0f0f;
        const M3: u32 = 0x0303_0303;
        let supers = x.iter().fold(w.len() / Q4K_BLOCK_BYTES, |m, r| m.min(r.len()));
        let mut acc = [_mm256_setzero_ps(); K];
        let mut acc_m = [_mm_setzero_ps(); K];
        let m4 = _mm256_set1_epi8(0x0F);
        // Byte shuffles broadcasting the 16-bit scale of sub-block i.
        let shuf: [__m256i; 8] = std::array::from_fn(|i| _mm256_set1_epi16((((2 * i + 1) << 8) | (2 * i)) as i16));
        // SAFETY: super-block b covers w[144b..144b+144] and x[k][b], all in bounds; XBlockK is repr(C).
        unsafe {
            for b in 0..supers {
                let blk = w.as_ptr().add(b * Q4K_BLOCK_BYTES);
                let (d, dmin) = (f16_at(blk), f16_at(blk.add(2)));
                let mut u = [0u32; 4];
                std::ptr::copy_nonoverlapping(blk.add(4), u.as_mut_ptr() as *mut u8, 12);
                u[3] = ((u[2] >> 4) & M2) | (((u[1] >> 6) & M3) << 4);
                let aux = u[1] & M1;
                u[1] = (u[2] & M2) | (((u[0] >> 6) & M3) << 4);
                u[2] = aux;
                u[0] &= M1;
                // 8 scales then 8 mins, as 16-bit lanes.
                let sm = _mm256_cvtepu8_epi16(_mm_loadu_si128(u.as_ptr() as *const __m128i));
                let sc = _mm256_extracti128_si256(sm, 0);
                let scales = _mm256_set_m128i(sc, sc);
                let mins = _mm256_extracti128_si256(sm, 1);
                let mut q4l = [_mm256_setzero_si256(); 4];
                let mut q4h = [_mm256_setzero_si256(); 4];
                let mut scl = [_mm256_setzero_si256(); 8];
                for g in 0..4 {
                    let q = _mm256_loadu_si256(blk.add(16 + 32 * g) as *const __m256i);
                    q4l[g] = _mm256_and_si256(q, m4);
                    q4h[g] = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                    scl[2 * g] = _mm256_shuffle_epi8(scales, shuf[2 * g]);
                    scl[2 * g + 1] = _mm256_shuffle_epi8(scales, shuf[2 * g + 1]);
                }
                for k in 0..K {
                    let xb = &*x[k].as_ptr().add(b);
                    let bs = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
                    let s8 = _mm_hadd_epi16(_mm256_extracti128_si256(bs, 0), _mm256_extracti128_si256(bs, 1));
                    let pm = _mm_cvtepi32_ps(_mm_madd_epi16(mins, s8));
                    acc_m[k] = _mm_fmadd_ps(_mm_set1_ps(-xb.d * dmin), pm, acc_m[k]);
                    let q8 = xb.qs.as_ptr() as *const __m256i;
                    let mut sumi = _mm256_setzero_si256();
                    for g in 0..4 {
                        let pl = _mm256_maddubs_epi16(q4l[g], _mm256_loadu_si256(q8.add(2 * g)));
                        let ph = _mm256_maddubs_epi16(q4h[g], _mm256_loadu_si256(q8.add(2 * g + 1)));
                        let pl = _mm256_madd_epi16(scl[2 * g], pl);
                        let ph = _mm256_madd_epi16(scl[2 * g + 1], ph);
                        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl, ph));
                    }
                    acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(xb.d * d), _mm256_cvtepi32_ps(sumi), acc[k]);
                }
            }
            let mut out = [0f32; K];
            for k in 0..K {
                let m = acc_m[k];
                let m = _mm_add_ps(m, _mm_movehl_ps(m, m));
                let m = _mm_add_ss(m, _mm_shuffle_ps(m, m, 1));
                out[k] = hsum(acc[k]) + _mm_cvtss_f32(m);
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

/// `g = silu(g) * u` (SwiGLU).
#[inline]
pub fn silu_mul(g: &mut [f32], u: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if fast() {
        // SAFETY: AVX2 and FMA are available.
        return unsafe { avx2::silu_mul(g, u) };
    }
    silu_mul_scalar(g, u)
}

/// q8_0 row · int8 activations of `K` rows.
#[inline]
pub fn dot_q8_0_x<const K: usize>(w: &[u8], x: [&[XBlock]; K]) -> [f32; K] {
    #[cfg(target_arch = "x86_64")]
    if fast() {
        // SAFETY: AVX2, FMA and F16C are available.
        return unsafe { avx2::dot_q8_0_x(w, x) };
    }
    x.map(|r| crate::quant::dot_q8_0_x_scalar(w, r))
}

/// q4_k row · int8 activations (256-blocks) of `K` rows.
#[inline]
pub fn dot_q4k_xk<const K: usize>(w: &[u8], x: [&[XBlockK]; K]) -> [f32; K] {
    #[cfg(target_arch = "x86_64")]
    if fast() {
        // SAFETY: AVX2, FMA and F16C are available.
        return unsafe { avx2::dot_q4k_xk(w, x) };
    }
    x.map(|r| crate::quant::dot_q4k_xk_scalar(w, r))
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
        // SiLU with the vector exp: within 2e-6 relative of the scalar one, over the whole range.
        let g: Vec<f32> = (0..2003).map(|i| (i as f32 - 1001.0) / 10.0).collect();
        let u = vals(2003, 30);
        let (mut a, mut b) = (g.clone(), g.clone());
        silu_mul(&mut a, &u);
        silu_mul_scalar(&mut b, &u);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() <= 2e-6 * (1.0 + y.abs()), "silu {x} vs {y}");
        }
        // Integer kernels: same as the scalar reference, for 1 and 4 activation rows.
        use crate::quant::{QK_K, XBlock, XBlockK, quantize_q4k, quantize_x, quantize_xk};
        for supers in [1usize, 3, 8] {
            let n = supers * QK_K;
            let xs: Vec<Vec<XBlock>> = (0..4)
                .map(|k| {
                    let mut q = vec![XBlock::default(); n / 32];
                    quantize_x(&vals(n, 10 + k), &mut q);
                    q
                })
                .collect();
            let xk: Vec<Vec<XBlockK>> = (0..4)
                .map(|k| {
                    let mut q = vec![XBlockK::default(); n / QK_K];
                    quantize_xk(&vals(n, 10 + k), &mut q);
                    q
                })
                .collect();
            let rows = [&xs[0][..], &xs[1][..], &xs[2][..], &xs[3][..]];
            let rk = [&xk[0][..], &xk[1][..], &xk[2][..], &xk[3][..]];
            let q4 = quantize_q4k(&vals(n, 20));
            let q8 = crate::tensor::encode_f32(&vals(n, 21), n, crate::tensor::DType::Q8_0).unwrap();
            let (f4, f8) = (dot_q4k_xk(&q4, rk), dot_q8_0_x(&q8, rows));
            for k in 0..4 {
                assert!(close(f4[k], crate::quant::dot_q4k_xk_scalar(&q4, rk[k])), "q4_k supers={supers}");
                assert!(close(f8[k], crate::quant::dot_q8_0_x_scalar(&q8, rows[k])), "q8_0 x supers={supers}");
            }
            assert!(close(dot_q4k_xk(&q4, [rk[2]])[0], f4[2]));
        }
    }
}
