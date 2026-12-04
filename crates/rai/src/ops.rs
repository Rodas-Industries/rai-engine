//! CPU kernels. Written so that LLVM auto-vectorizes the hot loops (fixed-width
//! accumulators over `chunks_exact`) and parallelized with rayon. Build with
//! `RUSTFLAGS="-C target-cpu=native"` (see `scripts/build.sh --native`) to get
//! AVX2/AVX-512/NEON code paths on your machine.

use crate::tensor::{Mat, Tensor};
use rayon::prelude::*;

/// Output rows of a weight matrix handled by one rayon task.
const ROW_BLOCK: usize = 16;

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    crate::simd::dot_f32(a, b)
}

/// One weight row (f32) against every activation row, four at a time (the row is read once per four).
#[inline]
fn row_times_x(wrow: &[f32], x: &Mat, out: &mut [f32]) {
    let n = x.rows;
    let mut t = 0;
    while t + 4 <= n {
        let r = crate::simd::dot4_f32(wrow, [x.row(t), x.row(t + 1), x.row(t + 2), x.row(t + 3)]);
        out[t..t + 4].copy_from_slice(&r);
        t += 4;
    }
    for (t, o) in out.iter_mut().enumerate().take(n).skip(t) {
        *o = dot(wrow, x.row(t));
    }
}

#[inline]
pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// `x [n, in] · wᵀ` where `w` is `[out, in]` in any storage dtype → `[n, out]`.
pub fn matmul(x: &Mat, w: &Tensor) -> Mat {
    let out_dim = w.rows();
    let in_dim = w.cols();
    assert_eq!(x.cols, in_dim, "matmul: x has {} cols, weight expects {}", x.cols, in_dim);
    let n = x.rows;
    // Results are produced transposed ([out, n]) so each task owns a contiguous
    // slice, then transposed back (cheap compared to the products).
    let mut out_t = vec![0f32; out_dim * n];
    if let Some(wf) = w.f32_slice() {
        out_t.par_chunks_mut(ROW_BLOCK * n).enumerate().for_each(|(bi, chunk)| {
            let o0 = bi * ROW_BLOCK;
            for r in 0..chunk.len() / n {
                row_times_x(&wf[(o0 + r) * in_dim..(o0 + r + 1) * in_dim], x, &mut chunk[r * n..(r + 1) * n]);
            }
        });
    } else if n <= 2 {
        // Generation: one or two tokens, every weight read once, straight from its storage dtype.
        out_t.par_chunks_mut(ROW_BLOCK * n).enumerate().for_each(|(bi, chunk)| {
            let o0 = bi * ROW_BLOCK;
            for r in 0..chunk.len() / n {
                for t in 0..n {
                    chunk[r * n + t] = w.dot_row(o0 + r, x.row(t));
                }
            }
        });
    } else {
        // Prompts: decode each row once, then use it for every token.
        out_t.par_chunks_mut(ROW_BLOCK * n).enumerate().for_each_init(
            || vec![0f32; in_dim],
            |buf, (bi, chunk)| {
                let o0 = bi * ROW_BLOCK;
                for r in 0..chunk.len() / n {
                    w.row_to_f32(o0 + r, buf);
                    row_times_x(buf, x, &mut chunk[r * n..(r + 1) * n]);
                }
            },
        );
    }
    if n == 1 {
        return Mat::from_vec(1, out_dim, out_t);
    }
    let mut out = Mat::zeros(n, out_dim);
    out.data.par_chunks_mut(out_dim).enumerate().for_each(|(t, row)| {
        for (o, v) in row.iter_mut().enumerate() {
            *v = out_t[o * n + t];
        }
    });
    out
}

pub fn add_bias(x: &mut Mat, b: &[f32]) {
    for r in 0..x.rows {
        for (v, bb) in x.row_mut(r).iter_mut().zip(b) {
            *v += bb;
        }
    }
}

pub fn add_inplace(x: &mut Mat, y: &Mat) {
    for (a, b) in x.data.iter_mut().zip(&y.data) {
        *a += b;
    }
}

pub fn rmsnorm(x: &Mat, w: &[f32], eps: f32) -> Mat {
    let mut out = Mat::zeros(x.rows, x.cols);
    out.data.par_chunks_mut(x.cols).enumerate().for_each(|(r, o)| {
        let row = x.row(r);
        let ms = dot(row, row) / x.cols as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for ((o, v), g) in o.iter_mut().zip(row).zip(w) {
            *o = v * inv * g;
        }
    });
    out
}

pub fn layernorm(x: &Mat, w: &[f32], b: Option<&[f32]>, eps: f32) -> Mat {
    let mut out = Mat::zeros(x.rows, x.cols);
    out.data.par_chunks_mut(x.cols).enumerate().for_each(|(r, o)| {
        let row = x.row(r);
        let n = x.cols as f32;
        let mean = row.iter().sum::<f32>() / n;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + eps).sqrt();
        for (i, (o, v)) in o.iter_mut().zip(row).enumerate() {
            *o = (v - mean) * inv * w[i] + b.map_or(0.0, |b| b[i]);
        }
    });
    out
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// GELU, tanh approximation (matches `torch.nn.functional.gelu(x, approximate="tanh")`).
#[inline]
pub fn gelu(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2/pi)
    0.5 * x * (1.0 + (C * (x + 0.044_715 * x * x * x)).tanh())
}

/// Rotary embeddings, "rotate half" layout: pairs are (i, i + head_dim/2).
/// `x` is `[n, heads * head_dim]`, row `t` is at absolute position `pos0 + t`.
pub fn rope(x: &mut Mat, heads: usize, head_dim: usize, pos0: usize, theta: f32) {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half).map(|j| theta.powf(-(2.0 * j as f32) / head_dim as f32)).collect();
    let cols = x.cols;
    x.data.par_chunks_mut(cols).enumerate().for_each(|(t, row)| {
        let pos = (pos0 + t) as f32;
        for h in 0..heads {
            let v = &mut row[h * head_dim..(h + 1) * head_dim];
            for j in 0..half {
                let (s, c) = (pos * inv_freq[j]).sin_cos();
                let (a, b) = (v[j], v[j + half]);
                v[j] = a * c - b * s;
                v[j + half] = a * s + b * c;
            }
        }
    });
}

pub fn softmax_inplace(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    if s > 0.0 {
        let inv = 1.0 / s;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }
}

/// Multi-head attention with grouped KV heads over a KV cache.
///
/// * `q`: `[n, n_heads * hd]`, rows at positions `pos0..pos0+n`
/// * `k`, `v`: caches `[>= total, n_kv * hd]`, already containing the new rows
/// * `total`: number of valid cache rows (== pos0 + n)
pub fn attention(
    q: &Mat,
    k: &[f32],
    v: &[f32],
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    pos0: usize,
    total: usize,
    causal: bool,
) -> Mat {
    let n = q.rows;
    let kv_dim = n_kv * hd;
    let group = n_heads / n_kv;
    let scale = 1.0 / (hd as f32).sqrt();
    let per_head: Vec<Vec<f32>> = (0..n_heads)
        .into_par_iter()
        .map(|h| {
            let kvh = h / group;
            let mut out = vec![0f32; n * hd];
            let mut scores = vec![0f32; total];
            for t in 0..n {
                let qv = &q.row(t)[h * hd..(h + 1) * hd];
                let len = if causal { pos0 + t + 1 } else { total };
                let sc = &mut scores[..len];
                for (j, s) in sc.iter_mut().enumerate() {
                    *s = dot(qv, &k[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd]) * scale;
                }
                softmax_inplace(sc);
                let o = &mut out[t * hd..(t + 1) * hd];
                for (j, &p) in sc.iter().enumerate() {
                    axpy(o, p, &v[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd]);
                }
            }
            out
        })
        .collect();
    let mut out = Mat::zeros(n, n_heads * hd);
    for (h, ho) in per_head.iter().enumerate() {
        for t in 0..n {
            out.row_mut(t)[h * hd..(h + 1) * hd].copy_from_slice(&ho[t * hd..(t + 1) * hd]);
        }
    }
    out
}

/// L2-normalize in place.
pub fn l2_normalize(v: &mut [f32]) {
    let n = dot(v, v).sqrt();
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

/// log-softmax of a single row, returning the log-prob of `target`.
pub fn log_prob(logits: &[f32], target: usize) -> f32 {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = logits.iter().map(|v| (v - m).exp()).sum::<f32>().ln() + m;
    logits[target] - lse
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::DType;

    #[test]
    fn matmul_matches_naive() {
        let (n, i, o) = (3, 64, 40);
        let x = Mat::from_vec(n, i, (0..n * i).map(|v| ((v * 7 % 13) as f32 - 6.0) / 7.0).collect());
        let wv: Vec<f32> = (0..o * i).map(|v| ((v * 5 % 11) as f32 - 5.0) / 9.0).collect();
        let w = Tensor::from_f32(vec![o, i], &wv);
        let y = matmul(&x, &w);
        for t in 0..n {
            for r in 0..o {
                let want: f32 = (0..i).map(|c| x.row(t)[c] * wv[r * i + c]).sum();
                assert!((y.row(t)[r] - want).abs() < 1e-4);
            }
        }
        let yq = matmul(&x, &w.convert(DType::F16).unwrap());
        for (a, b) in y.data.iter().zip(&yq.data) {
            assert!((a - b).abs() < 0.05);
        }
    }
}
