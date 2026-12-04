//! CUDA execution plan: the first `k` layers of a transformer (and its head
//! when `k == n_layers`) live on the GPU. Activations cross the PCIe bus only
//! at the CPU/GPU boundary, once per forward call.

use super::config::{Activation, NormKind, Positional, TransformerConfig};
use super::transformer::{ForwardOut, Linear, Logits, Norm, Transformer};
use crate::tensor::{DType, Mat, Tensor};
use crate::{Error, Result};
use half::f16;
use rai_cuda_sys as sys;
use std::ffi::{CStr, c_void};
use std::sync::Mutex;

fn check(code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        // SAFETY: returns a pointer to a thread-local NUL-terminated buffer.
        let msg = unsafe { CStr::from_ptr(sys::rai_cuda_last_error()) }.to_string_lossy().into_owned();
        Err(Error::device(format!("CUDA error {code}: {msg}")))
    }
}

pub fn list_devices() -> Vec<serde_json::Value> {
    let mut n = 0;
    // SAFETY: plain out-parameter.
    if unsafe { sys::rai_cuda_device_count(&mut n) } != 0 {
        return Vec::new();
    }
    (0..n)
        .filter_map(|i| {
            let mut name = [0i8; 256];
            let (mut total, mut free, mut major, mut minor) = (0usize, 0usize, 0, 0);
            // SAFETY: buffers are valid for the given lengths.
            let rc = unsafe {
                sys::rai_cuda_device_info(
                    i,
                    name.as_mut_ptr().cast(),
                    name.len(),
                    &mut total,
                    &mut free,
                    &mut major,
                    &mut minor,
                )
            };
            if rc != 0 {
                return None;
            }
            // SAFETY: NUL-terminated by snprintf.
            let name = unsafe { CStr::from_ptr(name.as_ptr().cast()) }.to_string_lossy().into_owned();
            Some(serde_json::json!({ "index": i, "name": name, "total_memory": total,
                "free_memory": free, "compute_capability": format!("{major}.{minor}") }))
        })
        .collect()
}

fn free_memory(device: i32) -> Result<usize> {
    let mut name = [0i8; 64];
    let (mut total, mut free, mut major, mut minor) = (0usize, 0usize, 0, 0);
    // SAFETY: valid out-parameters.
    check(unsafe {
        sys::rai_cuda_device_info(
            device,
            name.as_mut_ptr().cast(),
            name.len(),
            &mut total,
            &mut free,
            &mut major,
            &mut minor,
        )
    })?;
    Ok(free)
}

/// Owned device allocation.
pub struct DevBuf {
    ptr: *mut c_void,
    bytes: usize,
}

// SAFETY: device pointers are plain addresses; all use is serialized by the
// stack mutex or happens on immutable weights.
unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: out-parameter.
        check(unsafe { sys::rai_cuda_malloc(&mut ptr, bytes) })?;
        Ok(DevBuf { ptr, bytes })
    }

    pub fn upload_bytes(bytes: &[u8]) -> Result<Self> {
        let b = Self::alloc(bytes.len())?;
        // SAFETY: `b` holds at least `bytes.len()` bytes.
        check(unsafe { sys::rai_cuda_htod(b.ptr, bytes.as_ptr().cast(), bytes.len()) })?;
        Ok(b)
    }

    pub fn from_f32(v: &[f32]) -> Result<Self> {
        Self::upload_bytes(bytemuck::cast_slice(v))
    }

    /// Upload a weight tensor as f16.
    pub fn weight_f16(t: &Tensor) -> Result<Self> {
        let v: Vec<u16> = t.to_f32_vec().into_iter().map(|x| f16::from_f32(x).to_bits()).collect();
        Self::upload_bytes(bytemuck::cast_slice(&v))
    }

    pub fn f32(&self) -> *mut f32 {
        self.ptr.cast()
    }

    pub fn download_f32(&self, offset: usize, n: usize) -> Result<Vec<f32>> {
        assert!((offset + n) * 4 <= self.bytes);
        let mut out = vec![0f32; n];
        // SAFETY: bounds checked above.
        check(unsafe { sys::rai_cuda_dtoh(out.as_mut_ptr().cast(), self.f32().add(offset).cast(), n * 4) })?;
        Ok(out)
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        // SAFETY: allocated with rai_cuda_malloc.
        unsafe { sys::rai_cuda_free(self.ptr) };
    }
}

struct DevNorm {
    kind: NormKind,
    w: DevBuf,
    b: Option<DevBuf>,
    eps: f32,
}

impl DevNorm {
    fn new(n: &Norm) -> Result<Self> {
        Ok(DevNorm {
            kind: n.kind,
            w: DevBuf::from_f32(&n.w)?,
            b: n.b.as_deref().map(DevBuf::from_f32).transpose()?,
            eps: n.eps,
        })
    }

    fn run(&self, out: *mut f32, x: *const f32, rows: usize, d: usize) -> Result<()> {
        // SAFETY: buffers sized rows*d by the scratch allocator.
        check(unsafe {
            match self.kind {
                NormKind::RmsNorm => sys::rai_cuda_rmsnorm(out, x, self.w.f32(), rows as i32, d as i32, self.eps),
                NormKind::LayerNorm => sys::rai_cuda_layernorm(
                    out,
                    x,
                    self.w.f32(),
                    self.b.as_ref().map_or(std::ptr::null(), |b| b.f32()),
                    rows as i32,
                    d as i32,
                    self.eps,
                ),
            }
        })
    }
}

struct DevLinear {
    w: DevBuf,
    /// 0 = f16, 1 = q8_0, 2 = q4_k (kept quantized on the device).
    wtype: i32,
    b: Option<DevBuf>,
    in_dim: usize,
    out_dim: usize,
}

/// Device bytes of a weight matrix: quantized ones as stored, the others as f16.
fn device_bytes(t: &Tensor) -> usize {
    if t.dtype.is_quantized() { t.bytes().len() } else { t.numel() * 2 }
}

/// f16 values of the scratch prompts decode quantized weight rows into (cuBLAS input).
const DEQUANT_SCRATCH: usize = 8 << 20;

impl DevLinear {
    fn new(l: &Linear) -> Result<Self> {
        Self::from_parts(&l.w, l.b.as_deref())
    }

    fn from_parts(w: &Tensor, b: Option<&[f32]>) -> Result<Self> {
        let (buf, wtype) = match w.dtype {
            DType::Q8_0 => (DevBuf::upload_bytes(w.bytes())?, 1),
            DType::Q4K => (DevBuf::upload_bytes(w.bytes())?, 2),
            _ => (DevBuf::weight_f16(w)?, 0),
        };
        Ok(DevLinear { w: buf, wtype, b: b.map(DevBuf::from_f32).transpose()?, in_dim: w.cols(), out_dim: w.rows() })
    }

    fn run(&self, dev: i32, out: *mut f32, x: *const f32, xh: &DevBuf, wh: &DevBuf, rows: usize) -> Result<()> {
        if self.wtype != 0 {
            // SAFETY: as below; `wh` holds `wh.bytes / 2` halves.
            return check(unsafe {
                sys::rai_cuda_linear_q(
                    dev,
                    out,
                    x,
                    xh.ptr,
                    self.w.ptr,
                    self.wtype,
                    wh.ptr,
                    wh.bytes / 2,
                    self.b.as_ref().map_or(std::ptr::null(), |b| b.f32()),
                    rows as i32,
                    self.in_dim as i32,
                    self.out_dim as i32,
                )
            });
        }
        // SAFETY: `xh` has room for rows*in_dim halves; out for rows*out_dim floats.
        check(unsafe {
            sys::rai_cuda_linear(
                dev,
                out,
                x,
                xh.ptr,
                self.w.ptr,
                self.b.as_ref().map_or(std::ptr::null(), |b| b.f32()),
                rows as i32,
                self.in_dim as i32,
                self.out_dim as i32,
            )
        })
    }
}

struct DevBlock {
    attn_norm: DevNorm,
    wq: DevLinear,
    wk: DevLinear,
    wv: DevLinear,
    wo: DevLinear,
    ffn_norm: DevNorm,
    w1: DevLinear,
    w2: DevLinear,
    w3: Option<DevLinear>,
}

/// Per-request KV cache on the device.
pub struct CudaKv {
    k: Vec<DevBuf>,
    v: Vec<DevBuf>,
}

#[derive(Default)]
struct Scratch {
    rows: usize,
    bufs: Vec<DevBuf>, // x, a, q, k, v, att, o, h1, h3, logits, xh, wh
}

pub struct CudaStack {
    device: i32,
    cfg: TransformerConfig,
    blocks: Vec<DevBlock>,
    head: Option<(DevNorm, DevLinear)>,
    vocab: usize,
    scratch: Mutex<Scratch>,
}

/// Device bytes of one layer's weight matrices.
fn layer_bytes(b: &super::transformer::Block) -> usize {
    [&b.wq, &b.wk, &b.wv, &b.wo, &b.w1, &b.w2].iter().map(|l| device_bytes(&l.w)).sum::<usize>()
        + b.w3.as_ref().map_or(0, |l| device_bytes(&l.w))
}

impl CudaStack {
    pub fn n_layers(&self) -> usize {
        self.blocks.len()
    }

    pub fn new_cache(&self, capacity: usize) -> Result<CudaKv> {
        let bytes = capacity * self.cfg.kv_dim() * 4;
        // SAFETY: only selects the device.
        check(unsafe { sys::rai_cuda_set_device(self.device) })?;
        let mut k = Vec::with_capacity(self.blocks.len());
        let mut v = Vec::with_capacity(self.blocks.len());
        for _ in 0..self.blocks.len() {
            k.push(DevBuf::alloc(bytes)?);
            v.push(DevBuf::alloc(bytes)?);
        }
        Ok(CudaKv { k, v })
    }

    fn ensure_scratch(&self, s: &mut Scratch, rows: usize) -> Result<()> {
        if s.rows >= rows && !s.bufs.is_empty() {
            return Ok(());
        }
        let rows = rows.max(s.rows).max(16);
        let c = &self.cfg;
        let max_in = c.dim.max(c.q_dim()).max(c.ffn_dim);
        let sizes = [
            rows * c.dim * 4,
            rows * c.dim * 4,
            rows * c.q_dim() * 4,
            rows * c.kv_dim() * 4,
            rows * c.kv_dim() * 4,
            rows * c.q_dim() * 4,
            rows * c.dim * 4,
            rows * c.ffn_dim * 4,
            rows * c.ffn_dim * 4,
            if self.head.is_some() { rows * self.vocab * 4 } else { 4 },
            rows * max_in * 2,
            DEQUANT_SCRATCH.max(max_in) * 2,
        ];
        s.bufs.clear();
        for b in sizes {
            s.bufs.push(DevBuf::alloc(b)?);
        }
        s.rows = rows;
        Ok(())
    }

    pub fn forward(&self, x: Mat, kv: &mut CudaKv, pos0: usize, logits: Logits) -> Result<(Mat, Option<ForwardOut>)> {
        let c = &self.cfg;
        let n = x.rows;
        let (d, hd, nh, nkv, kvd) = (c.dim, c.head_dim(), c.n_heads, c.n_kv_heads(), c.kv_dim());
        let dev = self.device;
        let mut s = self.scratch.lock().map_err(|_| Error::device("CUDA scratch lock poisoned"))?;
        // SAFETY: only selects the device.
        check(unsafe { sys::rai_cuda_set_device(dev) })?;
        self.ensure_scratch(&mut s, n)?;
        let b = &s.bufs;
        let (bx, ba, bq, _bk, _bv, batt, bo, bh1, bh3, blog, bxh, bwh) =
            (&b[0], &b[1], &b[2], &b[3], &b[4], &b[5], &b[6], &b[7], &b[8], &b[9], &b[10], &b[11]);
        // SAFETY: bx holds at least n*d floats.
        check(unsafe { sys::rai_cuda_htod(bx.ptr, x.data.as_ptr().cast(), n * d * 4) })?;
        let act_kind = match c.activation {
            Activation::SwiGlu => 0,
            Activation::GeGlu => 1,
            Activation::Gelu => 2,
            Activation::Silu => 3,
            Activation::Relu => 4,
        };
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.attn_norm.run(ba.f32(), bx.f32(), n, d)?;
            // K and V go straight into their cache rows (no copy).
            // SAFETY: the cache holds `capacity >= pos0 + n` rows (checked by the caller).
            let (kslot, vslot) = unsafe { (kv.k[i].f32().add(pos0 * kvd), kv.v[i].f32().add(pos0 * kvd)) };
            blk.wq.run(dev, bq.f32(), ba.f32(), bxh, bwh, n)?;
            blk.wk.run(dev, kslot, ba.f32(), bxh, bwh, n)?;
            blk.wv.run(dev, vslot, ba.f32(), bxh, bwh, n)?;
            // SAFETY: all pointers come from live allocations sized for n rows.
            unsafe {
                if c.positional == Positional::Rope {
                    check(sys::rai_cuda_rope(bq.f32(), n as i32, nh as i32, hd as i32, pos0 as i32, c.rope_theta))?;
                    check(sys::rai_cuda_rope(kslot, n as i32, nkv as i32, hd as i32, pos0 as i32, c.rope_theta))?;
                }
                check(sys::rai_cuda_attention(
                    batt.f32(),
                    bq.f32(),
                    kv.k[i].f32(),
                    kv.v[i].f32(),
                    n as i32,
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    pos0 as i32,
                    (pos0 + n) as i32,
                    c.causal as i32,
                ))?;
            }
            blk.wo.run(dev, bo.f32(), batt.f32(), bxh, bwh, n)?;
            // SAFETY: n*d floats in both.
            check(unsafe { sys::rai_cuda_add(bx.f32(), bo.f32(), n * d) })?;
            blk.ffn_norm.run(ba.f32(), bx.f32(), n, d)?;
            blk.w1.run(dev, bh1.f32(), ba.f32(), bxh, bwh, n)?;
            let up = match &blk.w3 {
                Some(w3) => {
                    w3.run(dev, bh3.f32(), ba.f32(), bxh, bwh, n)?;
                    bh3.f32() as *const f32
                }
                None => std::ptr::null(),
            };
            // SAFETY: n*ffn floats.
            check(unsafe { sys::rai_cuda_act(bh1.f32(), up, n * c.ffn_dim, act_kind) })?;
            blk.w2.run(dev, bo.f32(), bh1.f32(), bxh, bwh, n)?;
            // SAFETY: n*d floats.
            check(unsafe { sys::rai_cuda_add(bx.f32(), bo.f32(), n * d) })?;
        }
        if let Some((norm, out)) = &self.head {
            norm.run(ba.f32(), bx.f32(), n, d)?;
            let hidden = Mat::from_vec(n, d, ba.download_f32(0, n * d)?);
            let lg = match logits {
                Logits::None => None,
                Logits::Last => {
                    // SAFETY: row n-1 is inside `ba`.
                    out.run(dev, blog.f32(), unsafe { ba.f32().add((n - 1) * d) }, bxh, bwh, 1)?;
                    Some(Mat::from_vec(1, self.vocab, blog.download_f32(0, self.vocab)?))
                }
                Logits::All => {
                    out.run(dev, blog.f32(), ba.f32(), bxh, bwh, n)?;
                    Some(Mat::from_vec(n, self.vocab, blog.download_f32(0, n * self.vocab)?))
                }
            };
            return Ok((x, Some(ForwardOut { hidden, logits: lg })));
        }
        let h = Mat::from_vec(n, d, bx.download_f32(0, n * d)?);
        Ok((h, None))
    }
}

impl Transformer {
    /// Move the first `layers` layers to CUDA device `device` (`None` = as many
    /// as fit in `memory_fraction` of the free VRAM). Returns the count moved.
    pub fn attach_gpu(&mut self, device: usize, layers: Option<usize>, memory_fraction: f32) -> Result<usize> {
        let dev = device as i32;
        // SAFETY: only selects the device / creates the cuBLAS handle.
        check(unsafe { sys::rai_cuda_set_device(dev) })?;
        let total = self.cfg.n_layers;
        let per_layer = self.blocks.iter().map(layer_bytes).max().unwrap_or(0).max(1);
        let head_bytes = match (&self.output, &self.tok_embeddings) {
            (Some(o), _) => device_bytes(&o.w),
            (None, Some(e)) => device_bytes(e),
            _ => 0,
        };
        let budget = (free_memory(dev)? as f64 * memory_fraction.clamp(0.05, 1.0) as f64) as usize;
        let fit = budget.saturating_sub(head_bytes + (64 << 20)) / per_layer;
        let k = match layers {
            Some(l) => l.min(total),
            None => fit.min(total),
        };
        if k == 0 {
            self.gpu = None;
            return Ok(0);
        }
        let mut blocks = Vec::with_capacity(k);
        for b in &self.blocks[..k] {
            blocks.push(DevBlock {
                attn_norm: DevNorm::new(&b.attn_norm)?,
                wq: DevLinear::new(&b.wq)?,
                wk: DevLinear::new(&b.wk)?,
                wv: DevLinear::new(&b.wv)?,
                wo: DevLinear::new(&b.wo)?,
                ffn_norm: DevNorm::new(&b.ffn_norm)?,
                w1: DevLinear::new(&b.w1)?,
                w2: DevLinear::new(&b.w2)?,
                w3: b.w3.as_ref().map(DevLinear::new).transpose()?,
            });
        }
        // The head goes to the GPU only when every layer is there and this is a
        // plain LM (encoders keep their output projection on the CPU).
        let head = if k == total && self.cfg.vocab_size > 0 {
            let lin = match (&self.output, &self.tok_embeddings) {
                (Some(o), _) => DevLinear::new(o)?,
                (None, Some(e)) => DevLinear::from_parts(e, None)?,
                _ => return Err(Error::model("LM without head")),
            };
            Some((DevNorm::new(&self.norm)?, lin))
        } else {
            None
        };
        self.gpu = Some(CudaStack {
            device: dev,
            cfg: self.cfg.clone(),
            blocks,
            head,
            vocab: self.cfg.vocab_size,
            scratch: Mutex::new(Scratch::default()),
        });
        Ok(k)
    }
}
