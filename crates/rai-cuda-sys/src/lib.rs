//! Raw bindings to the rai-engine CUDA kernels (`cuda/rai_cuda.cu`).
//! Empty unless the `link` feature is enabled. Use the safe wrappers in
//! `rai::nn::cuda` instead of calling these directly.

#![allow(non_camel_case_types)]

#[cfg(feature = "link")]
mod ffi {
    use std::ffi::{c_char, c_int, c_void};

    unsafe extern "C" {
        pub fn rai_cuda_last_error() -> *const c_char;
        pub fn rai_cuda_device_count(n: *mut c_int) -> c_int;
        pub fn rai_cuda_device_info(
            dev: c_int,
            name: *mut c_char,
            name_len: usize,
            total_mem: *mut usize,
            free_mem: *mut usize,
            major: *mut c_int,
            minor: *mut c_int,
        ) -> c_int;
        pub fn rai_cuda_set_device(dev: c_int) -> c_int;
        pub fn rai_cuda_malloc(p: *mut *mut c_void, bytes: usize) -> c_int;
        pub fn rai_cuda_free(p: *mut c_void) -> c_int;
        pub fn rai_cuda_htod(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
        pub fn rai_cuda_dtoh(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
        pub fn rai_cuda_dtod(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
        pub fn rai_cuda_sync() -> c_int;
        pub fn rai_cuda_rmsnorm(out: *mut f32, x: *const f32, w: *const f32, rows: c_int, d: c_int, eps: f32) -> c_int;
        pub fn rai_cuda_layernorm(
            out: *mut f32,
            x: *const f32,
            w: *const f32,
            b: *const f32,
            rows: c_int,
            d: c_int,
            eps: f32,
        ) -> c_int;
        pub fn rai_cuda_add(a: *mut f32, b: *const f32, n: usize) -> c_int;
        pub fn rai_cuda_act(a: *mut f32, b: *const f32, n: usize, kind: c_int) -> c_int;
        pub fn rai_cuda_rope(x: *mut f32, rows: c_int, heads: c_int, hd: c_int, pos0: c_int, theta: f32) -> c_int;
        pub fn rai_cuda_attention(
            out: *mut f32,
            q: *const f32,
            k: *const f32,
            v: *const f32,
            n: c_int,
            n_heads: c_int,
            n_kv: c_int,
            hd: c_int,
            pos0: c_int,
            total: c_int,
            causal: c_int,
        ) -> c_int;
        pub fn rai_cuda_linear(
            dev: c_int,
            out: *mut f32,
            x: *const f32,
            xh: *mut c_void,
            w: *const c_void,
            bias: *const f32,
            n: c_int,
            in_dim: c_int,
            out_dim: c_int,
        ) -> c_int;
        /// Like `rai_cuda_linear` for quantized weights (`wtype`: 1 = q8_0, 2 = q4_k); `wh` is f16
        /// scratch for `wh_elems` values (prompts decode weight rows into it).
        pub fn rai_cuda_linear_q(
            dev: c_int,
            out: *mut f32,
            x: *const f32,
            xh: *mut c_void,
            w: *const c_void,
            wtype: c_int,
            wh: *mut c_void,
            wh_elems: usize,
            bias: *const f32,
            n: c_int,
            in_dim: c_int,
            out_dim: c_int,
        ) -> c_int;
    }
}

#[cfg(feature = "link")]
pub use ffi::*;
