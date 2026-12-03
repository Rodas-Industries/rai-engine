//! Compiles `cuda/rai_cuda.cu` with nvcc when the `link` feature is on.
//!
//! Environment:
//! * `CUDA_PATH` / `CUDA_HOME` — toolkit root (default `/usr/local/cuda`)
//! * `NVCC`                    — nvcc binary (default `$CUDA_PATH/bin/nvcc`)
//! * `RAI_CUDA_ARCH`           — e.g. `native`, `sm_89`, `all-major` (default)

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=cuda/rai_cuda.cu");
    println!("cargo:rerun-if-env-changed=RAI_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NVCC");
    if env::var_os("CARGO_FEATURE_LINK").is_none() {
        return;
    }
    let root = env::var("CUDA_PATH").or_else(|_| env::var("CUDA_HOME")).map(PathBuf::from).unwrap_or_else(|_| {
        if cfg!(windows) {
            PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0")
        } else {
            PathBuf::from("/usr/local/cuda")
        }
    });
    let nvcc = env::var("NVCC").map(PathBuf::from).unwrap_or_else(|_| root.join("bin").join("nvcc"));
    if env::var_os("NVCC").is_none() {
        // SAFETY: build scripts are single-threaded.
        unsafe { env::set_var("NVCC", &nvcc) };
    }
    let arch = env::var("RAI_CUDA_ARCH").unwrap_or_else(|_| "all-major".into());
    let mut b = cc::Build::new();
    b.cuda(true)
        .cudart("shared")
        .file("cuda/rai_cuda.cu")
        .flag("-O3")
        .flag("--use_fast_math")
        .flag("-std=c++17")
        .flag(format!("-arch={arch}"))
        .include(root.join("include"));
    if !cfg!(windows) {
        b.flag("-Xcompiler").flag("-fPIC");
    }
    b.compile("rai_cuda");
    let lib = if cfg!(windows) { root.join("lib").join("x64") } else { root.join("lib64") };
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-search=native={}", root.join("lib").display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    if !cfg!(windows) {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
