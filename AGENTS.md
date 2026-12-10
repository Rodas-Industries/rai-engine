# AGENTS.md — guide for coding agents (and humans)

`CLAUDE.md` and `CREECODE.md` are symlinks to this file: edit **this** one.

## What this is

rai-engine is a multimodal transformer **inference engine** in Rust (+ CUDA C),
exposed through a small, stable **C ABI** (`crates/rai-ffi/include/rai.h`) so
every language binds it the same way. It powers *rodasai*
(github.com/Rodas-Industries/rodasai), whose runtime (C#/.NET) and training
(Python) live in that other repository.

## Map

| Path | Role |
|---|---|
| `crates/rai/src/tensor.rs` | dtypes (f32/f16/bf16/q8_0), mmap-backed `Tensor`, activation `Mat` |
| `crates/rai/src/ops.rs` | CPU kernels (matmul, norms, RoPE, attention, activations) |
| `crates/rai/src/nn/` | `TransformerConfig` & friends, `Transformer` (LMs **and** encoders), CUDA execution plan (`cuda.rs`) |
| `crates/rai/src/format/` | `.rai` model container, `.raic` Zstd token chunks (≤ 5,410,000 tokens) |
| `crates/rai/src/tokenizer/` | byte-level BPE: pre-tokenizer, trainer, encoder, streaming decoder |
| `crates/rai/src/modality/` | image / audio (WAV, MP3, FLAC, Ogg, AAC; mel) / video (GIF, animated WebP, Y4M) / 3D (OBJ, PLY, STL, GLB; voxels) / MIDI (symbolic tokens, `.mid` I/O, built-in synth) pre/post-processing, VQ codec |
| `crates/rai/src/tasks/` | declarative task specs (`spec.rs`), templates and typed inputs (`prompt.rs`), pipelines: `generate` (tools, JSON), `media`, `score`, `classify`, `custom` (multi-output), `plugin` (registered code), `util` |
| `crates/rai/src/nn/head.rs` | linear / MLP heads (classifiers, projectors, value heads) |
| `crates/rai/src/model.rs` | manifest, component loading, device placement |
| `crates/rai/src/engine.rs` | model registry, routing, hot swap, thread pool |
| `crates/rai/src/init.rs` | presets + random init; canonical tensor names per component |
| `crates/rai-cuda-sys/` | CUDA kernels (`cuda/rai_cuda.cu`) + raw FFI; empty without `link` feature |
| `crates/rai-ffi/` | C ABI (`librai_engine`), header in `include/rai.h` |
| `crates/rai-cli/` | `rai` command line tool |
| `bindings/{python,csharp,go,node,ruby}` | language bindings over the C ABI |
| `docs/` | architecture, file formats, task reference, bindings |
| `scripts/` | build / test / lint / package / bench helpers |

## Commands

```sh
cargo build --release -p rai-ffi -p rai-cli          # CPU build
cargo build --release --features cuda -p rai-ffi -p rai-cli   # + CUDA (needs nvcc)
cargo test --workspace                               # unit + end-to-end task tests
cargo test -p rai --features cuda --test cuda        # CPU/GPU parity (needs a GPU)
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all
scripts/test.sh --bindings                           # all bindings that have a toolchain
```

`RAI_CUDA_ARCH` picks the GPU architectures (`native`, `sm_89`, default `all-major`).

## Invariants — do not break

1. **Tensor names and layouts** (documented in `nn/transformer.rs`, `modality/codec.rs`,
   `init.rs`) are a contract with the Python training code in rodasai. Changing
   them breaks every trained model.
2. **File formats** (`docs/FORMATS.md`) are versioned; readers must keep
   accepting older versions.
3. **The C ABI** only grows. Never change an existing signature; bump
   `RAI_ABI_VERSION` for anything incompatible. Panics must not cross it.
4. **User text never becomes special tokens**: template literals are encoded
   with specials, request fields without (`Prompt::push_text(.., false)`).
5. **The engine never reads files or URLs for a request** (`json::decode_media`).
6. RoPE uses the rotate-half layout; GELU is the tanh approximation; norms are
   pre-norm. PyTorch mirrors in rodasai depend on this.
7. Chunk writers clamp to `MAX_TOKENS_PER_CHUNK` (5,410,000).

## Conventions

- Rust 2024, `rustfmt.toml` (max width 120), clippy clean with `-D warnings`.
- Every `unsafe` block has a `// SAFETY:` comment.
- Errors are `rai::Error` with a stable `code()`; add variants sparingly.
- New tasks are data (a spec), not code, whenever possible.
- Tests: unit tests next to the code; end-to-end in `crates/rai/tests/` using
  `init::preset("tiny-omni")` models (random weights, fast).
