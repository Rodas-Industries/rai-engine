//! # rai-engine
//!
//! A multimodal transformer inference engine. Everything a model needs at run
//! time lives here: tensors and quantization, CPU kernels (and CUDA kernels with
//! the `cuda` feature), the `.rai` model container, Zstd token chunks, a
//! byte-level BPE tokenizer, media preprocessing (image, audio, video, 3D) and
//! a data-driven task system (chat, vision, generation, editing, STT, ...).
//!
//! The public surface is deliberately JSON-in / JSON-out ([`Engine::run`]) so
//! that the C ABI (`rai-ffi`) and every language binding stay tiny.

pub mod device;
pub mod engine;
pub mod error;
pub mod format;
pub mod init;
pub mod json;
pub mod modality;
pub mod model;
pub mod nn;
pub mod ops;
pub mod quant;
pub mod rng;
pub mod sampling;
pub mod simd;
pub mod tasks;
pub mod tensor;
pub mod tokenizer;

pub use engine::{Engine, EngineConfig, LoadOptions};
pub use error::{Error, Result};
pub use format::chunks::{ChunkWriter, ChunkWriterOptions, MAX_TOKENS_PER_CHUNK};
pub use model::{Manifest, Model};
pub use tokenizer::Tokenizer;

/// Engine version (crate version).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
