//! Neural network building blocks: configs, the transformer stack (used for
//! language models *and* modality encoders), linear heads and the optional
//! CUDA execution plan.

pub mod config;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod head;
pub mod transformer;

pub use config::*;
pub use head::Head;
pub use transformer::{ForwardOut, KvCache, Linear, Logits, Norm, Transformer};
