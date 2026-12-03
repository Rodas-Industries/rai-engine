use std::fmt;

/// Every error the engine can return. `code()` gives a stable machine-readable
/// identifier that is forwarded through the C ABI.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid format: {0}")]
    Format(String),
    #[error("invalid request: {0}")]
    Request(String),
    #[error("model error: {0}")]
    Model(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("device error: {0}")]
    Device(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("cancelled")]
    Cancelled,
}

impl Error {
    pub fn code(&self) -> &'static str {
        match self {
            Error::Io(_) => "io",
            Error::Json(_) => "json",
            Error::Format(_) => "format",
            Error::Request(_) => "invalid_request",
            Error::Model(_) => "model",
            Error::Unsupported(_) => "unsupported",
            Error::Device(_) => "device",
            Error::NotFound(_) => "not_found",
            Error::Cancelled => "cancelled",
        }
    }

    pub fn format(msg: impl fmt::Display) -> Self {
        Error::Format(msg.to_string())
    }
    pub fn request(msg: impl fmt::Display) -> Self {
        Error::Request(msg.to_string())
    }
    pub fn model(msg: impl fmt::Display) -> Self {
        Error::Model(msg.to_string())
    }
    pub fn unsupported(msg: impl fmt::Display) -> Self {
        Error::Unsupported(msg.to_string())
    }
    pub fn device(msg: impl fmt::Display) -> Self {
        Error::Device(msg.to_string())
    }
    pub fn not_found(msg: impl fmt::Display) -> Self {
        Error::NotFound(msg.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
