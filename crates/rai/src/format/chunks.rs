//! `.raic` token chunks: Zstd-compressed token streams, at most
//! [`MAX_TOKENS_PER_CHUNK`] tokens each, plus a dataset `manifest.json`.
//!
//! ```text
//! header (32 bytes, little endian)
//!   0  magic        b"RAIC"
//!   4  version      u16 (= 1)
//!   6  token_bytes  u8  (2 = u16 tokens, 4 = u32 tokens)
//!   7  flags        u8  (reserved, 0)
//!   8  n_tokens     u64
//!   16 n_docs       u64
//!   24 crc32        u32 (CRC-32/IEEE of the uncompressed payload)
//!   28 reserved     u32
//! payload: one Zstd frame containing
//!   doc_offsets  (n_docs + 1) × u64   token index where each document starts
//!   tokens       n_tokens × token_bytes
//! ```

use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Hard upper bound of tokens stored in one chunk.
pub const MAX_TOKENS_PER_CHUNK: usize = 5_410_000;
pub const MAGIC: &[u8; 4] = b"RAIC";
pub const VERSION: u16 = 1;
pub const MANIFEST: &str = "manifest.json";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ChunkWriterOptions {
    /// Tokens per chunk; clamped to `1..=MAX_TOKENS_PER_CHUNK`.
    pub max_tokens: usize,
    /// Zstd level (1..=22). 3 is fast, 19 is small.
    pub zstd_level: i32,
    /// Zstd worker threads (0 = single-threaded).
    pub zstd_workers: u32,
    /// Size of the vocabulary; decides 2- or 4-byte tokens.
    pub vocab_size: usize,
    /// Token appended after every document (usually `<|endoftext|>`).
    pub eos: Option<u32>,
    /// File name prefix.
    pub prefix: String,
}

impl Default for ChunkWriterOptions {
    fn default() -> Self {
        ChunkWriterOptions {
            max_tokens: MAX_TOKENS_PER_CHUNK,
            zstd_level: 9,
            zstd_workers: 0,
            vocab_size: 1 << 20,
            eos: None,
            prefix: "chunk".into(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChunkEntry {
    pub file: String,
    pub n_tokens: u64,
    pub n_docs: u64,
    pub crc32: u32,
    pub bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub format: String,
    pub version: u16,
    pub max_tokens: usize,
    pub token_bytes: u8,
    pub vocab_size: usize,
    pub total_tokens: u64,
    pub total_docs: u64,
    pub chunks: Vec<ChunkEntry>,
}

impl DatasetManifest {
    pub fn load(dir: &Path) -> Result<Self> {
        Ok(serde_json::from_slice(&std::fs::read(dir.join(MANIFEST))?)?)
    }
}

pub struct ChunkWriter {
    dir: PathBuf,
    opts: ChunkWriterOptions,
    token_bytes: u8,
    tokens: Vec<u32>,
    doc_offsets: Vec<u64>,
    manifest: DatasetManifest,
}

impl ChunkWriter {
    /// Open (or continue) a dataset directory. Existing chunks are kept and new
    /// ones are numbered after them.
    pub fn open(dir: impl AsRef<Path>, mut opts: ChunkWriterOptions) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        opts.max_tokens = opts.max_tokens.clamp(1, MAX_TOKENS_PER_CHUNK);
        opts.zstd_level = opts.zstd_level.clamp(1, 22);
        let token_bytes = if opts.vocab_size <= 1 << 16 { 2 } else { 4 };
        let manifest = match DatasetManifest::load(&dir) {
            Ok(m) => {
                if m.token_bytes != token_bytes {
                    return Err(Error::format("existing dataset uses a different token width"));
                }
                m
            }
            Err(_) => DatasetManifest {
                format: "raic".into(),
                version: VERSION,
                max_tokens: opts.max_tokens,
                token_bytes,
                vocab_size: opts.vocab_size,
                total_tokens: 0,
                total_docs: 0,
                chunks: Vec::new(),
            },
        };
        Ok(ChunkWriter { dir, opts, token_bytes, tokens: Vec::new(), doc_offsets: vec![0], manifest })
    }

    /// Append one document. Documents longer than the remaining room are split
    /// across chunks; documents never exceed `max_tokens` per chunk.
    pub fn push_doc(&mut self, ids: &[u32]) -> Result<()> {
        let limit = if self.token_bytes == 2 { 1 << 16 } else { u32::MAX as usize };
        if let Some(bad) = ids.iter().find(|&&t| t as usize >= limit) {
            return Err(Error::format(format!("token {bad} does not fit the dataset token width")));
        }
        let mut rest: Vec<u32> = ids.to_vec();
        if let Some(eos) = self.opts.eos {
            rest.push(eos);
        }
        let mut rest = &rest[..];
        while !rest.is_empty() {
            let room = self.opts.max_tokens - self.tokens.len();
            if room == 0 {
                self.flush()?;
                continue;
            }
            // Start a fresh chunk rather than splitting a doc that would fit whole.
            if rest.len() > room && rest.len() <= self.opts.max_tokens && !self.tokens.is_empty() {
                self.flush()?;
                continue;
            }
            let take = rest.len().min(room);
            self.tokens.extend_from_slice(&rest[..take]);
            self.doc_offsets.push(self.tokens.len() as u64);
            rest = &rest[take..];
        }
        Ok(())
    }

    pub fn pending_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// Write the current chunk to disk (no-op when empty).
    pub fn flush(&mut self) -> Result<()> {
        if self.tokens.is_empty() {
            return Ok(());
        }
        let index = self.manifest.chunks.len();
        let name = format!("{}-{:06}.raic", self.opts.prefix, index);
        let n_docs = (self.doc_offsets.len() - 1) as u64;
        let mut payload = Vec::with_capacity(self.doc_offsets.len() * 8 + self.tokens.len() * 4);
        for o in &self.doc_offsets {
            payload.extend_from_slice(&o.to_le_bytes());
        }
        if self.token_bytes == 2 {
            for t in &self.tokens {
                payload.extend_from_slice(&(*t as u16).to_le_bytes());
            }
        } else {
            for t in &self.tokens {
                payload.extend_from_slice(&t.to_le_bytes());
            }
        }
        let crc = crc32fast::hash(&payload);
        let compressed = {
            let mut enc = zstd::stream::Encoder::new(Vec::new(), self.opts.zstd_level)?;
            if self.opts.zstd_workers > 0 {
                enc.multithread(self.opts.zstd_workers)?;
            }
            enc.include_contentsize(true)?;
            enc.set_pledged_src_size(Some(payload.len() as u64))?;
            enc.write_all(&payload)?;
            enc.finish()?
        };
        let path = self.dir.join(&name);
        let tmp = path.with_extension("raic.tmp");
        {
            let mut f = File::create(&tmp)?;
            f.write_all(MAGIC)?;
            f.write_all(&VERSION.to_le_bytes())?;
            f.write_all(&[self.token_bytes, 0])?;
            f.write_all(&(self.tokens.len() as u64).to_le_bytes())?;
            f.write_all(&n_docs.to_le_bytes())?;
            f.write_all(&crc.to_le_bytes())?;
            f.write_all(&0u32.to_le_bytes())?;
            f.write_all(&compressed)?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, &path)?;
        self.manifest.total_tokens += self.tokens.len() as u64;
        self.manifest.total_docs += n_docs;
        self.manifest.chunks.push(ChunkEntry {
            file: name,
            n_tokens: self.tokens.len() as u64,
            n_docs,
            crc32: crc,
            bytes: (32 + compressed.len()) as u64,
        });
        self.tokens.clear();
        self.doc_offsets.clear();
        self.doc_offsets.push(0);
        self.write_manifest()
    }

    fn write_manifest(&self) -> Result<()> {
        let p = self.dir.join(MANIFEST);
        let tmp = self.dir.join("manifest.json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&self.manifest)?)?;
        std::fs::rename(tmp, p)?;
        Ok(())
    }

    /// Flush the last chunk and return the dataset manifest.
    pub fn finish(mut self) -> Result<DatasetManifest> {
        self.flush()?;
        self.write_manifest()?;
        Ok(self.manifest)
    }
}

/// A decoded chunk.
pub struct Chunk {
    pub tokens: Vec<u32>,
    pub doc_offsets: Vec<u64>,
}

pub fn read_chunk(path: &Path) -> Result<Chunk> {
    let mut f = File::open(path)?;
    let mut h = [0u8; 32];
    f.read_exact(&mut h)?;
    if &h[..4] != MAGIC {
        return Err(Error::format(format!("{} is not a .raic chunk", path.display())));
    }
    let version = u16::from_le_bytes([h[4], h[5]]);
    if version != VERSION {
        return Err(Error::format(format!("unsupported chunk version {version}")));
    }
    let tb = h[6] as usize;
    if tb != 2 && tb != 4 {
        return Err(Error::format("invalid token width"));
    }
    let n_tokens = u64::from_le_bytes(h[8..16].try_into().unwrap()) as usize;
    let n_docs = u64::from_le_bytes(h[16..24].try_into().unwrap()) as usize;
    let crc = u32::from_le_bytes(h[24..28].try_into().unwrap());
    if n_tokens > MAX_TOKENS_PER_CHUNK {
        return Err(Error::format("chunk exceeds the maximum token count"));
    }
    let expected = (n_docs + 1) * 8 + n_tokens * tb;
    let mut payload = Vec::with_capacity(expected);
    zstd::stream::Decoder::new(f)?.take(expected as u64 + 1).read_to_end(&mut payload)?;
    if payload.len() != expected {
        return Err(Error::format("chunk payload has the wrong size"));
    }
    if crc32fast::hash(&payload) != crc {
        return Err(Error::format("chunk checksum mismatch"));
    }
    let doc_offsets =
        payload[..(n_docs + 1) * 8].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    let body = &payload[(n_docs + 1) * 8..];
    let tokens = if tb == 2 {
        body.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).collect()
    } else {
        body.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    Ok(Chunk { tokens, doc_offsets })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_split() {
        let dir = std::env::temp_dir().join(format!("rai-chunks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let opts = ChunkWriterOptions { max_tokens: 10, vocab_size: 1000, eos: Some(0), ..Default::default() };
        let mut w = ChunkWriter::open(&dir, opts).unwrap();
        w.push_doc(&[1, 2, 3]).unwrap(); // 4 with eos
        w.push_doc(&[4, 5, 6, 7, 8, 9]).unwrap(); // 7: does not fit, new chunk
        w.push_doc(&(10..35).collect::<Vec<_>>()).unwrap(); // 26: split
        let m = w.finish().unwrap();
        assert_eq!(m.total_tokens, 4 + 7 + 26);
        assert!(m.chunks.iter().all(|c| c.n_tokens <= 10));
        let all: Vec<u32> = m.chunks.iter().flat_map(|c| read_chunk(&dir.join(&c.file)).unwrap().tokens).collect();
        assert_eq!(&all[..4], &[1, 2, 3, 0]);
        assert_eq!(all.len(), 37);
        let c0 = read_chunk(&dir.join(&m.chunks[0].file)).unwrap();
        assert_eq!(c0.doc_offsets, vec![0, 4]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn max_is_clamped() {
        let dir = std::env::temp_dir().join(format!("rai-chunks-clamp-{}", std::process::id()));
        let w = ChunkWriter::open(&dir, ChunkWriterOptions { max_tokens: usize::MAX, ..Default::default() }).unwrap();
        assert_eq!(w.opts.max_tokens, MAX_TOKENS_PER_CHUNK);
        std::fs::remove_dir_all(&dir).ok();
    }
}
