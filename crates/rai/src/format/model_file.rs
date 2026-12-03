//! `.rai` model container.
//!
//! ```text
//! offset 0   : b"RAIMODEL"            (8 bytes)
//! offset 8   : u32 LE format version  (= 1)
//! offset 12  : u32 LE reserved        (= 0)
//! offset 16  : u64 LE header length H
//! offset 24  : header, UTF-8 JSON, H bytes
//!              { "manifest": {...}, "tensors": { name: {dtype, shape, offset, nbytes} } }
//! then       : zero padding up to a multiple of 64
//! data start : tensor bytes; every `offset` is relative to data start and is
//!              a multiple of 64, little-endian values.
//! ```

use crate::tensor::{DType, Storage, Tensor};
use crate::{Error, Result};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

pub const MAGIC: &[u8; 8] = b"RAIMODEL";
pub const VERSION: u32 = 1;
pub const ALIGN: usize = 64;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub nbytes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Header {
    pub manifest: Value,
    pub tensors: BTreeMap<String, TensorInfo>,
}

/// An opened model file. Tensors borrow from the memory map (zero copy) unless
/// the file was read with `mmap = false`.
pub struct ModelFile {
    pub manifest: Value,
    pub tensors: BTreeMap<String, Tensor>,
}

fn align(n: usize) -> usize {
    n.div_ceil(ALIGN) * ALIGN
}

pub fn read_header(path: &Path) -> Result<(Header, usize)> {
    let mut f = File::open(path)?;
    let mut pre = [0u8; 24];
    f.read_exact(&mut pre)?;
    if &pre[..8] != MAGIC {
        return Err(Error::format(format!("{} is not a .rai model (bad magic)", path.display())));
    }
    let version = u32::from_le_bytes(pre[8..12].try_into().unwrap());
    if version != VERSION {
        return Err(Error::format(format!("unsupported .rai version {version}")));
    }
    let hlen = u64::from_le_bytes(pre[16..24].try_into().unwrap()) as usize;
    if hlen > 512 << 20 {
        return Err(Error::format("header too large"));
    }
    let mut hbuf = vec![0u8; hlen];
    f.read_exact(&mut hbuf)?;
    let header: Header = serde_json::from_slice(&hbuf)?;
    Ok((header, align(24 + hlen)))
}

impl ModelFile {
    pub fn open(path: &Path, use_mmap: bool) -> Result<Self> {
        let (header, data_start) = read_header(path)?;
        let file = File::open(path)?;
        let file_len = file.metadata()?.len() as usize;
        let map = if use_mmap {
            // SAFETY: the file is opened read-only; callers must not truncate
            // model files while they are loaded (documented in SECURITY.md).
            Some(Arc::new(unsafe { Mmap::map(&file)? }))
        } else {
            None
        };
        let owned = if use_mmap { None } else { Some(std::fs::read(path)?) };
        let mut tensors = BTreeMap::new();
        for (name, info) in header.tensors {
            let start = data_start + info.offset;
            let end = start + info.nbytes;
            if end > file_len {
                return Err(Error::format(format!("tensor '{name}' points past end of file")));
            }
            let storage = match &map {
                Some(m) => Storage::Mapped { map: m.clone(), offset: start, len: info.nbytes },
                None => Storage::from_bytes(&owned.as_ref().unwrap()[start..end]),
            };
            let t = Tensor::new(info.dtype, info.shape, storage)
                .map_err(|e| Error::format(format!("tensor '{name}': {e}")))?;
            tensors.insert(name, t);
        }
        Ok(ModelFile { manifest: header.manifest, tensors })
    }
}

/// Streaming writer for `.rai` files (writes to `<path>.tmp` then renames, so
/// readers never observe a half-written model).
pub struct ModelWriter {
    pub manifest: Value,
    tensors: Vec<(String, DType, Vec<usize>, Vec<u8>)>,
}

impl ModelWriter {
    pub fn new(manifest: Value) -> Self {
        ModelWriter { manifest, tensors: Vec::new() }
    }

    pub fn add_raw(&mut self, name: &str, dtype: DType, shape: Vec<usize>, bytes: Vec<u8>) -> Result<()> {
        let numel: usize = shape.iter().product();
        if dtype.storage_bytes(numel) != bytes.len() {
            return Err(Error::format(format!("tensor '{name}': byte size does not match shape")));
        }
        self.tensors.push((name.to_string(), dtype, shape, bytes));
        Ok(())
    }

    pub fn add_f32(&mut self, name: &str, shape: Vec<usize>, data: &[f32], dtype: DType) -> Result<()> {
        let cols = *shape.last().unwrap_or(&1);
        let bytes = crate::tensor::encode_f32(data, cols, dtype)?;
        self.add_raw(name, dtype, shape, bytes)
    }

    pub fn add_tensor(&mut self, name: &str, t: &Tensor) -> Result<()> {
        self.add_raw(name, t.dtype, t.shape.clone(), t.bytes().to_vec())
    }

    pub fn write(self, path: &Path) -> Result<()> {
        let mut index = BTreeMap::new();
        let mut off = 0usize;
        for (name, dtype, shape, bytes) in &self.tensors {
            index.insert(
                name.clone(),
                TensorInfo { dtype: *dtype, shape: shape.clone(), offset: off, nbytes: bytes.len() },
            );
            off = align(off + bytes.len());
        }
        let header = Header { manifest: self.manifest, tensors: index };
        let hbytes = serde_json::to_vec(&header)?;
        let tmp = path.with_extension("rai.tmp");
        {
            let mut w = BufWriter::new(File::create(&tmp)?);
            w.write_all(MAGIC)?;
            w.write_all(&VERSION.to_le_bytes())?;
            w.write_all(&0u32.to_le_bytes())?;
            w.write_all(&(hbytes.len() as u64).to_le_bytes())?;
            w.write_all(&hbytes)?;
            let mut pos = 24 + hbytes.len();
            let pad = align(pos) - pos;
            w.write_all(&vec![0u8; pad])?;
            pos += pad;
            let data_start = pos;
            for (_, _, _, bytes) in &self.tensors {
                w.write_all(bytes)?;
                pos += bytes.len();
                let pad = align(pos - data_start) + data_start - pos;
                w.write_all(&vec![0u8; pad])?;
                pos += pad;
            }
            w.flush()?;
            w.get_ref().sync_all()?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
}

/// Which tensors get quantized on conversion: 2-D weight matrices only
/// (norms, biases, embeddings of positions, codebooks stay in f32/f16).
fn quantizable(name: &str, t: &Tensor) -> bool {
    t.shape.len() == 2 && name.ends_with(".weight") && !name.contains("norm") && t.shape[0] >= 16 && t.cols() >= 32
}

/// Re-encode a model file, e.g. to `q8_0` or `f16`. Returns a short summary.
pub fn convert(src: &Path, dst: &Path, dtype: DType, manifest_patch: Option<&Value>) -> Result<Value> {
    let mf = ModelFile::open(src, true)?;
    let mut manifest = mf.manifest.clone();
    if let Some(p) = manifest_patch {
        crate::json::merge(&mut manifest, p);
    }
    let mut w = ModelWriter::new(manifest);
    let (mut converted, mut kept) = (0usize, 0usize);
    for (name, t) in &mf.tensors {
        let target = if quantizable(name, t) {
            if dtype == DType::Q8_0 && t.cols() % 32 != 0 { DType::F16 } else { dtype }
        } else if t.dtype == DType::Q8_0 {
            DType::F32
        } else {
            t.dtype
        };
        if target != t.dtype {
            converted += 1;
            w.add_tensor(name, &t.convert(target)?)?;
        } else {
            kept += 1;
            w.add_tensor(name, t)?;
        }
    }
    w.write(dst)?;
    let size = std::fs::metadata(dst)?.len();
    Ok(serde_json::json!({ "path": dst.display().to_string(), "dtype": dtype.name(),
        "converted": converted, "kept": kept, "bytes": size }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let dir = std::env::temp_dir().join(format!("rai-mf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.rai");
        let mut w = ModelWriter::new(serde_json::json!({"name": "t"}));
        let data: Vec<f32> = (0..64 * 32).map(|i| i as f32 * 0.01).collect();
        w.add_f32("a.weight", vec![64, 32], &data, DType::F32).unwrap();
        w.add_f32("b", vec![3], &[1.0, 2.0, 3.0], DType::F32).unwrap();
        w.write(&p).unwrap();
        let mf = ModelFile::open(&p, true).unwrap();
        assert_eq!(mf.tensors["a.weight"].f32_slice().unwrap(), &data[..]);
        assert_eq!(mf.tensors["b"].to_f32_vec(), vec![1.0, 2.0, 3.0]);
        let q = dir.join("q.rai");
        convert(&p, &q, DType::Q8_0, None).unwrap();
        let mq = ModelFile::open(&q, false).unwrap();
        assert_eq!(mq.tensors["a.weight"].dtype, DType::Q8_0);
        assert_eq!(mq.tensors["b"].dtype, DType::F32);
        std::fs::remove_dir_all(&dir).ok();
    }
}
