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
//!
//! `.m.rai` ("Minimalized Compiled RAI Model"): the same image, Zstd-compressed, with the bytes of
//! every tensor split into planes (byte 0 of each element, then byte 1…) so they compress better.
//!
//! ```text
//! offset 0   : b"RAIMINI1"            (8 bytes)
//! offset 8   : u32 LE version         (= 1)
//! offset 12  : u32 LE flags           (bit 0: tensor bytes are split into planes)
//! offset 16  : u64 LE length of the decompressed `.rai` image
//! offset 24  : one Zstd frame: the `.rai` image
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
pub const MINI_MAGIC: &[u8; 8] = b"RAIMINI1";
const MINI_SHUFFLED: u32 = 1;
/// Largest decompressed `.m.rai` image accepted (guards against corrupt length fields).
const MINI_MAX: u64 = 64 << 30;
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

/// Whether `path` is a compressed `.m.rai` (by its magic, whatever its name).
pub fn is_mini(path: &Path) -> Result<bool> {
    let mut magic = [0u8; 8];
    File::open(path)?.read_exact(&mut magic)?;
    Ok(&magic == MINI_MAGIC)
}

fn mini_prefix(f: &mut File) -> Result<(u32, u64)> {
    let mut pre = [0u8; 24];
    f.read_exact(&mut pre)?;
    if &pre[..8] != MINI_MAGIC {
        return Err(Error::format("not a .m.rai model (bad magic)"));
    }
    let version = u32::from_le_bytes(pre[8..12].try_into().unwrap());
    if version != 1 {
        return Err(Error::format(format!("unsupported .m.rai version {version}")));
    }
    let flags = u32::from_le_bytes(pre[12..16].try_into().unwrap());
    let len = u64::from_le_bytes(pre[16..24].try_into().unwrap());
    if len > MINI_MAX {
        return Err(Error::format("decompressed .m.rai image too large"));
    }
    Ok((flags, len))
}

pub fn read_header(path: &Path) -> Result<(Header, usize)> {
    let mut f = File::open(path)?;
    if is_mini(path)? {
        mini_prefix(&mut f)?;
        // Only the start of the frame is decoded: prefix + header of the inner image.
        return parse_header(&mut zstd::stream::read::Decoder::new(f)?, path);
    }
    parse_header(&mut f, path)
}

fn parse_header(f: &mut impl Read, path: &Path) -> Result<(Header, usize)> {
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

/// Splits every element of `bytes` (`elem` bytes each) into planes: byte 0 of all, then byte 1…
fn shuffle(bytes: &[u8], elem: usize) -> Vec<u8> {
    if elem <= 1 || bytes.len() % elem != 0 {
        return bytes.to_vec();
    }
    let n = bytes.len() / elem;
    let mut out = vec![0u8; bytes.len()];
    for (i, e) in bytes.chunks_exact(elem).enumerate() {
        for (j, &b) in e.iter().enumerate() {
            out[j * n + i] = b;
        }
    }
    out
}

fn unshuffle(planes: &[u8], elem: usize) -> Vec<u8> {
    if elem <= 1 || planes.len() % elem != 0 {
        return planes.to_vec();
    }
    let n = planes.len() / elem;
    let mut out = vec![0u8; planes.len()];
    for (j, plane) in planes.chunks_exact(n).enumerate() {
        for (i, &b) in plane.iter().enumerate() {
            out[i * elem + j] = b;
        }
    }
    out
}

/// Bytes per element for the plane split (q8_0: one 34-byte block).
fn element_bytes(dtype: DType) -> usize {
    match dtype {
        DType::F32 => 4,
        DType::F16 | DType::Bf16 => 2,
        DType::Q8_0 => crate::tensor::Q8_BLOCK_BYTES,
        DType::Q4K => crate::tensor::Q4K_BLOCK_BYTES,
    }
}

impl ModelFile {
    pub fn open(path: &Path, use_mmap: bool) -> Result<Self> {
        if is_mini(path)? {
            return Self::open_mini(path);
        }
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

    /// A `.m.rai`: decompressed into memory (it cannot be memory-mapped).
    fn open_mini(path: &Path) -> Result<Self> {
        let mut f = File::open(path)?;
        let (flags, len) = mini_prefix(&mut f)?;
        let mut image = Vec::with_capacity(len as usize);
        zstd::stream::read::Decoder::new(f)?.take(len + 1).read_to_end(&mut image)?;
        if image.len() as u64 != len {
            return Err(Error::format(format!("{}: truncated or corrupt .m.rai", path.display())));
        }
        let (header, data_start) = parse_header(&mut &image[..], path)?;
        let mut tensors = BTreeMap::new();
        for (name, info) in header.tensors {
            let start = data_start + info.offset;
            let bytes = image
                .get(start..start + info.nbytes)
                .ok_or_else(|| Error::format(format!("tensor '{name}' points past end of image")))?;
            let bytes =
                if flags & MINI_SHUFFLED != 0 { unshuffle(bytes, element_bytes(info.dtype)) } else { bytes.to_vec() };
            let t = Tensor::new(info.dtype, info.shape, Storage::from_bytes(&bytes))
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

    /// The `.rai` image (tensor bytes split into planes when `planes`).
    fn emit(&self, w: &mut impl Write, planes: bool) -> Result<()> {
        let mut index = BTreeMap::new();
        let mut off = 0usize;
        for (name, dtype, shape, bytes) in &self.tensors {
            index.insert(
                name.clone(),
                TensorInfo { dtype: *dtype, shape: shape.clone(), offset: off, nbytes: bytes.len() },
            );
            off = align(off + bytes.len());
        }
        let header = Header { manifest: self.manifest.clone(), tensors: index };
        let hbytes = serde_json::to_vec(&header)?;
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
        for (_, dtype, _, bytes) in &self.tensors {
            if planes {
                w.write_all(&shuffle(bytes, element_bytes(*dtype)))?;
            } else {
                w.write_all(bytes)?;
            }
            pos += bytes.len();
            let pad = align(pos - data_start) + data_start - pos;
            w.write_all(&vec![0u8; pad])?;
            pos += pad;
        }
        Ok(())
    }

    pub fn write(self, path: &Path) -> Result<()> {
        let tmp = path.with_extension("rai.tmp");
        {
            let mut w = BufWriter::new(File::create(&tmp)?);
            self.emit(&mut w, false)?;
            w.flush()?;
            w.get_ref().sync_all()?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Writes a compressed `.m.rai` (Zstd `level`, every core).
    pub fn write_mini(self, path: &Path, level: i32) -> Result<()> {
        let mut image = Vec::new();
        self.emit(&mut image, true)?;
        let tmp = path.with_extension("rai.tmp");
        {
            let mut w = BufWriter::new(File::create(&tmp)?);
            w.write_all(MINI_MAGIC)?;
            w.write_all(&1u32.to_le_bytes())?;
            w.write_all(&MINI_SHUFFLED.to_le_bytes())?;
            w.write_all(&(image.len() as u64).to_le_bytes())?;
            let mut z = zstd::stream::write::Encoder::new(&mut w, level)?;
            let threads = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1);
            z.multithread(threads)?;
            z.include_contentsize(true)?;
            z.set_pledged_src_size(Some(image.len() as u64))?;
            z.write_all(&image)?;
            z.finish()?;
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

/// Storage of one tensor when a model is converted to `want`.
///
/// q4_k keeps the token embeddings and the output head in q8_0 (the most sensitive matrices, as
/// GGUF's Q4_K_M keeps them in more bits); rows that are not a multiple of the block wide fall
/// back to the next format that fits (q4_k → q8_0 → f16).
fn target_dtype(name: &str, t: &Tensor, want: DType) -> DType {
    if !quantizable(name, t) {
        return if t.dtype.is_quantized() { DType::F32 } else { t.dtype };
    }
    let mut want = want;
    if want == DType::Q4K
        && (name.ends_with("tok_embeddings.weight") || name.ends_with(".output.weight") || t.cols() % 256 != 0)
    {
        want = DType::Q8_0;
    }
    if want == DType::Q8_0 && t.cols() % 32 != 0 { DType::F16 } else { want }
}

/// How `convert` re-encodes a model.
#[derive(Clone, Debug)]
pub struct ConvertOptions {
    /// Storage of quantizable weight matrices (ignored for the large ones when `optimize`).
    pub dtype: DType,
    /// Faster model, nearly the same outputs: weight matrices of at least `OPTIMIZE_MIN_NUMEL`
    /// values (embeddings / output head, large layers) in q8_0, smaller ones in f16.
    pub optimize: bool,
    /// Write a compressed `.m.rai` (also chosen by a `.m.rai` destination name).
    pub compress: bool,
    /// Zstd level of `.m.rai` files.
    pub level: i32,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        ConvertOptions { dtype: DType::Q8_0, optimize: false, compress: false, level: 19 }
    }
}

/// Matrices this large go to q8_0 with `optimize` (memory-bound: halving their bytes pays).
pub const OPTIMIZE_MIN_NUMEL: usize = 1 << 20;

/// Re-encode a model file, e.g. to `q8_0` or `f16`. Returns a short summary.
pub fn convert(src: &Path, dst: &Path, dtype: DType, manifest_patch: Option<&Value>) -> Result<Value> {
    convert_with(src, dst, &ConvertOptions { dtype, ..Default::default() }, manifest_patch)
}

pub fn convert_with(src: &Path, dst: &Path, o: &ConvertOptions, manifest_patch: Option<&Value>) -> Result<Value> {
    let mf = ModelFile::open(src, true)?;
    let mut manifest = mf.manifest.clone();
    if let Some(p) = manifest_patch {
        crate::json::merge(&mut manifest, p);
    }
    let mut w = ModelWriter::new(manifest);
    let (mut converted, mut kept) = (0usize, 0usize);
    for (name, t) in &mf.tensors {
        let want =
            if o.optimize { if t.numel() >= OPTIMIZE_MIN_NUMEL { DType::Q8_0 } else { DType::F16 } } else { o.dtype };
        let target = target_dtype(name, t, want);
        if target != t.dtype {
            converted += 1;
            w.add_tensor(name, &t.convert(target)?)?;
        } else {
            kept += 1;
            w.add_tensor(name, t)?;
        }
    }
    let compress = o.compress || dst.to_string_lossy().ends_with(".m.rai");
    if compress {
        w.write_mini(dst, o.level)?;
    } else {
        w.write(dst)?;
    }
    let size = std::fs::metadata(dst)?.len();
    let dtype = if o.optimize { "optimized" } else { o.dtype.name() };
    Ok(serde_json::json!({
        "path": dst.display().to_string(),
        "dtype": dtype,
        "compressed": compress,
        "converted": converted,
        "kept": kept,
        "bytes": size,
    }))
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
        // .m.rai: same tensors back, header readable without decompressing everything.
        let mini = dir.join("q.m.rai");
        convert_with(&q, &mini, &ConvertOptions { dtype: DType::Q8_0, ..Default::default() }, None).unwrap();
        assert!(is_mini(&mini).unwrap() && !is_mini(&q).unwrap());
        assert_eq!(read_header(&mini).unwrap().0.manifest["name"], "t");
        let mm = ModelFile::open(&mini, true).unwrap();
        assert_eq!(mm.tensors["a.weight"].bytes(), mq.tensors["a.weight"].bytes());
        assert_eq!(mm.tensors["b"].to_f32_vec(), vec![1.0, 2.0, 3.0]);
        assert!(std::fs::metadata(&mini).unwrap().len() < std::fs::metadata(&q).unwrap().len());
        // optimize: small matrices in f16 (large ones would be q8_0).
        let opt = dir.join("o.rai");
        convert_with(&p, &opt, &ConvertOptions { optimize: true, ..Default::default() }, None).unwrap();
        assert_eq!(ModelFile::open(&opt, false).unwrap().tensors["a.weight"].dtype, DType::F16);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn q4_k_keeps_embeddings_and_odd_widths_in_q8_0() {
        let t = |rows: usize, cols: usize| Tensor::from_f32(vec![rows, cols], &vec![0.5; rows * cols]);
        assert_eq!(target_dtype("lm.layers.0.ffn.w1.weight", &t(64, 512), DType::Q4K), DType::Q4K);
        assert_eq!(target_dtype("lm.layers.0.ffn.w2.weight", &t(64, 544), DType::Q4K), DType::Q8_0);
        assert_eq!(target_dtype("lm.tok_embeddings.weight", &t(64, 512), DType::Q4K), DType::Q8_0);
        assert_eq!(target_dtype("lm.output.weight", &t(64, 512), DType::Q4K), DType::Q8_0);
        assert_eq!(target_dtype("lm.layers.0.ffn.w2.weight", &t(64, 40), DType::Q4K), DType::F16);
        assert_eq!(target_dtype("lm.norm.weight", &t(64, 512), DType::Q4K), DType::F32);
        let q = t(64, 512).convert(DType::Q4K).unwrap();
        assert_eq!(target_dtype("lm.norm.weight", &q, DType::F16), DType::F32);
    }
}
