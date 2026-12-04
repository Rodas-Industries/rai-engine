//! Stable C ABI of rai-engine (`include/rai.h`).
//!
//! Conventions:
//! * strings are UTF-8, NUL-terminated; JSON in, JSON out;
//! * every `char*` returned by the library is freed with `rai_string_free`;
//! * on failure functions return NULL / a non-zero code and, when `err` is not
//!   NULL, store `{"code": "...", "message": "..."}` in `*err`;
//! * panics never cross the boundary.

#![allow(clippy::missing_safety_doc)]

use rai::format::chunks::{self, ChunkWriter, ChunkWriterOptions};
use rai::tensor::DType;
use rai::tokenizer::{Tokenizer, TrainOptions};
use rai::{Engine, Error, LoadOptions};
use serde_json::{Value, json};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

pub const RAI_ABI_VERSION: u32 = 1;

pub struct RaiEngine(Engine);
pub struct RaiTokenizer(Tokenizer);
pub struct RaiChunkWriter(ChunkWriter, Option<Tokenizer>);

/// Streaming callback: `user` is passed back untouched, `event_json` is only
/// valid during the call. Return 0 to continue, non-zero to cancel.
pub type RaiEventCb = Option<unsafe extern "C" fn(user: *mut c_void, event_json: *const c_char) -> c_int>;

fn to_c(s: String) -> *mut c_char {
    CString::new(s.replace('\0', "\u{FFFD}")).map(CString::into_raw).unwrap_or(std::ptr::null_mut())
}

unsafe fn set_err(err: *mut *mut c_char, code: &str, msg: &str) {
    if !err.is_null() {
        // SAFETY: caller passed a valid `char**` or NULL (checked).
        unsafe { *err = to_c(json!({ "code": code, "message": msg }).to_string()) };
    }
}

unsafe fn cstr<'a>(p: *const c_char, what: &str) -> Result<&'a str, Error> {
    if p.is_null() {
        return Err(Error::request(format!("{what} is NULL")));
    }
    // SAFETY: caller guarantees a NUL-terminated string.
    unsafe { CStr::from_ptr(p) }.to_str().map_err(|_| Error::request(format!("{what} is not valid UTF-8")))
}

unsafe fn opt_json(p: *const c_char) -> Result<Value, Error> {
    if p.is_null() {
        return Ok(json!({}));
    }
    // SAFETY: forwarded.
    let s = unsafe { cstr(p, "json") }?;
    if s.trim().is_empty() { Ok(json!({})) } else { Ok(serde_json::from_str(s)?) }
}

/// Run `f`, converting errors and panics into the `err` out-parameter.
fn guard<T>(err: *mut *mut c_char, fallback: T, f: impl FnOnce() -> Result<T, Error>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            // SAFETY: err is NULL or valid.
            unsafe { set_err(err, e.code(), &e.to_string()) };
            fallback
        }
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "unknown panic".into());
            // SAFETY: err is NULL or valid.
            unsafe { set_err(err, "panic", &msg) };
            fallback
        }
    }
}

// ------------------------------------------------------------------ general

/// Library version, e.g. "0.1.0". Static string, do not free.
#[unsafe(no_mangle)]
pub extern "C" fn rai_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

#[unsafe(no_mangle)]
pub extern "C" fn rai_abi_version() -> u32 {
    RAI_ABI_VERSION
}

/// Free a string returned by the library (NULL is fine).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_string_free(s: *mut c_char) {
    if !s.is_null() {
        // SAFETY: produced by CString::into_raw in this library.
        drop(unsafe { CString::from_raw(s) });
    }
}

/// Devices visible to this build (JSON).
#[unsafe(no_mangle)]
pub extern "C" fn rai_devices() -> *mut c_char {
    to_c(rai::device::devices().to_string())
}

// ------------------------------------------------------------------- engine

/// Create an engine from a JSON config (NULL or "" = defaults).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_engine_new(config_json: *const c_char, err: *mut *mut c_char) -> *mut RaiEngine {
    guard(err, std::ptr::null_mut(), || {
        // SAFETY: forwarded.
        let cfg = if config_json.is_null() { "" } else { unsafe { cstr(config_json, "config_json") }? };
        Ok(Box::into_raw(Box::new(RaiEngine(Engine::from_json(cfg)?))))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_engine_free(e: *mut RaiEngine) {
    if !e.is_null() {
        // SAFETY: produced by rai_engine_new.
        drop(unsafe { Box::from_raw(e) });
    }
}

unsafe fn engine<'a>(e: *const RaiEngine) -> Result<&'a Engine, Error> {
    if e.is_null() {
        return Err(Error::request("engine is NULL"));
    }
    // SAFETY: produced by rai_engine_new and not freed (caller contract).
    Ok(unsafe { &(*e).0 })
}

/// Load (or hot-replace) a model. Returns model info JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_engine_load_model(
    e: *const RaiEngine,
    name: *const c_char,
    path: *const c_char,
    options_json: *const c_char,
    err: *mut *mut c_char,
) -> *mut c_char {
    guard(err, std::ptr::null_mut(), || {
        // SAFETY: forwarded pointers.
        let (eng, name, path, opts) =
            unsafe { (engine(e)?, cstr(name, "name")?, cstr(path, "path")?, opt_json(options_json)?) };
        let opts: LoadOptions = serde_json::from_value(opts)?;
        Ok(to_c(eng.load_model(name, path, &opts)?.to_string()))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_engine_unload_model(
    e: *const RaiEngine,
    name: *const c_char,
    err: *mut *mut c_char,
) -> c_int {
    guard(err, 1, || {
        // SAFETY: forwarded.
        unsafe { engine(e)?.unload_model(cstr(name, "name")?)? };
        Ok(0)
    })
}

/// Atomically rename a loaded model (replacing `to`), for validate-then-swap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_engine_rename_model(
    e: *const RaiEngine,
    from: *const c_char,
    to: *const c_char,
    err: *mut *mut c_char,
) -> c_int {
    guard(err, 1, || {
        // SAFETY: forwarded.
        unsafe { engine(e)?.rename_model(cstr(from, "from")?, cstr(to, "to")?)? };
        Ok(0)
    })
}

/// Engine, devices and loaded models (JSON).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_engine_info(e: *const RaiEngine, err: *mut *mut c_char) -> *mut c_char {
    // SAFETY: forwarded.
    guard(err, std::ptr::null_mut(), || Ok(to_c(unsafe { engine(e)? }.info().to_string())))
}

struct CbCtx {
    cb: unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int,
    user: *mut c_void,
}
// SAFETY: the caller of rai_engine_run promises the callback may be invoked
// from engine worker threads (documented in rai.h); calls are serialized.
unsafe impl Send for CbCtx {}

impl CbCtx {
    fn call(&self, ev: &Value) -> bool {
        let s = to_c(ev.to_string());
        // SAFETY: callback contract; `s` lives for the duration of the call.
        let rc = unsafe { (self.cb)(self.user, s) };
        // SAFETY: produced above.
        unsafe { rai_string_free(s) };
        rc == 0
    }
}

/// Run a task. `cb` (may be NULL) receives streaming events and may cancel.
/// Returns the result JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_engine_run(
    e: *const RaiEngine,
    task: *const c_char,
    request_json: *const c_char,
    cb: RaiEventCb,
    user: *mut c_void,
    err: *mut *mut c_char,
) -> *mut c_char {
    guard(err, std::ptr::null_mut(), || {
        // SAFETY: forwarded.
        let (eng, task, req) = unsafe { (engine(e)?, cstr(task, "task")?, opt_json(request_json)?) };
        let result = match cb {
            Some(cb) => {
                let ctx = CbCtx { cb, user };
                let mut f = move |ev: &Value| ctx.call(ev);
                eng.run(task, &req, Some(&mut f))?
            }
            None => eng.run(task, &req, None)?,
        };
        Ok(to_c(result.to_string()))
    })
}

// ---------------------------------------------------------------- pipelines

/// Context handed to a pipeline callback; valid only during that callback.
pub struct RaiPipelineCtx {
    pc: *const std::ffi::c_void,
    result: Option<Value>,
    error: Option<String>,
}

/// Pipeline callback: return 0 after `rai_pipeline_set_result`, non-zero on
/// failure (optionally after `rai_pipeline_set_error`).
pub type RaiPipelineCb =
    Option<unsafe extern "C" fn(user: *mut c_void, ctx: *mut RaiPipelineCtx, request_json: *const c_char) -> c_int>;

struct FfiPipeline {
    cb: unsafe extern "C" fn(*mut c_void, *mut RaiPipelineCtx, *const c_char) -> c_int,
    user: *mut c_void,
}

// SAFETY: the registrant promises the callback and `user` may be used from
// engine worker threads (documented in rai.h).
unsafe impl Send for FfiPipeline {}
unsafe impl Sync for FfiPipeline {}

impl rai::tasks::plugin::Pipeline for FfiPipeline {
    fn run(&self, pc: &rai::tasks::plugin::PluginContext<'_, '_>, request: &Value) -> rai::Result<Value> {
        let mut slot = RaiPipelineCtx {
            pc: (pc as *const rai::tasks::plugin::PluginContext<'_, '_>).cast(),
            result: None,
            error: None,
        };
        let req = CString::new(request.to_string().replace('\0', "\u{FFFD}")).unwrap_or_default();
        // SAFETY: callback contract; `slot` and `req` outlive the call.
        let rc = unsafe { (self.cb)(self.user, &mut slot, req.as_ptr()) };
        match (rc, slot.result, slot.error) {
            (0, Some(v), _) => Ok(v),
            (0, None, _) => Err(Error::model("pipeline returned without calling rai_pipeline_set_result")),
            (_, _, Some(e)) => Err(Error::model(format!("pipeline failed: {e}"))),
            (rc, _, None) => Err(Error::model(format!("pipeline failed with code {rc}"))),
        }
    }
}

/// Register (or replace) a pipeline implemented by `cb`. See `kind = "plugin"` tasks.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_engine_register_pipeline(
    e: *const RaiEngine,
    name: *const c_char,
    cb: RaiPipelineCb,
    user: *mut c_void,
    err: *mut *mut c_char,
) -> c_int {
    guard(err, 1, || {
        let cb = cb.ok_or_else(|| Error::request("callback is NULL"))?;
        // SAFETY: forwarded.
        let (eng, name) = unsafe { (engine(e)?, cstr(name, "name")?) };
        eng.register_pipeline(name, std::sync::Arc::new(FfiPipeline { cb, user }))?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_engine_unregister_pipeline(
    e: *const RaiEngine,
    name: *const c_char,
    err: *mut *mut c_char,
) -> c_int {
    guard(err, 1, || {
        // SAFETY: forwarded.
        unsafe { engine(e)?.unregister_pipeline(cstr(name, "name")?)? };
        Ok(0)
    })
}

unsafe fn pipeline_ctx<'a>(ctx: *mut RaiPipelineCtx) -> Result<&'a mut RaiPipelineCtx, Error> {
    if ctx.is_null() {
        return Err(Error::request("pipeline context is NULL"));
    }
    // SAFETY: produced by FfiPipeline::run and only valid during the callback.
    Ok(unsafe { &mut *ctx })
}

/// Call an engine helper from a pipeline: ops `task`, `hidden`, `head`,
/// `generate`, `logprob`, `tensor`, `config`, `params`, `model`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_pipeline_call(
    ctx: *mut RaiPipelineCtx,
    op: *const c_char,
    args_json: *const c_char,
    err: *mut *mut c_char,
) -> *mut c_char {
    guard(err, std::ptr::null_mut(), || {
        // SAFETY: forwarded; `pc` points to a live PluginContext during the callback.
        let (slot, op, args) = unsafe { (pipeline_ctx(ctx)?, cstr(op, "op")?, opt_json(args_json)?) };
        let pc = unsafe { &*(slot.pc as *const rai::tasks::plugin::PluginContext<'_, '_>) };
        Ok(to_c(pc.call(op, &args)?.to_string()))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_pipeline_set_result(
    ctx: *mut RaiPipelineCtx,
    result_json: *const c_char,
    err: *mut *mut c_char,
) -> c_int {
    guard(err, 1, || {
        // SAFETY: forwarded.
        let (slot, v) = unsafe { (pipeline_ctx(ctx)?, opt_json(result_json)?) };
        slot.result = Some(v);
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_pipeline_set_error(ctx: *mut RaiPipelineCtx, message: *const c_char) -> c_int {
    guard(std::ptr::null_mut(), 1, || {
        // SAFETY: forwarded.
        let (slot, msg) = unsafe { (pipeline_ctx(ctx)?, cstr(message, "message")?) };
        slot.error = Some(msg.to_string());
        Ok(0)
    })
}

/// Stream an event to the caller of the task. Returns 0 to continue, 1 when cancelled.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_pipeline_emit(ctx: *mut RaiPipelineCtx, event_json: *const c_char) -> c_int {
    guard(std::ptr::null_mut(), 1, || {
        // SAFETY: forwarded.
        let (slot, ev) = unsafe { (pipeline_ctx(ctx)?, opt_json(event_json)?) };
        let pc = unsafe { &*(slot.pc as *const rai::tasks::plugin::PluginContext<'_, '_>) };
        Ok(if pc.emit(ev) { 0 } else { 1 })
    })
}

// ------------------------------------------------------------------- models

/// Convert a model file (e.g. to q4_k/q8_0/f16). options: `{"dtype": "q8_0", "manifest": {...patch}}`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_model_convert(
    src: *const c_char,
    dst: *const c_char,
    options_json: *const c_char,
    err: *mut *mut c_char,
) -> *mut c_char {
    guard(err, std::ptr::null_mut(), || {
        // SAFETY: forwarded.
        let (src, dst, opts) = unsafe { (cstr(src, "src")?, cstr(dst, "dst")?, opt_json(options_json)?) };
        let o = rai::format::model_file::ConvertOptions {
            dtype: DType::parse(opts.get("dtype").and_then(Value::as_str).unwrap_or("q8_0"))?,
            optimize: opts.get("optimize").and_then(Value::as_bool).unwrap_or(false),
            compress: opts.get("compress").and_then(Value::as_bool).unwrap_or(false),
            level: opts.get("level").and_then(Value::as_i64).map_or(19, |l| l.clamp(1, 22) as i32),
        };
        let out = rai::format::model_file::convert_with(Path::new(src), Path::new(dst), &o, opts.get("manifest"))?;
        Ok(to_c(out.to_string()))
    })
}

/// Manifest and tensor index of a model file, without loading weights.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_model_inspect(path: *const c_char, err: *mut *mut c_char) -> *mut c_char {
    guard(err, std::ptr::null_mut(), || {
        // SAFETY: forwarded.
        let path = unsafe { cstr(path, "path")? };
        let (h, _) = rai::format::model_file::read_header(Path::new(path))?;
        Ok(to_c(serde_json::to_string(&h)?))
    })
}

/// Write a randomly initialized model. options: `{"preset": "tiny-omni"}` or
/// `{"manifest": {...}}`, plus `"seed"`, `"dtype"`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_model_init(
    path: *const c_char,
    options_json: *const c_char,
    err: *mut *mut c_char,
) -> *mut c_char {
    guard(err, std::ptr::null_mut(), || {
        // SAFETY: forwarded.
        let (path, opts) = unsafe { (cstr(path, "path")?, opt_json(options_json)?) };
        let manifest = match (opts.get("manifest"), opts.get("preset").and_then(Value::as_str)) {
            (Some(m), _) => m.clone(),
            (None, Some(p)) => rai::init::preset(p)?,
            (None, None) => rai::init::preset("tiny-text")?,
        };
        let seed = opts.get("seed").and_then(Value::as_u64).unwrap_or(0);
        let dtype = DType::parse(opts.get("dtype").and_then(Value::as_str).unwrap_or("f32"))?;
        Ok(to_c(rai::init::init_model(Path::new(path), manifest, seed, dtype)?.to_string()))
    })
}

/// Preset manifest JSON (for building training configs).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_model_preset(name: *const c_char, err: *mut *mut c_char) -> *mut c_char {
    // SAFETY: forwarded.
    guard(err, std::ptr::null_mut(), || Ok(to_c(rai::init::preset(unsafe { cstr(name, "name")? })?.to_string())))
}

/// Media preprocessing without a model (see `rai::modality::preprocess_standalone`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_preprocess(request_json: *const c_char, err: *mut *mut c_char) -> *mut c_char {
    guard(err, std::ptr::null_mut(), || {
        // SAFETY: forwarded.
        let req = unsafe { opt_json(request_json)? };
        Ok(to_c(rai::modality::preprocess_standalone(&req, 256 << 20)?.to_string()))
    })
}

/// Resolved task specs (built-ins merged with `overrides_json`, an object of
/// task name → partial spec). Lets training code render prompts exactly like
/// the engine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_task_specs(overrides_json: *const c_char, err: *mut *mut c_char) -> *mut c_char {
    guard(err, std::ptr::null_mut(), || {
        // SAFETY: forwarded.
        let over = unsafe { opt_json(overrides_json)? };
        let map: std::collections::BTreeMap<String, Value> = serde_json::from_value(over)?;
        let specs = rai::tasks::spec::resolve_specs(&map)?;
        Ok(to_c(serde_json::to_string(&specs)?))
    })
}

// ---------------------------------------------------------------- tokenizer

/// Tokenizer from its JSON, from a `.rai` model, or from a `.json` file path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_tokenizer_load(source: *const c_char, err: *mut *mut c_char) -> *mut RaiTokenizer {
    guard(err, std::ptr::null_mut(), || {
        // SAFETY: forwarded.
        let s = unsafe { cstr(source, "source")? };
        let v: Value = if s.trim_start().starts_with('{') {
            serde_json::from_str(s)?
        } else if s.ends_with(".rai") {
            let (h, _) = rai::format::model_file::read_header(Path::new(s))?;
            h.manifest.get("tokenizer").cloned().ok_or_else(|| Error::model("model has no tokenizer"))?
        } else {
            serde_json::from_slice(&std::fs::read(s)?)?
        };
        Ok(Box::into_raw(Box::new(RaiTokenizer(Tokenizer::from_json(&v)?))))
    })
}

/// Train a tokenizer from files. options: `{"files": [...], "vocab_size": 32000,
/// "min_frequency": 2, "special_tokens": [], "timestamps": 1501}`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_tokenizer_train(options_json: *const c_char, err: *mut *mut c_char) -> *mut RaiTokenizer {
    guard(err, std::ptr::null_mut(), || {
        // SAFETY: forwarded.
        let opts = unsafe { opt_json(options_json)? };
        let files: Vec<PathBuf> = serde_json::from_value(opts.get("files").cloned().unwrap_or(json!([])))?;
        if files.is_empty() {
            return Err(Error::request("'files' is empty"));
        }
        let topts: TrainOptions = serde_json::from_value(opts)?;
        let texts = rai::tokenizer::read_corpus_files(&files)?;
        Ok(Box::into_raw(Box::new(RaiTokenizer(rai::tokenizer::train(texts, &topts)?))))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_tokenizer_free(t: *mut RaiTokenizer) {
    if !t.is_null() {
        // SAFETY: produced by this library.
        drop(unsafe { Box::from_raw(t) });
    }
}

unsafe fn tok<'a>(t: *const RaiTokenizer) -> Result<&'a Tokenizer, Error> {
    if t.is_null() {
        return Err(Error::request("tokenizer is NULL"));
    }
    // SAFETY: produced by this library.
    Ok(unsafe { &(*t).0 })
}

/// Tokenizer JSON (save it to a file to reuse it).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_tokenizer_to_json(t: *const RaiTokenizer, err: *mut *mut c_char) -> *mut c_char {
    // SAFETY: forwarded.
    guard(err, std::ptr::null_mut(), || Ok(to_c(unsafe { tok(t)? }.to_json().to_string())))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_tokenizer_vocab_size(t: *const RaiTokenizer) -> usize {
    // SAFETY: forwarded.
    unsafe { tok(t) }.map(|t| t.vocab_size()).unwrap_or(0)
}

/// Encode text. `*ids` must be freed with `rai_ids_free(*ids, *n)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_tokenizer_encode(
    t: *const RaiTokenizer,
    text: *const c_char,
    allow_special: c_int,
    ids: *mut *mut u32,
    n: *mut usize,
    err: *mut *mut c_char,
) -> c_int {
    guard(err, 1, || {
        if ids.is_null() || n.is_null() {
            return Err(Error::request("ids/n are NULL"));
        }
        // SAFETY: forwarded.
        let v = unsafe { tok(t)?.encode(cstr(text, "text")?, allow_special != 0) };
        let b = v.into_boxed_slice();
        // SAFETY: out-parameters checked non-NULL.
        unsafe {
            *n = b.len();
            *ids = Box::into_raw(b).cast();
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_ids_free(ids: *mut u32, n: usize) {
    if !ids.is_null() {
        // SAFETY: produced by Box<[u32]> of length n in this library.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ids, n)) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_u64_free(p: *mut u64, n: usize) {
    if !p.is_null() {
        // SAFETY: produced by Box<[u64]> of length n in this library.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_tokenizer_decode(
    t: *const RaiTokenizer,
    ids: *const u32,
    n: usize,
    render_special: c_int,
    err: *mut *mut c_char,
) -> *mut c_char {
    guard(err, std::ptr::null_mut(), || {
        let slice: &[u32] = if n == 0 {
            &[]
        } else if ids.is_null() {
            return Err(Error::request("ids is NULL"));
        } else {
            // SAFETY: caller provides n valid ids.
            unsafe { std::slice::from_raw_parts(ids, n) }
        };
        // SAFETY: forwarded.
        Ok(to_c(unsafe { tok(t)? }.decode(slice, render_special != 0)))
    })
}

// ------------------------------------------------------------------- chunks

/// Max tokens per chunk (5,410,000).
#[unsafe(no_mangle)]
pub extern "C" fn rai_chunk_max_tokens() -> usize {
    chunks::MAX_TOKENS_PER_CHUNK
}

/// Open (or continue) a chunk dataset. `t` may be NULL if you only push ids.
/// options: `{"max_tokens", "zstd_level", "zstd_workers", "vocab_size", "eos", "prefix"}`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_chunk_writer_open(
    dir: *const c_char,
    t: *const RaiTokenizer,
    options_json: *const c_char,
    err: *mut *mut c_char,
) -> *mut RaiChunkWriter {
    guard(err, std::ptr::null_mut(), || {
        // SAFETY: forwarded.
        let (dir, mut opts) = unsafe { (cstr(dir, "dir")?, opt_json(options_json)?) };
        // SAFETY: t is NULL or valid.
        let tk = if t.is_null() { None } else { Some(unsafe { tok(t)? }.clone()) };
        if let Some(tk) = &tk {
            if opts.get("vocab_size").is_none() {
                opts["vocab_size"] = json!(tk.vocab_size());
            }
            if opts.get("eos").is_none() {
                opts["eos"] = json!(tk.special("<|endoftext|>"));
            }
        }
        let o: ChunkWriterOptions = serde_json::from_value(opts)?;
        Ok(Box::into_raw(Box::new(RaiChunkWriter(ChunkWriter::open(dir, o)?, tk))))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_chunk_writer_push_ids(
    w: *mut RaiChunkWriter,
    ids: *const u32,
    n: usize,
    err: *mut *mut c_char,
) -> c_int {
    guard(err, 1, || {
        if w.is_null() || (ids.is_null() && n > 0) {
            return Err(Error::request("writer/ids is NULL"));
        }
        let slice = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(ids, n) } };
        // SAFETY: produced by rai_chunk_writer_open.
        unsafe { (*w).0.push_doc(slice)? };
        Ok(0)
    })
}

/// Encode `text` with the writer's tokenizer and append it as one document.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_chunk_writer_push_text(
    w: *mut RaiChunkWriter,
    text: *const c_char,
    err: *mut *mut c_char,
) -> c_int {
    guard(err, 1, || {
        if w.is_null() {
            return Err(Error::request("writer is NULL"));
        }
        // SAFETY: produced by rai_chunk_writer_open.
        let w = unsafe { &mut *w };
        let tk = w.1.as_ref().ok_or_else(|| Error::request("writer was opened without a tokenizer"))?;
        // SAFETY: forwarded.
        let ids = tk.encode(unsafe { cstr(text, "text")? }, false);
        w.0.push_doc(&ids)?;
        Ok(0)
    })
}

/// Flush, write the manifest, free the writer; returns the manifest JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_chunk_writer_finish(w: *mut RaiChunkWriter, err: *mut *mut c_char) -> *mut c_char {
    guard(err, std::ptr::null_mut(), || {
        if w.is_null() {
            return Err(Error::request("writer is NULL"));
        }
        // SAFETY: produced by rai_chunk_writer_open; consumed here.
        let w = unsafe { Box::from_raw(w) };
        Ok(to_c(serde_json::to_string(&w.0.finish()?)?))
    })
}

/// Read a chunk. Free outputs with `rai_ids_free` / `rai_u64_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rai_chunk_read(
    path: *const c_char,
    ids: *mut *mut u32,
    n: *mut usize,
    doc_offsets: *mut *mut u64,
    n_offsets: *mut usize,
    err: *mut *mut c_char,
) -> c_int {
    guard(err, 1, || {
        if ids.is_null() || n.is_null() {
            return Err(Error::request("ids/n are NULL"));
        }
        // SAFETY: forwarded.
        let c = chunks::read_chunk(Path::new(unsafe { cstr(path, "path")? }))?;
        let t = c.tokens.into_boxed_slice();
        // SAFETY: out-parameters checked.
        unsafe {
            *n = t.len();
            *ids = Box::into_raw(t).cast();
            if !doc_offsets.is_null() && !n_offsets.is_null() {
                let o = c.doc_offsets.into_boxed_slice();
                *n_offsets = o.len();
                *doc_offsets = Box::into_raw(o).cast();
            }
        }
        Ok(0)
    })
}
