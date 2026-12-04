//! `rai` — command line tool for rai-engine.

use clap::{Parser, Subcommand};
use rai::format::chunks::{self, ChunkWriter, ChunkWriterOptions};
use rai::tensor::DType;
use rai::{Engine, EngineConfig, LoadOptions};
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser)]
#[command(name = "rai", version, about = "rai-engine command line tool")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone)]
struct DeviceArgs {
    /// auto | cpu | gpu | hybrid
    #[arg(long, default_value = "auto")]
    device: String,
    /// Hybrid mode: layers on the GPU.
    #[arg(long)]
    gpu_layers: Option<usize>,
    /// CUDA device index.
    #[arg(long, default_value_t = 0)]
    gpu: usize,
    /// CPU threads (0 = all).
    #[arg(long, default_value_t = 0)]
    threads: usize,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show version, devices and built-in tasks.
    Info,
    /// Create a randomly initialized model from a preset or a manifest file.
    Init {
        #[arg(long, default_value = "tiny-omni")]
        preset: String,
        /// JSON manifest file (overrides --preset).
        #[arg(long)]
        manifest: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value = "f32")]
        dtype: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Print the manifest and tensor index of a model file.
    Inspect { model: PathBuf },
    /// Re-encode a model (q4_k, q8_0, f16, bf16, f32).
    Convert {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value = "q8_0")]
        dtype: String,
        /// Faster, nearly identical model: large matrices in q8_0, small ones in f16 (ignores --dtype)
        #[arg(long)]
        optimize: bool,
        /// Write a compressed .m.rai (also chosen when OUTPUT ends with .m.rai)
        #[arg(long)]
        compress: bool,
        /// Zstd level of .m.rai files (1-22)
        #[arg(long, default_value_t = 19)]
        level: i32,
    },
    /// Run one task with a JSON request (use '-' to read it from stdin).
    Run {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        task: String,
        #[arg(long, default_value = "{}")]
        request: String,
        /// Print streaming events.
        #[arg(long)]
        stream: bool,
        #[command(flatten)]
        dev: DeviceArgs,
    },
    /// Interactive chat in the terminal.
    Chat {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.8)]
        temperature: f32,
        #[command(flatten)]
        dev: DeviceArgs,
    },
    /// Tokens/second for prompt processing and generation.
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = 128)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 64)]
        gen_tokens: usize,
        #[command(flatten)]
        dev: DeviceArgs,
    },
    /// Tokenizer tools.
    #[command(subcommand)]
    Tokenizer(TokCmd),
    /// Zstd token chunk tools.
    #[command(subcommand)]
    Chunks(ChunkCmd),
}

#[derive(Subcommand)]
enum TokCmd {
    /// Train a BPE tokenizer on text / jsonl (optionally .zst) files.
    Train {
        #[arg(long, default_value_t = 32000)]
        vocab_size: usize,
        #[arg(long, default_value_t = 2)]
        min_frequency: u64,
        #[arg(long)]
        out: PathBuf,
        files: Vec<PathBuf>,
    },
    /// Encode text with a tokenizer (.json) or a model (.rai).
    Encode { tokenizer: PathBuf, text: String },
}

#[derive(Subcommand)]
enum ChunkCmd {
    /// Tokenize files into Zstd chunks (<= 5,410,000 tokens each).
    Pack {
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = chunks::MAX_TOKENS_PER_CHUNK)]
        max_tokens: usize,
        #[arg(long, default_value_t = 9)]
        level: i32,
        files: Vec<PathBuf>,
    },
    /// Show a dataset manifest and verify every chunk.
    Inspect { dir: PathBuf },
}

fn engine(model: &PathBuf, dev: &DeviceArgs) -> rai::Result<Engine> {
    let mut cfg = EngineConfig { threads: dev.threads, ..Default::default() };
    cfg.device.mode = serde_json::from_value(json!(dev.device)).map_err(|_| rai::Error::request("bad --device"))?;
    cfg.device.gpu_layers = dev.gpu_layers;
    cfg.device.gpu = dev.gpu;
    let e = Engine::new(cfg)?;
    let info = e.load_model("main", model, &LoadOptions::default())?;
    eprintln!("loaded {} — placement {}", model.display(), info["placement"]);
    Ok(e)
}

fn load_tokenizer(p: &PathBuf) -> rai::Result<rai::Tokenizer> {
    let v = if p.extension().is_some_and(|e| e == "rai") {
        rai::format::model_file::read_header(p)?.0.manifest["tokenizer"].clone()
    } else {
        serde_json::from_slice(&std::fs::read(p)?)?
    };
    rai::Tokenizer::from_json(&v)
}

fn pretty(v: &Value) {
    println!("{}", serde_json::to_string_pretty(v).unwrap_or_default());
}

fn real_main(cli: Cli) -> rai::Result<()> {
    match cli.cmd {
        Cmd::Info => pretty(&json!({ "version": rai::VERSION, "devices": rai::device::devices(),
            "tasks": rai::tasks::spec::builtin_specs().keys().collect::<Vec<_>>(),
            "max_tokens_per_chunk": chunks::MAX_TOKENS_PER_CHUNK })),
        Cmd::Init { preset, manifest, seed, dtype, out } => {
            let m = match manifest {
                Some(p) => serde_json::from_slice(&std::fs::read(p)?)?,
                None => rai::init::preset(&preset)?,
            };
            pretty(&rai::init::init_model(&out, m, seed, DType::parse(&dtype)?)?);
        }
        Cmd::Inspect { model } => {
            let (h, _) = rai::format::model_file::read_header(&model)?;
            let mut m = h.manifest.clone();
            if let Some(t) = m.get_mut("tokenizer") {
                *t = json!(format!("<{} ids>", rai::Tokenizer::from_json(t)?.vocab_size()));
            }
            let params: usize = h.tensors.values().map(|t| t.shape.iter().product::<usize>()).sum();
            pretty(&json!({ "manifest": m, "tensors": h.tensors.len(), "parameters": params }));
        }
        Cmd::Convert { input, output, dtype, optimize, compress, level } => {
            let o = rai::format::model_file::ConvertOptions {
                dtype: DType::parse(&dtype)?,
                optimize,
                compress,
                level: level.clamp(1, 22),
            };
            pretty(&rai::format::model_file::convert_with(&input, &output, &o, None)?)
        }
        Cmd::Run { model, task, request, stream, dev } => {
            let e = engine(&model, &dev)?;
            let req: Value = if request == "-" {
                serde_json::from_reader(std::io::stdin())?
            } else {
                serde_json::from_str(&request)?
            };
            let out = if stream {
                let mut cb = |ev: &Value| {
                    if ev["type"] == "token" {
                        print!("{}", ev["text"].as_str().unwrap_or(""));
                        let _ = std::io::stdout().flush();
                    } else {
                        eprintln!("{ev}");
                    }
                    true
                };
                let o = e.run(&task, &req, Some(&mut cb))?;
                println!();
                o
            } else {
                e.run(&task, &req, None)?
            };
            pretty(&out);
        }
        Cmd::Chat { model, system, max_tokens, temperature, dev } => {
            let e = engine(&model, &dev)?;
            let mut messages = Vec::new();
            if let Some(s) = system {
                messages.push(json!({ "role": "system", "content": s }));
            }
            eprintln!("rai chat — empty line or Ctrl-D to quit");
            let stdin = std::io::stdin();
            loop {
                print!("\n> ");
                std::io::stdout().flush()?;
                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0 || line.trim().is_empty() {
                    break;
                }
                messages.push(json!({ "role": "user", "content": line.trim() }));
                let mut cb = |ev: &Value| {
                    if ev["type"] == "token" {
                        print!("{}", ev["text"].as_str().unwrap_or(""));
                        let _ = std::io::stdout().flush();
                    }
                    true
                };
                let out = e.run(
                    "chat",
                    &json!({ "messages": messages, "max_tokens": max_tokens,
                    "temperature": temperature }),
                    Some(&mut cb),
                )?;
                println!();
                messages.push(json!({ "role": "assistant", "content": out["text"] }));
            }
        }
        Cmd::Bench { model, prompt_tokens, gen_tokens, dev } => {
            let e = engine(&model, &dev)?;
            let m = e.model("main")?;
            let lm = m.transformer("lm")?;
            let ids: Vec<u32> = (0..prompt_tokens).map(|i| 32 + (i as u32 * 7) % 90).collect();
            // On the engine's pool (honours --threads), after a short warm-up run.
            let (pp, tg) = e.install(|| -> rai::Result<(f64, f64)> {
                let mut warm = lm.new_cache(8)?;
                lm.forward(lm.embed(&ids[..ids.len().min(4)])?, &mut warm, rai::nn::Logits::Last)?;
                let mut cache = lm.new_cache(prompt_tokens + gen_tokens)?;
                let t0 = std::time::Instant::now();
                lm.forward(lm.embed(&ids)?, &mut cache, rai::nn::Logits::Last)?;
                let pp = t0.elapsed().as_secs_f64();
                let t1 = std::time::Instant::now();
                for i in 0..gen_tokens {
                    lm.forward(lm.embed(&[65 + (i as u32 % 26)])?, &mut cache, rai::nn::Logits::Last)?;
                }
                Ok((pp, t1.elapsed().as_secs_f64()))
            })?;
            pretty(&json!({ "prompt_tokens": prompt_tokens, "prompt_tok_per_s": prompt_tokens as f64 / pp,
                "gen_tokens": gen_tokens, "gen_tok_per_s": gen_tokens as f64 / tg, "placement": m.placement }));
        }
        Cmd::Tokenizer(TokCmd::Train { vocab_size, min_frequency, out, files }) => {
            let texts = rai::tokenizer::read_corpus_files(&files)?;
            let opts = rai::tokenizer::TrainOptions { vocab_size, min_frequency, ..Default::default() };
            let t = rai::tokenizer::train(texts, &opts)?;
            std::fs::write(&out, serde_json::to_vec(&t.to_json())?)?;
            pretty(&json!({ "out": out.display().to_string(), "merges": t.n_merges(), "vocab_size": t.vocab_size() }));
        }
        Cmd::Tokenizer(TokCmd::Encode { tokenizer, text }) => {
            let t = load_tokenizer(&tokenizer)?;
            let ids = t.encode(&text, true);
            let pieces: Vec<String> = ids.iter().map(|&i| t.decode(&[i], true)).collect();
            pretty(&json!({ "ids": ids, "pieces": pieces }));
        }
        Cmd::Chunks(ChunkCmd::Pack { tokenizer, out, max_tokens, level, files }) => {
            let t = load_tokenizer(&tokenizer)?;
            let opts = ChunkWriterOptions {
                max_tokens,
                zstd_level: level,
                vocab_size: t.vocab_size(),
                eos: t.special("<|endoftext|>"),
                ..Default::default()
            };
            let mut w = ChunkWriter::open(&out, opts)?;
            let texts = rai::tokenizer::read_corpus_files(&files)?;
            for batch in texts.chunks(1024) {
                let refs: Vec<&str> = batch.iter().map(String::as_str).collect();
                for ids in t.encode_batch(&refs, false) {
                    w.push_doc(&ids)?;
                }
            }
            let m = w.finish()?;
            pretty(&json!({ "chunks": m.chunks.len(), "total_tokens": m.total_tokens, "total_docs": m.total_docs }));
        }
        Cmd::Chunks(ChunkCmd::Inspect { dir }) => {
            let m = chunks::DatasetManifest::load(&dir)?;
            let mut bad = Vec::new();
            for c in &m.chunks {
                match chunks::read_chunk(&dir.join(&c.file)) {
                    Ok(ch) if ch.tokens.len() as u64 == c.n_tokens => {}
                    Ok(_) => bad.push(format!("{}: token count mismatch", c.file)),
                    Err(e) => bad.push(format!("{}: {e}", c.file)),
                }
            }
            let bytes: u64 = m.chunks.iter().map(|c| c.bytes).sum();
            pretty(&json!({ "chunks": m.chunks.len(), "total_tokens": m.total_tokens, "total_docs": m.total_docs,
                "bytes": bytes, "bytes_per_token": bytes as f64 / m.total_tokens.max(1) as f64, "errors": bad }));
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match real_main(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error [{}]: {e}", e.code());
            ExitCode::FAILURE
        }
    }
}
