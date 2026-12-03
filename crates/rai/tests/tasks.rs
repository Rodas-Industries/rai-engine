//! End-to-end: build a random `tiny-omni` model and run every built-in task.

use rai::json::b64_encode;
use rai::modality::{audio, image, video};
use rai::tensor::DType;
use rai::{Engine, EngineConfig, LoadOptions};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::OnceLock;

fn model_path() -> &'static PathBuf {
    static P: OnceLock<PathBuf> = OnceLock::new();
    P.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("rai-tasks-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiny-omni.rai");
        rai::init::init_model(&p, rai::init::preset("tiny-omni").unwrap(), 7, DType::F32).unwrap();
        p
    })
}

fn engine() -> Engine {
    let mut cfg = EngineConfig::default();
    cfg.device.mode = rai::device::DeviceMode::Cpu;
    cfg.threads = 4;
    let e = Engine::new(cfg).unwrap();
    e.load_model("omni", model_path(), &LoadOptions::default()).unwrap();
    e
}

fn png() -> String {
    let mut img = image::unpatch(&rai::tensor::Mat::zeros(16, 192), 32, 8, 3);
    img.put_pixel(3, 3, ::image::Rgb([255, 0, 0]));
    b64_encode(&image::encode_png(&img).unwrap())
}

fn wav(secs: f32) -> String {
    let sr = 8000;
    let pcm: Vec<f32> = (0..(secs * sr as f32) as usize).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
    b64_encode(&audio::encode_wav(&pcm, sr).unwrap())
}

fn gif() -> String {
    let f = image::unpatch(&rai::tensor::Mat::zeros(16, 192), 32, 8, 3);
    b64_encode(&video::encode_gif(&[f.clone(), f], 4.0).unwrap())
}

const OBJ: &str = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n";

fn run(e: &Engine, task: &str, req: Value) -> Value {
    e.run(task, &req, None).unwrap_or_else(|err| panic!("task {task} failed: {err}"))
}

#[test]
fn every_builtin_task_runs() {
    let e = engine();
    let s = json!({ "seed": 1, "max_tokens": 8 });
    let with = |extra: Value| {
        let mut v = s.clone();
        rai::json::merge(&mut v, &extra);
        v
    };
    let out = run(&e, "chat", with(json!({ "messages": [{ "role": "user", "content": "salut" }] })));
    assert!(out["usage"]["completion_tokens"].as_u64().unwrap() <= 8);
    run(&e, "completion", with(json!({ "prompt": "Il était une fois" })));
    run(
        &e,
        "chat",
        with(json!({ "messages": [{ "role": "user", "content": [
        { "type": "text", "text": "what is this?" },
        { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{}", png()) } },
        { "type": "audio", "audio": wav(0.5) }, { "type": "mesh", "mesh": b64_encode(OBJ.as_bytes()) } ] }] })),
    );
    run(&e, "image_vision", with(json!({ "image": png() })));
    run(&e, "video_vision", with(json!({ "video": gif() })));
    run(&e, "audio_understanding", with(json!({ "audio": wav(1.0) })));
    run(&e, "3d_vision", with(json!({ "mesh": b64_encode(OBJ.as_bytes()) })));
    let t = run(&e, "transcription", with(json!({ "audio": wav(9.0), "timestamp_granularity": "word" })));
    assert!(t["duration"].as_f64().unwrap() > 8.9);
    let img = run(&e, "image_generation", with(json!({ "prompt": "a cat" })));
    assert_eq!(img["image"]["width"], 32);
    assert!(image::decode(&base64_decode(img["image"]["b64"].as_str().unwrap())).is_ok());
    run(&e, "image_edit", with(json!({ "image": png(), "instruction": "make it blue" })));
    let v = run(&e, "video_generation", with(json!({ "prompt": "waves", "frames": 3 })));
    assert_eq!(v["video"]["frames"], 3);
    run(&e, "video_edit", with(json!({ "video": gif(), "instruction": "slower", "frames": 2 })));
    let m = run(&e, "music_generation", with(json!({ "prompt": "jazz", "duration": 0.5 })));
    assert!((m["audio"]["duration"].as_f64().unwrap() - 0.5).abs() < 0.06);
    run(&e, "tts", with(json!({ "text": "bonjour", "max_seconds": 0.5 })));
    run(&e, "audio_edit", with(json!({ "audio": wav(0.3), "instruction": "louder", "max_seconds": 0.3 })));
    let mesh = run(&e, "mesh_generation", with(json!({ "prompt": "a chair", "threshold": 0.0 })));
    assert!(mesh["mesh"]["obj"].as_str().unwrap().contains("\nf "));
    run(&e, "mesh_edit", with(json!({ "mesh": b64_encode(OBJ.as_bytes()), "instruction": "taller" })));
    run(&e, "image_to_3d", with(json!({ "image": png() })));
    let emb = run(&e, "embeddings", json!({ "input": ["a", "b c"] }));
    let v0 = emb["data"][0]["embedding"].as_array().unwrap();
    assert_eq!(v0.len(), 32);
    let norm: f64 = v0.iter().map(|x| x.as_f64().unwrap().powi(2)).sum();
    assert!((norm - 1.0).abs() < 1e-3);
    let rr = run(&e, "rerank", json!({ "query": "cat", "documents": ["dog", "cat", "car"], "top_n": 2 }));
    assert_eq!(rr["results"].as_array().unwrap().len(), 2);
    let d = run(&e, "decision", json!({ "prompt": "Is the sky blue?", "options": ["yes", "no"] }));
    let p: f64 = d["ranking"].as_array().unwrap().iter().map(|r| r["probability"].as_f64().unwrap()).sum();
    assert!((p - 1.0).abs() < 1e-4);
    let tk = run(&e, "tokenize", json!({ "text": "héllo" }));
    let dt = run(&e, "detokenize", json!({ "ids": tk["ids"] }));
    assert_eq!(dt["text"], "héllo");
    run(&e, "logits", json!({ "text": "abc", "top": 3 }));
    run(&e, "preprocess", json!({ "modality": "image", "data": png(), "target": "codec" }));
}

fn base64_decode(s: &str) -> Vec<u8> {
    rai::json::decode_media(&json!(s), 1 << 30).unwrap()
}

#[test]
fn kv_cache_matches_full_forward() {
    let e = engine();
    let m = e.model("omni").unwrap();
    let lm = m.transformer("lm").unwrap();
    let ids: Vec<u32> = m.tokenizer.encode("incremental decoding must match", false);
    let mut c1 = lm.new_cache(64).unwrap();
    let full = lm.forward(lm.embed(&ids).unwrap(), &mut c1, rai::nn::Logits::Last).unwrap();
    let mut c2 = lm.new_cache(64).unwrap();
    let (a, b) = ids.split_at(5);
    lm.forward(lm.embed(a).unwrap(), &mut c2, rai::nn::Logits::None).unwrap();
    let mut last = None;
    for &id in b {
        last = Some(lm.forward(lm.embed(&[id]).unwrap(), &mut c2, rai::nn::Logits::Last).unwrap());
    }
    let x = full.logits.unwrap();
    let y = last.unwrap().logits.unwrap();
    for (p, q) in x.data.iter().zip(&y.data) {
        assert!((p - q).abs() < 1e-4, "{p} vs {q}");
    }
}

#[test]
fn streaming_and_cancel() {
    let e = engine();
    let mut n = 0;
    let mut cb = |ev: &Value| {
        if ev["type"] == "token" {
            n += 1;
        }
        n < 3
    };
    let out = e
        .run("completion", &json!({ "prompt": "x", "max_tokens": 50, "seed": 3, "temperature": 1.0 }), Some(&mut cb))
        .unwrap();
    assert_eq!(out["finish_reason"], "cancelled");
}

#[test]
fn quantized_model_and_custom_task() {
    let dir = model_path().parent().unwrap().to_path_buf();
    let q = dir.join("q8.rai");
    rai::format::model_file::convert(model_path(), &q, DType::Q8_0, None).unwrap();
    let mut cfg = EngineConfig::default();
    cfg.device.mode = rai::device::DeviceMode::Cpu;
    cfg.tasks.insert("haiku".into(), json!({ "kind": "generate", "template": "<|im_start|>user\nWrite a haiku about {topic}<|im_end|>\n<|im_start|>assistant\n" }));
    cfg.tasks.insert("image_generation".into(), json!({ "defaults": { "top_k": 5 } }));
    let e = Engine::new(cfg).unwrap();
    e.load_model("q", &q, &LoadOptions::default()).unwrap();
    let out = e.run("haiku", &json!({ "topic": "rust", "max_tokens": 4, "seed": 1 }), None).unwrap();
    assert_eq!(out["task"], "haiku");
    assert!(e.run("haiku", &json!({}), None).is_err(), "missing field must fail");
    e.rename_model("q", "main").unwrap();
    assert!(e.model("main").is_ok() && e.model("q").is_err());
}

#[test]
fn text_generation_never_samples_codec_ids() {
    let e = engine();
    let m = e.model("omni").unwrap();
    let first_range = m.tokenizer.ranges().values().map(|r| r.start).min().unwrap();
    let out = e
        .run(
            "completion",
            &json!({ "prompt": "x", "max_tokens": 64, "seed": 9, "temperature": 2.0, "top_k": 0,
            "top_p": 1.0, "return_token_ids": true }),
            None,
        )
        .unwrap();
    let ids: Vec<u32> = serde_json::from_value(out["token_ids"].clone()).unwrap();
    assert!(!ids.is_empty());
    assert!(ids.iter().all(|&i| i < first_range), "{ids:?}");
}
