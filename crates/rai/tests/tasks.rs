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
    let notes = [rai::modality::midi::Note { start: 0.0, end: 0.5, pitch: 60, velocity: 90, program: 0 }];
    let mid = b64_encode(&rai::modality::midi::write(&notes).unwrap());
    let g = run(&e, "midi_generation", with(json!({ "prompt": "a waltz", "max_tokens": 40, "render_audio": true })));
    assert!(rai::modality::midi::is_midi(&base64_decode(g["midi"]["b64"].as_str().unwrap())));
    assert_eq!(g["midi"]["audio"]["mime"], "audio/wav");
    run(&e, "midi_edit", with(json!({ "midi": mid, "instruction": "add a bass line", "max_tokens": 16 })));
    // MIDI also works where audio is expected (rendered by the built-in synthesizer).
    run(&e, "audio_understanding", with(json!({ "audio": mid })));
    let codes = run(&e, "preprocess", json!({ "modality": "midi", "data": mid, "target": "codec" }));
    assert_eq!(codes["items"][0]["codes"].as_array().unwrap().len(), 5); // instrument, velocity, on, wait, off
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
    let out = e.run("haiku", &json!({ "model": "main", "topic": "rust", "max_tokens": 2, "seed": 1 }), None).unwrap();
    assert_eq!(out["model"], "main", "results name the model it serves as after a rename");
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

#[test]
fn new_builtin_tasks_run() {
    let e = engine();
    let s = |extra: Value| {
        let mut v = json!({ "seed": 3, "max_tokens": 6 });
        rai::json::merge(&mut v, &extra);
        v
    };
    for (task, req) in [
        ("translation", json!({ "text": "bonjour", "target_language": "English" })),
        ("summarization", json!({ "text": "un long texte" })),
        ("image_captioning", json!({ "image": png() })),
        ("video_captioning", json!({ "video": gif() })),
        ("audio_captioning", json!({ "audio": wav(0.5) })),
        ("speech_translation", json!({ "audio": wav(0.5) })),
    ] {
        let out = run(&e, task, s(req));
        assert!(out["text"].is_string(), "{task}");
    }
    let ex = run(&e, "extraction", s(json!({ "text": "Jean a 30 ans", "schema": "{\"name\": string}" })));
    assert!(ex["json_valid"].is_boolean());
    assert!(run(&e, "object_detection", s(json!({ "image": png() })))["objects"].is_array());
    let c = run(&e, "classification", json!({ "text": "super film", "labels": ["cinéma", "sport", "cuisine"] }));
    assert_eq!(c["method"], "zero_shot");
    assert!(["cinéma", "sport", "cuisine"].contains(&c["label"].as_str().unwrap()));
    for (task, key, val) in [
        ("image_classification", "image", png()),
        ("video_classification", "video", gif()),
        ("audio_classification", "audio", wav(0.3)),
        ("mesh_classification", "mesh", b64_encode(OBJ.as_bytes())),
    ] {
        let mut req = json!({ "labels": ["a", "b"] });
        req[key] = json!(val);
        assert!(run(&e, task, req)["label"].is_string(), "{task}");
    }
    let ner = run(&e, "ner", json!({ "text": "Marie habite à Paris" }));
    assert_eq!(ner["tokens"].as_array().unwrap().last().unwrap()["end"], "Marie habite à Paris".len());
    let ppl = run(&e, "perplexity", json!({ "text": "le chat dort" }));
    assert!(ppl["perplexity"].as_f64().unwrap() > 1.0);
    let sim = run(&e, "similarity", json!({ "a": "chat", "b": "chat" }));
    assert!((sim["similarity"].as_f64().unwrap() - 1.0).abs() < 1e-4);
    let sims = run(&e, "similarity", json!({ "source": "chat", "targets": ["chien", "chat"] }));
    assert_eq!(sims["ranking"][0]["index"], 1);
    run(&e, "voice_conversion", s(json!({ "audio": wav(0.3), "voice": "grave", "max_seconds": 0.2 })));
    run(&e, "image_inpainting", s(json!({ "image": png(), "mask": png(), "instruction": "un ciel" })));
    run(&e, "image_inpainting", s(json!({ "image": png(), "instruction": "sans masque" })));
    run(&e, "image_variation", s(json!({ "image": png() })));
    run(&e, "image_variation", s(json!({ "image": png(), "instruction": "aquarelle" })));
    // Tools and JSON mode render and run (a random model rarely emits a call).
    let tools = json!([{ "type": "function", "function": { "name": "meteo", "parameters": { "type": "object" } } }]);
    let out = run(
        &e,
        "chat",
        s(json!({ "tools": tools, "response_format": { "type": "json_object" }, "messages": [
        { "role": "user", "content": "météo ?" },
        { "role": "assistant", "content": "", "tool_calls": [{ "function": { "name": "meteo", "arguments": "{\"ville\":\"Paris\"}" } }] },
        { "role": "tool", "content": "{\"temp\": 12}" },
        { "role": "user", "content": "merci" } ] })),
    );
    assert!(out["json_valid"].is_boolean());
}

fn minecraft_engine() -> (Engine, std::path::PathBuf) {
    let dir = model_path().parent().unwrap().to_path_buf();
    // Tests run in parallel: each call writes its own file (the writer's `.tmp` would collide).
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let p = dir.join(format!("minecraft-{}.rai", N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let mut m = rai::init::preset("tiny-omni").unwrap();
    let c = &mut m["components"];
    c["state_proj"] = json!({ "kind": "head", "in_dim": 8, "out_dim": 128, "bias": true });
    c["action_head"] = json!({ "kind": "head", "in_dim": 64, "out_dim": 6, "bias": true, "hidden": [32],
        "labels": ["forward", "back", "left", "right", "jump", "attack"] });
    c["camera_head"] = json!({ "kind": "head", "in_dim": 64, "out_dim": 2, "bias": true });
    c["value_head"] =
        json!({ "kind": "head", "in_dim": 64, "out_dim": 1, "bias": true, "hidden": [16, 16], "activation": "tanh" });
    c["world_model"] = json!({ "kind": "custom", "tensors": { "transition": [4, 4] }, "config": { "biomes": 3 } });
    m["tasks"] = json!({
        "minecraft_agent": {
            "kind": "custom",
            "description": "Play Minecraft: screen + state → action, camera, value, thought, plan",
            "template": "<|im_start|>system\nYou play Minecraft.<|im_end|>\n<|im_start|>user\nGoal: {goal}\nInventory: {inventory}\nState: {state}\nScreen: {frame}<|im_end|>\n<|im_start|>assistant\n",
            "inputs": {
                "frame": { "type": "image" },
                "state": { "type": "vector", "projector": "state_proj" },
                "inventory": { "type": "json", "default": {} },
                "goal": { "type": "text", "default": "survive" }
            },
            "outputs": {
                "action": { "type": "choice", "head": "action_head" },
                "camera": { "type": "vector", "head": "camera_head", "activation": "tanh", "scale": [180, 90],
                            "labels": ["yaw", "pitch"] },
                "value": { "type": "score", "head": "value_head" },
                "mood": { "type": "choice", "labels": ["calm", "danger"], "prefix": "\nmood:" },
                "keys": { "type": "choices", "head": "action_head", "threshold": 0.0 },
                "thought": { "type": "text", "prefix": "thought: ", "defaults": { "max_tokens": 5 } },
                "plan": { "type": "json", "prefix": "plan: ", "defaults": { "max_tokens": 5 } },
                "memory": { "type": "embedding" },
                "sketch": { "type": "media", "modality": "image" }
            }
        },
        "bot": { "kind": "plugin", "plugin": "minecraft_planner", "config": { "lookahead": 2 } }
    });
    rai::init::init_model(&p, m, 21, DType::F32).unwrap();
    let mut cfg = EngineConfig::default();
    cfg.device.mode = rai::device::DeviceMode::Cpu;
    let e = Engine::new(cfg).unwrap();
    e.load_model("mc", &p, &LoadOptions::default()).unwrap();
    (e, p)
}

#[test]
fn custom_task_minecraft_agent() {
    let (e, _) = minecraft_engine();
    let req = json!({ "frame": png(), "state": [20.0, 1.0, 0.5, 0.0, 64.0, 0.0, 1.0, 0.0],
        "inventory": { "wood": 3, "stone_pickaxe": 1 }, "seed": 5 });
    let out = run(&e, "minecraft_agent", req.clone());
    let o = &out["outputs"];
    assert!(["forward", "back", "left", "right", "jump", "attack"].contains(&o["action"]["label"].as_str().unwrap()));
    let probs: f64 = o["action"]["probabilities"].as_object().unwrap().values().map(|v| v.as_f64().unwrap()).sum();
    assert!((probs - 1.0).abs() < 1e-4);
    let cam = o["camera"]["values"].as_array().unwrap();
    assert!(cam[0].as_f64().unwrap().abs() <= 180.0 && cam[1].as_f64().unwrap().abs() <= 90.0);
    assert!(o["camera"]["named"]["yaw"].is_number());
    assert!(o["value"]["value"].is_number());
    assert!(["calm", "danger"].contains(&o["mood"]["label"].as_str().unwrap()));
    assert_eq!(o["keys"]["selected"].as_array().unwrap().len(), 6); // threshold 0 keeps all
    assert!(o["thought"]["text"].is_string() && o["plan"].get("json").is_some());
    assert_eq!(o["memory"]["embedding"].as_array().unwrap().len(), 64);
    assert_eq!(o["sketch"]["mime"], "image/png");

    // Masks restrict choices; `outputs` selects which outputs to compute.
    let mut masked = req.clone();
    masked["masks"] = json!({ "action": ["jump"] });
    masked["outputs"] = json!(["action"]);
    let out = run(&e, "minecraft_agent", masked);
    assert_eq!(out["outputs"]["action"]["label"], "jump");
    assert_eq!(out["outputs"].as_object().unwrap().len(), 1);
    // Wrong vector size is a request error, not a crash.
    let mut bad = req;
    bad["state"] = json!([1.0, 2.0]);
    assert!(e.run("minecraft_agent", &bad, None).is_err());
}

#[test]
fn plugin_pipelines() {
    let (e, _) = minecraft_engine();
    use rai::tasks::plugin::PluginContext;
    e.register_pipeline(
        "minecraft_planner",
        std::sync::Arc::new(|ctx: &PluginContext<'_, '_>, req: &Value| -> rai::Result<Value> {
            let lookahead = ctx.config()["lookahead"].as_u64().unwrap_or(1);
            let hidden = ctx.hidden(Some("Goal: {goal}"), req, rai::tasks::spec::Pooling::Last)?;
            let value = ctx.head("value_head", &hidden)?;
            let w = ctx.tensor("world_model", "transition")?;
            let step = ctx.run_task("completion", &json!({ "prompt": "next step:", "max_tokens": 3, "seed": 1 }))?;
            let (lp, n) = ctx.logprob(Some("Goal: {goal}\nAction:"), req, " jump")?;
            ctx.emit(json!({ "type": "progress", "step": 1 }));
            Ok(json!({ "lookahead": lookahead, "value": value[0], "transition_shape": w.shape,
                "step": step["text"], "jump_logprob": lp, "tokens": n }))
        }),
    )
    .unwrap();
    let out = run(&e, "bot", json!({ "goal": "build a house" }));
    assert_eq!(out["lookahead"], 2);
    assert_eq!(out["transition_shape"], json!([4, 4]));
    assert!(out["jump_logprob"].as_f64().unwrap() < 0.0);
    // A registered pipeline is also callable by its own name.
    let out = run(&e, "minecraft_planner", json!({ "goal": "x" }));
    assert_eq!(out["task"], "minecraft_planner");
    // Through the JSON dispatcher used by the C ABI.
    e.register_pipeline(
        "echo",
        std::sync::Arc::new(|ctx: &PluginContext<'_, '_>, req: &Value| {
            ctx.call("head", &json!({ "head": "camera_head", "input": vec![0.1f32; 64] }))
                .map(|h| json!({ "req": req, "head": h }))
        }),
    )
    .unwrap();
    assert_eq!(run(&e, "echo", json!({ "a": 1 }))["head"]["output"].as_array().unwrap().len(), 2);
    e.unregister_pipeline("echo").unwrap();
    assert!(e.run("echo", &json!({}), None).is_err());
}
