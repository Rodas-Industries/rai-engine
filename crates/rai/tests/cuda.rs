//! CPU vs CUDA parity (only built with `--features cuda`, skipped without a GPU).
#![cfg(feature = "cuda")]

use rai::device::DeviceMode;
use rai::tensor::DType;
use rai::{Engine, EngineConfig, LoadOptions};
use serde_json::json;

fn logits(mode: DeviceMode, gpu_layers: Option<usize>, path: &std::path::Path) -> Vec<f32> {
    let mut cfg = EngineConfig::default();
    cfg.device.mode = mode;
    cfg.device.gpu_layers = gpu_layers;
    cfg.device.fallback_to_cpu = false;
    let e = Engine::new(cfg).unwrap();
    let info = e.load_model("m", path, &LoadOptions::default()).unwrap();
    eprintln!("placement {mode:?}: {}", info["placement"]);
    let out =
        e.run("logits", &json!({ "text": "Bonjour le monde, ceci est un test GPU.", "all": true }), None).unwrap();
    out["logits"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()
}

#[test]
fn gpu_and_hybrid_match_cpu() {
    if !rai::device::cuda_available() {
        eprintln!("no CUDA device, skipping");
        return;
    }
    let dir = std::env::temp_dir().join(format!("rai-cuda-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("m.rai");
    let mut manifest = rai::init::preset("tiny-text").unwrap();
    manifest["components"]["lm"]["n_layers"] = json!(4);
    rai::init::init_model(&p, manifest, 11, DType::F32).unwrap();
    let cpu = logits(DeviceMode::Cpu, None, &p);
    for (mode, layers) in [(DeviceMode::Gpu, None), (DeviceMode::Hybrid, Some(2))] {
        let gpu = logits(mode, layers, &p);
        assert_eq!(cpu.len(), gpu.len());
        let max = cpu.iter().zip(&gpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("{mode:?}: max |cpu - gpu| = {max}");
        assert!(max < 2e-2, "{mode:?} diverges from CPU: {max}");
    }
    let e = Engine::new(EngineConfig {
        device: rai::device::DeviceConfig { mode: DeviceMode::Gpu, ..Default::default() },
        ..Default::default()
    })
    .unwrap();
    e.load_model("m", &p, &LoadOptions::default()).unwrap();
    let out = e.run("completion", &json!({ "prompt": "abc", "max_tokens": 20, "seed": 1 }), None).unwrap();
    assert!(out["usage"]["completion_tokens"].as_u64().unwrap() > 0);
}

#[test]
fn quantized_weights_stay_quantized_on_the_gpu_and_match_the_cpu() {
    if !rai::device::cuda_available() {
        eprintln!("no CUDA device, skipping");
        return;
    }
    let dir = std::env::temp_dir().join(format!("rai-cuda-q-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f32_path = dir.join("m.rai");
    let mut manifest = rai::init::preset("tiny-text").unwrap();
    let lm = &mut manifest["components"]["lm"];
    lm["dim"] = json!(256);
    lm["ffn_dim"] = json!(512);
    lm["n_heads"] = json!(4);
    lm["n_kv_heads"] = json!(2);
    lm["n_layers"] = json!(3);
    rai::init::init_model(&f32_path, manifest, 5, DType::F32).unwrap();
    for dt in [DType::Q8_0, DType::Q4K] {
        let p = dir.join(format!("m-{}.rai", dt.name()));
        rai::format::model_file::convert(&f32_path, &p, dt, None).unwrap();
        // Prompt (cuBLAS on decoded rows) and generation (decoding matvec) on the GPU vs the CPU.
        let cpu = logits(DeviceMode::Cpu, None, &p);
        let gpu = logits(DeviceMode::Gpu, None, &p);
        let scale = (cpu.iter().map(|v| v * v).sum::<f32>() / cpu.len() as f32).sqrt();
        let max = cpu.iter().zip(&gpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("{}: max |cpu - gpu| = {max} (logit scale {scale})", dt.name());
        // The CPU multiplies through int8 activations, the GPU through f16 ones: small, bounded drift.
        assert!(max < 0.05 * scale.max(1.0), "{} diverges: {max}", dt.name());
        let e = Engine::new(EngineConfig {
            device: rai::device::DeviceConfig { mode: DeviceMode::Gpu, fallback_to_cpu: false, ..Default::default() },
            ..Default::default()
        })
        .unwrap();
        e.load_model("m", &p, &LoadOptions::default()).unwrap();
        let out = e.run("completion", &json!({ "prompt": "abc", "max_tokens": 12, "seed": 1 }), None).unwrap();
        assert!(out["usage"]["completion_tokens"].as_u64().unwrap() > 0);
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn long_context_decoding_matches_the_cpu() {
    if !rai::device::cuda_available() {
        eprintln!("no CUDA device, skipping");
        return;
    }
    let dir = std::env::temp_dir().join(format!("rai-cuda-long-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("m.rai");
    let mut manifest = rai::init::preset("tiny-text").unwrap();
    manifest["components"]["lm"]["n_layers"] = json!(2);
    manifest["components"]["lm"]["max_seq_len"] = json!(1024);
    rai::init::init_model(&p, manifest, 3, DType::F32).unwrap();
    // A 700-token context: decoding then runs the chunked (flash-decoding) attention on the GPU.
    let ids: Vec<u32> = (0..700).map(|i| 40 + (i * 13 % 150) as u32).collect();
    let last = |mode: DeviceMode| -> Vec<f32> {
        let mut cfg = EngineConfig::default();
        cfg.device.mode = mode;
        cfg.device.fallback_to_cpu = false;
        let e = Engine::new(cfg).unwrap();
        e.load_model("m", &p, &LoadOptions::default()).unwrap();
        let m = e.model("m").unwrap();
        let lm = m.transformer("lm").unwrap();
        let mut cache = lm.new_cache(ids.len() + 2).unwrap();
        lm.forward(lm.embed(&ids).unwrap(), &mut cache, rai::nn::Logits::Last).unwrap();
        let out = lm.forward(lm.embed(&[77]).unwrap(), &mut cache, rai::nn::Logits::Last).unwrap();
        out.logits.unwrap().data
    };
    let (cpu, gpu) = (last(DeviceMode::Cpu), last(DeviceMode::Gpu));
    let max = cpu.iter().zip(&gpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("long context: max |cpu - gpu| = {max}");
    assert!(max < 2e-2, "long-context decoding diverges: {max}");
    std::fs::remove_dir_all(&dir).ok();
}
