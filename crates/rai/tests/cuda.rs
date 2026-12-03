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
