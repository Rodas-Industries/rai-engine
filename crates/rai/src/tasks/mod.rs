//! Task execution. A request is `(task name, JSON)`; the task's [`TaskSpec`]
//! decides which pipeline runs and with which components.

pub mod classify;
pub mod custom;
pub mod generate;
pub mod media;
pub mod plugin;
pub mod prompt;
pub mod score;
pub mod spec;
pub mod util;

use crate::model::Model;
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use spec::{TaskKind, TaskSpec};
use std::sync::Mutex;

/// Hard limits applied to every request (configurable per engine).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Limits {
    pub max_new_tokens: usize,
    pub max_media_bytes: usize,
    pub max_inputs: usize,
    pub max_media_items: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { max_new_tokens: 8192, max_media_bytes: 64 << 20, max_inputs: 512, max_media_items: 8 }
    }
}

/// Streaming callback: receives events, returns `false` to cancel.
pub type StreamFn<'a> = &'a mut (dyn FnMut(&Value) -> bool + Send);
pub type BoxedStream<'a> = Box<dyn FnMut(&Value) -> bool + Send + 'a>;

pub struct RunCtx<'a> {
    pub model: &'a Model,
    pub limits: &'a Limits,
    pub task: String,
    /// spec defaults ⊕ model defaults ⊕ request.
    pub params: Value,
    stream: Mutex<Option<BoxedStream<'a>>>,
}

impl<'a> RunCtx<'a> {
    pub fn new(
        model: &'a Model,
        limits: &'a Limits,
        task: &str,
        spec: &TaskSpec,
        req: &Value,
        stream: Option<BoxedStream<'a>>,
    ) -> Self {
        let mut params = json!({});
        crate::json::merge(&mut params, &model.manifest.defaults);
        crate::json::merge(&mut params, &spec.defaults);
        crate::json::merge(&mut params, req);
        RunCtx { model, limits, task: task.to_string(), params, stream: Mutex::new(stream) }
    }

    pub fn streaming(&self) -> bool {
        self.stream.lock().map(|s| s.is_some()).unwrap_or(false)
            && self.params.get("stream").and_then(Value::as_bool).unwrap_or(true)
    }

    /// Send an event; returns false when the consumer asked to stop.
    pub fn emit(&self, ev: Value) -> bool {
        match self.stream.lock() {
            Ok(mut g) => match g.as_mut() {
                Some(f) => f(&ev),
                None => true,
            },
            Err(_) => true,
        }
    }

    /// A request/default field rendered as text.
    pub fn field(&self, req: &Value, name: &str) -> Option<String> {
        let v = req.get(name).filter(|v| !v.is_null()).or_else(|| self.params.get(name).filter(|v| !v.is_null()))?;
        match v {
            Value::String(s) => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            Value::Bool(b) => Some(b.to_string()),
            other => Some(other.to_string()),
        }
    }

    pub fn param_usize(&self, k: &str) -> Option<usize> {
        crate::json::opt_usize(&self.params, k)
    }
    pub fn param_f32(&self, k: &str) -> Option<f32> {
        crate::json::opt_f32(&self.params, k)
    }
    pub fn param_bool(&self, k: &str) -> Option<bool> {
        self.params.get(k).and_then(Value::as_bool)
    }
    pub fn param_str(&self, k: &str) -> Option<&str> {
        self.params.get(k).and_then(Value::as_str)
    }

    pub fn sampling(&self) -> Result<crate::sampling::SamplingParams> {
        let mut v = self.params.clone();
        // OpenAI allows `stop` as a single string.
        if let Some(s) = v.get("stop").and_then(Value::as_str).map(str::to_string) {
            v["stop"] = json!([s]);
        }
        if v.get("stop").is_some_and(Value::is_null) {
            v["stop"] = json!([]);
        }
        if let Some(m) = v.get("max_completion_tokens").cloned().filter(|m| !m.is_null()) {
            v["max_tokens"] = m;
        }
        let mut p: crate::sampling::SamplingParams =
            serde_json::from_value(v).map_err(|e| Error::request(format!("invalid sampling parameters: {e}")))?;
        p.max_tokens = p.max_tokens.min(self.limits.max_new_tokens);
        Ok(p)
    }
}

pub fn run(model: &Model, limits: &Limits, task: &str, req: &Value, stream: Option<StreamFn<'_>>) -> Result<Value> {
    run_with(model, limits, &plugin::Plugins::new(), task, req, stream, 0)
}

/// Run a task with registered plugins available. A task name that matches no
/// spec but a registered pipeline runs that pipeline with a default spec.
pub fn run_with(
    model: &Model,
    limits: &Limits,
    plugins: &plugin::Plugins,
    task: &str,
    req: &Value,
    stream: Option<StreamFn<'_>>,
    depth: usize,
) -> Result<Value> {
    let name = spec::canonical(task);
    let implicit;
    let spec = match model.tasks.get(name) {
        Some(s) => s,
        None if plugins.contains_key(name) => {
            implicit = spec::resolve_specs(&[(name.to_string(), json!({ "kind": "plugin" }))].into_iter().collect())?
                .remove(name)
                .expect("just inserted");
            &implicit
        }
        None => {
            return Err(Error::not_found(format!(
                "unknown task '{task}' (known: {})",
                model.tasks.keys().cloned().collect::<Vec<_>>().join(", ")
            )));
        }
    };
    if !req.is_object() {
        return Err(Error::request("request must be a JSON object"));
    }
    let missing = spec.missing_components(model);
    if !missing.is_empty() {
        return Err(Error::unsupported(format!(
            "model '{}' cannot run task '{name}': missing component(s) {}",
            model.name,
            missing.join(", ")
        )));
    }
    let boxed: Option<BoxedStream<'_>> = stream.map(|f| Box::new(move |v: &Value| f(v)) as BoxedStream<'_>);
    let ctx = RunCtx::new(model, limits, name, spec, req, boxed);
    let mut out = match spec.kind {
        TaskKind::Generate => generate::run(&ctx, spec, req),
        TaskKind::Media => media::run(&ctx, spec, req),
        TaskKind::Embed => score::embed(&ctx, spec, req),
        TaskKind::Rerank => score::rerank(&ctx, spec, req),
        TaskKind::Decision => score::decision(&ctx, spec, req),
        TaskKind::Tokenize => util::tokenize(&ctx, req),
        TaskKind::Detokenize => util::detokenize(&ctx, req),
        TaskKind::Logits => util::logits(&ctx, spec, req),
        TaskKind::Preprocess => util::preprocess(&ctx, spec, req),
        TaskKind::Classify => classify::classify(&ctx, spec, req),
        TaskKind::TokenClassify => classify::token_classify(&ctx, spec, req),
        TaskKind::Score => classify::score(&ctx, spec, req),
        TaskKind::Similarity => classify::similarity(&ctx, spec, req),
        TaskKind::Custom => custom::run(&ctx, spec, req),
        TaskKind::Plugin => plugin::run(&ctx, spec, req, plugins, depth),
    }?;
    if let Some(o) = out.as_object_mut() {
        o.insert("task".into(), json!(name));
        o.insert("model".into(), json!(model.name));
    }
    Ok(out)
}
