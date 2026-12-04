//! The engine: a registry of loaded models, routing of tasks to models, a
//! dedicated thread pool and hot swapping.

use crate::device::DeviceConfig;
pub use crate::model::LoadOptions;
use crate::model::Model;
use crate::tasks::plugin::{Pipeline, Plugins};
use crate::tasks::{self, Limits, StreamFn};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, RwLock};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineConfig {
    /// Worker threads for CPU kernels (0 = one per physical core: generation is memory-bound, and
    /// a second thread per core only competes for the same memory bandwidth).
    pub threads: usize,
    pub device: DeviceConfig,
    pub limits: Limits,
    /// Model used when a request names none and no route matches.
    pub default_model: Option<String>,
    /// Task → model name.
    pub routes: BTreeMap<String, String>,
    /// Task spec overrides / custom tasks applied to every model.
    pub tasks: BTreeMap<String, Value>,
}

pub struct Engine {
    cfg: EngineConfig,
    pool: rayon::ThreadPool,
    models: RwLock<BTreeMap<String, Arc<Model>>>,
    plugins: RwLock<Plugins>,
}

impl Engine {
    pub fn new(cfg: EngineConfig) -> Result<Self> {
        let mut b = rayon::ThreadPoolBuilder::new().thread_name(|i| format!("rai-worker-{i}"));
        b = b.num_threads(if cfg.threads > 0 { cfg.threads } else { crate::device::physical_cores() });
        let pool = b.build().map_err(|e| Error::device(format!("thread pool: {e}")))?;
        Ok(Engine { cfg, pool, models: RwLock::new(BTreeMap::new()), plugins: RwLock::new(Plugins::new()) })
    }

    pub fn from_json(config: &str) -> Result<Self> {
        let cfg: EngineConfig =
            if config.trim().is_empty() { EngineConfig::default() } else { serde_json::from_str(config)? };
        Self::new(cfg)
    }

    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    /// Load (or atomically replace) model `name`. Requests already running on
    /// the previous version finish on it; new requests see the new one.
    pub fn load_model(&self, name: &str, path: impl AsRef<Path>, opts: &LoadOptions) -> Result<Value> {
        if name.is_empty() || name.len() > 128 {
            return Err(Error::request("model name must be 1..=128 characters"));
        }
        let path = path.as_ref().to_path_buf();
        let model = self.pool.install(|| Model::load(name, &path, opts, &self.cfg.device, &self.cfg.tasks))?;
        let info = model.info();
        self.models
            .write()
            .map_err(|_| Error::model("model registry poisoned"))?
            .insert(name.to_string(), Arc::new(model));
        Ok(info)
    }

    pub fn unload_model(&self, name: &str) -> Result<()> {
        self.models
            .write()
            .map_err(|_| Error::model("model registry poisoned"))?
            .remove(name)
            .map(|_| ())
            .ok_or_else(|| Error::not_found(format!("model '{name}' is not loaded")))
    }

    /// Atomically move model `from` to name `to` (replacing `to`). Used for
    /// validate-then-swap hot reloads.
    pub fn rename_model(&self, from: &str, to: &str) -> Result<()> {
        let mut m = self.models.write().map_err(|_| Error::model("model registry poisoned"))?;
        let model = m.remove(from).ok_or_else(|| Error::not_found(format!("model '{from}' is not loaded")))?;
        // `Model::name` is informational; the registry key is authoritative.
        m.insert(to.to_string(), model);
        Ok(())
    }

    /// Run `f` on the engine's thread pool (the one tasks use).
    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.pool.install(f)
    }

    pub fn model(&self, name: &str) -> Result<Arc<Model>> {
        self.models
            .read()
            .map_err(|_| Error::model("model registry poisoned"))?
            .get(name)
            .cloned()
            .ok_or_else(|| Error::not_found(format!("model '{name}' is not loaded")))
    }

    pub fn model_names(&self) -> Vec<String> {
        self.models.read().map(|m| m.keys().cloned().collect()).unwrap_or_default()
    }

    /// Which model serves `task` for this request.
    pub fn route(&self, task: &str, req: &Value) -> Result<Arc<Model>> {
        if let Some(name) = req.get("model").and_then(Value::as_str) {
            return self.model(name);
        }
        let canon = tasks::spec::canonical(task);
        if let Some(name) = self.cfg.routes.get(canon).or_else(|| self.cfg.routes.get(task)) {
            return self.model(name);
        }
        if let Some(name) = &self.cfg.default_model {
            return self.model(name);
        }
        let models = self.models.read().map_err(|_| Error::model("model registry poisoned"))?;
        // First model that can run the task, else the only model.
        if let Some(m) = models.values().find(|m| m.supported_tasks().iter().any(|t| t == canon)) {
            return Ok(m.clone());
        }
        models.values().next().cloned().ok_or_else(|| Error::not_found("no model is loaded"))
    }

    /// Run a task. `stream` receives events (`token`, `segment`, `progress`,
    /// `item`) and returns `false` to cancel.
    pub fn run(&self, task: &str, req: &Value, stream: Option<StreamFn<'_>>) -> Result<Value> {
        let model = self.route(task, req)?;
        let plugins = self.plugins.read().map_err(|_| Error::model("plugin registry poisoned"))?.clone();
        let mut out =
            self.pool.install(|| tasks::run_with(&model, &self.cfg.limits, &plugins, task, req, stream, 0))?;
        // Report the registry name it was asked for: `Model::name` is stale after `rename_model`.
        if let (Some(name), Some(o)) = (req.get("model").and_then(Value::as_str), out.as_object_mut()) {
            o.insert("model".into(), Value::String(name.to_string()));
        }
        Ok(out)
    }

    /// Register (or replace) a pipeline. It runs for tasks with
    /// `kind = "plugin"` and `plugin = name` (or named `name`), and for a
    /// task called `name` when no spec of that name exists.
    pub fn register_pipeline(&self, name: &str, pipeline: Arc<dyn Pipeline>) -> Result<()> {
        if name.is_empty() || name.len() > 128 {
            return Err(Error::request("pipeline name must be 1..=128 characters"));
        }
        self.plugins.write().map_err(|_| Error::model("plugin registry poisoned"))?.insert(name.to_string(), pipeline);
        Ok(())
    }

    pub fn unregister_pipeline(&self, name: &str) -> Result<()> {
        self.plugins
            .write()
            .map_err(|_| Error::model("plugin registry poisoned"))?
            .remove(name)
            .map(|_| ())
            .ok_or_else(|| Error::not_found(format!("pipeline '{name}' is not registered")))
    }

    pub fn pipeline_names(&self) -> Vec<String> {
        self.plugins.read().map(|p| p.keys().cloned().collect()).unwrap_or_default()
    }

    pub fn info(&self) -> Value {
        let models: BTreeMap<String, Value> =
            self.models.read().map(|m| m.iter().map(|(k, v)| (k.clone(), v.info())).collect()).unwrap_or_default();
        json!({
            "engine": "rai-engine",
            "version": crate::VERSION,
            "threads": self.pool.current_num_threads(),
            "devices": crate::device::devices(),
            "device_config": self.cfg.device,
            "models": models,
            "routes": self.cfg.routes,
            "builtin_tasks": crate::tasks::spec::builtin_specs().keys().cloned().collect::<Vec<_>>(),
            "pipelines": self.pipeline_names(),
        })
    }
}
