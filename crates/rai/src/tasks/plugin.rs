//! Plugins: application code that runs as a task (`kind = "plugin"`), with
//! access to the model through [`PluginContext`]. Register them with
//! [`crate::Engine::register_pipeline`] (Rust) or `rai_engine_register_pipeline`
//! (C ABI, so Python / C# / Go / Node / Ruby code can be a pipeline too).
//!
//! Use a plugin when a declarative `custom` task is not enough: search over
//! actions, multi-step reasoning loops, environment-specific parsing, calling
//! several tasks and combining their results, …

use super::RunCtx;
use super::prompt::Prompt;
use super::score::{continuation_logprob, forward_hidden, pool, render_with};
use super::spec::{Pooling, TaskKind, TaskSpec};
use crate::model::Model;
use crate::tensor::Tensor;
use crate::{Error, Result};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Maximum nesting of `run_task` calls made by plugins.
pub const MAX_DEPTH: usize = 8;

pub trait Pipeline: Send + Sync {
    fn run(&self, ctx: &PluginContext<'_, '_>, request: &Value) -> Result<Value>;
}

impl<F> Pipeline for F
where
    F: Fn(&PluginContext<'_, '_>, &Value) -> Result<Value> + Send + Sync,
{
    fn run(&self, ctx: &PluginContext<'_, '_>, request: &Value) -> Result<Value> {
        self(ctx, request)
    }
}

pub type Plugins = BTreeMap<String, Arc<dyn Pipeline>>;

pub struct PluginContext<'a, 'c> {
    pub(crate) ctx: &'a RunCtx<'c>,
    pub(crate) spec: &'a TaskSpec,
    pub(crate) plugins: &'a Plugins,
    pub(crate) depth: usize,
}

impl PluginContext<'_, '_> {
    pub fn model(&self) -> &Model {
        self.ctx.model
    }

    pub fn spec(&self) -> &TaskSpec {
        self.spec
    }

    /// The task's free-form `config`.
    pub fn config(&self) -> &Value {
        &self.spec.config
    }

    /// Spec defaults ⊕ model defaults ⊕ request.
    pub fn params(&self) -> &Value {
        &self.ctx.params
    }

    /// Stream an event to the caller; false = the caller cancelled.
    pub fn emit(&self, event: Value) -> bool {
        self.ctx.emit(event)
    }

    /// Run another task on the same model (no streaming).
    pub fn run_task(&self, task: &str, request: &Value) -> Result<Value> {
        if self.depth >= MAX_DEPTH {
            return Err(Error::request("plugin call depth exceeded"));
        }
        super::run_with(self.ctx.model, self.ctx.limits, self.plugins, task, request, None, self.depth + 1)
    }

    fn sub_spec(&self, template: Option<&str>) -> TaskSpec {
        let mut s = self.spec.clone();
        s.kind = TaskKind::Generate;
        s.template = template.map(str::to_string).unwrap_or_else(|| self.spec.template.clone());
        s
    }

    fn render(&self, template: Option<&str>, request: &Value) -> Result<(TaskSpec, Prompt)> {
        let spec = self.sub_spec(template);
        let ctx = RunCtx::new(self.ctx.model, self.ctx.limits, &self.ctx.task, &spec, request, None);
        let p = render_with(&ctx, &spec, &spec.template, request)?;
        Ok((spec, p))
    }

    /// Pooled final hidden state of a rendered template.
    pub fn hidden(&self, template: Option<&str>, request: &Value, pooling: Pooling) -> Result<Vec<f32>> {
        let (spec, p) = self.render(template, request)?;
        let lm = self.ctx.model.transformer(&spec.lm)?;
        Ok(pool(&forward_hidden(lm, &p)?, pooling))
    }

    /// Apply a head component to a vector.
    pub fn head(&self, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        self.ctx.model.head(name)?.apply(input)
    }

    /// Generate text from a template rendered with `request` (sampling parameters in `request`).
    pub fn generate(&self, template: Option<&str>, request: &Value) -> Result<Value> {
        let spec = self.sub_spec(template);
        let ctx = RunCtx::new(self.ctx.model, self.ctx.limits, &self.ctx.task, &spec, request, None);
        super::generate::run(&ctx, &spec, request)
    }

    /// Σ log p(`target` | rendered template) and the number of target tokens.
    pub fn logprob(&self, template: Option<&str>, request: &Value, target: &str) -> Result<(f32, usize)> {
        let (spec, mut p) = self.render(template, request)?;
        if p.is_empty() {
            p.push_ids(&[self.ctx.model.tokenizer.require_special("<|endoftext|>")?]);
        }
        let lm = self.ctx.model.transformer(&spec.lm)?;
        let ids = self.ctx.model.tokenizer.encode(target, false);
        continuation_logprob(lm, &p, &ids)
    }

    /// A tensor of a `custom` component.
    pub fn tensor(&self, component: &str, name: &str) -> Result<&Tensor> {
        self.ctx
            .model
            .customs
            .get(component)
            .and_then(|c| c.tensors.get(name))
            .ok_or_else(|| Error::not_found(format!("custom tensor '{component}.{name}'")))
    }

    /// JSON dispatcher used by the C ABI (`rai_pipeline_call`). Ops:
    /// `task {task, request}`, `hidden {template?, request, pooling?}`,
    /// `head {head, input}`, `generate {template?, request}`,
    /// `logprob {template?, request, target}`, `tensor {component, name}`,
    /// `config {}`, `params {}`, `model {}`.
    pub fn call(&self, op: &str, args: &Value) -> Result<Value> {
        let req = args.get("request").cloned().unwrap_or_else(|| json!({}));
        let template = args.get("template").and_then(Value::as_str);
        match op {
            "task" => self.run_task(crate::json::str_field(args, "task")?, &req),
            "hidden" => {
                let pooling = match args.get("pooling").and_then(Value::as_str) {
                    Some("mean") => Pooling::Mean,
                    _ => Pooling::Last,
                };
                Ok(json!({ "vector": self.hidden(template, &req, pooling)? }))
            }
            "head" => {
                let input: Vec<f32> = serde_json::from_value(args.get("input").cloned().unwrap_or(Value::Null))
                    .map_err(|_| Error::request("'input' must be an array of numbers"))?;
                Ok(json!({ "output": self.head(crate::json::str_field(args, "head")?, &input)? }))
            }
            "generate" => self.generate(template, &req),
            "logprob" => {
                let (lp, n) = self.logprob(template, &req, crate::json::str_field(args, "target")?)?;
                Ok(json!({ "logprob": lp, "tokens": n }))
            }
            "tensor" => {
                let t =
                    self.tensor(crate::json::str_field(args, "component")?, crate::json::str_field(args, "name")?)?;
                Ok(
                    json!({ "shape": t.shape, "f32_b64": crate::json::b64_encode(bytemuck::cast_slice(&t.to_f32_vec())) }),
                )
            }
            "config" => Ok(self.spec.config.clone()),
            "params" => Ok(self.ctx.params.clone()),
            "model" => Ok(self.ctx.model.info()),
            other => Err(Error::request(format!("unknown pipeline op '{other}'"))),
        }
    }
}

pub(crate) fn run(ctx: &RunCtx, spec: &TaskSpec, req: &Value, plugins: &Plugins, depth: usize) -> Result<Value> {
    let name = spec.plugin.clone().unwrap_or_else(|| ctx.task.clone());
    let plugin = plugins.get(&name).ok_or_else(|| Error::not_found(format!("pipeline '{name}' is not registered")))?;
    plugin.run(&PluginContext { ctx, spec, plugins, depth }, req)
}
