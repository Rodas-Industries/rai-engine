//! Heads: linear or MLP maps on hidden states (see [`HeadConfig`]).

use super::config::{HeadActivation, HeadConfig};
use super::transformer::{Linear, TensorMap};
use crate::tensor::Mat;
use crate::{Error, Result, ops};

#[derive(Clone, Debug)]
pub struct Head {
    pub cfg: HeadConfig,
    layers: Vec<Linear>,
}

impl Head {
    pub fn load(name: &str, cfg: HeadConfig, map: &TensorMap) -> Result<Self> {
        let dims = cfg.layer_dims();
        let layers = if cfg.hidden.is_empty() {
            vec![Linear::load(map, name)?]
        } else {
            (0..dims.len()).map(|i| Linear::load(map, &format!("{name}.layers.{i}"))).collect::<Result<_>>()?
        };
        for (l, (i, o)) in layers.iter().zip(&dims) {
            if l.in_dim() != *i || l.out_dim() != *o {
                return Err(Error::model(format!(
                    "head '{name}': layer is {}→{}, config says {i}→{o}",
                    l.in_dim(),
                    l.out_dim()
                )));
            }
        }
        if !cfg.labels.is_empty() && cfg.labels.len() != cfg.out_dim {
            return Err(Error::model(format!(
                "head '{name}': {} labels for out_dim {}",
                cfg.labels.len(),
                cfg.out_dim
            )));
        }
        Ok(Head { cfg, layers })
    }

    pub fn in_dim(&self) -> usize {
        self.cfg.in_dim
    }

    pub fn out_dim(&self) -> usize {
        self.cfg.out_dim
    }

    pub fn labels(&self) -> &[String] {
        &self.cfg.labels
    }

    pub fn forward(&self, x: &Mat) -> Mat {
        let mut h = self.layers[0].forward(x);
        for l in &self.layers[1..] {
            let f: fn(f32) -> f32 = match self.cfg.activation {
                HeadActivation::Gelu => ops::gelu,
                HeadActivation::Relu => |v| v.max(0.0),
                HeadActivation::Silu => ops::silu,
                HeadActivation::Tanh => f32::tanh,
            };
            h.data.iter_mut().for_each(|v| *v = f(*v));
            h = l.forward(&h);
        }
        h
    }

    /// Apply to one vector.
    pub fn apply(&self, v: &[f32]) -> Result<Vec<f32>> {
        if v.len() != self.cfg.in_dim {
            return Err(Error::request(format!(
                "head expects a vector of {} values, got {}",
                self.cfg.in_dim,
                v.len()
            )));
        }
        Ok(self.forward(&Mat::from_vec(1, v.len(), v.to_vec())).data)
    }
}
