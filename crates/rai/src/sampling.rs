//! Token sampling: temperature, top-k, top-p, min-p, repetition / presence /
//! frequency penalties, id-range masks and seeds.

use crate::rng::Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// How many recent tokens penalties look at (0 = all generated tokens).
    pub penalty_window: usize,
    pub seed: Option<u64>,
    pub max_tokens: usize,
    pub stop: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            penalty_window: 256,
            seed: None,
            max_tokens: 256,
            stop: Vec::new(),
        }
    }
}

/// Which ids may be sampled.
#[derive(Clone, Debug, Default)]
pub struct Mask {
    /// Allowed `[start, end)` ranges; empty = everything allowed.
    pub allow: Vec<(u32, u32)>,
    /// Ids that are always banned.
    pub ban: Vec<u32>,
}

impl Mask {
    pub fn only(ranges: Vec<(u32, u32)>) -> Self {
        Mask { allow: ranges, ban: Vec::new() }
    }

    fn allowed(&self, id: u32) -> bool {
        (self.allow.is_empty() || self.allow.iter().any(|&(a, b)| id >= a && id < b)) && !self.ban.contains(&id)
    }
}

pub struct Sampler {
    pub params: SamplingParams,
    rng: Rng,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let rng = params.seed.map(Rng::new).unwrap_or_else(Rng::from_entropy);
        Sampler { params, rng }
    }

    /// Pick the next id from `logits` given the tokens generated so far.
    pub fn sample(&mut self, logits: &[f32], history: &[u32], mask: &Mask) -> u32 {
        let p = &self.params;
        let mut cand: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(i, v)| v.is_finite() && mask.allowed(*i as u32))
            .map(|(i, &v)| (i as u32, v))
            .collect();
        if cand.is_empty() {
            // Nothing allowed is finite: fall back to the first allowed id.
            return (0..logits.len() as u32).find(|&i| mask.allowed(i)).unwrap_or(0);
        }
        let window =
            if p.penalty_window == 0 { history } else { &history[history.len().saturating_sub(p.penalty_window)..] };
        if !window.is_empty()
            && (p.repetition_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0)
        {
            let mut counts: HashMap<u32, u32> = HashMap::new();
            for &t in window {
                *counts.entry(t).or_default() += 1;
            }
            for (id, v) in cand.iter_mut() {
                if let Some(&c) = counts.get(id) {
                    if p.repetition_penalty != 1.0 {
                        *v = if *v > 0.0 { *v / p.repetition_penalty } else { *v * p.repetition_penalty };
                    }
                    *v -= p.presence_penalty + p.frequency_penalty * c as f32;
                }
            }
        }
        if p.temperature <= 0.0 {
            return cand.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
        }
        for (_, v) in cand.iter_mut() {
            *v /= p.temperature;
        }
        if p.top_k > 0 && cand.len() > p.top_k {
            // Only the top k are sorted (a full sort of a large vocabulary costs more than the step).
            cand.select_nth_unstable_by(p.top_k - 1, |a, b| b.1.total_cmp(&a.1));
            cand.truncate(p.top_k);
        }
        cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let m = cand[0].1;
        let mut probs: Vec<f32> = cand.iter().map(|(_, v)| (v - m).exp()).collect();
        let sum: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|x| *x /= sum);
        let mut keep = probs.len();
        if p.min_p > 0.0 {
            let thr = probs[0] * p.min_p;
            keep = keep.min(probs.iter().position(|&x| x < thr).unwrap_or(keep).max(1));
        }
        if p.top_p > 0.0 && p.top_p < 1.0 {
            let mut acc = 0.0;
            for (i, x) in probs.iter().enumerate() {
                acc += x;
                if acc >= p.top_p {
                    keep = keep.min(i + 1);
                    break;
                }
            }
        }
        let total: f32 = probs[..keep].iter().sum();
        let mut r = self.rng.next_f32() * total;
        for (i, x) in probs[..keep].iter().enumerate() {
            r -= x;
            if r <= 0.0 {
                return cand[i].0;
            }
        }
        cand[keep - 1].0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_mask() {
        let mut s = Sampler::new(SamplingParams { temperature: 0.0, ..Default::default() });
        let logits = [0.1, 3.0, 2.0, 5.0];
        assert_eq!(s.sample(&logits, &[], &Mask::default()), 3);
        assert_eq!(s.sample(&logits, &[], &Mask::only(vec![(0, 3)])), 1);
        let mut s = Sampler::new(SamplingParams { temperature: 1.0, top_k: 1, seed: Some(1), ..Default::default() });
        assert_eq!(s.sample(&logits, &[], &Mask::default()), 3);
    }
}
