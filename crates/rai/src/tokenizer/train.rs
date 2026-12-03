//! BPE training with incremental pair counts (heap + lazy invalidation), so it
//! scales to large corpora: cost is proportional to the words touched by each
//! merge, not to the corpus size.

use super::{Tokenizer, pretokenize};
use crate::{Error, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainOptions {
    /// Target number of BPE ids (bytes + merges). Specials/ranges come on top.
    pub vocab_size: usize,
    /// Pairs seen fewer times than this are never merged.
    pub min_frequency: u64,
    /// Extra special tokens (added after the defaults).
    pub special_tokens: Vec<String>,
    /// Add [`super::DEFAULT_SPECIALS`].
    pub default_specials: bool,
    /// Number of timestamp tokens to reserve (0 = none) and their step in seconds.
    pub timestamps: u32,
    pub timestamp_step: f32,
    /// Pieces longer than this (in bytes) are ignored when counting.
    pub max_piece_bytes: usize,
}

impl Default for TrainOptions {
    fn default() -> Self {
        TrainOptions {
            vocab_size: 32_000,
            min_frequency: 2,
            special_tokens: Vec::new(),
            default_specials: true,
            timestamps: 1501,
            timestamp_step: 0.02,
            max_piece_bytes: 64,
        }
    }
}

type Pair = (u32, u32);

pub fn train<I: IntoIterator<Item = String>>(texts: I, opts: &TrainOptions) -> Result<Tokenizer> {
    if opts.vocab_size < 256 {
        return Err(Error::request("vocab_size must be >= 256"));
    }
    // 1. Count pieces in parallel batches.
    let mut counts: HashMap<Vec<u8>, u64> = HashMap::new();
    let mut batch = Vec::with_capacity(4096);
    let flush = |batch: &mut Vec<String>, counts: &mut HashMap<Vec<u8>, u64>| {
        let local = batch
            .par_iter()
            .fold(HashMap::<Vec<u8>, u64>::new, |mut m, t| {
                for p in pretokenize(t) {
                    if p.len() <= opts.max_piece_bytes {
                        *m.entry(p.as_bytes().to_vec()).or_default() += 1;
                    }
                }
                m
            })
            .reduce(HashMap::new, |mut a, b| {
                for (k, v) in b {
                    *a.entry(k).or_default() += v;
                }
                a
            });
        for (k, v) in local {
            *counts.entry(k).or_default() += v;
        }
        batch.clear();
    };
    for t in texts {
        batch.push(t);
        if batch.len() == batch.capacity() {
            flush(&mut batch, &mut counts);
        }
    }
    flush(&mut batch, &mut counts);

    // 2. Words as symbol sequences.
    let mut words: Vec<(Vec<u32>, u64)> =
        counts.into_iter().map(|(w, c)| (w.into_iter().map(u32::from).collect(), c)).collect();
    words.sort(); // determinism
    let mut pair_counts: HashMap<Pair, i64> = HashMap::new();
    let mut where_: HashMap<Pair, HashSet<usize>> = HashMap::new();
    for (wi, (syms, c)) in words.iter().enumerate() {
        for p in syms.windows(2) {
            let pair = (p[0], p[1]);
            *pair_counts.entry(pair).or_default() += *c as i64;
            where_.entry(pair).or_default().insert(wi);
        }
    }
    let mut heap: BinaryHeap<(i64, Reverse<Pair>)> = pair_counts.iter().map(|(&p, &c)| (c, Reverse(p))).collect();

    // 3. Merge loop.
    let target_merges = opts.vocab_size - 256;
    let mut merges: Vec<Pair> = Vec::with_capacity(target_merges);
    while merges.len() < target_merges {
        let Some((c, Reverse(pair))) = heap.pop() else { break };
        let current = *pair_counts.get(&pair).unwrap_or(&0);
        if current != c {
            if current > 0 {
                heap.push((current, Reverse(pair)));
            }
            continue;
        }
        if (c as u64) < opts.min_frequency.max(1) {
            break;
        }
        let new_id = 256 + merges.len() as u32;
        merges.push(pair);
        let affected: Vec<usize> = where_.remove(&pair).map(|s| s.into_iter().collect()).unwrap_or_default();
        let mut touched: HashSet<Pair> = HashSet::new();
        for wi in affected {
            let (syms, wc) = &mut words[wi];
            let wc = *wc as i64;
            if !syms.windows(2).any(|w| (w[0], w[1]) == pair) {
                continue;
            }
            for p in syms.windows(2) {
                let pp = (p[0], p[1]);
                *pair_counts.entry(pp).or_default() -= wc;
                touched.insert(pp);
            }
            let mut merged = Vec::with_capacity(syms.len());
            let mut i = 0;
            while i < syms.len() {
                if i + 1 < syms.len() && (syms[i], syms[i + 1]) == pair {
                    merged.push(new_id);
                    i += 2;
                } else {
                    merged.push(syms[i]);
                    i += 1;
                }
            }
            *syms = merged;
            for p in syms.windows(2) {
                let pp = (p[0], p[1]);
                *pair_counts.entry(pp).or_default() += wc;
                where_.entry(pp).or_default().insert(wi);
                touched.insert(pp);
            }
        }
        pair_counts.remove(&pair);
        for p in touched {
            if let Some(&c) = pair_counts.get(&p) {
                if c > 0 {
                    heap.push((c, Reverse(p)));
                }
            }
        }
    }

    let mut tok = Tokenizer::from_parts(merges, BTreeMap::new(), BTreeMap::new())?;
    if opts.default_specials {
        tok.add_default_specials();
    }
    for s in &opts.special_tokens {
        tok.add_special(s);
    }
    if opts.timestamps > 0 {
        tok.add_range("timestamp", opts.timestamps, Some(opts.timestamp_step));
    }
    Ok(tok)
}

/// Read training text from files: `.jsonl` (field `text`), anything else as
/// UTF-8 text split on blank lines. `.zst` files are decompressed on the fly.
pub fn read_corpus_files(paths: &[std::path::PathBuf]) -> Result<Vec<String>> {
    use std::io::Read;
    let mut out = Vec::new();
    for p in paths {
        let raw = std::fs::read(p)?;
        let name = p.to_string_lossy().to_string();
        let (bytes, name) = if let Some(stem) = name.strip_suffix(".zst") {
            let mut d = Vec::new();
            zstd::stream::Decoder::new(&raw[..])?.read_to_end(&mut d)?;
            (d, stem.to_string())
        } else {
            (raw, name)
        };
        let text = String::from_utf8_lossy(&bytes);
        if name.ends_with(".jsonl") {
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let v: serde_json::Value = serde_json::from_str(line)?;
                if let Some(t) = v.get("text").and_then(|t| t.as_str()) {
                    out.push(t.to_string());
                }
            }
        } else {
            out.extend(text.split("\n\n").filter(|s| !s.trim().is_empty()).map(str::to_string));
        }
    }
    Ok(out)
}
