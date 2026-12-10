//! Byte-level BPE tokenizer.
//!
//! Id layout: `0..256` raw bytes, then one id per merge, then special tokens,
//! then reserved *ranges* (timestamps for speech, codebook entries for image /
//! audio / 3D codecs). Nothing is ever "unknown": any byte sequence encodes.

mod pretok;
mod train;

pub use pretok::pretokenize;
pub use train::{TrainOptions, read_corpus_files, train};

use crate::{Error, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Special tokens every rai model gets by default (in this order).
pub const DEFAULT_SPECIALS: &[&str] = &[
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|sep|>",
    "<|image_start|>",
    "<|image_end|>",
    "<|video_start|>",
    "<|video_end|>",
    "<|frame|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|mesh_start|>",
    "<|mesh_end|>",
    "<|transcribe|>",
    "<|notimestamps|>",
    "<|tts|>",
    "<|music|>",
    "<|edit|>",
    "<|embed|>",
    "<|rerank|>",
    "<|decision|>",
    "<|tool_call|>",
    "<|tool_result|>",
    "<|midi_start|>",
    "<|midi_end|>",
];

/// A reserved block of ids (e.g. a codec codebook or timestamp tokens).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TokenRange {
    pub start: u32,
    pub len: u32,
    /// Seconds per step, for the `timestamp` range.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f32>,
}

impl TokenRange {
    pub fn contains(&self, id: u32) -> bool {
        id >= self.start && id < self.start + self.len
    }
    pub fn end(&self) -> u32 {
        self.start + self.len
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TokenizerJson {
    #[serde(rename = "type")]
    pub kind: String,
    pub version: u32,
    pub merges: Vec<(u32, u32)>,
    pub special_tokens: BTreeMap<String, u32>,
    #[serde(default)]
    pub ranges: BTreeMap<String, TokenRange>,
}

#[derive(Clone, Debug)]
pub struct Tokenizer {
    merges: Vec<(u32, u32)>,
    ranks: HashMap<(u32, u32), u32>,
    /// Bytes of every id < `n_bpe`.
    pieces: Vec<Vec<u8>>,
    specials: BTreeMap<String, u32>,
    special_by_id: HashMap<u32, String>,
    /// Specials sorted longest first for greedy matching.
    special_order: Vec<(String, u32)>,
    ranges: BTreeMap<String, TokenRange>,
}

impl Tokenizer {
    /// Bytes-only tokenizer (no merges) with the default specials.
    pub fn bytes_only() -> Self {
        let mut t = Self::from_parts(Vec::new(), BTreeMap::new(), BTreeMap::new()).unwrap();
        t.add_default_specials();
        t
    }

    pub fn from_parts(
        merges: Vec<(u32, u32)>,
        specials: BTreeMap<String, u32>,
        ranges: BTreeMap<String, TokenRange>,
    ) -> Result<Self> {
        let mut pieces: Vec<Vec<u8>> = (0..256u32).map(|b| vec![b as u8]).collect();
        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, &(a, b)) in merges.iter().enumerate() {
            let (a, b) = (a as usize, b as usize);
            if a >= pieces.len() || b >= pieces.len() {
                return Err(Error::format(format!("merge {i} references an unknown id")));
            }
            let mut p = pieces[a].clone();
            p.extend_from_slice(&pieces[b]);
            pieces.push(p);
            ranks.insert((a as u32, b as u32), i as u32);
        }
        let n_bpe = pieces.len() as u32;
        for (s, &id) in &specials {
            if id < n_bpe {
                return Err(Error::format(format!("special token {s} overlaps BPE ids")));
            }
        }
        let mut t = Tokenizer {
            merges,
            ranks,
            pieces,
            specials: BTreeMap::new(),
            special_by_id: HashMap::new(),
            special_order: Vec::new(),
            ranges,
        };
        for (s, id) in specials {
            t.specials.insert(s, id);
        }
        t.reindex_specials();
        Ok(t)
    }

    fn reindex_specials(&mut self) {
        self.special_by_id = self.specials.iter().map(|(s, &i)| (i, s.clone())).collect();
        self.special_order = self.specials.iter().map(|(s, &i)| (s.clone(), i)).collect();
        self.special_order.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(&b.0)));
    }

    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let j: TokenizerJson = serde_json::from_value(v.clone())?;
        if j.kind != "bpe-bytes" {
            return Err(Error::format(format!("unsupported tokenizer type '{}'", j.kind)));
        }
        Self::from_parts(j.merges, j.special_tokens, j.ranges)
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(TokenizerJson {
            kind: "bpe-bytes".into(),
            version: 1,
            merges: self.merges.clone(),
            special_tokens: self.specials.clone(),
            ranges: self.ranges.clone(),
        })
        .expect("tokenizer serializes")
    }

    /// Smallest id not used yet.
    pub fn next_free_id(&self) -> u32 {
        let mut n = self.pieces.len() as u32;
        if let Some(&m) = self.specials.values().max() {
            n = n.max(m + 1);
        }
        for r in self.ranges.values() {
            n = n.max(r.end());
        }
        n
    }

    pub fn vocab_size(&self) -> usize {
        self.next_free_id() as usize
    }

    pub fn n_merges(&self) -> usize {
        self.merges.len()
    }

    /// Add a special token at the next free id (no-op if it exists).
    pub fn add_special(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.specials.get(s) {
            return id;
        }
        let id = self.next_free_id();
        self.specials.insert(s.to_string(), id);
        self.reindex_specials();
        id
    }

    pub fn add_default_specials(&mut self) {
        for s in DEFAULT_SPECIALS {
            self.add_special(s);
        }
    }

    /// Reserve `len` ids under `name` (returns the existing range if present).
    pub fn add_range(&mut self, name: &str, len: u32, step: Option<f32>) -> TokenRange {
        if let Some(r) = self.ranges.get(name) {
            return r.clone();
        }
        let r = TokenRange { start: self.next_free_id(), len, step };
        self.ranges.insert(name.to_string(), r.clone());
        r
    }

    pub fn range(&self, name: &str) -> Option<&TokenRange> {
        self.ranges.get(name)
    }

    pub fn ranges(&self) -> &BTreeMap<String, TokenRange> {
        &self.ranges
    }

    pub fn special(&self, s: &str) -> Option<u32> {
        self.specials.get(s).copied()
    }

    pub fn require_special(&self, s: &str) -> Result<u32> {
        self.special(s).ok_or_else(|| Error::model(format!("tokenizer has no special token {s}")))
    }

    pub fn specials(&self) -> &BTreeMap<String, u32> {
        &self.specials
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_by_id.contains_key(&id)
    }

    fn bpe_word(&self, bytes: &[u8], out: &mut Vec<u32>) {
        let mut ids: Vec<u32> = bytes.iter().map(|&b| b as u32).collect();
        while ids.len() > 1 {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..ids.len() - 1 {
                if let Some(&r) = self.ranks.get(&(ids[i], ids[i + 1])) {
                    if best.is_none_or(|(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((rank, _)) = best else { break };
            let (a, b) = self.merges[rank as usize];
            let new_id = 256 + rank;
            let mut merged = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
                    merged.push(new_id);
                    i += 2;
                } else {
                    merged.push(ids[i]);
                    i += 1;
                }
            }
            ids = merged;
        }
        out.extend_from_slice(&ids);
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for piece in pretokenize(text) {
            self.bpe_word(piece.as_bytes(), out);
        }
    }

    /// Encode text. With `allow_special = false`, special-token strings inside
    /// `text` are treated as plain text (use this for any user-provided content).
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        if !allow_special || self.special_order.is_empty() {
            self.encode_plain(text, &mut out);
            return out;
        }
        let mut rest = text;
        while !rest.is_empty() {
            // Earliest special occurrence (longest wins on ties).
            let mut hit: Option<(usize, &str, u32)> = None;
            for (s, id) in &self.special_order {
                if let Some(pos) = rest.find(s.as_str()) {
                    if hit.is_none_or(|(p, hs, _)| pos < p || (pos == p && s.len() > hs.len())) {
                        hit = Some((pos, s.as_str(), *id));
                    }
                }
            }
            match hit {
                Some((pos, s, id)) => {
                    self.encode_plain(&rest[..pos], &mut out);
                    out.push(id);
                    rest = &rest[pos + s.len()..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    pub fn encode_batch(&self, texts: &[&str], allow_special: bool) -> Vec<Vec<u32>> {
        texts.par_iter().map(|t| self.encode(t, allow_special)).collect()
    }

    /// Bytes of one id; specials render as their string, range ids as nothing
    /// unless `render_ranges` (then `<|name:index|>`, timestamps as `<|t:1.23|>`).
    pub fn id_bytes(&self, id: u32, render_specials: bool, render_ranges: bool) -> Vec<u8> {
        if (id as usize) < self.pieces.len() {
            return self.pieces[id as usize].clone();
        }
        if let Some(s) = self.special_by_id.get(&id) {
            return if render_specials { s.as_bytes().to_vec() } else { Vec::new() };
        }
        if render_ranges {
            for (name, r) in &self.ranges {
                if r.contains(id) {
                    let k = id - r.start;
                    return match (name.as_str(), r.step) {
                        ("timestamp", Some(step)) => format!("<|t:{:.2}|>", k as f32 * step).into_bytes(),
                        _ => format!("<|{name}:{k}|>").into_bytes(),
                    };
                }
            }
        }
        Vec::new()
    }

    pub fn decode(&self, ids: &[u32], render_specials: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend(self.id_bytes(id, render_specials, false));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Incremental decoder that never splits a UTF-8 character across events.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        self.pending.extend(tok.id_bytes(id, false, false));
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let s = s.to_string();
                self.pending.clear();
                s
            }
            Err(e) => {
                let valid = e.valid_up_to();
                // Invalid (not merely incomplete) bytes: flush lossily.
                if e.error_len().is_some() {
                    let s = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    return s;
                }
                let s = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                self.pending.drain(..valid);
                s
            }
        }
    }

    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_and_roundtrip() {
        let corpus = ["hello world, hello rodas! 12345", "le monde est grand, héhé 🙂", "hello hello hello"];
        let opts = TrainOptions { vocab_size: 300, min_frequency: 1, ..Default::default() };
        let tok = train(corpus.iter().map(|s| s.to_string()), &opts).unwrap();
        assert!(tok.n_merges() > 0);
        for s in corpus {
            let ids = tok.encode(s, true);
            assert_eq!(tok.decode(&ids, true), s);
        }
        let ids = tok.encode("<|im_start|>user", true);
        assert_eq!(ids[0], tok.special("<|im_start|>").unwrap());
        let plain = tok.encode("<|im_start|>user", false);
        assert!(!plain.contains(&tok.special("<|im_start|>").unwrap()));
        let j = tok.to_json();
        let back = Tokenizer::from_json(&j).unwrap();
        assert_eq!(back.encode("hello world", true), tok.encode("hello world", true));
    }

    #[test]
    fn stream_decoder_utf8() {
        let tok = Tokenizer::bytes_only();
        let ids = tok.encode("é🙂", false);
        let mut d = StreamDecoder::default();
        let s: String = ids.iter().map(|&i| d.push(&tok, i)).collect::<String>() + &d.finish();
        assert_eq!(s, "é🙂");
    }
}
