# File formats

All integers are little-endian.

## `.rai` model container (version 1)

```
0   8 bytes   magic "RAIMODEL"
8   u32       version (1)
12  u32       reserved (0)
16  u64       header length H
24  H bytes   header: UTF-8 JSON
              { "manifest": {...}, "tensors": { "<name>": { "dtype", "shape", "offset", "nbytes" } } }
    padding   zeros up to a multiple of 64
    data      tensors; `offset` is relative to the start of data and is a multiple of 64
```

| dtype | layout |
|---|---|
| `f32` | IEEE-754 binary32 |
| `f16` | IEEE-754 binary16 |
| `bf16` | bfloat16 |
| `q8_0` | per row, blocks of 32 values: f16 scale `d` then 32 × i8 `q`; value = `d · q` (rows must be a multiple of 32 wide) |
| `q4_k` | per row, super-blocks of 256 values in 144 bytes (4.5 bits per weight, GGUF's `Q4_K` layout): f16 `d`, f16 `dmin`, 12 bytes of 6-bit scales and mins for the 8 sub-blocks of 32, then 128 bytes of 4-bit `q` (byte `i` of group `g` holds values `64g + i` in its low nibble and `64g + 32 + i` in its high one); value = `d · scale[j] · q − dmin · min[j]` (rows must be a multiple of 256 wide) |

Writers write `<file>.rai.tmp` then rename. `rai convert` quantizes 2-D
`*.weight` matrices (not norms, biases, codebooks or position tables).
`rai convert --optimize` picks per matrix: q8_0 for those of at least 2²⁰ values
(embeddings / output head, large layers: memory-bound, halving their bytes pays),
f16 for smaller ones. Outputs stay nearly identical (mean KL ≈ 2e-3 against f32
on a trained test model).

`--dtype q4_k` keeps the token embeddings and the output head in q8_0 (the most
sensitive matrices; GGUF's Q4_K_M keeps them in more bits too), and so are
matrices whose rows are not a multiple of 256 wide. On an 18M-parameter
Wikipedia model: q8_0 +0.3 % perplexity, q4_k +4 % (larger models lose less).

## `.m.rai` ("Minimalized Compiled RAI Model")

A compressed `.rai`, written by `rai convert --compress` (or any output named
`*.m.rai`) and loaded by `load_model` like a `.rai` (detected by its magic, not
its name). Lossless: the same tensors come back.

```
0   8 bytes   magic "RAIMINI1"
8   u32       version (1)
12  u32       flags: bit 0 = tensor bytes split into planes
16  u64       length of the decompressed .rai image
24  ...       one Zstd frame (level 19 by default, multithreaded): the .rai image
```

With bit 0, the data of every tensor is stored as byte planes (byte 0 of every
element, then byte 1…; a q8_0 block of 34 bytes counts as one element), which
compresses floats noticeably better. A `.m.rai` cannot be memory-mapped: it is
decompressed into memory on load. `rai inspect` decodes only the header.

### Manifest

```jsonc
{
  "format": "rai-model",
  "name": "rodasai-small",
  "description": "…", "version": "2026.12.03", "license": "…",
  "tokenizer": { /* see below */ },
  "components": {
    "lm": { "kind": "transformer", "dim": 768, "n_layers": 12, "n_heads": 12, "n_kv_heads": 4,
            "ffn_dim": 2048, "vocab_size": 34304, "max_seq_len": 4096,
            "norm": "rmsnorm", "norm_eps": 1e-5, "activation": "swiglu", "positional": "rope",
            "rope_theta": 10000.0, "causal": true, "tie_embeddings": true, "qkv_bias": false, "mlp_bias": false },
    "vision": { "kind": "transformer", "dim": 384, "n_layers": 6, "n_heads": 4, "ffn_dim": 1536,
                "max_seq_len": 64, "norm": "layernorm", "activation": "gelu", "positional": "learned",
                "causal": false, "qkv_bias": true, "mlp_bias": true,
                "input": { "modality": "image", "size": 256, "patch": 32, "channels": 3 }, "output_dim": 768 },
    "audio_encoder": { "...": "...", "input": { "modality": "audio", "sample_rate": 16000, "n_mels": 80,
                       "n_fft": 400, "hop": 160, "stack": 4, "max_seconds": 30.0 } },
    "mesh_encoder": { "...": "...", "input": { "modality": "mesh", "grid": 32, "patch": 4 } },
    "image_codec": { "kind": "vq_codec", "codebook_size": 8192, "code_dim": 64,
                     "geometry": { "modality": "image", "size": 256, "patch": 32, "channels": 3 } },
    "audio_codec": { "kind": "vq_codec", "codebook_size": 8192, "code_dim": 64,
                     "geometry": { "modality": "audio", "sample_rate": 16000, "frame": 320 } },
    "mesh_codec":  { "kind": "vq_codec", "codebook_size": 1024, "code_dim": 32,
                     "geometry": { "modality": "mesh", "grid": 32, "patch": 4 } },
    "midi_codec":  { "kind": "vq_codec", "codebook_size": 517, "code_dim": 0,          // no tensors
                     "geometry": { "modality": "midi", "step_ms": 10, "shift_steps": 100 } },
    "embed_head":  { "kind": "head", "in_dim": 768, "out_dim": 512, "bias": true },
    "rerank_head": { "kind": "head", "in_dim": 768, "out_dim": 1, "bias": true }
  },
  "tasks": { "chat": { "defaults": { "temperature": 0.7 } } },          // optional overrides / custom tasks
  "chat_template": { "message": "<|im_start|>{role}\n{content}<|im_end|>\n",
                     "generation_prefix": "<|im_start|>assistant\n", "stop": ["<|im_end|>"] },
  "defaults": { "top_p": 0.9 },
  "metadata": { "training_step": 120000 }
}
```

### Tensor names

`p` is the component name. Transformers:

```
p.tok_embeddings.weight [vocab, dim]                 language models
p.input_proj.weight [dim, feature_dim], .bias        encoders
p.pos_embed [max_seq_len, dim]                       positional = learned
p.layers.{i}.attn_norm.weight (.bias for layernorm)
p.layers.{i}.attn.{wq,wk,wv}.weight (.bias if qkv_bias)   [q_dim|kv_dim, dim]
p.layers.{i}.attn.wo.weight [dim, q_dim]
p.layers.{i}.ffn_norm.weight (.bias)
p.layers.{i}.ffn.w1.weight [ffn, dim]   gate / first layer   (.bias if mlp_bias)
p.layers.{i}.ffn.w3.weight [ffn, dim]   up (swiglu/geglu only)
p.layers.{i}.ffn.w2.weight [dim, ffn]   down
p.norm.weight (.bias)
p.output.weight [vocab, dim]                         unless tie_embeddings
p.output_proj.weight [output_dim, dim], .bias        encoders
```

Codecs: `p.codebook [K, D]`, `p.enc.weight [D, P]`, `p.enc.bias [D]`,
`p.dec.weight [P, D]`, `p.dec.bias [P]` (P = patch width). Heads without
`hidden` (linear): `p.weight [out, in]`, `p.bias [out]`. Heads with
`"hidden": [h1, …]` (MLP, `activation` gelu|relu|silu|tanh between layers):
`p.layers.{i}.weight [d(i+1), d(i)]`, `p.layers.{i}.bias` (hidden layers always
have a bias, the last one only when `bias`). A head may carry `labels`
(classifiers). `custom` components declare their own tensors
(`"tensors": {"transition": [4, 4]}` → `p.transition`) and a free `config`;
the engine loads and shape-checks them and hands them to plugins.

Numerics: pre-norm blocks; RoPE "rotate half" (pairs `(j, j + hd/2)`,
`inv_freq = θ^(-2j/hd)`); GELU tanh approximation; attention scale `1/√hd`.

### Media preprocessing

| Modality | Features |
|---|---|
| image | resize to `size×size` (triangle filter), values `x/127.5 − 1`, row-major patches, inside a patch `(py, px, channel)` |
| video | frames as images (GIF / animated WebP / Y4M 4:2:0 / still image), `<|frame|>` between frames |
| audio | WAV, MP3, FLAC, Ogg Vorbis, AAC / M4A, or MIDI (rendered by the built-in synthesizer at 22,050 Hz); mono, linear resample, log-mel (Hann window `n_fft`, FFT size next power of 2, HTK mel), `max(log10, max−8)`, `(x+4)/4`, `stack` frames concatenated |
| mesh | OBJ / ASCII PLY / STL (binary or ASCII) / glTF binary (GLB, first buffer, node transforms ignored) / JSON points → centered unit cube → `grid³` occupancy (surfaces sampled), `patch³` blocks, x fastest |

| midi (codec only) | Standard MIDI File → notes (all tracks, tempo changes applied; channel 10 = drums) → event tokens, see below |

Use the `preprocess` task (or `rai_preprocess`) from training code so features
are bit-identical.

### MIDI tokens

A `midi` codec has no weights: MIDI is already symbolic. Its token range holds
`256 + shift_steps + 32 + 129` ids (517 with the defaults). Offsets in the range:

| Offset | Event |
|---|---|
| `0..128` | note on (pitch) |
| `128..256` | note off (pitch) |
| `256..256+S` | wait `k + 1` steps of `step_ms` (longer waits repeat) |
| `256+S..288+S` | velocity bin (32 bins), for the next note-ons |
| `288+S..417+S` | instrument: General MIDI program 0-127, or 128 for drums |

Events are in time order; at equal times note-offs come first. Instrument and
velocity tokens are emitted only when they change. Generated tokens are written
back as a format-0 `.mid` (120 BPM, 480 ticks per beat).

## Tokenizer JSON

```json
{ "type": "bpe-bytes", "version": 1,
  "merges": [[104, 101], …],
  "special_tokens": { "<|endoftext|>": 32000, "<|im_start|>": 32002, … },
  "ranges": { "timestamp": { "start": 32024, "len": 1501, "step": 0.02 },
              "image": { "start": 33525, "len": 8192 } } }
```

Ids `0..256` are bytes, `256 + i` is merge `i`, then specials, then ranges.

## `.raic` token chunks (version 1)

```
0   4   magic "RAIC"
4   u16 version (1)
6   u8  token bytes (2 → u16 tokens when vocab ≤ 65,536, else 4 → u32)
7   u8  flags (0)
8   u64 n_tokens            (≤ 5,410,000)
16  u64 n_docs
24  u32 CRC-32/IEEE of the uncompressed payload
28  u32 reserved
32  …   one Zstd frame: doc_offsets[(n_docs + 1) × u64] then tokens
```

A dataset directory holds `chunk-000000.raic`, … and `manifest.json`
(`total_tokens`, `chunks[] {file, n_tokens, n_docs, crc32, bytes}`). Writers
append to an existing dataset, never put more than 5,410,000 tokens in a chunk,
avoid splitting a document that fits in one chunk, and split longer ones.
