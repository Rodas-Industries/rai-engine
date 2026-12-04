# Architecture

```
            ┌──────────── language bindings ─────────────┐
  Python · C# · Go · Node · Ruby · C/C++ · Rust (direct)
            └────────────────────┬───────────────────────┘
                     C ABI  (crates/rai-ffi, rai.h)
                                 │  JSON in / JSON out, streaming callback
                         ┌───────▼────────┐
                         │     Engine     │  model registry · routing · hot swap · thread pool
                         └───────┬────────┘
                                 │ task name → TaskSpec (data)
        ┌───────────┬────────────┼─────────────┬──────────────┐
    generate      media        embed        rerank        decision    (+ tokenize, logits, preprocess)
        │           │            │             │              │
        └───── prompt templates: text · {image} embeddings · {image_tokens} codec ids ─────┘
                                 │
           ┌─────────────────────┼──────────────────────┐
     Transformer (LM)     Transformer (encoders)     VqCodec / heads
           │                     │
     CPU kernels (ops.rs)   CUDA stack (nn/cuda.rs → rai_cuda.cu, cuBLAS)
```

## Models are compositions

A `.rai` file holds a **manifest** with named **components**:

| Kind | Purpose | Examples |
|---|---|---|
| `transformer` with `vocab_size` | causal language model | `lm` |
| `transformer` with `input` | bidirectional encoder projecting media into the LM width | `vision`, `audio_encoder`, `mesh_encoder` |
| `vq_codec` | patches ⇄ discrete tokens (an id range in the tokenizer) | `image_codec`, `audio_codec`, `mesh_codec` |
| `head` | linear or MLP head on hidden states (or a projector for vector inputs), optional `labels` | `embed_head`, `rerank_head`, `ner_head`, `action_head` |
| `custom` | free tensors + config for application code (plugins) | `world_model`, `policy_table` |

Tasks reference components by name, so the same engine runs:

- **one any-to-any model**: one `lm` plus encoders and codecs; every task shares the backbone;
- **one model per task**: several `.rai` files loaded under different names and
  routed per task (`routes` in the engine config), each with only what it needs;
- anything in between (a shared LM plus a separate embedding model, …).

A task whose components are missing is reported as unsupported for that model
(`Model::supported_tasks`), never silently degraded, except where a documented
fallback exists (rerank without a head uses query likelihood, classification
without a head is zero-shot over the given labels).

Beyond built-in tasks, two extension points cover "anything else" (game agents,
robots, recommenders…): declarative **`custom`** tasks (typed inputs, multiple
heads/generated outputs from one forward pass) and **plugins** (application
code registered on the engine, in any binding language, calling back into the
model). See [`TASKS.md`](TASKS.md#custom-tasks).

## Understanding vs generating media

- **Understanding** (vision, audio, 3D): media → features (patches, log-mel,
  voxel blocks) → encoder transformer → `output_proj` → embeddings inserted in
  the LM input between `<|image_start|>`/`<|image_end|>` (etc.).
- **Generating/editing**: the LM samples ids restricted (logit mask) to a codec's
  id range; the codec decodes ids → patches → PNG / WAV / GIF / OBJ. Editing puts
  the source media in the prompt as codec tokens (`{image_tokens}`).
- **Speech to text**: audio encoder prefix, then text with `<|t:x|>` timestamp
  tokens (Whisper-style, 20 ms steps), parsed into segments; long audio is cut
  into windows of `max_seconds` with shifted timestamps.

## Execution

- Activations are f32. Weights may be f32, f16, bf16 or q8_0 and are
  memory-mapped (`.m.rai` files are decompressed into memory instead).
- **CPU**: rayon thread pool owned by the engine; matmul parallelizes over
  output rows (16-row tasks), attention over heads. Kernels (`simd.rs`) are picked
  at run time: AVX2 + FMA + F16C when the CPU has them (any build, no
  `target-cpu=native` needed), portable scalar code otherwise (`RAI_NO_SIMD=1`
  forces it). Generation (1–2 tokens) reads each weight row straight from its
  storage (f16/bf16/q8_0 dot products, no decoded copy); prompts decode a row
  once and use it for four tokens at a time.
- **Sampling** only sorts the `top_k` best logits (a partial selection first), so
  large vocabularies cost no full sort per token.
- **CUDA**: the first `k` layers of a transformer are uploaded as f16; GEMMs
  run through `cublasGemmEx` (f16 inputs, f32 accumulation); norms, RoPE,
  attention and activations are custom kernels. KV caches live on the device.
  Data crosses PCIe only at the GPU/CPU boundary. With `k == n_layers`, the
  final norm and LM head run on the GPU too.
- **Hybrid**: `gpu_layers` (or the VRAM budget) decides `k`.
- Requests on the same GPU stack are serialized (one scratch arena per stack);
  CPU requests run concurrently.

## Hot swap

`load_model(name, …)` builds the new model fully, then swaps an `Arc` in the
registry. Running requests keep the old version alive until they finish.
`rename_model(tmp, name)` supports validate-then-swap (used by rodasai's
auto-generation).

## Not yet implemented (contributions welcome)

- Flash-attention-style CUDA kernel (current kernel holds the score row in shared memory, so context is limited to 24,576 tokens on CUDA).
- Quantized GEMMs on GPU (weights are stored as f16 on the device).
- Vulkan / Metal backends: the CUDA plan in `nn/cuda.rs` is the template.
- Batched decoding of several requests in one forward pass.
