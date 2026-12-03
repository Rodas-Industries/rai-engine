# rai-engine

An open-source engine for building and running AI models: a multimodal
transformer **inference engine** written in Rust (with CUDA kernels in C),
exposed through a tiny stable C ABI so it can be used from **any language**.
It powers [rodasai](https://github.com/Rodas-Industries/rodasai).

- **Real transformers**: decoder-only LMs (RoPE, GQA, SwiGLU/GeGLU, RMSNorm/LayerNorm, KV cache) and bidirectional encoders.
- **CPU, GPU or both**: vectorized multi-threaded CPU kernels, CUDA + cuBLAS (f16 tensor cores), and a *hybrid* mode that splits layers between GPU and CPU.
- **Multimodal, configurable**: one any-to-any backbone *or* one model per task, chosen by the model manifest. Image, video, audio and 3D go in through encoders and come out through VQ codecs.
- **Tasks are data**: 50+ built-in tasks are declarative specs; override any field or add new tasks from a model manifest or the engine config, without code.
- **Formats**: `.rai` model container (mmap, zero copy, f32/f16/bf16/q8_0) and `.raic` Zstd token chunks (≤ 5,410,000 tokens each).
- **Bindings**: Rust, C/C++, Python, C#/.NET, Go, Node.js, Ruby.

## Tasks

| Area | Tasks |
|---|---|
| Text | `chat` (multimodal messages), `completion`, `embeddings`, `rerank`, `decision` |
| Vision | `image_vision`, `video_vision`, `mesh_vision` (3D vision), `audio_understanding` |
| Speech & audio | `transcription` (STT with segment/word timestamps), `tts`, `music_generation`, `audio_edit` |
| Generation & editing | `image_generation`, `image_edit`, `video_generation`, `video_edit`, `mesh_generation` (3D), `mesh_edit`, `image_to_mesh` (image → 3D) |
| Language | `translation`, `summarization`, `question_answering`, `code_generation`, `extraction` (JSON), `forecasting`, tools / function calling and JSON mode on every chat |
| Classification & scoring | `classification`, `sentiment`, `ner`, `perplexity`, `similarity`, `image_classification`, `video_classification`, `audio_classification`, `mesh_classification` |
| More media | `image_captioning`, `ocr`, `object_detection`, `video_captioning`, `audio_captioning`, `speech_translation`, `speech_to_speech`, `voice_conversion`, `image_inpainting`, `style_transfer`, `image_variation` |
| **Custom** | `kind: "custom"` tasks with typed inputs (text, JSON, media, vectors, tokens) and many outputs (choices, vectors, scores, embeddings, text, media) — e.g. an agent that plays Minecraft — and **plugins**: your own code (Rust, Python, C#, Go, Node.js, Ruby, C) registered as a task |
| Utilities | `tokenize`, `detokenize`, `logits`, `preprocess` |

Aliases such as `stt`, `speech`, `3d_generation` or `image_to_3d` are accepted.
Full request/response reference: [`docs/TASKS.md`](docs/TASKS.md).

## Quick start

```sh
cargo build --release -p rai-cli -p rai-ffi                 # CPU
cargo build --release --features cuda -p rai-cli -p rai-ffi  # + NVIDIA GPU (needs nvcc)

./target/release/rai init --preset tiny-omni --out tiny.rai  # random weights, for testing
./target/release/rai run --model tiny.rai --task chat --stream \
  --request '{"messages":[{"role":"user","content":"Bonjour !"}],"max_tokens":32}'
./target/release/rai bench --model tiny.rai --device gpu
./target/release/rai convert tiny.rai tiny-q8.rai --dtype q8_0
```

Random weights produce random output: to get a useful model, train one with
[rodasai](https://github.com/Rodas-Industries/rodasai) (Python training →
`.rai` checkpoints) or convert your own weights to the documented format.

### Python

```python
from rai_engine import Engine
eng = Engine({"device": {"mode": "hybrid", "gpu_layers": 20}})
eng.load_model("main", "model.rai")
for ev in eng.stream("chat", {"messages": [{"role": "user", "content": "Salut"}]}):
    print(ev.get("text", ""), end="", flush=True)
```

### C#

```csharp
using var eng = new Rai.RaiEngine("""{"device": {"mode": "gpu"}}""");
eng.LoadModel("main", "model.rai");
await foreach (var ev in eng.StreamAsync("chat", JsonNode.Parse("""{"messages":[{"role":"user","content":"Salut"}]}""")))
    Console.Write(ev["text"]);
```

More: [`docs/BINDINGS.md`](docs/BINDINGS.md) (C, Go, Node.js, Ruby, Rust).

## Devices

```json
{ "device": { "mode": "auto | cpu | gpu | hybrid", "gpu": 0, "gpu_layers": 20,
              "gpu_memory_fraction": 0.9, "encoders_on_gpu": true, "fallback_to_cpu": true },
  "threads": 0 }
```

`hybrid` puts the first `gpu_layers` layers on the GPU and the rest on the
CPU; without `gpu_layers` it fits as many layers as the VRAM budget allows.
Measured on a 77M-parameter model (Ryzen, RTX 5060): CPU ≈ 170 tok/s, GPU ≈
1,050 tok/s, hybrid 6/12 layers ≈ 290 tok/s for generation.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): how it fits together
- [`docs/FORMATS.md`](docs/FORMATS.md): `.rai`, `.raic`, tokenizer, manifest
- [`docs/TASKS.md`](docs/TASKS.md): every task, its request/response, custom tasks
- [`docs/BINDINGS.md`](docs/BINDINGS.md): the C ABI and each language
- [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md), [`AGENTS.md`](AGENTS.md)

## License

MIT, see [LICENSE](LICENSE).
