# Tasks

`Engine::run(task, request)` / `rai_engine_run(engine, task, request_json, cb, user, err)`.
Every request may contain `"model": "<name>"` to bypass routing, and any
sampling parameter. Media fields take **base64** or a **data URL**
(`data:image/png;base64,…`); the engine never fetches URLs or reads files.

## Common parameters

| Field | Default | Meaning |
|---|---|---|
| `max_tokens` / `max_completion_tokens` | 256 | new tokens (capped by `limits.max_new_tokens`) |
| `temperature` | 0.8 | 0 = greedy |
| `top_k`, `top_p`, `min_p` | 40, 0.95, 0 | truncation |
| `repetition_penalty`, `presence_penalty`, `frequency_penalty` | 1, 0, 0 | over the last `penalty_window` (256) tokens |
| `seed` | random | reproducible sampling |
| `stop` | `[]` | string or list of strings |
| `stream` | true when a callback is given | send events |

Streaming events: `{"type":"token","text","id"}` (text tasks),
`{"type":"segment","segment"}` (transcription), `{"type":"progress","generated","total"}`
and `{"type":"item","index"}` (media). Return non-zero from the callback to
cancel (`finish_reason: "cancelled"`).

## Reference

| Task | Request | Response |
|---|---|---|
| `chat` | `messages: [{role, content}]`; content is a string or parts `text`, `image`/`image_url`, `video`, `audio`/`input_audio`, `mesh` | `text`, `finish_reason`, `usage`, `timing` |
| `completion` | `prompt` | same |
| `image_vision` · `video_vision` · `audio_understanding` · `mesh_vision` | `image` / `video` / `audio` / `mesh`, optional `prompt` | same |
| `transcription` | `audio` (WAV), `language?`, `timestamp_granularity: "segment"\|"word"` | `text`, `segments[{id,start,end,text}]`, `words?` (approximate), `duration` |
| `tts` | `text`, `voice?`, `max_seconds` | `audio {b64 (WAV), sample_rate, duration}` |
| `music_generation` | `prompt`, `duration` (s) | `audio` |
| `audio_edit` | `audio`, `instruction`, `max_seconds` | `audio` |
| `image_generation` | `prompt`, `n` | `image {b64 (PNG), width, height}`, `images[]` |
| `image_edit` | `image`, `instruction`, `n` | same |
| `video_generation` | `prompt`, `frames`, `fps`, `return_frames` | `video {b64 (GIF), frames, fps, frames_png?}` |
| `video_edit` | `video` (GIF/Y4M), `instruction`, `frames` | same |
| `mesh_generation` | `prompt`, `threshold` | `mesh {obj, faces, grid, filled_voxels}` |
| `mesh_edit` | `mesh` (OBJ/PLY/JSON), `instruction` | same |
| `image_to_mesh` | `image`, `prompt?` | same |
| `embeddings` | `input`: string or list, `dimensions?`, `normalize`, `pooling: mean\|last` | `data[{index, embedding}]` |
| `rerank` | `query`, `documents[]`, `top_n?`, `return_documents?` | `results[{index, score, relevance_score}]`, `method` |
| `decision` | `prompt`, `options[]`, `normalize: mean\|sum`, `temperature` | `choice`, `index`, `confidence`, `ranking[]` |
| `tokenize` / `detokenize` | `text`, `allow_special` / `ids` | `ids` / `text` |
| `logits` | `ids` or `text`, `all`, `top` | `logits` or `top` |
| `preprocess` | `modality`, `data`, `target: encoder\|codec` | features (base64 f32) or codec `codes` |

Aliases: `chat_completions`, `stt`, `asr`, `speech`, `music`, `vision`,
`image_to_3d`, `3d_generation`, `3d_edit`, `3d_vision`, `classify`, …

## Task specs (customizing and adding tasks)

Each task is a spec (see `crates/rai/src/tasks/spec.rs`):

```jsonc
{
  "kind": "generate | media | embed | rerank | decision | tokenize | detokenize | logits | preprocess",
  "lm": "lm",                                     // LM component
  "encoders": { "image": "vision", "audio": "audio_encoder", "mesh": "mesh_encoder", "video": "vision" },
  "codecs":   { "image": "image_codec", "audio": "audio_codec", "mesh": "mesh_codec", "video": "image_codec" },
  "template": "<|im_start|>user\n{image}\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
  "output": "image | video | audio | mesh",       // media tasks
  "length": "fixed | duration | variable",        // media tasks
  "end_token": "<|audio_end|>",                   // variable length
  "timestamps": false,                            // parse <|t:x|> tokens
  "head": "embed_head", "pooling": "mean",
  "score_template": "…", "target_template": " {option}",
  "stop": [], "defaults": { "temperature": 0.2 }, "disabled": false
}
```

Template placeholders: `{field}` inserts a request field as plain text (never
special tokens), `{field?}` is optional, `{messages}` renders a chat,
`{image}`/`{video}`/`{audio}`/`{mesh}` insert encoder embeddings, and
`{image_tokens}`/`{video_tokens}`/`{audio_tokens}`/`{mesh_tokens}` insert codec
tokens. Literal text in a template may contain special tokens.

Overrides are deep-merged in this order: built-in spec ← model manifest
`tasks` ← engine config `tasks` ← load options `tasks`. A name that is not
built in creates a new task (it must have a `kind`):

```json
{ "tasks": { "summarize": { "kind": "generate",
    "template": "<|im_start|>user\nSummarize:\n{text}<|im_end|>\n<|im_start|>assistant\n",
    "defaults": { "temperature": 0.3, "max_tokens": 200 } } } }
```
