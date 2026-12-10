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
| `transcription` | `audio` (WAV, MP3, FLAC, Ogg, AAC / M4A, MIDI), `language?`, `timestamp_granularity: "segment"\|"word"` | `text`, `segments[{id,start,end,text}]`, `words?` (approximate), `duration` |
| `tts` | `text`, `voice?`, `max_seconds` | `audio {b64 (WAV), sample_rate, duration}` |
| `music_generation` | `prompt`, `duration` (s) | `audio` |
| `midi_generation` | `prompt`, `max_tokens`, `render_audio?` | `midi {b64 (.mid), notes, duration, audio? (WAV)}`, `midis[]` |
| `midi_edit` | `midi` (.mid), `instruction`, `max_tokens`, `render_audio?` | same |
| `audio_edit` | `audio`, `instruction`, `max_seconds` | `audio` |
| `image_generation` | `prompt`, `n` | `image {b64 (PNG), width, height}`, `images[]` |
| `image_edit` | `image`, `instruction`, `n` | same |
| `video_generation` | `prompt`, `frames`, `fps`, `return_frames` | `video {b64 (GIF), frames, fps, frames_png?}` |
| `video_edit` | `video` (GIF / animated WebP / Y4M), `instruction`, `frames` | same |
| `mesh_generation` | `prompt`, `threshold` | `mesh {obj, faces, grid, filled_voxels}` |
| `mesh_edit` | `mesh` (OBJ / PLY / STL / GLB / JSON), `instruction` | same |
| `image_to_mesh` | `image`, `prompt?` | same |
| `embeddings` | `input`: string or list, `dimensions?`, `normalize`, `pooling: mean\|last` | `data[{index, embedding}]` |
| `rerank` | `query`, `documents[]`, `top_n?`, `return_documents?` | `results[{index, score, relevance_score}]`, `method` |
| `decision` | `prompt`, `options[]`, `normalize: mean\|sum`, `temperature` | `choice`, `index`, `confidence`, `ranking[]` |
| `translation` | `text`, `target_language` | `text` |
| `summarization` | `text`, `instructions?` | `text` |
| `extraction` | `text`, `schema` (described in text) | `text`, `json`, `json_valid` (retries `json_retries` times) |
| `classification` | `text`, `labels[]` (zero-shot) or a head with labels, `multi_label?`, `threshold`, `top_k` | `label`, `confidence`, `labels[{label, score, logit}]`, `selected?`, `method: head\|zero_shot` |
| `image_classification` · `video_classification` · `audio_classification` · `mesh_classification` | media + `labels[]` | same |
| `ner` | `text` (needs `ner_head` with BIO labels) | `entities[{label, text, start, end, score}]`, `tokens[]` (byte offsets) |
| `perplexity` | `text`, `context?` | `logprob`, `mean_logprob`, `perplexity`, `tokens` |
| `similarity` | `a`, `b` or `source`, `targets[]` | `similarity` or `similarities[]`, `ranking[]` |
| `image_captioning` · `video_captioning` · `audio_captioning` | media | `text` |
| `object_detection` | `image` | `text`, `objects[{label, box: [x0,y0,x1,y1]}]` (0..1) |
| `speech_translation` | `audio`, `target_language` | `text` |
| `voice_conversion` | `audio`, `voice` | `audio` |
| `image_inpainting` | `image`, `mask?` (image), `instruction` | `image` |
| `image_variation` | `image`, `instruction?` | `image` |
| `tokenize` / `detokenize` | `text`, `allow_special` / `ids` | `ids` / `text` |
| `logits` | `ids` or `text`, `all`, `top` | `logits` or `top` |
| `preprocess` | `modality`, `data`, `target: encoder\|codec` | features (base64 f32) or codec `codes` |

Aliases: `chat_completions`, `stt`, `asr`, `speech`, `music`, `vision`,
`image_to_3d`, `3d_generation`, `3d_edit`, `3d_vision`, `classify`, `vqa`,
`json`, `structured_output`, `function_calling`, `token_classification`,
`anomaly_detection`, `sts`, `inpainting`, `forecast`, `detection`, `qa`, `code`, …

### Tools and JSON mode (chat and every `generate` task)

- `tools: [{type: "function", function: {name, description, parameters}}]`
  (OpenAI shape) are rendered into the system message with the model's
  `chat_template.tools_prompt`. The model calls a tool by emitting
  `<|tool_call|>{"name": …, "arguments": {…}}`; the response then has
  `tool_calls[{id, type, name, arguments}]` and `finish_reason: "tool_calls"`.
  Earlier calls (`assistant.tool_calls`) and `tool` messages are rendered back.
- `response_format: {type: "json_object" | "json_schema", json_schema?}` or
  `json: true` adds `chat_template.json_prompt`, parses the answer
  (`json`, `json_valid`) and retries up to `json_retries` (default 2) times.
- Specs can set `parse: "json" | "numbers" | "boxes"` for the same post-processing.

## Task specs (customizing and adding tasks)

Each task is a spec (see `crates/rai/src/tasks/spec.rs`):

```jsonc
{
  "kind": "generate | media | embed | rerank | decision | tokenize | detokenize | logits | preprocess",
  "lm": "lm",                                     // LM component
  "encoders": { "image": "vision", "audio": "audio_encoder", "mesh": "mesh_encoder", "video": "vision" },
  "codecs":   { "image": "image_codec", "audio": "audio_codec", "mesh": "mesh_codec", "video": "image_codec", "midi": "midi_codec" },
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

New kinds: `classify`, `token_classify`, `score`, `similarity`, `custom`,
`plugin`. Extra spec fields: `labels`, `multi_label`, `parse`, `inputs`,
`outputs`, `plugin`, `config`.

## Custom tasks

`kind: "custom"` is for anything the built-in tasks do not cover: a model that
**plays Minecraft**, drives a robot, scores a chess move, recommends items…
One prompt is rendered from typed **inputs**, the backbone runs **once**, and
every **output** is computed from it.

Inputs (`inputs.<name>`, used as `{name}` in the template):

| `type` | Value in the request | Rendering |
|---|---|---|
| `text` · `number` · `json` | string / number / any JSON | plain text (never special tokens) |
| `image` · `video` · `audio` · `mesh` | base64 / data URL | encoder embeddings (`encoder`), or codec tokens with `as_tokens` (`codec`) |
| `vector` | array of numbers | a `projector` head maps it to `k × lm.dim` values = `k` embedding rows |
| `tokens` | array of token ids | as is (checked against the vocabulary) |

Plus `optional`, `default`, `description`.

Outputs (`outputs.<name>`):

| `type` | Computed by | Result |
|---|---|---|
| `choice` | a head with `labels` (softmax), or zero-shot likelihood of `labels` after `prefix` | `{label, index, probability, probabilities}`; `sample: true` samples instead of argmax |
| `choices` | head + sigmoid, `threshold` | `{selected[], probabilities}` |
| `vector` | head, then `activation` (tanh/sigmoid/softmax), `scale`, `offset`, `min`, `max`; `labels` name the dimensions | `{values[], named?}` |
| `score` | head (1 value), same post-processing | `{value}` |
| `embedding` | pooled hidden state (optionally a head), L2-normalized | `{embedding}` |
| `text` · `json` · `numbers` | generation after `prefix`, sampling from `defaults` / request `output_params.<name>` | `{text, json?/values?}` |
| `media` | codec generation (`modality`) | `{b64, …}` like media tasks |

Request extras: `outputs: ["action", …]` computes only those, and
`masks: {"action": ["forward", "jump"]}` restricts a choice to the currently
legal actions. With streaming, each finished output is sent as
`{"type": "output", "name", "value"}` (text outputs also stream tokens with `"output"`).

### Example: a Minecraft agent

Manifest components (trained with rodasai, or random to try the plumbing):

```json
"state_proj":  { "kind": "head", "in_dim": 8, "out_dim": 1536, "bias": true },
"action_head": { "kind": "head", "in_dim": 768, "out_dim": 6, "hidden": [256], "bias": true,
                 "labels": ["forward", "back", "left", "right", "jump", "attack"] },
"camera_head": { "kind": "head", "in_dim": 768, "out_dim": 2, "bias": true },
"value_head":  { "kind": "head", "in_dim": 768, "out_dim": 1, "bias": true, "hidden": [128] }
```

(`state_proj` gives 1536 = 2 × 768 values → 2 embedding rows.) Task:

```json
"minecraft_agent": {
  "kind": "custom",
  "template": "<|im_start|>user\nGoal: {goal}\nInventory: {inventory}\nState: {state}\nScreen: {frame}<|im_end|>\n<|im_start|>assistant\n",
  "inputs": {
    "frame":     { "type": "image" },
    "state":     { "type": "vector", "projector": "state_proj" },
    "inventory": { "type": "json", "default": {} },
    "goal":      { "type": "text", "default": "survive" }
  },
  "outputs": {
    "action":  { "type": "choice", "head": "action_head" },
    "camera":  { "type": "vector", "head": "camera_head", "activation": "tanh", "scale": [180, 90], "labels": ["yaw", "pitch"] },
    "value":   { "type": "score",  "head": "value_head" },
    "thought": { "type": "text", "prefix": "thought: ", "defaults": { "max_tokens": 32 } }
  }
}
```

Request: `{"frame": "<png base64>", "state": [20, 1, 0.5, 0, 64, 0, 1, 0],
"inventory": {"wood": 3}, "masks": {"action": ["forward", "jump"]}}` →
`{"outputs": {"action": {"label": "jump", …}, "camera": {"values": [12.5, -3.1], "named": {"yaw": 12.5, "pitch": -3.1}}, "value": {"value": 0.42}, "thought": {"text": "…"}}}`.

## Plugins (code as a task)

When declarative outputs are not enough (search over actions, multi-step
loops, game-specific parsing), register a **pipeline** and point a task at it
with `{"kind": "plugin", "plugin": "<name>", "config": {…}}`; a registered name
with no spec is also callable directly as a task. The pipeline receives the
request and a context with: `run_task(task, request)`, `hidden(template, request, pooling)`,
`head(name, vector)`, `generate(template, request)`, `logprob(target, template, request)`,
`tensor(component, name)` (of `custom` components), `config()`, `params()`, `emit(event)`.

```python
def planner(ctx, req):
    h = ctx.hidden("Goal: {goal}\nState: {state}", req)
    best = max(req["legal"], key=lambda a: ctx.logprob(" " + a, "Goal: {goal}\nAction:", req)[0])
    return {"action": best, "value": ctx.head("value_head", h)[0]}

engine.register_pipeline("minecraft_planner", planner)
engine.run("minecraft_planner", {"goal": "build a house", "state": "...", "legal": ["jump", "dig"]})
```

Every binding has it (`register_pipeline` in Python/Ruby, `RegisterPipeline` in
C#/Go, `registerPipeline` in Node.js; `Engine::register_pipeline` in Rust;
`rai_engine_register_pipeline` + `rai_pipeline_*` in C). Pipelines may run on
an engine thread; nested `run_task` calls are limited to depth 8.
