# Bindings

Every binding is a thin layer over the C ABI in
[`crates/rai-ffi/include/rai.h`](../crates/rai-ffi/include/rai.h): build the
native library once, then use it from any language.

```sh
cargo build --release -p rai-ffi                  # target/release/librai_engine.{so,dylib} / rai_engine.dll
cargo build --release -p rai-ffi --features cuda  # with the CUDA backend
```

All bindings find the library through `RAI_ENGINE_LIB` (full path), then a
copy shipped inside the package, then `target/release` of a source checkout,
then the system loader path.

| Language | Path | Package | Tested in CI |
|---|---|---|---|
| Rust | `crates/rai` | crate `rai` (use it directly, no FFI) | yes |
| C / C++ | `crates/rai-ffi/include/rai.h`, `examples/c/hello.c` | header + library | yes (example compiles and runs) |
| Python ≥ 3.10 | `bindings/python` | `rai-engine` (ctypes) | yes |
| C# / .NET 8+ | `bindings/csharp` | NuGet `RaiEngine` | yes |
| Go ≥ 1.22 | `bindings/go` | module `github.com/Rodas-Industries/rai-engine/bindings/go` (cgo) | yes |
| Node.js ≥ 18 | `bindings/node` | npm `@rodas-industries/rai-engine` (koffi) | yes |
| Ruby ≥ 3.0 | `bindings/ruby` | gem `rai_engine` (ffi) | yes |

## The ABI in five calls

```c
rai_engine *e = rai_engine_new("{\"device\":{\"mode\":\"auto\"}}", &err);
char *info = rai_engine_load_model(e, "main", "model.rai", NULL, &err);
char *out  = rai_engine_run(e, "chat", "{\"messages\":[…]}", on_event, user, &err);
rai_string_free(out); rai_string_free(info);
rai_engine_free(e);
```

- Results and errors are JSON strings; free them with `rai_string_free`.
- Errors: `{"code": "invalid_request|not_found|unsupported|model|device|format|io|json|cancelled|panic", "message": …}`.
- `rai_engine_run` blocks; call it from a worker thread or use the async
  helpers each binding provides (`stream()` in Python, `StreamAsync` in C#,
  promises in Node.js).
- The streaming callback can be called from an engine thread; the bindings
  take care of marshalling.

Other entry points: task specs (`rai_task_specs`), model files (`rai_model_convert`, `rai_model_inspect`,
`rai_model_init`, `rai_model_preset`), preprocessing (`rai_preprocess`),
tokenizer (`rai_tokenizer_*`), token chunks (`rai_chunk_*`) and pipelines
(`rai_engine_register_pipeline`, `rai_engine_unregister_pipeline`,
`rai_pipeline_call`, `rai_pipeline_set_result`, `rai_pipeline_set_error`,
`rai_pipeline_emit`): application code that runs as a task, see
[`TASKS.md`](TASKS.md#plugins-code-as-a-task). A pipeline callback receives the
request JSON and an opaque context valid only during the call; it must call
`rai_pipeline_set_result` and return 0, or return non-zero.

## Writing a new binding

1. Load the shared library and declare the functions of `rai.h`.
2. Wrap `char*` results: copy to a native string, then `rai_string_free`.
3. Turn `err` JSON into the language's exception/error type, keeping `code`.
4. Expose `Engine(config)`, `load_model`, `run(task, request, on_event)` and
   a streaming helper. Keep the request/response as plain JSON/dicts.
5. Add a test that initializes a `tiny-omni` model with `rai_model_init`, runs
   a task, streams, and checks an error code. Wire it into `scripts/test.sh`
   and `.github/workflows/bindings.yml`.
