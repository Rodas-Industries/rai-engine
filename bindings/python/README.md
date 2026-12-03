# rai-engine for Python

```python
from rai_engine import Engine

eng = Engine({"device": {"mode": "auto"}})
eng.load_model("main", "model.rai")
print(eng.run("chat", {"messages": [{"role": "user", "content": "Bonjour"}]})["text"])
for ev in eng.stream("completion", {"prompt": "Il était une fois"}):
    print(ev.get("text", ""), end="", flush=True)
```

The native library is looked up in this order: `RAI_ENGINE_LIB` (full path),
next to this package, then `target/release` of a source checkout, then the
system loader path. Build it with `cargo build --release -p rai-ffi`
(`--features cuda` for NVIDIA GPUs).
