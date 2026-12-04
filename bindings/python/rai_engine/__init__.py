"""Python bindings for rai-engine (ctypes, no compilation step)."""

from __future__ import annotations

import ctypes
import json
import os
import queue
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

__all__ = ["Engine", "PipelineContext", "Tokenizer", "ChunkWriter", "RaiError", "read_chunk", "convert", "init_model",
           "inspect", "preset", "preprocess", "task_specs", "devices", "version", "MAX_TOKENS_PER_CHUNK"]

MAX_TOKENS_PER_CHUNK = 5_410_000


class RaiError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def _lib_name() -> str:
    if sys.platform == "win32":
        return "rai_engine.dll"
    if sys.platform == "darwin":
        return "librai_engine.dylib"
    return "librai_engine.so"


def _find_library() -> str:
    env = os.environ.get("RAI_ENGINE_LIB")
    if env:
        return env
    here = Path(__file__).resolve().parent
    candidates = [here / _lib_name()]
    for parent in here.parents:
        candidates += [parent / "target" / "release" / _lib_name(), parent / "target" / "debug" / _lib_name()]
    for c in candidates:
        if c.exists():
            return str(c)
    return _lib_name()


_lib = ctypes.CDLL(_find_library())
_c = ctypes.c_char_p
_vp = ctypes.c_void_p
_err = ctypes.POINTER(ctypes.c_void_p)
_EventCb = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p)
_PipelineCb = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)


def _sig(name: str, res, *args):
    f = getattr(_lib, name)
    f.restype = res
    f.argtypes = list(args)
    return f


_sig("rai_version", _c)
_sig("rai_string_free", None, _vp)
_sig("rai_devices", _vp)
_sig("rai_engine_new", _vp, _c, _err)
_sig("rai_engine_free", None, _vp)
_sig("rai_engine_load_model", _vp, _vp, _c, _c, _c, _err)
_sig("rai_engine_unload_model", ctypes.c_int, _vp, _c, _err)
_sig("rai_engine_rename_model", ctypes.c_int, _vp, _c, _c, _err)
_sig("rai_engine_info", _vp, _vp, _err)
_sig("rai_engine_run", _vp, _vp, _c, _c, _EventCb, _vp, _err)
_sig("rai_engine_register_pipeline", ctypes.c_int, _vp, _c, _PipelineCb, _vp, _err)
_sig("rai_engine_unregister_pipeline", ctypes.c_int, _vp, _c, _err)
_sig("rai_pipeline_call", _vp, _vp, _c, _c, _err)
_sig("rai_pipeline_set_result", ctypes.c_int, _vp, _c, _err)
_sig("rai_pipeline_set_error", ctypes.c_int, _vp, _c)
_sig("rai_pipeline_emit", ctypes.c_int, _vp, _c)
_sig("rai_model_convert", _vp, _c, _c, _c, _err)
_sig("rai_model_inspect", _vp, _c, _err)
_sig("rai_model_init", _vp, _c, _c, _err)
_sig("rai_model_preset", _vp, _c, _err)
_sig("rai_preprocess", _vp, _c, _err)
_sig("rai_task_specs", _vp, _c, _err)
_sig("rai_tokenizer_load", _vp, _c, _err)
_sig("rai_tokenizer_train", _vp, _c, _err)
_sig("rai_tokenizer_free", None, _vp)
_sig("rai_tokenizer_to_json", _vp, _vp, _err)
_sig("rai_tokenizer_vocab_size", ctypes.c_size_t, _vp)
_sig("rai_tokenizer_encode", ctypes.c_int, _vp, _c, ctypes.c_int, ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
     ctypes.POINTER(ctypes.c_size_t), _err)
_sig("rai_tokenizer_decode", _vp, _vp, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, ctypes.c_int, _err)
_sig("rai_ids_free", None, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t)
_sig("rai_u64_free", None, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
_sig("rai_chunk_writer_open", _vp, _c, _vp, _c, _err)
_sig("rai_chunk_writer_push_ids", ctypes.c_int, _vp, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, _err)
_sig("rai_chunk_writer_push_text", ctypes.c_int, _vp, _c, _err)
_sig("rai_chunk_writer_finish", _vp, _vp, _err)
_sig("rai_chunk_read", ctypes.c_int, _c, ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)), ctypes.POINTER(ctypes.c_size_t),
     ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)), ctypes.POINTER(ctypes.c_size_t), _err)


def _b(s: Optional[str]) -> Optional[bytes]:
    return None if s is None else s.encode("utf-8")


def _take(ptr: Optional[int]) -> Optional[str]:
    if not ptr:
        return None
    try:
        return ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8")
    finally:
        _lib.rai_string_free(ptr)


def _call(fn, *args):
    err = ctypes.c_void_p()
    res = fn(*args, ctypes.byref(err))
    failed = (res is None or res == 0) if fn.restype is _vp else res != 0
    if failed:
        msg = _take(err.value)
        if msg is None:
            raise RaiError("unknown", f"{fn.__name__} failed")
        e = json.loads(msg)
        raise RaiError(e.get("code", "unknown"), e.get("message", msg))
    return res


def _json_call(fn, *args) -> Any:
    return json.loads(_take(_call(fn, *args)))


def _dumps(v: Any) -> Optional[str]:
    if v is None:
        return None
    return v if isinstance(v, str) else json.dumps(v)


def version() -> str:
    return _lib.rai_version().decode()


def devices() -> dict:
    return json.loads(_take(_lib.rai_devices()))


class Engine:
    """A rai-engine instance. Thread-safe; share one per process."""

    def __init__(self, config: Optional[dict] = None):
        self._h = _call(_lib.rai_engine_new, _b(_dumps(config or {})))

    def close(self) -> None:
        if getattr(self, "_h", None):
            _lib.rai_engine_free(self._h)
            self._h = None

    __del__ = close

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def load_model(self, name: str, path: str | os.PathLike, options: Optional[dict] = None) -> dict:
        return _json_call(_lib.rai_engine_load_model, self._h, _b(name), _b(str(path)), _b(_dumps(options)))

    def unload_model(self, name: str) -> None:
        _call(_lib.rai_engine_unload_model, self._h, _b(name))

    def rename_model(self, src: str, dst: str) -> None:
        _call(_lib.rai_engine_rename_model, self._h, _b(src), _b(dst))

    def info(self) -> dict:
        return _json_call(_lib.rai_engine_info, self._h)

    def run(self, task: str, request: Optional[dict] = None,
            on_event: Optional[Callable[[dict], Optional[bool]]] = None) -> dict:
        """Run a task. `on_event` gets streaming events; return False to cancel."""
        cb = _EventCb()
        if on_event is not None:
            def _cb(_user, ev):
                try:
                    return 0 if on_event(json.loads(ev.decode("utf-8"))) is not False else 1
                except Exception:  # never let exceptions cross the C boundary
                    return 1
            cb = _EventCb(_cb)
        return _json_call(_lib.rai_engine_run, self._h, _b(task), _b(_dumps(request or {})), cb, None)

    def register_pipeline(self, name: str, fn: Callable[[PipelineContext, dict], dict]) -> None:
        """Run `fn(ctx, request) -> dict` for `kind = "plugin"` tasks (or a task named `name`).
        It may be called from an engine worker thread."""

        def _cb(_user, ctx, req):
            pc = PipelineContext(ctx)
            try:
                result = fn(pc, json.loads(req.decode("utf-8")))
                _call(_lib.rai_pipeline_set_result, ctx, _b(json.dumps(result)))
                return 0
            except Exception as e:  # noqa: BLE001 - reported to the engine caller
                _lib.rai_pipeline_set_error(ctx, _b(f"{type(e).__name__}: {e}"))
                return 1

        cb = _PipelineCb(_cb)
        _call(_lib.rai_engine_register_pipeline, self._h, _b(name), cb, None)
        if not hasattr(self, "_pipelines"):
            self._pipelines = {}
        self._pipelines[name] = cb  # keep the C callback alive

    def unregister_pipeline(self, name: str) -> None:
        _call(_lib.rai_engine_unregister_pipeline, self._h, _b(name))
        getattr(self, "_pipelines", {}).pop(name, None)

    def stream(self, task: str, request: Optional[dict] = None) -> Iterator[dict]:
        """Yield events, then `{"type": "result", "result": ...}`."""
        q: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        stop = threading.Event()

        def worker():
            try:
                res = self.run(task, request, lambda ev: (q.put(("event", ev)), not stop.is_set())[1])
                q.put(("result", res))
            except Exception as e:  # noqa: BLE001
                q.put(("error", e))

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        try:
            while True:
                kind, val = q.get()
                if kind == "event":
                    yield val
                elif kind == "result":
                    yield {"type": "result", "result": val}
                    return
                else:
                    raise val
        finally:
            stop.set()
            t.join()


class PipelineContext:
    """Engine access for a pipeline function (valid only while it runs)."""

    def __init__(self, handle: int):
        self._h = handle

    def call(self, op: str, **args: Any) -> Any:
        return _json_call(_lib.rai_pipeline_call, self._h, _b(op), _b(json.dumps(args)))

    def task(self, task: str, request: Optional[dict] = None) -> dict:
        """Run another task on the same model."""
        return self.call("task", task=task, request=request or {})

    def hidden(self, template: Optional[str] = None, request: Optional[dict] = None, pooling: str = "last") -> list[float]:
        return self.call("hidden", template=template, request=request or {}, pooling=pooling)["vector"]

    def head(self, head: str, input: Sequence[float]) -> list[float]:  # noqa: A002
        return self.call("head", head=head, input=list(input))["output"]

    def generate(self, template: Optional[str] = None, request: Optional[dict] = None) -> dict:
        return self.call("generate", template=template, request=request or {})

    def logprob(self, target: str, template: Optional[str] = None, request: Optional[dict] = None) -> tuple[float, int]:
        r = self.call("logprob", template=template, request=request or {}, target=target)
        return r["logprob"], r["tokens"]

    def tensor(self, component: str, name: str) -> tuple[list[int], list[float]]:
        import base64
        import struct

        r = self.call("tensor", component=component, name=name)
        raw = base64.b64decode(r["f32_b64"])
        return r["shape"], list(struct.unpack(f"<{len(raw) // 4}f", raw))

    def config(self) -> Any:
        return self.call("config")

    def params(self) -> dict:
        return self.call("params")

    def emit(self, event: dict) -> bool:
        """Stream an event; False when the caller cancelled."""
        return _lib.rai_pipeline_emit(self._h, _b(json.dumps(event))) == 0


class Tokenizer:
    def __init__(self, handle: int):
        self._h = handle

    @classmethod
    def load(cls, source: str | os.PathLike | dict) -> "Tokenizer":
        """From tokenizer JSON (dict/str), a `.json` file or a `.rai` model."""
        s = json.dumps(source) if isinstance(source, dict) else str(source)
        return cls(_call(_lib.rai_tokenizer_load, _b(s)))

    @classmethod
    def train(cls, files: Sequence[str | os.PathLike], vocab_size: int = 32000, **options) -> "Tokenizer":
        opts = {"files": [str(f) for f in files], "vocab_size": vocab_size, **options}
        return cls(_call(_lib.rai_tokenizer_train, _b(json.dumps(opts))))

    def __del__(self):
        if getattr(self, "_h", None):
            _lib.rai_tokenizer_free(self._h)
            self._h = None

    @property
    def vocab_size(self) -> int:
        return _lib.rai_tokenizer_vocab_size(self._h)

    def to_json(self) -> dict:
        return _json_call(_lib.rai_tokenizer_to_json, self._h)

    def save(self, path: str | os.PathLike) -> None:
        Path(path).write_text(json.dumps(self.to_json()), encoding="utf-8")

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        ids = ctypes.POINTER(ctypes.c_uint32)()
        n = ctypes.c_size_t()
        _call(_lib.rai_tokenizer_encode, self._h, _b(text), int(allow_special), ctypes.byref(ids), ctypes.byref(n))
        try:
            return ids[: n.value]
        finally:
            _lib.rai_ids_free(ids, n)

    def decode(self, ids: Sequence[int], render_special: bool = False) -> str:
        arr = (ctypes.c_uint32 * len(ids))(*ids)
        return _take(_call(_lib.rai_tokenizer_decode, self._h, arr, len(ids), int(render_special)))


class ChunkWriter:
    """Writes Zstd token chunks (<= 5,410,000 tokens each) plus manifest.json."""

    def __init__(self, directory: str | os.PathLike, tokenizer: Optional[Tokenizer] = None, **options):
        tok = tokenizer._h if tokenizer else None
        self._h = _call(_lib.rai_chunk_writer_open, _b(str(directory)), tok, _b(json.dumps(options)))

    def push_ids(self, ids: Sequence[int]) -> None:
        arr = (ctypes.c_uint32 * len(ids))(*ids)
        _call(_lib.rai_chunk_writer_push_ids, self._h, arr, len(ids))

    def push_text(self, text: str) -> None:
        _call(_lib.rai_chunk_writer_push_text, self._h, _b(text))

    def finish(self) -> dict:
        h, self._h = self._h, None
        return _json_call(_lib.rai_chunk_writer_finish, h)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._h:
            self.finish()


def read_chunk(path: str | os.PathLike) -> tuple[list[int], list[int]]:
    """Returns (tokens, doc_offsets). For large-scale training prefer
    `rodasai_training.data.chunks` (numpy, no copies)."""
    ids = ctypes.POINTER(ctypes.c_uint32)()
    n = ctypes.c_size_t()
    offs = ctypes.POINTER(ctypes.c_uint64)()
    no = ctypes.c_size_t()
    _call(_lib.rai_chunk_read, _b(str(path)), ctypes.byref(ids), ctypes.byref(n), ctypes.byref(offs), ctypes.byref(no))
    try:
        return ids[: n.value], offs[: no.value]
    finally:
        _lib.rai_ids_free(ids, n)
        _lib.rai_u64_free(offs, no)


def convert(
    src: str | os.PathLike,
    dst: str | os.PathLike,
    dtype: str = "q8_0",
    manifest_patch: Optional[dict] = None,
    optimize: bool = False,
    compress: bool = False,
    level: int = 19,
) -> dict:
    """Re-encode a model (`dtype`: q4_k, q8_0, f16, bf16, f32). `optimize`: large matrices in q8_0, small ones in f16 (faster, nearly the
    same outputs; `dtype` is then ignored). `compress` (or a `.m.rai` destination): write a
    Zstd-compressed `.m.rai` ("Minimalized Compiled RAI Model") that `Engine.load_model` reads."""
    opts = {"dtype": dtype, "optimize": optimize, "compress": compress, "level": level}
    if manifest_patch:
        opts["manifest"] = manifest_patch
    return _json_call(_lib.rai_model_convert, _b(str(src)), _b(str(dst)), _b(json.dumps(opts)))


def inspect(path: str | os.PathLike) -> dict:
    return _json_call(_lib.rai_model_inspect, _b(str(path)))


def init_model(path: str | os.PathLike, preset_name: Optional[str] = None, manifest: Optional[dict] = None,
               seed: int = 0, dtype: str = "f32") -> dict:
    opts: dict = {"seed": seed, "dtype": dtype}
    if manifest is not None:
        opts["manifest"] = manifest
    elif preset_name:
        opts["preset"] = preset_name
    return _json_call(_lib.rai_model_init, _b(str(path)), _b(json.dumps(opts)))


def preset(name: str) -> dict:
    return _json_call(_lib.rai_model_preset, _b(name))


def preprocess(request: dict) -> dict:
    """Media → features exactly as the engine computes them (no model needed)."""
    return _json_call(_lib.rai_preprocess, _b(json.dumps(request)))


def task_specs(overrides: Optional[dict] = None) -> dict:
    """Resolved task specs (built-ins merged with `overrides`)."""
    return _json_call(_lib.rai_task_specs, _b(json.dumps(overrides or {})))
