import base64
import json
import os
import tempfile
from pathlib import Path

import pytest

import rai_engine as rai


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    p = tmp_path_factory.mktemp("m") / "omni.rai"
    rai.init_model(p, "tiny-omni", seed=3)
    return p


def test_version_and_devices():
    assert rai.version()
    assert "cpu" in rai.devices()


def test_engine_tasks(model):
    with rai.Engine({"device": {"mode": "cpu"}}) as e:
        info = e.load_model("main", model)
        assert "chat" in info["tasks"]
        out = e.run("chat", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "seed": 1})
        assert out["usage"]["completion_tokens"] <= 5
        events = []
        e.run("completion", {"prompt": "x", "max_tokens": 4, "seed": 2}, events.append)
        assert all(ev["type"] == "token" for ev in events)
        streamed = list(e.stream("completion", {"prompt": "y", "max_tokens": 3, "seed": 2}))
        assert streamed[-1]["type"] == "result"
        with pytest.raises(rai.RaiError) as ei:
            e.run("nope", {})
        assert ei.value.code == "not_found"
        img = e.run("image_generation", {"prompt": "cat", "seed": 1})
        assert base64.b64decode(img["image"]["b64"])[:4] == b"\x89PNG"


def test_tokenizer_and_chunks(tmp_path):
    corpus = tmp_path / "c.txt"
    corpus.write_text("bonjour le monde\n\nhello world hello\n\n" * 20, encoding="utf-8")
    tok = rai.Tokenizer.train([corpus], vocab_size=300, min_frequency=1)
    ids = tok.encode("bonjour le monde")
    assert tok.decode(ids) == "bonjour le monde"
    tok.save(tmp_path / "tok.json")
    tok2 = rai.Tokenizer.load(tmp_path / "tok.json")
    assert tok2.encode("hello") == tok.encode("hello")
    with rai.ChunkWriter(tmp_path / "ds", tok, max_tokens=10) as w:
        w.push_text("bonjour le monde hello world")
        w.push_ids([1, 2, 3])
    manifest = json.loads((tmp_path / "ds" / "manifest.json").read_text())
    assert all(c["n_tokens"] <= 10 for c in manifest["chunks"])
    toks, offs = rai.read_chunk(tmp_path / "ds" / manifest["chunks"][0]["file"])
    assert len(toks) == manifest["chunks"][0]["n_tokens"]


def test_pipeline(model):
    with rai.Engine({"device": {"mode": "cpu"},
                     "tasks": {"py_bot": {"kind": "plugin", "plugin": "py", "config": {"k": 7}}}}) as e:
        e.load_model("main", model)

        def bot(ctx, req):
            h = ctx.hidden("Goal: {goal}", req)
            score = ctx.head("rerank_head", h)[0]
            step = ctx.task("completion", {"prompt": "go", "max_tokens": 2, "seed": 1})
            lp, n = ctx.logprob(" jump", "Goal: {goal}", req)
            ctx.emit({"type": "progress"})
            return {"k": ctx.config()["k"], "score": score, "step": step["text"], "lp": lp, "n": n}

        e.register_pipeline("py", bot)
        events = []
        out = e.run("py_bot", {"goal": "maison"}, events.append)
        assert out["k"] == 7 and out["lp"] < 0 and isinstance(out["score"], float)
        assert {"type": "progress"} in events

        def broken(ctx, req):
            raise ValueError("boom")

        e.register_pipeline("broken", broken)
        with pytest.raises(rai.RaiError) as ei:
            e.run("broken", {})
        assert "boom" in ei.value.message
