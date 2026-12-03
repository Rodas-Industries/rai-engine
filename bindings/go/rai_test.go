package rai

import (
	"os"
	"path/filepath"
	"testing"
)

func TestEngine(t *testing.T) {
	p := filepath.Join(t.TempDir(), "m.rai")
	if _, err := InitModel(p, "tiny-omni", 1); err != nil {
		t.Fatal(err)
	}
	e, err := NewEngine(map[string]any{"device": map[string]any{"mode": "cpu"}})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if _, err := e.LoadModel("main", p, nil); err != nil {
		t.Fatal(err)
	}
	n := 0
	out, err := e.Run("completion", map[string]any{"prompt": "go", "max_tokens": 5, "seed": 1}, func(ev map[string]any) bool { n++; return true })
	if err != nil {
		t.Fatal(err)
	}
	if out["task"] != "completion" {
		t.Fatalf("unexpected %v", out)
	}
	if _, err := e.Run("nope", map[string]any{}, nil); err == nil {
		t.Fatal("expected error")
	} else if re, ok := err.(*Error); !ok || re.Code != "not_found" {
		t.Fatalf("bad error %v", err)
	}
	_ = os.Remove(p)
}

func TestPipeline(t *testing.T) {
	p := filepath.Join(t.TempDir(), "m.rai")
	if _, err := InitModel(p, "tiny-omni", 3); err != nil {
		t.Fatal(err)
	}
	e, err := NewEngine(map[string]any{"device": map[string]any{"mode": "cpu"}})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if _, err := e.LoadModel("main", p, nil); err != nil {
		t.Fatal(err)
	}
	err = e.RegisterPipeline("go_bot", func(ctx *PipelineContext, req map[string]any) (any, error) {
		h, err := ctx.Call("hidden", map[string]any{"template": "Goal: {goal}", "request": req})
		if err != nil {
			return nil, err
		}
		out, err := ctx.Call("head", map[string]any{"head": "rerank_head", "input": h["vector"]})
		if err != nil {
			return nil, err
		}
		return map[string]any{"score": out["output"]}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	out, err := e.Run("go_bot", map[string]any{"goal": "maison"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(out["score"].([]any)) != 1 {
		t.Fatalf("unexpected %v", out)
	}
}
