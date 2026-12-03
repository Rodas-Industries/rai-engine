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
