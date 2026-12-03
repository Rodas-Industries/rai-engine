// Package rai provides Go bindings for rai-engine through its C ABI.
//
// Build the native library first (cargo build --release -p rai-ffi), then:
//
//	CGO_CFLAGS="-I<repo>/crates/rai-ffi/include" CGO_LDFLAGS="-L<repo>/target/release -lrai_engine" go build
//
// The defaults below assume this package lives inside a checkout of the repository.
package rai

/*
#cgo CFLAGS: -I${SRCDIR}/../../crates/rai-ffi/include
#cgo LDFLAGS: -L${SRCDIR}/../../target/release -lrai_engine
#include <stdlib.h>
#include "rai.h"

extern int raiGoEvent(void *user, char *event_json);
static int rai_go_trampoline(void *user, const char *ev) { return raiGoEvent(user, (char *)ev); }
static rai_event_cb rai_go_cb(void) { return rai_go_trampoline; }
*/
import "C"

import (
	"encoding/json"
	"errors"
	"fmt"
	"runtime"
	"runtime/cgo"
	"sync"
	"unsafe"
)

// MaxTokensPerChunk is the hard limit of tokens per .raic chunk.
const MaxTokensPerChunk = 5_410_000

// Error is returned by every failing native call.
type Error struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

func (e *Error) Error() string { return fmt.Sprintf("[%s] %s", e.Code, e.Message) }

func take(p *C.char) string {
	if p == nil {
		return ""
	}
	defer C.rai_string_free(p)
	return C.GoString(p)
}

func errFrom(p *C.char) error {
	s := take(p)
	if s == "" {
		return errors.New("rai: native call failed")
	}
	e := &Error{}
	if json.Unmarshal([]byte(s), e) != nil {
		return errors.New(s)
	}
	return e
}

func cs(s string) *C.char { return C.CString(s) }

// Version of the native library.
func Version() string { return C.GoString(C.rai_version()) }

// Engine is safe for concurrent use.
type Engine struct {
	mu sync.RWMutex
	h  *C.rai_engine
}

// NewEngine creates an engine from a config (nil = defaults).
func NewEngine(config any) (*Engine, error) {
	cfg := "{}"
	if config != nil {
		b, err := json.Marshal(config)
		if err != nil {
			return nil, err
		}
		cfg = string(b)
	}
	c := cs(cfg)
	defer C.free(unsafe.Pointer(c))
	var cerr *C.char
	h := C.rai_engine_new(c, &cerr)
	if h == nil {
		return nil, errFrom(cerr)
	}
	e := &Engine{h: h}
	runtime.SetFinalizer(e, (*Engine).Close)
	return e, nil
}

// Close frees the engine.
func (e *Engine) Close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.h != nil {
		C.rai_engine_free(e.h)
		e.h = nil
	}
}

func decode(p *C.char, cerr *C.char) (map[string]any, error) {
	if p == nil {
		return nil, errFrom(cerr)
	}
	var out map[string]any
	if err := json.Unmarshal([]byte(take(p)), &out); err != nil {
		return nil, err
	}
	return out, nil
}

// LoadModel loads or hot-replaces model `name`.
func (e *Engine) LoadModel(name, path string, options map[string]any) (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	cn, cp := cs(name), cs(path)
	defer C.free(unsafe.Pointer(cn))
	defer C.free(unsafe.Pointer(cp))
	var co *C.char
	if options != nil {
		b, _ := json.Marshal(options)
		co = cs(string(b))
		defer C.free(unsafe.Pointer(co))
	}
	var cerr *C.char
	return decode(C.rai_engine_load_model(e.h, cn, cp, co, &cerr), cerr)
}

// Info returns engine, device and model information.
func (e *Engine) Info() (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	var cerr *C.char
	return decode(C.rai_engine_info(e.h, &cerr), cerr)
}

//export raiGoEvent
func raiGoEvent(user unsafe.Pointer, ev *C.char) C.int {
	f := cgo.Handle(uintptr(user)).Value().(func(map[string]any) bool)
	var m map[string]any
	if json.Unmarshal([]byte(C.GoString(ev)), &m) != nil {
		return 0
	}
	if f(m) {
		return 0
	}
	return 1
}

// Run executes a task. onEvent (may be nil) receives streaming events and
// returns false to cancel.
func (e *Engine) Run(task string, request any, onEvent func(map[string]any) bool) (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	b, err := json.Marshal(request)
	if err != nil {
		return nil, err
	}
	ct, cr := cs(task), cs(string(b))
	defer C.free(unsafe.Pointer(ct))
	defer C.free(unsafe.Pointer(cr))
	var cerr *C.char
	if onEvent == nil {
		return decode(C.rai_engine_run(e.h, ct, cr, nil, nil, &cerr), cerr)
	}
	h := cgo.NewHandle(onEvent)
	defer h.Delete()
	return decode(C.rai_engine_run(e.h, ct, cr, C.rai_go_cb(), unsafe.Pointer(uintptr(h)), &cerr), cerr)
}

// InitModel writes a randomly initialized model from a preset.
func InitModel(path, preset string, seed int) (map[string]any, error) {
	cp := cs(path)
	defer C.free(unsafe.Pointer(cp))
	b, _ := json.Marshal(map[string]any{"preset": preset, "seed": seed})
	co := cs(string(b))
	defer C.free(unsafe.Pointer(co))
	var cerr *C.char
	return decode(C.rai_model_init(cp, co, &cerr), cerr)
}

// Convert re-encodes a model file (q8_0, f16, bf16, f32).
func Convert(src, dst, dtype string) (map[string]any, error) {
	s, d := cs(src), cs(dst)
	defer C.free(unsafe.Pointer(s))
	defer C.free(unsafe.Pointer(d))
	b, _ := json.Marshal(map[string]any{"dtype": dtype})
	co := cs(string(b))
	defer C.free(unsafe.Pointer(co))
	var cerr *C.char
	return decode(C.rai_model_convert(s, d, co, &cerr), cerr)
}
