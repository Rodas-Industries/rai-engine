// Node.js bindings for rai-engine through its C ABI (koffi, no compilation).
import koffi from 'koffi';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

export const MAX_TOKENS_PER_CHUNK = 5_410_000;

const libName = process.platform === 'win32' ? 'rai_engine.dll'
  : process.platform === 'darwin' ? 'librai_engine.dylib' : 'librai_engine.so';

function findLibrary() {
  if (process.env.RAI_ENGINE_LIB) return process.env.RAI_ENGINE_LIB;
  const here = dirname(fileURLToPath(import.meta.url));
  const candidates = [
    join(here, 'prebuilds', `${process.platform}-${process.arch}`, libName),
    join(here, '..', '..', 'target', 'release', libName),
    join(here, '..', '..', 'target', 'debug', libName),
  ];
  return candidates.find(existsSync) ?? libName;
}

const lib = koffi.load(findLibrary());
const HeapStr = koffi.disposable('rai_str', 'char *', lib.func('void rai_string_free(void *s)'));
const EventCb = koffi.proto('int rai_event_cb(void *user, const char *event_json)');

const f = {
  version: lib.func('const char *rai_version(void)'),
  devices: lib.func('rai_str rai_devices(void)'),
  engineNew: lib.func('void *rai_engine_new(const char *config, _Out_ rai_str *err)'),
  engineFree: lib.func('void rai_engine_free(void *e)'),
  load: lib.func('rai_str rai_engine_load_model(void *e, const char *name, const char *path, const char *opts, _Out_ rai_str *err)'),
  unload: lib.func('int rai_engine_unload_model(void *e, const char *name, _Out_ rai_str *err)'),
  rename: lib.func('int rai_engine_rename_model(void *e, const char *from, const char *to, _Out_ rai_str *err)'),
  info: lib.func('rai_str rai_engine_info(void *e, _Out_ rai_str *err)'),
  run: lib.func('rai_str rai_engine_run(void *e, const char *task, const char *req, rai_event_cb *cb, void *user, _Out_ rai_str *err)'),
  init: lib.func('rai_str rai_model_init(const char *path, const char *opts, _Out_ rai_str *err)'),
  convert: lib.func('rai_str rai_model_convert(const char *src, const char *dst, const char *opts, _Out_ rai_str *err)'),
  inspect: lib.func('rai_str rai_model_inspect(const char *path, _Out_ rai_str *err)'),
};

export class RaiError extends Error {
  constructor(code, message) {
    super(`[${code}] ${message}`);
    this.code = code;
    this.rawMessage = message;
  }
}

function fail(err) {
  try {
    const e = JSON.parse(err[0] ?? '{}');
    return new RaiError(e.code ?? 'unknown', e.message ?? 'native call failed');
  } catch {
    return new RaiError('unknown', String(err[0]));
  }
}

function call(fn, ...args) {
  const err = [null];
  const res = fn(...args, err);
  if (res === null || res === 0 && fn !== f.unload) throw fail(err);
  return res;
}

const parse = (s) => JSON.parse(s);

export const version = () => f.version();
export const devices = () => parse(f.devices());

export class Engine {
  #h;
  constructor(config = {}) {
    const err = [null];
    this.#h = f.engineNew(JSON.stringify(config), err);
    if (!this.#h) throw fail(err);
  }

  close() {
    if (this.#h) { f.engineFree(this.#h); this.#h = null; }
  }

  loadModel(name, path, options = null) {
    return parse(call(f.load, this.#h, name, path, options ? JSON.stringify(options) : null));
  }

  unloadModel(name) {
    const err = [null];
    if (f.unload(this.#h, name, err) !== 0) throw fail(err);
  }

  renameModel(from, to) {
    const err = [null];
    if (f.rename(this.#h, from, to, err) !== 0) throw fail(err);
  }

  info() { return parse(call(f.info, this.#h)); }

  /**
   * Run a task without blocking the event loop. `onEvent(ev)` receives
   * streaming events; return `false` to cancel.
   */
  run(task, request = {}, onEvent = null) {
    const h = this.#h;
    return new Promise((resolve, reject) => {
      const cb = onEvent
        ? koffi.register((_user, ev) => (onEvent(JSON.parse(ev)) === false ? 1 : 0), koffi.pointer(EventCb))
        : null;
      const err = [null];
      f.run.async(h, task, JSON.stringify(request), cb, null, err, (e, res) => {
        if (cb) koffi.unregister(cb);
        if (e) return reject(e);
        if (res === null) return reject(fail(err));
        resolve(parse(res));
      });
    });
  }

  /** Async iterator over events, ending with `{type: 'result', result}`. */
  async *stream(task, request = {}) {
    const queue = [];
    let wake = null;
    let done = false;
    let failure = null;
    this.run(task, request, (ev) => { queue.push(ev); wake?.(); return true; })
      .then((result) => { queue.push({ type: 'result', result }); done = true; wake?.(); })
      .catch((e) => { failure = e; done = true; wake?.(); });
    while (true) {
      if (queue.length) { yield queue.shift(); continue; }
      if (failure) throw failure;
      if (done) return;
      await new Promise((r) => { wake = r; });
      wake = null;
    }
  }
}

export function initModel(path, preset = 'tiny-text', seed = 0) {
  return parse(call(f.init, path, JSON.stringify({ preset, seed })));
}

export function convert(src, dst, dtype = 'q8_0') {
  return parse(call(f.convert, src, dst, JSON.stringify({ dtype })));
}

export function inspect(path) { return parse(call(f.inspect, path)); }
