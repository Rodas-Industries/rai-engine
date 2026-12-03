# Contributing to rai-engine

Thanks for helping! rai-engine is MIT-licensed; by contributing you agree that
your contributions are licensed under the same terms.

## Ground rules

- `develop` is the integration branch; `main` only receives releases.
  Branch from `develop` (`feat/…`, `fix/…`, `docs/…`) and open your PR against it.
- Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat(tasks): …`, `fix(cuda): …`).
- One logical change per PR, with tests. Behavior changes need a test that
  failed before the change.
- Never commit model weights, datasets or secrets (`.gitignore` covers `*.rai`, `*.raic`, `.env`).

## Setup

| Tool | Version | Needed for |
|---|---|---|
| Rust | stable ≥ 1.85 (edition 2024) | everything |
| CUDA toolkit | ≥ 12.0 (`nvcc`) | `--features cuda` only |
| Python | ≥ 3.10 | Python binding tests |
| .NET SDK | 8 or 10 | C# binding |
| Go | ≥ 1.22 | Go binding |
| Node.js | ≥ 18 | Node binding |
| Ruby | ≥ 3.0 + `ffi` gem | Ruby binding |

```sh
scripts/build.sh            # release build of the library + CLI
scripts/build.sh --cuda     # same, with the CUDA backend
scripts/test.sh             # Rust tests (+ CUDA parity if a GPU is present)
scripts/test.sh --bindings  # + every language binding whose toolchain is installed
scripts/lint.sh             # rustfmt, clippy (-D warnings), header check
```

## Where things live

See [`AGENTS.md`](AGENTS.md) for the map of the codebase and
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the design.

## Adding things

- **A task**: most tasks need no code. Add a spec in
  `crates/rai/src/tasks/spec.rs::builtin_specs` (or ship it in a model
  manifest / engine config). Only a new *kind* of pipeline needs code in
  `crates/rai/src/tasks/`. Add it to `tests/tasks.rs` and `docs/TASKS.md`.
- **A kernel**: CPU kernels go in `ops.rs`; CUDA kernels in
  `crates/rai-cuda-sys/cuda/rai_cuda.cu` with a binding in `src/lib.rs` and a
  safe wrapper in `nn/cuda.rs`. Extend `tests/cuda.rs` to check CPU parity.
- **A C ABI function**: add it to `crates/rai-ffi/src/lib.rs`, `include/rai.h`,
  and every binding. The ABI is versioned (`RAI_ABI_VERSION`): only add, never
  change an existing signature without bumping it.
- **A file format change**: update `docs/FORMATS.md`, bump the format version
  and keep reading the previous version.

## Pull request checklist

- [ ] `scripts/lint.sh` and `scripts/test.sh` pass
- [ ] Docs updated (`README.md`, `docs/`) when behavior or formats change
- [ ] No new `unsafe` without a `// SAFETY:` comment
- [ ] Bindings updated if the C ABI changed
