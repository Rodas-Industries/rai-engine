#!/usr/bin/env bash
# Run the test suites.
#   scripts/test.sh               Rust workspace tests
#   scripts/test.sh --cuda        + CUDA build and CPU/GPU parity test
#   scripts/test.sh --bindings    + every language binding whose toolchain is installed
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD

cuda=0
bindings=0
for arg in "$@"; do
  case "$arg" in
    --cuda) cuda=1 ;;
    --bindings) bindings=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

cargo test --workspace
if [ "$cuda" = 1 ]; then
  cargo test -p rai --features cuda --test cuda -- --nocapture
fi

if [ "$bindings" = 1 ]; then
  cargo build --release -p rai-ffi $([ "$cuda" = 1 ] && echo --features cuda)
  lib=$(ls "$root"/target/release/ | grep -E '^(lib)?rai_engine\.(so|dylib|dll)$' | head -1)
  export RAI_ENGINE_LIB="$root/target/release/$lib"
  export LD_LIBRARY_PATH="$root/target/release:${LD_LIBRARY_PATH:-}"
  export DYLD_LIBRARY_PATH="$root/target/release:${DYLD_LIBRARY_PATH:-}"
  skipped=()
  run() { echo "==> $1"; shift; "$@"; }

  if command -v cc >/dev/null; then
    run "C example" cc examples/c/hello.c -Icrates/rai-ffi/include -Ltarget/release -lrai_engine -o target/hello
  else skipped+=(c); fi
  if command -v python3 >/dev/null && python3 -c "import pytest" 2>/dev/null; then
    run "python" python3 -m pytest -q bindings/python/tests
  else skipped+=(python); fi
  if command -v dotnet >/dev/null; then
    run "csharp" dotnet test bindings/csharp/RaiEngine.Tests
  else skipped+=(csharp); fi
  if command -v go >/dev/null; then
    (cd bindings/go && run "go" go test ./...)
  else skipped+=(go); fi
  if command -v npm >/dev/null; then
    (cd bindings/node && npm install --no-audit --no-fund --silent && run "node" npm test)
  else skipped+=(node); fi
  if command -v ruby >/dev/null && ruby -e 'require "ffi"' 2>/dev/null; then
    (cd bindings/ruby && run "ruby" ruby -Ilib test/test_engine.rb)
  else skipped+=(ruby); fi
  [ ${#skipped[@]} -eq 0 ] || echo "skipped (toolchain missing): ${skipped[*]}"
fi
