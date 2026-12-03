#!/usr/bin/env bash
# Formatting and lints. `--fix` applies rustfmt instead of checking.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = "--fix" ]; then cargo fmt --all; else cargo fmt --all -- --check; fi
cargo clippy --workspace --all-targets -- -D warnings
if command -v nvcc >/dev/null; then
  cargo clippy --workspace --all-targets --features rai/cuda -- -D warnings
fi

if command -v dotnet >/dev/null; then
  dotnet format bindings/csharp/RaiEngine.Tests/RaiEngine.Tests.csproj --verify-no-changes
fi

# Every exported C function must be declared in rai.h.
missing=0
for f in $(grep -ho 'pub unsafe extern "C" fn [a-z_0-9]*\|pub extern "C" fn [a-z_0-9]*' crates/rai-ffi/src/lib.rs | awk '{print $NF}'); do
  grep -q "\b$f(" crates/rai-ffi/include/rai.h || { echo "rai.h is missing $f"; missing=1; }
done
[ "$missing" = 0 ] && echo "rai.h covers every exported function"
exit $missing
