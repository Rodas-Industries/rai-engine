#!/usr/bin/env bash
# Build the native library (librai_engine) and the `rai` CLI.
#   scripts/build.sh [--cuda] [--native] [--debug]
#   --cuda    enable the CUDA backend (needs nvcc; RAI_CUDA_ARCH=native|sm_89|all-major)
#   --native  optimize for this CPU (-C target-cpu=native), not portable
#   --debug   debug profile
set -euo pipefail
cd "$(dirname "$0")/.."

features=()
profile=release
for arg in "$@"; do
  case "$arg" in
    --cuda) features+=(--features cuda) ;;
    --native) export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"; profile=native ;;
    --debug) profile=dev ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

cargo build --profile "$profile" -p rai-ffi -p rai-cli "${features[@]}"
dir=target/$([ "$profile" = dev ] && echo debug || echo "$profile")
echo "built: $dir/rai and $dir/$(ls "$dir" | grep -E '^(lib)?rai_engine\.(so|dylib|dll)$' | head -1)"
