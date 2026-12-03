#!/usr/bin/env bash
# Compare CPU / GPU / hybrid throughput on a model (default: a random small-text model).
#   scripts/bench.sh [model.rai] [gpu_layers]
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release -p rai-cli $(command -v nvcc >/dev/null && echo --features cuda) >/dev/null
rai=target/release/rai
model=${1:-}
if [ -z "$model" ]; then
  model=target/bench-small-text.rai
  [ -f "$model" ] || $rai init --preset small-text --out "$model" >/dev/null
fi
layers=${2:-6}
for mode in cpu gpu hybrid; do
  echo "== $mode"
  $rai bench --model "$model" --device "$mode" --gpu-layers "$layers" 2>/dev/null | grep -E 'tok_per_s' || echo "  (unavailable)"
done
