#!/usr/bin/env bash
# Create a random model from a preset or a manifest, convert it, and smoke-test it.
#   scripts/new-model.sh <preset|manifest.json> <out.rai> [dtype]
set -euo pipefail
cd "$(dirname "$0")/.."
src=${1:?preset or manifest}
out=${2:?output .rai}
dtype=${3:-f32}
cargo build --release -p rai-cli >/dev/null
rai=target/release/rai
if [ -f "$src" ]; then $rai init --manifest "$src" --out "$out"; else $rai init --preset "$src" --out "$out"; fi
[ "$dtype" = f32 ] || { $rai convert "$out" "$out.tmp" --dtype "$dtype" && mv "$out.tmp" "$out"; }
$rai run --model "$out" --device cpu --task completion --request '{"prompt":"test","max_tokens":4,"seed":1}' >/dev/null
echo "ok: $out"
