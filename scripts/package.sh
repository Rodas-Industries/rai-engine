#!/usr/bin/env bash
# Build release artifacts for the current platform into dist/:
#   - rai-engine-<version>-<target>[-cuda].tar.gz (library, header, CLI, LICENSE)
#   - native library copied where the C# / Python / Node packages expect it
#   scripts/package.sh [--cuda]
set -euo pipefail
cd "$(dirname "$0")/.."
feat=()
suffix=""
[ "${1:-}" = "--cuda" ] && { feat=(--features cuda); suffix="-cuda"; }

version=$(grep -m1 '^version' Cargo.toml | cut -d'"' -f2)
target=$(rustc -vV | sed -n 's/host: //p')
cargo build --release -p rai-ffi -p rai-cli "${feat[@]}"

lib=$(ls target/release | grep -E '^(lib)?rai_engine\.(so|dylib|dll)$' | head -1)
case "$target" in
  x86_64-unknown-linux*) rid=linux-x64 ;;
  aarch64-unknown-linux*) rid=linux-arm64 ;;
  x86_64-apple*) rid=osx-x64 ;;
  aarch64-apple*) rid=osx-arm64 ;;
  x86_64-pc-windows*) rid=win-x64 ;;
  *) rid=$target ;;
esac
node_dir=$(node -p 'process.platform + "-" + process.arch' 2>/dev/null || echo "$rid")

name="rai-engine-$version-$target$suffix"
out="dist/$name"
rm -rf "$out" && mkdir -p "$out/lib" "$out/include" "$out/bin"
cp "target/release/$lib" "$out/lib/"
cp crates/rai-ffi/include/rai.h "$out/include/"
cp target/release/rai* "$out/bin/" 2>/dev/null || true
rm -f "$out/bin/"*.d
cp LICENSE README.md "$out/"
tar -C dist -czf "dist/$name.tar.gz" "$name"

mkdir -p "bindings/csharp/RaiEngine/runtimes/$rid/native" "bindings/node/prebuilds/$node_dir"
cp "target/release/$lib" "bindings/csharp/RaiEngine/runtimes/$rid/native/"
cp "target/release/$lib" "bindings/python/rai_engine/"
cp "target/release/$lib" "bindings/node/prebuilds/$node_dir/"
(cd dist && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256" 2>/dev/null || shasum -a 256 "$name.tar.gz" > "$name.tar.gz.sha256")
echo "dist/$name.tar.gz"
