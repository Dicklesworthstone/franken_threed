#!/bin/sh
# Build the f3d-runtime browser package: wasm-bindgen --target web output of
# `cargo build -p f3d-runtime --features browser` for wasm32.
#
# out/browser-probe is used by the bridge harnesses and the website's Rust
# figures. A package built before an export landed makes routed
# applications fail at renderer.init (RUST_CORE_ABI) or skip a Rust kernel, so
# this script refuses to finish when an export the product loader uses is
# missing.
#
# usage: scripts/build-runtime-package.sh [--application] [out-dir]
# The default includes the complete host and probes in out/browser-probe.
# --application builds the routed renderer and adapter exports in
# out/browser-application. f3d build --specialize-rust-core prefers this
# package. Use --rust-wasm-pkg to select a specific directory.
# Set CARGO to offload the compile, e.g. CARGO="rch exec -- cargo". The
# compile must leave its artifact in $CARGO_TARGET_DIR (default target).
# Existing package files are moved to <out-dir>/previous-<UTC time>/, not removed.
set -eu
cd "$(dirname "$0")/.." || exit 1
features=browser
out=out/browser-probe
if [ "${1:-}" = --application ]; then
  shift
  features=browser-app
  out=out/browser-application
fi
[ "$#" -le 1 ] || { echo "usage: $0 [--application] [out-dir]" >&2; exit 2; }
out=${1:-$out}
target=${CARGO_TARGET_DIR:-target}
wasm="$target/wasm32-unknown-unknown/release/f3d_runtime.wasm"
pin=$(sed -n '/^name = "wasm-bindgen"$/{n;s/^version = "\(.*\)"$/\1/p;}' Cargo.lock)
have=$(wasm-bindgen --version | cut -d' ' -f2)
if [ "$have" != "$pin" ]; then
  echo "wasm-bindgen $have does not match the Cargo.lock pin $pin: cargo install wasm-bindgen-cli --version $pin" >&2
  exit 2
fi
${CARGO:-cargo} build --locked --release --target wasm32-unknown-unknown -p f3d-runtime --features "$features"
[ -f "$wasm" ] || { echo "no $wasm after the build" >&2; exit 1; }

stage="$out.partial"
[ ! -e "$stage" ] || { echo "$stage exists from an earlier run; move it aside first" >&2; exit 1; }
# The name section only carries function names (about 0.6 MB); shipped packages drop it.
wasm-bindgen --target web --remove-name-section --out-dir "$stage" "$wasm"
# Exports the routed renderer loader and the numeric adapters install
# (tools/ingest/bundler.mjs loadRustCore).
for name in WasmUniformPageAllocator WasmSceneCoreBridge f3d_visual_scratch_reuse \
    f3d_update_transform_batch f3d_update_automatic_transforms f3d_automatic_identity_bases_into f3d_euler_quaternions_into \
    f3d_instance_sphere_prefix f3d_instance_ray_prefix f3d_action_samples_into \
    f3d_marching_cubes_field f3d_marching_cubes_field_windows f3d_marching_cubes_cleared_field_into \
    f3d_marching_cubes_begin_step f3d_marching_cubes_begin_step_into MarchingCubesStep \
    f3d_marching_cubes_update f3d_marching_cubes_update_reset f3d_batch_skeleton_palette \
    f3d_batch_skeleton_palette_into; do
  grep -qE "^export (class|function) $name\b" "$stage/f3d_runtime.js" ||
    { echo "built package lacks $name; left in $stage" >&2; exit 1; }
done

if [ ! -e "$out" ]; then
  mv "$stage" "$out"
else
  if ls "$out"/f3d_runtime* >/dev/null 2>&1; then
    previous="$out/previous-$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir "$previous"
    mv "$out"/f3d_runtime* "$previous"/
    echo "moved the earlier package to $previous"
  fi
  mv "$stage"/* "$out"/
  rmdir "$stage"
fi
echo "built $out/f3d_runtime_bg.wasm ($(wc -c <"$out/f3d_runtime_bg.wasm" | tr -d ' ') bytes) at $(git rev-parse --short HEAD)"
