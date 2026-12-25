# Bulk skeletal palette updates

The existing `specializeNumeric` build lowers the eligible pinned
`Skeleton.update()` bone loop into one synchronous Wasm call. This includes
the source `Matrix4.multiplyMatrices()` arithmetic and palette packing across
the complete skeleton, rather than a separate boundary crossing for each bone.
Ordinary animated scenes, GLTFLoader-created skeletons and their pinned
`SkeletonUtils.clone()` copies use the same path.

```sh
node tools/ingest/cli.mjs --entry app/index.html --build-app dist \
  --specialize-numeric --package-root /path/to/pinned/three.js
```

`buildApplication(entry, outDir, {specializeNumeric: true})` enables the same
transformation. The report exposes `libraryKernels.skeletonUpdates`. Exact
source-module and built-core fingerprints authorize the transformation at
Three.js commit `148ef33ecb6d2502ff796d4554abd1549c95d519`; modified methods retain
their source behavior. Float32 and Float64 palette variants total 11,716 Wasm
bytes before packaging.

## Source semantics and ownership

The compiler derives the loop and matrix expressions from the pinned source.
Arithmetic keeps the source f64 expression order, with Float32 rounding at the
original palette stores. Public skeleton, bone and array identities remain
unchanged. Palette values and the shared scratch matrix's final state are
materialized before the original `boneTexture.needsUpdate = true` statement.
Texture setter observations, callback reentry and exceptions therefore retain
their source ordering. Padding and unused palette tails are not overwritten.

The original EventDispatcher allocation identifies ordinary Object3D instances
without probing arbitrary proxies. The compiler tracks the bone arrays that
the pinned clone helper remaps when the receiver, native map and array species
are verified before mapping. Bone/inverse arrays, matrix storage and source methods
must satisfy the guards before native state is published. Unknown arrays,
accessors, custom matrix methods, scratch feedback aliases, shared/resizable
buffers, insufficient storage and resource failures retain the complete original
loop. That path preserves its partial mutations and exceptions. Exceptional NaN
results also retain source execution to preserve payload bits visible through
typed aliases. Hosts without WebAssembly continue executing the original code.

## Rust palette owner

On a routed `--specialize-rust-core` build, renderer init installs the packaged
`f3d-runtime` palette entry through `installRustSkeletonPalette()`.
`f3d_batch_skeleton_palette_into` takes one f64 packet containing the world
matrices followed by the inverse binds. Each dispatch reuses the packet and
a private Float32 reply for the most recent bone count. Both input banks are
refilled on every update. Rust copies the complete result into the reply.
Older packages with `f3d_batch_skeleton_palette` take two f64 arrays and
return an owned Float32 palette.

The adapter checks the reply identity for the packed entry, the result type
and length, and every value before copying the active prefix. A NaN result
reruns the source loop. The shared scratch matrix keeps the last product.
Float64 palettes, updates before renderer init and runtimes without either
export keep the source-derived kernel.
One application installs one runtime entry. A second, different entry throws
`SKELETON_RUNTIME`.

The build report records eligibility under `rustCore.skeletonPalettes`.
`renderer.info.f3d.skeletonUpdateDiagnostics(THREE.Skeleton)` reports
completed updates for that class. `wasmCalls` includes both Wasm paths,
`rustCalls` and `rustBones` count Rust work, and `packedCalls` counts the
reusable-reply path. The fixed WebGL route updates the public skeleton
during projection and creates its texture on first draw. GPU deformation
continues to use its own bind-space transforms.

The mixer, action/event control flow, scene hierarchy and renderer remain their
existing owners. This is a guarded CPU palette transaction with input/output
copying. It is not a Rust Skeleton implementation, complete pose propagation,
whole-mixer batching or a measured speedup.

## Verification

`skeleton_update.test.mjs` runs generated Wasm from both source and built-core
imports. Tests cover live poses and inverse binds,
Float32/Float64 output, sparse/null/duplicate bones, array species and getters,
custom effects, scratch aliases, texture callback reentry/throws, partial writes,
storage/resource guards, mixer crossfades, an ordinary application build and a
host without WebAssembly. The Xbot test loads the pinned GLB, animates two
clones independently and compares all four 67-bone palettes to Three.js.
It also compares observable reads when custom map or species returns a proxy.

When `out/browser-probe` holds a built `f3d_runtime` package, the same file
installs the real Rust export into a built application and a source fixture.
It compares generated chains of 1, 7 and 73 bones, the scratch matrix and two
animated Xbot clones to the pinned loop byte for byte, with one Rust call per
update. It also checks rejection of a changed result, NaN fallback and that
Float64 palettes keep the source kernel. `rust_core_application.test.mjs`
builds a routed Xbot application with a host ABI fixture. In the emitted
output, after relocation and in the single-file pack, it checks that palettes
reach Rust only after renderer init and that older runtimes, and builds
without numeric specialization, never call it.

`node tools/ingest/skeleton_update.browser.mjs` loads the actual pinned
Soldier.glb twice and animates each model independently. Chromium 151.0.7922.34
matches all twelve checkpoints and 589,824 RGBA bytes exactly, together with
complete palettes, public bone matrices, CPU-deformed vertices, mixer events,
callback traces, inverse-bind edits and texture replacement. The four skins have
49, 2, 49 and 2 bones. The candidate executes 48 whole-palette Wasm calls covering
1,224 bones, with zero fallbacks and zero browser/WebGL errors.

Both browser lanes use the retained pinned WebGL renderer to isolate skeletal
CPU equivalence. New-renderer ownership and physical-device performance remain
separate evidence requirements.
