# Source-derived geometry bounds

The existing `--specialize-numeric` application build now lowers the pinned
`Box3.setFromBufferAttribute` vertex scan and both radius scans inside
`BufferGeometry.computeBoundingSphere` to Wasm. This reaches ordinary and morph
bounding boxes, sphere-center min/max scans, and ordinary or relative/absolute
morph radius reductions. The surrounding geometry algorithms, center setup,
morph selection and final `Math.sqrt` remain source JavaScript.

Application builds select nine box variants for box scans, geometry centering,
and object framing with `setFromObject` or `expandByObject`. Raycaster and
frustum queries can also compute a missing sphere, so they select nine more
ordinary radius variants. Morph radius scans in this mode keep their r186
JavaScript loop. An explicit `computeBoundingSphere` or bounds adapter request
anywhere in the graph selects all 99 variants. The source still decides when
to populate, reuse or recompute bounds.

The compiler verifies exact r186 source identities and derives the kernel from
the original `Box3`, `BufferGeometry`, `Vector3`, `BufferAttribute` and `MathUtils.denormalize` operations. Source and
`three.core.js` imports use the same existing numeric runtime and build option;
no application API rewrite is required.

Fixed, unshared Float32/Float64 and signed/unsigned 8-, 16- and 32-bit integer
attributes with at least three components can use the kernel, including
Uint8Clamped storage, the pinned typed BufferAttribute subclasses, and
`InterleavedBufferAttribute` views. Normalized integer attributes use the pinned
source division and signed minimum clamp inside Wasm; normalized Float32 data
keeps the source identity conversion. Normalized Float64 attributes remain on
the source route, which preserves the upstream unsupported-component error.
Strides and offsets select the original source records without
deinterleaving public data or touching neighboring fields. Arithmetic stays
f64, in source evaluation order.
The source `makeEmpty()` prefix runs once. A successful scan updates the original
min/max vectors and private scratch vector, preserving identities and later
observations through escaped scratch references. Sphere-radius scans preserve
the source offset addition, squared-distance formula and maximum reduction.
Position and morph attributes may use different numeric types, normalization
flags, strides and offsets, including views sharing one interleaved buffer.
Successful scans also materialize the original private scratch and
offset vectors, then return the scalar reduction to the unchanged source code.

When a scan exceeds the configured Wasm heap, the adapter passes complete
vertex records in order, carrying the private vectors and running maximum
across calls. A relative morph reads matching rows from both streams. The
iteration limit still applies to the entire scan. A failure in any window
resumes the original loop before any result is published. The `wasmCalls`
counter counts the individual calls in successfully published scans.

Allocation witnesses, original methods, writable numeric cells, typed storage,
Math identities and execution budgets guard the scan. Interleaved views require
the pinned count getter, witnessed backing buffers and ordinary numeric layout
fields; those guards never invoke source accessors. Normalized attributes also
require the pinned helper and ordinary array constructor identity; global
constructor replacements, constructor getters and changed interleaved `array`
getters preserve the original source path. The bounds scans leave attribute
contents, identities, versions and upload requests untouched. Custom attributes,
proxies, accessors, altered methods and unsupported storage
resume the original source loop. An unsuccessful kernel publishes no partial
vector writes; source NaN results also fall back before publication to preserve
observable NaN bits. The unchanged loop preserves exceptions and partial writes
for source getters that throw. A center aliased to an escaped scratch or offset
vector also retains the original recurrence. Morph-list and relative-mode
getters run between scans in their source order; final square-root calls,
radius setters and errors stay at their original boundaries. A source error
after a successful native scan does not replay that scan.

The `geometry_bounds.test.mjs` cases check source/core imports, exact floating and
integer results, normalized extrema, strides and offsets, empty and exceptional values, live ordinary and morph bounds,
public and scratch identities, source effects, raycast/frustum consumers,
execution-budget/no-Wasm fallback and a complete `buildApplication` output.
The suite asserts actual Wasm execution and source-equivalent observations.
Node/Wasm checks cover actual compiled kernels and emitted Rollup applications;
they do not establish browser or physical-device rendering/performance results.
No speedup has been measured.

## Bounds of skinned meshes

The same build option also specializes the complete vertex loops in the pinned
`SkinnedMesh.computeBoundingBox()` and `SkinnedMesh.computeBoundingSphere()`.
These bounds use the current CPU skinning pose, which applications update for
animated culling, picking and synchronous bounds observations. Each admitted
scan executes one Wasm transaction using the live position, skin-index and
skin-weight attributes, bone world matrices, inverse binds and mesh bind
matrices. It does not require a prior `Skeleton.update()` or read a stale GPU
palette. The build report exposes `libraryKernels.skinnedBounds`.

When the full mesh exceeds the Wasm page limit, the adapter reuses a bounded
vertex buffer. It carries the private bounds and scratch state from one window
to the next in source order, with a single iteration budget for the scan.
The joint matrices and one vertex with all its morphs must fit together.
Diagnostics count completed Wasm calls per window and vertices only after the
whole scan succeeds. No intermediate bounds are published.

The compiler derives the skinning and box/sphere recurrences from the pinned
methods. It preserves their f64 operation order, non-normalized weight sums,
homogeneous-coordinate handling and incremental sphere expansion. The source
allocation and `makeEmpty()` prefix stay in place. Successful execution updates
the existing public bounds and all affected private vectors/matrix, including
scratch values exposed by earlier method overrides; identities stay unchanged.

The profile accepts ordinary contiguous, unnormalized attributes on fixed,
unshared numeric storage, including live relative and absolute morph positions.
The compiler derives `Mesh.getVertexPosition()` before the skinning recurrence:
it preserves source morph order, zero-influence skips, and the distinction
between disabled morphs and enabled empty lists. Source-owned morph lists and
influence arrays are refreshed for each scan, including copied meshes and live
attribute/influence replacements. Successful scans also publish the original
Mesh morph scratch vectors; skipped influences leave their scratch unchanged.

Interleaved or normalized attributes, custom accessors/methods, modified iterator
protocols, unsafe aliases and unsupported ownership retain the original loop. Native failure or NaN
results publish no speculative bounds or scratch changes. The original loop
then preserves its own partial effects and exceptions. A zero-vertex scan keeps
the source empty bounds without consulting skin or skeleton data.

`skinned_bounds.test.mjs` compares the native path with the pinned source using
real Wasm and source/core module imports. This remains a guarded CPU
specialization with packing and publication costs, not a new skinning API,
whole-animation replacement or measured performance result.
