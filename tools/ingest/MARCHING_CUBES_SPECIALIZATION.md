# Guarded MarchingCubes addon integration

`marchingCubesRollupPlugin()` recognizes the exact pinned r186 addon and emits a
branch around the numerical prefix of its original `update` method and the
field-building loops. It uses `compileMarchingCubesKernel`,
`compileMarchingCubesFields` and `instantiateNumericKernel`; it does not
introduce a second compiler, runtime, table copy, or rewritten Three.js class.
The existing `--specialize-numeric` application opt-in includes this pass:

```sh
node tools/ingest/cli.mjs --entry app/index.html --build-app dist \
  --specialize-numeric --package-root /path/to/pinned/three.js
```

`buildApplication(entry, outDir, {specializeNumeric: true})` and
`bundleWithRollup(entry, {specializeNumeric: true})` use the same path. An options
object forwards `maxMemoryPages` and `maxIterations` to both generic and library
kernels. Without the numeric opt-in, the addon and base modules are unchanged.
The library report is nested at `numericSpecialization.libraryKernels.marchingCubes`
in both the returned build manifest and emitted `f3d-numeric-specialization.json`.
Library counts do not inflate the generic inferred-function counts. Direct
Rollup users must place `marchingCubesRollupPlugin()` before generic URL resolvers.

To isolate costs, add `--marching-cubes-kernels polygonize,fields,batch` to the
JavaScript CLI command above. Select any subset separated by commas, or use
`none` to keep the original addon while still specializing application code.
The top-level `marchingCubesKernels` build option accepts the same string.
Omitting it selects all three stages when numeric specialization is enabled.

- `polygonize` targets the mesh update before its public draw and upload work.
- `fields` targets the individual field methods, including reset and blur.
- `batch` handles eligible caller loops and their adjacent plane calls. If a
  guard fails, the caller invokes the original methods in order. Those methods
  can still use individual kernels when `fields` is enabled.

Check `requestedStages`, `compiledPolygonizers`, `compiledFieldKernels` and
`compiledBallLoops` in the library report. These counts describe the build.
Runtime calls and copied bytes are available through `marchingCubesDiagnostics`.
Compare completed frames on a reserved device before choosing a variant for
performance. Keep the renderer, controls and visual preset fixed.

The original methods, construction-time geometry and maxPolyCount closures,
field setup, exports and publication statements remain JavaScript.
Draw-range callbacks, attribute setters, warnings and exceptions execute outside
the native-attempt catch. Once the numerical outputs have been published, there
is no fallback replay. Native failure executes the entire original numerical
prefix once, including upstream's insufficient-capacity semantics.

## Ownership and execution

The verified base EventDispatcher and Color constructors register freshly
allocated identities in a compiler-owned WeakSet. Their pinned source modules
and the pinned `three.core.js` build are recognized. Color registration happens
before an overridden `set()` can return another object or Proxy. A proxy around a registered object is not
registered. Unknown receivers/materials are rejected without property probes;
known owners require own data fields and an own writable data `count`. Accessor
fields, unsupported shapes and borrowed receivers retain JavaScript. Materials
without an own data `flatShading` field also conservatively retain JavaScript.
This is an opt-in source transformation in a realm with trusted runtime
bootstrap, not a sandbox or admission of arbitrary caller-provided descriptors.

Each addon module has a lazy dispatch token. Native initialization happens only
on an admitted invocation, and a failed initialization is not retried every
frame. Changed WebAssembly bindings or memory-growth hooks retain JavaScript
without invoking replacement getters. Restoring platform bindings, capacity or
disjoint buffers permits later native calls. This addon path refuses aliased
writable storage, shared/resizable buffers, unsupported views, capacity failures,
memory limits and exhausted execution fuel before publication.

The ABI passes live edge and triangle tables, all three instance-private edge
lists, current field/cache/palette and output views, grid scalars and output flags.
When vertex colors are disabled and the palette and private edge-color list
have independent, fixed Float32 storage, the adapter keeps the palette on the
host. Wasm records the last pair of field indices for each of the twelve edges.
Before the source publication callbacks run, the adapter interpolates just
those final edge colors using the original Number arithmetic and Float32
stores. Earlier colors are unobservable in that update. Untouched edges retain
their values for later material switches and live lookup-table edits. This
removes one full palette transfer (12 bytes per grid point) and frees the same
amount of private memory for geometry. Colored meshes use the full palette.
It preserves native-to-JavaScript transitions and cross-instance cache isolation.
UV/color toggles and reinitialization use fresh views; no scene data is baked in.
Each kernel defaults to 2,048 Wasm pages (128 MiB) and 100 million loop-body entries.
Neither limit caps or truncates the retained application's computation.

## Field construction

The same application opt-in compiles `addBall`, `addPlaneX`, `addPlaneY`,
`addPlaneZ`, `blur` and `reset`. Their numerical source spans are lifted directly
from the independently hash-verified addon into the shared checked compiler.
The source's operations are not replaced with an algebraically similar formula.
Reset preserves the y/z normal-cache components; blur keeps the exact neighbor
order and progressively rounded scalar accumulator from upstream.

Reset normally clears the field, palette and each cached normal's X component
in place. Its Wasm alternative transfers the updated field and palette prefixes
back without first copying the values it will overwrite. The normal cache
travels in both directions there because two components per cell survive
reset. Blur reads its source snapshot and publishes only the overwritten
cubic-grid prefix. Edited strides that leave holes use the original loop.

Direct `addBall` calls use the integer bounds already computed in the original
method. On an ordinary grid with independent arrays, only the contiguous span
from the first possible cell through the last and the corresponding RGB triples
cross the Wasm boundary. Coordinates stay global. The original array contents
fill gaps between rows and slices. A direct `addPlaneZ` uses the prefix of
the field reached by its captured distance. These methods publish on each
return, including when an application callback prevents batching.

Color conversion, scalar setup, and blur's `field.slice()` execute once in the
original method before the native attempt. A refused attempt resumes at the
original loop, not the method entry. Color/owner accessors, proxy Colors,
coercible non-numeric arguments, aliases, short views and changed `Math.sqrt`
retain source execution without speculative property callbacks. Genuine Color
instances (including default, array, CSS and hex conversions) provide guarded
own numeric channels. Partial writes and exceptions from retained JavaScript
remain observable exactly as in the original method.

Each field method has an independent lazy, reusable kernel per addon module.
Initialization failure is cached; shape, alias, memory and fuel refusals permit
later recovery. Calls remain synchronous, publishing current field/palette/cache
storage before returning; no field operation uploads geometry or resets `count`.
The application report exposes `compiledFieldKernels` and source spans. Runtime
`marchingCubesDiagnostics(effect).fieldKernels[method]` separates per-instance
native/fallback calls from the existing polygonizer counters. No public Three.js
exports or function wrappers are added, and source-tree imports and split chunks
use the same compiler-owned ownership registry.

## Closed ball loops

The same opt-in can batch a closed application loop of `addBall` calls into one
Wasm field transaction. Scalar preparation preserves the source expressions and
native Math calls; the original loop remains available when its assumptions no
longer hold. Both the pinned package core and source-module `Color` imports can
use this path, including ordinary re-exports of the genuine color-management
object. Default colors and witnessed Color palettes keep their numeric values,
public arrays and synchronous publication behavior.

The batch copies the union of the balls' Z slices. When the full field,
palette and argument records exceed the configured heap, it also bounds the
first and last slice by the rows and columns the loop can reach. Planes extend
only the field span. An oversized batch returns to the original sequence of
public calls before any field or color changes are visible.

The compiler records the pinned `ColorManagement` object at its literal
allocation and checks the actual live imported binding before each batch. Color
registration defers that import read until invocation, preserving legal module
initialization cycles. Modified dependency source, changed conversion methods,
accessors and proxy replacements retain the original loop. Unknown dependency
identities are rejected before property inspection, so a Proxy receives no
extra speculative traps. Restoring an admitted binding or method permits later
native calls again.

`marching_cubes_source_colors.test.mjs` builds and relocates actual source-module
bundles, comparing their real Wasm output with unspecialized pinned modules. It
covers default/palette loops, conversion observers and recovery, re-exports,
module cycles, modified source, proxies and changing live bindings. These are
execution and equivalence checks, not a measured speedup claim.

## Validation scope

Run `node --test tools/ingest/marching_cubes_adapter.test.mjs` after installing
`tools/package-lock.json`. The adapter suite executes the shared Wasm compiler
against an explicitly source-shaped fixture and synthetic topology tables. It
checks publication, callback/exception ordering, reentrancy, table edits,
private-state isolation, guards, rollback, recovery and fuel forwarding. Its
explicit fixture hashes are test anchors, not upstream-conformance evidence.

`marching_cubes_numeric.test.mjs` separately checks the actual pinned upstream
numerics (see `MARCHING_CUBES.md`). `marching_cubes_bundle.test.mjs` additionally builds and executes the unmodified
pinned addon and Three.js core through the real Rollup/application/CLI path,
compares all 256 cube cases in eight output modes, exercises real materials,
callbacks and fallback recovery, and checks HTML packing and report consistency.
`marching_cubes_fields.test.mjs` checks source-lifted field loops across six
resolutions, nonfinite data and rollback. The full-addon suite also verifies
actual native field calls, Color variants, accessor/proxy/coercion traces,
one-time blur copies, field budgets, source-tree imports and dynamic chunks.
The integration workflow runs all four suites with locked dependencies and
the exact upstream checkout; it does not substitute host doubles for build tests.
The plugin report and runtime diagnostics distinguish compiled source, actual
Wasm calls and fallback calls. A compiled addon is not a measured acceleration
claim. Full H2 browser/material/control and performance gates remain open.

## Source-library normal generation

The numeric opt-in derives `BufferGeometry.computeVertexNormals` and
`normalizeNormals` from the pinned geometry, Vector3 and BufferAttribute bodies.
The kernels handle contiguous and native interleaved records through checked
stride and offset arguments. Source arithmetic, indexed scatter order and
every typed store retain their original boundaries.

When normal generation is reachable only through construction of polyhedra
or extrusions, the application build selects two variants for the nonindexed
Float32 geometry produced by r186. A direct normal method or diagnostic
adapter request anywhere in the graph retains the full storage selection.
Unmatched storage and changed accessors still run the original method body.

Direct source imports and the pinned package core both register exact
InterleavedBufferAttribute methods and the source count getter, with witnessed
InterleavedBuffer data. Separate streams, shared position/normal records and
shifted same-type views retain backing identities and untouched channels.
Overlapping same-type views share the existing ordered Wasm scratch transaction,
so later reads observe earlier writes just as in source. Each view keeps its
own bounds; mixed-type writable overlap retains JavaScript.

The original normal allocation/reset prefix, normalization call and final
`needsUpdate` setter stay in place. This preserves source behavior even when
resetting normals overlaps position channels. Normalization also materializes
the module scratch vector's final unrounded Number components. Custom methods,
count/data accessors, proxies, normalized or unsupported storage, unavailable
Wasm and budget failures keep the original source path without partial native
publication. `geometryNormalsDiagnostics` distinguishes actual Wasm and fallback
calls; `numericSpecialization.libraryKernels.geometryNormals` reports compilation.

The complete normal and attribute-transform suites pass 30 checks, including
source/package execution, repeated deformations, shared and shifted views,
mixed-type fallback, untouched bytes, version changes and scratch observations.
This is a copying baseline; browser and measured speedup claims remain open.

## Source-library attribute transforms

The same numeric opt-in also derives `BufferAttribute.applyMatrix4`,
`applyMatrix3`, `applyNormalMatrix` and `transformDirection` from the exact r186
BufferAttribute and Vector3 bodies. Ordinary `BufferGeometry.applyMatrix4`
therefore reaches native bulk position and normal transforms through its
original public methods. Source-tree imports and the pinned core package share
this path. `numericSpecialization.libraryKernels.geometryTransforms` reports
the compiled methods separately from MarchingCubes and generic numeric loops.

Geometry calls to `rotateX`, `rotateY`, `rotateZ`, `translate`, `scale` or
`lookAt` also reach `applyMatrix4` internally. For a recognized Three.js
geometry construction or a `.geometry` receiver, these calls alone select
12 variants covering positions, normals and tangents in contiguous and
interleaved Float32 and Float64 storage. Other storage keeps the source
loop. Direct requests elsewhere in the graph still select the full family.
The pinned vector operations in OrbitControls, FirstPersonControls, DragControls,
TrackballControls and PointerLockControls do not select attribute kernels.
Edited controls go through ordinary discovery.

The same path also derives `InterleavedBufferAttribute.applyMatrix4`,
`applyNormalMatrix` and `transformDirection` from their pinned method bodies.
Interleaved positions, normals and four-component tangents, including ordinary
GLTFLoader `byteStride` geometry, keep their original shared backing array.
Only the source XYZ stores change; tangent W, UVs, other channels and typed-view
prefixes/tails retain their exact bytes. The original geometry algorithm still
requests uploads between position, normal and tangent transforms, preserving
the shared buffer's version increments and any `needsUpdate` observations.

The admitted profile is a genuine source-created BufferAttribute, its ordinary
typed subclasses, or InterleavedBufferAttribute backed by a witnessed
InterleavedBuffer. Fixed Float32/Float64 and signed/unsigned 8-, 16- and 32-bit
integer storage, including Uint8ClampedArray, are supported. At least three
components are required; contiguous `applyMatrix3` retains its exact three-component
branch. Four-component tangents keep their original W channel.
Normalized attributes derive both decoding and encoding from the exact resolved
MathUtils source, preserving signed minimum clamping, `Math.round` and every
integer or clamped typed store. Separate variants leave unnormalized transforms
independent of unused normalization intrinsics. Normalized Float64 retains the
source error; changed helper sources, constructor observations and replaced
normalization intrinsics retain source execution.
Matrices must be witnessed Matrix3/Matrix4 objects with ordinary numeric elements. The
compiler retains source expression order, perspective division, normalization,
every typed store and the original private scratch vector's final unrounded
values. Methods, attribute/array identities, synchronous return values,
`needsUpdate` behavior and geometry bounds remain source-owned. Shared,
resizable, detached, subclassed or unsupported storage, custom accessors and
methods, proxies, modified source and failed memory/work budgets retain the
original loop before any native result is published. Interleaved count/data
accessors and proxies keep their original reads and partial effects; the guard
never invokes a user getter speculatively. Two-component matrix transforms
remain on their ordinary JavaScript path.

An attribute larger than the Wasm heap can run in complete record windows.
Only this path allocates a private host copy the size of the attribute view.
It publishes the copy after the last window succeeds. A late failure leaves
the original bytes intact for the source loop. The iteration limit applies
to the entire transform, and the source still owns each upload request.

Run `node tools/ingest/geometry_transforms.test.mjs` for actual emitted Wasm
differentials against pinned r186, including normal/position composition through
BufferGeometry, scratch-vector observations, conservative callbacks and bounded
execution failure, plus shared interleaved streams and a complete GLTFLoader
application build. This remains a copying baseline with no measured speedup.

## Source-library tangent generation

The numeric opt-in also lowers `BufferGeometry.computeTangents` from the pinned
geometry, Vector2, Vector3 and BufferAttribute bodies. Both source group passes,
triangle accumulation, Gram–Schmidt orthogonalization and handedness execute in
one import-free Wasm invocation. Float64 scratch preserves the source's Number
accumulators; each tangent store keeps its original Float32/Float64 rounding.
All combinations of Float32/Float64 position, normal, UV and tangent attributes
with Uint16/Uint32 indices are supported, including typed subviews and repeated
or overlapping groups created through the source `addGroup` method.

Source validation, tangent allocation/replacement, `setAttribute` callbacks and
the final `_transformed` assignment retain their positions. The public attribute
and array identities stay unchanged. Witnessed group arrays and objects,
unchanged vector/attribute methods, native `isFinite`/`Math.sqrt`, fixed buffers,
non-overlapping writable storage and valid group bounds authorize the numeric
block. Unknown or observable objects, normalized/interleaved attributes, invalid
bounds, NaN results and exhausted budgets resume the original block before any
tangent bytes are published. NaN results use the source to preserve its payload
bits. This remains a copying baseline without a measured acceleration claim.

`numericSpecialization.libraryKernels.geometryTangents` reports source-derived
compilation; `geometryTangentsDiagnostics` records actual native calls and
fallbacks. `geometry_tangents.test.mjs` compares emitted source-tree and package
builds against the pinned implementation, including storage rounding, groups,
allocation/callback order, proxies, constructor observations and failure rollback.
