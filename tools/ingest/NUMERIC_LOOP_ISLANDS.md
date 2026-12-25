# Numeric islands inside live application code

The application specializer can compile closed numeric loops **where they are
written**: inside callbacks, closures, class/object methods, and retained async
or generator functions. Authors do not need to extract a top-level function or
annotate a typed-array ABI. Existing whole-function specialization keeps priority.

```bash
node tools/ingest/cli.mjs \
  --entry ./src/main.mjs \
  --build-app ./dist/compiled \
  --specialize-numeric
```

The output directory must be fresh. The same behavior is enabled by
`buildApplication(entry, outDir, { specializeNumeric: true })` and
`bundleWithRollup(entry, { specializeNumeric: true })`.

For example, the two adjacent loops below form one native island. Property
access, the upload request, the callback, and the enclosing function stay in JS:

```js
export function createUpdater(attribute, velocity, onFrame) {
  let frames = 0;
  return function frame(dt) {
    const positions = attribute.array;
    let squaredLength = 0;
    for (let i = 0; i < positions.length; i++) {
      positions[i] += velocity[i] * dt;
    }
    for (let i = 0; i < positions.length; i++) {
      squaredLength += positions[i] * positions[i];
    }
    attribute.needsUpdate = true;
    onFrame(++frames, squaredLength);
    return attribute;
  };
}
```

## Execution boundary

`for`, `while` and `do/while` may have nested numeric control, including local
`break` and `continue`. Contiguous closed loops share one Wasm call and private
array transaction. A host call, intervening declaration or other statement is a
boundary: it is not moved, suppressed or included by an optimistic purity guess.
When a larger region cannot be compiled, individually closed inner loops remain
eligible. This is source-ordered multi-pass execution, not loop reordering.

Captures are read afresh at each original loop boundary, including new closure
instances, rebound arrays, changed scalar inputs and the current lexical `Math`.
Only declarative binding reads qualify; a property access inside the loop is not
assumed pure. Ordinary property reads outside the island remain in their original
location, as in the `attribute.array` example.

Read-only Boolean flags used by an admitted loop can also cross this boundary.
Source-derived flag profiles retain strict Boolean/Number distinctions and
refresh closure or module bindings on every call. These families recheck their
input snapshot around native preparation. Mixed mutable Number/Boolean state
keeps one private output buffer during those checks, so a host hook cannot
replace it or publish stale scalar values. Unemitted type combinations retain
the original loop.

Array type, shape, backing-storage, alias and intrinsic guards run on every
invocation. The existing native runtime keeps source-order writes and each
storage conversion, including f32 rounding and integer wrapping/clamping.
Same-type overlapping views share the staged storage; unsupported overlaps and
ordinary/coercing arrays use the original JS. Integer allocation hints only
choose additional ahead-of-time variants; they do not replace runtime guards.

Counters and reductions can update outer `let`, `var`, parameter and catch
bindings. The compiler uses private f64 scalar storage and publishes back to the
actual lexical bindings only after native success. Scalar values are not narrowed
to f32 when geometry is f32. Const/import/self-name outputs and scalar type
changes outside the numeric compiler's contract remain in JS. A nonnumeric
initial scalar retains the original code without an extra coercion, unless a
guaranteed initializer overwrites that value before any use.

Ordinary `for (var i = 0; i < positions.length; i++)` loops can publish their
function-scoped index, including its zero-trip value and its value after `break`.
Multiple declarators, redeclarations and adjacent loops keep initializer order.
The original `var` declarations remain in the fallback, preserving their hoisting
and the binding selected by the source, including a shadowing catch parameter.
Declarations without an initializer leave the current value alone.

An unconditional `for` initializer may establish a scalar without needing its
previous value, so a hoisted `undefined` index does not force every first call
into JS. The same proof applies to an existing `let` or parameter binding. The
generated capture still reads the binding to detect its temporal dead zone; it
discards only the previous value, without coercion or property access. The native
initializer performs the actual assignment in source order. Earlier reads in a
fused region, nested/conditional writes and uninitialized declarations keep the
ordinary numeric-state guards. In particular, a nested loop that may never run
cannot replace an untouched `undefined` scalar with a numeric result.

The original statements remain in place as fallback. A missing Wasm host, early
ESM-cycle call, unavailable capture, guard miss, bounds trap or native iteration
budget failure publishes no native outputs before running those statements.
Earlier callback effects are **not replayed**. Exceptions after publication are
not caught and converted into a second execution. A zero-trip loop does not gain
an observable exception from an otherwise unobserved TDZ capture.

The transformation adds no scheduler, host yield, frame loop, GPU initialization
or runtime source compilation. Wasm is instantiated lazily and reused per emitted
island/type variant. Async/generator suspension outside an island stays outside;
escaping returns, suspension inside a candidate, effectful calls, unresolved
globals, `var` body declarations, destructured `var` headers and
`for (var value of ...)` bindings refuse that candidate.

## Options and inspection

Application specialization remains opt-in. Use
`specializeNumeric: { loopIslands: false }` to keep only existing function-call
specialization. Explicit legacy `crossModule: false` also leaves islands disabled
unless `loopIslands: true` is supplied independently. The direct
`specializeNumericModule(source, { loopIslands: true })` API opts into islands;
its default remains unchanged.

`maxKernels` is shared with whole-function kernels within each source unit.
`maxMemoryPages` limits each native arena. `maxIterations` is shared across all
loops in one native attempt; exhaustion falls back, it does not truncate the
application. These are not a whole-process memory budget or a termination
guarantee for the original JS fallback. Variant families are bounded at one
primary and at most sixteen alternatives.

`f3d-numeric-specialization.json` includes `compiledLoopIslands`, original unit
spans, captures, scalar outputs, loop counts, retained reasons and variant sizes.
`outputOnlyScalars` identifies the bindings whose incoming values are proved
irrelevant; their initialization is still checked. A `LoopSequence` record
identifies a fused region. For linked builds, source
coordinates refer to the rendered chunk before specialization/hash substitution.
Separately requested Rollup source maps preserve the original JavaScript loop
inside its guarded fallback, including scalar-publication loops. Runtime assets remain content-addressed and movable
with the emitted package; actual runtime imports appear in Rollup metadata.

## Verification and limits

### Source-shaped Euler updates

The same application opt-in also recognizes an ordinary forward child loop
whose body selects one object, reads its per-object Euler input and updates its
rotation. This separate source-pinned library path uses constructor allocation
witnesses and exact method/callback identities; arbitrary property access is
still outside the generic numeric island's contract.

```js
export function rotate(root, count) {
  for (let i = 0; i < count; i++) {
    const object = root.children[i];
    const speed = object.userData.angularVelocity;
    object.rotation.set(
      object.rotation.x + speed.x,
      object.rotation.y + speed.y,
      object.rotation.z + speed.z
    );
  }
}
```

The unchanged first update loop in the pinned H1 application has this shape.
Names and source filenames do not select the implementation. Component
`+`, `-`, `*` and `/` expressions can use different source axes. Scalar counts,
the current child-array length, and own numeric control fields on witnessed
literal objects are guarded at each invocation. The initial domain requires
the pinned built core or its verified source-module graph and ordinary child
arrays. Three-argument `Euler.set` updates can read velocities through witnessed
data objects such as the original `Object3D.userData`.

Loops over `group.children.length` can also increment or decrement distinct
rotation axes by numeric literals, as in the TAA, SSAA and clearcoat examples.
With the original setters and callback, each write replaces all four quaternion
components before anything can read them. The kernel computes the final
quaternion once and publishes only the changed angles. Repeated axes or
intervening observations keep the source loop. A replaced setter or callback
resumes the source at the first unpublished child, preserving each notification.

The caustics and volume caustics examples use `for (const mesh of gltf.children)`.
This form also accepts witnessed lists with the standard array prototype,
iterator and `next`. A custom iterator, Proxy or replaced iterator method keeps
the source traversal. If a later batch fails its guards, the source loop skips
only the already committed, ordinary data rows. It observes live length changes,
index getters and iterator closing on exceptions in the remaining rows.

Each batch computes Euler results and the pinned `Quaternion.setFromEuler`
arithmetic for all six rotation orders. The kernel calls the original JavaScript
engine's guarded native `Math.cos` and `Math.sin` in source order. Each row's
three angles, three velocity terms and order occupy 56 bytes. The kernel reuses
the same cells to return the three Euler and four quaternion components. The
pinned 4,000-mesh loop fits four 64-KiB Wasm pages with this layout.
The public Euler and Quaternion objects keep identity and remain authoritative
between calls. This is a copying transaction, not persistent packed ownership or
a measured performance result.

Larger counts run in successive batches within the configured Wasm memory limit.
Each completed batch publishes before the next reads its live inputs, so later
rows see earlier updates. Within a batch, duplicate targets, speed/output aliases,
changed methods, callbacks, getters, proxies, or nonwritable cells keep that
batch in JavaScript. A failed guard or native call resumes the original loop at
the first unpublished index. Callbacks can change its remaining bound or throw
with the preceding source effects visible. The report's
`libraryKernels.eulerUpdates` records source spans, operations, retained trig and
the original-loop fallback.

`node tools/ingest/euler_update.test.mjs` checks the unchanged 4,000-object H1
loop, other variable names and expressions, all six rotation orders, identity,
live inputs, aliases, observable guards, reentry and partial failures against
the pinned source. It does not establish complete H1 application or hardware
performance closure.

Source imports such as `three/src/core/Object3D.js` use the same transaction.
The compiler verifies the original Object3D, Euler and Quaternion modules and
derives quaternion arithmetic from Object3D's resolved dependency. Each numeric
class witnesses its own allocations; the owner binds its actual imported class
identities without inspecting unknown constructors. Mixed output-owner families,
changed modules or replacement dependencies retain the original loop. The source
suite, `euler_update_source.test.mjs`, covers native execution, public identities,
all rotation orders, mutable inputs, alias/callback fallback, bounded execution,
and relocated production builds with and without Wasm.

### Source-shaped instance-matrix updates

The same build option now extracts the second H1 dynamic loop as one Wasm
transaction, including source-shaped loops with different variable names:

```js
for (let i = 0; i < mesh.count; i++) {
  rotation.makeRotationFromEuler(speeds[i]);
  mesh.getMatrixAt(i, temporary);
  temporary.multiply(rotation);
  mesh.setMatrixAt(i, temporary);
}
mesh.instanceMatrix.needsUpdate = true;
```

The compiler derives rotation and multiplication arithmetic from the pinned
`Matrix4` source. All six Euler orders and `premultiply` are covered. A private
numeric workspace reuses a resident row's rotation matrix when its three live
angles and order match, including signed-zero checks. Changed rows compute native JavaScript
`cos` and `sin` in source order. Every row multiplies the current public instance
matrix in Wasm. Instance stores retain Float32 or Float64 conversion,
while both public scratch matrices retain their full-precision final values and
array identities. The upload request remains at its original source boundary.
Each 208-byte row contains 16 instance entries, nine variable rotation coefficients
and an order flag. Changed rows stage their six trigonometric inputs in the
coefficient cells. The seven constant matrix entries come from the pinned source
and are restored when the final public rotation matrix is published. Two 64-KiB
Wasm pages hold up to 630 rows.

The r186 `webgl_buffergeometry_instancing_interleaved` example computes one
matrix before the loop and applies it to every instance:

```js
for (let i = 0, il = instances; i < il; i++) {
  mesh.getMatrixAt(i, currentM);
  currentM.multiply(tmpM);
  mesh.setMatrixAt(i, currentM);
}
mesh.instanceMatrix.needsUpdate = true;
```

This form also accepts `premultiply`. The limit can be a local binding or
`mesh.count`, read directly or cached in the loop initializer. The shared
matrix stays read-only. All 16 entries, including translation and projective
terms, occupy 128 bytes once, plus 128 bytes per instance. Two Wasm pages
hold 1,023 rows. The source still requests the upload and updates bounds.

Larger loops reuse the Wasm rows in source order. The 5,000-instance example
takes five calls with two pages. Both layouts stage split results in a private
host array of the destination type, then publish once. The last scratch values
come from the final double-precision row. Split Euler batches recompute rotations
because successive windows overwrite the same coefficients. The iteration
budget covers the whole loop. Diagnostics count successful Wasm calls even
when a later guard refuses publication, and count only published instances.

The WebGL and WebGPU `mesh_batch` loops read a different matrix and instance
ID for each row. With the pinned built core, the compiler pairs each live
texture matrix with its full multiplier in a 256-byte row. It checks that the
IDs are distinct, active and in range before publishing. A repeated ID must
read the earlier write, so it keeps the original loop. The guarded path calls
the original `BatchedMesh.setMatrixAt` for every result in order, preserving
both texture version counters. Split batches stage full-precision results for
that setter. Unverified class graphs and changed accessors stay in JavaScript.

Constructor and literal-array allocation witnesses precede descriptor-only
guards for methods, Euler accessors, counts, indexed inputs and writable output
cells. Changed methods, proxies/getters, shared, resizable or immutable buffers, scratch
aliases, unknown arrays and unsupported values retain the complete original
loop before any native publication. Lazy initialization rechecks inputs, and a
failed native budget publishes no speculative changes before source fallback.
This preserves callback reentry and source partial failures without replaying an
already committed update.

`libraryKernels.instancedMatrixUpdates` reports source spans and the copying
ownership route. `node tools/ingest/instanced_matrix_update.test.mjs` compares the
unchanged H1 loop and renamed structural variants against retained source,
including observable scratch state and zero per-instance multiply dispatches on
the admitted path. This is implementation evidence, not a measured speedup or
closure of every instanced animation pattern.

Source imports such as `three/src/objects/InstancedMesh.js` use this same
transaction when the mesh module and its resolved Matrix4 dependency are pinned.
The mesh binds its actual imported Matrix4 through a class identity witness;
replacement constructors are never inspected to infer compatibility. The existing
non-derived EventDispatcher allocation witness also rejects Proxy objects returned
by changed superclasses. Mixed source/built scratch matrices, changed numeric
dependencies and unknown attribute allocations retain the original loop. The
`instanced_matrix_update_source.test.mjs` suite covers real Wasm execution, source
fallback effects and relocated production builds with and without Wasm.

```bash
node --test tools/ingest/numeric_loop*.test.mjs
```

The five suites cover native dispatch, source transformation, actual application
builds/CLI/dynamic chunks, multi-pass fusion, and scalar-state publication. They
compare executed native Wasm against original JS and count native calls; they do
not claim browser rendering, full Three.js equivalence or measured acceleration.
No GPU timings or physical-device benchmark is provided by this feature.

This is a restricted numerical transformation, not a general JS-to-Wasm compiler.
It does not preserve original function-source strings: applications that observe
source text need an appropriate build contract or the specialization opt-out,
as with other source-changing bundler transforms. Full application compatibility
and the renderer/performance release gates remain separate requirements.

### Source-derived normals for quantized geometry

The same `--specialize-numeric` build option compiles the pinned
`BufferGeometry.computeVertexNormals()` loops for contiguous or interleaved
Float32/Float64 positions and signed/unsigned 8-, 16- and 32-bit positions,
including Uint8Clamped storage and the pinned typed attribute subclasses.
Normalized integer inputs use the actual `MathUtils.denormalize` division and
signed minimum clamp before the original f64 cross products. Normalized Float32
keeps its identity conversion; normalized Float64 retains the source exception.

Normal outputs remain Float32/Float64, with the original typed-store boundaries
and separate source-derived `normalizeNormals()` pass. Public arrays, objects,
strides, offsets, callbacks and upload requests keep their source behavior.
The normalized flag is rechecked each call. Modified helper inputs, constructor
or accessor hooks, mixed-type overlap and failed execution budgets resume the
original source loop without partial Wasm publication. Source and built-core
imports share this implementation. `geometry_normals.test.mjs` compares actual
Wasm execution with pinned Three.js, including integer extrema, aliasing,
observable fallback and emitted applications. This is not a measured speedup.

### Source-derived tangent generation

The same `--specialize-numeric` build option compiles the pinned
`BufferGeometry.computeTangents()` algorithm to one synchronous Wasm transaction.
Position, normal, UV and tangent attributes may independently use contiguous or
interleaved Float32/Float64 storage, with ordinary Uint16/Uint32 indices. Source
and built-core imports share the same 32 typed variants. Record strides and
offsets are runtime inputs, so interleaving adds no variant combinations.

The kernel retains the source's two group passes, accumulation order,
Gram–Schmidt orthogonalization, handedness and typed-store rounding. Disjoint
attribute lanes may share one interleaved buffer; private output staging keeps
neighboring values and their exact bytes, including NaN payloads. Public arrays,
attributes and backing buffers keep identity. Attribute allocation, source
errors and the final geometry flag remain in JavaScript at their original
positions; the operation does not request a GPU upload.

True output/input overlap, uncertain shared layouts, normalized or custom
attributes, getters, proxies, modified methods and exhausted budgets retain the
original algorithm before any native output is published. Full byte extents
govern overlap and memory checks. The focused tests execute actual generated
Wasm and compare complete buffers with the unchanged pinned implementation:

```bash
node --max-old-space-size=256 --test --test-concurrency=1 \
  tools/ingest/geometry_tangents.test.mjs \
  tools/ingest/geometry_tangents_interleaved.test.mjs
```

This preserves the existing tangent algorithm; it does not substitute
MikkTSpace, establish rendered parity or claim a measured speedup.
