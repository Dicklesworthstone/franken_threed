# Compute-authored vertex and instance streams

The new WebGPU renderer can bind a compute-produced `StorageBufferAttribute`
straight into ordinary `BufferGeometry` vertex inputs. Its existing geometry
path lets `InstancedMesh` use `StorageInstancedBufferAttribute` for
`instanceMatrix` and `instanceColor`.
Compute and drawing share the same GPU allocation; there is no intermediate
copy, readback, CPU shadow, or geometry-side re-upload of these streams.
This is general WebGPU execution with retained source TSL preparation, not a
Rust specialization or a measured speedup.

```js
const position = new THREE.StorageBufferAttribute(initialPositions, 3);
const positions = storage(position, 'vec3', position.count);
const delta = uniform(0.01);
const update = Fn(() => {
  positions.element(instanceIndex).x.addAssign(delta);
})().compute(position.count);

await renderer.init();
await renderer.compileComputeAsync(update); // Publishes storage; no dispatch.
geometry.setAttribute('position', position);
mesh.frustumCulled = false;                  // Or provide conservative bounds.
await renderer.compileAsync(scene, camera);

renderer.compute(update);
renderer.render(scene, camera);             // Same queue and same GPU buffer.
```

Supported ordinary streams are Float32 position, normal, tangent, UV channels,
and RGB/RGBA color; existing CPU-authored indices and other CPU streams can
coexist with them. Padded `vec3` position/normal arrays use a 16-byte stride but
feed three components to the vertex shader. Instance matrices expose four
columns at a 64-byte stride; padded instance RGB uses xyz at a 16-byte stride.
Program-reflected Float32 attributes also borrow their storage at the declared
shader locations, with instance divisor one.

## Important boundaries

Compute or `compileComputeAsync` must upload an attribute on the drawing device
before its first geometry use. After setting a shared attribute's `needsUpdate`,
submit it through compute/precompilation before drawing. Geometry never consumes
that pending upload itself. Unversioned CPU edits do not change resident values.
GPU simulation does not update CPU arrays, bounds, raycasting data or export
results. Supply conservative bounds or disable source frustum culling.

Compute owns and charges the buffer. Geometry disposal only releases its borrow;
compute disposal/device loss revokes every associated borrow. Buffer replacement
requires geometry update before reuse and advances its native-buffer generation.
A source attribute cannot have two different compute owners on one borrowed
device: that ambiguous case fails explicitly instead of mixing renderer state.

Compute-authored indices, integer vertex fetch and repeated instance divisors
must not be inferred from Float32 vertex-buffer support. Shader storage reads
through authored node-material slots use the separate profile below.

## Geometry computation with morph animation

Lazy `geometryNode` functions and custom compute-node setup can compose with
ordinary position/normal morph targets on meshes, skinned meshes and instanced
meshes. The generated vertex streams retain the compute allocation while the
pinned source morph implementation owns its target atlas, influence uniforms
and per-instance weight texture. Use the source-deformed `positionLocal` in an
authored position expression when that expression must preserve morphing and
skinning.

Queued draws retain their accepted morph weights and generated buffers. Weight
changes do not reconstruct the geometry graph; source material keys and disposal
control reconstruction. Geometry setup uses the same source construction and
storage owners across the combinations described below.

`three_renderer_geometry_compute.test.mjs` compares graphics and compute WGSL
with the pinned source, exercises queued ordinary and per-instance weights, and
checks target invalidation and disposal. Its recording device verifies command
ordering and resource contents; it does not establish browser pixel parity or
hardware performance.

## Transparent generated geometry

Lazy `geometryNode` functions and custom compute setup can also construct
transparent Basic, Standard and Physical node materials. Two-sided materials
keep the source back-face/front-face passes, independent draw bindings and
queued opacity values. `forceSinglePass` retains its ordinary source behavior.

Construction follows the source render-object lifetime: a cold two-sided render
can construct each side separately, while `compileAsync` builds after the
material's `DoubleSide` state has been restored. Subsequent rendering preserves
those constructed graphs. Compute updates keep their source FRAME or OBJECT
frequency. Each pass borrows its source-selected generated storage allocation.
The geometry-compute regressions compare source shader construction and callback
traces, captured uniforms, vertex selection and submitted buffer identities.

## Clipping and renderer contexts

Geometry setup also composes with `ClippingGroup` and renderer `ContextNode`
graphs. Nested union/intersection clipping keeps the source group identity,
plane projection, cache invalidation and captured uniforms. Plane edits made
inside a compute callback affect later projection; they do not overwrite the
planes already selected for that draw.

Renderer context hooks for output, AO/GI, UV/LOD and high-precision matrices
retain the source root identity/version and construction lifetime. Context
replacement can select a new graph while earlier queued work keeps its accepted
uniforms and compute allocation.

The context and clipping source suites include custom/lazy geometry cases plus
native scene-pass captures that dispatch compute before drawing, preserve
per-render context and plane values, and release the accepted captures.

## Material contexts and authored lighting

Basic, Standard and Physical node materials with custom or lazy geometry setup
can also use material-local `contextNode` hooks and explicit `lightsNode`
graphs. Material contexts take precedence over renderer contexts, including
nested UV/LOD selection, AO/GI and output transforms. Explicit lighting retains
its source light and contributor identities, independent of scene membership,
visibility/layers or the ordinary scene/material lighting enable flags.

The source material cache controls reconstruction. Unversioned context or light
replacement keeps a warm render object's previously selected graph. Material
invalidation rechecks the source graph key; changing only a hook closure does
not change that key even if the same context's version advances. Replace the
context node, change an application cache key, or dispose the material when a
different construction is required, following the pinned renderer's behavior.
Live uniform values continue to update without rerunning geometry setup.

AO/GI construction hooks can replace the explicit light graph before the source
material selects it. The native owner validates the actual constructed lighting
context. Later before/current node callbacks retain the current draw's chosen
context and lights while their material edits affect subsequent construction.
Queued compute and draws keep their accepted uniforms and share the same storage
allocation; later CPU edits cannot rewrite those accepted packets.

The context suite compares source shaders, builder reuse, disposal, uniform
bytes and callback transitions. Geometry-renderer tests also cover cold and
precompiled paths with actual recorded compute and graphics submissions. These
checks do not establish rasterized pixel parity or a measured performance gain.

## Physical transmission on generated geometry

Physical transmission and dispersion can combine with custom or lazy geometry
compute. Generated positions keep their compute allocation while the existing
framebuffer-copy owner supplies the source scene-color snapshots and mipmaps.
Queued draws retain each accepted target extent, material value and compute
uniform even when application values change before submission.

Precompiled two-sided glass keeps the source shader's construction side and
framebuffer selection. Both later raster sides can therefore share the retained
front snapshot, whereas a cold render constructs its back and front variants
separately. Temporary raster-side changes do not invalidate the selected graph;
material-version changes and transmission/dispersion graph checks still apply.
The same correction covers ordinary Physical and Physical node materials.

The transmission renderer tests compare exact source shaders, construction and
copy counts, generated-buffer identities, queued bytes and capture cleanup.

## Generated geometry and shadows

Custom and lazy geometry setup can receive and cast Basic, PCF and VSM shadows.
The source update order determines when geometry compute runs relative to each
shadow pass. Shadow override materials inherit the authored position expression
and read the existing storage allocation; they do not inherit `geometryNode` or
dispatch the simulation again. VSM keeps its source vertical and horizontal
filter passes.

If an earlier receiver triggers a shadow before a later object's geometry
update, that shadow sees the preceding generated positions. The visible draw
then sees the later compute result. Precompilation preserves source compute
initialization and updates while suppressing shadow rendering. Queued map
resizes retain their accepted texture generations.

A cold shadow can construct before a named generated attribute exists. In that
case the source's missing-attribute fallback remains cached until source
invalidation; adding an unused attribute later does not replace the shader.
The original material also owns its shadow override's lifetime. Disposing it
releases the associated shadow program, so a rebuilt lazy geometry graph can
provide its new storage to both shadow and visible draws. Geometry disposal
retains the separate source construction and compute ownership rules.

The geometry-shadow suite compares source main, override, compute and VSM
shaders, source callback/submission order, queued generated bytes and shadow
map generations. These are recording-device checks rather than rasterized
shadow-image comparisons.

## Grouped compute submission and callback ordering

`renderer.compute([first, second])` records one compute pass and submits it once,
after all kernels' update callbacks have run, matching pinned Three.js r186.
Each dispatch retains the pipeline, binding identities and direct workgroup
counts selected for that kernel. Shared GPU buffer contents remain live until
execution. GPU writes from an earlier dispatch remain visible to later dispatches
in the same group.

Host uploads occur during binding updates, before the containing group submits.
If a later kernel uploads a new version of a shared storage buffer, that upload
becomes the group's starting state, before any of its dispatches execute. For
example, starting at zero, encoding an increment, uploading ten in the second kernel's
update callback and encoding another increment produces twelve. A uniform block
reused by both kernels likewise exposes its final upload to both dispatches;
distinct binding identities retain distinct uploads even if their CPU arrays
alias. Queued calls still capture accepted host payloads, so later unrequested
CPU edits cannot change those uploads.

An after-update callback runs while the parent group is unsubmitted. A readback
started there copies the resident values before the parent kernels execute.
A nested `renderer.compute(...)` with a distinct node or group identity submits
its own group before the parent; the outer frame's render ID is restored when
that nested callback returns. A callback exception abandons all parent
dispatches while preserving accepted
queue writes, readbacks and nested submissions. A deferred upload or encoding
failure also prevents partial parent submission. Captured buffers and texture
leases remain retained until all accepted group operations settle.

Storage-texture mipmaps follow the same source binding-update boundary.
An auto-updating storage binding marks pending mip work; a later auto-updating
sampled binding consumes that intent. Its mip generation submits independently
before an unfinished compute group. A writer and sampler in the same group
therefore do not imply a mip refresh between their dispatches. A writer-only
group leaves its intent for a later sampled compute or graphics binding.
Sampler-only bindings neither mark nor consume this state. Explicit texture
copies and native write callbacks retain their separate completed-write path.

The recording regressions exercise public compute calls, shared uniforms,
callback failures, nested compute, readbacks and queued cancellation. Texture
ordering tests also compare the actual pinned `Bindings._update` implementation.
These checks establish command and upload ordering; they do not execute WGSL or
establish browser pixel parity or a performance gain.

## Geometry-triggered compute with shared storage textures

A `material.geometryNode` kernel can update a GPU-authored storage texture that
an earlier native draw in the same pending render already samples. Ordinary
draws and warm `BundleGroup` draws keep their actual texture residency; the
kernel and all those draws share one native allocation. This ownership proof
covers 2D, 2D-array and 3D storage residencies with a single mip level. Shader
generation remains source-controlled: the pinned `StorageTextureNode` 3D
coordinate limitation documented in `THREE_NODE_PROGRAMS.md` is unchanged.
The recording checks below establish residency and ordering, without claiming
real 3D shader execution or pixel parity.

```js
const field = new THREE.StorageTexture(1, 1);
field.generateMipmaps = false;
const destination = TSL.storageTexture(field).toWriteOnly();
const nextColor = TSL.uniform(new THREE.Vector4(0.2, 0.4, 0.8, 1));
const updateField = TSL.Fn(() => {
  TSL.textureStore(destination, TSL.uvec2(0), nextColor);
})().compute(1);

earlierMaterial.colorNode = TSL.texture(field).rgb;
laterMaterial.colorNode = TSL.texture(field).rgb;
laterMaterial.geometryNode = updateField;
renderer.render(scene, camera);
```

The pinned renderer submits geometry compute through a separate encoder before
the unfinished parent render submits. Both draws therefore observe the update,
including the draw captured before the kernel ran. This preserves source queue
ordering; it does not interleave a compute pass between two completed draws.
No texture copy, CPU upload or readback is introduced.

The permission requires the exact same live storage residency, source object,
texture version, format and extent. Resize, disposal/recreation, a replacement
source or `needsUpdate` during parent capture fails before dispatch. A late
binding update is rechecked before it can retire an earlier draw's residency.
Warm shared bundle refreshes retain their captured texture even if the live
material map is replaced.

Mip chains retain their existing refusal because source mip generation depends
on later sampled-binding updates. Overlapping CPU-authored sampled textures,
pending render attachments, untracked parent draws and arbitrary object-hook
compute also retain their separate submission boundary. This permission does
not allow conflicting sampled/writable aliases within one compute dispatch.

`three_renderer_geometry_compute.test.mjs` checks the production renderer's
exact source graphics/kernel WGSL, 2D/array/volume allocation sharing, two queued
frames, warm bundle selection, changed residency refusals and late binding
selection. The recording device checks resource identity and submission order;
it does not execute WGSL arithmetic.

## Ranged and reusable compute readback

`renderer.getArrayBufferAsync(attribute, target = null, offset = 0, count = -1)`
reads the selected **byte range** of the resident GPU allocation. Offsets and
explicit counts are multiples of four. A count of `-1` selects the remaining
bytes; zero reads an empty range. The range addresses the actual storage layout,
including padding such as the fourth word in a source `vec3` item.

With a null target, the result is a new ArrayBuffer containing that range. A
caller-provided ArrayBuffer is returned unchanged in identity: the selected
bytes are copied to its beginning and any unused tail retains its previous
contents. Reads never upload newer CPU edits or overwrite the source array.

A source `ReadbackBuffer` retains its native staging allocation between reads:

```js
const result = new THREE.ReadbackBuffer(8);
renderer.compute(reductionKernels);
await renderer.getArrayBufferAsync(state.value, result, summaryByteOffset, 8);
const [sum, activeCount] = new Uint32Array(result.buffer);
result.release(); // Unmaps and detaches result.buffer; reuse the same handle.
// Repeat compute/read/release as needed.
result.dispose(); // Frees the staging allocation.
```

ReadbackBuffer capacity is charged to the existing compute byte budget and
reported by `info.memory.readbackBuffers` / `readbackBuffersSize`. The handle
remains busy until `release()` or `dispose()`, including while mapping is pending.
The first native capacity remains in effect until disposal, even if the public
`maxByteLength` changes. Disposal permits a later fresh use of the same source
handle. Release/disposal before a queued copy cancels that copy;
cleanup of an older cancelled read cannot clear a newer use. Renderer disposal
and device loss release retained mappings and native buffers.

Copies keep their position between queued compute and render calls. Mapping
completion does not block later GPU submissions. Invalid alignment, source
ranges, target capacities and detached caller buffers fail explicitly.

`node tests/e2e/webgpu_renderer/native_compute_readback.mjs` compares the pinned
renderer with the owned backend on three 32,768-value integer reductions using
workgroup arrays and barriers. Chromium 151.0.7922.34 / SwiftShader matched all
results and lifecycle observations with zero GPU errors. Seven readbacks copied
36 bytes total from the 131,072-byte storage allocation, with a reusable
32-byte staging buffer. This verifies the copied ranges and allocation reuse;
it is not a hardware throughput measurement.

## Native indirect geometry

The native renderer executes `BufferGeometry.setIndirect(attribute, offset)`
through `drawIndirect` or `drawIndexedIndirect`. `offset` is a byte offset or
an array of byte offsets, as in pinned r186. Ordinary built-in materials select
this native path automatically; an authored node slot is unnecessary.

```js
const args = new THREE.IndirectStorageBufferAttribute(
  new Uint32Array([3, 1, 0, 0, 0]), 1); // indexed count, instances, first, base vertex, first instance
geometry.setIndirect(args);
const words = TSL.storage(args, 'uint', args.count);
const update = TSL.Fn(() => {
  words.element(0).assign(6);
})().compute(1);
renderer.compute(update);
renderer.render(scene, camera);
```

The command borrows the compute owner's GPU allocation. It introduces no CPU
readback or copy of GPU-produced arguments. Ordinary unnormalized Uint32/Int32
`BufferAttribute` arguments use the same versioned upload owner. Storage-backed
three-component attributes retain the source's padded layout; ordinary buffer
attributes retain their packed words. Indexed commands need 20 in-bounds bytes;
nonindexed commands need 16. Wireframe uses its generated index buffer and the
indexed layout. Offsets and upload histories are captured independently for
queued renders, including partial source uploads.

Source geometry upload precedes ordinary node updates; offsets are selected
after those updates. Ordinary materials retain the pinned observer behavior:
an indirect-only `needsUpdate` does not itself force a full render-object
refresh. A preceding compute upload remains visible even when the material or
source bundle reuses its bindings. Bundle offsets and buffer identity remain
recorded until bundle invalidation, while GPU contents stay live.

Retained shader-storage bindings may alias the same argument allocation. F3D's
combined buffer usages also admit generated vertex fetch from that allocation,
including a new host version published through preceding compute work. This
last combination is a candidate extension: pinned r186 assigns mutually
exclusive indirect/vertex buffer usages. The source-comparison fixtures keep
indirect arguments and generated vertex data in distinct allocations.

Source zero object-instance counts and negative effective draw ranges suppress
the call. A zero-length draw range still allows indirect commands, whose GPU
arguments supply their actual extent. Default infinite `InstancedBufferGeometry`
instance counts are admitted for indirect drawing. `BatchedMesh` retains its
source direct-subdraw precedence. Source object statistics remain separate from
the number of physical GPU calls. Argument contents, including optional nonzero
first-instance support, receive the device's normal WebGPU validation.

`three_renderer_indirect.test.mjs` checks the production facade, captured bytes,
resource sharing and bundle behavior with a recording device. The
`native_indirect_compute` and `native_indirect_host_upload` cases in the existing
native-primitives browser comparison exercise real compute and draw commands.
This is general WebGPU execution with retained source preparation, not a Rust
specialization or a measured performance claim.

## Retained generated vertex and shader bindings

Ordinary SHARED refreshes and `BundleGroup` draws retain their source bindings
while observing earlier compute uploads to the same allocation. Each accepted
draw selects only the upload history already admitted at its call boundary;
later queued compute versions and unrequested CPU edits cannot replace it.
This applies to generated `.toAttribute()` vertex inputs, shader-only storage
reads, and their aliases. Partial uploads preserve the untouched GPU words.

Generated vertex metadata gets a new immutable version proof while retaining
its original layout, CPU geometry generations and native buffer identity.
Earlier proofs keep their strict version checks. A retained binding cannot
silently resize or replace its allocation. No readback, extra simulation upload,
or copy of GPU contents is introduced. Changed proof versions can rebuild the
native geometry/bundle record; unchanged subsequent versions reuse it. Retired
records release their geometry resources, including across repeated updates.

## Native graphics storage bindings

The native program GPU owner also accepts borrowed `read-only-storage` bindings
alongside uniform blocks, samplers and textures. `captureComputeStorage(device,
attribute)` captures a requested source version and normalized layout without
copying or uploading CPU bytes. Resolve the lease in the renderer FIFO, after
the preceding compute operation has published that version. Vertex and fragment
bindings can alias the same allocation.

Resolution rejects a mismatched publication, changed owner or allocation,
disposal and device loss. Binding admission checks storage usage, alignment,
range and per-stage limits. Cached groups use buffer identity, offset and size,
so a new resource wrapper does not allocate another equivalent bind group.

Authored node materials can use `storage().element()` expressions in vertex and
fragment slots with Float32, Int32 and Uint32 scalar/vector arrays, standalone
Float32 `mat4` arrays, plus flat non-atomic structs containing scalar, vector and
matrix fields. A vec3 array uses
a padded four-word stride; structs retain the pinned source's member alignment
and matrix-column padding. This public route uses the compute owner's shared
upload history to initialize storage or apply marked host uploads at queued
render submission. No preceding compute call is required for host data, and
graphics compilation performs no upload. Unchanged host versions retain
compute-produced GPU contents.

Node updates may replace a compatible attribute, while alias/layout changes
require a new program. Ordinary `Mesh.count` and TSL `instanceIndex` also work
with these shader reads. Graphics storage writes, atomics, nested/boolean/atomic
struct members, standalone `mat2`/`mat3` arrays and PBO-backed storage remain
outside this profile.
See `THREE_NODE_PROGRAMS.md` for the graph, capture and browser-check contracts.

## Authored materials on storage-backed InstancedMesh

Authored node materials can also consume the source's built-in instance matrix
and color transforms directly from storage. Matrices require a Float32
`StorageInstancedBufferAttribute` with item size 16; optional colors use item size
3 or padded size 4. The source builder preserves matrix position transforms,
inverse-transpose normals and instance-color multiplication. Additional authored
storage expressions can use `instanceIndex`, and `positionNode` runs after the
instance transform.

```js
const material = new THREE.MeshBasicNodeMaterial();
material.colorNode = TSL.vec3(0.8, 0.6, 0.4);
const mesh = new THREE.InstancedMesh(geometry, material, 3);
mesh.setMatrixAt(1, new THREE.Matrix4().makeTranslation(2, 0, 0));
mesh.setMatrixAt(2, new THREE.Matrix4().makeTranslation(-2, 0, 0));
mesh.instanceMatrix = new THREE.StorageInstancedBufferAttribute(
  mesh.instanceMatrix.array, 16);
mesh.instanceColor = new THREE.StorageInstancedBufferAttribute(3, 3);
mesh.instanceColor.array.fill(1);
mesh.frustumCulled = false; // Or supply conservative bounds for GPU transforms.
scene.add(mesh);
renderer.render(scene, camera); // Host data can initialize storage directly.
```

Compute kernels can address these same attributes with `storage(..., 'mat4',
capacity)` and `storage(..., 'vec3', capacity)`. The graphics path consumes their
resident GPU values without an additional upload when the host version is
unchanged. Matrix/color attribute replacement or capacity changes rebuild the
graph; data, version and draw-count changes reuse it. Each queued draw keeps the
attributes and count captured before after-update callbacks. Its count must fit
the smaller matrix/color capacity, with zero still running source callbacks.

Culling continues to use CPU bounds, so GPU transforms require conservative
`mesh.boundingSphere` values or disabled frustum culling. Ordinary CPU instance
attributes, `InstancedBufferGeometry`, skinning and morphing remain outside this
authored-material profile.

## Checks

```sh
node --test tests/unit/gpu_compute_attributes.test.mjs tests/unit/gpu_shared_geometry.test.mjs
node tools/ingest/cli.mjs tests/e2e/webgpu_renderer/compute_geometry.html \
  --build-app /tmp/f3d-compute-geometry --route-webgpu-renderer
```

Serve the built application over localhost and inspect
`window.__f3dComputeGeometry`. A separate dependency-free native GPU fixture is
`tests/e2e/webgpu_renderer/native_compute_geometry.html`, served from the
repository root; inspect `window.__f3dNativeGeometry`. It exercises actual WGSL,
vertex/instance fetch and pixel readback, but uses minimal source data objects,
not the full r186 scene facade.

Unit checks use command-recording GPU doubles. Browser fixtures were syntax
checked, but their execution in the authoring host was blocked at navigation
by `ERR_BLOCKED_BY_ADMINISTRATOR`; no pixel-parity or hardware result is claimed.
