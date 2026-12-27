# Drop-in `WebGPURenderer` on the new backend

`createWebGPURendererClass(THREE)` (`three_renderer.mjs`) returns a class with the
r186 `WebGPURenderer` public surface that ordinary applications use, executing
admitted frames through the source scene bridge (`three_scene.mjs`) on an owned
canvas. Route: **general-webgpu** — new WebGPU execution with retained JavaScript
command preparation. The default route retains JavaScript allocation; the optional
Rust uniform planner below owns one specific component. Neither route implies a
measured acceleration result.

Studio and Cinematic normally draw small opaque lists directly when a
full-resolution depth reduction would visit more than twice as many pixels
as the list has vertex or index references, including instances. This applies
below one 64-object culling workgroup. Larger lists keep the existing Hi-Z
eligibility checks. An explicit `hizCulling: true` keeps those checks for small
lists too. `hizCulling: false` disables the culler.

## Building an application onto it

```sh
node tools/ingest/cli.mjs path/to/index.html --build-app out --route-webgpu-renderer
```

### Executing Rust uniform allocation

Add `--specialize-rust-core --rust-wasm-pkg path/to/pkg` to
include a built `f3d_runtime.js` / `f3d_runtime_bg.wasm` package. Routed renderers
share one lazy module initializer. Their existing initialization boundary awaits
it and validates the allocator ABI before publishing the renderer. CPU-only and
source-selected applications do not initialize the package. The build also keeps
the lazy Wasm asset reachable after relocation and standalone HTML packing.

Direct factory users may provide `loadRustCore: async () => initializedModule`.
The initialized module must export `WasmUniformPageAllocator`; the application
owns sharing that module across its renderer factories. Each renderer owns and
disposes its separate page planners. Rust chooses aligned slices for ordinary
fixed-material draws, ESSL and native-node program uniforms, including shadow,
VSM blur and transmission programs. Fixed draws use those selected offsets for
CPU staging, dynamic uniform bindings and storage instance indices. Automatic
instancing merges only contiguous slots, and render-bundle keys include their
offsets. GPU page identity, bind groups, byte snapshots, uploads and queue order
retain their existing owners. Uniform pages are reused without waiting for GPU
completion or rotating their identities.

Current packages reserve the fixed-material arena in one `allocate_run` call.
Its four-word plan describes the page, start, stride and capacity. Subsequent
draws and frames reuse it without per-draw Wasm allocation.

Native node and ESSL uniform arenas also use Rust runs when the first packet
is private and fits one aligned slot. Only full slots on the first page enter
the run. Wider packets can span consecutive slots. A packet that crosses the
run boundary can reclaim the unused suffix by restoring the accepted prefix
in Rust. Short trailing slots and later pages use scalar allocation.
Every draw still stages its own bytes or reuses an identical shared packet.
Packages without `allocate_run` and custom planners without `programRuns`
keep their scalar program allocations.

`renderer.info.f3d.rustCore` reports initialization, the
`program-uniform-allocation` component, live allocators and actual allocation
calls. The build report distinguishes an integrated allocator from a package that
is only copied. This does not move the whole renderer or its scene preparation
into Rust, and does not establish browser pixel parity or speedup.

The generated-binding execution check is:

```sh
F3D_TEST_RUNTIME_PACKAGE=path/to/pkg node --test --test-concurrency=1 tools/ingest/three_renderer_rust_uniforms.test.mjs
```

It runs real Wasm through the renderer's program owners with a recording GPU;
omitting the environment variable uses a host ABI fixture. See
`PACKED_MODULES.md` for the emitted-application and standalone tests.

### Executing guarded Rust transform batches

Combine the Rust package flags with `--specialize-numeric` to connect admitted
transform batches to the same initialized runtime. A package exporting
`f3d_update_transform_batch` executes the numeric portion of pinned
`Object3D.updateMatrixWorld` and `updateWorldMatrix` descendant updates in
`f3d-scene`. Existing source fingerprints, identity and alias guards, manual
matrix flags, callback boundaries and synchronous public matrix publication
remain enforced by the compiler's adapter. Each callback-free batch uses owned
`f64` inputs and output. An unchanged automatic batch
can reuse its previous result without another call.

For dense automatic updates with no pivots, the adapter checks the external
parent matrix, all referenced parent transforms and each translation. With
identity parents and finite translations free of negative zero,
`f3d_automatic_identity_bases_into` receives seven numbers per row and returns
nine basis cells. A nonfinite or negative-zero result needs the complete
packet so the original matrix multiplication can determine the world cells.
`rustIdentityBasisObjects` counts only successful seven-number rows.

Registration happens after the shared renderer initializer completes. CPU-only
applications, pre-initialization updates and older packages without this export
retain the source-derived numeric Wasm or original JavaScript path. The build
report labels this optional connection separately from uniform allocation;
`transformBatchDiagnostics` records `rustWasmCalls`, `rustObjects` and the
`rust-wasm-f3d-scene` owner only after successful execution. A failed transaction
publishes no partial matrices and runs the original synchronous update.

Run `tools/ingest/transform_batch.test.mjs` with `F3D_TEST_RUNTIME_PACKAGE` set to
exercise the generated export. The default host ABI cases verify adapter behavior
against unmodified Three.js objects; they do not establish actual Rust execution.
This component does not establish full scene ownership, pixel parity or speedup.

For admitted Euler updates the host evaluates the source expressions and
native half-angle trigonometry. `f3d_euler_quaternions_into` then assembles
one batch in the shared runtime. `eulerUpdateDiagnostics(group)` counts
completed Rust calls and objects separately from generated Wasm. A rejected
chunk returns to the first unpublished source iteration.

### Executing Rust MarchingCubes field updates

The same package and numeric-specialization flags connect admitted MarchingCubes
ball loops to `f3d_marching_cubes_field_into` when available. One owned
Rust transaction evaluates the complete ordered ball sequence and its following
guarded floor/wall updates. The existing source proof still owns color conversion,
method identity, callback exclusion and the affected grid windows. Each numerical
addition narrows at the original Float32 store; public field/palette arrays keep
their identities, offsets, untouched bytes and synchronous visibility.

With `f3d_marching_cubes_cleared_field_into` the host scans both live input
windows as raw words. Only all-positive-zero inputs cross as lengths. Rust
initializes those windows locally. Any other bit pattern, including negative
zero, keeps the ordinary input copies. Both paths return the full windows.

The runtime checks grid dimensions, record shapes, cell bounds and the source
loop budget. The host checks transport memory and independent writable windows.
For a separate field call, Rust updates the two windows in private allocations,
then copies both into one private JavaScript result. The adapter validates the
whole result before publication and reuses one backing buffer per dispatch.
At the same resolution, a field window of equal or greater size can reserve
room for the preceding validated mesh within the transport budget. Only its
length is remembered. A narrower window exposes only its filled prefix.
The older `f3d_marching_cubes_field_windows` binding
creates a fresh result and `f3d_marching_cubes_field` joins the windows in
Wasm first. All three preserve edits made by a custom `reset()`.
A failed field transaction or a NaN store replays the source synchronously.

When an argument-free `update()` immediately follows the batch on the same
object, the runtime can keep the Rust grid through that call.
The host checks the original method, cleared normal sentinels and all samples
the mesh can read, including those outside the field and color windows.
The public windows are still written before `update()`. Rust consumes its
private grid once and releases it before the geometry callbacks. A replaced
method, intervening statement or failed guard keeps the independent update
path, which reads current public data.

`f3d_marching_cubes_begin_step_into` computes the full batch before copying
the results directly into two fixed, independently backed Float32 windows.
Only the adapter's fresh subviews cross the boundary. Both windows must
contain positive zeros on entry, so a failed publication restores those
exact bits before the original additive loop retries. For a step with
`prepare_mesh` and `publish_mesh`, the private JS reply holds only the vertex
count, normal mask and three edge lists. After validating this reply and
every destination, the adapter passes fresh views of the active position,
normal and optional UV and color prefixes to Rust for one publication.
The public arrays retain their identity and untouched tails. Older steps
return a complete mesh, reserving room for positions and normals up to
the triangle limit. UVs or colors can grow that reservation within budget.
Packages with only `f3d_marching_cubes_begin_step` stage both
windows in the private reply. Earlier packages re-read the public grid.

When all normal cache X values compare equal to zero,
`f3d_marching_cubes_update_reset` keeps two
planes of gradients and returns a mask of touched points. Its optional last
argument borrows the private reply as scratch space for the mesh.
Only the filled prefix is returned. If the mesh does not fit, the binding
leaves that buffer untouched and returns an independent result. The adapter
rebuilds only the marked public triples. Edited X values require the full cache through
`f3d_marching_cubes_update`. Packages without the optional reset export use
the full cache. Before initialization or when a kernel is unavailable, the
source-derived Wasm or original JavaScript runs. JavaScript still publishes
the geometry, draw range and attribute updates in source order.

The build report lists `rustCore.marchingCubesFields` and
`rustCore.marchingCubesPolygonization` separately. In `marchingCubesDiagnostics`,
`rustWasmCalls` counts successful Rust polygonizations, `rustGridReuses`
counts the subset that consumed an adjacent batch and `rustDirectMeshes`
counts completed direct vertex stream publications. `ballLoops.rustWasmCalls`
counts field transactions alongside `rustBalls` and `rustPlanes`.
`ballLoops.rustDirectPublications` counts completed direct window writes.
The H2 ball-loop suite checks all material selectors, wall combinations and current OBJ
exports. Set `F3D_TEST_RUNTIME_PACKAGE` to a generated package to exercise the
real exports. The default package fixture tests the host contract. Browser parity
and performance require separate measurements.

The build decides the route from the whole module graph with the existing route
decider. It substitutes when at least one `WebGPURenderer` construction site routes
to general-webgpu and the remaining sites either share that route or have proved
independent resource ownership as described below. Exact-backend requirements and
GL escapes remain conservative, and every import of `build/three.webgpu.js` must
be the admitted pinned r186 build. The substituted
module re-exports the upstream namespace (every other class keeps its upstream
identity) and replaces only `WebGPURenderer`. Otherwise the build is unchanged
and the printed/returned `rendererRoute.reason` says why.

On a host without a WebGPU `requestAdapter` API, each routed constructor instead
creates its genuine pinned source renderer before reading options or binding a
canvas. Source WebGL construction stays synchronous; source `WebGPURenderer`
keeps its own device, `forceWebGL` and initialization fallback behavior. Option
getters, source errors, canvas identity and `instanceof` are preserved. This is
exact-backend compatibility, not new-renderer execution. An injected GPU host
still selects the native route. If adapter/device initialization fails after
native construction, that error remains visible: the exposed renderer is never
silently replaced with another owner.

For an admitted mixed application, each exact construction uses its genuine
upstream constructor, including explicit `forceWebGL: true` sites and a WebGPU
site connected to a source WebGL owner. The compiler resolves the original callee once
before the untouched argument list; it does not pre-read, clone or validate source
options through the native facade. Option getters, extra arguments, constructor
errors and source prototypes retain their source behavior. Renamed constructors
and inline modules use the same source module instance retained by their routed
export. `instanceof` that export recognizes actual native and source
instances without accepting flag-shaped objects or broadening subclass checks.

Per-site `rendererRoute.decisions` identify source-selected and source-connected
calls as `exact-backend`; `exactConstructionSites` records WebGPU calls preserved
through the original constructor after export substitution.
Applications containing only explicit source selections remain unchanged.
Runtime-valued `forceWebGL` selections retain the existing facade dispatch.
Ordinary source selections dispatch before native option validation or getter
evaluation and forward every original constructor argument. Accessor selectors
and inherited/custom option containers retain the genuine source constructor;
opaque receivers remain under the compiler's conservative construction routing.
Opaque renderer access, unknown extensions, native-context observations and
prototype mutation still prevent the mixed build route.

Mixed routes require a separate, bounded resource proof. A closed static ESM
application may construct independent source and native renderers using the verified
pinned Three builds. Locally allocated canvases, scenes, cameras, materials,
geometries and render targets carry their ownership through immutable aliases,
records, arrays, conditional selections, constructor arguments, renderer methods
and later property assignments. Any shared object conservatively joins its users,
including CPU assets. A shared canvas, target texture or scene descendant therefore
keeps the connected renderers on the source route while a third independent
renderer may still use the native backend. Route decisions record `groupId` and
the `connected-group-constraint` reason when a source requirement propagates.

This additional proof covers at most 128 application modules, 128 KiB of combined
source and 12,000 syntax nodes in an acyclic static graph. Named/default imports,
named reexports and fixed namespace selections carry the actual allocation's
identity across modules. Equal source bytes at different module URLs remain
separate allocations. A shared imported target, canvas, scene descendant or later
material texture assignment joins every affected owner before construction.
Decisions retain each original module and constructor span, including identical
constructor expressions that require different routes.

Data access is restricted to a small verified public field
set; method functions cannot be extracted or used as mutable storage. Unknown
properties, shared material defines, implicit Sprite geometry, getters, mutable
bindings, resource-returning factories, parameterized helpers, wildcard exports,
cyclic or dynamic modules, unknown callback parameters, native observations and
connected resources exported from the application root retain the
whole source application. HTML must also exclude untracked scripts, event handlers
and child browsing contexts. Dynamic DOM code/markup mutation is refused. These
requirements apply equally to mixed explicit `forceWebGL: true` selections;
selecting a backend alone does not prove that its canvas and resources are
independent. A failed proof reports `mixed-renderer-resource-ownership-unproved`.
Getter/argument order and constructor identity are preserved by retaining the
original application in those cases. Production and provenance regressions are in
`renderer_resource_groups.test.mjs`. This is expanded compatibility routing, with
no browser rendering parity or measured performance claim.

Construction routing follows local renderer and canvas aliases before choosing
an owner. Exports, external stores, returned renderer factories, unknown consumers,
dynamic member selection, native renderer state and custom subclasses retain the
upstream component. Unknown constructor options or externally supplied canvas
identities also stay upstream. Closed renderer calls, local aliases, locally
created DOM canvases and ordinary DOM attachment remain eligible.

Ordinary static ESM factories, setup/frame helpers, aliases and reexport chains
can also retain closed renderer ownership across modules. The compiler links a
private analysis copy and applies the existing lexical ownership proof to it;
the original application modules, evaluation effects and construction spans
remain intact in production emission. Both WebGPU-authored and WebGL-authored
applications can use this route when their construction decisions share the
native route. Mixed source/native modules additionally require the resource proof
above; parameterized factories and setup helpers still retain the source route
when that proof cannot establish their allocation and resource identities.

Closed synchronous setup helpers may also accept a renderer factory callback.
Every call must supply the same immutable function for that parameter, and the
parameter may only be called directly. Inline factories and named local or
statically imported factories use the existing return, canvas and resource
ownership proof, including nested closed helpers. The original callback calls,
constructor options and application effects remain in the emitted JavaScript.
The proof admits at most 64 callback parameters and rechecks the complete helper
graph for escapes and recursion after resolving them. Exported or escaping
callers/factories, reassignment, callback aliases/forwarding, mixed or missing
targets, spread calls, async/generator callbacks and opaque canvas inputs retain
the exact route. `ast_routing.test.mjs`, `renderer_module_ownership.test.mjs` and
`renderer_route_build.test.mjs` cover these boundaries and production emission.

Async setup helpers can also keep renderer and canvas ownership closed while
initializing the renderer. Every reference must be a direct local call in the
closed, acyclic helper graph. A caller may await immediately, retain or export
the returned Promise, attach fulfillment/rejection/finalization observers, or
start setup without awaiting it. Every return must be absent, bare, a literal
primitive, or a `void` expression; identifiers
(including potentially shadowed `undefined`), regular expressions and other
object or unknown results remain conservative. Nested eligible setup helpers
and closed synchronous factory callbacks are supported:

```js
const renderer = new THREE.WebGPURenderer();
async function initialize(renderer) {
  await renderer.init();
  renderer.setSize(width, height);
}
await initialize(renderer);
renderer.render(scene, camera);
```

Exported or escaping helpers, async factory callbacks and resource-returning
async factories retain the exact route. Observers that publish the renderer or
canvas, including through rejection, also retain the exact route.
Awaiting an owned object also retains the exact route because Promise resolution
can expose it to an inherited `then`. The `renderer.init()` Promise may be
awaited directly or through proven local aliases and closed synchronous helpers;
the renderer value produced by that await cannot itself be awaited again. The original async calls, awaited effects,
results and rejection behavior remain in JavaScript. This extends source route
eligibility and makes no acceleration or browser parity claim.

The linked proof also composes with the source-verified controls and
`RendererInspector` contracts described below. Renderer factories, navigation
helpers and Inspector attachment helpers may live in separate static modules.
The analysis retains each verified addon's source and resolved dependency
identities and tracks named imports, namespace imports and reexports across the
linked application. Escaped resources, altered addon or base code, prototype
changes and unknown Inspector owners still select the exact component.

This proof requires one application entry, the exact pinned Three build bytes
and dependency identities, a closed static graph of at most 128 application
modules, and at most 2 MiB of application and linked analysis source each.
It never evaluates source. Exported factories or resources, unknown consumers,
native observations, mutable/indirect helper calls, dynamic imports, external
modules, cycles and unsupported linking shapes retain their original exact
route. Every original construction profile must survive linking; generated
positions never replace source diagnostics. The production-build regression
command is `node --max-old-space-size=768 --test tools/ingest/renderer_module_build.test.mjs`;
the smaller ownership regressions are in `renderer_module_ownership.test.mjs`.
This expands new-backend eligibility while retaining application JavaScript;
it is not a Rust rewrite or a measured acceleration result.

Private constant records can hold renderer constructors, renderer instances,
canvases and verified controls without forcing an exact backend. Static field
reads, constant aliases and simple destructuring retain the selected value's
ownership, so a local `toolkit.Renderer` and `state.renderer` can use the general
route. The original records and application statements remain intact. This proof
is limited to shallow, freshly created records with unique own data fields whose
uses all remain known. Exported records, unknown consumers, mutation, dynamic
keys, getters, spreads and reflection keep the exact component. Selecting a
native backend method from a private record also retains its existing exact-route
requirement; the record does not hide that observation.

The graph can prove bounded retained `OrbitControls`, `FirstPersonControls`,
`MapControls`, `TrackballControls`, `FlyControls`, `PointerLockControls` and `DragControls` contracts by verifying the
exact addon, resolved Three build and core bytes. `MapControls` also requires its
actual resolved `OrbitControls` superclass to pass that proof. The returned
controls instance continues to carry the canvas reference through local aliases and `domElement`;
it is not an exemption for arbitrary consumers. Closed updates, camera-control
methods, configuration and disposal remain eligible. Exports, unknown consumers,
callbacks that expose their controls owner, private hooks, method replacement, reflection and unproved
constructor/receiver origins retain the upstream owner. Changed source bytes,
redirected base classes and unresolved code invalidate the proof. The original
H2 application is consequently eligible with `--route-webgl-renderer`, retaining
its actual OrbitControls and camera identities while using the new GPU backend.

The route analyzer recognizes a transpiled class factory that declares its own
constructor, installs literal prototype methods and returns that constructor.
This admits the original tween library used by the spotlight and watch examples.
An intervening call, a borrowed prototype or a mutation inside a method still
passes through the ordinary ownership checks. When an HDR pass starts before a
model finishes loading, it retains the accepted empty hierarchy so the model
first appears in the following render.

`DragControls` retains its original `(objects, camera, domElement)` constructor,
object-array identity, raycaster, recursive selection, group transforms, rotation
speed and mouse/touch mappings. The source analyzer distinguishes its third canvas
argument from the second argument used by camera controls; ambiguous constructor
selections retain exact routing. Hover, drag, rotation, current object state and
disposal remain implemented by the pinned source class.

Map panning, trackball rotation/zoom/damping/multitouch and flight speed/roll/drag
settings keep their original source implementation. Named and namespace imports,
local factories and private records preserve the controls/camera/canvas identities.
Resize, reset, disconnect/reconnect and disposal remain source-owned operations;
callback or native-context exposure still selects the exact renderer. The bounded
source-proof regression command is
`node --max-old-space-size=256 --test tools/ingest/renderer_camera_controls_source.test.mjs`;
it verifies actual pinned source/import identities and analyzes the calling code.
The native DOM comparison is `node tools/ingest/renderer_camera_controls.browser.mjs`: it
builds source and routed applications, applies real pointer/keyboard/wheel input,
and compares camera state at each lifecycle boundary. This is compatibility and
new-backend routing validation, not a controls rewrite or a speedup measurement.

`PointerLockControls` preserves its original synchronous `lock()` / `unlock()`
calls, raw-input option, movement and direction methods, pitch limits and pointer
sensitivity. A user-input handler calls the original host operation in its source
turn; routing adds no initialization wait or event replay. The source class,
camera, DOM element, lock-state publication and connect/disconnect/dispose
behavior stay intact. Replacing `requestPointerLock`, `exitPointerLock` or an
inherited control method prevents this ownership proof.
Property-copy and reflection helpers such as `Object.assign` and
`Object.defineProperty`, including aliases or destructured selections, retain
the source renderer. The bounded proof also refuses destructured prototype
access rather than allowing it to hide a native-host or callback mutation.

Retained controls can use inline, anonymous, synchronous zero-argument event
listeners for ordinary menu updates and closed rendering callbacks. Such a
listener cannot read `this`, `arguments` or `super`, including in nested code;
explicit renderer/control captures still face the existing ownership analysis.

DragControls also admits one simple event parameter whose only uses read the
source's `event.object` or `event.type` fields. This preserves ordinary highlights,
object updates and render callbacks. Immutable local named listeners and their
aliases are admitted when every reference is a direct call, a local alias or a
verified DragControls registration/removal. Exporting or passing the listener to
an unknown consumer, observing its call frame, changing its binding, or exposing
the complete event retains exact routing. Parameter redeclarations, event
destructuring or mutation, dynamic event keys, receiver access and async/generator
listeners also retain exact routing. The original EventDispatcher still calls
the original listener with its source receiver, event and ordering.

The expanded `renderer_camera_controls_source.test.mjs` suite checks source
admission for the complete unchanged pinned `misc_controls_drag` example and
drives the actual retained DragControls/math implementation with a recording DOM.
It covers hover, pan, rotation, group/touch gestures, disabled input and disposal.
On Chrome 159.0.8154.113 with Metal, the unchanged example and both standalone
CLI builds (routed parity and default forward Studio) used the same seeded
layout. Across nine checkpoints, all 200 world matrices, material colors,
emissive highlights and group memberships agreed. Mouse drag, Shift selection,
moving two boxes together, detaching both and touch rotation after M all
redrew the canvas. Resize also matched the source dimensions. The retained
controls drove real WebGPU submissions in both builds with no WebGL draws
or uncaptured GPU errors. Against r186 WebGL, 93 of 2,454,528 screenshot
pixels in parity mode differed by more than four channel units (maximum 50).
Studio intentionally changes the image and has no parity claim.

`node --max-old-space-size=768 --test tools/ingest/renderer_pointer_lock.test.mjs`
builds source and routed applications and compares camera state, source event
ordering, synchronous host calls/errors and listener cleanup with a recording
DOM. It also builds the complete pinned `misc_controls_pointerlock` example
through the WebGL-authored native route. This evidence does not establish actual
browser pointer-lock permission, transient activation or rendered pixels.

Applications using the pinned `RendererInspector` can retain its original class
while selecting the native WebGPU route. The graph verifies its exact source,
WebGPU/core dependencies and resolved TSL identity, then tracks attachment,
local aliases, `getRenderer`/`setRenderer`, frame observations and supported
settings. An emitted-application regression submits native draws and verifies
that the unchanged Inspector records the original scene and camera. Custom
hooks, private state, unknown renderer owners, escaped inspectors, changed
dependencies and open import graphs retain exact routing.

The full Inspector has a separate contract. H1 keeps the source renderer by
default because of the cost of tracking authored bundles. With both numeric
specialization and a Rust core package requested, an admitted Inspector
bundle uses the general WebGPU renderer at parity. Look for
`requested-rust-numeric` in the construction decision. This lets the numeric
adapters share the renderer's lazy initialization. An explicit backend or
visual preset still follows its own selection rules.

The pinned Settings module can choose real WebGL from persisted settings
before initialization. That branch keeps its native renderer and leaves
the Rust core cold. Changed Inspector code still requires fresh analysis.
Use networked HTML for the live extension loader. These route choices do
not establish acceleration.

## Supported surface

`new WebGPURenderer({canvas, antialias, alpha, depth, samples, powerPreference,
requiredLimits, requiredFeatures, device, outputType, outputBufferType})`, `init()`, `render()` (throws the source
error before `init()`), `renderAsync()`, `compileAsync()`, `setAnimationLoop()`,
`setSize()`, `setPixelRatio()`, `setDrawingBufferSize()`, size getters, clear
color/alpha/depth, `autoClear*`, `toneMapping`,
`toneMappingExposure`, `shadowMap.enabled`, `info`, `dispose()`.

Native WebGPU requests the r186 compatibility feature level, power preference
and current XR flag. On owned and supplied devices, `backend.compatibilityMode`
follows the enabled `core-features-and-limits` feature. As in r186, the
read-only renderer sample count becomes zero on a compatibility device. This
affects direct canvas draws and the intermediate color target. Explicit render
targets keep their own sample counts, and the WebGL route keeps its requested
antialiasing. The XR flag alone does not implement XR presentation.

`hasFeature()` requires completed initialization. The WebGPU backend exposes
the timestamp API to the Inspector even if `timestamp-query` is unavailable.
In that case initialization clears `trackTimestamp` and draws issue no queries.

Native `resetState()` preserves the pinned initialization error and synchronously
delegates to the owned WebGPU backend. That backend has no shared GL state cache,
so resetting does not discard accepted requests, uniforms, resources or prepared
pipelines. `getColorBufferType()` retains the source deprecation warning and
delegates to the live `getOutputBufferType()` method. Application routing admits
these calls through proven native renderer helpers; mixed or escaped owners and
method replacements keep their exact route. WebGL `resetState()` continues to
require the actual GL renderer. The focused renderer-state and module-ownership
tests verify these contracts with the pinned source and a recording device.

`waitForGPU()` waits for accepted renderer work and reports deferred submission
failures even when the failed destination has already retired. Observing a
failure through this completion API preserves it for the next render/compile
error boundary; an empty pending queue does not clear an unreported failure.
After accepted preparation has submitted, canvas, target-transfer, target and
query owners are observed concurrently. A validation or mapping failure rejects
the wait without waiting for an independent owner's stalled completion fence.
Private images remain retained until every outstanding drain settles, including
when disposal cancels it. Source preparation and FIFO submission still finish
before these completion snapshots are taken. This is F3D's completion helper;
the pinned r186 method instead emits its deprecated-removal diagnostic.

Native `outputType: HalfFloatType` presents into `rgba16float` with the pinned
extended canvas tone-mapping mode. Omitting the option keeps the browser's
preferred format; explicit `UnsignedByteType` selects `bgra8unorm`, as r186 does.
The intermediate scene precision remains independently controlled by
`outputBufferType`. Direct working-linear draws support one or four samples,
including half-float resolves. Converted output renders the sampled scene first
and presents through a depthless, single-sample output pass.

Half-float presentation preserves signed working-linear RGB and values above
one. Its software output transfer follows the pinned native TSL alpha and tone
equations without inventing an sRGB texture view. Canvas configuration retains
the source's default sRGB color space. Queued color-space changes, canvas
selection, resize retirement, framebuffer-copy storage and source-visible
texture types use the existing owners. A copied half-float canvas may still have
public `FramebufferTexture.type === UnsignedByteType`, following the source's
separate public-type and GPU-format rules.

Run `node tests/e2e/webgpu_renderer/native_hdr_output.mjs` with the existing
Chromium/Playwright environment for raw half-float source/candidate comparisons
before browser compositing. Recording-device coverage also exercises signed
clears, MSAA, queued output transfers, independent scene precision and the
eight-byte-per-texel multisample budget. HDR display behavior and physical-device
performance require their own host evidence.

Chromium 151.0.7922.34 / SwiftShader matched all 6,144 raw half-float words across
twelve cases, including all seven tone operators, alpha, direct MSAA, signed
clears and working-linear output. The tests retained values up to 7.75 and a
negative clear of -0.5, with no GPU/browser errors. The canvas runner uses
ordinary browser process separation: the in-process GPU combination used by
older offscreen tests drops the WebGPU instance during canvas readback on this
host, including in a renderer-free reference probe.

Native `setOutputRenderTarget(target)` / `getOutputRenderTarget()` select a
2D, cube, array or 3D volume target for final output. Working-linear
output renders directly;
tone mapping or color conversion first renders into the pinned source's private
linear framebuffer, then executes its retained TSL output graph on the same new
WebGPU owner. Target dimensions, viewport, scissor, attachment precision and MSAA
come from the selected target. An explicit unrelated `setRenderTarget()` takes
precedence. Queued output passes keep their own target generations, tone operator,
exposure and render-frequency updates. `compileAsync()` prepares the scene and
can prepare built-in conversions ahead of time.

Registered `renderer.library.addToneMapping()` operators, including
`CustomToneMapping`, execute their retained TSL function in this output graph
or a retained `RenderPipeline` output graph. For direct canvas and default
target output, application tone lookups run when a converted draw or clear
first builds that graph. Registration before `init()` and queued exposure
and uniform captures are supported. See
[THREE_NODE_PROGRAMS.md](./THREE_NODE_PROGRAMS.md#registered-native-tone-mapping-in-output-graphs)
for source graph caching, lifetime and the remaining admission boundaries.

Multiple-color output targets support working-linear rendering with
`outputColorSpace = LinearSRGBColorSpace` and `toneMapping = NoToneMapping`.
Their attachments retain the ordinary target owner's formats, independent
precision, multisample resolves, array/volume layers and authored 2D mip levels.
When the public render-target selector is null, use an explicit
`TSL.outputStruct(...)` fragment graph to write each attachment. As in the
pinned source, renderer-level `setMRT()` output selection applies after an
explicit `setRenderTarget(outputTarget)`; it does not replace the fragment
graph for a null selection. The native compiler validates against the captured
physical attachment count while preserving that public null selector, including
queued target changes and program-cache reuse. Tone mapping or renderer color
conversion into MRT remains refused because the pinned private output pass
produces one color. Explicit clears still clear every selected attachment.

Direct layered output retains the target owner's face/layer/slice and mip
selection. Converted array and volume output renders the scene into the selected
private array layer, then converts every private layer into its matching output
layer/slice, as the pinned source does. Queued frames preserve each layer's scene
values and the output transform for each call. Source node updates still observe
face zero during the private scene, including deferred initialization. Converted
layered output requires mip zero; converted cube output additionally requires
face zero because the source private image has only one layer. Unsupported
converted selectors fail before target allocation or queued submission.

Selection follows the pinned source, including its asymmetries: a converted
render leaves the effective output target selected by `getRenderTarget()`; direct
working-linear output keeps a null active selection. With a null active selection,
`clear()` clears the private framebuffer and draws its output when conversion is
needed, but otherwise clears the canvas. An explicit target clear never performs
the output transform. Multiview output targets and output
targets on the WebGL-authored facade, remain unsupported. See
[THREE_RENDER_TARGETS.md](./THREE_RENDER_TARGETS.md) for target profiles and lifetime.

`node tests/e2e/webgpu_renderer/native_output_targets.mjs` checks twelve profiles
against the pinned source: six cube/array/volume direct and sRGB/Reinhard cases,
plus six MRT cases covering mixed precision, four-sample MSAA, named outputs,
arrays, volumes and authored mips. Chromium 151.0.7922.34 / SwiftShader matched
all 374,784 storage bytes, including queued layer/viewport changes, per-call
exposure, untouched cube faces, retained selection state and signed half-float
MRT values from -0.5 to 2, with no GPU or browser errors. This is native WebGPU
correctness evidence; it is not a hardware-performance measurement.

Scene content is whatever `three_scene.mjs` admits: Mesh/InstancedMesh/skinned and
morphed meshes; Sprite; Line/LineSegments/Points (one-pixel, as upstream WebGPU; LineLoop is
reported and not drawn, as upstream); Basic/Lambert/Phong/Toon/Standard and
Physical with the specular and clearcoat profiles below,
LineBasic and Points materials; all source blending modes, premultiplied alpha,
polygon offset; ambient/hemisphere/directional/point/spot lights (up to 8); fog;
one directional/spot shadow; HDR environment/background panoramas; clipping
planes; textures with transforms.

Native `MeshMatcapMaterial` and default `MeshMatcapNodeMaterial` support generated
view-space Matcap coordinates, the source fallback ramp, independent color,
normal and alpha maps, and live Matcap texture transforms. Matcap textures do not
need a geometry UV attribute; their alpha and channel selector are ignored by the
pinned source path. See [THREE_MATCAP.md](./THREE_MATCAP.md).

Native sprites accept `SpriteMaterial` and default `SpriteNodeMaterial`, with
camera-facing transforms, live center/rotation, size attenuation, map/alpha-map
textures and ordered transparent repeats from `Sprite.count`. ArrayCamera views
receive their own billboard matrices. See [THREE_SPRITES.md](./THREE_SPRITES.md)
for the supported source behavior and explicit custom-node/hook limits.

Authored native TSL graphics graphs now execute through the same new GPU owner.
The profile accepts rigid meshes with `MeshBasicNodeMaterial`, unlit
`NodeMaterial`, or authored Toon, Lambert and Phong node materials, including
position/vertex, color/fragment, opacity, alpha-test and output graphs. Lit
materials support authored normal/emissive nodes and Phong specular/shininess
nodes under ambient, hemisphere, directional, point and spot lights. The pinned
`WGSLNodeBuilder` supplies real native shaders and
uniform layouts; F3D owns geometry, pipelines, bind groups, draw ordering and
submission. Float attributes, scalar/vector/matrix uniforms and ordinary sampled
2D texture graphs are supported. Graphics and compute share captured texture
versions; native target sampling borrows the actual attachment storage.
Native TSL graphics also accept public `BufferAttribute` matrix inputs backed
by fixed `Float32Array` storage with `itemSize` 9 or 16, through `bufferAttribute`
with explicit `mat3`/`mat4` types or source type inference, including deferred
`Fn` construction. The pinned factory's vector columns share their derived
interleaved upload owner. Its versions and ranges determine GPU-visible updates;
marking the original matrix wrapper remains source-inert. Column aliases retain
one captured byte history across queued draws and shader recompilation. Source
WGSL, native vertex layouts and recorded buffer bytes are compared in
`three_node_program.test.mjs`; this adds no browser-pixel or performance claim.

Ordinary materials with bump/displacement/light maps or Physical sheen, iridescence,
anisotropy and retroreflectivity use those source shaders without authored node
slots. Other default node materials continue using the existing fixed path.

Each initialized native node render captures its program, visible draw selection,
raster state, ranges, uniforms and texture versions before asynchronous preparation. Source
NodeFrame before/current/after updates run once at that logical call boundary,
preserving frame/render/object frequencies and source object identities. Two
queued target renders can therefore reuse a material and change its uniforms
without rewriting the earlier render. Compilation does not invoke those updates.
Light selection follows source visibility and camera layers, while retained
analytic nodes preserve FRAME/RENDER light updates across objects and program
rebuilds. See [THREE_NODE_PROGRAMS.md](./THREE_NODE_PROGRAMS.md) for the profile,
resource bounds and remaining texture-family, writable/struct storage and advanced lighting gaps.

Native scalar/vector TSL storage reads now share compute's authoritative buffer
and upload history. Queued full and partial host uploads retain their own render
order, while unchanged host versions consume GPU-produced data without a stale
CPU refresh. Multiple host versions of one shader-storage attribute within a
logical render upload in source order to its one allocation. All draws observe
the accumulated contents at submission, matching pinned r186, including earlier
partial uploads and untouched GPU results. Generated scalar/vector vertex inputs
sharing that storage observe the final admitted version through immutable
geometry proofs, including signed integer inputs and retained bundle draws.
Vertex-only inputs keep the source's first upload per logical render. Preparation
and submission share the accepted history without replaying earlier CPU uploads;
separate queued renders retain their own histories. Indirect arguments can share
multiple host versions with read-only shader-storage bindings. Their first
geometry upload retains its source boundary, including after an earlier
shader-only object; later shader bindings can add full or partial uploads, and
every indirect draw consumes the final accumulated allocation at submission.
Indirect-only changes after that first use do not independently force uploads.
Untouched GPU-produced words and retained command bundles remain intact.
Scalar unsigned generated indices also share this storage owner through native
index capture. Index-first creation and initial narrow-array promotion follow
the pinned source; see [THREE_NODE_PROGRAMS.md](./THREE_NODE_PROGRAMS.md) for the
index profile. Multi-version histories combining generated vertex and indirect
aliases and allocation-layout changes remain explicitly
unsupported; writable-versus-read-only storage hazards still apply.

Standard and Physical materials, including their default node-material forms,
accept independent `metalnessMap` and `roughnessMap` textures with their own
UV channels and live transforms. Either can be used alone. Shared textures use
the combined binding; replacing a map or changing its channel triggers the
ordinary preparation path. Metalness reads blue and roughness reads green,
matching pinned r186.

Native `MeshPhysicalMaterial` and `MeshPhysicalNodeMaterial` with null node slots
support IOR, specular intensity/color and their two independent maps, with
intensity from alpha and color from RGB. Factors remain live per draw; direct
lighting and ambient diffuse energy use the pinned r186 physical equations.
They also support clearcoat, clearcoat roughness and their three independent factor,
roughness and normal maps. Factors, map transforms and XY normal scale remain
live; changing a map binding/channel or enabling/disabling the coating takes the
ordinary preparation path. The native r186 roughness map reads its red channel.
The dielectric coating uses the pinned GGX/Fresnel layering and leaves emission
unattenuated. The existing environment receiver keeps its documented radiance
profile. Sheen, iridescence, anisotropy and retroreflectivity instead select the
retained native node builder, including their ordinary material properties and
maps. Live values and image versions are captured independently for queued native
draws. This also supports bump and displacement maps on admitted ordinary mesh
materials. Baked light maps select the same native source builder; ambient
occlusion maps and authored AO nodes compose with those native shaders. Plain
AO-only materials retain their existing fixed profile, including ArrayCamera.
Transmission and dispersion still need their scene-color protocol;
see [THREE_NODE_PROGRAMS.md](./THREE_NODE_PROGRAMS.md).

Ordinary `ArrayCamera` rendering is admitted on this native WebGPU route, with
at most 256 non-reversed perspective or orthographic child cameras. The parent
selects layers and sorting order from the union of child frustums; each object
then draws through its layer-compatible children in source order. Child
viewports use top-left coordinates, logical canvas units scaled by DPR, and
physical pixels on render targets. Color/depth/stencil clear once per render.
Texture backgrounds respect child viewports and layers; 2D background UVs span
the full target. Directional backgrounds retain their perspective-camera limit.

Direct native draws with explicit child rectangles normally use one WebGPU
pass. Viewport changes follow the captured draw order, including overlapping
views and both sides of transparent materials. Equal uniform blocks can share
a slice after a byte comparison. Observed pass operations, framebuffer copies,
storage bindings and insufficient uniform capacity retain separate spans.
Set `scene.batchDisjointViews: false` to exercise the original separate passes.
An explicit `true` retains view-major order for proven disjoint batches.

Each `render()`/`renderAsync()` captures the array's child identities, matrices,
layers and viewports at call time, so deferred preparation cannot replace an
earlier request's views with later camera edits. Public matrix and projection
updates follow the pinned native renderer. This does not admit nested arrays
or multiview/XR cameras.

## Native compute from object render callbacks

The native node-material path admits synchronous `renderer.compute()` calls
from `Object3D.onBeforeRender` and `onAfterRender` when the complete dispatch
resource set is disjoint from every earlier captured parent draw and the active
render target. A before-render callback can therefore produce storage consumed
by its current draw; later callbacks can dispatch into independent resources.
The retained source callback still receives its original receiver and arguments.

Compute keeps the pinned backend's submission order: its separate encoder
submits before the enclosing render encoder. Buffer, indirect-argument,
sampled-texture and attachment aliases remain checked before any queue effect,
including a second check after source binding getters. Unknown earlier resource
histories remain refused. Registered geometry prerequisites retain their
existing unchanged-residency sharing rules; ordinary object callbacks do not
inherit that permission.

Prepare pipelines outside the callback with `compileComputeAsync()` as needed.
Calling that asynchronous preparation method inside an object callback remains
refused because its resource capture may happen after the parent scope ends.
Nested texture writes retain their existing restriction.

Once initialized, `compute()` preserves the source's synchronous `undefined`
return value, including when earlier rendering defers its submission.
`computeAsync()` still observes its own submission and public `compute()`
override without waiting for unrelated rendering queued afterward. A compute
call before initialization retains its source Promise.

Disposing a `ComputeNode` after its dispatch has been accepted does not cancel
that queued work. The accepted request retains its shader, binding snapshots and
resource histories until submission and release, matching the source's already
submitted dispatch. Reusing the node after disposal initializes a new generation
without replacing earlier queued uniforms. Disposal during capture or unfinished
asynchronous compilation remains rejected, and renderer disposal still stops
submission. The existing retained-entry owner releases retired uniform storage
after its last accepted use.

The focused guards and recording-device integration cases pass under Node:
`node --test tools/ingest/three_node_capture.test.mjs
tools/ingest/three_renderer_geometry_compute.test.mjs`. They cover same-draw
storage production, independent later dispatches, captured uniform versions,
submission order, callback exceptions, and resource-overlap refusals.
`node tests/e2e/webgpu_renderer/native_callback_compute.mjs` compared the
general WebGPU renderer with pinned r186 WebGPU on Chrome 159.0.8154.113
(Metal). The before-draw and interleaved cases each matched seven checkpoints
byte for byte, 688,128 RGBA bytes in total, with zero GPU or browser errors.
Both verified synchronous callback order and exact GPU storage values while
the public CPU arrays stayed unchanged. The fixture constructs each renderer
directly. Automatic route selection and performance require separate checks.

## Native Scene lifecycle

Native `Scene.onBeforeRender` and `Scene.onAfterRender` now surround the retained
source object lifecycle. The before-hook runs after automatic world/camera
updates and raster selection, and before background, material and draw-list
capture. Position changes inside it need the same explicit matrix update as
pinned r186 to affect that render. The active render-object dispatcher is fixed
before this hook; changing it selects the next call's dispatcher.

Callbacks receive the original root, camera and selected working target. Public
target changes survive the callbacks, with output conversion selecting its final
target before the after-hook. A canvas change in the before-hook selects the
backend surface while retaining the earlier raster context. Nested before-hook
renders precede the parent; nested after-hook renders follow its output passes.
The after-hook sees restored render context and NodeFrame render ID and can
change or detach the accepted scene without rewriting its retained draws. An
after-hook exception preserves that already accepted work. Preparation never
replays either callback, including the asynchronous initialization path.

Native `compileAsync(root, camera, targetScene)` initializes and advances the
source frame before its before-hook, compiles the requested root, and uses a
distinct target scene for additional lights and background. Its hook and material
environment owner is the root when that root is a Scene, otherwise the target
Scene; the hook's scene argument remains the original root. Compilation does not call
the Scene after-hook or submit graphics draws. Source native material render
hooks remain inert, matching the pinned renderer.

Native `renderer.debug.getShaderAsync(scene, camera, object)` supports the pinned
shader editor's asynchronous inspection API. It invokes the public
`compileAsync(object, camera, scene)`, preserving initialization, scene callbacks,
override materials, selected targets and compilation errors, then returns
`{fragmentShader, vertexShader}`. Prepared objects expose the exact WGSL strings
used by their native GPU modules, without reconstructing a second shader or
submitting a preview draw. Fixed materials use one combined WGSL module for both
stages; authored TSL materials expose the separate pinned builder outputs.

Inspection also constructs source node state for hidden, layer-excluded and
frustum-culled objects, as the pinned debug API does, without making them visible
or invoking draw-frequency updates. Transparent DoubleSide materials retain
their original side and default-pass construction. Warm inspection reuses the
prepared programs; graph invalidation, material disposal and renderer disposal
keep their existing lifecycle behavior. Shader and resource admission bounds
still apply. `three_renderer_shader_inspection.test.mjs` checks actual module
strings, pinned builder output, public compilation/error behavior and zero
graphics submissions with a recording device. This adds a renderer/tool service;
the full H1 Inspector routing boundaries above remain unchanged.

Hooked scenes use the complete native draw capture and its existing resource
bounds. Ordinary rigid geometry shares its retained upload history with later
hooks. Attributes already owned by the separate fixed shadow, instancing,
deformation or mixed-list paths retain their explicit transition guard.
Bare non-renderable Object3D roots do not acquire Scene
callbacks. `three_renderer_scene_hooks.test.mjs` checks callback order, nested
work, selector edits, immutable GPU bindings and exception retention using actual
pinned source objects and a byte-accurate recording device; these are command
and lifecycle checks, not pixel or performance results.

## Queued ordinary native scene state

Shadowless rigid meshes, lines, points and sprites keep accepted world matrices
with their existing fixed geometry and material captures. Each queued render can
therefore use a different object transform or camera without a later update
rewriting earlier GPU inputs. This includes reflected winding, sprite centers,
rotations and counts, and native ArrayCamera child views. Submission does not
overwrite the objects' public matrix caches with an earlier queued transform.

Complete ordinary fixed scenes also retain their hierarchy, layer masks, group
and object render order, and standard light values. Removing a mesh after
`render()` leaves its accepted draw intact; adding one affects later calls.
Light colors, intensity, attenuation, world positions and target matrices survive
edits or removal while preparation is pending. These captures share the existing
pending-byte budget and keep the original objects as public/cache identities.
Geometry upload generations and fixed shaders retain their existing owners.

Fresh ordinary directional/spot shadow scenes can now enter the existing
source-ordered native capture before their first upload. Rigid meshes with
ordinary untextured built-in materials, Basic/PCF shadows and an ordinary camera
retain each accepted receiver and caster transform, material color and geometry
generation, including casters outside the main camera's frustum. Later node
companions and shadow toggles keep the same upload owner; unrequested CPU edits
cannot replace its GPU-visible bytes.

That ownership starts even when the first frame has no active receiver, caster
or shadow light, or the light is on another layer. Activating those participants,
installing render callbacks and adding node companions later preserves the prior
upload history, partial update ranges and queued transforms. Disposing and
reusing geometry starts fresh residency while preserving its public identity.

The narrow admission checks source descriptors before reading candidate values
and leaves unrelated application annotations untouched. Custom hooks, accessors,
material arrays, clipping, broader geometry and established fixed upload histories
keep their existing routes. The new path shares the existing source shadow-class
cache and pending-capture resource limits.

Established separate fixed shadow, instancing, deformation and mixed native/fixed
owners retain their existing transition boundaries.
`three_renderer_fixed_snapshot.test.mjs` checks the actual queued GPU matrices,
light buffers, draw membership, shadow captures and retained upload routes with
the recording device.
It does not establish additional pixel parity or a performance result.

## Public render-list sorting

Both renderer surfaces implement `setOpaqueSort()` and `setTransparentSort()`.
Passing `null` restores the source default; `sortObjects = false` bypasses the
comparators. Callback items retain source `id`, `object`, `geometry`, `material`,
`groupOrder`, `renderOrder`, `z` and original `group` identities, plus WebGL's
`materialVariant` or the native clipping context. The transparent comparator
orders WebGL's transmissive and transparent lists separately, and native
transmission's back-face list before its complete transparent list.

Native custom-sorted scenes share one source draw capture, including ordinary
material companions. Comparators run before object/node updates, and the accepted
draw order survives asynchronous preparation without replaying callbacks. Each
queued WebGL call retains its comparator references and sorting flag; comparator
execution follows that route's existing prepared-bridge lifecycle. JavaScript
closures remain application-owned. `three_renderer_sorting.test.mjs` compares
the pinned render-list callback traces and recorded GPU draw order, including
material groups, canvas/target queues, reset, disabled sorting and errors.
These are source/command correctness checks, not pixel or performance results.

## WebGL-authored ArrayCamera transmission

Ordinary WebGL `ArrayCamera` scenes support the existing physical-material
transmission profile through each child camera. Each child has a source
transmission target sized from its viewport and `transmissionResolutionScale`.
All child transmission passes precede all main child draws, following pinned
r186 order. Back-face and main draws sample their own child's resolved image;
sharing a material across views does not share the wrong sampler binding.

Target identity is shared across canvas and explicit-target scene bridges for
the same public renderer, source scene and camera. Different source scenes retain
separate maps, as `WebGLRenderStates` does. Destination-specific programs remain
local, and shared target storage is released after the last scene bridge.

Preparation finishes before custom sort callbacks and draw callbacks execute.
Comparators run once; offscreen callbacks receive the original child camera,
the selected transmission target, source clear/tone state and the temporary
viewport state. Object layers are checked at each draw. Renderer state, child
viewports and temporary material-side changes are restored after failures;
accepted callback effects are never retried. A callback that introduces an
unprepared child identity, target extent or back-face variant encounters an
explicit preparation boundary. Resizing between render calls is supported.
Empty arrays and scene overrides skip transmission passes.

`three_renderer_webgl_arrays.test.mjs` exercises distinct per-child GPU bindings,
source callback and custom-sort order, live layers, viewport resizing, target
identity across destinations, scene separation, front-face shader hooks and error
restoration using pinned source objects and the real scene bridge. These are
recorded-command and source integration checks; this addition has no browser
pixel or performance result. Existing shader/material boundaries remain in
force; BatchedMesh composition is described below.

## WebGL-authored batched ArrayCamera draws

The WebGL-authored route supports `BatchedMesh` through each child camera's
source culling and transparent sort order. The existing camera-major draw order,
bottom-left viewports, layer checks and source callbacks remain intact. Each
child can request different indirect-ID, matrix and color texture uploads.

GPU copies preserve those uploaded versions and replay them immediately before
the corresponding native draws. No CPU readback is involved, and versionless
CPU edits remain stale on the GPU as they do in the source renderer. A final
camera with no visible instances still leaves its requested texture uploads
resident. History buffers share the texture byte budget, are reused across
steady frames, and retire before preparation grows source residency or when
the scene owner is disposed.

`three_scene_array_batching.test.mjs` checks submitted texture bytes, callback
updates, stale CPU edits, empty final views, buffer reuse/disposal and combined
memory limits. `node tests/e2e/webgpu_renderer/program_array_batching.mjs`
matches eight source checkpoints exactly: opposite/reordered views, culling,
layers, callback updates, versionless edits, an empty final view and resize.
Chromium 151.0.7922.34 / SwiftShader matched all 210,432 RGBA bytes and callback
traces with 73 native draws and zero GPU/browser errors.

## WebGL-authored BatchedMesh transmission and shadows

Batches now participate in the program route's transmission and shadow passes.
Opaque batches appear behind physical glass, and transmissive batches render
their required back faces before their main draws. Directional and point-light
shadow passes select batch instances for each shadow camera, including each
point-light face. Source callbacks run once per logical object/pass, with one
native draw and a captured `_gl_DrawID` per selected subdraw. Shadow draws retain
the source `onBeforeShadow`/`onAfterShadow` lifecycle without adding material
render callbacks.

Every pass captures uploaded indirect-ID, matrix and color textures through the
existing bounded GPU history buffers. Later cameras and callbacks cannot replace
the data consumed by earlier draws; versionless CPU edits retain their source
staleness. Copies occur between render passes, preserving accumulated depth and
color, and the latest uploaded texture state is restored for subsequent source
work. This composes with ArrayCamera transmission targets and ordinary main
draws. Source geometry/group admission is checked before batch expansion; an
admitted ordinary draw range does not clip individual batch subdraws.

`three_scene_array_batching.test.mjs` and
`tests/three_program_shadow_targets.test.mjs` check pass/face texture histories,
selected ranges, callbacks, indexed/nonindexed draws, material groups and empty
faces through the existing recording seams. The focused browser comparisons are
`tests/e2e/webgpu_renderer/program_batch_transmission.mjs` and
`tests/e2e/webgpu_renderer/program_batch_shadows.mjs`; they use the unchanged
WebGL parity envelope of 12 channel levels and at most 2% outlying pixels.
Chromium 151.0.7922.34 / SwiftShader matches all 294,912 shadow RGBA bytes exactly
across 12 checkpoints. The 12 transmission checkpoints pass with at most
25/6,144 outlying pixels (0.41%, below 2%; maximum channel difference 43).
Both comparisons match source callback/instance traces and report zero GPU or
browser errors against source commit `148ef33ecb6d2502ff796d4554abd1549c95d519`.
Existing shader, material and shadow-map profile limits remain in force. This is
retained-JavaScript program preparation with owned WebGPU rendering, without a
performance claim or a claim of complete physical-material/shadow coverage.

## WebGL-authored spherical-harmonic light probes

Ordinary `LightProbe` objects select the retained r186 ShaderLib programs for
lit materials on the owned WebGPU backend. The source lighting path sums all
nine spherical-harmonic coefficients from each visible, camera-layer-selected
probe, scaled by its intensity. Ancestor visibility, live coefficient changes
and light-state capture before object render callbacks retain source behavior.
Adding a probe to an already prepared shadow scene also prepares the source
program shadow owner before drawing the new lighting combination.
`LightProbeGrid` volumes still require their separate per-object selection and
texture ownership path and remain explicitly unsupported on this surface.

`three_renderer_webgl_probes.test.mjs` compares Lambert, Phong, Standard and
Physical material uniforms with the pinned `WebGLLights` implementation and
checks the generated probe shader, visibility, layers, callback timing and live
shadow-owner transitions.
This is source and recording-device evidence; browser pixel equivalence and
hardware performance have not been measured for these cases.

## Public PMREM generation for WebGL-authored applications

After `await renderer.init()`, the public
`PMREMGenerator.fromEquirectangular()` and `fromCubemap()` methods execute the
retained r186 conversion and GGX shaders through F3D-owned render requests. They
return real CubeUV `WebGLRenderTarget` objects; a compatible explicit destination
retains its identity and can be sampled or read back. Source pass state, filter
uniforms and ordinary input pixels are captured before the call returns, so
queued bakes retain independent accepted inputs. Disposing an input or the
generator after acceptance preserves those reads; private filter snapshots and
destination bridges retire after submission drains without retiring the returned
output.

A panorama or cube first uploaded through this path retains the same accepted
history when later used as an ordinary map or background, including Source-sharing
aliases and unmarked CPU edits. An input already resident in the separate
automatic WebGL scene texture pool refuses instead of reconstructing its prior
GPU bytes. Custom input upload callbacks and ordinary GPU-written copy
destinations are outside this detached-input profile; render-target inputs use
the existing GPU target owner and its lifetime guards. Texture-input calls before
initialization retain their previous delayed behavior.

`fromScene()` executes the retained source's six camera views,
sigma pre-blur and GGX filtering into a real CubeUV target. A single immutable
scene generation serves all six captured cameras, preserving accepted transforms,
material values, lights, shader uniforms and CPU instance matrices/counts while
later edits and disposal proceed. Actual pinned `RoomEnvironment` and `Sky`
inputs are covered. The WebGL helper ignores `options.renderTarget` for this
method, so the returned output remains a newly allocated source target. Calls
before initialization return that same real target synchronously and capture all
six views, sigma filtering and scene state before device acquisition completes.
They enter the renderer's existing FIFO. Geometry histories bind to the real
device before ordinary renderer uploads; a conflicting batch releases all newly
acquired claims. Disposal cancels pending work and releases captured payloads.

The admitted scene profile comprises rigid, skinned and morphed meshes, CPU instances,
lines, line segments, closed line loops, points and sprites, ordinary source materials,
texture-free and admitted textured shaders, and unshadowed lights, with a solid or
absent background. Scene material overrides retain the original materials' visibility,
sorting and `allowOverride` selection; the selected override's values and sampled maps
are captured independently for every queued bake. Primitive captures preserve source
topology, group/draw ranges, point size, sprite center/rotation and selected upload
histories through later edits and disposal. Sprite selection does not compute bounds
on its shared geometry. Skinned captures retain call-time bone worlds,
inverse binds, bind mode and bind matrices, including shared skeletons and
detached bones outside the captured hierarchy. Each accepted cube face preserves
the source's synchronous skeleton update and bone-texture creation behavior;
queued draws use a private palette through the existing ShaderLib or GPU
deformation route. Later animation, source disposal and generator retirement do
not change an accepted pose. Private palette residency is reused across captures
and participates in the existing capture budgets and retirement lifecycle.

Ordinary per-mesh morph captures require position targets and admit matching
normal and RGB/RGBA color targets, including normalized and interleaved inputs.
Each accepted bake retains its influences independently. Target bytes follow
the pinned `WebGLMorphtargets` first-use cache: same-count CPU edits, same-layout replacements
and `needsUpdate` do not refresh the atlas; a changed target count or geometry
disposal starts a new generation. Queued generations retain their bytes through
source disposal and share the existing snapshot budget. Private geometry
residency resets between generations without replacing the public object.
Skinning composes with these morphs. The existing ordinary-renderer/PMREM
geometry ownership boundary still requires disposal before transferring a
previously uploaded geometry; this does not infer an unknown prior morph atlas.

Initialized scene bakes also capture ordinary Basic,
Lambert, Phong, Toon, Standard, Normal, Matcap and depth material maps. Source
shader assembly/reflection and material uniform refresh select the actual
sampled inputs; hidden draws and inactive map properties cannot establish a
texture history during later preparation. A normal map suppresses the source's
bump sampler, and Toon gradients are sampled only when a direct light invokes
their source helper. The existing sampled-texture owner
captures immutable pixels, sampler history and decoded-image readiness. UV
offset/repeat/center/rotation/matrix values are retained independently of upload
versions, so unmarked UV changes remain visible while unmarked pixel edits stay
GPU-stale. Disposing an input after acceptance preserves the bake. One prepared
descriptor remains with each shared captured image until its last owner retires,
preventing re-upload between queued uses of the same accepted image.
Scene admission uses the sampled owner's existing synchronous transaction: a
later map's rejection restores earlier upload histories, and original Sources
are registered for ordinary consumers only after the complete capture succeeds.

Unlit `ShaderMaterial` and `RawShaderMaterial` scene captures also admit sampler
uniforms and literal-indexed sampler arrays when every declared sampler
contributes to one fragment output. The source ESSL proof accepts direct texture
samples, positive sums and scales, float-uniform gains, and constant interior
`mix` weights; it checks the preprocessed program, including GLSL3 outputs.
Uniform wrappers, arrays and numeric controls retain their accepted values,
while textures share the existing upload history, partial updates and disposal
lifetime. Undeclared texture properties do not establish upload history. Dead or
unproved sampler use, retained `needsUpdate: false` uniforms, renderer-owned
lighting uniforms, `dfgLUT`, and skinned `boneTexture` collisions remain explicit
boundaries. Reflection alone cannot establish which declarations are GL-active.

One Texture per Source is admitted within each scene bake. Aliases across
successive bakes and ordinary consumers share the existing uploaded history;
simultaneous aliases need per-face upload ordering and remain explicit. Texture
inputs before device initialization, shaders outside this sampler profile, Physical
material accessors, environments/overrides, custom render or shader hooks, custom
sorting, shadows, transmission, per-instance morph textures, batched meshes, LOD, wireframes,
lines, points and sprites also retain explicit boundaries. Skinning requires
ordinary source skeletons and four-component skin attributes. Custom skeleton
methods, altered bone-texture uploads, and palettes aliased as material uniforms,
maps, geometry inputs or morph targets require per-face source effects and remain explicit
boundaries. These restrictions
keep unsupported mutable state from being silently read after acceptance.

Captured geometry follows WebGL first-upload, version and partial-range history.
Only meshes selected by visible ancestry, layers and at least one cube frustum
advance those histories; hidden or culled inputs retain pending updates. Index
uploads retain source material/draw selection. Unmarked edits preserve the last
uploaded bytes, while source geometry/instance disposal starts a new history.
An attribute already resident in a separate ordinary WebGL scene owner requires
source geometry disposal before moving between owners. This includes the fixed
GPU skin/morph deformer: its copied inputs reserve the original attribute owners
before asynchronous preparation and release them on source geometry disposal,
owner disposal, cancellation or failed preparation. It cannot silently introduce
unmarked CPU edits when moving to or from PMREM. These histories persist across
generator retirement like source renderer attributes, and remain bounded by the
snapshot owner's budgets.

The new output's normal depth storage is initialized to the source value of one
before the six views load it with `autoClear = false`. Private background boxes,
scene bridges and ping-pong targets retire only after all active GPU waits release
them, including concurrent application waits and generator disposal. Returned
output targets retain their independent lifetime.

`compileCubemapShader()` and `compileEquirectangularShader()` now retain r186's
conversion-material construction and capture translated shaders before
asynchronous initialization. They return `undefined`, as the source methods do,
and validate modules on the owned device without allocating input textures,
draw geometry or render pipelines, or submitting a render. Later conversion
draws reuse the exact warmed GPU modules through `gpu_program_modules.mjs`.
Its per-device LRU retains at most 256 entries and 16 MiB of source strings;
failed modules are evicted and device loss clears residency. Generator disposal
preserves accepted warmup; renderer disposal cancels pending work. Validation
failures remain observable through the existing renderer error boundary.

The native renderer also exposes the source `compile` accessor, which returns
`compileAsync`. Native compilation now honors source frustum and layer
selection. Its pinned PMREM helpers use empty, culled geometry, so both public
warmup methods complete without compiling GPU programs, matching r186. Native
cube/array loading states are also admitted through the shared sampled-texture
owner. The native loading and subsequent real cube/panorama atlas comparisons
are described in [THREE_NODE_PROGRAMS.md](THREE_NODE_PROGRAMS.md).

The new module-cache and public-warmup suites pass all ten tests, covering
device isolation, eviction, retry, cancellation, pre-initialization capture,
actual conversion-module reuse and the native compile alias. The public PMREM
browser comparison below now also verifies that all four warmed modules are
consumed by subsequent cube and panorama pipelines.

Ten recording-device regressions cover source filter uniforms, destination
reuse, queued versions, Source aliases, accepted disposal, callback isolation and
repeated generator cleanup. Twelve generators can reuse one live output while
each disposed generator leaves zero private snapshot roots or dispatcher entries.
The adjacent snapshot/PMREM run passes 40 of 42 tests. Its two native clear-count
assertions, `native queued Color clears retain each accepted value` and
`pre-init native rendering captures background selection with deferred node updates`,
also fail with all five changed production modules replaced by their pre-change
versions; they remain existing failures.

`program_public_pmrem_targets.mjs` compares nine real source/candidate checkpoints
(221,184 RGBA bytes) for panorama and cube inputs, original-panorama background
reuse, marked updates, explicit output reuse and GPU input targets. Three direct
background/map history checkpoints are byte exact. Chromium 153 software-GPU
execution reports zero browser/GPU errors; at most 6 of 6,144 pixels in any
checkpoint exceed channel delta 12 (0.0977%, within the existing 2% gate). The
largest individual channel difference is 34. This is tolerance-based rendering
evidence, not a hardware-performance measurement.

The focused scene PMREM, existing public PMREM, shader warmup and pass snapshot
suites pass **49 tests** (10, 10, 6 and 23 respectively). The
`three_renderer_pmrem_scene.test.mjs` cases exercise actual source
RoomEnvironment/Sky capture, source attribute-range oracles, visibility/layer/
frustum history, disposal-based owner transfer, pre-allocation budget rejection,
and concurrent GPU waits across size changes and generator disposal. Startup
regressions cover adapter-gated scene acceptance, queued edits/disposal, cancellation
and atomic device-history claim rollback.

The later primitive/override extension passes **52 scene and texture tests**,
including four new regressions for the public queued primitive path, source
visibility/layer/frustum upload selection, selected point/sprite/override maps and
three queued override generations with original-material sorting. This checkpoint
uses the pinned source classes and a recording device; new browser pixels and
hardware performance have not been measured for these cases.

`tests/e2e/webgpu_renderer/program_public_pmrem_scene.mjs` compares five
source captures against both initialized and pre-initialization candidates
(**10 checkpoints, 245,760 RGBA bytes**): RoomEnvironment with sigma
0 and 0.35, a queued room with changed instances/light/material/capture position,
and two Sky uniform/sigma states. Source assertions establish that those edits
visibly affect the result. The existing channel-delta-12 / 2% pixel gate is
unchanged; both startup paths have over-threshold counts of 9, 5, 54, 1 and 0
of 6,144 pixels, at most
**0.879%**. The run used Chromium 153.0.8010.0/SwiftShader, the pinned r186 inputs
and `general-webgpu`, with zero browser/GPU errors. This is tolerance-based
rendering evidence, not exact equality or a hardware performance result.

`three_renderer_pmrem_textures.test.mjs` adds ten recording-device regressions
for accepted map versions and partial updates, UV controls without `needsUpdate`,
hidden/layer/frustum selection, eight material families, cross-bake Source
aliases and ordinary consumers, disposal/reuse, and explicit ownership/callback
boundaries, inactive-to-active sampler transitions, rejected asynchronous image
preparation, and atomic rollback when a later map fails admission. All ten and the ten
existing public texture-PMREM tests pass. The
older sampled-owner suite passes 24 of 25 tests; its unsupported-source assertion
at `tests_three_compute_textures.mjs:341` fails unchanged against the previous
implementation.

`tests/e2e/webgpu_renderer/program_public_pmrem_textures.mjs` compares eight
textured source/candidate atlases (**344,064 RGBA bytes**) in Chromium
153.0.8010.0/SwiftShader, using the same r186 pin and `general-webgpu` route.
Basic and Phong/normal maps, unmarked pixels, live UV transforms, Source aliases,
marked uploads and two queued CanvasTexture paintings are exercised. Five
checkpoints are byte exact; the other three each differ in one channel by one.
No pixel exceeds the unchanged delta-12 gate, and there are zero GPU/browser
errors. This establishes correctness in the tested software-GPU environment,
without a hardware performance claim.
The same runner also matches actual source texture-upload activity in **21
material/light cases**, including opaque/cutout alpha, depth, normal versus bump,
ambient/direct/hemisphere lighting and Toon gradients. The source still uploads
several mathematically dead output samplers in that driver; those histories are
preserved rather than inferred from their apparent contribution to the image.

## Custom tone mapping for WebGL-authored programs

The WebGL-authored facade admits `THREE.CustomToneMapping` through the source
material programs. The application-defined `CustomToneMapping(color)` function
in the live `ShaderChunk.tonemapping_pars_fragment` compiles through the runtime
GLSL-to-WGSL path, with the original `toneMappingExposure` uniform and material
shader hooks. It executes before output encoding and blending. Materials with
`toneMapped = false` bypass it, and ordinary render-target draws keep the
source's no-tone-mapping, linear-output behavior.

Queued requests retain their tone operator and exposure. Canvas requests in the
existing callback-free material/pass capture profile also retain an ordinary
string-valued `tonemapping_pars_fragment`, so queued custom curves can change
A-to-B-to-A without overwriting earlier draws. Both source cache keys and final
compilation use that private value; application ShaderChunk state is never
replaced. Use `material.needsUpdate` when changing the source.

Object/material shader hooks, custom sorting and accessor-backed tone chunks
keep their existing live evaluation boundary. If a captured scene gains hooks
before preparation or submission, its private chunk override is discarded.
Other ShaderChunk/ShaderLib and ordinary material shader sources also remain
live. Finish the earlier
`renderAsync()` before editing those sources when its earlier behavior must be
retained; this is not a snapshot of all application shader state.

Custom operators cannot use the fixed whole-image HDR output pass. Invalid or
unsupported custom GLSL fails explicitly without replacing the canvas owner.
A renderer that has already entered the existing whole-image HDR fallback also
rejects a switch to custom tone mapping, preserving its framebuffer history.
Native WebGPU custom output operators remain unsupported.

`three_program_custom_tone.test.mjs` compares compiled programs with the pinned
`WebGLProgram` source and checks actual submitted shader/uniform records for
source edits, shader hooks, bypasses and queued transitions. These are compiler
and recording-device checks, not rasterized-pixel or performance measurements.

## Floating-point WebGL output and renderer effects

`createWebGLRendererClass(THREE)` admits `outputBufferType: HalfFloatType` and
`FloatType`. Its output owner follows the pinned `WebGLOutput` sequence: render
the scene into working-linear floating-point storage, run the selected effects
through half-float ping-pong targets, then draw the source `RawShaderMaterial`
for tone mapping and output transfer. The ordinary program compiler translates
that shader into WGSL, including its exposure uniform. All scene, effect and
output draws execute through the new WebGPU owner. Intermediate quantization
and sampling boundaries remain distinct; no effect is fused.

`renderer.setEffects(effects)` accepts the standard source pass chain. The first
`isRenderPass` effect owns the scene draw, even when that effect is disabled;
otherwise the renderer supplies the scene image. Effects run in source order,
skip `enabled === false`, and swap only when `needsSwap !== false`. They receive
the source's undefined delta time. `NoToneMapping` with no effects bypasses this
output owner, and explicit offscreen targets retain their ordinary rendering
path. Setting effects on the default byte-output renderer emits the source
error; including an `OutputPass` emits the source warning about the automatic
final conversion. Removing the chain with `null`, `undefined` or an empty array
retains the source behavior.

Construction-time routing admits fresh literal arrays of source-verified
standard passes, including conditional disabling with `null`. Mutable or
escaping effect arrays, custom pass receivers and replacement methods retain
the exact backend; this is not a general exemption for callbacks receiving a
renderer.

The existing required-pass snapshots capture camera, object, material, shader
uniform and shadow inputs before an effect restores or changes them. Changing
effect uniforms, enabled state, output tone mapping or exposure between queued
renders does not overwrite an earlier accepted frame. Recognized output-target
resizes retain older image generations until queued scene writes and sampled
effect/output reads finish. The multisampled scene image resolves before
single-sampled effects, and renderer disposal releases private targets,
geometry and material without disposing application-owned passes.

This composition route currently requires ordinary callback-free scene and
camera state. Scene/object/material render hooks, shader compilation hooks,
custom sorting and unsupported capture shapes fail explicitly before output
selection or effect callbacks begin. With a leading `RenderPass`, the outer
scene and camera update the renderer's shadow maps before the effects run.
The effect's own scene and camera supply its color image. One-shot shadow
updates retain their accepted caster pose and layer selection, including when
the first effect is disabled. The same captured-shadow material and light
restrictions apply as for camera-mutating postprocessing passes.

`three_renderer_webgl_output.test.mjs` compares the helper's pass order, target
swapping, resize notifications and final shader with pinned `WebGLOutput`, and
records actual native draw descriptors and uniform bytes. Its regressions
cover both scene precisions, MSAA, signed backgrounds, queued controls and
resize, first-pass suppression, diagnostics, removal, disposal and callback
admission. `tests/e2e/webgpu_renderer/webgl_hdr_effects.mjs` performs the
separate browser comparison against actual source WebGL canvas pixels.

Chromium 158.0.8127.0 / SwiftShader passed 34 source/candidate checkpoints and
79,872 RGBA bytes across both scene precisions. Thirty-two frames matched exactly;
the resized effect frame for each precision had nine channel bytes differ by
one, within the unchanged maximum channel tolerance of two. The run reported
zero browser/GPU errors and exercised bypass, Reinhard/ACES/linear tone mapping,
linear/sRGB output, one/two effects, disabled/non-swapping effects, a first
RenderPass rendering a different scene, resize and effect removal. Four frames
move a shadow caster visible only to the outer camera and compare the composed
receiver pixels with upstream. Eight frames use a physical caster and receiver
with the pinned TAA and UnrealBloom passes, including successive temporal
accumulation updates after the caster moves. The runner
uses a separate GPU process for canvas readback, as the native HDR runner does.
This is software-adapter rendering evidence, not a physical-device performance
result.

## Logarithmic depth for WebGL-authored programs

`createWebGLRendererClass(THREE)` admits `logarithmicDepthBuffer: true` on
canvas and render-target draws. `renderer.capabilities.logarithmicDepthBuffer`
reports that constructor setting. The source ShaderLib programs execute their
original logarithmic-depth chunks through the ESSL-to-WGSL compiler, including
the fragment-depth output. Authored ShaderMaterial programs retain their own
chunk choices and uniform overrides.

The camera coefficient keeps r186's exact JavaScript expression,
`2 / (Math.log(camera.far + 1) / Math.LN2)`, and updates independently of program
compilation. Perspective shaders use the source logarithm; orthographic shaders
keep their source fragment-coordinate depth. Sampled depth attachments therefore
expose the same authored values to later effects. Cameras remain in the WebGL
coordinate system.

All affected materials select their source program, including the existing
deformation and shadow-program routes. The separate whole-image HDR fallback
cannot replace this route: it reports the existing tone-mapping admission error
if a source program is unavailable. Native WebGPURenderer depth modes retain
their existing behavior.

`three_program_log_depth.test.mjs` verifies built-in/custom shader compilation,
camera coefficients, authored uniform precedence and actual facade submissions.
`node tests/e2e/webgpu_renderer/program_log_depth.mjs` compares unchanged r186
WebGL output and owned WebGPU color/depth attachments. Chromium 151.0.7922.34 /
SwiftShader passed 22 exact checkpoints and 540,672 RGBA bytes: a large depth
range where linear depth loses foreground separation, changed camera far planes,
authored shaders, orthographic cameras and sampled one-half/one-quarter depths.
Both enabled and disabled modes were compared, with zero GPU/browser errors.
These are correctness results, not physical-device performance measurements.

## Reversed depth for WebGL-authored programs

`createWebGLRendererClass(THREE)` admits `reversedDepthBuffer: true` on canvas
and render-target draws. Both `capabilities.reversedDepthBuffer` and
`state.buffers.depth.getReversed()` report the owned mode. Source programs use
the zero-to-one clip volume selected by r186's `EXT_clip_control` path, preserving
their projection values and sampled depth without an additional GL-to-WebGPU
depth conversion. Raw point programs use the same near-plane clipping rule.

The source camera enters reversed mode when its program uniforms are packed,
after the object's before-render callback and before its after-render callback.
Fullscreen and cube-face snapshots preserve captured camera values, lens and
view offsets while publishing that same one-way transition to the original
camera. Program cache identity includes
the clip-depth convention even when raw shader text is unchanged. Raster state
uses all eight entries of r186's reversed comparison table, including its
Never/Always and Equal/NotEqual swaps. Polygon-offset slope factors reverse sign
while offset units retain the source value. Canvas, target, shadow and transmission
depth attachments use the matching clear value. PCF shadow samplers use the
source greater-equal comparison; Basic and VSM retain their source shader paths.

`three_program_reversed_depth.test.mjs` covers the comparison table, source/raw
shader cache separation, point clipping, actual canvas/target submissions and
cold/warm fullscreen and six-face cube camera snapshots. `program_reversed_depth.mjs` compares
ordinary and reversed modes against unchanged r186 WebGL on a host with
`EXT_clip_control`: large depth ranges and changed far planes, built-in and
authored shaders, orthographic cameras, all depth functions, point clipping,
positive/negative polygon-offset slopes, all cube faces and their public camera
projections, directional Basic/PCF/VSM shadows and point Basic/PCF shadows.

Chromium 151.0.7922.34 / SwiftShader passes all 76 checkpoints, comparing
1,228,800 RGBA bytes and 36,864 sampled depth values. All sampled depths and
camera observations match exactly. Seventy-five checkpoints are exact; the
reversed directional VSM checkpoint differs in 48 channel bytes by at most six,
with no pixels outside the existing tolerance. GPU and browser errors are zero.
This verifies the direct facade and this source host; automatic application
routing, hosts without the source extension and physical-device performance
are not established by this comparison.

`program_batch_transmission.mjs --reversed-depth` additionally compares
opaque geometry, glass back faces and transmission sampling in two ArrayCamera
views, including live callback uploads and versionless edits. All 12 checkpoints
and 294,912 RGBA bytes pass the existing channel-12 / two-percent pixel budget;
the worst outlier fraction is 20 of 6,144 pixels (0.33%), with maximum channel
difference 43. Callback/instance order matches exactly, with 160 native draws
and zero GPU/browser errors on the same host.

## Preserved WebGL-authored canvases

`createWebGLRendererClass(THREE)` admits `preserveDrawingBuffer: true` with
`autoClear: false`. Painting, motion trails and layered composition retain their
encoded color, depth and optional stencil contents across browser presentation
turns. One-sample and four-sample draws use the same owned history; multisample
color resolves into its single-sample presentation source after each draw.

The owner initializes fresh attachments to transparent black, depth one and
stencil zero before the first load. Each submitted frame copies the resulting
color texels into a newly acquired canvas texture. There is no CPU readback or
extra tone/color/alpha conversion in this presentation path. Scissored clears,
independent attachment clears and source alpha blending operate on retained
storage. Changed dimensions allocate fresh history; old attachments retire only
after their submitted work completes, and their overlap counts toward the
existing memory budget. Failed preparation before attachment use presents
nothing; already issued partial draws remain visible if a later callback fails.

Preserved canvases keep per-material shader tone mapping. A material requiring
the separate whole-image HDR fallback reports its existing
`THREE_SCENE_TONE_MAPPING` error before replacing the canvas owner: moving
encoded history into a linear output target would discard or reprocess earlier
pixels. This boundary also applies to clearing frames because scissors and
independent clear masks can retain history. Native WebGPURenderer output is
unaffected.

`node tests/e2e/webgpu_renderer/program_preserved_canvas.mjs` compares the pinned
WebGL renderer with actual new-backend canvas pixels after separate animation
frames. Chromium 151.0.7922.34 / SwiftShader passed 30 exact checkpoints and
123,904 RGBA bytes across one and four samples: first-load initialization,
opaque trails, alpha accumulation, retained depth, `clearDepth`, scissored clears,
empty loads, changed dimensions, same-size `setSize` and same-value pixel ratio.
There were zero GPU/browser errors. These are rendering-correctness results,
not physical-device performance measurements.

## Straight-alpha WebGL-authored canvases

`premultipliedAlpha: false` now admits the WebGPU program route. Source draws,
blending, clears and framebuffer copies use the original plain 8-bit encoded
drawing buffer. A final fullscreen pass multiplies RGB by alpha into the
premultiplied page image without changing the owned source image. It performs
no color transfer, tone mapping, filtering or CPU readback. The clear-color
path preserves alpha and follows the pinned `WebGLBackground`/`WebGLState`
construction option, including when the renderer's `alpha` option is false.

One and four samples, scissored/layered rendering, deferred animation tokens,
`preserveDrawingBuffer`, framebuffer copies and resize share the existing
attachment owner. Direct calls identify the current browser drawing buffer
through weak texture-identity tokens, so calls before presentation retain their
contents and a new browser buffer initializes transparent black/depth one.
Swapchain handles are still reacquired for each use; none are retained across
host turns. The extra owned color image counts against the attachment budget.
Preparation that never borrows attachments leaves the page image untouched.

This path keeps per-material shader tone mapping. Incompatible whole-image HDR
fallback remains an explicit error before replacing the owner, as it does for
preserved canvases. Ordinary native WebGPURenderer output is unchanged.

The focused canvas/facade/session/framebuffer suites pass 119 tests. New checks
execute the actual pinned clear-color code and inspect recorded render, copy,
resolve and presentation commands, including both byte formats and lifetime
boundaries. These checks do not execute WGSL or establish browser pixel parity;
that requires a capable browser lane.

## WebGL-authored output color spaces

The WebGL-authored route accepts linear sRGB and registered Display-P3 /
linear Display-P3 output in addition to sRGB. Register the pinned addon color
definitions with `ColorManagement.define` and set `renderer.outputColorSpace` as
in the source application. Non-sRGB canvas draws use their actual ShaderLib or
authored shader programs, including source primary conversion and transfer,
before blending into a plain UNORM attachment. Clear colors and solid backgrounds
use the source `Color.getRGB` output conversion before premultiplication. Public
render targets retain their independent working-linear shader output.

Each accepted draw retains its output selection during deferred preparation.
The native canvas uses the source definition's `drawingBufferColorSpace`.
Changing that gamut resets drawing-buffer color/depth/stencil history, including
an A-to-B-to-A change with no draw in B, as required by the
[WebGL drawing-buffer contract](https://registry.khronos.org/webgl/specs/latest/1.0/#DOM-WebGLRenderingContext-drawingBufferColorSpace).
Changing only the transfer within one gamut preserves existing attachments and
`preserveDrawingBuffer` history. These operations share the existing render FIFO.

Synchronous output-space mutation inside draw, shadow, sorting, shader-compile or
program-cache-key callbacks explicitly requires exact execution; it cannot queue
a delayed reset behind the draw whose attachment it changes. Unregistered color
spaces preserve the source lookup error. Non-sRGB output also requires the source
program path rather than a previously selected whole-image HDR fallback.

`node --test tools/ingest/three_renderer_webgl_color_spaces.test.mjs` compares
generated programs and clears with the unchanged pinned `WebGLProgram` and
`WebGLBackground`, and records queued output, display configuration, history
reset, offscreen behavior and callback boundaries. Canvas-owner regressions cover
the actual configuration descriptors. These are source/recording checks;
rasterized browser parity and hardware performance remain separate gates.

## Deferred multi-viewport WebGL animation frames

The WebGL facade retains one drawing buffer for each accepted
`setAnimationLoop` callback, including when `preserveDrawingBuffer` is false.
Cold shader/scene preparation can cross several browser presentation turns;
all canvas renders and framebuffer copies accepted by that callback keep the
same private frame token. Each presentation copies the accumulated owned color
into a freshly acquired swapchain texture. A later callback starts transparent
black, depth one and stencil zero, so this does not turn the default canvas into
a permanently preserved buffer. Explicit `preserveDrawingBuffer: true` retains
its existing cross-frame behavior. Manual render calls outside these callbacks
keep their direct presentation lifetime; straight-alpha canvases use the owned
encoded buffer and final alpha conversion described above.

The existing canvas owner allocates history color lazily on the first actual
attachment use. Warm callbacks reuse that storage; resize, in-flight old
attachments and MSAA resolve storage remain charged to the existing byte budget.
Stopping/replacing an animation loop does not invalidate work already accepted
with its token. Deferred draw callbacks and public framebuffer copies inherit
the accepted frame, without retaining a swapchain texture across host turns.

The legacy program raster also matches GL's disabled depth test: fragments do
not write depth when `depthTest` is false, even if the material's depth mask is
true. The private mask state retains that mask for later clears and draws.
This prevents fullscreen backgrounds from occluding later model passes.

The extended `program_preserved_canvas.mjs` passes all 42 checkpoints and
175,104 RGBA bytes exactly on Chromium 151.0.7922.34 / SwiftShader, including
12 default-canvas animation checks at one/four samples. One cold callback spans
five actual presentation textures while retaining four viewports and depth;
warm/new-shader frames, a partial next frame, resize and queued work after loop
stop also match source. The existing 30 explicitly preserved-canvas checks stay
exact, with zero GPU/browser errors throughout.

The unchanged original H6 `webgl_postprocessing_advanced` application now builds
and renders all four quadrants through owned WebGPU with its real assets; the
model remains visible across three controlled frames with no missing assets or
GPU/browser errors. This is functional application evidence, not complete
numerical closure: full-page comparison still has differences concentrated in
FilmPass grain, and hardware performance remains unmeasured.

## WebGL-authored framebuffer snapshots

`renderer.copyFramebufferToTexture(texture, position = null, level = 0)` now
copies post-render color into an ordinary `THREE.FramebufferTexture` on the
WebGL-authored route. Later MeshBasicMaterial maps and ShaderMaterial samplers
read the same owned GPU image. Canvas and admitted render-target sources retain
their selected face/layer and mip; `level` selects the destination mip. Positions
use physical bottom-left pixels and only their `x`/`y` fields, while the copy
extent comes from the destination image at that mip.

Copies preserve the destination's public type and versions. The admitted RGBA
channel precision and storage color encoding must match the source: byte color,
half-float color or float color, with matching linear/sRGB storage. Native BGRA
canvas storage is copied as RGBA channels. Integer-coordinate
GPU texel reads preserve the source row convention and raw encoded values without
CPU readback, tone mapping or a second color conversion.

Producer draws, copies, requested mip initialization and consumers share the
existing submission queue. A queued consumer retains its original framebuffer
generation when later calls replace that allocation. The owner captures only
its private generations; it does not traverse application metadata to find them.
Explicit borrowed texture bindings retain precedence. Copies do not regenerate
lower mip levels; source-requested initialization generates them before its copy.

The destination's `onUpdate` runs synchronously during requested initialization.
It can change the selected source target or prevent the copy by throwing; copy
position and extent retain their earlier source reads. Acknowledged texture
versions follow the source, including a version change inside that callback.
Ordinary-camera draw callbacks can also copy the currently bound framebuffer.
The renderer submits the preceding draw prefix before initialization or copying,
then resumes later draws with color/depth/stencil load operations. A first-draw
copy observes the current clear. Earlier draws remain readable when initialization
throws; the extra F3D queue fence also reports that failed operation. Callbacks
execute once and no CPU readback is involved. Changing the active attachment
during this operation and ArrayCamera callback copies remain outside this slice.
WebGL depth snapshots, unmatched color
precision/encoding and the whole-image linear HDR fallback also retain explicit
admission errors.

`three_renderer_program_framebuffer_copy.test.mjs` has twelve focused cases for
ordering, generation lifetime, callback effects, source versions, mip timing and
format refusal. The affected framebuffer, canvas and target suites pass 174
additional checks. `node tests/e2e/webgpu_renderer/program_framebuffer_copy.mjs`
matches 19 source checkpoints and all 58,368 RGBA bytes exactly in Chromium
151.0.7922.34 / SwiftShader, with zero GPU/browser errors. This includes ordinary
material consumption, two producer-copy-consumer chains without intervening
waits, source resize, cube/array selection, matching half-float storage, raw sRGB
copies, initialization retargeting, before/after-draw copies, a clear-only prefix
and source-visible partial drawing after an initialization exception. No
hardware-performance claim is made.

## Callback direct draws and Lensflare

The WebGL-authored `renderBufferDirect(camera, scene, geometry, material, object,
group)` now executes ShaderMaterial and RawShaderMaterial draws inside an active
ordinary-camera callback. Programs and geometry first discovered inside the
callback register synchronously with the existing native owners. Every accepted
direct draw submits before the call returns, so later copies and callback
exceptions observe its actual pixels. Native validation scopes close before
returning to application code; delayed validation failures remain observable.

This enables the unchanged pinned `Lensflare` addon: save the scene color, draw
the depth-tested occlusion quad, copy the occlusion result, restore the saved
color, then draw each flare element. The new backend owns all GPU work; the
source addon and shader semantics remain intact. Cold first use requires neither
pre-running callbacks nor an explicit compilation call.

Direct draws retain their difference from normal object rendering: they do not
invoke object/material render hooks, update the caller's public model-view
matrices, or invent an extra pass for a DoubleSide material. Consecutive calls
keep custom uniforms and samplers GPU-stale until the source requests an update
or switches program, material or camera. Per-object matrix values retain their
source upload boundaries. Queued rendering also restores the accepted target,
face and mip while its callbacks run, then restores the caller's later selection.

Admission currently requires an unchanged active attachment, an ordinary camera
and shader materials. Standalone direct calls, ArrayCamera/BatchedMesh direct
interleaving and shadow/transmission callback contexts remain outside this
profile. After an exception following submitted work, the existing scene bridge
requires preparation before reuse; the target's already-drawn color remains
readable and the F3D queue fence reports the failed render.

The affected real-owner suite passes 170 uniform, point, stencil, index, restart
and framebuffer/direct cases; subsequent uniform-retention checks pass 45 cases
and all 15 public copy/direct cases pass after the queued-target regression was
added. Older mock-target and obsolete stencil-refusal assertions reproduce their
failures on unchanged main and were not changed by this feature.

`node tests/e2e/webgpu_renderer/program_lensflare.mjs` compares the actual addon
against pinned WebGL. Chromium 151.0.7922.34 / SwiftShader matches all nine
checkpoints and 135,168 RGBA bytes exactly, including cold hidden shaders,
full/partial occlusion, movement, offscreen/behind-camera culling, resize,
scissored history and a callback exception after direct drawing. All 17 callback
events, 14 framebuffer copies and 35 direct draws match, with zero GPU/browser
errors and the owned `general-webgpu` route. Hardware performance remains
unmeasured.

## Standard composer stencil masks

The pinned r186 EffectComposer, MaskPass/ClearMaskPass and BloomPass use a
compiler-private stencil adapter on the owned WebGPU renderer. Dependency and
source fingerprints authorize only their finite state expressions; original
classes, exports and `instanceof MaskPass` identities remain intact. The H6
`webgl_postprocessing_advanced` graph now selects `general-webgpu`. Changed
sources, custom or mutated passes, open import graphs and arbitrary native
context/state consumers retain exact routing. Ordinary `getContext()` still
refuses on the owned renderer; no GL context is fabricated.

Per-renderer state captures explicit pass changes around accepted renders and
resolves material changes in actual draw order. Color/depth locks preserve
contents during mask clears. Stencil locks suppress test/write-mask setters,
while comparison/reference/operation setters remain live, including those from
stencil-writing materials. Composer's NOTEQUAL copy preserves the outside of
each pingpong image, and ClearMaskPass restores ordinary full-frame effects.
Pre-activation stencil draws, queued frames, failed requests and cancellation
retain ordered state without replaying source callbacks.

Mask raster variants reuse prepared shaders, geometry and texture bindings.
The existing program-mesh owner caches immutable bindings, charges them against
its capacity, and keeps earlier queued draws alive. Ordinary renderers do not
allocate pass capture tokens until a verified pass activates the adapter.

`program_composer_masks.mjs` compares both stored composer buffers with pinned
source. Its first 14 checkpoints cover normal and inverse masks, two masked
swaps, depth-failing mask geometry, color and depth preservation, inherited
stencil tests, full and scissored partial clears, ClearMaskPass, resize and
queued controls. On Chrome 159.0.8154.113 all 28 images matched exactly on
Metal. On SwiftShader 23 matched exactly and five differed by at most one
channel unit. Full H6 application and hardware performance remain separate gates.

MaskPass/ClearMaskPass also compose with Basic, PCF and VSM shadow prepasses,
including every point-light face. Accepted color/depth locks govern their
clears and draws. Shadow maps have no stencil attachment; clear and material
changes still advance logical stencil state in source order for later main
rendering. Immediate caster and VSM raster validation participates in renderer
completion. Focused recording-boundary tests compare these transitions with
pinned WebGLShadowMap/WebGLState and exercise asynchronous pipeline failure.
The next nine browser checkpoints use an offscreen directional-light caster
and a half-screen mask. They compare locked targets, a shadowed receiver
and an unmasked control for Basic, inverse PCF and VSM. All 18 SwiftShader
images matched exactly. On Metal, each Basic masked image differed over the
12-unit tolerance at 38 of 3,200 pixels on the two nearest-sample boundaries.
The other 16 images differed by at most one unit. A separate 126×126 map
control moved those boundaries off pixel centers and matched exactly. The
test keeps the original 128×128 case and 2% limit.

Within the existing pass-capture domain, masks also compose with physical-material
transmission prepasses. Ordinary MeshPhysicalMaterial selection retains its live
`reflectivity` alias without evaluating it during capture; changed accessor
descriptors and callbacks retain their existing boundaries. The WebGL
constructor's stencil option selects the
offscreen attachment independently of the destination target and later public
property changes. Captured color/depth locks and source-ordered stencil changes
govern both opaque and back-face transmission draws. Both native clear phases
retain their source order, including the background's unlocked write-mask reset.
Queued calls retain their clear flags, background and original clear RGB/alpha;
immediate callbacks continue to observe live renderer controls. A locked partial stencil
clear uses a full-target replace draw that preserves unselected bits and ignores
the stencil comparison without writing color or depth. Cached raster variants
and partial-clear pipelines participate in renderer completion; asynchronous
validation failures remain observable and failed clear pipelines cannot be reused.
Recording-boundary checks execute the pinned transmission functions,
WebGLBackground and WebGLState to compare clear/draw state and callback order.
The last four `program_composer_masks.mjs` checkpoints compare locked, masked,
unmasked and opaque views of a red wall behind a physical glass plane. All eight
stored images matched exactly with and without `--stencil` on Chrome 159
SwiftShader and Metal. The transmission profile retains multisampled opaque
depth/stencil for back-face rendering, while pinned WebGL invalidates those
contents after resolve; this extension does not establish equivalence for reads
of those undefined source contents.

Locked partial stencil clears now use the existing native clear-draw path with
an immutable eight-bit write mask. Unselected stencil bits survive; color/depth
locks, target scissors, multisampling and accepted queue order remain intact.
Whole-target clears cover the attachment independently of the next draw's
viewport. Mask variants reuse pipelines, and clear uniforms participate in the
renderer memory budget and disposal. The 17 recording-device tests in
`animation_render_state.test.mjs` passed, including six partial-clear cases.
The 20 pass-state tests and all four new renderer-facade cases also pass. Two
other facade failures reproduce against the pre-change implementation. Both
partial-clear checkpoints above matched exactly on SwiftShader and Metal.

## Bloom, depth of field, temporal accumulation and supersampling

The pinned `UnrealBloomPass`, `BokehPass`, `AfterimagePass`, `SSAARenderPass` and
`TAARenderPass` now execute through the owned WebGPU renderer. Their original
classes, shaders, blur chains, accumulation weights and pingpong targets remain
source JavaScript. Complete dependency fingerprints authorize these consumers;
changed shaders, custom subclasses, replaced methods and escaped instances
retain exact routing.

SSAA and TAA temporarily jitter a camera and restore it before returning. Their
verified scene-render expressions now enter a private capture scope so every
accepted draw keeps its own projection. Ordinary callback-free perspective and
orthographic cameras also retain their accepted matrices. Public reversed-depth
transitions still update the original camera, including its projection inverse.
Custom projection methods and callback-bearing scenes keep their established
ordinary rendering path; required supersampling capture explicitly refuses
them. Custom sorting and batching remain outside this supersampling capture
profile.

Required scene captures now compose ordinary rigid, CPU-instanced, skinned and
morphing mesh shadows with the pinned SSAA and TAA passes. Directional, spot and
point lights use updating `BasicShadowMap`
or `PCFShadowMap` through the existing program shadow owner. Each accepted draw
retains the camera projection, light/target transforms and color, shadow camera
and settings, caster transforms, hierarchy, layers, geometry uploads and bounds.
Casters outside the viewing camera remain eligible for the light's frustum.
Source shadow cameras and update flags advance at acceptance; deferred work
uses private views and leaves subsequent public edits intact. Replacing a
light's shadow between queued requests retains both accepted public map owners.

Point lights retain all six cube faces, source distance-material inputs and
square map allocation. Their accepted public camera, translation matrix and
frustum match the pinned source's final negative-Z face. A distance reset to
zero retains the previously accepted far plane; subsequent light/camera edits
cannot replace an earlier sample's pose. Shadow cameras also retain their
accepted scale, including nonuniform transforms.

Instanced shadow and color draws share the accepted count, matrix/color streams,
geometry and culling bounds. Ordinary shadow-only uploads also join the renderer's
shared attribute history, so a later captured pass preserves partial updates and
GPU-stale bytes instead of exposing CPU edits without `needsUpdate`.

Skinned and morphing shadow draws share the color packet's private skeleton,
bind matrices, morph weights and atlas generation, including per-instance morph
textures. Shared skeletons retain the source's once-per-frame palette update.
Casters outside the color camera prepare their depth program's bone and morph
textures independently of color visibility. Automatic LOD retains the accepted
level and hysteresis selection for both depth and color draws; queued work does
not replay that selection onto the application's newer public state.

Shadow passes use the original caster material even when the source pass selects
a color/depth override. A wireframe override retains both the derived color
edges and the original shadow triangle indices. This bounded capture requires
ordinary caster materials and default shadow hooks. Alpha cutouts,
alpha-to-coverage depth variants and displacement maps retain each accepted
map's pixels, upload-version gate, sampler and independent UV transform, plus
the material's alpha threshold and displacement scale/bias. Unmarked CPU edits
remain stale. Repeated SSAA/TAA samples can share a physical GPU binding while
retaining their own descriptors and shader values. Selected shadow maps use the
existing sampled-texture owner; hidden materials do not acknowledge an upload.
Accepted leases survive source disposal and release on submission or cancellation.

These snapshots cover shadow inputs. Ordinary built-in color-material values
and maps keep their existing live preparation behavior; a later color upload
through the same Texture cannot replace an earlier shadow snapshot. Distinct
Texture aliases sharing one Source, upload callbacks and prior residency in a
separate scene texture owner remain explicit capture boundaries.

Directional and spot
VSM shadows retain the source depth and two blur passes, including queued
`radius`/`blurSamples`, receiver-only shadow geometry, original `mapPass`
ownership and VSM/PCF transitions. Unallocated point-light VSM maps retain the
source warning and skip; captured point VSM with an existing map remains an
explicit boundary because its behavior depends on prior shadow-map type.
Captured shadow passes also retain Line, LineSegments and LineLoop casters,
plus wireframe meshes. Source line-loop closure, material groups and draw
ranges follow the existing program geometry path. Wireframe edge versions are captured independently from triangle-index
uploads, including a solid scene override over an originally wireframe caster.
VSM still includes receiver-only geometry; sprite and non-renderable hierarchy
shadow flags are ignored as in the source. Queued poses, partial uploads and
accepted generations survive subsequent edits and disposal.

Captured passes accept point-cloud casters and receiver-only VSM Points when
every Points draw uses a one-pixel stock material after the renderer pixel
ratio. Perspective attenuation and an earlier point draw of unverified size
on the renderer prevent admission. The r186 depth and distance programs omit
`gl_PointSize`. In Chrome 159.0.8154.113, SwiftShader carried the preceding
draw's point size into such a program, while Metal drew a single pixel.
With three-pixel color points, the SwiftShader Basic/SSAA comparison missed
24 of 408 interior receiver pixels. Ordinary point rendering is unchanged.

With `F3D_PASS_SHADOW_KINDS=points`, the one-pixel case passed the existing
full-frame and isolated receiver checks across Basic/VSM and SSAA/TAA.
All 20 frames per backend passed. None of the 1,660 SwiftShader or 1,686
Metal interior receiver pixels exceeded 12 channel units.

Captured passes retain frozen and manually updated shadow histories at both
the renderer and light levels. Each accepted call keeps its update flags,
shadow matrix and complete shadow-camera pose. A one-shot update publishes the
source's flag/camera effects before the next synchronous pass call; a frozen
call leaves those effects alone. Shadow-only off-camera geometry and textures
do not acknowledge uploads until an update actually reads them. The update
selection uses accepted ancestor visibility, light layers and automatic LOD
results, so an excluded light cannot consume a frozen caster's pending upload.
Cold frozen
directional, spot and point lights wait for an update before allocating a map.

Physical program-shadow maps belong to the renderer and are shared across its
scene/target owners. A frozen receiver on another target, or an explicit sample
of a public shadow depth/color texture in a later scene, reads the same GPU
image. Disposing the producing target does not invalidate queued consumers.
Retained map generations survive source disposal and are released with the
renderer; target disposal releases only its local programs and geometry.
Custom shadow cameras/materials/callbacks and clipping remain explicit
refusals for required shadow capture.
Their existing ordinary rendering routes retain their separate support.

The captured-shadow, deformation and ordinary program-shadow suites exercise
recording-device behavior, including unchanged source-generated VSM programs and
source camera effects. The browser comparison accepts
`F3D_PASS_SHADOW_MAPS=basic,vsm`. A Chrome 158 SwiftShader Basic/SSAA run
compared five accepted frames for each of Line, LineSegments, LineLoop and
wireframe casters against pinned source Three.js. All four stayed within
the existing full-image tolerances. A subsequent four-kind run passed all
isolated receiver-shadow checks, including wireframe, with zero pixels over
tolerance and no GPU/browser errors. The instanced baseline matched exactly.
Chrome 159.0.8154.113 with SwiftShader completed all 140 automatic frames
across both shadow maps, SSAA and TAA, and all seven caster kinds listed below.
All passed the fixture's 12-channel-unit, 2% pixel limits. Forty-five matched
byte for byte. The largest outlier count was 59 of 6,144 pixels for a queued
Basic/SSAA LineSegments frame. Across 28 isolated receiver regions, four of
10,212 pixels exceeded 12 units. There were no GPU or browser errors.
Software rasterization establishes no hardware-performance claim.

`three_renderer_postprocessing_shadows.test.mjs` and
`three_renderer_postprocessing_deformation.test.mjs` execute the exact-source
SSAA and TAA transforms through the production facade, scene bridge, compiler and
shadow owner. Recording-device regressions inspect both depth and color uniform
bytes across queued camera/light changes, caster removal, off-camera geometry
uploads, shadow replacement, override indices, changed bounds, reversed depth,
animated poses and LOD selection. The point-light cases execute the unchanged
pinned `WebGLShadowMap` traversal as an independent six-face command oracle and
compare public camera state plus submitted distance/depth/color uniforms. They
also cover Basic/PCF filtering, queued distance changes, cube-map replacement,
reversed depth, instance upload histories and TAA accumulation. The shadow suite
also compares source-generated alpha/displacement shader and uniform bytes,
queued texture versions, UV transforms, hidden-material uploads, disposal and
failed-capture rollback. The source/candidate
browser suite `tests/e2e/webgpu_renderer/program_postprocessing_shadows.mjs`
covers SSAA/TAA with instanced, skinned, morphing, Line, LineSegments, LineLoop
and wireframe casters, including an isolated receiver-shadow comparison.

`three_renderer_postprocessing_shadow_updates.test.mjs` compares manual update
flags and public camera/matrix effects against the unchanged pinned
`WebGLShadowMap`. Recording-device checks verify queued receiver matrices,
independent global/light gates, cold maps, unconsumed upload ranges, physical
map identity across targets, producer disposal and public depth sampling.
With `F3D_PASS_SHADOW_UPDATES=renderer,light`, Chrome 159.0.8154.113
(SwiftShader) reproduced all ten 64×64 Basic/SSAA frames byte for byte on
the general WebGPU route against pinned r186 WebGL. Both the renderer and
light gates covered an instanced caster, a frozen map, a requested refresh,
a target switch and an isolated receiver check. All 284 interior receiver
pixels matched in each scope, with no browser or GPU errors. This result
covers that software-rendered fixture only.

Rigid `InstancedMesh` objects with ordinary Float32 matrix and RGB color streams
now participate in these captures, including the verified AO and outline scene
draws. Each accepted call retains its instance count, uploaded streams, object
world matrix and hierarchy selection through asynchronous preparation. Ordinary
callback-free instance draws use the same capture boundary, so queuing a later
pass cannot replace an earlier draw's instance bytes. Source disposal starts a
new public upload history while already accepted samples keep their private
data and views.

One renderer-owned instance history connects ordinary GPU residency and captured
passes. First uploads, increasing versions, partial update ranges and r186's
range-merging behavior preserve the source-requested bytes; unmarked CPU edits
remain stale. Default upload callbacks, fixed storage and one instance per
attribute record are required for captured streams. Recording-facade tests
exercise actual SSAA samples, queued counts/colors, partial uploads and disposal;
browser pixels for this extension remain unverified.

Ordinary `SkinnedMesh` and per-mesh morph targets now participate in required
scene captures for the verified passes. SSAA samples, TAA histories and Outline
depth/mask draws retain their accepted bone worlds, inverse binds, bind matrices,
morph influences and geometry generations. Private skeletons use the pinned
matrix-based `Skeleton.update()` implementation. Source skeleton palettes update
once per selected skeleton per render, including projected meshes with invisible
materials; bone textures are created only for selected draws. Hidden, excluded
and culled meshes leave those public skeleton effects untouched.

Morph atlases share the ordinary source program's first-use history. Target
attribute edits and `needsUpdate` at an unchanged target count retain the old
atlas; count changes and geometry disposal establish a new generation. Queued
draws keep earlier generations and per-object weights through later animation,
source replacement and disposal. Accepted material visibility and jittered
camera projections also remain independent of later calls. Submission updates
private poses without rewriting later public bind-matrix state.

`InstancedMesh.setMorphAt()` animation also participates in required captures.
SSAA samples, TAA hold/accumulation draws and Outline depth draws retain the
accepted per-instance influence rows together with their instance counts,
matrices and morph-atlas generations. The pinned source supplies both absolute
and relative base weights. Ordinary draws and captured passes use one sampled
texture history from first use, preserving `Texture.version` and `needsUpdate`:
editing rows without requesting an upload leaves the acknowledged bytes stale.
Hidden, layered, culled and invisible-material instances do not establish a new
influence history. Refused FIFO admissions roll back unuploaded versions;
accepted leases survive source disposal and release when drained or cancelled.

This influence profile requires ordinary fixed Float32 `RedFormat`/`FloatType`
data textures with default sampling and upload helpers. Multiple meshes may
share one influence texture. Distinct simultaneous texture aliases sharing its
`Source`, and influence sources also used by material/background samplers,
require per-draw upload ordering and are explicitly refused. An input already
resident in a separate scene texture owner keeps its ordinary rendering route
but cannot enter detached capture. The pinned r186 Outline mask shader omits
`morphinstance_vertex`, so selected instanced morph masks retain that source
compilation limitation; its depth material supports these captured inputs.

`three_renderer_postprocessing_deformation.test.mjs` exercises the actual pinned
SSAA, TAA and Outline passes, comparing atlas bytes and morph weights with
`WebGLMorphtargets` and palettes with source skeleton math. It covers shared
skeletons, attached/detached binds, combined skinning/morphs, queued disposal and
renderer cancellation. The checks use a recording device; rasterized pixel
equivalence and hardware performance remain unmeasured. Private bone textures
retire after their final pending use, so later drained batches may need fresh
residency. Custom deformation hooks,
renderer-uniform overrides and palette aliases into geometry/material inputs
remain explicit boundaries for this capture profile.

Automatic `LOD` now participates in required pass captures, retaining selected
instance streams and skinned/morph poses across queued camera changes. The
retained source update preserves distance, camera zoom, hysteresis, nested
visibility and the ordering of Outline's temporary exclusions. Selection runs
on private level views; public visibility and current-level state publish only
when the request is accepted, and submission does not replay those effects.
Budget or queue refusals leave public LOD state untouched. Ordinary numeric
matrices, writable level visibility and direct child levels are required;
custom LOD callbacks, replaced source math helpers and accessor-backed inputs
remain outside this capture profile. Source-oracle and recording-device tests
cover the selection and submitted data; no new pixel or performance claim is
made for this extension.

The verified `EffectComposer.setSize()` body runs inside the existing target
owner's resize scope. Queued fullscreen draws retain their sampled target
generations, including bloom's basic-material screen copy, while preparation
and submission bind the same accepted images. Two queued resizes therefore do
not replace earlier color or temporal-history inputs. Retired generations stay
charged to the existing resource budget until their leases are released. This
does not copy GPU images to the CPU or introduce a second target owner.
Explicit disposal still invalidates accepted work; direct `pass.setSize()`
outside the verified composer scope requires draining pending work first.

`program_advanced_passes.mjs` compares the unchanged source passes with pinned
WebGL across 39 checkpoints and 476,672 RGBA bytes. It covers cold shaders,
queued controls, normal/inverse bloom masks, TAA reset and complete 32-sample
accumulation, plus two queued resizes for every family. Chromium 151.0.7922.34 /
SwiftShader differs by at most one channel value, with zero pixels outside the
existing WebGL tolerance and zero GPU/browser errors. Recording-facade tests
also inspect distinct SSAA/TAA projections, accumulation weights, blur direction,
depth-material selection, history identity, sampled dimensions and explicit
disposal. These checks establish these source-pass paths; full application
coverage and physical-device performance remain separate gates.

## SSAO and GTAO normal buffers, occlusion and denoising

The pinned `SSAOPass` and `GTAOPass` now select `general-webgpu` with their
original sampling kernels, noise textures, blur/Poisson denoise shaders and
output modes. Their complete pass, shader and noise dependencies are verified;
modified sources or shaders, replaced methods and open consumers retain exact
routing. Public quality controls and queued composer resizes use the existing
program and target owners.

WebGL `MeshNormalMaterial` now uses its source ShaderLib program. The native
node-material path applies a color conversion that the WebGL normal buffer
does not perform; sharing that path previously corrupted the AO inputs. The
correction preserves native node-material behavior and fixes the WebGL normal
display and sampled normal-buffer values together.

Both source passes temporarily hide points and lines for their normal/depth
draw, then restore the public objects. The private verified-pass scope now
retains that exact exclusion list and its descendants through deferred
preparation and drawing. It does not rewrite public visibility during
submission. Scenes without captured instances retain their existing ordinary
visibility and LOD selection behavior. Exclusions
use the existing material capture limits and release with the accepted request.
The required capture profile remains ordinary callback-free scenes/cameras
without shadows or custom sorting; unsupported capture fails before retaining
additional targets.

`program_ambient_occlusion.mjs` compares 27 source/candidate checkpoints and
330,752 RGBA bytes on Chromium 151.0.7922.34 / SwiftShader, with zero GPU/browser
errors. It covers raw AO, blur/denoise, depth, normal and diffuse outputs,
temporary point/line exclusion, queued quality changes and two queued resizes.
Twenty-five checkpoints differ by at most one channel value. Each 80-by-56
resize image has 34 pixels above the 12-channel threshold (0.759%, within the
existing 2% budget), with maximum differences of 124 for SSAO and 112 for GTAO.
This is tolerance-based equivalence, not byte-exact parity or a hardware
performance result. `SAOPass` remains on the exact route: its sinusoidal random
hash amplifies fullscreen interpolation differences at some image sizes, and
its numerical parity has not been established.

## Selection outlines and queued mask inputs

The pinned `OutlinePass` now executes its original selected-object depth/mask
draws, visible/hidden edge classification, downsampling, separable blur and glow
composition through the owned WebGPU renderer. Source and dependency
fingerprints authorize its finite visibility/stencil operations; original
classes and shaders remain intact, and changed or escaped consumers retain
exact routing.

Each verified scene draw retains its temporary visibility exclusions and
background selection. A shader override uses the existing pass snapshot owner
to retain its uniform values and sampled target generations. That keeps the
mask camera's near/far values and depth-comparison texture matrix associated
with the accepted draw, even when the application queues another selection,
camera pose or composer resize. Stable private material views reuse the
existing program caches and snapshot budgets. Ordinary unscoped materials keep
their existing live-uniform behavior.

`program_outline_pass.mjs` compares 17 source/candidate checkpoints and
201,728 RGBA bytes on Chromium 151.0.7922.34 / SwiftShader, with zero GPU/browser
errors. It includes intermediate masks/depth/edges, cold and warm camera
movement, queued selections and camera/frustum/control changes, two queued
resizes and empty selection. Cold output, mask and edges, the moved camera,
the first queued frame, queued resizes and empty selection are byte-exact.
Packed depth differs by at most two channel values and the third queued frame
by at most one. A multi-selection frame has five differing silhouette pixels
in its mask; blur/glow expands these to 53 output pixels above the 12-channel
threshold (1.73%, within the existing 2% budget; maximum difference 126).
These are the established lane's tolerance results, not byte-exact family
closure or a physical-device performance measurement. Required captured scene
draws retain the callback-free ordinary scene/camera profile described above.

## GPUComputationRenderer texture simulations

The pinned `GPUComputationRenderer` addon now runs its floating-point texture
simulations through the owned WebGPU program and render-target paths. Its
original class, synchronous `init()` and `compute()` methods, variable objects,
dependency lists and alternating targets remain retained source JavaScript.
Each variable reads the previous step's inputs while writing its own next
target. Queued calls retain their accepted uniforms and texture identities;
the resulting textures can feed ordinary vertex and fragment shaders without
an intermediate CPU copy.

The addon originally checks `renderer.capabilities.maxVertexTextures`. The
compiler verifies the exact r186 addon, resolved `Pass.js` and core/build bytes,
then lowers only that guard to a private vertex-sampling availability query.
Every admitted WebGPU device supports this operation. The native renderer is
identified by a private registry; public flags cannot establish this identity.
Actual source renderers still perform the original strict-zero comparison and
capability access. Public GL limits are not fabricated or exposed by this
adapter. Modified dependencies, open extensions, escaped instances and replaced
methods retain exact ownership.

`gpu_computation_renderer.mjs` builds the unchanged addon through production
routing and compares it with source WebGL. Ten checkpoints cover float32 and
float16 targets, two mutually dependent variables, cold initialization, queued
uniform changes, current/alternate histories, explicit texture resets, manual
filtering and vertex/fragment texture consumers. Chromium 151.0.7922.34 /
SwiftShader matched all **5,120 state components and 122,880 RGBA bytes
exactly**, with zero browser or GPU errors. The browser fixture retains the
existing WebGL image tolerance of 12 channel values over at most 2% of pixels;
this run required none of that allowance. Six source-proof and ownership test
groups also pass. These checks establish this addon execution path, not full
simulation-family closure or hardware performance.

## Multisampled target color resolution

Native four-sample targets support `resolveColorBuffer = false`. Rendering and
depth/stencil updates still use the multisampled attachments, while sampling,
copies and readbacks retain the last resolved color image. Single-sample targets
continue writing their color image directly. MRT applies the same selection to
every color attachment; array layers retain independent selections.

This follows pinned r186's descriptor cache: the first render or clear of a
target view records whether the flag is exactly `true`. Changing it afterward
does not alter that view until its residency is replaced by disposal or resize.
A previously unused array layer establishes its own decision. Compilation and
allocation alone do not select a policy. Ordinarily, scene-before hooks and sorting
precede selection. A fresh depth-bearing target with automatic depth clearing
disabled first selects its descriptor during the source's implicit depth clear,
before scene hooks. Accepted initialization follows the target's disposal epoch,
including queued array layers and sample-count changes. Object/node updates and
deferred preparation cannot change an already accepted decision. Requested mip generation continues using the
resolved color image, including when the current draw leaves it unchanged.

The WebGL-authored route follows its separate source behavior: rendering resolves
color regardless of this property, while manual clears keep the resolved image.
Native MSAA manual clears still begin and end a pass when no buffers are requested
or the requested depth/stencil buffer is absent; they can resolve color and
establish that view's descriptor.

### Native multisample storage

Native four-sample target renders honor the source's independent storage controls:

| Source property set to exactly `false` | Attachment behavior |
| --- | --- |
| `storeMultisampledColorBuffer` | Clear every color attachment, resolve when selected, then discard multisample color |
| `storeMultisampledDepthBuffer` | Clear and discard multisample depth |
| `storeMultisampledStencilBuffer` | Clear and discard multisample stencil |

The flags are read at each source begin-render boundary and captured with that
accepted request, independently of the cached resolve selection. Returning a flag
to its default resumes ordinary load/clear and store behavior without reallocating
the target. Single-sample targets and the WebGL-authored route keep their existing
policies. Manual native clears always store and ignore these render-only controls.

Discard forces the corresponding clear even with `autoClear = false`. Its color
value follows pinned Background/RenderContexts history: contexts share color by
attachment layout, MRT identity and nested call depth, while manual clears have
a separate context. Depth and stencil values retain their pre-scene-hook selection.
Authored MRT clear colors remain per attachment. Native attachment clears cover
the full attachment; the scissor rectangle constrains subsequent geometry.

ArrayCamera view spans retain all attachments across implementation-only pass
boundaries, then apply requested discards after the last view. Ordinary source
framebuffer-copy boundaries still end and resume the source pass with its requested
storage policy. Default-store frames gain no extra closing passes.

Focused target-owner, scene-capture, facade, draw-encoder and native ArrayCamera
tests cover lifecycle, callback ordering, queued reads, attachment operations and
the actual pinned WebGPU backend, Background and RenderContexts implementations.
These recording-device checks do not establish browser pixels or performance.

## Native multiple-render-target mip chains

Native 2D targets can render and sample mip chains on multiple
color attachments. Each attachment retains its own format, allocated mip count,
sampler and generation policy. Rendering an authored level binds that level on
every color and requires it to exist on every attachment; sampling, copies and
readback select the requested attachment's own levels. Four-sample targets render
at level zero and resolve before generating each selected color's lower levels;
authored nonzero-level rendering requires one sample.

Source `generateMipmaps` flags are captured per accepted render or texture copy.
Only the selected colors regenerate after that operation. Clear-only calls keep
lower levels intact, and changing a generation flag does not replace initialized
storage or erase other attachments. Copies into a generated level-zero color
complete its pyramid before subsequent consumers. Per-level depth attachments,
queued generation ownership and allocation overlap remain within the existing
resource budgets.

Public `readRenderTargetMipPixelsAsync` admission uses the selected color's
captured mip count and mip-local extent, including a secondary chain longer or
shorter than the primary attachment's chain. Invalid levels reject before
retaining a target or allocating native textures/staging buffers, even for an
empty rectangle. Legacy owners with only a primary mip count remain supported;
depth readback retains its separate single-level contract.

`native_mrt_mips.mjs` compares mixed sRGB-byte, linear-byte and half-float targets
with pinned r186, including authored overwrites, independent queued generation,
clear history, explicit LOD sampling and unequal color mip counts. Chromium
151.0.7922.34 / SwiftShader matches the stored and sampled texels exactly with
zero GPU/browser errors. That browser comparison covers ordinary 2D MRT.

Native 2D-array MRT now admits independent authored/generated color mip chains,
including per-layer generation, one/four-sample resolves and separate history
images. Native volume MRT admits independent authored chains: render levels must
exist in every attachment, while sampling, uploads, copies and readback can
select a longer chain on one color. Volume mip extents shrink in XYZ; depth
attachments retain their independent 2D/array allocation. The added production
owner/compute recording tests cover these paths, budgets and resize lifetimes;
they do not extend the browser pixel evidence above. Automatic native volume
mip generation remains excluded; WebGL-authored MRT follows its separate profile.

Native cube MRT accepts complete cube textures on every color attachment, with
independent formats, mip counts and captured generation choices across all six
faces. `CubeCamera`, native node sampling and typed face/mip readback use the
same target owner. A versioned mip reinitialization replaces only the changed
color, retaining sibling colors and depth content until their own lifecycle
changes. Replacement allocations and retiring images share the existing budget.
Initialized layout/format/identity changes outside that replacement profile fail
before discarding any existing attachment. The focused source/recording-device
tests establish these operations, not browser pixel parity or acceleration.
See [THREE_RENDER_TARGETS.md](./THREE_RENDER_TARGETS.md) for the current profiles.

## Native mipmapped pass histories

Native ordinary 2D PassNode histories keep a complete mip chain for each
physical current/previous color image, including independently selected MRT
attachments. History swaps change the selected image without moving texels or
discarding either pyramid. Dirty levels and cached filtering steps belong to
the physical texture; each accepted render captures its generation choices.
One- and four-sample histories resolve before filtering, and clear-only calls
preserve lower levels. Late history activation preserves the existing current
image. Public texture copies can consume either history role at an allocated
mip level without requiring that image to be filterable.

The existing target owner charges both complete resolved chains, base-level
MSAA storage and per-level depth attachments. Queued generations retain their
storage and byte charges across resize; changing generation flags does not
replace initialized images. The history borrow covers drawing, resolve and
selected filtering as one synchronous operation.

`native_history_mips.mjs` compares mixed half-float/byte histories with pinned
r186, including current/previous explicit-LOD sampling, queued complementary
generation flags, late attachment activation, authored lower levels and resize
while readbacks remain pending. All 14 checkpoints, 254 images, 33,784 components
and 54,600 stored bytes match exactly on Chromium 151.0.7922.34 / SwiftShader,
with zero GPU/browser errors. Hardware performance is unmeasured.

Native 2D-array histories retain all layers of each physical current/previous
image. Public PassNode subclasses can render several layers, sample their own
previous-frame layers during rendering, and expose them through the source
`getTextureNode().depth(layer)` and `getPreviousTextureNode().depth(layer)` API.
The subclass must preserve its layer count in `setSize()` and select each layer
when rendering; ordinary source PassNode sizing resets the target depth to one.
Independent MRT histories preserve their formats and late activation. Four-sample
histories retain a separate multisample image per layer and physical color;
ordinary or per-layer depth stays shared between the two temporal colors.

Single-color arrays also retain complete generated or authored mip chains for
both histories. A selected render view includes its physical image, layer and
mip level, while filtering updates every layer of only the selected image.
Recognized automatic subclass resizes preserve accepted older generations with
the same layer count until queued consumers and GPU work complete. Layer-count
changes and explicit disposal invalidate those generations. All array layers,
MSAA images, mip chains and private mip depth remain charged to the existing
target budget.

`native_history_layers.mjs` compares actual temporal accumulation in three layers
against pinned r186, with mixed half-float/byte MRT, four samples, generated mips,
late auxiliary-history activation and queued renders/readbacks across resize.
All 15 checkpoints, 261 images, 67,320 components and 114,672 stored bytes match
exactly on Chromium 151.0.7922.34 / SwiftShader, with zero GPU/browser errors.
The added layered MRT mip coverage described above is verified by owner
recording tests and is not part of this browser comparison. Sampled multisampled
array depth, cube histories and volume histories remain outside this profile.

Native 3D PassNode histories now retain complete current/previous volume images,
including independently authored MRT mip chains. Public PassNode subclasses can
render each mip-local Z slice while sampling their previous volume through a
standard Texture3DNode, then expose the current volume to the RenderPipeline.
The original PassNode texture cloning and rotation methods remain in control.
Each attachment uses a 3D view and the pass's depthSlice; swapping history does
not copy texels or reinterpret slices as array layers. These native targets
remain single-sampled, with automatic volume mip generation excluded.

Recognized effect resizes preserve accepted generations across XYZ changes,
including depth-only changes that alter the legal mip chain. Both physical
volumes remain charged until pending readers and GPU work finish; explicit
disposal still invalidates the generation. Forty-three focused owner and real
RenderPipeline recording-device checks cover temporal feedback, mixed-format
MRT, budgets, queued resizes and borrowed-pair retirement. This volume coverage
does not extend the browser pixel comparisons above or claim a speedup.

## Native temporal reprojection

The retained `TemporalReprojectNode` now executes its seed, resolve and history
copies through the native renderer. Its source graph, camera-jitter controls,
normal/depth histories and accumulation policy remain in the pinned addon.
Shared pipeline state accepts the source's first view-offset claim whether it
happens before or after `getSharedContext()`, including an inner effect first
built by a later material. Subsequent owner replacement or removal remains
refused. Generated contexts and texture-producing nodes still require their
existing construction and attachment checks.

The previous-normal texture is a source clone whose public `renderTarget`
pointer and `isRenderTargetTexture` flag still refer to its origin, although it
is not an attachment of that target. Detached 2D, cube, array and volume color
clones now get independent GPU storage through the existing sampled-texture owner. They retain
their public identity and shared `Source` without sharing their writable GPU
image. Allocation does not upload CPU pixels or invoke `onUpdate`; requested
versions reallocate, and copies use the existing GPU transfer path. Actual
attachments and registered PassNode history textures retain target ownership.

Cube clones retain the pinned constructor's null `renderTarget` pointer. Their
origin must first be registered by `initRenderTarget()` or normal target use;
only a registered attachment's Source establishes ownership for a null-pointer
alias. Cold unregistered cubes remain refused. Once recognized, a clone keeps
its private ownership across an unrequested Source replacement. Disposing or
reinitializing the original target does not dispose or rebind its clones.

Cube storage retains six faces at each mip, array layers retain their count,
and volume depth shrinks with each mip. Explicit face/slice copies preserve
captured extents and allocations across queued resizes. The native volume
allocation's generated mip count follows width/height, without filtering or
uploading CPU pixels. These are allocation and transfer capabilities, with no
new browser pixel-equivalence or hardware-performance evidence.

Source effect updates may retire their inspected private history textures while
older frames are queued. A synchronous update scope preserves only those
already accepted leases until their final use, matching the existing target
resize lifetime. Ordinary application disposal still invalidates queued uses.
Compressed detached color clones remain outside this allocation profile.
Native 3D base-level automatic mip generation remains an explicit copy boundary;
explicit copies into allocated lower levels are admitted.

The original recurrent-denoiser composition can update its temporal producer
directly through `NodeFrame`; already inspected nested producers now enter the
same history scopes while source frame deduplication stays in control. Tests
cover external denoiser feedback and four queued frames across resize, as well
as Gaussian blur composed with TRAA or temporal reprojection. Seven lifecycle,
eight focused pipeline and 87 native-copy checks pass (**102 total**, including
16 new regressions). The complete pipeline-file run did not finish: the direct
Node invocation exited with code 137, without an individual assertion result.
These checks use pinned source classes and recording devices; browser raster
equivalence and hardware performance remain unmeasured for this extension.

## Native render-to-texture composition

The retained `RTTNode`, including nodes created by `convertToTexture()`, now
registers its own output with the existing effect target-generation owner.
Automatic size and resolution-scale changes preserve each queued generation,
its accepted shader uniforms and the texture subsequently sampled by the outer
effect. Gaussian blur composed with TRAA or temporal reprojection can therefore
queue frames across resize before submission drains.

Source `autoUpdate` and `textureNeedsUpdate` control whether rendering and
automatic resizing occur. Frame deduplication uses the output texture, as the
inherited `TextureNode.updateReference()` requires; per-object UV-matrix updates
also retain their source lifecycle. Admission requires the retained RTT methods
and its own output attachment. Explicit application disposal still invalidates
pending work, and application-driven `setSize()` remains outside the automatic
source update scope.

Three new RTT regressions, the strengthened composed-blur regression and seven
producer lifecycle tests pass (**11 focused checks**). These verify accepted
resource identity, dimensions, uniform values, update controls and disposal on
recording devices; browser pixels and hardware performance remain unmeasured.

## Native planar reflector lifetime

Retained `ReflectorNode` updates preserve previously accepted target generations
when automatic resolution changes occur before queued renders drain. Each
update protects the existing target for its current source camera; it does not
create cameras early or grant unrelated map entries the same lifetime. Color
and depth samples keep their matching accepted generations, including MSAA
targets. Source mirror transforms, clipping and render-state changes remain in
the original implementation.

The original `NodeFrame` still controls FRAME/RENDER frequencies, bounce
suppression and `false` update results. Nested inspected producers use that
same lifecycle. The shared placeholder target is also protected during source
graph construction, including reflectors introduced by `Fn` and mirrors facing
away before their first output. Changed lifecycle methods retain the ordinary
NodeFrame route; explicit application disposal still invalidates queued uses.

`three_renderer_reflector.test.mjs` exercises these paths with the pinned source
builder and recording devices. It verifies resource lifetime and command
generation; it does not establish browser pixel parity or hardware performance.

## Registered native working and output color spaces

The native `WebGPURenderer` route accepts output spaces registered through the
pinned `ColorManagement.define()` API, including the optional `ColorSpaces.js`
addon's Display-P3, linear Display-P3 and extended-sRGB definitions. Registered
linear working spaces, including linear Display-P3 and Rec. 2020, also use the
native path. Ordinary materials select the retained source node builder so
working-space shading, including normal-material color conversion, agrees with
the final output transform. Output follows the source transfer and matrix
construction from the selected working space after tone mapping and before
alpha premultiplication. Disabling color management skips both the primaries
conversion and transfer. Unregistered or nonlinear working spaces remain
outside this profile.

Private framebuffers retain their source creation-time working-space tags;
linear primaries do not change the attachment format or introduce a conversion
image. Matching working/output spaces render directly, including MSAA and
signed half-float clears. Source output graph keys remain authoritative:
changing only global color management keeps a constructed graph, while changing
the output key away and back rebuilds its current conversion. Queued older
graphs retain their leases until their draws finish. Ordinary normal-material
scenes use the native owner from their first draw, including in linear-sRGB,
when their companion geometry fits the existing native deformation profile.
Later working-space changes retain their constructed normal shader; source
material disposal reconstructs it. Legacy normal-only morphs and nonstandard
skin palettes retain their established fixed owner. Unsafe promotion of an
already cached fixed normal conversion remains explicit, and a rejected
promotion leaves that previous route usable.

Queued draws and clears retain their accepted output profiles and exposure.
Changing only the output conversion replaces the final output program while
preserving linear scene color, depth and stencil history. Independent canvas
targets retain their own sessions, and native framebuffer copies continue to
read the same linear scene storage. Output matrices are captured before
asynchronous preparation and remain stable across explicit device recovery.

This preserves the pinned backend's canvas configuration: its effective display
color space remains sRGB. Selecting Display-P3 changes the source-authored
output transform; it does not establish physical wide-gamut display accuracy.
`native_color_spaces.mjs` compares actual canvas storage with unchanged r186.
The expanded working/output-space suite matches all 33,280 bytes across 21
cases and 33 presentations in Chromium 158.0.8127.0 / SwiftShader, with zero
GPU/browser errors. Cases include byte and half-float output, ordinary basic
and normal materials, signed/HDR values, tone mapping, alpha, MSAA, queued
working/output changes, cached graph reconstruction, live normal-material
working-space changes and retained drawing.
The earlier output-only 10-case, 16-presentation suite also matched all 15,872
bytes in Chromium 141.0.7390.37 and 151.0.7922.34 / SwiftShader. Hardware
performance remains unmeasured.

## Native depth texture copies

The native `copyTextureToTexture()` API copies between imported external depth,
ordinary detached `DepthTexture` storage and render-target depth attachments.
Every source/destination pairing uses the existing texture owner and its actual
GPU image. Later graphics samples, comparison graphs and compute loads observe
that same destination storage. Copies issue one raw GPU command, without shader
conversion, staging images or CPU uploads.

Native depth copies require equal formats and complete, equally sized 2D
subresources: one sample, one layer and mip level zero. Both endpoints retain
all native aspects, including stencil for the already admitted combined
depth-stencil owned formats. External inputs retain their existing depth-format
profile and require `COPY_SRC` or `COPY_DST` for their respective role. Owned
single-sample target depth allocations enable destination copies; MSAA allocation
flags remain unchanged. The source's public `image.width`/`image.height` are
required even with an explicit region, and destination `generateMipmaps` must
be false, matching the pinned API's image and mip-generation boundaries.

The renderer captures regions, endpoint generations and their lifetimes before
queueing the copy. A later external depth `needsUpdate` imports the next image
without redirecting an accepted copy. Disposal or target resize cancels queued
uses; submitted owned allocations retain their existing completion fences.
Different wrappers around one native depth image cannot copy onto themselves.
GPU validation failures remain visible through `waitForGPU()`.

`three_depth_texture_copy.test.mjs` checks the pinned raw-copy command, all nine
external/detached/target pairings, depth-stencil aspects, subsequent material and
compute bindings, queued replacement/cancellation, allocation usage and rejected
regions, formats, samples and permissions. These are recording-device command
and lifetime proofs; they do not establish executed depth/stencil pixel parity.

## Depth copies between layers

The explicit `copyRenderTargetDepthPixelsAsync(source, destination, options)`
extension can copy between distinct faces or depth-array layers of the same
native target. `sourceFace` and `face` select the source and destination; the
native owner also supports layered depth attached to volume color targets.
These copies preserve color, stencil and unrelated depth layers without allocating
a temporary image. Same-layer copies remain rejected, including nonoverlapping
rectangles and separate handles that alias the same physical depth image.

Submission uses the existing ordered transfer path. Accepted options and target
generations remain captured while queued; same-target copies hold one generation
lease, and cancellation or resize retains native resources until their submitted
uses complete. Existing source admission limits still apply, including public
shared cube-depth attachments. The 25 native depth, 14 shared-depth lifecycle and
three new renderer integration tests pass using recording devices. This is
command/data/lifecycle evidence, not real-browser pixel parity or a performance
measurement.

## Native cubemap backgrounds

Ordinary native `CubeTexture` backgrounds now use the pinned source sphere and
node texture sampling with both perspective and orthographic cameras. This
preserves source face orientation, RGB-only cube sampling, background rotation,
intensity and orthographic projection without routing through the perspective-only
explicit background bridge. Positive blur selects the existing native PMREM
owner. Separate raw and filtered graphs keep queued zero/nonzero blur transitions
from replacing an earlier frame's program or texture bindings.

The pinned node manager shares a texture's last selection across scenes.
Crossing zero blur forces a new selection. A scene that already has a graph
retains it until its own input or blur transition requires another lookup.
An overriding background node still updates that texture selection.

Three focused recording-device cases cover orthographic zoom, requested face
uploads, queued mutations, shared atlas reuse, interleaved scenes and disposal.
Run them with
`node --test --test-name-pattern='cube (skies|backgrounds)' tools/ingest/three_renderer_background_nodes.test.mjs`.
The perspective and orthographic sky scenarios in `native_basic_environment.mjs`
each matched all seven r186 RGBA captures exactly in Chrome 159 on Metal,
including the return to the original cube at unchanged blur.

## Explicit differences

- Structural edits (new objects/materials, material structure, enabling fog,
  environment, background or shadows) need asynchronous preparation. `render()`
  then presents nothing (the canvas keeps its last image) and the pending
  requests are submitted in order when preparation completes. Counted in
  `info.f3d.deferredRenders`; call
  `compileAsync(scene, camera)` to prepare ahead of the first frame.
- Ordinary fixed-path material values and material-array selectors are captured
  per request, so queued fixed/native transitions preserve accepted colors,
  shading and raster state. Original materials remain cache/disposal identities.
  Geometry, texture objects and fixed-path image upload histories retain their
  existing live contract; this does not snapshot the entire scene.
- Admission errors found during deferred preparation throw from the next
  `render()`/`compileAsync()`.
- Not admitted (explicit `F3DRendererError`/`ThreeSceneError`):
  XR,
  node graphs outside the initial unlit graphics profile, the remaining physical-material extensions,
  MeshDepth materials,
  transparent clears with tone mapping.
- Upstream passes non-one factors with Min/Max blend equations, which WebGPU
  rejects; this renderer keeps the GL meaning.

## Evidence

- `node --test tools/ingest/three_renderer.test.mjs tools/ingest/renderer_route_build.test.mjs`
  (recording device: command/queue behavior).
- `node tools/ingest/three_array_camera.test.mjs` — pinned-source camera state,
  object/view ordering, layers, DPR/target viewports, deferred snapshots, fog,
  texture backgrounds and final MSAA resolve on a recording device.
- `node tools/ingest/three_physical_clearcoat.test.mjs` — native physical and
  node-material coating bindings, live uniforms/maps and preparation transitions.
- `node tests/e2e/webgpu_renderer/parity.mjs` — pixel comparison with pinned
  upstream `WebGPURenderer` in headless Chromium on SwiftShader. In that
  SwiftShader build, MSAA resolves into a reinterpreted `-srgb` canvas view lose
  sRGB encoding even for raw WebGPU code, so parity runs single-sample.

Native authored graphs also support ordinary `Mesh.count` and TSL
`instanceIndex`. Counts are captured after source node updates and retained
across queued pipeline preparation. Zero instances preserve update callbacks
while omitting GPU draws and source draw-call increments. This connects
scalar/vector compute storage to instanced particle geometry. CPU/storage-backed
`InstancedMesh` and ordinary `InstancedBufferGeometry` have their own native paths.

Native `InstancedBufferGeometry` accepts separate or interleaved per-instance
attributes with ordinary built-in or authored node materials. Its explicit finite
`geometry.instanceCount` takes precedence over `Mesh.count` and is captured after
node updates for each accepted render. Zero-count draws still run source updates.
As in pinned r186 WebGPU, instance streams advance once per instance regardless
of `meshPerAttribute`; WebGL-authored programs retain their separate divisor
semantics. Consumed stream capacities are checked without silently reducing the
requested count. Attribute bytes retain the existing versioned upload contract,
including partial updates and GPU-stale bytes outside requested ranges.

Native `BatchedMesh` also selects this path with ordinary or authored node
materials. It executes indexed/nonindexed source subdraws with per-instance
matrices and colors, visibility, ID reuse, source culling/sorting and `customSort`.
Each accepted render retains its source indirect IDs, texture versions and draw
ranges. The source callback precedes shader construction and transparent side
expansion; node updates run once per physical material pass, rather than once
per subdraw. Native shadows share the same batch data and shadow owner. Direct
commands and render bundles use the source draw ordinal as WebGPU
`firstInstance`. Empty batches retain callbacks without issuing draws. Source
geometry draw ranges do not replace batch ranges, and expanded draws stay
within the configured scene budget. See `THREE_NODE_PROGRAMS.md` for allocation
changes and the bounded lifecycle profile.

Native mesh materials also support wireframe rendering, including node-authored
deformation, instancing and batches. The renderer uses the pinned triangle-edge
generation rules and a line-list pipeline. Edge versions and draw ranges remain
independent across queued calls and across groups within one submission; source
node update order, index update requests and disposal retain their meaning.
Ordinary Basic/Toon/Lambert/Phong/Standard/Physical wireframe materials enter this
path automatically. Normal and Matcap source-library conversions also work in
native programs, preserving mixed scenes that share the native shadow owner.
Other existing material routes keep their prior selection.

## Native external GPU textures

`ExternalTexture` can import a caller-owned `GPUTexture` from the renderer's
device for ordinary material maps, authored TSL texture graphs and compute
inputs. `initTexture()` and queued draws/dispatches share that exact native
image and its authored mip chain. The renderer creates views and samplers;
it neither allocates replacement pixel storage nor uploads, flips, filters
mipmaps or destroys the imported texture. Its pixel allocation stays owned by
the caller and is excluded from the renderer's owned-texture byte count.

This slice admits single-sample, single-layer 2D color with `TEXTURE_BINDING`
usage: normalized byte R/RG/RGBA/BGRA and 16/32-bit floating-point R/RG/RGBA
storage, including the native RGBA/BGRA sRGB formats. Float32 linear sampling
requires `float32-filterable`; native mip levels remain available to explicit
TSL level selection. Signed and unsigned R/RG/RGBA integer storage at 8, 16 or
32 bits per component is also admitted for authored `textureLoad()` graphics and
compute inputs. Set the public `type` to `IntType` or `UnsignedIntType` to match
the native signedness, the corresponding integer `format`, nearest filtering
and `NoColorSpace`. The pinned builder widens integer texels to `i32`/`u32`
shader values without floating-point conversion, including when the native
storage uses eight or sixteen bits. Normalization, color transfer and filtered
integer mip generation are rejected. Other dimensions remain outside this
profile.

GPU-produced depth images also share this external owner, including raw TSL
graphics reads, fragment comparisons and compute `textureLoad()` inputs. The
admitted formats are `depth16unorm`, `depth24plus` and `depth32float`, with one
sample, one 2D layer and one mip. Set `isDepthTexture = true`,
`format = DepthFormat`, `colorSpace = NoColorSpace`, and the corresponding type
`UnsignedShortType`, `UnsignedIntType` or `FloatType` on the source
`ExternalTexture`. Set `compareFunction` to `null` for ordinary reads or to a
source comparison constant for a comparison graph. Ordinary depth sampler
bindings use nearest filtering, as r186 requires; comparison bindings retain
their own captured filters and comparison function while sharing the same
native depth view. With `FloatType`, the pinned builder needs
`float32-filterable` for ordinary comparison sampler declarations; unavailable
device or source-builder support is rejected before submission. Sampler-free
texel loads and source comparison gathers remain available without this feature.
Combined depth-stencil images, multisampled depth and depth arrays are outside
this import profile. Admitted depth imports also participate in the native
depth texture copies described above. These imports never allocate a detached
`DepthTexture` or change the caller's image.

Pinned r186 initializes an external texture at version zero. Reassigning
`sourceTexture` without requesting an update keeps the previously imported
handle. For color imports, requesting `needsUpdate` after initialization fails;
call `texture.dispose()` before importing the replacement. Depth imports follow
r186's depth generation path: `needsUpdate = true` accepts the new native image,
while earlier queued draws and dispatches retain their captured generation.
Neither import path destroys the caller's old image. Disposal invalidates
queued source uses and releases the renderer's references without destroying
either native image. Independent aliases and per-binding sampler histories
retain their source lifetimes. GPU producers can update the imported image
through the same device queue without requesting a Three.js upload.

`copyTextureToTexture()` also reads and writes imported color images through the
renderer submission queue. Imports must carry `COPY_SRC` or `COPY_DST` for the
corresponding endpoint. Copies retain the captured native handle, source box,
destination position and mip levels; writing an import never creates a private
replacement. Independent wrappers around the same GPU image observe those
writes. Same-mip feedback is rejected even through different wrappers, while
copies between separate mip levels remain legal. Disposal cancels accepted
copies that have not submitted and never destroys the caller's image.

Source-shaped copies preserve r186's public image-metadata requirement: set the
external source's `image.width` and `image.height`, even when supplying a copy
box. Base-level destination writes regenerate mips only when the live
`generateMipmaps` flag requests it; the native image then needs
`RENDER_ATTACHMENT` usage and a filterable renderable format. This generation
policy is captured with each queued copy. Ordinary import and sampling still
perform no automatic upload or mip generation.

`three_external_textures.test.mjs` compares the pinned source lifecycle and
checks shared graphics/compute bindings, source WGSL, queued handles, sampler
history, rollback, disposal and device loss. These recording-device checks do
not establish browser pixels or hardware performance. Integer regressions cover
all eighteen native storage formats and compare the pinned source WGSL through
graphics, typed compute and source-shaped copies. Every path keeps the caller's
native image, authored mip levels and disposal ownership.

`three_external_depth_textures.test.mjs` adds source depth lifecycle and sampler
comparisons, all three admitted formats through native graphics and compute,
exact source WGSL, versioned imports behind a blocked renderer queue, and
explicit metadata/copy/feature refusals. These depth regressions record native
commands and resource identity; they do not execute depth sampling on a GPU.

The direct-module browser comparison in
`tests/e2e/webgpu_renderer/external_textures.mjs` also passes against pinned r186
on Chromium 158.0.8127.0 with SwiftShader WebGPU: eleven checkpoints, 90,112 RGBA
bytes, 176 computed words and 1,024 render-target copy bytes match exactly, with
zero browser/GPU errors. Checkpoints cover base and nonzero mips, unchanged
import identity, native producer writes, disposal/reimport, external copies,
CPU uploads into imports, ordinary-texture and target round trips, and explicit
mip generation. Raw WebGPU copies after renderer
disposal confirm both caller-owned images remain alive. This is software-GPU
correctness evidence; hardware performance remains unmeasured.
