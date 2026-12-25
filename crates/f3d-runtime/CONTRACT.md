# f3d-runtime foundation probe

This crate links the upstream Asupersync runtime in one Wasm instance. Asupersync
owns futures, task admission, polling, wakeups, and the nonreentrant worker pump.
The static JavaScript fixture supplies timer/MessageChannel callbacks and records
observations. It does not simulate task completion or implement an executor.

`browser-app` exposes the synchronous application ABI for wasm32. It includes
the uniform page allocator, scene bridge, visual scratch reuse, transforms,
MarchingCubes, animation samples and skeleton palettes. The renderer owns one lazy initialization
promise per routed graph. The bindings check the allocator ABI at init.
Optional numerical exports run only when installed and admitted by their
guards. The JavaScript adapters publish successful results to the existing
public objects. They retain the source path on refusal. The generated
binding itself is excluded from generic numeric rewriting.

For adjacent, verified MarchingCubes ball batches and updates, the application
can keep the grid and then the completed vertex streams in one Rust step.
`prepare_mesh` returns only the vertex count, normal touch mask and three edge
lists. The adapter validates those values, the live attribute capacities and
the isolation of each fixed backing store. `publish_mesh` consumes the result
once, checking all four stream lengths before the first copy. A false result
leaves every destination unchanged. Only the active prefixes are written.
The step is freed before the original geometry and attribute update callbacks.
Older bindings still support the complete `finish` reply.

`f3d_euler_quaternions_into` consumes each guarded row as six browser
half-angle cosines and sines followed by the pinned switch index. The host
computes the source Euler expressions in Number order. Rust `f3d-math`
assembles four doubles per quaternion, then the binding copies the complete
reply into private JS storage. No trig import runs inside the Rust loop.
Without this export the adapter uses the generated source kernel.

`f3d_action_samples_into` samples a normal action at one shared interval.
Each row holds eleven doubles, comprising the component count, two
four-component keyframes and two browser SLERP weights. Vector rows use
only three components of each keyframe. Rust compacts the result into four
doubles per row in its owned copy. The reply can reuse the private input
storage in JS. The adapter checks the entire reply before writing any
interpolant cursor, incoming sample or first accumulator. Events, keyframe
search, nontrivial blends and property setters stay on the host.

`f3d_instance_sphere_prefix` takes complete live Float32 instance matrices
and a local sphere. It applies each matrix and unions spheres in r186 order
with double precision. A positive return is the first row still owned by
JavaScript. Four private doubles hold the center and radius up to that row.
The source finishes the loop so any escaped matrix, sphere and vector scratch
objects receive their final values. A zero result leaves the reply unchanged
and the original loop starts at zero. Geometry initialization and `makeEmpty`
have already run in both cases.

For automatic, pivot-free updates, `f3d_update_automatic_transforms` returns
both matrices as 32 doubles per row. Its `_into` variant copies nine local
basis values and 16 world values into private JS storage. With explicit
opt-in it can omit the world values when both matrices match bit for bit.
Sparse branches sharing one external parent can use this packet too.
On dense identity-parent trees, `f3d_automatic_identity_bases_into` needs
only quaternion and scale. The adapter verifies parent transforms and
translations. Rust rejects nonfinite or negative-zero basis cells so the
adapter can retry with complete inputs before publication. Other transforms
use `f3d_update_transform_batch` or the guarded source path.

`browser` includes `browser-app` plus the async browser host, direct bindings
and probe exports. When the package exports `f3d_request_device`, routed
WebGPU renderers use one Asupersync child region per owned device request.
Rust checks the adapter profile and waits for the browser request. The JS
adapter owns the descriptor, device, queue and disposal. Abort wakes the
task and closes the region even if the request is still pending. JS destroys
late arrivals. Device loss before publication rejects initialization.
Borrowed devices, the exact backend and synchronous frame updates never
start a device task. The GPU bridge fixture's `lane=renderer` exercises
this path with a real device and two pixel readbacks. A successful
application build alone establishes no asynchronous execution.
Native builds re-export the admitted
runtime entry points and provide native unit tests. Native unit tests use manual pump
stepping as a fake host with controllable delays and establish scheduler ordering
only, not browser execution. The Rust code uses
`forbid(unsafe_code)`; wasm-bindgen/js-sys are the named external browser boundary.
Host callback state releases its RefCell borrow before invoking a waker.

The probe exercises three actual timers, a real Asupersync oneshot and local joins,
1,000 MessageChannel callbacks, synchronous host-to-pump reentry, a future
that wakes itself 10,000 times, cooperative cancellation within one chunk, and
region drain before teardown. The burst observation checks for additional polls
between two microtasks in the initial turn, followed by completion, and verifies
that no pump turn executes more than 4 polls via the Rust per-turn counter keyed
by upstream `pump_turns`. The JavaScript `ceil-avg-per-pump-turn` value is a ceiling-average
diagnostic across observer intervals, and archived runs before this change over-claimed
the maximum polls per pump turn by relying on that average. Cooperative cancellation, region
drain before teardown, stale result generation check, fetch abort, post-teardown idle state,
all-turn burst measurement, and unsupported-host detection are verified when observed by
their respective probe completions and test gates. The `stale-result` probe is the
generation-checked publication prototype at probe scope with a probe-local state cell, not scene
state, and the late child is run to completion by region close and its value is discarded by
the generation check, not by dropping the future. The probe is shown non-vacuous by a negative run (`?negative=generation-check`, harness argument `negative=generation-check`): the same page with the generation check disabled must fail inside `stale-result` with "late child published into replaced region". The `idle` probe counts host waits registered
through `f3dHost.wait` excluding microtask waits and Rust-initiated fetches through the wrapped
global `fetch`, not the fixture's own event posts; a fetch is counted only until its response promise settles, so a leaked body reader after headers arrive is not detected by this probe. A cancellation check inside a synchronous kernel
cannot promise that a main-thread cancellation callback runs before the browser regains control,
so only observed latency is logged, never a guarantee.
Unsupported-host detection verifies that removed or missing required host functions
and globals (`f3dHost.wait`, `f3dHost.event`, `f3dHost.finish`, `f3dHost.reenter`, `f3dHost.turns`,
`f3dHost.inflight`, `AbortController`, `fetch`, `MessageChannel`, `queueMicrotask`, `setTimeout`) terminate
immediately before building an Asupersync runtime with a defined error within one host turn
and no hang. This covers missing or deleted globals and host functions, not a hook that
is present but fails to invoke its callback.
Events use actual performance.now() values and callback turn identifiers. Error or timeout is failure.

Device loss and physical M5/iPhone runs
remain separate unmet foundation criteria.
Runtime ownership is retained for the test page lifetime. The runtime links
published Asupersync `=0.7.0`, with its registry checksum recorded in `Cargo.lock`.
No developer checkout is required. Native and wasm32 compilation checks do not
refresh the previously recorded browser results; those require new browser runs.
No acceleration, rendering, complete compatibility, or passed browser run is
claimed by the presence of this code. Browser results require an actual Wasm
build and execution in a named installed browser.

## Region granularity and priority policy (Plan §11.3, Bead `58j.5`)

`regions` defines the admitted coarse async lifecycle hierarchy: `SessionRegion`,
`SceneRegion`, `AssetPrepRegion`, `ShaderPrepRegion`, and `WorkerJobRegion`.
Never allocate one async task per object, triangle, uniform, or draw: per-frame
numerical and render submission work runs synchronously in batched host-turn
callbacks outside task machinery (Plan §4.9). Child regions cannot outlive their
parent session or scene generation and publish only through generation-checked
`PublicationToken`s. `PriorityPolicy` (`UiCancel > SceneCritical > BackgroundAsset`)
enforces measured host-turn bounds (`max_pump_ms_per_turn = 4.0ms`,
`max_consecutive_background_chunks = 4`, `max_cancel_latency_ms = 8.0ms`,
`max_high_priority_before_bg_slot = 6`) as an engineering policy (not a claim of
hard real-time browser scheduling guarantees), verified against starvation under
repeated cancellation load in unit tests and `tests/e2e/foundation/starvation.mjs`.

## Binary Packet ABI (`F3DP` v1, Plan §6.4, §6.8, Bead `vqa.3`)

16-byte little-endian header: `magic = "F3DP"` (`0..4`), `version: u16 = 1` (`4..6`), `flags: u16 = 0` (`6..8`), `command_count: u32` (`8..12`), `data_payload_len: u32` (`12..16`), followed by `command_count` command records and `data_payload_len` trailing payload bytes. Every offset, length, and variable-length count is bounds-checked before forming any view or submitting work (`decode_and_validate_packet_wire` in Rust and `bridge_runtime.js` on the host; errors convert to `F3dError::Abi { offset, opcode, reason }`). `Epoch(u64)` and `Handle<D>` cross the ABI as explicit `(u32, u32)` word pairs (`epoch_hi`/`epoch_lo`, `index`/`generation`) — never through a JavaScript `Number`.

| Opcode | Command | Record Body Bytes (after 2B opcode) | Validation Rules |
|---:|---|---:|---|
| 1 | `CreateBuffer` | 12 | `buffer_id`, `size`, `usage` |
| 2 | `WriteBuffer` | 16 | `[data_offset..+data_len]` inside `data_payload_len` |
| 3 | `CreatePipeline` | 32 | `[code_offset..+code_len]` inside `data_payload_len` |
| 4 | `RenderPass` | 44 | packed target/load/store/pass flags |
| 5 | `CopyTextureToBuffer` | 24 | `epoch_hi`, `epoch_lo` (two `u32` words) |
| 6 | `CreateTexture` | 20 | `texture_id`, `width`, `height`, `format`, `usage` |
| 7 | `RecordBundle` | 28 | bundle/pipeline/vb/uniform/format |
| 8 | `ExecuteBundles` | `4 + 4*count` | checked `count * 4` inside command region |
| 9 | `SetViewport` | 24 | 6 × `f32` |
| 10 | `SetScissorRect` | 16 | 4 × `u32` |
| 11 | `SetDrawParameters` | 12 | 3 × `u32` |
| 12 | `CreatePipelineDepth` | 44 | WGSL payload range inside `data_payload_len` |
| 13 | `RenderPassDepth` | 56 | color + packed depth ops + clear |
| 14 | `CreatePipelineCull` | 40 | WGSL payload range inside `data_payload_len` |
| 15 | `CreatePipelineDepthCull` | 52 | WGSL payload range inside `data_payload_len` |
| 16 | `CreatePipelineDepthCullColor` | 56 | WGSL payload range inside `data_payload_len` |
| 17 | `WriteTexture` | 24 | `bytes_per_row * height == data_len`, payload in bounds |
| 18 | `CreatePipelineTextured` | 44 | WGSL payload range inside `data_payload_len` |
| 19 | `RecordBundleBatch` | 36 | dynamic-offset span checked against overflow |
| 20 | `CopyBufferToBuffer` | 40 | `src != dst`, 4-byte aligned offsets & size, checked sums |
| 21 | `CreateComputePipeline` | `30 + 16*bindings` | WGSL & entry-point payload ranges in bounds |
| 22 | `DispatchCompute` | `22 + 48*bindings` | checked `bindings * 48` inside command region |
| 23 | `CreateTextureMultisampled` | 24 | `sample_count` ∈ `{1, 4}` |
| 24 | `CreatePipelineMultisampled` | 36 | WGSL payload range inside `data_payload_len` |
| 25 | `RenderPassResolve` | 48 | distinct offscreen source/resolve target |
| 26 | `CreatePipelineDepthMultisampled` | 60 | WGSL payload range inside `data_payload_len` |
| 27 | `RenderPassDepthResolve` | 60 | distinct offscreen color/depth/resolve target |
| 28 | `CopyTextureToBufferLayout` | 28 | `bytes_per_row` 256B-aligned and `>= width * 4` |
| 29 | `CopyBufferToTexture` | 20 | `bytes_per_row` 256B-aligned and `>= width * 4` |
| 30 | `CopyTextureToTexture` | 36 | checked array-layer bounds |
| 31 | `SetIndexedDrawParameters` | 40 | valid index format (`0`/`1`), element-aligned offset |
| 32 | `ReleaseResource` | 8 | `kind: u32`, `resource_id: u32` |
| 33 | `DispatchComputeIndirect` | `22 + 48*bindings` | non-zero `pipeline_id`, 4B-aligned indirect offset |
| 34 | `SetIndirectDrawParameters` | 12 | non-zero buffer, 4B-aligned indirect offset (16B record) |
| 35 | `SetIndexedIndirectDrawParameters` | 36 | validated index slice + 4B-aligned indirect offset (20B record) |
| 36 | `CreatePipelineMrt` | `56 + 8*targets` | `targets > 0`, WGSL payload range in bounds |
| 37 | `RenderPassMrt` | `40 + 28*colors` | `colors > 0`, checked `colors * 28` |
| 38 | `RecordBundleMrt` | `36 + 4*targets` | `targets > 0`, checked `targets * 4` |
