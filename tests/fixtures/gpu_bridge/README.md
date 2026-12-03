# Production Bulk WebGPU Bridge Fixture (`f3d-05.6`)

This fixture verifies the first real Rust/Wasm to WebGPU execution slice and rendered frame for FrankenThreeD.

## Verified Invariants & Capabilities

1. **Pre-Device Negotiation**:
   - Explicit required features and limits profile validated against `GPUAdapter` capabilities before `requestDevice`.
   - Missing required features (e.g. unknown feature names) fail immediately with structured errors without creating a device.
   - Capability record captures adapter vendor, architecture, fallback status, enabled features, and limits.

2. **Synchronous Error-Scope Stack Discipline**:
   - `withErrorScopes(kinds, syncAction)` pushes error scopes (`'validation'`, `'out-of-memory'`) synchronously.
   - Operations execute synchronously inside the error-scope stack without intervening `await` or microtask turn boundaries.
   - Asynchronous bodies returning a Promise inside the error-scope block are detected and rejected.
   - Concurrent tasks attempting to interleave error scopes on the same device are detected and rejected.
   - Error scope results are popped synchronously and their resolution promises awaited afterwards.

3. **First Correct Frame & Oracle Reference Equivalence**:
   - Procedural WGSL vertex shader transforms positions with `AffineRows` (48 bytes: 3 rows of `vec4<f32>` with translation in the 4th component).
   - Renders to an offscreen target texture and to the canvas.
   - Offscreen readback pixels match an independently issued direct JavaScript WebGPU reference pixel-for-pixel (0 differences).

4. **Queue Ordering & Snapshot Semantics (Red-A / Blue-B)**:
   - Two draws in the same queue submission using a shared uniform buffer with per-use versioned slices (offset 0 for Red, offset 256 for Blue).
   - Target A renders Red, Target B renders Blue.
   - Mutation check verifies that removing versioned offsets causes both draws to read Blue, proving the test detects the queue hazard.

5. **Fresh Canvas Texture Acquisition**:
   - Canvas swapchain texture (`context.getCurrentTexture().createView()`) is acquired fresh per rendering interval and never cached across frames.

6. **No Retained Renderer Submission**:
   - Confirms that zero Three.js / WebGL fallback renderer calls occurred; execution is driven exclusively through the new WebGPU bridge.

7. **Safe Copied Host Transport (`vqa.4`, `memory_transport.js`)**:
   - **Production Owned Copy-Out**: The shipping execution path relies on wasm-bindgen's native `Vec<u8>` return ABI (`getArrayU8FromWasm0(ptr, len).slice()`), which synchronously creates an owned `Uint8Array` copy decoupled from Wasm linear memory before freeing the Rust allocation.
   - **Packet Boundary Validation (`ensureSafePacketBytes`)**: Validates that incoming packet bytes are a valid, non-detached `Uint8Array` prior to asynchronous WebGPU command execution without making false claims of producing an owned copy in-place.
   - **Detachment Detection (`isDetached`)**: Immediately detects and rejects detached or zero-length `ArrayBuffer` instances resulting from Wasm linear memory growth (`memory.grow()`).
   - **Copy Accounting (`TransportCopyLedger`) & Bounded Helper (`copyFromWasmMemory`)**: Validates finite, non-negative integer ranges for Wasm memory slices and tracks actual transport copies without synthetic inference.

## Multisample depth and bundle packets

The Rust packet route supports matching 4x color/depth attachments, color resolve
at pass end, and multisample render bundles followed by direct draws. Packet
opcode 26 extends the depth/cull/color pipeline payload with a sample-count word;
opcode 27 extends the depth-pass payload with a resolve-destination word. Existing
opcodes retain their wire layouts. Resolve publication is independent of source
color discard, including passes that only load and resolve existing samples.

`depth_bundles.test.mjs` exercises production decoding with a recording device:
both depth formats, read-only depth, pipeline state, mismatched attachments and
resolve destinations, and state rebinding after bundle execution. Those checks
do not establish GPU execution. The existing `testMultisampleResolve` browser
fixture additionally compares five Rust-generated packets with an independent
direct WebGPU reference, including a near red triangle occluding a later blue
triangle and a bundle followed by a direct draw. Its pixel checks require an
actual Wasm build and a capable browser run; the fixture's presence is not a
passed browser result or a speedup measurement.

## Depth-only compiled passes

`lower_plan` also accepts render segments with a depth attachment and no color
attachment, including clear-only, load/discard, read-only, bundle, and direct
draw sequences. They use target kind `TARGET_DEPTH_ONLY` (2), color target ID
zero, and the existing depth-pass opcode and field sizes. No dummy color target
is allocated, no canvas texture is borrowed, and the last color output is
preserved. The depth texture supplies the pass sample count (1 or 4).

Create a matching depth pipeline and bundle with target format
`TARGET_FORMAT_DEPTH_ONLY` (5). Its fragment stage still runs `fs_main` with an
empty color-target list, preserving `discard` and `frag_depth`. The existing depth format, comparison,
culling, uniform, viewport/scissor, and draw semantics still apply. Color
resolves require a color source and are not legal for a depth-only pass.

Rust graph/packet tests and `depth_bundles.test.mjs` cover this route and unchanged
color-plus-depth packets. The direct-module browser lane is
`tests/e2e/bridge/depth_only.mjs`. On Chromium 158.0.8127.0 with SwiftShader,
7,680 depth samples match independently encoded WebGPU commands and analytical
expected values exactly, at sample counts 1 and 4. Clear-only, bundle-to-direct
state restoration, load/scissor preservation, discard holes and explicit
fragment depth are exercised. Removing the fragment stage changes the result;
disabling bundle state restoration triggers native validation. No unexpected
browser/GPU errors occur. This is JavaScript bridge execution on a software GPU;
Rust lowering is checked separately, and this run does not execute a Wasm export
or establish a hardware speedup.

## Multiple render target packets and compiled passes

The Rust graph lowerer, packet encoder, and JavaScript host support ordered
multiple color outputs through three additional opcodes. Existing opcodes keep
their layouts. All fixed fields and repeated fields use little-endian 32-bit
words; clear values use their `f32` representation.

| Opcode | Command | Fixed bytes | Repeated color fields |
| --- | --- | --- | --- |
| 36 | `CreatePipelineMrt` | 56 | 8 bytes per output: format and write mask |
| 37 | `RenderPassMrt` | 40 | 28 bytes per attachment: packed kind/load/store, target ID, RGBA clear, resolve ID |
| 38 | `RecordBundleMrt` | 36 | 4 bytes per output format, following the batch draw count and offset stride |

Color formats remain preferred canvas (0), `bgra8unorm` (1), and `rgba8unorm`
(2). Each output has its own write mask; each attachment has independent
clear/load/store and optional resolve operations. A zero resolve ID means no
resolve. Pipelines and passes optionally include `depth24plus` or `depth32float`
depth, including read-only depth, and support sample counts 1 and 4. Attachment
count follows the negotiated device limit. Native texture format, usage,
dimensions, samples, and physical aliases are validated. A canvas attachment
uses its actual configured texture and the existing single acquisition per
packet. Bundle execution and direct, instanced, indexed, and indirect draws use
the existing state and resource-lifetime owners.

`lower_plan` emits `RenderPassMrt` for segments with multiple color attachments,
preserving every attachment and the optional depth attachment through direct,
bundle, and indexed/indirect draw sequences. Graph splits retain intermediate
contents and publish each resolve at its final segment. Zero-draw MRT segments
also preserve attachment operations, including effects on secondary outputs
when the primary output only loads. Single-color and depth-only segments retain
their existing packet layouts. The bridge texture profile still allocates one
mip and one layer; unsupported attachment views and stencil operations remain
explicit errors.

`mrt.test.mjs` checks production decoding and resource receipts with a recording
device. The native Rust example `crates/f3d-runtime/examples/mrt_packets.rs`
compiles real `PassGraph` plans through `lower_plan` and emits four packet
binaries for `tests/e2e/bridge/mrt.mjs`:

```sh
cargo run -p f3d-runtime --example mrt_packets -- out/mrt-packets
F3D_MRT_PACKET_DIR=out/mrt-packets CHROMIUM_PATH=/path/to/chromium \
  PLAYWRIGHT_MODULE_DIR=/path/to/node_modules/ node tests/e2e/bridge/mrt.mjs
```

On Chromium 158.0.8127.0 with SwiftShader, all 32,768 RGBA/BGRA output bytes from
the graph-derived packets match independently encoded WebGPU commands and
analytical expected pixels. Direct Rust-command packets passed the same check
before the graph integration.
The four cases cover 1x/4x sampling with and without depth, two outputs, two
passes, independent write masks, direct/bundle/direct sequencing, mixed
load/clear operations, far-depth rejection, and discard followed by resolve.
Changing the second write mask changes pixels; skipping state restoration after
bundles triggers native validation. There are no unexpected browser/GPU errors.
These packets come from native Rust graph compilation; this check does not
execute Wasm or measure hardware performance.

## No-Claim Boundary

- **Unbenchmarked Slice**: This is an unbenchmarked first bridge slice establishing structural correctness and execution invariants, not a production-selected fastest variant, full renderer, or passed M5/iPhone hardware gate.
- **Readback Publication Gate**: The readback publication gate (`ReadbackPublicationState` / `try_publish_readback` in `gpu_host.rs`) is exported to browser callers as `gpu_bridge_try_publish_readback(readback_epoch_hi, readback_epoch_lo, region_epoch_hi, region_epoch_lo) -> bool`. The browser bridge (`bridge_runtime.js`) decodes and stamps `epochHi` and `epochLo` onto resolved readback buffers in JavaScript, and passes them directly to the compiled Wasm product function (which reconstructs `Epoch` instances via `Epoch::from_words`), ensuring zero JavaScript reimplementation of epoch freshness validation.
