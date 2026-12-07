# `f3d-gpu` Contract

- **Role:** Pure-Rust WebGPU resource allocation, 3-frame persistent staging ring, unified geometry megabuffer sub-allocator, GPU-driven indirect cull/bucket planning, and transient texture aliasing over `f3d-graph::ExecutionPlan`.
- **Dependency direction (Plan §17.3):** `f3d-core`, `f3d-graph` ← `f3d-gpu`. Zero browser/DOM bindings (`web-sys`/`js-sys`), zero `wgpu`, zero `unsafe`.
- **Safety:** `#![forbid(unsafe_code)]`, `no_std + alloc`, deterministic across native and `wasm32-unknown-unknown`.
- **Invariants:**
  1. **Device-generation safety:** Every GPU megabuffer allocation carries its owning `DeviceGeneration`; device loss invalidates all prior handles without resurrection.
  2. **Queue ordering vs command recording:** Every `StagingRing::allocate_write` issues an immutable, disjoint byte slice within the active frame's arena so two writes before one `submit()` can never clobber an earlier draw's data (Red-A/Blue-B invariant).
  3. **Alignment discipline:** `WRITE_BUFFER_ALIGNMENT` (4 bytes) and dynamic uniform/storage offset alignments (`min_uniform_buffer_offset_alignment`, `min_storage_buffer_offset_alignment`) are enforced on every allocation.
  4. **Transient aliasing safety:** Canvas outputs, persistent temporal history targets (TAA, prior-frame Hi-Z), and external/readback targets are strictly excluded from physical aliasing; no two overlapping-lifetime transients may ever share a physical slot.
- **Non-claims:** This crate plans GPU allocations and command records; hardware GPU execution happens through the browser WebGPU adapter and is verified separately.
