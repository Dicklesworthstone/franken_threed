# `f3d-gpu` Crate Contract

## 1. Purpose and Position in the Dependency Direction

`f3d-gpu` owns FrankenThreeD's pure-Rust WebGPU resource lifecycle, memory
budgeting, staging-ring upload discipline, geometry megabuffer sub-allocation,
GPU-driven indirect draw/cull bucketing, transient texture aliasing, and
first-backend fault-injection state machines (`F3D-07.1`, `F3D-22a.1`,
`22a.2`, `22a.3`, `22a.5`).

Strict dependency direction (`AGENTS.md` / Plan §17.2):

```text
f3d-core, f3d-graph <- f3d-gpu <- f3d-runtime, f3d-conformance
```

`f3d-gpu` MUST NEVER depend on `wgpu`, `asupersync`, `wasm-bindgen`, `web-sys`,
`js-sys`, or native GPU drivers. The browser WebGPU adapter executes the issued
commands.

## 2. Public Types and Semantics

- **`resources` (`F3D-07.1`)**: `GpuResourceKind`, `ResourceLifecycleState`
  (`CpuExists` → `GpuAllocated` → `Initialized` → `SubmittedInUse { epoch }` →
  `Retired`), `ResourceId`, `ThreePoolMemoryBudgets` (CPU/Wasm, upload staging,
  GPU allocation kept strictly separate), `GpuResourceRegistry`,
  `PipelineVariantCache` (bounded LRU, failed compiles refused from cache, live
  render-bundle references protected against eviction), `ResourceError`,
  `ResourceEvent`.
- **`fault_lifecycle` (`F3D-22a.1/2/3/5`)**:
  - `GpuJob`, `GpuJobState`, `CancelBoundary`, `TransferDestinationKind`,
    `GpuJobOutcome` (explicit 5-boundary commit model; cancellation never claims
    rollback of issued queue transfers).
  - `ErrorScopeFilter`, `DeviceErrorEvent`, `ErrorScopeSerializer` (strict LIFO
    error-scope serialization + generation-tagged delayed `uncapturederror`).
  - `LossRecoveryClass`, `StateClassEntry`, `canonical_device_loss_state_table`
    (explicit classification of automatic recreatable vs non-recoverable GPU
    state on `device.lost`).
  - `SubmissionEpochTracker`, `CreditWindowError`, `EpochAckSummary` (coarse
    submission epochs, 2-frame bench credit window, high-water-mark
    `onSubmittedWorkDone` retirement, terminal failure cleanup counting 0
    completed frames).
- **`buckets_and_bundles` (`F3D-08.1/08.2/08.4`)**: `OrderingClass`,
  `BindingStrategy`, `DrawBucketKey`, `DrawItemSpec`, `DrawBucket`,
  `organize_draw_buckets`, `plan_cost_guided_upload_ranges`,
  `InstancingRefusalReason`, `InstancingDecision`,
  `check_automatic_instancing_legality`, `RenderBundleKey`,
  `BundleLookupOutcome`, `RenderBundleCache` (frame-ring variants, external
  video-texture exclusion), and `RenderPassStateCache` (unconditionally clears
  pass state after `executeBundles`, including empty `[]`).
- **`staging_ring`**: Bounded 2..=4 frame `StagingRing`, `StagingSlice`,
  `StagingRingError`.
- **`megabuffer`**: Unified geometry `MegabufferPool`, `MegabufferAllocation`,
  `MegabufferStats`, `MegabufferError`.
- **`indirect_cull`**: `IndirectBucketPlanner`, `CullBucketKey`, `CullPlan`,
  `IndirectDrawSubmission`.
- **`aliasing`**: `alias_transient_textures`, `AliasingPlan`,
  `TextureLifetimeKind`.

## 3. Core Invariants

1. **Device-Generation Isolation**: Every handle carries its `DeviceGeneration`.
   Device loss retires all prior handles without resurrection and requires
   advancing to a fresh `DeviceGeneration`.
2. **Lifecycle Validity & Deferred Retirement**: Illegal transitions are
   rejected; an in-flight `SubmittedInUse { epoch }` resource outlives its
   public release request until `acknowledge_epoch(ack >= epoch)` arrives.
3. **Three Distinct Memory Pools**: CPU/Wasm linear memory, upload staging, and
   GPU allocations have independent ceilings even on unified-memory hardware;
   exhaustion returns `BudgetExceeded` / `RingFull` backpressure, never silent
   unbounded allocation.
4. **Queue Ordering vs Command Recording**: `StagingRing::allocate_write` issues
   disjoint immutable ranges per write before `submit()` (Red-A/Blue-B safety).
5. **Cancellation Is Not Rollback**: `writeBuffer`/`writeTexture`/
   `copyExternalImageToTexture` immediately transition `GpuJob` to
   `TransferIssued`; cancellation after transfer records `"effect issued,
   publication cancelled"` with `rollback_claimed = false` and refuses stale
   publication.
   A submission counts as an issued effect even with zero transfers. After
   cancellation, only a completion covering that submission can discharge its
   retirement obligation. Later failures preserve the original terminal outcome.
6. **Failed Compilation Never Cached**: `PipelineVariantCache` refuses to
   publish any failed compilation result and refuses to evict pipelines pinned
   by live render bundles.
7. **Terminal Loss Is Not Completion**: `SubmissionEpochTracker::on_terminal_failure`
   releases credits and forces retirement while adding `0` to `completed_frames`.
   Only outstanding submitted epochs can advance the completion watermark.
   Each tracker belongs to one device generation. After loss use
   `SubmissionEpochTracker::for_device` with the fresh generation. Late callbacks
   can settle the previous tracker without affecting the replacement registry.

## 4. Implementation Ownership Route

All state planning, handle validation, budget tracking, and fault state machines
in `f3d-gpu` execute in first-party Rust (`no_std + alloc`). Live browser GPU
command execution occurs through the browser WebGPU adapter and is verified in
dual-browser E2E suites.

## 5. Error Model

Total, panic-free typed errors: `ResourceError`, `StagingRingError`,
`MegabufferError`, `AliasingError`, `CreditWindowError`.

## 6. Determinism and Numeric-Fidelity Class

100% deterministic across native x86_64/arm64 and `wasm32-unknown-unknown`
(`BTreeMap`/arena ordering; zero wall-clock or nondeterministic hashing).

## 7. Cancellation Behavior

`f3d-gpu` is synchronous and allocation-bounded. Async queue completion and
cancellation semantics are modeled explicitly via `GpuJob` and
`SubmissionEpochTracker` without hidden yield points or false rollback claims.

## 8. Unsafe Boundary

`#![forbid(unsafe_code)]` across the entire crate. Zero FFI, zero raw pointers.

## 9. Feature Flags

- `default = ["std"]`
- `std`: enables `std` in `f3d-core` and `f3d-graph`.
- `serde`: enables `serde` serialization across all public handle/report types.
- `--no-default-features --target wasm32-unknown-unknown` MUST compile cleanly.

## 10. Conformance Tests

- Unit tests in `src/{aliasing,indirect_cull,megabuffer,staging_ring}.rs`.
- `crates/f3d-gpu/tests/gpu_lifecycle_and_fault_tests.rs`: resource lifecycle
  transitions, 3-pool budget backpressure, bundle-pinned eviction refusal,
  failed-compile non-caching, 5-boundary `GpuJob` cancellation matrix, LIFO
  error scopes & delayed `uncapturederror`, device-loss state-class recovery,
  and 2-frame credit window + terminal failure retirement.
- `tests/e2e/fault/webgpu_fault_suite.mjs`: live Chrome & Safari WebGPU
  fault-injection verification.

## 11. No-Claim Boundaries

Passing `f3d-gpu` Rust state-machine tests verifies planning and lifecycle
invariants, NOT hardware driver behavior and NOT measured application speedup.
