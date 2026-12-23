# `f3d-scene` Contract

- **Role:** Packed Structure-of-Arrays (SoA) scene state, dirty-root bitset transform propagation, world bounding-sphere refit, sparse GPU delta packing, frustum culling queries, and skeleton joint-palette evaluation.
- **Dependency direction (Plan §17.3):** `f3d-core`, `f3d-math` ← `f3d-scene`. Zero browser bindings, zero GPU driver bindings, zero async runtime dependencies.
- **Safety:** `#![forbid(unsafe_code)]`, `no_std + alloc`, deterministic across native and `wasm32-unknown-unknown`.
- **Invariants:**
  1. **Three.js r186 `f64` transform semantics:** Local TRS composition and world matrix multiplication execute in `f64` using `f3d-math::Matrix4`, matching Three.js r186 before explicit GPU wire narrowing (`AffineRows`).
  2. **Dirty-root propagation:** Untouched subtrees perform zero recomposition or matrix multiplication during `propagate_transforms()`.
  3. **CPU vs GPU history separation:** CPU edits advance per-node `DataVersion` and mark `gpu_dirty`; GPU-visible acknowledgement is explicit (`acknowledge_gpu_upload`), so CPU mutations are never silently assumed GPU-uploaded.
  4. **Acyclic hierarchy:** Cycles in parent links are rejected explicitly with `SceneError::CycleDetected`.
- **Non-claims:** This crate is not a renderer, not a physics engine, and passing unit tests here is not a measured application speedup claim.

For a complete automatic subtree without pivots, `update_automatic_transforms`
accepts 11 doubles per row (XYZ, quaternion XYZW, scale XYZ, parent index).
Parent −1 selects the supplied world matrix. Other indices must precede the
child. The result contains both full column-major matrices, local then world.
The general 51-double transaction retains manual flags, pivots and prior state.
