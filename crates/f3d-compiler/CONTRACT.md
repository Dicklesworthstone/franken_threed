# `f3d-compiler` Contract

- **Role**: Pure-Rust (`no_std + alloc`, `#![forbid(unsafe_code)]`) application route/island admission planner and scene+shader+graph specializer.
- **Dependency Direction**: `f3d-core`, `f3d-scene`, `f3d-shader`, `f3d-graph` <- `f3d-compiler` (never depends on `f3d-gpu`, `f3d-runtime`, or browser bindings).
- **Budget**: 24,000 lines planned (Plan §17.1).
- **Honesty Contract**:
  - Optimization refusal is NEVER an application-feature refusal: dynamic/raw/unspecializable code routes cleanly to `GeneralWebGpu` or `RetainedJs`.
  - Exact WebGL native-handle requirements strictly route to `ExactBackend` and NEVER claim new-renderer acceleration.
  - Non-parity visual presets (`Studio`, `Cinematic`) explicitly set `allow_parity_benchmark_claim = false`.
