# `f3d-conformance` Contract

- **Role**: Pure-Rust (`no_std + alloc`, `#![forbid(unsafe_code)]`) Four-Promises manifest auditor, performance-honesty gate enforcer, and cross-crate executable conformance suite spanning `f3d-core`, `f3d-math`, `f3d-scene`, `f3d-assets`, `f3d-shader`, `f3d-graph`, `f3d-gpu`, and `f3d-compiler`.
- **Dependency Direction**: `public crate APIs <- f3d-conformance` (never depended upon by core/scene/assets/shader/graph/gpu/runtime/compiler).
- **Budget**: 24,000 lines planned (Plan §17.1).
- **Honesty Contract**:
  - Never averages import coverage, behavior coverage, new-backend rendering coverage, exact-component integration, and host-blocked items into a single flattering "100%" number (AGENTS.md No-Cut Rule).
  - Explicitly rejects speedup claims for non-parity presets, `ExactBackend` routes, non-hardware adapters, or suites with failed candidate cells.
