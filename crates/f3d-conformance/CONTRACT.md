# `f3d-conformance` Contract

## Purpose and Position in Dependency Direction

`f3d-conformance` is the repository's pure-Rust (`#![forbid(unsafe_code)]`, `no_std + alloc` core with optional `std` statistical analysis) conformance, verification, and honesty-gate crate.

```text
f3d-core, f3d-math, f3d-scene, f3d-assets, f3d-shader, f3d-graph, f3d-gpu, f3d-compiler <- f3d-conformance
```

No engine, compiler, or runtime crate may depend on `f3d-conformance`. Planned crate budget: **24,000 lines** (Plan §17.1).

## Public Modules and Semantics

- `honesty`: Four-Promises feature manifest auditor (`audit_feature_manifest`) and benchmark-claim honesty gate (`validate_benchmark_claim`). Rejects speedup claims on non-parity presets, `ExactBackend` routes, non-hardware adapters, or runs with failed candidate cells.
- `lanes` (`F3D-18a.4`): Three production-route lane definitions and non-substitutable runner (`Functional`, `ForcedNewBackend`, `Exact`), enforcing `F3D-07.6` retained-submission refusal in Lane 2 and authentic `expectNativeGL` verification in Lane 3, plus the 5-column per-family coverage matrix (`import_symbol`, `behavior`, `new_backend_rendering`, `exact_integration`, `capable_host`) with `merged_total_allowed = false`.
- `upstream_verifier` (`F3D-18a.5`): Manifest status updater (`apply_lane_evidence`) and all 7 Plan §14.10 release-verifier rules (`verify_upstream_manifest`) over `compatibility/three-r186.json`, emitting 5 strictly separate disaggregated coverage fractions and refusing retained-claimed-as-new-backend promotions.
- `verify` (`F3D-18a.7`) compares imported pixels, silhouettes, causal traces, lifecycle steps and declared lanes. The comparison is always diagnostic. It cannot observe a browser, a submission or a native handle. Protocol v1 tolerance locks require `--unscored` to loosen.
- `bench_stats` (`std` feature, `F3D-03.8`): Paired block-bootstrap statistical analyzer enforcing batch isolation, protocol budget locks, and failed-cell preservation.
- `suite`: Cross-crate executable smoke suite invoked by `f3d conformance`.

## Invariants and No-Claim Boundaries

1. **No merged coverage percentages**: The five coverage denominators (`import_symbol`, `behavior`, `new_backend_rendering`, `exact_integration`, `capable_host`) are reported separately and never averaged into a single flattering percentage.
2. **Independent observations**. The runner supplies the pinned inventory and a unique aggregate per operation and lane in memory. Serialized inputs cannot populate them. Forced execution needs retained submission disabled, a positive new-backend submission count and zero retained or exact submissions. Exact execution needs a declared native obligation, authentic handles, observed native effects and positive exact submission with no other renderer. Either may coexist with retained functional behavior.
3. **No silent skips in Lane 2**: Exact-GL contract cases are excluded from Lane 2 strictly by explicit manifest declaration (`declared_exact_gl_contract == true`).
4. **Unsafe boundary**: `#![forbid(unsafe_code)]` across the entire crate; zero browser/driver FFI.
5. **Determinism**: All sorting, map iteration (`BTreeMap`/`BTreeSet`), bootstrap PRNG (`DEFAULT_BOOTSTRAP_SEED`), and text/JSON formatting are deterministic across platforms.

## Feature Flags and Verification

- `default = ["std"]`: Enables `bench_stats` and `std` conveniences.
- `serde`: Enables `serde::Serialize`/`Deserialize` on all report and manifest types.
- Verified natively on RCH (`cargo test -p f3d-conformance --all-features --all-targets`) and on `wasm32-unknown-unknown` (`cargo check -p f3d-conformance --target wasm32-unknown-unknown`).
