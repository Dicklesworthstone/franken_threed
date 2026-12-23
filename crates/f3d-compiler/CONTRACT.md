# `f3d-compiler` Crate Contract

## 1. Purpose and Position in the Dependency Direction

`f3d-compiler` is FrankenThreeD's pure-Rust application analyzer and specializer.
It ingests the `04.1` JavaScript module-graph bundle into a small, typed,
arena-backed Semantic IR, runs a bounded deterministic worklist optimizer to
fixpoint, answers Plan §4.3's five island admission questions, enforces Plan
§4.8's partial-evaluation environment rules, classifies renderer construction
sites irreversibly prior to canvas/device binding (Plan §5.6, §6.9), and emits
typed scene+shader+graph specialization artifacts.

Strict dependency direction (`AGENTS.md` / Plan §17.2):

```text
f3d-core, f3d-scene, f3d-shader, f3d-graph <- f3d-compiler <- f3d-cli, f3d-conformance
```

`f3d-compiler` MUST NEVER depend on `f3d-gpu`, `f3d-runtime`, `asupersync`,
`wasm-bindgen`, `web-sys`, `js-sys`, or native host/asset codecs.

## 2. Public Types and Semantics

- **`ir`**: Dense `Vec`-backed `IrArena<Id, T>` indexed by typed `u32` handles
  (`ModuleId`, `FunctionId`, `ObjectId`, `PropertyId`, `ValueId`, `StmtId`,
  `ExprId`, `EffectId`, `ObservationId`, `SiteId`) with `SourceSpan` on every
  node; `ObjectShape` (Three.js r186 shapes + pinned `MarchingCubes` + `Opaque`
  + `UnknownRendererSubclass`); `NumericType` lattice (`JsNumber`,
  `Int32Coerced`, `Uint32Coerced`, `F32Stored`, `Boolean`, `Unknown`);
  restricted `ExprKind`/`StmtKind` with explicit `Opaque` fallback; `SemanticIr`,
  `IrSummary`, `render_deterministic_dump()`.
- **`barriers`** (`F3D-12a.3`): `WriteSiteKind`, `CompoundOp`, `WriteSiteSpec`,
  `EmittedWriteRewrite`, `DirtyBatchBitset`, `BarrierPlanSummary`,
  `rewrite_write_site`, `plan_write_barriers` (static post-write barriers with
  zero `Proxy` objects, receiver temporaries only on side effects, and escaped
  alias scan/copy byte accounting).
- **`bundle_reader`**: `INGEST_BUNDLE_SCHEMA_VERSION = "1.0.0"`,
  `BundleReadError`, `read_ingested_bundle_json`, `read_ingested_bundle_value`.
  Validates schema version strictly, rejects malformed JSON without panicking,
  and sorts module keys lexicographically for host-independent reproducibility.
  The graph reader uses ingestion hashes and resolved sibling imports to identify
  r186 builds. A MarchingCubes candidate requires the pinned addon digest and a
  resolved, verified Three.js build. Unknown library code keeps its application
  effects and mutation spans. This is a decision about the supplied graph.
  The emitter checks the actual source bytes again at transformation time.
- **`worklist`**: Closed `CompilerPass` enum (zero heap-allocated trait-object
  graphs in the hot path), `PassTraceEntry { pass, iteration, changed, detail }`,
  `FixpointStatus::{Converged, CapReached}`, `WorklistConfig`,
  `WorklistOptimizer`, `WorklistOutcome`.
- **`island_analysis`**: `IslandKind`, `AdmissionAnswers` (all 5 Plan §4.3
  questions: mutators, intermediate readers, pure ops + covered writes/reads +
  effect barriers, numeric semantics, invalidation guards), `IslandRefusalReason`,
  `IslandRefusal`, `ObjectOwnershipDecision`, `IslandCandidate`,
  `IslandAnalysisReport`, `analyze_islands`.
- **`partial_eval`**: `ALL_UNBOUND_SOURCES`, `CaptureAdvisory` (advisory only),
  `RuntimeEnvironment`, `CounterClass`, `CounterAdvancePrologue`, `FoldDecision`,
  `BranchDecision`, `PartialEvalReport`, `analyze_partial_eval`.
- **`route`**: `VisualPresetMode`, `ImportRequirement`, `RouteDecision`,
  `RoutePlan`, `analyze_application_routes`, plus construction-site analysis
  `SiteRouteClass::{NewBackendEligible, ExactRequired}`, `SiteRouteReason`,
  `RendererSiteDecision`, `classify_renderer_sites`.
- **`guards`**: `GuardKind`, `GuardCheck` (`non_trapping: true`), `MaterializationBoundary`,
  `MaterializationPlan`, `DeoptPlan`, calibrated `CostModelConstants` (from `evidence/03.4/` &
  `evidence/03.5/`), `CostModelDecision` (`structural_estimate_only: true`), `DualEmissionPlan`,
  `synthesize_guard_plan`, and executable `GuardRuntimeState` proving zero double-execution.
- **`sync_contract`**: `SyncViolationKind`, `SyncViolation`, `CommitStrategy`
  (`ScratchThenBulkCommit` vs `PerElementSourceOrderCommit`), `CancellationLatencyBound`,
  `verify_synchronous_island`, and `execute_with_commit_strategy`.
- **`kernel_emit`**: `GeneratedSourceMapEntry`, `GeneratedCodeSummary`, `EmittedKernelBundle`,
  and `emit_application_kernels` emitting `#![forbid(unsafe_code)]` build-cache Rust kernels +
  static `eval`-free JS host glue with source maps.
  The standalone packed loop has one numeric argument, a fixed positive count,
  ordinary position and rotation writes and a final `updateMatrixWorld()`.
  Unsupported operations retain the whole source loop. Initialize the generated
  web binding and runtime before application code. Wasm uses the host's captured
  transcendental functions and Rust composes the three affine rows.
  The adapter supplies trusted snapshots of ordinary objects, membership, the
  prototype chain through the method owner and the current transform assumptions
  (XYZ, unit scale, no pivot, identity parent, no child effects). It owns fresh,
  disjoint `Float64Array` channels for position and rotation and a `Float32Array`
  of twelve components per object. These are private staging buffers outside
  Wasm memory. The caller must establish eligibility before packing. Guard failure
  retains JS execution. A successful call publishes once after all borrows end.
  A publication exception propagates without replay. This interface does not
  analyze or bind a live scene by itself.
- **`report`**: `BUILD_REPORT_SCHEMA_VERSION = "1.0.0"`, `BarrierCategory`, `BarrierReportEntry`,
  `BuildReport`, `build_compiler_report`, and deterministic `BuildReport::render_text()` backing
  `f3d inspect-graph` and `f3d explain`.
- **`codegen`**: `MaterialSpec`, `CompiledPipeline`, `CompiledAppArtifact`,
  `CompilerError`, `compile_specialized_app`.

## 3. Core Invariants

1. **No-Cut Rule**: An optimization refusal is NEVER an application-feature
   refusal. Refused islands stay `OwnerMode::Js`; unspecializable GPU work routes
   to `FeatureRoute::GeneralWebGpu`; native-contract sites route irreversibly to
   `FeatureRoute::ExactBackend`.
2. **Restricted Expression Language**: Unknown JS constructs lower to
   `ExprKind::Opaque` / `StmtKind::Opaque`, conservatively forcing JS ownership;
   never approximated.
3. **No Trace-Based Admission or Dead-Code Elimination**: Observing constant
   behavior or a single branch during capture (`CaptureAdvisory`) NEVER proves
   invariance or eliminates an unobserved branch.
4. **No Baking of Unbound Runtime State**: DOM, viewport, adapter, query string,
   locale, clock, random, and network responses are unbound by default; constant
   folding stops at transitively tainted values, and counter/RNG ordering is
   preserved via `CounterAdvancePrologue`.
5. **Irreversible Construction Classification**: Native contracts
   (`readRenderTargetPixels`, `getContext`, `resetState`, `forceContextLoss`,
   `GLBufferAttribute`, `WebGLXRFallback`), explicit/unresolved `forceWebGL`,
   opaque GL/plugin escapes, unknown `Renderer`/`Backend` subclasses, and
   renderer prototype mutations force `ExactRequired` before binding.
6. **Bounded Worklist Termination**: Every `WorklistOptimizer::run` terminates
   within `max_iterations`, returning `FixpointStatus::CapReached` cleanly on
   non-converging passes rather than looping.

## 4. Implementation Ownership Route

All analysis and planning in `f3d-compiler` executes in first-party Rust
(`no_std + alloc`). Its outputs explicitly separate the Four Promises:
`SpecializedWebGpu`, `GeneralWebGpu`, `RetainedJs`, and `ExactBackend`.

## 5. Error Model

- Bundle ingestion errors: `BundleReadError` (`InvalidJson`, `NotAnObject`,
  `MissingField`, `UnsupportedSchemaVersion`, `MalformedModule`,
  `ArenaCapacityExceeded`) — total, panic-free, `core::error::Error`.
- Specialization errors: `CompilerError` (wrapping `ShaderError`, `GraphError`,
  or empty-scene validation).
- Analysis refusals are non-fatal structured records (`IslandRefusal`,
  `SiteRouteReason`, `FoldDecision::KeptRuntime`) with exact `SourceSpan`s.

## 6. Determinism and Numeric-Fidelity Class

- Module ingestion sorts map keys lexicographically; arenas iterate strictly by
  ascending typed `u32` ID; `SemanticIr::summary().deterministic_hash` is
  byte-for-byte identical across runs and platforms.
- Constant folding only folds finite pure IEEE-754 `Add/Sub/Mul/Div`; `jsnum`
  operators (`%`, bitwise, `Math.min/max/round`) and transcendentals (`sin`,
  `cos`, `tan`, `atan2`, `pow`, `exp`, `log`) remain tagged in
  `NumericSemanticsSummary` for exact JS lowering / browser differential checks
  (Plan §5.4).

## 7. Cancellation Behavior

`f3d-compiler` is purely synchronous and side-effect-free (no async I/O, no
GPU queue effects, no hidden yield points). Bounded recursion depth
(`MAX_AST_WALK_DEPTH = 64`, `MAX_EVAL_DEPTH = 64`) and bounded worklist caps
guarantee deterministic completion.

## 8. Unsafe Boundary

`#![forbid(unsafe_code)]` across the entire crate. Zero FFI, zero raw pointers.

## 9. Feature Flags

- `default = ["std"]`
- `std`: enables `std` support across workspace dependencies.
- `serde`: enables `serde` + `serde_json` (`alloc`-only, `no_std`-compatible)
  for `04.1` bundle reading and structured JSON serialization of IR/reports.
- `--features serde --target wasm32-unknown-unknown` must always compile
  (`f3d-compiler` itself uses `#![cfg_attr(not(feature = "std"), no_std)]` +
  `alloc`; transitive `f3d-math` currently uses `std` floating-point intrinsics
  on `wasm32-unknown-unknown`).

## 10. Conformance Tests

- `crates/f3d-compiler/src/codegen.rs` unit tests: route classification, parity
  honesty, and end-to-end scene+shader+graph specialization.
- `crates/f3d-compiler/tests/compiler_12a_tests.rs`: arena/span handling,
  `04.1` bundle round-trip + schema-version rejection + 2,000-case fuzz loop,
  worklist fixpoint + iteration-cap verification, H1/H2 + adversarial island
  admission tests, all-8-source partial-eval taint/counter/branch tests, and
  irreversible construction-site route/escape classification tests.
- `crates/f3d-compiler/tests/compiler_12a_pipeline_tests.rs`: guard synthesis,
  zero double-execution & zero getter/Proxy trap checks, calibrated cost-model
  tiny-island JS retention vs H1 admission, safe Rust/JS kernel codegen + source
  maps, synchronous run-to-completion lint + exception partial effects, and
  versioned `BuildReport` JSON/text snapshots incl. Plan §3.5 escape copy bytes.
- `tests/e2e/compiler/guards_and_sync.test.mjs`: real V8 `queueMicrotask`
  synchronous-yield interleaving counterexample, real `Proxy` non-trapping
  guard verification, and real throw partial-effect preservation.
- `crates/f3d-core/tests/workspace_lints.rs`: enforces dependency direction and
  absence of browser-binding dependencies.

## 11. No-Claim Boundaries

- `inspect-graph` and its code generation preview describe static decisions.
  Matching an addon leaves the actual field in JS ownership. The graph has no
  live MarchingCubes buffers or publication bindings. The application emitter
  handles guarded field and polygonizer dispatch separately. CPU update plans
  give no WebGPU submission or benchmark credit.
- `VisualPresetMode::Studio` and `VisualPresetMode::Cinematic` unconditionally
  set `allow_parity_benchmark_claim = false`.
- `SiteRouteClass::ExactRequired` (`FeatureRoute::ExactBackend`) NEVER counts
  toward new-backend acceleration.
