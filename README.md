# FrankenThreeD

<div align="center">

[![Status](https://img.shields.io/badge/status-phase%200%2F1%20in%20progress%20%C2%B7%200%20speedup%20measured-yellow)](#honest-status)
[![Upstream](https://img.shields.io/badge/three.js-r186%20pinned-000000)](#the-pin)
[![Core](https://img.shields.io/badge/core-Rust%20%2F%20Wasm%20%2B%20WebGPU-b7410e)](#architecture)
[![Async](https://img.shields.io/badge/async-asupersync%20only-0969da)](#asupersync-is-the-async-foundation)
[![Budget](https://img.shields.io/badge/rust%20ceiling-245k%20lines-8250df)](#workspace-and-budget)
[![License](https://img.shields.io/badge/license-MIT%20%2B%20AI%20rider-yellow)](LICENSE)

</div>

**FrankenThreeD is a Three.js-compatible application specializer with a Rust/Wasm
and WebGPU execution core.**

You give it an ordinary Three.js project. It gives you back a full-compatibility
application package — a self-contained HTML file when the code and resource graph
closes, or a normal networked/module build when it does not — in which the
expensive, provably-closed parts of the frame loop have been compiled into
specialized Rust kernels, packed GPU state, and a persistent render schedule.

Existing authoring knowledge stays useful. You keep writing Three.js.

---

## Honest status

**Phase 0/1 work is in progress: all 11 Rust crates compile (incl. native & optional wasm32 `naga = "=31.0.1"`, non-regex `no_std + alloc` ESSL→StageInterface→GLSL 450→Naga→WGSL pipeline + H1 `MeshToonNodeMaterial` TSL lowering, exact multi-scattering GGX + Kaplanyan-Hill Specular AA in `f3d-shader`, and previous-transform motion history + static/dynamic shadow dirty tracking in `f3d-scene`), a `1.76 MB` (`594 KB` gzip) stripped release Wasm runtime links `asupersync = "=0.7.0"`, a general new-WebGPU renderer route runs ordinary Three.js apps, Epics `F3D-01` (pin/census), `F3D-04` (full module routing & exact boundaries), `F3D-15a` (early H1/H2 shader spike: `42/42` dual-browser differential scenes at `maxChannelDiff <= 1`, `0.0000%` over tol 4, incl. all 4 `ToonShader.js` legacy variants & real `PMREMGenerator` `shiny` PBR), and `F3D-VQ` (`zx1o`, opt-in `--visual-preset studio|cinematic` non-parity pipeline wired live with the zero-ingress 2D texture-native compute stack in `three_renderer.mjs`/`gpu_hdr_canvas.mjs` and verified `7/7` on both `HeadlessChrome/159.0.0.0` Metal-3 and `Safari/27.0.1` WebKit Metal with `isParity=false, allowParityBenchmarkClaim=false`, with `--visual-preset parity` available for source rendering. Eligible browser builds now use forward Studio by default) are closed, 7 of 8 `F3D-03` subtasks (`tmt.1`..`tmt.4`, `tmt.6`..`tmt.8`), 5 of 7 `F3D-05` foundation subtasks (`vqa.1`..`vqa.5`: handles/schemas, Naga-verified wire layouts, checked 38-opcode `F3DP` ABI + 20k-case fuzz suite, dual-browser safe host `memory.grow` transport, and single-writer ownership/epochs), and `F3D-12a` compiler subtasks `63y.1` (dense-arena Semantic IR, `04.1` bundle reader, bounded deterministic `WorklistOptimizer`, `CONTRACT.md`, `f3d inspect-graph` CLI) & `63y.6` (irreversible construction-site route & escape analysis) are closed (`93/268` beads closed; `63y.2` Plan §4.3 5-question island/effect analysis and `63y.7` Plan §4.8 partial-evaluation taint/counter/non-DCE rules are also implemented & unit-verified in `f3d-compiler`, kept open honestly pending `f3d-gate-1-foundation-tzn`). 0 of 5 kill gates are closed; no uncontended headline speedup has been claimed.**

| Question | Answer |
|---|---|
| Is there a Cargo workspace? | **Yes (11/11 crates compile; Epics `F3D-15a` & `F3D-VQ` closed; `F3D-05.1`–`05.5` closed)** — `f3d-core` (`11,303` lines, `107/107` tests incl. exported Draft 2020-12 JSON schemas validated against real `evidence/03.7/*_capabilities.json` & `compatibility/three-r186.json` `3,647` records, cross-crate Naga WGSL offset/span verification in `layout_naga_validation.rs`, dependency-direction browser-binding guard, and 100k-step ownership/BorrowScope property tests), `f3d-math`, `f3d-scene` (`6,848 / 25,000` lines, `31/31` tests PASS + `wasm32-unknown-unknown` PASS, `0` warnings: `prev_world_matrices` motion history, static/dynamic shadow dirty tracking, `O(dirty)` `SemanticDependencyGraph` [`F3D-06.3`] proving all 3 Plan §4.10 non-invalidation rules, non-pipeline-invalidating structural `Remove`, sparse dirty-word span drains, and `0` words scanned on 10k-object quiet frames, r186 `AttributeHistory` separating CPU mutations, upload requests, and per-replica GPU-visible shadows with 4-byte sub-word padding & 150-step oracle parity, safe-Rust `MarchingCubesKernel` [`F3D-09.1`] verified **100% bit-exact** via FNV-1a64 & IEEE-754 bit samples against live Node AND live Chrome 159 / Safari 27.0.1 browser Wasm vs pinned r186 `MarchingCubes.js` across 39,603 vertices / `{28, 40, 56}` grids, `MarchingCubesUploadPlanner` [`F3D-09.2`] proving per-replica allocation tracking, zero steady-state GPU buffer allocations, zero-vertex active-range no-op, `reinit` residency bump, and zero early uploads, live dual-browser Wasm `F3dTransformHierarchy` differential suite `tests/e2e/scene/hierarchy.mjs` [`F3D-06.2`: **`6/6` PASS at `maxAbsDiff = 0` IEEE-754 `f64` bit-exact** on BOTH Chrome 159 & Safari 27.0.1 vs pinned r186 `Object3D.updateMatrixWorld` across 1,024-node negative-scale/hierarchical-shear/singular trees, dirty-subtree `nodesVisited = subtreeSize = 214 / 1024`, quiet-frame `0`-node solve, `matrixWorldAutoUpdate = false` + re-enable parity, and 50-step adversarial reparenting, `evidence/06.2/`], plus binned-SAH `SceneBvh` & `TriangleBvh` [`F3D-06.5`] verified 100% identical to brute-force across 200 random scenes & 100 rays incl. non-unit ray intervals, `NaN`/empty refit & triangle hardening, coincident tie-breaking, canonical `faceIndex` separation, `always_test` prefilter safety, and SAH degradation refit heuristics), `f3d-assets` (`4,860 / 20,000` lines, `16/16` tests PASS + `--no-default-features --target wasm32-unknown-unknown` PASS, `0` warnings: `CONTRACT.md`, GLB validator, Forsyth/octahedral `mesh_opt`, content-addressed `AssetManifest` + `VirtualResourceResolver` [`F3D-10.1`] preserving `setPath`/`setResourcePath`/`setURLModifier` r186 ordering/`import.meta.url`/`?query#fragment`, strict standalone closure validator [`F3D-10.4`, wired into `f3d check-closure`] enforcing URL/dynamic-import spans, Sponza-style `ExternalIndexLock`, `ClosureLimits`, path-traversal rejection, and hardened IPv4/IPv6/authority/port SSRF & credential capture isolation, standalone HTML packer [`F3D-10.2`, wired into `f3d pack-standalone` with optional `--closure`] with context-aware HTML/script/CSS encoding, `<link rel="icon" href="data:,">` Safari CSP favicon suppression, script-aware `<style>`/`<script>` HTML5 reparse validation, cached bounded-chunk Base64 decode with prototype-safe lookup & canonical padding checks, honest startup memory accounting, minimal CSP publication, networked/isolated deployment selector + COOP/COEP header verifier [`F3D-10.3`], strict standalone packaging request interceptor + empty-hash/notice guard [`F3D-10.5`], and asset preprocessing legality & automatic runtime codec inclusion policy [`F3D-10.7`: proof-gated GLB/texture passes, loader-visible reorder & lossy refusal, async loader turn/order verifier, dedupe instance-isolation verifier, automatic runtime codec closure for file/drag-drop inputs feeding `F3D-18a.5` Rule 6]; live dual-browser proofs `tests/e2e/packaging/standalone.mjs` [`2,592,759` B single HTML embedding real `1.79 MB` stripped Wasm in 28 bounded 64 KiB chunks, `0` subresource requests, CSP `connect-src 'none'` fetch block, hostile `</script>` shader neutralized, live Rust `F3dMarchingCubes` `888` verts], `tests/e2e/packaging/networked.mjs` [COOP+COEP `crossOriginIsolated` + `SharedArrayBuffer` + `WebAssembly.compileStreaming` vs unisolated detection], `tests/e2e/packaging/verify_harness.mjs` [`F3D-10.5`: `2/2` phases PASS under server-enforced CSP headers & `Cache-Control: no-store`, `0` CSP violations, `0` denied subresources, hash-verified H1 query-string WebGPU→WebGL2 reload + `expectNativeGL`, resize/material/loader-error/file-input/dispose-reopen sweep], and `tests/e2e/assets/preprocessing.mjs` [`4/4` PASS: consolidated GLB vs multi-file HTTP `/fixtures/hero.gltf`+`hero.bin` deep semantic parity via pinned r186 `GLTFLoader`, async `onProgress->onLoad` order, byte-deduped object+geometry buffer isolation, unseen `File` input load with runtime `GLTF`/`DRACO`/`KTX2` codecs] all PASS on Chrome 159 & Safari 27.0.1, `evidence/10.2/`, `evidence/10.3/`, `evidence/10.5/`, `evidence/10.7/`), `f3d-shader`, `f3d-graph`, `f3d-gpu` (`5,683 / 27,000` lines, `24/24` tests PASS + `3/3` `--no-default-features --features std` telemetry compile-out PASS + `--no-default-features --target wasm32-unknown-unknown` PASS, `0` warnings: generation-checked 5-state `GpuResourceRegistry`, separate 3-pool memory budgets, LRU `PipelineVariantCache` refusing failed compiles & bundle-pinned evictions, 5-boundary `GpuJob` commit model proving cancellation is never rollback, LIFO `ErrorScopeSerializer`, device-loss state-class table, 2-frame `SubmissionEpochTracker` credit window, bounded `(9×4 = 36)` lifecycle cancellation matrix [`F3D-22a.4`], bounded draw buckets, automatic instancing legality, structural `RenderBundleCache` + mandatory empty-`executeBundles([])` `RenderPassStateCache` reset, capability-gated `IndirectBucketPlanner::build_with_capability` [`F3D-08.6`: `NativeFirstInstance` vs `BucketBaseFallback`, `IndirectPlanCost` zero-instance slot accounting, bounded `group_compatible_texture_slots`], zero-allocation separated `f3d.telemetry.v1` namespace [`F3D-07.7`] with untouched `SourceLogicalInfo`, multi-pass GPU timestamp accumulation, Chrome 100 µs quantization / `Unavailable` honesty, bounded `EveryNFrames` sampling, & compile-out flag, and forced new-backend call-path attribution & `expectNativeGL` ownership assertions [`F3D-07.6`: per-route counters, `ForcedNewBackend` retained-draw rejection & `Exact`-lane enforcement with offending stack, realm-intrinsic WebGL check]; live dual-browser WebGPU suites all PASS on BOTH Chrome 159 Metal-3 and Safari 27.0.1 WebKit Metal with `0` uncaptured GPU errors: fault/bundle-reset `tests/e2e/fault/webgpu_fault_suite.mjs` `6/6`, device-loss injection during compile/upload/submit + unrecoverable + flag-classified deliberate teardown `tests/e2e/fault/device-loss.mjs` [`F3D-22a.3`] **`5/5` PASS**, WebGPU + live compiled Wasm `memory.grow`/ABA lifecycle cancellation matrix `tests/e2e/fault/lifecycle_matrix.mjs` [`F3D-22a.4`] **`7/7` PASS (`0` leaks, `0` stale publications)**, render-bundle structural key / dynamic-offset rebuild / live `pushErrorScope` empty-`executeBundles([])` negative+positive reset / 2-slot ring parity `tests/e2e/bundles/bundles.mjs` [`F3D-08.4`] **`6/6` at `maxPixelDiff = 0`**, extended Red-A/Blue-B `tests/e2e/counterexamples/queue_counterexamples.mjs` [`F3D-08.7`] `8/8`, portable indirect capability paths `tests/e2e/indirect/paths.mjs` [`F3D-08.6`: `bucket-base-fallback` vs `native-indirect-first-instance`, single + multi-instance `instanceCount=2`, `slots=6/active=3/zero_instance=3`, `crossPathMaxPixelDiff=0`], camera/projection/output conventions `tests/e2e/output/conventions.mjs` [`F3D-07.8`: public `projectionMatrix` invariance, canvas-vs-RT & live pinned r186 `THREE.WebGLRenderer` parity, dual draw-order reversed & log depth, viewport/scissor origin, pinned r186 `CubeCamera` off-axis 3D-gradient orientation across all 6 faces, premultiplied/opaque alpha] **`13/13` at `max_err = 0`**, and forced new-backend call-path attribution `tests/e2e/route/attribution.mjs` [`F3D-07.6`: pre-eval `__F3D_ROUTE_LANE="forced-new-backend"`, zero-retained new WebGPU pass, deliberate pinned r186 `WebGLRenderer` retained draw refused across all 5 WebGL2 draw hooks with captured JS call stack, exact-lane authentic `WebGL2RenderingContext` verified & both fake proxy and prototype-forged handles rejected] **`3/3` PASS**, `evidence/22a/`, `evidence/22a.3/`, `evidence/22a.4/`, `evidence/07.6/`, `evidence/07.8/`, `evidence/08.4/`, `evidence/08.6/`, `evidence/08.7/`), `f3d-runtime` (`36,053` lines, release `wasm32-unknown-unknown --features browser` bound to `out/browser-probe/f3d_runtime_bg.wasm` `1,792,375` B raw / `605,116` B gzip-9, incl. checked 38-opcode `F3DP` v1 binary decoder `decode_and_validate_packet_wire` & `abi_fuzz_tests.rs` `3/3` PASS across 20,000+ packet/handle/layout fuzz cases and `F3dMarchingCubes` Wasm bridge with bulk `addBallBatch` + zero-inbound-copy `js_sys::Float32Array::copy_from` preserving `===` JS array identity; verified **4/4 bit-exact PASS** in both live Chrome 159 & Safari 27.0.1 Wasm alongside **13/13** live Chrome bridge counterexample zero-regression, `evidence/09.1/wasm_marching_cubes_{chrome,safari}.json`), `f3d-compiler` (`9,239 / 24,000` lines, `20/20` tests PASS + `wasm32-unknown-unknown` PASS, `0` warnings, **9/9 `F3D-12a` subtasks + `F3D-10.6` bounded semantic build cache implemented**: dense-arena Semantic IR, `04.1` bundle reader + 2,000-case fuzz corpus, bounded deterministic `WorklistOptimizer`, Plan §4.3 5-question island/effect analysis, Plan §4.4 Proxy-free source-level write barriers & `DirtyBatchBitset` + 200-sequence JS property suite `3/3` PASS, Plan §4.5 guards/zero-double-execution deopt/materialization/M5-calibrated cost model, Plan §4.8 8-source partial-eval taint/counter/non-DCE analyzer, Plan §4.9 synchronous run-to-completion lint & V8 `queueMicrotask` interleaving counterexample `3/3` PASS, Plan §5.6 irreversible construction-site route/escape analysis, safe Rust/JS kernel codegen with source maps, versioned `BuildReport` verified against real 44-module H1 & 8-module H2 `04.1` bundles, and bounded-capacity content-addressed `BuildUnitCache` + non-empty `verify_deterministic_rebuild` [`F3D-10.6`: length-prefixed 128-bit semantic keys, color-only edits reusing 100% of island kernels & assets, ABI/layout bumps invalidating all units, `evidence/10.6/incremental_cache.json`]), `f3d-cli` (`2,721 / 7,000` lines, `14/14` tests incl. `f3d inspect-graph`, `f3d check-closure`, `f3d pack-standalone [--closure]`, `f3d explain`, `f3d verify`, `f3d verify-upstream` tested against the real `3,647`-record `compatibility/three-r186.json`, and `f3d verify-cache`), `f3d-conformance` (`5,458 / 24,000` lines, `18/18` tests + `wasm32-unknown-unknown` PASS, `0` warnings, full `CONTRACT.md`: `F3D-18a.4` 3 production-route lanes [`Functional`, `ForcedNewBackend`, `Exact`] + 5-column non-substitutable per-family coverage matrix refusing cross-lane credit or merged percentages, `F3D-18a.7` original-vs-candidate equivalence engine with HUD-isolated silhouette/pixel diffing, causal-order trace diffing, lifecycle checks, 3-lane route enforcement, and frozen Protocol v1 tolerance lock, `F3D-18a.5` manifest status updater & all 7 Plan §14.10 upstream release-verifier rules reporting 5 strictly separate disaggregated coverage counts without any merged percentage, and cross-crate integration proving `F3D-10.7` codec closure -> Rule 6, `F3D-07.6` route attribution -> lane updater, and `F3D-10.6` deterministic standalone rebuilds; plus `F3D-06.4` pinned r186 public state materialization & identity suite `tests/e2e/scene/materialization.test.mjs` `4/4` PASS; `123,455` workspace Rust lines + `1,409` charged Asupersync host lines = `124,864 / 245,000` ceiling). `f3d-shader` (`13,416 / 30,000` lines, `44.7%`, `no_std + alloc` & `serde,naga-glsl` verified, `#![forbid(unsafe_code)]`) includes a token/AST ESSL 1.00/3.00 preprocessor (short-circuit `#if`, UTF-8-safe template/paste scanning, comment/string-aware JS export extraction, full r186 vertex preludes incl. `USE_SKINNING`/`USE_INSTANCING_MORPH`/`USE_UV2`/`USE_UV3`), semantic normalizer with explicit coordinate-system & interface conventions (`conventions.rs`: single clip-Z remap, `gl_FragCoord.y` flip, `dFdy` negation, base-instance `gl_InstanceID`, MRT `gl_FragData[n]` incl. octal literals, auto-`flat` integer varyings, array `@location` sizing & explicit-slot collision rejection, `<16B` scalar/`vec2` uniform-array 16B stride packing into `*vec4` for `USE_MORPHTARGETS`/`bool[N]` Safari WGSL 1.0 parity, on-demand IEEE-754 `f3d_isinf`/`f3d_isnan` polyfills for `USE_TRANSMISSION`, `bvecN` component / multi-dim `bool[M][N]` / `.length()` `std140` lowering, scope/struct-shadow-aware constant-indexed 1D sampler-array scalarization for `USE_SHADOWMAP`, matrix vertex-input column splitting for `USE_INSTANCING`, combined-sampler fn-param & unnamed prototype splitting, `std140` layout, point-sprite quad expansion, call-graph pruning), exact Fdez-Agüera/Turquin multi-scattering GGX + Karis/Lazarov DFG + Kaplanyan-Hill Specular AA (`specializer.rs`), H1 `MeshToonNodeMaterial` TSL lowering (`toon_node.rs`), and `naga = "=31.0.1"` bridge (nested uniform struct `@align(16)` restoration, mip-0 `textureSampleCompareLevel` & vertex/compute `textureSampleLevel` lowering, interprocedural non-uniform callee lowering via `collect_non_uniform_callees` for non-uniformly-called fragment helpers like `getShadow`/`getPointShadow`, and sound fragment-stage `if`-branch derivative hoisting → `dpdx`/`dpdy` + `textureSampleGrad` with pre-`if` SSA reuse, independent `if`/`else` mutation tracking, & leaf-first/emit-order handle renumbering): `29/29` Rust tests pass (`0` warnings; `f3d-conformance` runs `5` workspace checks incl. ESSL & toon lowering, `12/12` tests pass); Naga validates **`41/41` expanded corpus programs** spanning **all `18/18` pinned r186 `ShaderLib/*.glsl.js` files**, and **live Chrome 159 (Dawn Metal-3) + Safari 27.0.1 (WebKit Metal)** compile **`41/41` (`82/82` WGSL modules, `0` compilation errors, `0` uncaptured GPU errors; `evidence/15a.1/essl_corpus_{chrome,safari}.json`)** incl. PMREM `ENVMAP_TYPE_CUBE_UV`, `USE_TRANSMISSION`+`USE_DISPERSION`, `USE_MORPHTARGETS`, `USE_BATCHING`, `USE_DISPLACEMENTMAP`+`USE_BUMPMAP`, `USE_SKINNING`, `USE_LOGDEPTHBUF`, rect-area + sun lights, and basic/PCF/VSM/multi-light point & spot shadows. Also verified on both browsers: `12/12` `15a.1` `ShaderLib` compiles, `7/7` `15a.4` convention GPU draws, `4/4` `15a.3` H1 toon compiles + `3/3` differential renders vs `THREE.WebGPURenderer` (`maxDiff <= 1`, `0%` over tol 4), `15/15` `15a.2` H2 compiles + `18/18` differential `MarchingCubes` renders vs `THREE.WebGLRenderer` (`maxDiff <= 1`, `0%` over tol 4, incl. all 4 `ToonShader.js` variants & real `336×256` `rgba16float` PMREM `shiny`), and opt-in `F3D-VQ` (`--visual-preset studio|cinematic`, `isParity=false, allowParityBenchmarkClaim=false`) `7/7` dual-browser GPU showcase (`evidence/visual_quality/visual_quality_showcase_{chrome,safari}.json`: procedural studio/sky PMREM IBL, 256-bin compute auto-exposure, thin MRT G-buffer + per-object motion merge, half-res visibility-bitmask SSGI Cornell bleed + Jimenez multi-bounce AO, 3-cascade texel-snapped CSM + temporal IGN PCSS + static cache, and 2D texture-native 4-mip SPD Hi-Z + half-res SSR + 0.75× TSR + fused AgX/RCAS/dither). Generated WGSL snapshots in `evidence/15a.*/wgsl/` (`73` files, `15,029` lines) are compiler output, not hand-authored WGSL (`0` hand-authored `.wgsl` files; `scripts/line-count.sh` reports them separately). Optional `f3d-runtime/runtime-shader-naga` (`0` B in default runtime) adds `+921,451` B raw / `+313,786` B gzip-9 (`evidence/15a.5/naga_admission_record.json`). JS/TS production under `tools/` is `127,324` lines (over Plan §17.2's `~12,000` target). |
| Is the upstream oracle pinned? | **Yes (Epics `F3D-01` & `F3D-04` closed — all 7 `6mv.*` children verified)** — Three.js r186 pinned at commit `148ef33ecb6d2502ff796d4554abd1549c95d519` (tag object `819fadd6b663b74d828c6af72a543024f74d3877`), shallow git checkout verified with `1,778/1,778` package exports reconciled (`1,745/1,745` live Chrome 158 ESM imports, `evidence/04.2/`; exact-backend WebGL2 contract incl. post-restore draw verified bit-exact on Chrome 158 & Safari 27.0.1, `evidence/04.3/`; H1 dual-backend routing & reload, `evidence/04.4/`; startup-boundary classifier + deferred Red-A/Blue-B snapshots + real CDP trusted gesture, `evidence/04.5/`; 5/5 Phase-0 smoke suite incl. `Flamingo.glb` round-trip, `0 new-backend cases`, `evidence/04.6/`; unmodified H1 through dev facade on both backends with GUI `reload()`, `3,832,599` B retained upstream JS, `evidence/04.7/`). |
| Are test evidence conventions in place? | **Yes (`tmt.1`, `tmt.2`, `tmt.3`, `tmt.4`, `tmt.6`, `tmt.7`, `tmt.8` closed)** — structured event schema, shared deterministic harness (`tools/harness/deterministic_harness.mjs`, `evidence/03.1/`), fair 2-credit uncapped offscreen completion lane (`tests/e2e/webgpu_renderer/completion_lane.mjs`, `evidence/03.2/`), frozen R1 recipe and historical, ineligible pilot selections (`benchmarks/r1-recipe-v1.md`, `benchmarks/references/selection-v1.json`, `evidence/03.3/`), hardware-timestamped critical-path decompositions for H1/H2/H7/H8 (`tools/harness/reference_profile_decomp.mjs`, `evidence/03.4/`), frozen performance protocol v1 (`benchmarks/protocol-v1.{md,json}`, `evidence/03.6/ref_vs_ref_dry_run.json`), device matrix & reserved-device/thermal discipline (`benchmarks/devices-v1.json`, `tools/harness/{reserved_device_check,thermal_sustained}.mjs`, `evidence/03.7/`), and paired statistical pipeline (`f3d bench analyze --protocol`, `crates/f3d-conformance/src/bench_stats.rs`, `evidence/03.8/`). |
| Does Rust code execute in real browsers? | **Yes (Chrome 158 & Safari 27.0.1)** — stripped release `out/browser-probe/f3d_runtime_bg.wasm` (`1,764,052` B raw / `594,364` B gzip) passes **both Chrome 158 and Safari 27.0.1 (`WebKit/605.1.15`)** Asupersync `0.7.0` foundation probes (`execution` 12/12, `cancellation` 6/6 + negative `generation-check`, `starvation` 3/3 rounds: `evidence/02.2/`, `02.3/`, `02.5/`), live Apple Metal-3 Red-A/Blue-B single-submit tests (`rust_core_bridge.test.mjs`, `rust_core_live_wasm_e2e.test.mjs`), and all 4-variant Kill-Gate-2 bridge preconditions (`direct`, `bulk`, `chatty`, `generated`, `excluded_variants=[]`; `evidence/03.5/m5_bridge_summary.json`). Physical iPhone 17 Pro Max runs remain open. |
| Is the browser runtime dependency reproducible? | **Yes** — published `asupersync = "=0.7.0"`, `naga = "=31.0.1"`, and `wasm-bindgen = "=0.2.128"` family with exact `Cargo.lock` checksums recorded in `DEPENDENCY_ADMISSION.md` and `UPGRADE_LOG.md`. |
| Is the WebGPU bridge implemented? | **Partly (`F3D-05.1`–`05.5` closed; `05.6` & `05.7` 13/13 live dual-browser verified)** — explicit WebGPU scene/canvas owners (`tools/ingest/three_scene.mjs`, `gpu_canvas.mjs`) with lazy per-device queue-fence deduplication (`onSubmittedWorkDone` `5 → 2` per frame on H2), device-loss handling, and `f3d_rust_core_bridge.mjs` live Wasm probe; full command preparation remains in JS under `tools/ingest/`. Both Chrome 159 (Dawn Metal-3) and Safari 27.0.1 (WebKit Metal) pass the full `F3D-05.4` linear-memory growth E2E (`tests/e2e/transport/growth.mjs`, `6/6` checks, `evidence/05.4/`), `F3D-05.6` live WebGPU bridge suite (`tests/fixtures/gpu_bridge/test_harness.mjs`, `0` pixel diffs, `0` steady-state bind-group creations across all 8 runners, `evidence/05.6/`), and all **13/13** dual-control `F3D-05.7` counterexamples incl. separate WebGL2/WebGPU native-context ownership (`tests/e2e/bridge/test_harness.mjs`, `evidence/05.7/`). Contended M5 dual-browser 4-variant bridge measurements (`evidence/03.5/m5_bridge_summary.json`, 1,200 frames/variant) pass all 4 lanes on **both** Chrome 159 and Safari 27.0.1 (`visibility_state=visible`, `0` pixel diffs). Physical iPhone 17 Pro Max Safari + uncontended reserved-device Kill Gate 2 sign-off remain open under `tmt.5` (blocking `vqa.6`/`vqa.7` closure). Retained CSS2D/CSS3D/SVG, H1–H8 controls, Inspector/`__THREE_DEVTOOLS__`/Editor, and WebAudio (`AudioListener`/`Audio`/`PositionalAudio`/`AudioLoader` + accelerated `transform_batch` camera listener, real CDP trusted click on Chrome 159) verified on both Chrome and Safari 27.0.1 (`evidence/21a.1/`, `21a.2/`, `21a.3/`, `21a.4/`). |
| Is there a compiler, renderer, or CLI? | **Partly** — `node tools/ingest/cli.mjs app.html --build-app out --route-webgpu-renderer` (or `--route-webgl-renderer`) builds runnable packages (`tools/ingest/three_renderer.mjs`, `general-webgpu` route; opt-in `--visual-preset studio|cinematic` routes to the zero-ingress 2D texture-native compute pipeline by default). Conservative escape analysis retains upstream ownership for dynamic/prototype-mutating cases (including H1's `Inspector`). Native `f3d` CLI (`crates/f3d-cli`, `14/14` tests) covers `inspect`, `inspect-graph` (analyzing real `04.1` module graphs through `f3d-compiler` with optional `--codegen`), `check-closure` (strict standalone asset/URL/index-lock/path-traversal closure validator over `f3d-assets`), `pack-standalone` (context-aware HTML/script/CSS standalone packer with optional `--closure` enforcement, reparse verification, chunked Base64 memory accounting, and minimal CSP), `explain` (rendering versioned `.f3d-report.json` reports), `verify` (original-vs-candidate equivalence engine with HUD-excluded pixel/silhouette diffing, causal trace diffing, lifecycle steps, 3-lane route assertions, `--out-dir` JSONL/summary archival, and Protocol v1 tolerance lock requiring `--unscored` to loosen), `verify-upstream` (manifest status updater & 7 §14.10 release-verifier rules over `compatibility/three-r186.json` reporting 5 disaggregated coverage fractions with zero merged percentages), `verify-cache` (deterministic standalone rebuild verifier & scripted incremental edit cache-hit runner archiving `evidence/10.6/incremental_cache.json`), `verify-shader`, `compile-essl`, `lower-toon`, `inspect-glb`, `conformance` (`5` checks), and `bench analyze --protocol` (refusing scored batches against unset `protocol-v1.1` artifact budgets). |
| Does the new renderer match upstream pixels? | **Hardware-tested across 173 scenarios (strict `±4 / 0.10%` limit, Apple M5 Ultra Metal-3 Chrome 158 CDP, `--direct-facade` harness)** — WebGPU surface: **125/127 PASS** (**112** bit-exact `0/0`, **126/126** runnable within 2%, 1 minor strict-only delta `0.12%` in `native_material_lobe_updates` root-caused to upstream `WebGPUAttributeUtils.js` silently widening `uint16` index buffers to `uint32` vs FrankenThreeD's compact `uint16` affecting Metal-3 TBDR quad-helper `dFdx`/`dFdy`—proven `0/76,800` bit-exact when index format matches `uint32`, 1 upstream r186 `reference-error` `native_batches_array_camera_msaa`; `evidence/parity_metal3_webgpu_strict.log`). WebGL surface: **44/46 PASS** (**31** zero-mismatch / **28** strictly `0/0`, **46/46** = 100% within 2%, 2 minor strict-only deltas `0.24%–0.29%` tracked in `cb7u` blocking reopened `e1jx`; `evidence/parity_metal3_webgl_strict.log`). |
| Has the symbol/export census been run? | **Yes (inventory only, not a pass claim)** — `compatibility/three-r186.json` (`1,247` modules, `3,647` symbols, all `unclassified`, `213` registrations), `compatibility/upstream-tests-r186.json` (`280` test files, `222` src-level imports, `499` unit-tested vs `3,148` untested symbols), `compatibility/family-matrix-r186.json` (`3,647/3,647` mapped to 27 Plan §5.12 families, `0` unmapped), and `compatibility/workflow-crosswalk-r186.json` (`607/607` examples, 11 editor workflows). |
| Have benchmarks or hardware targets run? | **Diagnostic only (0/5 kill gates closed)** — paired 192×144 offscreen H2 (`webgl_marchingcubes.html`, 5×60 frames, **contended** Apple M5 Ultra Metal-3 Chrome 158): candidate **`288.33 ± 15.05 fps`** vs WebGL2 **`292.74 ± 9.17 fps`** (`f3d bench analyze` equal-weight geomean **`0.9843×`**, 95% block-bootstrap CI **`[0.9545×, 1.0276×]`**, verdict `BelowTarget`, up from `101.04 fps` / `0.334×`, `maxFractionAbove12 = 0`; `evidence/03.2/h2_metal3_paired.json`, `evidence/03.8/h2_metal3_analysis.{json,md}`). Safari 27.0.1 hardware WebGPU capability captured (`is_fallback_adapter=false`, `21` features, `evidence/03.7/safari_metal_capabilities.json`). Uncontended full-resolution headline runs, physical iPhone 17 Pro Max, and Windows discrete GPU strata remain open (`benchmarks/devices-v1.json`). |

The plan is deliberately written to be falsifiable. It specifies kill gates that
can stop this project early, and it says so explicitly. Treat every number below
as a **target or a budget**, never as a result.

---

## Run the application tests

With the [pinned Three.js checkout](#the-pin) in `upstream/three.js`, Node 24+
and the dependencies in `tools` installed, run `npm --prefix tools test`.
This runs the portable tests followed by the hardware tests. The latter
require Chrome with hardware WebGPU and WebGL2. Set `F3D_CHROME_BIN` for a
nonstandard Chrome location.

On hosts without a GPU, run `npm --prefix tools run test:runtime` and
`npm --prefix tools run test:optional`. The [test guide](tests/e2e/packaging/README.md)
describes the browser checks, their scope and the remaining gaps.

## Build and run an application

Build the native CLI from this checkout and install the pinned Node tooling.
Use a fresh output path for each build. The default deployment is a directory.

```bash
npm ci --prefix tools
cargo build -p f3d-cli --locked
f3d="${CARGO_TARGET_DIR:-target}/debug/f3d"
"$f3d" inspect ./app/index.html --format json
"$f3d" build ./app/index.html --out ./dist
"$f3d" explain ./dist.f3d-report.json
"$f3d" serve ./dist --port 8080
```

`inspect <entry>` reads the source module graph without executing the
application, bundling it or writing output files. The default text report
shows renderer decisions and barriers. For matching Euler or instance-matrix
loops, it lists the inputs, writes and fallback at each source location.
JSON exposes these as `update_candidates` alongside module hashes. The live
objects still have to pass the kernel's guards when the application runs.
Use the same `--document-root` or `--target node` as the intended build.
An HTML page with only classic scripts can have zero module roots.
Running `inspect` without an entry still prints the upstream pin and preset.

Both commands accept `.ts` and `.mts` modules with erasable types when the
Node host provides `module.stripTypeScriptTypes`. Use explicit import
extensions. The frontend strips types without type checking or loading
`tsconfig.json`. Use your project's JavaScript output for JSX, enums and
other syntax that needs code generation.

```bash
"$f3d" inspect ./src/main.ts --format json
"$f3d" build ./src/main.ts --compat full --deployment networked --out ./dist-ts
```

For a single document, `--standalone` requires a closed static resource graph.
Use `--deployment networked-html` for an application like H1 whose Inspector
can import live extensions. The two built-in extensions travel with the page.
These examples use the pinned checkout and opt into guarded numeric compilation.

```bash
"$f3d" build upstream/three.js/examples/webgpu_performance_renderbundle.html \
  --deployment networked-html --specialize-numeric --out ./demo/h1.html
"$f3d" build upstream/three.js/examples/webgl_marchingcubes.html \
  --standalone --specialize-numeric --route-webgl-renderer --out ./demo/h2.html
"$f3d" explain ./demo/h2.f3d-report.json --format json
"$f3d" serve ./demo/h2.html --port 8080 --csp
```

The `application` section records what the builder emitted. Check
`renderer_route.routed` and `reason` for the construction decision.
`visualRequest`, `visualPipeline` and `surfaceEnhancement` distinguish the
requested look, selected pipeline and material changes on a retained route.
`numeric_kernels` counts generic kernels. H2 can have zero of those and
still compile its field updates and polygonizer under
`library_kernels.marchingCubes`. The build sets `runtime_execution` to
`unobserved`. Guards and the actual host determine what executes.

Use the application runtime for the optional Rust path. The build script
requires the `wasm-bindgen` CLI version pinned in `Cargo.lock`.

```bash
scripts/build-runtime-package.sh --application
"$f3d" build upstream/three.js/examples/webgpu_performance_renderbundle.html \
  --deployment networked-html --specialize-numeric --specialize-rust-core \
  --out ./demo/h1-rust.html
"$f3d" build upstream/three.js/examples/webgl_marchingcubes.html \
  --standalone --visual-preset parity --route-webgl-renderer \
  --specialize-numeric --specialize-rust-core --out ./demo/h2-rust.html
"$f3d" explain ./demo/h2-rust.f3d-report.json --format json
```

H1 keeps the source renderer by default. Requesting both numeric and Rust
specialization lets the verified Inspector bundle use general WebGPU at
parity without a renderer flag. Check for `requested-rust-numeric` in the
route decision. Inspector's saved WebGL setting still selects real WebGL.

The builder looks for a complete binding and Wasm pair in
`out/browser-application`, then `out/browser-probe`. The latter includes
the full browser host and foundation probes. To pin a particular pair, pass
`--rust-wasm-pkg <directory>`. A missing explicit package fails the build.
Routed renderers share the core at `renderer.init()`. With the full browser
package, both routed constructors use Asupersync to prepare a new WebGPU
device. After a successful request, `renderer.info.f3d.devicePreparation`
reads `rust-wasm-asupersync`. The lean package and borrowed devices skip
this task. Exact WebGL construction stays with Three.js. A guarded update
can still run through source-derived Wasm or retained JavaScript.

For a routed numeric build, read the included adapters on `renderer.info.f3d`.
`eulerUpdateDiagnostics(group)` reports published rotations and
`instancedMatrixUpdateDiagnostics(mesh)` reports updated instances.
`transformBatchDiagnostics(root)` counts published transforms, with
`rustObjects` for the Rust portion. Within that count, `rustAutomaticObjects`
records rows sent through the compact Rust export, including sparse edits
whose affected branches share a single external parent.
`rustIdentityBasisObjects` counts rows that sent only quaternion and scale
because the parent transforms were identity.

For H2, read
`marchingCubesDiagnostics(effect)`. Its `rustWasmCalls` counts polygonizer
publications and `ballLoops.rustWasmCalls` counts field batches.
`rustGridReuses` counts polygonizations that used the Rust grid from the
immediately preceding batch. The original `update()` still runs and publishes
geometry synchronously. The `fields` stage alone uses source-derived Wasm.
Read these counters before and after
the interaction. A guard refusal can leave the original loop in charge.

Browser builds route eligible Three.js constructors to WebGPU automatically.
Use `--target node` for a networked JavaScript module that needs Node package resolution.

`f3d build` lights eligible browser scenes in the forward material shader.
The default `forward-studio` path keeps the source resolution and MSAA
request. It meters HDR scenes on the GPU, darkening the image when you face
bright windows and recovering more slowly in shade. Other defaults include
softbox reflections, fill and shadows. When a hemisphere light tints the
shadows, Studio reduces its camera-relative fill to preserve that color.
Small rigid models lit by a filtered environment map can also cast
shadows onto the studio floor. The renderer projects the uploaded
triangles along the key light and reuses the projection during camera
orbits. Geometry uploads and model transforms invalidate the projection.
An existing floor, deformation or custom draw callbacks can rule it out.
The same 320×320 projection stores the highest blocker along each light
ray in a second attachment (200 KiB). Comparing heights before filtering
lets a roof shade a wall even if the camera cannot see the roof. Very thin
parts can fall between samples. On a model under a Three.js Sky, the
inferred ground also reflects visible surfaces through a patchy film.
Reflections fade when the reflected ray leaves the view or encounters
unrelated foreground geometry.

The exposure meter weights visible color by alpha. To avoid exposure
pulses while panning past evenly spaced lights, the compact meter takes
one sample at a fixed offset within each cell of a grid up to 256×144.
The offsets vary across cells and stay fixed across frames. The automatic
forward meter adapts in photographic stops, so a bright-to-dark move
starts without a large jump in gain. A camera cut takes the new reading
immediately. On full-frame perspective views with ordinary depth, the
output shader samples nearby depth to shade creases and contact points.
For a substantial color return at least four pixels away, it also checks
depth at the projected midpoint. A foreground surface can suppress color
bleeding without erasing contact darkening. Thin blockers can still fall
between samples. Studio skips translucent pixels and keeps the original
1× or 4× scene samples.

On an ordinary SDR canvas with no authored tone mapping, the automatic
AgX curve fades in as the scene gets darker. In a bright view it leaves
the linear colors alone. An explicit tone curve keeps a narrower range
of automatic gain outside HDR interiors. When an app sets exposure to
a value other than one, the renderer applies that exposure with no extra
meter gain and skips the glare pyramid. It reuses the fixed gain until
the app returns to one, then meters the current view again. In this
manual mode a single point light inside an emissive mesh can still show
a small halo. The center of the lamp must be bright at the selected
exposure and match the visible depth.
The meter and glare extraction ignore non-finite color components so a
malformed highlight cannot drive exposure for the entire frame.
The meter also marks which parts of the current image can scatter light.
Where the whole filter footprint is dark, the lens skips 16 texture
samples. A bright source elsewhere can still cast a diffraction streak
across that part of the image.

For a neutral, untextured Phong floor that receives a directional shadow
with depth writes disabled, Forward Studio shapes the light across the
shadow projection before fog. With a single intact rectangular receiver
and opaque subjects, the output shader can also trace a short reflection
from the floor into the visible scene. The reflection ends at the plane
bounds. Offscreen surfaces and hidden sides of objects are missing.

The optional lens effect switches off above 2560 × 1440 pixels. On a
fallback adapter or under sustained frame pressure, Studio also skips
extra screen-space contact shading where the scene needs no ground,
sky, water, floor reflection or lamp treatment. Authored shadows and
scene samples stay intact.
Studio samples the delay from encoding through queue completion about
once every 24 displayed frames. Three consecutive samples above 20 ms
trigger the reduction and six below 12 ms restore the effects. If the
restored effects trigger pressure again within nine valid samples,
Studio waits six samples before testing for recovery. Repeated failures
extend that wait to 18 samples. Nine stable samples or a change of target
reset the wait. Failed samples and canvas resizes break the streak.
Studio ignores a pending sample even if a resize returns the canvas to
its original dimensions.
The delay includes queue backlog and browser scheduling. On pressure
changes, optional contact shading, glare and lens detail fade over
eight frames. For the seven intermediate frames, Studio still samples
depth for fading contact shading and updates the glare pyramid for
fading lens effects.
Inspect `renderer.info.f3d.visualPreset` for `forwardBudget`,
`budgetSamples`, `sensorGlare` and `exposureLocked`.

Several forward Studio refinements draw on [Kinmel the Unquiet](https://kinmel-the-unquiet.norace.chatgpt.site/).
On polished materials, Studio projects the disc of synthesized sunlight
as an ellipse in half-vector space. This preserves the shape of the
highlight at grazing angles. It uses the point result when the disc is
negligible compared with the local GGX lobe. The effect fades out by
roughness 0.3. For a reused 1024×1024 directional shadow map with a
light radius up to five texels, Studio can store conservative depth
bounds for 64×64 tiles. The 608-byte shadow uniform shares the first
128 bytes of its 512-byte tile table with the two-cascade parameters.
An explicit renderer byte budget keeps the original 224-byte uniform and
128×128 tiles so the table cannot displace geometry.
Studio skips soft-shadow filtering only where the whole footprint is
uniformly lit or shaded. Wet paving uses the reflected hit depth to keep
foreground colors out of distant reflections and fades isolated hits
back to the underlying stone.

Several Studio changes draw on [CDMX Eagle](https://github.com/nim442/cdmx-eagle/tree/fc648fd3307e3a8e2e44286209ea4e9998e01248).
On wide perspective views, the contact shader accounts for the local
viewing angle when placing its twelve depth samples. The same samples
estimate the colour of nearby surfaces. A red chair warms a shaded floor
more than a sunlit one. The shader limits the return from bright surfaces
and skips translucent neighbours. On an eligible
fitted sun map, Studio projects the whole camera frustum onto the light
plane. This keeps offscreen objects that can shade a visible surface.
For large, rigid instance draws it can skip groups of 16 outside the
padded footprint, splitting a draw into at most four ordered ranges.
If the camera leaves the cached region on an otherwise unchanged map,
Studio restores full coverage once. This trades extra draws for less
geometry in some views.

Close views of repeated parts can put most of the vertices offscreen.
For rigid `InstancedMesh` draws on Studio's fixed shader path, 64 to 512
instances qualify for end trimming when the active draw range covers at
least 131,072 index or vertex references across the batch. Studio checks
bounds from the uploaded matrices and keeps one contiguous range in
source order. This preserves instance colors, IDs and public render
counts. Set `frustumCulled = false` to keep the whole batch.

The default path also adapts three techniques from [Open Water](https://github.com/ivanfioravanti/open-water-webgpu/tree/71bd9234e783cbd370a34e573dfc6aca80f278c8).
On eligible full-frame perspective views the HDR meter packs four scales
of highlights into a 432 KiB texture. The output shader uses a cubic
filter within each level to smooth the glow of thin lights before tone
mapping, preserving alpha.
Check `renderer.info.f3d.visualPreset.sensorGlare` for activation.
On standard materials, filtered normal maps broaden glossy reflections
when several texels fall within a pixel. On opaque forward Studio draws,
if a mapped normal tilts the reflection below the original surface,
Studio fades the reflected light. Rough surfaces get a wider transition.
Diffuse lighting, repeated scattering and the clearcoat keep their own
responses.

For HDR panorama lighting, the GGX filter uses the source panorama near
the center of a sharp reflection. Where the sample directions spread
apart, it reads the area-weighted sky grid already prepared for broad
reflections. This reduces stray bright squares around small lights such
as the sun. Mirror level zero, cubemaps and panoramas without a grid
keep their original sampling.

The brass filings in [The Answering Machine](https://ask-and-train-the-answering-machine.netlify.app/)
inspired a change to Studio's finish on untextured solids. On eligible
opaque standard materials, grain follows the moving object. The shader
computes the slope at each surface point and averages the finest slopes
across the pixel footprint, so a one-pixel pan no longer swaps the
neighbors used for relief. The finest layer fades out at a distance.
Authored normal and bump maps keep their own shading.

In forward studio lighting, an opaque standard material with a repeating
color map can pick up fine relief from the texture itself. Use
`RepeatWrapping` on both axes and more than one repeat on either axis.
Name the material or texture `Tile`, `Tiles`, `Porcelain` or `Ceramic` for
beveled edges, recessed joints and small variations in the glaze. Room
lightmaps also detect regular grids of up to 16 by 16 tiles per repeat
when dark joints line up with both texture edges. On glossy, upward-facing
tiles with roughness below 0.32, Studio simulates a thin patchy film that
smooths the glaze and darkens the pores. The effect fades with distance
and leaves authored normal, bump, roughness and metalness maps in control.
At a grazing angle, Studio filters the two directions of the grid
separately. Joints running toward the camera can stay sharp even when
several rows fit in a pixel. On directly viewed tiles, detected dark
joints retain their authored color. Through water, Studio projects the
pixel footprint onto the submerged floor or wall along the refracted ray.

Inspired by [Afterlight’s Buanderie](https://afterlight-piscine-des-ormes.openai.chatgpt.site/?start=buanderie),
Studio integrates light over each emitting rectangle. An opaque
`MeshBasicMaterial` rectangle can light the room even without a light
object when its color times the published map exceeds one in any linear
RGB channel. This applies to plain colors and color maps without vertex
colors, alpha masks, baked lighting or environment maps. These displays
keep the usual camera tone curve. Strips longer than
three times their width get four separate visibility samples, so a column
can shade part of a tube. Each lightmap texel also stores the average
incoming light direction. A bevel facing the light can brighten without
rebaking the room. Rough reflections soften the strip independently of
the surrounding room.

In a perspective view with one rectangular surface, Studio reflects rigid
objects in an opaque `MeshStandardMaterial` or `MeshPhysicalMaterial` floor
with roughness below 0.4. The reflection replaces the covered part of the
specular environment. The scene keeps its direct lights, diffuse environment,
shadows and model shading. No room lightmaps or probes run for this case.
Studio filters the 512×512 reflection into up to three smaller levels.
Each filter covers the visible region plus the pixels its neighbours need.
The mirror pass skips a rigid object when its reflected bounds lie entirely
outside this padded region. Moving out clears its previous reflection.
Missing bounds retain the draw.
On small, rigid floors with uniform uploaded normals and a predictable
finish, Studio builds only the levels the material can sample. A draw can
request another level from the same capture. Changing the floor material
refreshes the capture because the floor can appear in a metal prop’s reflection.
Varying normals, procedural grain and unknown finishes keep all three.
The mirror, depth and filter levels still total 3.66 MiB. The
reflected view approximates materials from base color, metalness and
roughness. It skips animated skinning, instancing and transparent meshes.

Rooms with at least two rectangular meshes and up to 32 faces can use
progressive WebGPU lightmaps. The renderer traces up to five diffuse bounces,
keeps skylight separate and lights uncharted objects from a 12×8×12 grid.
The outer probes sit closer to walls, floors and ceilings, with tighter
spacing in narrow recesses. Six directional colors at each probe provide
rough reflections. Each group of eight rays samples the corners of a
randomly rotated cube in opposite pairs. All six directions receive
samples from the first complete group. Fully metallic uncharted props
skip diffuse lookups.
Where a dry mirror completely covers a sharp reflection, the shader can
skip the hidden room ray. Partial coverage, broad reflections and water
that needs the ray distance retain their respective lighting paths.
Studio checks the corrected reflection position before reading color.
An axis-aligned footprint inside one bilinear cell needs one color
sample. Rotated footprints and those crossing a cell keep four.
Charts share 65,536 texels according to surface area
and accumulate 128 to 768 samples per texel across rendered frames.
Each texel uses a digitally shifted Sobol sequence to spread its
first diffuse rays over the cosine hemisphere. Later bounces keep
independent random draws. Rays stop when no color channel carries light.
During convergence, Studio smooths indirect light across neighboring
texels of the same face in rooms with a panorama or at least three
faces and an emitting panel. In HDR interiors a 9×9 tent smooths early
bounces, fading to the usual 3×3 filter by 128 samples. For a concentrated
sky source, Studio uses local brightness gradients to protect shadow
edges while smoothing direct skylight. This filter returns to 3×3 by
64 samples. Both filters keep a channel dark where its 3×3 neighborhood
receives no light.
The wider filter uses more shared memory and arithmetic in the same
compute pass. Each update keeps the original path sums for the next
frame. Direct panel lighting and beam shadows stay sharp.
Under sustained frame pressure, Studio can split subsequent eight-ray
batches across two frames. Dense rooms already trace two rays at a
time. Both schedules keep the same ray sequence and final sample budget.
Camera movement preserves the bake. In dry rooms lit by a directional
light and its inferred sky, changing the light’s intensity preserves the
accumulated paths. In eligible dry rooms with ambient light, emissive
panels or a panorama, Studio stores the sun contribution separately.
This costs about 4.28 MiB and lets the sun dim without changing the
other sources or restarting the bake. If the full room buffer would
exceed the device's buffer or binding limit, Studio keeps the combined
lighting layout and rebakes mixed lighting when the sun changes.
In dry rooms, a fixed spotlight or point light can reuse its bounce
as its intensity changes. When these lights are the only sources,
Studio calculates the beam and its bounce without tracing paths for
the sky or emitting panels. The diffuse sample count and budget both
read zero until a source needs those paths.
In a dry, opaque room lit by panels alone or with a local beam, a lone
diffuse surface cannot bounce light back onto itself. After the first
update Studio can skip its zero indirect contribution. The probes and
other surfaces still sample its reflected light. A moving beam refreshes
every surface.
When the panel contribution can be isolated, a common change in
emissive intensity also preserves the bake. In a dry room with two
emitting planes or boxes and no sun or sky, the second field can
carry all faces of one emitter so the two can dim independently.
A single panel can change tint through neutral, unmapped surfaces while
the same color channels remain lit. Crossing zero or moving a partition
rebuilds the affected lighting.

Studio tests whole pairs of room faces for possible blockers before
testing individual paths. For a single aligned rectangular shadow it
integrates the blocked solid angle, including the tint of a transparent
screen. Each probe hemisphere gets its own overlap. When subdividing
the light, Studio keeps the edges of up to two aligned rectangular
shadows. For a probe looking through a doorway at a uniform light,
Studio can also integrate the opening between up to three opaque
panels. This works when their projections trim the light's edges
and leave at most one rectangular cutout. A tilted screen qualifies
if its visible edge still aligns with the light. Diagonal cuts, more
complex overlaps and textured emission use sampled visibility.
For mutually selected, unobstructed diffuse faces, Studio integrates
each field’s minimum first-bounce contribution over the visible
rectangle. The rays carry the remaining variation, so this contribution
is counted once. Textured faces keep their sampled bounce.

Within a probe cell, an axis-aligned opaque panel spanning the entire
cross-section limits interpolation to the same side of the wall. For
partial, overlapping or tilted partitions, Studio caches the candidate
faces in the same cell record. Diffuse and glossy lighting use only
corners reachable by a straight segment through the opening, with weights
normalized over the remaining corners. A closed pocket with no reachable
probe receives no probe light. Glass leaves those connections open.
With opaque props and spare texture bindings, Studio also writes a
filterable copy of the six directional colors during the bake. It adds
54 KiB, or 108 KiB with separate sunlight. Values outside the normal
half-float range use the original full-precision samples.

The strongest spotlight (or the strongest point light when no spotlight
is present) samples 12 directions for one bounce. A probe stores the
average incoming lamp direction with its color. A prop facing a focused
return receives more of that light. Broad or opposing returns keep their
average brightness. The visible part of the spotlight cone also scatters light.
Transport stores 128×128 copies of color and emission maps, each with its
own UV channel and transform. Studio reserves four slots and adds 65 KiB
for each additional distinct map on a room face at preparation time.
Surfaces that share a texture use one slot. Emission records take 288
bytes per available face. A uniform mask scales the whole light.
For a pattern, Studio integrates a 4×4 grid of linear RGB averages for
direct lighting and samples the map at reflected hits. Equal averages
use the uniform area integral while reflections retain the pattern.
Small data maps keep their pixel spacing for nearest and linear
sampling. Submerged light return uses the panel mean.
Thin features and non-affine UVs remain approximate.
Queued Studio frames retain published lighting maps with their UV
transforms. An off-camera light can use that copy without consuming
the camera's pending texture updates. For data maps and panoramas, full
uploads average source pixels in linear light by the area they cover
when reducing either axis by up to 4×. Larger reductions use four
staggered samples per axis. Partial WebGL row edits use the atlas texel
centers. The room solver reads RGBA8 data and canvas-readable
images. Linear RGBA float and half-float emission maps use the sky’s
RGB9E5 encoding, as do color maps on opaque `MeshBasicMaterial` panels.
Each texel shares one exponent across RGB, with values capped at 65,408.
An unreadable emission map contributes no extra room light. The visible
material keeps its own texture binding. On ordinary RGBA maps without
custom upload hooks or authored mipmaps, queued Studio camera draws also
retain full-resolution pixels from data textures, canvases, loaded HTML
images, `ImageData` and `ImageBitmap`. This includes ordinary mesh UV maps
for cutouts, normals, ambient occlusion, roughness, metalness, specular
highlights and active clearcoat. Cameras sharing a pending texture
version reuse its pixels with their own UV channels and transforms.
After upload, queued cameras can keep using those GPU pixels even if
the app closes the bitmap or transfers the data buffer. A new upload
or reuse after `dispose()` needs readable pixels again. Set `needsUpdate`
after changing the image. An emission map uses the uploaded RGB. WebGL applies
requested alpha premultiplication to RGBA8 data before sRGB decoding.
WebGPU reads tightly packed data rows and leaves their RGB unchanged.
For ordinary RGBA data maps, WebGPU uploads the whole image and
leaves WebGL `updateRanges` intact.
In the WebGPU path, cloned maps can share CPU data and publish different
pixels. A new material can select its own wrapping and filtering over the
same resident pixels. Set the texture’s `needsUpdate` flag after changing
these settings. When both filters are `NearestFilter`, r186 WebGPU builds
wrapping into the shader. Also set `material.needsUpdate = true` to
rebuild that selection. Studio uses it for the panel and its light.
Scenes that display the same ordinary texture on one Studio canvas share
its published pixels. Each renderer keeps its own uploads, even when two
renderers use the same device.
Glass can filter light across several panes. The shader varies finish below
windows and metal fittings and breaks up reflections on dark tile seams.
With glazing and a directional light, a 256×256 field (512 KiB) caches
where sunlight passes through the panes and stops at solid room surfaces.
With multiple glass faces and sufficient buffer space, another 512 KiB
stores the illuminated gap between panes. Deeper stacks and devices
without space for the extra field retrace the affected columns as needed.
The shader samples it along the line of sight to form tinted light shafts.
It skips steps outside the projected window bounds and keeps the original
sample positions, jitter and blocker tests inside them.
Each illuminated segment contributes according to its length, pane tint
and distance through the room air to the viewer. Where all three
neighbouring rays miss the beam, Studio adds no haze.
Camera and flashlight motion reuse this field. Opaque props can also
interrupt the shafts and cast filtered shadows on the room. With a moving
prop and a stationary group, the renderer caches the stationary depth and
draws the moving geometry over a copy. `sunUpdates` counts field rebuilds
and `mirror.shadowDraws` counts prop shadow draws in the latest frame.

In dry perspective views, Studio selects the glossy plane with the
largest projected area inside the camera frustum. It skips an empty
mirror view and restricts drawing to the projected region plus filter
padding when the sampling footprint is bounded. Orthographic room
views use physical area. The cached 512×512 mirrored view reflects up to
32 rigid opaque meshes and 240,000 vertex references. Eligible
meshes outside the camera frustum can still appear in reflections and
shadows. Rectangular partitions occlude the view. Perspective cameras
use the reflected view frustum to keep detail near the horizon.

In dry rooms the renderer estimates object size from up to 32 triangles
in each uploaded draw range. It considers the largest 64 candidates for
the mirror and sunlight passes. Sampling can miss thin features. Camera
sorting alone leaves the cached shadow intact. A reflected metal uses
its material roughness to filter the sky and gives isolated bright HDR
texels less weight. Water keeps its existing draw order so the renderer
can check that the refracted image includes every required prop.

The translated single-bulb shadow path uses up to four diffuse patches
instead of lightmaps.

In dry Studio rooms, upright opaque props cast soft contact shadows even
when the camera cannot see the gap underneath. Studio fits an ellipse to
the lowest 6.5% of the uploaded mesh and reuses it across moves, turns
around the vertical axis and scale changes. Touching round plinth layers
can share one footprint. The eight existing contact slots go to instanced
boxes first, then to the largest eligible footprints.

The ellipse fit requires a complete indexed draw with packed XYZ
positions, at most 16,384 vertices and at most 98,304 indices. Tilted
meshes, open rings with an empty center and materials with baked lighting
or occlusion maps skip the fit. Polished metal props also sample across
reflected panel edges with one extra ray where the reflection overlaps
a seam. Neither effect adds a render pass.

In rooms with sunlight or water, eligible rigid props also cast a
floor shadow. With a spare texture binding, Studio keeps the sharp
center in one layer and filters the two outer rings in a separate pass
when the footprint changes. Both layers together use 9 MiB. Camera
motion and lighting changes reuse them. The soft part shades indirect
light, leaving reflections intact. The center limits light leaking under
a sunlit prop. Tight binding budgets keep the original packed floor samples.

In dry rooms with a polished metal prop, Studio captures nearby objects
in a 128×64×128 grid. A curved metal surface can reflect its own folds,
other props and the trim around a window even if the floor and walls
are matte. Perspective views sample up to 20 cells along a reflected ray.
The middle of a long ray can miss objects. Thin features can blur
together, and the grid approximates color from the material, sky and sun.

The grid and its scratch buffer cost 8 MiB and one sampled texture
binding. Without a glossy plane, the grid uses a 64 KiB depth attachment
and skips the 512×512 mirror pass. Each selected draw uses three
projections. Camera movement and finish changes reuse the grid. Rooms
with insufficient texture slots keep their panel and floor reflections.

When a prop moves or changes color and at least 4,096 vertex references
remain stationary, Studio can save the stationary coverage in another
4 MiB. The first update splits the pass in two. Later updates restore
that copy before drawing the changing props. Daylight or membership
changes rebuild the stationary layer. If the renderer needs the memory
for scene resources, it discards the copy and draws the full grid.
Mirror diagnostics count grid updates in `volumeFrames`, restores in
`volumeReuses` and actual work on the latest update in `volumeDraws`
and `volumeVertices` (both zero when the grid stays unchanged).

In these rooms, name a transparent `MeshStandardMaterial` or its mesh
`Water` and use an upward-facing horizontal `PlaneGeometry`. A single
front-sided transmissive `MeshPhysicalMaterial` with a water-like index of
refraction (about 1.333) can also qualify. Mixed transmissive materials and
custom shader hooks keep the general transmission path.

For physical water with a finite `attenuationDistance` or positive
`thickness`, Studio uses the material’s `attenuationColor`. A vertical
crossing of the basin represents the full scaled thickness. Partial and
slanted paths use the distance inside the water. Zero thickness or
infinite attenuation distance gives clear transmission in this mode.
Water with both properties at their defaults keeps the built-in pool tint.

The default studio path gives the largest qualifying plane the mirrored
view. It bends reflected and transmitted rays with the same travelling
waves and projects sunlight onto a 512×512 caustic texture. Opaque overhead
panels covering most of the pool soften the wind ripples and water haze.
Studio estimates coverage on a 5×5 grid over the water. From above, a
perspective camera projects reflected props into a 512×512 view with a
margin for ripples. Turning the camera refreshes this view. Four reflection
samples follow the projected footprint of the pixel at a single reflected
height, with a two-texel limit on extra spread at grazing angles. A moving prop
whose bounding sphere crosses the surface can leave a spreading wake.
Slow or vertical motion sends out rings. Faster horizontal motion also
sheds two angled crests with patches of foam. The last four impulses
retain their original directions through turns. This uses the prop’s
bounding sphere and speed relative to the pool size, so an irregular hull
can leave a wider wake than its outline suggests. Moving, resizing or
replacing the pool clears the wake and its projected light pattern, even
when the clock is paused. `wakeCount` is the cumulative number of emitted
ripples. `waterFrames` advances once when the renderer refreshes one or
both caustic layers.

Several changes draw on [Afterlight’s La Renverse](https://afterlight-piscine-des-ormes.openai.chatgpt.site/?start=renverse).
Near an edge, a wake can wet the adjoining deck. The surface film dries
over up to five seconds. Rough stone and recessed joints retain moisture
for up to 18 seconds. Mineral traces fade into the distance. The renderer
tracks 33 points per side and clears this history when the pool changes
or the clock rewinds.

With 893,976 spare bytes, a compute pass evaluates the wave slopes at
193×193 points. The sun, window and submerged light passes share those
slopes. With the waves held still, turning the sun reuses the grid and
updates only the sunlight layer. Changing the brightness of the same
active sun reuses the pattern. Under memory pressure each vertex evaluates
the waves directly. Both paths use the same grid and two 512×512 RGBA16F
layers. Rounding between shader stages can shift individual caustic edges.
On Apple Metal, repeated draws with identical inputs have also produced
different brightness values at some texels within the same path.

The bottom depth is estimated from the nearest horizontal panel beneath
the center. Flat, intact Three.js grids up to 262,144 cells can share a
single chart. Custom water shaders keep their own shading.

Studio uses an equirectangular `scene.background` for daylight through
windows and reflections on floors, metal and water in qualifying rooms.
With no environment, lighting follows `backgroundRotation` and
`backgroundIntensity`. When `scene.environment` uses the same texture,
its rotation and intensity control the light independently of the view.
Studio counts that light once. A separate environment takes precedence
for lighting in dry rooms. The window view keeps the authored blur.

When the room solver has no panorama, it estimates incoming light from
each `HemisphereLight` by blending its ground and sky colors along its
world-space direction. Turning the light changes both polished reflections
and bounced light. Studio combines the gradients into 48 bytes per room.

Use a readable RGBA byte panorama or a 2:1 linear half-float or float
`DataTexture` with `EquirectangularReflectionMapping`. Set
`texture.needsUpdate = true` after editing pixels or resizing the image.
Queued views of ordinary rooms keep the sky lighting published for each
render. Camera motion and exposure changes reuse the same copy. On WebGPU,
a sharp data panorama can keep its native background draw while ordinary
room surfaces receive Studio lighting. Studio stores HDR radiance in RGB9E5
(0 to 65,408). The room buffer reserves 8 MiB for a 2048×1024 copy when
the source is at least that large, or 512 KiB for 512×256 otherwise.
A 32 KiB filtered level softens rough reflections. Dry rooms without a
panorama need neither copy. Video, cube, render-target and unreadable
backgrounds keep the room solver’s sky approximation.

Studio looks for up to two distinct bright patches in an HDR sky. When it
finds them, it shares one in four first rays between the visible patches,
or one in two in dense rooms. On upload, Studio estimates how tightly
each patch concentrates its light. A small hot core gets more samples
near its center, while a broad source keeps wider coverage. The samples
still reach the edges. For a single patch, Studio checks four points on
each face when the lighting changes. At a diffuse bounce, a patch above
the local horizon gets a 12.5% to 62.5% sampling chance depending on its
share of the sky’s energy, the face angle and estimated visibility. For
two patches, Studio keeps a combined 25% chance. Even a low sun can light
a wall by reflecting off the floor. The remaining rays cover the whole
hemisphere at a surface or the whole sphere at a probe. Studio
weights both sets by their combined sampling density. The rays still test
walls and windows and use the original sky radiance. Changing the sky
rotation moves the sampled patches with it.

From above the pool, Studio bends the view of submerged props as well as
the tiled floor. A 512×512 RGBA16F view adds 2 MiB in water scenes and
shares the mirror's depth attachment. It refreshes when the eye position,
lighting, pool or captured props change. Pure turns and field-of-view changes
reuse it. The waves displace that view without redrawing
static geometry. `mirror.wetFrames` counts refreshes and `mirror.wetDraws`
counts candidate draws in the current frame. A fully resolved view also
excludes straight-view contact shadows behind the water. Thin railings can
lose detail at this resolution. Unsupported draws, including textured or
instanced submerged props, keep the original blended path.

For a pool or wet deck with a projected reflection, Studio estimates the
long and short axes of the reflected pixel from both screen directions.
As the footprint narrows past 3:1, the four samples shift along the long
axis to avoid reading the same stripe twice on a reflected railing.

The renderer filters each short ripple along both axes of the pixel.
Resolved ripples break up the reflected image and sun glints. Smaller
ripples broaden the highlights. When a sun or lamp glint reaches the
brightness cap, Studio estimates how much light the cap removes before
and after filtering. This keeps distant glints from gaining that light
as the ripples shrink below a pixel. Underwater, direct shading and prop
shadows follow the refracted sunlight through the same point on the
surface. The calculation preserves the incident flux on a level floor
before reflection and absorption. Shadow projection bends at vertices,
so large triangles crossing the waterline can approximate the bend poorly.
The wave filtering and light transport draw on
[Sierra Water](https://patch.gg/rehan/sierra-water/commits/3f8a191451a811befb502f1c57bb5dc0844c09ee).

Crossing the surface in a perspective view reveals the room through
Snell’s window. At grazing angles the underside reflects the pool.
Only the part of the view ray inside the rectangular pool absorbs color
and scatters light. Up to eight samples follow the moving caustics and
prop shadows. The same 256×256 sunlight field stores how far refracted
light travels before hitting a submerged panel. The floor samples the
window pattern along that bent path. This models one flat pool with
wave normals, so its silhouette and bottom depth stay fixed as waves pass.

These approximations draw on the [Afterlight lighting breakdown](https://developers.openai.com/blog/building-afterlight-with-astra).
The coupled wave and caustic passes draw on
[Open Water WebGPU](https://github.com/ivanfioravanti/open-water-webgpu/tree/71bd9234e783cbd370a34e573dfc6aca80f278c8).
They work with the models and materials you provide. Inspect
`renderer.info.f3d.visualPreset.surfaceLight` for actual chart, sample,
reflection and patch counts. Custom shaders keep their own lighting.
Native GL access and statically recognized integer picking targets can
keep a WebGL app on its original renderer. Framebuffer copies, authored
postprocessing and manual color composition can keep the new backend
with the original display transform. This includes ungraded multiply
shadows that must blend in display space. When a WebGL app may draw
geometry also used for a PMREM scene capture, the automatic build keeps
the original renderer. Two common exceptions can use the new backend.
A private `RoomEnvironment` from r186 has independent geometry. An r186 `Sky`
captured before the first draw, as in Littlest Tokyo, can share the
uploaded box attributes between the sky draw and the environment capture.

With an unmodified r186 `Sky`, environment lighting and no explicit
lights, Forward Studio can use the sky's sun direction in a perspective
view. It estimates cloud opacity in that direction from the sky's noise,
drift and density. A cloud softens the added light and its ground shadow.
Contact occlusion attenuates the diffuse fill separately, so a corner
can still receive the direct sunlight that passed its shadow test.
Hiding the solar disc alone leaves the light on. Camera motion reuses
the world-space estimate. The original sky and captured environment keep
their own radiance. Studio estimates short shadows from the visible
depth buffer. Occluders outside the view cannot contribute to those
shadows. When one rigid assembly dominates a compact model, Studio
also projects that assembly onto a matte ground plane. Moving details
with separate transforms stay out of the projection. Rotating the
camera reuses the cached silhouette. Below about 6.9° of solar elevation,
the inferred floor, reflection and projected shadow fade together. Long
shadows with fewer texels across the model fade earlier. Over the last
1.7° above the horizon, the extra fill and sunlight give way to ordinary
contact shading. The fade leaves the original sky and the captured
environment intact.

On eligible physical glass in Forward Studio, narrow, roughness-filtered
reflections enter the material's specular term. The source shader still
controls transmission, refraction and opacity. Baked light maps and
transmission maps disable the extra reflections.

When the app handles the final image, the automatic build can still
adjust lighting on built-in materials. It uses rough diffuse lighting and
filters narrow highlights based on how quickly the normal changes across a pixel.
On smooth physical materials without a light map or occlusion map,
inward bends reduce indirect diffuse light by up to 24%. These changes
run in the material shader, before the app applies effects. Toon nodes
without a gradient map get a smoother transition between the two bands.
There is no second exposure adjustment.

On an opaque perspective canvas, Studio can draw a backdrop before the
subject in the same render pass. This costs two triangles and changes
the appearance of a solid background. In eligible WebGLRenderer scenes,
a horizontal grid under a rigid model gets a pool of light and a soft
shadow estimated from the visible mesh bounds. Gaps between parts can
receive too much shadow. A neutral background behind a morphing model
can get a gradient. A shadowed floor with matching linear fog and
background colors can get a sky tied to the direction of the light.
Forward Studio can also put mist behind an unlit, textured cutout on a
warm clear color. The renderer draws the backdrop before transparent
edges and leaves the scene graph and source background value intact.
Use `--visual-preset parity` when the flat color is part of the design.

For a single light aimed from the camera, eligible opaque WebGL materials
can use their normals to shape a warmer key and cooler edge. This changes
the light reaching a composer while keeping its bloom, exposure, color
conversion and masks under application control. Image-lit, rough surfaces
with color and occlusion maps can also receive less frontal fill.

On a blue clear color, a single field of at least 64 opaque standard
instances lit by an environment can receive a cloud bank, distance haze
and short directional shadows in the existing depth pass for composition.
The light direction is inferred. Studio samples its generated cloud field
along that direction for the added key, highlights and haze. The same
estimate reaches sunlit window interiors on eligible facades. Reflected
sky already includes the clouds. Six depth samples look for nearby blockers,
so shadows can disappear at a screen edge. Alpha canvases, authored fog
and materials that disable depth writes keep their own presentation.

For Studio's generated daylight sky, compatible devices can share a
192×192 table of integer noise values (144 KiB) across output passes.
The first frame uses the analytic cloud shader. Once the table and
pipeline are ready, four of seven noise evaluations read the table.
The finest three still compute their hashes directly. If preparation
fails, the analytic shader remains active.

In retained WebGPU scenes, an eligible shadowed spotlight can illuminate
the air in front of opaque receivers. Four points along the eye ray use
the light's existing depth comparison sampler. Adjacent pixels share their
samples. Thin obstacles and rapid motion can reveal the sampling pattern.
A shadowed point light can give nearby surfaces a colored return that
depends on distance, orientation and diffuse reflectance. This approximates
bounce light and can reach across walls. Toon materials without a custom
gradient map get a cooler shadow band and a brighter grazing edge.

For retained WebGPU effects that read the primary color of an ordinary
perspective scene pass, Studio can reuse its depth buffer in the composition
shader. Nearby opaque surfaces darken corners and return some of their color.
The render targets retain the original pass data. This extra shading skips
custom sample coordinates, multisampled or custom depth textures, reversed
and logarithmic depth, fallback adapters and images above 2560 × 1440 pixels.
Thin surfaces can show grain or lose contact near a depth discontinuity.

For directional lighting, eligible material shaders can separate warm
direct light from cool sky fill using the surface orientation. With
environment lighting and a shadow-casting directional light, the
retained WebGPU physical shader can also sample its existing PCF shadow
map at two points between the eye and the surface. It combines those
readings with nearby samples from the same triangle to estimate light
scattering in the air. This can miss thin shafts of light. Transparent
and light-mapped surfaces skip this effect.

For eligible standard and physical materials, Studio shapes the incoming
environment light with a warm key, a cool rim and two softbox highlights.
A low strip illuminates grazing reflections. A reflector below the lens
adds a narrow highlight to polished edges. Bright upward-facing satin
metals get a softer highlight to leave room for the reflected subject.
Rough finishes spread the reflections and clearcoat gets a separate
highlight based on its own normal and roughness. The highlights follow
the camera and fade with the sampled environment. Materials with baked
light maps or transmission skip this treatment. With a WebGL light
probe grid, the tone-mapped material shader also lifts dim bounce light
and compresses sunlit highlights. These are artistic lighting changes.
Use `--visual-preset parity` to preserve the original lighting.

Check `rendererRoute.surfaceEnhancement` in the build report.
`webgpu-materials` uses the FrankenThreeD backend with the app's original
composition. `retained-materials` means that Three.js still submits the
draws with a material shader variant compiled into the bundle. For example,
multiple composers drawing separate viewports keep synchronous Three.js
presentation so that the display receives all the views together.
Both values describe shader eligibility. Neither measures image quality.
An unlit mesh, a custom shader or a diagnostic output such as depth can
still show the original image. Recognized pixel readbacks, framebuffer
copies and integer targets disable these material changes. On retained
WebGL, both shader stages must still match their built-in sources after
`onBeforeCompile`.
Retained WebGPU builds also give repeating, trilinear UV image maps
4× anisotropic filtering when the application leaves it at one.
The sampler keeps explicit higher settings and skips data textures,
render targets and fallback adapters.

On eligible routed builds, Forward Studio also filters ordinary images
loaded with `TextureLoader`. Transparent pixels contribute less color to
distant cutouts, and readable masks up to 16,384 pixels get an additional
alpha adjustment to help thin shapes survive. When a tangent-space normal
map and a roughness map line up, the GPU uses the normal variation to
soften distant highlights. Packed occlusion and metalness channels keep
their ordinary filtering. These changes apply to generated mipmaps only.
See [texture filtering and fallbacks](tools/ingest/THREE_TEXTURES.md#studio-generated-mipmaps).
Use explicit parity for source comparisons.

The [40 example entries](tests/e2e/webgpu_renderer/automatic_scenes.txt)
are file stems under `upstream/three.js/examples/`. For example, build
`webgl_animation_keyframes.html` for Littlest Tokyo or
`webgpu_custom_fog.html` for the forest. Use the same source HTML and
viewport for the reference. The Sponza example fetches assets over the
network. In `webgl_postprocessing_gtao.html`, compare both the initial
occlusion display and the **Default** color output.

Eligible single-module WebGL pages check for an adapter before application
startup. If the browser exposes WebGPU but refuses the adapter, they use
Three.js. Pages with multiple scripts or recognized document load handlers
skip this extra startup step. Once an app receives a renderer, later device
failures cannot switch its canvas to another backend.
Inspect `rendererRoute.reason` and
`rendererRoute.visualFallback` in the build report.

Use `--visual-preset parity` for source rendering or explicitly select
`--route-webgl-renderer` or `--route-webgpu-renderer` for the ungraded WebGPU
route. Explicit `--visual-preset studio` and `--visual-preset cinematic` request
the full effects pipeline. All enhanced looks are excluded from parity
comparisons. To use the Rust visual runtime, supply
a web-target wasm-bindgen package built from `f3d-runtime` with the
`browser,visual-telemetry` features.

On the full effects path, a single-sample motion attachment can carry
the object's previous perspective depth as well as its screen motion.
This lets the temporal filter check objects moving straight towards the
camera. The wider attachment costs four additional bytes per input pixel.
The default allocation budget grows by that amount for each pixel it
previously supported, including the old target during a resize. An explicit
HDR memory cap keeps the compact motion attachment. Orthographic views,
devices with limited attachment space and pixels without object depth
use camera depth for validation. Forward Studio skips this pass.

When motion history and scene depth are available, the temporal filter
checks the depth of each contributing sample before mixing colours.
If only the outer samples fail, it uses the four central samples.
If the rejected central samples carry less than one eighth of the
bilinear weight, the filter rebalances the remaining samples and reduces
their influence. At one eighth or more it uses the current frame alone.
The current frame always supplies alpha.
With temporal reconstruction enabled, the same depth checks determine
how many previous samples still belong to the pixel. Motion and light
changes shorten that history. A cut, a newly exposed surface or an
invalid sample resets it. The two depth histories use eight additional
bytes per output pixel in total (15.82 MiB at 1080p). An explicit HDR
target budget keeps the compact depth histories. Forward Studio
allocates neither history.

With an explicit Studio or Cinematic preset, `--visual-adaptive-governor`
allows the renderer to adjust internal resolution and effects on eligible
full-canvas frames. It uses GPU timestamps from the first scene pass through
the output pass. Without timestamp support it holds the selected quality.
Inspector and explicit per-pass measurements take priority. Check
`renderer.info.f3d.visualPreset.governor` for the last measured raster,
dropped samples and tier changes. Leave this flag off for fixed-quality runs.

```bash
"$f3d" build ./app/index.html --standalone --out ./demo/studio.html \
  --route-webgpu-renderer --visual-preset studio \
  --specialize-rust-core --rust-wasm-pkg ./pkg
"$f3d" explain ./demo/studio.f3d-report.json
```

Check `application.renderer_route` for the substitution decision.
`application.rust_core_wasm_bytes` counts the runtime binary in the output.
It can be zero when the packed page never imports the runtime. A nonzero
count alone cannot establish that a renderer initialized or used Wasm.

For packed pages, `application.single_html.outputBytes` gives the file size.
`blobModules` counts large modules, Base64 bytes, optional UTF-8 text bytes,
decoded bytes and chunks. Text chunks go directly into Blobs. When Base64
is needed, the loader reuses one 65,535-byte decode buffer.
The MarchingCubes Wasm adapter also decodes at most 65,535 bytes per call.
`startupMemory.estimatedPeakPayloadBytes` models simultaneous retention of
packed text, decoded resources and decoder scratch space. The
[payload breakdown](tools/ingest/PACKED_MODULES.md#startup-memory) lists the
assumptions. Browser peak memory requires a runtime measurement.

`application.single_html.cspSources` lists CSP source expressions for the
packed content, including hashes of the emitted inline scripts and styles.
The host must account for live services and content created by the application.
When `importMapBootstrap` is present, the generated import map contains Blob
URLs that change on each load. For a nonce-based policy, put a fresh response
nonce on the script identified by `importMapBootstrap.scriptHash` and authorize
that nonce in the response's `script-src`. The loader copies it to the map.
The packer never stores a reusable nonce.

Use `f3d serve ./demo/h2.html --csp` to try that policy locally. Keep
`h2.f3d-report.json` beside the HTML. The server checks the file against
`outputSha256`, then serves only that page from memory. Restart after a
rebuild. Each response gets a fresh nonce when the Blob loader needs one.
You can add `--isolate` to test cross-origin isolation separately.

This mode is for standalone pages. An older report without a digest needs a
fresh build. The policy covers packed resources, including the static style
and font installed by the MarchingCubes controls. Check the browser console
for other runtime content your host may need to authorize. Without `--csp`
the server leaves the policy unset and serves files unchanged.

The server prints the entry URL, serves JavaScript/Wasm/model resources with their
content types, and preserves document queries used by reload-based controls. It
chooses `index.html` or the directory's sole HTML file; pass a specific HTML file
when there are several pages. A standalone export can be served directly with
`node tools/ingest/cli.mjs serve ./demo.html`.

For applications that use origin-root URLs such as `/assets/main.js`, declare
their local web root. Nested HTML keeps its path in the output, and the server
can serve the whole root while opening that page:

```bash
node tools/ingest/cli.mjs ./site/pages/demo.html --document-root ./site \
  --build-app ./dist --pack-html ./demo.html
node tools/ingest/cli.mjs serve ./dist/pages/demo.html --document-root ./dist --port 8080
```

This builds `dist/pages/demo.html` with root-relative modules, styles, assets,
closed workers and finite local fetch resources. The optional packed `demo.html`
embeds the supported resource graph and can move independently of the build.
The multi-file output is mounted at the origin root. See
[`PACKED_MODULES.md`](tools/ingest/PACKED_MODULES.md#applications-with-origin-root-urls)
for API options, loader resources and packaging limits.

Add `--isolate` when the application requires cross-origin isolation for shared
memory. This enables COOP `same-origin` and COEP `require-corp`; cross-origin
resources then need compatible response headers. Ordinary serving leaves those
headers unset. The server binds to `127.0.0.1` and stops with Ctrl-C.

## TL;DR

**The problem.** A general-purpose renderer must answer the same questions on
every frame: which objects share a program, which values changed, which changes
affect which passes, what can be batched. A Three.js application usually has one
stable answer to most of those questions, and pays to rediscover it 120 times a
second.

**The non-solution.** Translating `object.position.x = value` into an equally
fine-grained Wasm call just relocates the overhead. Language substitution is not
an optimization.

**The idea.** Recover information across ordinary library boundaries at build
time. Turn thousands of fine-grained property writes into one contiguous update
kernel, legally versioned bulk uploads, and a persistent GPU schedule. Ship the
answer plus a small invalidation condition instead of the question.

> The most important optimization is **removing a question from the frame loop.**

**The honesty constraint.** For a simplified serial critical path, if fraction
`p` is accelerated by factor `k` and new overhead is fraction `h`:

```text
speedup = 1 / ((1 - p) + p/k + h)
```

Even infinitely fast replacement of one part cannot produce 3× unless roughly
two-thirds of the relevant critical path is removable *before* new overhead. That
is why this project's gates are measured end to end, on real devices, against a
strong reference — and why they can fail.

---

## The pin

| | |
|---|---|
| Upstream release | **Three.js r186** (September 8, 2026) |
| Source commit | `148ef33ecb6d2502ff796d4554abd1549c95d519` |

The annotated tag object hash is *not* the source commit. Release updates are
deliberate compatibility events, not automatic movements of the oracle. A new
upstream version gets its own source, asset, test, and performance manifests, and
old results are retained.

---

## What full compatibility actually means here

The scope is **all existing features and functionality of r186** — the complete
source surface, not a convenient subset. That includes the ESM/CommonJS roots,
`three/webgpu`, `three/tsl`, `three/addons`, wildcard addon and source paths,
every loader and exporter, WebXR, WebAudio, CSS2D/CSS3D/SVG renderers, physics
wrappers, the editor, the Inspector, devtools, and TSL tooling.

### The no-cut rule

> An optimization refusal is not an application-feature refusal.

"Not in our demos," "not tested upstream," "uncommon," "dynamic," and "not yet
ported" are not release exemptions. Sequencing is allowed. Permanent omission is
not.

### Four promises, never conflated

The single most important discipline in the project. These four statuses are
tracked separately in code, tests, reports, and documentation:

| Promise | Meaning |
|---|---|
| **API compatibility** | Every pinned-release API contract has a working production path under its source-supported host prerequisites |
| **Application equivalence** | The complete application feature and control surface is preserved |
| **Implementation ownership** | Whether behavior executes in new Rust, retained JavaScript, or a browser adapter |
| **Acceleration** | The actual matched benchmark result on a named device, browser, and workload |

Passing a test through retained JavaScript is legitimate compositional
compatibility. It is **not** evidence that a Rust implementation exists. A fast
renderer does **not** imply that every application callback was accelerated.

### Four execution routes

| Route | May legitimately claim |
|---|---|
| **Specialized WebGPU** | Verified accelerated Rust/Wasm/WebGPU execution |
| **General WebGPU** | Working WebGPU execution when specialization is unavailable; speed measured separately |
| **Retained JS / host component** | Full component functionality — not a Rust rewrite |
| **Exact backend component** | Exact backend behavior and functional compatibility; **never** credited as acceleration |

The fourth route exists because some things cannot be faked. `getContext()`
returning a real WebGL context, shared-context `resetState()`, synchronous
render-target readback, native program handles, and construction-time XR
fallbacks are genuine features. A WebGPU-only imitation cannot promise their
identity or semantics — so the pinned upstream backend is retained, isolated,
version-pinned, and reported, rather than the feature being refused.

The mirror-image rule keeps that from becoming an excuse: **every portable
standard rendering family must also pass through the new WebGPU backend with
retained renderer submission disabled.** A release containing only a renamed
upstream renderer fails, no matter how good its compatibility numbers are.

---

## Architecture

### Pipeline

```text
Original application + pinned Three.js + declared assets
                         |
             module resolution / source analysis
                         |
            Three.js semantic and effect analysis
                         |
      +------------------+---------------------+
      |                                        |
retained JavaScript                    compilable numeric islands
DOM / callbacks / escapes               typed updates / geometry / animation
      |                                        |
      +------------ semantic scene IR ----------+
                         |
               render/compute pass graph
                         |
            resource and capability specialization
                         |
   application Wasm + WGSL + static host code + asset pack
                         |
                 one self-contained HTML
```

### Three representations, not a tower of frameworks

- **Semantic IR** — object identity, ownership, numeric types, update
  dependencies, effects, observations, source locations.
- **Pass graph** — resource reads/writes, attachment operations, required order,
  history dependencies, pass provenance.
- **Execution plan** — packed buffers, shader variants, resource assignments,
  draw/dispatch buckets, reusable bundles, a small per-frame command sequence.

Typed IDs into owned arrays. No heap-allocated trait-object graphs in the hot
path. A bounded worklist optimizer, not a theorem prover.

### The unit of specialization: a closed update island

An island is admitted only when the compiler can answer: who can mutate each
value including aliases; who can read intermediate state and when; which
operations are pure; which numeric semantics are required; and what invalidates
the specialization.

Observing a property stay constant for 1,000 frames is **not** proof that it is
constant. A trace can suggest an island; it cannot justify erasing a possible
behavior. Guards validate assumptions before affected work runs, and every
optimized kernel ships alongside its conservative production path.

Write barriers are instrumented at build time on provably covered writes — **not**
by wrapping the application in JavaScript Proxies, which would change observable
behavior and add overhead to exactly the paths we want to remove.

---

## Workspace and budget

Eleven crates. Not dozens of tiny architectural layers.

| Crate | Responsibility | Planned Rust lines |
|---|---|---:|
| `f3d-core` | Typed IDs/layouts, capabilities/epochs, errors, the feature/route manifest | 10,000 |
| `f3d-math` | Fixed-size math, SIMD batches, robust geometry primitives | 12,000 |
| `f3d-scene` | Packed scene state, dirty propagation, animation, query structures | 25,000 |
| `f3d-assets` | Asset pack, safe decoders/preprocessing, resource metadata | 20,000 |
| `f3d-shader` | Material/TSL/ESSL semantics and dynamic lowering | 30,000 |
| `f3d-graph` | Pass semantics, hazards, lifetime planning, schedule specialization | 14,000 |
| `f3d-gpu` | New-WebGPU resource/render/compute paths, backend boundary tests | 27,000 |
| `f3d-runtime` | Asupersync, lifecycle/host protocol, exact-component and tool integration | 12,000 |
| `f3d-compiler` | Route analysis, import closure, islands/guards/codegen | 24,000 |
| `f3d-cli` | build / inspect / verify / bench / serve orchestration | 7,000 |
| `f3d-conformance` | Feature closure, upstream/host/tool integration, performance tests | 24,000 |
| | **Subtotal** | **205,000** |
| | Charged Asupersync browser-host work | 10,000 |
| | **Planned** | **215,000** |
| | Contingency reserve | 30,000 |
| | **Ceiling** | **245,000** |

Plus roughly 12,000 JS/TS lines for adapters, host bindings, and harness
integration, and roughly 15,000 authored WGSL lines — tracked openly rather than
hidden outside the Rust budget.

These are **estimates, not measured implementation sizes.** A forecast above the
ceiling triggers a reuse decision, not a scope cut. Retained upstream modules and
third-party codec/compiler code are reported separately with size and ownership.

### Dependency direction

```text
core <- math
core/math <- scene
core <- assets
core <- shader
core/scene/shader <- graph
core/graph <- gpu
scene/assets/gpu + asupersync <- runtime
core/scene/shader/graph <- compiler
compiler/runtime <- cli
public crate APIs <- conformance
```

Browser bindings do not leak into numerical or compiler modules. Native
asset/build tooling never becomes a dependency of the deployed Wasm.

---

## Checkpoint comparison and coverage

```bash
"$f3d" verify ./checkpoints.json --unscored --lane functional --format json
"$f3d" verify-upstream --manifest compatibility/three-r186.json --format json
"$f3d" bench analyze evidence/03.8/h2_metal3_diagnostic_input.json \
  --batch diagnostic-h2-metal3-2026-12-08 --format json
```

`verify` compares supplied pixels, traces, lifecycle steps and route labels.
It runs neither artifact. A matching dataset returns success only with
`--unscored`, with `all_checkpoints_matched: true` and
`production_verified: false`. A mismatch exits nonzero in either mode.

The inventory command above is expected to exit nonzero. The pinned export
list supplies the scope. It cannot establish executed imports, behavior,
forced WebGPU submission, exact native GL effects or capable-host coverage.
The CLI reports each separately. The archived benchmark example demonstrates
paired analysis on a diagnostic dataset. Check `scored_eligible` and
`score_blockers` before interpreting any statistical verdict.

## Planned command forms

The following forms remain targets. Run `f3d --help` for the current commands
and see [Build and run an application](#build-and-run-an-application) above.

```bash
f3d verify ./index.html --candidate ./dist/demo.html
f3d verify-upstream --ref r186 --features all --tests all
f3d bench ./benchmarks/headline.toml --device local
```

`--compat full` is the **default**. The current builder cannot verify a
specialized WebGPU workload. `--require-accelerated-webgpu` therefore returns
`ACCELERATION_UNVERIFIED` after writing the full artifact and report.

The complete planned report will cover the
Three.js version and asset/module hashes; what was specialized, generally
executed, retained, or kept on an exact backend; functional gaps versus host
limitations versus optimization-only barriers, with no conversion between those
statuses; estimated structural costs clearly distinguished from measured timings;
precise source spans for specialization barriers; and what would unlock a fast
path without weakening behavior.

No LLM is needed in the deployed application or the compiler correctness path.

---

## asupersync is the async foundation

[asupersync](https://github.com/Dicklesworthstone/asupersync) is the sole async
programming foundation for FrankenThreeD-owned work. No Tokio, no parallel
executor, no unstructured promise pool.

The plan treats this as a **critical-path risk, not a checked box.** Before a
large rendering system gets built, a real Rust-authored browser program must
demonstrate: futures actually polled and producing observed results; timers and
host-turn wakeups without native threads; a nonreentrant scheduler pump with
bounded microtask bursts; cancellation delivered to running cooperative tasks;
real fetch cancellation and cleanup; child tasks drained before scene-region
teardown; no late publication into a cancelled scene; explicit behavior for
unsupported hosts.

Where the browser host-services seam is incomplete, the missing host is
implemented **upstream in asupersync**, not forked into FrankenThreeD. A closed
ownership ledger is not proof that a browser callback stopped executing.

---

## The correctness rules that make this hard

These are the failure modes the architecture is explicitly built to catch. Each
has a mandatory regression test that stays enabled in benchmark mode.

**Queue writes are not per-draw snapshots.** Two `writeBuffer` calls before one
submission can make both recorded draws read the second value. The regression:
render red to target A, mutate the shared material to blue, render to target B,
submit one combined schedule — A must stay red and B blue. The planner tracks
per-use data versions, not a last value per object per frame.

**Bundles reset render-pass state.** After `executeBundles`, cached bindings and
pipeline state must be invalidated before subsequent direct draws — even for an
empty bundle sequence. A falsely warm state cache is a rendering defect, not an
optimization.

**CPU mutation and GPU-visible mutation are different histories.** An attribute
can change in a CPU array while the source deliberately has not requested an
upload. Coalescing across gaps must not expose edits that the reference would
leave GPU-stale. A scan detecting a CPU mutation is not permission to upload it
early.

**Synchronous work cannot acquire invisible yield points.** A cooperative runtime
does not authorize splitting an originally synchronous update across browser
turns — that can expose half-updated state, alter Promise ordering, or deliver
input inside a computation that previously ran to completion.

**One authoritative owner per state region.** JavaScript-owned, Wasm-owned, or
mirrored under an explicit epoch contract. A mirror is not a license for two
writers.

**Layout is explicit.** `AffineRows` is three `vec4<f32>` rows — 48 bytes. WGSL's
`mat4x3<f32>` is four padded columns — 64 bytes. Writing twelve tightly packed
floats into that type is wrong. Rust struct layout is not WGSL layout.

**`dispose()` releases a residency, not necessarily the public object.** A legally
reused material, texture, or geometry gets fresh backend residency without
changing its JavaScript identity, while GPU handle generations prevent late work
from targeting a recycled allocation.

**The backend choice is irreversible.** A renderer route is selected before its
canvas, context, or device is bound. If the renderer or its native state can
escape to opaque code that may call GL-specific methods, the exact component is
preserved from construction.

**Numeric fidelity is not negotiable for the headline score.** `f64` or retained
JavaScript for observable scalar operations; signed zero, exceptional values, and
observable ordering preserved. FP16, relaxed arithmetic, and changed reduction
order go in a separately labeled optional mode.

---

## Demonstration corpus

Eight preregistered headline workloads, chosen from the pinned example inventory
*before* any candidate performance is known:

| ID | Upstream example | What it forces |
|---|---|---|
| H1 | `webgpu_performance_renderbundle` | Existing bundles, heterogeneous geometry, per-object material data, static/dynamic toggles, a genuine WebGL backend mode |
| H2 | `webgl_marchingcubes` | Rebuilt procedural geometry, normals/colors, four legacy `ShaderMaterial` variants |
| H3 | `webgl_animation_multiple` | Multiple animated assets, independent poses |
| H4 | `webgl_shadowmap_performance` | Repeated scene/shadow work, many objects |
| H5 | `webgl_instancing_dynamic` | Already-instanced geometry with dynamic instance data |
| H6 | `webgl_postprocessing_advanced` | Multiple effects, render targets, pass ordering |
| H7 | `webgpu_skinning_instancing_individual` | Compute skinning, per-instance skeleton/morph data |
| H8 | `webgpu_compute_particles_fluid` | MLS-MPM compute, atomics, indirect dispatch, runtime particle counts |

H1 already defaults to 4,000 objects with render bundles. H8 already implements
multi-kernel GPU compute with atomic cell data. **Render bundles, compute
shaders, instancing, and WebGPU are baseline techniques, not this project's
novelty.** The baseline is strong on purpose.

H7 and H8 exist specifically so the suite is not just legacy object-submission
bottlenecks. They may prove hard to accelerate. **That difficulty is part of the
go/no-go test, not a reason to remove them after disappointing results.**

Additional required fidelity and control cases — published, but scored
separately — include `webgpu_vxgi_sponza`, SSGI/TRAA temporal effects, glTF
transmission and dispersion, clipping/stencil, compute cloth, video textures, a
deliberately GPU-bound full-screen shader as a **negative control**, and a small
ordinary scene as a startup/fixed-overhead control.

---

## Performance gates

What is measured: **completed logical frames per wall-clock second** in a bounded
steady-state pipeline — application updates, scene preparation, bridge work,
uploads, command preparation, GPU execution, and completion. Not the time to call
`queue.submit`. Not a GPU-only kernel timer. Not a matrix microbenchmark.

| Gate | Requirement |
|---|---|
| Equivalence | Visual, state, control, and lifecycle profile passes before any speedup counts |
| Eligibility | All reference-valid H1–H8 cells stay required; candidate failures never shrink the denominator |
| Headline floor | ≥ **2×** median paired completed-frame throughput in **every** required cell |
| Stratum target | ≥ **3×** geometric mean across required headline cells per device/browser stratum |
| Confidence | Paired 95% lower bounds meet the 2× floor and exceed 2× for the stratum geomean |
| Modern coverage | H7 and H8 stay in the required score |
| Tail | Frozen p95/p99 frame-time, missed-deadline, and input-response budgets |
| Controls | ≤ 5% sustained-throughput regression on valid control cases |
| Startup & memory | Frozen absolute device budgets; bounded caches; no OOM |
| Thermal | Phone floors hold in the sustained segment, not only the cool start |
| Deployment | Portable standalone passes independently |
| Ownership | Scored GPU work goes through the new renderer, not retained submission |
| Functional closure | All feature gates pass independently of the benchmark corpus |

The reference is chosen to be **strong**: R0 as authored, R1 a competent Three.js
configuration under a frozen bounded optimization recipe, R2 an equivalent
current Three.js WebGPU implementation. Selection happens by independent
reference-only calibration and is frozen before scored runs, so the denominator
cannot be cherry-picked from noisy trials.

Difficult control cases, regressions, startup costs, thermal behavior, and
failures get published alongside the wins.

### Device matrix

| Stratum | Browser evidence |
|---|---|
| iPhone 17 Pro Max | Safari on a pinned OS/browser build; Chrome checked separately |
| M5 MacBook | Safari and Chrome, separate runs on the same machine |
| NVIDIA discrete GPU | Chrome on supported Windows; Linux as a separate lane |
| AMD discrete GPU | Chrome on supported Windows; Linux as a separate lane |

[`devices-v2.json`](benchmarks/devices-v2.json) uses the five primary IDs in
the frozen corpus. The historical M5 Ultra captures stay separate. Both M5
MacBook targets need fresh calibration. Set `F3D_DEVICE_ID` to the same
non-secret lab asset label for both captures on one MacBook. For example,
on that machine, save the Safari probe and check the Chrome target with

```sh
node tools/harness/probe_capabilities_cdp.mjs --browser safari --out safari-probe.json
node tools/harness/reserved_device_check.mjs --browser chrome --stratum m5-macbook-chrome \
  --companion safari-probe.json --require-uncontended
```

Reverse the browsers for the Safari check. The check covers host readiness
and device identity. A benchmark still needs its own reservation, reference
calibration and completed workload. Missing load data or a hidden discrete
adapter type leaves the corresponding check unresolved.

To compare the available H1 and H2 references without collecting timings, run

```sh
node tools/harness/reference_calibration.mjs --calibrate --check-only --cases H1,H2 --browser chrome
```

On a reserved M5 MacBook, use the current `f3d` binary on PATH or set
`F3D_BIN`. Replace `--check-only` with
`--stratum m5-macbook-chrome --companion safari-probe.json` for the five
paired blocks. The runner writes a fresh report under `evidence/03.3/`.
Only a report with `calibration_eligible: true` supplies a selection for
those cases. Score the candidate in a separate run. H7 and H8 also have
pilot inputs. Requesting H3 through H6 reports missing references.

Physical devices, not emulation. No fictional "Safari on Windows NVIDIA" target.
The upstream screenshot lane selects a software Vulkan ICD and special launch
flags — it is a regression oracle and can never substantiate a hardware speedup
claim.

---

## Kill gates

The project is designed to be stoppable early, before the full budget is spent.

1. **Foundation** — real browser task execution, wakeups, and cancellation
   through asupersync on Safari and Chrome, plus a legal WebGPU bridge. No
   ledger-only "execution."
2. **Bridge** — measure direct JS WebGPU, simple Wasm→host calls, bulk command
   transfer, and generated host submission on matched workloads. The chosen path
   must show an advantage *after its own overhead*.
3. **First product** — automatically transform complete H1 and H2 with every
   control, backend mode, and material variant intact, and hit ≥ 2× on the phone
   and M5 strata against an independently selected strong reference. If H1 is not
   viable, the project decision is reopened rather than swapping in an easier
   demo.
4. **Generalization** — repeat on held-out applications and at least one
   discrete-GPU stratum, with a measured end-to-end route for H7 and H8.
5. **Final** — exhaustive functional and accelerated-rendering closure, all
   upstream and integration tests, all performance conditions.

> If these fail, the project does not launch as a performance replacement. A
> foundation gate can stop development long before full compatibility is
> implemented.

---

## Phases

| Phase | Goal |
|---|---|
| **0** | Full source/feature inventory and executable foundation. Pin r186, census every export and registration, profile the strong references, freeze budgets, prove real browser task execution and the bridge counterexamples |
| **1** | Complete H1 and H2 as real applications with real, independently validated acceleration |
| **2** | Generalize aliases, effects, guards, ownership, dirty propagation, animation, and the full loader/exporter/codec inventory without losing public functionality |
| **3** | Full new-backend rendering and dynamic shader coverage, including portable legacy GLSL and runtime node registration |
| **4** | Feature, environment, and tool closure — exporters, media, XR, physics wrappers, editor/Inspector/devtools — plus demanding performance |
| **5** | Deployment and release validation: strict standalone closure, CSP, cold startup, device loss, mobile thermals, held-out workloads |

Phase 0 first. Frontier work must earn its complexity; optional research
(geometric algebra, neural rendering, differentiable scene optimization, general
JavaScript compilation) must never consume the compatibility reserve before the
core gates pass.

---

## Scope boundaries

Not built here: a JavaScript VM, a browser or driver stack, a general
WebGL-emulation layer, a native Metal/Vulkan/D3D backend, a physics engine, a new
editor, a marketplace, a render farm, or an ML optimization service.

**These are reuse decisions, not feature exclusions.** Existing editor
operations, physics wrappers, and legacy backend APIs are expressly in scope —
they are preserved by reusing the appropriate upstream, browser, or external
component, with the same engine version, inputs, solver semantics, and public
wrapper behavior. An acceleration pass cannot replace Rapier/Ammo/Jolt simulation
with a visually plausible approximation.

There are no permanent "core only," "no exporters," "no XR," "static shaders
only," or "all the tests we happen to pass" release variants labeled full
compatibility.

---

## Dependencies

Small, pinned, audited. First-party semantic, numerical, compiler, scene, and
resource code uses `#![forbid(unsafe_code)]`; the browser binding family is a
named external boundary rather than a claim that nothing beneath it is unsafe.

**Allowed:** `wasm-bindgen`/`js-sys`/`web-sys` aligned with asupersync's
boundary; shared serialization for build manifests and diagnostics (never
per-frame JSON); [Naga](https://wgpu.rs/doc/naga/) as a normally build-time
shader compiler and validator; the existing JavaScript bundler/parser toolchain
for source ingestion; required asset codecs selected by dependency closure;
version-pinned upstream Three.js components for exact compatibility; and
test/fuzz/browser-automation tools outside the shipping path.

**Not in the execution core:** Bevy, a general `wgpu` stack, a new generic ECS,
Tokio, a mandatory Rayon pool, native C/C++ FFI, BLAS, or a Python interpreter.

Sibling Franken libraries — [FrankenNumPy](https://github.com/Dicklesworthstone/franken_numpy),
[FrankenSciPy](https://github.com/Dicklesworthstone/frankenscipy),
[FrankenTorch](https://github.com/Dicklesworthstone/frankentorch),
[FrankenLibC](https://github.com/Dicklesworthstone/frankenlibc) — are resources,
not assumptions. Reuse is decided per crate or per kernel with target and
dependency checks. Importing everything would undermine both the size budget and
the foundation requirement.

A note on the shader frontend: "run all Three.js GLSL through Naga" is not a
plan. Naga's GLSL frontend targets Vulkan GLSL, not a turnkey WebGL GLSL ES
1.00/3.00 entrance. The ESSL preprocessing, semantic normalization, stage
interface reconstruction, and uniformity work are first-party, and they are the
largest single uncertainty in the budget.

---

## Repository layout

```text
franken_threed/
├── COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENTHREED.md   # the technical constitution
├── AGENTS.md                                               # operating contract for AI coding agents
├── README.md
├── DEPENDENCY_ADMISSION.md                                 # pinned crate/tool admission ledger
├── Cargo.toml / Cargo.lock / rust-toolchain.toml           # Rust workspace (nightly-2026-08-31)
├── crates/                                                 # Rust execution core (f3d-core, f3d-math, f3d-graph, f3d-runtime, ...)
├── tools/                                                  # JS ingestion CLI, compatibility facade, general-webgpu bridge (over 12k JS budget; being unified into Rust crates)
├── tests/                                                  # unit, fixture, bridge, and WebGPU E2E suites
├── scripts/                                                # line-count.sh, oracle-checkout.sh
├── upstream/                                               # pinned Three.js r186 oracle metadata & checkout
├── evidence/                                               # reconciliation & verification artifacts
└── .beads/                                                 # br issue graph (run `br ready --json`)
```

Run `bash scripts/line-count.sh` for current per-crate Rust and JS/TS line counts against the Plan §17 budgets.

---

## Reading paths

- **Evaluating whether this is worth doing:** plan §1 (executive decision), §2
  (what source inspection changes), §16.7 (kill gates), §20 (risks).
- **Understanding the compiler:** §4 (compilation strategy), §6 (IR and execution
  architecture), §4.3–4.5 (islands, write barriers, guards).
- **Understanding the compatibility contract:** §5 in full, especially §5.1 (four
  promises), §5.11 (full-surface scope), §5.12 (feature-family map), §5.16
  (functional vs accelerated closure).
- **Understanding the renderer:** §8 (WebGPU renderer), §9 (materials, TSL,
  legacy shaders), §6.7 (queue ordering), §8.5 (hazards).
- **Understanding how claims get verified:** §14 (testing), §16 (performance
  methodology), §22 (definition of done).
- **Working in this repo as an agent:** [`AGENTS.md`](AGENTS.md).

---

## FAQ

**Can I use this today?** Only experimentally for `general-webgpu` routing and standalone HTML packaging via `node tools/ingest/cli.mjs`; the Rust/Wasm `f3d` CLI binary, `Specialized WebGPU` acceleration, and H1–H8 performance gates are not complete yet, and zero speedup has been measured.

**Is this a fork of Three.js?** No. It is a compiler and execution core that
consumes an unmodified pinned Three.js, retains upstream components where exact
behavior demands them, and reports exactly what it retained.

**Why not just use the Three.js WebGPU renderer?** You should — it is one of the
required baselines. Three.js already ships a WebGPU renderer, render bundles,
compute-based fluid simulation, and compute-driven instanced skinning. This
project has to beat that, not rediscover it.

**Why not compile all of JavaScript to Rust?** Because that is a different,
larger, worse project. The compiler understands Three.js semantics and a
restricted set of numeric operations. Dynamic UI and general language features
stay in the browser's JavaScript engine, where they belong.

**Why is the plan so preoccupied with what it cannot claim?** Because the
difference between a real result and a demo is entirely in the parts that are
easy to leave out: the failed cells, the retained components, the startup cost,
the thermal segment, the untested API, the control case that got slower.

**Will it hit 3×?** Unknown. Nothing has been measured. The plan states the gates
and states that failing them means no performance-replacement launch, even if the
implementation is otherwise impressive.

---

## License

MIT with an OpenAI/Anthropic rider. See [`LICENSE`](LICENSE).
