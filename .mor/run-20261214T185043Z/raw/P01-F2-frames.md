RESULT_STATUS: MATERIAL_INCREMENT

## P01-F2-frames · Dependency mapping

Read-only graph execution on the working tree at 44ecea11 (E012), arithmetic on archived runs, and source inspection. No new browser or GPU runs. Priorities below apply to the next experiment. The historical 2× target is a sensitivity check (E001–E002).

### P01-F2-01 · PROPOSED · observation · Which application can run?

With both general routes and both host APIs enabled, `buildModuleGraph` on each pinned HTML with `packageRootUrl='upstream/three.js'`, then `evaluateGraphRoutes(...,decideRendererRoute,...)`, returned H2 `general-webgpu` (zero escapes) and H1 `exact-backend` (`unresolved-force-webgl`, `opaque-gl-escape`, ten escapes including Settings). H1’s dev facade separately expects retained WebGPU. A 4,000-object direct fixture uses a geometry test device. These paths cannot establish automatic H1 acceleration. Reverse on a full emitted app tracing new submission while preserving live Inspector, persisted backend choice and genuine GL reload.

E003/E008 · `tools/ingest/{renderer_consumer_contracts.test.mjs:109–124,renderer_route_build.test.mjs:688–696,three_node_scene_bundles.test.mjs:288–289,508–544}`, `tests/e2e/h1/routed-unaccelerated.mjs:442–458`, upstream `examples/jsm/inspector/tabs/Settings.js:16–38`.

### P01-F2-02 · PROPOSED · observation · H2 timing boundary

E003 `h2-diagnostic-1280x720.json` rounds, shared M5 Ultra Chrome 159 at a12f1f22. Recomputed reference elapsed divided by candidate elapsed for eight 120-frame pairs, one session. Median 0.94794×, geometric mean 0.95930×, 1/8 wins. Median empty/loaded ms per completion were 2.420/3.214 for GL and 0.217/3.382 for WebGPU. GL polls fences with timer yields. Candidate awaits renderer drain then queue completion. Empty waits can overlap work. Subtraction cannot isolate renderer time. Real GPU load could dominate. Trace submit, fence, drain and GPU timestamps on the same workload and compare against live presentation before attributing the gap.

E003 · `tests/e2e/webgpu_renderer/{completion_lane.mjs:28–45,63–77,h2_completed_frames.mjs:254–258,295–299}`.

### P01-F2-03 · PROPOSED · observation · Bridge cost depends on workload

E007 Safari `results.json.repeated_frame_measurements` bulk/direct totals over eight frames were 24.46/6.12 ms CPU (4.00×) and 46.12/32.32 ms elapsed (1.43×). Single batch CPU was 10.30/1.84 ms. Checked `m5_bridge_summary.json` against linked raw summaries. For 1,200 frames per variant on contended M5 workload A, bulk/direct median CPU ratios were 1.76× Chrome and 2.48× Safari, inverse median FPS ratios 1.166× and 1.020×. C replays 3,996 draws plus four direct. B exercises packed uploads. A device-specific packet win remains possible. Choose transport only after toggling it on identical real scene work with equal ownership, packing and completion.

E007 · `tests/fixtures/gpu_bridge/{gpu_bridge_test.html:1431–1474,1550–1552,workload_ac_measure.js:5–25,1359–1360,workload_b_test.js:11–12}`.

### P01-F2-04 · PROPOSED · recommendation · First test H2 on the shipped route

Pair general WebGPU with `--specialize-numeric` off/on at 28³/10 blobs and 40³/16. Record actual Wasm/fallback counters, shadow scan time, uploaded bytes and completed frames. The 7.2 MB reference uploads and modeled 0.968 ms GPU floor against 1.150 ms active suggest CPU-only work could miss 2×. Candidate buffers already support trimming. The opt-in compiles guarded source kernels. I found no application import of `gpu_marching_cubes_compute.mjs`. Its three-ball GPU experiment shares tetrahedral emission between arms and checks a vertex count without rendering. Pursue resident geometry only if transfers dominate and live arrays, material changes and synchronous export survive. Require a paired 95% lower bound above 1× over the current route and intact behavior to promote. If GPU time dominates, profile the shiny pass instead.

E002/E003/E004/E009 · `evidence/03.4/H2_decomposition.md:11–28`, `tools/ingest/{bundler.mjs:1049–1073,marching_cubes_adapter.mjs:408–467,gpu_buffer_geometry.mjs:470–502}`, `tests/e2e/webgpu_renderer/chrome_gpu_bench.mjs:416–432,487–542,561–567`.

### P01-F2-05 · PROPOSED · recommendation · H1 warm bundle pilot

Test guarded packed transform/material refresh against ordinary per-draw capture. Dynamic toggles static policy. Version changes trigger bundle recording. The reference profile’s attributed scene/upload/command costs are 11.875/4.662/3.313 ms of 19.875 ms CPU. Eliminating upload and command costs would leave 11.900 ms, exceeding the hypothetical 9.938 ms budget for 2×. Recalibrate dynamic 4,000 with completed frames since prior selection used default static animation callbacks. Reject if scene work proves small, completion gains disappear, or callbacks, draw order, two-frame snapshots or resize invalidation differ. Keep pilot results separate until P01-F2-01 clears.

E002/E008 · `evidence/03.4/H1_decomposition.md:30–49`, `tools/harness/{reference_profile_decomp.mjs:941–969,reference_calibration.mjs:344–367,459–477}`, upstream H1 HTML 218–238, `src/renderers/common/Renderer.js:1393–1477`, `tools/ingest/three_node_scene_capture.mjs:1221–1232,1636–1645`.
