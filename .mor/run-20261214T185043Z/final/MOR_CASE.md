# FrankenThreeD • Enhanced rendering decision

Run `20261214T185043Z` on local main `44ecea11010d1aca6aee099d0aee7325821086e5`, 14 December 2026.

## Decision contract

What should FrankenThreeD deliver and measure next so ordinary Three.js projects keep working, visibly improve in motion and complete substantially more frames on the same devices? The project owner sets that objective. This decision covers the next two demonstrable applications and the conditions for generalizing beyond them. It excludes native backends, a new editor, deployment and changes to upstream scenes.

Success means a prioritized, reversible program with working-scene examples, discriminating experiments, explicit stop criteria and executable dependencies. Highest losses are breaking controls or authored meaning, crediting quality cuts as speed, and spending another development cycle without an end-to-end test. Delaying an optional effect costs less than these errors. The default look, the bounded experiments, and per-device budgets are reversible. Canvas binding and exposed native objects constrain later route changes. Maintain a route for behavior-dependent rendering and a reference path for measurement. The user has overridden the earlier demand for universal visual sameness.

## Evidence index

- E001 · **Owner direction.** On Dec 14 the owner prioritized functioning legacy scenes, markedly better imagery in the spirit of Unreal or high-quality Blender output, and large gains on NVIDIA, AMD, M4/M5, late iPhones and iPads. The owner's follow-up endorsed testing full-size consumer scenes, questioning runtime ownership and checking bridge costs. The attached agent assessment is a set of leads. Its statements about past measurements require verification.
- E002 · **Baseline contract.** AGENTS.md §§ Performance Program, Early Kill Gates and the Four Promises, plan §§15–16 and benchmarks/headline.toml describe the original 2× floor and 3× geometric mean goal, strict matched output, completed-frame accounting and H1–H8. These are historical reference criteria. The owner has changed the desired image. No new numerical goal was supplied.
- E003 · **Execution.** evidence/native-env-a12f1f22/h2-diagnostic-1280x720.json and tests/e2e/webgpu_renderer/{h2_completed_frames,completion_lane,h2_reference_probe}.mjs. Local Chrome 159, M5 Ultra, shared host, original r186 WebGL2 against general WebGPU, default shiny H2 at a12f1f22. Eight pairs on fresh pages in one session. The observer changed viewport and repetition order. The retained report includes each round. The older 192×144 diagnostic is in evidence/03.8/h2_metal3_analysis.md. Neither measures a new default look.
- E004 · **App behavior.** evidence/native-env-a12f1f22/{module,packed}.json, tests/e2e/h2/full-artifact.mjs and upstream/three.js/examples/webgl_marchingcubes.html. Material, control and live export comparisons. Past equivalence does not establish subjective quality.
- E005 · **Routes.** tools/ingest/{cli,visual_preset,three_renderer,gpu_hdr_canvas}.mjs, tests/e2e/flagships/webgl_flagships_live.mjs. CLI sets parity by default and accepts studio and cinematic. Inspect actual presentation versus explicit targets and source observability.
- E006 · **Prior visual trials.** evidence/visual_quality/{real_scenes_chrome,real_scenes_safari,gi_raster_microbench}.json and tests/e2e/webgpu_renderer/visual_quality_real_scenes.mjs. The real_scenes trials report 320×180 and exclude parity claims. Inspect the scenes and their controls before extrapolating.
- E007 · **Bridge.** evidence/05.6/2026-12-10T16-11-33.531Z-80151/results.json and evidence/03.5/m5_bridge_summary.json. Check variant, cost metric, run length and device separately. Bundles change the operations performed.
- E008 · **H1.** upstream/three.js/examples/webgpu_performance_renderbundle.html, tests/e2e/h1, tools/ingest/three_node_scene_capture.mjs, evidence/03.4/H1_decomposition.md. The decomposition describes a reference and modeled gains.
- E009 · **H2.** tools/ingest/MARCHING_CUBES_SPECIALIZATION.md, tools/ingest/gpu_marching_cubes_compute.mjs, tests/e2e/webgpu_renderer/chrome_gpu_bench.mjs and evidence/03.4/H2_decomposition.md. Distinguish application dispatch from synthetic kernel execution.
- E010 · **Device scope.** benchmarks/{devices-v1.json,protocol-v1.md}, plan §16.5 and evidence/03.5/m5_bridge_summary.json. No M4 or iPad stratum in this device file. A simulated device is outside the physical mobile test.
- E011 · **Work inventory.** br list --all --limit 0 --json and .beads/issues.jsonl at 44ecea11 include 236 closed and 176 unfinished items. Check dgnf, goq0, ui0, 63y, tmt and benchmark tasks by title and prerequisites. The only ready issue at intake was the assigned tmt.5.
- E012 · **Starting state.** Current worktree at intake had a pre-existing edit in tools/ingest/postprocessing_contracts.mjs. Local evidence paths may be ignored by Git. Reproducible observations should include inputs and identify the actual checkout. No local timing is a fleet sample.

- E013 · **Presented frames.** Run-local repro/present.jsonl (Studio against WebGL2), present-parity.jsonl (parity against WebGL2), numeric.jsonl (Studio with specialization against Studio without), and warm.jsonl (longer replication). Each JSON line contains one paired trial. The shared M5 Ultra runs Chrome 159 with Metal 3 on macOS 27.0.1. The local observer uses the real app canvas, fixed steps and GPU completion, first and last simulation state and the renderer's presentation counter. It does not measure physical display cadence or validate every image. See the local capture folder for the timing observer.
- E014 · **Visual captures.** evidence/enhanced-44ecea11 contains ungraded RGB canvas captures, route diagnostics and the temporary capture adapter. Run-local repro/frames.json records metadata. The pinned helmet, robot and physical-light examples used upstream WebGL2 and routed builds in parity, studio and cinematic at 1280×720. The native WebGPU lightmap sample was attempted separately. Still images do not establish quality in motion or owner preference.
- E015 · **Current builds.** Ordinary CLI H2 with --route-webgl-renderer and --visual-preset studio or parity, varied --specialize-numeric. Inspect repro/builds.json. The switch covers several transformations. Evidence does not isolate a single kernel.

## Source access

All paths relative to the project except the supplied owner instructions. Read-only analysis of pinned application files. Local diagnostic material outside the tracked project lives under evidence/. Three.js pin 148ef33ecb6d2502ff796d4554abd1549c95d519.

## Pivotal unknowns

Which visual interventions survive contact with legacy content? Which work can be removed from hot frames without a source-visible change? What evidence would justify an enhanced default, or call for narrowing it? What can be tested immediately while physical devices are unavailable?
