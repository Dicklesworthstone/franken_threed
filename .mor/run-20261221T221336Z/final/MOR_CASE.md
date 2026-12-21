# Low Sun and automatic rendering in FrankenThreeD

Run `20261221T221336Z` · 21 December 2026 · inspected at `027d958f621684455cf4e2250e60df3c75a9b6fd` with Three.js r186 `148ef33ecb6d2502ff796d4554abd1549c95d519`.
The [previous case](https://github.com/Dicklesworthstone/franken_threed/blob/027d958f621684455cf4e2250e60df3c75a9b6fd/.mor/run-20261214T185043Z/final/MOR_CASE.md) remains archived.

## Decision contract

Which Low Sun ideas deserve implementation, gated experiments, or retirement in automatic Forward Studio, and where can the renderer and developers safely avoid repeated decisions? The project owner requested an executable Beads graph covering all five findings and additional productivity gains. The decision applies to the next browser renderer changes, with no new author setup, scene rewrites or global quality cuts. The owner controls defaults. Implementers can reverse individual optimizations before promotion. Canvas and native-object choices remain binding.

Success means independent tasks with concrete code boundaries, tests, reversals and honest acceptance criteria. Highest costs are lost application behavior, false certainty, temporal artifacts and misleading performance claims. Repeated low-value work and missed useful opportunities matter next. This analysis does not change product behavior or qualify a release.

## Project identity and non-negotiables

FrankenThreeD specializes ordinary Three.js apps for the browser. Keep API coverage, whole-application behavior, implementation ownership and measured acceleration separate. The automatic visual route can improve appearance. Source state, imports, controls, callbacks, observations, lifecycle and exact-backend requirements still apply.

## Deployment and use context

The proposed work concerns the default browser build on hardware WebGPU. A retained source route, explicit parity, full visual presets, author-controlled postprocessing and unsupported options have different obligations. Mobile and desktop costs may differ.

## Evidence index

- E001 · OWNER_FACT. On 21 December the owner requested all five Low Sun findings as complete Beads and further autonomy, productivity and useful combinations. The originating request specified better-looking, more performant defaults with no user setup.
- E002 · ARTIFACT. AGENTS.md §§ Four Promises, No-Cut, Core Invariants, Testing Policy, Performance Program and Agent Workflow. The technical plan §§5.8, 8.3–8.5, 15 and 16 covers upload histories, logical observations, shadow inputs, GPU lifetimes and scoreable tests. README.md lines 114–237 describes the existing default.
- E003 · ARTIFACT. tools/ingest/build_application.mjs lines 1538–1570, three_renderer.mjs lines 317–340 and 704–723, gpu_hdr_canvas.mjs lines 805–909 and visual_preset.mjs define eligibility, visual controls and exposure ownership. Paths below are under tools/ingest unless specified.
- E004 · ARTIFACT. three_scene.mjs functions skySun, skyGround and the call around line 4188. gpu_surface_light.mjs createStudioFootprint and animation_output.mjs createStudioMask, sky_light, sky_diffuse and contact_light contain hard conditions, per-pose reuse, the lens payload and visibility math.
- E005 · EXECUTION. Local out/low-sun-study-027d958f/measurements.json sections sky and blur. Fixed camera, original PMREM, mixer at 0.42 s, 800×450 4× MSAA. RGB threshold is an absolute change of at least 10 in any 8-bit channel. Separate comparisons cross the ground cutoff and the horizon.
- E006 · ARTIFACT. gpu_buffer_geometry.mjs lines 372–529, three_scene.mjs lines 4084–4092, animation_render.mjs lines 4898–4916 and animation_render_bundles.mjs lines 92–105 and 146–184. Existing upload shadows, range fitting, draw selection and bundle comparisons.
- E007 · EXECUTION. Study sections instances and timing.fieldRecipe. Separate randomized order, dense and source-ordered layouts, explicit upload transitions and conditional split trials. upstream-controls.json contains the r186 dynamic fixture and routing-only performance example. No host reservation was recorded.
- E008 · ARTIFACT. gpu_auto_exposure.mjs lines 208–302, animation_output.mjs lines 221–265, three_scene.mjs solarOcclusion and upstream/three.js/examples/jsm/objects/Sky.js lines 222–333. Meter, emitter, lens, cloud opacity, authored solar profile and visibility are distinct quantities.
- E009 · EXECUTION. Study section meter. The isolated stock Sky and box experiment swept 25 positions per row, with four fields of view, 4× depth and HDR, an independent ideal straight-edge integral and hidden/covered controls. It tested a signal, without compositing a replacement lens into a product image.
- E010 · ARTIFACT. three_shadows.mjs buildStaticShadowSignature and render around lines 1609–1840, animation_shadow.mjs renderLayers around lines 372–465. The common single-map and layered paths have different capabilities.
- E011 · EXTERNAL_SOURCE. [Low Sun](https://claude.ai/artifact/Ad1AgixsAzWAp4y6p6zkCA), observed revision 1797882805-43c4. main.js lines 219–239 and 276–299 schedule shadows. see.js lines 12–37 covers runs. light.js lines 2–34 and shaders.js lines 99–130, 563–623, 671–690, 1009–1148 cover light fields, distance filtering and visibility. The study records module digests. No source or game assets are vendored.
- E012 · EXECUTION. Study lowSun.trace records static and rider passes in 1,800 submissions. lowSun.probes records the game's field ablation over 3,232 sites and 64 normals each. Normalized absolute error uses the sum of reference luminances as denominator. Neither observation measures F3D performance or perceptual preference.
- E013 · ARTIFACT. gpu_surface_light.mjs probe_region, probe_diffuse, masked_lobes and probe_reflection, three_scene.mjs around surface and room collection, and gpu_probe_gi.mjs for the separate full path. gpu_surface_light.test.mjs contains hardware-gated room tests.
- E014 · ARTIFACT. Existing Beads at 027d958f, available via br show. Parent f3d-01-upstream-pin-and-census-xd4q includes motion .8, fill .9, stable lighting .11, adaptive quality .13, hardware .14 and decision .16. Completed .84–.86, .105, .114, .186 and .238 cover precursors. Other active work includes f3d-01-upstream-pin-and-census-8vu2. The old case and final ledger are preserved at .mor/run-20261214T185043Z/final/.
- E015 · ARTIFACT. tests/e2e/flagships/webgl_flagships_live.mjs, tests/e2e/webgpu_renderer/visual_quality_e2e.test.mjs and completion_lane.mjs, plus tools/ingest/*.test.mjs beside each affected owner. Existing scenes, diagnostic counters and capture capabilities must be checked for actual route support. tools/harness/deterministic_harness.mjs lines 85–96 and 192–279 supply manual frame stepping, seeded inputs, checkpoint and status.
- E016 · UNKNOWN. No reserved-device timing, independent motion preference, mobile proof, product integration, or measurement of developer time saved by these proposals is available from the study.
- E017 · EXECUTION. P02-reuse, the large-coordinate Node command capture with real r186 matrices, a recorded geometry device and a forced-refresh comparison. Owners in E010 and animation_render.mjs lines 4688–4697. No GPU pixel or application frequency claim.
- E018 · EXECUTION. P02-reuse, direct use of the bundle cache from E006 with fresh versus mutated range arrays. The mutation is a deliberate counterexample for proposed storage reuse.
- E019 · EXECUTION. P01-visibility, fitted box heights and texels per radius in the E004 projection implementation. A shape sensitivity check independent of the original city.
- E020 · EXECUTION. P01-visibility, published room data, chart assignment and posed mesh in the E013 implementation. Includes animation_render.mjs around lines 1266, 1685 and 4790. Data preparation can be examined independently of which shader variant actually shades the actor.
- E021 · EXECUTION. Node v26.8.1 ran the seven suites listed in P00-BASELINE. They include Chrome WebGPU calls in gpu_auto_exposure.test.mjs. The launcher defaults to requireHardware false. This mixed suite establishes test outcomes without qualifying hardware or performance.
- E022 · ARTIFACT. tools/ingest/renderer_route_build.test.mjs builds the r186 keyframes example near line 1764. tests/e2e/heroes/h3_h4_h5_h6_live.mjs covers H4 and H5. tools/ingest/animation_output.mjs paving_light, existing Beads xd4q.63, .89 and dgnf.19 describe existing subpixel and coverage work.
- E023 · ARTIFACT. git show 027d958f:.beads/issues.jsonl and br show on xd4q.3, .4, .8, .9, .11, .14 and .16 identify work in progress, prerequisites and decision owners at analysis time. Assignment and completion are transient.
- E024 · ARTIFACT. animation_render_bundles.mjs lines 428–453 and animation_render_bundles_hash.test.mjs describe the Early-Z attachment helper. gpu_hdr_canvas.mjs lines 145–200 and README.md lines 168–186 describe the existing Forward Studio recovery policy.
- E025 · EXECUTION. Audit AUD02 exercised E006 with 3,072 boxes in 24 blocks under identity clip. Only blocks 0, 9 and 23 were in view. The same fixture compared CPU edits with publication of matrices 513 and 512 in sequence. Audit records C021 and C025 describe the counterexamples.

## Directly observed facts

The prior study builds default browser examples and changes their generated bundles in memory for ablations. No prototype changes were committed to the renderer. The reference game has a fixed course, precomputed data and dedicated shaders. Other projects may supply none of those inputs.

## Executions and reproductions

Study platform was Chrome 159.0.8154.113, Apple M5 Ultra, macOS 27.0.1, hardware Metal-3. The local raw data is useful for checking pixel counts, scene settings, route selection and draw structure. The experiment's paired time observations have no qualified benchmark status under E002.

## Owner facts, values, and authorities

The owner wants ordinary applications to benefit by default. An automatic optimization may decline work only when the original operation still has a functioning path. Human preference and authorship are independent of an engineering score.

## Known limitations and negative evidence

The prototype retained some horizon and moving-edge changes. Narrowing a filter rectangle establishes a reduction in logical covered fragments only. Shuffled order defeats simple spatial runs. The performance example selected the source renderer. Baked directional fidelity in the game cannot certify new actor illumination in this renderer.

## Assumptions requiring validation

Availability of stable, already captured inputs, a conservative coverage test, unchanged authored effects, affordable memory, sufficient reuse and reliable selection signals can all vary by application and device.

## Pivotal unknowns

- Where can automatic decisions use existing data without observing the application again or drawing stale content?
- Which experiments would distinguish a real visual or workload improvement from a change in test conditions?
- Which existing implementation and test seams reduce duplicate work for multiple features?
- Which apparently related tasks have separate acceptance conditions and can advance independently?

## Source access

Use the primary main checkout only. Read the pinned source and run read-only calculations or focused checks. The local study is an ignored research artifact. Its measurements.json SHA-256 starts e535f2641c63 and upstream-controls.json starts 97e2000d1c27. Durable tasks must specify reproduction inputs and success criteria without relying on these files, a private chat, or third-party assets.
