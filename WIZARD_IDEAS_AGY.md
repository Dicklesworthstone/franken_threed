# FrankenThreeD Visual Quality & Performance Ideas (`WIZARD_IDEAS_AGY.md`)

> **Honesty & Grounding Banner (per `AGENTS.md` §"The Four Promises" & Honesty Rules #1–#8)**
> - **Default `--visual-preset parity` is untouched** by every visual-upgrade idea below: zero extra pipelines, zero extra GPU allocations, zero pixel or shader deviations, and full eligibility for matched Three.js r186 (`148ef33ecb6d2502ff796d4554abd1549c95d519`) parity benchmarks.
> - **All visual upgrades live strictly behind opt-in non-parity presets** (`--visual-preset studio|cinematic`, with `isParity: false, allowParityBenchmarkClaim: false` persisted in `renderer.info.f3d.visualPreset`, build manifests, and `.f3d-report.json`). They are **never** submitted as parity pixel-equivalence or parity speedup evidence.
> - **0 of 5 kill gates are closed and zero uncontended headline speedup has been measured.** Every frame-time, bandwidth, and VRAM number in the design proposals below is a **structural cost estimate or engineering target — NOT a measured benchmark**, strictly separated from the archived diagnostic 256×256 probes in `evidence/visual_quality/visual_quality_showcase_{chrome,safari}.json`.
> - **Budget & scope awareness (`AGENTS.md` Rule 0.1 & Plan §17.2):** Production Rust is `123,455` lines + `1,409` charged Asupersync host lines (`124,864 / 245,000` ceiling, per `README.md`; `AGENTS.md`'s 2026-12-09 snapshot recorded `94,945`), while production JS/TS under `tools/` is `127,324` lines (`124,415` in the earlier snapshot) — well above Plan §17.2's `~12,000` target. New core data structures, classifiers, layouts, baking kernels, and shader sources belong inside the **existing 11 Rust crates** (no 12th crate, respecting dependency direction), keeping edits in `tools/ingest/` to minimal live hookup and bug fixes.

---

## 0. Baseline Audit: What F3D-VQ v1 (`zx1o.1`–`zx1o.9`) Actually Ships vs. Gaps & Live Defects

Before proposing new work, here is the exact gap between what is **live-wired**, what is **implemented only as standalone exports**, and what is **silently broken** today:

### Live-Wired Today (`WebGPURenderer` under `--visual-preset studio|cinematic`)
- **Preset & honesty contract:** `tools/ingest/visual_preset.mjs` (`parity`, `studio`, `cinematic`, `LINEAR_SRGB_TO_DISPLAY_P3_MATRIX`, `resolveVisualPreset`, `visualPresetProvenance`, `assertParityHonestyGuard`, `snapDirectionalShadowViewProjection`); mirrored by `VisualPresetMode` in `crates/f3d-compiler/src/route.rs`, `report.rs`, `crates/f3d-conformance/src/{honesty,bench_stats}.rs`, and `crates/f3d-cli/src/lib.rs`.
- **Material & sampler overrides:** `tools/ingest/three_renderer.mjs:309-319` passes `minAnisotropy` (`8`/`16`, trilinear samplers in `tools/ingest/three_textures.mjs:200,300,403`) and `visualQuality` (Kaplanyan-Hill specular AA + Fdez-Agüera direct multi-scattering GGX in `tools/ingest/animation_render.mjs:407-468`).
- **Auto procedural IBL (partial):** `tools/ingest/three_scene.mjs:1568-1580` invokes `createGpuProceduralIblEnvironment` (`tools/ingest/gpu_compute_pmrem.mjs:389-481`) when `scene.environment == null`.
- **Single-map / 2-cascade shadow upgrades:** `tools/ingest/three_renderer.mjs:352-358` forwards `{ filter: 'pcss', texelSnap: true, staticCache: true }` into `tools/ingest/three_shadows.mjs:240-386` (using the static 12+16-tap IGN PCSS branch in `tools/ingest/animation_shadow_receiver.mjs:164-202`).
- **HDR canvas & post chain:** `tools/ingest/three_renderer.mjs:704-805` maps `NoToneMapping` → `agx`, picks `rgba16float` extended HDR only when `matchMedia('(dynamic-range: high)')` matches, feeds Halton(2,3) 16-frame projection jitter into `cameraFrame` (`tools/ingest/three_scene.mjs:1708-1711`), routes into `createGpuTextureVisualPipeline` (`tools/ingest/gpu_texture_visual_pipeline.mjs`) with `hdrPassThrough: true` (or legacy storage-buffer `createGpuVisualQualityPipeline` when `--sky-backdrop` is set), then submits Dual-Kawase Karis bloom (`tools/ingest/animation_bloom.mjs`), 256-bin histogram auto-exposure (`tools/ingest/gpu_auto_exposure.mjs`), and `tools/ingest/animation_output.mjs` (AgX + triangular IGN dither).

### Built as Standalone Exports — **Zero** Live Production Callers
- `GBUFFER_MRT_FORMATS`, `GBUFFER_MOTION_SENTINEL`, and `PrevTransformTracker` (`tools/ingest/gpu_gbuffer.mjs`) — live forward rendering still emits 1 color attachment + depth.
- `computeAutoCsmCascades` (`tools/ingest/three_shadows.mjs:29-149`) and `projectedCsm3PcssWgsl` (`tools/ingest/animation_shadow_receiver.mjs:16-106`).
- `COMPUTE_PMREM_PREFILTER_WGSL` and `COMPUTE_SPD_RGBA_MIPMAP_WGSL` (`tools/ingest/gpu_compute_pmrem.mjs:49-247`) — `createGpuProceduralIblEnvironment` still delegates to the fragment-pass `createGpuAnimationEnvironment` (`49` passes at `size=64`, `55` at `size=128`).
- `tools/ingest/gpu_clustered_lighting.mjs` (`16×9×24` log-Z light grid + overflow spill + `ShadowAtlasCache`) — `animation_render.mjs:548` stays capped at `array<Light, 8>`.
- `SceneState` motion history (`prev_world_matrices`, `snapshot_previous_transforms`, `collect_moved_affine_pairs` / `MotionAffineRecord`) and `static_nodes` shadow dirty tracking (`crates/f3d-scene/src/scene_state.rs:424-497,682-714`) — zero callers outside `f3d-scene`; unbridged in `f3d-runtime`, and `TransformHierarchy` (`hierarchy.rs`) omits them.
- `emit_specialized_pbr_wgsl` (`crates/f3d-shader/src/specializer.rs:192`) — no model/instance/`prev_model` matrix, unused `curr_clip`/`prev_clip` varyings, rejects 11/23 `MaterialFeatureFlags`, disconnected from `essl/` and the live JS runtime. `f3d-compiler`'s `compile_specialized_app` (`codegen.rs:95-142`) never injects preset shader flags, and `SemanticBuildInputs` (`build_cache.rs:26-45`) lacks a dedicated `visual_preset` field.

### Concrete Bugs & Silent Drops Found in Existing F3D-VQ v1 Code
1. **Shadowed fragment alpha (`crates/f3d-shader/src/specializer.rs:454-466`):** `let alpha = rough * rough;` shadows `let alpha = material.base_color.a;` (lines 403/406), so lit shaders output squared roughness as alpha.
2. **Fused RCAS no-op on LDR / unguarded on HDR (`tools/ingest/gpu_texture_visual_pipeline.mjs:679-681`):** `fo_rcas` writes `(mx - 1.0) / max(4.0 * mn - 4.0, -1e-5)` instead of `min(..., -1e-5)` with hardcoded peak `1.0` (unlike fixed `RCAS_SHARPEN_WGSL` in `gpu_taa_rcas.mjs:424-434`). For almost all LDR pixels (`mx < 1.0`), `lobe_hi` becomes a huge positive number and clamps `weight` to `0.0` (complete no-op); for `mx > 1.0`, it saturates `-peak` with no halo clamp.
3. **SSGI temporal velocity ordering & stale HDR history (`tools/ingest/gpu_texture_visual_pipeline.mjs:1116-1137` vs. `1207-1231`):** `ssgiPass.execute` runs in Step 5 *before* `camVelPipe` / `motionMergePipe` compute velocity in Step 8, so SSGI reads *previous-frame* `r.camVel` (never `r.mergedVel`). Line 1120 gates `prevHdrTexture` on `framesExecuted === 0` rather than `resetHistory || didResize` (reading zeroed/stale textures after resize or camera cuts), and `SSGI_BITMASK_HALF_RES_WGSL` (`gpu_xegtao.mjs:671`) samples `prev_hdr` at un-reprojected `sample_uv`.
4. **Unnormalized 5-tap Catmull-Rom (`tools/ingest/gpu_texture_visual_pipeline.mjs:507-513`):** Drops the four outer corner weights without dividing by `weight_sum` (unlike `TAA_RESOLVE_WGSL` in `gpu_taa_rcas.mjs:281-282`).
5. **Broken orthographic / asymmetric frustum constants (`tools/ingest/gpu_texture_visual_pipeline.mjs:1038-1039`):** Ignores `projScaleX`, `projScaleY`, `projOffsetX`, `projOffsetY`, `orthoHalfWidth`, and `orthoHalfHeight` from `extractVisualCameraAndLightParams` (and line 1016 defaults `ssgiStrength = 1.0` instead of `preset.ao.ssgiStrength`, `0.85`/`1.15`).
6. **Un-deferred GPU texture destroy on SSGI resize (`tools/ingest/gpu_xegtao.mjs:790-799`):** `ensureHalf()` immediately calls `.destroy()` on `rawTex` and `hist[0..1]` instead of retiring behind `device.queue.onSubmittedWorkDone()`.
7. **Projection jitter Y-sign mismatch (`tools/ingest/gpu_taa_rcas.mjs:52`):** `applyProjectionJitter` adds `+2 * jitterPxY / height`, opposite `three_scene.mjs:1709` (`-2 * taaJitter[1] / taaJitter[3]`, which matches `TEX_TSR_TAA_RESOLVE_WGSL:525`).
8. **Mis-sized `CSM3_SHADOW_UNIFORM_BYTES` (`tools/ingest/animation_shadow_receiver.mjs:7,18-30`):** Constant declares `288`, whereas `struct Csm3Shadow` (`3 × mat4x4` = 192 + `6 × vec4` = 96 + `options` 16 + `texel` 16) is actually **320 bytes** — binding a 288 B buffer fails WebGPU validation.
9. **Disjoint CSM3 cascade fade strips (`tools/ingest/animation_shadow_receiver.mjs:88-104`):** Cascades have disjoint `[zNear, zFar]` intervals, so inside `[fadeStart_0, zFar_0]` the `cascade_1` branch does not execute and line 101 mixes `s0` toward `1.0` (unshadowed bright bands at cascade seams) instead of toward `s1`. Plus `csm3_sample_cascade_pcss:74` divides by `avg_blocker` (perspective formula applied to orthographic cascades), and `computeAutoCsmCascades:55-56,78-79` reads local `light.position` and unzoomed `camera.fov` instead of `matrixWorld` / `getEffectiveFOV()`.
10. **Silent live pipeline omissions:** Default `cinematic` (without `--sky-backdrop`) silently drops Hillaire sky + froxel fog (absent from `gpu_texture_visual_pipeline.mjs`), while `--sky-backdrop` regresses to the legacy storage-buffer `gpu_visual_pipeline.mjs`; `preferDisplayP3` / `outputColorMatrix` are unwired in `three_renderer.mjs:781-892`; routed `WebGLRenderer` sets `_shaderEncodedOutput = true` (`three_renderer.mjs:3022`), causing `_wantsHdr` (lines 847–849) to skip `gpu_hdr_canvas.mjs` unless `_hdrFallback` trips; `taa.renderScale` is locked to `1.0`; `three_scene.mjs:1568` omits `sunDirection` (always `[0.42, 0.58, 0.70]`); `three_shadows.mjs:256-276` hashes *all* casters into one array so any single moving mesh busts the entire shadow cache; and `tests/e2e/webgpu_renderer/visual_quality_showcase.mjs` only tests isolated kernels, compile-only CSM3, legacy-buffer MRT on 4 pixels, and a flat cleared texture (`0.72, 0.54, 0.38`, depth `0.82`). (Archived diagnostic 256×256 16-frame timings, non-matched feature sets: Chrome `1.063 ms` legacy / `1.100 ms` native 1× / `0.331 ms` TSR 0.75×; Safari `0.625 ms` legacy / `1.563 ms` native 1× / `1.438 ms` TSR 0.75×.)

---

## 1. Thirty Distinct Ideas for UE5 / Blender-Cycles Quality at High Performance

### Category A — Foundation Unification, Frame Graph & Verification

1. **Live Thin-MRT Forward Output, Per-Object & Deformed Motion Vectors, and F3D-VQ v1 Defect Closure** *(Top 5 — Rank 1)*
   - *Visual leap:* Replaces depth-guessed flat-roughness (`0.25`) shading, muddied AO darkening of direct sunlight and neon emissives, uniform SSR on matte plaster, and smeared trails behind moving objects with physically split indirect-only Jimenez multi-bounce AO, direct-only contact shadows, 100% emissive immunity, Fresnel-roughness SSR, and crisp animated silhouettes — for *both* `WebGPURenderer` and routed `WebGLRenderer`.
   - *Performance:* Fits the 4-attachment layout (`rgba16float` HDR + `rgba16float` oct-normal/rough/metal + `rgba16float` albedo/packed-5+5-split + `rg16float` velocity = **28 B/sample ≤ 32 B** WebGPU baseline) in one forward opaque pass using `sampleCount = 1` under TAA (zero MSAA resolve corruption, keeping tile memory compact on Apple TBDR) or nearest-sample extraction when 4× MSAA is requested.
   - *Specializer & honesty:* Inactive under `parity` (1 color target, 0 extra bytes, 0 previous-transform traffic). Uses compiler/runtime `SceneState` motion deltas (`MotionAffineRecord`) so static meshes skip per-object previous-matrix uploads.
   - *Repo seams:* Reuse existing multi-target plumbing in `tools/ingest/animation_render.mjs:1814,3092-3112` and `tools/ingest/gpu_render_target.mjs:133` (`inspectGpuRenderTargetColors`), `gpu_gbuffer.mjs`, `gpu_hdr_canvas.mjs:276-285`, `three_renderer.mjs:847-849,3022`, `crates/f3d-runtime`, and patch bugs #1–#7 above.

2. **True Single-Encoder Fused Visual Pass Graph with `f3d-gpu` Transient Texture Aliasing & Persistent Bind Groups**
   - *Visual leap:* Eliminates subtle mismatch between `FUSED_FINAL_OUTPUT_WGSL` and `animation_output.mjs`, allowing RCAS sharpening, optical bloom recombination, auto-exposure, AgX tone mapping, P3 gamut mapping, and dithering to execute in one exact precision-preserving linear-to-display handoff (avoiding an extra `rgba16float` round-trip write between RCAS and bloom).
   - *Performance:* Collapses the **4 separate `device.queue.submit()` calls** in `tools/ingest/gpu_hdr_canvas.mjs:274-305` (visual pipeline, bloom, auto-exposure, final output) into **1 command encoder and 1 submit**, caches `GPUTextureView`/`GPUBindGroup` sets keyed on resize/history-flip parity (eliminating ~40 view + ~15 bind-group allocations/frame in `gpu_texture_visual_pipeline.mjs:949-956`), replaces single-slot `writeBuffer` calls with ring-buffered uniform slices (enforcing `AGENTS.md` queue-ordering invariant), and runs `crates/f3d-gpu/src/aliasing.rs` (`alias_transient_textures`) to overlap non-concurrent `rgba16float`/`r32float` intermediates (~35–45% structural VRAM cut).
   - *Specializer & honesty:* Compile the opt-in pass topology once via `crates/f3d-graph/src/schedule.rs` (`PassGraph`) with explicit subresource scopes; under `parity`, the graph has zero visual post nodes.
   - *Repo seams:* `gpu_hdr_canvas.mjs`, `gpu_texture_visual_pipeline.mjs`, `animation_bloom.mjs` (expose `encode(encoder, src)` returning final mip texture), `animation_postprocess.mjs:145` (migrate off legacy buffer pipeline), `crates/f3d-graph`, `crates/f3d-gpu/src/aliasing.rs`.

3. **Closed-Loop Dynamic TSR Upscaling (`0.60×–1.0×`) with Reactive Mask, Disocclusion Rejection & Negative Mip-LOD Bias**
   - *Visual leap:* Renders fine foliage, metallic grids, and thin wires cleaner than native `1×` while preventing smeared ghosts on glass, fire, and HUD overlays via a dedicated reactive mask; pairing internal scaling with an automatic texture mip-LOD bias `bias = log2(inW / outW)` restores crisp native-resolution micro-textures so `0.67×–0.75×` upscaling avoids "Vaseline blur."
   - *Performance:* Shading, depth linearization, Hi-Z, SSGI, contact shadows, and SSR all shrink quadratically with `renderScale²` (`0.75×` = **56.25%** pixel count; `0.67×` = **44.9%**). A conservative hysteresis controller driven by `crates/f3d-gpu/src/telemetry.rs` (`TelemetryRing`, when unquantized GPU timestamps are exposed; fixed preset default otherwise) nudges scale between `0.65×` and `1.0×` using pre-allocated max-extent textures with dynamic viewport/uniform clamping (zero mid-frame texture reallocation!).
   - *Specializer & honesty:* Explicitly labeled non-parity temporal reconstruction (never allowed in parity throughput benchmarks, honoring Honesty Rule #7 against silent resolution reduction).
   - *Repo seams:* `visual_preset.mjs` (`taa.renderScale`), `tools/ingest/cli.mjs` (`--render-scale`), `gpu_hdr_canvas.mjs` (split internal scene extent from canvas extent), `TEX_TSR_TAA_RESOLVE_WGSL` (add 3×3 closest-depth velocity dilation, prev-depth/normal disocclusion test, reactive alpha weight), `three_textures.mjs` / shader sampler `textureSampleBias`.

4. **Compiler-Driven `f3d-compiler` ↔ `f3d-shader` ↔ `f3d-scene` Visual Preset Lowering (Eliminating the Rust/JS Split)**
   - *Visual leap:* Ensures compiled `SpecializedWebGpu` islands inherit identical specular AA, multi-scattering GGX, thin-MRT packing, motion vectors, and shadow profiles as the `GeneralWebGpu` fallback — avoiding jarring visual pops when one object specializes and its neighbor falls back.
   - *Performance:* Strips dead MRT/motion/PCSS ALU and varyings at build time via `VaryingPacker` (`crates/f3d-shader/src/material_key.rs`), caches per-preset WGSL cleanly using a dedicated `visual_preset` field in `SemanticBuildInputs` (`crates/f3d-compiler/src/build_cache.rs:26-45`), and trims JS bundle bloat by shifting canonical VQ uniform packers and WGSL modules into `f3d-shader`.
   - *Specializer & honesty:* `compile_specialized_app` (`crates/f3d-compiler/src/codegen.rs:95-142`) deterministically augments `MaterialSpec.flags` *only* for `VisualPresetMode::{Studio, Cinematic}`, flips `allow_parity_benchmark_claim = false`, and updates stale preset doc comments in `route.rs:24-26`.
   - *Repo seams:* `crates/f3d-shader/src/{material_key,specializer}.rs` (add `GBUFFER_MRT`, `SHADOW_CSM_PCSS`, `model`/`prev_model`/instance buffer transforms, albedo/MR bindings, configurable specular-AA threshold), `crates/f3d-compiler/src/{codegen,route,build_cache,island_analysis}.rs`, `crates/f3d-scene/src/hierarchy.rs`.

5. **Real-3D-Scene Dual-Browser Visual-Quality Verification Gate (Replacing Flat Clears & Compile-Only Checks)**
   - *Visual leap:* Directly prevents regressions like `fo_rcas` silently turning off, bright CSM cascade seams, broken alpha, rough-SSR confetti, or SSGI dark-room blowouts from shipping unnoticed on either Dawn Metal-3 or WebKit Metal.
   - *Performance:* Runs strictly offline as an E2E harness (0 runtime bytes); captures per-pass WebGPU timestamps (`TelemetryRing`) at a meaningful resolution (e.g., `640×360` + `1280×720`) on reserved hardware alongside separate parity non-interference diffs (`maxPixelDiff == 0` for `--visual-preset parity` vs baseline).
   - *Specializer & honesty:* Exercises both `WebGPURenderer` and routed `WebGLRenderer` across 4 real Three.js scenes (Cornell box, rough-to-mirror normal-mapped sphere grid, animated rigid+skinned caster crossing 3 cascades, dark-to-bright emissive outdoor vista), archiving separate provenance-stamped JSON records (`isParity: false, allowParityBenchmarkClaim: false`).
   - *Repo seams:* Upgrade `tests/e2e/webgpu_renderer/visual_quality_showcase.mjs` and `evidence/visual_quality/visual_quality_showcase_{chrome,safari}.json` using `tools/ingest/build_application.mjs`.

---

### Category B — Global Illumination, Off-Screen Bounce & Occlusion

6. **Build-Time Safe-Rust Static Multi-Bounce GI & Directional Bent-Normal Baking via `f3d-scene::TriangleBvh`** *(Top 5 — Rank 3)*
   - *Visual leap:* Delivers genuine Blender Cycles / UE5 Lumen multi-bounce diffuse color bleeding, soft interior corner shading, and ambient sky occlusion **even for surfaces facing away from the camera, hidden behind pillars, or inside deep rooms** where screen-space SSGI goes completely blind.
   - *Performance:* Heavy multi-bounce hemisphere path tracing happens **once at compile time** in native Rust using cached Sobol/Halton sampling; runtime cost drops to a single interpolated vertex varying or atlas texture fetch + cheap L1 SH dot product (negligible ~0.04–0.08 ms structural estimate at 1080p) and **0 bytes** of raytracer code inside the deployed Wasm.
   - *Specializer & honesty:* Leverages FrankenThreeD's closed-graph build step and existing `f3d-scene::TriangleBvh` / `SceneBvh` with zero new crates. Separates *always-valid geometry transfer* (multi-bounce AO + local bent normal + sky exposure) from *guard-protected 2-bounce L1 SH irradiance* (disabled cleanly and falling back to geometry transfer + live SSGI if a guarded static light or emissive mutates at runtime, obeying Plan §4.8). Preserves untouched original CPU attributes/GLBs for export parity.
   - *Repo seams:* New `crates/f3d-scene/src/static_gi_bake.rs` (`#![forbid(unsafe_code)]`, `no_std + alloc`, ~1k lines inside `18k` crate headroom), checked `F3GI` v1 blob framing in `crates/f3d-assets`, mutability admission & `BuildUnitCache` keying in `crates/f3d-compiler`, invocation in `crates/f3d-cli`, optional consumer slot in `animation_render.mjs` / `f3d-shader`.

7. **Camera-Clipmapped World-Space Irradiance Probe Volume (Chebyshev DDGI-Lite) for Dynamic Off-Screen GI**
   - *Visual leap:* Extends smooth off-screen indirect color bounce to **fully dynamic scenes** (opening doors, swinging neon lamps, moving colored walls, procedural worlds where build-time baking cannot cover moving emitters) without hard pop-in at screen edges.
   - *Performance:* Maintains 2 small clipmap grids (`12×6×12 = 864` probes each) storing octahedral `6×6` HDR irradiance and `14×14` Chebyshev `(r, r²)` radial distance textures (~1.4 MB total VRAM), amortizing ~64 probe updates/frame via compute ray-marches against a coarse world-space voxel radiance grid injected from each frame's G-buffer and direct shadow map.
   - *Specializer & honesty:* Opt-in `cinematic` indirect tier; compiler skips allocation entirely when the scene is classified as bounded-static and fully satisfied by Idea #6 + SSGI.
   - *Repo seams:* New compute pass module orchestrated by `f3d-graph`; feeds `TEX_MRT_COMPOSITE_WGSL` as the off-screen miss radiance term behind SSGI bitmask hits.

8. **Visibility-Bitmask Bent Normals + Lagarde & de Rousiers (2014) Specular Occlusion**
   - *Visual leap:* Immediately extinguishes one of the loudest tells of real-time Three.js PBR — bright, plasticky, glowing specular reflections trapped inside deep creases, nostrils, tire wells, and underneath sofas — while rotating diffuse IBL lookups toward the actual unoccluded exit direction so shadowed surfaces pick up natural directional sky vs. warm ground hue shift.
   - *Performance:* Extracts the slice-weighted mean open hemisphere vector straight from the cleared `0` bits of the 32-bit angular mask (`~bitmask`) already computed in `SSGI_BITMASK_HALF_RES_WGSL` (`tools/ingest/gpu_xegtao.mjs:633-681`), adding ~8–12 ALU ops and **zero extra texture fetches**. Evaluates `specAO = clamp(pow(ndotv + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0)` inside `TEX_MRT_COMPOSITE_WGSL`.
   - *Specializer & honesty:* Dead-code pruned in `parity`; composes cleanly with Idea #6's baked static bent normal via `min(ao_baked, ao_ss)` and confidence-weighted slerp.
   - *Repo seams:* `gpu_xegtao.mjs` (`SSGI_BITMASK_HALF_RES_WGSL`, emitting `rg8snorm` / `rgba16float` bent-normal target), `gpu_texture_visual_pipeline.mjs` (`TEX_MRT_COMPOSITE_WGSL`).

9. **SVGF-Lite Spatiotemporal Variance-Guided Denoiser (Moments + 2-Pass À-Trous Wavelet) for Half-Res SSGI & SSR**
   - *Visual leap:* Eliminates low-frequency boiling/mottling in half-res `studio` SSGI (2 slices × 4 steps) and converts noisy 1-ray stochastic GGX VNDF half-res SSR (currently completely *undenoised*!) into calm, converged, Cycles-like indirect surfaces that still snap sharply across disocclusions without sluggish ghost trails.
   - *Performance:* Adds a tiny `rg16float` `(mean_luma, mean_luma², history_len)` moment ping-pong at half resolution (merged into `SSGI_TEMPORAL_ACCUM_WGSL` plus a mirrored `SSR_TEMPORAL_ACCUM_WGSL`) and 2 compact `3×3` À-Trous iterations (step widths `1` and `2`, edge-stopped by linear depth gradient, octahedral normal dot-power, roughness similarity, and variance estimate). At 1080p half-res (`960×540`), structural estimate ~0.25–0.40 ms on M5-class hardware.
   - *Specializer & honesty:* Strictly non-parity; automatically drops stride count when `renderScale <= 0.70` so indirect shading stays within mobile thermal budgets.
   - *Repo seams:* `gpu_xegtao.mjs`, `gpu_hiz_ssr.mjs`, scheduled in `gpu_texture_visual_pipeline.mjs` ahead of `BILATERAL_HALF_TO_FULL_UPSAMPLE_WGSL`.

10. **Shared Texture-Native SPD Multi-Mip HDR Radiance Pyramid & Roughness-Coned Glossy SSR** *(Top 5 — Rank 4)*
    - *Visual leap:* Turns noisy, artificially razor-sharp mirror reflections on satin wood, brushed aluminum, waxed floors, and wet pavement (`roughness = 0.15–0.65`) into creamy, physically accurate reflections that stay crisp right at contact edges and progressively soften with ray travel distance and surface roughness — matching Blender Cycles' GGX bounce lobe.
    - *Performance:* Replaces `HIZ_SSR_HALF_RES_TEX_WGSL:634`'s mip-0 fetch with hardware trilinear `textureSampleLevel(prev_hdr_pyramid, trilinear_sampler, hit_prev_uv, cone_mip)` over a 7-level (`mip0..mip6`) `rgba16float` texture built in just **2 texture-native SPD compute dispatches** (`mip1..4`, then `mip5..6`) with Karis firefly suppression on `mip0→mip1`. The exact same pyramid eliminates bloom's separate downsample pass and powers Idea #25's glass refraction.
    - *Specializer & honesty:* Zero effect on `parity`; respects WebGPU per-mip subresource usage tracking (`f3d-graph::SubresourceRange`), velocity-reprojects hit UVs against previous-frame resolved HDR (avoiding same-frame cycles and yielding bounded multi-bounce reflections for free), and fixes SSR's coarse Hi-Z step overshoot and direct-light attenuation bug.
    - *Repo seams:* `tools/ingest/gpu_hiz_ssr.mjs` (`SPD_HDR_PYRAMID_WGSL`, `HIZ_SSR_HALF_RES_TEX_WGSL:587-635`), `tools/ingest/gpu_texture_visual_pipeline.mjs` (`TEX_MRT_COMPOSITE_WGSL:394-407`), `crates/f3d-graph/src/resource.rs`.

---

### Category C — Shadows, Contact Grounding & High-Light-Count Direct Illumination

11. **Compiler-Partitioned 3-Cascade Texel-Snapped Auto-CSM with Split Static/Dynamic Shadow Caching & Temporal IGN PCSS** *(Top 5 — Rank 2)*
    - *Visual leap:* Instantly upgrades blocky, shimmering, uniformly soft single-map Three.js directional shadows into razor-crisp close-up shadows near the camera, smooth long-distance coverage out to 120 m+, zero edge crawling during camera orbits, seamless cascade cross-fades, and silky contact-hardening penumbras (tight where feet meet the ground, widening softly beneath tall rooflines and foliage) with zero user `CSMShadowNode` setup.
    - *Performance:* Cuts PCSS taps in half vs. v1's live static receiver (`6` blocker + `8` PCF temporally rotated IGN taps vs. `12 + 16`, smoothed across frames by TAA) **and** partitions each cascade in a dual-layer `2048×2048` `depth32float` 2×2 atlas (`staticCacheTex` + `workingTex`) using guard-band hysteresis recentering (e.g., +25% margin on cascades 1 & 2) plus compiler/scene static proofs: steady-state frames copy cached static depth via fast GPU `copyTextureToTexture` and rasterize **only** dynamic casters.
    - *Specializer & honesty:* Directly exploits `f3d-compiler::island_analysis` immutability facts + `crates/f3d-scene/src/scene_state.rs` `static_nodes` dirty bits (bridged to `f3d-runtime`). Under `parity`, the source light's untouched single frustum or r186 2-cascade `SunLight` runs unmodified. Also fixes bugs #8 and #9 (`CSM3_SHADOW_UNIFORM_BYTES` 288→320 B, disjoint cascade fade-to-white seam, orthographic penumbra scaling, and `matrixWorld`/`getEffectiveFOV()` camera reading).
    - *Repo seams:* `tools/ingest/three_shadows.mjs`, `tools/ingest/animation_shadow_receiver.mjs`, `tools/ingest/three_scene.mjs:1526-1535`, `tools/ingest/three_renderer.mjs:352-358`, `crates/f3d-scene/src/scene_state.rs`, `crates/f3d-compiler/src/island_analysis.rs`.

12. **Wave-Coherent Hi-Z Long-Range Screen-Space Contact Shadows (Bend-Studio Style)**
    - *Visual leap:* Eliminates residual millimeter-to-centimeter shadow-map bias "Peter-Panning" on bolts, window mullions, keyboard keys, jewelry, facial creases, and grass blades far more cleanly than `TEX_CONTACT_SHADOWS_WGSL`'s fixed 6-tap uniform step (`gpu_texture_visual_pipeline.mjs:199-255`), without banded stair-stepping.
    - *Performance:* Dispatches screen-space light-aligned wave strips (1D coalesced cache traversal) stepping conservatively through the already-built `hizMip1..hizMip4` depth pyramid for 12–16 effective steps with strong thread coherence (~0.08–0.14 ms structural estimate at 1080p).
    - *Specializer & honesty:* Strictly opt-in non-parity; skipped automatically if no visible directional/key light exists in the scene.
    - *Repo seams:* Replace `TEX_CONTACT_SHADOWS_WGSL` in `tools/ingest/gpu_texture_visual_pipeline.mjs`.

13. **Auto-Fitted Analytical Capsule Soft Shadows for Animated & Skinned Characters**
    - *Visual leap:* Adds rich, buttery, omnidirectional soft grounding shadows beneath moving avatars, creatures, hands, and hovering objects — filling the exact scale gap where shadow maps look too sharp and short-radius screen-space AO cuts off once a foot lifts a few centimeters off the floor.
    - *Performance:* Fits compact oriented capsules per bone segment once at `prepare()`/`f3d-assets` time from bound vertex extents (≤32 capsules per hero character, evaluated via analytical spherical-cap overlap approximation in a tiled half-res compute pass; ~0.06–0.12 ms structural estimate).
    - *Specializer & honesty:* Driven straight off `crates/f3d-scene/src/skeleton.rs` bone world transforms; strictly non-parity and zero overhead for scenes without dynamic/skinned actors.
    - *Repo seams:* `crates/f3d-scene/src/skeleton.rs` (capsule-fit metadata helper), optional tiled occlusion merge prior to `TEX_MRT_COMPOSITE_WGSL`.

14. **Zero-Drop 3D Clustered Forward+ Wiring with Physical Sphere/Tube Representative-Point Specular**
    - *Visual leap:* Unlocks lush film/game lighting with dozens to 1,024+ practical lamps, sparks, streetlights, and sconces (instead of truncating at `8` lights in `animation_render.mjs:548`), and upgrades `PointLight`/`SpotLight` specular hits from razor-sharp aliasing 1-pixel dots into soft, physically rounded studio-bulb reflections via Karis's (UE4) closest-representative-point GGX approximation (with energy normalization `(alpha / alpha')^2` and a tiny sensible physical radius derived from intensity when none is authored).
    - *Performance:* Wires the already-built `tools/ingest/gpu_clustered_lighting.mjs` (`16×9×24 = 3,456` log-Z frustum clusters with guaranteed `overflow_indices` spill satisfying Plan §8.4's zero-dropped-lights invariant); `f3d-compiler` keeps the fast direct uniform loop whenever a scene provably contains `<= 8` lights!
    - *Specializer & honesty:* The clustered culler itself is parity-safe (Plan §8.4); only the synthetic non-zero emitter radius for rounded highlights is gated behind `studio`/`cinematic`.
    - *Repo seams:* `tools/ingest/gpu_clustered_lighting.mjs`, `tools/ingest/animation_render.mjs:548`, `tools/ingest/three_scene.mjs` (`programLightList` / core light packing), `crates/f3d-shader/src/material_key.rs` (`CLUSTERED_FORWARD_PLUS`).

15. **Importance- & Motion-Budgeted Tiled Shadow Atlas for Multi-Light Point & Spot Scenes**
    - *Visual leap:* Stops secondary spotlights, flashlights, and interior chandeliers from leaking straight through walls and furniture (today `three_scene.mjs` binds only *one* projected shadow light).
    - *Performance:* Allocates one bounded `2048×2048` (desktop `4096×4096`) `depth32float` atlas managed by `ShadowAtlasCache` (`gpu_clustered_lighting.mjs`), assigning tile resolutions (`512` / `256` / `128` px, octahedral single-tile mapping for low-priority point lights to avoid 6 passes each) by projected screen-space solid angle, skipping redraws for tiles with zero dirty casters, and capping dynamic tile refreshes per frame.
    - *Specializer & honesty:* Respects Plan §8.4 and explicit device memory limits; under `parity`, honors upstream per-light shadow budgets and exact fallback rules when exceeded.
    - *Repo seams:* `tools/ingest/gpu_clustered_lighting.mjs` (`ShadowAtlasCache`), `tools/ingest/three_shadows.mjs`, `tools/ingest/three_scene.mjs`, `crates/f3d-scene/src/scene_state.rs`.

---

### Category D — Zero-Config Look-Dev, Sky, Atmosphere & Environment

16. **Zero-Config Scene-Intent Auto-Director with Sun-Locked Texture-Native Compute PMREM IBL** *(Top 5 — Rank 5)*
    - *Visual leap:* Solves the #1 reason plain Three.js apps look amateurish (dead black metallic chrome, clashing synthetic rim reflections that disagree with the shadow direction, or bright auto-IBL washing out dark cyberpunk/night scenes). Automatically derives a physically calibrated environment rig matching the author's actual primary `DirectionalLight`, background mood, punctual/emissive lighting energy, and scene scale — and keeps specular reflections seamlessly rotated in sync as the sun moves!
    - *Performance:* Replaces `createGpuAnimationEnvironment`'s **49–55 sequential fragment render passes** with a **texture-native Filtered Importance Sampling (FIS) compute PMREM** kernel (`texture_cube<f32>` with SPD mip chain → `texture_storage_2d_array<rgba16float, write>`, 32–64 Hammersley samples using solid-angle mip selection to kill solar-disk fireflies), a 1-workgroup L2 SH diffuse irradiance projector, and a once-per-device DFG LUT — amortized at 1 cubemap face/frame during animated time-of-day transitions with zero stalls.
    - *Specializer & honesty:* Pure deterministic Rust classifier (`classify_scene_lighting_intent`, ~120 lines, zero LLM/randomness), **100% disabled** when `--visual-preset parity` *or* whenever the user assigns a real `scene.environment`. Leaves the public `scene.environment` JS property visibly `null` (preserving API compatibility) while reporting the synthesized rig in `renderer.info.f3d.visualPreset`.
    - *Repo seams:* New `crates/f3d-scene/src/lighting_intent.rs`, upgrade `tools/ingest/gpu_compute_pmrem.mjs` (`COMPUTE_PMREM_PREFILTER_WGSL` → texture-native cube FIS), `tools/ingest/three_scene.mjs:1565-1581,1809-1819`, `tools/ingest/three_renderer.mjs:232,340-350`.

17. **Texture-Native Hillaire (2020) Multi-Scattering Sky Atmosphere & Aerial Perspective Volume**
    - *Visual leap:* Eliminates the silent drop of sky/atmosphere in default `cinematic` mode (today absent from `gpu_texture_visual_pipeline.mjs`) and upgrades single-scattering gradients with Hillaire's `32×32` isotropic **multi-scattering LUT** (yielding lush luminous horizon scattering, pale cyan shadow-side skies, and true ozone twilight bands instead of dark navy single-scattering artifacts) plus a `32×32×32` `texture_3d<rgba16float>` **Aerial Perspective** LUT lending immediate monumental scale to distant hills and buildings.
    - *Performance:* Removes the forced `--sky-backdrop` fallback onto the flat storage-buffer `gpu_visual_pipeline.mjs` (saving full-screen ingress + egress blit!). Uses non-linear horizon-clustered `192×108` `rgba16float` sky-view LUT updated only when `sunDirection` or camera altitude shifts (0.00 ms on static-sun frames) and hardware trilinear `texture_3d` lookup inside `TEX_MRT_COMPOSITE_WGSL`.
    - *Specializer & honesty:* Strictly opt-in (`cinematic`; sky replacement only when `--sky-backdrop` is set or background is unset under explicit outdoor mode; never overwrites an authored skybox texture).
    - *Repo seams:* Port `tools/ingest/gpu_atmosphere_froxel.mjs` LUTs to `texture_2d`/`texture_3d` + wire directly into `tools/ingest/gpu_texture_visual_pipeline.mjs`, removing the legacy `skyBackdrop` branch at `three_renderer.mjs:716` and `gpu_hdr_canvas.mjs:418`.

18. **Shadow-Coupled Temporally-Reprojected 3D Volumetric Froxel Fog ("Automatic UE5 God Rays")**
    - *Visual leap:* Replaces the unshadowed, coarse `16×9×32` buffer fog grid in `gpu_atmosphere_froxel.mjs` with drifting sunlit beams cutting around arches, pillars, trees, and windows — adding cinematic atmospheric separation between foreground heroes and distant backdrops with zero hand-placed fog cards.
    - *Performance:* Runs a Halton-Z-jittered, temporally reprojected `96×54×48` (`64×36×32` mobile) `texture_3d<rgba16float>` scatter-injection + front-to-back Beer-Lambert accumulation pass reading cascade 1/2 of the Idea #11 CSM atlas (and optionally Idea #14 clustered spots) using a dual-lobe Henyey-Greenstein phase function; density auto-scales inversely to scene `world_bounds` extent so tabletop toys aren't drowned in soup. Structural estimate ~0.25–0.45 ms at desktop presets.
    - *Specializer & honesty:* Strictly `cinematic` (`isParity: false`); automatically bypassed when camera sees a tightly bounded void hero (`StudioSoftbox` intent from Idea #16).
    - *Repo seams:* `tools/ingest/gpu_atmosphere_froxel.mjs`, `tools/ingest/gpu_texture_visual_pipeline.mjs`, sharing the live CSM atlas view from `tools/ingest/three_shadows.mjs`.

19. **Checkerboard-Amortized Procedural Sky Clouds (Coupled to Sky LUT & PMREM)**
    - *Visual leap:* Replaces sterile, mathematically cloudless outdoor skies under `cinematic --sky-backdrop` with layered high-altitude cirrus streaks and soft silver-lined cumulus decks (Beer-powder multi-scattering tinted by the live Hillaire transmittance LUT) that naturally appear in glossy water, chrome, and car-paint reflections.
    - *Performance:* Marches only **1/16th of sky-only pixels per frame** (`4×4` Bayer pattern, early-exiting whenever `linearDepth < far * 0.995`!), reprojecting across frames via infinite-distance rotation velocity already computed in `TEX_CAMERA_VELOCITY_WGSL:290-296`, and stamps low-res clouds into the amortized PMREM sky synthesis.
    - *Specializer & honesty:* Strictly opt-in `cinematic --sky-backdrop`; zero overhead indoors where foreground depth covers the viewport.
    - *Repo seams:* Extension pass alongside Idea #17 in `tools/ingest/gpu_atmosphere_froxel.mjs` and `gpu_compute_pmrem.mjs`.

20. **Automatic Shadow- & Reflection-Receiving Studio Void Cyclorama Catcher**
    - *Visual leap:* Many Three.js viewers drop a lone glTF sneaker, chair, vehicle, or character into an empty solid background with no floor, making even Cycles-quality shading look "photoshopped onto a void." Automatically placing a soft, radially faded infinite studio sweep tangent to `world_bounds.min.y` catches crisp-to-soft CSM-PCSS shadows, subtle SSGI color bounce, and faint roughness-faded reflections for instant product-turntable polish.
    - *Performance:* 1 transparent ground quad (2 triangles) drawn only when deterministic bounds heuristics confirm the scene has no supporting mesh spanning below the hero (`min.y` footprint ratio check) and zero downward-looking terrain.
    - *Specializer & honesty:* Opt-in (`studio` void-hero policy, toggleable off via preset config if an app depicts space/zero-G; never inserted into `scene.children`, raycast BVH, exports, or `parity`).
    - *Repo seams:* Driven by Idea #16's intent flag and `SceneState` world bounds inside `three_scene.mjs` render pass assembly.

---

### Category E — Material Craft, Micro-Geometry & Optics

21. **Build-Time Hard-Edge Bevel Normal Synthesis ("Eliminating Zero-Radius CG Edges")**
    - *Visual leap:* Real physical metal, wood, plaster, and plastic always have microscopic rounded chamfers that catch delicate specular rim lines. Synthesizing subtle screen-clamped bevel highlights (`1.2–2.0 px` minimum readability) along sharp hard-edge seams (`dot(n0, n1) < cos(35°)`) makes ordinary low-poly boxes, furniture, architecture, and CAD models immediately read as detailed Blender Cycles renders (`ShaderNodeBevel` aesthetic).
    - *Performance:* Zero runtime multi-ray normal sampling and **zero added triangles** — computed once offline in Rust (`crates/f3d-assets/src/mesh_opt.rs`), welding spatial positions across split-normal edges to emit an optional compact `snorm16×2` smoothed-bevel normal attribute (4 B/vertex via existing `encode_octahedral_normal_snorm16`) blended narrowly using barycentric edge proximity or derivative angle curvature.
    - *Specializer & honesty:* Gated by `crates/f3d-assets/src/codec_policy.rs` strictly to opt-in non-parity GPU vertex streams; untouched original normal buffer remains authoritative for CPU reads, raycasting, glTF export, and `parity`.
    - *Repo seams:* `crates/f3d-assets/src/{mesh_opt,codec_policy}.rs`, `crates/f3d-shader/src/specializer.rs`.

22. **Build-Time Toksvig / vMF Normal-Map Variance Baking into Roughness Mip Chains**
    - *Visual leap:* Screen-space Kaplanyan-Hill specular AA fixes geometric silhouette sparkle, but box-filtered normal-map mipmaps still flatten distant bricks, leather grain, fabric weave, and brushed metal into unrealistically glossy wet plastic sheets. Baking sub-texel normal-distribution variance directly into higher roughness mip levels preserves matte richness and crisp specular highlight breadth seamlessly from 10 cm to 200 m.
    - *Performance:* **Literally 0.00 ms additional runtime shader cost and 0 extra VRAM bytes** — variance `sigma^2 = (1 - |N_avg|) / max(|N_avg|, 1e-4)` is folded straight into `roughness' = sqrt(sqrt(clamp(r^4 + 2*sigma^2, 0, 1)))` across mip levels `1..N` of paired metallic-roughness textures at build time (or once during GPU texture mip generation for dynamic assets).
    - *Specializer & honesty:* Strictly opt-in non-parity preprocessing respecting `codec_policy.rs` (retains unbaked source bytes whenever textures are CPU-inspected/exported or shared with a material that uses a different `normalMap` / UV transform, which `f3d-compiler` checks statically!).
    - *Repo seams:* `crates/f3d-assets/src/codec_policy.rs` + mip preprocessor module, `tools/ingest/three_textures.mjs` (paired `(normalMap, roughnessMap)` GPU upload guard).

23. **Unified Multi-Scattering Direct + IBL PBR & Chan (2018) Retro-Reflective Diffuse Coupling**
    - *Visual leap:* Stops rough metals (`roughness > 0.5`: gold, copper, bronze, cast iron) from turning muddy dark gray/brown and stops rough matte materials (clay, stone, plaster, denim) from looking flat and washed out compared to Blender 4's Principled BSDF v2. Adds proper base-layer Fresnel energy attenuation underneath `clearcoat` and enforces symmetric multi-scattering compensation (`FssEss + FmsEms`) across *both* direct lights and IBL.
    - *Performance:* ~10 extra scalar FMA ops per lit fragment reusing the existing correlated Smith-GGX split-sum DFG lookup (zero extra textures or memory traffic).
    - *Specializer & honesty:* Gated strictly behind `visualQuality.multiScattering === 'multiple'` (`studio`/`cinematic`); `parity` keeps pinned Three.js r186 BRDF equations verbatim.
    - *Repo seams:* `tools/ingest/animation_render.mjs:649-671`, `tools/ingest/animation_environment.mjs`, `crates/f3d-shader/src/specializer.rs:372-397,454-466`.

24. **Pre-Integrated Wrapped-Diffuse Subsurface Scattering & Shadow-Thickness Backlit Translucency**
    - *Visual leap:* Brings organic materials (skin, marble statues, wax candles, curtains, foliage canopies, jade, lampshades) to life with soft warm reddish terminator scattering and glowing sunlight shining through thin leaves and ears — instead of cold, opaque chalk shadows.
    - *Performance:* Generates one shared `64×64` `rgba8unorm` Penner pre-integrated curvature LUT once per device (~16 KB); estimates optical thickness cheaply from `max(receiver_shadow_z - occluder_shadow_z, 0.0)` right inside the existing shadow-map fetch + wrapped normal curvature `length(fwidth(world_n)) / max(length(fwidth(world_p)), 1e-4)` — no expensive separable screen-space SSS blur pass required.
    - *Specializer & honesty:* Activates strictly on non-parity presets for materials carrying authored physical transmission/thickness/sheen/attenuation hints (never arbitrarily turning painted steel translucent).
    - *Repo seams:* `tools/ingest/animation_render.mjs`, `tools/ingest/animation_shadow_receiver.mjs` (return optional `avg_blocker` depth delta alongside visibility), `crates/f3d-shader/src/specializer.rs`.

25. **Roughness-Blurred Physical Glass Refraction, Beer-Lambert Absorption & Cauchy Dispersion**
    - *Visual leap:* Replaces thin cellophane-like transparency on `MeshPhysicalMaterial` glass, liquids, gems, and frosted acrylic with distorted background refraction weighted by surface IOR/thickness, progressive frost blur via roughness, realistic tinted thick edges via exponential Beer-Lambert absorption `exp(-sigma_a * thickness)`, and prismatic RGB edge fringing when `dispersion > 0`.
    - *Performance:* Splits draws into opaque (with MRT) → HDR radiance pyramid (reusing Idea #10's exact 7-level SPD texture at **zero duplicate downsample cost**!) → transmissive forward pass sampling the pyramid via hardware trilinear mip lookup (1 tap ordinary glass, 3 taps only when `dispersion > 0`).
    - *Specializer & honesty:* Strictly opt-in enhancement for transparent/transmissive materials under `studio`/`cinematic`; `parity` retains `tools/ingest/three_program_transmission.mjs` semantics.
    - *Repo seams:* `tools/ingest/animation_render.mjs`, `tools/ingest/gpu_hdr_canvas.mjs` (opaque/transmissive pass split hook), reusing Idea #10's `hdrPyramid`.

---

### Category F — Camera Color Science, Optical Finish & Post-Processing Polish

26. **Blender 4.x AgX Creative CDL Looks ("Punchy" / "Medium-High") & True Native Display-P3 / Extended-Range HDR (EDR) Output**
    - *Visual leap:* Base AgX alone (`animation_output.mjs` / `fo_tonemap` mode `5`) is intentionally flat and milky; inserting Blender 4's exact post-inset AscCDL slope/power/saturation grade (`Medium-High` in `studio`, `Punchy` in `cinematic`) delivers deep cinematic blacks, rich filmic saturation, and clean highlight roll-off to smooth white (never neon-yellow fire clipping like naive Reinhard/ACES oversaturation). Wiring native `display-p3` canvas gamut + EDR peak headroom lets reds, cyans, emeralds, and sunlit metal glints glow genuinely luminous on Apple XDR/iPhone OLED screens!
    - *Performance:* ~6 extra vec3 ops (`pow`, `mix`, `mat3x3`) inside the final fullscreen tone-map pass — **0.00 ms measurable overhead** and 0 extra memory.
    - *Specializer & honesty:* Fixes the currently dead `preferDisplayP3` / `outputColorMatrix` contract in `three_renderer.mjs:781-892` — critically probing `matchMedia('(color-gamut: p3)')` and configuring `GPUCanvasContext.configure({ colorSpace: 'display-p3' })` **together** with `LINEAR_SRGB_TO_DISPLAY_P3_MATRIX` (never outputting P3-encoded values onto an `srgb`-tagged canvas, which silently desaturates colors!). Completely disabled under `parity`.
    - *Repo seams:* `tools/ingest/visual_preset.mjs` (`output.agxLook`), `tools/ingest/three_renderer.mjs:704-712,781-784,854-892`, `tools/ingest/animation_output.mjs`, `tools/ingest/gpu_texture_visual_pipeline.mjs:686-702`.

27. **Center-Weighted Auto-Exposure Metering with Highlight-Clip Protection & Camera-Cut Snap**
    - *Visual leap:* Prevents distracting brightness pumping when bright sky peeks into the top edge of the viewport during orbits, and stops small dark hero objects framed against large black backgrounds from getting over-exposed into washed-out gray highlights.
    - *Performance:* Replaces `atomicAdd(&local_hist[bin], 1u)` in `AUTO_EXPOSURE_HISTOGRAM_TEX_WGSL` (`tools/ingest/gpu_auto_exposure.mjs:128`) with a radial integer weight `w in 1u..4u` (zero extra passes or shared memory), adds a 2% highlight-percentile cap inside `AUTO_EXPOSURE_ADAPT_WGSL`'s single workgroup, and forwards `extractVisualCameraAndLightParams`'s `resetHistory` flag so camera cuts snap instantaneously instead of blinding the viewer for half a second.
    - *Specializer & honesty:* Strictly opt-in (`studio`/`cinematic`); uses deterministic `frame.timestamp` / `deltaTime` so replay stays reproducible.
    - *Repo seams:* `tools/ingest/gpu_auto_exposure.mjs:108-257`, `tools/ingest/gpu_hdr_canvas.mjs:294-298`.

28. **Physically Weighted Exponential-Halo Bloom & Extreme-Highlight Film Halation (Zero-Threshold Shared Pyramid)**
    - *Visual leap:* Replaces localized chalky/plastic white halo fuzz around thresholded bright edges (`threshold = 1.0`) with the dreamy optical veiling glare of real cinema lenses — tight intense specular core melting smoothly into a wide subtle atmospheric glow via inverse-power PSF mip weights — plus whisper-subtle warm crimson halation strictly around extreme HDR emitters (`> 6.0` nits) in `cinematic`.
    - *Performance:* Eliminates the separate `Karis` extraction & downsample chain by upsampling straight from Idea #10's shared 7-level Karis HDR radiance pyramid (5 lightweight bilinear tent-upsample steps on descending mips, folded straight into `FUSED_FINAL_OUTPUT_WGSL` instead of allocating full-res `bloomOut` in `gpu_hdr_canvas.mjs:124-131`!).
    - *Specializer & honesty:* Strictly opt-in (`studio`/`cinematic`); strength clamped low (`0.04–0.08` energy-mixing ratio, never washing out legibility).
    - *Repo seams:* `tools/ingest/animation_bloom.mjs`, `tools/ingest/gpu_texture_visual_pipeline.mjs:733-736`, `tools/ingest/gpu_hdr_canvas.mjs:124-131,289-292`.

29. **CoC-Tile-Culled Half-Res Bokeh Depth of Field (Pre-Tonemap HDR Gathering)**
    - *Visual leap:* When an app sets a deliberate `PerspectiveCamera.focus` / aperture distance under `cinematic`, foreground and background lights bloom into luminous physical bokeh disks (gathered in linear HDR *before* AgX mapping so out-of-focus speculars retain vibrant photographic presence without edge bleeding onto the crisp focal plane).
    - *Performance:* Adds a `16×16` tile `(minCoC, maxCoC)` reduction so pixels inside sharp-focus tiles execute a 1-branch copy (~0.02 ms overhead when mostly in focus), running a 16-tap rotated golden-angle split near/far gather at half resolution only on actually defocused tiles.
    - *Specializer & honesty:* Strictly opt-in and dormant unless a non-default focal target/aperture is supplied (avoids corrupting readability of default CAD/scientific scenes).
    - *Repo seams:* Optional compute stage between TSR resolve and `FUSED_FINAL_OUTPUT_WGSL` in `tools/ingest/gpu_texture_visual_pipeline.mjs`.

30. **McGuire TileMax / NeighborMax Silhouette-Safe Motion Blur & Adaptive Shadow-Weighted Micro-Grain**
    - *Visual leap:* Fixes the hard razor-clipped border artifacts of `OBJECT_MOTION_BLUR_TEX_WGSL` (`tools/ingest/gpu_gbuffer.mjs:224-281`, which also gets skipped whenever `renderScale !== 1.0` at `gpu_texture_visual_pipeline.mjs:1254`), letting fast-spinning wheels, swords, and camera pans streak naturally *over* stationary backgrounds; faint luminance-adaptive micro-grain in deep shadows visually masks residual 8-bit display banding and subtle half-res denoiser softness.
    - *Performance:* Two tiny passes over `16×16` tiles (`120×68` at 1080p → negligible `<0.04 ms` structural estimate) compute `TileMax` and `3×3` `NeighborMax` velocity so static tiles (`maxSpeed < 1.25 px`) early-exit uniformly across the entire `8×8` compute workgroup with zero divergence; active tiles run a depth-classified 9-tap bidirectional gather operating at output resolution after TSR resolve.
    - *Specializer & honesty:* Strictly opt-in (`cinematic` with user/preset shutter control; deterministic IGN seed indexed by `frameIndex` so test frames remain reproducible).
    - *Repo seams:* `tools/ingest/gpu_gbuffer.mjs`, `tools/ingest/gpu_texture_visual_pipeline.mjs:1253-1266,654-661`.

---

## 2. Winnowing Summary & Ranking Rationale

Each of the 30 ideas was scored (1–5) on: **(V)** raw visual leap toward UE5/Cycles on ordinary zero-setup Three.js scenes, **(U)** universality across scene types (indoor/outdoor, hero/landscape, static/animated), **(P)** performance/VRAM efficiency on Apple Silicon (M5 + iPhone 17 Pro Max) and discrete WebGPU, **(F)** leverage of FrankenThreeD's existing code & unique compile-time + Rust/Wasm architecture, and **(R)** honesty/feasibility risk adjustment (5 = lowest risk, strictly parity-safe).

| Rank | Idea # | Short Title | V | U | P | F | R | Weighted Verdict |
|---:|:---:|---|---:|---:|---:|---:|---:|---|
| **1** | **#1** | Live Thin-MRT Forward Output, Per-Object Motion & VQ v1 Defect Closure | 5 | 5 | 4 | 5 | 5 | **Selected (#1)** — Unlocks all dormant VQ v1 MRT/motion shaders & fixes 7 live bugs |
| **2** | **#11** | Compiler-Partitioned 3-Cascade Auto-CSM, Static/Dynamic Cache & Temporal PCSS | 5 | 5 | 5 | 5 | 4 | **Selected (#2)** — Wires existing CSM3/PCSS + static proof; kills biggest visual/perf shadow flaw |
| **3** | **#6** | Build-Time Safe-Rust Static Multi-Bounce GI & Bent-Normal Baking (`TriangleBvh`) | 5 | 4 | 5 | 5 | 3 | **Selected (#3)** — Uniquely FrankenThreeD; closes off-screen Cycles/Lumen GI gap at ~0 ms/frame |
| **4** | **#10** | Shared SPD Multi-Mip HDR Radiance Pyramid & Roughness-Coned Glossy SSR | 5 | 4 | 5 | 4 | 5 | **Selected (#4)** — Turns noisy mirror-confetti SSR into silky glossy bounce; reused by bloom/glass |
| **5** | **#16** | Zero-Config Scene-Intent Auto-Director & Sun-Locked Texture-Native Compute PMREM | 5 | 5 | 4 | 4 | 4 | **Selected (#5)** — Solves out-of-the-box lighting/IBL coherence & replaces 49–55 fragment passes |
| 6 | #2 | Single-Encoder Fused Pass Graph + `f3d-gpu` Aliasing + Cached Bind Groups | 2 | 5 | 5 | 5 | 5 | *Top Wave 2 perf multiplier* (pure execution polish; minimal solo visual leap) |
| 7 | #3 | Dynamic TSR Upscaling + Reactive Mask + Negative Mip-LOD Bias | 3 | 5 | 5 | 4 | 4 | *Top Wave 2 retina-FPS multiplier* (needs #1's clean per-object motion vectors first) |
| 8 | #26 | Blender 4.x AgX "Punchy" Look + Native Display-P3 / EDR Output | 4 | 5 | 5 | 3 | 5 | *Highest visual-per-LOC quick win* (~40 LOC; trivial to add immediately alongside #1/#16) |
| 9 | #9 | SVGF-Lite Spatiotemporal Denoiser (Moments + 2-Pass À-Trous) | 4 | 5 | 4 | 3 | 4 | *Strong Wave 2 follow-on* directly polishing #1 (SSGI) and #10 (SSR) |
| 10 | #17 | Texture-Native Hillaire Multi-Scatter Sky & Aerial Perspective | 4 | 3 | 4 | 4 | 5 | *Strong Wave 2 outdoor pairing* with #16 & #11 (followed closely by #18 shadowed froxels) |
| 11 | #5 | Real-3D-Scene Dual-Browser VQ Verification Gate | 2 | 5 | 5 | 4 | 5 | *Mandatory engineering enabler* (each Top 5 spec includes its focused real-scene GPU test) |
| 12 | #8 | Visibility-Bitmask Bent Normals + Lagarde Specular Occlusion | 4 | 5 | 5 | 3 | 5 | *Tiny (~30 LOC) high-value complement* once #1 delivers live metallic/roughness MRT |

**Why the remaining 18 were cut from the Top 5:** `#4` (full Rust `specializer.rs` parity migration) is multi-epic compiler plumbing better landed iteratively alongside `F3D-15b`/`F3D-16` rather than blocking visual wins; `#7` (DDGI-lite) carries much higher memory/leak/complexity risk than `#6` and is only needed for fully dynamic off-screen emitters; `#12`, `#13`, `#22`, `#23`, `#27`, `#28` are clean, bounded refinements whose impact depends on `#1`/`#10`/`#11`/`#16` being live first; `#14` and `#15` shine primarily on high-light-count scenes rather than the typical 1–2-light zero-setup Three.js app; `#18`, `#19`, `#20`, `#24`, `#25`, `#29`, `#30` are mode- or domain-specific polish features (outdoor fog/clouds, void turntables, foliage/skin, glass, focal-aperture DoF, high-speed blur); `#21` (build-time bevel normals) is visually memorable on hard-surface CAD but trails `#1/#11/#6/#10/#16` on organic and soft-curved scenes.

*(Every Top 5 entry below stays strictly faithful to its single numbered idea — cross-idea pairings are called out explicitly as optional Wave 2 hooks rather than bundled into scope.)*

---

## 3. Deep Dive: The Top 5 Ideas (Ordered Best → Worst)

---

### Rank 1 — Idea #1: Live Thin-MRT Forward Output, Per-Object & Deformed Motion Vectors, and F3D-VQ v1 Defect Closure

#### Visual Rationale ("Why It Looks Like UE5 / Cycles Without User Setup")
Every real-time physical screen-space effect relies on knowing *what* a pixel is made of, *which way* it truly faces (including normal maps and smooth vertex interpolation), *how its light broke down* into direct vs. indirect vs. emissive energy, and *where that exact surface point sat last frame*. Because F3D-VQ v1's live forward rasterizer emits only a single `rgba16float` lit color texture + depth, live `studio` and `cinematic` scenes suffer five unmistakable visual artifacts simultaneously:
1. **Muddy dark sunlight & dimmed neons:** Without the light-split channel, SSGI AO multiplies *total* HDR radiance (`gpu_texture_visual_pipeline.mjs:408-418`), dirtying sunlit corners and dimming emissive accents below luminance `3.0` (`smoothstep(1.2, 3.0, luma)`).
2. **Double-darkened ambient shadows:** Contact shadows darken indirect fill instead of isolating primary direct light.
3. **Uniform plastic reflections on chalky surfaces:** Without normal/roughness/metalness MRTs, `TEX_DEPTH_NORMALS_WGSL` hallucinates faceted normals with **hardcoded `default_roughness = 0.25`** (`gpu_texture_visual_pipeline.mjs:1080`), discarding normal maps and spraying wet glossy SSR onto matte stone and cloth with zero Schlick Fresnel roughness weighting.
4. **Ghosting & smearing on every moving mesh:** Only camera-reprojection velocity (`TEX_CAMERA_VELOCITY_WGSL`) runs, so animated characters, spinning wheels, and orbiting cubes drag smeary history trails through both TSR and SSGI.
5. **Silent quality regressions from 7 live defects:** `fo_rcas` cancels itself to a no-op on LDR pixels (`weight = 0.0`), SSGI reads previous-frame velocity (and unreset zeroed/stale HDR history after resize/cuts), Catmull-Rom drops corner normalization weight, ortho/asymmetric frustums distort depth reconstruction, and routed `WebGLRenderer` apps bypass `gpu_hdr_canvas.mjs` altogether unless `_hdrFallback` activates.

Lighting up the thin-MRT path fixes *all five* simultaneously with zero scene-author configuration — turning a collection of crude screen-space overlays into a physically decoupled deferred-composite PBR pipeline.

#### Why Rank #1
It is the **unconditional foundation multiplier**. Ideas #8, #9, #10, #25, #29, and #30 all yield degraded or actively wrong output without real per-pixel normals, roughness, metalness, albedo, light-split ratios, and per-object motion vectors. Even better, ~60% of the WGSL packing and composite math is *already written* in `tools/ingest/gpu_gbuffer.mjs` and `tools/ingest/gpu_texture_visual_pipeline.mjs:316-430`, and multi-target color attachment infrastructure already exists in `tools/ingest/animation_render.mjs:1814,3092-3112` and `tools/ingest/gpu_render_target.mjs:133`.

#### Concrete Technical Architecture & Repository Seams

1. **Baseline-Legal 28 B/sample Thin-MRT Layout (`<= 32 B` WebGPU core limit):**
   - `@location(0)` `rgba16float` (8 B): Lit linear HDR scene radiance `(R, G, B, alpha)`.
   - `@location(1)` `rgba16float` (8 B): `(oct_encode(view_normal).xy, perceptual_roughness, metallic)`.
   - `@location(2)` `rgba16float` (8 B): `(linear_albedo.rgb, f3d_pack_light_split(indirect_frac, emissive_frac))`, where `5 + 5 = 10` bits sit strictly inside IEEE-754 `f16`'s exact integer domain `[0..2048]`, with rounding clamped so `i5 + e5 <= 31` (`direct_frac = max(0, 1 - ind - emi)`).
   - `@location(3)` `rg16float` (4 B): Unjittered screen-space motion vector `cur_uv - prev_uv`; cleared to `GBUFFER_MOTION_SENTINEL = (100.0, 100.0)` (exact in `f16`; near-zero velocities ~`0.001` UV retain `~9.5e-7` UV ≈ `0.002 px` step precision at 1080p, while `0.05` UV retains `~0.06 px`).
   - *Explicit MSAA correctness invariant:* Linear hardware MSAA resolve **corrupts** octahedral normals, packed `5+5` bit flags, and sentinel `(100.0, 100.0)` motion vectors across edges. Under opt-in `studio`/`cinematic` (where `preset.taa.enabled === true`), default the private offscreen HDR+MRT target in `three_renderer.mjs:773` to `sampleCount = 1` (disclosed in `renderer.info.f3d.visualPreset`; `parity` keeps `sampleCount = 4`). If an explicit caller retains `sampleCount = 4`, bind the unresolved MSAA auxiliary attachments alongside `texture_depth_multisampled_2d` in `TEX_DEPTH_LINEARIZE_MSAA_WGSL` (`gpu_texture_visual_pipeline.mjs:105`) and gather all three auxiliary channels using the *exact same winning nearest foreground sample index `s_best`* — never blending across pixels/samples.

2. **Forward Pass MRT Emission (`tools/ingest/animation_render.mjs` & `tools/ingest/gpu_hdr_canvas.mjs`):**
   - Extend `createGpuRenderTarget` (`tools/ingest/gpu_render_target.mjs`) via `inspectGpuRenderTargetColors` to allocate optional companion textures `{ normalMaterial, albedoFlags, objectMotion }` (`RENDER_ATTACHMENT | TEXTURE_BINDING`) strictly when `visualPreset` is non-parity, retired asynchronously on resize via the existing `onSubmittedWorkDone()` pattern.
   - Add an internal `emitThinMrt` shader variant key in `animation_render.mjs:463-468,739` reusing `GBUFFER_PACKING_WGSL`:
     - **Opaque & alpha-test (`OPAQUE` / `MASK`) pipelines:** output `struct FragmentMrtOut { @location(0) color, @location(1) normal_mat, @location(2) albedo_flags, @location(3) motion }`. Compute `l_dir`, `l_ind`, `l_emi` via Rec.709 luma from the direct, environment/ambient, and emissive accumulators *already computed separately* right above line 814; transform shading `normal` into right-handed view space using the `lighting.view_x/y/z` basis already present at line 548.
     - **SSR direct-light preservation fix (`gpu_texture_visual_pipeline.mjs:405`):** Attenuate SSR blend strictly against `indirect_part` (replacing specular indirect energy using Fresnel weight), leaving `direct_part` punctual sun/lamp glints and `emissive_part` un-dimmed.
     - **Translucent (`BLEND`) draws:** Execute *after* the opaque MRT composite (or in phase 1 with `writeMask: 0` on `@location(1..3)`, mirroring `animation_render.mjs:1814`), so alpha-blended particles/glass never overwrite or alpha-blend packed integer light splits or opaque normals behind them.

3. **Unjittered Per-Object & Deformed Motion Vectors (Rust-First History Tracking):**
   - Keep `curr_unjittered_vp` and `prev_unjittered_vp` alongside the jittered `clip` matrix in `three_scene.mjs:1698-1714` so static objects yield exact `(0.0, 0.0)` velocity with zero Halton oscillation.
   - Mirror `SceneState`'s `prev_world_matrices` + `has_prev_snapshot` semantics (`crates/f3d-scene/src/scene_state.rs:424-451,682-714`) onto `TransformHierarchy` (`crates/f3d-scene/src/hierarchy.rs`), tighten `propagate_transforms:630` so non-transform `world_dirty` updates (`set_local_bound`, `set_visible`) do not mark `moved_since_snapshot` unless matrix elements actually changed, replace the linear loop in `snapshot_previous_transforms:438-451` with sparse dirty-word draining (`trailing_zeros` / `w &= w - 1`), and expose a compact packed `serialize_motion_affine_pairs()` export (two 48-byte `AffineRows` records per moved slot, respecting the 48 B layout invariant — never 64 B WGSL `mat4x3`) through `crates/f3d-runtime/src/hierarchy.rs` Wasm.
   - For GPU-deformed meshes (`three_pass_deformation.mjs` / `gpu_skin_morph_compute.mjs`), double-buffer the existing output deformed vertex-position buffer (ping-pong swap per frame — zero extra skinning dispatch!) and read `@location(prev_pos)` for `prev_clip`. For topology-changing dynamic geometry (e.g., `MarchingCubes` where vertex `i` changes meaning each frame), output the `GBUFFER_MOTION_SENTINEL` `(100.0, 100.0)` so `MOTION_MERGE_TEX_WGSL` falls back cleanly to camera motion + YCoCg variance clamping.
   - Newly spawned objects initialize `prevWorld = currWorld` (zero spawn smear); queue-ordering uses immutable per-draw-slice ring buffers so mid-frame mutate-and-re-render (Red-A/Blue-B) never overwrites `prev_clip_from_local` of an earlier encoded draw.

4. **Routed `WebGLRenderer` Facade Parity of Preset Access (`tools/ingest/three_renderer.mjs:847-849,3022`):**
   - When `!resolvedVisualPreset.isParity`, admit closed `new THREE.WebGLRenderer()` routes (when not forced onto `ExactBackend` and not emitting `CustomToneMapping`) into `createGpuHdrCanvasRenderer` with linear intermediate `rgba16float` color + thin MRT instead of skipping it because `this._shaderEncodedOutput === true`.

5. **Closing the 7 Concrete F3D-VQ v1 Defects in the Same Vertical Slice:**
   - `crates/f3d-shader/src/specializer.rs:454-466`: rename microfacet `let alpha = rough * rough;` → `let rough_alpha = rough * rough;` so `return vec4<f32>(color, alpha);` emits material opacity.
   - `tools/ingest/gpu_texture_visual_pipeline.mjs:676-683`: in `fo_rcas`, compute `let peak_l = max(1.0, mx * 1.25);` and fix the clamp to `min(4.0 * mn - 4.0 * peak_l, -1e-5)`, clamping output into `[min(c, n, s, w, e), max(c, n, s, w, e)]` (matching `gpu_taa_rcas.mjs:424-434`).
   - `tools/ingest/gpu_texture_visual_pipeline.mjs:1116-1137,1207-1231`: move `camVelPipe` + `motionMergePipe` *ahead* of `ssgiPass.execute`, pass `activeVelTex` (not stale `r.camVel`), gate `prevHdrTexture` on `effectiveReset = Boolean(resetHistory) || didResize` (not `framesExecuted === 0`), and velocity-reproject `sample_uv` in `SSGI_BITMASK_HALF_RES_WGSL` (`gpu_xegtao.mjs:671`).
   - `tools/ingest/gpu_texture_visual_pipeline.mjs:507-513`: divide the 5-tap Catmull-Rom accumulation by `weight_sum`.
   - `tools/ingest/gpu_texture_visual_pipeline.mjs:1016,1038-1039`: consume `projScaleX/Y`, `projOffsetX/Y`, `orthoHalfWidth/Height` from `extractVisualCameraAndLightParams` across all passes, and default `ssgiStrength` to `preset.ao.ssgiStrength ?? 1.0`.
   - `tools/ingest/gpu_xegtao.mjs:790-799`: defer `rawTex`/`hist[0..1]` destruction on resize behind `device.queue.onSubmittedWorkDone()`, draining retired textures in `dispose()`.
   - `tools/ingest/gpu_taa_rcas.mjs:52`: negate `dy = (-2.0 * jitterPxY) / Math.max(height, 1)` to match `three_scene.mjs:1709` and `TEX_TSR_TAA_RESOLVE_WGSL:525`.

#### Honesty & Parity Contract
- Under `--visual-preset parity`: `emitThinMrt = false`, 0 companion textures allocated, `PrevTransform` snapshot skipped, `sampleCount` follows user `antialias`/`samples` verbatim, `WebGLRenderer._wantsHdr` unchanged.
- Under `studio`/`cinematic`: `renderer.info.f3d.visualPreset` explicitly records `{ isParity: false, allowParityBenchmarkClaim: false, mrtActive: true, sampleCount }`.

#### Structural Performance & Memory Budget *(Estimates / Targets — Not Measured)*
- **Additional MRT VRAM (at `sampleCount = 1`, `20 B/px` beyond existing 8 B/px `rgba16float` HDR):**
  - `1280×720`: `~18.4 MB`
  - `1920×1080`: `~41.5 MB`
  - `2560×1440`: `~73.7 MB`
  - *(Note: when paired with `sampleCount = 1` instead of 4× MSAA `rgba16float` + `depth24plus` [`(8 + 4) × 4 = 48 B/px`], total forward attachment footprint actually drops from **48 B/px → 32 B/px** incl. depth — a ~33% reduction vs. 4× MSAA!)*
- **Saved pass cost:** Eliminates `TEX_DEPTH_NORMALS_WGSL` entirely (`-1` full-screen pass, `-8 B/px` `synthNormals` texture: `-16.6 MB` at 1080p → **net VRAM delta `+24.9 MB` at 1080p**).
- **Per-frame GPU overhead target:** `+0.15–0.30 ms` extra forward export write bandwidth + `motionMergePipe` (`~0.04 ms`) minus `TEX_DEPTH_NORMALS_WGSL` (`~0.08 ms`) = **net `+0.11–0.26 ms` at 1080p** on M5-class unified memory (target `<0.45 ms` on iPhone 17 Pro Max). Moving-object CPU tracking: sparse `O(moved)` dirty-word drain in Wasm (`<0.02 ms` for 200 moved meshes in a 10k-node scene).

#### Failure Modes & Mitigations
- **Chromatic opposing direct vs. indirect lights** (e.g., pure red sun + pure blue sky): scalar luminance `light_split` slightly cross-tints AO modulation because a single scalar cannot represent orthogonal spectra. *Mitigation:* acceptable inside the 32 B baseline cap (far superior to unsplit darkening); record as a documented non-parity trade-off and gate optional full-RGB `indirect_rgb` (`+8 B/px`) behind runtime probing of `device.limits.maxColorAttachmentBytesPerSample >= 40`.
- **Custom `ShaderMaterial` / Naga-lowered ESSL programs lacking MRT outputs:** Pipelines compiled for `@location(0)` alone cannot attach directly to a 4-color render pass. *Mitigation:* automatically split custom-program draws onto the single-attachment `@location(0)` view (`loadOp: 'load'`) after the standard MRT sub-pass (leaving default sentinel motion/fallback flags untouched, zero WebGPU pipeline validation mismatch, zero feature refusal).
- **Double-calling `render()` inside one JS frame** (e.g., reflection `CubeCamera` render target then main canvas): must not overwrite main-camera `prevWorldMatrix` or bind main thin-MRT attachments to offscreen user `WebGLRenderTarget`s. *Mitigation:* scope thin-MRT allocation strictly to the canvas HDR owner (`destination === owner`) and advance `snapshot_previous_transforms()` strictly once per presented main canvas frame.
- **Unrecoverable attachment budget pressure on constrained mobile devices:** `createGpuRenderTarget` checks `maxBytes` atomically before releasing the previous target; on budget refusal or `maxColorAttachments < 4`, fail closed to disclosed single-attachment forward fallback rather than silently crashing or corrupting state.

#### Verification Plan
1. Rust unit tests: `f3d-shader` lit opacity regression (`alpha == base_color.a`, never `rough * rough`); `f3d-scene` sparse motion-history drain + `set_local_bound`/`set_visible` non-movement regression + 48 B `AffineRows` layout round-trip.
2. Dual-browser live WebGPU real-3D-scene test (Chrome 159 + Safari 27.0.1) via `WebGPURenderer` and routed `WebGLRenderer`: (a) neon emissive cube inside dark alcove keeps exact emissive radiance under AO; (b) `roughness = 0.9` matte floor next to `roughness = 0.05` mirror cube exhibits strong Fresnel separation; (c) horizontally translating rigid box and rotating skinned mesh produce zero stale ghost pixels after 4 frames; (d) `fo_rcas` strictly increases edge contrast on an LDR step chart without exceeding local `[min, max]`; (e) orthographic camera + `setViewOffset` produce exact zero velocity when stationary; (f) `didResize` produces 0 WebGPU validation errors and resets SSGI history cleanly; (g) `--visual-preset parity` remains `0` pixel diff against the untouched baseline.

#### Confidence Assessment
**Very High (~93%).** Every single piece addresses a concrete, directly inspected gap or verified bug using baseline WebGPU 1.0 features and existing repository seams; zero speculative algorithms or research risk.

---

### Rank 2 — Idea #11: Compiler-Partitioned 3-Cascade Texel-Snapped Auto-CSM with Split Static/Dynamic Shadow Caching & Temporal IGN PCSS

#### Visual Rationale ("Why It Looks Like UE5 / Cycles Without User Setup")
Nothing betrays a vanilla Three.js scene faster than its default single orthographic directional shadow map: stretch a `1024×1024` frustum across a 100-meter courtyard and every character shadow becomes chunky 10 cm Lego staircases that visibly boil and swim whenever the camera pans, with uniform artificial blur whether a shadow touches a shoe sole or stretches 8 meters from a roof eaves. Worse, configuring Three.js's `CSMShadowNode` manually requires picking split lambdas, tuning bias per cascade, resizing atlases, and wiring custom material hooks — which most authors skip.

Turning on automatic 3-cascade PSSM fitting with **orthographic contact-hardening temporal IGN PCSS** under `studio`/`cinematic` delivers three signature Unreal Engine 5 cues immediately on any ordinary `new THREE.DirectionalLight()` with `castShadow = true`:
1. **High texel density up close, broad horizon reach** — cascade 0 tightly hugs the camera (`~0.1–8 m`), cascade 1 spans midrange (`~8–32 m`), cascade 2 covers the backdrop (`~32–120 m`).
2. **Rock-steady edges during camera motion** — rotation-invariant quantized bounding spheres + per-tile integer texel snapping eliminate shadow edge crawl completely.
3. **True contact-hardening softness** — sharp dark anchors at the exact point of surface contact melting smoothly into wide silky penumbras farther from the occluder, with 6+8-tap golden-angle Vogel disks rotated per frame via IGN and resolved seamlessly by TAA/TSR.

#### Why Rank #2
Shadows govern perceived depth, scale, and lighting drama right after material/indirect separation. Two major assets — `computeAutoCsmCascades` (`tools/ingest/three_shadows.mjs:29-149`) and `projectedCsm3PcssWgsl` (`tools/ingest/animation_shadow_receiver.mjs:16-106`) — are *already authored* (just unwired and carrying four easily fixed bugs!). Critically, pairing auto-CSM with **FrankenThreeD's compiler static-immutability analysis and `f3d-scene`'s `static_nodes` bitset** converts a naive 3× caster-draw slowdown into a **dramatic shadow-pass speedup** on typical scenes where 80–99% of geometry (terrain, walls, props, trees) stays still.

#### Concrete Technical Architecture & Repository Seams

1. **Fixing the 4 Real Bugs in the Unwired CSM3 + PCSS Code:**
   - **Uniform size (`tools/ingest/animation_shadow_receiver.mjs:7`):** Update `CSM3_SHADOW_UNIFORM_BYTES` from `288` → **`320`** (matching `3×64 + 6×16 + 16 + 16 = 320 B`) and mirror the layout in a Rust `#[repr(C)]` struct validated by Naga in `crates/f3d-shader/tests/layout_naga_validation.rs`.
   - **Seamless overlapping cascade cross-fade (`tools/ingest/three_shadows.mjs:89-90,139` & `tools/ingest/animation_shadow_receiver.mjs:88-104`):** Extend each cascade's fitted frustum slice `zFar_eff = zFar + 0.1 * (zFar - zNear)` (so `cascade_i` actually *overlaps* `cascade_{i+1}` across `[zFar, zFar_eff]`), store `cascade_i = vec4(zNear, zFar, fadeStart, worldRadius)`, pick the tightest matching cascade `c` in `csm3_projected_shadow`, and only when `view_depth > cascade_c.z` evaluate the adjacent neighbor `c + 1` (blending `mix(s_c, s_{c+1}, smoothstep(fadeStart_c, zFar_c, view_depth))`, and fading only the outermost `cascade_2` toward `1.0`). Zero bright unshadowed stripes AND ≤1 cascade sampled on ~85% of pixels (2 only inside the narrow 10% transition band — instead of testing all 3!).
   - **Physically accurate orthographic penumbra sizing (`tools/ingest/animation_shadow_receiver.mjs:54-75`):** Replace the perspective divisor `/ max(avg_blocker, 0.02)` with an orthographic world-space distance conversion (`recv_world = max(reference - avg_blocker, 0.0) * zDepth_c`, where `search_texels = light_size_world / texel_world_size_c` derived from `cascade_c.w`!). Penumbra width in world meters now stays identical right across every cascade seam.
   - **World-space light & accurate camera extraction (`tools/ingest/three_shadows.mjs:55-56,73-81`):** Read directional light & target world positions from `matrixWorld.elements[12..14]` (fallback to local only if absent), normalize orthonormal basis columns of `viewCamera.matrixWorld`, support `viewCamera.getEffectiveFOV()` (honoring `camera.zoom`), and handle `OrthographicCamera` frustum corners cleanly.

2. **Dual-Layer Split Static / Dynamic 2×2 Cascade Atlas (`tools/ingest/three_shadows.mjs` & `animation_shadow.mjs`):**
   - Replace `buildStaticShadowSignature`'s O(N) whole-list JS array comparison (`three_shadows.mjs:256-276`, where 1 moving pebble invalidates every static building!) with two companion `depth32float` 2×2 atlas textures (default `2048×2048` → three `1024×1024` tiles; mobile cap `1536×1536` or `2048×2048` inside `maxBytes`; 4th quadrant reserved for optional spot/point tile or unallocated if switching to a `3`-layer `texture_depth_2d_array` of `1024×1024×3` — wait: **`texture_depth_2d_array` with 3 layers wastes 0% quadrant pixels** [saving 25% VRAM vs. a 2×2 atlas: `12.6 MB` vs. `16.8 MB` per copy] and gives hardware clamp-to-edge border isolation with zero cross-tile Vogel-tap bleed!).
   - Partition shadow casters into `staticDraws` and `dynamicDraws`:
     - **Compile-time path (`f3d-compiler::island_analysis`):** Any mesh whose transform has zero reachable `PropertyWriteRecord`s, zero skinning/morph deformers, zero vertex displacement, and static `visible`/`castShadow` flags is tagged `static` with a cheap runtime revocation guard bit (flips the mesh to `dynamic` if opaque JS ever mutates `position`/`matrix` via barrier).
     - **General-WebGPU runtime fallback (`three_scene.mjs` / `f3d-scene::SceneState`):** Promote any caster unchanged for `>= 8` consecutive frames into `staticDraws` tracked by `SceneState::set_static(handle, true)` (using `f3d-scene`'s existing bitset + adding a `[bool; 3]` per-cascade dirty mask and separate `any_static_shadow_dirty_cascade(c)` query); any subsequent edit immediately sets the dirty bit and demotes that slot to `dynamic` for fast response.
   - **Guard-band hysteresis recentering:** Inflate the fitted bounding-sphere radius of cascades `1` and `2` by `1.25×` (keeping cascade `0` tight at `1.05×` for peak near-field crispness) and re-anchor each cascade's cached static light frustum only when (a) the current camera slice exits the cached sphere, (b) `sunDirection` changes by `> 1e-4`, or (c) `static_shadow_dirty[c]` fires (or `shadow.needsUpdate === true`).
   - **Per-frame update per cascade `c in 0..3`:**
     - If static cache dirty: clear `staticAtlas[c]` to `1.0`, rasterize `staticDraws` (frustum-culled against cascade `c` via `SceneBvh` / bounding spheres), clear `static_shadow_dirty[c]`.
     - If `dynamicDraws` for cascade `c` is empty: sample `staticAtlas[c]` **directly** — **0 shadow copy, 0 shadow draws!**
     - If `dynamicDraws` for cascade `c` is non-empty: `encoder.copyTextureToTexture(staticAtlas[c], workingAtlas[c], [tileW, tileH, 1])` and open one depth pass with `depthLoadOp: 'load'` rendering **only** `dynamicDraws`!
   - **Shadow-normal bias scaling per cascade:** Scale `normalBias` proportionally to `texel_world_size_c` (`2.0 * radius_c / tileW`) so cascade 0 stays razor-tight at feet without cascade 2 breaking into shadow acne on shallow roofs.

3. **Live Plumbing (`three_renderer.mjs`, `three_scene.mjs`, `animation_render.mjs`):**
   - Forward `cascades: resolvedVisualPreset.shadows.cascades`, `cascadeLambda`, `lightSize`, `temporalPcss`, `texelSnap`, and `staticCache` from `three_renderer.mjs:352-358` into `three_scene.mjs:1531` and `createGpuThreeShadow`.
   - Extend `inspectThreeShadow` (`three_shadows.mjs:200`) to accept ordinary `DirectionalLight` under the opt-in `autoCsm: 3` profile (preserving the single-viewport check when `autoCsm` is off, and preserving `SpotLight` / `SunLight` parity paths untouched).
   - Advance `csm3_info.texel.z = frameIndex % 64` per presented frame, writing into a per-render uniform ring slice (`AGENTS.md` queue-ordering invariant).

#### Honesty & Parity Contract
- Under `--visual-preset parity`: `autoCsm` is off; 1 shadow map (or authored r186 2-cascade `SunLight`), untouched source `shadow.radius`/`bias`/`camera`, static parity filter, zero `staticAtlas` allocation.
- Under `studio`/`cinematic`: source `light.shadow.camera`, `light.shadow.mapSize`, and `light.shadow.matrix` are never mutated; diagnostics expose `renderer.info.f3d.shadows = { mode: 'auto-csm3-temporal-pcss', staticDraws, dynamicDraws, staticCascadeHits, staticCascadeRebuilds }`.

#### Structural Performance & Memory Budget *(Estimates / Targets — Not Measured)*
- **VRAM (`texture_depth_2d_array`, `1024×1024×3`, `depth32float` = 4 B/texel):**
  - `staticAtlas`: `12.58 MB`; `workingAtlas` (lazily allocated *only* once a cascade actually contains a dynamic caster!): `12.58 MB` → **`12.58 MB` static-only / `25.17 MB` mixed** (mobile tier `768×768×3`: `7.08 MB` / `14.16 MB`).
- **Per-frame GPU cost target (at 1080p, 4,000-object scene with 50 dynamic casters, e.g., H4-style workload):**
  - Static orbit/walk frame (cascades 1 & 2 hitting guard-band static cache, cascade 0 recentering every ~4–8 frames): `copyTextureToTexture` `1024×1024×4 B` ≈ `0.02 ms` per dynamic-touched layer + 50 dynamic depth-only draws ≈ **`0.10–0.22 ms`** (vs. rasterizing `3 × 4,000 = 12,000` draws every frame).
  - Receiver fragment evaluation: `6` `textureLoad` + `8` hardware `textureSampleCompareLevel` = **14 taps** per lit pixel (down from **28 taps** in v1's live static PCSS at `animation_shadow_receiver.mjs:176-198`!) → **`~0.20–0.38 ms` at 1080p** on M5-class hardware (target `<0.65 ms` on iPhone 17 Pro Max).

#### Failure Modes & Mitigations
- **Temporal PCSS speckle when TAA is disabled or on freshly disoccluded pixels:** Rotating 6+8 Vogel taps looks grainy in a single raw frame. *Mitigation:* `studio`/`cinematic` always couple `temporalPcss` with `preset.taa.enabled === true`; if a caller disables TAA explicitly or on `resetHistory` frames, fall back to deterministic `frameIndex = 0` static rotation (or 12+16 taps on capture frames).
- **Alpha-tested foliage swaying in wind misclassified as static:** Vertex-shader wind displacement leaves CPU `matrixWorld` untouched. *Mitigation:* `f3d-compiler` never classifies materials with custom vertex displacement, `onBeforeCompile`, skinning, or morph targets as static shadow casters — they remain strictly in `dynamicDraws`.
- **Tall casters behind the camera frustum clipped out of light near plane:** `zPullback = Math.max(radius * 3.0, 40.0)` can still miss skyscrapers in kilometer-scale scenes. *Mitigation:* clamp `zPullback` to cover the projected scene caster `world_bounds` maximum along `-lightDir` (available directly from `SceneState`) while keeping `zDepth` as tight as possible to preserve `depth32float` precision.
- **Guard-band inflation softening cascade 1/2 texel resolution slightly (`1.25×` radius = 20% wider texels):** Only applied to cascades 1 & 2 (mid/far range); cascade 0 stays at `1.05×` so foreground contact detail remains crisp, and static camera frames shrink seamlessly with no rebuild cost.

#### Verification Plan
1. Naga WGSL layout validation asserting Rust `Csm3ShadowUniforms` size equals `320` bytes and matches `animation_shadow_receiver.mjs:18-30` field offsets verbatim.
2. JS unit tests for `computeAutoCsmCascades`: parented/rotated `DirectionalLight`, zoomed `PerspectiveCamera`, `OrthographicCamera`, consecutive-cascade overlap `>= 0.1 * span`, and quantized radius stability under pure camera yaw/pitch rotation (zero breathing).
3. Dual-browser live WebGPU test (Chrome 159 + Safari 27.0.1) rendering a ground plane + vertical pillar spanning cascades 0→1→2 + 1 moving sphere over 10 static boxes: (a) 0 validation errors binding `320 B` uniform; (b) zero unshadowed bright seam across `cascade_0→1` and `cascade_1→2` transition pixels; (c) strictly narrower penumbra width at pillar base (`z ≈ 0.2 m`) than pillar tip (`z ≈ 5 m`); (d) consistent world-space penumbra width straddling the `cascade_0/1` boundary; (e) moving only the dynamic sphere produces `staticCascadeRebuilds == 0` and `staticCascadeHits > 0` while updating the sphere's shadow accurately; (f) mutating a previously static box immediately invalidates and updates its shadow on that exact frame.

#### Confidence Assessment
**High (~89%).** Texel-snapped PSSM CSM, dual static/dynamic atlas copies, and temporal Vogel PCSS are battle-tested UE4/UE5 staples, `texture_depth_2d_array` is core WebGPU, and the main complexity (guard-band invalidation and caster classification) maps directly onto existing `f3d-compiler` and `f3d-scene` primitives.

---

### Rank 3 — Idea #6: Build-Time Safe-Rust Static Multi-Bounce GI & Directional Bent-Normal Baking via `f3d-scene::TriangleBvh`

#### Visual Rationale ("Why It Looks Like UE5 / Cycles Without User Setup")
Screen-space global illumination (`SSGI_BITMASK_HALF_RES_WGSL`) hits an inescapable wall of physics: **it cannot bounce light from pixels that are not on screen.** Turn slightly away from a bright sunlit red wall, step under an arched ceiling, look inside a car cabin, or orbit behind a textured pillar, and screen-space color bleed vanishes abruptly while enclosed alcoves collapse to flat, lifeless ambient gray. Real Unreal Engine 5 (Lumen) and Blender Cycles renders feel extraordinarily *tangible* and *solid* specifically because indirect diffuse bounce, warm/cool color transfer between neighboring surfaces, deep multi-bounce contact occlusion, and directional ambient sky visibility are **view-independent, temporally rock-solid, zero-noise, and omnidirectional**.

FrankenThreeD holds an unfair architectural advantage that no pure-runtime JS Three.js library or drop-in post-processing package possesses: **it already compiles the closed application and its embedded `.glb`/`.gltf` assets offline in native Rust, AND it already owns a verified, bit-accurate, binned-SAH `SceneBvh` + `TriangleBvh` raycaster in `crates/f3d-scene/src/bvh.rs` (`880` lines)!** At build time, FrankenThreeD can deterministically trace 2-bounce cosine-weighted indirect rays across compiler-proved static scene geometry — automatically delivering calm, silky, noise-free Cycles-style light transport and directional bent normals with **zero** manual Blender lightmap baking, **zero** artist UV-lighting workflow, and virtually **zero** runtime GPU cost.

#### Why Rank #3
It delivers the largest *qualitative leap beyond ordinary WebGPU engines* — the difference between "nice Three.js with SSAO" and "wait, is this path-traced?" — while playing directly to FrankenThreeD's Rust compiler identity (100% `#![forbid(unsafe_code)]` Rust inside `f3d-scene`'s massive `18,152`-line headroom, **0** added JS engine complexity, **0** new crate dependencies, **0** runtime raytracer Wasm bytes, and `100%` cached across unrelated color/code edits via `f3d-compiler::BuildUnitCache`). It ranks #3 rather than #1 or #2 because its benefit applies specifically to **compiler-closed static geometry** (procedural-every-frame scenes like H2 `MarchingCubes` or dynamically fetched user drops bypass the bake and rely on live SSGI + `#1`/`#11`/`#16`).

#### Concrete Technical Architecture & Repository Seams

1. **Crate Placement (Strict Dependency-Direction Compliance — Zero New Crates):**
   - `crates/f3d-scene/src/static_gi_bake.rs` (`#![forbid(unsafe_code)]`, `no_std + alloc`, build-invoked via `f3d-cli`; `~1,000–1,400` lines): consumes `SceneBvh` + `TriangleBvh` + `TrianglePrim` (`crates/f3d-scene/src/bvh.rs`) directly without modifying dependency edges (`core/math <- scene`).
   - `crates/f3d-assets/src/gi_pack.rs` (`~200` lines): versioned `F3GI` v1 binary container encoder/checked decoder (magic, schema version, content hash, per-mesh storage mode `AtlasUv1` vs. `VertexStream`, safe bounds checks, zero unchecked casts).
   - `crates/f3d-compiler/src/island_analysis.rs` + `build_cache.rs`: marks static opaque mesh clusters eligible for baking (using the same immutability check as Idea #11) and keys each bake unit on `(static_geometry_hashes, world_transforms, material_albedo_emissive_hashes, light_hashes, visual_preset)` under `BuildUnitKind::PreprocessedAsset` so camera/UI/script edits hit **100%** cache!
   - `crates/f3d-cli`: invokes the baker during `f3d build --visual-preset studio|cinematic` (with configurable ray budget flag `--gi-bake-samples`, default `64` for `studio`, `128` for `cinematic`, plus deterministic hard timeout/texel ceiling so builds stay snappy). **Zero** baker code links into `f3d-runtime --features browser` (only the ~80-line checked reader when `F3GI` payload is present).

2. **Two Strictly Separated Physical Channels (Obeying Plan §4.8 Partial-Evaluation Honesty):**
   - **Channel A — Unbound-Light-Safe Geometry Transfer (always valid while static geometry stays rigid, even under moving suns or toggled lamps!):**
     - `multi_bounce_ao` (`unorm8`): cosine-weighted hemisphere visibility boosted via Jimenez's analytical albedo inter-reflection polynomial (or directly traced through 2 albedo-attenuated hits for true colored multi-bounce energy!).
     - `sky_exposure` (`unorm8`): fraction of 1- and 2-bounce rays escaping the static hull toward the upper hemisphere (drastically reduces indoor sky leaking when paired with Idea #16's sun-locked PMREM IBL!).
     - `bent_normal_local` (`snorm8×2`, Cigolle octahedral encoding in object space): normalized mean direction of unoccluded incoming rays; rotated to view/world space at runtime to steer diffuse IBL sampling and drive Lagarde-de-Rousiers specular occlusion `clamp((N·V + ao)^exp2(-16*r - 1) - 1 + ao, 0, 1)` cleanly inside cavities.
     - Packed footprint: **4 bytes/sample** (`rgba8unorm`!).
   - **Channel B — Guard-Protected 2-Bounce Directional L1 SH Irradiance (admitted *only* when static directional/punctual light parameters & static emissives are statically closed at build time, attached to a non-trapping runtime guard!):**
     - Pass 1 evaluates direct lighting (hard/soft directional sun cone + static emissive triangles + static punctual lights with BVH shadow rays) at cached surfel hits; Pass 2 gathers 2nd-bounce cosine-weighted radiance across stratified R2/Sobol hemisphere samples, accumulating **L1 Spherical Harmonics** (`L_00`, `L_1-1`, `L_10`, `L_11` in linear RGB — encoding both bounced ambient color *and* dominant incoming bounce direction so normal-mapped bricks, tiles, and reliefs retain sculpted grazing shading under indirect light, unlike flat L0 lightmaps!).
     - Compact encoding: `L_00` in `rgba16float` (`.rgb` = DC irradiance, `.a` = `sky_exposure`), normalized `L_1` chrominance-weighted direction vector + chromatic luminance ratios in a second `rgba16float` (total **16 B/texel** for Channels A+B combined in dual `rgba16float` atlas pages, or **20 B/vertex** for vertex-stream meshes; compressed cleanly by gzip/Brotli inside standalone HTML).
     - Runtime guard: if user JS mutates a baked light's position/direction/color/intensity or toggles visibility of a baked static occluder/emissive at runtime, the 1-bit `gi_irradiance_valid` guard flips off cleanly in O(1) — instantly keeping **Channel A** (bent normal + AO + sky transfer) active while raising live SSGI weight to `1.0`, never displaying frozen wrong-color ghost bounce!

3. **Zero-FFI Parameterization Rule (No C++ `xatlas` Dependency):**
   - Inspect each static mesh at build time:
     1. **Valid non-overlapping `TEXCOORD_1` (`uv1`)** (verified deterministically in Rust via a fast grid triangle-overlap raster test and `[0, 1]` margin check — common across architectural & exported glTF 2.0 scenes!): allocate an area-weighted square tile inside a capped shared atlas (default max `1024×1024` across the scene; `512×512` for standalone HTML budget mode), apply 4-pixel conservative edge gutter dilation (eliminating black bilinear mip seams), and run a lightweight bilateral cross-normal denoiser in texture space so `64–128` SPP reads like `1,024+` SPP!
     2. **Sufficiently tessellated mesh lacking valid `uv1`** (median edge length `<= 0.08 × scene_radius`, e.g., statues, scanned props, vehicles): bake directly per split-normal vertex with centroid normal-offset ray origin (`p + n * 1e-4 * max(1, |p|)` using Wachter & Binder 2019 floating-point self-intersection avoidance).
     3. **Very coarse low-poly mesh lacking valid `uv1`** (e.g., a 2-triangle room floor or wall): conservatively mark `ScreenSpaceOnly` for Channel B (avoiding ugly bilinear vertex-color smear across huge walls) *or* emit a trivial per-quad orthogonal box-projected internal bake UV (`uv_bake`) strictly for GPU rendering when the mesh is planar-axis-aligned with `<= 64` triangles — zero general seam-unwrapper needed!

4. **Runtime Composition (Zero Double-Darkening with Live SSGI):**
   - Multiply environment diffuse IBL by baked `sky_exposure`, steer its lookup vector toward the baked `bent_normal`, combine live half-res SSGI AO via `min(baked_ao, ssgi_ao)` (never `baked_ao * ssgi_ao`, which crushes corners pitch-black!), apply Lagarde specular occlusion using the combined AO to indirect specular IBL, and add guarded Channel B L1 SH indirect diffuse irradiance weighted by `(1 - ssgi_horizon_coverage)` so near-field dynamic screen-space SSGI cleanly *replaces* the occluded angular fraction of baked static bounce instead of double-counting energy!

#### Honesty & Parity Contract
- Under `--visual-preset parity`: baker does not execute, 0 `F3GI` bytes emitted into the package, 0 shaders altered.
- Untouched source `.glb` vertex buffers remain authoritative for CPU reads and export round-trips (`AGENTS.md` loader/exporter round-trip rule).
- Build report (`.f3d-report.json`) explicitly records `static_gi_bake: { enabled, meshes_atlas, meshes_vertex, meshes_screen_space_only, samples_per_element, payload_bytes, bake_duration_ms, irradiance_guard_attached, is_parity: false }`.

#### Structural Performance & Memory Budget *(Estimates / Targets — Not Measured)*
- **Build-time cost (offline native Rust on Apple M5-class CPU):** `512×512` atlas (~180k valid occupied texels) × `64` SPP × `2` bounces ≈ `23M` BVH rays. At typical scalar binned-SAH Rust throughput of `~15–40M` rays/s across native build-time cores (note: `f3d-cli` is native build-time only, zero Rayon in the browser execution core!), structural estimate **`~0.8–2.5 s`** cold build (and **`0 ms`** on incremental rebuilds via `BuildUnitCache`!).
- **Bundle / VRAM payload:** Single `512×512` atlas (Channel A `rgba8unorm` `1.0 MB` + Channel B dual `rgba16float` `4.0 MB` raw; typically `~0.6–1.4 MB` smooth float delta/gzipped); `1024×1024` networked cap (`4 MB` A + `16 MB` B raw). Vertex-only hero scene (50k static vertices): `200 KB` Channel A / `1.0 MB` Channels A+B.
- **Runtime GPU cost at 1080p:** 1–3 hardware-cached texture fetches (or interpolated vertex attributes) + ~12 ALU ops for L1 SH evaluation = **`~0.04–0.09 ms`** on M5-class GPU (target `<0.15 ms` on iPhone 17 Pro Max). **Near-zero marginal frame cost for genuine 2-bounce path-traced GI.**

#### Failure Modes & Mitigations
- **Dark shadow leaks along back-facing / thin single-sided wall intersections:** Offset ray origins strictly along geometric face normal (never interpolated shading normal, preventing grazing shadow-terminator self-hits) and discard backface hits within `2 × texel_world_size` via median validity weighting.
- **Coarse-mesh vertex ringing / fireflies from tiny ultra-bright emissive triangles:** Clamp indirect bounce sample radiance softly (e.g., luminance knee at `10.0` per Cycles' `sample_clamp_indirect = 10.0` default!) and exclude meshes exceeding the edge-length threshold from vertex-only Channel B.
- **Large standalone HTML bundle inflation:** Enforce an explicit `ClosureLimits`-aligned byte cap (`max_gi_bake_bytes`, default `2 MiB` packed in standalone HTML mode, auto-stepping atlas tier `512 → 256` or falling back to Channel A `4 B/sample` geometry-transfer only before ever failing a build).
- **Dynamic scenes where no static scene graph is readable offline** (e.g., runtime-assembled JS scene fetched from an external API, or `MarchingCubes`): baker cleanly emits `0` baked meshes (`meshes_screen_space_only = all`) with an explicit optimization notice in `.f3d-report.json` — zero errors, seamless fallback to live SSGI + `#1`/`#16`. *(Longer term, a minimal per-GLB-asset Channel A local-AO/bent-normal bake still enriches dynamically placed props!)*

#### Verification Plan
1. Rust deterministic unit tests (`crates/f3d-scene`): (a) identical inputs yield byte-identical `F3GI` SHA/FNV-1a64 hashes across repeated runs; (b) unit white furnace sphere enclosure conserves energy monotonically and converges within tolerance of analytical diffuse radiosity `rho / (1 - rho)` for 2 bounces; (c) Cornell box white floor/back wall adjacent to bright red left wall (`albedo = [0.85, 0.05, 0.05]`) produces strong `R >> G, B` L1 irradiance with dominant SH `L_1` direction pointing strictly `-X`; (d) flat open plane yields `multi_bounce_ao ≈ 1.0`, `sky_exposure ≈ 1.0`, `bent_normal ≈ (0, 1, 0)`; (e) overlapping `uv1` detection rejects stacked UVs cleanly.
2. `f3d-compiler` cache & guard tests: editing camera/UI hits 100% cache on the `PreprocessedAsset` GI unit; toggling `parity → studio` misses cleanly; runtime light mutation triggers `gi_irradiance_valid = false` while keeping Channel A intact.
3. Live dual-browser WebGPU Cornell-box test rotated *away* from the red wall (so the red wall is completely off-screen outside the frustum!): baked `studio`/`cinematic` still exhibits accurate warm red indirect bounce on the visible white floor, and un-baked `parity` stays untouched.

#### Confidence Assessment
**Medium-High (~78%).** The math and raytracing core are rock-solid (`TriangleBvh` is already battle-tested against brute force across 200 random scenes with coincident-tie & NaN hardening), and offline execution guarantees ultra-high runtime FPS. Confidence is calibrated below Ranks 1–2 solely because real-world Three.js apps vary widely in how much static scene layout (transforms + lights) can be extracted statically from JS entry graphs before `F3D-12b` matures (vs. individual `.glb` assets, where local self-AO + bent normals can *always* be baked cleanly right away!).

---

### Rank 4 — Idea #10: Shared Texture-Native SPD Multi-Mip HDR Radiance Pyramid & Roughness-Coned Glossy SSR

#### Visual Rationale ("Why It Looks Like UE5 / Cycles Without User Setup")
Once Rank 1 activates real per-pixel `roughness` and `metallic` maps, an immediate visual defect jumps off the screen in `tools/ingest/gpu_hiz_ssr.mjs:634`: `HIZ_SSR_HALF_RES_TEX_WGSL` reads **`textureSampleLevel(scene_color, linear_sampler, hit_uv, 0.0)`** — completely sharp, unfiltered full-resolution radiance — no matter how rough the material is or how far away the reflected object sits. In real physics (and Blender Cycles / Unreal Lumen Reflections), a brushed-aluminum countertop (`roughness = 0.28`), satin oak parquet floor (`roughness = 0.38`), or damp asphalt road (`roughness = 0.45`) produces **elongated, creamy contact-hardening reflections**: razor-sharp inches away from a touching cup or tire, rapidly melting into soft luminous color streaks two meters back. Sampling sharp mip-0 with a 1-SPP jittered GGX VNDF ray instead turns every glossy surface between `roughness = 0.15` and `0.65` into distracting, sparkling mirror confetti — and single-frame `scene_color` feedback also drops second-bounce glossy inter-reflections.

Building a **7-level (`mip0..mip6`) Karis-weighted prefiltered HDR radiance pyramid** in two single-pass compute downsamples — and selecting the hardware trilinear mip level dynamically from the GGX specular cone footprint at each SSR hit point — transforms glossy materials across the entire roughness spectrum from harsh noisy CG into rich, effortless photorealism, **with zero user setup**.

#### Why Rank #4
Rough/glossy dielectric and metallic reflections (`roughness 0.10–0.65`) cover the majority of visually iconic surfaces in real 3D scenes (floors, tabletops, cars, plastics, armor, ceramics, wet stone). Unlike heavy multi-ray SSR or full denoiser rewrites, specular cone tracing leverages **free fixed-function GPU trilinear texture filtering** — solving both noise *and* realistic distance-dependent reflection blur in a single fetch. Better still, the exact same 7-level Karis-suppressed `rgba16float` pyramid pays for itself twice over as the direct drop-in input for Dual-Kawase bloom downsampling (Idea #28) and roughness-blurred physical glass refraction (Idea #25).

#### Concrete Technical Architecture & Repository Seams

1. **Single Multi-Mip `rgba16float` Radiance Pyramid (100% Core WebGPU 1.0):**
   - Allocate one `hdrPyramid` texture (`width = inW, height = inH, mipLevelCount = min(7, 1 + floor(log2(max(inW, inH))))`, format `'rgba16float'`, usage `TEXTURE_BINDING | STORAGE_BINDING | COPY_DST | COPY_SRC`). Core WebGPU guarantees `rgba16float` is storage-writable and linearly/trilinearly filterable on both Chrome Dawn Metal-3 and Safari WebKit Metal without optional extensions.
   - Populate `mip0` from the **previous frame's** resolved HDR buffer (`prevHistoryTex`, already un-tonemapped linear HDR — copy or downsample directly from `prevHistoryTex` as read-only input into `mip1..mip4`, falling back to `colorTexture` on `effectiveReset = resetHistory || didResize` so frame 0 / post-cut frames never reflect pitch black!). Using `prevHistoryTex` also yields natural, energy-bounded multi-bounce reflections (mirror inside mirror, colored SSGI bounce reflected in chrome).
   - **Dispatch 1 (`SPD_HDR_KARIS_PYRAMID_WGSL`, in `tools/ingest/gpu_hiz_ssr.mjs`):** Mirror the proven `var<workgroup>` tile pattern of `SPD_HIZ_DEPTH_PYRAMID_WGSL` (`gpu_hiz_ssr.mjs:312-416`, binding exactly **4** single-mip write-only storage views `mip1..mip4` ≤ WebGPU's 4-storage-texture baseline!).
     - `mip0 → mip1`: compute **Karis inverse-luma weighted** reduction (`w = 1 / (1 + max(luma(c), 0.0))` over the `2×2` core plus NPOT odd-border guard + 4 diagonal hardware-bilinear tent taps via `linearSampler`) so a single 500-nit HDR specular glint cannot detonate into giant flickering shimmering rectangles at `mip4–mip6`!
     - `mip1 → mip2 → mip3 → mip4`: reduce inside `var<workgroup> tile1[64]`, `tile2[16]`, `tile3[4]` (optionally following with a tiny symmetric 5-tap bilinear Kawase blur weight when reading via hardware filtering on `mip4 → mip5..6` so rough highlights form smooth round lobes instead of blocky axis-aligned squares).
   - **Dispatch 2:** Reuse the same kernel (non-Karis linear mode, avoiding double energy darkening on higher mips!) reading `mip4` and writing `mip5..mip6` (at 1080p: `120×67 → 60×33 → 30×16`, just `8×5 = 40` workgroups!).
   - Separate texture usage scopes per mip (`mip0` read, `mip1..4` write; then `mip4` read, `mip5..6` write; then `mip0..6` trilinear sampled read), matching `crates/f3d-graph/src/resource.rs`'s `SubresourceRange`.

2. **GGX Specular Cone Footprint & Hi-Z Raymarch Hardening (`HIZ_SSR_HALF_RES_TEX_WGSL`, `tools/ingest/gpu_hiz_ssr.mjs:423-637`):**
   - Bind `hdrPyramid` with a cached **trilinear** clamp-to-edge `GPUSampler` (`magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear'`) plus `activeVelTex` (already computed ahead of SSR once Rank 1 reorders Step 8!).
   - **Tighten coarse GGX lobe sampling bias (`lobe_bias = 0.70` on `u1`)** so half-res stochastic rays concentrate inside the bright specular energy peak instead of wasting paths grazing backward below the surface horizon.
   - **Fix coarse Hi-Z overshoot (lines 587–598):** Cap `mip2` and `mip1` empty-space skips to their actual screen-space cell widths (`min(base_dt * 4.0, mip2_cell_dt)` and `min(base_dt * 2.0, mip1_cell_dt)`) so long steep rays stop tunneling cleanly straight through thin columns, table legs, and railings.
   - **Backface hit fade:** Load `hit_normal = decode_normal(normal_material, hit_coord)`; attenuate confidence by `smoothstep(0.35, -0.1, dot(hit_normal, refl_v))` so rays hitting the hidden reverse face of a thin wall fade gracefully into PMREM IBL rather than pasting its front-lit color as a fake silhouette reflection.
   - **Velocity-reprojected cone mip fetch:**
     - Reproject `hit_prev_uv = hit_uv - textureLoad(activeVelTex, hit_coord, 0).xy`; apply smooth border fade if `hit_prev_uv` approaches/exits `[0, 1]` (or skip reprojection on `effectiveReset` where `mip0` came from current `colorTexture`).
     - Compute specular lobe half-angle tangent from perceptual roughness (`alpha = roughness * roughness`, conservative Stachowiak/Frostbite cone `tan_half = alpha * clamp(0.65 / max(1.0 + 0.5 * alpha, 1.0), 0.0, 0.75)`), estimate `hit_px = length((hit_uv - uv0) * dim_f)`, `cone_diam_px = 2.0 * tan_half * hit_px` (with subtle grazing foreshortening factor along `1 / max(ndotv, 0.25)` clamped to `2.0`), and sample `mip = clamp(log2(max(cone_diam_px, 1.0)), 0.0, max_mip)`.
     - Softly clamp sampled radiance to `32.0` per channel (preventing runaway multi-bounce numeric explosions across opposing metallic panels with `F0 ≈ 1.0` and guaranteeing clean `f16` headroom).
   - **Shared-pyramid exposure:** Return `hdrPyramid` on the result object of `executeTextureFrame` (`gpu_texture_visual_pipeline.mjs:1329-1342`) so Wave 2 Dual-Kawase bloom (Idea #28) and glass refraction (Idea #25) bind it verbatim with zero extra GPU passes.

3. **Roughness-Aware Bilateral Upsample (`BILATERAL_HALF_TO_FULL_UPSAMPLE_WGSL`, `gpu_hiz_ssr.mjs:643-721`):**
   - Extend the 4-tap bilateral weight with a roughness similarity term `wr = exp(-abs(r_c - r_s) * 10.0)` so sharp chrome reflections on a metal trim strip cannot bleed sideways onto an adjacent matte painted panel sharing the same depth and normal!

#### Honesty & Parity Contract
- Strictly gated inside opt-in `createGpuTextureVisualPipeline` (`studio`: `maxRoughness = 0.55`, `cinematic`: `maxRoughness = 0.65`; `parity`: 0 allocations, 0 dispatches).
- Exposes `hdrPyramidMips` in pipeline diagnostics (`isParity: false, allowParityBenchmarkClaim: false`).

#### Structural Performance & Memory Budget *(Estimates / Targets — Not Measured)*
- **VRAM (`rgba16float` full mip chain = `1.333×` base; `mip1..mip6` alone = `0.333×` base!):**
  - `1280×720` (`mip1..6` + `mip0` alias/ref): `~2.45 MB` (`+7.37 MB` if `mip0` is kept as a distinct copy; `0 MB` extra if `tsrHistory` / `prevColor` is directly sampled into `mip1..4` via binding 1 and only `mip0` vs `mip1..6` uses a single `mipLevelCount = 7` texture with `mip0` written by `copyTextureToTexture`).
  - `1920×1080` (`mip1..6`): **`~5.53 MB`** (total `mip0..6` if separate: `~22.1 MB`, shrinking to `~12.4 MB` at `0.75×` internal render scale — and offsetting `animation_bloom.mjs`'s existing `~5.5 MB` Karis mip pyramid once Idea #28 shares it!).
- **Per-frame GPU time target (1080p, M5-class GPU):**
  - SPD Dispatch 1 (`mip1..4`, reading `960×540` workgroup tiles via bilinear taps): `~0.08–0.13 ms`.
  - SPD Dispatch 2 (`mip5..6`, `40` workgroups): `~0.01–0.02 ms`.
  - Total pyramid build: **`~0.09–0.15 ms`** (target `<0.28 ms` on iPhone 17 Pro Max).
  - Net SSR trace delta: `textureSampleLevel` on *higher* mip levels drastically **improves GPU texture L1/L2 cache hit rate** for rough glossy rays compared to random wide-scatter `mip0` fetches — partially or completely paying for the SPD dispatch itself!

#### Failure Modes & Mitigations
- **Dark halos / luminance bias from Karis weighting on smooth low-contrast HDR areas:** Karis weighting is slightly energy-reducing on high-contrast subpixel spikes by design, so apply it *only* on `mip0 → mip1` (never recursively across `mip1 → mip6`), matching Jimenez's SIGGRAPH 2014 production rule.
- **NPOT odd-dimension mip drift (e.g., `1920×1080` → `960×540` → `480×270` → `240×135` → `120×67`):** `135 >> 1 = 67` drops row `134` unless the bottom/right workgroup threads fold the odd border sample into their reduction. Include explicit `odd_x` / `odd_y` border weight accumulation at *every* reduction stage (note `SPD_HIZ_DEPTH_PYRAMID_WGSL:354-364` currently guards only `mip0→mip1` and omits `odd_x`/`odd_y` on `mip1→mip2/3/4` — handle `tile1..3` borders explicitly or scale UV by `src_used / dst_aligned`).
- **Safari / Metal single-texture multi-mip read+write hazard:** Confirm explicit non-overlapping `baseMipLevel` views (`mipLevelCount: 1`) across separate compute passes inside the encoder (`Dispatch 1` reads external `prevHistoryTex`, writes `mip1..4` of `hdrPyramid` — even safer because `prevHistoryTex` and `hdrPyramid` are distinct textures on Dispatch 1, and Dispatch 2 reads `mip4` and writes `mip5..6` in a subsequent compute pass!).
- **Mirror-smooth surfaces (`roughness < 0.04`) picking `mip > 0` due to `cone_diam_px` floor:** Guard `let mip = select(clamp(log2(max(cone_diam_px, 1.0)), 0.0, max_mip), 0.0, roughness < 0.03);` so true chrome mirrors stay pixel-sharp at all distances.
- **Glossy streaks along vertical reflections (isotropy approximation):** An isotropic mip pyramid produces round rather than strictly vertically elongated GGX anisotropy at extreme grazing angles (`N·V < 0.15`), which still reads cleanly once filtered across TAA frames; stochastic 1-ray VNDF perturbation along the anisotropic cone naturally restores subtle vertical stretching without needing an expensive 4-tap anisotropic gather.

#### Verification Plan
1. Dual-browser live WebGPU test (Chrome 159 + Safari 27.0.1) on `1920×1080` *and* NPOT `255×135` textures: (a) constant HDR radiance `(1.5, 0.9, 0.4)` stays constant (`tol < 0.02`) across all `mip1..mip6` (no NPOT dark borders or energy drift); (b) single-pixel `1000.0` firefly is suppressed strongly on `mip1` while staying positive; (c) zero validation/Metal aliasing errors across all 7 mip levels.
2. Live 3D glossy-floor test (bright vertical red/cyan neon pillars standing on a multi-strip plane with `roughness = [0.02, 0.20, 0.40, 0.55]`): (a) reflection stays sharp immediately adjacent to the pillar base across all strips; (b) spatial variance (high-frequency noise) at mid-distance decreases monotonically from `roughness = 0.02` → `0.20` → `0.40` while preserving integrated reflected energy (no noisy mirror confetti); (c) adjacent `roughness = 0.02` / `0.90` seam at equal depth shows zero reflection bleed into the matte panel; (d) thin single-sided wall facing away from the reflected ray fades gracefully instead of reflecting its lit front side.

#### Confidence Assessment
**Very High (~91%).** Karis SPD HDR pyramids paired with roughness cone-traced SSR are universally shipped in AAA/mobile WebGPU/Metal engines (Frostbite, UE4/5 SSR fallback, Filament), require zero optional WebGPU extensions, and directly build on `gpu_hiz_ssr.mjs`'s existing SPD template.

---

### Rank 5 — Idea #16: Zero-Config Scene-Intent Auto-Director with Sun-Locked Texture-Native Compute PMREM IBL

#### Visual Rationale ("Why It Looks Like UE5 / Cycles Without User Setup")
In physically based rendering, **dielectrics get their shadow fill and metals get ~90–100% of their visible color from the environment map (`PMREM IBL`)**. Yet the overwhelming majority of everyday Three.js scripts omit `RoomEnvironment` or an `.hdr` EXR entirely (`scene.environment == null`), dropping a single white `DirectionalLight` (plus maybe a weak `AmbientLight`) into a pitch-black background. Under Three.js defaults, chrome turns dead black and shadowed faces turn flat charcoal.

F3D-VQ v1 recognized this and added `createGpuProceduralIblEnvironment` (`tools/ingest/gpu_compute_pmrem.mjs:389-481`), which already wires into `three_scene.mjs:1568-1580` — **but stopped halfway**:
- `three_scene.mjs:1570` **never passes `sunDirection`** (always baking the hardcoded default `[0.42, 0.58, 0.70]`), so outdoor `sky-dome` reflections put the blazing `16.0`-nit sun disk in the wrong hemisphere opposite the author's actual shadow-casting directional light!
- Rotating a `DirectionalLight` (day/night or turntable lighting rig) **never updates** the synthesized IBL — and couldn't afford to, because `createGpuProceduralIblEnvironment:454` falls back to `createGpuAnimationEnvironment`'s **49–55 sequential fragment render passes** instead of the unused storage-buffer `COMPUTE_PMREM_PREFILTER_WGSL` (lines 49–167).
- `autoIblIntensity: 1.0` fires **blindly** even in moody nocturnal, sci-fi, dungeon, or neon-emissive scenes, flooding carefully dark scenes with bright studio whitebox fill and obliterating dramatic contrast.
- `studio-softbox` softboxes sit at fixed world angles unrelated to the user's primary key light, fighting the cast shadow direction with contradictory dual key highlights.

Adding a deterministic, zero-config **Scene-Intent Auto-Director** coupled to a **sun-locked, texture-native Filtered-Importance-Sampling (FIS) compute PMREM generator** guarantees that *every* un-environment-mapped Three.js scene — tabletop product, sunlit outdoor landscape, sunset vista, or dark glowing neon corridor — immediately gets gallery-grade, directionally truthful HDR IBL that smoothly tracks moving lights with zero user boilerplate and zero frame hitching.

#### Why Rank #5
Lighting quality is arguably the single fastest visual tell separating a Blender Cycles showcase from a bare Three.js sample, and this idea delivers automatic taste *without* trampling authored intent (it yields 100% whenever `scene.environment != null`, and shifts to restrained cool moon/rim fill on intentionally dark emissive scenes). It sits at #5 behind `#1`, `#11`, `#6`, and `#10` because F3D-VQ v1 *already* injects a static baseline procedural IBL (so the incremental delta — though huge for outdoor sun alignment, dynamic time-of-day, dark moody scenes, and startup/update latency — builds on a partly working slot, unlike `#1`'s missing MRT, `#11`'s unwired CSM3, `#6`'s missing off-screen GI, and `#10`'s sharp mip-0 rough SSR).

#### Concrete Technical Architecture & Repository Seams

1. **Deterministic Pure-Rust Scene-Intent Classifier (`crates/f3d-scene/src/lighting_intent.rs`, ~150 lines, `#![forbid(unsafe_code)]`, `no_std + alloc`):**
   - Takes a tiny fixed-size plain-data snapshot (`SceneLightingSummary`: `preset_mode`, `has_author_environment`, `has_primary_directional`, `primary_dir_world: [f32; 3]`, `primary_dir_color_linear: [f32; 3]`, `primary_dir_intensity: f32`, `punctual_light_count: u32`, `punctual_power_sum: f32`, `emissive_mesh_ratio: f32`, `background_luma: f32`, `has_background_texture: bool`, `scene_radius: f32`, `camera_distance: f32`, `author_ambient_luma: f32`).
   - Zero LLM, zero randomness, zero allocation — deterministically yields `LightingIntentRig`:
     - **`AuthorOwned`** (`has_author_environment == true` or `preset == Parity`): **do nothing**; honor authored `scene.environment` verbatim.
     - **`NocturnalLowKey`** (`background_luma < 0.03` and (`!has_primary_directional` or `primary_dir_intensity < 0.35`) and (`punctual_light_count > 0` or `emissive_mesh_ratio > 0.08`)): deep midnight dome with restrained cool-slate overhead gradient + gentle grazing rim strips (`intensity` scaled smoothly in `0.08–0.20`, inversely tapered by `author_ambient_luma`) so dark chrome reads cleanly without ever washing out moody atmosphere or neon bloom.
     - **`GoldenTwilight`** (`has_primary_directional` and `-0.08 <= dir_y <= 0.14` and `(preset == Cinematic || background_luma > 0.03)`): Rayleigh + ozone twilight zenith, warm amber horizon oriented strictly along `primary_dir_world`, ground bounce tinted warm-desaturated, key azimuth synced to the light vector.
     - **`PhysicalDaySky`** (`has_primary_directional` and `dir_y > 0.14` and `(preset == Cinematic || background_luma > 0.05 || scene_radius > camera_distance * 1.5)`): physically balanced daylight dome (upgrading `eval_sky_dome` in `gpu_compute_pmrem.mjs:345-364` with Rayleigh/Mie/ozone zenith-horizon falloff matching `gpu_atmosphere_froxel.mjs` scattering constants so sky IBL and sky backdrop share identical hue & luminance!), tinted by `primary_dir_color_linear` (clamped gently so slightly warm/cool directional keys tint reflections faithfully).
     - **`StudioSoftbox`** (bounded hero / dark-or-neutral studio void fallback): charcoal cyclorama with smooth horizon band and 4 softbox strips whose **yaw frame rotates to align the primary overhead-key softbox with `atan2(primary_dir_world.x, primary_dir_world.z)`**, keeping cool fill on the opposite azimuth and warm rim behind the silhouette so specular softbox reflections match cast shadows seamlessly.
   - *(Also handles JS fallback via Wasm export on `f3d-runtime`, and `f3d-compiler` can embed the initial static rig summary straight into the `.f3d-report.json` when closed.)*

2. **Texture-Native Filtered Importance Sampling (FIS) Compute PMREM (`tools/ingest/gpu_compute_pmrem.mjs`):**
   - Replace the flat storage-buffer `COMPUTE_PMREM_PREFILTER_WGSL` (lines 49–167) and the `createGpuAnimationEnvironment` delegation (line 454, 49–55 fragment passes) with a clean 3-stage texture-native core-WebGPU pipeline operating on `texture_2d_array<rgba16float>` (6 face layers, viewed as `texture_cube<f32>` for hardware seamless cubemap sampling!):
     1. **Source cube synthesis (`64×64×6` or `128×128×6` `rgba16float`, 1 compute dispatch `[ceil(S/8), ceil(S/8), 6]`):** Evaluates the active `LightingIntentRig` directly onto the 6 cubemap faces (eliminating the `256×128` equirectangular panorama pole distortion and extra render pass!).
     2. **Source cube SPD mip chain (1–2 compute dispatches via `texture_storage_2d_array<rgba16float, write>`):** Generates full linear mip levels (`mip0..mip6`) of the unfiltered radiance cube for Filtered Importance Sampling.
     3. **GGX Hammersley FIS prefilter + L2 SH diffuse irradiance (compute):**
        - For each roughness mip `m = 1..levels-1` (copying `mip0` straight for mirror sharpness `roughness = 0`), draw `N = 32` (`studio`) or `64` (`cinematic`) Hammersley GGX microfacet samples and bias source cube fetch mip via Colbert & Krivánek (2007) solid-angle ratio `mip_s = max(0.5 * log2(omega_s / omega_p) + 1.0, 0.0)` where `omega_p = 4π / (6 * S²)` and `omega_s = 1 / (N * pdf_ggx)` — eliminating concentric dotted ring artifacts around the bright `16.0`-nit solar disk using **16–32× fewer samples** than brute-force importance sampling!
        - Project `mip2` (`16×16×6 = 1,536` texels) into 9 RGB **L2 Spherical Harmonics** coefficients in **1 single `@workgroup_size(16, 16, 1)` compute pass** (or write the existing `16×16×6` irradiance cube faces straight from the 9 SH coefficients so the `f3d-animation-environment-v1` consumer interface in `animation_render.mjs` requires **zero breaking changes**!).
        - Cache the correlated Smith-GGX split-sum DFG LUT (`64×64` `rgba16float`, independent of environment content!) in a `WeakMap<GPUDevice, GPUTexture>` so switching rigs or creating multiple scenes pays its bake cost **once per device lifetime** (properly cleared on `device.lost` and reference-counted or tied to device disposal).

3. **Amortized Zero-Hitch Live Sun Synchronization (`tools/ingest/three_scene.mjs:1568-1581,1809-1819`):**
   - Extract `primary_dir_world` (using `matrixWorld.elements[12..14]`) and `primary_dir_color_linear` during `render()` / `prepare()` using the shared helper already in `gpu_visual_pipeline.mjs:684-732` (moving that tiny helper out so `three_scene.mjs` doesn't pull in the legacy buffer pipeline).
   - Compare quantized rig signature + sun dot product (`1 - dot(cur, baked) > 5e-4` ≈ `1.8°` angular change, or intensity/color delta `> 3%`, guarded by a minimum hysteresis window to avoid thrashing).
   - When dirty, render into a **back-buffer** `specCube[flip ^ 1]` **amortized 1 cubemap face per frame** (6 faces = smooth hitch-free update across ~50–100 ms at 60–120 FPS; initial `prepare()` builds all 6 synchronously in one encoder so frame 0 is immediately accurate!), swap `flip ^= 1` atomically on the encoder completing face 5, and tag with the current device generation (`AGENTS.md` resource-lifetime invariant) so late work on a disposed/lost device can never publish.

#### Honesty & Parity Contract
- Under `--visual-preset parity`: classifier returns `AuthorOwned` (zero pipelines, zero textures, zero dispatch).
- Whenever `scene.environment != null`: classifier returns `AuthorOwned` (never hijacks an author's HDRI).
- Does **not** mutate `scene.environment` (`scene.environment === null` remains observable in user JS).
- Records `{ autoIblRig, sunDirection, autoIblIntensity, pmremBackend: 'compute-fis-cube', isParity: false, allowParityBenchmarkClaim: false }` in `renderer.info.f3d.visualPreset`.

#### Structural Performance & Memory Budget *(Estimates / Targets — Not Measured)*
- **Cold startup / initial bake (`size = 64`, `7` mips, `64` FIS samples):** `~6–8` compute dispatches inside **1 single command encoder** (down from **49 fragment render passes** at `size=64` / **55** at `size=128` in `animation_environment.mjs`!). Structural GPU cost target: **`~0.35–0.70 ms` total once** at startup (down sharply in pipeline/pass-barrier overhead on tile-based Apple Metal GPUs).
- **Dynamic sun-tracking steady-state cost (amortized 1 face/frame):** `~0.06–0.12 ms/frame` while the sun is actively rotating; **`0.00 ms/frame`** whenever lights are stationary!
- **VRAM (`size = 64`, `rgba16float` = 8 B/texel, `1.333×` mip chain):**
  - Single-buffered static-sun `specCube` (`64×64×6×1.333×8`): **`~262 KB`**; `srcCube` released (or kept only while animated updates occur: `+262 KB`); `diffCube` (`16×16×6×8`): **`~12 KB`**; shared device DFG LUT (`64×64×8`): **`~33 KB`**.
  - Total steady-state VRAM: **`~0.31 MB`** static (`~0.83 MB` double-buffered during animated sun transitions; at `size = 128`, `~1.1 MB` static / `~3.2 MB` double-buffered). Tiny even on memory-tight mobile devices!

#### Failure Modes & Mitigations
- **Rig classification "flip-flopping" when a flickering torch nudges a threshold:** Apply Schmitt-trigger hysteresis bands (e.g., enter `NocturnalLowKey` below `primary_dir_intensity = 0.30`, exit only above `0.42`; enter `GoldenTwilight` in `[-0.08, 0.14]`, exit outside `[-0.12, 0.18]`) and cross-fade `diffuse`/`intensity` cleanly across transitions instead of hard-popping brightness in 1 frame.
- **Unintended rig choice for stylized art** (e.g., an artist explicitly wants harsh pitch-black darkroom chrome with zero fill): expose optional preset sub-override `autoIbl: 'none' | 'auto' | 'studio-softbox' | 'sky-dome' | 'twilight' | 'nocturnal'` while keeping `'auto'` smart by default under `studio`/`cinematic`.
- **Single directional light with `intensity === 0` or degenerate `position === target`:** Filter to `visible !== false && intensity > 1e-4` with finite length `> 1e-5` before selecting `primary_dir_world`, keeping default overhead studio angle on degenerate inputs.
- **Cubemap seam discontinuity at high roughness:** Core WebGPU hardware `texture_cube<f32>` sampling performs seamless cross-face filtering on Metal 3 / Dawn, and L2 SH diffuse reconstruction is analytically `C∞` continuous across the entire sphere (zero face-edge creases possible!).
- **User calls `scene.environment = customHdr` mid-session:** Existing `coreEnvironment() !== (environmentOwner?.source ?? null)` check at `three_scene.mjs:1811` triggers `prepare()`, switches cleanly to the author's environment, and retires `autoIblOwner` lazily behind `onSubmittedWorkDone()`.

#### Verification Plan
1. Pure-Rust unit tests (`crates/f3d-scene`): verify deterministic rig mapping for all 5 intents (`AuthorOwned`, `StudioSoftbox`, `PhysicalDaySky`, `GoldenTwilight`, `NocturnalLowKey`), hysteresis non-oscillation around boundaries, degenerate zero-length light vectors, and strict `Parity` → `AuthorOwned`.
2. Dual-browser live WebGPU FIS compute PMREM test (Chrome 159 + Safari 27.0.1): (a) constant white input cube outputs `(1.0, 1.0, 1.0)` within `±0.01` across all 6 faces and all 7 roughness mips (exact energy conservation); (b) `16.0`-nit solar disk at `roughness = 0.5` shows smooth monotonic angular falloff with zero concentric ring spikes; (c) rotating a parented `DirectionalLight` by `180°` rotates the specular reflection peak on a live chrome `MeshStandardMaterial` sphere by `180°` after amortized completion, with zero validation errors; (d) dark scene containing bright red neon cube + `PointLight` classifies as `NocturnalLowKey` (preserving dark background/shadow contrast, unlike `StudioSoftbox`); (e) `scene.environment` remains `=== null` to application JS, and assigning a user `scene.environment` immediately supersedes `autoIbl`.

#### Confidence Assessment
**High (~87%).** Texture-native FIS compute PMREM and L2 SH irradiance are compact, fast, deterministic, and consume under 1 MB of VRAM. The modest ~13% uncertainty lies purely in aesthetic threshold calibration of `classify_scene_lighting_intent()` across quirky real-world scenes — easily mitigated with hysteresis, conservative low-key intensities, and explicit rig overrides.

---

## 4. Recommended Implementation Sequence & Wave 2 Follow-Ons

Shipping the Top 5 in strict rank order keeps every step independently verifiable on live Chrome 159 + Safari 27.0.1 WebGPU with zero speculative infrastructure:

1. **Step 1 — Rank 1 (Idea #1):** Fix the 7 concrete F3D-VQ v1 defects, light up the 28 B/sample Thin-MRT forward pass (both `WebGPURenderer` and routed `WebGLRenderer`), and wire `SceneState`/`TransformHierarchy` per-object motion history + deformed vertex ping-pong. Establish the real-3D-scene dual-browser test fixtures here.
2. **Step 2 — Rank 5 (Idea #16)** *(can run in parallel with Step 3 — disjoint files)*: Land `lighting_intent.rs` + texture-native FIS compute PMREM + live amortized sun-tracking inside `gpu_compute_pmrem.mjs` / `three_scene.mjs`.
3. **Step 3 — Rank 2 (Idea #11):** Fix the 4 CSM3/PCSS bugs (`320 B` uniform, overlapping cascade blend, orthographic penumbra, `matrixWorld`/`getEffectiveFOV()`) and activate the dual-layer `texture_depth_2d_array` split static/dynamic 3-cascade atlas driven by compiler/scene static proofs.
4. **Step 4 — Rank 4 (Idea #10):** Add the 7-level Karis SPD HDR radiance pyramid and roughness-coned, velocity-reprojected, backface-faded glossy SSR + roughness-weighted bilateral upsample.
5. **Step 5 — Rank 3 (Idea #6):** Implement `crates/f3d-scene/src/static_gi_bake.rs` + `F3GI` v1 framing + `BuildUnitCache` integration + guarded Channel A/B runtime consumption for closed static builds.

### High-ROI Wave 2 Follow-Ons (Snap Directly onto the Top 5 Seams)
- **Idea #26** *(AgX "Punchy" CDL look + probed native `display-p3` / EDR output)* — ~40 LOC finishing jump over every scene.
- **Idea #2** *(Single-encoder fused presentation + `f3d-gpu::alias_transient_textures` + cached bind groups)* — collapses 4 submits → 1 and reuses transient memory.
- **Idea #3** *(Dynamic `0.60×–1.0×` TSR + reactive mask + closest-depth dilation + negative mip-LOD bias)* — buys the retina-display FPS headroom for iPhone 17 Pro Max & 4K monitors, directly reusing Rank 1's per-object motion vectors.
- **Ideas #8 & #9** *(Bitmask bent normals + Lagarde specular occlusion; SVGF-lite 2-pass À-Trous denoiser)* — polishes half-res SSGI and Rank 4's SSR to film stability.
- **Ideas #17 & #18** *(Texture-native Hillaire multi-scatter sky + shadow-coupled volumetric froxel god rays)* — retires the legacy `--sky-backdrop` buffer-pipeline fallback completely and reuses Rank 2's CSM atlas and Rank 5's sun lock.
- **Ideas #25 & #28** *(Shared-pyramid zero-threshold exponential bloom + frosted physical glass refraction)* — plug straight into Rank 4's `hdrPyramid` with zero extra downsample pass.
