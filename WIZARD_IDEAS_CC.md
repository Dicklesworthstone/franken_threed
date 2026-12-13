# WIZARD_IDEAS_CC — Making FrankenThreeD scenes look like UE5 / Cycles by default

Author: Claude Code (Opus 5.5) ideation pass, 2026-12-11. Read-only study; no project file
was modified. Every performance number below is a **structural estimate** (derived from pass
counts, bytes moved, and published technique characteristics), not a measurement, per
AGENTS.md rule 8. The only measured VQ timings that exist are the contended 256x256
showcase diagnostics in `evidence/visual_quality/visual_quality_showcase_{chrome,safari}.json`,
and those are not benchmarks either.

---

## 0. Invariants every idea here obeys

1. **`--visual-preset parity` is untouched.** No idea changes a parity code path, parity
   WGSL, parity goldens, or matched parity benchmarks. Each idea that touches a shared
   generator (`animation_render.mjs`, `three_scene.mjs`, `gpu_hdr_canvas.mjs`) ships a
   test that hashes all parity-generated WGSL and parity pass lists before and after, and fails
   on any byte difference.
2. **Enhanced presets are never parity speedups.** All new behaviour lives under
   `studio` / `cinematic` (which already carry `isParity:false, allowParityBenchmarkClaim:false`,
   enforced by `f3d-conformance` `honesty.rs:247` and `bench_stats.rs:497`). Anything that trades
   resolution or update rate for speed (render scale, governor tiers, GI hysteresis) is recorded in
   provenance (`info.f3d.visualPreset`, build report), so rule 7 ("no silent quality reduction") holds.
3. **Goldens come from an independent reference**, never from the candidate: a converged path-traced
   reference, a supersampled reference, or Blender Cycles exports. They are never regenerated from the
   preset output.
4. **Architecture rules hold.** Eleven crates (new Rust goes into `f3d-scene`, which is at 6.8K/25K, and
   `f3d-shader`, at 13.4K/30K; `f3d-runtime` is already over budget at 36K/12K, so its exports stay thin).
   No Tokio, Bevy, general wgpu, Rayon-in-core, C/C++ FFI or `unsafe`. Browser and GPU work never runs on RCH.
   JS production code is already about 127K lines against a target of about 12K (`scripts/line-count.sh`).
   New logic should therefore prefer Rust/Wasm and WGSL over more JS, and should consolidate rather than add.

---

## 1. Ground truth: what F3D-VQ v1 built vs. what is live, unwired, or defective

"Live" means it runs on the routed `general-webgpu` renderer when an app is built with
`--build-app --visual-preset studio|cinematic`.

| Capability | Status | Seam / evidence |
|---|---|---|
| Preset resolution, provenance, parity guard | **LIVE** | `tools/ingest/visual_preset.mjs`; `build_application.mjs:1531`; `three_renderer.mjs:468` (`info.f3d.visualPreset`); `f3d-compiler/src/route.rs` `VisualPresetMode` |
| AgX, blue-noise triangular dither, P3 output matrix, auto extended-HDR `rgba16float` | **LIVE** | `FUSED_FINAL_OUTPUT` / `animation_output.mjs`; `three_renderer.mjs:704-711`, `:848` (non-parity forces HDR) |
| 256-bin auto exposure, Dual-Kawase/Karis bloom | **LIVE** | `gpu_hdr_canvas.mjs` `render()` 238-305 |
| Halton jitter, TSR/TAA resolve, RCAS | **LIVE, with defects.** The unjitter appears inverted: `gpu_texture_visual_pipeline.mjs:525` samples `uv - jitter/in_dim`, while `three_scene.mjs:1709-1711` shifts content by `+jitter` px. The likely result is a doubled jitter, not a cancelled one; confirm with a one-frame translation test. RCAS runs on unclamped HDR although its formula assumes [0,1]. The target is the same size as the source, so `taa.renderScale < 1` is not live. | `executeTextureFrame` |
| Depth linearize, SPD Hi-Z (4 mips), contact shadows (6 taps), bitmask SSGI, half-res SSR with bilateral upsample | **LIVE, on depth-synthesized normals** (`TEX_DEPTH_NORMALS`), so normal maps are invisible to them. Camera reconstruction assumes perspective `fovY` (`:1038-1039`), so orthographic, `setViewOffset` and `logarithmicDepthBuffer` are unsupported. | `gpu_texture_visual_pipeline.mjs` |
| Composite | **LIVE, non-MRT branch only**: AO multiplies all light, *including direct*, and emissive is guarded by a luma heuristic | same file, around lines 408-427 |
| Physically split MRT composite (indirect-only Jimenez AO, direct-only contact, SSGI bounce times albedo) | **BUILT, UNWIRED.** No material writes a G-buffer. The material `FragOut` writes only `@location(0)`, and extra `colorFormats` targets are write-masked to 0 (`animation_render.mjs:~1814`). | `TEX_MRT_COMPOSITE_WGSL`; `GBUFFER_MRT_FORMATS` (28 B/px) in `gpu_gbuffer.mjs` |
| Per-object motion (`PrevTransformTracker`, motion merge), object motion blur | **BUILT, UNWIRED.** `gpu_hdr_canvas` never passes `objectMotionTexture`, so TSR reprojects every moving or skinned object with camera-only velocity. | `gpu_gbuffer.mjs:287`, `MOTION_MERGE_TEX_WGSL`, `OBJECT_MOTION_BLUR_TEX_WGSL` |
| Kaplanyan-Hill specular AA and multi-scatter GGX | **LIVE**, but only for direct lights on standard/physical materials | `animation_render.mjs:465-468` |
| IBL multi-scatter, anisotropy floor | **LIVE** | `animation_environment_receiver.mjs:148`; `three_textures.mjs:200` |
| Procedural auto-IBL (studio-softbox, sky-dome) | **LIVE** when the scene has no environment. It uses a 64² PMREM, and **no `sunDirection` is passed** (`three_scene.mjs:~1568`), so the sky and softbox use the fixed default `[0.42,0.58,0.70]` and disagree with the scene's actual lights. | `gpu_compute_pmrem.mjs` `packProceduralIblUniforms` *does* accept `sunDirection` |
| PCSS shadows | **LIVE only if the app itself enabled shadows.** It is a single map or the r186 SunLight 2 cascades, with static IGN noise. Light size comes from `shadow.radius`, so the preset's `lightSize` is ignored. | `animation_shadow_receiver.mjs` `projectedShadowWgsl` |
| `texelSnap`, `staticCache` | **LIVE.** The cache signature has no geometry, skin or morph version, so deforming casters may leave stale shadows (unverified). Invalidation is all-or-nothing. | `three_shadows.mjs:256-276` |
| 3-cascade PSSM CSM and temporal 3-cascade PCSS | **BUILT, TEST-ONLY.** `packProjectedShadow` accepts only 2 cascades. | `computeAutoCsmCascades`, `projectedCsm3PcssWgsl` |
| Preset fields `cascades:3`, `temporalPcss`, `cascadeLambda`, `lightSize`, `bentNormals`, `preferDisplayP3`, `taa.renderScale` | **ADVERTISED, NOT CONSUMED** on the live path | grep shows readers only in tests and the showcase |
| XeGTAO buffer path, Hillaire atmosphere LUTs, froxel fog | **LIVE only on the legacy buffer pipeline** (`cinematic` + `--sky-backdrop`) | `gpu_visual_pipeline.mjs`, `gpu_atmosphere_froxel.mjs` |
| Clustered forward+, `ShadowAtlasCache`, GPU Hi-Z culling | **BUILT, UNWIRED** | `gpu_clustered_lighting.mjs`, `gpu_hiz_cull.mjs` |
| Rust `emit_specialized_pbr_wgsl` | **NOT on the live path.** Only the structural validator checks it. `let alpha` is declared twice in one scope (`specializer.rs:403/406` and `:454`), which real WGSL compilation would reject, and the returned alpha would be roughness². There is no model or normal matrix. | `crates/f3d-shader/src/specializer.rs` |
| `f3d-scene`: `prev_world_matrices`, `snapshot_previous_transforms`, `set_static`, `any_static_shadow_dirty`, `any_dynamic_moved`, `SceneBvh`, `TriangleBvh` (binned SAH, verified against brute force) | **BUILT, ZERO CONSUMERS** | `crates/f3d-scene/src/scene_state.rs`, `bvh.rs` |
| Evidence | The 7/7 showcase checks pass on Chrome and Safari, but they run on **synthetic textures** in a dummy app (`entry.mjs` exports a string). **No real Three.js scene has ever been rendered through the routed renderer with studio or cinematic.** | `tests/e2e/webgpu_renderer/visual_quality_showcase.mjs` |
| Device features | `shader-f16`, `subgroups`, `timestamp-query`, `rg11b10ufloat-renderable` and `indirect-first-instance` are *requested when the adapter has them* (`three_renderer.mjs:71,690`), but **no VQ pass uses any of them** | |
| Build-time scene knowledge | `startup_boundary.mjs` is AST-only. No scene snapshot is captured at build time. `ir.rs` `ObjectShape` has **no Light shape**. | `crates/f3d-compiler/src/ir.rs` |

**Bottom line.** VQ v1 built most of a modern post stack: image formation, screen-space
lighting, and a TSR skeleton. On real scenes, that stack runs on degraded inputs: depth-synthesized
normals, camera-only motion, likely-doubled jitter, AO on direct light, a sky that ignores the sun,
and shadows only when the app set them up. The fastest path to "looks much better" is therefore to
make the built machinery see correct data first, then add what is truly missing: world-space indirect
light, shadows by default, and a coherent environment.

---

## 2. What actually separates the "Three.js look" from the "UE5 / Cycles look"

Ranked by how strongly a viewer perceives the gap in typical scenes:

1. **Indirect light.** Bounce, colour bleeding, sky occlusion, interiors that are not black or flat-ambient.
   Three.js has none of these. F3D has screen-space SSGI only, which vanishes off-screen and at screen edges.
2. **Shadows everywhere, soft and stable.** Three.js shadows are off by default. When users turn them on,
   the 512² map, the `±5` shadow camera and zero bias produce clipped, blocky shadows with acne.
   UE5 (VSM) and Cycles shadow every light.
3. **Specular occlusion and correct reflections.** "Glowing" crevices, and sky reflected indoors, are the
   strongest tells of cheap realtime rendering.
4. **Temporal stability.** No shimmer, no ghosting on moving objects, and stable thin geometry.
5. **Image formation.** Filmic tone curve, exposure, bloom and local contrast. *VQ v1 already covers most of this.*
6. **Environmental coherence.** The sky matches the sun, and highlights line up with shadows.
7. **Material energy.** Multi-scatter, specular AA on normal maps, and rough diffuse that does not look plastic.

The top 5 below are chosen against this list, weighted by "with no user setup" and by fit to
FrankenThreeD's compile-time knowledge.

---

## 3. The 30 ideas

Each idea lists: **Look** (what changes on screen), **Default** (why it needs no user setup),
**Perf** (WebGPU/Wasm cost, structural), **Specializer & honesty**, and **Impl** (seams).

### A. Make the built pipeline correct

#### 1. Thin G-buffer + per-object motion through MRT ("VQ v1.5")
- **Look:**
  - SSR, SSGI, AO and contact shadows see normal-map detail instead of faceted depth-derived normals.
  - AO stops darkening sunlit creases.
  - Moving, skinned and morphing objects stop smearing under TSR.
- **Default:** The data comes from the material shader itself, so every standard/physical scene benefits with zero setup.
- **Perf:**
  - +20 B/px of writes (28 B against 8 B). On Apple TBDR, MRT is stored once per tile, so overdraw costs no extra memory traffic.
  - It deletes the normal-synthesis pass, and the camera-velocity pass for opaque pixels.
- **Specializer & honesty:**
  - Emitted only in non-parity material variants, with a parity WGSL hash test.
  - It makes the already-shipped MRT composite branch truthful.
- **Impl:**
  - `animation_render.mjs` `FragOut` gains locations 1-3; the `colorFormats` plumbing already exists.
  - `gpu_hdr_canvas.mjs` allocates `GBUFFER_MRT_FORMATS` and passes `gbuf*` and `objectMotionTexture` to `executeTextureFrame`.
  - Previous-frame matrices, bones and morph weights feed the vertex stage.
  - Detailed in Top #1.

#### 2. TSR done right: correct unjitter, reactive mask, real sub-native render scale
- **Look:** Crisp, stable edges. No jitter "swim". No trails behind particles or transparents. At 0.67x scale, sharpness is near native.
- **Default:** TSR is always on in non-parity presets.
- **Perf:**
  - At 0.67x, raster and every per-pixel VQ pass run on 45% of the pixels.
  - TSR resolve and the final pass are the only output-resolution passes.
- **Specializer & honesty:** Render scale is a quality trade, so it must appear in provenance (scale plus a histogram when dynamic).
- **Impl:**
  - Confirm and flip the sign at `gpu_texture_visual_pipeline.mjs:525`.
  - Feed orthographic extents and `projOffset`. `extractVisualCameraAndLightParams` in `gpu_visual_pipeline.mjs:609-877` already computes them, and so does `packCameraVelocityUniforms`.
  - Run RCAS in tone-mapped (or reversible-tonemapped) space.
  - Take a reactive mask from the material pass.
  - Allocate internal targets at `renderScale` in `gpu_hdr_canvas.mjs`.

#### 3. Path-traced reference oracle + real-scene preset harness
- **Look:** Nothing directly. This is the instrument that turns "approaching Cycles" into a measured statement, and it catches ghosting, NaNs and light leaks.
- **Default:** Dev and CI only, run locally in a browser, never on RCH.
- **Perf:** Offline: seconds to minutes per reference image.
- **Specializer & honesty:**
  - References are independent of the candidate.
  - FLIP distance to the reference is reported for parity *and* each preset, so the improvement is quantified honestly.
  - A handful of glTF scenes are cross-checked against real Blender Cycles.
- **Impl:**
  - A WebGPU compute progressive path tracer using the r186 BSDF (GGX with Fdez-Agüera multi-scatter, Lambert) over a flattened `f3d-scene` `TriangleBvh` exported through Wasm.
  - FLIP implemented in WGSL.
  - Pinned upstream scenes rendered through the routed renderer, replacing the showcase's synthetic textures.
  - Shares its BVH and traversal kernel with idea 4.

### B. Indirect lighting and reflections

#### 4. Static-proof amortized probe GI ("Lumen-lite")
- **Look:** Colour bleeding, soft sky occlusion, interiors lit by bounce; off-screen light sources and occluders count.
- **Default:** It needs no lightmaps, UVs or setup. Probes are auto-placed from scene bounds.
- **Perf:**
  - A fixed ray budget per frame until converged, then zero update cost for proven-static scenes.
  - Sampling costs about 16 fetches per pixel at half resolution.
- **Specializer & honesty:**
  - The compiler's island/mutator analysis proves transforms, geometry and lights are static; `f3d-scene` dirty bits guard that proof at runtime.
  - GI state (cold, converging or frozen) is in provenance.
- **Impl:** Top #2.

#### 5. Screen-space radiance cascades
- **Look:** Noise-free, penumbra-correct screen-space GI and AO (Sannikov 2023).
- **Default:** Yes.
- **Perf:** Several full-resolution cascade buffers, about 1-2 ms at 1080p (structural).
- **Specializer & honesty:** Non-parity, same as SSGI.
- **Impl:** New compute passes replacing `createGpuSsgiBitmaskPass` behind a flag.
- **Verdict:** It overlaps the already-live bitmask SSGI and keeps the screen-space blind spot. The world-space 3D variant is too memory-hungry for iPhone.

#### 6. On-device progressive lightmap bake for proven-static geometry
- **Look:** Cycles-grade baked GI on static architecture: sharp contact bounce and area-light softness. At runtime it costs one fetch.
- **Default:** Only when static is proven and `UV1` exists (`MaterialFeatureFlags` bit 22), or after auto-unwrap.
- **Perf:**
  - Runtime cost is nearly zero.
  - Baking takes seconds to minutes. It is progressive, so it looks right after a few seconds, and it is cached in OPFS keyed by scene hash.
- **Specializer & honesty:** Bake time is a reported startup cost.
- **Impl:**
  - The idea-3 tracer writes into texels rasterized in UV space, followed by an à-trous denoise.
  - Auto-unwrap needs a Rust chart packer in `f3d-assets` (xatlas is C++, and FFI is forbidden).
- **Verdict:** Best possible quality for static archviz, but XL effort, and unwrap quality is a real risk.

#### 7. Specular occlusion + bent normals; AO only on indirect light
- **Look:** Removes glowing reflections in crevices and under objects. IBL sampled along the bent normal gives directional ambient.
- **Default:** Yes.
- **Perf:**
  - The horizon/bitmask pass already integrates visibility, so the bent cone costs a few ALU ops and one output.
  - The Jimenez GTSO cone-cone lookup in composite costs about 0.02 ms.
- **Specializer & honesty:** It finally consumes the advertised preset field `bentNormals`.
- **Impl:**
  - Extend the `createGpuSsgiBitmaskPass` output with the bent normal and cone.
  - Environment specular is re-derived in composite (needs the G-buffer from idea 1) and attenuated by GTSO.

#### 8. Emissive surfaces become real light
- **Look:** Screens, neon and light panels light their surroundings, as Cycles does by default, instead of only glowing through bloom.
- **Default:** Any material whose emissive exceeds a threshold.
- **Perf:**
  - Nearly free once probes exist: emissive radiance is added at ray hits.
  - Optional LTC rectangle proxies cost about as much as a `RectAreaLight` each, for the top-N emitters.
- **Specializer & honesty:** Changes lighting relative to parity, so it is listed in staging provenance.
- **Impl:**
  - Tag BVH triangles with emissive radiance.
  - A PCA rectangle fit in `f3d-scene` for planar emitters.

#### 9. Auto-placed, parallax-corrected reflection probes
- **Look:** Correct glossy interior reflections of what is behind the camera, which SSR cannot see.
- **Default:** Placement from scene bounds plus BVH "room" detection.
- **Perf:** Capture is a one-time 6 x 128² render plus a filter. Per pixel it costs a box projection and 1-2 cube fetches.
- **Specializer & honesty:** The static proof gates re-capture.
- **Impl:** Reuse the filter in `gpu_compute_pmrem.mjs`; capture through `three_scene` draw lists.
- **Verdict:** A useful complement to idea 4, at medium value.

#### 10. Hybrid BVH-traced reflections (SSR first, world-space fallback)
- **Look:** Mirror and glossy reflections of off-screen objects (Lumen-reflection style). Large impact for cars and products on glossy floors.
- **Default:** For roughness below the preset's `ssr.maxRoughness`.
- **Perf:**
  - At quarter resolution, with roughness < 0.3 and only on SSR-miss pixels: about 0.5-1 ms on M5-class hardware with temporal accumulation (structural).
  - On iPhone it is expensive.
- **Specializer & honesty:** Non-parity.
- **Impl:**
  - Shares the idea-4 BVH.
  - Hit shading uses probe irradiance plus the dominant light through the GI shadow map.
  - Denoised through TSR history.
- **Verdict:** Large visual impact but costly on mobile; it follows idea 4.

### C. Shadows

#### 11. Make the built 3-cascade CSM + temporal PCSS live
- **Look:** Contact-hardening shadows: sharp near contact, soft far away. No shimmer, and coverage to the horizon.
- **Default:** Whenever a directional light is shadowed, which with idea 16 is always.
- **Perf:**
  - Three 2048² depth-only cascades, using the existing static cache.
  - Temporal IGN PCSS (12-tap blocker search plus 16-tap PCF) costs about 0.2-0.4 ms at 1440p on M5-class hardware.
- **Specializer & honesty:** The preset already *advertises* `cascades:3`, `temporalPcss`, `lightSize` and `cascadeLambda`. Wiring them makes provenance true.
- **Impl:**
  - Move `computeAutoCsmCascades` into the live path.
  - `packProjectedShadow` takes 3 cascades.
  - Use `projectedCsm3PcssWgsl` when `shadows.cascades===3`.
  - Pass a per-frame IGN offset.
  - Take light size from the preset `lightSize` in non-parity.

#### 12. Virtual shadow maps
- **Look:** UE5-level crisp shadows across large worlds.
- **Perf:**
  - WebGPU has no sparse textures, so this needs a physical page atlas plus an indirection table.
  - Per-page draws require GPU-driven culling.
  - Static pages are cached.
- **Verdict:** XL effort. For typical Three.js scene extents, idea 11 plus static caching captures most of the benefit.

#### 13. Distance-field soft shadows and AO for static meshes
- **Look:** Very soft large-scale sky occlusion and area shadows, with no AO loss at screen edges.
- **Perf:**
  - Per-mesh SDF bricks (32³-64³, r16) built in Wasm and shared across instances.
  - Cone traces at half resolution cost about 0.3-0.8 ms.
- **Specializer & honesty:** The static proof gates rebuilds.
- **Verdict:** Overlaps with probe visibility (idea 4). Later.

#### 14. Screen-space shadows (Bend Studio wavefront style) for every important light
- **Look:** Crisp micro-shadows (fingers, props, grass) for point and spot lights too; the current 6-tap contact shadow is sun-only.
- **Default:** Yes.
- **Perf:** One dispatch per light for the top-N lights; cheap.
- **Specializer & honesty:** Non-parity.
- **Impl:**
  - Replace `TEX_CONTACT_SHADOWS`.
  - Apply the result to the direct term only (needs the idea-1 split).
- **Verdict:** A strong, cheap near-miss.

#### 15. Clustered forward+ and a shadow atlas for many lights
- **Look:** Light-heavy scenes get shadows on their important lights, with no per-light cost cliff.
- **Default:** For scenes with many point or spot lights.
- **Perf:** Removes the O(lights) loop per pixel; the atlas uses LRU caching.
- **Specializer & honesty:** Non-parity.
- **Impl:**
  - Wire `gpu_clustered_lighting.mjs` and `ShadowAtlasCache`.
  - The `CLUSTERED_FORWARD_PLUS` flag bit (19) is already reserved.
- **Verdict:** Mostly a performance enabler; typical Three.js scenes have fewer than 8 lights.

### D. Staging and environment

#### 16. Auto-stager: renderer-internal, provenance-reported scene staging
- **Look:**
  - Typical scenes with no shadows (most of them) get soft cascaded shadows from their existing key light, fitted to the scene, with correct bias.
  - The synthesized IBL is balanced against the key light.
- **Default:** This *is* the "by default" idea.
- **Perf:** Analysis costs O(dirty) per frame. Shadow cost is amortized by static caching.
- **Specializer & honesty:**
  - It never mutates JS-visible state.
  - The compiler can prove the app never touches shadow properties.
  - Every synthesized item is listed in provenance.
- **Impl:** Top #3.

#### 17. Sun-coherent physical atmosphere
- **Look:** Sky colour, horizon glow, aerial perspective and god rays all follow the scene's actual DirectionalLight. Sunsets happen when the app animates the sun.
- **Default:** For cinematic and sky-dome mode.
- **Perf:** LUTs cost about 0.05-0.15 ms. Froxel fog costs about 0.3-0.8 ms and is cinematic-only.
- **Specializer & honesty:** A statically proven sun lets the sky be computed once, or baked at build time.
- **Impl:** Top #4.

#### 18. Key-aligned, high-resolution procedural IBL
- **Look:**
  - Softbox highlights line up with shadow direction.
  - Chrome and gloss reflect crisp softboxes instead of 64² mush.
  - The sky gradient matches the sun's elevation.
- **Default:** It applies whenever auto-IBL fills a missing environment.
- **Perf:** A one-time 256² filter with filtered importance sampling, time-sliced when the sun moves.
- **Specializer & honesty:** User-supplied environments are never replaced.
- **Impl:**
  - Pass `sunDirection` at `three_scene.mjs:~1568`.
  - Raise the PMREM size from 64 to 256 on desktop and 128 on mobile.
  - Part of Top #4.

#### 19. Invisible ground shadow-catcher (studio)
- **Look:** Floating product models are grounded with soft contact shadow and AO (the classic product-shot look).
- **Default:** It would trigger when nothing exists below the model's bounds.
- **Perf:** One quad; negligible.
- **Specializer & honesty:** It adds content the app did not author, so it must be **opt-in** (`--visual-staging ground`) and reported.
- **Verdict:** Large impact for product viewers, but too intrusive to be a default.

### E. Materials and textures

#### 20. Build-time texture conditioning
- **Look:**
  - Normal-mapped surfaces stop sparkling at distance: normal variance is folded into the roughness mips (Toksvig/LEAN-lite).
  - Alpha-tested foliage keeps its density at distance (coverage-preserving alpha mips).
  - Minified textures are sharper (Kaiser mip filter), and mip generation is sRGB-correct.
- **Default:** Every asset packed at build time.
- **Perf:** Zero runtime cost.
- **Specializer & honesty:**
  - This is uniquely compile-time: the build sees glTF material bindings, so it can pair each normal map with its roughness channel.
  - It changes texel bytes, so it applies only to the non-parity bundle variant, with digests recorded.
- **Impl:** `f3d-assets` packer (F3D-10.2/10.3) and codec policy (F3D-10.7).
- **Verdict:** Near-miss #6.

#### 21. Material-model upgrades in non-parity
- **Look:**
  - Rough materials stop looking plastic (EON energy-preserving Oren-Nayar, Portsmouth et al. 2025).
  - Multi-scatter and KH specular AA apply consistently to every light kind and to IBL.
  - Horizon specular occlusion for normal maps.
- **Default:** Yes, for standard/physical materials.
- **Perf:** A few ALU ops per light.
- **Specializer & honesty:** `animation_render.mjs:465-468` currently gates these to direct lights on standard/physical. Toon, matcap and phong stay untouched because they are stylized.
- **Verdict:** A low-risk near-miss.

#### 22. Rough transmission, absorption and dispersion
- **Look:** Better glass and liquids.
- **Default:** Only materials that use transmission.
- **Perf:** Moderate.
- **Verdict:** Niche reach.

#### 23. Screen-space subsurface scattering
- **Look:** Skin, wax, marble.
- **Default:** No reliable signal: r186 has no SSS material, so detection would rely on heuristics.
- **Perf:** Moderate.
- **Verdict:** Opt-in only.

### F. Image formation

#### 24. Local exposure (UE5-style bilateral grid) with a photometric camera
- **Look:** Bright windows and dark interiors both keep detail; shadows are not crushed. Less manual light tuning.
- **Default:** Yes: mild in studio, stronger in cinematic.
- **Perf:** A roughly 64x36x32 grid at quarter resolution costs about 0.1-0.2 ms; it is applied inside `FUSED_FINAL_OUTPUT`.
- **Specializer & honesty:** Non-parity.
- **Impl:** Extends `gpu_auto_exposure.mjs`.
- **Verdict:** Near-miss.

#### 25. Cinematic lens package
- **Look:** Auto-focus DOF (scatter-as-gather bokeh), per-object motion blur (built but unwired, and needs idea 1), blue-noise film grain, and subtle chromatic aberration and vignette.
- **Default:** Cinematic only.
- **Perf:** About 0.7-1.4 ms.
- **Specializer & honesty:** These are art-direction choices; reported.
- **Verdict:** Taste-dependent, and auto-focus can pick the wrong subject.

#### 26. HDR display pipeline 2.0
- **Look:** Bright saturated lights stop hue-shifting, and highlights use true HDR range.
- **Default:** Non-parity output transform.
- **Perf:** Negligible.
- **Specializer & honesty:** Parity keeps its sRGB/r186 tone mapping.
- **Impl:** Peak-aware AgX for extended canvases, plus Oklab gamut compression into P3/sRGB instead of clipping.
- **Verdict:** VQ v1 already has most of the benefit.

### G. Performance enablers that pay for quality

#### 27. Compile-time specialized and fused VQ frame graph
- **Look:** Indirect: it frees the milliseconds the effects above need.
- **Default:** Yes.
- **Perf:** About 15 passes become about 9, VQ traffic drops about 25-35%, bind groups are cached, and transient textures are aliased.
- **Specializer & honesty:** The specializer knows the effect set, camera kinds, transparency, MSAA, log depth and lights at build time.
- **Impl:** Top #5.

#### 28. Adaptive quality governor
- **Look:** Holds 120/60 Hz on every device class by trading render scale and effect tiers.
- **Default:** Yes, in non-parity.
- **Perf:** Negligible overhead.
- **Specializer & honesty:**
  - Never active in parity.
  - Every enhanced-preset performance statement carries the render-scale histogram.
- **Impl:** Part of Top #5.

#### 29. GPU-driven culling that reuses VQ's own Hi-Z
- **Look:** More geometry and effects per millisecond.
- **Default:** Yes.
- **Perf:** The previous frame's Hi-Z, already built by VQ, drives `gpu_hiz_cull.mjs` and `drawIndirect` (`indirect-first-instance` is already requested). Fewer submissions, less CPU time.
- **Specializer & honesty:** Conservative occlusion culling preserves output, so it could later benefit parity, but only with its own benchmark.
- **Verdict:** Later.

#### 30. `shader-f16` + `subgroups` variants of VQ passes
- **Look:** Indirect only.
- **Default:** Chosen automatically by `device.features`.
- **Perf:**
  - f16 runs at double rate on Apple GPUs, so bandwidth- and ALU-bound post passes would run an estimated 1.2-1.6x faster (structural).
  - Subgroup reductions help the histogram and SPD.
- **Specializer & honesty:** f16 output must match the f32 variant within tolerance in the harness.
- **Impl:** The device already requests both features and nothing uses them. Folded into Top #5 as a variant axis.

**Considered and rejected:**
- Neural rendering: AGENTS.md classes it as optional research.
- Nanite-style software rasterization: core WebGPU has no 64-bit atomics and no mesh shaders.
- Hardware ray tracing: not exposed in WebGPU.
- General wgpu: forbidden.

---

## 4. Winnowing

Scores run 1-5, where 5 is best (Perf fit 5 means cheap). Leverage measures how much FrankenThreeD's
unique architecture helps. Effort is S, M, L or XL.

| # | Idea | Impact | Reach | Perf fit | Leverage | Confidence | Effort | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | G-buffer + motion (v1.5) | 5 | 5 | 4 | 3 | 5 | M | **Top #1** |
| 2 | TSR done right | 4 | 5 | 5 | 2 | 4 | S-M | folded into #1 |
| 3 | PT oracle + harness | 2* | — | 5 | 4 | 5 | M | folded into #1 (harness) and #2 (tracer) |
| 4 | Static-proof probe GI | 5 | 4 | 3 | 5 | 4 | L | **Top #2** |
| 5 | Radiance cascades | 3 | 4 | 3 | 2 | 2 | L | rejected for now |
| 6 | Lightmap bake | 5 | 2 | 5 | 4 | 2 | XL | later |
| 7 | Spec occlusion / bent normals | 4 | 5 | 5 | 2 | 5 | S | folded into #1 |
| 8 | Emissive as light | 3 | 2 | 4 | 3 | 4 | S | folded into #2 |
| 9 | Reflection probes | 3 | 3 | 4 | 3 | 3 | M | later |
| 10 | BVH reflections | 4 | 3 | 2 | 4 | 3 | L | later (shares #2's BVH) |
| 11 | CSM3 + temporal PCSS live | 4 | 4 | 4 | 2 | 5 | S | folded into #1 and #3 |
| 12 | VSM | 4 | 3 | 2 | 3 | 2 | XL | rejected for now |
| 13 | SDF shadows / AO | 3 | 3 | 3 | 4 | 2 | L | later |
| 14 | Screen-space shadows | 3 | 5 | 4 | 1 | 4 | S | near-miss |
| 15 | Clustered + atlas | 2 | 2 | 4 | 2 | 4 | M | later |
| 16 | Auto-stager | 5 | 5 | 4 | 5 | 4 | M | **Top #3** |
| 17 | Sun-coherent atmosphere | 4 | 3 | 5 | 3 | 4 | M | **Top #4** |
| 18 | Key-aligned high-res IBL | 3 | 4 | 5 | 2 | 5 | S | folded into #4 |
| 19 | Ground catcher | 3 | 2 | 5 | 2 | 3 | S | opt-in only |
| 20 | Texture conditioning | 3 | 3 | 5 | 5 | 4 | M | near-miss #6 |
| 21 | Material upgrades | 3 | 5 | 5 | 2 | 4 | S | near-miss |
| 22 | Transmission | 2 | 1 | 4 | 1 | 3 | M | later |
| 23 | SSS | 3 | 1 | 3 | 1 | 2 | M | rejected (no signal) |
| 24 | Local exposure | 3 | 4 | 5 | 1 | 4 | S | near-miss |
| 25 | Lens package | 3 | 3 | 4 | 1 | 3 | M | cinematic, later |
| 26 | HDR display 2.0 | 2 | 2 | 5 | 1 | 4 | S | later |
| 27 | Specialized / fused frame graph | 1* | 5 | 5 | 5 | 4 | M | **Top #5** |
| 28 | Governor | 2* | 5 | 5 | 3 | 4 | S | folded into #5 |
| 29 | GPU culling via VQ Hi-Z | 1* | 3 | 4 | 3 | 3 | M | later |
| 30 | f16 / subgroups | 1* | 4 | 4 | 3 | 3 | M | folded into #5 |

`*` These ideas buy budget or measurement rather than pixels directly.

**Why these five.**
- **#1** fixes what is visibly wrong today on every real scene and unlocks everything after it.
- **#2** closes the largest perceptual gap (indirect light) in a way only FrankenThreeD can make nearly free, through compile-time static proof.
- **#3** closes the second-largest gap (shadows) for the scenes that never set them up, which is most of them.
- **#4** makes light coherent at almost no cost.
- **#5** pays the bill for the other four on iPhone and at 120 Hz, using the specializer for what it is uniquely good at.

---

## 5. Top 5, best to worst

### Top #1 — VQ v1.5: make the shipped pipeline physically correct on real scenes
*(Idea 1, absorbing 2, 7 and 11, gated by the harness from idea 3)*

#### Rationale
The highest-confidence, highest-reach improvement is not a new effect. It is making the
effects VQ v1 already ships receive correct data. Today, on every real scene under studio or cinematic:

1. **Normal maps are invisible to SSR, SSGI and AO.** Normals are synthesized from depth (`TEX_DEPTH_NORMALS`),
   so detailed surfaces reflect and occlude as if flat-shaded, and depth discontinuities produce noisy normals at silhouettes.
2. **AO darkens direct sunlight.** The live composite is the non-MRT branch, where AO multiplies all radiance.
   Sunlit inside corners go grey and dirty, which is the classic "SSAO look" that UE5 and Cycles never show.
3. **Animated objects ghost.** TSR reprojects with camera-only velocity. A character walking past a static camera has
   *zero* velocity in the reprojection, so history from the background bleeds into it and vice versa, leaving trails or
   heavy history rejection and shimmer. The user's goal explicitly includes animated scenes, so this matters most.
4. **Jitter is probably doubled.** The projection shifts content by `+j` px (`three_scene.mjs:1709-1711`), but the resolve
   samples at `uv - j/in_dim` (`gpu_texture_visual_pipeline.mjs:525`). The effective error is `2j`: a static image that
   should converge to a sharp, stable result instead swims or softens by up to a pixel.
5. **RCAS halos.** RCAS runs on HDR values above 1, but its limiter assumes [0,1], so highlights get halos and
   over-sharpening.
6. **Wrong reconstruction for orthographic and offset cameras.** Orthographic and `setViewOffset` cameras reconstruct
   view rays from `fovY` (`:1038-1039`), which gives wrong SSR and SSGI geometry (CAD and isometric scenes, tiled renders).
7. **The preset over-advertises.** It claims 3 cascades, temporal PCSS, light size and bent normals that the live path ignores.

Every receiving end already exists: the MRT composite branch, `GBUFFER_MRT_FORMATS`, `PrevTransformTracker`,
motion merge, object motion blur, the multi-target `colorFormats` plumbing in `animation_render.mjs`, CSM3 and the
temporal PCSS WGSL. The work is wiring and correctness. That is why confidence is highest here.

#### Architecture

**A. Deferred indirect light in a 28 B/px thin G-buffer** (same formats as `GBUFFER_MRT_FORMATS`, revised semantics).

The current MRT design writes final radiance plus a 5-bit+5-bit *fraction* split (`f3d_pack_light_split`).
Fractions of a combined RGB are chroma-agnostic. When warm sun and blue sky light the same pixel, scaling `rgb *
indirect_frac` darkens a warm/blue mixture instead of only the blue sky term, so AO crevices come out subtly too warm.
Fractions also cannot let SSR *replace* environment specular exactly. The fix is to defer all indirect light to the
composite, which already has everything it needs:

| loc | format | contents |
|---|---|---|
| 0 | `rgba16float` | **direct + emissive** radiance (rgb); `a` = reactive value (transparent coverage, or "no motion history") |
| 1 | `rgba16float` | octahedral view normal (xy), roughness (z), metalness (w) — unchanged |
| 2 | `rgba16float` | diffuse albedo (rgb); `a` = material AO, with a `+2.0` offset meaning "forward-indirect material" |
| 3 | `rg16float` | per-object motion (`cur_uv - prev_uv`); background keeps `GBUFFER_MOTION_SENTINEL` |

That is 28 B per sample, within WebGPU's default `maxColorAttachmentBytesPerSample` of 32.

The composite then computes indirect light per pixel:

```
indirect_diffuse  = albedo*(1-metal) * ( E_far(bent_n) * multibounceAO(vis, albedo) * matAO
                                        + SSGI_nearfield )            // E_far: SH9 of IBL now; probes in Top #2
indirect_specular = prefilteredEnv(R, rough) * DFG(F0, NoV, rough) * GTSO(bent cone, R, rough)
indirect_specular = mix(indirect_specular, SSR, ssr_confidence)       // exact replacement, no double count
out = direct_emissive * contactShadow + indirect_diffuse + indirect_specular
```

Ambient and hemisphere lights (`indirectLights`) are frame-uniform and cheap to evaluate in the composite as well.

**Materials whose indirect light cannot be deferred** keep computing it in the forward pass and set the
forward-indirect flag; the composite then applies AO and SSR conservatively, as today. That covers MeshPhysical
clearcoat, sheen, iridescence, anisotropy and transmission; phong, toon and matcap; and custom shaders. This is honest:
standard materials, the majority, get exact deferral, and exotic ones degrade gracefully to v1 behaviour.

**Transparents.** Glass in front of a wall must attenuate the wall's deferred indirect light. The scene submission is
split at the opaque/transparent boundary (r186 render-list order already puts transparents last):
opaque G-buffer pass, then the VQ composite, then the transparent forward pass into the composited target (same depth),
then TSR. Transparents write the reactive value into `loc0.a`. Transmission reads the *composited* opaque colour.
This split is only taken when the transparent list is non-empty that frame.

**Generator changes** (`tools/ingest/animation_render.mjs`):
- `FragOut` gains `@location(1..3)` when the new preset field `material.gbuffer === 'thin-deferred-indirect'` is set.
- The forward `illuminate()` skips `environment_lighting` and the indirect-light loop for flagged standard materials.
- The parity generator path is unchanged, verified by the parity WGSL hash test.

**B. Motion vectors for everything that moves**

The vertex stage computes the previous clip position as `prev_view_proj_unjittered * prev_world * prev_local_pos`.
- **Rigid objects:** `PrevTransformTracker` (`gpu_gbuffer.mjs:287`) provides the previous world matrix, 64 B per draw.
  On the Rust-owned hierarchy path (`F3dTransformHierarchy`), use `f3d-scene` `snapshot_previous_transforms` and
  `prev_world_matrices`, which exist and currently have no consumers.
- **Instancing:** keep a previous-frame copy of the instance-matrix buffer (double-buffered upload). `three_scene`'s
  `instanceHistory` hook is the likely seam; verify it.
- **Skinning:** double-buffer the bone-matrix texture.
- **Morphs:** keep last frame's influences, since the targets are the same.
- **CPU-rewritten vertex buffers** (`attribute.needsUpdate` with no history): write `reactive = 1` so TSR lowers history
  weight for those pixels. They get a little aliasing and no ghosting. This is declared, not hidden.
- `MOTION_MERGE_TEX_WGSL` fills background pixels with camera velocity, and the separate camera-velocity pass goes away.

**C. TSR correctness**
- Flip the unjitter sign after a one-frame translation test (render a vertical edge with jitter `(+0.25, 0)` and check
  that the resolved edge lands on the unjittered position).
- Replace `tanX`/`tanY` with the full camera description from `extractVisualCameraAndLightParams`
  (`gpu_visual_pipeline.mjs:609-877`: orthographic half extents, `projScale`/`projOffset`).
- `logarithmicDepthBuffer`: implement its inverse linearization, or refuse the preset loudly. Never silently misreconstruct.
- Move RCAS after AgX inside `FUSED_FINAL_OUTPUT`, or wrap it in the reversible `x/(1+max(x))` transform.
- Use the reactive mask, and use the Catmull-Rom history already in place.
- Allocate internal targets at `renderScale` in `gpu_hdr_canvas.mjs`; the governor in Top #5 drives the value.
- When the app requested `antialias:true`, non-parity TSR renders at 1x and declares it in provenance.
  Paying for MSAA and TSR together wastes about 4x the colour bandwidth.

**D. Wire the shadows the preset already advertises (idea 11)**
- `computeAutoCsmCascades` becomes live, `packProjectedShadow` takes 3 cascades, and `projectedCsm3PcssWgsl` gets a
  per-frame IGN index.
- Light size comes from `preset.shadows.lightSize`.
- Add geometry, skin and morph versions to `buildStaticShadowSignature` (`three_shadows.mjs:256-276`).

**E. Specular occlusion and bent normals (idea 7).** Extend the bitmask SSGI output with the bent normal and
visibility cone, and apply GTSO in the composite as shown in the pseudo-code above.

**F. Real-scene harness** (local browser, Chrome and Safari, never RCH). Pinned upstream examples, rendered through
the routed renderer with parity, studio and cinematic:
- **Hard gates:** zero NaN/Inf pixels; parity WGSL byte identity.
- **Static stability:** with a static camera, the mean absolute frame-to-frame delta after convergence is below a threshold.
- **Ghosting:** a high-contrast object translating across a static camera leaves trail energy below a threshold.
- **Jitter cancellation:** TSR output on a static scene is within a FLIP bound of a 16x supersampled reference.
- **Reported, not gated at first:** FLIP against the idea-3 path-traced reference for each preset.

#### Performance budget (structural estimates, 1440p output)

| Item | M5-class | iPhone 17 Pro Max (0.67x internal) | Discrete |
|---|---|---|---|
| Extra MRT writes (+20 B/px) | +0.2-0.4 ms | +0.3-0.6 ms | +0.05-0.1 ms |
| Removed: depth-normal synthesis and camera-velocity passes | −0.1-0.2 ms | −0.1-0.25 ms | −0.03 ms |
| Composite with deferred indirect (SH9, PMREM, DFG, GTSO) | +0.05-0.1 ms | +0.08-0.15 ms | <0.05 ms |
| Transparent split (only when transparents exist; one extra load/store of loc0 and depth) | +0.2-0.5 ms | +0.5-1.5 ms | +0.05-0.1 ms |
| CSM3 + temporal PCSS, static cache warm | 0.2-0.5 ms | 0.3-0.8 ms | 0.05-0.15 ms |
| Net, opaque-only scene | **≈ +0.35-0.8 ms** | **≈ +0.6-1.3 ms** | **≈ +0.1-0.3 ms** |

The vertex cost of previous-position math is about 16 extra FMAs per vertex, which is negligible.
Previous-frame bone storage costs 64 B per bone. The transparent split is the one cost that worries me on iPhone.
The specializer can elide it for apps proven to have no transparent materials, and the governor can drop to the v1
fraction composite on that tier, with the fallback declared.

#### Specializer and honesty
- G-buffer emission is a non-parity generator variant. The parity hash test guarantees zero parity drift.
- At build time, `codegen.rs` `compile_specialized_app` already deduplicates material feature sets. It should record
  which materials are deferred-capable, so provenance can state the share of pixels that use exact deferral and the
  share on the forward-indirect fallback.
- If the Rust specializer is ever put on the live path, fix the `alpha` redeclaration in `specializer.rs` first, and make
  Naga `wgsl-in` (today a dev-dependency only) a real test gate.

#### Failure modes and mitigations
- **Adapters with tighter attachment limits or MSAA:** fall back to the v1 non-MRT path, declared in provenance.
- **f16 motion precision at 4K for very large motions:** relative precision is fine for subpixel and moderate motion;
  large motions are clamped and the pixel is marked reactive.
- **Custom shaders, `onBeforeCompile`, unsupported materials:** forward-indirect plus reactive, which is never worse than v1.
- **Double-counted ambient** if the forward pass still adds IBL diffuse for a deferred material: a generator unit test
  asserts that the two terms are exclusive.
- **Transparent split on mobile:** elided by static proof, otherwise traded down by the governor.

#### Why I'm confident
Every defect above was read from the code; the jitter sign still needs its one-frame confirmation. Every consumer
needed already exists and passes in the synthetic showcase. The architecture is the standard deferred-indirect-over-forward
hybrid used by many shipping engines. The visual gains (normal-mapped SSR and AO, no AO on direct light, no ghosting,
sharp TSR) are each well documented, and each fixes a defect that is active on real scenes today.
**What would change my mind:** if the MRT cost on Safari/iPhone measures above about 1 ms at 0.67x. In that case, keep
motion vectors plus normals (16 B) and drop the albedo target, recovering albedo for AO tint from `loc0/irradiance`.

---

### Top #2 — Static-proof amortized probe GI ("Lumen-lite")
*(Idea 4, absorbing 8, sharing the tracer from idea 3)*

#### Rationale
Indirect light is the single largest perceptual difference between Three.js and UE5/Cycles. UE5 pays for it every
frame with Lumen. FrankenThreeD has a structural advantage no runtime library has: **it compiles the application.**
The island and mutator analysis (`f3d-compiler` `MutatorRecord` and `ObjectOwnershipDecision`) can prove that an
object's transform, geometry and material are never written after the startup boundary. The scene crate already has the
runtime half of that contract: `set_static`, `any_static_shadow_dirty` and `any_dynamic_moved` in `scene_state.rs`,
none of them consumed yet. Most Three.js scenes (product viewers, archviz, data viz, games' level geometry) are
overwhelmingly static, with a few moving actors.

For those scenes, dynamic DDGI (Majercik et al. 2019 and 2021, production-proven in RTXGI and shipping titles)
collapses to a **one-time** cost: trace until converged, then freeze. Steady-state cost becomes "sample probes",
roughly 0.1-0.3 ms, while the result looks like baked multi-bounce GI with zero user setup: no lightmaps, no UVs, no
bake step.

#### What it looks like
- Red walls bleed onto white floors.
- The underside of a table is dark but not black.
- Interiors are lit by light entering through openings, not by a flat AmbientLight.
- Emissive panels light their surroundings (idea 8).
- Rough surfaces indoors stop reflecting the bright sky, through probe-normalized specular (below).
- Dynamic characters walking through the scene pick up the bounce light of their surroundings.

#### Architecture

**1. Static classification (compile time plus runtime guard)**
- Add `ObjectShape::Light` to `crates/f3d-compiler/src/ir.rs`; today lights are unclassified.
- Island analysis emits a `staticHints` manifest into the bundle: object identities whose transform, geometry and
  material are never mutated after `startup_boundary.mjs`'s boundary.
- At runtime, `three_scene` preparation already tracks matrix, geometry and material versions; those feed
  `f3d-scene` `set_static`. A guard failure (any write to a "static" object) demotes the object to dynamic, dirties the
  probes whose influence boxes it overlaps (`SceneBvh` query), and records `staticProofBroken:<id>` in provenance.
  The static proof is an optimization hint with a runtime safety net, never a correctness assumption.

**2. Tracing geometry**
- Per unique geometry (instances share), build a decimated proxy with QEM (cap about 32K triangles per mesh; about
  256K total on iPhone and 1M on desktop) using `f3d-scene` `TriangleBvh` (binned SAH, already verified against
  brute force).
- Flatten it to BVH2 nodes of 32 B, as six f32 bounds plus child or triangle offsets. Wide BVH4 is a later optimization.
- A TLAS over static instances uses `SceneBvh`. Dynamic objects are not traced in v1: they receive GI but do not
  occlude or bounce in it, and SSGI covers their near-field contribution.
- **Compile-time advantage:** for glTF assets packed at build time (F3D-10.2/10.3 packer), build the BLAS at build time
  and ship it in the bundle, so startup cost is zero. Assets loaded at runtime are built in Wasm progressively over
  frames (a fast LBVH first, refined to SAH later) and cached in OPFS by geometry digest.
- **Hit material:** a per-material average albedo (the texture's 1x1 mip, computed at upload), emissive radiance and
  metalness. Low-frequency GI tolerates this, as Lumen's low-resolution surface cache does.

**3. Probe volume**
- An auto-fit grid over the static scene AABB, with spacing chosen to stay under budget: 4096 probes on desktop, 1024 on
  iPhone.
- Large or outdoor scenes get 2-3 camera-centred scrolling cascades.
- Octahedral irradiance at 6x6 plus a border, in `rg11b10ufloat` when renderable (else `rgba16float`); visibility mean
  and mean² at 14x14 plus a border, in `rg16float`; Majercik 2021 relocation and classification from the backface-hit ratio.

**4. Update kernel** (WebGPU compute, new WGSL beside `gpu_texture_visual_pipeline.mjs`)
- Each frame, take a priority-ordered slice of probes (near camera, dirty, unconverged) and trace R rays per probe in a
  rotated spherical-Fibonacci pattern.
- Shade each hit:
  - the dominant DirectionalLight through a **scene-wide, static-cached GI shadow map** (a single 1024² orthographic map
    over the scene bounds; the camera CSM does not cover off-screen hits);
  - the top-2 point or spot lights, with a BVH shadow ray on desktop and unshadowed on iPhone;
  - emissive radiance;
  - sky or IBL on a miss;
  - **infinite bounce** by sampling the previous probe atlas at the hit point.
- Blend into the atlas with hysteresis 0.97, and track per-probe variance.
- **Freeze:** when every probe's variance is below threshold and no guard has fired, the update budget drops to 0.
  Under a moving sun, updates continue within the budget.

**5. Shading** (in the Top #1 composite; the formula slot `E_far` is now probes)

```
E_far = Σ_8 trilinear probes · chebyshev_visibility · backface_weight, sampled along bent normal
indirect_diffuse = albedo·(1−metal)·( E_far·vis_unoccluded_fraction + Σ_occluded_sectors SSGI_screen_radiance )·matAO
```

The bitmask SSGI is the key to an honest hybrid. Each horizon sector is either occluded, in which case it takes the
occluder's on-screen radiance, or unoccluded, in which case it takes far-field probe irradiance. Every direction is
counted exactly once, so there is no SSGI-plus-probe double counting. This is the "screen traces first, then world"
structure Lumen uses, reduced to what WebGPU and a phone can afford.

**6. Rough specular normalization.** For roughness above about 0.5, scale the PMREM sample by
`luma(E_far) / luma(E_env_SH)`, clamped. Rough reflections indoors darken with the room instead of showing the sky.
Many engines use this trick to suppress interior sky leaks without reflection probes.

**7. Persistence.** The converged atlas is stored in OPFS, keyed by (bundle digest, static-set digest, light-parameter
digest). On a second visit, GI is converged at frame 1.

#### Performance budget (structural estimates)

Planning assumption, to be replaced by a microbenchmark first: compute-shader BVH2 traversal of incoherent rays runs
at about 20-100 Mrays/s on M5-class, 5-30 Mrays/s on iPhone and 100-400 Mrays/s on discrete GPUs.

| Item | M5-class | iPhone | Discrete |
|---|---|---|---|
| Ray budget per frame while converging | 16K (0.2-0.8 ms incl. hit shading) | 4-8K (0.3-1.0 ms) | 64K (0.2-0.6 ms) |
| Cold convergence (4096 x 128 rays) | ~32 frames per full sweep; visually stable in ~1-2 s, fully in 3-5 s; a load-time burst brings this under 1 s | ~2-4 s at 1024 probes | <1 s |
| Frozen update | **0 ms** | **0 ms** | **0 ms** |
| Sampling (half-res, 8 probes x 2 fetches, bilateral upsample) | 0.1-0.25 ms | 0.15-0.35 ms | <0.1 ms |
| Atlas memory (4096 probes) | ~5 MB | ~1.3 MB (1024 probes) | ~5 MB |
| BVH memory (~100 B per proxy triangle) | ~100 MB at the 1M cap; typical scenes 10-40 MB | ≤25 MB (256K cap) | ~100 MB |
| BVH build (runtime path, Wasm, binned SAH) | ~100-300 ms per 1M triangles, amortized over frames; 0 for build-time BLAS | 2-3x longer | — |

#### Specializer and honesty
- GI changes the image, so it is non-parity only.
- Provenance records the probe count, ray budget, GI state (`cold`, `converging`, `frozen`, `cache-hit`), the
  static-proof status and any broken proofs.
- Enhanced-preset performance reports must state the GI state.
  A frozen-GI frame time is not comparable to a converging one, and neither is a parity number.
- Hysteresis lag under moving lights is a declared quality trade, never a silent one.

#### Failure modes and mitigations
- **Light leaking through thin or single-sided walls.** Mitigated by Chebyshev visibility, probe relocation, a
  backface-hit-ratio classifier and a normal-plus-view bias in sampling. The decimation must preserve wall
  closure, so add a QEM boundary-preserving constraint.
- **Arbitrary scene units.** Spacing derives from geometry statistics, not units.
- **Animated sun ("time of day").** Continuous updates stay within budget, with about 0.3-1 s of lag. Report it.
- **Skinned and morphing meshes** are excluded from tracing; they only receive GI.
- **Alpha-tested foliage:** treat as opaque above a coverage threshold, or drop it from the BVH. Risk of over- or
  under-occlusion.
- **Apps that compensate for missing GI with a strong AmbientLight** get brighter and flatter, because ambient and GI add.
  Default policy: keep ambient as authored, which is honest, and flag "ambient + GI" in the staging report.
  An opt-in `gi.ambientPolicy:'fallback'` uses ambient only where probe confidence is low.
- **iPhone memory pressure:** a hard cap on proxy triangles, plus the governor (Top #5) cutting probe count and ray budget.

#### Why I'm confident
DDGI is mature and well documented, and its only expensive part (per-frame tracing) is exactly what static proof
removes. The building blocks exist: a verified SAH BVH in Rust, a scene-level BVH, an SSGI bitmask that already
produces per-sector occlusion, a PMREM pipeline, and a composite with a slot for indirect light (Top #1).
**What would change my mind:** an iPhone microbenchmark below about 5 Mrays/s. Then iPhone uses first-run baking only
(cached and frozen) and never traces at runtime, which is still a large visual win.

---

### Top #3 — Auto-stager: renderer-internal, provenance-reported scene staging
*(Idea 16, absorbing 11 for app-staged shadows and 18 for IBL balance)*

#### Rationale
The request's key words are "essentially by default, without tons of lighting/material/post-processing apparatus."
In practice, the biggest single gap between a default Three.js scene and a UE5 or Blender default scene is that
**Three.js scenes usually have no shadows.** Turning them on takes four to six lines of boilerplate
(`renderer.shadowMap.enabled`, `light.castShadow`, `mesh.castShadow`, `mesh.receiveShadow`) plus tuning that most people
skip: `shadow.mapSize` defaults to 512² (blocky), the shadow camera defaults to `±5` (clipped), and `bias` and
`normalBias` default to 0 (acne).

UE5 and Blender shadow every light by default. VQ v1 cannot help here: PCSS exists only when the app enabled shadows,
and contact shadows are 6 screen-space taps. The auto-stager closes this gap without touching app-visible state.
FrankenThreeD's compiler can also *prove* which staging choices the author never made, which no runtime library can.

#### What it looks like
A typical scene (DirectionalLight + AmbientLight + meshes, no shadow setup) gets:
- soft, contact-hardening, cascaded shadows from its existing key light, fitted to what is on screen;
- objects grounded where they touch surfaces;
- no acne and no peter-panning;
- the auto-IBL softbox aligned with that same light, so highlights and shadows agree;
- exposure metered for the scene.

#### Policy table (the heart of the idea)

| Situation | Stager action |
|---|---|
| A DirectionalLight exists, and the app never enabled shadows (or no meshes cast) | Synthesize shadows for the dominant DirectionalLight (`intensity * luma(color)`): CSM3 + temporal PCSS, all *eligible* meshes cast and receive |
| The app enabled shadows | Respect its caster and receiver sets exactly. Upgrade only **untouched defaults**: `mapSize` 512 becomes the tier size (2048 desktop, 1024-2048 iPhone); an untouched r186 default shadow camera (`±5`, near 0.5, far 500) becomes auto-fitted cascades; a zero bias becomes auto normal-offset (`k` x texel world size per cascade) plus slope-scaled bias |
| Only spot or point lights | Shadow the top-1 spot light. Point lights get screen-space shadows only (idea 14); cube shadows are too costly as a default |
| No lights and no environment, or only unlit materials | Do nothing. The scene is intentionally unlit |
| Source explicitly writes `shadowMap.enabled = false` (literal) | Respect it, because the author chose it. This is compile-time detectable |
| Eligibility | Visible Mesh with a lit material, opaque or alpha-tested, on a camera-visible layer. Excluded: Sprite, Points, Line and helpers; transparent and transmission materials; sky-dome-like meshes (bounds enclose the camera, or radius above 50x the scene median); `MeshBasicMaterial` backdrops |
| Environment | Only when auto-IBL fills a *missing* environment: align its key with the dominant light (Top #4), and balance its intensity to a key:fill target (studio about 3:1-4:1; outdoor follows the atmosphere). A user-supplied `scene.environment` is never rescaled |

"Untouched default" has two levels of certainty:
1. **Compile-time proof.** The island analysis (`MutatorRecord`) shows the source never references `castShadow`,
   `shadowMap`, `shadow.mapSize`, `shadow.camera.*` or `shadow.bias`. The defaults are then certainly defaults.
2. **Runtime equality** with r186 default values, for apps the analysis cannot classify.
   An author who explicitly assigns the default value is the only misclassified case, and the consequence is harmless:
   a quality upgrade.

#### Architecture
- **Scene analysis in Rust/Wasm** (`f3d-scene`, which has budget headroom):
  - bounds, dominant light, eligibility and sky-dome detection, using `SceneBvh` for bounds and frustum queries;
  - incremental through the `SemanticDependencyGraph` (`deps.rs`, O(dirty));
  - JS keeps only the glue in `three_scene.mjs` / `three_shadows.mjs`.
- **Render-only overlay.** The stager produces a `StagingPlan`: synthesized shadow frames, cascade splits, eligible
  draw lists and bias values. `three_shadows.mjs` consumes it exactly like an app-authored shadow, through the same
  `render(frame, draws)` path, with no new shadow machinery beyond idea 11. **JS-visible state never changes:**
  `light.castShadow` still reads `false` and `renderer.shadowMap.enabled` is unchanged. This matters for application
  equivalence (Promise 2): app logic that reads those properties behaves identically.
- **Two-layer shadow cache.** Replace the all-or-nothing `staticCache` invalidation with a cached static-caster depth
  layer per cascade, copied, then overdrawn by dynamic casters each frame. The caster split comes from the Top #2 static
  manifest. With texel snapping, cascades only re-render static casters when the snapped origin moves.
- **Build-time precompilation.** With the new `ObjectShape::Light`, the compiler knows the light set and precompiles the
  shadow and receiver pipeline variants, so turning shadows on causes no first-frame compile hitch.
- **Reporting:**
  - `renderer.info.f3d.visualPreset.staging = { shadows: {light: '<name|uuid>', synthesized: true, cascades: 3, mapSize: 2048, reason: 'source never references shadow APIs'}, environment: {...}, excluded: [...counts by reason] }`
  - a matching build-report section;
  - a CLI switch `--visual-staging none|shadows|full`, default `full` for studio and cinematic. `none` gives the v1 behaviour.

#### Performance budget (structural estimates, 1440p)

| Item | M5-class | iPhone | Discrete |
|---|---|---|---|
| Analysis (incremental, Wasm) | <0.05 ms per frame when steady; one-off scan ~1 ms per 10K objects | ×2 | <0.02 ms |
| CSM3 depth render, fully dynamic (scene-dependent, ~1M triangles) | 0.5-1.5 ms | 1-3 ms | 0.1-0.3 ms |
| CSM3 with two-layer cache (static cached, few dynamic casters) | 0.1-0.3 ms (layer copy 3 x 2048² x 4 B ≈ 50 MB, plus dynamic draws) | 0.2-0.6 ms | <0.1 ms |
| Receiver PCSS (shared with Top #1 D) | 0.2-0.5 ms | 0.3-0.8 ms | 0.05-0.15 ms |

The governor drops cascade resolution and PCSS taps first on iPhone, and declares it.

#### Specializer and honesty
- Staging exists only in non-parity presets, whose provenance already forbids parity claims.
- The staging digest joins the preset provenance, so every screenshot or enhanced benchmark states exactly what was synthesized.
- Parity, and therefore Three.js-equivalent output, is unaffected. Staging changes pixels, never semantics.

#### Failure modes and mitigations
- **Authors who wanted no shadows** for style or performance: compile-time detection of explicit opt-outs, and
  `--visual-staging none`.
- **Large invisible-ish meshes casting** (colliders with `visible=false` are already excluded; huge ground planes cast
  onto nothing): eligibility rules plus a bounds-ratio test.
- **Glass casting black shadows:** transmission and transparent materials are excluded. Coloured transmission shadows
  are future work.
- **Caster-count performance cliffs:** cap, report, and later GPU culling (idea 29).
- **Toon scenes:** shadows are received through toon shading as r186 does; the opt-out applies if unwanted.
- **Users surprised that "studio" differs from Three.js:** that is the point of an enhanced preset, and it is documented
  and reported, never implied to be parity.

#### Why I'm confident
Shadows-by-default is how every high-end renderer behaves, and this idea reuses VQ v1's existing shadow, PCSS, CSM3 and
static-cache machinery plus Top #1's wiring. The novel part is a policy layer with clear, testable rules and a
compile-time proof source that only FrankenThreeD has. Heuristic misfires are the main risk, and they are visible,
reported and switchable, never silent.

---

### Top #4 — Coherent light environment: sun-coherent atmosphere + key-aligned, high-resolution IBL
*(Ideas 17 and 18)*

#### Rationale
Viewers subconsciously notice when the light in reflections and sky disagrees with the light in shadows. Today, VQ v1's
auto-IBL always puts its sun or key at the fixed default `[0.42,0.58,0.70]`, because `three_scene.mjs:~1568` calls
`createGpuProceduralIblEnvironment(device, {mode, signal})` without `sunDirection`, even though
`packProceduralIblUniforms` accepts it. Every studio or cinematic render whose DirectionalLight points elsewhere shows
softbox highlights and sky glow that contradict its shadows.

The 64² PMREM makes low-roughness reflections visibly soft and pixelated. The Hillaire atmosphere (LUTs, aerial
perspective, froxel fog) exists but runs only on the legacy buffer pipeline behind `--sky-backdrop`. Fixing this costs
very little and yields the "everything lit by one world" coherence that UE5's Sky Atmosphere and Blender's Nishita sky
give for free.

#### What it looks like
- Glossy objects reflect a softbox placed exactly where the shadows say the key light is.
- Chrome shows crisp softbox edges.
- In cinematic, the sky's colour and horizon glow follow the sun's elevation; distant objects take on aerial perspective.
- God rays fall through gaps, shadowed by the CSM.
- When the app animates the sun, the sky, IBL and haze follow, all with no user code.

#### Architecture

**(a) Key alignment, in both presets.** The dominant-light extraction already exists:
`extractVisualCameraAndLightParams` in `gpu_visual_pipeline.mjs` finds `sunDirection` from the brightest
DirectionalLight with a bounded traversal. Hoist it into a shared helper, or into the stager's Rust scene analysis, and
pass `sunDirection` at `three_scene.mjs:~1568`.
- **Studio:** the main softbox sits on the key direction, the fill sits opposite at the key:fill ratio, and a cyc floor bounce is added.
- **Sky-dome:** the gradient and circumsolar glow follow the sun. **The sun disk is excluded from the IBL**, because the
  analytic DirectionalLight already carries the sun; including the disk would double the sun.

**(b) PMREM quality.**
- Raise the size from 64 to 256 on desktop and 128 on iPhone.
- GGX importance sampling with *filtered importance sampling* (sample lower mips by pdf) gives noise-free results with
  fewer samples.
- When the sun moves by more than about 0.5°, regenerate time-sliced (one mip per frame) into a double buffer and
  cross-fade over N frames, so nothing pops.
- **Compile-time:** if the static proof shows the light is never mutated, the IBL is a pure function of known inputs.
  Compute it once at startup, or bake it at build time and ship it (KTX2 through the codec policy).

**(c) Atmosphere in the texture-native pipeline.** Port the `gpu_atmosphere_froxel.mjs` passes into
`executeTextureFrame`, so they work without `--sky-backdrop`:
- **LUTs:** transmittance 256x64 and multi-scatter 32x32, rebuilt only when parameters change; sky-view 192x108,
  rebuilt when the sun or camera altitude changes.
- **Background**, only when `scene.background` is null.
- **IBL source:** sky-view feeds the PMREM.
- **Aerial perspective:** a 32³ froxel volume applied in the composite. Transparents sample it in their forward pass
  after the Top #1 split.
- **Froxel fog with CSM-shadowed in-scattering**, cinematic only.

**(d) Sun colour coherence** (cinematic, opt-in, reported). Multiply the DirectionalLight radiance by atmospheric
transmittance at its elevation, normalized at zenith, so an animated sun turns orange at sunset. It is off by default,
because it alters an authored light colour.

**(e) Scene-scale inference.** Three.js units are arbitrary, so aerial-perspective density is scaled from the scene's
bounding radius, so that haze appears only beyond about 30% of the scene extent. It is disabled for small product
scenes and in studio mode.

#### Performance budget (structural estimates, 1440p)

| Item | M5-class | iPhone | Discrete |
|---|---|---|---|
| Sky-view and aerial-perspective LUTs (per change, or per frame while moving) | 0.03-0.1 ms | 0.05-0.15 ms | <0.03 ms |
| Aerial-perspective application in composite (one 3D fetch) | 0.02-0.05 ms | 0.03-0.08 ms | <0.02 ms |
| PMREM 256 regeneration, time-sliced, only while the sun moves | ≤0.3 ms per frame | ≤0.4 ms (128²) | ≤0.1 ms |
| Froxel fog with shadowed in-scatter (cinematic) | 0.3-0.8 ms | 0.5-1.2 ms (or governor-off) | 0.1-0.2 ms |
| Static sun (proven) | one-time cost, then **0** | 0 | 0 |

#### Specializer and honesty
- Non-parity only.
- `scene.environment` and `scene.background` from the user are never replaced; auto-IBL fills only absence, as today.
- Provenance records the IBL mode, size, sun source (`scene light <uuid>` or `default`), the atmosphere parameters, and
  whether sun tinting is on.

#### Failure modes and mitigations
- **Several DirectionalLights:** pick the brightest and report the choice.
- **A DirectionalLight used as an indoor key in sky mode:** mode is chosen by preset (studio uses softbox). Interior
  detection (BVH enclosure rays from Top #2) can later suppress the sky.
- **A light below the horizon (night):** the sky goes dark and auto-exposure compensates.
- **Unit-scale misjudgement:** conservative haze thresholds; off in studio.
- **PMREM pops:** prevented by the cross-fade.
- **Double sun:** excluded by construction (no sun disk in the IBL).

#### Why I'm confident
Part (a) is a near one-line seam fix with a guaranteed visible effect, and part (b) is standard practice. Part (c)
reuses atmosphere code that already exists and runs in-repo. The physics (Hillaire 2020) is the same model UE5 ships.
The only real uncertainty is the scale heuristic in (e), which is conservative and switchable.

---

### Top #5 — Compile-time specialized and fused VQ frame graph, with an adaptive quality governor
*(Ideas 27 and 28, with 30 as a variant axis)*

#### Rationale
Tops #1-#4 add roughly 1.5-3 ms on M5-class hardware at 1440p, more on iPhone, as structural estimates. "Ultra-high
performance by default" requires paying for that. This is also where FrankenThreeD's identity as an
*application specializer* matters most.

A runtime post stack (Three.js `EffectComposer`, pmndrs postprocessing, even v1's `executeTextureFrame`) is generic: it
branches on camera type, MSAA and log depth, allocates or binds per frame, and keeps passes separate for flexibility.
FrankenThreeD knows at build time which preset is selected, which camera kinds the app constructs, whether transparents,
skinning, morphs or log depth exist, whether MSAA was requested, and which lights exist (with the new Light shape).
It can emit exactly the frame graph the app needs.

#### Architecture

**(a) Build-time effect graph.** `build_application.mjs` currently copies the full `f3d_visual/*` module list
unconditionally (the list at about lines 1617-1637). Instead, the compiler emits a **frame-graph manifest**
(passes, resources, specialization constants) and bundles only the modules and passes the app uses. Benefits:
- smaller bundles and faster startup;
- WGSL specialized through `override` constants or text specialization, removing dead branches (orthographic, MSAA
  linearization, log depth, motion merge when there is no per-object motion);
- every pipeline created through `create*PipelineAsync` during load from the manifest, so no pass compiles on first use
  (a very visible "janky" moment today when toggling or first showing effects).

**(b) Pass fusion** (concrete):
1. Fold depth linearization into the SPD Hi-Z first level. Saves one full-resolution r32f write and read, about 30 MB
   per frame at 1440p.
2. Depth-normal synthesis is removed by Top #1's G-buffer.
3. Camera velocity folds into motion merge (background only).
4. The TSR resolve also writes the **Karis-weighted half-res bloom prefilter** and the **luminance histogram**
   (workgroup or subgroup atomics) as side outputs. This removes bloom's first full-resolution `rgba16f` read
   (about 30 MB) and auto-exposure's read.
5. RCAS, bloom composite, exposure, AgX, P3 and dither stay fused in `FUSED_FINAL_OUTPUT`.

Net: about 15 passes become about 9, and VQ memory traffic drops roughly 25-35% (structural).

**(c) Bind-group and view caching.** `executeTextureFrame` creates bind groups (and `createView`s) for every dispatch,
every frame, about 15 or more. Cache them by (pipeline, resource generation) and rebuild only on resize or reallocation.
This cuts JS allocation, GC pressure and driver validation, which matters at 120 Hz on iPhone, where a 1-2 ms CPU stall
costs a frame.

**(d) Transient aliasing in `f3d-graph`.** The crate validates hazards (`hazard.rs`) but has no lifetime-based resource
reuse. Add lifetime intervals to `PassGraph::compile` (`schedule.rs`) and alias textures with compatible descriptors
across disjoint lifetimes (the SSR half-res targets, SSGI targets and bloom mips are never live together). That saves an
estimated 30-40% of VQ transient memory, which reduces jetsam risk on iPhone. This moves frame-graph logic into Rust,
as Promise 3 (implementation ownership) wants, rather than growing JS.

**(e) Variant axis for `shader-f16` and `subgroups` (idea 30).** The device already requests both when available
(`three_renderer.mjs:71,690`). The specializer emits f32 and f16 variants of the bandwidth- and ALU-bound passes (TSR
neighbourhood, bloom, SSGI accumulation, composite), picked by `device.features` at runtime. The harness checks the f16
output against f32 within a tolerance.

**(f) Adaptive governor.**
- **Inputs:** per-pass GPU timestamps through `timestamp-query` where exposed. Elsewhere, including Safari if it does
  not expose timestamps, frame pacing from `requestAnimationFrame` deltas and `queue.onSubmittedWorkDone` latency.
- **Controller:** a PI controller with hysteresis and minimum dwell time, targeting the display refresh (120 or 60 Hz).
- **Knobs, in order:**
  1. TSR `renderScale` in [0.5, 1.0], in steps of 0.05;
  2. SSR resolution and roughness cutoff;
  3. SSGI slices and steps;
  4. probe ray budget (Top #2);
  5. cascade resolution and PCSS taps (Top #3);
  6. froxel fog on or off (Top #4).
- **Starting tier:** from a compile-time device-tier table (iPhone, M5, discrete) plus the adapter info.

#### Performance budget (structural estimates)

| Item | M5-class | iPhone | Discrete |
|---|---|---|---|
| Fusion savings (bandwidth) | −0.3-0.6 ms | −0.5-1.0 ms | −0.1-0.2 ms |
| Bind-group caching (CPU) | −0.1-0.3 ms CPU | −0.2-0.6 ms CPU | −0.05-0.1 ms CPU |
| f16 variants (where available) | −0.1-0.4 ms | −0.2-0.6 ms | ~0 |
| Governor overhead | <0.01 ms | <0.01 ms | <0.01 ms |
| Memory (aliasing) | −30-40% of VQ transients | same | same |

#### Combined studio-preset frame with Tops #1-#5 (structural estimates, 1440p output)

| Pass | M5-class | iPhone 17 Pro Max (0.67x) | Discrete |
|---|---|---|---|
| Extra G-buffer writes | 0.2-0.4 | 0.3-0.6 | 0.05-0.1 |
| CSM3 (two-layer cache) + PCSS receive | 0.3-0.8 | 0.5-1.4 | 0.1-0.25 |
| Fused linearize + Hi-Z | 0.05-0.1 | 0.05-0.15 | <0.05 |
| Bitmask SSGI with bent cone (half-res) | 0.3-0.6 | 0.4-0.9 | 0.1-0.2 |
| Probe GI sample (+ update until frozen) | 0.1-0.25 (+0.2-0.8) | 0.15-0.35 (+0.3-1.0) | <0.1 (+0.2-0.6) |
| SSR (half-res) | 0.3-0.6 | 0.4-0.8 | 0.1-0.2 |
| Composite (deferred indirect, GTSO, aerial perspective) | 0.1-0.25 | 0.15-0.3 | <0.1 |
| TSR resolve with side outputs | 0.3-0.5 | 0.4-0.8 | 0.1-0.2 |
| Bloom chain + fused final | 0.2-0.4 | 0.3-0.6 | 0.05-0.15 |
| **Total VQ overhead, GI frozen** | **≈1.9-3.9 ms** | **≈2.7-5.9 ms** | **≈0.6-1.4 ms** |

Against an 8.33 ms frame at 120 Hz, M5-class keeps about 4.4-6.4 ms for scene rasterization. iPhone holds 60 Hz
comfortably; 120 Hz needs governor tier 2 (render scale about 0.5, quarter-res SSR, fewer SSGI slices), declared in
provenance. Discrete GPUs have ample headroom for idea 10 (BVH reflections) later.

These numbers are planning estimates. Before anything is claimed, run the first microbenchmarks: MRT cost, BVH
Mrays/s, and the fused versus unfused TSR side-output pass, on all three device classes.

#### Specializer and honesty
- The governor never runs in parity, and the parity benchmark harness asserts its absence.
- Every enhanced-preset performance figure carries the render-scale histogram and tier changes.
- Fusion and specialization that preserve output exactly could, later and separately, benefit the parity route. That
  would need its own benchmark, and it is never inferred from enhanced-preset numbers.

#### Failure modes and mitigations
- **Fusion raises register pressure and lowers occupancy:** keep the unfused variant selectable, and pick per device
  class from measurement.
- **No timestamps on some browsers:** coarser control with a conservative starting tier.
- **Dynamic-resolution oscillation:** hysteresis plus a minimum dwell time.
- **Variant explosion:** cap the specialization axes and group rare combinations onto generic variants.
- **"Faster but blurrier" surprises:** prevented by reporting the histogram, as rule 7 requires.

#### Why I'm confident
Bind-group caching, pass fusion, async pipeline precompilation, transient aliasing and dynamic resolution are each
standard, low-risk techniques with well-understood payoffs. What is unusual is that FrankenThreeD can choose them **at
build time per application**. That is the project's core thesis applied to visual quality, and it is why it ranks above
idea 20 (texture conditioning, the other strongly compile-time idea): it pays for every other idea, on every device.

---

## 6. Near-misses worth doing right after the top 5

- **Build-time texture conditioning (idea 20).** Zero runtime cost, uniquely compile-time, and it kills normal-map
  sparkle and vanishing foliage. It ranks sixth only because it applies to packed assets alone.
- **Screen-space shadows for all lights (idea 14)** and **material energy upgrades (idea 21).** Both cheap and broad.
- **Local exposure (idea 24).** The "UE5 look" for high-dynamic-range interiors, at about 0.15 ms.
- **BVH reflections (idea 10).** Nearly free to build once Top #2's BVH exists; excellent on discrete GPUs.

## 7. Dependency order (implementation, not ceremony)

1. Top #1: G-buffer, motion, TSR fixes, real-scene harness. Everything else reads its data and is verified by its harness.
2. Top #5 (a-c): manifest, fusion, bind-group cache. This buys back budget before more is spent.
3. Top #3 (stager), then Top #4 (key-aligned IBL first, since it is nearly free, then the atmosphere port).
4. Top #2 (probe GI). It depends on #1's deferred-indirect composite and #3's static/dynamic caster split, and is
   verified against idea 3's path-traced reference.

**Honest expectation.** With all five, static-dominant scenes (the bulk of Three.js usage) get indirect light, shadows,
temporal stability and environmental coherence close to a UE5 Lumen + TSR default, and the path-traced oracle measures
the remaining gap to Cycles instead of asserting it. Fully dynamic scenes (moving lights and geometry everywhere) will
still trail Lumen's dynamic GI. Glossy interreflections and caustics remain Cycles-only. Parity, and every parity claim,
is untouched throughout.
