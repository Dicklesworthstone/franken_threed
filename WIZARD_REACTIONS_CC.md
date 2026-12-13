# WIZARD_REACTIONS_CC — Reveal reaction, blind-spot probe, unified ranking

Author: Claude Code (Opus 5.5), 2026-12-11.

- I read `WIZARD_SCORES_AGY_ON_CC.md` completely (304 lines).
- Every disputed fact below was re-checked against the working tree this session.
- No project source file was modified. `WIZARD_IDEAS_CC.md` is left as written; its errors are acknowledged here, not silently patched.
- All costs are structural estimates (AGENTS.md rule 8).

**AGY's scores of my Top 5, and my one-line reaction:**

| CC idea | AGY score | My reaction |
|---|---:|---|
| #1 VQ v1.5 | 785 | Fair. Five real defects in my G-buffer spec. One AGY objection (renderOrder) is wrong, and the 4-attachment premise is wrong. |
| #4 Coherent environment | 715 | Fair. The time-slicing and dark-scene points stand. The cost magnitude is overstated, and the resolution objection misses where the environment shows up. |
| #3 Auto-stager | 645 | Fair-to-generous. My cache math was wrong by 3–10x. AGY's own ceiling fix is backwards. |
| #5 Fused graph + governor | 530 | Fair. I proposed rebuilding Rust that exists and mis-specified two fusions. The quick wins survive. |
| #2 Runtime BVH probe GI | 470 | Fair as architected. The convergence math (40 s) is correct and damning. AGY's replacement re-imports the very deadlock that sank its own idea. |

---

## 1. Point-by-point reveal reaction

### CC Top #1 — VQ v1.5 (AGY: 785)

#### Concessions (each verified)
1. **`out = direct_emissive * contactShadow` darkens emissives.** This is correct, and it is a regression against
   v1's `emissive_frac` guard, which existed for exactly this reason. My layout merged direct and emissive light in
   `loc0` and then multiplied the sum.
2. **Fog is lost.** r186 applies `scene.fog` in the forward pass. Under my layout, `loc0` is fogged but the deferred
   indirect terms are added *unfogged*, so distant fogged meshes glow. This is a real correctness bug in my spec.
3. **Missing IBL controls.** My composite pseudo-code omitted `envMapIntensity`, `scene.environmentIntensity`,
   `environmentRotation` and the Fdez-Agüera multi-scatter environment term. I had verified that term live in
   `animation_environment_receiver.mjs:28-65,148` and then dropped it from my own composite.
4. **`loc0.a` as the reactive mask clobbers canvas alpha.** `alpha: true` premultiplied canvases would lose their
   coverage. Correct.
5. **`instanceHistory` is the wrong seam.** `three_pass_instances.mjs:1-15` shows it is a deferred WebGL pass-packet
   history, and `three_renderer.mjs:314` passes `null` on WebGPURenderer. I wrote "verify it", and it fails verification.
6. **Re-skinning previous bones in the vertex shader is the wrong mechanism.** Live deformation is a compute "fused
   GPU deformer" (`three_deformation.mjs:1-3`). Ping-ponging its output buffers, as AGY proposes, is the correct seam:
   one extra deformed-buffer allocation and zero extra skinning ALU. Keeping the previous frame's top-N morph indices
   is also a real detail I missed.
7. **Negative mip-LOD bias.** `log2(renderScale)` is mandatory once `renderScale < 1`. I claimed "near-native
   sharpness" at 0.67x without it.
8. **Missed live defects:** SSGI step ordering, the reset gate, Catmull-Rom normalization, the `fo_rcas` LDR no-op,
   `ssgiStrength`, all four CSM3 bugs, the WebGLRenderer HDR bypass, and the "P3 LIVE" self-contradiction. All were
   already conceded in my Phase 5 ledger.
9. **Effort label.** M was wrong. As bundled it is L.

#### Rebuttals (each backed by code or spec)
1. **The renderOrder objection is wrong for r186 semantics.** AGY asks for a forward-indirect fallback "whenever
   `maxOpaqueRenderOrder > minTransparentRenderOrder`". Upstream sorts **within** separate lists:
   - `RenderList.js:324-334` routes `transparent || transmission > 0` items into `transparent` or
     `transparentDoublePass`, and everything else into `opaque`;
   - `RenderList.js:400-404` sorts each list independently;
   - the renderer draws opaque before transmissive and transparent, regardless of `renderOrder`.

   My opaque, then composite, then transparent split reproduces upstream order exactly, so no fallback is needed.
2. **"Core WebGPU `maxColorAttachments = 4`" is wrong.** The WebGPU core default is **8**; 4 is compatibility mode.
   The binding limit is `maxColorAttachmentBytesPerSample` (core default 32). A fifth `rg8unorm` attachment has a
   render-target byte cost of 2, so `8+8+8+4+2 = 30 B ≤ 32`. Reactive coverage and emissive/forward flags therefore fit
   **inside the core baseline**, with no `loc0.a` reuse and no f16 offset tricks. The target browsers also expose far
   more: `safari_metal_capabilities.json:110-111` (8 attachments, 64 B) and `chrome_metal3_capabilities.json:128-129`
   (8 attachments, 128 B).
3. **"Real WebGPU in-flight use-after-destroy hazard" (`gpu_xegtao.mjs:792-794`) is overstated.** `GPUTexture.destroy()`
   takes effect only after already-submitted work completes. Earlier frames' encoders are submitted at
   `gpu_hdr_canvas.mjs:286`, and the resize runs before any use in the current encoder. Retirement behind
   `onSubmittedWorkDone` is good hygiene, not a correctness fix.
4. **"Glossy surfaces explode into mirror confetti" is overstated.** SSR already samples the GGX VNDF stochastically
   (`gpu_hiz_ssr.mjs:122-200`) and fades by roughness (`:299`: `rough_weight` reaches 0 at `maxRoughness`, starting at 0.6x),
   and TSR accumulates the result. Mid-roughness noise is real. But AGY's cure (keep VNDF *and* add a cone-mip blur)
   counts roughness twice, as I showed in Phase 5. I do concede the blind spot: my plan had **no explicit glossy-SSR
   strategy**.

#### Revised architecture
- **Wave-1 prerequisite.** Close the full defect list first, including AGY's catches and my jitter fix at `:525` with
  the one-frame translation test.
- **G-buffer v1.5 layout.** Core-legal at 30 B, with an extended variant on target browsers:

| loc | format | contents |
|---|---|---|
| 0 | `rgba16float` | direct radiance (rgb), **unfogged** for deferred pixels; `a` = true coverage (canvas alpha preserved) |
| 1 | `rgba16float` | octahedral view normal (xy), roughness (z), metalness (w) |
| 2 | `rgba16float` | albedo (rgb), material AO (a) |
| 3 | `rg16float` | per-object motion |
| 4 | `rg8unorm` | `r` = reactive coverage; `g` = flags (forward-indirect, emissive-dominant, non-default `envMapIntensity`) |
| 5 *(only when the limit ≥ 40 B is requested; Safari and Chrome qualify)* | `rg11b10ufloat` | emissive radiance, kept exact |

- **Composite.** Computes indirect light using `environmentIntensity`, `environmentRotation` and ported
  `environment_multiple_scattering()`. It applies contact shadows to **direct light only** (exact with loc5; with the
  core layout, skipped on emissive-flagged pixels). It applies **r186 fog to the summed radiance** from linear view
  depth, which is exact, because r186 fog is `mix(lit, fogColor, f(depth))` on the final colour.
- **Motion.** Deformer output ping-pong, double-buffered instance matrices, and the `f3d-scene` hierarchy drain,
  exported through a one-line `f3d-runtime` export.
- **Glossy SSR.** Mirror-direction rays with cone mips for roughness up to about 0.35; stochastic VNDF with temporal
  resolve above that. Never both on one pixel.
- **WebGLRenderer coverage** becomes its own track. The program route is `null` on HDR canvases
  (`three_renderer.mjs:323`), so it needs either MRT output from the ESSL-to-WGSL program route, or build-time proof
  that the app has no ShaderMaterial. Neither document solved this yet.

---

### CC Top #4 — Coherent light environment (AGY: 715)

#### Concessions
1. **No dark, nocturnal or interior awareness.** Mapping studio to softbox and cinematic to sky floods moody scenes,
   and "auto-exposure compensates" on a night sky lifts the noise floor (`maxExposure = 3.0`). Conceded.
2. **I missed that `createGpuProceduralIblEnvironment` delegates to the fragment path** (`gpu_compute_pmrem.mjs:440-460`),
   and that `COMPUTE_PMREM_PREFILTER_WGSL` is an unused flat-buffer shader with no source mip chain. Raising the size
   to 256² without rewriting it to texture-native compute FIS is real omitted work.
3. **"One mip per frame" is badly imbalanced.** Mip work falls about 4x per level, so frame times sawtooth.
   Work-balanced slicing (one face per frame with all mips, or fixed texel-times-sample tiles) is correct.
4. **Build-time KTX2 baking of a procedural sky is a net loss.** You ship megabytes and a transcoder to save a
   sub-millisecond GPU synthesis from about 3 KB of WGSL. Conceded; withdrawn.
5. **`scene.background === null` on an `alpha: true` embed** must not be painted with sky. Gate on
   `!renderer._compositedAlpha()`.
6. **The froxel shader hard-codes a 90° FOV.** `gpu_atmosphere_froxel.mjs:309` has
   `normalize(vec3(ndc_x, ndc_y, -1.0))` (verified). My single-bullet fog spec was underspecified.
7. **The aerial-perspective scale heuristic** breaks with one giant ground plane. It should use the camera-relative
   distance distribution (depth percentiles from the Hi-Z top mip), not scene bounds.

#### Rebuttals
1. **The cost magnitude of the imbalance is overstated.** At 256², mip 1 is 98,304 texels x 64 samples = 6.29M
   filtered fetches, mostly from small, cache-resident source mips. That is roughly the fetch count of a three-tap
   1080p full-screen pass, about 0.05–0.15 ms on M5-class hardware. It is not "far above 0.3 ms". The defect is p99
   variance, not average budget, and it is fixed by balanced slicing either way.
2. **"128² is virtually indistinguishable from 256²; SSR supplies the crisp reflections" is wrong where it matters.**
   SSR only reflects what is **on screen**, and a softbox or sky reflection is off-screen environment by definition. A
   90° face at 128 px is about 0.70° per texel. On a large low-roughness object (car clearcoat at about 0.03, a chrome
   sphere filling 500 px), reflection magnification exceeds the 128² Nyquist limit and softbox edges visibly soften.
   AGY's own fix list proposes "optional 256² discrete tier", so the remaining disagreement is only the default tier:
   256² on desktop (12.6 MB double-buffered including source) is affordable, and 128² is the mobile default. That is
   what I wrote.

#### Revised architecture
- **Engine.** AGY's texture-native compute FIS PMREM (`texture_cube` source with SPD mips → storage-array prefilter,
  L2 SH, per-device DFG cache, generation-tagged swap), sliced one face per frame.
- **Physics.** Mine:
  - key alignment, and **sun disk excluded from the IBL** while the aureole is kept (`eval_sky_dome` adds a 16x disk:
    `gpu_compute_pmrem.mjs:345-364`);
  - Hillaire atmosphere ported into `executeTextureFrame` for cinematic, with the FOV fix and a jittered, reprojected
    froxel grid;
  - aerial perspective also sampled in the transparent pass.
- **Intensity law.** Continuous rather than five states: environment energy follows measured key irradiance, ambient
  luma and background luma, with AGY's nocturnal floor folded in as a clamp. Exposure clamps follow the same estimate,
  so night skies are not boosted.
- **Background-derived IBL** (Blind spot #3 below) when the app supplies a background texture.

---

### CC Top #3 — Auto-stager (AGY: 645)

#### Concessions
1. **Copy bandwidth and memory.** `3 × 2048² × 4 B = 50.3 MB` per copy is 100.6 MB of traffic. At about 150 GB/s
   that is about 0.67 ms on M5-class hardware, and about 1.7–2.9 ms on a throttled iPhone. My 0.1–0.3 / 0.2–0.6 ms
   was wrong by 3–10x. Two layers of `3 × 2048²` is 100.7 MB of memory. Adopt AGY's `1024² × 3` depth array (desktop)
   or `768² × 3` (mobile), with a lazily allocated working layer, and **skip the copy when a cascade has no dynamic caster**.
2. **Texel snapping is not cache reuse.** At 3 m/s and 60 Hz the camera moves 5 cm per frame, against 0.8–1.6 cm
   texels in cascade 0, so the snapped origin moves 3–6 texels **every walking frame**. My sentence conflated
   anti-shimmer with invalidation.
3. **Compile-time proof is unavailable on the live path.** Neither `cli.mjs` nor `build_application.mjs` invokes
   `f3d-compiler` (grep finds no invocation), and aliased writes (`const s = renderer.shadowMap; s.enabled = …`) evade
   literal matching. "Untouched default" therefore degrades to runtime value equality plus explicit opt-outs, labelled
   heuristic, not proof.
4. **Toggling staging rebuilds the bridge.** `sceneKey` includes `shadowMapEnabled` (`three_renderer.mjs:232`).
   Key on the staging mode at session creation instead.
5. **The interior "roof seals the room" hazard is real.** So is the requirement to cap synthesized casters at
   `maxDraws`, to avoid `THREE_SHADOW_LIMIT`.
6. **`SceneBvh` and `SemanticDependencyGraph` are unnecessary coupling.** The existing preparation traversal in
   `three_scene.mjs` suffices.

#### Rebuttals
1. **AGY's ceiling fix is backwards.** It proposes "front-face culling on synthesized casters … lets sunlight pass
   through inward-facing inverted-box ceilings". But r186's default `shadowSide` for FrontSide materials renders
   **back** faces into the shadow map (front faces culled, to reduce acne). An inward-facing ceiling, with its normal
   pointing down into the room, presents its **back** face to an overhead light, so front-face culling **renders it
   and it still blocks**. Letting light through would require culling back faces, which reintroduces acne on every
   closed mesh. The correct guard is **measured shadow coverage**:
   - the composite counts shadowed versus lit receiver pixels for the synthesized light with a workgroup-reduced
     atomic;
   - the count is read back asynchronously (`mapAsync`, one or two frames of latency);
   - if the shadowed fraction exceeds about 85% while the camera lies inside the casters' convex bound, synthesized
     casters above the camera are suppressed and `staging.shadows.suppressed = 'interior-occlusion-guard'` is reported.

   A sealed room *is* physically dark. The guard preserves author intent and labels the deviation.
2. **AGY's guard band does not fully fix the static hit rate either.** AGY's own design re-anchors cascade 0
   "every ~4–8 frames", and every re-anchor re-rasterizes all of cascade 0's static casters.

#### Revised architecture
- **Policy and engine.** My policy layer (zero JS-visible mutation, untouched-default upgrades, top-1 spot fallback,
  `--visual-staging`), driving AGY's CSM3 engine with the four bug fixes and the three-layer depth array.
- **Toroidal scrolling per cascade.** When the snapped origin moves by (dx, dy) texels, copy the overlapping static
  region shifted by integer texels (`copyTextureToTexture` with offsets, or a compute shift), and rasterize only the
  newly exposed L-shaped strip, culled to the strip's light-space AABB. Cost scales with the strip area, about
  `(|dx| + |dy|) / tile` of the layer, rather than the full layer. This fixes my 0% hit rate and AGY's cascade-0 thrash.
- **Guards.** The interior coverage guard; promotion backoff for intermittently moving objects; the full
  static-signature versions (geometry, skin, morph, instance matrix, `drawRange`, clipping planes, `uvTransform`,
  `baseColor`), which AGY usefully extended from my catch.

---

### CC Top #5 — Fused graph + governor (AGY: 530)

#### Concessions
1. **I proposed rebuilding existing Rust.** `crates/f3d-gpu/src/aliasing.rs` (`alias_transient_textures`) and
   `crates/f3d-gpu/src/telemetry.rs` (`TelemetryRing`) already exist. Wire them; do not duplicate them in `f3d-graph`.
2. **The 13-tap Karis prefilter inside the TSR resolve is algorithmically invalid.** It needs a 2-pixel apron of
   neighbouring workgroups' outputs within the same dispatch. A 2x2 Karis box is workgroup-local but shimmers more.
   Withdrawn; bloom keeps its own downsample.
3. **Folding linearization into SPD needs five storage textures** (core limit 4). AGY's better alternative is to
   inline the linearization from `texture_depth_2d` when `sampleCount == 1`, deleting the full-resolution r32f
   write and read.
4. **Safari has no `subgroups`** (absent from `safari_metal_capabilities.json`). Safari **does** expose
   `timestamp-query` (`:77`). `adapter.info` is redacted (Chrome `device: null`, `:51`; Safari `"apple"`, `:48`).
   So: drop subgroups from the Apple path, use `TelemetryRing`, and use no product-tier table.
5. **I missed the four submits per frame** (`gpu_hdr_canvas.mjs:286,297` plus `animation_bloom.mjs:707` and
   `animation_output.mjs:573`).
6. **Dynamic resolution needs pre-allocated maximum-extent textures with clamped active-rect UVs.** Without them,
   every scale step reallocates and resets history. I also double-counted the depth-normal and camera-velocity pass
   deletions already credited to Top #1.

#### Rebuttals
1. **Rule 0.1 is not about optimization.** It targets process porn: ceremony that ships nothing. The governor is not
   ceremony. AGY's real point stands, though: **measure before building the controller**. So the governor is deferred
   until `TelemetryRing` captures real studio and cinematic scenes.
2. **`shader-f16` is worth keeping.** It is exposed on both target browsers, and f16 runs at double rate on Apple GPUs.
   Variants are gated on `device.features.has('shader-f16')` and validated against f32 in the harness.

#### Revised architecture
Two parts:
- **Wave 1 quick wins.** Single encoder and single submit with the real fused final pass; cached views and bind groups
  keyed on `(resizeGen, historyFlip)`; ring-buffered uniforms; preset tree-shaking of the `f3d_visual/*` copy list in
  `build_application.mjs`; `alias_transient_textures` wired through a JS-side lifetime table; inline depth
  linearization.
- **Later.** The f16 variants, and the governor (render scale on max-extent textures, then effect tiers). Its starting
  tier comes from warm-up timestamps, not adapter strings.

---

### CC Top #2 — Runtime BVH probe GI (AGY: 470)

#### Concessions (decisive)
1. **The convergence math is wrong by about 10x.** `1 − 0.97^k = 0.9` gives k = 75.6 updates per probe. At 32 frames
   per sweep that is 2,419 frames, **40.3 s at 60 Hz**. My "fully converged in 3–5 s" was simply wrong. The fix is
   progressive `1/N` averaging from reset (with α clamped at 0.03 for steady state), but that does not rescue the rest.
2. **The feature gate is wrong.** Compute `textureStore` to `rg16float` or `rg11b10ufloat` requires
   `texture-formats-tier1`, not `rg11b10ufloat-renderable`. Mitigation: both target browsers expose tier1
   (`safari…:75`, `chrome…:84`), and `R186_GPU_FEATURES` already requests it (`three_renderer.mjs:72`). So the fix is
   the gate, and `rgba16float` remains the fallback.
3. **Memory and bundle.** A 100 MB BVH at the 1M-triangle cap is unacceptable on iPhone. Shipping prebuilt BLASes
   breaks standalone HTML (the current Wasm is about 2.6 MB).
4. **Build time.** My 100–300 ms covered binned SAH only. With boundary-preserving QEM over 1M triangles in
   single-threaded Wasm, 2–6 s and 150–300 MB of peak heap is plausible.
5. **Texture atlases.** A material's 1x1 mip averages a trim sheet or atlas to grey, destroying the colour bleed that
   sells GI.
6. **Placement.** An AABB grid fails with a 400 m ground plane: about 25 m spacing, so no probes inside rooms. One
   1024² GI shadow map gives about 20 cm texels at 200 m, which leaks.
7. **Smaller points.** The atlas memory was undercounted 2–3x. Load-time bursts risk the GPU watchdog. OPFS is
   unavailable in some contexts. The true scope is XXL.

#### Rebuttal: AGY's replacement does not resolve the deadlock
AGY recommends "offline build-time `TriangleBvh` baking plus an offline air-probe lattice". That needs world
transforms, lights and instanced geometry **as evaluated by the app's startup code**. No build-time evaluator exists:
- `startup_boundary.mjs` is an AST classifier;
- the build never invokes `f3d-compiler`;
- `partial_eval.rs:1-14` forbids snapshotting and marks network responses and random values unbound.

AGY's own head-to-head concedes that my design handles "*runtime-loaded* dynamic glTF scenes" and AGY's does not. So the
mutual sub-500 scores are both correct:
- **AGY's bake** cannot see most real scenes;
- **my tracer** cannot afford them.

That is the deadlock. It is resolved by a third path that needs **neither** a build-time evaluator **nor** a runtime
BVH: Blind spot #1 below.

#### Revised architecture (what survives from Top #2)
- **The composite maths:** occluded bitmask sectors take screen radiance, and unoccluded sectors take far-field
  irradiance along the bent normal; plus rough-specular normalization `luma(E_far) / luma(E_env_SH)`.
- **Provenance:** GI state (`cold`, `converging`, `frozen`), with falsifiable kill thresholds.
- **Emissive surfaces as emitters.**
- **AGY's asset-local Channel A** (AO, sky exposure, bent normal for packed GLBs) as a high-frequency occlusion input.

Everything that feeds `E_far` is replaced by the raster ray-bundle surfel GI.

---

## 2. Steelman: AGY's indispensable contributions

1. **The live-defect closure list.** `fo_rcas` LDR no-op; SSGI velocity order and reset; Catmull-Rom normalization;
   `ssgiStrength`; synthesized roughness 0.25 with Fresnel-free SSR (up to 60% reflection on matte surfaces); dead P3
   wiring; and above all the **WebGLRenderer HDR bypass**, which silently excludes most of the corpus from VQ today.
   None of the visual work matters until these land.
2. **The CSM3 engine.** The 288 → 320 B uniform fix, overlapping cascades, an orthographic (not perspective) penumbra,
   a three-layer `texture_depth_2d_array`, a per-cascade static/dynamic split that **samples the static layer directly
   when no dynamic caster exists**, a lazy working layer, and texel-scaled normal bias. It is the right shadow engine
   under my staging policy.
3. **Compute FIS PMREM with generation-tagged swaps.** A texture-native cube with SPD mips, Colbert-Křivánek mip
   selection, L2 SH, a per-device DFG cache and back-buffered publication. Together with the **dark-scene intensity
   guard**, this makes environment synthesis cheap enough to track lights and safe for moody scenes.
4. **Motion and TSR plumbing.** Ping-pong of the fused deformer's outputs (the correct live seam), top-N morph-index
   history, the MarchingCubes sentinel, prev = cur on spawn, one snapshot per presented frame, negative mip-LOD bias,
   and maximum-extent pre-allocation for dynamic resolution. AGY also found the existing `f3d-gpu` aliasing and
   telemetry.

---

## 3. Blind-spot probe: high-impact ideas neither of us proposed

### Blind spot #1 — BVH-free, evaluator-free off-screen GI: raster "ray-bundle" surfel radiosity
**What it is.** Replace ray tracing with **rasterization plus sorting**:
- capture the static scene as surfels with the existing raster pipeline;
- estimate visibility along many random global directions by projecting surfels onto a plane perpendicular to each
  direction and linking them into per-cell depth-sorted lists. Each adjacent pair in a list is a mutually visible pair
  along that direction.

This is the "global ray bundle" family (Szirmay-Kalos), and to my knowledge it is the structure Blender's EEVEE-Next
irradiance-volume baker uses: surfel capture plus per-direction surfel lists. It is Blender-pedigree GI with no BVH.

**Pipeline** (all WebGPU raster and compute, new WGSL beside `gpu_texture_visual_pipeline.mjs`):
1. **Surfel capture.** Render the static draw lists (from `three_scene` preparation) orthographically along three axes
   over a capture box, **with no depth test**, using the material's real textures (atlases and trim sheets sample
   correctly: no 1x1 collapse) and alpha test. Each fragment atomically appends a surfel (position, normal, albedo,
   emissive: about 32 B) to a storage buffer, keeping only fragments whose normal is best aligned with that capture
   axis, to avoid duplicates. Spacing `s` is set from a budget (desktop about 256K surfels, iPhone about 128K, so
   8 MB / 4 MB at most).
   - *Compat fallback* (no fragment-stage storage): depth-peeled orthographic MRT plus compute extraction.
2. **Per direction d** (seeded spherical Fibonacci or Halton, deterministic):
   - project the surfels to a 2D grid perpendicular to d, with cell ≈ 1.5s;
   - atomically push them onto per-cell lists, then insertion-sort each short list by depth (average length is the
     depth complexity, about 2–10);
   - for each adjacent pair, the surfel facing +d receives the radiance of its neighbour facing −d, and vice versa.
     List ends receive sky or IBL radiance in that direction, which gives sky occlusion for free.
3. **Radiance** = emissive + direct + albedo x running irradiance. Direct sun visibility uses **one list along the sun
   direction**: the first surfel facing the sun is lit and later ones are shadowed. That gives exact sun shadowing at
   surfel resolution with no GI shadow map and none of the 20 cm-texel leaks AGY rightly attacked.
4. **Probes.** Probe sample points are inserted into the same lists as two-sided receivers. They are **placed from
   the surfel distribution** (cells near surfels only, a sparse brick map), not the scene AABB, which fixes the
   400 m ground-plane failure. Per-direction neighbour distances give DDGI-style Chebyshev visibility.
5. **Accumulation** is a running `1/N` mean (no 0.97 hysteresis). Each direction delivers one sample to **every**
   surfel and probe at once, which is the key efficiency over per-probe ray tracing. When the static set and lights
   are unchanged, the result **freezes** at zero cost. When a light changes, only the direct term is recomputed (one
   sun list), and accumulation restarts progressively.

**Why it breaks the deadlock.**

| Requirement | Status |
|---|---|
| Build-time scene evaluator | **Not needed.** It runs at runtime on whatever the app built, including network-loaded glTF and `Math.random` layouts. |
| GPU BVH, QEM decimation, SAH builder | **None.** Memory is about 10–18 MB (surfels, list heads and next pointers, probe atlas), against 100 MB or more for a BVH. |
| Real material textures | **Yes**, sampled at raster time. |
| Noise | Low and deterministic given the seed; no Monte Carlo per-probe ray noise. |

**Performance (structural estimates).** At 200K surfels, one direction is about 3–4 compute passes over N, roughly
0.05–0.1 ms on M5-class hardware (atomic-bound). At 8 directions per frame, 256 directions take 32 frames, about
0.5 s, for full angular coverage. Multi-bounce settles in about 2–3 coverages, so roughly **1–2 s to a near-converged
image**, against the 40 s my DDGI would actually have needed. The frozen cost is 0 ms. Shading is the same half-res
probe sampling as before, about 0.1–0.25 ms. Capture is three no-depth-test orthographic passes over the static draws,
once per static-set change.

**Honesty and failure modes.**
- Non-parity only. GI state goes into provenance.
- Walls thinner than about 1.5s leak; the capture resolution floor is reported.
- Large worlds need a camera-centred capture box with amortized re-capture.
- Dynamic objects receive GI but do not contribute.
- Fragment-stage storage needs `maxStorageBuffersInFragmentStage > 0`, which holds on Chrome and Safari Metal; the
  compat fallback covers the rest.
- **Kill test first:** a Cornell box plus a sponza-class microbenchmark of surfels per millisecond on iPhone and M5.

### Blind spot #2 — Idle progressive refinement with converged-frame reuse (the "Cycles viewport" behaviour)
**What it is.** When the camera, the scene and all time-varying inputs are unchanged, stop re-rendering the same
noisy frame:
1. **Accumulate.** Each idle frame gets fresh jitter and new stochastic seeds for SSGI slices, SSR rays, PCSS
   rotations, and later GI directions. TSR blends with a running `1/N` weight instead of its fixed blend, so the image
   converges to the exact average of N frames: effectively N-spp AO, GI and soft shadows plus N-fold supersampled
   anti-aliasing.
2. **Freeze.** After N_max frames (for example 64), **re-present the converged image** with zero GPU work until
   anything changes.

**Why it matters.** Product viewers, configurators, archviz and data scenes spend most of their time with a still
camera. Users read a converged, noise-free, supersampled still as "rendered", exactly like the Blender or Cycles
viewport settling. It is the cheapest possible path to Cycles-like stills, and idle GPU cost drops to about 0 ms,
which is a real battery and thermal win on iPhone. Neither document proposed it.

**Seams.**
- **Idle detection** uses the renderer's existing preparation-time version tracking (matrix, geometry, material and
  texture versions in `three_scene.mjs` preparation) plus camera matrices, canvas size, uniform-buffer contents, video
  and canvas textures (always dirty), and **auto-exposure convergence**: hold until adaptation settles.
- **Fail-safe:** any unknown or untracked input counts as not idle.
- **TSR** gets a `progressiveN` uniform. The stochastic passes already take `frameIndex` (`:1101,1129,1144`).

**Honesty.**
- Non-parity only.
- `renderer.info` reports **actual** GPU work, so reused frames show zero draws; `info.f3d.idle = {converged, n}`
  explains why.
- It never claims a frame-time speedup; idle reuse is excluded from benchmark windows.
- It is an opt-out via `--visual-idle-refine off` for apps that poll `info` counters.

### Blind spot #3 — Background-derived IBL, so objects reflect the world they sit in
**What it is.** Many Three.js scenes set `scene.background` to a cube or equirect skybox but leave
`scene.environment = null` (r186 never lights with the background). VQ v1, and both of our plans, would then light the
scene with a *procedural studio or sky* that contradicts the visible backdrop: a chrome car reflecting softboxes in
front of a forest panorama. The fix:
- **Texture background:** when `scene.environment` is null and `scene.background` is a texture, PMREM the background
  itself, honouring `backgroundRotation` and `backgroundIntensity` semantics, through the compute FIS path.
- **Colour background:** tint the procedural rig's horizon and ground toward it, energy-normalized.

**Seam.** The `if(!selectedEnvironment)` branch at `three_scene.mjs:1566`. A source-texture path already exists
(`createGpuAnimationEnvironment(device, panoTex, …)` at `gpu_compute_pmrem.mjs:454`).

**Cost.** One prefilter per background change (about 0.3–0.7 ms once); zero per frame.

**Honesty and failure modes.**
- Non-parity only; the user's `scene.environment` always wins.
- `info.f3d.visualPreset.autoIblSource = 'scene.background'`.
- An LDR sRGB skybox lacks true sun energy. Do *not* fabricate HDR highlights by default; at most an opt-in highlight
  expansion, labelled.

*(Honourable mention, not counted: MikkTSpace tangents generated at build time for packed GLBs without TANGENT, as a
GPU-only stream. Normal maps baked in Blender or Substance assume MikkTSpace, and r186's derivative TBN shows seams on
mirrored UVs. It needs a hidden-attribute path so JS-visible geometry is unchanged.)*

---

## 4. Final priority ranking: unified waves, in strict execution order

| Wave | Content | Why it is in this position |
|---:|---|---|
| **1. Correctness and measurement closure** | The full verified defect list: AGY's catches (RCAS, SSGI order and reset, Catmull-Rom, `ssgiStrength`, roughness and Fresnel SSR, P3 wiring, the CSM3 320 B and seam fixes) plus CC's (TSR unjitter at `:525` with the translation test; `buildStaticShadowSignature` versions; the `specializer.rs` `alpha` fix with a Naga gate). Single submit and cached bind groups. Real-scene dual-browser harness with FLIP, `TelemetryRing` timestamps, and parity WGSL-hash and zero-pixel-diff guards. | Today's studio and cinematic output is visibly wrong on real scenes, and nothing else can be evaluated honestly until it is fixed and measured. |
| **2. Thin G-buffer v1.5 and WebGLRenderer coverage** | The 30 B core layout (≤40 B extended, with exact emissive in `rg11b10ufloat`) with deferred indirect light for standard materials. Composite carries fog, `environmentIntensity` and rotation, multi-scatter IBL, and contact shadow on direct light only. Canvas alpha preserved; reactive mask in `rg8unorm`. Motion: deformer ping-pong, instance double-buffering, hierarchy drain. TSR at render scale with mip bias and max-extent textures. GTSO bent-normal specular occlusion. Split glossy SSR (mirror plus cone, or VNDF plus temporal). The WebGLRenderer route via program-route MRT or a ShaderMaterial-free admission proof. | It unlocks every later effect, and the WebGL route decides whether most apps see VQ at all. |
| **3. Shadows by default** | CC's staging policy, labelled heuristic, driving AGY's CSM3 engine: depth array, lazy working layer, toroidal scrolling, promotion backoff, interior coverage guard, `maxDraws` cap, staging-stable `sceneKey`. Plus build-time texture conditioning (Toksvig roughness mips, coverage-preserving alpha mips, Kaiser filtering) in `f3d-assets`. | Shadows are the largest default-off gap. Texture conditioning is zero-runtime and independent. |
| **4. Coherent environment and idle refinement** | AGY's compute FIS engine with CC's physics: key alignment, no sun disk in the IBL, 128² mobile and 256² desktop, a continuous energy law with a nocturnal floor, the alpha-embed gate. **Background-derived IBL** (Blind spot #3). Hillaire atmosphere and jittered froxels for cinematic, with the FOV fix. **Idle progressive refinement** (Blind spot #2). EON diffuse and local exposure as cheap riders. | Cheap, broad and coherent. Idle refinement makes product and archviz stills read as "rendered". |
| **5. Off-screen GI without a BVH or evaluator** | **Raster ray-bundle surfel radiosity** (Blind spot #1), gated on its iPhone and M5 microbenchmark. Bitmask-sector composite and rough-specular normalization. Emissive surfaces as emitters. AGY's asset-local Channel A bakes as high-frequency occlusion. Governor and f16 variants only after Wave 1–4 timestamps show where frames miss budget. | It closes the largest remaining perceptual gap (indirect light) on a path both reviews' objections leave standing. It goes last because it consumes Wave 2's deferred-indirect slot and Wave 3's static-set tracking. |

**Standing honesty constraints across all waves:**
- `--visual-preset parity` is byte-identical.
- No enhanced-preset number is ever presented as a parity speedup.
- Every resolution, update-rate, staging or idle-reuse decision is recorded in provenance.
- Goldens come only from independent references (path-traced, supersampled, or Blender Cycles), never from the candidate.
