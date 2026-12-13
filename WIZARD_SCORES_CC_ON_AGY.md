# WIZARD_SCORES_CC_ON_AGY: adversarial scoring of `WIZARD_IDEAS_AGY.md`

Reviewer: Claude Code (Opus 5.5), 2026-12-11. I read all 638 lines of `WIZARD_IDEAS_AGY.md`. Every
repository claim marked "verified" below was checked against the working tree this session. No
project source file was modified. As in both wizard documents, all frame-time figures are structural
estimates, not measurements (AGENTS.md rule 8).

**Conflict-of-interest note.** I wrote the competing `WIZARD_IDEAS_CC.md`. To keep this honest, the
ledger records every place where **AGY was right and I was wrong**. There are several, and some are
material.

---

## 1. Summary score table

| My rank | AGY rank | AGY idea | Score | Verdict |
|---:|---:|---|---:|---|
| 1 | 1 | #1 Live thin MRT, per-object and deformed motion, VQ v1 defect closure | **790 / 1000** | **Adopt with major modifications.** Its jitter "fix" targets dead code and endorses the live bug. The WebGLRenderer admission plan contradicts the program-route code. |
| 2 | 2 | #11 Compiler-partitioned auto-CSM3 with static/dynamic split cache and temporal PCSS | **745 / 1000** | **Adopt with major modifications.** It only fires when the app already enabled shadows. Cascade-0 recentering causes periodic full static rebuilds. Copy cost is understated. |
| 3 | 5 | #16 Scene-intent auto-director with sun-locked compute FIS PMREM | **640 / 1000** | **Adopt with major modifications.** Keep the FIS compute path and the dark-scene guard. Replace the brittle five-state classifier, drop the 16x sun disk from the IBL, and raise the resolution above 64². |
| 4 | 4 | #10 Shared SPD HDR pyramid with roughness-coned glossy SSR | **590 / 1000** | **Defer.** It blurs roughness twice (VNDF rays plus cone mip). A bloom built on previous-frame history would lag. Its priority is overstated. |
| 5 | 3 | #6 Build-time static multi-bounce GI and bent-normal bake | **440 / 1000** | **Defer.** Salvage only the asset-local AO and bent normals. The whole-scene bake needs a build-time scene evaluator that does not exist, collides with Plan §4.8, and captures only about half the indirect energy in bright interiors. |

---

## 2. Codebase fact-check ledger

"CC" means my own document. Verdicts are based on code read in this session.

| # | Claim | AGY says | CC said | What the code shows | Who was right |
|---|---|---|---|---|---|
| 1 | **TSR jitter sign** | `gpu_taa_rcas.mjs:52` `applyProjectionJitter` adds `+2·jy/H`, which is "opposite" `three_scene.mjs:1709`. `three_scene` "matches `TEX_TSR_TAA_RESOLVE_WGSL:525`". Proposes negating line 52. | The resolve unjitter appears inverted, giving a doubled jitter (pending a one-frame test). | `applyProjectionJitter` has **no live caller**: grep finds only `gpu_taa_rcas.mjs` and `gpu_taa_rcas.test.mjs`. The live path is `gpu_hdr_canvas.mjs:241` → `three_scene.mjs:1709-1711`: `clip.row0 += (2jx/W)·w` and `clip.row1 += (−2jy/H)·w`. That moves content by **+jx px right and +jy px down** in framebuffer/texture space, since NDC y is up and the framebuffer is y-down. The correct unjitter samples `uv + j/in_dim`. Line 525 samples `uv − j/in_dim`, an error of 2j. **The x axis has no y-flip ambiguity, so the bug cannot be a convention mismatch.** The TSR uses the same `haltonJitterPx(frameIndex)` index (`gpu_hdr_canvas.mjs:284`, `visualFrameIndex++` is post-increment), so this is not an index mismatch either. | **CC.** AGY's sign observation is literally true but concerns a dead helper. Its conclusion that the live resolve is consistent is wrong, and its "fix" would leave the most visible TSR defect in place. |
| 2 | `crates/f3d-gpu/src/aliasing.rs` | `alias_transient_textures` exists. Use it for 35–45% transient VRAM savings. | `f3d-graph` has no lifetime-based reuse. Proposed adding it to `PassGraph::compile`. | `aliasing.rs:1-8,164` contains lifetime-interval greedy packing over `f3d-graph::ExecutionPlan`, excluding canvas, history and readback textures. `TelemetryRing` also exists (`f3d-gpu/src/telemetry.rs`). The JS VQ pipeline consumes neither. | **AGY.** My Top #5(d) proposed rebuilding something that already exists. It needs wiring, not authoring. |
| 3 | `CSM3_SHADOW_UNIFORM_BYTES` | Declares 288, but `struct Csm3Shadow` is 320 bytes. | Not mentioned. | `animation_shadow_receiver.mjs:7` is `288`. The struct at `:18-30` is 3×mat4 (192) + 6×vec4 (96) + options (16) + texel (16) = **320**. A 288-byte binding is below `minBindingSize`, so validation fails. The "compile-only" showcase check never binds it. | **AGY.** CSM3 would fail on its first live bind. I missed this. |
| 4 | Routed `WebGLRenderer` skips the VQ post chain | `_shaderEncodedOutput = true` (`three_renderer.mjs:3022`) makes `_wantsHdr` false unless `_hdrFallback`. | Not mentioned. My whole document implicitly assumed every routed app gets VQ. | Verified at `:847-849` and `:3022`. **Most upstream examples use `WebGLRenderer`, so VQ v1 is effectively WebGPURenderer-only.** AGY understates the fix, though. With `owner._hdr` set, `program:` support is `null` (`:323`), so ShaderMaterial programs, program shadows, program PMREM and program transmission all go away. Admitting WebGL into the HDR canvas therefore switches every draw to the core material route. | **AGY** on the gap (I missed it entirely). **CC/nobody** on the fix: AGY's mitigation ("split custom-program draws onto a single-attachment view") is impossible while the program route is disabled on HDR canvases. |
| 5 | Build-time scene reachability for GI baking | A build-time Rust bake over "compiler-proved static scene geometry", with transforms, lights and materials known offline (confidence 78%, while conceding "before F3D-12b matures"). | No scene snapshot at build. `startup_boundary.mjs` is AST-only. | `startup_boundary.mjs:1-15` is a four-way AST classifier and evaluates nothing. `partial_eval.rs:1-14`: "Specialization is partial evaluation with an explicit environment, **not snapshotting**." Network responses, clock and random values are **unbound by default**, and capture data "NEVER" bakes runtime values. `bundle_reader.rs` turns module-graph JSON into `SemanticIr`, with no world matrices, geometry instances or evaluated light parameters. | **CC.** The whole-scene bake has no producer for its inputs, and GLTF-over-network or `Math.random` layouts are explicitly unbakeable under §4.8. Asset-local bakes of packed GLBs are compliant. |
| 6 | Crate budgets | `f3d-scene` has "18,152-line headroom". New Wasm exports go through `f3d-runtime/src/hierarchy.rs`. | `f3d-runtime` is over budget, so keep exports thin. New Rust goes in `f3d-scene`/`f3d-shader`. | `scripts/line-count.sh` (run earlier this session): `f3d-runtime` is **36,053 / 12,000 (3x over)**, `f3d-scene` 6,848 / 25,000 (headroom 18,152, matching AGY). AGY routes the motion-pair serializer, the intent fallback and the F3GI reader through `f3d-runtime` without mentioning the overage. | Both are right on `f3d-scene`. **AGY is silent on `f3d-runtime`'s 3x overage**, a budget-awareness gap. |
| 7 | SSGI velocity ordering and stale history | SSGI (step 5) reads last frame's `r.camVel`. `prevHdrTexture` is gated on `framesExecuted === 0`. `prev_hdr` is sampled without reprojection. | Not mentioned. | Verified: `gpu_texture_visual_pipeline.mjs:1116-1134` passes `objectMotionTexture ?? r.camVel`, but `r.camVel` is written only at `:1208-1218`. `:1120` uses `framesExecuted === 0`. `gpu_xegtao.mjs:671` samples `prev_hdr` at the current `sample_uv`. | **AGY.** I missed it. |
| 8 | `fo_rcas` | A no-op on LDR, and unguarded on HDR. | "RCAS runs on unclamped HDR; its formula assumes [0,1]." | `:679-681`: `lobe_hi = (mx−1)/max(4mn−4, −1e−5)`. For `mn < 1` the denominator is `−1e−5`. For `mx < 1` the numerator is negative, so `lobe_hi` is huge and positive, `weight` clamps to 0, and **no sharpening happens on any pixel whose neighbourhood luma is below 1**. In live `hdrPassThrough` mode it runs pre-tonemap, so most of the image is never sharpened. On HDR it uses only `lobe_lo`, with no output clamp, so halos are possible. The correct reference is `gpu_taa_rcas.mjs:424-434`. | **AGY.** My diagnosis was the wrong failure mode. |
| 9 | Unnormalized 5-tap Catmull-Rom | The four dropped corner weights are not renormalized. | Not mentioned. | `:507-513` has no `weight_sum` divide. `gpu_taa_rcas.mjs:281-282` has one. My quantification: the dropped corner mass is `(w0+w3)ₓ(w0+w3)ᵧ`, which is 0 at pixel-aligned offsets (static camera) and about 1.56% at half-texel offsets. Under motion, with the 0.06 blend, the uncorrected equilibrium bias would be roughly −20%, but the YCoCg clamp bounds it. The effect is real but moderate: mild dimming of gradients during motion. | **AGY.** |
| 10 | Orthographic and asymmetric frustum constants | `:1038-1039` ignore `projScale`/`projOffset`/`orthoHalf*`. | Same. | Verified. `gpu_hdr_canvas.mjs:275` computes `extractVisualCameraAndLightParams` and spreads it in, and `executeTextureFrame` discards those parameters. | **Both.** |
| 11 | Synthesized-normal roughness 0.25, and SSR without Fresnel in the non-MRT branch | Hard-coded `default_roughness = 0.25`; "wet glossy SSR on matte stone". | I flagged depth-synthesized normals, but not roughness or Fresnel. | `:1080` writes `dnF[4] = 0.25`. Studio `ssr.maxRoughness` is 0.55, so `rough_weight = 1 − smoothstep(0.33, 0.55, 0.25)` = **1**. The non-MRT composite (`:422-425`) does `mix(rgb, refl, refl.a·0.6)` with **no Fresnel**, so up to 60% of every on-screen surface is replaced by reflection. | **AGY.** This is a major live visual defect that I under-described. |
| 12 | `ssgiStrength` default | 1.0, instead of the preset's 0.85 / 1.15. | Not mentioned. | `:1016` defaults to 1.0. Neither `gpu_hdr_canvas.mjs` nor the camera-parameter extractor passes it. | **AGY.** |
| 13 | SSGI `ensureHalf()` destroys textures immediately | Listed as a bug: should retire behind `onSubmittedWorkDone`. | — | Confirmed (`gpu_xegtao.mjs:790-799`), but **WebGPU defers freeing until already-submitted work completes**. Resize happens before any use in the current encoder, and earlier frames' encoders were already submitted (`gpu_hdr_canvas.mjs:286`). | **AGY overstated it.** At most a style or invariant point, not a correctness bug. |
| 14 | `preferDisplayP3` / `outputColorMatrix` | Dead on the live path. | **I listed the "P3 output matrix" as LIVE.** | The fused pass sets `useDisplayP3` only when `!hdrPassThrough` (`:1298`), and `gpu_hdr_canvas` always passes `hdrPassThrough`. `three_renderer.mjs:795` passes `outputColorMatrix` only from `outputProfile`, which is driven by the app's `outputColorSpace`, never by the preset. | **AGY. CC was wrong.** |
| 15 | Four submits per frame | `gpu_hdr_canvas.mjs:274-305`. | I noted per-dispatch bind groups, not the submits. | Verified: `gpu_hdr_canvas.mjs:286` and `:297`, plus the internal submits at `animation_bloom.mjs:707` and `animation_output.mjs:573`. Also `dispatch()` (`:949-955`) creates a bind group on every call. | **AGY** on the submits; **both** on bind groups. |
| 16 | Procedural IBL takes the fragment path | It delegates to `createGpuAnimationEnvironment`; `COMPUTE_PMREM_PREFILTER_WGSL` is unused. | Not mentioned. | Verified: `gpu_compute_pmrem.mjs:440-460`. The compute WGSL has no non-test consumer. The 49 and 55 pass counts were not independently counted. | **AGY.** |
| 17 | Sun disk in the sky IBL | Keep the 16-nit disk and fix its fireflies with FIS. | Exclude the disk, because the DirectionalLight already carries the sun. | `eval_sky_dome` adds `smoothstep(0.9972, 0.9994, cos)·16 + Mie halo` (`gpu_compute_pmrem.mjs:345-364`). | **CC.** Once AGY aligns the disk to the light, every smooth surface gets two sun highlights: the analytic GGX lobe plus the IBL disk. |
| 18 | CSM3 cascade defects | Disjoint intervals fade to white; a perspective PCSS divisor on orthographic cascades; local `light.position`; unzoomed `fov`. | Not mentioned. | Verified: `three_shadows.mjs:55-56` (local `position`), `:78` (`viewCamera.fov`), and `:139` (`fadeStart` inside a disjoint interval). Blocks at `animation_shadow_receiver.mjs:88-104` mix toward `1.0`, and `:25` divides by `avg_blocker`. | **AGY.** |
| 19 | Motion blur skipped when `renderScale ≠ 1` | `:1254`. | — | Verified: `enableMotionBlur && inW === outW && inH === outH`. | **AGY.** |
| 20 | Light array capped at 8 | `animation_render.mjs:548`. | Said "typical scenes have fewer than 8 lights" without citing the cap. | Verified: `array<Light, 8>`. | **AGY.** |
| 21 | SSR is "completely undenoised" | Yes. | — | The SSR pass has no temporal or spatial filter (`gpu_hiz_ssr.mjs`). However, its output is composited *before* TSR, which accumulates it (with variance clipping that partly rejects the noise). | **AGY overstated it.** |
| 22 | MSAA default | "Parity keeps `sampleCount = 4`." | — | `three_renderer.mjs:773` uses 4 only when `antialias` or `samples > 0`. AGY's own honesty contract later states "follows user antialias/samples verbatim". | Imprecise in one place, correct in another. Minor. |
| 23 | Other cited seams | `mesh_opt.rs` `encode_octahedral_normal_snorm16`, `layout_naga_validation.rs`, `skeleton.rs`, `codec_policy.rs`, `gpu_skin_morph_compute.mjs`, `three_pass_deformation.mjs`, `bvh.rs` (880 lines) | — | All exist (`mesh_opt.rs:317`; `bvh.rs` is 880 lines). | **AGY.** Its file-level grounding is very accurate. |

**Ledger verdict.** AGY's repo grounding is *more thorough* than mine on live-defect discovery: it got
claims 3, 4, 7, 8, 9, 11, 12, 14, 16, 18, 19 and 20 right where I missed them or got them wrong. It was
wrong on the single most visible temporal defect (claim 1). Its build-time GI premise (claim 5) rests on
an evaluator that does not exist. It overstated claims 13 and 21, and ignored `f3d-runtime`'s budget (claim 6).
My errors were claims 2 (aliasing already exists), 14 (P3 is not live), and the omissions above.

---

## 3. Deep adversarial review of AGY's Top 5

### AGY Rank 1 — Idea #1: live thin MRT, per-object and deformed motion, VQ v1 defect closure
**Score: 790 / 1000. Verdict: adopt with major modifications.**

#### Steelman (where AGY is right, or better than CC)
- **The defect inventory is the best part of either document.** `fo_rcas` is a no-op on LDR; SSGI reads
  last frame's velocity; the Catmull-Rom weights are unnormalized; `ssgiStrength` defaults to 1.0; and
  roughness 0.25 with no Fresnel sprays SSR on every surface. All verified, and all missed or misdescribed by me.
  Fixing just the SSR/roughness and RCAS items yields a visible improvement even before any MRT work.
- **WebGLRenderer coverage.** AGY is the only one who noticed that routed `WebGLRenderer` apps (most of
  the corpus) never reach `gpu_hdr_canvas`. My proposals would have improved only WebGPURenderer apps.
- **Deformed-mesh motion via ping-pong of compute-skinned output positions** (`gpu_skin_morph_compute.mjs`)
  costs zero extra dispatches. That is better than my "double-buffer bone textures" suggestion, which needs
  a second skinning evaluation per vertex.
- **MarchingCubes sentinel** (topology changes each frame, so motion falls back to camera velocity), and
  **spawned objects start with prev = cur.** Both are correct and both are omitted from mine.
- **MSAA invariant.** Never linearly resolve packed G-buffer channels: use `sampleCount = 1` under TAA, or
  gather the nearest foreground sample. That is more precise than my "TSR replaces MSAA, declared".
- **Re-render guard.** Snapshotting `prevWorld` only once per presented canvas frame handles a `CubeCamera`
  rendering earlier in the same frame. I did not cover this.

#### Brutal technical critique
1. **The jitter fix is wrong (claim 1).** AGY's bug #7 edits a function with no live callers and explicitly
   blesses the live resolve sign, which samples at `uv − j` against a projection that shifts content by `+j`
   on **both** axes. Shipped as written, TSR keeps a 2j unjitter error, with sub-pixel swim and blur on static
   frames, while the defect list claims "closed". This is the single most damaging error in the document,
   because it is presented at "Very High (~93%)" confidence.
2. **The WebGLRenderer admission contradicts the code (claim 4).** On an HDR canvas, `program:` is `null`
   (`three_renderer.mjs:323`). Admitting WebGL routes therefore moves *every* draw from the WebGL-semantics
   program route (ShaderMaterial, program shadows with `PCFSoftShadowMap` semantics, program transmission)
   onto the core route. Consequences:
   - (a) ShaderMaterial apps refuse or fall back, which is application-equivalence damage that the
     `_hdrFallback` "sticky" design exists to avoid;
   - (b) shadow and transmission semantics change silently;
   - (c) AGY's mitigation of "split custom-program draws onto `@location(0)` with `loadOp: 'load'`" has no
     program pipeline to run.

   The real fix is either MRT-capable program-route output (the ESSL-to-WGSL lowering emits extra
   locations), or admitting only WebGL apps proven ShaderMaterial-free at build time, with a provenance flag.
3. **A luma-fraction light split as the end state.** AGY concedes the chroma cross-tint but defers RGB
   indirect light to adapters with `maxColorAttachmentBytesPerSample ≥ 40`, which is not portable. The split
   also cannot let SSR *replace* environment specular exactly. AGY's own "attenuate SSR against
   `indirect_part`" still scales a chroma-mixed fraction. The 28-byte layout can carry deferred indirect light
   instead (CC Top #1) without raising limits.
4. **The transparent-pass option "phase 1 with `writeMask: 0`" is wrong for the split design.** Glass
   blended into loc0 changes the colour, while loc2's split still describes the opaque surface behind it, so
   AO and SSR then act on a glass-plus-wall mixture. Only the "after composite" option is correct, and it
   costs an extra load/store of colour and depth on TBDR. That cost appears nowhere in AGY's budget.
5. **Budget optimism.** "+0.11–0.26 ms net at 1080p" ignores the transparent split, the motion-merge
   *and* camera-velocity passes (both are kept), and per-draw previous-matrix uploads for every moved object.
   It is plausible for opaque-only scenes; for real scenes, plan on +0.3–0.6 ms on M5-class hardware.
6. **Rust-first motion routed through `f3d-runtime/src/hierarchy.rs`** grows a crate that is already 3x over
   budget (claim 6). Keep the serializer in `f3d-scene` and expose a one-line export.

#### Head-to-head: light-split MRT (AGY) vs deferred-indirect MRT (CC)
| Axis | AGY light split | CC deferred indirect |
|---|---|---|
| Code reuse | Better: ~60% of the WGSL already exists (`f3d_pack_light_split`, MRT composite branch) | Composite needs PMREM, SH and DFG bindings; forward generator changes |
| Chroma correctness of AO and GI | Cross-tints (scalar fraction) | Exact (indirect light recomputed per pixel) |
| SSR replacing environment specular | Approximate | Exact (re-derived environment specular replaced by the SSR hit) |
| Hook for world-space GI | None (only adds) | Native: `E_far` is the probe slot |
| Complex materials | Uniform | Need a forward-indirect fallback flag |
| Risk | Low | Medium |

**Verdict:** ship AGY's layout first as v1.5a, because it is mostly wiring. Then migrate standard materials
to deferred indirect as v1.5b, before probe GI lands. Carry AGY's defect list, minus its jitter item, plus
CC's jitter fix.

#### Concrete fixes required to adopt
- Replace bug #7 with:
  - a one-frame translation test (render a vertical edge at jitter `(+0.25, 0)` and assert the resolved edge
    lands at the unjittered position);
  - a fix flipping the sign at `gpu_texture_visual_pipeline.mjs:525`;
  - deleting or quarantining the unused `applyProjectionJitter`, which needs user approval because AGENTS.md
    forbids deleting files without permission; a `@deprecated` marker is enough.
- Redesign the WebGL admission around program-route MRT, or around build-time ShaderMaterial-absence proof.
  Report `webglVqAdmitted: true|false` and the reason.
- Make the transparent pass after composite the only option, and budget it.
- Keep the `f3d-runtime` surface thin.

---

### AGY Rank 2 — Idea #11: compiler-partitioned auto-CSM3, static/dynamic split cache, temporal PCSS
**Score: 745 / 1000. Verdict: adopt with major modifications.**

#### Steelman
- **Four verified bug fixes** in code I proposed to wire blind: the 288 → 320 byte uniform, disjoint-cascade
  fade-to-white seams, a perspective PCSS divisor on orthographic cascades, and local `light.position` with an
  unzoomed `fov`. Without these, my Top #1 step D would have failed validation on first bind, then shipped
  bright seams.
- **A three-layer `texture_depth_2d_array`** instead of a 2x2 atlas: 25% less memory, and hardware edge
  clamping removes cross-tile PCF bleed.
- **"No dynamic casters in cascade c, so sample the static layer directly"**: zero copy, zero draws. That is
  better than my always-copy two-layer cache.
- Overlapping cascades with a two-sample band only in the 10% transition zone; per-cascade normal bias from
  texel world size; and a proper orthographic penumbra formula. All correct.

#### Brutal technical critique
1. **It is not "by default".** The trigger is "any ordinary `DirectionalLight` with `castShadow = true`". The
   dominant real-world failure is that **shadows are never enabled**: `castShadow` defaults to false and
   `shadowMap.enabled` is false. Without a staging policy, most zero-setup scenes see no change at all. This is
   precisely the gap CC Top #3 targets.
2. **Recentering thrash.** Cascade 0 recenters "every ~4–8 frames" during camera motion. Each recenter
   invalidates cascade 0's static layer and re-rasterizes **all static casters in that cascade**, so a moving
   camera gets periodic frame spikes proportional to static complexity. That is exactly the cost the cache was
   meant to remove, and the budget's "0.10–0.22 ms" quotes only the steady state. Fix: clipmap-style scrolling
   (copy the overlapping region shifted by whole texels, then rasterize only the newly exposed strip), or
   leave cascade 0 uncached.
3. **The runtime "unchanged for 8 or more frames, so promote to static" heuristic** thrashes on
   intermittently moving objects: a door that pauses, a character idling for 9 frames. Every promotion or
   demotion rebuilds the static layer for the affected cascades. It needs exponential backoff, or must refuse
   promotion for objects with a recent demotion history.
4. **Copy cost is understated.** One 1024² depth32float layer copy is 4 MB read plus 4 MB written. At about
   150 GB/s on M5-class hardware, that is about 0.05 ms per layer, not 0.02 ms, and about 0.13 ms on iPhone.
   This is minor, but it shows a pattern of budgets at or below the bandwidth floor.
5. **Honesty phrasing.** "A dramatic shadow-pass speedup" must be explicitly framed as relative to a naive
   uncached three-cascade baseline *within the enhanced preset*. It must never read as a parity speedup.
   AGY's contract is fine; its rhetoric is loose.
6. **Temporal PCSS relies on TSR resolving rotated noise.** With the live 2j jitter bug (claim 1) and the
   unnormalized Catmull-Rom (claim 9), the noise integrates imperfectly. Rank 2 silently depends on CC's
   jitter fix.

#### Head-to-head: CSM3 on already-shadowed lights (AGY) vs shadows-by-default auto-stager (CC)
AGY has the better **shadow engine**; CC has the better **trigger policy**. My Top #3's two-layer cache was
cruder (always copy, 2x2 atlas, all-or-nothing static set). AGY's per-cascade static/dynamic split with
direct sampling is strictly better, and I would adopt it wholesale. However, AGY's rank 2 delivers nothing
for the majority of scenes that never enable shadows. CC's policy layer (shadow the dominant light; upgrade
only untouched defaults, proven untouched by `MutatorRecord`; never mutate JS-visible state) is what makes
it a default. **Unified answer:** CC's stager policy driving AGY's CSM3 engine.

#### Concrete fixes required to adopt
- Put the stager in front of the engine.
- Replace cascade-0 recentering with scrolling plus strip rasterization, or leave cascade 0 uncached.
- Add promotion backoff.
- Re-budget the copies honestly.
- Gate temporal PCSS on the jitter fix landing, with the static rotation fallback AGY already proposes for
  frames where TAA is off.

---

### AGY Rank 5 — Idea #16: scene-intent auto-director with sun-locked compute FIS PMREM
**Score: 640 / 1000. Verdict: adopt with major modifications.**

#### Steelman
- **The dark-scene insight is real, and I missed it.** `autoIblIntensity: 1.0` floods intentionally dark,
  punctual-lit or neon scenes with studio fill. My policy said to do nothing when there are no lights, but
  punctual-only dark scenes still received full auto-IBL. AGY's `NocturnalLowKey` guard fixes this.
- **Compute FIS PMREM replacing the fragment path** (verified: `createGpuProceduralIblEnvironment` delegates
  to `createGpuAnimationEnvironment`). Colbert-Křivánek solid-angle mip selection with 32–64 samples is the
  right algorithm. It makes sun-tracking updates affordable, where my plan regenerated time-sliced on the
  existing path.
- **A per-device DFG LUT cache**, cleared on device loss, and a **back-buffered swap** tagged with the device
  generation. Both are good lifetime hygiene.
- **Studio softbox yaw aligned to the key light's azimuth.** That is the same conclusion as my Top #4(a).

#### Brutal technical critique
1. **A discrete five-state taste classifier is the wrong abstraction.** Thresholds such as
   `background_luma < 0.03`, `dir_y ∈ [−0.08, 0.14]` and `scene_radius > camera_distance·1.5` turn a continuous
   problem into discontinuous rigs. Schmitt triggers reduce the flicker but not the misclassification:
   - a product shot with a bright background and a high sun becomes `PhysicalDaySky`;
   - an interior with a directional key becomes an outdoor sky.

   A continuous parameterization is more robust: a key-aligned environment whose sky/softbox mix and
   intensity follow measured scene energy (key irradiance, ambient luma, background luma). The dark-scene
   rule then becomes an intensity floor, not a state.
2. **Double sun (claim 17).** Aligning a 16x disk to the analytic DirectionalLight puts two sun highlights on
   every smooth surface, and adds about 5–15% extra diffuse energy. FIS removes the fireflies, not the
   double count. The disk must go, keeping the aureole, whenever an analytic sun exists.
3. **64² stays too soft.** At a 64² face, low-roughness reflections of softboxes are visibly pixelated and
   soft. AGY's own number is 0.31 MB at 64², and 256² is only about 4.2 MB on desktop. Cheap FIS makes 256²
   (desktop) or 128² (mobile) affordable, so there is no reason to keep 64².
4. **One face per frame while the sun moves.** Prefiltering face k requires the *entire* source cube of the
   new rig, because the GGX lobes span faces. The source cube must be synthesized fully first (one dispatch;
   cheap), and only the prefilter can be amortized per face. Mixed-generation faces during the transition
   produce visible seams on rough reflections unless the swap waits for all six. AGY's swap-on-face-5 design
   is correct only if no face is sampled early. That is fine, but the latency is then 6 frames, not
   "zero-hitch tracking".
5. **"Physically calibrated" is unearned.** Without photometric units, rig intensities are taste constants.
   Label them as such in provenance.
6. **A classifier in `f3d-scene` with a Wasm fallback in `f3d-runtime`** adds to the over-budget crate. Ship
   the summary computation in JS glue, or behind the same thin export as the stager.

#### Head-to-head: five-state auto-director with 64² FIS PMREM (AGY) vs 256² key-aligned IBL with Hillaire atmosphere (CC)
AGY wins on **PMREM engineering** (compute FIS, DFG cache) and on the **dark-scene guard**. CC wins on
**physical coherence**: no double sun, a resolution that keeps chrome crisp, and a real Hillaire atmosphere
port that unifies background, IBL and aerial perspective from one model instead of a hand-tuned "Rayleigh-ish"
`eval_sky_dome`. AGY defers the atmosphere to its idea #17 (Wave 2). **Unified answer:** CC's coherence model,
rendered through AGY's FIS compute pipeline, with a continuous energy-based intensity law that includes AGY's
dark-scene floor.

#### Concrete fixes required to adopt
- Drop the disk when an analytic sun exists.
- Default to 256² on desktop and 128² on mobile.
- Replace the five states with a continuous parameterization, keeping explicit `autoIbl` overrides.
- Synthesize the full source cube before amortizing the prefilter.
- Label intensities as non-photometric.
- Keep `scene.environment === null` observable, as AGY already does.

---

### AGY Rank 4 — Idea #10: shared SPD HDR pyramid with roughness-coned glossy SSR
**Score: 590 / 1000. Verdict: defer.**

#### Steelman
- **The trace hardening is good and orthogonal**: capping the Hi-Z skip at the cell width to stop tunnelling
  through thin geometry (`gpu_hiz_ssr.mjs:587-598` verified to skip 4x/2x), backface-hit fade, and a roughness
  term in the bilateral upsample. These are cheap and worth taking regardless of the rest.
- **Previous-frame resolved HDR as the source** gives bounded multi-bounce reflections, and AGY correctly
  handles reset frames.
- **The NPOT odd-border analysis** is careful: the visible guard only covers mip0 → mip1.

#### Brutal technical critique
1. **Roughness blur is counted twice.** The live SSR already samples ray directions stochastically from the
   GGX VNDF (`gpu_hiz_ssr.mjs:544-546`). AGY *keeps* VNDF sampling (it even tightens the lobe bias) and *also*
   picks a mip from the GGX cone. A ray drawn from the lobe already represents the lobe's spread, so filtering
   its hit by the cone footprint blurs again. Glossy reflections come out over-soft and too dim at their peak.
   Choose one approach:
   - **mirror-direction rays plus a cone-mip lookup** (deterministic, noise-free, slightly wrong
     elongation); or
   - **stochastic VNDF rays plus mip 0 plus a temporal/spatial resolve** (Stachowiak-style).

   Mixing them is a known pitfall.
2. **Sharing the pyramid with bloom is a lag bug.** The pyramid is built from *last frame's* history. AGY's
   ideas #28 and #25 reuse it for bloom and glass refraction, so bloom trails fast-moving lights by a frame and
   refraction lags the scene behind glass. Bloom and refraction must come from the current frame.
3. **Priority inflation.** After Rank 1 lands real roughness and Fresnel, the largest SSR defect (claim 11:
   up to 60% reflection on matte surfaces) is *already fixed*. What remains is glossy quality on
   0.15–0.65 roughness surfaces in a half-resolution screen-space effect that misses everything off-screen.
   Ranked against GI, shadows-by-default and environment coherence, this is polish, not a top-5 lever.
4. **Budget at the bandwidth floor.** Building mips 1–6 from 1080p `rgba16float` history reads about
   16.6 MB and writes about 5.5 MB. At about 150 GB/s that is about 0.15 ms, so AGY's "0.09–0.15 ms" sits at
   or below theoretical peak bandwidth. Expect about 1.5–2x that on M5-class hardware and about 0.4 ms on
   iPhone. The claim that "higher mips pay for the pyramid via cache hits" is unmeasured speculation.
5. **A feedback loop with a hard clamp.** Opposing high-F0 metals reflect each other through history.
   AGY's per-channel clamp at 32 bounds it, but introduces visible plateaus on bright emitters seen in
   chrome. A luminance-preserving soft knee is better.

#### Head-to-head: SPD roughness-coned SSR (AGY) vs fused frame graph with governor (CC)
These differ in kind. AGY's buys **glossy reflection quality** in one effect. CC's Top #5 buys **milliseconds
and per-device adaptivity for every effect**, and it is half-built already: `f3d-gpu/src/aliasing.rs` and
`telemetry.rs` exist (claim 2; credit AGY for finding them), and AGY's own idea #2 (single encoder, cached
bind groups, aliasing) is the same idea that AGY ranked 6th. I rank the perf foundation higher, because the
other four winners all spend budget that iPhone at 120 Hz does not have. Glossy cone SSR should follow a
denoise decision (AGY #9 or TSR-integrated), not precede it.

#### Concrete fixes required to adopt (when un-deferred)
- Pick a single SSR integration strategy (my recommendation: mirror rays plus cone mips for roughness up to
  about 0.35, stochastic VNDF plus temporal resolve above that).
- Never feed bloom or refraction from last frame's pyramid.
- Use a luminance-preserving soft clamp.
- Measure the pyramid cost before claiming it is self-paying.

---

### AGY Rank 3 — Idea #6: build-time static multi-bounce GI and bent-normal bake via `TriangleBvh`
**Score: 440 / 1000. Verdict: defer. Salvage only the asset-local "Channel A".**

#### Steelman
- **Zero runtime cost and deterministic output** are attractive, and the engineering detail is serious:
  - Wächter-Binder self-intersection offsets;
  - checked `F3GI` framing;
  - `BuildUnitCache` keying;
  - a runtime guard that drops Channel B (irradiance) on light mutation while keeping Channel A
    (geometry transfer).
- **The separation of light-independent and light-dependent channels is the right structure.** Asset-local
  AO, sky exposure and bent normals for *packed GLB assets* are content-hashed, light-independent and fully
  compliant with Plan §4.8. That part is a genuine, uniquely compile-time win, valid even for dynamically
  placed props.
- The `min(baked_ao, ssgi_ao)` composition (never a product) and weighting by `(1 − ssgi_horizon_coverage)` are
  sensible ways to avoid double counting.

#### Brutal technical critique
1. **No producer for the inputs (claim 5).** A whole-scene bake needs world transforms, light parameters and
   instanced geometry *as evaluated by the app's startup code*. FrankenThreeD has no build-time scene evaluator:
   - `startup_boundary.mjs` is an AST classifier;
   - `bundle_reader.rs` yields `SemanticIr`, with no world matrices;
   - `partial_eval.rs` states that specialization "is partial evaluation … **not snapshotting**", and that
     capture data never bakes runtime values.

   Building that evaluator (partially executing Three.js constructors, `BoxGeometry` generation, GLTF parsing
   at build time) is a multi-epic prerequisite that AGY reduces to a confidence footnote ("before F3D-12b
   matures") while still ranking the idea #3 at 78%.
2. **Plan §4.8 explicitly excludes much of the target population.** Network responses (`GLTFLoader.load`
   from a URL), `Math.random()` placement (ubiquitous in Three.js examples), clock-driven setup and
   viewport-derived layout are unbound by default. For those apps the bake must emit nothing. AGY acknowledges
   this "cleanly emits 0 baked meshes" fallback, but not how common it is.
3. **Two bounces is the wrong physics for "Cycles-like" interiors.** Indirect energy scales as
   `Σρᵏ = ρ/(1−ρ)`. At an albedo of 0.7, bounces 1 and 2 give 0.7 + 0.49 = 1.19 against a converged 2.33,
   so **about 49% of indirect light is missing in a bright room**. AGY's own verification test asserts
   convergence "within tolerance of `ρ/(1−ρ)` for 2 bounces", which is internally contradictory: two bounces
   cannot converge to the infinite-bounce closed form. Runtime DDGI gets infinite bounces for free, by
   sampling the previous probe atlas at each hit.
4. **The parameterization reality.** Valid non-overlapping `TEXCOORD_1` is uncommon in ordinary glTF assets.
   The vertex-bake fallback smears on mid-poly meshes. The "planar box-projected UV for 64 or fewer
   triangles" special case covers only blockout geometry. A single 512² atlas for a whole scene gives roughly
   3 cm texels for one room but roughly 25 cm for a 100 m courtyard, which means blurry contact GI and leaks
   exactly where Cycles looks best.
5. **Bundle and memory.** Channel B at 16 B per texel is 4 MB raw at 512² and 16 MB at 1024², shipped in
   standalone HTML. AGY's own cap logic shows the tension.
6. **Build determinism and threading.** 15–40 M rays/s "across native build-time cores" implies a threading
   strategy that AGY does not specify. Asupersync is the only async foundation, and Rayon is forbidden in the
   execution core. Build tooling may be exempt, but AGY never says so.

#### Head-to-head: build-time static GI bake (AGY) vs runtime amortized DDGI probes (CC)
| Axis | AGY bake | CC runtime probes |
|---|---|---|
| Needs a build-time scene evaluator | **Yes (does not exist)** | No: static *hints* plus runtime guards, consistent with §4.8's "advisory" capture |
| Works for GLTF-over-network or random layouts | No | Yes |
| Bounces | 2 (≈51% of energy at ρ = 0.7) | Infinite (recursive atlas sampling) |
| Steady-state cost | ~0.05 ms | ~0.1–0.3 ms sampling; 0 update once frozen |
| Cold start | 0 (shipped) | ~1–5 s convergence (OPFS cache makes repeat visits instant) |
| Spatial frequency | Texel-level (if UV1 exists) | Probe-level (low frequency; leaks need visibility handling) |
| iPhone risk | Low runtime | Compute-BVH throughput is unknown and must be benchmarked first |

**Verdict:** runtime probes are the scene-level answer. AGY's **Channel A per packed asset** (AO, sky
exposure, bent normal) is an excellent *input* to them: it supplies high-frequency occlusion inside the
low-frequency probe field, and it is plan-compliant today. I would adopt that slice into the unified plan.

#### Concrete fixes required to adopt (the salvageable slice)
- Restrict the scope to asset-local Channel A for packed GLBs (`f3d-assets` packer plus `f3d-scene` tracer),
  keyed by asset content hash.
- No scene-level Channel B until a build-time evaluator exists and §4.8 binding is proven per input.
- If Channel B ever ships, use at least 4 bounces or a closed-form tail estimate.

---

## 4. Audit of AGY's remaining 25 ideas

### Underrated gems AGY cut, which should have ranked higher
1. **#22 build-time Toksvig/vMF normal variance folded into roughness mips.** Zero runtime cost, uniquely
   compile-time (the build sees the glTF normal/roughness pairing), and it kills distant specular shimmer that
   KH specular AA cannot touch. AGY filed it under "bounded refinements"; it belongs in Wave 1 alongside MRT.
   I independently ranked the same idea 6th.
2. **#8 bitmask bent normals with Lagarde specular occlusion (about 30 lines).** Glowing crevices are the
   loudest remaining tell after shadows and GI, and the data is already in the SSGI bitmask. AGY ranked it
   12th; I folded it into my Top #1. Ranking a 590-score SSR cone pass above this is backwards.
3. **#3 dynamic TSR, specifically the negative mip-LOD bias `log2(inW/outW)` and pre-allocated max-extent
   textures for reallocation-free dynamic resolution.** I missed the mip-bias requirement entirely. Without it,
   0.67x TSR looks blurry on textures. It should ship with the first render-scale change. Close behind:
   **#26's P3 fix**, since claim 14 shows the preset's P3 contract is dead today. The fix is to configure the
   canvas as `display-p3` and apply the matrix together (never P3 values on an sRGB-tagged canvas). That is a
   cheap honesty-relevant bug fix, not a "look"; the AgX "Punchy" grade is taste and should stay optional.

*(A bias-flagged fourth: **#7 DDGI-lite** was cut for "memory/leak/complexity risk". I obviously disagree,
because it is my Top #2. AGY's variant, which ray-marches a voxel radiance grid injected from the G-buffer,
inherits screen-space blind spots at the injection step. BVH tracing does not.)*

### Ideas AGY was right to cut, or should have killed outright
1. **#21 build-time bevel normal synthesis: kill it.** It invents highlights the author did not model. The
   `dot(n0, n1) < cos 35°` hard-edge heuristic misfires on intentional low-poly and stylized art. The
   "screen-clamped 1.2–2 px" behaviour contradicts "zero runtime" (it needs derivative logic per fragment).
   It also changes vertex streams. AGY cut it, but described it as if it were a win.
2. **#20 automatic void cyclorama catcher and #19 procedural clouds: right to cut.** Both insert content the
   app never authored (a floor, clouds). Even "never inserted into `scene.children`", they change the
   composition. At most, opt-in. I reached the same opt-in-only conclusion for my idea #19.
3. **#13 auto-fitted capsule shadows for skinned characters: right to cut.** Fitting capsules per bone from
   bound vertex extents is fragile (cloth, props parented to bones, non-humanoids). The benefit overlaps with
   CSM3, contact shadows and SSGI.

---

## 5. Overall comparative verdict

### What I would steal from AGY into a unified master plan
- **The whole verified live-defect list** (ledger claims 3, 7, 8, 9, 11, 12, 14, 18 and 19), shipped
  *before* any new effect. Several of these make today's studio and cinematic output visibly worse, especially
  the SSR-everywhere and RCAS no-op items.
- **The WebGLRenderer coverage gap**, as a first-class workstream. It needs a correct design: program-route
  MRT output, or build-time proof that the app uses no ShaderMaterial.
- **The CSM3 engine**: the 320-byte fix, overlapping cascades, orthographic penumbra, a three-layer depth
  array, per-cascade static/dynamic split with direct static sampling, and texel-scaled normal bias. It is
  driven by **CC's shadows-by-default stager policy**.
- **The motion-vector details**: compute-skinned position ping-pong, the MarchingCubes sentinel, prev = cur on
  spawn, one snapshot per presented frame, and the MSAA nearest-sample invariant.
- **The PMREM engineering**: compute FIS, the per-device DFG cache, generation-tagged back-buffer swaps, and
  the dark-scene intensity guard.
- **The TSR details**: negative mip-LOD bias, max-extent pre-allocation, closest-depth velocity dilation and
  a reactive mask.
- **Existing Rust infrastructure** AGY found and I missed: `f3d-gpu::alias_transient_textures` and
  `TelemetryRing`. These are the backbone for CC Top #5's aliasing and governor.
- **The SSR trace hardening**: Hi-Z skip cap, backface fade, and roughness-aware upsampling.
- **Asset-local Channel A bakes** for packed GLBs, as a high-frequency occlusion input to runtime probes.

### What I would firmly reject
- **AGY's jitter "fix".** It edits dead code and certifies the live 2j error. Replace it with the translation
  test and a flip at `:525`.
- **A whole-scene build-time GI bake as a top-3 priority.** It lacks an evaluator, conflicts with §4.8,
  captures two bounces (about half the energy), and depends on UV1. Scene-level GI should be runtime probes.
- **WebGL HDR admission as written.** It silently disables the program route.
- **Feeding bloom or refraction from last frame's pyramid**, and **VNDF sampling plus cone mips** in the same
  SSR.
- **The five-state discrete intent classifier** as the primary mechanism, **keeping the 16x sun disk next to
  an analytic sun**, and **64² as the final PMREM size**.
- **Treating `gpu_xegtao` immediate `destroy()` as a correctness bug** (spec-safe), and calling SSR
  "completely undenoised" (TSR accumulates it).

### Net assessment
AGY's document is **stronger than mine at finding what is broken today**, and its file-level grounding is
excellent. It is **weaker at choosing what matters most**:
- it ranks a glossy-SSR refinement and a build-time bake that lacks its prerequisites above the default-on
  shadows and coherent lighting that ordinary scenes lack;
- its one high-confidence error (jitter) sits in its highest-confidence idea;
- it never makes shadows or GI actually default for the common zero-setup scene.

The best unified plan is AGY's defect closure and CSM3 engine, under CC's priority order:
1. MRT and motion, with a correct TSR;
2. shadows by default;
3. coherent, key-aligned IBL and atmosphere;
4. runtime probe GI with asset-local Channel A;
5. the fused frame graph and governor, on the existing `f3d-gpu` aliasing and telemetry.
