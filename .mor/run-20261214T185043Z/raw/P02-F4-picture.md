RESULT_STATUS: MATERIAL_INCREMENT

## P02-F4-picture · Failure-mode analysis

At `44ecea11010d1aca6aee099d0aee7325821086e5`, the pre-existing E012 file `tools/ingest/postprocessing_contracts.mjs` had SHA-256 `044a6e26b0b5db67b137300ce3847759010a6f420140d52520ed1a6807238b78`. Node 26.8.1, in-memory builds and CPU selection checks only. No browser execution or GPU timing. Paths below are relative to `tools/ingest`, `upstream/three.js/examples` or `tests/e2e/webgpu_renderer` as applicable.

### P02-F4-01 · PROPOSED · observation

**The requested look can survive in the package without reaching its renderer.** E005, E011. Called `buildApplication(entry,'in-memory-only',{inMemory:true,documentRoot:root,packageRootUrl:root,visualPreset:'studio',routeWebGPURenderer:on,routeWebGLRenderer:on})` with absolute upstream root and unedited HTML. With both flags on, 5/6 emitted one Studio factory substitution each — `webgl_marchingcubes`, `webgl_materials_car`, `webgl_sprites`, `webgl_postprocessing_advanced`, `webgpu_loader_gltf_iridescence`. H1 emitted zero (`exact-backend`, `unresolved-force-webgl`, `opaque-gl-escape`). With both flags off H2 also lacked a substitution. All seven included 23 `f3d_visual/` files. See `cli.mjs:102–104`, `build_application.mjs:1538–1554,1618–1636,1696–1736,1823–1850`, `bundler.mjs:1017–1034`.

**Breakpoint.** Trace actual constructor, canvas pass and final output on each before crediting enhanced pixels. A different owner or bypass defeats credit. Under Studio, the pinned factories' CPU checks gave WebGPU `_usesVisualPipelineCanvas()` true on canvas, false with either explicit target. WebGL `_wantsHdr(_toneMapping())` was true on plain canvas, false for custom tone, preserved buffer, encoded copy or a half-float source output buffer (`three_renderer.mjs:1225–1247,2191–2194`). Even on an admitted H2 canvas, its single Mesh misses the two-object minimum for both local reflection and GI probe captures (`webgl_marchingcubes.html:72–108`, `jsm/objects/MarchingCubes.js:18`, `three_scene.mjs:2396–2401,3463–3465`, `gpu_texture_visual_pipeline.mjs:2412,2512`). Screen-space effects remain possible.

### P02-F4-02 · PROPOSED · observation

**Automatic asset-local occlusion baking was absent from the two inspected Studio GLB builds.** E005, E011 dgnf.18. Ferrari (45 files) and IridescenceLamp (39) contained their GLBs. Checking output names, text for `asset_gi_bake|F3GI|bakeMeshChannelAVertices|bake_vertices_channel_a|decodeF3gi|decodeF3Gi` and leading F3GI bytes found only the copied `f3d_visual/asset_gi_bake.mjs`. Production search found copying (`build_application.mjs:1717–1734`) and Rust exports (`crates/f3d-{scene,assets}/src/lib.rs:32–41`). The E2E itself calls the JS baker, clones geometry and sets vertex colors using `ssgiAo: 1.0` (`visual_quality_asset_ao_bake.mjs:245–266,325–351`).

**Breakpoint.** An alternate embedded stream could escape this search. Show an unedited static GLB's generated binding feeding indirect light, ablate it on a cavity and direct-lit patch, then mutate geometry. Require a visible cavity benefit, unchanged direct albedo and exports, and immediate invalidation. Until then credit the component test only. Live probe GI is a separate mechanism.

### P02-F4-03 · PROPOSED · design_option

**Restrict initial automatic enhancement to demonstrably isolated beauty draws.** E001, E004, E005. WebGL r186 gates tone mapping per material (`src/renderers/webgl/WebGLPrograms.js:177–187`). Admitted HDR feeds linear programs then applies bloom, exposure and finish to a shared image (`three_renderer.mjs:545–562,1345–1358`, `gpu_hdr_canvas.mjs:687–722`). Offscreen dispatch bypasses the canvas finish but still receives preset-dependent texture and material options (`three_renderer.mjs:514–541,3038`). These are risks, not observed image failures.

**Breakpoint.** Compare car tint, glass and authored multiply shadow under ACES (`webgl_materials_car.html:76–77,110–141,175–179`), the sprites HUD after clearDepth (`webgl_sprites.html:117,233–236`), explicit target bytes and H2's two live OBJ/glTF snapshots (`tests/e2e/h2/full-artifact.mjs:1248–1256`). Existing composition may already suffice. Any changed data, controls, lost HUD legibility, doubled grading or toon intent loss vetoes that default. Preserve authored rendering on ambiguous passes or the whole renderer if inseparable. Choose native-object ownership before binding.

### P02-F4-04 · PROPOSED · observation

**Scene B's quality gate establishes brightening against an internal reference.** E006, E011 dgnf.2. Both `real_scenes_{chrome,safari}.json` report WebGPURenderer at 320×180 with 8/12 runs executing visual passes each. The “independent” 2× reference uses the same F3D factory at parity. The check requires Studio mean luma over parity +20 (`visual_quality_real_scenes.mjs:61–63,164–191,355–361,605–608,879–898`). Chrome mean luma rose 32.55 → 75.60 while mean FLIP-inspired distance rose 0.006908 → 0.176561. Neither direction settles preference. The flagship runner omits the preset (`tests/e2e/flagships/webgl_flagships_live.mjs:2769–2775`).

**Breakpoint.** Compare randomized full-size, native-scale moving captures of upstream, F3D parity and Studio on Ferrari and IridescenceLamp with identical controls and display transform. Use blinded preference plus inspection for shimmer, ghosting and authored highlights. No consistent preference or a protected-region regression blocks default promotion. E006's separate GI prototype reference cannot decide these clips.

### P02-F4-05 · PROPOSED · observation

**Enabling the governor alone supplies no observed feedback path for an ordinary app.** E005, E006, E010, E011 dgnf.15. Only the explicit method calls `_governor.observe` in the renderer (`three_renderer.mjs:798–804,1265–1276,3011`). Repository callers were tests. `visual_quality_f16_governor.mjs:233–243` injects 45 synthetic 22 ms samples. Repeating this with default enabled Studio governor on the uninitialized WebGPU class moved scale 1.0 → 0.70. No thermal result follows. The GI benchmark's mobile and desktop tiers share a device (`gi_raster_microbench.mjs:143–146`, both recorded user agents Macintosh).

**Breakpoint.** An external feeder would change this conclusion. On an unmodified emitted app verify rising real sample counts under load, hold when timestamps are absent, and check actual raster dimensions because the histogram records requested scale even when viewport/scissor prevents scaling (`gpu_hdr_canvas.mjs:376–389`). Keep adaptive quality separately labeled. Require physical phone and tablet sustained sessions, including final 300 s of 1,200 s and input, tail and memory limits, before relaxing conservative fixed choices (`benchmarks/protocol-v1.md:19–26`). The tablet budget remains to be set.
