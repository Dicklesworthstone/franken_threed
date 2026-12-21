# Low Sun decisions · 20261221T221336Z

## Decision contract

Which Low Sun ideas deserve implementation, gated experiments, or retirement in automatic Forward Studio, and where can the renderer and developers safely avoid repeated decisions? The project owner requested an executable Beads graph covering all five findings and additional productivity gains. The decision applies to the next browser renderer changes, with no new author setup, scene rewrites or global quality cuts. The owner controls defaults. Implementers can reverse individual optimizations before promotion. Canvas and native-object choices remain binding.

Success means independent tasks with concrete code boundaries, tests, reversals and honest acceptance criteria. Highest costs are lost application behavior, false certainty, temporal artifacts and misleading performance claims. Repeated low-value work and missed useful opportunities matter next. This analysis does not change product behavior or qualify a release.

The prior root artifacts were checked against the 14 December final snapshot before updating the current case. Source baseline is 027d958f. Work is limited to the requested analysis and Beads.

## Analysis completed

Four bounded passes covered the existing baseline, solar and room visibility, reuse correctness and incremental automation. The productivity pass also used the other probes. Its agreement carries no additional evidentiary weight. Two fresh auditors reviewed C001–C014 and C015–C028 respectively. All 28 records have an outcome. The 11 hypotheses remain gated. No aligned disagreement required a deciding vote. The 4–16 curve remains experimental due to the tall-model counterexample.

The current and archived ledgers are run-specific. Prior issues retain their own C numbers. The executable follow-up is grouped under the low-sun label. No proposed product change is recorded as delivered.

## Checks against the current renderer

The seven suites in [P00](raw/P00-BASELINE.md) passed 182 of 182 checks. The first command below passed nine and skipped three gated cases. The second ran those three successfully. The third passed six more, covering WebGPU room lighting, transport and packaged materials. The last passed 388 checks across the 17 remaining files. Together these commands reported 588 distinct passing test names across all 29 files referenced by the cards. Filtered runs cover selected tests only. These are current working tree checks. They leave the proposed features and all hardware performance gates open.

```sh
node --test --test-reporter=spec --test-name-pattern='automatic lighting admits the pinned Sky|automatic forward lighting and explicit presets|explicit parity and exact-backend|automatic Studio filters loaded cutouts|automatic Studio keeps queued water|forward budget waits|forward pressure ignores|fallback adapter protects daylight|forward output honors exposure|TBDR attachment helpers|installDeterministicClock isolates' tools/ingest/{renderer_route_build,gpu_hdr_canvas,animation_render_bundles_hash}.test.mjs tools/harness/deterministic_harness.test.mjs
F3D_SURFACE_GPU=1 node --test --test-reporter=spec --test-name-pattern='automatic Studio filters loaded cutouts|automatic Studio keeps queued water' tools/ingest/renderer_route_build.test.mjs
F3D_SURFACE_GPU=1 node --test --test-concurrency=1 --test-reporter=spec --test-name-pattern='^WebGPU chart sky converges|^WebGPU mapped panels agree|^WebGPU lamp gain keeps|^WebGPU transport preserves daylight|^automatic Studio preserves queued cutouts' tools/ingest/gpu_surface_light.test.mjs tools/ingest/renderer_route_build.test.mjs
F3D_SURFACE_GPU=1 node --test --test-concurrency=2 --test-reporter=spec \
  tools/ingest/animation_render.test.mjs \
  tools/ingest/three_renderer.test.mjs \
  tools/ingest/gpu_hdr_canvas_recovery.test.mjs \
  tools/ingest/gpu_instance_attributes.test.mjs \
  tools/ingest/animation_render_native_instances.test.mjs \
  tools/ingest/animation_render_three_instances.test.mjs \
  tools/ingest/gpu_csm_pcss.test.mjs \
  tools/ingest/animation_shadow_view.test.mjs \
  tools/ingest/animation_scene_shadow.test.mjs \
  tools/ingest/three_deformation.test.mjs \
  tools/ingest/animation_render_three_scene.test.mjs \
  tools/ingest/three_deformation_binding.test.mjs \
  tools/ingest/gpu_vq_f16_governor.test.mjs \
  tests/e2e/webgpu_renderer/completion_lane.test.mjs \
  tools/harness/device_discipline.test.mjs \
  tools/ingest/animation_alpha.test.mjs \
  tools/harness/reference_calibration.test.mjs
```

Use C018 for the reviewed interpretation of P00 B4. The range counts describe bundle encoding. Replaying a cached bundle can execute work with no new encoding.
