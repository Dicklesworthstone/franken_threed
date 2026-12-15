#!/bin/sh
# Run from the repository root even when invoked via npm --prefix tools.
set -eu
cd "$(dirname "$0")/.." || exit 1
lane=${1:?expected runtime, browser or optional}
shift
jobs=2
heap=768
case "$lane" in
  runtime)
    set -- "$@" \
      tools/ingest/skinned_bounds.test.mjs \
      tools/ingest/geometry_bounds.test.mjs \
      tools/ingest/skeleton_update.test.mjs \
      tools/ingest/three_node_effects.test.mjs \
      tools/ingest/three_renderer_reflector.test.mjs \
      tools/ingest/three_render_target_effects.test.mjs \
      tools/ingest/numeric_boolean_captures.test.mjs \
      tools/ingest/numeric_helper_captures.test.mjs \
      tools/ingest/numeric_helper_capture_runtime.test.mjs \
      tools/ingest/numeric_helper_array_captures.integration.test.mjs \
      tools/ingest/numeric_boolean_locals.test.mjs \
      tools/ingest/numeric_boolean_parameters.test.mjs \
      tools/ingest/numeric_loop_boolean_state.test.mjs \
      tools/ingest/numeric_loop_state.test.mjs \
      tools/ingest/animation_cli.test.mjs \
      tools/ingest/pack_html_cli.test.mjs \
      tests/e2e/packaging/model_artifacts.test.mjs
    ;;
  browser)
    jobs=1 # Keep the GPU benchmarks isolated from other Chrome runs.
    set -- "$@" \
      tests/e2e/packaging/browser_artifacts.test.mjs \
      tools/ingest/gpu_marching_cubes_compute.test.mjs \
      tests/e2e/webgpu_renderer/chrome_gpu_verify.test.mjs \
      tests/e2e/webgpu_renderer/chrome_gpu_bench.test.mjs
    ;;
  optional)
    heap=2048 # The 4,000-object bundle lifetime test retains multiple generations.
    set -- "$@" \
      tools/ingest/serve_application.test.mjs \
      tools/ingest/visual_preset.test.mjs \
      tools/ingest/inspector_extension_imports.test.mjs \
      tools/ingest/animation_model_export.test.mjs \
      tools/ingest/animation_pose_export.test.mjs \
      tools/ingest/pack_html.test.mjs \
      tools/ingest/build_application_assets.test.mjs \
      tools/ingest/gpu_device_loss.test.mjs \
      tools/ingest/animation_postprocess.test.mjs \
      tools/ingest/marching_cubes_adapter.test.mjs \
      tools/ingest/marching_cubes_numeric.test.mjs \
      tools/ingest/marching_cubes_ball_loop_bundle.test.mjs \
      tools/ingest/marching_cubes_shader_materials.test.mjs \
      tools/ingest/marching_cubes_source_colors.test.mjs \
      tools/ingest/marching_cubes_bundle.test.mjs \
      tests/fixtures/gpu_bridge/*.test.mjs \
      tools/ingest/three_node_program_bundles.test.mjs \
      tools/ingest/three_node_scene_bundles.test.mjs \
      tools/ingest/three_node_program_gpu.test.mjs \
      tools/ingest/animation_render_bundles.test.mjs \
      tools/ingest/three_renderer_exact_init.test.mjs \
      tests/e2e/webgpu_renderer/completion_lane.test.mjs \
      tests/e2e/h1/h1_interaction_helper.test.mjs
    ;;
  *) echo "Unknown test lane: $lane" >&2; exit 2 ;;
esac
exec node --max-old-space-size="$heap" --unhandled-rejections=strict --test --test-concurrency="$jobs" "$@"
