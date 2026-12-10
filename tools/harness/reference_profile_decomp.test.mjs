import test from 'node:test';
import assert from 'node:assert/strict';
import {
  parseChromeTraceAttribution,
  parseV8CpuProfileAttribution,
  parseSafariTimelineAttribution,
  computeCriticalPathModel,
} from './reference_profile_decomp.mjs';

test('parseChromeTraceAttribution accurately totals X and B/E trace slices across all 6 categories', () => {
  const trace = {
    traceEvents: [
      { name: 'animateMeshes', cat: 'v8.execute', ph: 'X', ts: 1000, dur: 2500 },
      { name: 'WebGPURenderer.render', cat: 'v8.execute', ph: 'X', ts: 4000, dur: 4000 },
      { name: 'GPUQueue.writeBuffer', cat: 'devtools.timeline', ph: 'B', ts: 8000, pid: 1, tid: 1 },
      { name: 'GPUQueue.writeBuffer', cat: 'devtools.timeline', ph: 'E', ts: 9500, pid: 1, tid: 1 },
      { name: 'GPURenderPassEncoder.drawIndexed', cat: 'devtools.timeline', ph: 'X', ts: 10000, dur: 1200 },
      { name: 'DawnMetalSubmit', cat: 'gpu', ph: 'X', ts: 11500, dur: 3300 },
      { name: 'BeginMainFrame', cat: 'devtools.timeline', ph: 'X', ts: 15000, dur: 500, args: { f3d_category: 'completion_idle' } },
    ],
  };
  const res = parseChromeTraceAttribution(trace);
  assert.equal(res.matched_events, 6);
  assert.equal(res.totals_ms.app_update, 2.5);
  assert.equal(res.totals_ms.scene_prep, 4.0);
  assert.equal(res.totals_ms.upload, 1.5);
  assert.equal(res.totals_ms.command_prep, 1.2);
  assert.equal(res.totals_ms.gpu_exec, 3.3);
  assert.equal(res.totals_ms.completion_idle, 0.5);
});

test('parseV8CpuProfileAttribution separates app_update, scene_prep, upload, command_prep, and idle', () => {
  const profile = {
    nodes: [
      { id: 1, callFrame: { functionName: '(idle)', url: '' } },
      { id: 2, callFrame: { functionName: 'updateCubes', url: 'http://localhost/webgl_marchingcubes.html' } },
      { id: 3, callFrame: { functionName: 'projectObject', url: 'http://localhost/build/three.module.js' } },
      { id: 4, callFrame: { functionName: 'bufferSubData', url: '' } },
      { id: 5, callFrame: { functionName: 'drawElements', url: '' } },
    ],
    samples: [1, 2, 2, 3, 4, 5],
    timeDeltas: [5000, 1000, 1500, 3000, 500, 400],
  };
  const res = parseV8CpuProfileAttribution(profile);
  assert.equal(res.sample_count, 6);
  assert.equal(res.totals_ms.completion_idle, 5.0);
  assert.equal(res.totals_ms.app_update, 2.5);
  assert.equal(res.totals_ms.scene_prep, 3.0);
  assert.equal(res.totals_ms.upload, 0.5);
  assert.equal(res.totals_ms.command_prep, 0.4);
});

test('parseSafariTimelineAttribution attributes nested children without double-counting parent duration', () => {
  const safariExport = {
    unit: 'ms',
    records: [
      {
        type: 'Script',
        name: 'WebGPURenderer.render',
        startTime: 0,
        endTime: 10,
        children: [
          { type: 'Script', name: 'writeBuffer', startTime: 2, endTime: 4 },
          { type: 'Script', name: 'executeBundles', startTime: 5, endTime: 6.5 },
        ],
      },
      { type: 'GPU', category: 'gpu', name: 'MetalCommandBuffer', startTime: 6, endTime: 12 },
    ],
  };
  const res = parseSafariTimelineAttribution(safariExport);
  assert.equal(res.record_count, 4);
  assert.equal(res.totals_ms.scene_prep, 6.5); // 10 - (2 + 1.5)
  assert.equal(res.totals_ms.upload, 2.0);
  assert.equal(res.totals_ms.command_prep, 1.5);
  assert.equal(res.totals_ms.gpu_exec, 6.0);
});

test('computeCriticalPathModel enforces GPU overlap floor and flags GPU-bound H8 honestly', () => {
  // CPU-bound case: 10 ms CPU (1 ms app, 5 ms scene_prep, 1 ms upload, 3 ms cmd_prep), 2 ms GPU
  const cpuBound = computeCriticalPathModel({
    case_id: 'H1-dynamic',
    stratum: 'macos-apple-m5-ultra-chrome',
    frame_interval_ms: 16.67,
    categories_ms: { app_update: 1.0, scene_prep: 5.0, upload: 1.0, command_prep: 3.0, gpu_exec: 2.0 },
    measured_bridge_h: 0.05,
    removable_upload_fraction: 0.5,
  });
  assert.equal(cpuBound.structural_estimate_not_a_measured_result, true);
  assert.equal(cpuBound.bottleneck, 'cpu');
  // Removable CPU = 5 + 3 + 0.5 = 8.5 ms (85%), capped by GPU floor (2 / 10 = 20% => max removable = 80%)
  assert.equal(cpuBound.removable_analysis.effective_cpu_only_removable_p, 0.8);
  assert.equal(cpuBound.implied_best_case_speedup.kinf_h0, 5.0);
  assert.equal(cpuBound.implied_best_case_speedup.kinf_with_measured_h, 4.0);
  assert.equal(cpuBound.removable_analysis.cpu_side_removable_sufficient_for_3x, true);

  // GPU-bound case (e.g. H8 stress): 1.2 ms CPU, 18.0 ms GPU
  const gpuBound = computeCriticalPathModel({
    case_id: 'H8-stress-131k',
    stratum: 'macos-apple-m5-ultra-chrome',
    frame_interval_ms: 18.2,
    categories_ms: { app_update: 0.2, scene_prep: 0.5, upload: 0.1, command_prep: 0.4, gpu_exec: 18.0 },
    measured_bridge_h: 0.05,
  });
  assert.equal(gpuBound.bottleneck, 'gpu');
  assert.equal(gpuBound.removable_analysis.cpu_side_removable_sufficient_for_2x, false);
  assert.equal(gpuBound.removable_analysis.gpu_side_data_path_budget_for_2x_ms, 9.0);
  assert.equal(gpuBound.removable_analysis.gpu_side_data_path_budget_for_3x_ms, 6.0);
  assert.match(gpuBound.removable_analysis.cpu_only_verdict, /not sufficient/);
  assert.equal(gpuBound.metric_events.length, 6);
});
