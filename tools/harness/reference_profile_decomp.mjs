#!/usr/bin/env node
/**
 * Reference critical-path profiler & decomposition engine (Plan §1.2, §15.3, §16.8; Bead F3D-03.4).
 *
 * - Parses Chrome DevTools trace JSON, V8 CPU profiles, and Safari Web Inspector timeline exports
 *   into the 6 canonical frame categories:
 *     app_update, scene_prep, upload, command_prep, gpu_exec, completion_idle.
 * - Distinguishes serial CPU attribution from overlapped CPU/GPU pipeline throughput.
 * - Computes removable fraction p, remaining bridge budget h, and structural implied best case
 *   1 / ((1 - p) + p/k + h) capped by any irreducible GPU floor — always flagged as a
 *   structural estimate, NOT a measured speedup result.
 * - Profiles H1 (static + dynamic), H2, H7, and H8 (default 32k + stress 131k) across 2 sessions
 *   each in Chrome CDP, archiving raw trace exports, metric events, and one-page decompositions
 *   under evidence/03.4/.
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { findChromeBinary } from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';
import { toF3dCoreCapabilityRecord } from './probe_capabilities_cdp.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.hdr': 'application/octet-stream',
  '.glb': 'model/gltf-binary',
  '.svg': 'image/svg+xml',
};

export const CATEGORIES = Object.freeze([
  'app_update',
  'scene_prep',
  'upload',
  'command_prep',
  'gpu_exec',
  'completion_idle',
]);

const UPLOAD_RE = /writeBuffer|writeTexture|bufferSubData|bufferData|texSubImage|texImage|uniform\d|updateAttribute|upload/i;
const CMD_PREP_RE = /beginRenderPass|beginComputePass|setPipeline|setBindGroup|setVertexBuffer|setIndexBuffer|drawIndexed|drawArrays|drawElements|\bdraw\b|dispatchWorkgroups|executeBundles|renderBundle|finishCommand|queue\.submit|\bsubmit\b|commandEncoder|renderObjectDirect|renderBundleGroup/i;
const SCENE_PREP_RE = /updateMatrixWorld|projectObject|renderList|renderObjects|Nodes?\.update|NodeBuilder|getRenderPipeline|WebGPURenderer|WebGLRenderer|WebGPUBackend|WebGLBackend|RenderContext|Binding|UniformsGroup|Material|Program|Shader|ShadowMap|PMREM|Three\.|three\.(webgpu|module|core|tsl)/i;
const APP_UPDATE_RE = /animateMeshes|updateCubes|applyProportions|updateInstanceMatrix|getFootCoordinate|OrbitControls|AnimationMixer|MarchingCubes|addBall|addPlane|Timer|Stats|Inspector|animate\b|render\b|__app_update/i;
const GPU_EXEC_RE = /gpu_exec|GPUProcess|CommandBuffer|Dawn|Metal|WebGPU.*Submit|GLES|SwapBuffers|Skia|GPU\.|viz\.Display/i;
const IDLE_RE = /idle|program|wait|vsync|Commit|Composite|BeginMainFrame|completion_idle/i;

export function classifySymbol(name = '', url = '', cat = '') {
  const combined = `${name} ${url} ${cat}`;
  if (cat.includes('gpu') || GPU_EXEC_RE.test(name) || GPU_EXEC_RE.test(cat)) return 'gpu_exec';
  if (UPLOAD_RE.test(name)) return 'upload';
  if (CMD_PREP_RE.test(name)) return 'command_prep';
  if (/MarchingCubes|OrbitControls|Inspector|stats\.module/.test(url)) return 'app_update';
  if (SCENE_PREP_RE.test(name) || /three\.(webgpu|module|core|tsl)\.js/.test(url)) return 'scene_prep';
  if (APP_UPDATE_RE.test(name)) return 'app_update';
  if (APP_UPDATE_RE.test(combined)) return 'app_update';
  if (IDLE_RE.test(name)) return 'completion_idle';
  return 'scene_prep';
}

function emptyTotals() {
  return {
    app_update: 0,
    scene_prep: 0,
    upload: 0,
    command_prep: 0,
    gpu_exec: 0,
    completion_idle: 0,
  };
}

/**
 * Parse Chrome DevTools trace JSON (`{ traceEvents: [...] }` or array) into category ms totals.
 * Handles `ph: 'X'` complete slices, `ph: 'B'/'E'` duration pairs, and `f3d.*` explicit markers.
 */
export function parseChromeTraceAttribution(traceInput) {
  const events = Array.isArray(traceInput) ? traceInput : (traceInput?.traceEvents ?? []);
  const totals = emptyTotals();
  const stacks = new Map();
  let matchedEvents = 0;

  for (const ev of events) {
    if (!ev || typeof ev !== 'object') continue;
    const cat = String(ev.cat || '');
    const name = String(ev.name || '');
    const url = String(ev.args?.data?.url || ev.args?.url || '');

    if (ev.ph === 'X' && Number.isFinite(ev.dur) && ev.dur > 0) {
      const ms = ev.dur / 1000;
      const bucket = ev.args?.f3d_category && CATEGORIES.includes(ev.args.f3d_category)
        ? ev.args.f3d_category
        : classifySymbol(name, url, cat);
      totals[bucket] += ms;
      matchedEvents++;
    } else if (ev.ph === 'B' && Number.isFinite(ev.ts)) {
      const key = `${ev.pid ?? 0}:${ev.tid ?? 0}:${name}`;
      if (!stacks.has(key)) stacks.set(key, []);
      stacks.get(key).push({ ts: ev.ts, cat, url, f3d_category: ev.args?.f3d_category });
    } else if (ev.ph === 'E' && Number.isFinite(ev.ts)) {
      const key = `${ev.pid ?? 0}:${ev.tid ?? 0}:${name}`;
      const st = stacks.get(key);
      if (st && st.length > 0) {
        const start = st.pop();
        const durUs = Math.max(0, ev.ts - start.ts);
        if (durUs > 0) {
          const bucket = start.f3d_category && CATEGORIES.includes(start.f3d_category)
            ? start.f3d_category
            : classifySymbol(name, start.url, start.cat);
          totals[bucket] += durUs / 1000;
          matchedEvents++;
        }
      }
    }
  }

  for (const k of CATEGORIES) totals[k] = +totals[k].toFixed(4);
  return { format: 'chrome-trace', matched_events: matchedEvents, totals_ms: totals };
}

/**
 * Parse V8 CDP `Profiler.stop` CPU profile into category ms totals (self-time per sampled node).
 */
export function parseV8CpuProfileAttribution(profile) {
  const totals = emptyTotals();
  if (!profile || !Array.isArray(profile.nodes) || !Array.isArray(profile.samples)) {
    return { format: 'v8-cpu-profile', sample_count: 0, totals_ms: totals };
  }
  const nodeMap = new Map();
  for (const n of profile.nodes) nodeMap.set(n.id, n);
  const deltas = Array.isArray(profile.timeDeltas) ? profile.timeDeltas : [];
  let sampleCount = 0;

  for (let i = 0; i < profile.samples.length; i++) {
    const node = nodeMap.get(profile.samples[i]);
    if (!node) continue;
    const dtUs = Number.isFinite(deltas[i]) ? Math.max(0, deltas[i]) : 100;
    const ms = dtUs / 1000;
    const fn = node.callFrame?.functionName || '';
    const url = node.callFrame?.url || '';
    if (fn === '(idle)' || fn === '(program)' || fn === '(root)') {
      totals.completion_idle += ms;
    } else {
      totals[classifySymbol(fn, url, '')] += ms;
    }
    sampleCount++;
  }
  for (const k of CATEGORIES) totals[k] = +totals[k].toFixed(4);
  return { format: 'v8-cpu-profile', sample_count: sampleCount, totals_ms: totals };
}

/**
 * Parse Safari Web Inspector timeline JSON export (`{ records: [...] }` or `{ timeline: { records } }`).
 * Avoids double-counting parent/child durations by attributing self-time (`duration - sum(children)`).
 */
export function parseSafariTimelineAttribution(exportObj) {
  const totals = emptyTotals();
  const rootRecords = Array.isArray(exportObj)
    ? exportObj
    : (exportObj?.records ?? exportObj?.timeline?.records ?? []);
  let recordCount = 0;

  function visit(rec) {
    if (!rec || typeof rec !== 'object') return 0;
    const start = Number.isFinite(rec.startTime) ? rec.startTime : 0;
    const end = Number.isFinite(rec.endTime) ? rec.endTime : start;
    // Safari timeline exports may use seconds (< 1e6) or milliseconds; explicit `unit: 'ms'` overrides.
    const scale = exportObj?.unit === 's' ? 1000 : (exportObj?.unit === 'ms' ? 1 : (end > 1000 ? 1 : 1000));
    const totalMs = Number.isFinite(rec.durationMs)
      ? Math.max(0, rec.durationMs)
      : Math.max(0, (end - start) * scale);
    let childrenMs = 0;
    if (Array.isArray(rec.children)) {
      for (const ch of rec.children) childrenMs += visit(ch);
    }
    const selfMs = Math.max(0, totalMs - childrenMs);
    const name = String(rec.name || rec.details || rec.type || '');
    const url = String(rec.url || rec.sourceURL || '');
    const cat = String(rec.category || rec.type || '');
    const bucket = rec.f3d_category && CATEGORIES.includes(rec.f3d_category)
      ? rec.f3d_category
      : classifySymbol(name, url, cat);
    totals[bucket] += selfMs;
    recordCount++;
    return totalMs;
  }

  for (const r of rootRecords) visit(r);
  for (const k of CATEGORIES) totals[k] = +totals[k].toFixed(4);
  return { format: 'safari-timeline', record_count: recordCount, totals_ms: totals };
}

/**
 * Compute serial attribution, overlapped pipeline throughput, removable fraction p,
 * bridge overhead budget h, and structural implied best-case speedup per Plan §1.2 & §16.8.
 */
export function computeCriticalPathModel({
  case_id,
  stratum,
  frame_interval_ms,
  categories_ms,
  measured_bridge_h = 0.05,
  removable_app_fraction = 0.0,
  removable_upload_fraction = 0.5,
  hypothesized_gain_source = '',
}) {
  const c = {
    app_update: Math.max(0, categories_ms.app_update ?? 0),
    scene_prep: Math.max(0, categories_ms.scene_prep ?? 0),
    upload: Math.max(0, categories_ms.upload ?? 0),
    command_prep: Math.max(0, categories_ms.command_prep ?? 0),
    gpu_exec: Math.max(0, categories_ms.gpu_exec ?? 0),
  };
  const cpuTotal = c.app_update + c.scene_prep + c.upload + c.command_prep;
  const activePipeline = Math.max(cpuTotal, c.gpu_exec, 0.001);
  const frameInterval = Math.max(frame_interval_ms ?? activePipeline, activePipeline);
  const completionIdle = Math.max(0, frameInterval - activePipeline);

  // Overlapped vs serial accounting:
  // In a pipelined GPU frame, CPU work and GPU execution overlap up to min(cpuTotal, gpu_exec).
  const overlappedMs = Math.min(cpuTotal, c.gpu_exec);
  const gpuUnoverlappedTailMs = Math.max(0, c.gpu_exec - cpuTotal);
  const isGpuBound = c.gpu_exec >= cpuTotal;
  const isVsyncLimited = frameInterval > activePipeline * 1.25;

  // Removable CPU work on the active pipeline:
  // scene_prep + command_prep + removable fraction of upload + any explicitly removable framework traversal inside app_update.
  const removableCpuMs = c.scene_prep
    + c.command_prep
    + c.upload * removable_upload_fraction
    + c.app_update * removable_app_fraction;

  // Effective removable fraction p of the active critical path (bounded by GPU overlap floor for CPU-only specialization).
  const rawCpuRemovableP = Math.min(0.99, Math.max(0, removableCpuMs / activePipeline));
  const gpuFloorFraction = Math.min(1, c.gpu_exec / activePipeline);
  // CPU-only optimization can shrink CPU time, but cannot reduce frame time below gpu_exec.
  const effectiveCpuOnlyP = isGpuBound
    ? 0
    : Math.max(0, Math.min(rawCpuRemovableP, 1 - gpuFloorFraction));

  const amdahl = (p, k, h) => {
    const denom = (1 - p) + (k === Infinity ? 0 : p / k) + h;
    return denom > 0 ? +(1 / denom).toFixed(3) : null;
  };

  // Bridge overhead budgets h remaining at k -> Infinity for 2x and 3x:
  // 1 / ((1 - p) + h) >= target  =>  h <= (1 / target) - (1 - p) = p - (1 - 1/target)
  const hBudget2x = +(effectiveCpuOnlyP - 0.5).toFixed(4);
  const hBudget3x = +(effectiveCpuOnlyP - (2 / 3)).toFixed(4);

  const bestCaseKInfH0 = amdahl(effectiveCpuOnlyP, Infinity, 0);
  const bestCaseK10H0 = amdahl(effectiveCpuOnlyP, 10, 0);
  const bestCaseK5H0 = amdahl(effectiveCpuOnlyP, 5, 0);
  const bestCaseWithBridgeH = amdahl(effectiveCpuOnlyP, Infinity, measured_bridge_h);

  const cpuOnlySufficientFor2x = !isGpuBound && bestCaseKInfH0 !== null && bestCaseKInfH0 >= 2.0;
  const cpuOnlySufficientFor3x = !isGpuBound && bestCaseKInfH0 !== null && bestCaseKInfH0 >= 3.0;

  const metricEvents = [
    { case: case_id, stratum, category: 'app_update', ms: +c.app_update.toFixed(3), fraction: +(c.app_update / frameInterval).toFixed(4), serial_or_overlapped: 'serial_cpu' },
    { case: case_id, stratum, category: 'scene_prep', ms: +c.scene_prep.toFixed(3), fraction: +(c.scene_prep / frameInterval).toFixed(4), serial_or_overlapped: 'serial_cpu' },
    { case: case_id, stratum, category: 'upload', ms: +c.upload.toFixed(3), fraction: +(c.upload / frameInterval).toFixed(4), serial_or_overlapped: 'serial_cpu' },
    { case: case_id, stratum, category: 'command_prep', ms: +c.command_prep.toFixed(3), fraction: +(c.command_prep / frameInterval).toFixed(4), serial_or_overlapped: 'serial_cpu' },
    { case: case_id, stratum, category: 'gpu_exec', ms: +c.gpu_exec.toFixed(3), fraction: +(c.gpu_exec / frameInterval).toFixed(4), serial_or_overlapped: isGpuBound ? 'overlapped_and_critical_tail' : 'overlapped_behind_cpu' },
    { case: case_id, stratum, category: 'completion_idle', ms: +completionIdle.toFixed(3), fraction: +(completionIdle / frameInterval).toFixed(4), serial_or_overlapped: 'vsync_or_idle' },
  ];

  return {
    case_id,
    stratum,
    structural_estimate_not_a_measured_result: true,
    hypothesized_gain_source,
    timing_ms: {
      frame_interval_ms: +frameInterval.toFixed(3),
      serial_cpu_total_ms: +cpuTotal.toFixed(3),
      gpu_exec_ms: +c.gpu_exec.toFixed(3),
      overlapped_cpu_gpu_ms: +overlappedMs.toFixed(3),
      gpu_unoverlapped_tail_ms: +gpuUnoverlappedTailMs.toFixed(3),
      active_pipeline_critical_ms: +activePipeline.toFixed(3),
      completion_idle_ms: +completionIdle.toFixed(3),
    },
    throughput_fps: {
      observed_raf_fps: +(1000 / frameInterval).toFixed(2),
      uncapped_pipeline_fps: +(1000 / activePipeline).toFixed(2),
      vsync_limited: isVsyncLimited,
    },
    bottleneck: isGpuBound ? 'gpu' : 'cpu',
    removable_analysis: {
      removable_cpu_ms: +removableCpuMs.toFixed(3),
      raw_cpu_removable_fraction: +rawCpuRemovableP.toFixed(4),
      gpu_floor_fraction_of_active: +gpuFloorFraction.toFixed(4),
      effective_cpu_only_removable_p: +effectiveCpuOnlyP.toFixed(4),
      measured_bridge_h_input: measured_bridge_h,
      bridge_budget_h_for_2x_at_kinf: hBudget2x,
      bridge_budget_h_for_3x_at_kinf: hBudget3x,
      cpu_side_removable_sufficient_for_2x: cpuOnlySufficientFor2x,
      cpu_side_removable_sufficient_for_3x: cpuOnlySufficientFor3x,
      ...(isGpuBound ? {
        cpu_only_verdict: 'not sufficient — reference is GPU-bound; CPU-side specialization alone cannot reach 2x',
        gpu_side_data_path_budget_for_2x_ms: +(c.gpu_exec / 2).toFixed(3),
        gpu_side_data_path_budget_for_3x_ms: +(c.gpu_exec / 3).toFixed(3),
      } : {
        cpu_only_verdict: cpuOnlySufficientFor3x
          ? 'plausibly viable for 2x and 3x on uncapped active frame if bridge h stays below budget'
          : (cpuOnlySufficientFor2x
            ? 'plausibly viable for 2x on uncapped active frame; 3x requires GPU or app-side gains'
            : 'not sufficient for 2x via CPU specialization alone (GPU floor or irreducible app update limits gain)'),
      }),
    },
    implied_best_case_speedup: {
      caveat: 'Structural estimate 1 / ((1 - p) + p/k + h) on uncapped active pipeline time — NOT a measured speedup result.',
      k5_h0: bestCaseK5H0,
      k10_h0: bestCaseK10H0,
      kinf_h0: bestCaseKInfH0,
      kinf_with_measured_h: bestCaseWithBridgeH,
      gpu_floor_cap_x: c.gpu_exec > 0 ? +(activePipeline / c.gpu_exec).toFixed(3) : null,
    },
    metric_events: metricEvents,
  };
}

const PROFILER_PRELOAD = `(() => {
  const m = {
    frames: 0,
    frameDeltas: [],
    rafCpuMs: [],
    uploadMsPerFrame: [],
    cmdPrepMsPerFrame: [],
    gpuSubmitAckMs: [],
    gpuHardwareTimestampMs: [],
    gpuTimingSource: 'unknown',
    uploadCallsPerFrame: [],
    uploadBytesPerFrame: [],
    drawCallsPerFrame: [],
    dispatchCallsPerFrame: [],
    bundleExecsPerFrame: [],
    submitCallsPerFrame: [],
    adapterInfo: null,
    timestampQuerySupported: false,
    preferredCanvasFormat: 'unknown',
    wgslFeatures: [],
    canvasColorSpace: 'srgb',
    limits: null,
    features: [],
  };
  let curUploadMs = 0, curCmdMs = 0, curUploadCalls = 0, curUploadBytes = 0;
  let curDraws = 0, curDispatches = 0, curBundles = 0, curSubmits = 0;
  let lastRafT = null;
  let inFrame = false;
  let activeQueue = null;
  let activeSubmitStart = null;
  let tsState = null; // { device, querySet, resolveBuf, readBuf, busy, armed, slot, hasPassesThisFrame }
  const nativeTsQuerySets = new WeakSet();
  const nativeTsSlotFrames = new WeakMap(); // GPUQuerySet -> Map<beginIdx, frameId>
  const nativeTsResolveSnapshots = new WeakMap(); // resolveBuf -> Map<beginIdx, frameId>
  const nativeTsReadSnapshots = new WeakMap(); // readBuf -> { size, slotFrames }
  const nativeTsPoolLatestMs = new Map();
  let nativeTsPoolId = 1;
  const nativeTsPoolIds = new WeakMap();
  let renderFrameSeq = 0;
  let glCtx = null, glExt = null, glPendingQueries = [];
  window.__f3dDecomp = m;

  try {
    if (navigator.gpu?.getPreferredCanvasFormat) m.preferredCanvasFormat = navigator.gpu.getPreferredCanvasFormat();
    if (navigator.gpu?.wgslLanguageFeatures) m.wgslFeatures = Array.from(navigator.gpu.wgslLanguageFeatures);
  } catch {}

  const byteLen = (src) => (src && typeof src.byteLength === 'number') ? src.byteLength : 0;

  if (typeof GPUDevice !== 'undefined' && GPUDevice.prototype.createQuerySet) {
    const origCQS = GPUDevice.prototype.createQuerySet;
    GPUDevice.prototype.createQuerySet = function(desc) {
      const qs = origCQS.call(this, desc);
      if (desc?.type === 'timestamp' && !this.__f3dInternalQuerySet) {
        nativeTsQuerySets.add(qs);
        nativeTsSlotFrames.set(qs, new Map());
      }
      return qs;
    };
  }
  if (typeof GPUCommandEncoder !== 'undefined') {
    const origRQS = GPUCommandEncoder.prototype.resolveQuerySet;
    if (origRQS) {
      GPUCommandEncoder.prototype.resolveQuerySet = function(qs, first, count, dst, dstOff) {
        if (nativeTsQuerySets.has(qs)) {
          const snap = new Map(nativeTsSlotFrames.get(qs) || []);
          nativeTsResolveSnapshots.set(dst, snap);
          nativeTsSlotFrames.set(qs, new Map());
        }
        return origRQS.call(this, qs, first, count, dst, dstOff);
      };
    }
    const origCBB = GPUCommandEncoder.prototype.copyBufferToBuffer;
    if (origCBB) {
      GPUCommandEncoder.prototype.copyBufferToBuffer = function(src, srcOff, dst, dstOff, size) {
        if (nativeTsResolveSnapshots.has(src)) {
          nativeTsReadSnapshots.set(dst, { size, slotFrames: nativeTsResolveSnapshots.get(src) });
          if (!nativeTsPoolIds.has(dst)) nativeTsPoolIds.set(dst, nativeTsPoolId++);
        }
        return origCBB.call(this, src, srcOff, dst, dstOff, size);
      };
    }
  }
  if (typeof GPUBuffer !== 'undefined' && GPUBuffer.prototype.getMappedRange) {
    const origGMR = GPUBuffer.prototype.getMappedRange;
    GPUBuffer.prototype.getMappedRange = function(offset, size) {
      const buf = origGMR.apply(this, arguments);
      if (nativeTsReadSnapshots.has(this)) {
        try {
          const info = nativeTsReadSnapshots.get(this);
          const byteSize = info.size || buf.byteLength;
          const count = Math.floor(Math.min(buf.byteLength, byteSize) / 8);
          if (count >= 2) {
            const vals = new BigUint64Array(buf, 0, count);
            const perFrameNs = new Map();
            let unmappedPairs = 0;
            let unmappedSumNs = 0n;
            for (let i = 0; i + 1 < count; i += 2) {
              const s = vals[i], e = vals[i + 1];
              if (e > s && (e - s) < 5_000_000_000n) {
                const d = e - s;
                const fId = info.slotFrames?.get(i);
                if (fId !== undefined) {
                  perFrameNs.set(fId, (perFrameNs.get(fId) || 0n) + d);
                } else {
                  unmappedSumNs += d;
                  unmappedPairs++;
                }
              }
            }
            const poolId = nativeTsPoolIds.get(this) || 0;
            if (perFrameNs.size > 0) {
              // Emit each individual resolved frame's hardware GPU duration (never summing multiple frames!)
              const sortedFrames = Array.from(perFrameNs.entries()).sort((a, b) => a[0] - b[0]);
              for (const [, ns] of sortedFrames) {
                const poolMs = Number(ns) / 1e6;
                if (poolMs > 0) {
                  nativeTsPoolLatestMs.set(poolId, poolMs);
                  let totalMs = 0;
                  for (const v of nativeTsPoolLatestMs.values()) totalMs += v;
                  m.gpuHardwareTimestampMs.push(totalMs);
                  m.gpuTimingSource = 'webgpu-timestamp-query-native-per-frame';
                }
              }
            } else if (unmappedPairs > 0) {
              const poolMs = Number(unmappedSumNs) / 1e6;
              nativeTsPoolLatestMs.set(poolId, poolMs);
              let totalMs = 0;
              for (const v of nativeTsPoolLatestMs.values()) totalMs += v;
              m.gpuHardwareTimestampMs.push(totalMs);
              m.gpuTimingSource = 'webgpu-timestamp-query-native';
            }
          }
        } catch {}
      }
      return buf;
    };
  }

  if (typeof GPUAdapter !== 'undefined' && GPUAdapter.prototype.requestDevice) {
    const origReqDev = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function(desc = {}) {
      const hasTs = this.features?.has?.('timestamp-query');
      let nextDesc = desc;
      if (hasTs) {
        const reqF = Array.from(new Set([...(desc?.requiredFeatures || []), 'timestamp-query']));
        nextDesc = { ...desc, requiredFeatures: reqF };
      }
      const device = await origReqDev.call(this, nextDesc);
      if (hasTs && device.features?.has?.('timestamp-query') && !tsState) {
        try {
          device.__f3dInternalQuerySet = true;
          const querySet = device.createQuerySet({ type: 'timestamp', count: 64 });
          device.__f3dInternalQuerySet = false;
          const resolveBuf = device.createBuffer({ size: 64 * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
          const readBuf = device.createBuffer({ size: 64 * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          tsState = { device, querySet, resolveBuf, readBuf, busy: false, armed: false, slot: 0, hasPassesThisFrame: false };
          if (m.gpuTimingSource === 'unknown') m.gpuTimingSource = 'webgpu-timestamp-query';
        } catch {
          device.__f3dInternalQuerySet = false;
        }
      }
      return device;
    };
  }

  if (typeof GPUQueue !== 'undefined') {
    const origWB = GPUQueue.prototype.writeBuffer;
    GPUQueue.prototype.writeBuffer = function(buffer, bufferOffset, data, dataOffset, size) {
      const t0 = performance.now();
      try { return origWB.apply(this, arguments); } finally {
        const dt = performance.now() - t0;
        if (inFrame) {
          curUploadMs += dt;
          curUploadCalls++;
          const bpe = data?.BYTES_PER_ELEMENT ?? 1;
          curUploadBytes += size !== undefined ? size * bpe : byteLen(data);
        }
      }
    };
    const origWT = GPUQueue.prototype.writeTexture;
    if (origWT) {
      GPUQueue.prototype.writeTexture = function(dest, data, layout, size) {
        const t0 = performance.now();
        try { return origWT.apply(this, arguments); } finally {
          const dt = performance.now() - t0;
          if (inFrame) {
            curUploadMs += dt;
            curUploadCalls++;
            curUploadBytes += byteLen(data);
          }
        }
      };
    }
    const origSub = GPUQueue.prototype.submit;
    GPUQueue.prototype.submit = function(cbs) {
      activeQueue = this;
      const t0 = performance.now();
      try { return origSub.apply(this, arguments); } finally {
        const dt = performance.now() - t0;
        if (inFrame) {
          curCmdMs += dt;
          curSubmits++;
          if (activeSubmitStart === null) activeSubmitStart = t0;
        }
      }
    };
  }

  const wrapCmd = (proto, name, counterKind) => {
    if (!proto || !proto[name]) return;
    const orig = proto[name];
    proto[name] = function(...args) {
      const t0 = performance.now();
      try { return orig.apply(this, args); } finally {
        const dt = performance.now() - t0;
        if (inFrame) {
          curCmdMs += dt;
          if (counterKind === 'draw') curDraws++;
          else if (counterKind === 'dispatch') curDispatches++;
          else if (counterKind === 'bundle') curBundles++;
        }
      }
    };
  };

  if (typeof GPUCommandEncoder !== 'undefined') {
    for (const passFn of ['beginRenderPass', 'beginComputePass']) {
      const orig = GPUCommandEncoder.prototype[passFn];
      if (!orig) continue;
      GPUCommandEncoder.prototype[passFn] = function(desc) {
        let nextDesc = desc;
        if (desc?.timestampWrites?.querySet && nativeTsQuerySets.has(desc.timestampWrites.querySet)) {
          const map = nativeTsSlotFrames.get(desc.timestampWrites.querySet);
          if (map && typeof desc.timestampWrites.beginningOfPassWriteIndex === 'number') {
            map.set(desc.timestampWrites.beginningOfPassWriteIndex, renderFrameSeq);
          }
        } else if (inFrame && nativeTsPoolLatestMs.size === 0 && tsState && tsState.armed && !tsState.busy && tsState.slot + 2 <= 64 && (!desc || !desc.timestampWrites)) {
          const s = tsState.slot;
          tsState.slot += 2;
          nextDesc = { ...(desc || {}), timestampWrites: { querySet: tsState.querySet, beginningOfPassWriteIndex: s, endOfPassWriteIndex: s + 1 } };
          this.__f3dTsActive = true;
        }
        const t0 = performance.now();
        try { return orig.call(this, nextDesc); } finally {
          if (inFrame) curCmdMs += performance.now() - t0;
        }
      };
    }
    const origFinish = GPUCommandEncoder.prototype.finish;
    if (origFinish) {
      GPUCommandEncoder.prototype.finish = function(...args) {
        const t0 = performance.now();
        try {
          if (this.__f3dTsActive && tsState && tsState.armed && !tsState.busy && tsState.slot > 0) {
            // Track that this frame has passes to resolve on end-of-frame helper encoder
            tsState.hasPassesThisFrame = true;
          }
          return origFinish.apply(this, args);
        } finally {
          if (inFrame) curCmdMs += performance.now() - t0;
        }
      };
    }
  }
  if (typeof GPURenderPassEncoder !== 'undefined') {
    wrapCmd(GPURenderPassEncoder.prototype, 'draw', 'draw');
    wrapCmd(GPURenderPassEncoder.prototype, 'drawIndexed', 'draw');
    wrapCmd(GPURenderPassEncoder.prototype, 'drawIndirect', 'draw');
    wrapCmd(GPURenderPassEncoder.prototype, 'drawIndexedIndirect', 'draw');
    wrapCmd(GPURenderPassEncoder.prototype, 'executeBundles', 'bundle');
    wrapCmd(GPURenderPassEncoder.prototype, 'setPipeline');
    wrapCmd(GPURenderPassEncoder.prototype, 'setBindGroup');
  }
  if (typeof GPUComputePassEncoder !== 'undefined') {
    wrapCmd(GPUComputePassEncoder.prototype, 'dispatchWorkgroups', 'dispatch');
    wrapCmd(GPUComputePassEncoder.prototype, 'dispatchWorkgroupsIndirect', 'dispatch');
    wrapCmd(GPUComputePassEncoder.prototype, 'setPipeline');
    wrapCmd(GPUComputePassEncoder.prototype, 'setBindGroup');
  }

  for (const Ctx of [typeof WebGL2RenderingContext !== 'undefined' ? WebGL2RenderingContext : null, typeof WebGLRenderingContext !== 'undefined' ? WebGLRenderingContext : null]) {
    if (!Ctx) continue;
    const p = Ctx.prototype;
    for (const fn of ['bufferSubData', 'bufferData', 'texSubImage2D', 'texImage2D']) {
      if (!p[fn]) continue;
      const orig = p[fn];
      p[fn] = function(...args) {
        if (!glCtx) {
          glCtx = this;
          try {
            glExt = this.getExtension?.('EXT_disjoint_timer_query_webgl2') || null;
            if (glExt) m.gpuTimingSource = 'webgl2-disjoint-timer-query';
          } catch {}
        }
        const t0 = performance.now();
        try { return orig.apply(this, args); } finally {
          const dt = performance.now() - t0;
          if (inFrame) {
            curUploadMs += dt;
            curUploadCalls++;
            for (const a of args) {
              if (a && typeof a.byteLength === 'number') { curUploadBytes += a.byteLength; break; }
            }
          }
        }
      };
    }
    wrapCmd(p, 'drawArrays', 'draw');
    wrapCmd(p, 'drawElements', 'draw');
    wrapCmd(p, 'drawArraysInstanced', 'draw');
    wrapCmd(p, 'drawElementsInstanced', 'draw');
  }

  if (navigator.gpu && navigator.gpu.requestAdapter) {
    const origReq = navigator.gpu.requestAdapter.bind(navigator.gpu);
    navigator.gpu.requestAdapter = async (...args) => {
      const a = await origReq(...args);
      if (a && !m.adapterInfo) {
        const info = a.info || {};
        m.adapterInfo = {
          vendor: info.vendor || '',
          architecture: info.architecture || '',
          device: info.device || '',
          description: info.description || '',
          isFallbackAdapter: Boolean(a.isFallbackAdapter ?? info.isFallbackAdapter ?? false),
        };
        m.features = Array.from(a.features || []);
        m.timestampQuerySupported = m.features.includes('timestamp-query');
        const lim = {};
        if (a.limits) {
          for (const k in a.limits) {
            if (typeof a.limits[k] === 'number') lim[k] = a.limits[k];
          }
        }
        m.limits = lim;
      }
      return a;
    };
  }

  const origRaf = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (cb) => origRaf((ts) => {
    const t0 = performance.now();
    curUploadMs = 0; curCmdMs = 0; curUploadCalls = 0; curUploadBytes = 0;
    curDraws = 0; curDispatches = 0; curBundles = 0; curSubmits = 0;
    activeSubmitStart = null;

    // Poll completed WebGL2 timer queries
    if (glCtx && glExt && glPendingQueries.length > 0) {
      const remaining = [];
      for (const q of glPendingQueries) {
        const avail = glCtx.getQueryParameter(q, glCtx.QUERY_RESULT_AVAILABLE);
        const disjoint = glCtx.getParameter(glExt.GPU_DISJOINT_EXT);
        if (avail) {
          if (!disjoint) {
            const ns = glCtx.getQueryParameter(q, glCtx.QUERY_RESULT);
            if (ns > 0) m.gpuHardwareTimestampMs.push(ns / 1e6);
          }
          glCtx.deleteQuery(q);
        } else {
          remaining.push(q);
        }
      }
      glPendingQueries = remaining;
    }

    let glQ = null;
    if (glCtx && glExt && m.frames >= 4 && m.frames % 3 === 0 && glPendingQueries.length < 4 && m.gpuHardwareTimestampMs.length < 25) {
      glQ = glCtx.createQuery();
      glCtx.beginQuery(glExt.TIME_ELAPSED_EXT, glQ);
    }

    if (nativeTsPoolLatestMs.size === 0 && tsState && !tsState.busy && m.frames >= 4 && m.frames % 3 === 0 && m.gpuHardwareTimestampMs.length < 25) {
      tsState.armed = true;
      tsState.slot = 0;
      tsState.hasPassesThisFrame = false;
    }

    inFrame = true;
    renderFrameSeq++;
    try { cb(ts); } finally {
      inFrame = false;
      if (glQ && glCtx && glExt) {
        glCtx.endQuery(glExt.TIME_ELAPSED_EXT);
        glPendingQueries.push(glQ);
      }
      const totalCpu = performance.now() - t0;
      const isRenderFrame = (curDraws + curDispatches + curBundles + curSubmits) > 0;
      if (isRenderFrame) {
        if (lastRafT !== null) m.frameDeltas.push(t0 - lastRafT);
        lastRafT = t0;
        m.rafCpuMs.push(totalCpu);
        m.uploadMsPerFrame.push(curUploadMs);
        m.cmdPrepMsPerFrame.push(curCmdMs);
        m.uploadCallsPerFrame.push(curUploadCalls);
        m.uploadBytesPerFrame.push(curUploadBytes);
        m.drawCallsPerFrame.push(curDraws);
        m.dispatchCallsPerFrame.push(curDispatches);
        m.bundleExecsPerFrame.push(curBundles);
        m.submitCallsPerFrame.push(curSubmits);
        m.frames++;
      }

      if (tsState && tsState.armed) {
        tsState.armed = false;
        const count = tsState.slot;
        if (count >= 2 && tsState.hasPassesThisFrame && nativeTsPoolLatestMs.size === 0) {
          tsState.busy = true;
          try {
            const enc = tsState.device.createCommandEncoder();
            enc.resolveQuerySet(tsState.querySet, 0, count, tsState.resolveBuf, 0);
            enc.copyBufferToBuffer(tsState.resolveBuf, 0, tsState.readBuf, 0, count * 8);
            tsState.device.queue.submit([enc.finish()]);
            tsState.readBuf.mapAsync(GPUMapMode.READ, 0, count * 8).then(() => {
              const vals = new BigInt64Array(tsState.readBuf.getMappedRange(0, count * 8));
              let sumNs = 0n;
              for (let i = 0; i < count; i += 2) {
                const d = vals[i + 1] - vals[i];
                if (d > 0n && d < 5_000_000_000n) sumNs += d;
              }
              tsState.readBuf.unmap();
              if (sumNs > 0n) m.gpuHardwareTimestampMs.push(Number(sumNs) / 1e6);
              tsState.busy = false;
            }).catch(() => { tsState.busy = false; });
          } catch {
            tsState.busy = false;
          }
        }
      }

      if (isRenderFrame && activeQueue && activeSubmitStart !== null && m.frames >= 4 && m.frames % 3 === 0 && m.gpuSubmitAckMs.length < 25) {
        const subT = activeSubmitStart;
        activeQueue.onSubmittedWorkDone().then(() => {
          m.gpuSubmitAckMs.push(Math.max(0, performance.now() - subT));
        }).catch(() => {});
      }
    }
  });
})();`;

function median(arr) {
  if (!arr || arr.length === 0) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function p95(arr) {
  if (!arr || arr.length === 0) return 0;
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(s.length * 0.95))];
}

async function runChromeProfileSession({ baseUrl, urlPath, postWarmupScript = null, targetFrames = 60, traceOutPath = null }) {
  const chromeBin = findChromeBinary();
  const profileDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_decomp_'));
  const proc = spawn(chromeBin, [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profileDir}`,
    '--no-first-run', '--no-default-browser-check', '--enable-unsafe-webgpu',
    '--disable-background-timer-throttling', '--window-size=640,480', 'about:blank',
  ], { stdio: ['ignore', 'pipe', 'pipe'] });
  let browserWs;
  try {
    const wsUrl = await new Promise((resolve, reject) => {
      const t = setTimeout(() => reject(new Error('Chrome startup timeout')), 15000); t.unref();
      let buf = '';
      proc.stderr.on('data', c => {
        buf += c.toString();
        const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
        if (m) { clearTimeout(t); resolve(m[1]); }
      });
      proc.on('exit', code => { clearTimeout(t); reject(new Error(`Chrome exited ${code}`)); });
    });
    const port = new URL(wsUrl).port;
    const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    const page = targets.find(t => t.type === 'page');
    browserWs = new WebSocket(wsUrl);
    await new Promise((r, j) => { browserWs.onopen = r; browserWs.onerror = j; });
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });

    let seq = 1;
    const pend = new Map();
    const errors = [];
    const traceChunks = [];
    let resolveTraceDone = null;
    ws.onmessage = ev => {
      const msg = JSON.parse(ev.data);
      if (msg.method === 'Runtime.exceptionThrown') {
        errors.push(msg.params?.exceptionDetails?.exception?.description ?? msg.params?.exceptionDetails?.text ?? 'exception');
      } else if (msg.method === 'Tracing.dataCollected' && Array.isArray(msg.params?.value)) {
        for (const e of msg.params.value) {
          // Keep main-thread & GPU slices without bloating disk.
          if (traceChunks.length < 4000 && (e.ph === 'X' || e.ph === 'B' || e.ph === 'E')) {
            traceChunks.push({ name: e.name, cat: e.cat, ph: e.ph, ts: e.ts, dur: e.dur, pid: e.pid, tid: e.tid });
          }
        }
      } else if (msg.method === 'Tracing.tracingComplete') {
        resolveTraceDone?.();
      }
      if (msg.id && pend.has(msg.id)) {
        const { res, rej } = pend.get(msg.id); pend.delete(msg.id);
        if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
      }
    };
    const send = (method, params = {}) => new Promise((res, rej) => {
      const id = seq++; pend.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params }));
    });

    await send('Page.enable');
    await send('Runtime.enable');
    await send('Profiler.enable');
    await send('Profiler.setSamplingInterval', { interval: 100 });
    await send('Emulation.setDeviceMetricsOverride', { width: 640, height: 480, deviceScaleFactor: 1, mobile: false });
    await send('Page.addScriptToEvaluateOnNewDocument', { source: PROFILER_PRELOAD });
    await send('Page.navigate', { url: `${baseUrl}${urlPath}` });

    // Wait for initial warmup (>= 18 frames or 4s)
    const warmEnd = Date.now() + 12000;
    while (Date.now() < warmEnd) {
      const r = await send('Runtime.evaluate', { expression: 'window.__f3dDecomp?.frames ?? 0', returnByValue: true });
      if ((r.result?.value ?? 0) >= 18) break;
      await new Promise(r => setTimeout(r, 150));
    }

    let controlNote = null;
    if (postWarmupScript) {
      const ctl = await send('Runtime.evaluate', { expression: postWarmupScript, returnByValue: true });
      controlNote = ctl.result?.value ?? null;
      await new Promise(r => setTimeout(r, 400));
    }

    // Reset steady-state counters and start V8 CPU profiler + Chrome Tracing
    await send('Runtime.evaluate', {
      expression: `(() => {
        const m = window.__f3dDecomp;
        m.frames = 0; m.frameDeltas.length = 0; m.rafCpuMs.length = 0;
        m.uploadMsPerFrame.length = 0; m.cmdPrepMsPerFrame.length = 0; m.gpuSubmitAckMs.length = 0;
        m.gpuHardwareTimestampMs.length = 0;
        m.uploadCallsPerFrame.length = 0; m.uploadBytesPerFrame.length = 0;
        m.drawCallsPerFrame.length = 0; m.dispatchCallsPerFrame.length = 0;
        m.bundleExecsPerFrame.length = 0; m.submitCallsPerFrame.length = 0;
      })()`,
      returnByValue: true,
    });
    const traceDone = new Promise(r => { resolveTraceDone = r; });
    await send('Tracing.start', {
      categories: 'devtools.timeline,v8.execute,gpu,disabled-by-default-gpu.service',
      transferMode: 'ReportEvents',
    });
    await send('Profiler.start');

    const measEnd = Date.now() + 12000;
    while (Date.now() < measEnd) {
      const r = await send('Runtime.evaluate', { expression: 'window.__f3dDecomp?.frames ?? 0', returnByValue: true });
      if ((r.result?.value ?? 0) >= targetFrames) break;
      await new Promise(r => setTimeout(r, 100));
    }

    const { profile } = await send('Profiler.stop');
    await send('Tracing.end');
    await Promise.race([traceDone, new Promise(r => setTimeout(r, 3000))]);

    const snapEv = await send('Runtime.evaluate', {
      expression: `(() => {
        const m = window.__f3dDecomp;
        const c = document.querySelector('canvas');
        return {
          frames: m.frames,
          frameDeltas: m.frameDeltas,
          rafCpuMs: m.rafCpuMs,
          uploadMsPerFrame: m.uploadMsPerFrame,
          cmdPrepMsPerFrame: m.cmdPrepMsPerFrame,
          gpuSubmitAckMs: m.gpuSubmitAckMs,
          gpuHardwareTimestampMs: m.gpuHardwareTimestampMs,
          gpuTimingSource: m.gpuTimingSource,
          uploadCallsPerFrame: m.uploadCallsPerFrame,
          uploadBytesPerFrame: m.uploadBytesPerFrame,
          drawCallsPerFrame: m.drawCallsPerFrame,
          dispatchCallsPerFrame: m.dispatchCallsPerFrame,
          bundleExecsPerFrame: m.bundleExecsPerFrame,
          submitCallsPerFrame: m.submitCallsPerFrame,
          adapterInfo: m.adapterInfo,
          timestampQuerySupported: m.timestampQuerySupported,
          preferredCanvasFormat: m.preferredCanvasFormat,
          wgslFeatures: m.wgslFeatures,
          features: m.features,
          limits: m.limits,
          hasCanvas: Boolean(c),
          canvasSize: c ? [c.width, c.height] : null,
          userAgent: navigator.userAgent,
        };
      })()`,
      returnByValue: true,
    });
    const v = snapEv.result?.value ?? {};
    ws.close();

    if (traceOutPath) {
      fs.mkdirSync(path.dirname(traceOutPath), { recursive: true });
      fs.writeFileSync(traceOutPath, JSON.stringify({ traceEvents: traceChunks }) + '\n');
    }

    const v8Attr = parseV8CpuProfileAttribution(profile);
    const traceAttr = parseChromeTraceAttribution(traceChunks);
    const frameIntervalMed = median(v.frameDeltas);
    const rafCpuMed = median(v.rafCpuMs);
    const uploadApiMed = median(v.uploadMsPerFrame);
    const cmdApiMed = median(v.cmdPrepMsPerFrame);

    // Combine V8 CPU profiler proportions with micro-timed API buckets so 4 CPU buckets sum to rafCpuMed
    const v8App = v8Attr.totals_ms.app_update;
    const v8Scene = v8Attr.totals_ms.scene_prep;
    const v8Upload = v8Attr.totals_ms.upload;
    const v8Cmd = v8Attr.totals_ms.command_prep;
    const v8Sum = v8App + v8Scene + v8Upload + v8Cmd;
    let appUpdateMs, scenePrepMs, uploadMs, cmdPrepMs;
    if (v8Sum > 0) {
      uploadMs = Math.max(uploadApiMed, rafCpuMed * (v8Upload / v8Sum));
      cmdPrepMs = Math.max(cmdApiMed, rafCpuMed * (v8Cmd / v8Sum));
      const apiSum = uploadMs + cmdPrepMs;
      const rem = Math.max(0, rafCpuMed - Math.min(rafCpuMed, apiSum));
      const appSceneSum = v8App + v8Scene;
      const appShare = appSceneSum > 0 ? v8App / appSceneSum : 0.35;
      appUpdateMs = rem * appShare;
      scenePrepMs = rem * (1 - appShare);
      // Renormalize if uploadMs + cmdPrepMs exceeded rafCpuMed
      const tot = appUpdateMs + scenePrepMs + uploadMs + cmdPrepMs;
      if (tot > 0 && Math.abs(tot - rafCpuMed) > 0.001) {
        const s = rafCpuMed / tot;
        appUpdateMs *= s; scenePrepMs *= s; uploadMs *= s; cmdPrepMs *= s;
      }
    } else {
      uploadMs = uploadApiMed;
      cmdPrepMs = cmdApiMed;
      const rem = Math.max(0, rafCpuMed - uploadMs - cmdPrepMs);
      appUpdateMs = rem * 0.35;
      scenePrepMs = rem * 0.65;
    }

    // Prefer real hardware GPU timestamp queries (WebGPU timestamp-query or WebGL2 EXT_disjoint_timer_query_webgl2);
    // keep submit->onSubmittedWorkDone separately since it includes IPC + swapchain VSync wait.
    const hwGpuMs = v.gpuHardwareTimestampMs?.length > 0 ? median(v.gpuHardwareTimestampMs) : null;
    const submitAckMs = v.gpuSubmitAckMs?.length > 0 ? median(v.gpuSubmitAckMs) : null;
    const traceGpuPerFrame = v.frames > 0 ? traceAttr.totals_ms.gpu_exec / v.frames : 0;
    const gpuExecMs = hwGpuMs !== null ? hwGpuMs : (submitAckMs !== null ? submitAckMs : traceGpuPerFrame);
    const gpuTimingSource = hwGpuMs !== null
      ? v.gpuTimingSource
      : (submitAckMs !== null ? 'queue-onSubmittedWorkDone-includes-vsync-ipc' : 'chrome-gpu-trace-inferred');

    return {
      ok: errors.length === 0 && v.hasCanvas && v.frames >= 10,
      errors,
      controlNote,
      frames: v.frames,
      user_agent: v.userAgent,
      adapter_info: v.adapterInfo,
      timestamp_query_supported: v.timestampQuerySupported,
      gpu_timing_source: gpuTimingSource,
      f3d_core_capability_record: v.adapterInfo ? toF3dCoreCapabilityRecord({
        os: { platform: os.platform(), release: os.release(), arch: process.arch },
        browser: { name: 'chrome', user_agent: v.userAgent },
        webgpu: {
          available: true,
          adapter_info: v.adapterInfo,
          features: v.features,
          limits: v.limits,
          preferred_canvas_format: v.preferredCanvasFormat,
          wgsl_language_features: v.wgslFeatures,
        },
        canvas_color_space: 'srgb',
      }) : null,
      raw_medians: {
        frame_interval_ms: +frameIntervalMed.toFixed(3),
        frame_interval_p95_ms: +p95(v.frameDeltas).toFixed(3),
        raf_cpu_ms: +rafCpuMed.toFixed(3),
        raf_cpu_p95_ms: +p95(v.rafCpuMs).toFixed(3),
        upload_api_ms: +uploadApiMed.toFixed(3),
        cmd_prep_api_ms: +cmdApiMed.toFixed(3),
        gpu_exec_ms: +gpuExecMs.toFixed(3),
        gpu_hw_timestamp_ms: hwGpuMs !== null ? +hwGpuMs.toFixed(3) : null,
        gpu_hw_timestamp_samples: v.gpuHardwareTimestampMs?.length ?? 0,
        gpu_submit_ack_ms: submitAckMs !== null ? +submitAckMs.toFixed(3) : null,
        gpu_ack_samples: v.gpuSubmitAckMs?.length ?? 0,
      },
      per_frame_counts: {
        upload_calls: Math.round(median(v.uploadCallsPerFrame)),
        upload_bytes: Math.round(median(v.uploadBytesPerFrame)),
        draw_calls: Math.round(median(v.drawCallsPerFrame)),
        dispatch_calls: Math.round(median(v.dispatchCallsPerFrame)),
        bundle_execs: Math.round(median(v.bundleExecsPerFrame)),
        queue_submits: Math.round(median(v.submitCallsPerFrame)),
      },
      categories_ms: {
        app_update: +appUpdateMs.toFixed(3),
        scene_prep: +scenePrepMs.toFixed(3),
        upload: +uploadMs.toFixed(3),
        command_prep: +cmdPrepMs.toFixed(3),
        gpu_exec: +gpuExecMs.toFixed(3),
      },
      v8_profile_totals_ms: v8Attr.totals_ms,
      trace_totals_ms: traceAttr.totals_ms,
      trace_file: traceOutPath ? path.relative(REPO_ROOT, traceOutPath) : null,
    };
  } finally {
    try { browserWs?.send(JSON.stringify({ id: 9999, method: 'Browser.close', params: {} })); } catch {}
    try { browserWs?.close(); } catch {}
    try { proc.stdout?.destroy(); proc.stderr?.destroy(); } catch {}
    if (proc.exitCode === null) proc.kill('SIGTERM');
    proc.unref();
  }
}

const CASES = [
  {
    id: 'H1-static',
    parent_case: 'H1',
    urlPath: '/examples/webgpu_performance_renderbundle.html',
    hypothesized_gain_source: 'Plan §15.2: static 4,000-mesh BundleGroup replay — baseline reference already amortizes draw encoding via BundleGroup; limited CPU gain when static.',
    removable_app_fraction: 0.0,
    removable_upload_fraction: 0.5,
  },
  {
    id: 'H1-dynamic',
    parent_case: 'H1',
    urlPath: '/examples/webgpu_performance_renderbundle.html',
    postWarmupScript: `(() => {
      const inputs = Array.from(document.querySelectorAll('input[type="checkbox"]'));
      for (const inp of inputs) {
        let el = inp;
        for (let d = 0; d < 6 && el; d++, el = el.parentElement) {
          const txt = (el.textContent || '').toLowerCase();
          if (txt.includes('dynamic') && txt.length < 40) {
            if (!inp.checked) {
              inp.checked = true;
              inp.dispatchEvent(new Event('change', { bubbles: true }));
              return 'enabled-dynamic-checkbox';
            }
            return 'dynamic-already-checked';
          }
        }
      }
      return 'dynamic-checkbox-not-found';
    })()`,
    hypothesized_gain_source: 'Plan §15.2: 4,000 dynamic per-mesh transforms + matrix/uniform uploads + bundle invalidation/re-encoding every frame.',
    removable_app_fraction: 0.25,
    removable_upload_fraction: 0.6,
  },
  {
    id: 'H1-nobundle',
    parent_case: 'H1',
    urlPath: '/examples/webgpu_performance_renderbundle.html?renderBundle=false',
    hypothesized_gain_source: 'Plan §15.2: 4,000 individual non-bundled MeshToonNodeMaterial draws per frame (the non-bundled functional control for H1).',
    removable_app_fraction: 0.0,
    removable_upload_fraction: 0.5,
  },
  {
    id: 'H2',
    parent_case: 'H2',
    urlPath: '/examples/webgl_marchingcubes.html',
    hypothesized_gain_source: 'Plan §15.2: JS MarchingCubes scalar field + polygonization + dynamic vertex bufferSubData upload + WebGL2 state overhead.',
    removable_app_fraction: 0.7, // MarchingCubes.update() CPU polygonization is targetable via Wasm SIMD / GPU compute
    removable_upload_fraction: 0.5,
  },
  {
    id: 'H7',
    parent_case: 'H7',
    urlPath: '/examples/webgpu_skinning_instancing_individual.html',
    hypothesized_gain_source: 'Plan §15.2: 30x per-frame AnimationMixer.setTime + bone hierarchy updateMatrixWorld + Skeleton.update + bone storage buffer upload feeding TSL compute skinning.',
    removable_app_fraction: 0.6, // Skeleton/bone hierarchy matrix accumulation inside animate() loop
    removable_upload_fraction: 0.5,
  },
  {
    id: 'H8-default-32k',
    parent_case: 'H8',
    urlPath: '/examples/webgpu_compute_particles_fluid.html',
    hypothesized_gain_source: 'Plan §15.2 & §20: 6 MLS-MPM GPU compute dispatches + 32,768 instanced particle draw — stress-test whether GPU compute/draw already dominates frame time.',
    removable_app_fraction: 0.0,
    removable_upload_fraction: 0.3,
  },
  {
    id: 'H8-stress-131k',
    parent_case: 'H8',
    urlPath: '/examples/webgpu_compute_particles_fluid.html',
    postWarmupScript: `(() => {
      const ranges = Array.from(document.querySelectorAll('input[type="range"]'));
      for (const r of ranges) {
        if (Number(r.max) >= 100000) {
          r.value = String(r.max);
          r.dispatchEvent(new Event('input', { bubbles: true }));
          r.dispatchEvent(new Event('change', { bubbles: true }));
          return 'set-particleCount-' + r.value;
        }
      }
      return 'particleCount-slider-not-found';
    })()`,
    hypothesized_gain_source: 'Plan §20: 131,072 particles MLS-MPM compute stress test — explicitly checks GPU-boundedness and required GPU-side compute/data-path budget.',
    removable_app_fraction: 0.0,
    removable_upload_fraction: 0.3,
  },
];

function renderCaseMarkdown(parentCase, entries, hostMeta) {
  const lines = [
    `# ${parentCase} Reference Critical-Path Decomposition (Structural Estimate)`,
    '',
    `- **Bead:** \`f3d-03-reference-profiles-and-bridge-tmt.4\``,
    `- **Stratum:** \`${hostMeta.stratum}\` (provisional contended host: \`load_1m=${hostMeta.host_load_avg_1m}\`, \`scored_eligible=false\`)`,
    `- **Selected Reference:** \`${entries[0].selected_reference}\` (from \`benchmarks/references/selection-v1.json\`)`,
    `- **Caveat:** Every implied speedup below is a **structural estimate** (\`1 / ((1 - p) + p/k + h)\` bounded by any irreducible GPU floor), **NOT** a measured FrankenThreeD speedup.`,
    '',
  ];
  for (const e of entries) {
    const m = e.model;
    const t = m.timing_ms;
    const r = m.removable_analysis;
    const b = m.implied_best_case_speedup;
    lines.push(
      `## Subcase: \`${e.id}\``,
      '',
      `- **Hypothesis (§15.2):** ${m.hypothesized_gain_source}`,
      `- **Repeatability (2 sessions):** s1 CPU=${e.sessions[0].raw_medians.raf_cpu_ms} ms / GPU=${e.sessions[0].raw_medians.gpu_exec_ms} ms; s2 CPU=${e.sessions[1].raw_medians.raf_cpu_ms} ms / GPU=${e.sessions[1].raw_medians.gpu_exec_ms} ms (CPU delta ${e.repeatability.cpu_delta_pct}%)`,
      `- **GPU timing source:** \`${e.sessions[0].gpu_timing_source}\` (hw timestamp=${e.sessions[0].raw_medians.gpu_hw_timestamp_ms ?? 'n/a'} ms, submit-to-ack=${e.sessions[0].raw_medians.gpu_submit_ack_ms ?? 'n/a'} ms)`,
      `- **Per-frame API activity (median):** uploads=${e.counts_median.upload_calls} (${e.counts_median.upload_bytes} B), draws=${e.counts_median.draw_calls}, dispatches=${e.counts_median.dispatch_calls}, bundleExecs=${e.counts_median.bundle_execs}, submits=${e.counts_median.queue_submits}`,
      '',
      '| Category | Median ms | Share of Frame | Attribution Mode |',
      '| --- | ---: | ---: | --- |',
      ...m.metric_events.map(ev => `| \`${ev.category}\` | ${ev.ms.toFixed(3)} | ${(ev.fraction * 100).toFixed(1)}% | ${ev.serial_or_overlapped} |`),
      '',
      `- **Serial CPU total:** \`${t.serial_cpu_total_ms} ms\` | **GPU exec:** \`${t.gpu_exec_ms} ms\` | **Overlapped CPU/GPU:** \`${t.overlapped_cpu_gpu_ms} ms\` | **Active pipeline critical path:** \`${t.active_pipeline_critical_ms} ms\` (uncapped \`${m.throughput_fps.uncapped_pipeline_fps} fps\`, observed rAF \`${m.throughput_fps.observed_raf_fps} fps\`, vsync_limited=\`${m.throughput_fps.vsync_limited}\`)`,
      `- **Bottleneck:** \`${m.bottleneck}\` | **Effective CPU-only removable \`p\`:** \`${(r.effective_cpu_only_removable_p * 100).toFixed(1)}%\` (raw CPU removable \`${(r.raw_cpu_removable_fraction * 100).toFixed(1)}%\`, GPU floor \`${(r.gpu_floor_fraction_of_active * 100).toFixed(1)}%\`)`,
      `- **Remaining bridge budget \`h\` (at k=inf):** for 2× = \`${r.bridge_budget_h_for_2x_at_kinf}\`, for 3× = \`${r.bridge_budget_h_for_3x_at_kinf}\``,
      `- **Structural implied best case (NOT a result):** k=5,h=0 → \`${b.k5_h0}×\` | k=10,h=0 → \`${b.k10_h0}×\` | k=∞,h=0 → \`${b.kinf_h0}×\` | k=∞,h=${r.measured_bridge_h_input} → \`${b.kinf_with_measured_h}×\``,
      `- **Verdict:** ${r.cpu_only_verdict}`,
      ...(r.gpu_side_data_path_budget_for_2x_ms !== undefined
        ? [`- **Required GPU data-path budget:** <= \`${r.gpu_side_data_path_budget_for_2x_ms} ms\` for 2×, <= \`${r.gpu_side_data_path_budget_for_3x_ms} ms\` for 3× (feeds F3D-20.4).`]
        : []),
      '',
    );
  }
  return lines.join('\n');
}

export async function runAllReferenceProfilesChrome({ targetFrames = 50 } = {}) {
  const serveRoot = path.resolve(REPO_ROOT, 'upstream/three.js');
  const selectionPath = path.join(REPO_ROOT, 'benchmarks/references/selection-v1.json');
  const selection = fs.existsSync(selectionPath) ? JSON.parse(fs.readFileSync(selectionPath, 'utf8')) : { cases: {} };

  const server = http.createServer((req, res) => {
    const clean = decodeURIComponent((req.url || '/').split('?')[0]);
    const file = path.resolve(serveRoot, '.' + clean);
    if (!file.startsWith(serveRoot) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      res.writeHead(404); res.end('Not found'); return;
    }
    const ext = path.extname(file).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME[ext] || 'application/octet-stream',
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    });
    fs.createReadStream(file).pipe(res);
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const baseUrl = `http://127.0.0.1:${server.address().port}`;
  const stratum = 'macos-apple-m5-ultra-chrome';
  const load1m = +os.loadavg()[0].toFixed(2);
  const contended = load1m > Math.max(4, os.cpus().length * 0.25);

  try {
    const entries = [];
    let capabilityRecord = null;
    for (const c of CASES) {
      const sessions = [];
      for (let s = 1; s <= 2; s++) {
        const traceOut = path.join(REPO_ROOT, `evidence/03.4/traces/${c.id}_s${s}.trace.json`);
        const res = await runChromeProfileSession({
          baseUrl,
          urlPath: c.urlPath,
          postWarmupScript: c.postWarmupScript ?? null,
          targetFrames,
          traceOutPath: traceOut,
        });
        if (!capabilityRecord && res.f3d_core_capability_record) capabilityRecord = res.f3d_core_capability_record;
        sessions.push(res);
      }
      const avgCat = {
        app_update: (sessions[0].categories_ms.app_update + sessions[1].categories_ms.app_update) / 2,
        scene_prep: (sessions[0].categories_ms.scene_prep + sessions[1].categories_ms.scene_prep) / 2,
        upload: (sessions[0].categories_ms.upload + sessions[1].categories_ms.upload) / 2,
        command_prep: (sessions[0].categories_ms.command_prep + sessions[1].categories_ms.command_prep) / 2,
        gpu_exec: (sessions[0].categories_ms.gpu_exec + sessions[1].categories_ms.gpu_exec) / 2,
      };
      const avgFrameInterval = (sessions[0].raw_medians.frame_interval_ms + sessions[1].raw_medians.frame_interval_ms) / 2;
      const cpu1 = sessions[0].raw_medians.raf_cpu_ms;
      const cpu2 = sessions[1].raw_medians.raf_cpu_ms;
      const cpuMean = (cpu1 + cpu2) / 2;
      const cpuDeltaPct = cpuMean > 0 ? +((Math.abs(cpu1 - cpu2) / cpuMean) * 100).toFixed(1) : 0;

      const model = computeCriticalPathModel({
        case_id: c.id,
        stratum,
        frame_interval_ms: avgFrameInterval,
        categories_ms: avgCat,
        measured_bridge_h: 0.05,
        removable_app_fraction: c.removable_app_fraction,
        removable_upload_fraction: c.removable_upload_fraction,
        hypothesized_gain_source: c.hypothesized_gain_source,
      });
      entries.push({
        id: c.id,
        parent_case: c.parent_case,
        selected_reference: selection.cases?.[c.parent_case]?.selected_reference ?? 'R0',
        sessions,
        repeatability: { cpu_s1_ms: cpu1, cpu_s2_ms: cpu2, cpu_delta_pct: cpuDeltaPct },
        counts_median: {
          upload_calls: Math.round((sessions[0].per_frame_counts.upload_calls + sessions[1].per_frame_counts.upload_calls) / 2),
          upload_bytes: Math.round((sessions[0].per_frame_counts.upload_bytes + sessions[1].per_frame_counts.upload_bytes) / 2),
          draw_calls: Math.round((sessions[0].per_frame_counts.draw_calls + sessions[1].per_frame_counts.draw_calls) / 2),
          dispatch_calls: Math.round((sessions[0].per_frame_counts.dispatch_calls + sessions[1].per_frame_counts.dispatch_calls) / 2),
          bundle_execs: Math.round((sessions[0].per_frame_counts.bundle_execs + sessions[1].per_frame_counts.bundle_execs) / 2),
          queue_submits: Math.round((sessions[0].per_frame_counts.queue_submits + sessions[1].per_frame_counts.queue_submits) / 2),
        },
        model,
      });
    }

    const report = {
      schema_version: '1.0.0',
      recorded_at: new Date().toISOString(),
      bead: 'f3d-03-reference-profiles-and-bridge-tmt.4',
      stratum,
      provisional_contended: contended,
      scored_eligible: !contended,
      host_load_avg_1m: load1m,
      f3d_core_capability_record: capabilityRecord,
      outstanding_strata: ['ios-iphone-17-pro-max-safari', 'macos-apple-m5-ultra-safari-uncontended'],
      structural_caveat: 'All removable-fraction p and implied best-case speedups are structural estimates from reference profiling, NOT measured candidate speedups.',
      cases: entries,
      metric_events: entries.flatMap(e => e.model.metric_events),
    };

    const outDir = path.join(REPO_ROOT, 'evidence/03.4');
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, 'reference_profile_decomp_m5_chrome.json'), JSON.stringify(report, null, 2) + '\n');

    for (const parent of ['H1', 'H2', 'H7', 'H8']) {
      const sub = entries.filter(e => e.parent_case === parent);
      fs.writeFileSync(path.join(outDir, `${parent}_decomposition.md`), renderCaseMarkdown(parent, sub, report) + '\n');
    }

    return report;
  } finally {
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const report = await runAllReferenceProfilesChrome();
  console.log(JSON.stringify({
    stratum: report.stratum,
    provisional_contended: report.provisional_contended,
    host_load_avg_1m: report.host_load_avg_1m,
    summary: report.cases.map(e => ({
      id: e.id,
      ok: e.sessions.every(s => s.ok),
      control: e.sessions[0].controlNote,
      gpu_src: e.sessions[0].gpu_timing_source,
      cpu_ms: e.model.timing_ms.serial_cpu_total_ms,
      gpu_ms: e.model.timing_ms.gpu_exec_ms,
      bottleneck: e.model.bottleneck,
      p_eff: e.model.removable_analysis.effective_cpu_only_removable_p,
      kinf_h0: e.model.implied_best_case_speedup.kinf_h0,
      counts: e.counts_median,
    })),
  }, null, 2));
}
