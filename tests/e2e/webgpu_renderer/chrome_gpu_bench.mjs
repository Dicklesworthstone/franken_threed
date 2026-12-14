#!/usr/bin/env node
/**
 * Paired Real-Hardware Chrome CDP WebGPU Benchmark Harness
 * (`tests/e2e/webgpu_renderer/chrome_gpu_bench.mjs`).
 *
 * Enforces every FrankenThreeD performance-honesty invariant (AGENTS.md & Plan §10):
 * - Strictly gates parity benchmarks via `assertParityHonestyGuard(visualPreset)`:
 *   non-parity visual presets (`studio`/`cinematic`) can NEVER claim parity speedups.
 * - Uses 2-credit `device.queue.onSubmittedWorkDone()` GPU completion pacing so
 *   frame times reflect actual completed GPU work, never unawaited JS submission bursts.
 * - Runs ABBA interleaved paired rounds inside the same hardware session to cancel
 *   thermal drift and OS background noise.
 * - Never drops failed candidate cells from the denominator (`failedCellCount` stays
 *   explicit and blocks aggregate speedup claims).
 * - Reports machine & adapter fingerprint, median, p95, paired speedup ratio, and
 *   deterministic 1,000-resample 95% bootstrap confidence intervals.
 */

import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {launchChromeWebGpuSession} from './chrome_gpu_verify.mjs';
import {measureCompletedFrames} from './completion_lane.mjs';
import {acquireReservedDeviceLock, evaluateReservedDevicePolicy} from '../../../tools/harness/reserved_device_check.mjs';
import {assertParityHonestyGuard} from '../../../tools/ingest/visual_preset.mjs';
import {
  GPU_FUSED_SKIN_MORPH_WGSL,
  packSkinMorphUniforms,
  makeInitialAtomicBounds,
} from '../../../tools/ingest/gpu_skin_morph_compute.mjs';
import {
  MC_SCALAR_FIELD_WGSL,
  MC_TETRA_EMIT_INDIRECT_WGSL,
  packMcGridUniforms,
} from '../../../tools/ingest/gpu_marching_cubes_compute.mjs';

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function percentile(sorted, p) {
  if (sorted.length === 0) return NaN;
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  return lo === hi ? sorted[lo] : sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

export function summarizeSamples(samples) {
  const sorted = samples.slice().sort((a, b) => a - b);
  const n = sorted.length;
  const sum = sorted.reduce((acc, v) => acc + v, 0);
  return Object.freeze({
    count: n,
    minMs: sorted[0] ?? NaN,
    medianMs: percentile(sorted, 0.5),
    meanMs: n > 0 ? sum / n : NaN,
    p95Ms: percentile(sorted, 0.95),
    p99Ms: percentile(sorted, 0.99),
    maxMs: sorted[n - 1] ?? NaN,
    iqrMs: percentile(sorted, 0.75) - percentile(sorted, 0.25),
  });
}

/**
 * Computes paired speedup ratio `median(ref) / median(cand)` plus a deterministic
 * 1,000-resample 95% bootstrap confidence interval across matched paired rounds.
 */
export function computePairedSpeedup(refSamples, candSamples, resamples = 1000) {
  const n = refSamples.length;
  if (!n || n !== candSamples.length) throw new RangeError('Expected complete paired rounds');
  for (let i = 0; i < n; i++) {
    if (![refSamples[i], candSamples[i]].every(t => Number.isFinite(t) && t > 0))
      throw new RangeError(`Invalid duration in paired round ${i}`);
  }
  const refMed = percentile(refSamples.slice(0, n).sort((a, b) => a - b), 0.5);
  const candMed = percentile(candSamples.slice(0, n).sort((a, b) => a - b), 0.5);
  const ratioMedian = candMed > 0 ? refMed / candMed : Infinity;

  const rand = mulberry32(0xf3d0095);
  const boot = new Array(resamples);
  for (let r = 0; r < resamples; r++) {
    const rb = new Array(n);
    const cb = new Array(n);
    for (let i = 0; i < n; i++) {
      const k = Math.floor(rand() * n);
      rb[i] = refSamples[k];
      cb[i] = candSamples[k];
    }
    rb.sort((a, b) => a - b);
    cb.sort((a, b) => a - b);
    const rm = percentile(rb, 0.5);
    const cm = percentile(cb, 0.5);
    boot[r] = cm > 0 ? rm / cm : Infinity;
  }
  boot.sort((a, b) => a - b);
  return Object.freeze({
    ratioMedian,
    ci95Low: percentile(boot, 0.025),
    ci95High: percentile(boot, 0.975),
    resamples,
  });
}

/**
 * Runs a suite of paired hardware WebGPU benchmarks in one Chrome CDP session.
 *
 * Each workload entry provides:
 *   `{ name, scope, referenceLabel, candidateLabel, setupAndMeasureScript, payload }`
 * where `setupAndMeasureScript` is an async browser function `(ctx, payload, opts) =>
 * { refRoundMs: number[], candRoundMs: number[], framesPerRound: number, verifiedParity: boolean }`
 * using 2-credit `device.queue.onSubmittedWorkDone()` pacing and ABBA interleaving.
 */
export async function runPairedHardwareBenchmarks({
  workloads,
  visualPreset = 'parity',
  warmupRounds = 2,
  measuredRounds = 8,
  framesPerRound = 16,
  requireHardware = false,
}) {
  // Honesty Guard: parity benchmarks MUST run in `parity` preset!
  assertParityHonestyGuard(visualPreset, 'paired-hardware-benchmark');

  if (![warmupRounds, measuredRounds, framesPerRound].every(n => Number.isSafeInteger(n) && n > 0))
    throw new RangeError('Expected positive warmup, measured round and frame counts');
  // Default runs are diagnostic. Hold the reservation across both halves of
  // every hardware pair, including the last GPU completion.
  const lock = requireHardware ? acquireReservedDeviceLock('.f3d-bench-device.lock') : null;
  let session;
  try {
    session = await launchChromeWebGpuSession({requireHardware});
    const checkHost = () => evaluateReservedDevicePolicy({
      loadAvg1m: os.loadavg()[0], cpuCount: os.cpus().length,
      capability: {webgpu: {available: true, is_fallback_adapter: session.adapterInfo.isFallbackAdapter}},
    });
    const before = checkHost();
    if (lock && !before.scored_eligible) throw new Error(before.reasons.join(', '));
    const machine = Object.freeze({
      timestampIso: new Date().toISOString(),
      platform: process.platform,
      arch: process.arch,
      nodeVersion: process.version,
      cpuModel: os.cpus()[0]?.model ?? 'unknown',
      cpuCores: os.cpus().length,
      userAgent: session.userAgent,
      adapterInfo: session.adapterInfo,
      hardwareVerified: session.adapterInfo.isFallbackAdapter === false,
      visualPreset,
      isParity: true,
    });

    const cells = [];
    for (const wl of workloads) {
      let cell;
      try {
        const res = await session.runGpuScript(wl.script, {
          ...wl.payload,
          warmupRounds,
          measuredRounds,
          framesPerRound,
        });
        if (!res.ok) {
          cell = {
            name: wl.name,
            scope: wl.scope ?? 'kernel-microbenchmark',
            referenceLabel: wl.referenceLabel,
            candidateLabel: wl.candidateLabel,
            status: 'failed',
            error: res.thrown || res.gpuErrors.join('; '),
            verifiedParity: false,
          };
        } else {
          const {refRoundMs, candRoundMs, verifiedParity, metadata = {}} = res.result;
          if (verifiedParity !== true || refRoundMs.length !== measuredRounds || candRoundMs.length !== measuredRounds)
            throw new Error('Parity verification failed or incomplete round count');
          // Both halves have the same frame count. Validate the original
          // durations before division can coerce a nonnumeric CDP value.
          const speedup = computePairedSpeedup(refRoundMs, candRoundMs);
          const refPerFrame = refRoundMs.map(ms => ms / framesPerRound);
          const candPerFrame = candRoundMs.map(ms => ms / framesPerRound);
          const refStats = summarizeSamples(refPerFrame);
          const candStats = summarizeSamples(candPerFrame);
          cell = {
            name: wl.name,
            scope: wl.scope ?? 'kernel-microbenchmark',
            referenceLabel: wl.referenceLabel,
            candidateLabel: wl.candidateLabel,
            status: 'ok',
            error: null,
            verifiedParity,
            warmupRounds,
            framesPerRound,
            measuredRounds,
            refRoundMs, candRoundMs,
            referenceMsPerFrame: refStats,
            candidateMsPerFrame: candStats,
            pairedSpeedup: speedup,
            metadata,
          };
        }
      } catch (err) {
        // Honesty Rule #6: NEVER exclude a failed cell from the denominator!
        cell = {
          name: wl.name,
          scope: wl.scope ?? 'kernel-microbenchmark',
          referenceLabel: wl.referenceLabel,
          candidateLabel: wl.candidateLabel,
          status: 'failed',
          error: String(err?.message || err),
          verifiedParity: false,
        };
      }
      cells.push(cell);
    }

    const totalCells = cells.length;
    const passedCells = cells.filter(c => c.status === 'ok').length;
    const failedCells = totalCells - passedCells;
    const after = checkHost();

    return Object.freeze({
      schema: 'f3d-paired-hardware-benchmark-v1',
      machine,
      reservation: {held: Boolean(lock), before, after},
      summary: Object.freeze({
        totalCells,
        passedCells,
        failedCells,
        allCellsPassed: failedCells === 0 && totalCells > 0,
        hardwareSpeedupClaimPermitted: failedCells === 0 && totalCells > 0 &&
          Boolean(lock) && before.scored_eligible && after.scored_eligible,
      }),
      cells,
    });
  } finally {
    try { await session?.close(); } finally { lock?.release(); }
  }
}

/**
 * Built-in paired hardware kernel micro-benchmark:
 * Reference: CPU JS morph + 4-bone LBS skinning + full `queue.writeBuffer` vertex upload per frame.
 * Candidate: FrankenThreeD PARITY-SAFE `GPU_FUSED_SKIN_MORPH_WGSL` compute dispatch (only 4 bone
 * matrices + 2 morph weights uploaded per frame) with 2-credit GPU completion pacing.
 */
export function createH7SkinMorphBenchmarkWorkload(vertexCount = 4096) {
  const uniforms = Array.from(
    new Uint8Array(packSkinMorphUniforms({vertexCount, morphTargetCount: 2, boneCount: 4, flags: 7})),
  );
  const initBounds = Array.from(makeInitialAtomicBounds());
  return {
    name: `H7-skin-morph-${vertexCount}v`,
    scope: 'kernel-microbenchmark (NOT full-app Three.js r186 speedup)',
    referenceLabel: 'CPU-JS-morph+skin + full-vertex-writeBuffer (2-credit GPU fenced)',
    candidateLabel: 'F3D-GPU-compute-fused-skin+morph+bounds (2-credit GPU fenced)',
    payload: {
      vertexCount,
      wgsl: GPU_FUSED_SKIN_MORPH_WGSL,
      uniforms,
      initBounds,
    },
    script: `async ({ device }, p) => {
      const N = p.vertexCount;
      const basePosNorm = new Float32Array(N * 8);
      const morphDeltas = new Float32Array(2 * N * 8);
      const skinJoints = new Uint32Array(N * 4);
      const skinWeights = new Float32Array(N * 4);
      for (let v = 0; v < N; v++) {
        const a = (v / N) * 6.2831853;
        basePosNorm[v * 8] = Math.cos(a); basePosNorm[v * 8 + 1] = (v % 16) * 0.1; basePosNorm[v * 8 + 2] = Math.sin(a); basePosNorm[v * 8 + 3] = 1;
        basePosNorm[v * 8 + 4] = Math.cos(a); basePosNorm[v * 8 + 6] = Math.sin(a);
        morphDeltas[v * 8] = 0.2; morphDeltas[v * 8 + 1] = 0.1;
        morphDeltas[(N + v) * 8 + 2] = -0.15;
        skinJoints[v * 4] = v & 3; skinJoints[v * 4 + 1] = (v + 1) & 3;
        skinWeights[v * 4] = 0.7; skinWeights[v * 4 + 1] = 0.3;
      }

      const pipe = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: p.wgsl }), entryPoint: 'main' },
      });
      const mkBuf = (arr, usage) => {
        const b = device.createBuffer({ size: Math.max(16, arr.byteLength), usage: usage | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(b, 0, arr);
        return b;
      };
      const uB = mkBuf(new Uint8Array(p.uniforms), GPUBufferUsage.UNIFORM);
      const baseB = mkBuf(basePosNorm, GPUBufferUsage.STORAGE);
      const morphB = mkBuf(morphDeltas, GPUBufferUsage.STORAGE);
      const mwB = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const sjB = mkBuf(skinJoints, GPUBufferUsage.STORAGE);
      const swB = mkBuf(skinWeights, GPUBufferUsage.STORAGE);
      const bmB = device.createBuffer({ size: 4 * 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const outBytes = N * 8 * 4;
      const gpuOutB = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const cpuUploadB = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      const boundsB = mkBuf(new Uint32Array(p.initBounds), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uB } },
          { binding: 1, resource: { buffer: baseB } },
          { binding: 2, resource: { buffer: morphB } },
          { binding: 3, resource: { buffer: mwB } },
          { binding: 4, resource: { buffer: sjB } },
          { binding: 5, resource: { buffer: swB } },
          { binding: 6, resource: { buffer: bmB } },
          { binding: 7, resource: { buffer: gpuOutB } },
          { binding: 8, resource: { buffer: boundsB } },
        ],
      });

      const cpuOut = new Float32Array(N * 8);
      const morphW = new Float32Array(4);
      const bones = new Float32Array(64);
      const initBoundsArr = new Uint32Array(p.initBounds);

      function updateAnimParams(f) {
        const ang = f * 0.05;
        const c = Math.cos(ang), s = Math.sin(ang);
        morphW[0] = 0.5 * Math.sin(ang); morphW[1] = 0.3 * Math.cos(ang);
        for (let b = 0; b < 4; b++) {
          const o = b * 16;
          bones[o] = c; bones[o+1] = 0; bones[o+2] = -s; bones[o+3] = 0;
          bones[o+4] = 0; bones[o+5] = 1; bones[o+6] = 0; bones[o+7] = 0;
          bones[o+8] = s; bones[o+9] = 0; bones[o+10] = c; bones[o+11] = 0;
          bones[o+12] = b * 0.5; bones[o+13] = 0.25 * s; bones[o+14] = -b * 0.25; bones[o+15] = 1;
        }
      }

      // 2-credit in-flight GPU completion pacer
      async function runWithTwoCredits(frames, stepFn) {
        const result = await (${measureCompletedFrames})({frames, update: stepFn, complete: () => device.queue.onSubmittedWorkDone()});
        return result.elapsedMs;
      }

      function cpuReferenceFrame(f) {
        updateAnimParams(f);
        const w0 = morphW[0], w1 = morphW[1];
        for (let v = 0; v < N; v++) {
          const vo = v * 8;
          const px = basePosNorm[vo] + morphDeltas[vo] * w0;
          const py = basePosNorm[vo + 1] + morphDeltas[vo + 1] * w0;
          const pz = basePosNorm[vo + 2] + morphDeltas[(N + v) * 8 + 2] * w1;
          const nx = basePosNorm[vo + 4], ny = basePosNorm[vo + 5], nz = basePosNorm[vo + 6];
          const b0 = skinJoints[v * 4] * 16, b1 = skinJoints[v * 4 + 1] * 16;
          const sx = (bones[b0]*px + bones[b0+4]*py + bones[b0+8]*pz + bones[b0+12])*0.7 + (bones[b1]*px + bones[b1+4]*py + bones[b1+8]*pz + bones[b1+12])*0.3;
          const sy = (bones[b0+1]*px + bones[b0+5]*py + bones[b0+9]*pz + bones[b0+13])*0.7 + (bones[b1+1]*px + bones[b1+5]*py + bones[b1+9]*pz + bones[b1+13])*0.3;
          const sz = (bones[b0+2]*px + bones[b0+6]*py + bones[b0+10]*pz + bones[b0+14])*0.7 + (bones[b1+2]*px + bones[b1+6]*py + bones[b1+10]*pz + bones[b1+14])*0.3;
          const snx = (bones[b0]*nx + bones[b0+4]*ny + bones[b0+8]*nz)*0.7 + (bones[b1]*nx + bones[b1+4]*ny + bones[b1+8]*nz)*0.3;
          const sny = (bones[b0+1]*nx + bones[b0+5]*ny + bones[b0+9]*nz)*0.7 + (bones[b1+1]*nx + bones[b1+5]*ny + bones[b1+9]*nz)*0.3;
          const snz = (bones[b0+2]*nx + bones[b0+6]*ny + bones[b0+10]*nz)*0.7 + (bones[b1+2]*nx + bones[b1+6]*ny + bones[b1+10]*nz)*0.3;
          const nl = Math.hypot(snx, sny, snz) || 1;
          cpuOut[vo] = sx; cpuOut[vo+1] = sy; cpuOut[vo+2] = sz; cpuOut[vo+3] = 1;
          cpuOut[vo+4] = snx/nl; cpuOut[vo+5] = sny/nl; cpuOut[vo+6] = snz/nl; cpuOut[vo+7] = 0;
        }
        device.queue.writeBuffer(cpuUploadB, 0, cpuOut);
        const enc = device.createCommandEncoder();
        device.queue.submit([enc.finish()]);
      }

      function gpuCandidateFrame(f) {
        updateAnimParams(f);
        device.queue.writeBuffer(mwB, 0, morphW);
        device.queue.writeBuffer(bmB, 0, bones);
        device.queue.writeBuffer(boundsB, 0, initBoundsArr);
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 64), 1, 1);
        pass.end();
        device.queue.submit([enc.finish()]);
      }

      // Parity check on frame 7 before timing!
      cpuReferenceFrame(7);
      gpuCandidateFrame(7);
      const readB = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const checkEnc = device.createCommandEncoder();
      checkEnc.copyBufferToBuffer(gpuOutB, 0, readB, 0, outBytes);
      device.queue.submit([checkEnc.finish()]);
      await readB.mapAsync(GPUMapMode.READ);
      const gpuCheck = new Float32Array(readB.getMappedRange());
      let maxParityErr = 0;
      for (let i = 0; i < N * 8; i++) {
        const e = Math.abs(gpuCheck[i] - cpuOut[i]);
        maxParityErr = Math.max(maxParityErr, e);
      }
      readB.unmap(); readB.destroy();

      // Warmup
      for (let w = 0; w < p.warmupRounds; w++) {
        await runWithTwoCredits(p.framesPerRound, cpuReferenceFrame);
        await runWithTwoCredits(p.framesPerRound, gpuCandidateFrame);
      }

      // ABBA interleaved measured rounds
      const refRoundMs = [];
      const candRoundMs = [];
      for (let r = 0; r < p.measuredRounds; r++) {
        if ((r & 1) === 0) {
          refRoundMs.push(await runWithTwoCredits(p.framesPerRound, cpuReferenceFrame));
          candRoundMs.push(await runWithTwoCredits(p.framesPerRound, gpuCandidateFrame));
        } else {
          candRoundMs.push(await runWithTwoCredits(p.framesPerRound, gpuCandidateFrame));
          refRoundMs.push(await runWithTwoCredits(p.framesPerRound, cpuReferenceFrame));
        }
      }

      for (const b of [uB, baseB, morphB, mwB, sjB, swB, bmB, gpuOutB, cpuUploadB, boundsB]) b.destroy();
      return {
        refRoundMs,
        candRoundMs,
        verifiedParity: maxParityErr < 1e-4,
        metadata: { vertexCount: N, maxParityErr },
      };
    }`,
  };
}

/**
 * Built-in paired hardware kernel micro-benchmark:
 * Reference: CPU JS 3D metaball density field evaluation + `queue.writeBuffer` upload per frame.
 * Candidate: FrankenThreeD PARITY-SAFE `MC_SCALAR_FIELD_WGSL` + `MC_TETRA_EMIT_INDIRECT_WGSL`
 * (zero CPU field/vertex upload; emits directly to `DrawIndirectArgs`).
 */
export function createH2MarchingCubesBenchmarkWorkload(gridDim = 20) {
  const maxVertices = Math.max(65536, gridDim * gridDim * 256);
  const uniforms = Array.from(
    new Uint8Array(packMcGridUniforms({gridDim, isoLevel: 1.5, ballCount: 3, maxVertices, domainMin: -1, domainMax: 1})),
  );
  return {
    name: `H2-marching-cubes-${gridDim}cubed`,
    scope: 'kernel-microbenchmark (NOT full-app Three.js r186 speedup)',
    referenceLabel: 'CPU-JS-3D-scalar-field+gradient + writeBuffer (2-credit GPU fenced)',
    candidateLabel: 'F3D-GPU-compute-field+tetra-prefix-sum-DrawIndirect (2-credit GPU fenced)',
    payload: {
      gridDim,
      maxVertices,
      uniforms,
      fieldWgsl: MC_SCALAR_FIELD_WGSL,
      emitWgsl: MC_TETRA_EMIT_INDIRECT_WGSL,
    },
    script: `async ({ device }, p) => {
      const n = p.gridDim;
      const cellSize = 2.0 / (n - 1);
      const fieldPipe = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: p.fieldWgsl }), entryPoint: 'main' },
      });
      const emitPipe = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: p.emitWgsl }), entryPoint: 'main' },
      });
      const uB = device.createBuffer({ size: p.uniforms.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(uB, 0, new Uint8Array(p.uniforms));
      const ballsB = device.createBuffer({ size: 3 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const fieldBytes = n * n * n * 16;
      const fieldB = device.createBuffer({ size: fieldBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const indB = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      const vertsB = device.createBuffer({ size: p.maxVertices * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX });
      const fieldBg = device.createBindGroup({ layout: fieldPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: uB } },
        { binding: 1, resource: { buffer: ballsB } },
        { binding: 2, resource: { buffer: fieldB } },
      ]});
      const emitBg = device.createBindGroup({ layout: emitPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: uB } },
        { binding: 1, resource: { buffer: fieldB } },
        { binding: 2, resource: { buffer: indB } },
        { binding: 3, resource: { buffer: vertsB } },
      ]});

      const cpuField = new Float32Array(n * n * n * 4);
      const balls = new Float32Array(12);
      const zeroInd = new Uint32Array([0, 1, 0, 0]);
      const wg = Math.ceil(n / 4);

      function setBalls(f) {
        const t = f * 0.1;
        balls[0] = -0.35 + 0.1 * Math.cos(t); balls[1] = 0.05 * Math.sin(t); balls[2] = 0; balls[3] = 0.25;
        balls[4] =  0.35 - 0.1 * Math.sin(t); balls[5] = 0.1 * Math.cos(t); balls[6] = 0; balls[7] = 0.25;
        balls[8] =  0.0; balls[9] = -0.2; balls[10] = 0.15 * Math.sin(t); balls[11] = 0.22;
      }

      async function runWithTwoCredits(frames, stepFn) {
        const result = await (${measureCompletedFrames})({frames, update: stepFn, complete: () => device.queue.onSubmittedWorkDone()});
        return result.elapsedMs;
      }

      function cpuReferenceFrame(f) {
        setBalls(f);
        for (let z = 0; z < n; z++) {
          const pz = -1 + z * cellSize;
          for (let y = 0; y < n; y++) {
            const py = -1 + y * cellSize;
            for (let x = 0; x < n; x++) {
              const px = -1 + x * cellSize;
              let dens = 0, gx = 0, gy = 0, gz = 0;
              for (let b = 0; b < 3; b++) {
                const dx = px - balls[b*4], dy = py - balls[b*4+1], dz = pz - balls[b*4+2], w = balls[b*4+3];
                const inv = 1 / (dx*dx + dy*dy + dz*dz + 1e-4);
                dens += w * inv;
                const g = 2 * w * inv * inv;
                gx += dx * g; gy += dy * g; gz += dz * g;
              }
              const idx = ((z * n + y) * n + x) * 4;
              cpuField[idx] = gx; cpuField[idx+1] = gy; cpuField[idx+2] = gz; cpuField[idx+3] = dens;
            }
          }
        }
        device.queue.writeBuffer(fieldB, 0, cpuField);
        device.queue.writeBuffer(indB, 0, zeroInd);
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(emitPipe); pass.setBindGroup(0, emitBg); pass.dispatchWorkgroups(wg, wg, wg); pass.end();
        device.queue.submit([enc.finish()]);
      }

      function gpuCandidateFrame(f) {
        setBalls(f);
        device.queue.writeBuffer(ballsB, 0, balls);
        device.queue.writeBuffer(indB, 0, zeroInd);
        const enc = device.createCommandEncoder();
        let pass = enc.beginComputePass();
        pass.setPipeline(fieldPipe); pass.setBindGroup(0, fieldBg); pass.dispatchWorkgroups(wg, wg, wg); pass.end();
        pass = enc.beginComputePass();
        pass.setPipeline(emitPipe); pass.setBindGroup(0, emitBg); pass.dispatchWorkgroups(wg, wg, wg); pass.end();
        device.queue.submit([enc.finish()]);
      }

      // Verify exact identical vertex count emitted by CPU-field vs GPU-field paths
      const readInd = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      async function readVertexCount(fn) {
        fn(3);
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(indB, 0, readInd, 0, 16);
        device.queue.submit([enc.finish()]);
        await readInd.mapAsync(GPUMapMode.READ);
        const count = new Uint32Array(readInd.getMappedRange())[0];
        readInd.unmap();
        return count;
      }
      const refVerts = await readVertexCount(cpuReferenceFrame);
      const candVerts = await readVertexCount(gpuCandidateFrame);
      readInd.destroy();

      for (let w = 0; w < p.warmupRounds; w++) {
        await runWithTwoCredits(p.framesPerRound, cpuReferenceFrame);
        await runWithTwoCredits(p.framesPerRound, gpuCandidateFrame);
      }

      const refRoundMs = [];
      const candRoundMs = [];
      for (let r = 0; r < p.measuredRounds; r++) {
        if ((r & 1) === 0) {
          refRoundMs.push(await runWithTwoCredits(p.framesPerRound, cpuReferenceFrame));
          candRoundMs.push(await runWithTwoCredits(p.framesPerRound, gpuCandidateFrame));
        } else {
          candRoundMs.push(await runWithTwoCredits(p.framesPerRound, gpuCandidateFrame));
          refRoundMs.push(await runWithTwoCredits(p.framesPerRound, cpuReferenceFrame));
        }
      }

      for (const b of [uB, ballsB, fieldB, indB, vertsB]) b.destroy();
      return {
        refRoundMs,
        candRoundMs,
        verifiedParity: refVerts > 0 && refVerts === candVerts,
        metadata: { gridDim: n, refVerts, candVerts },
      };
    }`,
  };
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  runPairedHardwareBenchmarks({
    workloads: [
      createH7SkinMorphBenchmarkWorkload(4096),
      createH7SkinMorphBenchmarkWorkload(65536),
      createH2MarchingCubesBenchmarkWorkload(20),
      createH2MarchingCubesBenchmarkWorkload(40),
    ],
    visualPreset: 'parity',
    warmupRounds: 2,
    measuredRounds: 8,
    framesPerRound: 16,
  })
    .then(report => {
      console.log(JSON.stringify(report, null, 2));
      if (!report.summary.allCellsPassed) process.exit(1);
    })
    .catch(err => {
      console.error(err);
      process.exit(1);
    });
}
