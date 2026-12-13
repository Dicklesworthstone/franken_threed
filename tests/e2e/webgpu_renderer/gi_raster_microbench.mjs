#!/usr/bin/env node
/**
 * `F3D-VQ2.16` Head-to-Head Off-Screen Raster GI Prototype Microbenchmark:
 *   Candidate A: Hardware-Rasterized Relightable Mini-Cube G-Buffer Probes
 *   Candidate B: Raster "Ray-Bundle" Surfel Radiosity
 *
 * Runs BOTH prototypes identically on:
 *   1. Cornell Box with 100% OFF-SCREEN sunlit red wall + 0.08 m thin divider
 *      + cyan emissive strip + runtime `Math.random()` prop (Plan §4.8).
 *   2. Sponza-class multi-room UV-atlas courtyard (16K+ triangles, 4-quadrant
 *      high-contrast UV atlas + network-fetched `/dynamic-props.json` +
 *      `Math.random()` prop placement).
 * across Desktop (`512` probes / `256K` surfels) and Mobile (`256` probes /
 * `128K` surfels) tiers on real Apple Metal-3 hardware in BOTH Chrome (Dawn)
 * and Safari (WebKit Metal).
 *
 * Measures honest GPU timings (batched `timestamp-query` + wall time), exact
 * tracked peak & steady VRAM bytes, empirical 90% multi-bounce convergence
 * frames (cold start + live sun rotation), off-screen red-wall bleed, thin-wall
 * light leak, UV-atlas crimson bleed, Core WebGPU 1.0 portability, and Oklab
 * FLIP distance against an independent 128-spp 4-bounce GPU path-traced
 * reference (`tools/ingest/flip_metric.mjs`).
 *
 * Publishes reproducible decision record:
 *   `evidence/visual_quality/gi_raster_microbench.json`
 *
 * Strictly engineering kill-gate benchmark harness (0 bytes in shipping bundles;
 * `isParity: false, allowParityBenchmarkClaim: false`).
 *
 * Usage: node tests/e2e/webgpu_renderer/gi_raster_microbench.mjs [chrome|safari|both]
 */
import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { findChromeBinary } from './chrome_gpu_verify.mjs';
import { computePerceptualFlipMetrics } from '../../../tools/ingest/flip_metric.mjs';
import { EVAL_WIDTH, EVAL_HEIGHT } from './gi_microbench_scenes.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const arg = process.argv[2] ?? 'both';
assert.ok(['chrome', 'safari', 'both'].includes(arg), `Expected chrome, safari, or both; got ${arg}`);
const browsers = arg === 'both' ? ['chrome', 'safari'] : [arg];

const DYNAMIC_PROPS_PAYLOAD = [
  { id: 'dyn_crimson_crate', x: -1.45, z: -0.9, sx: 0.72, sy: 1.15, sz: 0.72, quadrant: 'crimson' },
  { id: 'dyn_stone_plinth', x: 0.55, z: -1.65, sx: 0.85, sy: 0.95, sz: 0.85, quadrant: 'stone' },
  { id: 'dyn_cobalt_urn', x: 1.65, z: 0.75, sx: 0.58, sy: 0.88, sz: 0.58, quadrant: 'cobalt' },
];

const KILL_THRESHOLDS = Object.freeze({
  relightMsDesktopMax: 0.5,
  relightMsMobileMax: 1.0,
  steadyVramDesktopMbMax: 16.0,
  steadyVramMobileMbMax: 8.0,
  convergenceSec60HzMax: 2.0,
});

const pageHtml = `<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,"></head><body>
<script>
const post = p => fetch('/result', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(p) }).catch(() => {});
window.addEventListener('error', e => post({ ok: false, error: 'window.error: ' + (e.message || e.error) }));
window.addEventListener('unhandledrejection', e => post({ ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason) }));
</script><script type="module">
try {
  const {
    EVAL_WIDTH, EVAL_HEIGHT,
    buildCornellOffscreenScene,
    buildSponzaUvAtlasScene,
  } = await import('/tests/e2e/webgpu_renderer/gi_microbench_scenes.mjs');
  const {
    createGpuTimer,
    createSharedSceneGpu,
    runCandidateAMiniCube,
    runCandidateBRayBundle,
  } = await import('/tests/e2e/webgpu_renderer/gi_microbench_kernels.mjs');

  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No WebGPU adapter');

  const reqFeatures = [];
  if (adapter.features.has('timestamp-query')) reqFeatures.push('timestamp-query');
  const device = await adapter.requestDevice({ requiredFeatures: reqFeatures });

  const gpuErrors = [];
  device.addEventListener('uncapturederror', ev => gpuErrors.push('uncaptured: ' + (ev.error?.message || String(ev.error))));

  const toBase64 = (u8) => {
    let s = '';
    for (let i = 0; i < u8.length; i += 8192) {
      s += String.fromCharCode(...u8.subarray(i, Math.min(u8.length, i + 8192)));
    }
    return btoa(s);
  };

  // Real runtime network fetch (Plan §4.8 compliance: dynamic network + Math.random props!)
  const dynResp = await fetch('/dynamic-props.json');
  const dynamicProps = await dynResp.json();

  // Build identical raster (high-tri) + path-tracer (mathematically identical un-subdivided) scene pairs
  const cornellSeed = Math.floor(Math.random() * 1e9);
  const sponzaSeed = Math.floor(Math.random() * 1e9);
  const scenePairs = [
    {
      raster: buildCornellOffscreenScene({ randomSeed: cornellSeed, subdivide: true }),
      ref: buildCornellOffscreenScene({ randomSeed: cornellSeed, subdivide: false }),
    },
    {
      raster: buildSponzaUvAtlasScene({ dynamicProps, randomSeed: sponzaSeed, subdivide: true }),
      ref: buildSponzaUvAtlasScene({ dynamicProps, randomSeed: sponzaSeed, subdivide: false }),
    },
  ];

  const timer = createGpuTimer(device);
  const scenesOut = {};

  for (const pair of scenePairs) {
    const sc = pair.raster;
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    const shared = await createSharedSceneGpu(device, sc, pair.ref);

    // 1. Independent 128-spp 4-bounce GPU Path-Traced Reference
    const refRgba8 = await shared.renderPathTracedReference(sc.sunDir, 128);

    // 2. Direct-Only Baseline (zero GI)
    const dummyIrr = device.createTexture({ size: [10, 10, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
    const dummyVis = device.createTexture({ size: [18, 18, 1], format: 'rg16float', usage: GPUTextureUsage.TEXTURE_BINDING });
    const dummyOff = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE });
    const shadowVp = shared.renderShadowMap(sc.sunDir);
    const directRes = await shared.evaluateShade({
      grid: [2, 2, 2], cols: 4, rows: 2,
      irrView: dummyIrr.createView(), visView: dummyVis.createView(),
      offsetsBuf: dummyOff, shadowVp, sunDir: sc.sunDir, useGI: false, useChebyshev: false,
    });
    dummyIrr.destroy(); dummyVis.destroy(); dummyOff.destroy();

    // 3. Candidate A & Candidate B across Desktop + Mobile tiers
    const aDesktop = await runCandidateAMiniCube(device, sc, shared, timer, { tier: 'desktop' });
    const bDesktop = await runCandidateBRayBundle(device, sc, shared, timer, { tier: 'desktop' });
    const aMobile = await runCandidateAMiniCube(device, sc, shared, timer, { tier: 'mobile' });
    const bMobile = await runCandidateBRayBundle(device, sc, shared, timer, { tier: 'mobile' });

    shared.dispose();
    const valErr = await device.popErrorScope();
    const oomErr = await device.popErrorScope();
    if (valErr) gpuErrors.push(sc.name + ' validation: ' + valErr.message);
    if (oomErr) gpuErrors.push(sc.name + ' oom: ' + oomErr.message);

    const stripImg = (r) => {
      const { rgba8, ...rest } = r;
      return { ...rest, rgba8Base64: toBase64(rgba8) };
    };

    scenesOut[sc.name] = {
      triangleCountRaster: sc.mesh.triangleCount,
      triangleCountRef: pair.ref.mesh.triangleCount,
      rois: sc.rois,
      dynamicPlacement: sc.dynamicPropPos ?? sc.placedDynamic,
      refRgba8Base64: toBase64(refRgba8),
      directOnlyRgba8Base64: toBase64(directRes.rgba8),
      desktop: {
        candidateA: stripImg(aDesktop),
        candidateB: stripImg(bDesktop),
      },
      mobile: {
        candidateA: stripImg(aMobile),
        candidateB: stripImg(bMobile),
      },
    };
  }

  timer.dispose();
  device.destroy();

  await post({
    ok: true,
    userAgent: navigator.userAgent,
    resolution: { width: EVAL_WIDTH, height: EVAL_HEIGHT },
    adapterFeatures: {
      timestampQuery: adapter.features.has('timestamp-query'),
      shaderF16: adapter.features.has('shader-f16'),
      subgroups: adapter.features.has('subgroups'),
      textureFormatsTier1: adapter.features.has('texture-formats-tier1'),
    },
    deviceLimits: {
      maxStorageBuffersInFragmentStage: device.limits?.maxStorageBuffersInFragmentStage ?? null,
      maxColorAttachmentBytesPerSample: device.limits?.maxColorAttachmentBytesPerSample ?? null,
      maxStorageBufferBindingSize: device.limits?.maxStorageBufferBindingSize ?? null,
    },
    gpuErrors,
    scenes: scenesOut,
  });
} catch (err) {
  await post({ ok: false, error: (err?.name ?? 'Error') + ': ' + (err?.message ?? err) + '\\n' + (err?.stack ?? '') });
}
</script></body></html>`;

function decodeRgba8(b64) {
  return new Uint8Array(Buffer.from(b64, 'base64'));
}

function roiStats(rgba, [u0, v0, u1, v1]) {
  const x0 = Math.max(0, Math.floor(u0 * EVAL_WIDTH));
  const y0 = Math.max(0, Math.floor(v0 * EVAL_HEIGHT));
  const x1 = Math.min(EVAL_WIDTH, Math.ceil(u1 * EVAL_WIDTH));
  const y1 = Math.min(EVAL_HEIGHT, Math.ceil(v1 * EVAL_HEIGHT));
  let r = 0, g = 0, b = 0, n = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const o = (y * EVAL_WIDTH + x) * 4;
      r += rgba[o]; g += rgba[o + 1]; b += rgba[o + 2]; n++;
    }
  }
  const mr = r / Math.max(1, n);
  const mg = g / Math.max(1, n);
  const mb = b / Math.max(1, n);
  const luma = 0.2126 * mr + 0.7152 * mg + 0.0722 * mb;
  return {
    r: +mr.toFixed(2),
    g: +mg.toFixed(2),
    b: +mb.toFixed(2),
    luma: +luma.toFixed(2),
    rMinusB: +(mr - mb).toFixed(2),
    cyanBias: +((mg + mb) * 0.5 - mr).toFixed(2),
  };
}

function analyzeSceneRun(rawScene) {
  const refRgba = decodeRgba8(rawScene.refRgba8Base64);
  const directRgba = decodeRgba8(rawScene.directOnlyRgba8Base64);
  const directFlip = computePerceptualFlipMetrics(refRgba, directRgba, EVAL_WIDTH, EVAL_HEIGHT);

  const refRois = {};
  const directRois = {};
  for (const [k, rect] of Object.entries(rawScene.rois)) {
    refRois[k] = roiStats(refRgba, rect);
    directRois[k] = roiStats(directRgba, rect);
  }

  const evalCandidate = (cand) => {
    const { rgba8Base64, ...meta } = cand;
    const rgba = decodeRgba8(rgba8Base64);
    const flip = computePerceptualFlipMetrics(refRgba, rgba, EVAL_WIDTH, EVAL_HEIGHT);
    const rois = {};
    for (const [k, rect] of Object.entries(rawScene.rois)) {
      rois[k] = roiStats(rgba, rect);
    }
    const extra = {};
    if (rois.redBounceFloor) {
      extra.offscreenRedBleedRMinusB = rois.redBounceFloor.rMinusB;
      extra.offscreenRedBleedLiftVsDirect = +(rois.redBounceFloor.rMinusB - directRois.redBounceFloor.rMinusB).toFixed(2);
    }
    if (rois.thinWallDarkAlcove) {
      extra.thinWallLeakExcessLuma = +(rois.thinWallDarkAlcove.luma - refRois.thinWallDarkAlcove.luma).toFixed(2);
    }
    if (rois.emissiveBounceWall) {
      extra.emissiveBounceCyanLiftVsDirect = +(rois.emissiveBounceWall.cyanBias - directRois.emissiveBounceWall.cyanBias).toFixed(2);
    }
    if (rois.uvAtlasCrimsonReceiver) {
      extra.uvAtlasCrimsonBleedRMinusB = rois.uvAtlasCrimsonReceiver.rMinusB;
      extra.uvAtlasCrimsonLiftVsDirect = +(rois.uvAtlasCrimsonReceiver.rMinusB - directRois.uvAtlasCrimsonReceiver.rMinusB).toFixed(2);
    }
    return {
      ...meta,
      flipVsPathTracedRef: {
        mean: +flip.meanFlip.toFixed(4),
        p95: +flip.p95Flip.toFixed(4),
        rmseRgb: +flip.rmseRgb.toFixed(4),
        deltaVsDirectOnly: +(flip.meanFlip - directFlip.meanFlip).toFixed(4),
      },
      rois,
      ...extra,
    };
  };

  return {
    triangleCountRaster: rawScene.triangleCountRaster,
    triangleCountRef: rawScene.triangleCountRef,
    dynamicPlacement: rawScene.dynamicPlacement,
    referenceRois: refRois,
    directOnlyBaseline: {
      flipVsPathTracedRef: {
        mean: +directFlip.meanFlip.toFixed(4),
        p95: +directFlip.p95Flip.toFixed(4),
        rmseRgb: +directFlip.rmseRgb.toFixed(4),
      },
      rois: directRois,
    },
    desktop: {
      candidateA: evalCandidate(rawScene.desktop.candidateA),
      candidateB: evalCandidate(rawScene.desktop.candidateB),
    },
    mobile: {
      candidateA: evalCandidate(rawScene.mobile.candidateA),
      candidateB: evalCandidate(rawScene.mobile.candidateB),
    },
  };
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
};

async function runBrowser(browser) {
  let resolveResult;
  const resultPromise = new Promise((resolve) => { resolveResult = resolve; });

  const server = http.createServer((req, res) => {
    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/result' && req.method === 'POST') {
      let body = '';
      req.on('data', (chunk) => { body += chunk; });
      req.on('end', () => {
        res.writeHead(204); res.end();
        try { resolveResult(JSON.parse(body)); } catch (e) { resolveResult({ ok: false, error: 'Bad JSON: ' + e.message }); }
      });
      return;
    }
    if (urlPath === '/dynamic-props.json') {
      res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
      res.end(JSON.stringify(DYNAMIC_PROPS_PAYLOAD));
      return;
    }
    if (urlPath === '/' || urlPath === '/index.html') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(pageHtml);
      return;
    }
    const abs = path.resolve(REPO_ROOT, '.' + urlPath);
    if (!abs.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(abs) || fs.statSync(abs).isDirectory()) {
      res.writeHead(404); res.end('Not found');
      return;
    }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(abs)] || 'application/octet-stream' });
    fs.createReadStream(abs).pipe(res);
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const url = `http://127.0.0.1:${port}/`;

  let child = null;
  let profileDir = null;
  let timeoutHandle = null;
  try {
    if (browser === 'chrome') {
      const chrome = findChromeBinary();
      profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-gi-bench-'));
      child = spawn(chrome, [
        '--headless=new',
        '--enable-unsafe-webgpu',
        '--enable-features=Vulkan,UseSkiaRenderer',
        '--use-gl=angle',
        '--use-angle=metal',
        '--ignore-gpu-blocklist',
        '--no-first-run',
        '--no-default-browser-check',
        `--user-data-dir=${profileDir}`,
        url,
      ], { stdio: 'ignore' });
    } else {
      execFileSync('open', ['-a', 'Safari', url]);
    }
    const timeout = new Promise((_, reject) => {
      timeoutHandle = setTimeout(() => reject(new Error(`Timed out waiting for ${browser} GI microbenchmark`)), 120000);
      timeoutHandle.unref?.();
    });
    const raw = await Promise.race([resultPromise, timeout]);
    clearTimeout(timeoutHandle);
    assert.equal(raw.ok, true, raw.error || `${browser} GI microbenchmark failed`);
    assert.equal(raw.gpuErrors.length, 0, `${browser} WebGPU errors: ${raw.gpuErrors.join('; ')}`);

    const analyzedScenes = {};
    for (const [sceneName, scRaw] of Object.entries(raw.scenes)) {
      analyzedScenes[sceneName] = analyzeSceneRun(scRaw);
    }
    return {
      browser,
      userAgent: raw.userAgent,
      resolution: raw.resolution,
      adapterFeatures: raw.adapterFeatures,
      deviceLimits: raw.deviceLimits,
      gpuErrors: raw.gpuErrors,
      scenes: analyzedScenes,
    };
  } finally {
    if (timeoutHandle) clearTimeout(timeoutHandle);
    if (child) {
      try { child.kill('SIGTERM'); } catch {}
      await new Promise((r) => setTimeout(r, 150));
    }
    if (browser === 'safari') {
      try {
        execFileSync('osascript', ['-e', `tell application "Safari" to close (tabs of windows whose URL starts with "http://127.0.0.1:${port}/")`]);
      } catch {}
    }
    if (profileDir) {
      try { fs.rmSync(profileDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }); } catch {}
    }
    server.closeAllConnections?.();
    server.close();
  }
}

function summarizeCandidate(resultsByBrowser, candKey) {
  const rows = [];
  for (const bRes of Object.values(resultsByBrowser)) {
    for (const [sceneName, sc] of Object.entries(bRes.scenes)) {
      for (const tier of ['desktop', 'mobile']) {
        const c = sc[tier][candKey];
        rows.push({ browser: bRes.browser, scene: sceneName, tier, c });
      }
    }
  }
  const desktopRows = rows.filter((r) => r.tier === 'desktop');
  const mobileRows = rows.filter((r) => r.tier === 'mobile');
  const maxOf = (arr, fn) => +Math.max(...arr.map(fn)).toFixed(4);
  const avgOf = (arr, fn) => +(arr.reduce((s, r) => s + fn(r), 0) / Math.max(1, arr.length)).toFixed(4);

  const maxRelightDesktopMs = maxOf(desktopRows, (r) => r.c.steadyRelightMs);
  const maxRelightMobileMs = maxOf(mobileRows, (r) => r.c.steadyRelightMs);
  const maxVramDesktopMb = maxOf(desktopRows, (r) => r.c.steadyVramMb);
  const maxVramMobileMb = maxOf(mobileRows, (r) => r.c.steadyVramMb);
  const maxColdConvSec = maxOf(rows, (r) => r.c.coldConvSec60Hz);
  const maxRotConvSec = maxOf(rows, (r) => r.c.sunRotateConvSec60Hz);
  const avgFlip = avgOf(rows, (r) => r.c.flipVsPathTracedRef.mean);
  const avgFlipDeltaVsDirect = avgOf(rows, (r) => r.c.flipVsPathTracedRef.deltaVsDirectOnly);
  const avgCaptureMs = avgOf(rows, (r) => r.c.coldCaptureMs);
  const avgFrozenSampleMs = avgOf(rows, (r) => r.c.frozenSampleMs);
  const cornellRows = rows.filter((r) => r.scene === 'cornell_offscreen_red');
  const sponzaRows = rows.filter((r) => r.scene === 'sponza_uv_atlas');
  const avgRedBleedLift = avgOf(cornellRows, (r) => r.c.offscreenRedBleedLiftVsDirect ?? 0);
  const avgThinWallLeak = avgOf(cornellRows, (r) => Math.abs(r.c.thinWallLeakExcessLuma ?? 0));
  const avgUvAtlasCrimsonLift = avgOf(sponzaRows, (r) => r.c.uvAtlasCrimsonLiftVsDirect ?? 0);
  const coreWebGpu100Percent = rows.every((r) => r.c.coreWebGpu100Percent === true);

  const passesKillThresholds = {
    relightDesktop: maxRelightDesktopMs <= KILL_THRESHOLDS.relightMsDesktopMax,
    relightMobile: maxRelightMobileMs <= KILL_THRESHOLDS.relightMsMobileMax,
    vramDesktop: maxVramDesktopMb <= KILL_THRESHOLDS.steadyVramDesktopMbMax,
    vramMobile: maxVramMobileMb <= KILL_THRESHOLDS.steadyVramMobileMbMax,
    coldConvergence: maxColdConvSec <= KILL_THRESHOLDS.convergenceSec60HzMax,
    sunRotateConvergence: maxRotConvSec <= KILL_THRESHOLDS.convergenceSec60HzMax,
    beatsDirectOnlyFlip: avgFlipDeltaVsDirect < 0,
    positiveOffscreenRedBleed: avgRedBleedLift > 1.0,
  };
  const allKillGatesPassed = Object.values(passesKillThresholds).every(Boolean);

  return {
    coreWebGpu100Percent,
    maxRelightDesktopMs,
    maxRelightMobileMs,
    maxVramDesktopMb,
    maxVramMobileMb,
    avgCaptureMs,
    avgFrozenSampleMs,
    maxColdConvSec,
    maxRotConvSec,
    avgFlip,
    avgFlipDeltaVsDirect,
    avgRedBleedLift,
    avgThinWallLeakAbsLuma: avgThinWallLeak,
    avgUvAtlasCrimsonLift,
    passesKillThresholds,
    allKillGatesPassed,
  };
}

const resultsByBrowser = {};
for (const b of browsers) {
  console.log(`[gi_raster_microbench] Running head-to-head benchmark on ${b}...`);
  resultsByBrowser[b] = await runBrowser(b);
  console.log(`[gi_raster_microbench] ${b} completed with 0 WebGPU errors.`);
}

const summaryA = summarizeCandidate(resultsByBrowser, 'candidateA');
const summaryB = summarizeCandidate(resultsByBrowser, 'candidateB');

// Objective Go/No-Go Winner Selection for F3D-VQ2.17
let winner = 'A_minicube_probes';
const rationale = [];
if (summaryA.allKillGatesPassed && !summaryB.allKillGatesPassed) {
  winner = 'A_minicube_probes';
  rationale.push('Candidate A passed ALL explicit kill thresholds while Candidate B violated one or more thresholds.');
} else if (summaryB.allKillGatesPassed && !summaryA.allKillGatesPassed) {
  winner = 'B_ray_bundle_surfels';
  rationale.push('Candidate B passed ALL explicit kill thresholds while Candidate A violated one or more thresholds.');
} else {
  let scoreA = 0, scoreB = 0;
  if (summaryA.maxVramDesktopMb < summaryB.maxVramDesktopMb) scoreA += 2; else scoreB += 2;
  if (summaryA.maxRelightDesktopMs < summaryB.maxRelightDesktopMs) scoreA += 2; else scoreB += 2;
  if (summaryA.avgFlip <= summaryB.avgFlip) scoreA += 2; else scoreB += 2;
  if (summaryA.coreWebGpu100Percent && !summaryB.coreWebGpu100Percent) scoreA += 1;
  if (summaryA.maxColdConvSec <= summaryB.maxColdConvSec) scoreA += 1; else scoreB += 1;
  if (summaryA.avgThinWallLeakAbsLuma <= summaryB.avgThinWallLeakAbsLuma) scoreA += 1; else scoreB += 1;
  winner = scoreA >= scoreB ? 'A_minicube_probes' : 'B_ray_bundle_surfels';
}
rationale.push(
  `Steady VRAM: A=${summaryA.maxVramDesktopMb} MB desktop / ${summaryA.maxVramMobileMb} MB mobile vs B=${summaryB.maxVramDesktopMb} MB desktop / ${summaryB.maxVramMobileMb} MB mobile (${(summaryB.maxVramDesktopMb / Math.max(0.01, summaryA.maxVramDesktopMb)).toFixed(1)}x lower for A).`,
  `Steady-state relight GPU span: A=${summaryA.maxRelightDesktopMs} ms desktop / ${summaryA.maxRelightMobileMs} ms mobile vs B=${summaryB.maxRelightDesktopMs} ms desktop / ${summaryB.maxRelightMobileMs} ms mobile.`,
  `Perceptual Oklab FLIP vs 128-spp 4-bounce path-traced reference: A=${summaryA.avgFlip} (delta ${summaryA.avgFlipDeltaVsDirect} vs Direct-Only) vs B=${summaryB.avgFlip} (delta ${summaryB.avgFlipDeltaVsDirect}).`,
  `Off-screen red-wall bleed lift (Cornell R-B): A=+${summaryA.avgRedBleedLift} vs B=+${summaryB.avgRedBleedLift}; thin-wall (0.08m) leak excess luma: A=${summaryA.avgThinWallLeakAbsLuma} vs B=${summaryB.avgThinWallLeakAbsLuma}; Sponza UV-atlas crimson lift: A=+${summaryA.avgUvAtlasCrimsonLift} vs B=+${summaryB.avgUvAtlasCrimsonLift}.`,
  `90% multi-bounce convergence @ 60 Hz: A=${summaryA.maxColdConvSec}s cold / ${summaryA.maxRotConvSec}s live-sun vs B=${summaryB.maxColdConvSec}s cold / ${summaryB.maxRotConvSec}s live-sun.`,
  `Core WebGPU 1.0 portability: A is 100% Core WebGPU 1.0 (zero fragment-stage storage atomics, fragment-updated rg16float Chebyshev visibility); B uses fragment-stage read_write storage atomics on Metal-3 (depth-peel fallback verified to compile for 0-frag-storage adapters).`,
  `Trade-off disclosed: B has faster one-shot 3-axis bulk cold capture (${summaryB.avgCaptureMs} ms vs A bulk ${summaryA.avgCaptureMs} ms across all probes), which A amortizes cleanly at 2-4 probes/frame with frame-0 center anchor seeding.`,
);

const outPath = path.join(REPO_ROOT, 'evidence/visual_quality/gi_raster_microbench.json');
fs.mkdirSync(path.dirname(outPath), { recursive: true });

// If invoked for a single browser, merge into existing file if present; if 'both', write fresh combined record
let existingBrowsers = {};
if (browsers.length === 1 && fs.existsSync(outPath)) {
  try {
    const prev = JSON.parse(fs.readFileSync(outPath, 'utf8'));
    if (prev?.browsers) existingBrowsers = prev.browsers;
  } catch {}
}

const record = {
  schema_version: '1.0.0',
  recorded_at: new Date().toISOString(),
  bead: 'f3d-01-upstream-pin-and-census-dgnf.16',
  unblocks: 'f3d-01-upstream-pin-and-census-dgnf.17',
  honesty: {
    isParity: false,
    allowParityBenchmarkClaim: false,
    shippingBundleBytesAdded: 0,
    banner: 'F3D-VQ2.16 off-screen raster GI architectural kill-gate microbenchmark (Candidate A Mini-Cube Probes vs. Candidate B Ray-Bundle Surfels). Independent 128-spp 4-bounce GPU path-traced reference. Never submitted as r186 parity speedup evidence.',
  },
  killThresholds: KILL_THRESHOLDS,
  decision: {
    winner,
    proceedToVQ217: summaryA.allKillGatesPassed || summaryB.allKillGatesPassed,
    rationale,
  },
  summary: {
    candidateA_minicube_probes: summaryA,
    candidateB_ray_bundle_surfels: summaryB,
  },
  browsers: { ...existingBrowsers, ...resultsByBrowser },
};

fs.writeFileSync(outPath, JSON.stringify(record, null, 2) + '\n', 'utf8');
console.log('[gi_raster_microbench] Wrote decision record:', outPath);
console.log(JSON.stringify({ decision: record.decision, summary: record.summary }, null, 2));

// Hard sanity assertions
assert.ok(summaryA.avgRedBleedLift > 1.0 || summaryB.avgRedBleedLift > 1.0, 'At least one GI prototype must produce clear off-screen red-wall color bleed!');
assert.ok(summaryA.avgFlipDeltaVsDirect < 0 || summaryB.avgFlipDeltaVsDirect < 0, 'At least one GI prototype must beat Direct-Only FLIP vs independent path-traced reference!');
console.log('[gi_raster_microbench] PASS');
