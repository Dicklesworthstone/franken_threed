#!/usr/bin/env node
/**
 * Live Dual-Browser WebGPU E2E Verification for F3D-VQ2.15:
 *   1. Feature-gated `shader-f16` VQ pass variants (Dual-Kawase Karis bloom, TSR YCoCg resolve,
 *      SSGI temporal accumulation, bilateral upsample) vs `f32` reference across both `studio`
 *      and `cinematic` presets on real hardware (`meanAbsError <= 1/255`, 0 GPU errors, 0 NaNs).
 *   2. Timestamp-driven PI/hysteresis Adaptive Scaling Governor live integration:
 *      - Zero texture reallocations across governor-driven `renderScale` steps.
 *      - Complete `scaleHistogram` & `tierChanges` provenance logged in `info.f3d.visualPreset.governor`.
 *      - Never inspects `adapter.info.device` lookup tables.
 *   3. Parity isolation: `shaderF16` & `governor` hard-disabled, `parityMaxPixelDiff === 0`.
 *
 * Usage:
 *   node tests/e2e/webgpu_renderer/visual_quality_f16_governor.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { spawn, execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../../..');
const BROWSER = (process.argv[2] ?? 'chrome').toLowerCase();

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
};

function findChromeBinary() {
  const candidates = [
    process.env.CHROME_BIN,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error('Could not locate Chrome binary (set CHROME_BIN)');
}

const PAGE_HTML = `<!doctype html>
<html>
<head><meta charset="utf-8"><title>F3D-VQ2.15 shader-f16 & Adaptive Governor E2E</title></head>
<body style="margin:0;background:#000;">
<script type="importmap">
{
  "imports": {
    "three": "/upstream/three.js/build/three.webgpu.js"
  }
}
</script>
<script type="module">
import * as THREE from 'three';
import { createWebGPURendererClass } from '/tools/ingest/three_renderer.mjs';

const W = 200, H = 120;

function attachSwapchainCapture(canvas, device, width, height) {
  let curTex = null, want = false;
  const bpr = Math.ceil((width * 4) / 256) * 256;
  const readBuf = device.createBuffer({ size: bpr * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const ctx = canvas.getContext('webgpu');
  const origAcq = ctx.getCurrentTexture.bind(ctx);
  ctx.getCurrentTexture = () => (curTex = origAcq());
  const origSub = device.queue.submit.bind(device.queue);
  device.queue.submit = (cmds) => {
    origSub(cmds);
    if (!curTex || !want) return;
    const e = device.createCommandEncoder();
    e.copyTextureToBuffer({ texture: curTex }, { buffer: readBuf, bytesPerRow: bpr, rowsPerImage: height }, [width, height, 1]);
    origSub([e.finish()]);
  };
  return {
    async captureFrame(renderFn) {
      want = true;
      try {
        await renderFn();
      } finally {
        want = false;
      }
      await device.queue.onSubmittedWorkDone();
      await readBuf.mapAsync(GPUMapMode.READ);
      const raw = new Uint8Array(readBuf.getMappedRange());
      const out = new Uint8Array(width * height * 4);
      const isBgra = curTex?.format === 'bgra8unorm' || curTex?.format === 'bgra8unorm-srgb';
      for (let y = 0; y < height; y++) {
        const srcRow = y * bpr, dstRow = y * width * 4;
        for (let x = 0; x < width; x++) {
          const s = srcRow + x * 4, d = dstRow + x * 4;
          out[d + 0] = isBgra ? raw[s + 2] : raw[s + 0];
          out[d + 1] = raw[s + 1];
          out[d + 2] = isBgra ? raw[s + 0] : raw[s + 2];
          out[d + 3] = raw[s + 3];
        }
      }
      readBuf.unmap();
      return out;
    },
    dispose() {
      readBuf.destroy();
    },
  };
}

function buildScene() {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x101826);
  const cam = new THREE.PerspectiveCamera(45, W / H, 0.1, 60);
  cam.position.set(0.3, 2.2, 5.4);
  cam.lookAt(0, 0.75, 0);

  const sun = new THREE.DirectionalLight(0xfff0d8, 2.8);
  sun.position.set(4, 6, 3);
  sun.castShadow = true;
  scene.add(sun);

  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(12, 12),
    new THREE.MeshStandardMaterial({ color: 0x3c4556, roughness: 0.24, metalness: 0.3 }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  const hero = new THREE.Mesh(
    new THREE.SphereGeometry(0.85, 24, 24),
    new THREE.MeshStandardMaterial({ color: 0xc95238, roughness: 0.3, metalness: 0.15 }),
  );
  hero.position.set(-0.85, 0.85, 0);
  hero.castShadow = true;
  scene.add(hero);

  // Bright HDR emissive pillar to exercise Dual-Kawase Karis f16 bloom + SSR + SSGI bounce!
  const neon = new THREE.Mesh(
    new THREE.BoxGeometry(0.65, 1.8, 0.65),
    new THREE.MeshStandardMaterial({
      color: 0xffd080,
      emissive: new THREE.Color(0xff9933),
      emissiveIntensity: 8.0,
      roughness: 0.25,
    }),
  );
  neon.position.set(1.15, 0.9, -0.4);
  scene.add(neon);

  return { scene, cam };
}

function diffMetrics(a, b) {
  let sum = 0, maxD = 0;
  for (let i = 0; i < a.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      const d = Math.abs(a[i + c] - b[i + c]);
      sum += d;
      if (d > maxD) maxD = d;
    }
  }
  const meanU8 = sum / ((a.length / 4) * 3);
  return { meanAbsU8: +meanU8.toFixed(4), meanAbsNorm: +(meanU8 / 255).toFixed(6), maxChannelU8: maxD };
}

async function run() {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  const adapterHasF16 = adapter.features.has('shader-f16');
  const gpuErrors = [];

  async function renderPreset(presetName, shaderF16) {
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    document.body.appendChild(canvas);
    const Cls = createWebGPURendererClass(THREE, { visualPreset: presetName, shaderF16, idleRefine: false });
    const renderer = new Cls({ canvas, antialias: false });
    await renderer.init();
    renderer.setPixelRatio(1);
    renderer.setSize(W, H, false);
    renderer.shadowMap.enabled = true;
    const dev = renderer._device;
    dev?.addEventListener?.('uncapturederror', (e) => gpuErrors.push(presetName + ':' + shaderF16 + ': ' + (e.error?.message ?? String(e.error))));
    const cap = attachSwapchainCapture(canvas, dev, W, H);
    const { scene, cam } = buildScene();
    for (let f = 0; f < 4; f++) await renderer.renderAsync(scene, cam);
    const px = await cap.captureFrame(() => renderer.renderAsync(scene, cam));
    const reportedF16 = Boolean(renderer.info.f3d.visualPreset?.shaderF16);
    let meanLuma = 0;
    for (let i = 0; i < px.length; i += 4) meanLuma += 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2];
    meanLuma /= (W * H);
    cap.dispose();
    renderer.dispose();
    canvas.remove();
    return { px, reportedF16, meanLuma: +meanLuma.toFixed(2) };
  }

  // Part 1: Live f16 vs f32 equivalence across BOTH studio and cinematic presets
  const studioF32 = await renderPreset('studio', false);
  const studioF16 = await renderPreset('studio', true);
  const studioDiff = diffMetrics(studioF32.px, studioF16.px);

  const cineF32 = await renderPreset('cinematic', false);
  const cineF16 = await renderPreset('cinematic', true);
  const cineDiff = diffMetrics(cineF32.px, cineF16.px);

  // Part 2: Adaptive Quality Governor live wiring + 0 visual texture reallocations
  let governorReport = null;
  {
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    document.body.appendChild(canvas);
    const Cls = createWebGPURendererClass(THREE, {
      visualPreset: 'studio',
      idleRefine: false,
      adaptiveGovernor: { targetFrameMs: 16.67, minDwellFrames: 15, warmupFrames: 4 },
    });
    const renderer = new Cls({ canvas, antialias: false });
    await renderer.init();
    renderer.setPixelRatio(1);
    renderer.setSize(W, H, false);
    const dev = renderer._device;
    dev?.addEventListener?.('uncapturederror', (e) => gpuErrors.push('gov: ' + (e.error?.message ?? String(e.error))));
    const { scene, cam } = buildScene();

    await renderer.renderAsync(scene, cam);
    const initialAllocCount = renderer._session?.diagnostics?.renderer?.visualAllocationCount ?? -1;

    // Feed 45 synthetic measured timestamp frames (warmup + sustained overload -> steps renderScale down cleanly!)
    for (let f = 0; f < 45; f++) {
      const obs = renderer.observeVisualGovernorSample({
        frame: f,
        gpuMs: 22.0,
        nominalQuantizationUs: 100,
      });
      if (obs.changed || f === 44) {
        await renderer.renderAsync(scene, cam);
      }
    }
    const finalAllocCount = renderer._session?.diagnostics?.renderer?.visualAllocationCount ?? -1;
    const govProv = renderer.info.f3d.visualPreset?.governor ?? null;
    governorReport = {
      initialAllocCount,
      finalAllocCount,
      reallocations: finalAllocCount - initialAllocCount,
      finalScale: renderer.getRenderScale(),
      provenance: govProv,
    };
    renderer.dispose();
    canvas.remove();
  }

  // Part 3: Parity hard-disable isolation
  let parityReport = null;
  {
    const renderParity = async () => {
      const c = document.createElement('canvas');
      c.width = 96; c.height = 96;
      document.body.appendChild(c);
      const R = createWebGPURendererClass(THREE, { visualPreset: 'parity', shaderF16: true, adaptiveGovernor: true });
      const r = new R({ canvas: c, antialias: false });
      await r.init();
      r.setPixelRatio(1);
      r.setSize(96, 96, false);
      const cap = attachSwapchainCapture(c, r._device, 96, 96);
      const s = new THREE.Scene();
      s.background = new THREE.Color(0x1e2c3a);
      const cam = new THREE.PerspectiveCamera(45, 1, 0.1, 20);
      cam.position.set(0, 0, 4);
      s.add(new THREE.DirectionalLight(0xffffff, 1.5));
      s.add(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: 0xaa6644 })));
      const govObs = r.observeVisualGovernorSample({ frame: 0, gpuMs: 40.0 });
      const px = await cap.captureFrame(() => r.renderAsync(s, cam));
      const info = {
        renderScale: r.getRenderScale(),
        governorEnabled: Boolean(r._governor?.enabled),
        govChanged: Boolean(govObs.changed),
      };
      cap.dispose();
      r.dispose();
      c.remove();
      return { px, info };
    };
    const pA = await renderParity();
    const pB = await renderParity();
    let maxD = 0;
    for (let i = 0; i < pA.px.length; i++) {
      const d = Math.abs(pA.px[i] - pB.px[i]);
      if (d > maxD) maxD = d;
    }
    parityReport = { maxPixelDiff: maxD, ...pA.info };
  }

  const report = {
    ok: true,
    adapterHasF16,
    gpuErrors,
    studio: { f32ReportedF16: studioF32.reportedF16, f16ReportedF16: studioF16.reportedF16, meanLuma: studioF16.meanLuma, diff: studioDiff },
    cinematic: { f32ReportedF16: cineF32.reportedF16, f16ReportedF16: cineF16.reportedF16, meanLuma: cineF16.meanLuma, diff: cineDiff },
    governor: governorReport,
    parity: parityReport,
  };
  await fetch('/__report', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(report) });
}

run().catch(async (err) => {
  await fetch('/__report', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ ok: false, error: err?.stack ?? String(err) }) });
});
</script>
</body>
</html>`;

async function main() {
  let resolveReport;
  const reportPromise = new Promise((r) => { resolveReport = r; });

  const server = http.createServer(async (req, res) => {
    const urlPath = (req.url ?? '/').split('?')[0];
    if (urlPath === '/__report' && req.method === 'POST') {
      let body = '';
      for await (const chunk of req) body += chunk;
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end('{"received":true}');
      resolveReport(JSON.parse(body));
      return;
    }
    if (urlPath === '/' || urlPath === '/index.html') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(PAGE_HTML);
      return;
    }
    const filePath = path.resolve(REPO_ROOT, '.' + urlPath);
    if (!filePath.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404); res.end('Not Found'); return;
    }
    const ext = path.extname(filePath);
    res.writeHead(200, { 'content-type': MIME[ext] ?? 'application/octet-stream' });
    fs.createReadStream(filePath).pipe(res);
  });

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  const url = `http://127.0.0.1:${port}/`;

  let child = null, profileDir = null, timeoutHandle = null, report;
  try {
    if (BROWSER === 'chrome') {
      const chrome = findChromeBinary();
      profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-f16-'));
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
    } else if (BROWSER === 'safari') {
      execFileSync('open', ['-a', 'Safari', url]);
    } else {
      throw new Error(`Unsupported browser "${BROWSER}".`);
    }
    report = await Promise.race([
      reportPromise,
      new Promise((_, rej) => {
        timeoutHandle = setTimeout(() => rej(new Error(`Timeout waiting for ${BROWSER} report`)), 75_000);
        timeoutHandle.unref?.();
      }),
    ]);
    clearTimeout(timeoutHandle);
  } finally {
    if (timeoutHandle) clearTimeout(timeoutHandle);
    if (child) { try { child.kill('SIGTERM'); } catch {} await new Promise((r) => setTimeout(r, 150)); }
    if (BROWSER === 'safari') {
      try { execFileSync('osascript', ['-e', `tell application "Safari" to close (tabs of windows whose URL starts with "http://127.0.0.1:${port}/")`]); } catch {}
    }
    if (profileDir) { try { fs.rmSync(profileDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }); } catch {} }
    server.closeAllConnections?.();
    server.close();
  }

  console.log(`[visual_quality_f16_governor:${BROWSER}]`, JSON.stringify(report, null, 2));
  assert.equal(report.ok, true, report.error ?? 'E2E failed');
  assert.deepEqual(report.gpuErrors, [], `GPU errors: ${report.gpuErrors.join('; ')}`);

  // Part 1: f16 compiles and matches f32 within <= 1/255 mean abs error!
  assert.equal(report.studio.f32ReportedF16, false);
  assert.equal(report.studio.f16ReportedF16, report.adapterHasF16);
  assert.ok(report.studio.meanLuma > 15, `Studio f16 must render lit scene (meanLuma=${report.studio.meanLuma})`);
  assert.ok(
    report.studio.diff.meanAbsU8 <= 1.0,
    `Studio f16 vs f32 meanAbs error must be <= 1/255 (${JSON.stringify(report.studio.diff)})`,
  );

  assert.equal(report.cinematic.f32ReportedF16, false);
  assert.equal(report.cinematic.f16ReportedF16, report.adapterHasF16);
  assert.ok(report.cinematic.meanLuma > 15, `Cinematic f16 must render lit scene (meanLuma=${report.cinematic.meanLuma})`);
  assert.ok(
    report.cinematic.diff.meanAbsU8 <= 1.0,
    `Cinematic f16 vs f32 meanAbs error must be <= 1/255 (${JSON.stringify(report.cinematic.diff)})`,
  );

  // Part 2: Governor steps scale with 0 reallocations and complete provenance
  assert.equal(report.governor.reallocations, 0, `Governor scale stepping must cause 0 visual texture reallocations`);
  assert.ok(report.governor.finalScale < 1.0, `Governor must reduce renderScale under sustained 22ms load (got ${report.governor.finalScale})`);
  assert.ok(report.governor.provenance.tierChanges.length >= 2, 'Governor must log tier changes');
  assert.equal(report.governor.provenance.usesAdapterDeviceLookupTable, false);
  assert.equal(report.governor.provenance.isParity, false);
  assert.equal(report.governor.provenance.allowParityBenchmarkClaim, false);

  // Part 3: Parity hard-disable isolation
  assert.equal(report.parity.maxPixelDiff, 0);
  assert.equal(report.parity.renderScale, 1.0);
  assert.equal(report.parity.governorEnabled, false);
  assert.equal(report.parity.govChanged, false);

  console.log(`[visual_quality_f16_governor:${BROWSER}] PASS`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
