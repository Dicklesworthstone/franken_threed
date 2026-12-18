#!/usr/bin/env node
/**
 * Live Dual-Browser WebGPU E2E Verification for F3D-VQ2.14:
 * Fail-Safe Idle Progressive Refinement & Converged-Frame Reuse ("Cycles Viewport" Settling):
 *   1. Renders a stationary noisy rough-SSR + temporal-PCSS scene through probe convergence (`studio` preset,
 *      `idleMaxSamples = 64`), verifying:
 *        - No premature reuse, then progressive refinement for frames 1..64 after lighting settles
 *        - `converged === true`, `idleReused === true`, `frameDrawCalls === 0`, `nativeDrawCalls === 0`
 *          for frames >= 65, with pixel-identical swapchain re-presentation (safe on Safari WebKit!)
 *        - Instant wake on frame 68 when orbiting the camera (`converged === false`, `samples === 0`,
 *          `frameDrawCalls > 0`, rendered image updates accurately with zero stuck-frame lag!)
 *   2. Verifies `--visual-idle-refine off` (`idleRefine: false`) disables settling & keeps full draws.
 *   3. Verifies strict fail-safe (`CanvasTexture`) never enters idle freeze (`reason === 'canvas-texture'`).
 *   4. Verifies `parity` isolation (`parityMaxPixelDiff === 0`, `info.f3d.idle === null`).
 *
 * Usage:
 *   node tests/e2e/webgpu_renderer/visual_quality_idle_refine.mjs [chrome|safari]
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
<head><meta charset="utf-8"><title>F3D-VQ2.14 Idle Progressive Refinement E2E</title></head>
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
  let curTex = null, want = false, copied = false;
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
    copied = true;
  };
  return {
    async captureFrame(renderFn) {
      // Scene passes can submit before this presentation acquires the canvas.
      // Never copy from the previous, possibly expired swapchain texture.
      curTex = null;
      copied = false;
      want = true;
      try {
        await renderFn();
      } finally {
        want = false;
      }
      if (!copied) throw new Error('No current canvas submission captured');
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

function meanAbsDiff(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i += 4) {
    sum += (Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2])) / 3;
  }
  return sum / (a.length / 4);
}

function maxChannelDiff(a, b) {
  let maxD = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > maxD) maxD = d;
  }
  return maxD;
}

function buildLookDevScene() {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0c111a);
  const cam = new THREE.PerspectiveCamera(45, W / H, 0.1, 60);
  cam.position.set(0.2, 2.2, 5.2);
  cam.lookAt(0, 0.7, 0);

  const sun = new THREE.DirectionalLight(0xfff1dc, 3.0);
  sun.position.set(4.0, 6.5, 3.5);
  sun.castShadow = true;
  sun.shadow.mapSize.set(512, 512);
  sun.shadow.camera.near = 0.5;
  sun.shadow.camera.far = 25;
  sun.shadow.camera.left = -5; sun.shadow.camera.right = 5;
  sun.shadow.camera.top = 5; sun.shadow.camera.bottom = -5;
  scene.add(sun);

  // Glossy rough-SSR + shadow-receiving floor (shows stochastic VNDF + temporal PCSS settling!)
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(12, 12),
    new THREE.MeshStandardMaterial({ color: 0x3b4454, roughness: 0.28, metalness: 0.35 }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  const hero = new THREE.Mesh(
    new THREE.SphereGeometry(0.85, 24, 24),
    new THREE.MeshStandardMaterial({ color: 0xd94832, roughness: 0.22, metalness: 0.15 }),
  );
  hero.position.set(-0.6, 0.85, 0.0);
  hero.castShadow = true;
  hero.receiveShadow = true;
  scene.add(hero);

  const pillar = new THREE.Mesh(
    new THREE.BoxGeometry(0.9, 1.8, 0.9),
    new THREE.MeshStandardMaterial({ color: 0xe6b84c, roughness: 0.32, metalness: 0.65 }),
  );
  pillar.position.set(1.1, 0.9, -0.5);
  pillar.castShadow = true;
  pillar.receiveShadow = true;
  scene.add(pillar);

  return { scene, cam, sun, hero, floor };
}

async function run() {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const gpuErrors = [];

  // --- PART 1: Count idle samples from the first settled frame, then orbit on frame 68. ---
  let settling = null;
  {
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    document.body.appendChild(canvas);
    const StudioRenderer = createWebGPURendererClass(THREE, { visualPreset: 'studio' });
    const renderer = new StudioRenderer({ canvas, antialias: false });
    await renderer.init();
    renderer.setPixelRatio(1);
    renderer.setSize(W, H, false);
    renderer.shadowMap.enabled = true;
    renderer.info.autoReset = false;
    const dev = renderer._device;
    dev?.addEventListener?.('uncapturederror', (e) => gpuErrors.push('part1: ' + (e.error?.message ?? String(e.error))));
    const cap = attachSwapchainCapture(canvas, dev, W, H);
    const { scene, cam } = buildLookDevScene();

    const frames = new Map();
    const drawCounts = [];
    const nativeCounts = [];
    const idleStates = [];

    let lightingFrames = 0, exposureFrames = 0;
    for (let f = 0; f < 68; ) {
      const prevDraws = renderer.info.render.drawCalls;
      let px = null;
      if (f === 1 || f === 2 || f === 62 || f === 63 || f === 64 || f === 66 || f === 67) {
        px = await cap.captureFrame(() => renderer.renderAsync(scene, cam));
        frames.set(f, px);
      } else {
        await renderer.renderAsync(scene, cam);
      }
      const deltaDraws = renderer.info.render.drawCalls - prevDraws;
      const gi = renderer.info.f3d.visualPreset.gi;
      if (gi?.state !== 'frozen' || gi.relitProbes !== 0) {
        const idle = renderer.info.f3d.idle;
        if (f > 0 || idle.samples !== 0 || idle.converged || !deltaDraws || ++lightingFrames > 512) {
          throw new Error('Unsettled probe lighting at idle sample ' + f + ': ' + JSON.stringify({ gi, idle }));
        }
        await renderer.waitForGPU();
        continue;
      }
      if (gi.capturedProbes !== gi.probeCount) throw new Error('Incomplete frozen probe grid');
      // A late meter readback can interrupt the very first samples. Require
      // all 64 consecutive samples after the last exposure correction.
      const idle = renderer.info.f3d.idle;
      if (idle.reason === 'auto-exposure-adapting') {
        if (idle.samples !== 0 || !deltaDraws || ++exposureFrames > 128) throw new Error('Exposure did not settle');
        f = 0;
      } else if (idle.samples !== Math.min(f, 64)) {
        throw new Error('Unexpected progression at sample ' + f + ': ' + JSON.stringify(idle));
      }
      drawCounts[f] = deltaDraws;
      nativeCounts[f] = renderer.info.f3d.nativeDrawCalls;
      idleStates[f] = idle;
      f++;
    }

    // Frame 68: Orbit camera — MUST wake immediately on frame 0 with non-zero draws and accurate new image!
    cam.position.set(4.6, 2.8, 2.2);
    cam.lookAt(0, 0.7, 0);
    const prevDraws68 = renderer.info.render.drawCalls;
    const px68 = await cap.captureFrame(() => renderer.renderAsync(scene, cam));
    const draws68 = renderer.info.render.drawCalls - prevDraws68;
    const native68 = renderer.info.f3d.nativeDrawCalls;
    const idle68 = renderer.info.f3d.idle;

    const deltaEarly = meanAbsDiff(frames.get(1), frames.get(2));
    const deltaLate = meanAbsDiff(frames.get(62), frames.get(63));
    const reuseMaxDiff = maxChannelDiff(frames.get(66), frames.get(67));
    const orbitMeanDiff = meanAbsDiff(frames.get(67), px68);
    let frozenMeanLuma = 0;
    const px66 = frames.get(66);
    for (let i = 0; i < px66.length; i += 4) frozenMeanLuma += 0.2126 * px66[i] + 0.7152 * px66[i + 1] + 0.0722 * px66[i + 2];
    frozenMeanLuma /= (W * H);

    settling = {
      lightingFrames,
      exposureFrames,
      frame0Draws: drawCounts[0],
      frame64Converged: Boolean(idleStates[64]?.converged),
      frame64Samples: idleStates[64]?.samples ?? null,
      frame65Draws: drawCounts[65],
      frame66Draws: drawCounts[66],
      frame66NativeDraws: nativeCounts[66],
      frame66Reason: idleStates[66]?.reason ?? null,
      frame67Draws: drawCounts[67],
      frame67ReusedFrames: idleStates[67]?.reusedFrames ?? 0,
      frozenMeanLuma: +frozenMeanLuma.toFixed(2),
      deltaEarly: +deltaEarly.toFixed(4),
      deltaLate: +deltaLate.toFixed(4),
      reuseMaxDiff,
      frame68Draws: draws68,
      frame68NativeDraws: native68,
      frame68Converged: Boolean(idle68?.converged),
      frame68Samples: idle68?.samples ?? null,
      frame68Reason: idle68?.reason ?? null,
      orbitMeanDiff: +orbitMeanDiff.toFixed(2),
    };
    cap.dispose();
    renderer.dispose();
    canvas.remove();
  }

  // --- PART 2: Opt-out (--visual-idle-refine off) keeps rendering every frame ---
  let optOutCheck = null;
  {
    const canvas = document.createElement('canvas');
    canvas.width = 96; canvas.height = 96;
    document.body.appendChild(canvas);
    const OffRenderer = createWebGPURendererClass(THREE, { visualPreset: 'studio', idleRefine: false, idleMaxSamples: 4 });
    const renderer = new OffRenderer({ canvas, antialias: false });
    await renderer.init();
    renderer.setPixelRatio(1);
    renderer.setSize(96, 96, false);
    renderer.info.autoReset = false;
    const { scene, cam } = buildLookDevScene();
    let minFrameDraws = Infinity;
    for (let f = 0; f < 8; f++) {
      const before = renderer.info.render.drawCalls;
      await renderer.renderAsync(scene, cam);
      minFrameDraws = Math.min(minFrameDraws, renderer.info.render.drawCalls - before);
    }
    optOutCheck = {
      enabled: Boolean(renderer.info.f3d.idle?.enabled),
      converged: Boolean(renderer.info.f3d.idle?.converged),
      minFrameDraws,
    };
    renderer.dispose();
    canvas.remove();
  }

  // --- PART 3: Fail-safe (CanvasTexture) never freezes ---
  let failSafeCheck = null;
  {
    const canvas = document.createElement('canvas');
    canvas.width = 96; canvas.height = 96;
    document.body.appendChild(canvas);
    const StudioRenderer = createWebGPURendererClass(THREE, { visualPreset: 'studio', idleMaxSamples: 4 });
    const renderer = new StudioRenderer({ canvas, antialias: false });
    await renderer.init();
    renderer.setPixelRatio(1);
    renderer.setSize(96, 96, false);
    renderer.info.autoReset = false;
    const texCanvas = document.createElement('canvas');
    texCanvas.width = 16; texCanvas.height = 16;
    const tctx = texCanvas.getContext('2d');
    tctx.fillStyle = '#44aaee';
    tctx.fillRect(0, 0, 16, 16);
    const cTex = new THREE.CanvasTexture(texCanvas);
    const { scene, cam, hero } = buildLookDevScene();
    hero.material.map = cTex;
    let minFrameDraws = Infinity;
    for (let f = 0; f < 8; f++) {
      const before = renderer.info.render.drawCalls;
      await renderer.renderAsync(scene, cam);
      minFrameDraws = Math.min(minFrameDraws, renderer.info.render.drawCalls - before);
    }
    failSafeCheck = {
      converged: Boolean(renderer.info.f3d.idle?.converged),
      reason: renderer.info.f3d.idle?.reason ?? null,
      minFrameDraws,
    };
    renderer.dispose();
    canvas.remove();
  }

  // --- PART 4: Parity isolation (maxPixelDiff === 0, info.f3d.idle === null) ---
  let parityCheck = null;
  {
    const renderParity = async () => {
      const c = document.createElement('canvas');
      c.width = 96; c.height = 96;
      document.body.appendChild(c);
      const R = createWebGPURendererClass(THREE, { visualPreset: 'parity' });
      const r = new R({ canvas: c, antialias: false });
      await r.init();
      r.setPixelRatio(1);
      r.setSize(96, 96, false);
      const cap = attachSwapchainCapture(c, r._device, 96, 96);
      const s = new THREE.Scene();
      s.background = new THREE.Color(0x1f2b38);
      const cam = new THREE.PerspectiveCamera(45, 1, 0.1, 20);
      cam.position.set(0, 0, 4);
      s.add(new THREE.DirectionalLight(0xffffff, 1.5));
      s.add(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: 0xaa6644 })));
      const px = await cap.captureFrame(() => r.renderAsync(s, cam));
      const idle = r.info.f3d.idle;
      cap.dispose();
      r.dispose();
      c.remove();
      return { px, idle };
    };
    const pA = await renderParity();
    const pB = await renderParity();
    parityCheck = {
      maxPixelDiff: maxChannelDiff(pA.px, pB.px),
      idle: pA.idle,
    };
  }

  // A layer edit can exchange two draws without moving either object or the
  // camera. Verify the first presented pixels, including a transparent mesh.
  const layerFrames = [];
  {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 96;
    document.body.appendChild(canvas);
    const R = createWebGPURendererClass(THREE, {visualPreset: 'studio', idleMaxSamples: 4});
    const renderer = new R({canvas, antialias: false});
    await renderer.init();
    renderer.setSize(96, 96, false);
    renderer._device.addEventListener('uncapturederror', e => gpuErrors.push('layers: ' + e.error.message));
    const cap = attachSwapchainCapture(canvas, renderer._device, 96, 96);
    const scene = new THREE.Scene(), group = new THREE.Group();
    scene.background = new THREE.Color(0);
    const cam = new THREE.PerspectiveCamera(45, 1, 0.1, 20);
    cam.position.z = 3;
    const geo = new THREE.BoxGeometry();
    const red = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({color: 0xff0000}));
    const green = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({color: 0x00ff00, transparent: true, opacity: .9}));
    green.layers.set(31);
    group.add(red, green);
    scene.add(group);
    const draw = () => renderer.renderAsync(scene, cam);
    for (const edit of [
      () => cam.layers.set(31),
      () => { renderer.transparent = false; },
      () => { renderer.transparent = true; },
      () => { red.layers.set(31); green.layers.set(0); },
    ]) {
      for (let i = 0; i < 128 && renderer.info.f3d.idle?.reason !== 'converged-reuse'; i++) {
        await draw();
        await renderer.waitForGPU(); // Let the exposure meter finish after the fully dark frame.
      }
      if (renderer.info.f3d.idle?.reason !== 'converged-reuse')
        throw new Error('Layer control ' + layerFrames.length + ' did not settle: ' + renderer.info.f3d.idle?.reason);
      edit();
      const px = await cap.captureFrame(draw);
      const center = 4 * (48 * 96 + 48);
      layerFrames.push({reason: renderer.info.f3d.idle.reason, red: px[center], green: px[center + 1]});
    }
    cap.dispose();
    await renderer.dispose();
    geo.dispose();
    red.material.dispose();
    green.material.dispose();
    canvas.remove();
  }

  const report = {
    ok: true,
    gpuErrors,
    settling,
    optOutCheck,
    failSafeCheck,
    parityCheck,
    layerFrames,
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
      profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-idle-'));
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

  console.log(`[visual_quality_idle_refine:${BROWSER}]`, JSON.stringify(report, null, 2));
  assert.equal(report.ok, true, report.error ?? 'E2E failed');
  assert.deepEqual(report.gpuErrors, [], `GPU errors: ${report.gpuErrors.join('; ')}`);

  // Part 1: Progressive 64-spp convergence -> 0-draw reuse -> instant orbit wake
  assert.ok(report.settling.lightingFrames > 0, 'Exercise unfinished probe lighting before reuse');
  assert.ok(report.settling.frame0Draws > 0, 'Frame 0 must execute scene draws');
  assert.equal(report.settling.frame64Converged, true, 'Frame 64 must mark converged=true');
  assert.equal(report.settling.frame64Samples, 64, 'Frame 64 must reach 64 samples');
  assert.equal(report.settling.frame65Draws, 0, 'Frame 65 reused frame must execute 0 scene draws');
  assert.equal(report.settling.frame66Draws, 0, 'Frame 66 reused frame must execute 0 scene draws');
  assert.equal(report.settling.frame66NativeDraws, 0, 'Frame 66 reused frame must report 0 nativeDrawCalls');
  assert.equal(report.settling.frame66Reason, 'converged-reuse');
  assert.equal(report.settling.frame67Draws, 0, 'Frame 67 reused frame must execute 0 scene draws');
  assert.ok(report.settling.frozenMeanLuma > 15, `Frozen re-presented canvas must stay non-blank (meanLuma=${report.settling.frozenMeanLuma})`);
  assert.equal(report.settling.reuseMaxDiff, 0, `Re-presented converged frames 66 & 67 must be bit-identical (diff=${report.settling.reuseMaxDiff})`);
  assert.ok(
    report.settling.deltaLate <= report.settling.deltaEarly,
    `Temporal variance must settle smoothly over 64 samples (deltaEarly=${report.settling.deltaEarly}, deltaLate=${report.settling.deltaLate})`,
  );
  // Instant camera orbit wake on frame 68
  assert.equal(report.settling.frame68Converged, false, 'Orbiting camera must immediately break idle convergence');
  assert.equal(report.settling.frame68Samples, 0, 'Orbiting camera must reset samples to 0 on frame 0');
  assert.equal(report.settling.frame68Reason, 'scene-changed');
  assert.ok(report.settling.frame68Draws > 0 && report.settling.frame68NativeDraws > 0, 'Wake frame must resume real scene draws');
  assert.ok(report.settling.orbitMeanDiff > 8, `Wake frame must render new orbited camera view (orbitMeanDiff=${report.settling.orbitMeanDiff})`);

  // Part 2: Opt-out (--visual-idle-refine off)
  assert.equal(report.optOutCheck.enabled, false);
  assert.equal(report.optOutCheck.converged, false);
  assert.ok(report.optOutCheck.minFrameDraws > 0, 'Opt-out must render every frame');

  // Part 3: Fail-safe (CanvasTexture)
  assert.equal(report.failSafeCheck.converged, false);
  assert.equal(report.failSafeCheck.reason, 'canvas-texture');
  assert.ok(report.failSafeCheck.minFrameDraws > 0, 'CanvasTexture fail-safe must never freeze');

  // Part 4: Parity isolation
  assert.equal(report.parityCheck.maxPixelDiff, 0);
  assert.equal(report.parityCheck.idle, null);
  assert.deepEqual(report.layerFrames.map(f => f.reason), Array(4).fill('scene-changed'));
  const [cameraEdit, hidden, restored, objectEdit] = report.layerFrames;
  assert.ok(cameraEdit.green > cameraEdit.red + 40, 'Camera layer must show the green child immediately');
  assert.ok(hidden.green < cameraEdit.green - 100, 'Disabling the transparent pass must clear green immediately');
  assert.ok(restored.green > restored.red + 40, 'Restoring the transparent pass must bring back green immediately');
  assert.ok(objectEdit.red > objectEdit.green + 40, 'Object layer swap must restore red immediately');

  console.log(`[visual_quality_idle_refine:${BROWSER}] PASS`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
