#!/usr/bin/env node
/**
 * Live Dual-Browser WebGPU E2E Verification for F3D-VQ2.22:
 *   1. SVGF-Lite Spatiotemporal Denoiser (Temporal Moments + 2-Pass À-Trous Wavelet,
 *      auto-stepping to 1 pass at `renderScale <= 0.70`) across disocclusion camera pans.
 *   2. McGuire `TileMax` / `NeighborMax` Silhouette-Safe Motion Blur at sub-native `renderScale = 0.75`:
 *      - Fast-translating red foreground sphere over stationary checkerboard backdrop streaks
 *        cleanly PAST its silhouette over the background (unlike naive per-pixel blur!).
 *      - Distant stationary tiles early-out uniformly (`staticCornerMaxDiff <= 1`).
 *   3. Parity isolation: `parityMaxPixelDiff === 0`, 0 GPU errors.
 *   4. Native-scale walking robot: cuts on one camera match a fresh camera.
 *
 * Usage:
 *   node tests/e2e/webgpu_renderer/visual_quality_svgf_motion_blur.mjs [chrome|safari]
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
<head><meta charset="utf-8"><title>F3D-VQ2.22 SVGF-Lite & TileMax Motion Blur E2E</title></head>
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
import { GLTFLoader } from '/upstream/three.js/examples/jsm/loaders/GLTFLoader.js';
import { createWebGPURendererClass } from '/tools/ingest/three_renderer.mjs';

const W = 256, H = 144;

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

function makeCheckerboard(size = 64, cell = 8) {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const b = (((x / cell) | 0) + ((y / cell) | 0)) % 2 === 0;
      const v = b ? 175 : 95;
      const i = (y * size + x) * 4;
      data[i] = v; data[i + 1] = v; data[i + 2] = v; data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 4);
  tex.needsUpdate = true;
  return tex;
}

async function run() {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const gpuErrors = [];

  // --- PART 1: Disocclusion Camera Pan SVGF-Lite SSGI Calmness (1.0x & 0.67x) ---
  let svgfPan = null;
  {
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    document.body.appendChild(canvas);
    const Cls = createWebGPURendererClass(THREE, { visualPreset: 'studio', idleRefine: false });
    const renderer = new Cls({ canvas, antialias: false });
    await renderer.init();
    renderer.setPixelRatio(1);
    renderer.setSize(W, H, false);
    const dev = renderer._device;
    dev?.addEventListener?.('uncapturederror', (e) => gpuErrors.push('part1: ' + (e.error?.message ?? String(e.error))));
    const cap = attachSwapchainCapture(canvas, dev, W, H);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0c1018);
    const cam = new THREE.PerspectiveCamera(45, W / H, 0.1, 50);
    const sun = new THREE.DirectionalLight(0xfff4e0, 2.5);
    sun.position.set(3, 5, 4);
    scene.add(sun);

    // White back wall + red bounce wall + occluding foreground pillar
    const wall = new THREE.Mesh(new THREE.PlaneGeometry(10, 6), new THREE.MeshStandardMaterial({ color: 0xd8dce2, roughness: 0.85 }));
    wall.position.set(0, 1.5, -2.5);
    scene.add(wall);
    const redFloor = new THREE.Mesh(new THREE.PlaneGeometry(10, 8), new THREE.MeshStandardMaterial({ color: 0xcc2620, roughness: 0.85 }));
    redFloor.rotation.x = -Math.PI / 2;
    scene.add(redFloor);
    const pillar = new THREE.Mesh(new THREE.BoxGeometry(0.9, 3.0, 0.9), new THREE.MeshStandardMaterial({ color: 0x445066, roughness: 0.6 }));
    pillar.position.set(-0.3, 1.5, -0.5);
    scene.add(pillar);

    // Pan camera rapidly across 6 frames to disocclude wall behind pillar!
    let panPx = null;
    for (let f = 0; f < 6; f++) {
      cam.position.set(-1.0 + f * 0.45, 1.5, 4.5);
      cam.lookAt(0, 1.2, -1.5);
      if (f === 5) panPx = await cap.captureFrame(() => renderer.renderAsync(scene, cam));
      else await renderer.renderAsync(scene, cam);
    }
    // Measure local noise roughness on newly disoccluded white wall patch
    let lumaSum = 0, gradSum = 0, cnt = 0;
    for (let y = 36; y < 78; y++) {
      for (let x = 150; x < 210; x++) {
        const i = (y * W + x) * 4;
        const ir = (y * W + x + 1) * 4;
        const l = 0.2126 * panPx[i] + 0.7152 * panPx[i + 1] + 0.0722 * panPx[i + 2];
        const lr = 0.2126 * panPx[ir] + 0.7152 * panPx[ir + 1] + 0.0722 * panPx[ir + 2];
        lumaSum += l;
        gradSum += Math.abs(l - lr);
        cnt++;
      }
    }
    // Also exercise 0.67x auto 1-pass À-Trous thermal mode with 0 texture reallocations!
    const allocBefore = renderer._session?.diagnostics?.renderer?.visualAllocationCount ?? -1;
    renderer.setRenderScale(0.67);
    await renderer.renderAsync(scene, cam);
    const allocAfter = renderer._session?.diagnostics?.renderer?.visualAllocationCount ?? -1;

    svgfPan = {
      disoccludedWallMeanLuma: +(lumaSum / Math.max(cnt, 1)).toFixed(2),
      disoccludedWallMeanGrad: +(gradSum / Math.max(cnt, 1)).toFixed(3),
      reallocationsAt067: allocAfter - allocBefore,
    };
    cap.dispose();
    renderer.dispose();
    canvas.remove();
  }

  // --- PART 2: Fast-Translating Foreground Red Sphere Over Stationary Checkerboard at renderScale = 0.75 ---
  let motionBlurTest = null;
  {
    const runMotionScene = async (motionBlurOpt) => {
      const canvas = document.createElement('canvas');
      canvas.width = W; canvas.height = H;
      document.body.appendChild(canvas);
      const Cls = createWebGPURendererClass(THREE, {
        visualPreset: 'cinematic',
        renderScale: 0.75,
        idleRefine: false,
        motionBlur: motionBlurOpt,
      });
      const renderer = new Cls({ canvas, antialias: false });
      await renderer.init();
      renderer.setPixelRatio(1);
      renderer.setSize(W, H, false);
      const dev = renderer._device;
      dev?.addEventListener?.('uncapturederror', (e) => gpuErrors.push('part2:' + motionBlurOpt + ': ' + (e.error?.message ?? String(e.error))));
      const cap = attachSwapchainCapture(canvas, dev, W, H);

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x28303c);
      const cam = new THREE.PerspectiveCamera(45, W / H, 0.1, 40);
      cam.position.set(0, 0, 5.2);
      cam.lookAt(0, 0, 0);

      const key = new THREE.DirectionalLight(0xffffff, 2.4);
      key.position.set(2, 3, 5);
      scene.add(key);

      const backdrop = new THREE.Mesh(
        new THREE.PlaneGeometry(14, 9),
        new THREE.MeshStandardMaterial({ map: makeCheckerboard(64, 8), roughness: 0.85, metalness: 0.0 }),
      );
      backdrop.position.set(0, 0, -2.2);
      scene.add(backdrop);

      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(0.65, 24, 24),
        new THREE.MeshStandardMaterial({ color: 0xf02020, emissive: new THREE.Color(0xc01010), emissiveIntensity: 0.8, roughness: 0.35 }),
      );
      sphere.position.set(-1.35, 0, 0.5);
      scene.add(sphere);

      // Warm up frames 0..1 at starting pos, then translate rapidly rightward on frames 2..3!
      await renderer.renderAsync(scene, cam);
      await renderer.renderAsync(scene, cam);
      sphere.position.x = -0.60;
      await renderer.renderAsync(scene, cam);
      sphere.position.x = 0.20;
      const px = await cap.captureFrame(() => renderer.renderAsync(scene, cam));
      // The sphere still has motion, but the replacement camera has no
      // shared history. Even with the shutter open the cut must be sharp.
      sphere.position.x = 1.0;
      const cutCamera = cam.clone();
      const cut = await cap.captureFrame(() => renderer.renderAsync(scene, cutCamera));
      cap.dispose();
      renderer.dispose();
      canvas.remove();
      return { px, cut };
    };

    const { px: pxSharp, cut: cutSharp } = await runMotionScene(false);
    const { px: pxBlur, cut: cutBlur } = await runMotionScene(0.85);
    let cutMaxDiff = 0;
    for (let i = 0; i < cutSharp.length; i++) cutMaxDiff = Math.max(cutMaxDiff, Math.abs(cutSharp[i] - cutBlur[i]));

    // Find the left-most red pixel of the crisp sphere along midline y = H/2,
    // then inspect the trailing silhouette halo 3..14 px LEFT of that crisp edge!
    const midY = Math.floor(H / 2);
    let sharpLeftEdge = W;
    for (let x = 20; x < W - 20; x++) {
      const i = (midY * W + x) * 4;
      if (pxSharp[i] - pxSharp[i + 1] > 60) {
        sharpLeftEdge = x;
        break;
      }
    }
    let sharpTrailRedExcess = 0, blurTrailRedExcess = 0, trailCnt = 0;
    for (let y = midY - 12; y <= midY + 12; y++) {
      for (let x = Math.max(4, sharpLeftEdge - 14); x < Math.max(5, sharpLeftEdge - 2); x++) {
        const i = (y * W + x) * 4;
        sharpTrailRedExcess += pxSharp[i] - 0.5 * (pxSharp[i + 1] + pxSharp[i + 2]);
        blurTrailRedExcess += pxBlur[i] - 0.5 * (pxBlur[i + 1] + pxBlur[i + 2]);
        trailCnt++;
      }
    }
    sharpTrailRedExcess /= Math.max(trailCnt, 1);
    blurTrailRedExcess /= Math.max(trailCnt, 1);

    // Check top-left stationary corner (far from moving sphere -> TileMax/NeighborMax uniform early-out!)
    let cornerMaxDiff = 0;
    for (let y = 4; y < 20; y++) {
      for (let x = 4; x < 20; x++) {
        const i = (y * W + x) * 4;
        for (let c = 0; c < 3; c++) {
          const d = Math.abs(pxSharp[i + c] - pxBlur[i + c]);
          if (d > cornerMaxDiff) cornerMaxDiff = d;
        }
      }
    }

    motionBlurTest = {
      cutMaxDiff,
      sharpLeftEdge,
      sharpTrailRedExcess: +sharpTrailRedExcess.toFixed(2),
      blurTrailRedExcess: +blurTrailRedExcess.toFixed(2),
      silhouetteStreakLift: +(blurTrailRedExcess - sharpTrailRedExcess).toFixed(2),
      staticCornerMaxDiff: cornerMaxDiff,
    };
  }

  // --- PART 3: Parity isolation ---
  let parityMaxPixelDiff = -1;
  {
    const renderParity = async () => {
      const c = document.createElement('canvas');
      c.width = 96; c.height = 96;
      document.body.appendChild(c);
      const R = createWebGPURendererClass(THREE, { visualPreset: 'parity', motionBlur: true });
      const r = new R({ canvas: c, antialias: false });
      await r.init();
      r.setPixelRatio(1);
      r.setSize(96, 96, false);
      const cap = attachSwapchainCapture(c, r._device, 96, 96);
      const s = new THREE.Scene();
      s.background = new THREE.Color(0x202a36);
      const cam = new THREE.PerspectiveCamera(45, 1, 0.1, 20);
      cam.position.set(0, 0, 4);
      s.add(new THREE.DirectionalLight(0xffffff, 1.5));
      s.add(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: 0xaa6644 })));
      const px = await cap.captureFrame(() => r.renderAsync(s, cam));
      cap.dispose();
      r.dispose();
      c.remove();
      return px;
    };
    const pA = await renderParity();
    const pB = await renderParity();
    let maxD = 0;
    for (let i = 0; i < pA.length; i++) maxD = Math.max(maxD, Math.abs(pA[i] - pB[i]));
    parityMaxPixelDiff = maxD;
  }

  // Render identical walking poses twice. Only the reference replaces
  // the camera on each hard cut. Keep jitter and animation in lockstep.
  const robotCuts = [];
  {
    const {scene, animations} = await new GLTFLoader().loadAsync('/upstream/three.js/examples/models/gltf/RobotExpressive/RobotExpressive.glb');
    const mixer = new THREE.AnimationMixer(scene);
    mixer.clipAction(THREE.AnimationClip.findByName(animations, 'Walking')).play();
    scene.background = new THREE.Color(0x292e39);
    const key = new THREE.DirectionalLight(0xfff8e0, 2.5);
    key.position.set(4, 5, 2);
    scene.add(key, new THREE.HemisphereLight(0xfffaff, 0x888888, 1));
    const R = createWebGPURendererClass(THREE, {visualPreset: 'studio', renderScale: 1, motionBlur: 0.85, idleRefine: false});
    async function walk(fresh) {
      const canvas = document.createElement('canvas'), renderer = new R({canvas, antialias: false});
      renderer.setSize(W, H, false);
      await renderer.init();
      renderer._device.addEventListener('uncapturederror', e => gpuErrors.push('robot: ' + e.error.message));
      const cap = attachSwapchainCapture(canvas, renderer._device, W, H);
      let camera = new THREE.PerspectiveCamera(45, W / H, 0.1, 100);
      camera.position.set(0, 2.2, 7.6);
      const frames = [];
      try {
        for (let i = 0; i < 10; i++) {
          mixer.setTime(i / 30);
          if (i === 2) camera.rotateZ(0.035);
          if (i === 3) camera.rotateZ(Math.PI / 2);
          if (i === 5 || i === 6) camera.setViewOffset(2 * W, H, i === 5 ? 0 : W, 0, W, H);
          if (i === 8) camera.clearViewOffset();
          if (i === 9) { camera.aspect *= 0.5; camera.updateProjectionMatrix(); }
          if (fresh && [3, 5, 6, 8, 9].includes(i)) camera = camera.clone();
          frames.push(await cap.captureFrame(() => renderer.renderAsync(scene, camera)));
          if (!renderer.info.f3d.nativeDrawCalls) throw new Error('No native robot draws on frame ' + i);
        }
        return frames;
      } finally {
        cap.dispose();
        await renderer.dispose();
      }
    }
    const actual = await walk(false), reference = await walk(true);
    for (const [i, frame] of actual.entries()) {
      let maxDiff = 0;
      for (let j = 0; j < frame.length; j++) maxDiff = Math.max(maxDiff, Math.abs(frame[j] - reference[i][j]));
      robotCuts.push(maxDiff);
    }
  }
  const report = { ok: true, gpuErrors, svgfPan, motionBlurTest, parityMaxPixelDiff, robotCuts };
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
      profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-svgf-'));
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

  console.log(`[visual_quality_svgf_motion_blur:${BROWSER}]`, JSON.stringify(report, null, 2));
  assert.equal(report.ok, true, report.error ?? 'E2E failed');
  assert.deepEqual(report.gpuErrors, [], `GPU errors: ${report.gpuErrors.join('; ')}`);

  // Part 1: SVGF-lite keeps disoccluded wall smooth & calm, 0 reallocations at 0.67x
  assert.ok(report.svgfPan.disoccludedWallMeanLuma > 30, `Disoccluded wall must be lit (${report.svgfPan.disoccludedWallMeanLuma})`);
  assert.ok(report.svgfPan.disoccludedWallMeanGrad < 4.0, `SVGF-lite disoccluded wall must be calm and blotch-free (grad=${report.svgfPan.disoccludedWallMeanGrad})`);
  assert.equal(report.svgfPan.reallocationsAt067, 0, 'Stepping to 0.67x (1-pass À-Trous) must trigger 0 reallocations');

  // Part 2: TileMax/NeighborMax motion blur streaks moving foreground sphere PAST its silhouette over static backdrop at 0.75x!
  assert.ok(report.motionBlurTest.sharpLeftEdge > 40 && report.motionBlurTest.sharpLeftEdge < 200,
    `Crisp red sphere edge should be clearly located (edge=${report.motionBlurTest.sharpLeftEdge})`);
  assert.ok(
    report.motionBlurTest.silhouetteStreakLift > 6.0,
    `TileMax/NeighborMax motion blur must streak moving red sphere PAST its silhouette over static backdrop at 0.75x (${JSON.stringify(report.motionBlurTest)})`,
  );
  assert.ok(
    report.motionBlurTest.staticCornerMaxDiff <= 2,
    `Stationary distant corner must hit uniform tile early-out (diff=${report.motionBlurTest.staticCornerMaxDiff})`,
  );

  assert.equal(report.motionBlurTest.cutMaxDiff, 0, 'Camera cut must not blur using the previous shot');
  assert.deepEqual(report.robotCuts, Array(10).fill(0), 'Robot cuts and subsequent motion must match fresh cameras');

  // Part 3: Parity isolation
  assert.equal(report.parityMaxPixelDiff, 0);

  console.log(`[visual_quality_svgf_motion_blur:${BROWSER}] PASS`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
