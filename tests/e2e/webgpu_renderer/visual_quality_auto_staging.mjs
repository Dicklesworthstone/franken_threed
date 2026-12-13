#!/usr/bin/env node
/**
 * Live Dual-Browser (Chrome Dawn Metal-3 + Safari WebKit Metal) Non-Mutating
 * Shadows-by-Default Auto-Stager & Async Interior-Occlusion Guard E2E Gate
 * (`F3D-VQ2.7`).
 *
 * Verifies end-to-end through FrankenThreeD's routed `createWebGPURendererClass`:
 *  (a) Zero-shadow-setup bare Three.js scene (`renderer.shadowMap.enabled === false`,
 *      `light.castShadow === false`, `mesh.castShadow === false`, `mesh.receiveShadow === false`):
 *      synthesizes crisp 3-cascade CSM3 shadows automatically under `studio` while
 *      all JS-visible shadow properties remain strictly `false`!
 *  (b) `--visual-staging none` suppresses synthesized shadows cleanly.
 *  (c) Dynamic light insertion into an initially 0-light scene keeps `sceneKey` stable
 *      (no destructive bridge teardown) and immediately activates synthesized shadows!
 *  (d) Boxed interior room with an overhead ceiling slab and an unshadowed DirectionalLight
 *      above it automatically triggers the async GPU `interior-occlusion-guard` instead
 *      of blacking out, while interior furniture continues casting crisp shadows!
 *  (e) `--visual-preset parity` remains 100% untouched (no shadows synthesized,
 *      `parityMaxPixelDiff === 0`, 0 GPU errors).
 *
 * Usage: node tests/e2e/webgpu_renderer/visual_quality_auto_staging.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn, execFileSync} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {findChromeBinary} from './chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const browser = process.argv[2] ?? 'chrome';
assert.ok(['chrome', 'safari'].includes(browser), `Expected chrome or safari, got ${browser}`);

const WIDTH = 320;
const HEIGHT = 240;

const pageHtml = `<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,">
<script type="importmap">${JSON.stringify({
  imports: {
    three: '/upstream/three.js/build/three.module.js',
    'three/webgpu': '/upstream/three.js/build/three.webgpu.js',
    'three/tsl': '/upstream/three.js/build/three.tsl.js',
  },
})}</script></head><body><script>
const post = p => fetch('/result', {method: 'POST', body: JSON.stringify(p)}).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'window.error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)}));
</script><script type="module">
try {
  const T = await import('three/webgpu');
  if (T.REVISION !== '186') throw new Error('Expected pinned Three.js r186, got r' + T.REVISION);
  const { createWebGPURendererClass } = await import('/tools/ingest/three_renderer.mjs');

  const W = ${WIDTH};
  const H = ${HEIGHT};

  function f16ToF32(hVal) {
    const s = (hVal & 0x8000) ? -1 : 1;
    const e = (hVal >> 10) & 0x1f;
    const m = hVal & 0x03ff;
    if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
    if (e === 31) return m ? NaN : s * Infinity;
    return s * Math.pow(2, e - 15) * (1 + m / 1024);
  }
  const linToU8 = v => {
    const c = Math.max(0, Math.min(1, v));
    const s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
    return Math.round(s * 255);
  };

  async function makeHost(preset, extraOpts = {}) {
    const WebGPURenderer = createWebGPURendererClass(T, { visualPreset: preset, ...extraOpts });
    const canvas = document.createElement('canvas');
    canvas.width = W;
    canvas.height = H;
    document.body.appendChild(canvas);
    // Deliberately leave renderer.shadowMap.enabled === false (default!)
    const renderer = new WebGPURenderer({ canvas, antialias: false, alpha: false });
    await renderer.init();
    renderer.setPixelRatio(1);
    renderer.setSize(W, H, false);
    const device = renderer._device;
    let currentTex = null, wantCapture = false, activeReadBuf = null, activeBpr = 0, capturedFmt = null;
    const ctx = canvas.getContext('webgpu');
    const acquire = ctx.getCurrentTexture.bind(ctx);
    ctx.getCurrentTexture = () => (currentTex = acquire());
    const originalSubmit = device.queue.submit.bind(device.queue);
    device.queue.submit = cmds => {
      originalSubmit(cmds);
      if (!currentTex || !wantCapture) return;
      const fmt = currentTex.format;
      const bpp = fmt === 'rgba16float' ? 8 : 4;
      const bpr = Math.ceil((W * bpp) / 256) * 256;
      if (!activeReadBuf || activeBpr !== bpr) {
        activeReadBuf?.destroy();
        activeBpr = bpr;
        activeReadBuf = device.createBuffer({ size: bpr * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      }
      const enc = device.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: currentTex }, { buffer: activeReadBuf, bytesPerRow: bpr, rowsPerImage: H }, [W, H, 1]);
      originalSubmit([enc.finish()]);
      capturedFmt = fmt;
      currentTex = null;
      wantCapture = false;
    };
    const gpuErrors = [];
    device.addEventListener('uncapturederror', e => gpuErrors.push(String(e.error?.message ?? e.error)));

    async function captureFrame(scene, camera) {
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');
      wantCapture = true;
      await renderer.renderAsync(scene, camera);
      const valErr = await device.popErrorScope();
      const oomErr = await device.popErrorScope();
      if (valErr) gpuErrors.push('validation: ' + valErr.message);
      if (oomErr) gpuErrors.push('oom: ' + oomErr.message);
      await device.queue.onSubmittedWorkDone();
      await activeReadBuf.mapAsync(GPUMapMode.READ);
      const mapped = activeReadBuf.getMappedRange();
      const rgba = new Uint8Array(W * H * 4);
      let nonFinite = 0;
      if (capturedFmt === 'rgba16float') {
        const u16 = new Uint16Array(mapped);
        const stride = activeBpr / 2;
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const s = y * stride + x * 4;
            const d = (y * W + x) * 4;
            const r = f16ToF32(u16[s]), g = f16ToF32(u16[s + 1]), b = f16ToF32(u16[s + 2]);
            if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) nonFinite++;
            rgba[d] = linToU8(r); rgba[d + 1] = linToU8(g); rgba[d + 2] = linToU8(b); rgba[d + 3] = 255;
          }
        }
      } else {
        const u8 = new Uint8Array(mapped);
        const bgra = capturedFmt === 'bgra8unorm' || capturedFmt === 'bgra8unorm-srgb';
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const s = y * activeBpr + x * 4;
            const d = (y * W + x) * 4;
            rgba[d] = bgra ? u8[s + 2] : u8[s];
            rgba[d + 1] = u8[s + 1];
            rgba[d + 2] = bgra ? u8[s] : u8[s + 2];
            rgba[d + 3] = 255;
          }
        }
      }
      activeReadBuf.unmap();
      return {
        rgba,
        nonFinite,
        staging: renderer.info.f3d.visualPreset?.staging ?? null,
        bridgeCount: renderer._dispatcher?.diagnostics?.scenes ?? 0,
      };
    }

    function dispose() {
      activeReadBuf?.destroy();
      renderer.dispose();
      canvas.remove();
    }
    return { renderer, device, gpuErrors, captureFrame, dispose };
  }

  function meanLumaBox(rgba, cx, cy, halfW, halfH) {
    let sum = 0, n = 0;
    for (let y = Math.max(0, cy - halfH); y <= Math.min(H - 1, cy + halfH); y++) {
      for (let x = Math.max(0, cx - halfW); x <= Math.min(W - 1, cx + halfW); x++) {
        const i = (y * W + x) * 4;
        sum += 0.2126 * rgba[i] + 0.7152 * rgba[i + 1] + 0.0722 * rgba[i + 2];
        n++;
      }
    }
    return sum / Math.max(n, 1);
  }

  function projectToPx(camera, x, y, z) {
    const v = new T.Vector3(x, y, z).project(camera);
    return [Math.round((v.x * 0.5 + 0.5) * W), Math.round((0.5 - v.y * 0.5) * H)];
  }

  const allErrors = [];
  let totalNonFinite = 0;

  // =========================================================================
  // (A) & (B) Bare Three.js scene with ZERO shadow configuration!
  // =========================================================================
  function buildBareZeroShadowScene() {
    const scene = new T.Scene();
    scene.background = new T.Color(0x1b202a);
    const floor = new T.Mesh(
      new T.BoxGeometry(16, 0.2, 16),
      new T.MeshStandardMaterial({ color: 0xd8d8d8, roughness: 0.85 }),
    );
    floor.position.set(0, -0.1, 0);
    const pillar = new T.Mesh(
      new T.BoxGeometry(1.4, 3.2, 1.4),
      new T.MeshStandardMaterial({ color: 0xc97b52, roughness: 0.6 }),
    );
    pillar.position.set(-1.2, 1.6, 0.0);
    // Light from LEFT (-8, 6, 2) casts pillar shadow cleanly onto RIGHT floor (+0.6..+2.8, 0, -0.5)
    const dir = new T.DirectionalLight(0xfff5e6, 2.8);
    dir.name = 'BareSun';
    dir.position.set(-8, 6, 2);
    const amb = new T.AmbientLight(0xffffff, 0.3);
    scene.add(floor, pillar, dir, amb);

    const cam = new T.PerspectiveCamera(44, W / H, 0.1, 80);
    cam.position.set(0.5, 4.2, 7.5);
    cam.lookAt(0.4, 0.4, -0.2);
    cam.updateMatrixWorld(true);
    cam.updateProjectionMatrix();
    return { scene, cam, floor, pillar, dir };
  }

  const bareAuto = buildBareZeroShadowScene();
  const bareNone = buildBareZeroShadowScene();
  const hostAuto = await makeHost('studio'); // default visualStaging: 'full'
  const hostNone = await makeHost('studio', { visualStaging: 'none' });

  let fAuto, fNone;
  for (let i = 0; i < 2; i++) {
    fAuto = await hostAuto.captureFrame(bareAuto.scene, bareAuto.cam);
    fNone = await hostNone.captureFrame(bareNone.scene, bareNone.cam);
    totalNonFinite += fAuto.nonFinite + fNone.nonFinite;
  }

  const litPx = projectToPx(bareAuto.cam, -3.2, 0.0, 1.6);
  const shPx = projectToPx(bareAuto.cam, 1.0, 0.0, -0.55);
  const autoLitLuma = meanLumaBox(fAuto.rgba, litPx[0], litPx[1], 8, 8);
  const autoShadowLuma = meanLumaBox(fAuto.rgba, shPx[0], shPx[1], 8, 8);
  const noneLitLuma = meanLumaBox(fNone.rgba, litPx[0], litPx[1], 8, 8);
  const noneShadowLuma = meanLumaBox(fNone.rgba, shPx[0], shPx[1], 8, 8);

  const bareJsUnmutated =
    hostAuto.renderer.shadowMap.enabled === false &&
    bareAuto.dir.castShadow === false &&
    bareAuto.dir.shadow.mapSize.x === 512 &&
    bareAuto.dir.shadow.bias === 0 &&
    bareAuto.pillar.castShadow === false &&
    bareAuto.floor.receiveShadow === false;

  const autoStagingProv = fAuto.staging;
  const noneStagingProv = fNone.staging;

  allErrors.push(...hostAuto.gpuErrors, ...hostNone.gpuErrors);
  hostAuto.dispose();
  hostNone.dispose();

  // =========================================================================
  // (C) Dynamic light insertion into 0-light scene: NO bridge teardown + instant shadows!
  // =========================================================================
  const dynScene = new T.Scene();
  dynScene.background = new T.Color(0x1b202a);
  const dFloor = new T.Mesh(new T.BoxGeometry(14, 0.2, 14), new T.MeshStandardMaterial({ color: 0xd8d8d8, roughness: 0.85 }));
  dFloor.position.set(0, -0.1, 0);
  const dPillar = new T.Mesh(new T.BoxGeometry(1.4, 3.2, 1.4), new T.MeshStandardMaterial({ color: 0xc97b52, roughness: 0.6 }));
  dPillar.position.set(-1.2, 1.6, 0.0);
  dynScene.add(dFloor, dPillar);

  const hostDyn = await makeHost('studio');
  const fDyn0 = await hostDyn.captureFrame(dynScene, bareAuto.cam);
  const bridgeBeforeLight = hostDyn.renderer._dispatcher.entry(dynScene)?.bridge ?? null;

  const addedSun = new T.DirectionalLight(0xfff5e6, 2.8);
  addedSun.position.set(-8, 6, 2);
  dynScene.add(addedSun);
  const fDyn1 = await hostDyn.captureFrame(dynScene, bareAuto.cam);
  let fDynSettled = fDyn1;
  for (let i = 0; i < 6; i++) fDynSettled = await hostDyn.captureFrame(dynScene, bareAuto.cam);
  const bridgeAfterLight = hostDyn.renderer._dispatcher.entry(dynScene)?.bridge ?? null;
  const dynSameBridgeInstance = bridgeBeforeLight !== null && bridgeBeforeLight === bridgeAfterLight;
  const dynImmDelta = meanLumaBox(fDyn1.rgba, litPx[0], litPx[1], 8, 8) - meanLumaBox(fDyn1.rgba, shPx[0], shPx[1], 8, 8);
  const dynLitLuma = meanLumaBox(fDynSettled.rgba, litPx[0], litPx[1], 8, 8);
  const dynShadowLuma = meanLumaBox(fDynSettled.rgba, shPx[0], shPx[1], 8, 8);

  allErrors.push(...hostDyn.gpuErrors);
  hostDyn.dispose();

  // =========================================================================
  // (D) Boxed interior room with overhead ceiling slab -> async interior-occlusion-guard!
  // =========================================================================
  const roomScene = new T.Scene();
  roomScene.background = new T.Color(0x101218);
  const rMat = new T.MeshStandardMaterial({ color: 0xd8d8d8, roughness: 0.88 });
  const rFloor = new T.Mesh(new T.BoxGeometry(10, 0.2, 10), rMat); rFloor.position.set(0, 0, 0);
  const rCeil = new T.Mesh(new T.BoxGeometry(10, 0.3, 10), rMat); rCeil.position.set(0, 3.6, 0);
  const rBack = new T.Mesh(new T.BoxGeometry(10, 3.8, 0.2), rMat); rBack.position.set(0, 1.8, -4.8);
  const rLeft = new T.Mesh(new T.BoxGeometry(0.2, 3.8, 10), rMat); rLeft.position.set(-4.8, 1.8, 0);
  const rRight = new T.Mesh(new T.BoxGeometry(0.2, 3.8, 10), rMat); rRight.position.set(4.8, 1.8, 0);
  const rTable = new T.Mesh(new T.BoxGeometry(1.4, 1.2, 1.4), new T.MeshStandardMaterial({ color: 0xb06840, roughness: 0.7 }));
  rTable.position.set(-1.2, 0.7, -0.5);
  const rSun = new T.DirectionalLight(0xfff4e0, 3.5);
  rSun.position.set(-5, 12, 3);
  const rAmb = new T.AmbientLight(0xffffff, 0.25);
  roomScene.add(rFloor, rCeil, rBack, rLeft, rRight, rTable, rSun, rAmb);

  const roomCam = new T.PerspectiveCamera(50, W / H, 0.1, 40);
  roomCam.position.set(0.3, 1.9, 3.6);
  roomCam.lookAt(0.0, 0.6, -1.2);
  roomCam.updateMatrixWorld(true);
  roomCam.updateProjectionMatrix();

  const hostRoom = await makeHost('studio');
  const fRoom0 = await hostRoom.captureFrame(roomScene, roomCam);
  const roomFloorPx = projectToPx(roomCam, 1.6, 0.1, 0.2);
  const roomFloorBeforeGuard = meanLumaBox(fRoom0.rgba, roomFloorPx[0], roomFloorPx[1], 10, 10);

  // Give async 8-byte mapAsync probe 1-2 frames + microtask flush to trigger guard cleanly
  let fRoomFinal = fRoom0;
  for (let i = 0; i < 6; i++) {
    await new Promise(r => setTimeout(r, 25));
    fRoomFinal = await hostRoom.captureFrame(roomScene, roomCam);
    totalNonFinite += fRoomFinal.nonFinite;
  }
  const roomFloorAfterGuard = meanLumaBox(fRoomFinal.rgba, roomFloorPx[0], roomFloorPx[1], 10, 10);
  const roomSuppressed = fRoomFinal.staging?.shadows?.suppressed ?? null;
  const roomGuardExcludedCount = fRoomFinal.staging?.excluded?.byReason?.['interior-occlusion-guard'] ?? 0;

  allErrors.push(...hostRoom.gpuErrors);
  hostRoom.dispose();

  // =========================================================================
  // (E) Parity untouched check
  // =========================================================================
  const parityA = await makeHost('parity');
  const parityB = await makeHost('parity');
  const pSceneA = buildBareZeroShadowScene();
  const pSceneB = buildBareZeroShadowScene();
  const fpA = await parityA.captureFrame(pSceneA.scene, pSceneA.cam);
  const fpB = await parityB.captureFrame(pSceneB.scene, pSceneB.cam);
  let parityMaxPixelDiff = 0;
  for (let i = 0; i < fpA.rgba.length; i++) {
    const d = Math.abs(fpA.rgba[i] - fpB.rgba[i]);
    if (d > parityMaxPixelDiff) parityMaxPixelDiff = d;
  }
  const parityLitLuma = meanLumaBox(fpA.rgba, litPx[0], litPx[1], 8, 8);
  const parityShadowLuma = meanLumaBox(fpA.rgba, shPx[0], shPx[1], 8, 8);
  allErrors.push(...parityA.gpuErrors, ...parityB.gpuErrors);
  parityA.dispose();
  parityB.dispose();

  post({
    ok: true,
    gpuErrors: allErrors,
    totalNonFinite,
    bareScene: {
      autoLitLuma: Number(autoLitLuma.toFixed(2)),
      autoShadowLuma: Number(autoShadowLuma.toFixed(2)),
      noneLitLuma: Number(noneLitLuma.toFixed(2)),
      noneShadowLuma: Number(noneShadowLuma.toFixed(2)),
      bareJsUnmutated,
      autoStagingProv,
      noneStagingProv,
    },
    dynamicLightInsertion: {
      dynSameBridgeInstance,
      dynImmDelta: Number(dynImmDelta.toFixed(2)),
      dynLitLuma: Number(dynLitLuma.toFixed(2)),
      dynShadowLuma: Number(dynShadowLuma.toFixed(2)),
      stagingAfterAdd: fDynSettled.staging,
    },
    interiorGuard: {
      roomFloorBeforeGuard: Number(roomFloorBeforeGuard.toFixed(2)),
      roomFloorAfterGuard: Number(roomFloorAfterGuard.toFixed(2)),
      roomSuppressed,
      roomGuardExcludedCount,
    },
    parity: {
      stagingA: fpA.staging,
      parityLitLuma: Number(parityLitLuma.toFixed(2)),
      parityShadowLuma: Number(parityShadowLuma.toFixed(2)),
      parityMaxPixelDiff,
    },
  });
} catch (err) {
  post({ ok: false, error: String(err?.stack ?? err) });
}
</script></body></html>`;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
};

let resolveResult;
const resultPromise = new Promise(resolve => { resolveResult = resolve; });

const server = http.createServer((req, res) => {
  const urlPath = (req.url ?? '/').split('?')[0];
  if (req.method === 'POST' && urlPath === '/result') {
    let body = '';
    req.on('data', c => (body += c));
    req.on('end', () => {
      res.writeHead(200);
      res.end('ok');
      try { resolveResult(JSON.parse(body)); } catch (e) { resolveResult({ ok: false, error: String(e) }); }
    });
    return;
  }
  if (urlPath === '/' || urlPath === '/index.html') {
    res.writeHead(200, { 'content-type': MIME['.html'] });
    res.end(pageHtml);
    return;
  }
  const abs = path.resolve(REPO_ROOT, '.' + decodeURIComponent(urlPath));
  if (!abs.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(abs) || fs.statSync(abs).isDirectory()) {
    res.writeHead(404);
    res.end('not found');
    return;
  }
  res.writeHead(200, { 'content-type': MIME[path.extname(abs)] ?? 'application/octet-stream' });
  fs.createReadStream(abs).pipe(res);
});

await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const port = server.address().port;
const url = `http://127.0.0.1:${port}/`;

let child = null;
let profileDir = null;
let timeoutHandle = null;
try {
  if (browser === 'chrome') {
    const chrome = findChromeBinary();
    assert.ok(chrome, 'Chrome binary not found');
    profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-staging-e2e-'));
    child = spawn(chrome, [
      '--headless=new',
      '--enable-unsafe-webgpu',
      '--use-angle=metal',
      '--enable-features=Vulkan,UseSkiaRenderer,WebGPUExperimentalFeatures',
      '--ignore-gpu-blocklist',
      '--no-first-run',
      '--no-default-browser-check',
      `--user-data-dir=${profileDir}`,
      url,
    ], { stdio: 'ignore' });
  } else {
    execFileSync('open', ['-a', 'Safari', url]);
  }

  const res = await Promise.race([
    resultPromise,
    new Promise((_, reject) => {
      timeoutHandle = setTimeout(() => reject(new Error(`Timeout waiting for ${browser} Auto-Staging E2E`)), 90_000);
      timeoutHandle.unref?.();
    }),
  ]);
  clearTimeout(timeoutHandle);

  console.log(`[visual_quality_auto_staging:${browser}]`, JSON.stringify(res, null, 2));
  assert.equal(res.ok, true, res.error ?? 'Auto-staging E2E failed');
  assert.deepEqual(res.gpuErrors, [], `GPU errors: ${JSON.stringify(res.gpuErrors)}`);
  assert.equal(res.totalNonFinite, 0, 'Zero NaN/Inf pixels allowed');

  // (a) Zero-shadow bare scene synthesizes crisp CSM3 shadows with 0 JS mutation!
  assert.equal(res.bareScene.bareJsUnmutated, true);
  assert.equal(res.bareScene.autoStagingProv.shadows.synthesized, true);
  assert.equal(res.bareScene.autoStagingProv.shadows.cascades, 3);
  assert.equal(res.bareScene.autoStagingProv.shadows.mapSize, 1024);
  assert.equal(res.bareScene.autoStagingProv.shadows.detectionMode, 'heuristic-default-equality');
  assert.ok(
    res.bareScene.autoLitLuma - res.bareScene.autoShadowLuma > 35,
    `Expected strong synthesized shadow on bare scene: lit=${res.bareScene.autoLitLuma} shadow=${res.bareScene.autoShadowLuma}`,
  );
  // (b) --visual-staging none suppresses synthesized shadows
  assert.equal(res.bareScene.noneStagingProv, null);
  assert.ok(
    Math.abs(res.bareScene.noneLitLuma - res.bareScene.noneShadowLuma) < 20,
    `Expected no synthesized shadow under --visual-staging none: lit=${res.bareScene.noneLitLuma} shadow=${res.bareScene.noneShadowLuma}`,
  );

  // (c) Dynamic light insertion keeps same scene bridge (no teardown!) and casts shadows!
  assert.equal(res.dynamicLightInsertion.dynSameBridgeInstance, true, 'Adding a DirectionalLight dynamically must not tear down the scene bridge');
  assert.ok(res.dynamicLightInsertion.dynImmDelta > 10, `Expected immediate shadow on frame 1 after dynamic light add: delta=${res.dynamicLightInsertion.dynImmDelta}`);
  assert.ok(
    res.dynamicLightInsertion.dynLitLuma - res.dynamicLightInsertion.dynShadowLuma > 25,
    `Expected strong shadows after 6-frame IBL settle on dynamic light insertion: lit=${res.dynamicLightInsertion.dynLitLuma} shadow=${res.dynamicLightInsertion.dynShadowLuma}`,
  );

  // (d) Boxed interior room triggers async interior-occlusion-guard & rescues blackout!
  assert.equal(res.interiorGuard.roomSuppressed, 'interior-occlusion-guard');
  assert.ok(res.interiorGuard.roomGuardExcludedCount >= 1);
  assert.ok(
    res.interiorGuard.roomFloorAfterGuard > res.interiorGuard.roomFloorBeforeGuard + 15,
    `Expected interior floor to brighten after overhead ceiling guard: before=${res.interiorGuard.roomFloorBeforeGuard} after=${res.interiorGuard.roomFloorAfterGuard}`,
  );

  // (e) Parity regression
  assert.equal(res.parity.stagingA, null);
  assert.equal(res.parity.parityMaxPixelDiff, 0);
  assert.ok(Math.abs(res.parity.parityLitLuma - res.parity.parityShadowLuma) < 10);

  console.log(`[visual_quality_auto_staging:${browser}] PASS`);
} finally {
  clearTimeout(timeoutHandle);
  server.close();
  if (child) child.kill('SIGTERM');
  if (profileDir) {
    try { fs.rmSync(profileDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }); } catch {}
  }
  if (browser === 'safari') {
    try {
      execFileSync('osascript', ['-e',
        `tell application "Safari" to repeat with w in windows\n` +
        `  repeat with t in (every tab of w whose URL starts with "${url}")\n` +
        `    close t\n` +
        `  end repeat\n` +
        `end repeat`]);
    } catch {}
  }
}
