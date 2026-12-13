#!/usr/bin/env node
/**
 * Live Dual-Browser (Chrome Dawn Metal-3 + Safari WebKit Metal) Flat-Ambient
 * Folding & Bounce-Only 0.85 Dielectric Albedo Shoulder E2E Gate (`F3D-VQ2.11`).
 *
 * Verifies end-to-end through FrankenThreeD's routed `createWebGPURendererClass`:
 *  (a) Textbook room (`DirectionalLight(1.8)` + `AmbientLight(0.9)` + `scene.environment = null`):
 *      `foldFlatAmbient: true` (default) produces deeper shadow crevices and higher
 *      key-to-fill contrast ratio than `foldFlatAmbient: false`, while keeping JS
 *      `light.intensity` and `material.color` 100% unmutated.
 *  (b) Zero-key ambient-only clay sphere (`AmbientLight(0.9)` ONLY): preserves overall
 *      brightness (zero dark collapse) while adding soft sculptural zenith > nadir shading.
 *  (c) `array<Light, 8>` slot reclamation: 8 PointLights + 1 AmbientLight + 1 HemisphereLight
 *      (10 lights total) renders cleanly with 0 errors and `foldedLightCount === 2`.
 *  (d) Enclosed `0xffffff` white Cornell box under multi-bounce SSGI stays richly shaded
 *      and bounded without whiteout blowup, with `material.color` strictly unmutated.
 *  (e) `--visual-preset parity` stays 100% untouched (`autoIbl === null`, `maxPixelDiff === 0`).
 *
 * Usage: node tests/e2e/webgpu_renderer/visual_quality_ambient_folding.mjs [chrome|safari]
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
    const renderer = new WebGPURenderer({ canvas, antialias: false, alpha: false });
    await renderer.init();
    renderer.setPixelRatio(1);
    renderer.setSize(W, H, false);
    renderer.shadowMap.enabled = true;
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
      return { rgba, nonFinite, autoIbl: renderer.info.f3d.autoIbl };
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
  // (A) Textbook room: DirectionalLight(1.8) + strong AmbientLight(0.9)
  //     Compare foldFlatAmbient:true (default) vs foldFlatAmbient:false (opt-out)
  // =========================================================================
  function buildKeyAmbientRoom() {
    const scene = new T.Scene();
    scene.background = new T.Color(0x181c24);
    const matFloor = new T.MeshStandardMaterial({ color: 0xd8d8d8, roughness: 0.85, metalness: 0.0 });
    const matWall = new T.MeshStandardMaterial({ color: 0xdddddd, roughness: 0.85, metalness: 0.0 });
    const floor = new T.Mesh(new T.BoxGeometry(12, 0.2, 12), matFloor);
    floor.position.set(0, -0.1, 0);
    floor.receiveShadow = true;
    const backWall = new T.Mesh(new T.BoxGeometry(12, 5, 0.3), matWall);
    backWall.position.set(0, 2.5, -2.6);
    backWall.receiveShadow = true;
    // Tall occluding pillar casting a deep shadow onto the right floor crevice
    const pillar = new T.Mesh(new T.BoxGeometry(1.5, 3.6, 1.5), matWall);
    pillar.position.set(-0.6, 1.8, 0.0);
    pillar.castShadow = true;
    pillar.receiveShadow = true;
    // Alcove overhang right beside the pillar so the shadow corner has deep occlusion
    const alcove = new T.Mesh(new T.BoxGeometry(2.6, 0.3, 2.2), matWall);
    alcove.position.set(1.2, 2.2, -1.2);
    alcove.castShadow = true;
    alcove.receiveShadow = true;

    const dir = new T.DirectionalLight(0xfff4e0, 2.0);
    dir.position.set(-6, 5.5, 4.5);
    dir.castShadow = true;
    dir.shadow.camera.left = -6; dir.shadow.camera.right = 6;
    dir.shadow.camera.top = 6; dir.shadow.camera.bottom = -6;
    dir.shadow.camera.near = 0.5; dir.shadow.camera.far = 25;

    const amb = new T.AmbientLight(0xffffff, 0.9);
    scene.add(floor, backWall, pillar, alcove, dir, amb);

    const cam = new T.PerspectiveCamera(44, W / H, 0.1, 50);
    cam.position.set(0.4, 2.8, 6.2);
    cam.lookAt(0.2, 0.9, -0.5);
    cam.updateMatrixWorld(true);
    cam.updateProjectionMatrix();
    return { scene, cam, amb, matWall };
  }

  const roomFolded = buildKeyAmbientRoom();
  const roomUnfolded = buildKeyAmbientRoom();
  const hostFolded = await makeHost('studio'); // foldFlatAmbient: true by default!
  const hostUnfolded = await makeHost('studio', { foldFlatAmbient: false });

  let fFolded, fUnfolded;
  for (let i = 0; i < 3; i++) {
    fFolded = await hostFolded.captureFrame(roomFolded.scene, roomFolded.cam);
    fUnfolded = await hostUnfolded.captureFrame(roomUnfolded.scene, roomUnfolded.cam);
    totalNonFinite += fFolded.nonFinite + fUnfolded.nonFinite;
  }

  const litPx = projectToPx(roomFolded.cam, -2.5, 0.0, 1.6);
  const shadowPx = projectToPx(roomFolded.cam, 0.85, 0.0, -1.1);
  const foldedLit = meanLumaBox(fFolded.rgba, litPx[0], litPx[1], 8, 8);
  const foldedShadow = meanLumaBox(fFolded.rgba, shadowPx[0], shadowPx[1], 8, 8);
  const unfoldedLit = meanLumaBox(fUnfolded.rgba, litPx[0], litPx[1], 8, 8);
  const unfoldedShadow = meanLumaBox(fUnfolded.rgba, shadowPx[0], shadowPx[1], 8, 8);
  const foldedContrast = foldedLit / Math.max(foldedShadow, 1);
  const unfoldedContrast = unfoldedLit / Math.max(unfoldedShadow, 1);

  const roomJsUnmutated =
    roomFolded.amb.intensity === 0.9 &&
    roomFolded.amb.color.r === 1 &&
    roomFolded.matWall.color.getHex() === 0xdddddd &&
    roomFolded.scene.environment === null;
  const roomProv = fFolded.autoIbl;

  allErrors.push(...hostFolded.gpuErrors, ...hostUnfolded.gpuErrors);
  hostFolded.dispose();
  hostUnfolded.dispose();

  // =========================================================================
  // (B) Zero-key ambient-only clay sphere: brightness preserved + zenith > nadir sculpting
  // =========================================================================
  function buildClayScene() {
    const scene = new T.Scene();
    scene.background = new T.Color(0x202226);
    const mat = new T.MeshStandardMaterial({ color: 0xd8d8d8, roughness: 0.85, metalness: 0.0 });
    const bust = new T.Mesh(new T.SphereGeometry(1.15, 48, 32), mat);
    const amb = new T.AmbientLight(0xffffff, 0.9);
    scene.add(bust, amb);
    const cam = new T.PerspectiveCamera(40, W / H, 0.1, 50);
    cam.position.set(0, 0, 4.2);
    cam.lookAt(0, 0, 0);
    cam.updateMatrixWorld(true);
    cam.updateProjectionMatrix();
    return { scene, cam, amb };
  }

  const clayStudioScene = buildClayScene();
  const clayParityScene = buildClayScene();
  const hostClayStudio = await makeHost('studio');
  const hostClayParity = await makeHost('parity');
  let fClayStudio, fClayParity;
  for (let i = 0; i < 2; i++) {
    fClayStudio = await hostClayStudio.captureFrame(clayStudioScene.scene, clayStudioScene.cam);
    fClayParity = await hostClayParity.captureFrame(clayParityScene.scene, clayParityScene.cam);
    totalNonFinite += fClayStudio.nonFinite + fClayParity.nonFinite;
  }
  const clayTopPx = projectToPx(clayStudioScene.cam, 0, 0.82, 0.78);
  const clayBotPx = projectToPx(clayStudioScene.cam, 0, -0.82, 0.78);
  const clayStudioCenter = meanLumaBox(fClayStudio.rgba, W >> 1, H >> 1, 24, 24);
  const clayParityCenter = meanLumaBox(fClayParity.rgba, W >> 1, H >> 1, 24, 24);
  const clayStudioTop = meanLumaBox(fClayStudio.rgba, clayTopPx[0], clayTopPx[1], 8, 6);
  const clayStudioBot = meanLumaBox(fClayStudio.rgba, clayBotPx[0], clayBotPx[1], 8, 6);
  const clayParityTop = meanLumaBox(fClayParity.rgba, clayTopPx[0], clayTopPx[1], 8, 6);
  const clayParityBot = meanLumaBox(fClayParity.rgba, clayBotPx[0], clayBotPx[1], 8, 6);
  const clayProv = fClayStudio.autoIbl;
  const clayJsUnmutated = clayStudioScene.amb.intensity === 0.9;

  allErrors.push(...hostClayStudio.gpuErrors, ...hostClayParity.gpuErrors);
  hostClayStudio.dispose();
  hostClayParity.dispose();

  // =========================================================================
  // (C) array<Light, 8> slot reclamation: 8 PointLights + AmbientLight + HemisphereLight = 10 lights!
  // =========================================================================
  const scene10 = new T.Scene();
  scene10.add(new T.Mesh(new T.SphereGeometry(1.0, 24, 16), new T.MeshStandardMaterial({ color: 0xcccccc, roughness: 0.5 })));
  for (let i = 0; i < 8; i++) {
    const angle = (i / 8) * Math.PI * 2;
    const pl = new T.PointLight(0xffddaa, 2.0, 20);
    pl.position.set(Math.cos(angle) * 3.5, 1.5, Math.sin(angle) * 3.5);
    scene10.add(pl);
  }
  scene10.add(new T.AmbientLight(0xffffff, 0.5));
  scene10.add(new T.HemisphereLight(0x88bbff, 0x332211, 0.5));
  const cam10 = new T.PerspectiveCamera(42, W / H, 0.1, 50);
  cam10.position.set(0, 1.5, 4.5);
  cam10.lookAt(0, 0, 0);
  const host10 = await makeHost('studio');
  const f10 = await host10.captureFrame(scene10, cam10);
  totalNonFinite += f10.nonFinite;
  const slotReclaimProv = f10.autoIbl;
  allErrors.push(...host10.gpuErrors);
  host10.dispose();

  // =========================================================================
  // (D) White 0xffffff Cornell box multi-bounce stability (bounce-only 0.85 shoulder)
  // =========================================================================
  const whiteScene = new T.Scene();
  const pureWhiteMat = new T.MeshStandardMaterial({ color: 0xffffff, roughness: 0.92, metalness: 0.0 });
  const wFloor = new T.Mesh(new T.BoxGeometry(6, 0.2, 6), pureWhiteMat); wFloor.position.set(0, -1.6, 0); wFloor.receiveShadow = true;
  const wCeil = new T.Mesh(new T.BoxGeometry(6, 0.2, 6), pureWhiteMat); wCeil.position.set(0, 2.6, 0);
  const wBack = new T.Mesh(new T.BoxGeometry(6, 4.4, 0.2), pureWhiteMat); wBack.position.set(0, 0.5, -2.5); wBack.receiveShadow = true;
  const wLeft = new T.Mesh(new T.BoxGeometry(0.2, 4.4, 6), pureWhiteMat); wLeft.position.set(-2.5, 0.5, 0); wLeft.receiveShadow = true;
  const wRight = new T.Mesh(new T.BoxGeometry(0.2, 4.4, 6), pureWhiteMat); wRight.position.set(2.5, 0.5, 0); wRight.receiveShadow = true;
  const wBlock = new T.Mesh(new T.BoxGeometry(1.3, 1.8, 1.3), pureWhiteMat); wBlock.position.set(-0.5, -0.6, -0.6); wBlock.castShadow = true; wBlock.receiveShadow = true;
  const wKey = new T.DirectionalLight(0xffffff, 2.6);
  wKey.position.set(-2.5, 3.2, 3.0);
  wKey.castShadow = true;
  const wAmb = new T.AmbientLight(0xffffff, 0.7);
  whiteScene.add(wFloor, wCeil, wBack, wLeft, wRight, wBlock, wKey, wAmb);
  const wCam = new T.PerspectiveCamera(48, W / H, 0.1, 30);
  wCam.position.set(0.2, 0.5, 4.2);
  wCam.lookAt(0, 0.0, -1.0);
  wCam.updateMatrixWorld(true);
  wCam.updateProjectionMatrix();

  const hostWhite = await makeHost('studio');
  let fWhite = null;
  for (let i = 0; i < 6; i++) {
    fWhite = await hostWhite.captureFrame(whiteScene, wCam);
    totalNonFinite += fWhite.nonFinite;
  }
  const whiteCornerPx = projectToPx(wCam, 0.55, -1.45, -1.65);
  const whiteLitPx = projectToPx(wCam, -1.6, -1.45, 0.6);
  const whiteCornerLuma = meanLumaBox(fWhite.rgba, whiteCornerPx[0], whiteCornerPx[1], 10, 10);
  const whiteLitLuma = meanLumaBox(fWhite.rgba, whiteLitPx[0], whiteLitPx[1], 8, 8);
  const whiteMatUnmutated = pureWhiteMat.color.r === 1 && pureWhiteMat.color.g === 1 && pureWhiteMat.color.b === 1;
  allErrors.push(...hostWhite.gpuErrors);
  hostWhite.dispose();

  // =========================================================================
  // (E) Parity untouched check
  // =========================================================================
  const parityA = await makeHost('parity');
  const parityB = await makeHost('parity');
  const pSceneA = buildKeyAmbientRoom();
  const pSceneB = buildKeyAmbientRoom();
  const fpA = await parityA.captureFrame(pSceneA.scene, pSceneA.cam);
  const fpB = await parityB.captureFrame(pSceneB.scene, pSceneB.cam);
  let parityMaxPixelDiff = 0;
  for (let i = 0; i < fpA.rgba.length; i++) {
    const d = Math.abs(fpA.rgba[i] - fpB.rgba[i]);
    if (d > parityMaxPixelDiff) parityMaxPixelDiff = d;
  }
  allErrors.push(...parityA.gpuErrors, ...parityB.gpuErrors);
  parityA.dispose();
  parityB.dispose();

  post({
    ok: true,
    gpuErrors: allErrors,
    totalNonFinite,
    keyAmbientRoom: {
      foldedLit: Number(foldedLit.toFixed(2)),
      foldedShadow: Number(foldedShadow.toFixed(2)),
      unfoldedLit: Number(unfoldedLit.toFixed(2)),
      unfoldedShadow: Number(unfoldedShadow.toFixed(2)),
      foldedContrast: Number(foldedContrast.toFixed(3)),
      unfoldedContrast: Number(unfoldedContrast.toFixed(3)),
      roomJsUnmutated,
      provenance: roomProv,
    },
    zeroKeyClay: {
      studioCenter: Number(clayStudioCenter.toFixed(2)),
      parityCenter: Number(clayParityCenter.toFixed(2)),
      studioTop: Number(clayStudioTop.toFixed(2)),
      studioBot: Number(clayStudioBot.toFixed(2)),
      parityTop: Number(clayParityTop.toFixed(2)),
      parityBot: Number(clayParityBot.toFixed(2)),
      clayJsUnmutated,
      isZeroKeyScene: clayProv?.isZeroKeyScene ?? false,
      foldFlatAmbient: clayProv?.foldFlatAmbient ?? false,
    },
    slotReclamation: {
      foldedLightCount: slotReclaimProv?.foldedLightCount ?? 0,
      foldFlatAmbient: slotReclaimProv?.foldFlatAmbient ?? false,
    },
    whiteCornell: {
      whiteCornerLuma: Number(whiteCornerLuma.toFixed(2)),
      whiteLitLuma: Number(whiteLitLuma.toFixed(2)),
      whiteMatUnmutated,
      indirectAlbedoCap: fWhite.autoIbl?.indirectAlbedoCap ?? null,
    },
    parity: {
      autoIblA: fpA.autoIbl,
      autoIblB: fpB.autoIbl,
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
    profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-ambfold-e2e-'));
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
      timeoutHandle = setTimeout(() => reject(new Error(`Timeout waiting for ${browser} Ambient Folding E2E`)), 90_000);
      timeoutHandle.unref?.();
    }),
  ]);
  clearTimeout(timeoutHandle);

  console.log(`[visual_quality_ambient_folding:${browser}]`, JSON.stringify(res, null, 2));
  assert.equal(res.ok, true, res.error ?? 'Ambient folding E2E failed');
  assert.deepEqual(res.gpuErrors, [], `GPU errors: ${JSON.stringify(res.gpuErrors)}`);
  assert.equal(res.totalNonFinite, 0, 'Zero NaN/Inf pixels allowed');

  // (a) Textbook key + strong ambient room: deeper shadow crevices & higher contrast ratio!
  assert.equal(res.keyAmbientRoom.roomJsUnmutated, true);
  assert.equal(res.keyAmbientRoom.provenance.foldFlatAmbient, true);
  assert.equal(res.keyAmbientRoom.provenance.foldedLightCount, 1);
  assert.equal(res.keyAmbientRoom.provenance.isZeroKeyScene, false);
  assert.equal(res.keyAmbientRoom.provenance.indirectAlbedoCap, 0.85);
  assert.ok(
    res.keyAmbientRoom.foldedShadow < res.keyAmbientRoom.unfoldedShadow - 5,
    `Expected deeper shadow crevice when folding flat ambient: folded=${res.keyAmbientRoom.foldedShadow} vs unfolded=${res.keyAmbientRoom.unfoldedShadow}`,
  );
  assert.ok(
    res.keyAmbientRoom.foldedContrast > res.keyAmbientRoom.unfoldedContrast * 1.08,
    `Expected higher key-to-fill contrast ratio: folded=${res.keyAmbientRoom.foldedContrast} vs unfolded=${res.keyAmbientRoom.unfoldedContrast}`,
  );

  // (b) Zero-key ambient-only clay sphere: brightness preserved + zenith > nadir sculpting!
  assert.equal(res.zeroKeyClay.clayJsUnmutated, true);
  assert.equal(res.zeroKeyClay.isZeroKeyScene, true);
  assert.equal(res.zeroKeyClay.foldFlatAmbient, true);
  assert.ok(
    res.zeroKeyClay.studioCenter >= res.zeroKeyClay.parityCenter * 0.7 &&
    res.zeroKeyClay.studioCenter <= res.zeroKeyClay.parityCenter * 1.5,
    `Zero-key clay brightness collapsed/exploded: studio=${res.zeroKeyClay.studioCenter} vs parity=${res.zeroKeyClay.parityCenter}`,
  );
  assert.ok(
    res.zeroKeyClay.studioTop > res.zeroKeyClay.studioBot + 8,
    `Expected zenith-to-nadir clay sculpting under zero-key fold: top=${res.zeroKeyClay.studioTop} bot=${res.zeroKeyClay.studioBot}`,
  );

  // (c) array<Light, 8> slot reclamation (8 PointLights + 1 Ambient + 1 Hemisphere = 10 lights!)
  assert.equal(res.slotReclamation.foldFlatAmbient, true);
  assert.equal(res.slotReclamation.foldedLightCount, 2);

  // (d) White 0xffffff Cornell box bounded without whiteout blowup
  assert.equal(res.whiteCornell.whiteMatUnmutated, true);
  assert.equal(res.whiteCornell.indirectAlbedoCap, 0.85);
  assert.ok(
    res.whiteCornell.whiteCornerLuma < 220 && res.whiteCornell.whiteLitLuma > res.whiteCornell.whiteCornerLuma + 20,
    `Expected bounded shading in white 0xffffff Cornell box: lit=${res.whiteCornell.whiteLitLuma}, corner=${res.whiteCornell.whiteCornerLuma}`,
  );

  // (e) Parity regression
  assert.equal(res.parity.autoIblA, null);
  assert.equal(res.parity.autoIblB, null);
  assert.equal(res.parity.parityMaxPixelDiff, 0);

  console.log(`[visual_quality_ambient_folding:${browser}] PASS`);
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
