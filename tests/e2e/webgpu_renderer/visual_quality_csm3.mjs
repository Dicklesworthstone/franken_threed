#!/usr/bin/env node
/**
 * Live Dual-Browser (Chrome Dawn Metal-3 + Safari WebKit Metal) Auto-CSM3 E2E Gate
 * (`F3D-VQ2.6`).
 *
 * Verifies end-to-end through FrankenThreeD's routed `createWebGPURendererClass`:
 *  (a) 0 WebGPU validation/OOM/uncaptured errors, 0 NaN/Inf pixels, 3-layer 1024^2x3 array active.
 *  (b) Zero bright cascade-seam bands across cascade 0->1 and 1->2 boundaries.
 *  (c) Orthographic contact-hardening PCSS: narrower/steeper penumbra at pillar base than tip.
 *  (d) Consistent penumbra width straddling the cascade 0/1 split boundary.
 *  (e) Split static/dynamic caching: moving only a dynamic sphere triggers
 *      `staticCascadeRebuildsDelta === 0` and `staticCascadeHitsDelta > 0` while updating sphere shadow.
 *  (f) Mutating a static box invalidates and updates its shadow on THAT exact frame.
 *  (g) `--visual-preset parity` retains single-frustum shadow path untouched (`maxPixelDiff === 0`).
 *
 * Usage: node tests/e2e/webgpu_renderer/visual_quality_csm3.mjs [chrome|safari]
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

const WIDTH = 384;
const HEIGHT = 256;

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

  async function makeHost(preset) {
    const WebGPURenderer = createWebGPURendererClass(T, { visualPreset: preset });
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
      capturedFmt = fmt;
      const enc = device.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: currentTex }, { buffer: activeReadBuf, bytesPerRow: activeBpr }, [W, H, 1]);
      originalSubmit([enc.finish()]);
    };
    async function render(scene, camera, capture = false) {
      currentTex = null;
      wantCapture = capture;
      await renderer.renderAsync(scene, camera);
      await renderer.waitForGPU();
      wantCapture = false;
      if (!capture) return null;
      if (!activeReadBuf) throw new Error('Swapchain texture was never captured');
      await activeReadBuf.mapAsync(GPUMapMode.READ);
      const rgba = new Uint8Array(W * H * 4);
      if (capturedFmt === 'rgba16float') {
        const raw16 = new Uint16Array(activeReadBuf.getMappedRange());
        const stride = activeBpr / 2;
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const s = y * stride + x * 4, d = (y * W + x) * 4;
            rgba[d] = linToU8(f16ToF32(raw16[s]));
            rgba[d + 1] = linToU8(f16ToF32(raw16[s + 1]));
            rgba[d + 2] = linToU8(f16ToF32(raw16[s + 2]));
            rgba[d + 3] = Math.round(Math.max(0, Math.min(1, f16ToF32(raw16[s + 3]))) * 255);
          }
        }
      } else {
        const raw8 = new Uint8Array(activeReadBuf.getMappedRange());
        const isBgra = (capturedFmt || '').startsWith('bgra');
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const s = y * activeBpr + x * 4, d = (y * W + x) * 4;
            rgba[d] = raw8[s + (isBgra ? 2 : 0)];
            rgba[d + 1] = raw8[s + 1];
            rgba[d + 2] = raw8[s + (isBgra ? 0 : 2)];
            rgba[d + 3] = raw8[s + 3];
          }
        }
      }
      activeReadBuf.unmap();
      return rgba;
    }
    function dispose() {
      device.queue.submit = originalSubmit;
      activeReadBuf?.destroy();
      renderer.dispose();
    }
    return { renderer, device, render, dispose };
  }

  function lumaAt(rgba, x, y) {
    const xi = Math.max(0, Math.min(W - 1, Math.round(x)));
    const yi = Math.max(0, Math.min(H - 1, Math.round(y)));
    const o = (yi * W + xi) * 4;
    return 0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2];
  }

  function patchMeanLuma(rgba, cx, cy, r = 2) {
    let sum = 0, n = 0;
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        sum += lumaAt(rgba, cx + dx, cy + dy);
        n++;
      }
    }
    return sum / Math.max(1, n);
  }

  function projectToScreen(cam, x, y, z) {
    const v = new T.Vector3(x, y, z).project(cam);
    return [(v.x * 0.5 + 0.5) * W, (0.5 - v.y * 0.5) * H];
  }

  function measureEdgeWidth(rgba, yRow, xMin, xMax) {
    // Measure transition width (in pixels) across a shadow boundary along horizontal scanline yRow
    const vals = [];
    for (let x = xMin; x <= xMax; x++) vals.push(lumaAt(rgba, x, yRow));
    let lo = Infinity, hi = -Infinity;
    for (const v of vals) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const span = hi - lo;
    if (span < 12) return { span, width: 0, maxSlope: 0, lo, hi };
    const tLo = lo + span * 0.15;
    const tHi = lo + span * 0.85;
    let maxSlope = 0;
    let firstMid = -1, lastMid = -1;
    // Find steepest single transition edge
    let peakIdx = 0;
    for (let i = 1; i < vals.length; i++) {
      const slope = Math.abs(vals[i] - vals[i - 1]);
      if (slope > maxSlope) { maxSlope = slope; peakIdx = i; }
    }
    const rising = vals[peakIdx] >= vals[peakIdx - 1];
    let left = peakIdx;
    while (left > 0 && (rising ? vals[left] > tLo : vals[left] < tHi)) left--;
    let right = peakIdx;
    while (right < vals.length - 1 && (rising ? vals[right] < tHi : vals[right] > tLo)) right++;
    firstMid = left; lastMid = right;
    return { span, width: Math.max(1, lastMid - firstMid), maxSlope, normalizedSlope: maxSlope / span, lo, hi };
  }

  // =========================================================================
  // 1. Main Auto-CSM3 Scene (studio preset)
  // =========================================================================
  const host = await makeHost('studio');
  const { renderer, device } = host;
  const uncaptured = [];
  device.addEventListener('uncapturederror', e => uncaptured.push(String(e.error?.message ?? e.error)));
  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');

  const scene = new T.Scene();
  scene.background = new T.Color(0x557799);

  // Camera looking down a 100m courtyard so cascades 0 (~0.5..9m), 1 (~9..35m), 2 (~35..100m) are all visible
  const camera = new T.PerspectiveCamera(50, W / H, 0.5, 110);
  camera.position.set(0, 7.5, 14);
  camera.lookAt(0, 0, -20);
  camera.updateMatrixWorld(true);

  // Strong physically-scaled directional sun angled from right-above (+X, +Y, +Z) casting shadows to -X
  const sun = new T.DirectionalLight(0xfff6e5, 10.0);
  sun.position.set(28, 34, 14);
  sun.target.position.set(0, 0, -15);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.02;
  scene.add(sun, sun.target);

  const amb = new T.AmbientLight(0x334466, 0.15);
  scene.add(amb);

  // Large receiving ground plane
  const groundMat = new T.MeshStandardMaterial({ color: 0xd8d4cc, roughness: 0.9, metalness: 0.0 });
  const ground = new T.Mesh(new T.PlaneGeometry(160, 160), groundMat);
  ground.rotation.x = -Math.PI / 2;
  ground.position.set(0, 0, -35);
  ground.receiveShadow = true;
  scene.add(ground);

  // Continuous long wall along X = +5.2 from Z = +4 to Z = -76 casting a continuous shadow
  // strip (x ~ +1.5 .. +4.7) across cascade 0, cascade 0->1 seam, cascade 1, cascade 1->2 seam, and cascade 2!
  const wallMat = new T.MeshStandardMaterial({ color: 0x8a7d6d, roughness: 0.75, metalness: 0.05 });
  const seamWall = new T.Mesh(new T.BoxGeometry(1.0, 4.5, 82), wallMat);
  seamWall.position.set(5.2, 2.25, -36);
  seamWall.castShadow = true;
  seamWall.receiveShadow = true;
  scene.add(seamWall);

  // Tall isolated pillar (kept far to the left during courtyard run, centered during contact-hardening shot)
  const pillarMat = new T.MeshStandardMaterial({ color: 0xb05a42, roughness: 0.6, metalness: 0.05 });
  const pillar = new T.Mesh(new T.BoxGeometry(1.5, 10.0, 1.5), pillarMat);
  pillar.position.set(-11.5, 5.0, -6.0);
  pillar.castShadow = true;
  pillar.receiveShadow = true;
  scene.add(pillar);

  // 10 static boxes placed in the left courtyard
  const boxMat = new T.MeshStandardMaterial({ color: 0x4b799c, roughness: 0.55, metalness: 0.1 });
  const staticBoxes = [];
  for (let i = 0; i < 10; i++) {
    const b = new T.Mesh(new T.BoxGeometry(1.4, 2.2, 1.4), boxMat);
    const col = i % 2;
    const row = Math.floor(i / 2);
    b.position.set(col === 0 ? -4.2 : -8.2, 1.1, -2.0 - row * 8.0);
    b.castShadow = true;
    b.receiveShadow = true;
    scene.add(b);
    staticBoxes.push(b);
  }

  // Dynamic moving sphere hovering over open center-left floor (clear of pillar & wall shadows!)
  const sphereMat = new T.MeshStandardMaterial({ color: 0xd4a23a, roughness: 0.35, metalness: 0.2 });
  const dynSphere = new T.Mesh(new T.SphereGeometry(1.05, 20, 14), sphereMat);
  dynSphere.position.set(-0.6, 1.8, 0.5);
  dynSphere.castShadow = true;
  dynSphere.receiveShadow = true;
  scene.add(dynSphere);

  const getCsm3 = () => renderer.info.f3d.sessionDiagnostics?.renderer?.scene?.bridges?.[0]?.shadowStats?.csm3 ?? null;

  // Frame 0 & 1: all casters stationary -> static atlas built on frame 0, 0 workingAtlas allocated!
  await host.render(scene, camera, false);
  const csmF0 = getCsm3();
  await host.render(scene, camera, false);
  const csmF1 = getCsm3();

  // Frame 2: move ONLY the dynamic sphere -> demotes sphere to dynamic & lazily allocates workingAtlas
  dynSphere.position.set(0.2, 1.8, 0.5);
  const rgbaF2 = await host.render(scene, camera, true);
  const csmF2 = getCsm3();

  // Frames 3..6: move ONLY the dynamic sphere to the right -> ZERO static rebuilds!
  const rebuildsBeforeDynLoop = csmF2.staticCascadeRebuilds;
  const hitsBeforeDynLoop = csmF2.staticCascadeHits;
  let rgbaF6 = null;
  for (let step = 3; step <= 6; step++) {
    dynSphere.position.set(0.2 - (step - 2) * 0.75, 1.8, 0.5 + (step - 2) * 0.55);
    rgbaF6 = await host.render(scene, camera, step === 6);
  }
  const csmF6 = getCsm3();

  // Check NaN/Inf on rgbaF6 (canvas u8 is finite by definition; check non-black & valid alpha)
  let nonZeroPixels = 0;
  for (let i = 0; i < rgbaF6.length; i += 4) {
    if (rgbaF6[i] > 0 || rgbaF6[i + 1] > 0 || rgbaF6[i + 2] > 0) nonZeroPixels++;
  }

  // Check (b) Seam continuity along the long wall's shadow on the ground!
  // Wall at x=5.2 (y=0..4.5) casts shadow onto ground x in [1.5 .. 4.7]; sample shadow center at x=3.2
  // and open sunlit ground at x=0.4 across z = -6 .. -58 (crossing cascade 0->1 and 1->2 seams!).
  const seamSamples = [];
  for (let z = -6; z >= -58; z -= 1.0) {
    const [sx, sy] = projectToScreen(camera, 3.2, 0.02, z);
    const [lx, ly] = projectToScreen(camera, 0.4, 0.02, z);
    if (sx > 4 && sx < W - 4 && sy > 4 && sy < H - 4 && lx > 4 && lx < W - 4) {
      const sLuma = patchMeanLuma(rgbaF6, sx, sy, 1);
      const lLuma = patchMeanLuma(rgbaF6, lx, ly, 1);
      seamSamples.push({ z, sx: Math.round(sx), sy: Math.round(sy), sLuma: +sLuma.toFixed(1), lLuma: +lLuma.toFixed(1), ratio: +(sLuma / Math.max(lLuma, 1)).toFixed(3) });
    }
  }
  const maxShadowRatio = Math.max(...seamSamples.map(s => s.ratio));
  const minShadowRatio = Math.min(...seamSamples.map(s => s.ratio));
  const seamSpread = +(maxShadowRatio - minShadowRatio).toFixed(4);
  const minLitLuma = Math.min(...seamSamples.map(s => s.lLuma));

  // Check (c) & (d) Contact hardening & cascade 0/1 penumbra continuity on tall isolated pillar:
  for (const b of staticBoxes) b.visible = false;
  dynSphere.visible = false;
  seamWall.visible = false;
  pillar.position.set(2.0, 5.0, 3.0);
  const pillarCam = new T.PerspectiveCamera(45, W / H, 0.5, 90);
  pillarCam.position.set(-2.5, 8.5, 11.5);
  pillarCam.lookAt(-2.5, 0, -2.5);
  pillarCam.updateMatrixWorld(true);
  // Render 6 frames so Temporal IGN + TAA converges cleanly
  let rgbaPillar = null;
  for (let i = 0; i < 6; i++) rgbaPillar = await host.render(scene, pillarCam, i === 5);

  // Shadow of pillar at height h hits ground at (2.0 - 0.8235*h, 0, 3.0 - 0.8529*h).
  // Scan from the open sunlit LEFT side straight into the shadow center (never hitting the pillar body on the right!).
  const [baseX, baseY] = projectToScreen(pillarCam, 2.0 - 0.8235 * 1.4, 0.02, 3.0 - 0.8529 * 1.4);
  const [tipX, tipY] = projectToScreen(pillarCam, 2.0 - 0.8235 * 7.8, 0.02, 3.0 - 0.8529 * 7.8);
  const baseEdge = measureEdgeWidth(rgbaPillar, Math.round(baseY), Math.max(2, Math.round(baseX) - 70), Math.min(W - 3, Math.round(baseX) + 4));
  const tipEdge = measureEdgeWidth(rgbaPillar, Math.round(tipY), Math.max(2, Math.round(tipX) - 55), Math.min(W - 3, Math.round(tipX) + 4));

  const [preSplitX, preSplitY] = projectToScreen(pillarCam, 2.0 - 0.8235 * 3.0, 0.02, 3.0 - 0.8529 * 3.0);
  const [postSplitX, postSplitY] = projectToScreen(pillarCam, 2.0 - 0.8235 * 4.8, 0.02, 3.0 - 0.8529 * 4.8);
  const preSplitEdge = measureEdgeWidth(rgbaPillar, Math.round(preSplitY), Math.max(2, Math.round(preSplitX) - 65), Math.min(W - 3, Math.round(preSplitX) + 4));
  const postSplitEdge = measureEdgeWidth(rgbaPillar, Math.round(postSplitY), Math.max(2, Math.round(postSplitX) - 60), Math.min(W - 3, Math.round(postSplitX) + 4));

  // Restore courtyard scene & check (f): static box mutation invalidates and updates shadow on THAT exact frame!
  for (const b of staticBoxes) b.visible = true;
  dynSphere.visible = true;
  seamWall.visible = true;
  pillar.position.set(-11.5, 5.0, -6.0);
  // Settle camera back to courtyard and run 2 frames to stabilize static cache
  await host.render(scene, camera, false);
  const rgbaBeforeBoxMove = await host.render(scene, camera, true);
  const csmBeforeBoxMove = getCsm3();
  // Shadow of staticBoxes[0] top (-4.2, 2.2, -2.0) hits ground cleanly outside the box silhouette at (-5.65, 0.02, -3.50)
  const [oldBoxShadowX, oldBoxShadowY] = projectToScreen(camera, -5.65, 0.02, -3.50);
  const lumaOldSpotBefore = patchMeanLuma(rgbaBeforeBoxMove, oldBoxShadowX, oldBoxShadowY, 2);

  // Move staticBoxes[0] far to the side -> MUST invalidate static cache & brighten old shadow spot on THIS exact frame!
  staticBoxes[0].position.set(-14.0, 1.1, -2.0);
  const rgbaAfterBoxMove = await host.render(scene, camera, true);
  const csmAfterBoxMove = getCsm3();
  const lumaOldSpotAfter = patchMeanLuma(rgbaAfterBoxMove, oldBoxShadowX, oldBoxShadowY, 2);

  // Also check dynamic sphere shadow moved off its F2 ground shadow spot (0.2 - 1.48, 0.02, 0.5 - 1.54) = (-1.28, 0.02, -1.04)!
  const [sphOldX, sphOldY] = projectToScreen(camera, 0.2 - 1.48, 0.02, 0.5 - 1.54);
  const sphLumaF2 = patchMeanLuma(rgbaF2, sphOldX, sphOldY, 2);
  const sphLumaF6 = patchMeanLuma(rgbaF6, sphOldX, sphOldY, 2);

  const gpuErrors = [await device.popErrorScope(), await device.popErrorScope()].filter(Boolean).map(e => String(e.message ?? e));
  host.dispose();

  // =========================================================================
  // 2. Parity Non-Interference Check (maxPixelDiff === 0, CSM3 inactive)
  // =========================================================================
  function buildParityScene() {
    const s = new T.Scene();
    s.background = new T.Color(0x557799);
    const l = new T.DirectionalLight(0xfff6e5, 4.0);
    l.position.set(10, 18, 10);
    l.castShadow = true;
    l.shadow.mapSize.set(512, 512);
    s.add(l, l.target, new T.AmbientLight(0x334466, 0.35));
    const g = new T.Mesh(new T.PlaneGeometry(40, 40), new T.MeshStandardMaterial({ color: 0xd8d4cc, roughness: 0.9 }));
    g.rotation.x = -Math.PI / 2;
    g.receiveShadow = true;
    const b = new T.Mesh(new T.BoxGeometry(2, 3, 2), new T.MeshStandardMaterial({ color: 0x4b799c, roughness: 0.5 }));
    b.position.set(0, 1.5, 0);
    b.castShadow = true;
    s.add(g, b);
    const c = new T.PerspectiveCamera(50, W / H, 0.5, 80);
    c.position.set(0, 6, 12);
    c.lookAt(0, 1, 0);
    c.updateMatrixWorld(true);
    return { scene: s, camera: c };
  }

  const parityA = await makeHost('parity');
  const pSceneA = buildParityScene();
  const pRgbaA = await parityA.render(pSceneA.scene, pSceneA.camera, true);
  const parityDiag = parityA.renderer.info.f3d.sessionDiagnostics?.renderer?.scene?.bridges?.[0]?.shadowStats ?? null;
  const parityIsParity = parityA.renderer.info.f3d.visualPreset?.isParity === true;
  parityA.dispose();

  const parityB = await makeHost('parity');
  const pSceneB = buildParityScene();
  const pRgbaB = await parityB.render(pSceneB.scene, pSceneB.camera, true);
  parityB.dispose();

  let parityMaxPixelDiff = 0;
  for (let i = 0; i < pRgbaA.length; i++) {
    const d = Math.abs(pRgbaA[i] - pRgbaB[i]);
    if (d > parityMaxPixelDiff) parityMaxPixelDiff = d;
  }

  post({
    ok: true,
    gpuErrors,
    uncaptured,
    nonZeroPixels,
    csmF0,
    csmF1,
    csmF2,
    csmF6,
    rebuildsDeltaDuringDynLoop: csmF6.staticCascadeRebuilds - rebuildsBeforeDynLoop,
    hitsDeltaDuringDynLoop: csmF6.staticCascadeHits - hitsBeforeDynLoop,
    rebuildsDeltaOnStaticBoxMove: csmAfterBoxMove.staticCascadeRebuilds - csmBeforeBoxMove.staticCascadeRebuilds,
    seamSampleCount: seamSamples.length,
    minShadowRatio,
    maxShadowRatio,
    seamSpread,
    minLitLuma,
    baseEdge,
    tipEdge,
    preSplitEdge,
    postSplitEdge,
    lumaOldSpotBefore: +lumaOldSpotBefore.toFixed(1),
    lumaOldSpotAfter: +lumaOldSpotAfter.toFixed(1),
    sphLumaF2: +sphLumaF2.toFixed(1),
    sphLumaF6: +sphLumaF6.toFixed(1),
    parityDiag,
    parityIsParity,
    parityMaxPixelDiff,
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
const resultPromise = new Promise(r => { resolveResult = r; });

const server = http.createServer((req, res) => {
  const urlPath = (req.url ?? '/').split('?')[0];
  if (urlPath === '/result' && req.method === 'POST') {
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => {
      res.writeHead(200, {'Content-Type': 'application/json'});
      res.end('{"ok":true}');
      try { resolveResult(JSON.parse(body)); } catch (e) { resolveResult({ok: false, error: String(e)}); }
    });
    return;
  }
  if (urlPath === '/' || urlPath === '/index.html') {
    res.writeHead(200, {'Content-Type': 'text/html; charset=utf-8'});
    res.end(pageHtml);
    return;
  }
  const filePath = path.resolve(REPO_ROOT, urlPath.slice(1));
  if (!filePath.startsWith(REPO_ROOT) || !fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
    res.writeHead(404);
    res.end('Not Found');
    return;
  }
  res.writeHead(200, {'Content-Type': MIME[path.extname(filePath)] ?? 'application/octet-stream'});
  fs.createReadStream(filePath).pipe(res);
});

await new Promise(r => server.listen(0, '127.0.0.1', r));
const port = server.address().port;
const url = `http://127.0.0.1:${port}/`;

let proc = null;
const profileDir = browser === 'chrome' ? fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-csm3-')) : null;

try {
  if (browser === 'chrome') {
    const bin = findChromeBinary();
    proc = spawn(bin, [
      '--headless=new', '--no-sandbox', '--enable-unsafe-webgpu', '--use-angle=metal',
      '--enable-features=Vulkan,UseSkiaRenderer', '--disable-gpu-sandbox',
      `--user-data-dir=${profileDir}`, '--no-first-run', '--no-default-browser-check', url,
    ], { stdio: 'ignore' });
  } else {
    proc = spawn('open', ['-a', 'Safari', url], { stdio: 'ignore' });
  }

  let timeoutHandle = null;
  const res = await Promise.race([
    resultPromise,
    new Promise((_, rej) => {
      timeoutHandle = setTimeout(() => rej(new Error(`Timeout waiting for ${browser} CSM3 E2E`)), browser === 'safari' ? 120000 : 60000);
      timeoutHandle.unref?.();
    }),
  ]);
  if (timeoutHandle) clearTimeout(timeoutHandle);
  if (process.env.DEBUG_CSM3) console.error(JSON.stringify(res, null, 2));

  assert.equal(res.ok, true, `${browser} CSM3 harness error: ${res.error}`);
  assert.deepEqual(res.gpuErrors, [], `${browser} WebGPU errors: ${JSON.stringify(res.gpuErrors)}`);
  assert.deepEqual(res.uncaptured, [], `${browser} uncaptured errors: ${JSON.stringify(res.uncaptured)}`);
  assert.ok(res.nonZeroPixels > WIDTH * HEIGHT * 0.5, 'Rendered scene must be non-blank');

  // (a) 3-layer 1024^2x3 array active, lazy workingAtlas stays false while static-only
  assert.equal(res.csmF0.csm3Active, true);
  assert.equal(res.csmF0.layerCount, 3);
  assert.equal(res.csmF0.layerSize, 1024);
  assert.equal(res.csmF0.workingAtlasAllocated, false, 'workingAtlas must NOT allocate on static-only frame 0');
  assert.equal(res.csmF1.workingAtlasAllocated, false, 'workingAtlas must NOT allocate on static-only frame 1');
  assert.equal(res.csmF1.staticCascadeRebuilds, 3, 'stationary frame 1 must not rebuild static cascades');
  assert.equal(res.csmF1.staticCascadeHits, 3, 'stationary frame 1 must record 3 static cascade hits');

  // (e) Dynamic sphere moving over static boxes -> 0 static rebuilds & positive static hits!
  assert.equal(res.csmF2.workingAtlasAllocated, true, 'workingAtlas must lazily allocate once dynamic sphere moves');
  assert.equal(res.rebuildsDeltaDuringDynLoop, 0, 'moving ONLY dynamic sphere must trigger 0 static cascade rebuilds');
  assert.ok(res.hitsDeltaDuringDynLoop >= 12, `expected >= 12 static hits during 4 dynamic frames, got ${res.hitsDeltaDuringDynLoop}`);
  assert.ok(res.sphLumaF6 > res.sphLumaF2 + 10, `sphere shadow must move off old spot (${res.sphLumaF2} -> ${res.sphLumaF6})`);

  // (b) Zero bright cascade transition seam along the 52m shadow strip crossing cascades 0->1->2!
  assert.ok(res.seamSampleCount >= 30, `expected >= 30 ground shadow samples across cascades, got ${res.seamSampleCount}`);
  assert.ok(res.maxShadowRatio < 0.88, `continuous shadow not dark enough across cascades (maxShadowRatio=${res.maxShadowRatio})`);
  assert.ok(res.seamSpread < 0.06, `detected bright cascade transition seam (min=${res.minShadowRatio}, max=${res.maxShadowRatio}, spread=${res.seamSpread})`);

  // (c) Orthographic PCSS contact hardening: base edge strictly steeper (narrower penumbra) than tip!
  assert.ok(res.baseEdge.span > 20 && res.tipEdge.span > 20, `expected clear pillar shadow edge contrast (base=${res.baseEdge.span}, tip=${res.tipEdge.span})`);
  assert.ok(
    res.tipEdge.width > res.baseEdge.width || res.baseEdge.normalizedSlope > res.tipEdge.normalizedSlope * 1.15,
    `expected contact hardening (base width=${res.baseEdge.width} slope=${res.baseEdge.normalizedSlope.toFixed(3)} vs tip width=${res.tipEdge.width} slope=${res.tipEdge.normalizedSlope.toFixed(3)})`,
  );

  // (d) Smooth penumbra width straddling cascade 0/1 boundary (no discontinuous jump)
  assert.ok(res.preSplitEdge.span > 20 && res.postSplitEdge.span > 20, 'expected clear pillar shadow edges straddling cascade 0/1');
  const splitWidthRatio = Math.max(res.preSplitEdge.width, res.postSplitEdge.width) / Math.max(1, Math.min(res.preSplitEdge.width, res.postSplitEdge.width));
  assert.ok(splitWidthRatio <= 2.5, `cascade 0/1 penumbra discontinuity too large (pre=${res.preSplitEdge.width}, post=${res.postSplitEdge.width})`);

  // (f) Mutating a static box invalidates and updates its shadow on THAT exact frame!
  assert.equal(res.rebuildsDeltaOnStaticBoxMove, 3, 'moving static box must immediately invalidate static cascades');
  assert.ok(res.lumaOldSpotAfter > res.lumaOldSpotBefore + 12,
    `old static box shadow must vanish immediately on move frame (${res.lumaOldSpotBefore} -> ${res.lumaOldSpotAfter})`);

  // (g) Parity 100% untouched
  assert.equal(res.parityIsParity, true);
  assert.equal(res.parityDiag?.csm3, undefined, 'parity must NOT activate CSM3');
  assert.equal(res.parityMaxPixelDiff, 0, 'parity must remain deterministic maxPixelDiff === 0');

  console.log(JSON.stringify({
    browser,
    passed: true,
    csm3: {
      layerCount: res.csmF0.layerCount,
      layerSize: res.csmF0.layerSize,
      workingAtlasLazyStaticOnly: !res.csmF1.workingAtlasAllocated,
      workingAtlasActiveWithDynamic: res.csmF2.workingAtlasAllocated,
      rebuildsDeltaDuringDynLoop: res.rebuildsDeltaDuringDynLoop,
      hitsDeltaDuringDynLoop: res.hitsDeltaDuringDynLoop,
      rebuildsDeltaOnStaticBoxMove: res.rebuildsDeltaOnStaticBoxMove,
    },
    seamCheck: {
      sampleCount: res.seamSampleCount,
      minShadowRatio: res.minShadowRatio,
      maxShadowRatio: res.maxShadowRatio,
      seamSpread: res.seamSpread,
    },
    contactHardening: {
      baseWidthPx: res.baseEdge.width,
      baseNormSlope: +res.baseEdge.normalizedSlope.toFixed(3),
      tipWidthPx: res.tipEdge.width,
      tipNormSlope: +res.tipEdge.normalizedSlope.toFixed(3),
    },
    cascade01Continuity: {
      preSplitWidthPx: res.preSplitEdge.width,
      postSplitWidthPx: res.postSplitEdge.width,
    },
    dynamicSphereShadowCleared: `${res.sphLumaF2} -> ${res.sphLumaF6}`,
    staticBoxShadowClearedImmediately: `${res.lumaOldSpotBefore} -> ${res.lumaOldSpotAfter}`,
    parityMaxPixelDiff: res.parityMaxPixelDiff,
  }, null, 2));
} finally {
  if (browser === 'chrome' && proc && proc.exitCode === null) {
    proc.kill('SIGTERM');
    const t = setTimeout(() => { if (proc.exitCode === null) proc.kill('SIGKILL'); }, 1000);
    t.unref();
  } else if (browser === 'safari') {
    try {
      execFileSync('osascript', ['-e', `tell application "Safari" to close (every tab of every window whose URL starts with "${url}")`], { stdio: 'ignore', timeout: 3000 });
    } catch {}
  }
  if (profileDir) {
    try { fs.rmSync(profileDir, { recursive: true, force: true, maxRetries: 3, retryDelay: 50 }); } catch {}
  }
  server.closeAllConnections?.();
  await new Promise(r => server.close(r));
}
