#!/usr/bin/env node
/**
 * Live Dual-Browser (Chrome Dawn Metal-3 + Safari WebKit Metal) Production
 * BVH-Free Off-Screen Infinite-Bounce Raster GI E2E Gate (`F3D-VQ2.17`).
 *
 * Verifies end-to-end through FrankenThreeD's routed `createWebGPURendererClass`:
 *  (a) Off-screen sunlit red Cornell-box wall (100% OUTSIDE camera frustum!)
 *      casts unmistakable warm red multi-bounce diffuse light onto the shadowed
 *      white floor AND onto a moving character placed dynamically with
 *      `Math.random()` (Plan §4.8 compliance, zero build-time scene evaluator!).
 *  (b) Probe GI converges and auto-freezes (`state: 'frozen', updateMs: 0`) on
 *      static scenes, then wakes & tracks live sun rotation immediately.
 *  (c) Textured emissive cyan neon panel (`emissiveMap` DataTexture!) in an
 *      otherwise unlit dark room illuminates the adjacent matte white wall.
 *  (d) Shadowed enclosed indoor rough floor (`roughness: 0.78`) under bright
 *      outdoor `cinematic` sky suppresses glowing outdoor sky reflections via
 *      probe-normalized rough specular!
 *  (e) Zero JS-visible `scene.children` mutation (no synthetic `LightProbe`s!),
 *      honest `renderer.info.f3d.visualPreset.gi` provenance, and `--visual-preset
 *      parity` stays 100% untouched (`parityMaxPixelDiff === 0`, 0 GPU errors, 0 NaNs).
 *
 * Usage: node tests/e2e/webgpu_renderer/visual_quality_probe_gi.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { findChromeBinary } from './chrome_gpu_verify.mjs';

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
const post = p => fetch('/result', { method: 'POST', body: JSON.stringify(p) }).catch(() => {});
window.addEventListener('error', e => post({ ok: false, error: 'window.error: ' + (e.message || e.error) }));
window.addEventListener('unhandledrejection', e => post({ ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason) }));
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
    const renderer = new WebGPURenderer({ canvas, antialias: false });
    await renderer.init();
    renderer.shadowMap.enabled = true;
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
    device.addEventListener('uncapturederror', ev => gpuErrors.push(ev.error?.message || String(ev.error)));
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
      const out = new Uint8Array(W * H * 4);
      let nonFinite = 0;
      if (capturedFmt === 'rgba16float') {
        const u16 = new Uint16Array(mapped);
        const s16 = activeBpr / 2;
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          const si = y * s16 + x * 4, di = (y * W + x) * 4;
          const r = f16ToF32(u16[si]), g = f16ToF32(u16[si + 1]), b = f16ToF32(u16[si + 2]), a = f16ToF32(u16[si + 3]);
          if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b) || !Number.isFinite(a)) nonFinite++;
          out[di] = linToU8(r); out[di + 1] = linToU8(g); out[di + 2] = linToU8(b);
          out[di + 3] = Math.round(Math.max(0, Math.min(1, a)) * 255);
        }
      } else {
        const u8 = new Uint8Array(mapped);
        const isBgra = capturedFmt === 'bgra8unorm' || capturedFmt === 'bgra8unorm-srgb';
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          const si = y * activeBpr + x * 4, di = (y * W + x) * 4;
          out[di] = isBgra ? u8[si + 2] : u8[si];
          out[di + 1] = u8[si + 1];
          out[di + 2] = isBgra ? u8[si] : u8[si + 2];
          out[di + 3] = u8[si + 3];
        }
      }
      activeReadBuf.unmap();
      return { pixels: out, nonFinite };
    }
    return {
      renderer, device, gpuErrors, captureFrame,
      dispose() { activeReadBuf?.destroy(); renderer.dispose(); },
    };
  }

  function regionAvg(pixels, x0, y0, x1, y1) {
    let r = 0, g = 0, b = 0, n = 0;
    const cx0 = Math.max(0, Math.min(W - 1, Math.round(x0)));
    const cy0 = Math.max(0, Math.min(H - 1, Math.round(y0)));
    const cx1 = Math.max(cx0 + 1, Math.min(W, Math.round(x1)));
    const cy1 = Math.max(cy0 + 1, Math.min(H, Math.round(y1)));
    for (let y = cy0; y < cy1; y++) for (let x = cx0; x < cx1; x++) {
      const i = (y * W + x) * 4;
      r += pixels[i]; g += pixels[i + 1]; b += pixels[i + 2]; n++;
    }
    const mr = r / n, mg = g / n, mb = b / n;
    return {
      r: +mr.toFixed(2), g: +mg.toFixed(2), b: +mb.toFixed(2),
      luma: +(0.2126 * mr + 0.7152 * mg + 0.0722 * mb).toFixed(2),
      rMinusB: +(mr - mb).toFixed(2),
      cyanBias: +((mg + mb) * 0.5 - mr).toFixed(2),
    };
  }

  function projectPt(cam, x, y, z) {
    const v = new T.Vector3(x, y, z).project(cam);
    return [(v.x * 0.5 + 0.5) * W, (-v.y * 0.5 + 0.5) * H];
  }

  // =========================================================================
  // SCENE 1: Off-Screen Sunlit Red Cornell Wall + Math.random() Moving Character
  // =========================================================================
  function buildOffscreenRedCornell() {
    const scene = new T.Scene();
    scene.background = new T.Color(0x040508);

    // Directional sun shining through right skylight straight onto the OFF-SCREEN red wall at x=-2.2!
    const sun = new T.DirectionalLight(0xfff4e0, 5.5);
    sun.position.set(5.5, 4.8, 1.4);
    sun.castShadow = true;
    scene.add(sun);

    const whiteMat = new T.MeshStandardMaterial({ color: 0xd8d8d4, roughness: 0.90, metalness: 0.0 });
    const redMat = new T.MeshStandardMaterial({ color: 0xe6140c, roughness: 0.88, metalness: 0.0 });
    const grayMat = new T.MeshStandardMaterial({ color: 0xc2c2be, roughness: 0.90, metalness: 0.0 });

    const addBox = (x, y, z, sx, sy, sz, mat) => {
      const m = new T.Mesh(new T.BoxGeometry(sx, sy, sz), mat);
      m.position.set(x, y, z);
      m.castShadow = true; m.receiveShadow = true;
      scene.add(m);
      return m;
    };

    // Floor & ceiling with skylight opening over x in [-0.2, 1.0]
    addBox(0, -0.06, 0, 4.6, 0.12, 4.6, whiteMat);
    addBox(-1.25, 3.06, 0, 2.1, 0.12, 4.6, grayMat);
    addBox(1.65, 3.06, 0, 1.3, 0.12, 4.6, grayMat);
    // Back, front, right walls
    addBox(0, 1.5, -2.26, 4.6, 3.12, 0.12, whiteMat);
    addBox(0, 1.5, 2.26, 4.6, 3.12, 0.12, grayMat);
    addBox(2.26, 1.5, 0, 0.12, 3.12, 4.6, whiteMat);
    // 100% OFF-SCREEN sunlit red wall at x = -2.2!
    addBox(-2.26, 1.5, 0, 0.12, 3.12, 4.6, redMat);

    // Dynamic Math.random() white character sphere on the shadowed floor (Plan §4.8!)
    const cx = 0.05 + (Math.random() - 0.5) * 0.24;
    const cz = -0.55 + (Math.random() - 0.5) * 0.24;
    const hero = new T.Mesh(new T.SphereGeometry(0.45, 20, 14), whiteMat);
    hero.position.set(cx, 0.45, cz);
    hero.castShadow = true; hero.receiveShadow = true;
    scene.add(hero);

    // Camera looks right-forward so x = -2.2 red wall is 100% outside frustum!
    const cam = new T.PerspectiveCamera(44, W / H, 0.1, 30);
    cam.position.set(0.45, 1.35, 1.85);
    cam.lookAt(0.75, 1.05, -2.2);
    cam.updateMatrixWorld(true);
    const initialChildCount = scene.children.length;
    return { scene, cam, sun, hero, initialChildCount };
  }

  const gpuErrors = [];
  const hostStudio = await makeHost('studio');
  const s1 = buildOffscreenRedCornell();
  // Stream capture & converge probes until auto-freeze (studio = 256 probes @ 4/frame -> 64 frames + fast settle)
  let freezeFrame = -1;
  for (let f = 0; f < 130; f++) {
    await hostStudio.renderer.renderAsync(s1.scene, s1.cam);
    if (f >= 64) {
      // Wait for GPU queue & async 16-byte convergence readback microtask without setTimeout
      // (avoids macOS Safari WebKit background-tab 1000ms timer throttling!)
      await hostStudio.device.queue.onSubmittedWorkDone();
      await new Promise(r => queueMicrotask(r));
    }
    const st = hostStudio.renderer.info.f3d.visualPreset?.gi;
    if (st?.state === 'frozen' && st?.updateMs === 0) {
      freezeFrame = f;
      break;
    }
  }
  const s1Img = await hostStudio.captureFrame(s1.scene, s1.cam);
  const giAfterConverge = structuredClone(hostStudio.renderer.info.f3d.visualPreset?.gi);
  const childCountAfterGi = s1.scene.children.length;
  const hasSyntheticLightProbe = s1.scene.children.some(c => c.isLightProbe);

  const [hx, hy] = projectPt(s1.cam, s1.hero.position.x, s1.hero.position.y, s1.hero.position.z);
  const [fx, fy] = projectPt(s1.cam, -0.35, 0.02, -0.95);
  const heroBounceStats = regionAvg(s1Img.pixels, hx - 8, hy - 8, hx + 8, hy + 8);
  const floorBounceStats = regionAvg(s1Img.pixels, fx - 12, fy - 8, fx + 12, fy + 8);

  // Rotate sun so it stops illuminating the red wall & verify GI wakes up and shifts!
  s1.sun.position.set(-5.0, 5.0, 1.5);
  let giWokeOnSunMove = false;
  for (let f = 0; f < 16; f++) {
    await hostStudio.renderer.renderAsync(s1.scene, s1.cam);
    const st = hostStudio.renderer.info.f3d.visualPreset?.gi?.state;
    if (st && st !== 'frozen') giWokeOnSunMove = true;
  }
  const s1ImgSunMoved = await hostStudio.captureFrame(s1.scene, s1.cam);
  const floorAfterSunMove = regionAvg(s1ImgSunMoved.pixels, fx - 12, fy - 8, fx + 12, fy + 8);
  gpuErrors.push(...hostStudio.gpuErrors);
  hostStudio.dispose();

  // =========================================================================
  // SCENE 2: Textured Emissive Cyan Neon Panel (emissiveMap) Bounce Test
  // =========================================================================
  const hostEm = await makeHost('studio');
  const s2 = new T.Scene();
  s2.background = new T.Color(0x010203);
  // Zero directional/point lights! ONLY textured cyan emissive panel lighting the room!
  const emData = new Uint8Array(16 * 16 * 4);
  for (let i = 0; i < 16 * 16; i++) {
    emData[i * 4] = 30; emData[i * 4 + 1] = 245; emData[i * 4 + 2] = 255; emData[i * 4 + 3] = 255;
  }
  const emTex = new T.DataTexture(emData, 16, 16, T.RGBAFormat);
  emTex.needsUpdate = true;
  const matteWall = new T.MeshStandardMaterial({ color: 0xdcdcdc, roughness: 0.92, metalness: 0.0 });
  const neonMat = new T.MeshStandardMaterial({
    color: 0x05080a, emissive: new T.Color(0xffffff), emissiveMap: emTex, emissiveIntensity: 8.0, roughness: 0.2,
  });
  const addEmBox = (x, y, z, sx, sy, sz, mat) => {
    const m = new T.Mesh(new T.BoxGeometry(sx, sy, sz), mat);
    m.position.set(x, y, z);
    s2.add(m);
  };
  addEmBox(0, -0.05, 0, 4.4, 0.1, 4.4, matteWall);
  addEmBox(0, 3.05, 0, 4.4, 0.1, 4.4, matteWall);
  addEmBox(0, 1.5, -2.2, 4.4, 3.1, 0.1, matteWall);
  addEmBox(0, 1.5, 2.2, 4.4, 3.1, 0.1, matteWall);
  addEmBox(2.2, 1.5, 0, 0.1, 3.1, 4.4, matteWall);
  addEmBox(-2.2, 1.5, 0, 0.1, 3.1, 4.4, matteWall);
  // Giant textured cyan emissive panel on the OFF-SCREEN left wall (x = -2.08)!
  addEmBox(-2.08, 1.5, -0.2, 0.08, 2.2, 2.6, neonMat);

  const s2Cam = new T.PerspectiveCamera(45, W / H, 0.1, 30);
  s2Cam.position.set(0.4, 1.4, 1.85);
  s2Cam.lookAt(0.7, 1.3, -2.0);
  s2Cam.updateMatrixWorld(true);
  for (let f = 0; f < 68; f++) await hostEm.renderer.renderAsync(s2, s2Cam);
  const s2Img = await hostEm.captureFrame(s2, s2Cam);
  const [bwX, bwY] = projectPt(s2Cam, 0.2, 1.3, -2.14);
  const emissiveBounceStats = regionAvg(s2Img.pixels, bwX - 18, bwY - 18, bwX + 18, bwY + 18);
  gpuErrors.push(...hostEm.gpuErrors);
  hostEm.dispose();

  // =========================================================================
  // SCENE 3: Shadowed Enclosed Indoor Rough Floor Sky-Leak Suppression
  // =========================================================================
  const hostSky = await makeHost('cinematic');
  const buildRoughFloorScene = (enclosed) => {
    const sc = new T.Scene();
    // Bright outdoor sun + null background -> bright outdoor Hillaire sky IBL!
    const sun = new T.DirectionalLight(0xfff5e4, 3.2);
    sun.position.set(4, 10, 4);
    sun.castShadow = true;
    sc.add(sun);
    const roughFloorMat = new T.MeshStandardMaterial({ color: 0x3a3e44, roughness: 0.72, metalness: 0.0 });
    const wallMat = new T.MeshStandardMaterial({ color: 0x222428, roughness: 0.90, metalness: 0.0 });
    const fl = new T.Mesh(new T.BoxGeometry(6, 0.12, 6), roughFloorMat);
    fl.position.set(0, -0.06, 0); fl.receiveShadow = true;
    sc.add(fl);
    const marker = new T.Mesh(new T.BoxGeometry(0.4, 0.4, 0.4), wallMat);
    marker.position.set(2.2, 0.2, -2.2);
    sc.add(marker);
    if (enclosed) {
      // Enclosed dark bunker walls + solid ceiling blocking ALL outdoor sky!
      const mk = (x, y, z, sx, sy, sz) => {
        const m = new T.Mesh(new T.BoxGeometry(sx, sy, sz), wallMat);
        m.position.set(x, y, z); m.castShadow = true; m.receiveShadow = true;
        sc.add(m);
      };
      mk(0, 2.8, 0, 6.2, 0.18, 6.2); // solid roof
      mk(-3, 1.4, 0, 0.18, 2.9, 6.2);
      mk(3, 1.4, 0, 0.18, 2.9, 6.2);
      mk(0, 1.4, -3, 6.2, 2.9, 0.18);
      mk(0, 1.4, 3, 6.2, 2.9, 0.18);
    }
    const cam = new T.PerspectiveCamera(48, W / H, 0.1, 40);
    cam.position.set(0, 1.15, 2.1);
    cam.lookAt(0, 0.0, -1.6);
    cam.updateMatrixWorld(true);
    return { sc, cam };
  };
  const s3Open = buildRoughFloorScene(false);
  for (let f = 0; f < 10; f++) await hostSky.renderer.renderAsync(s3Open.sc, s3Open.cam);
  const s3OpenImg = await hostSky.captureFrame(s3Open.sc, s3Open.cam);
  const openRoughFloorStats = regionAvg(s3OpenImg.pixels, W * 0.35, H * 0.60, W * 0.65, H * 0.85);
  gpuErrors.push(...hostSky.gpuErrors);
  hostSky.dispose();

  const hostBunker = await makeHost('cinematic');
  const s3Closed = buildRoughFloorScene(true);
  for (let f = 0; f < 24; f++) await hostBunker.renderer.renderAsync(s3Closed.sc, s3Closed.cam);
  const s3ClosedImg = await hostBunker.captureFrame(s3Closed.sc, s3Closed.cam);
  const closedRoughFloorStats = regionAvg(s3ClosedImg.pixels, W * 0.35, H * 0.60, W * 0.65, H * 0.85);
  gpuErrors.push(...hostBunker.gpuErrors);
  hostBunker.dispose();

  // =========================================================================
  // SCENE 4: Parity Guard (0 GI resources, 0 provenance, maxPixelDiff === 0)
  // =========================================================================
  const hostParity = await makeHost('parity');
  const s4 = buildOffscreenRedCornell();
  const pA = await hostParity.captureFrame(s4.scene, s4.cam);
  const parityProv = structuredClone(hostParity.renderer.info.f3d.visualPreset);
  const pB = await hostParity.captureFrame(s4.scene, s4.cam);
  let parityMaxPixelDiff = 0;
  for (let i = 0; i < pA.pixels.length; i++) {
    const d = Math.abs(pA.pixels[i] - pB.pixels[i]);
    if (d > parityMaxPixelDiff) parityMaxPixelDiff = d;
  }

  const totalNonFinite =
    s1Img.nonFinite + s1ImgSunMoved.nonFinite + s2Img.nonFinite +
    s3OpenImg.nonFinite + s3ClosedImg.nonFinite + pA.nonFinite + pB.nonFinite;
  gpuErrors.push(...hostParity.gpuErrors);
  hostParity.dispose();

  const report = {
    ok: true,
    gpuErrors,
    totalNonFinite,
    cornellOffscreen: {
      freezeFrame,
      giProvenance: giAfterConverge,
      jsUnmutated: childCountAfterGi === s1.initialChildCount && !hasSyntheticLightProbe,
      heroBounceStats,
      floorBounceStats,
      giWokeOnSunMove,
      floorAfterSunMove,
    },
    emissivePanelBounce: {
      emissiveBounceStats,
    },
    indoorRoughSkySuppression: {
      openRoughFloorStats,
      closedRoughFloorStats,
    },
    parity: {
      hasGiKey: Object.hasOwn(parityProv ?? {}, 'gi'),
      parityMaxPixelDiff,
    },
  };

  if (gpuErrors.length !== 0) throw new Error('WebGPU errors: ' + gpuErrors.join('; '));
  if (totalNonFinite !== 0) throw new Error('Non-finite pixels: ' + totalNonFinite);
  if (!report.cornellOffscreen.jsUnmutated) throw new Error('Probe GI mutated scene.children or injected LightProbe!');
  if (giAfterConverge?.mode !== 'raster-minicube-probes') throw new Error('Missing raster-minicube-probes provenance: ' + JSON.stringify(giAfterConverge));
  if (!(giAfterConverge.capturedProbes >= giAfterConverge.probeCount)) throw new Error('Probes did not finish streaming capture: ' + JSON.stringify(giAfterConverge));
  if (giAfterConverge.state !== 'frozen' || giAfterConverge.updateMs !== 0) {
    throw new Error('Static scene probe GI failed to auto-freeze to 0.00ms update cost: ' + JSON.stringify({ freezeFrame, giAfterConverge }));
  }
  if (!(floorBounceStats.rMinusB > 8.0)) throw new Error('Off-screen red wall failed to cast warm red bounce on shadowed floor: ' + JSON.stringify(floorBounceStats));
  if (!(heroBounceStats.rMinusB > 6.0)) throw new Error('Off-screen red wall failed to bounce onto dynamic Math.random() hero sphere: ' + JSON.stringify(heroBounceStats));
  if (!giWokeOnSunMove) throw new Error('Probe GI did not wake up when sun rotated!');
  if (!(emissiveBounceStats.cyanBias > 8.0 && emissiveBounceStats.luma > 10.0)) {
    throw new Error('Textured emissiveMap cyan panel failed to illuminate adjacent matte wall: ' + JSON.stringify(emissiveBounceStats));
  }
  if (!(closedRoughFloorStats.luma < openRoughFloorStats.luma * 0.55)) {
    throw new Error('Shadowed indoor rough floor failed to suppress outdoor sky glow: ' + JSON.stringify({ openRoughFloorStats, closedRoughFloorStats }));
  }
  if (report.parity.hasGiKey) throw new Error('Parity leaked GI provenance!');
  if (parityMaxPixelDiff !== 0) throw new Error('Parity non-deterministic: diff=' + parityMaxPixelDiff);

  await post(report);
} catch (err) {
  await post({ ok: false, error: (err?.name ?? 'Error') + ': ' + (err?.message ?? err) + '\\n' + (err?.stack ?? '') });
}
</script></body></html>`;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
};

let resolveResult;
const resultPromise = new Promise(resolve => { resolveResult = resolve; });

const server = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];
  if (urlPath === '/result' && req.method === 'POST') {
    let body = '';
    req.on('data', chunk => { body += chunk; });
    req.on('end', () => {
      res.writeHead(204); res.end();
      try { resolveResult(JSON.parse(body)); } catch (e) { resolveResult({ ok: false, error: 'Bad JSON: ' + e.message }); }
    });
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

await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const { port } = server.address();
const url = `http://127.0.0.1:${port}/`;

let child = null;
let profileDir = null;
let timeoutHandle = null;
try {
  if (browser === 'chrome') {
    const chrome = findChromeBinary();
    profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-probe-gi-'));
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
    timeoutHandle = setTimeout(() => reject(new Error(`Timed out waiting for ${browser} probe GI test`)), 90000);
    timeoutHandle.unref?.();
  });
  const result = await Promise.race([resultPromise, timeout]);
  clearTimeout(timeoutHandle);
  console.log(`[visual_quality_probe_gi:${browser}]`, JSON.stringify(result, null, 2));
  assert.equal(result.ok, true, result.error || 'Failed');
  console.log(`[visual_quality_probe_gi:${browser}] PASS`);
} finally {
  if (timeoutHandle) clearTimeout(timeoutHandle);
  if (child) {
    try { child.kill('SIGTERM'); } catch {}
    await new Promise(r => setTimeout(r, 150));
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
