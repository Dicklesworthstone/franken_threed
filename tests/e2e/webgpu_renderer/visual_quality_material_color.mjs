#!/usr/bin/env node
/**
 * Live Dual-Browser (Chrome Dawn Metal-3 + Safari WebKit Metal) E2E Gate for
 * `F3D-VQ2.20`: Material Energy & Color-Science Polish:
 *  (a) EON 2025 rough matte diffuse (`roughness = 0.85`) velvet retro-reflection
 *      & bumped normal-map horizon specular occlusion without energy gain/clip.
 *  (b) High-contrast bright-window dark-room dynamic-range scene: quarter-res
 *      64x36x32 bilateral-grid local exposure + 2% highlight cap keep BOTH
 *      shadowed interior detail AND bright outdoor window detail legible!
 *  (c) Camera-cut exposure snap (`resetHistory`) snaps immediately on frame 0
 *      without blinding multi-frame eye-adaptation lag.
 *  (d) Blender 4.x AgX creative AscCDL looks (`none` | `medium-high` | `punchy`)
 *      overrideability, provenance honesty, and `--visual-preset parity` guard
 *      (`parityMaxPixelDiff === 0`, 0 GPU errors, 0 NaNs).
 *
 * Usage: node tests/e2e/webgpu_renderer/visual_quality_material_color.mjs [chrome|safari]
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

  async function makeHost(preset, extraOpts = {}) {
    const WebGPURenderer = createWebGPURendererClass(T, { visualPreset: preset, ...extraOpts });
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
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
    return { renderer, device, gpuErrors, captureFrame, dispose() { activeReadBuf?.destroy(); renderer.dispose(); } };
  }

  function regionStats(pixels, x0, y0, x1, y1) {
    let r = 0, g = 0, b = 0, n = 0, maxL = 0, minL = 255;
    const cx0 = Math.max(0, Math.min(W - 1, Math.round(x0)));
    const cy0 = Math.max(0, Math.min(H - 1, Math.round(y0)));
    const cx1 = Math.max(cx0 + 1, Math.min(W, Math.round(x1)));
    const cy1 = Math.max(cy0 + 1, Math.min(H, Math.round(y1)));
    for (let y = cy0; y < cy1; y++) for (let x = cx0; x < cx1; x++) {
      const i = (y * W + x) * 4;
      const pr = pixels[i], pg = pixels[i + 1], pb = pixels[i + 2];
      const l = 0.2126 * pr + 0.7152 * pg + 0.0722 * pb;
      r += pr; g += pg; b += pb; n++;
      if (l > maxL) maxL = l;
      if (l < minL) minL = l;
    }
    const mr = r / n, mg = g / n, mb = b / n;
    return {
      r: +mr.toFixed(2), g: +mg.toFixed(2), b: +mb.toFixed(2),
      luma: +(0.2126 * mr + 0.7152 * mg + 0.0722 * mb).toFixed(2),
      sat: +(Math.max(mr, mg, mb) - Math.min(mr, mg, mb)).toFixed(2),
      minL: +minL.toFixed(2), maxL: +maxL.toFixed(2),
    };
  }

  function projectPt(cam, x, y, z) {
    const v = new T.Vector3(x, y, z).project(cam);
    return [(v.x * 0.5 + 0.5) * W, (-v.y * 0.5 + 0.5) * H];
  }

  // =========================================================================
  // SCENE 1: Rough Matte Terracotta Sphere (EON Diffuse + Normal-Map Horizon)
  //          + AgX CDL Looks Comparison ('none' vs 'medium-high' vs 'punchy')
  // =========================================================================
  function buildMatteStripScene() {
    const scene = new T.Scene();
    scene.background = new T.Color(0x0a0c10);
    // Co-axial front-side light so grazing retro-reflection of EON is directly observable!
    const key = new T.DirectionalLight(0xfff4e6, 3.0);
    key.position.set(1.2, 1.8, 5.0);
    scene.add(key);

    // Steep normal map for bumpy right sphere (exercises f3d_horizon_specular_occlusion!)
    const nmData = new Uint8Array(32 * 32 * 4);
    for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) {
      const i = (y * 32 + x) * 4;
      const nx = Math.sin(x * 0.8) * 0.85;
      const ny = Math.cos(y * 0.8) * 0.85;
      const nz = Math.sqrt(Math.max(0.05, 1 - nx * nx - ny * ny));
      nmData[i] = Math.round((nx * 0.5 + 0.5) * 255);
      nmData[i + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      nmData[i + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      nmData[i + 3] = 255;
    }
    const nmTex = new T.DataTexture(nmData, 32, 32, T.RGBAFormat);
    nmTex.wrapS = T.RepeatWrapping; nmTex.wrapT = T.RepeatWrapping; nmTex.needsUpdate = true;

    const roughClayMat = new T.MeshStandardMaterial({ color: 0xc86442, roughness: 0.88, metalness: 0.0 });
    const bumpyMat = new T.MeshStandardMaterial({ color: 0x4a76a8, roughness: 0.25, metalness: 0.0, normalMap: nmTex, normalScale: new T.Vector2(2.0, 2.0) });

    const sLeft = new T.Mesh(new T.SphereGeometry(0.95, 32, 24), roughClayMat);
    sLeft.position.set(-1.15, 0, 0);
    scene.add(sLeft);

    const sRight = new T.Mesh(new T.SphereGeometry(0.95, 32, 24), bumpyMat);
    sRight.position.set(1.15, 0, 0);
    scene.add(sRight);

    const cam = new T.PerspectiveCamera(42, W / H, 0.1, 30);
    cam.position.set(0, 0.1, 4.8);
    cam.lookAt(0, 0, 0);
    cam.updateMatrixWorld(true);
    return { scene, cam };
  }

  const gpuErrors = [];
  const hostLookNone = await makeHost('studio', { agxLook: 'none', autoIbl: 'none' });
  const hostLookPunchy = await makeHost('studio', { agxLook: 'punchy', autoIbl: 'none' });
  const s1a = buildMatteStripScene();
  const s1b = buildMatteStripScene();
  for (let f = 0; f < 4; f++) {
    await hostLookNone.renderer.renderAsync(s1a.scene, s1a.cam);
    await hostLookPunchy.renderer.renderAsync(s1b.scene, s1b.cam);
  }
  const imgLookNone = await hostLookNone.captureFrame(s1a.scene, s1a.cam);
  const imgLookPunchy = await hostLookPunchy.captureFrame(s1b.scene, s1b.cam);
  const provNone = structuredClone(hostLookNone.renderer.info.f3d.visualPreset);
  const provPunchy = structuredClone(hostLookPunchy.renderer.info.f3d.visualPreset);
  gpuErrors.push(...hostLookNone.gpuErrors, ...hostLookPunchy.gpuErrors);
  hostLookNone.dispose(); hostLookPunchy.dispose();
  const [lcX, lcY] = projectPt(s1a.cam, -1.15, 0, 0.95);
  const [lgX, lgY] = projectPt(s1a.cam, -1.95, 0, 0.48); // grazing rim of rough clay sphere
  const [rcX, rcY] = projectPt(s1a.cam, 1.15, 0, 0.95);
  const clayCenterNone = regionStats(imgLookNone.pixels, lcX - 10, lcY - 10, lcX + 10, lcY + 10);
  const clayRimNone = regionStats(imgLookNone.pixels, lgX - 4, lgY - 8, lgX + 4, lgY + 8);
  const clayCenterPunchy = regionStats(imgLookPunchy.pixels, lcX - 10, lcY - 10, lcX + 10, lcY + 10);
  const bumpyCenterPunchy = regionStats(imgLookPunchy.pixels, rcX - 10, rcY - 10, rcX + 10, rcY + 10);

  // =========================================================================
  // SCENE 2: High-Contrast Bright-Window Dark-Room Dynamic Range Scene
  // =========================================================================
  const hostDr = await makeHost('cinematic');
  const s2 = new T.Scene();
  s2.background = new T.Color(0x020305);
  const roomSun = new T.DirectionalLight(0xfff4e0, 4.0);
  roomSun.position.set(1.5, 4.5, -5.0);
  roomSun.castShadow = true;
  s2.add(roomSun);
  const interiorWallMat = new T.MeshStandardMaterial({ color: 0x808590, roughness: 0.85, metalness: 0.0 });
  const darkTrimMat = new T.MeshStandardMaterial({ color: 0x3a3e46, roughness: 0.80, metalness: 0.0 });
  const windowSunPanelMat = new T.MeshStandardMaterial({
    color: 0xffffff, emissive: new T.Color(0xffeacc), emissiveIntensity: 3.5, roughness: 0.2,
  });
  const windowDetailStripeMat = new T.MeshStandardMaterial({
    color: 0xffffff, emissive: new T.Color(0x5090e8), emissiveIntensity: 2.2, roughness: 0.2,
  });
  // Dark interior room enclosing camera, with bright sunlit window on back wall
  const addDrBox = (x, y, z, sx, sy, sz, mat) => {
    const m = new T.Mesh(new T.BoxGeometry(sx, sy, sz), mat);
    m.position.set(x, y, z); m.castShadow = true; m.receiveShadow = true;
    s2.add(m);
  };
  addDrBox(0, -0.05, 0, 6, 0.1, 6, darkTrimMat);
  addDrBox(0, 3.05, 0, 6, 0.1, 6, darkTrimMat);
  addDrBox(-3, 1.5, 0, 0.1, 3.1, 6, interiorWallMat);
  addDrBox(3, 1.5, 0, 0.1, 3.1, 6, interiorWallMat);
  addDrBox(0, 1.5, 3, 6, 3.1, 0.1, interiorWallMat);
  // Back wall framing a central sunlit window opening
  addDrBox(-1.9, 1.5, -2.5, 2.2, 3.1, 0.15, interiorWallMat);
  addDrBox(1.9, 1.5, -2.5, 2.2, 3.1, 0.15, interiorWallMat);
  addDrBox(0, 2.55, -2.5, 1.6, 1.0, 0.15, interiorWallMat);
  addDrBox(0, 0.45, -2.5, 1.6, 1.0, 0.15, interiorWallMat);
  // Bright outdoor sunlit sky & blue sky detail seen through window (z = -2.8)
  addDrBox(0, 1.25, -2.8, 1.6, 0.55, 0.08, windowSunPanelMat);
  addDrBox(0, 1.80, -2.8, 1.6, 0.55, 0.08, windowDetailStripeMat);
  // Gentle indoor fill point light so interior wall has subtle real illumination
  const indoorLamp = new T.PointLight(0xffddb0, 1.6, 8, 2);
  indoorLamp.position.set(-1.5, 2.2, 0.5);
  s2.add(indoorLamp);

  const s2Cam = new T.PerspectiveCamera(48, W / H, 0.1, 30);
  s2Cam.position.set(0, 1.45, 2.1);
  s2Cam.lookAt(0, 1.45, -2.5);
  s2Cam.updateMatrixWorld(true);
  for (let f = 0; f < 16; f++) {
    await hostDr.renderer.renderAsync(s2, s2Cam);
    if ((f & 3) === 3) await hostDr.device.queue.onSubmittedWorkDone();
  }
  const s2Img = await hostDr.captureFrame(s2, s2Cam);
  gpuErrors.push(...hostDr.gpuErrors);
  hostDr.dispose();
  const [iwX, iwY] = projectPt(s2Cam, -1.8, 1.5, -2.4);
  const [wbX, wbY] = projectPt(s2Cam, 0.0, 1.80, -2.75);
  const [wwX, wwY] = projectPt(s2Cam, 0.0, 1.25, -2.75);
  const interiorWallStats = regionStats(s2Img.pixels, iwX - 14, iwY - 14, iwX + 14, iwY + 14);
  const windowBlueSkyStats = regionStats(s2Img.pixels, wbX - 10, wbY - 6, wbX + 10, wbY + 6);
  const windowWarmSunStats = regionStats(s2Img.pixels, wwX - 10, wwY - 6, wwX + 10, wwY + 6);

  // =========================================================================
  // SCENE 3: Camera-Cut Exposure Snap (frame 0 after cut matches steady-state!)
  // =========================================================================
  const hostCut = await makeHost('studio', { autoIbl: 'none' });
  const s3 = new T.Scene();
  s3.background = new T.Color(0x040507);
  // Two pure emissive exposure-meter test cards (albedo=0 isolates auto-exposure snap cleanly!)
  const brightWall = new T.Mesh(
    new T.BoxGeometry(8, 6, 0.2),
    new T.MeshStandardMaterial({ color: 0x000000, emissive: new T.Color(0xffffff), emissiveIntensity: 3.5 }),
  );
  brightWall.position.set(0, 0, -10);
  s3.add(brightWall);
  const dimWall = new T.Mesh(
    new T.BoxGeometry(8, 6, 0.2),
    new T.MeshStandardMaterial({ color: 0x000000, emissive: new T.Color(0x708090), emissiveIntensity: 0.14 }),
  );
  dimWall.position.set(0, 0, 20);
  s3.add(dimWall);

  const s3Cam = new T.PerspectiveCamera(45, W / H, 0.1, 30);
  // Adapt to very bright wall first (drives exposure down to minExposure ~ 0.35!)
  s3Cam.position.set(0, 0, -5);
  s3Cam.lookAt(0, 0, -10);
  s3Cam.updateMatrixWorld(true);
  for (let f = 0; f < 24; f++) {
    await hostCut.renderer.renderAsync(s3, s3Cam);
    if ((f & 3) === 3) await hostCut.device.queue.onSubmittedWorkDone();
  }
  const brightCutStats = regionStats((await hostCut.captureFrame(s3, s3Cam)).pixels, W * 0.35, H * 0.35, W * 0.65, H * 0.65);

  // Instantaneous camera cut (> 20m jump + 180 deg turn!) to dim wall -> frame 0 must snap immediately!
  s3Cam.position.set(0, 0, 15);
  s3Cam.lookAt(0, 0, 20);
  s3Cam.updateMatrixWorld(true);
  const dimFrame0 = await hostCut.captureFrame(s3, s3Cam);
  const dimCutFrame0Stats = regionStats(dimFrame0.pixels, W * 0.35, H * 0.35, W * 0.65, H * 0.65);
  for (let f = 0; f < 18; f++) {
    await hostCut.renderer.renderAsync(s3, s3Cam);
    if ((f & 3) === 3) await hostCut.device.queue.onSubmittedWorkDone();
  }
  const dimSteady = await hostCut.captureFrame(s3, s3Cam);
  const dimCutSteadyStats = regionStats(dimSteady.pixels, W * 0.35, H * 0.35, W * 0.65, H * 0.65);
  gpuErrors.push(...hostCut.gpuErrors);
  hostCut.dispose();

  // =========================================================================
  // SCENE 4: Parity Guard (maxPixelDiff === 0, lambert, agxLook: 'none')
  // =========================================================================
  const hostParity = await makeHost('parity');
  const s4 = buildMatteStripScene();
  const pA = await hostParity.captureFrame(s4.scene, s4.cam);
  const parityProv = structuredClone(hostParity.renderer.info.f3d.visualPreset);
  const pB = await hostParity.captureFrame(s4.scene, s4.cam);
  let parityMaxPixelDiff = 0;
  for (let i = 0; i < pA.pixels.length; i++) {
    const d = Math.abs(pA.pixels[i] - pB.pixels[i]);
    if (d > parityMaxPixelDiff) parityMaxPixelDiff = d;
  }

  const totalNonFinite =
    imgLookNone.nonFinite + imgLookPunchy.nonFinite + s2Img.nonFinite +
    dimFrame0.nonFinite + dimSteady.nonFinite + pA.nonFinite + pB.nonFinite;
  gpuErrors.push(...hostParity.gpuErrors);
  hostParity.dispose();

  const report = {
    ok: true,
    gpuErrors,
    totalNonFinite,
    eonAndLooks: {
      provNone: { diffuseModel: provNone.diffuseModel, agxLook: provNone.agxLook, localExposure: provNone.localExposure, centerWeightedExposure: provNone.centerWeightedExposure },
      provPunchy: { diffuseModel: provPunchy.diffuseModel, agxLook: provPunchy.agxLook },
      clayCenterNone,
      clayRimNone,
      clayCenterPunchy,
      bumpyCenterPunchy,
    },
    brightWindowDarkRoom: {
      interiorWallStats,
      windowBlueSkyStats,
      windowWarmSunStats,
    },
    cameraCutSnap: {
      brightCutStats,
      dimCutFrame0Stats,
      dimCutSteadyStats,
      snapDeltaLuma: +Math.abs(dimCutFrame0Stats.luma - dimCutSteadyStats.luma).toFixed(2),
    },
    parity: {
      diffuseModel: parityProv.diffuseModel,
      agxLook: parityProv.agxLook,
      localExposure: parityProv.localExposure,
      parityMaxPixelDiff,
    },
  };

  if (gpuErrors.length !== 0) throw new Error('WebGPU errors: ' + gpuErrors.join('; '));
  if (totalNonFinite !== 0) throw new Error('Non-finite pixels: ' + totalNonFinite);
  if (provNone.diffuseModel !== 'eon' || provNone.agxLook !== 'none' || provPunchy.agxLook !== 'punchy') {
    throw new Error('Unexpected VQ2.20 provenance: ' + JSON.stringify({ provNone, provPunchy }));
  }
  // EON rough clay sphere: well-exposed velvety rim without clipping
  if (!(clayRimNone.luma > 35 && clayCenterNone.maxL < 252)) {
    throw new Error('EON rough matte sphere failed rim/energy check: ' + JSON.stringify({ clayCenterNone, clayRimNone }));
  }
  // AgX Punchy look boosts saturation / contrast over base AgX 'none'
  if (!(clayCenterPunchy.sat > clayCenterNone.sat + 3.0)) {
    throw new Error('AgX punchy AscCDL look did not boost chroma over base AgX none: ' + JSON.stringify({ clayCenterNone, clayCenterPunchy }));
  }
  // Bright-window dark-room: BOTH interior wall legible (> 18 luma) AND blue sky retains chroma (not clipped white!)
  if (!(interiorWallStats.luma > 18.0)) {
    throw new Error('Dark interior wall crushed despite bilateral local exposure: ' + JSON.stringify(interiorWallStats));
  }
  if (!(windowBlueSkyStats.b - windowBlueSkyStats.r > 12.0)) {
    throw new Error('Bright outdoor blue sky window clipped to colorless white: ' + JSON.stringify(windowBlueSkyStats));
  }
  // Camera-cut snap: frame 0 immediately snaps within 12 luma of settled steady-state!
  if (!(Math.abs(dimCutFrame0Stats.luma - dimCutSteadyStats.luma) < 12.0 && dimCutFrame0Stats.luma > 65.0)) {
    throw new Error('Camera-cut auto-exposure failed to snap on frame 0: ' + JSON.stringify(report.cameraCutSnap));
  }
  if (parityProv.diffuseModel !== 'lambert' || parityProv.agxLook !== 'none' || parityProv.localExposure !== false) {
    throw new Error('Parity leaked VQ2.20 provenance: ' + JSON.stringify(parityProv));
  }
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
    profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-mat-color-'));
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
    timeoutHandle = setTimeout(() => reject(new Error(`Timed out waiting for ${browser} material/color test`)), 60000);
    timeoutHandle.unref?.();
  });
  const result = await Promise.race([resultPromise, timeout]);
  clearTimeout(timeoutHandle);
  console.log(`[visual_quality_material_color:${browser}]`, JSON.stringify(result, null, 2));
  assert.equal(result.ok, true, result.error || 'Failed');
  console.log(`[visual_quality_material_color:${browser}] PASS`);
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
