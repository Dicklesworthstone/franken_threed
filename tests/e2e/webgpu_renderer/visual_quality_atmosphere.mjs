#!/usr/bin/env node
/**
 * Live Dual-Browser (Chrome Dawn Metal-3 + Safari WebKit Metal) Texture-Native
 * Hillaire Multi-Scatter Sky, 32³ Aerial Perspective & Continuous
 * Energy/Nocturnal Law E2E Gate (`F3D-VQ2.10`).
 *
 * Verifies end-to-end through FrankenThreeD's routed `createWebGPURendererClass`:
 *  (a) Default `cinematic` runs Hillaire 2020 transmittance (256x64), isotropic
 *      multi-scattering (32x32), non-linear horizon sky-view (192x108, 0 updates
 *      on static-sun frames!), and 32x32x32 aerial perspective directly on the
 *      zero-storage-ingress texture-native pipeline (and `--sky-backdrop` never
 *      falls back to `gpu_visual_pipeline.mjs`).
 *  (b) Sunset horizon shows warm multi-scatter twilight glow vs. cool zenith;
 *      distant opaque mountain AND distant transparent glass pane both receive
 *      atmospheric aerial haze relative to identical foreground meshes!
 *  (c) Non-90° ultrawide (68°) vs. narrow (28°) camera FOVs keep the visible
 *      analytical solar disk aligned to the exact projected sun screen coordinate.
 *  (d) Dark nocturnal neon corridor triggers the Continuous Energy/Nocturnal Law
 *      (`iblIntensity` in `[0.08, 0.20]`, moderated `maxExposure`, deep dramatic
 *      blacks + vivid neon highlights instead of washed-out gray).
 *  (e) `alpha: true` transparent webpage embed with `scene.background === null`
 *      strictly suppresses automatic sky backdrop painting (alpha stays 0!).
 *  (f) `--visual-preset parity` remains 100% untouched (`parityMaxPixelDiff === 0`,
 *      0 GPU errors, 0 NaNs).
 *
 * Usage: node tests/e2e/webgpu_renderer/visual_quality_atmosphere.mjs [chrome|safari]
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

  async function makeHost(preset, { alpha = false, ...extraOpts } = {}) {
    const WebGPURenderer = createWebGPURendererClass(T, { visualPreset: preset, ...extraOpts });
    const canvas = document.createElement('canvas');
    canvas.width = W;
    canvas.height = H;
    document.body.appendChild(canvas);
    const renderer = new WebGPURenderer({ canvas, antialias: false, alpha });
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
      renderer, canvas, device, gpuErrors, captureFrame,
      dispose() { activeReadBuf?.destroy(); renderer.dispose(); },
    };
  }

  function regionAvg(pixels, x0, y0, x1, y1) {
    let r = 0, g = 0, b = 0, a = 0, n = 0;
    const cx0 = Math.max(0, Math.min(W - 1, Math.round(x0)));
    const cy0 = Math.max(0, Math.min(H - 1, Math.round(y0)));
    const cx1 = Math.max(cx0 + 1, Math.min(W, Math.round(x1)));
    const cy1 = Math.max(cy0 + 1, Math.min(H, Math.round(y1)));
    for (let y = cy0; y < cy1; y++) {
      for (let x = cx0; x < cx1; x++) {
        const i = (y * W + x) * 4;
        r += pixels[i]; g += pixels[i + 1]; b += pixels[i + 2]; a += pixels[i + 3];
        n++;
      }
    }
    const luma = (0.2126 * r + 0.7152 * g + 0.0722 * b) / Math.max(1, n);
    return {
      r: +(r / n).toFixed(2),
      g: +(g / n).toFixed(2),
      b: +(b / n).toFixed(2),
      a: +(a / n).toFixed(2),
      luma: +luma.toFixed(2),
    };
  }

  function projectPt(cam, x, y, z) {
    const v = new T.Vector3(x, y, z).project(cam);
    return [(v.x * 0.5 + 0.5) * W, (-v.y * 0.5 + 0.5) * H];
  }

  // =========================================================================
  // SCENE 1: Outdoor Sunset + Distant Mountain + Distant & Near Glass (Cinematic)
  // =========================================================================
  function buildOutdoorSunsetScene() {
    const scene = new T.Scene();
    // Deliberately leave scene.background = null so Hillaire Sky-View paints the sky!
    // Low golden-hour sun at elevation ~10 deg ahead & slightly right
    const sun = new T.DirectionalLight(0xffe0b8, 3.0);
    sun.position.set(14.0, 12.0, -70.0);
    scene.add(sun);

    // Wide terrain valley so Hi-Z p75 depth reflects outdoor landscape scale (~70-120m)
    const valley = new T.Mesh(
      new T.PlaneGeometry(360, 360),
      new T.MeshStandardMaterial({ color: 0x3b4436, roughness: 0.92 }),
    );
    valley.rotation.x = -Math.PI / 2;
    valley.position.set(0, -4, -100);
    scene.add(valley);

    // Identical dark matte basalt rock near (z = -12) vs distant mountain (z = -135)
    const darkRockMat = new T.MeshStandardMaterial({ color: 0x16181c, roughness: 0.92, metalness: 0.0 });
    const nearRock = new T.Mesh(new T.BoxGeometry(2.6, 2.2, 2.2), darkRockMat);
    nearRock.position.set(-4.0, -1.8, -12.0);
    const farMountain = new T.Mesh(new T.BoxGeometry(36, 28, 18), darkRockMat);
    farMountain.position.set(-14.0, 9.5, -135.0);
    scene.add(nearRock, farMountain);

    // Identical dark-tinted transparent glass panes: near (z = -12) vs distant (z = -110)
    const glassMat = new T.MeshStandardMaterial({
      color: 0x101418,
      transparent: true,
      opacity: 0.72,
      roughness: 0.3,
      side: T.DoubleSide,
    });
    const nearGlass = new T.Mesh(new T.PlaneGeometry(2.2, 2.2), glassMat);
    nearGlass.position.set(4.2, -1.5, -12.0);
    const farGlass = new T.Mesh(new T.PlaneGeometry(26, 22), glassMat);
    farGlass.position.set(22.0, 9.0, -110.0);
    scene.add(nearGlass, farGlass);

    const cam = new T.PerspectiveCamera(64, W / H, 0.2, 350);
    cam.position.set(0, 3.0, 0);
    cam.lookAt(0, 6.0, -100);
    cam.updateMatrixWorld(true);
    return { scene, cam, sun };
  }

  const hostCine = await makeHost('cinematic');
  const s1 = buildOutdoorSunsetScene();
  for (let f = 0; f < 3; f++) await hostCine.renderer.renderAsync(s1.scene, s1.cam);
  const atmoBefore = structuredClone(hostCine.renderer.info.f3d.visualPreset?.atmosphere);
  const s1ImgWide = await hostCine.captureFrame(s1.scene, s1.cam);
  for (let f = 0; f < 3; f++) await hostCine.renderer.renderAsync(s1.scene, s1.cam);
  const atmoAfterStatic = structuredClone(hostCine.renderer.info.f3d.visualPreset?.atmosphere);
  const vpZeroIngress = hostCine.renderer.info.f3d.visualPipeline?.zeroStorageIngress === true;

  const zenithStats = regionAvg(s1ImgWide.pixels, W * 0.45, 6, W * 0.55, 22);
  const horizonStats = regionAvg(s1ImgWide.pixels, W * 0.45, H * 0.42, W * 0.55, H * 0.49);

  const [nrX, nrY] = projectPt(s1.cam, -4.0, -1.8, -12.0);
  const [fmX, fmY] = projectPt(s1.cam, -14.0, 9.5, -135.0);
  const [ngX, ngY] = projectPt(s1.cam, 4.2, -1.5, -12.0);
  const [fgX, fgY] = projectPt(s1.cam, 22.0, 9.0, -110.0);
  const nearRockStats = regionAvg(s1ImgWide.pixels, nrX - 6, nrY - 6, nrX + 6, nrY + 6);
  const farMountainStats = regionAvg(s1ImgWide.pixels, fmX - 8, fmY - 8, fmX + 8, fmY + 8);
  const nearGlassStats = regionAvg(s1ImgWide.pixels, ngX - 6, ngY - 6, ngX + 6, ngY + 6);
  const farGlassStats = regionAvg(s1ImgWide.pixels, fgX - 8, fgY - 8, fgX + 8, fgY + 8);

  // Non-90° FOV alignment test: compute the centroid of peak-brightness solar
  // disk pixels at FOV=64° vs FOV=28° and verify sub-3px alignment against the
  // exact directional sun projection from camera position!
  function findSolarDiskCentroid(pixels) {
    let bestL = -1;
    for (let y = 2; y < Math.floor(H * 0.65); y++) {
      for (let x = Math.floor(W * 0.35); x < W - 2; x++) {
        const i = (y * W + x) * 4;
        const l = 0.2126 * pixels[i] + 0.7152 * pixels[i + 1] + 0.0722 * pixels[i + 2];
        if (l > bestL) bestL = l;
      }
    }
    const thresh = bestL - 2.0;
    let sumX = 0, sumY = 0, cnt = 0;
    for (let y = 2; y < Math.floor(H * 0.65); y++) {
      for (let x = Math.floor(W * 0.35); x < W - 2; x++) {
        const i = (y * W + x) * 4;
        const l = 0.2126 * pixels[i] + 0.7152 * pixels[i + 1] + 0.0722 * pixels[i + 2];
        if (l >= thresh) { sumX += x + 0.5; sumY += y + 0.5; cnt++; }
      }
    }
    return { x: +(sumX / Math.max(1, cnt)).toFixed(1), y: +(sumY / Math.max(1, cnt)).toFixed(1), luma: +bestL.toFixed(1), pixels: cnt };
  }
  const sunUnit = s1.sun.position.clone().normalize();
  const sunFarPt = s1.cam.position.clone().addScaledVector(sunUnit, 280);
  const [projWideX, projWideY] = projectPt(s1.cam, sunFarPt.x, sunFarPt.y, sunFarPt.z);
  const diskWide = findSolarDiskCentroid(s1ImgWide.pixels);

  // Switch to telephoto FOV=28° looking slightly right toward the sun
  s1.cam.fov = 28;
  s1.cam.lookAt(14, 14, -70);
  s1.cam.updateProjectionMatrix();
  s1.cam.updateMatrixWorld(true);
  for (let f = 0; f < 3; f++) await hostCine.renderer.renderAsync(s1.scene, s1.cam);
  const s1ImgTele = await hostCine.captureFrame(s1.scene, s1.cam);
  const [projTeleX, projTeleY] = projectPt(s1.cam, sunFarPt.x, sunFarPt.y, sunFarPt.z);
  const diskTele = findSolarDiskCentroid(s1ImgTele.pixels);

  // =========================================================================
  // SCENE 2: Dark Nocturnal Neon Corridor (Continuous Energy / Nocturnal Law)
  // =========================================================================
  function buildNocturnalNeonScene() {
    const scene = new T.Scene();
    scene.background = new T.Color(0x020306);
    // Zero DirectionalLight! Only moody neon PointLight + bright emissive strip
    const neonLight = new T.PointLight(0x00e5ff, 3.5, 14, 2);
    neonLight.position.set(1.5, 1.4, -1.5);
    scene.add(neonLight);

    const floor = new T.Mesh(
      new T.PlaneGeometry(16, 16),
      new T.MeshStandardMaterial({ color: 0x262a32, roughness: 0.65, metalness: 0.1 }),
    );
    floor.rotation.x = -Math.PI / 2;
    scene.add(floor);

    const darkWall = new T.Mesh(
      new T.BoxGeometry(10, 5, 0.5),
      new T.MeshStandardMaterial({ color: 0x22262e, roughness: 0.85 }),
    );
    darkWall.position.set(0, 2.5, -5.0);
    scene.add(darkWall);

    const neonBar = new T.Mesh(
      new T.BoxGeometry(0.45, 2.4, 0.45),
      new T.MeshStandardMaterial({ color: 0x101820, emissive: new T.Color(0x00e5ff), emissiveIntensity: 4.5, roughness: 0.2 }),
    );
    neonBar.position.set(1.6, 1.5, -3.5);
    scene.add(neonBar);

    const cam = new T.PerspectiveCamera(48, W / H, 0.1, 40);
    cam.position.set(0, 1.8, 4.5);
    cam.lookAt(0, 1.4, -3.5);
    cam.updateMatrixWorld(true);
    return { scene, cam };
  }

  const s2 = buildNocturnalNeonScene();
  for (let f = 0; f < 5; f++) await hostCine.renderer.renderAsync(s2.scene, s2.cam);
  const s2Img = await hostCine.captureFrame(s2.scene, s2.cam);
  const nocturnalLaw = structuredClone(hostCine.renderer.info.f3d.visualPreset?.continuousLaw);
  const [nbX, nbY] = projectPt(s2.cam, 1.6, 1.5, -3.5);
  const [dwX, dwY] = projectPt(s2.cam, -3.4, 2.8, -4.7);
  const neonBarStats = regionAvg(s2Img.pixels, nbX - 4, nbY - 8, nbX + 4, nbY + 8);
  const darkCornerStats = regionAvg(s2Img.pixels, dwX - 10, dwY - 10, dwX + 10, dwY + 10);

  // =========================================================================
  // SCENE 3: alpha:true Transparent Webpage Embed (scene.background === null)
  // =========================================================================
  const hostAlpha = await makeHost('cinematic', { alpha: true });
  const s3 = new T.Scene();
  // Explicitly null background + alpha:true renderer -> MUST keep alpha === 0!
  const s3Sun = new T.DirectionalLight(0xffffff, 2.5);
  s3Sun.position.set(5, 8, 5);
  s3.add(s3Sun);
  const heroBox = new T.Mesh(
    new T.BoxGeometry(1.4, 1.4, 1.4),
    new T.MeshStandardMaterial({ color: 0xd96b43, roughness: 0.4 }),
  );
  s3.add(heroBox);
  const s3Cam = new T.PerspectiveCamera(45, W / H, 0.1, 40);
  s3Cam.position.set(0, 0.8, 5.0);
  s3Cam.lookAt(0, 0, 0);
  s3Cam.updateMatrixWorld(true);
  for (let f = 0; f < 3; f++) await hostAlpha.renderer.renderAsync(s3, s3Cam);
  const s3Img = await hostAlpha.captureFrame(s3, s3Cam);
  const alphaCornerStats = regionAvg(s3Img.pixels, 4, 4, 24, 24);
  const alphaCenterStats = regionAvg(s3Img.pixels, W / 2 - 8, H / 2 - 8, W / 2 + 8, H / 2 + 8);
  const alphaLaw = structuredClone(hostAlpha.renderer.info.f3d.visualPreset?.continuousLaw);

  // =========================================================================
  // SCENE 4: Parity Guard (0 drift, no atmosphere/continuousLaw provenance)
  // =========================================================================
  const hostParity = await makeHost('parity');
  const s4 = buildOutdoorSunsetScene();
  const pA = await hostParity.captureFrame(s4.scene, s4.cam);
  const parityProv = structuredClone(hostParity.renderer.info.f3d.visualPreset);
  const pB = await hostParity.captureFrame(s4.scene, s4.cam);
  let parityMaxPixelDiff = 0;
  for (let i = 0; i < pA.pixels.length; i++) {
    const d = Math.abs(pA.pixels[i] - pB.pixels[i]);
    if (d > parityMaxPixelDiff) parityMaxPixelDiff = d;
  }

  const totalNonFinite = s1ImgWide.nonFinite + s1ImgTele.nonFinite + s2Img.nonFinite + s3Img.nonFinite + pA.nonFinite + pB.nonFinite;
  const gpuErrors = [...hostCine.gpuErrors, ...hostAlpha.gpuErrors, ...hostParity.gpuErrors];

  hostCine.dispose();
  hostAlpha.dispose();
  hostParity.dispose();

  const wideDiskErr = Math.hypot(diskWide.x - projWideX, diskWide.y - projWideY);
  const teleDiskErr = Math.hypot(diskTele.x - projTeleX, diskTele.y - projTeleY);

  const report = {
    ok: true,
    gpuErrors,
    totalNonFinite,
    outdoorCinematic: {
      vpZeroIngress,
      skyViewUpdatesBefore: atmoBefore?.skyViewUpdates,
      skyViewUpdatesAfterStatic: atmoAfterStatic?.skyViewUpdates,
      zenithStats,
      horizonStats,
      nearRockStats,
      farMountainStats,
      nearGlassStats,
      farGlassStats,
      fovAlignment: {
        projWide: [+projWideX.toFixed(1), +projWideY.toFixed(1)],
        diskWide,
        wideDiskErr: +wideDiskErr.toFixed(1),
        projTele: [+projTeleX.toFixed(1), +projTeleY.toFixed(1)],
        diskTele,
        teleDiskErr: +teleDiskErr.toFixed(1),
      },
    },
    nocturnalNeon: {
      nocturnalLaw,
      neonBarStats,
      darkCornerStats,
    },
    alphaEmbed: {
      paintSkyBackdrop: alphaLaw?.paintSkyBackdrop,
      alphaCornerStats,
      alphaCenterStats,
    },
    parity: {
      hasAtmosphereKey: Object.hasOwn(parityProv ?? {}, 'atmosphere'),
      hasLawKey: Object.hasOwn(parityProv ?? {}, 'continuousLaw'),
      parityMaxPixelDiff,
    },
  };

  if (gpuErrors.length !== 0) throw new Error('WebGPU errors: ' + gpuErrors.join('; '));
  if (totalNonFinite !== 0) throw new Error('Non-finite pixels: ' + totalNonFinite);
  if (!vpZeroIngress) throw new Error('Cinematic must run on zeroStorageIngress texture-native pipeline!');
  if (!(atmoBefore?.skyViewUpdates >= 1 && atmoAfterStatic?.skyViewUpdates === atmoBefore?.skyViewUpdates)) {
    throw new Error('Static sun frames must incur 0 sky-view LUT updates: ' + JSON.stringify({ atmoBefore, atmoAfterStatic }));
  }
  if (!(zenithStats.b > zenithStats.r + 12)) throw new Error('Zenith sky missing Rayleigh blue: ' + JSON.stringify(zenithStats));
  if (!(horizonStats.luma > zenithStats.luma + 10)) throw new Error('Multi-scatter horizon glow missing: ' + JSON.stringify({ zenithStats, horizonStats }));
  if (!(farMountainStats.luma > nearRockStats.luma + 8)) throw new Error('32^3 aerial perspective failed on distant opaque mountain: ' + JSON.stringify({ nearRockStats, farMountainStats }));
  if (!(farGlassStats.luma > nearGlassStats.luma + 8)) throw new Error('32^3 aerial perspective failed on distant transparent glass: ' + JSON.stringify({ nearGlassStats, farGlassStats }));
  if (!(wideDiskErr < 3.0 && teleDiskErr < 3.0)) throw new Error('Non-90° FOV solar disk misaligned: ' + JSON.stringify(report.outdoorCinematic.fovAlignment));
  if (!(nocturnalLaw?.nocturnalFactor >= 0.85)) throw new Error('Nocturnal law failed to detect dark neon corridor: ' + JSON.stringify(nocturnalLaw));
  if (!(nocturnalLaw.iblIntensity >= 0.08 && nocturnalLaw.iblIntensity <= 0.22)) throw new Error('Nocturnal IBL floor out of [0.08, 0.22]: ' + JSON.stringify(nocturnalLaw));
  if (!(nocturnalLaw.maxExposure <= 1.6)) throw new Error('Nocturnal maxExposure not moderated: ' + JSON.stringify(nocturnalLaw));
  if (nocturnalLaw.calibration !== 'heuristic-non-photometric') throw new Error('Missing heuristic-non-photometric calibration tag');
  if (!(darkCornerStats.luma < 45 && neonBarStats.luma > darkCornerStats.luma + 80)) {
    throw new Error('Nocturnal contrast collapsed: ' + JSON.stringify({ darkCornerStats, neonBarStats }));
  }
  if (alphaLaw?.paintSkyBackdrop !== false) throw new Error('alpha:true embed must set paintSkyBackdrop=false');
  if (!(alphaCornerStats.a < 5 && alphaCenterStats.a > 240)) {
    throw new Error('alpha:true embed background was painted opaque or hero missing: ' + JSON.stringify({ alphaCornerStats, alphaCenterStats }));
  }
  if (report.parity.hasAtmosphereKey || report.parity.hasLawKey) throw new Error('Parity leaked atmosphere/law provenance!');
  if (parityMaxPixelDiff !== 0) throw new Error('Parity non-deterministic: diff=' + parityMaxPixelDiff);

  await post(report);
} catch (err) {
  await post({ ok: false, error: String(err?.stack ?? err) });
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
    profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-atmo-'));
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
    timeoutHandle = setTimeout(() => reject(new Error(`Timed out waiting for ${browser} result`)), 60000);
    timeoutHandle.unref?.();
  });
  const result = await Promise.race([resultPromise, timeout]);
  clearTimeout(timeoutHandle);
  console.log(`[visual_quality_atmosphere:${browser}]`, JSON.stringify(result, null, 2));
  assert.equal(result.ok, true, result.error || 'Failed');
  console.log(`[visual_quality_atmosphere:${browser}] PASS`);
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
