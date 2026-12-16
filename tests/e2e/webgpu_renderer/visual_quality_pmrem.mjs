#!/usr/bin/env node
/**
 * Live Dual-Browser (Chrome Dawn Metal-3 + Safari WebKit Metal) Texture-Native
 * Compute FIS PMREM IBL & Background-Derived IBL E2E Gate (`F3D-VQ2.9`).
 *
 * Verifies end-to-end through FrankenThreeD's routed `createWebGPURendererClass`
 * and `createGpuProceduralIblEnvironment`:
 *  (a) White-furnace test: constant (1, 1, 1) CubeTexture via
 *      `uploadThreeEnvironmentSourceTexture` -> `createGpuProceduralIblEnvironment`
 *      outputs (1, 1, 1) +- 0.01 across all 6 faces & all 9 mips + 16x16x6 L2 SH diffuse,
 *      in 1 command encoder with 0 WebGPU validation/OOM errors.
 *  (b) Chrome sphere (`metalness=1, roughness=0.05`) under `cinematic` (`sky-dome`)
 *      with a parented `DirectionalLight`: verifies `scene.environment === null`,
 *      exact provenance (`autoIblSource`, `pmremSize`, `pmremBackend: 'compute-fis-cube'`,
 *      `calibration: 'heuristic-non-photometric'`), single specular peak (no double sun),
 *      and rotating the parent rig 180 deg + stepping 6 frames rotates the specular
 *      highlight across the live chrome sphere (`completedSwaps >= 1`).
 *  (c) Background-derived IBL (Blind Spot #3): vivid green equirectangular `scene.background`
 *      with `scene.environment = null` -> `autoIblSource === 'scene.background'`,
 *      `scene.environment === null` in JS, and the chrome sphere reflects vivid green
 *      (and rotates when `scene.backgroundRotation.y` changes!).
 *  (d) User `scene.environment` ALWAYS wins over `scene.background` & procedural IBL
 *      (vivid red CubeTexture `scene.environment` over green `scene.background` turns
 *      chrome sphere vivid red and clears `info.f3d.autoIbl === null`).
 *  (e) `--visual-preset parity` remains 100% untouched (`autoIbl === null`, `maxPixelDiff === 0`).
 *
 * Usage: node tests/e2e/webgpu_renderer/visual_quality_pmrem.mjs [chrome|safari]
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
  const { createGpuProceduralIblEnvironment } = await import('/tools/ingest/gpu_compute_pmrem.mjs');
  const { createGpuThreeEnvironment, uploadThreeEnvironmentSourceTexture } = await import('/tools/ingest/three_environment.mjs');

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

  function makeSolidCubeTexture(r, g, b, size = 4) {
    const faces = Array.from({ length: 6 }, () => {
      const data = new Float32Array(size * size * 4);
      for (let i = 0; i < size * size; i++) {
        data[i * 4] = r; data[i * 4 + 1] = g; data[i * 4 + 2] = b; data[i * 4 + 3] = 1.0;
      }
      const tex = new T.DataTexture(data, size, size, T.RGBAFormat, T.FloatType);
      tex.colorSpace = T.LinearSRGBColorSpace;
      tex.needsUpdate = true;
      return tex;
    });
    const cube = new T.CubeTexture(faces);
    cube.format = T.RGBAFormat;
    cube.type = T.FloatType;
    cube.colorSpace = T.LinearSRGBColorSpace;
    cube.needsUpdate = true;
    return cube;
  }

  function makeHalfSplitEquirectTexture(leftRgb, rightRgb, w = 64, h = 32) {
    // Splits azimuth horizontally so rotating backgroundRotation.y by PI swaps colors!
    const data = new Float32Array(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const col = x < w / 2 ? leftRgb : rightRgb;
        const i = (y * w + x) * 4;
        data[i] = col[0]; data[i + 1] = col[1]; data[i + 2] = col[2]; data[i + 3] = 1.0;
      }
    }
    const tex = new T.DataTexture(data, w, h, T.RGBAFormat, T.FloatType);
    tex.mapping = T.EquirectangularReflectionMapping;
    tex.colorSpace = T.LinearSRGBColorSpace;
    tex.needsUpdate = true;
    return tex;
  }

  function meanRgbBox(rgba, cx, cy, halfW, halfH) {
    let r = 0, g = 0, b = 0, n = 0;
    for (let y = Math.max(0, cy - halfH); y <= Math.min(H - 1, cy + halfH); y++) {
      for (let x = Math.max(0, cx - halfW); x <= Math.min(W - 1, cx + halfW); x++) {
        const i = (y * W + x) * 4;
        r += rgba[i]; g += rgba[i + 1]; b += rgba[i + 2]; n++;
      }
    }
    return { r: r / n, g: g / n, b: b / n };
  }

  // Analyze specular highlight horizontal centroid + distinct local peak count across sphere disc
  function sphereSpecularProfile(rgba, cx, cy, radius) {
    let wSum = 0, xSum = 0, maxLuma = 0;
    const row = [];
    for (let x = cx - radius; x <= cx + radius; x++) {
      let colMax = 0;
      for (let y = cy - Math.floor(radius * 0.7); y <= cy + Math.floor(radius * 0.7); y++) {
        const dx = x - cx, dy = y - cy;
        if (dx * dx + dy * dy > radius * radius * 0.85) continue;
        const i = (y * W + x) * 4;
        const l = 0.2126 * rgba[i] + 0.7152 * rgba[i + 1] + 0.0722 * rgba[i + 2];
        if (l > colMax) colMax = l;
        if (l > maxLuma) maxLuma = l;
      }
      row.push({ x, l: colMax });
    }
    const thresh = maxLuma * 0.82;
    for (const p of row) {
      if (p.l >= thresh) {
        const w = p.l - thresh + 1;
        wSum += w;
        xSum += p.x * w;
      }
    }
    // Count separated peak clusters > 88% of maxLuma (separated by a dip below 72% of maxLuma)
    let peaks = 0, inPeak = false;
    for (const p of row) {
      if (!inPeak && p.l >= maxLuma * 0.88) { peaks++; inPeak = true; }
      else if (inPeak && p.l < maxLuma * 0.72) { inPeak = false; }
    }
    return { centroidX: wSum > 0 ? xSum / wSum : cx, maxLuma, peakCount: peaks };
  }

  const allErrors = [];
  let totalNonFinite = 0;

  // =========================================================================
  // (A) White-furnace test across ALL 6 faces & ALL 9 mips + 16x16x6 L2 SH
  // =========================================================================
  const cinHost = await makeHost('cinematic');
  const dev = cinHost.device;

  async function readRgba16fLayer(tex, w, h, mipLevel, layer, expected = () => 1) {
    const bpr = Math.ceil((w * 8) / 256) * 256;
    const buf = dev.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = dev.createCommandEncoder();
    enc.copyTextureToBuffer(
      { texture: tex, mipLevel, origin: [0, 0, layer] },
      { buffer: buf, bytesPerRow: bpr, rowsPerImage: h },
      [w, h, 1],
    );
    dev.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const u16 = new Uint16Array(buf.getMappedRange());
    const stride = bpr / 2;
    let maxErr = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * stride + x * 4;
        for (let c = 0; c < 3; c++) {
          const e = Math.abs(f16ToF32(u16[i + c]) - expected(x, y, c));
          if (!Number.isFinite(e) || e > maxErr) maxErr = Number.isFinite(e) ? e : 999;
        }
      }
    }
    buf.unmap();
    buf.destroy();
    return maxErr;
  }

  dev.pushErrorScope('validation');
  const whiteCubeSrc = makeSolidCubeTexture(1.0, 1.0, 1.0, 4);
  const uploadedWhite = await uploadThreeEnvironmentSourceTexture(dev, whiteCubeSrc, { three: T });
  const wfEnv = await createGpuProceduralIblEnvironment(dev, {
    mode: 'studio-softbox',
    size: 256,
    backgroundTexture: uploadedWhite.texture,
    backgroundKind: uploadedWhite.kind,
    autoIblSource: 'scene.background',
  });
  await wfEnv.whenIdle();
  uploadedWhite.texture.destroy();
  const wfValErr = await dev.popErrorScope();
  if (wfValErr) allErrors.push('wf-validation: ' + wfValErr.message);

  const dbg = wfEnv.debugTextures();
  let wfMaxSpecErr = 0, wfMaxDiffErr = 0;
  for (let m = 0; m < dbg.mipLevels; m++) {
    const dim = Math.max(1, dbg.size >> m);
    for (let f = 0; f < 6; f++) {
      const e = await readRgba16fLayer(dbg.specTex, dim, dim, m, f);
      if (e > wfMaxSpecErr) wfMaxSpecErr = e;
    }
  }
  for (let f = 0; f < 6; f++) {
    const e = await readRgba16fLayer(dbg.diffTex, dbg.diffuseSize, dbg.diffuseSize, 0, f);
    if (e > wfMaxDiffErr) wfMaxDiffErr = e;
  }
  const wfProv = wfEnv.provenance;
  wfEnv.dispose();

  // Two single-texel emitters on an odd-height panorama, plus a constant
  // blue channel. Check E/pi against each source texel's solid angle.
  const pw = 258, ph = 129, dim = 32;
  const hdr = makeHalfSplitEquirectTexture([0, 0, 1], [0, 0, 1], pw, ph);
  hdr.flipY = true;
  hdr.image.data[64 * pw * 4] = 4096; // Equator at the longitude seam.
  hdr.image.data[1] = 65504; // First row at the north pole.
  let diffuse, specular, panorama, panoramaError = 0, reflectionError = 0;
  const allocate = dev.createTexture;
  dev.createTexture = function(d) {
    if (d.label !== 'Animation IBL' || d.size[2] !== 6) return allocate.call(this, d);
    const cube = allocate.call(this, { ...d, usage: d.usage | GPUTextureUsage.COPY_SRC });
    if (d.mipLevelCount === 1) diffuse = cube;
    else specular = cube;
    return cube;
  };
  try {
    panorama = await createGpuThreeEnvironment(dev, hdr, { three: T, size: 8, diffuseSize: dim });
  } finally {
    dev.createTexture = allocate;
  }
  const phi = Math.PI / pw - Math.PI, dt = Math.PI / ph;
  // Independently normalize the GGX kernel by integrating over cos(theta).
  // At roughness one the answer must converge to the same E/pi as diffuse.
  function expectedLight(f, size, roughness) {
    const weight = mu => mu / (1 + (roughness ** 4 - 1) * (1 + mu) / 2) ** 2;
    let norm = 0;
    for (let i = 0; i < 4096; i++) norm += 2 * weight((i + 0.5) / 4096) / 4096;
    return (x, y, c) => {
      if (c === 2) return 1;
      const u = (2*x+1)/size-1, v = (2*y+1)/size-1;
      const [a,b,z] = [[1,-v,-u],[-1,-v,u],[u,1,v],[u,-1,-v],[u,-v,1],[-u,-v,-1]][f];
      const row = c === 0 ? 64 : 0, theta = (row + 0.5) * dt;
      const cosine = ((a*Math.cos(phi) + z*Math.sin(phi))*Math.sin(theta) + b*Math.cos(theta)) / Math.hypot(a,b,z);
      const areaOverPi = 2 / pw * (Math.cos(row*dt) - Math.cos((row+1)*dt));
      return (c === 0 ? 4096 : 65504) * areaOverPi * weight(Math.max(0, cosine)) / norm;
    };
  }
  for (let f = 0; f < 6; f++) {
    const error = await readRgba16fLayer(diffuse, dim, dim, 0, f, expectedLight(f, dim, 1));
    panoramaError = Math.max(panoramaError, error);
    for (const level of [2, 3]) {
      const size = 8 >> level;
      const drift = await readRgba16fLayer(specular, size, size, level, f, expectedLight(f, size, level / 3));
      reflectionError = Math.max(reflectionError, drift);
    }
  }
  panorama.dispose();
  hdr.dispose();

  // =========================================================================
  // (B) Chrome sphere under cinematic (sky-dome) + parented DirectionalLight:
  //     single specular peak + 180-deg sun orbit 6-frame amortized tracking!
  // =========================================================================
  const sceneSun = new T.Scene();
  const camOrbit = new T.PerspectiveCamera(40, W / H, 0.1, 100);
  camOrbit.position.set(0, 3.0, 3.2);
  camOrbit.lookAt(0, 0, 0);
  const cam = new T.PerspectiveCamera(40, W / H, 0.1, 100);
  cam.position.set(0, 0.3, 4.2);
  cam.lookAt(0, 0, 0);

  const sphere = new T.Mesh(
    new T.SphereGeometry(1.15, 48, 32),
    new T.MeshStandardMaterial({ color: 0xffffff, metalness: 1.0, roughness: 0.08 }),
  );
  sceneSun.add(sphere);

  const sunRig = new T.Group();
  const sunLight = new T.DirectionalLight(0xfff4e0, 2.2);
  sunLight.position.set(-10, 6.5, 2.0); // Light from LEFT (-X, +Y, +Z)
  sunRig.add(sunLight);
  sceneSun.add(sunRig);

  const fLeft = await cinHost.captureFrame(sceneSun, camOrbit);
  totalNonFinite += fLeft.nonFinite;
  const provLeft = fLeft.autoIbl;
  const sceneEnvStillNullAfterSun = sceneSun.environment === null;
  const specSideLeft = sphereSpecularProfile(fLeft.rgba, W >> 1, H >> 1, 68);
  const sunDirBefore = provLeft.sunDirection;
  const swapsBefore = provLeft.completedSwaps;

  // Rotate parent rig 180 degrees around Y -> (+10, 6.5, -2.0)!
  sunRig.rotation.y = Math.PI;
  let fOrbit = null;
  for (let i = 0; i < 6; i++) {
    fOrbit = await cinHost.captureFrame(sceneSun, camOrbit);
    totalNonFinite += fOrbit.nonFinite;
  }
  const sunDirAfter = fOrbit.autoIbl.sunDirection;
  const swapsAfter = fOrbit.autoIbl.completedSwaps;
  const fStaticAfter = await cinHost.captureFrame(sceneSun, camOrbit);
  const specSideRight = sphereSpecularProfile(fStaticAfter.rgba, W >> 1, H >> 1, 68);
  const inFlightAfterStatic = fStaticAfter.autoIbl.faceAmortizationInFlight;
  const swapsAfterStatic = fStaticAfter.autoIbl.completedSwaps;

  allErrors.push(...cinHost.gpuErrors);
  cinHost.dispose();

  // =========================================================================
  // (C) Background-derived IBL (Blind Spot #3) & (D) User scene.environment override
  // =========================================================================
  const studioHost = await makeHost('studio');
  const sceneBg = new T.Scene();
  const chromeBall = new T.Mesh(
    new T.SphereGeometry(1.15, 48, 32),
    new T.MeshStandardMaterial({ color: 0xffffff, metalness: 1.0, roughness: 0.12 }),
  );
  sceneBg.add(chromeBall);

  // Vivid emerald green equirectangular background (no lights, scene.environment === null!)
  const greenBg = makeHalfSplitEquirectTexture([0.04, 0.92, 0.08], [0.04, 0.92, 0.08], 64, 32);
  sceneBg.background = greenBg;
  sceneBg.environment = null;

  const fBgGreen = await studioHost.captureFrame(sceneBg, cam);
  totalNonFinite += fBgGreen.nonFinite;
  const bgGreenProv = fBgGreen.autoIbl;
  const sceneEnvStillNullAfterBg = sceneBg.environment === null;
  const greenBallRgb = meanRgbBox(fBgGreen.rgba, W >> 1, H >> 1, 24, 24);

  // Split blue/yellow background -> verify scene.backgroundRotation.y rotates reflections!
  const splitBg = makeHalfSplitEquirectTexture([0.05, 0.25, 0.95], [0.95, 0.85, 0.05], 64, 32);
  sceneBg.background = splitBg;
  sceneBg.backgroundRotation.set(0, 0, 0);
  const fRot0 = await studioHost.captureFrame(sceneBg, cam);
  const rot0Rgb = meanRgbBox(fRot0.rgba, W >> 1, H >> 1, 20, 20);
  sceneBg.backgroundRotation.set(0, Math.PI, 0);
  const fRotPi = await studioHost.captureFrame(sceneBg, cam);
  const rotPiRgb = meanRgbBox(fRotPi.rgba, W >> 1, H >> 1, 20, 20);

  // (D) User scene.environment ALWAYS overrides scene.background!
  // Test both equirectangular HDR environment AND CubeTexture environment (node path).
  sceneBg.background = greenBg;
  sceneBg.backgroundRotation.set(0, 0, 0);
  sceneBg.environment = makeHalfSplitEquirectTexture([0.95, 0.04, 0.04], [0.95, 0.04, 0.04], 32, 16); // Vivid RED user env
  const fUserEnv = await studioHost.captureFrame(sceneBg, cam);
  totalNonFinite += fUserEnv.nonFinite;
  const userEnvAutoIbl = fUserEnv.autoIbl;
  const redBallRgb = meanRgbBox(fUserEnv.rgba, W >> 1, H >> 1, 24, 24);

  // Also confirm CubeTexture scene.environment suppresses autoIbl cleanly,
  // AND clearing scene.environment = null cleanly restores scene.background auto-IBL!
  sceneBg.environment = makeSolidCubeTexture(0.95, 0.05, 0.05, 4);
  const fUserCubeEnv = await studioHost.captureFrame(sceneBg, cam);
  const userCubeEnvAutoIbl = fUserCubeEnv.autoIbl;

  sceneBg.environment = null;
  const fRestoredBg = await studioHost.captureFrame(sceneBg, cam);
  totalNonFinite += fRestoredBg.nonFinite;
  const restoredBgAutoIbl = fRestoredBg.autoIbl;
  const restoredGreenRgb = meanRgbBox(fRestoredBg.rgba, W >> 1, H >> 1, 24, 24);

  allErrors.push(...studioHost.gpuErrors);
  studioHost.dispose();

  // =========================================================================
  // (E) Parity mode: untouched, autoIbl === null, maxPixelDiff === 0
  // =========================================================================
  const parityA = await makeHost('parity');
  const parityB = await makeHost('parity');
  const sceneP = new T.Scene();
  sceneP.background = new T.Color(0x203040);
  const pLight = new T.DirectionalLight(0xffffff, 2.0);
  pLight.position.set(5, 8, 6);
  sceneP.add(pLight, new T.Mesh(new T.SphereGeometry(1.0, 24, 16), new T.MeshStandardMaterial({ color: 0xcccccc, roughness: 0.4 })));
  const fpA = await parityA.captureFrame(sceneP, cam);
  const fpB = await parityB.captureFrame(sceneP, cam);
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
    panoramaError,
    reflectionError,
    whiteFurnace: {
      maxSpecErr: Number(wfMaxSpecErr.toFixed(5)),
      maxDiffErr: Number(wfMaxDiffErr.toFixed(5)),
      pmremSize: wfProv.pmremSize,
      mipLevels: wfProv.mipLevels,
      pmremBackend: wfProv.pmremBackend,
      calibration: wfProv.calibration,
      lastBakeEncoderCount: wfProv.lastBakeEncoderCount,
    },
    sunOrbit: {
      autoIblSource: provLeft.autoIblSource,
      pmremSize: provLeft.pmremSize,
      pmremBackend: provLeft.pmremBackend,
      calibration: provLeft.calibration,
      hasAnalyticSun: provLeft.hasAnalyticSun,
      sceneEnvStillNullAfterSun,
      peakCountLeft: specSideLeft.peakCount,
      centroidLeftX: Number(specSideLeft.centroidX.toFixed(2)),
      centroidRightX: Number(specSideRight.centroidX.toFixed(2)),
      sunDirBefore: sunDirBefore.map(v => Number(v.toFixed(3))),
      sunDirAfter: sunDirAfter.map(v => Number(v.toFixed(3))),
      swapsBefore,
      swapsAfter,
      swapsAfterStatic,
      inFlightAfterStatic,
    },
    backgroundIbl: {
      autoIblSource: bgGreenProv.autoIblSource,
      sceneEnvStillNullAfterBg,
      greenBallRgb: { r: Number(greenBallRgb.r.toFixed(1)), g: Number(greenBallRgb.g.toFixed(1)), b: Number(greenBallRgb.b.toFixed(1)) },
      rot0Rgb: { r: Number(rot0Rgb.r.toFixed(1)), g: Number(rot0Rgb.g.toFixed(1)), b: Number(rot0Rgb.b.toFixed(1)) },
      rotPiRgb: { r: Number(rotPiRgb.r.toFixed(1)), g: Number(rotPiRgb.g.toFixed(1)), b: Number(rotPiRgb.b.toFixed(1)) },
    },
    userEnvOverride: {
      autoIbl: userEnvAutoIbl,
      cubeAutoIbl: userCubeEnvAutoIbl,
      redBallRgb: { r: Number(redBallRgb.r.toFixed(1)), g: Number(redBallRgb.g.toFixed(1)), b: Number(redBallRgb.b.toFixed(1)) },
      restoredBgAutoIblSource: restoredBgAutoIbl?.autoIblSource ?? null,
      restoredGreenRgb: { r: Number(restoredGreenRgb.r.toFixed(1)), g: Number(restoredGreenRgb.g.toFixed(1)), b: Number(restoredGreenRgb.b.toFixed(1)) },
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
    profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-pmrem-e2e-'));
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
      timeoutHandle = setTimeout(() => reject(new Error(`Timeout waiting for ${browser} PMREM E2E result`)), 90_000);
      timeoutHandle.unref?.();
    }),
  ]);
  clearTimeout(timeoutHandle);

  console.log(`[visual_quality_pmrem:${browser}]`, JSON.stringify(res, null, 2));
  assert.equal(res.ok, true, res.error ?? 'PMREM E2E failed');
  assert.deepEqual(res.gpuErrors, [], `GPU errors: ${JSON.stringify(res.gpuErrors)}`);
  assert.equal(res.totalNonFinite, 0, 'Zero NaN/Inf pixels allowed');
  assert.ok(res.panoramaError < 0.035, 'HDR diffuse irradiance drift ' + res.panoramaError);
  assert.ok(res.reflectionError < 0.035, 'HDR GGX radiance drift ' + res.reflectionError);

  // (a) White furnace
  assert.ok(res.whiteFurnace.maxSpecErr < 0.01, `White furnace specular drift ${res.whiteFurnace.maxSpecErr}`);
  assert.ok(res.whiteFurnace.maxDiffErr < 0.01, `White furnace L2 SH diffuse drift ${res.whiteFurnace.maxDiffErr}`);
  assert.equal(res.whiteFurnace.pmremSize, 256);
  assert.equal(res.whiteFurnace.mipLevels, 9);
  assert.equal(res.whiteFurnace.pmremBackend, 'compute-fis-cube');
  assert.equal(res.whiteFurnace.calibration, 'heuristic-non-photometric');
  assert.equal(res.whiteFurnace.lastBakeEncoderCount, 1);

  // (b) Sun orbit & single specular peak
  assert.equal(res.sunOrbit.autoIblSource, 'procedural-sky-dome');
  assert.equal(res.sunOrbit.pmremBackend, 'compute-fis-cube');
  assert.equal(res.sunOrbit.hasAnalyticSun, true);
  assert.equal(res.sunOrbit.sceneEnvStillNullAfterSun, true);
  assert.equal(res.sunOrbit.peakCountLeft, 1, `Expected single specular peak (no double sun), got ${res.sunOrbit.peakCountLeft}`);
  assert.ok(res.sunOrbit.swapsAfter > res.sunOrbit.swapsBefore, `Expected swap after 6-frame sun orbit: ${res.sunOrbit.swapsBefore} -> ${res.sunOrbit.swapsAfter}`);
  assert.equal(res.sunOrbit.swapsAfterStatic, res.sunOrbit.swapsAfter, 'Static frames after settle must do 0 swaps');
  assert.equal(res.sunOrbit.inFlightAfterStatic, false, 'No face amortization in flight on settled static frame');
  assert.ok(res.sunOrbit.sunDirBefore[0] < -0.5 && res.sunOrbit.sunDirAfter[0] > 0.5,
    `Expected sunDirection X to flip 180 deg: ${JSON.stringify(res.sunOrbit.sunDirBefore)} -> ${JSON.stringify(res.sunOrbit.sunDirAfter)}`);
  assert.ok(res.sunOrbit.centroidRightX > res.sunOrbit.centroidLeftX + 15,
    `Expected chrome specular highlight centroid to shift right on 180-deg sun orbit: ${res.sunOrbit.centroidLeftX} -> ${res.sunOrbit.centroidRightX}`);

  // (c) Background-derived IBL (Blind Spot #3)
  assert.equal(res.backgroundIbl.autoIblSource, 'scene.background');
  assert.equal(res.backgroundIbl.sceneEnvStillNullAfterBg, true);
  assert.ok(
    res.backgroundIbl.greenBallRgb.g > res.backgroundIbl.greenBallRgb.r * 1.45 &&
    res.backgroundIbl.greenBallRgb.g > res.backgroundIbl.greenBallRgb.b * 1.75 &&
    res.backgroundIbl.greenBallRgb.g - res.backgroundIbl.greenBallRgb.r > 45,
    `Expected chrome sphere to reflect vivid green scene.background: ${JSON.stringify(res.backgroundIbl.greenBallRgb)}`,
  );
  // Rotating split blue/yellow skybox by PI must swap dominant color channel (B vs R)
  const rot0Delta = res.backgroundIbl.rot0Rgb.b - res.backgroundIbl.rot0Rgb.r;
  const rotPiDelta = res.backgroundIbl.rotPiRgb.b - res.backgroundIbl.rotPiRgb.r;
  assert.ok(rot0Delta * rotPiDelta < 0 && Math.abs(rot0Delta - rotPiDelta) > 40,
    `Expected backgroundRotation.y=PI to swap reflected blue/yellow hemispheres: rot0=${JSON.stringify(res.backgroundIbl.rot0Rgb)} rotPi=${JSON.stringify(res.backgroundIbl.rotPiRgb)}`);

  // (d) User scene.environment always overrides scene.background
  assert.equal(res.userEnvOverride.autoIbl, null);
  assert.equal(res.userEnvOverride.cubeAutoIbl, null);
  assert.ok(
    res.userEnvOverride.redBallRgb.r > res.userEnvOverride.redBallRgb.g * 1.7 &&
    res.userEnvOverride.redBallRgb.r > res.userEnvOverride.redBallRgb.b * 1.9,
    `Expected user red scene.environment to override green scene.background: ${JSON.stringify(res.userEnvOverride.redBallRgb)}`,
  );
  assert.equal(res.userEnvOverride.restoredBgAutoIblSource, 'scene.background');
  assert.ok(
    res.userEnvOverride.restoredGreenRgb.g > res.userEnvOverride.restoredGreenRgb.r * 1.45,
    `Expected clearing scene.environment=null to restore green scene.background IBL: ${JSON.stringify(res.userEnvOverride.restoredGreenRgb)}`,
  );

  // (e) Parity regression
  assert.equal(res.parity.autoIblA, null);
  assert.equal(res.parity.autoIblB, null);
  assert.equal(res.parity.parityMaxPixelDiff, 0);

  console.log(`[visual_quality_pmrem:${browser}] PASS`);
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
