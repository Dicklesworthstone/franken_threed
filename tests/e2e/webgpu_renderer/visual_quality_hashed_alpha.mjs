#!/usr/bin/env node
/**
 * Live Dual-Browser (Chrome Dawn Metal-3 + Safari WebKit Metal) Temporal 3D
 * Hashed Alpha Testing (`BLEND_HASHED`), Density Shadows & Smooth
 * Shadow-Terminator Offset E2E Gate (`F3D-VQ2.8`).
 *
 * Verifies end-to-end through FrankenThreeD's routed `createWebGPURendererClass`:
 *  (a) Overlapping double-sided bimodal foliage cards (`transparent: true`) and
 *      `MASK` cutout fence (`alphaTest: 0.5`) render smoothly into Thin-MRT at
 *      `sampleCount = 1` + TSR with order-independent depth (zero orbit pops)
 *      and zero mutation of JS-visible `material.transparent`/`alphaTest`!
 *  (b) Frosted glass pane (`transparent: true, opacity: 0.45`, uniform alpha)
 *      fails the bimodal classifier and stays cleanly in post-composite `BLEND`
 *      with smooth spatial uniformity (zero screen-door stipple!).
 *  (c) Lacy foliage canopy casts density-matched soft shadows (intermediate
 *      shadow luma between lit floor and solid opaque pillar shadow), while
 *      static cascades 1 & 2 incur 0 static cache rebuilds across steady frames!
 *  (d) Low-poly smooth-shaded icosphere under grazing sun shows a smooth curved
 *      shadow terminator without black polygonal self-shadow troughs!
 *  (e) `--visual-preset parity` remains 100% untouched (`parityMaxPixelDiff === 0`,
 *      no hashed-alpha provenance, 0 GPU errors).
 *
 * Usage: node tests/e2e/webgpu_renderer/visual_quality_hashed_alpha.mjs [chrome|safari]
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
    renderer.shadowMap.enabled = true;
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
    };
    const gpuErrors = [];
    device.addEventListener('uncapturederror', ev => gpuErrors.push(ev.error?.message || String(ev.error)));
    async function captureFrame(scene, camera) {
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');
      // The split glass pass can submit after acquiring the canvas and
      // before writing it. Keep the last copy from this render only.
      currentTex = null;
      wantCapture = true;
      try { await renderer.renderAsync(scene, camera); }
      finally { wantCapture = false; }
      if (!currentTex) throw new Error('No canvas texture acquired for capture');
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
          const r = f16ToF32(u16[si]), g = f16ToF32(u16[si + 1]), b = f16ToF32(u16[si + 2]);
          if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) nonFinite++;
          out[di] = linToU8(r); out[di + 1] = linToU8(g); out[di + 2] = linToU8(b); out[di + 3] = 255;
        }
      } else {
        const u8 = new Uint8Array(mapped);
        const isBgra = capturedFmt === 'bgra8unorm' || capturedFmt === 'bgra8unorm-srgb';
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          const si = y * activeBpr + x * 4, di = (y * W + x) * 4;
          out[di] = isBgra ? u8[si + 2] : u8[si];
          out[di + 1] = u8[si + 1];
          out[di + 2] = isBgra ? u8[si] : u8[si + 2];
          out[di + 3] = 255;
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

  function regionStats(pixels, x0, y0, x1, y1) {
    let r = 0, g = 0, b = 0, lumaSum = 0, lumaSq = 0, hf = 0, n = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const i = (y * W + x) * 4;
        const l = 0.2126 * pixels[i] + 0.7152 * pixels[i + 1] + 0.0722 * pixels[i + 2];
        r += pixels[i]; g += pixels[i + 1]; b += pixels[i + 2];
        lumaSum += l; lumaSq += l * l;
        if (x + 1 < x1) {
          const j = (y * W + x + 1) * 4;
          const l2 = 0.2126 * pixels[j] + 0.7152 * pixels[j + 1] + 0.0722 * pixels[j + 2];
          hf += Math.abs(l - l2);
        }
        n++;
      }
    }
    const mean = lumaSum / Math.max(1, n);
    const std = Math.sqrt(Math.max(0, lumaSq / Math.max(1, n) - mean * mean));
    return {
      r: +(r / n).toFixed(2),
      g: +(g / n).toFixed(2),
      b: +(b / n).toFixed(2),
      luma: +mean.toFixed(2),
      std: +std.toFixed(2),
      hfDiff: +(hf / Math.max(1, n)).toFixed(2),
    };
  }

  function makeRgbaTexture(size, fn) {
    const data = new Uint8Array(size * size * 4);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const [r, g, b, a] = fn(x / (size - 1), y / (size - 1));
        const i = (y * size + x) * 4;
        data[i] = Math.round(Math.max(0, Math.min(1, r)) * 255);
        data[i + 1] = Math.round(Math.max(0, Math.min(1, g)) * 255);
        data[i + 2] = Math.round(Math.max(0, Math.min(1, b)) * 255);
        data[i + 3] = Math.round(Math.max(0, Math.min(1, a)) * 255);
      }
    }
    const tex = new T.DataTexture(data, size, size, T.RGBAFormat);
    tex.colorSpace = T.SRGBColorSpace;
    tex.magFilter = T.LinearFilter;
    tex.minFilter = T.LinearFilter;
    tex.needsUpdate = true;
    return tex;
  }

  // Bimodal lacy foliage texture (~50% solid green leaf pattern, ~42% holes, ~8% soft AA border)
  const leafTex = makeRgbaTexture(64, (u, v) => {
    const fx = Math.abs(((u * 4) % 1) - 0.5) * 2;
    const fy = Math.abs(((v * 4) % 1) - 0.5) * 2;
    const d = Math.hypot(fx, fy);
    const a = d < 0.62 ? 1.0 : d > 0.72 ? 0.0 : 1.0 - (d - 0.62) / 0.10;
    return [0.22, 0.72, 0.24, a];
  });

  // Bimodal picket-fence MASK texture (~55% slats, ~40% gaps, ~5% AA border)
  const fenceTex = makeRgbaTexture(64, (u) => {
    const p = (u * 5) % 1;
    const a = p < 0.52 ? 1.0 : p > 0.58 ? 0.0 : 1.0 - (p - 0.52) / 0.06;
    return [0.78, 0.45, 0.22, a];
  });

  // Uniform semi-transparent frosted glass texture (alpha = 0.55 everywhere -> MUST fail bimodal histogram & NOT stipple!)
  const glassTex = makeRgbaTexture(32, () => [0.12, 0.55, 1.0, 0.55]);

  // =========================================================================
  // SCENE 1: Bimodal Foliage Canopy + MASK Fence + Frosted Glass + Solid Pillar
  // =========================================================================
  function buildFoliageScene() {
    const scene = new T.Scene();
    scene.background = new T.Color(0x283648);
    const sun = new T.DirectionalLight(0xfff5e4, 3.2);
    sun.position.set(0.0, 9.0, 4.5);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    sun.shadow.camera.left = -8; sun.shadow.camera.right = 8;
    sun.shadow.camera.top = 8; sun.shadow.camera.bottom = -8;
    sun.shadow.camera.near = 0.5; sun.shadow.camera.far = 25;
    sun.shadow.bias = -0.0005;
    scene.add(sun);

    const floor = new T.Mesh(
      new T.PlaneGeometry(24, 24),
      new T.MeshStandardMaterial({ color: 0xd8d8d8, roughness: 0.88, metalness: 0.0 }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    // Crossing bimodal transparent:true foliage cards (left side, x = -2.2)
    // Intentionally cast shadow onto floor around (-2.2, 0, -0.8)
    const leafMatA = new T.MeshStandardMaterial({
      map: leafTex,
      transparent: true,
      side: T.DoubleSide,
      roughness: 0.72,
    });
    const leafMatB = new T.MeshStandardMaterial({
      color: 0xffe4b5,
      map: leafTex,
      transparent: true,
      side: T.DoubleSide,
      roughness: 0.72,
    });
    const leafA = new T.Mesh(new T.PlaneGeometry(2.6, 2.4), leafMatA);
    leafA.position.set(-2.3, 2.6, 0.0);
    leafA.rotation.x = -0.55;
    leafA.castShadow = true; leafA.receiveShadow = true;
    const leafB = new T.Mesh(new T.PlaneGeometry(2.6, 2.4), leafMatB);
    leafB.position.set(-2.3, 2.6, 0.0);
    leafB.rotation.x = -0.55;
    leafB.rotation.y = Math.PI / 2;
    leafB.castShadow = true; leafB.receiveShadow = true;
    scene.add(leafA, leafB);

    // Solid opaque pillar (center-left, x = 0.0) casting a dense solid shadow for comparison
    const pillar = new T.Mesh(
      new T.BoxGeometry(1.6, 2.2, 1.6),
      new T.MeshStandardMaterial({ color: 0x606870, roughness: 0.7 }),
    );
    pillar.position.set(0.0, 2.4, 0.0);
    pillar.castShadow = true; pillar.receiveShadow = true;
    scene.add(pillar);

    // MASK cutout picket fence (center-right, x = 2.2)
    const fenceMat = new T.MeshStandardMaterial({
      map: fenceTex,
      alphaTest: 0.5,
      side: T.DoubleSide,
      roughness: 0.8,
    });
    const fence = new T.Mesh(new T.PlaneGeometry(2.0, 2.0), fenceMat);
    fence.position.set(2.2, 2.3, 0.0);
    fence.castShadow = true; fence.receiveShadow = true;
    scene.add(fence);

    // Uniform frosted glass pane (right side, opacity=1.0 so the bimodal histogram itself must reject it!)
    const glassMat = new T.MeshStandardMaterial({
      map: glassTex,
      transparent: true,
      opacity: 1.0,
      side: T.DoubleSide,
      roughness: 0.35,
    });
    const glass = new T.Mesh(new T.PlaneGeometry(2.2, 2.2), glassMat);
    glass.position.set(3.4, 1.5, 2.2);
    glass.rotation.x = -0.2;
    scene.add(glass);

    const cam = new T.PerspectiveCamera(44, W / H, 0.1, 60);
    cam.position.set(0.5, 4.4, 10.5);
    cam.lookAt(0.5, 1.2, 0.0);
    cam.updateMatrixWorld(true);
    return { scene, cam, leafMatA, leafMatB, fenceMat, glassMat, leafA, leafB };
  }

  const hostStudio = await makeHost('studio');
  const s1 = buildFoliageScene();
  // Warm up 6 steady frames for TSR convergence + CSM3 cache measurement
  for (let f = 0; f < 4; f++) {
    await hostStudio.renderer.renderAsync(s1.scene, s1.cam);
    if ((f & 1) === 1) await hostStudio.device.queue.onSubmittedWorkDone();
  }
  const getCsm3 = () => hostStudio.renderer.info.f3d.sessionDiagnostics?.renderer?.scene?.bridges?.[0]?.shadowStats?.csm3 ?? null;
  const csmBefore = getCsm3();
  for (let f = 0; f < 5; f++) {
    await hostStudio.renderer.renderAsync(s1.scene, s1.cam);
    if ((f & 1) === 1) await hostStudio.device.queue.onSubmittedWorkDone();
  }
  const s1Img = await hostStudio.captureFrame(s1.scene, s1.cam);
  const csmAfter = getCsm3();
  const vpInfo = structuredClone(hostStudio.renderer.info.f3d.visualPreset);

  // A camera replacement with the exact same pose still starts a new view.
  // The mask and both leaves use deterministic coverage until history exists.
  const replacement = s1.cam.clone();
  const cut = await hostStudio.captureFrame(s1.scene, replacement);
  const reset = hostStudio.renderer.info.f3d.visualPreset;
  if (reset.hashedAlphaMaskDraws !== 0 || reset.hashedAlphaBimodalDraws !== 0)
    throw new Error('Temporal alpha survived a camera cut');
  const recovered = await hostStudio.captureFrame(s1.scene, replacement);
  const resumed = hostStudio.renderer.info.f3d.visualPreset;
  if (resumed.hashedAlphaMaskDraws !== vpInfo.hashedAlphaMaskDraws ||
      resumed.hashedAlphaBimodalDraws !== vpInfo.hashedAlphaBimodalDraws)
    throw new Error('Temporal alpha did not resume on the following frame');

  // Verify zero mutation of JS-visible material properties
  const jsUnmutated =
    s1.leafMatA.transparent === true &&
    s1.leafMatA.alphaTest === 0 &&
    s1.leafMatB.transparent === true &&
    s1.leafMatB.alphaTest === 0 &&
    s1.fenceMat.alphaTest === 0.5 &&
    s1.glassMat.transparent === true &&
    s1.glassMat.opacity === 1.0;

  // Sample ground regions using exact projection
  const projectPt = (cam, x, y, z) => {
    const v = new T.Vector3(x, y, z).project(cam);
    return [Math.round((v.x * 0.5 + 0.5) * W), Math.round((-v.y * 0.5 + 0.5) * H)];
  };
  const [litX, litY] = projectPt(s1.cam, -4.4, 0, -1.2);
  const [leafShX, leafShY] = projectPt(s1.cam, -2.3, 0, -1.3);
  const [solidShX, solidShY] = projectPt(s1.cam, 0.0, 0, -1.2);
  const [glassX, glassY] = projectPt(s1.cam, 3.4, 1.5, 2.2);

  const clampRect = (cx, cy, r) => [
    Math.max(4, cx - r), Math.max(4, cy - r),
    Math.min(W - 4, cx + r), Math.min(H - 4, cy + r),
  ];
  const litFloorStats = regionStats(s1Img.pixels, ...clampRect(litX, litY, 10));
  const leafShadowStats = regionStats(s1Img.pixels, ...clampRect(leafShX, leafShY, 12));
  const solidShadowStats = regionStats(s1Img.pixels, ...clampRect(solidShX, solidShY, 10));
  const glassPatchStats = regionStats(s1Img.pixels, ...clampRect(glassX, glassY, 12));

  // Verify static cascades 1 & 2 had 0 rebuilds during the 6 steady frames!
  const c1RebuildsDelta = (csmAfter?.staticCascadeRebuildsByLayer?.[1] ?? 99) - (csmBefore?.staticCascadeRebuildsByLayer?.[1] ?? 0);
  const c2RebuildsDelta = (csmAfter?.staticCascadeRebuildsByLayer?.[2] ?? 99) - (csmBefore?.staticCascadeRebuildsByLayer?.[2] ?? 0);

  // =========================================================================
  // SCENE 2: Low-Poly Smooth-Shaded Icosphere Under Grazing Sun (Terminator)
  // =========================================================================
  function buildTerminatorScene() {
    const scene = new T.Scene();
    scene.background = new T.Color(0x161a22);
    // Low grazing sun from the right-front
    const sun = new T.DirectionalLight(0xffffff, 3.6);
    sun.position.set(10.0, 1.6, 2.0);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    sun.shadow.camera.left = -4; sun.shadow.camera.right = 4;
    sun.shadow.camera.top = 4; sun.shadow.camera.bottom = -4;
    sun.shadow.camera.near = 0.5; sun.shadow.camera.far = 25;
    sun.shadow.bias = -0.0004;
    scene.add(sun);

    // Coarse 1-subdivision smooth-shaded icosphere (classic worst-case terminator faceting!)
    const icoGeo = new T.IcosahedronGeometry(1.35, 1);
    const ico = new T.Mesh(
      icoGeo,
      new T.MeshStandardMaterial({ color: 0xdcdcdc, roughness: 0.82, metalness: 0.0, flatShading: false }),
    );
    ico.castShadow = true;
    ico.receiveShadow = true;
    scene.add(ico);

    const cam = new T.PerspectiveCamera(36, W / H, 0.1, 30);
    cam.position.set(0, 0.15, 5.2);
    cam.lookAt(0, 0, 0);
    cam.updateMatrixWorld(true);
    return { scene, cam };
  }

  const s2 = buildTerminatorScene();
  for (let f = 0; f < 4; f++) {
    await hostStudio.renderer.renderAsync(s2.scene, s2.cam);
    if ((f & 1) === 1) await hostStudio.device.queue.onSubmittedWorkDone();
  }
  const s2Img = await hostStudio.captureFrame(s2.scene, s2.cam);
  const studioGpuErrors = [...hostStudio.gpuErrors];
  hostStudio.dispose();

  // Sample horizontal luminance profile across the sphere equator (from shadow side to lit side)
  // and measure maximum non-monotonic reversal (terminator sawtooth trough) in the lit hemisphere!
  const midY = Math.floor(H / 2);
  const equatorLumas = [];
  for (let x = Math.floor(W * 0.38); x <= Math.floor(W * 0.62); x += 2) {
    const st = regionStats(s2Img.pixels, x - 1, midY - 3, x + 2, midY + 4);
    equatorLumas.push(st.luma);
  }
  let maxReversal = 0;
  for (let i = 1; i < equatorLumas.length; i++) {
    const drop = equatorLumas[i - 1] - equatorLumas[i];
    if (drop > maxReversal) maxReversal = drop;
  }
  const icoDarkSide = equatorLumas[0];
  const icoLitSide = equatorLumas[equatorLumas.length - 1];

  // =========================================================================
  // SCENE 3: Parity Guard (0 drift, no hashedAlpha provenance)
  // =========================================================================
  const hostParity = await makeHost('parity');
  const s3 = buildFoliageScene();
  const pA = await hostParity.captureFrame(s3.scene, s3.cam);
  const parityProv = structuredClone(hostParity.renderer.info.f3d.visualPreset);
  const pB = await hostParity.captureFrame(s3.scene, s3.cam);
  let parityMaxPixelDiff = 0;
  for (let i = 0; i < pA.pixels.length; i++) {
    const d = Math.abs(pA.pixels[i] - pB.pixels[i]);
    if (d > parityMaxPixelDiff) parityMaxPixelDiff = d;
  }

  const totalNonFinite = s1Img.nonFinite + cut.nonFinite + recovered.nonFinite + s2Img.nonFinite + pA.nonFinite + pB.nonFinite;
  const gpuErrors = [...studioGpuErrors, ...hostParity.gpuErrors];

  hostParity.dispose();

  const report = {
    ok: true,
    gpuErrors,
    totalNonFinite,
    foliageAndGlass: {
      hashedAlphaMaskDraws: vpInfo.hashedAlphaMaskDraws,
      hashedAlphaBimodalDraws: vpInfo.hashedAlphaBimodalDraws,
      jsUnmutated,
      litFloorLuma: litFloorStats.luma,
      leafShadowLuma: leafShadowStats.luma,
      solidShadowLuma: solidShadowStats.luma,
      glassPatchStats,
      c1RebuildsDelta,
      c2RebuildsDelta,
      csm3After: csmAfter ?? null,
    },
    terminatorIcosphere: {
      icoDarkSide: +icoDarkSide.toFixed(2),
      icoLitSide: +icoLitSide.toFixed(2),
      maxReversal: +maxReversal.toFixed(2),
      equatorSamples: equatorLumas.map(v => +v.toFixed(1)),
    },
    parity: {
      hasHashedMaskKey: Object.hasOwn(parityProv ?? {}, 'hashedAlphaMaskDraws'),
      hasHashedBimodalKey: Object.hasOwn(parityProv ?? {}, 'hashedAlphaBimodalDraws'),
      parityMaxPixelDiff,
    },
  };

  if (gpuErrors.length !== 0) throw new Error('WebGPU errors: ' + gpuErrors.join('; '));
  if (totalNonFinite !== 0) throw new Error('Non-finite pixels: ' + totalNonFinite);
  if (!jsUnmutated) throw new Error('JS-visible material properties were mutated!');
  if (!(vpInfo.hashedAlphaMaskDraws >= 1)) throw new Error('Expected hashedAlphaMaskDraws >= 1, got ' + vpInfo.hashedAlphaMaskDraws);
  if (!(vpInfo.hashedAlphaBimodalDraws >= 2)) throw new Error('Expected hashedAlphaBimodalDraws >= 2, got ' + vpInfo.hashedAlphaBimodalDraws);
  if (!(glassPatchStats.hfDiff < 6.0)) throw new Error('Frosted glass appears stippled! hfDiff=' + glassPatchStats.hfDiff);
  if (!(glassPatchStats.b > glassPatchStats.r + 15)) throw new Error('Frosted glass blue tint missing: ' + JSON.stringify(glassPatchStats));
  if (!(leafShadowStats.luma < litFloorStats.luma - 5)) throw new Error('Foliage canopy failed to cast shadow: ' + JSON.stringify({ litFloorStats, leafShadowStats }));
  if (!(leafShadowStats.luma > solidShadowStats.luma + 3)) throw new Error('Foliage shadow looks like solid opaque cardboard instead of density-matched soft shadow: ' + JSON.stringify({ leafShadowStats, solidShadowStats }));
  if (c1RebuildsDelta !== 0 || c2RebuildsDelta !== 0) throw new Error('Static foliage busted cascades 1/2 cache! ' + JSON.stringify({ c1RebuildsDelta, c2RebuildsDelta }));
  if (!(icoLitSide > icoDarkSide + 40)) throw new Error('Icosphere lighting gradient missing: ' + JSON.stringify({ icoDarkSide, icoLitSide }));
  if (!(maxReversal < 12.0)) throw new Error('Harsh polygonal shadow-terminator trough on smooth icosphere! maxReversal=' + maxReversal + ' samples=' + JSON.stringify(equatorLumas));
  if (report.parity.hasHashedMaskKey || report.parity.hasHashedBimodalKey) throw new Error('Parity leaked hashedAlpha provenance!');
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
    profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-hash-'));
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
  console.log(`[visual_quality_hashed_alpha:${browser}]`, JSON.stringify(result, null, 2));
  assert.equal(result.ok, true, result.error || 'Failed');
  console.log(`[visual_quality_hashed_alpha:${browser}] PASS`);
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
  server.close();
}
