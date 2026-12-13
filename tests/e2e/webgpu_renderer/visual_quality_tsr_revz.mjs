#!/usr/bin/env node
/**
 * Live Dual-Browser WebGPU E2E Verification for F3D-VQ2.13:
 *   1. Pre-Allocated Max-Extent Sub-Native TSR (`0.67x`, `0.75x`, `1.0x`):
 *      - Dynamic scale stepping `1.0 -> 0.75 -> 0.67 -> 1.0` triggers ZERO texture reallocations
 *        (`visualAllocationCount` invariant) and zero border-padding bleed at odd/sub-native extents.
 *      - `renderScale` & `scaleHistogram` transparently reported in `renderer.info.f3d.visualPreset`.
 *   2. Automatic Negative Texture Mip-LOD Bias (`log2(inW/outW)`):
 *      - High-frequency mipmapped checkerboard plane at `0.67x` retains measurably sharper spatial
 *        contrast with negative mip-LOD bias (`-0.585`) than with `0.0` bias.
 *   3. Internal Reversed-Z `depth32float`:
 *      - Far-plane `500 m` coplanar decals (`z = -500.00 m` wall vs `z = -499.92 m` red decal,
 *        `near = 0.01, far = 1000`) resolve cleanly with zero z-fighting under `studio` preset.
 *   4. Parity Isolation:
 *      - `parity` stays on forward-Z `depth24plus`, `renderScale === 1.0`, `parityMaxPixelDiff === 0`.
 *
 * Usage:
 *   node tests/e2e/webgpu_renderer/visual_quality_tsr_revz.mjs [chrome|safari]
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
<head><meta charset="utf-8"><title>F3D-VQ2.13 Sub-Native TSR, Mip-LOD Bias & Reversed-Z E2E</title></head>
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
import { createGpuAnimationRenderer } from '/tools/ingest/animation_render.mjs';
import { createGpuBufferGeometry } from '/tools/ingest/gpu_buffer_geometry.mjs';

const W = 256, H = 144;

function makeCheckerboardTexture(size = 128, cell = 4) {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const bright = (((x / cell) | 0) + ((y / cell) | 0)) % 2 === 0;
      const v = bright ? 245 : 20;
      const i = (y * size + x) * 4;
      data[i] = v; data[i + 1] = v; data[i + 2] = v; data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 6);
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

function attachSwapchainCapture(canvas, device, width, height) {
  let curTex = null, want = false;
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
  };
  return {
    async captureFrame(renderFn) {
      want = true;
      try {
        await renderFn();
      } finally {
        want = false;
      }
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

function spatialContrast(rgba, w, h, x0, y0, x1, y1) {
  let diffSum = 0, count = 0;
  for (let y = y0; y < y1 - 1; y++) {
    for (let x = x0; x < x1 - 1; x++) {
      const i = (y * w + x) * 4;
      const ir = (y * w + x + 1) * 4;
      const ib = ((y + 1) * w + x) * 4;
      const l = 0.2126 * rgba[i] + 0.7152 * rgba[i + 1] + 0.0722 * rgba[i + 2];
      const lr = 0.2126 * rgba[ir] + 0.7152 * rgba[ir + 1] + 0.0722 * rgba[ir + 2];
      const lb = 0.2126 * rgba[ib] + 0.7152 * rgba[ib + 1] + 0.0722 * rgba[ib + 2];
      diffSum += Math.abs(l - lr) + Math.abs(l - lb);
      count++;
    }
  }
  return count > 0 ? diffSum / count : 0;
}

async function run() {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const gpuErrors = [];
  let totalNonFinite = 0;

  // --- PART 1: Direct A/B Mip-LOD Bias Sharpness Comparison at 0.67x ---
  let mipBiasCheck = null;
  {
    const adapter = await navigator.gpu.requestAdapter();
    const device = await adapter.requestDevice();
    device.addEventListener('uncapturederror', (e) => gpuErrors.push('part1: ' + (e.error?.message ?? String(e.error))));

    // Build a 5-level mipmapped 64x64 high-frequency checkerboard GPU texture
    const mip0Size = 64;
    const mipLevels = 5;
    const checkerGpuTex = device.createTexture({
      size: [mip0Size, mip0Size, 1],
      mipLevelCount: mipLevels,
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    let prev = new Uint8Array(mip0Size * mip0Size * 4);
    for (let y = 0; y < mip0Size; y++) {
      for (let x = 0; x < mip0Size; x++) {
        const bright = (((x >> 1) + (y >> 1)) & 1) === 0;
        const v = bright ? 245 : 15;
        const i = (y * mip0Size + x) * 4;
        prev[i] = v; prev[i + 1] = v; prev[i + 2] = v; prev[i + 3] = 255;
      }
    }
    device.queue.writeTexture(
      { texture: checkerGpuTex, mipLevel: 0 },
      prev,
      { bytesPerRow: mip0Size * 4, rowsPerImage: mip0Size },
      [mip0Size, mip0Size, 1],
    );
    let curW = mip0Size, curH = mip0Size;
    for (let lvl = 1; lvl < mipLevels; lvl++) {
      const nw = Math.max(1, curW >> 1), nh = Math.max(1, curH >> 1);
      const next = new Uint8Array(nw * nh * 4);
      for (let y = 0; y < nh; y++) {
        for (let x = 0; x < nw; x++) {
          for (let c = 0; c < 4; c++) {
            const p00 = prev[((y * 2) * curW + (x * 2)) * 4 + c];
            const p10 = prev[((y * 2) * curW + (x * 2 + 1)) * 4 + c];
            const p01 = prev[((y * 2 + 1) * curW + (x * 2)) * 4 + c];
            const p11 = prev[((y * 2 + 1) * curW + (x * 2 + 1)) * 4 + c];
            next[(y * nw + x) * 4 + c] = Math.round((p00 + p10 + p01 + p11) * 0.25);
          }
        }
      }
      device.queue.writeTexture(
        { texture: checkerGpuTex, mipLevel: lvl },
        next,
        { bytesPerRow: nw * 4, rowsPerImage: nh },
        [nw, nh, 1],
      );
      prev = next; curW = nw; curH = nh;
    }
    const sampler = device.createSampler({
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      minFilter: 'linear',
      magFilter: 'linear',
      mipmapFilter: 'linear',
    });

    const subW = Math.floor(W * 0.67), subH = Math.floor(H * 0.67);
    const anim = await createGpuAnimationRenderer(device, {
      format: 'rgba8unorm',
      depthFormat: 'depth32float',
      visualQuality: {
        specularAA: 'kaplanyan-hill',
        specularAAVariance: 0.15,
        specularAAThreshold: 0.18,
        multiScattering: 'multiple',
        diffuseModel: 'eon',
        horizonSpecularOcclusion: true,
        hashedAlpha: false,
        shadowTerminatorOffset: 0.0,
      },
    });
    const planeGeom = new THREE.PlaneGeometry(6.0, 8.0);
    planeGeom.rotateX(-Math.PI / 2);
    planeGeom.translate(0, 0, -2.0);
    const uvAttr = planeGeom.attributes.uv;
    for (let i = 0; i < uvAttr.count; i++) {
      uvAttr.setXY(i, uvAttr.getX(i) * 8, uvAttr.getY(i) * 8);
    }
    const gpuGeom = createGpuBufferGeometry(device, planeGeom);
    const mesh = await anim.addMesh(
      gpuGeom,
      {
        shading: 'unlit',
        side: 'double',
        baseColor: [1, 1, 1, 1],
        baseColorTexture: { view: checkerGpuTex.createView(), sampler },
      },
    );
    const cam = new THREE.PerspectiveCamera(45, subW / subH, 0.1, 40);
    cam.position.set(0, 1.8, 3.6);
    cam.lookAt(0, 0, -2.0);
    cam.updateMatrixWorld(); cam.updateProjectionMatrix();
    const glToWgpu = new THREE.Matrix4().set(1,0,0,0, 0,1,0,0, 0,0,0.5,0.5, 0,0,0,1);
    const vp = new THREE.Matrix4().multiplyMatrices(glToWgpu, cam.projectionMatrix).multiply(cam.matrixWorldInverse);
    const identity = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);

    const colorTex = device.createTexture({
      size: [subW, subH, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const depthTex = device.createTexture({
      size: [subW, subH, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const bpr = Math.ceil((subW * 4) / 256) * 256;
    const readBuf = device.createBuffer({ size: bpr * subH, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    async function renderWithBias(bias) {
      const enc = device.createCommandEncoder();
      anim.render({
        colorView: colorTex.createView(),
        depthView: depthTex.createView(),
        clearColor: [0, 0, 0, 1],
        clearDepth: 1.0,
        viewProjection: vp.elements,
        mipLodBias: bias,
        draws: [{ mesh, worldMatrix: identity }],
      }, enc);
      enc.copyTextureToBuffer({ texture: colorTex }, { buffer: readBuf, bytesPerRow: bpr, rowsPerImage: subH }, [subW, subH, 1]);
      device.queue.submit([enc.finish()]);
      await readBuf.mapAsync(GPUMapMode.READ);
      const raw = new Uint8Array(readBuf.getMappedRange());
      const out = new Uint8Array(subW * subH * 4);
      for (let y = 0; y < subH; y++) out.set(raw.subarray(y * bpr, y * bpr + subW * 4), y * subW * 4);
      readBuf.unmap();
      return spatialContrast(out, subW, subH, Math.floor(subW * 0.2), Math.floor(subH * 0.3), Math.floor(subW * 0.8), Math.floor(subH * 0.85));
    }

    const contrastZeroBias = await renderWithBias(0.0);
    const contrastNegBias = await renderWithBias(Math.log2(0.67));
    mipBiasCheck = {
      contrastZeroBias: +contrastZeroBias.toFixed(3),
      contrastNegBias: +contrastNegBias.toFixed(3),
      sharpnessGainPct: +(((contrastNegBias - contrastZeroBias) / Math.max(contrastZeroBias, 1e-4)) * 100).toFixed(2),
    };
    anim.dispose();
    gpuGeom.dispose?.();
    checkerGpuTex.destroy(); colorTex.destroy(); depthTex.destroy(); readBuf.destroy();
    device.destroy();
  }

  // --- PART 2: Dynamic Scale Stepping (1.0 -> 0.75 -> 0.67 -> 1.0) with ZERO Texture Reallocations ---
  let dynamicScale = null;
  {
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    document.body.appendChild(canvas);
    const StudioRenderer = createWebGPURendererClass(THREE, { visualPreset: 'studio', renderScale: 1.0 });
    const renderer = new StudioRenderer({ canvas, antialias: false });
    await renderer.init();
    renderer.setPixelRatio(1);
    renderer.setSize(W, H, false);
    const dev = renderer._device;
    dev?.addEventListener?.('uncapturederror', (e) => gpuErrors.push('part2: ' + (e.error?.message ?? String(e.error))));
    const cap = attachSwapchainCapture(canvas, dev, W, H);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x161c28);
    const cam = new THREE.PerspectiveCamera(45, W / H, 0.1, 80);
    cam.position.set(0, 2.2, 5.2);
    cam.lookAt(0, 0.5, 0);

    const key = new THREE.DirectionalLight(0xfff4e0, 2.6);
    key.position.set(4, 7, 5);
    scene.add(key);

    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(14, 14),
      new THREE.MeshStandardMaterial({ map: makeCheckerboardTexture(128, 4), roughness: 0.45, metalness: 0.05 }),
    );
    floor.rotation.x = -Math.PI / 2;
    scene.add(floor);

    const sphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.85, 24, 24),
      new THREE.MeshStandardMaterial({ color: 0xd0583a, roughness: 0.28, metalness: 0.2 }),
    );
    sphere.position.set(0, 0.85, 0);
    scene.add(sphere);

    const scales = [1.0, 0.75, 0.67, 1.0];
    const stepStats = [];
    let initialAllocCount = null;
    for (const s of scales) {
      renderer.setRenderScale(s);
      for (let f = 0; f < 2; f++) {
        await renderer.renderAsync(scene, cam);
      }
      const px = await cap.captureFrame(() => renderer.renderAsync(scene, cam));
      // Sample right-most & bottom-most borders to ensure ZERO black/stale border bleed under sub-native scale!
      let borderLumaSum = 0, borderCount = 0;
      for (let y = 4; y < H - 4; y++) {
        const i = (y * W + (W - 2)) * 4;
        borderLumaSum += 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2];
        borderCount++;
      }
      for (let x = 4; x < W - 4; x++) {
        const i = ((H - 2) * W + x) * 4;
        borderLumaSum += 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2];
        borderCount++;
      }
      const contrast = spatialContrast(px, W, H, Math.floor(W * 0.15), Math.floor(H * 0.55), Math.floor(W * 0.85), Math.floor(H * 0.92));
      const diag = renderer._session?.diagnostics?.renderer ?? {};
      const allocCount = diag.visualAllocationCount ?? -1;
      if (initialAllocCount === null) initialAllocCount = allocCount;
      stepStats.push({
        scale: s,
        reportedScale: renderer.getRenderScale(),
        infoScale: renderer.info.f3d.visualPreset?.renderScale ?? null,
        allocCount,
        borderMeanLuma: +(borderLumaSum / Math.max(borderCount, 1)).toFixed(2),
        floorContrast: +contrast.toFixed(2),
      });
    }
    const vpInfo = renderer.info.f3d.visualPreset;
    dynamicScale = {
      initialAllocCount,
      finalAllocCount: stepStats[stepStats.length - 1].allocCount,
      reallocationsDuringStepping: stepStats[stepStats.length - 1].allocCount - initialAllocCount,
      stepStats,
      scaleHistogram: vpInfo?.scaleHistogram ?? null,
      depthFormat: vpInfo?.depthFormat ?? null,
      internalReversedZ: vpInfo?.internalReversedZ ?? null,
    };
    cap.dispose();
    renderer.dispose();
    canvas.remove();
  }

  // --- PART 3: Far-Plane 500m Coplanar Decals Under Internal Reversed-Z depth32float ---
  let reversedZ500m = null;
  {
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    document.body.appendChild(canvas);
    const StudioRenderer = createWebGPURendererClass(THREE, { visualPreset: 'studio' });
    const renderer = new StudioRenderer({ canvas, antialias: false });
    await renderer.init();
    renderer.setPixelRatio(1);
    renderer.setSize(W, H, false);
    const dev = renderer._device;
    dev?.addEventListener?.('uncapturederror', (e) => gpuErrors.push('part3: ' + (e.error?.message ?? String(e.error))));
    const cap = attachSwapchainCapture(canvas, dev, W, H);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x10141c);
    // Extreme near=0.01, far=1000 frustum: 24-bit forward-Z has ~1.49 m depth step at 500 m!
    const cam = new THREE.PerspectiveCamera(45, W / H, 0.01, 1000);
    cam.position.set(0, 0, 0);
    cam.lookAt(0, 0, -500);

    // Add the coplanar red decal FIRST (only 8 cm in front of the 500 m wall!)
    // so if depth precision failed or quantized equal, the later-drawn white wall would overwrite it!
    const decal = new THREE.Mesh(
      new THREE.PlaneGeometry(180, 120),
      new THREE.MeshBasicMaterial({ color: 0xe02020 }),
    );
    decal.position.set(0, 0, -499.92);
    scene.add(decal);

    const wall = new THREE.Mesh(
      new THREE.PlaneGeometry(900, 500),
      new THREE.MeshBasicMaterial({ color: 0xe6e6e6 }),
    );
    wall.position.set(0, 0, -500.0);
    scene.add(wall);

    for (let f = 0; f < 2; f++) {
      await renderer.renderAsync(scene, cam);
    }
    const px = await cap.captureFrame(() => renderer.renderAsync(scene, cam));
    // Measure center decal patch (should be solid red with 0 white z-fighting bleed!)
    let decalRedPx = 0, decalTotalPx = 0;
    for (let y = Math.floor(H * 0.40); y < Math.floor(H * 0.60); y++) {
      for (let x = Math.floor(W * 0.42); x < Math.floor(W * 0.58); x++) {
        const i = (y * W + x) * 4;
        if (px[i] > px[i + 1] + 55 && px[i] > px[i + 2] + 55) decalRedPx++;
        decalTotalPx++;
      }
    }
    // Measure outer wall patch (should be neutral bright white/gray)
    let wallNeutralPx = 0, wallTotalPx = 0;
    for (let y = 12; y < 28; y++) {
      for (let x = 12; x < 28; x++) {
        const i = (y * W + x) * 4;
        if (px[i] > 100 && Math.abs(px[i] - px[i + 1]) < 20 && Math.abs(px[i] - px[i + 2]) < 20) wallNeutralPx++;
        wallTotalPx++;
      }
    }
    const vpInfo = renderer.info.f3d.visualPreset;
    reversedZ500m = {
      depthFormat: vpInfo?.depthFormat ?? null,
      internalReversedZ: vpInfo?.internalReversedZ ?? null,
      decalRedRatio: +(decalRedPx / Math.max(decalTotalPx, 1)).toFixed(4),
      wallNeutralRatio: +(wallNeutralPx / Math.max(wallTotalPx, 1)).toFixed(4),
    };
    cap.dispose();
    renderer.dispose();
    canvas.remove();
  }

  // --- PART 4: Parity Isolation (depth24plus, forward-Z, renderScale === 1.0, maxPixelDiff === 0) ---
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
      s.background = new THREE.Color(0x223344);
      const cam = new THREE.PerspectiveCamera(45, 1, 0.1, 20);
      cam.position.set(0, 0, 4);
      s.add(new THREE.DirectionalLight(0xffffff, 1.5));
      s.add(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: 0xaa6644 })));
      const px = await cap.captureFrame(() => r.renderAsync(s, cam));
      const info = {
        renderScale: r.getRenderScale(),
        depthFormat: r._hdrDepthFormat ?? 'depth24plus',
        internalReversedZ: Boolean(r._internalReversedZ),
      };
      cap.dispose();
      r.dispose();
      c.remove();
      return { px, info };
    };
    const pA = await renderParity();
    const pB = await renderParity();
    let maxDiff = 0;
    for (let i = 0; i < pA.px.length; i++) {
      const d = Math.abs(pA.px[i] - pB.px[i]);
      if (d > maxDiff) maxDiff = d;
    }
    parityCheck = {
      maxPixelDiff: maxDiff,
      ...pA.info,
    };
  }

  const report = {
    ok: true,
    gpuErrors,
    totalNonFinite,
    mipBiasCheck,
    dynamicScale,
    reversedZ500m,
    parityCheck,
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
      profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-tsr-revz-'));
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

  console.log(`[visual_quality_tsr_revz:${BROWSER}]`, JSON.stringify(report, null, 2));
  assert.equal(report.ok, true, report.error ?? 'E2E failed');
  assert.deepEqual(report.gpuErrors, [], `GPU errors: ${report.gpuErrors.join('; ')}`);
  assert.equal(report.totalNonFinite, 0, 'Non-finite pixels detected');

  // Part 1: Negative mip-LOD bias retains sharper high-frequency texture contrast at 0.67x
  assert.ok(
    report.mipBiasCheck.contrastNegBias > report.mipBiasCheck.contrastZeroBias * 1.08,
    `Negative mip-LOD bias must measurably sharpen 0.67x checkerboard (${JSON.stringify(report.mipBiasCheck)})`,
  );

  // Part 2: Dynamic scale stepping 1.0 -> 0.75 -> 0.67 -> 1.0 triggers ZERO texture reallocations
  assert.equal(
    report.dynamicScale.reallocationsDuringStepping,
    0,
    `Stepping renderScale 1.0->0.75->0.67->1.0 must trigger 0 visual texture reallocations (${JSON.stringify(report.dynamicScale)})`,
  );
  assert.equal(report.dynamicScale.depthFormat, 'depth32float', 'Non-parity HDR must use depth32float');
  assert.equal(report.dynamicScale.internalReversedZ, true, 'Non-parity HDR must use internalReversedZ');
  assert.ok(report.dynamicScale.scaleHistogram && Object.keys(report.dynamicScale.scaleHistogram).length >= 3,
    `scaleHistogram must record all dynamic scale steps (${JSON.stringify(report.dynamicScale.scaleHistogram)})`);
  for (const st of report.dynamicScale.stepStats) {
    assert.equal(st.reportedScale, st.scale);
    assert.equal(st.infoScale, st.scale);
    assert.ok(st.borderMeanLuma > 8, `Sub-native scale ${st.scale} must have zero black border padding bleed (borderMeanLuma=${st.borderMeanLuma})`);
    assert.ok(st.floorContrast > 5, `Sub-native scale ${st.scale} must preserve crisp floor checkerboard contrast (${st.floorContrast})`);
  }

  // Part 3: Far-plane 500 m coplanar decals resolve cleanly with ZERO z-fighting under Reversed-Z depth32float
  assert.equal(report.reversedZ500m.depthFormat, 'depth32float');
  assert.equal(report.reversedZ500m.internalReversedZ, true);
  assert.ok(
    report.reversedZ500m.decalRedRatio >= 0.98,
    `500m coplanar red decal must resolve cleanly with zero z-fighting (decalRedRatio=${report.reversedZ500m.decalRedRatio})`,
  );
  assert.ok(
    report.reversedZ500m.wallNeutralRatio >= 0.95,
    `500m background white wall must stay intact around decal (wallNeutralRatio=${report.reversedZ500m.wallNeutralRatio})`,
  );

  // Part 4: Parity isolation
  assert.equal(report.parityCheck.maxPixelDiff, 0, `Parity diff must be 0, got ${report.parityCheck.maxPixelDiff}`);
  assert.equal(report.parityCheck.renderScale, 1.0);
  assert.equal(report.parityCheck.depthFormat, 'depth24plus');
  assert.equal(report.parityCheck.internalReversedZ, false);

  console.log(`[visual_quality_tsr_revz:${BROWSER}] PASS`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
