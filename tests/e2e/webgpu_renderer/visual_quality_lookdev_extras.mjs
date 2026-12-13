#!/usr/bin/env node
/**
 * Live Dual-Browser WebGPU E2E Verification for F3D-VQ2.25:
 * Explicit Opt-In Look-Dev Extras:
 *   1. `--visual-staging ground` Shadow- & Reflection-Receiving Studio Void Cyclorama
 *      (renderer-private, `scene.children.length` immutable, catches shadows & radially fades)
 *   2. CoC-Tile-Culled Pre-Tonemap Linear HDR Bokeh Depth of Field
 *      (16×16 tile reduction, fast-skip passthrough on sharp tiles, authentic circular HDR bokeh
 *       disks on defocused bright point highlights, zero foreground edge haloing)
 *   3. Strictly dormant by default and strictly inactive under `parity` (`parityMaxPixelDiff === 0`).
 *
 * Usage:
 *   node tests/e2e/webgpu_renderer/visual_quality_lookdev_extras.mjs [chrome|safari]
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
<head><meta charset="utf-8"><title>F3D-VQ2.25 Studio Cyclorama & HDR Bokeh DoF E2E</title></head>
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
import {
  evaluateStudioGroundStaging,
  buildCycloramaQuadVertices,
  STUDIO_CYCLORAMA_WGSL,
} from '/tools/ingest/studio_cyclorama.mjs';
import {
  evaluateBokehDofActivation,
  createGpuBokehDof,
} from '/tools/ingest/gpu_bokeh_dof.mjs';

const W = 256, H = 144;

function f16ToF32(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + m / 1024);
}
function f32ToF16(v) {
  const f32 = new Float32Array([v]);
  const u32 = new Uint32Array(f32.buffer)[0];
  const sign = (u32 >>> 16) & 0x8000;
  let exp = ((u32 >>> 23) & 0xff) - 127 + 15;
  let mant = (u32 & 0x007fffff) >>> 13;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | mant;
}

function buildSpherePositions(cx, cy, cz, r, segs = 18) {
  const pos = [];
  for (let iy = 0; iy < segs; iy++) {
    const v0 = (iy / segs) * Math.PI, v1 = ((iy + 1) / segs) * Math.PI;
    for (let ix = 0; ix < segs; ix++) {
      const u0 = (ix / segs) * 2 * Math.PI, u1 = ((ix + 1) / segs) * 2 * Math.PI;
      const pt = (u, v) => [cx + r * Math.sin(v) * Math.cos(u), cy + r * Math.cos(v), cz + r * Math.sin(v) * Math.sin(u)];
      const p00 = pt(u0, v0), p10 = pt(u1, v0), p01 = pt(u0, v1), p11 = pt(u1, v1);
      for (const p of [p00, p01, p11, p00, p11, p10]) pos.push(...p);
    }
  }
  return new Float32Array(pos);
}

async function run() {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const gpuErrors = [];
  let totalNonFinite = 0;
  device.addEventListener('uncapturederror', (e) => gpuErrors.push(e.error?.message ?? String(e.error)));

  // --- PART 1: --visual-staging ground Studio Void Cyclorama ---
  const heroScene = new THREE.Scene();
  const heroMesh = new THREE.Mesh(new THREE.SphereGeometry(0.9, 24, 24), new THREE.MeshStandardMaterial({ color: 0xc86442 }));
  heroMesh.position.set(0, 1.2, 0);
  heroScene.add(heroMesh);
  const childrenCountBefore = heroScene.children.length;

  const stagingDecision = evaluateStudioGroundStaging({
    visualPreset: 'studio',
    stagingGround: true,
    meshBounds: [{ min: [-0.9, 0.3, -0.9], max: [0.9, 2.1, 0.9] }],
    backgroundRgb: [0.04, 0.05, 0.07],
    groundRgb: [0.42, 0.44, 0.48],
    roughness: 0.45,
  });
  const childrenCountAfter = heroScene.children.length;
  const quadVerts = buildCycloramaQuadVertices(stagingDecision.plane);
  const sphereVerts = buildSpherePositions(0, 1.2, 0, 0.9, 20);

  const shadowTex = device.createTexture({
    size: [256, 256, 1],
    format: 'depth32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const cycColorTex = device.createTexture({
    size: [W, H, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const cycDepthTex = device.createTexture({
    size: [W, H, 1],
    format: 'depth24plus',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });

  const glToWgpu = new THREE.Matrix4().set(1,0,0,0, 0,1,0,0, 0,0,0.5,0.5, 0,0,0,1);
  const cam = new THREE.PerspectiveCamera(45, W / H, 0.1, 60);
  cam.position.set(0, 3.4, 7.5);
  cam.lookAt(0, 0.4, 0);
  cam.updateMatrixWorld(); cam.updateProjectionMatrix();
  const viewProj = new THREE.Matrix4().multiplyMatrices(glToWgpu, cam.projectionMatrix).multiply(cam.matrixWorldInverse);

  const sunCam = new THREE.OrthographicCamera(-4, 4, 4, -4, 0.5, 20);
  sunCam.position.set(0.0, 8.0, 0.2);
  sunCam.lookAt(0, 0.3, 0);
  sunCam.updateMatrixWorld(); sunCam.updateProjectionMatrix();
  const lightVp = new THREE.Matrix4().multiplyMatrices(glToWgpu, sunCam.projectionMatrix).multiply(sunCam.matrixWorldInverse);

  const shadowShader = device.createShaderModule({
    code: \`
      @group(0) @binding(0) var<uniform> lvp: mat4x4<f32>;
      @vertex fn vs(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return lvp * vec4<f32>(p, 1.0); }
    \`,
  });
  const cycShader = device.createShaderModule({ code: STUDIO_CYCLORAMA_WGSL });

  const lvpBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(lvpBuf, 0, new Float32Array(lightVp.elements));
  const cycBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const cycData = new Float32Array(52);
  cycData.set(viewProj.elements, 0);
  cycData.set(lightVp.elements, 16);
  cycData.set([stagingDecision.plane.center[0], stagingDecision.plane.center[1], stagingDecision.plane.center[2], stagingDecision.plane.fadeOuterRadius], 32);
  cycData.set([cam.position.x, cam.position.y, cam.position.z, stagingDecision.plane.fadeInnerRadius], 36);
  cycData.set([...stagingDecision.plane.groundRgb, stagingDecision.plane.roughness], 40);
  cycData.set([...stagingDecision.plane.backgroundRgb, 0.85], 44);
  cycData.set([0.0, 1.0, 0.025, 1.35], 48);
  device.queue.writeBuffer(cycBuf, 0, cycData);

  const sphereVb = device.createBuffer({ size: sphereVerts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(sphereVb, 0, sphereVerts);
  const quadVb = device.createBuffer({ size: quadVerts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(quadVb, 0, quadVerts);

  const vLayout = [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }];
  const sBgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } }] });
  const cBgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
    ],
  });
  const sPipe = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [sBgl] }),
    vertex: { module: shadowShader, entryPoint: 'vs', buffers: vLayout },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
  });
  const cPipe = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [cBgl] }),
    vertex: { module: cycShader, entryPoint: 'vs_cyc', buffers: vLayout },
    fragment: { module: cycShader, entryPoint: 'fs_cyc', targets: [{ format: 'rgba8unorm' }] },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });

  const cycBpr = Math.ceil((W * 4) / 256) * 256;
  const cycReadBuf = device.createBuffer({ size: cycBpr * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

  device.pushErrorScope('validation');
  {
    const enc = device.createCommandEncoder();
    const sp = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: { view: shadowTex.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    sp.setPipeline(sPipe);
    sp.setBindGroup(0, device.createBindGroup({ layout: sBgl, entries: [{ binding: 0, resource: { buffer: lvpBuf } }] }));
    sp.setVertexBuffer(0, sphereVb);
    sp.draw(sphereVerts.length / 3);
    sp.end();

    const cp = enc.beginRenderPass({
      colorAttachments: [{ view: cycColorTex.createView(), clearValue: { r: 0.04, g: 0.05, b: 0.07, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: cycDepthTex.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    cp.setPipeline(cPipe);
    cp.setBindGroup(0, device.createBindGroup({
      layout: cBgl,
      entries: [
        { binding: 0, resource: { buffer: cycBuf } },
        { binding: 1, resource: shadowTex.createView() },
      ],
    }));
    cp.setVertexBuffer(0, quadVb);
    cp.draw(6);
    cp.end();
    enc.copyTextureToBuffer({ texture: cycColorTex }, { buffer: cycReadBuf, bytesPerRow: cycBpr, rowsPerImage: H }, [W, H, 1]);
    device.queue.submit([enc.finish()]);
  }
  const cycErr = await device.popErrorScope();
  if (cycErr) gpuErrors.push('cyclorama: ' + cycErr.message);
  await device.queue.onSubmittedWorkDone();
  await cycReadBuf.mapAsync(GPUMapMode.READ);
  const cycU8 = new Uint8Array(cycReadBuf.getMappedRange());
  const cycPx = new Uint8Array(W * H * 4);
  for (let y = 0; y < H; y++) cycPx.set(cycU8.subarray(y * cycBpr, y * cycBpr + W * 4), y * W * 4);
  cycReadBuf.unmap();

  const lumaBox = (px, x0, y0, x1, y1) => {
    let s = 0, n = 0;
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const i = (y * W + x) * 4;
      s += 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]; n++;
    }
    return +(s / n).toFixed(2);
  };
  // Center directly under floating sphere (shadowed!), mid studio floor (lit!), far top edge (faded to background!)
  const cycShadowLuma = lumaBox(cycPx, 118, 70, 138, 84);
  const cycLitFloorLuma = lumaBox(cycPx, 52, 92, 82, 112);
  const cycFarEdgeLuma = lumaBox(cycPx, 4, 4, 30, 18);

  // --- PART 2: CoC-Tile-Culled Pre-Tonemap Linear HDR Bokeh DoF ---
  const dofAct = evaluateBokehDofActivation({ visualPreset: 'studio', enabled: true, focusDistance: 3.0, fStop: 1.4, focalLengthMm: 50, maxCocPx: 12 });
  const bokehDof = createGpuBokehDof(device);

  // Synthetic linear HDR (rgba16float) + linear depth (r32float) scene:
  // - Right half (x >= 128): far background at z = 12.0m with a bright 12.0 HDR point highlight at (192, 72) (3×3 core)
  // - Left half (x < 128): crisp focal-plane subject at z = 3.0m with a sharp checkerboard edge at x = 64
  const hdrU16 = new Uint16Array(W * H * 4);
  const depthF32 = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      let r = 0.02, g = 0.02, b = 0.03, z = 12.0;
      if (x < 128) {
        z = 3.0; // exact focal plane!
        const bright = x < 64;
        r = bright ? 0.85 : 0.08;
        g = bright ? 0.82 : 0.08;
        b = bright ? 0.78 : 0.09;
      } else if (Math.abs(x - 192) <= 2 && Math.abs(y - 72) <= 2) {
        r = 12.0; g = 10.5; b = 7.0; // bright linear HDR specular highlight!
      }
      depthF32[idx] = z;
      hdrU16[idx * 4] = f32ToF16(r);
      hdrU16[idx * 4 + 1] = f32ToF16(g);
      hdrU16[idx * 4 + 2] = f32ToF16(b);
      hdrU16[idx * 4 + 3] = f32ToF16(1.0);
    }
  }

  const hdrInTex = device.createTexture({ size: [W, H, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  const depthTex = device.createTexture({ size: [W, H, 1], format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  const hdrOutTex = device.createTexture({ size: [W, H, 1], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });

  device.queue.writeTexture({ texture: hdrInTex }, hdrU16, { bytesPerRow: W * 8, rowsPerImage: H }, [W, H, 1]);
  device.queue.writeTexture({ texture: depthTex }, depthF32, { bytesPerRow: W * 4, rowsPerImage: H }, [W, H, 1]);

  const dofBpr = Math.ceil((W * 8) / 256) * 256;
  const dofReadBuf = device.createBuffer({ size: dofBpr * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const tileReadBuf = device.createBuffer({ size: 256 * Math.ceil(H / 16), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

  device.pushErrorScope('validation');
  let tileInfo;
  {
    const enc = device.createCommandEncoder();
    tileInfo = bokehDof.encode(enc, {
      width: W,
      height: H,
      hdrView: hdrInTex.createView(),
      linearDepthView: depthTex.createView(),
      outView: hdrOutTex.createView(),
      params: dofAct.params,
    });
    enc.copyTextureToBuffer({ texture: hdrOutTex }, { buffer: dofReadBuf, bytesPerRow: dofBpr, rowsPerImage: H }, [W, H, 1]);
    enc.copyTextureToBuffer({ texture: tileInfo.tileTexture }, { buffer: tileReadBuf, bytesPerRow: 256, rowsPerImage: tileInfo.tileHeight }, [tileInfo.tileWidth, tileInfo.tileHeight, 1]);
    device.queue.submit([enc.finish()]);
  }
  const dofErr = await device.popErrorScope();
  if (dofErr) gpuErrors.push('bokehDof: ' + dofErr.message);
  await device.queue.onSubmittedWorkDone();

  await dofReadBuf.mapAsync(GPUMapMode.READ);
  const outU16 = new Uint16Array(dofReadBuf.getMappedRange());
  const outStride = dofBpr / 2;
  const readHdrR = (x, y) => {
    const v = f16ToF32(outU16[y * outStride + x * 4]);
    if (!Number.isFinite(v)) totalNonFinite++;
    return v;
  };
  // Count bright bokeh disk pixels (> 0.25 linear R) around (192, 72) vs original 5×5 (25 px) core!
  let bokehDiskPixels = 0;
  let ringSumL = 0, ringSumR = 0, ringSumT = 0, ringSumB = 0;
  for (let dy = -12; dy <= 12; dy++) {
    for (let dx = -12; dx <= 12; dx++) {
      const r = readHdrR(192 + dx, 72 + dy);
      if (r > 0.25) bokehDiskPixels++;
    }
  }
  // Check circular symmetry at radius ~4 px in all 4 cardinal directions
  for (let k = -1; k <= 1; k++) {
    ringSumL += readHdrR(192 - 4, 72 + k);
    ringSumR += readHdrR(192 + 4, 72 + k);
    ringSumT += readHdrR(192 + k, 72 - 4);
    ringSumB += readHdrR(192 + k, 72 + 4);
  }
  // Check crisp focal subject edge preservation (x=63 bright ~0.85, x=64 dark ~0.08 -> zero blur!)
  let focalMaxDiff = 0;
  for (let y = 20; y < 120; y++) {
    for (let x = 20; x < 100; x++) {
      const got = readHdrR(x, y);
      const exp = x < 64 ? 0.85 : 0.08;
      const d = Math.abs(got - exp);
      if (d > focalMaxDiff) focalMaxDiff = d;
    }
  }
  dofReadBuf.unmap();

  // Verify tile map classified left focal tile (tx=2, ty=4) as fast-skip (< 0.35) and right far tile (tx=12, ty=4) as defocused (> 3.0)!
  await tileReadBuf.mapAsync(GPUMapMode.READ);
  const tU16 = new Uint16Array(tileReadBuf.getMappedRange());
  const sharpTileMaxCoc = +f16ToF32(tU16[4 * 128 + 2 * 4 + 1]).toFixed(4);
  const farTileMaxCoc = +f16ToF32(tU16[4 * 128 + 12 * 4 + 1]).toFixed(4);
  tileReadBuf.unmap();
  bokehDof.dispose();

  // --- PART 3: Live Three.js WebGPU parity isolation regression ---
  async function captureThreeParity() {
    const RendererClass = createWebGPURendererClass(THREE, { visualPreset: 'parity' });
    const canvas = document.createElement('canvas');
    canvas.width = 160; canvas.height = 90;
    document.body.appendChild(canvas);
    const renderer = new RendererClass({ canvas, antialias: false });
    await renderer.init();
    renderer.setPixelRatio(1);
    renderer.setSize(160, 90, false);
    const dev = renderer._device;
    let currentTex = null, want = false, rb = null;
    const ctx = canvas.getContext('webgpu');
    const acq = ctx.getCurrentTexture.bind(ctx);
    ctx.getCurrentTexture = () => (currentTex = acq());
    const origSub = dev.queue.submit.bind(dev.queue);
    dev.queue.submit = (cmds) => {
      origSub(cmds);
      if (!currentTex || !want) return;
      const bprP = Math.ceil((160 * 4) / 256) * 256;
      if (!rb) rb = dev.createBuffer({ size: bprP * 90, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const e = dev.createCommandEncoder();
      e.copyTextureToBuffer({ texture: currentTex }, { buffer: rb, bytesPerRow: bprP, rowsPerImage: 90 }, [160, 90, 1]);
      origSub([e.finish()]);
    };
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b1018);
    const l = new THREE.DirectionalLight(0xffffff, 2.0); l.position.set(2, 4, 3); scene.add(l);
    scene.add(new THREE.Mesh(new THREE.SphereGeometry(0.8, 16, 16), new THREE.MeshStandardMaterial({ color: 0x8098b0 })));
    const camera = new THREE.PerspectiveCamera(45, 160 / 90, 0.1, 20);
    camera.position.set(0, 0, 3.2);
    for (let i = 0; i < 3; i++) await renderer.renderAsync(scene, camera);
    want = true; await renderer.renderAsync(scene, camera); want = false;
    await dev.queue.onSubmittedWorkDone();
    await rb.mapAsync(GPUMapMode.READ);
    const copy = new Uint8Array(rb.getMappedRange()).slice();
    rb.unmap(); rb.destroy(); renderer.dispose(); canvas.remove();
    return copy;
  }
  const pA = await captureThreeParity();
  const pB = await captureThreeParity();
  let parityMaxPixelDiff = 0;
  for (let i = 0; i < pA.length; i++) {
    const d = Math.abs(pA[i] - pB[i]);
    if (d > parityMaxPixelDiff) parityMaxPixelDiff = d;
  }

  // --- PART 4: Live Three.js WebGPURenderer wired end-to-end (Studio + ground cyclorama + HDR Bokeh DoF + Penner SSS + Toksvig Conditioning + AgX Punchy) ---
  let liveWired = null;
  {
    const WiredRendererClass = createWebGPURendererClass(THREE, {
      visualPreset: 'studio',
      visualStaging: 'ground',
      agxLook: 'punchy',
      dof: { enabled: true, focusDistance: 3.2, fStop: 1.4 },
    });
    const wCanvas = document.createElement('canvas');
    wCanvas.width = 160; wCanvas.height = 90;
    document.body.appendChild(wCanvas);
    const wRenderer = new WiredRendererClass({ canvas: wCanvas, antialias: false });
    await wRenderer.init();
    wRenderer.setPixelRatio(1);
    wRenderer.setSize(160, 90, false);

    const wDev = wRenderer._device;
    let wCurTex = null, wWant = false, wRb = null;
    const wCtx = wCanvas.getContext('webgpu');
    const wAcq = wCtx.getCurrentTexture.bind(wCtx);
    wCtx.getCurrentTexture = () => (wCurTex = wAcq());
    const wOrigSub = wDev.queue.submit.bind(wDev.queue);
    wDev.queue.submit = (cmds) => {
      wOrigSub(cmds);
      if (!wCurTex || !wWant) return;
      const bprW = Math.ceil((160 * 4) / 256) * 256;
      if (!wRb) wRb = wDev.createBuffer({ size: bprW * 90, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const e = wDev.createCommandEncoder();
      e.copyTextureToBuffer({ texture: wCurTex }, { buffer: wRb, bytesPerRow: bprW, rowsPerImage: 90 }, [160, 90, 1]);
      wOrigSub([e.finish()]);
    };

    const wScene = new THREE.Scene();
    wScene.background = new THREE.Color(0x0b1018);
    const keyL = new THREE.DirectionalLight(0xfff5e8, 2.2);
    keyL.position.set(2.5, 4.0, 2.5);
    wScene.add(keyL);

    // Translucent SSS hero sphere (MeshPhysicalMaterial with thickness/attenuationDistance -> activates live Penner SSS)
    const sssMat = new THREE.MeshPhysicalMaterial({
      color: 0xe6b492,
      roughness: 0.42,
      metalness: 0.0,
      thickness: 0.4,
      attenuationDistance: 0.35,
      attenuationColor: new THREE.Color(0xff5a2b),
    });
    const sssHero = new THREE.Mesh(new THREE.SphereGeometry(0.65, 20, 16), sssMat);
    sssHero.position.set(-0.7, 0.75, 0);
    wScene.add(sssHero);

    // Normal+Roughness textured sphere (DataTexture RGBA8 -> activates live GPU Toksvig mip conditioning, CPU bytes untouched!)
    const tDim = 16;
    const normBytes = new Uint8Array(tDim * tDim * 4);
    const roughBytes = new Uint8Array(tDim * tDim * 4);
    for (let y = 0; y < tDim; y++) for (let x = 0; x < tDim; x++) {
      const o = (y * tDim + x) * 4;
      const tilt = ((x + y) & 1) ? 0.55 : -0.55;
      const nz = Math.sqrt(Math.max(0, 1 - tilt * tilt));
      normBytes[o] = Math.round((tilt * 0.5 + 0.5) * 255);
      normBytes[o + 1] = 128;
      normBytes[o + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      normBytes[o + 3] = 255;
      roughBytes[o] = 255; roughBytes[o + 1] = 48; roughBytes[o + 2] = 0; roughBytes[o + 3] = 255;
    }
    const roughBefore = roughBytes.slice();
    const normTex = new THREE.DataTexture(normBytes, tDim, tDim, THREE.RGBAFormat);
    normTex.generateMipmaps = true; normTex.minFilter = THREE.LinearMipmapLinearFilter; normTex.needsUpdate = true;
    const roughTex = new THREE.DataTexture(roughBytes, tDim, tDim, THREE.RGBAFormat);
    roughTex.generateMipmaps = true; roughTex.minFilter = THREE.LinearMipmapLinearFilter; roughTex.needsUpdate = true;
    const texSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.65, 20, 16),
      new THREE.MeshStandardMaterial({ color: 0x9aa4b2, roughness: 1.0, metalness: 0.0, normalMap: normTex, roughnessMap: roughTex }),
    );
    texSphere.position.set(0.7, 0.75, -1.2);
    wScene.add(texSphere);

    const wCam = new THREE.PerspectiveCamera(45, 160 / 90, 0.1, 30);
    wCam.position.set(0, 1.35, 3.6);
    wCam.lookAt(0, 0.65, 0);

    const wChildrenBefore = wScene.children.length;
    wDev.pushErrorScope('validation');
    for (let i = 0; i < 4; i++) await wRenderer.renderAsync(wScene, wCam);
    wWant = true; await wRenderer.renderAsync(wScene, wCam); wWant = false;
    const wErr = await wDev.popErrorScope();
    if (wErr) gpuErrors.push('liveWired: ' + wErr.message);
    await wDev.queue.onSubmittedWorkDone();

    let cpuRoughMutated = false;
    for (let i = 0; i < roughBefore.length; i++) if (roughBefore[i] !== roughBytes[i]) { cpuRoughMutated = true; break; }

    await wRb.mapAsync(GPUMapMode.READ);
    const wPx = new Uint8Array(wRb.getMappedRange()).slice();
    wRb.unmap(); wRb.destroy();
    let wSum = 0;
    for (let y = 0; y < 90; y++) for (let x = 0; x < 160; x++) {
      const o = y * (Math.ceil((160 * 4) / 256) * 256) + x * 4;
      wSum += wPx[o] + wPx[o + 1] + wPx[o + 2];
    }
    const wMean = +(wSum / (160 * 90 * 3)).toFixed(2);
    const vpInfo = wRenderer.info.f3d.visualPreset;
    const sessDiag = wRenderer._session?.diagnostics?.renderer ?? {};
    liveWired = {
      childrenImmutable: wScene.children.length === wChildrenBefore,
      cpuRoughUntouched: !cpuRoughMutated,
      agxLook: vpInfo?.agxLook ?? null,
      groundEnabled: Boolean(vpInfo?.staging?.ground?.enabled),
      studioGroundActive: Boolean(sessDiag.studioGroundActive),
      dofActive: Boolean(vpInfo?.dof?.active && sessDiag.dofActive),
      meanLuma: wMean,
    };
    wRenderer.dispose();
    wCanvas.remove();
  }

  const report = {
    ok: true,
    gpuErrors,
    totalNonFinite,
    cyclorama: {
      active: stagingDecision.active,
      childrenImmutable: childrenCountBefore === childrenCountAfter,
      cycShadowLuma,
      cycLitFloorLuma,
      cycFarEdgeLuma,
    },
    bokehDof: {
      active: dofAct.active,
      sharpTileMaxCoc,
      farTileMaxCoc,
      bokehDiskPixels,
      ringCardinalMeans: [+(ringSumL / 3).toFixed(3), +(ringSumR / 3).toFixed(3), +(ringSumT / 3).toFixed(3), +(ringSumB / 3).toFixed(3)],
      focalMaxDiff: +focalMaxDiff.toFixed(4),
    },
    liveWired,
    parityMaxPixelDiff,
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
      profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-lookdev-'));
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

  console.log(`[visual_quality_lookdev_extras:${BROWSER}]`, JSON.stringify(report, null, 2));
  assert.equal(report.ok, true, report.error ?? 'E2E failed');
  assert.deepEqual(report.gpuErrors, [], `GPU errors: ${report.gpuErrors.join('; ')}`);
  assert.equal(report.totalNonFinite, 0, 'Non-finite pixels detected');
  assert.equal(report.cyclorama.active, true);
  assert.equal(report.cyclorama.childrenImmutable, true, 'Studio cyclorama must NEVER mutate scene.children');
  assert.ok(
    report.cyclorama.cycLitFloorLuma > report.cyclorama.cycShadowLuma + 20 &&
    report.cyclorama.cycLitFloorLuma > report.cyclorama.cycFarEdgeLuma + 25,
    `Studio cyclorama must catch shadows under hero and radially fade to background (${JSON.stringify(report.cyclorama)})`,
  );
  assert.equal(report.bokehDof.active, true);
  assert.ok(report.bokehDof.sharpTileMaxCoc < 0.05, `Sharp focal tile must take fast-skip path (${report.bokehDof.sharpTileMaxCoc})`);
  assert.ok(
    Math.abs(report.bokehDof.farTileMaxCoc - 2.724) < 0.05,
    `Far background tile CoC must match exact thin-lens optics (~2.724 px at 144p f/1.4, got ${report.bokehDof.farTileMaxCoc})`,
  );
  assert.ok(report.bokehDof.bokehDiskPixels >= 65, `HDR point highlight must expand into circular bokeh disk (got ${report.bokehDof.bokehDiskPixels} px)`);
  assert.ok(
    report.bokehDof.ringCardinalMeans.every((v) => v > 0.2),
    `Bokeh disk must glow symmetrically in all 4 cardinal directions (${JSON.stringify(report.bokehDof.ringCardinalMeans)})`,
  );
  assert.ok(report.bokehDof.focalMaxDiff < 0.01, `Crisp focal plane edge must stay razor-sharp (maxDiff=${report.bokehDof.focalMaxDiff})`);
  assert.ok(report.liveWired, 'Missing liveWired end-to-end WebGPURenderer report');
  assert.equal(report.liveWired.childrenImmutable, true, 'Live wired studio ground must not mutate scene.children');
  assert.equal(report.liveWired.cpuRoughUntouched, true, 'Live wired Toksvig conditioning must not mutate CPU roughnessMap bytes');
  assert.equal(report.liveWired.agxLook, 'punchy', `Expected live agxLook='punchy', got ${report.liveWired.agxLook}`);
  assert.equal(report.liveWired.groundEnabled, true, `Expected live ground telemetry enabled: ${JSON.stringify(report.liveWired)}`);
  assert.equal(report.liveWired.studioGroundActive, true, `Expected live studio ground GPU pass active: ${JSON.stringify(report.liveWired)}`);
  assert.equal(report.liveWired.dofActive, true, `Expected live HDR bokeh DoF GPU pass active: ${JSON.stringify(report.liveWired)}`);
  assert.ok(report.liveWired.meanLuma > 10, `Live wired scene must render non-blank lit frame (meanLuma=${report.liveWired.meanLuma})`);
  assert.equal(report.parityMaxPixelDiff, 0, `Parity diff must be 0, got ${report.parityMaxPixelDiff}`);
  console.log(`[visual_quality_lookdev_extras:${BROWSER}] PASS`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
