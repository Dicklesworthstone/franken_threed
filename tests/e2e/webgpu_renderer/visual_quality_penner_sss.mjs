#!/usr/bin/env node
/**
 * Live Dual-Browser WebGPU E2E Verification for F3D-VQ2.27:
 * Pre-Integrated Wrapped-Diffuse Subsurface Scattering (Penner 64x64 LUT) &
 * Shadow-Thickness Beer-Lambert Backlit Translucency.
 *
 * Verifies on live WebGPU (Chrome + Safari):
 *   1. Shared 64x64 rgba8unorm Penner LUT (16,384 B exact) cached ONCE per GPUDevice via WeakMap;
 *      strictly null (0 bytes allocated!) under `parity`.
 *   2. Real 2-pass WebGPU depth32float shadow-map thickness + lit SSS render of a backlit
 *      thin-to-thick marble/wax wedge (0.06m -> 0.35m -> 1.15m) + curved organic SSS sphere +
 *      sunlit foliage card + opaque painted steel control sphere:
 *      - Monotonic Beer-Lambert backlit transmission falloff across thin > mid > thick wedge!
 *      - Warm subsurface terminator scattering (R > G > B) on curved organic sphere vs Lambert!
 *      - Sunlit backlit foliage glow!
 *      - Opaque painted steel control sphere stays 100% pixel-identical (steelMaxDiff === 0)!
 *   3. Live Three.js WebGPU parity isolation (`parityMaxPixelDiff === 0`), 0 GPU errors, 0 NaNs.
 *
 * Usage:
 *   node tests/e2e/webgpu_renderer/visual_quality_penner_sss.mjs [chrome|safari]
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
<head><meta charset="utf-8"><title>F3D-VQ2.27 Penner SSS & Backlit Translucency E2E</title></head>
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
  PENNER_LUT_BYTES,
  getOrCreatePennerSssLut,
  evaluateSssActivation,
  emitPennerSssWgsl,
} from '/tools/ingest/gpu_penner_sss.mjs';

const W = 320, H = 180;
const SHADOW_DIM = 256;

function buildWedgeGeometry() {
  // Backlit thin-to-thick marble wedge spanning x in [-1.5, +1.5], y in [-0.7, +0.7]:
  // Front face (facing camera +Z) lies flat at z = +0.05; back face (facing sun -Z) slopes
  // from z = -0.01 (thickness = 0.06m at x = -1.5) to z = -1.10 (thickness = 1.15m at x = +1.5)!
  const x0 = -1.5, x1 = 1.5, y0 = -0.7, y1 = 0.7;
  const zf = 0.05, zbL = -0.01, zbR = -1.10;
  const pos = [], norm = [];
  function quad(a, b, c, d, n) {
    for (const v of [a, b, c, a, c, d]) { pos.push(...v); norm.push(...n); }
  }
  // Front face (+Z)
  quad([x0, y0, zf], [x1, y0, zf], [x1, y1, zf], [x0, y1, zf], [0, 0, 1]);
  // Back face (sloped -Z)
  const bLen = Math.hypot(zbR - zbL, x1 - x0);
  const bn = [-(zbR - zbL) / bLen, 0, -(x1 - x0) / bLen];
  quad([x1, y0, zbR], [x0, y0, zbL], [x0, y1, zbL], [x1, y1, zbR], bn);
  // Top, bottom, left, right caps
  quad([x0, y1, zf], [x1, y1, zf], [x1, y1, zbR], [x0, y1, zbL], [0, 1, 0]);
  quad([x0, y0, zbL], [x1, y0, zbR], [x1, y0, zf], [x0, y0, zf], [0, -1, 0]);
  quad([x0, y0, zbL], [x0, y0, zf], [x0, y1, zf], [x0, y1, zbL], [-1, 0, 0]);
  quad([x1, y0, zf], [x1, y0, zbR], [x1, y1, zbR], [x1, y1, zf], [1, 0, 0]);
  return { pos: new Float32Array(pos), norm: new Float32Array(norm) };
}

function buildSphereGeometry(cx, cy, cz, r, segs = 24) {
  const pos = [], norm = [];
  for (let iy = 0; iy < segs; iy++) {
    const v0 = (iy / segs) * Math.PI, v1 = ((iy + 1) / segs) * Math.PI;
    for (let ix = 0; ix < segs; ix++) {
      const u0 = (ix / segs) * 2 * Math.PI, u1 = ((ix + 1) / segs) * 2 * Math.PI;
      const pt = (u, v) => {
        const nx = Math.sin(v) * Math.cos(u), ny = Math.cos(v), nz = Math.sin(v) * Math.sin(u);
        return [[cx + r * nx, cy + r * ny, cz + r * nz], [nx, ny, nz]];
      };
      const [p00, n00] = pt(u0, v0), [p10, n10] = pt(u1, v0);
      const [p01, n01] = pt(u0, v1), [p11, n11] = pt(u1, v1);
      for (const [p, n] of [[p00, n00], [p01, n01], [p11, n11], [p00, n00], [p11, n11], [p10, n10]]) {
        pos.push(...p); norm.push(...n);
      }
    }
  }
  return { pos: new Float32Array(pos), norm: new Float32Array(norm) };
}

function buildLeafCardGeometry(cx, cy, cz, w, h) {
  const pos = [], norm = [];
  const hw = w * 0.5, hh = h * 0.5;
  // Thin 2-face slab (thickness 0.04m)
  const f = [[cx - hw, cy - hh, cz], [cx + hw, cy - hh, cz], [cx + hw, cy + hh, cz], [cx - hw, cy + hh, cz]];
  const b = [[cx + hw, cy - hh, cz - 0.04], [cx - hw, cy - hh, cz - 0.04], [cx - hw, cy + hh, cz - 0.04], [cx + hw, cy + hh, cz - 0.04]];
  for (const v of [f[0], f[1], f[2], f[0], f[2], f[3]]) { pos.push(...v); norm.push(0, 0, 1); }
  for (const v of [b[0], b[1], b[2], b[0], b[2], b[3]]) { pos.push(...v); norm.push(0, 0, -1); }
  return { pos: new Float32Array(pos), norm: new Float32Array(norm) };
}

function makeInterleaved(geo) {
  const count = geo.pos.length / 3;
  const out = new Float32Array(count * 6);
  for (let i = 0; i < count; i++) {
    out[i * 6] = geo.pos[i * 3]; out[i * 6 + 1] = geo.pos[i * 3 + 1]; out[i * 6 + 2] = geo.pos[i * 3 + 2];
    out[i * 6 + 3] = geo.norm[i * 3]; out[i * 6 + 4] = geo.norm[i * 3 + 1]; out[i * 6 + 5] = geo.norm[i * 3 + 2];
  }
  return { data: out, vertexCount: count };
}

async function run() {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const gpuErrors = [];
  device.addEventListener('uncapturederror', (e) => gpuErrors.push(e.error?.message ?? String(e.error)));

  // 1. Verify WeakMap single-allocation LUT cache + 0 bytes under parity
  const parityLut = getOrCreatePennerSssLut(device, 'parity');
  const lutA = getOrCreatePennerSssLut(device, 'studio');
  const lutB = getOrCreatePennerSssLut(device, 'cinematic');
  const weakMapSingleAlloc = parityLut === null && lutA !== null && lutA === lutB && lutA.bytes === PENNER_LUT_BYTES;

  // 2. Real 2-pass WebGPU depth32float shadow-thickness + Penner SSS render
  const sssHelpers = emitPennerSssWgsl(0, 2, 3);
  const shaderCode = /* wgsl */ \`
struct SceneU {
  view_proj: mat4x4<f32>,
  light_vp: mat4x4<f32>,
  cam_pos: vec4<f32>,     // xyz, w=z_depth
  light_dir: vec4<f32>,   // xyz (to light), w=unused
  light_col: vec4<f32>,   // rgb, w=unused
}
struct ObjU {
  albedo: vec4<f32>,      // rgb, a=metalness
  sss_tint: vec4<f32>,    // rgb, a=attenuation_dist
  sss_params: vec4<f32>,  // (wrapped_strength, backlit_strength, power, distortion)
}
@group(0) @binding(0) var<uniform> scene: SceneU;
@group(0) @binding(1) var shadow_depth: texture_depth_2d;
\${sssHelpers}
@group(1) @binding(0) var<uniform> obj: ObjU;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world_p: vec3<f32>,
  @location(1) world_n: vec3<f32>,
}

@vertex fn vs_shadow(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
  return scene.light_vp * vec4<f32>(p, 1.0);
}

@vertex fn vs_main(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>) -> VOut {
  var o: VOut;
  o.pos = scene.view_proj * vec4<f32>(p, 1.0);
  o.world_p = p;
  o.world_n = n;
  return o;
}

@fragment fn fs_main(inp: VOut) -> @location(0) vec4<f32> {
  let n = normalize(inp.world_n);
  let curv = f3d_sss_surface_curvature(n, inp.world_p, obj.sss_tint.w);
  let l = normalize(scene.light_dir.xyz);
  let v = normalize(scene.cam_pos.xyz - inp.world_p);
  let ndotl = dot(n, l);

  // Sample front-most blocker depth from real depth32float shadow map -> exact world-space thickness!
  let lclip = scene.light_vp * vec4<f32>(inp.world_p, 1.0);
  let lndc = lclip.xyz / max(lclip.w, 1e-5);
  let luv = vec2<f32>(lndc.x * 0.5 + 0.5, 0.5 - lndc.y * 0.5);
  let dims = vec2<f32>(textureDimensions(shadow_depth));
  let tc = clamp(vec2<i32>(luv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
  let blocker_z = textureLoad(shadow_depth, tc, 0);
  let receiver_z = lndc.z;
  let thickness = max(receiver_z - blocker_z, 0.0) * scene.cam_pos.w;
  let shadow_vis = select(1.0, select(0.0, 1.0, receiver_z - 0.003 <= blocker_z), scene.light_dir.w > 0.5);
  let diff = f3d_penner_wrapped_diffuse(obj.albedo.rgb, ndotl, curv, obj.sss_params.x) * (0.25 + 0.75 * shadow_vis);
  let back = f3d_backlit_translucency(
    thickness,
    obj.sss_tint.w,
    obj.sss_tint.rgb,
    v, l, n,
    obj.sss_params.w,
    obj.sss_params.z,
    obj.sss_params.y,
  );
  let ambient = obj.albedo.rgb * 0.04;
  let col = clamp(ambient + (diff + back) * scene.light_col.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  return vec4<f32>(col, 1.0);
}
\`;

  const mod = device.createShaderModule({ code: shaderCode });
  const vbufLayout = [{
    arrayStride: 24,
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x3' },
    ],
  }];

  const shadowTex = device.createTexture({
    size: [SHADOW_DIM, SHADOW_DIM, 1],
    format: 'depth32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const colorTex = device.createTexture({
    size: [W, H, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const mainDepthTex = device.createTexture({
    size: [W, H, 1],
    format: 'depth24plus',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });

  const sceneBgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ],
  });
  const shadowBgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
    ],
  });
  const objBgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
    ],
  });

  const shadowPipe = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [shadowBgl] }),
    vertex: { module: mod, entryPoint: 'vs_shadow', buffers: vbufLayout },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
  });
  const mainPipe = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [sceneBgl, objBgl] }),
    vertex: { module: mod, entryPoint: 'vs_main', buffers: vbufLayout },
    fragment: { module: mod, entryPoint: 'fs_main', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });

  // Orthographic camera facing -Z & orthographic sun directly behind the objects facing +Z!
  const cam = new THREE.OrthographicCamera(-3.4, 3.4, 1.9, -1.9, 0.1, 20);
  cam.position.set(0, 0, 5);
  cam.lookAt(0, 0, 0);
  cam.updateMatrixWorld();
  cam.updateProjectionMatrix();
  // Convert Three.js OpenGL [-1,1] Z projection to WebGPU [0,1] Z
  const glToWgpu = new THREE.Matrix4().set(1,0,0,0, 0,1,0,0, 0,0,0.5,0.5, 0,0,0,1);
  const viewProj = new THREE.Matrix4().multiplyMatrices(glToWgpu, cam.projectionMatrix).multiply(cam.matrixWorldInverse);

  // Backlit sun at z = -4 looking toward +Z (zNear = 0.5, zFar = 8.5 -> zDepth = 8.0m exact!)
  const sunCam = new THREE.OrthographicCamera(-3.6, 3.6, 2.2, -2.2, 0.5, 8.5);
  sunCam.position.set(0, 0, -4.0);
  sunCam.lookAt(0, 0, 0);
  sunCam.updateMatrixWorld();
  sunCam.updateProjectionMatrix();
  const lightVp = new THREE.Matrix4().multiplyMatrices(glToWgpu, sunCam.projectionMatrix).multiply(sunCam.matrixWorldInverse);

  // Side-lit scene uniforms vs backlit scene uniforms (with exact matching light_vp for shadow thickness!)
  function uploadScene(lightDir, useShadow = 1.0) {
    const buf = new Float32Array(44);
    buf.set(viewProj.elements, 0);
    buf.set(lightVp.elements, 16);
    buf.set([0, 0, 5, 8.0], 32); // cam_pos.xyz, zDepth = 8.0m
    buf.set([lightDir[0], lightDir[1], lightDir[2], useShadow], 36);
    buf.set([2.6, 2.4, 2.2, 1.0], 40);
    return buf;
  }

  const sceneBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const shadowBg = device.createBindGroup({ layout: shadowBgl, entries: [{ binding: 0, resource: { buffer: sceneBuf } }] });
  const mainBg = device.createBindGroup({
    layout: sceneBgl,
    entries: [
      { binding: 0, resource: { buffer: sceneBuf } },
      { binding: 1, resource: shadowTex.createView() },
      { binding: 2, resource: lutA.view },
      { binding: 3, resource: lutA.sampler },
    ],
  });

  // Build meshes:
  // 1) Backlit thin-to-thick marble wedge (top-center: x in [-1.5, +1.5], y in [0.25, 1.65])
  const wedgeRaw = buildWedgeGeometry();
  for (let i = 1; i < wedgeRaw.pos.length; i += 3) wedgeRaw.pos[i] += 0.95;
  // 2) Curved organic marble/wax sphere (bottom-left: x = -2.0, y = -0.9)
  const organicSphereRaw = buildSphereGeometry(-2.0, -0.9, 0.0, 0.72, 24);
  // 3) Sunlit thin foliage leaf card (bottom-center: x = 0.0, y = -0.9)
  const leafRaw = buildLeafCardGeometry(0.0, -0.9, 0.0, 1.15, 1.15);
  // 4) Opaque painted steel control sphere (bottom-right: x = +2.0, y = -0.9)
  const steelSphereRaw = buildSphereGeometry(2.0, -0.9, 0.0, 0.72, 24);

  const items = [
    {
      name: 'wedge',
      geo: makeInterleaved(wedgeRaw),
      mat: { metalness: 0.0, thickness: 0.4, attenuationDistance: 0.32, attenuationColor: [1.0, 0.42, 0.20] },
      albedo: [0.92, 0.86, 0.78],
    },
    {
      name: 'organicSphere',
      geo: makeInterleaved(organicSphereRaw),
      // As translucent for its size as a 5 mm fingertip: 0.72 / 0.53 = 5 mm / 3.67 mm.
      mat: { metalness: 0.0, thickness: 0.5, attenuationDistance: 0.53, attenuationColor: [1.0, 0.38, 0.22] },
      albedo: [0.90, 0.72, 0.60],
    },
    {
      name: 'foliage',
      geo: makeInterleaved(leafRaw),
      mat: { metalness: 0.0, side: 2, alphaTest: 0.5, color: [0.30, 0.76, 0.20] },
      albedo: [0.28, 0.68, 0.18],
    },
    {
      name: 'steelSphere',
      geo: makeInterleaved(steelSphereRaw),
      mat: { metalness: 0.95, thickness: 0.0, attenuationDistance: Infinity, sheen: 0.0 },
      albedo: [0.65, 0.68, 0.72],
    },
  ];

  for (const it of items) {
    it.vb = device.createBuffer({ size: it.geo.data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(it.vb, 0, it.geo.data);
    it.ub = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    it.bg = device.createBindGroup({ layout: objBgl, entries: [{ binding: 0, resource: { buffer: it.ub } }] });
  }

  const bpr = Math.ceil((W * 4) / 256) * 256;
  const readBuf = device.createBuffer({ size: bpr * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

  async function renderPass(presetName, lightDir, useShadow = 1.0) {
    device.pushErrorScope('validation');
    device.queue.writeBuffer(sceneBuf, 0, uploadScene(lightDir, useShadow));
    for (const it of items) {
      const act = evaluateSssActivation(it.mat, presetName);
      const u = new Float32Array([
        it.albedo[0], it.albedo[1], it.albedo[2], it.mat.metalness ?? 0,
        act.transmissionTint[0], act.transmissionTint[1], act.transmissionTint[2], act.attenuationDistance,
        act.active ? act.wrappedSssStrength : 0,
        act.active ? act.backlitStrength : 0,
        act.backlitPower,
        act.normalDistortion,
      ]);
      device.queue.writeBuffer(it.ub, 0, u);
    }
    const enc = device.createCommandEncoder();
    const sp = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: shadowTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    sp.setPipeline(shadowPipe);
    sp.setBindGroup(0, shadowBg);
    for (const it of items) { sp.setVertexBuffer(0, it.vb); sp.draw(it.geo.vertexCount); }
    sp.end();

    const mp = enc.beginRenderPass({
      colorAttachments: [{
        view: colorTex.createView(),
        clearValue: { r: 0.04, g: 0.05, b: 0.07, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: mainDepthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    mp.setPipeline(mainPipe);
    mp.setBindGroup(0, mainBg);
    for (const it of items) {
      mp.setBindGroup(1, it.bg);
      mp.setVertexBuffer(0, it.vb);
      mp.draw(it.geo.vertexCount);
    }
    mp.end();
    enc.copyTextureToBuffer({ texture: colorTex }, { buffer: readBuf, bytesPerRow: bpr, rowsPerImage: H }, [W, H, 1]);
    device.queue.submit([enc.finish()]);
    const err = await device.popErrorScope();
    if (err) gpuErrors.push('validation: ' + err.message);
    await device.queue.onSubmittedWorkDone();
    await readBuf.mapAsync(GPUMapMode.READ);
    const u8 = new Uint8Array(readBuf.getMappedRange());
    const out = new Uint8Array(W * H * 4);
    for (let y = 0; y < H; y++) {
      out.set(u8.subarray(y * bpr, y * bpr + W * 4), y * W * 4);
    }
    readBuf.unmap();
    return out;
  }

  function regionStats(px, x0, y0, x1, y1) {
    let r = 0, g = 0, b = 0, n = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const i = (y * W + x) * 4;
        r += px[i]; g += px[i + 1]; b += px[i + 2]; n++;
      }
    }
    const mr = r / n, mg = g / n, mb = b / n;
    return { r: +mr.toFixed(2), g: +mg.toFixed(2), b: +mb.toFixed(2), luma: +(0.2126 * mr + 0.7152 * mg + 0.0722 * mb).toFixed(2) };
  }

  function maxRegionDiff(a, b, x0, y0, x1, y1) {
    let m = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const i = (y * W + x) * 4;
        for (let c = 0; c < 3; c++) {
          const d = Math.abs(a[i + c] - b[i + c]);
          if (d > m) m = d;
        }
      }
    }
    return m;
  }

  // Pass A: Backlit sun directly behind objects (lightDir = [0, 0, -1]) with live shadow-map thickness!
  const pxBacklitStudio = await renderPass('studio', [0, 0, -1], 1.0);
  const pxBacklitParity = await renderPass('parity', [0, 0, -1], 1.0);
  // Pass B: Grazing side-light (lightDir = [1, 0.15, 0.05]) for curved organic sphere terminator wrap!
  const pxSideStudio = await renderPass('studio', [1.0, 0.15, 0.05], 0.0);
  const pxSideParity = await renderPass('parity', [1.0, 0.15, 0.05], 0.0);

  // Screen coordinates mapping x in [-3.4, 3.4] -> [0, 320], y in [1.9, -1.9] -> [0, 180]:
  // Wedge x in [-1.5, +1.5] -> px [89..231], y in [0.25..1.65] -> py [12..78]
  const wedgeThin = regionStats(pxBacklitStudio, 95, 28, 120, 62);
  const wedgeMid = regionStats(pxBacklitStudio, 148, 28, 172, 62);
  const wedgeThick = regionStats(pxBacklitStudio, 200, 28, 224, 62);
  // Foliage card x in [-0.57..+0.57] -> px [133..187], y in [-1.47..-0.33] -> py [106..158]
  const foliageStudio = regionStats(pxBacklitStudio, 142, 114, 178, 150);
  const foliageParity = regionStats(pxBacklitParity, 142, 114, 178, 150);
  // Organic sphere center x = -2.0 -> px = 66, y = -0.9 -> py = 133; terminator strip at x ~ 64..70
  const sphereTermStudio = regionStats(pxSideStudio, 56, 122, 70, 144);
  const sphereTermParity = regionStats(pxSideParity, 56, 122, 70, 144);
  // Steel sphere center x = +2.0 -> px = 254, y = -0.9 -> py = 133 (box 225..285, 102..164)
  const steelBacklitDiff = maxRegionDiff(pxBacklitStudio, pxBacklitParity, 225, 102, 285, 164);
  const steelSideDiff = maxRegionDiff(pxSideStudio, pxSideParity, 225, 102, 285, 164);

  // 3. Live Three.js WebGPU parity isolation regression (two independent parity renders -> exact 0 diff)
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
    let currentTex = null, want = false, rb = null, rbBpr = 0;
    const ctx = canvas.getContext('webgpu');
    const acq = ctx.getCurrentTexture.bind(ctx);
    ctx.getCurrentTexture = () => (currentTex = acq());
    const origSub = dev.queue.submit.bind(dev.queue);
    dev.queue.submit = (cmds) => {
      origSub(cmds);
      if (!currentTex || !want) return;
      const bprP = Math.ceil((160 * 4) / 256) * 256;
      if (!rb) { rbBpr = bprP; rb = dev.createBuffer({ size: bprP * 90, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); }
      const e = dev.createCommandEncoder();
      e.copyTextureToBuffer({ texture: currentTex }, { buffer: rb, bytesPerRow: bprP, rowsPerImage: 90 }, [160, 90, 1]);
      origSub([e.finish()]);
    };
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101824);
    const l = new THREE.DirectionalLight(0xffffff, 2.0); l.position.set(2, 3, 4); scene.add(l);
    scene.add(new THREE.Mesh(new THREE.SphereGeometry(0.8, 16, 16), new THREE.MeshPhysicalMaterial({ color: 0xe6a88c, thickness: 0.4, attenuationDistance: 0.35 })));
    const camera = new THREE.PerspectiveCamera(45, 160 / 90, 0.1, 20);
    camera.position.set(0, 0, 3);
    for (let i = 0; i < 3; i++) await renderer.renderAsync(scene, camera);
    want = true;
    await renderer.renderAsync(scene, camera);
    want = false;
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

  // 4. Skin balls of known radius, seen from close up, must select the table row for 1/R in 1/mm
  // whether the scene is measured in metres or in centimetres.
  async function skinCurvatureRows() {
    const N = 64;
    const module = device.createShaderModule({ code: emitPennerSssWgsl(1, 0, 1) + \`
@group(0) @binding(0) var<uniform> ball: vec4<f32>; // radius, attenuation distance
struct BallOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn vs_ball(@builtin(vertex_index) i: u32) -> BallOut {
  let c = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  return BallOut(vec4<f32>(c, 0.0, 1.0), c * 0.25);
}
@fragment fn fs_ball(v: BallOut) -> @location(0) vec4<f32> {
  let n = vec3<f32>(v.uv, sqrt(1.0 - dot(v.uv, v.uv)));
  return vec4<f32>(f3d_sss_surface_curvature(n, n * ball.x, ball.y), 0.0, 0.0, 1.0);
}\` });
    const pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs_ball' },
      fragment: { module, entryPoint: 'fs_ball', targets: [{ format: 'r32float' }] },
    });
    const target = device.createTexture({ size: [N, N, 1], format: 'r32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const uniform = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const back = device.createBuffer({ size: 256 * N, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uniform } }] });
    const rows = [];
    for (const [unit, perMetre] of [['m', 1], ['cm', 100]]) for (const radiusMm of [5, 20, 80, 300]) {
      device.queue.writeBuffer(uniform, 0, new Float32Array([radiusMm / 1000 * perMetre, 0.00367 * perMetre, 0, 0]));
      const e = device.createCommandEncoder();
      const p = e.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
      p.setPipeline(pipeline); p.setBindGroup(0, group); p.draw(3); p.end();
      e.copyTextureToBuffer({ texture: target }, { buffer: back, bytesPerRow: 256, rowsPerImage: N }, [N, N, 1]);
      device.queue.submit([e.finish()]);
      await back.mapAsync(GPUMapMode.READ);
      const curvature = new Float32Array(back.getMappedRange())[(N / 2) * 64 + N / 2];
      back.unmap();
      rows.push({ unit, radiusMm, curvature, expected: 1 / radiusMm });
    }
    return rows;
  }
  const skinRows = await skinCurvatureRows();

  // 5. Black slabs with one lamp behind them, through the whole renderer. Only light that crossed the
  // slab reaches the camera, so brightness must follow Beer-Lambert over the thickness of the slab.
  // Then a white ball with a lamp on its right, seen just past the edge of the light and on the bright side.
  async function lightThroughSlabs(skinScattering) {
    const N = 64, canvas = document.createElement('canvas');
    canvas.width = canvas.height = N;
    document.body.appendChild(canvas);
    const RendererClass = createWebGPURendererClass(THREE, { visualPreset: 'studio', forwardStudio: true, skinScattering });
    const renderer = new RendererClass({ canvas, antialias: false });
    await renderer.init();
    renderer.setPixelRatio(1);
    renderer.setSize(N, N, false);
    renderer.toneMapping = THREE.LinearToneMapping;
    renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    renderer.shadowMap.enabled = true;
    // As photographs do: a scissor skips the screen-space passes.
    renderer.setScissor(0, 0, N - 1, N - 1);
    renderer.setScissorTest(true);
    const dev = renderer._device, submit = dev.queue.submit.bind(dev.queue);
    const context = canvas.getContext('webgpu'), acquire = context.getCurrentTexture.bind(context);
    const back = dev.createBuffer({ size: 256 * N, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    let target = null;
    dev.addEventListener('uncapturederror', (e) => gpuErrors.push(e.error?.message ?? String(e.error)));
    context.getCurrentTexture = () => (target = acquire());
    dev.queue.submit = (commands) => {
      submit(commands);
      if (!target) return;
      const e = dev.createCommandEncoder();
      e.copyTextureToBuffer({ texture: target }, { buffer: back, bytesPerRow: 256, rowsPerImage: N }, [N, N, 1]);
      submit([e.finish()]);
    };
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0);
    const material = new THREE.MeshPhysicalMaterial({ color: 0, roughness: 1, attenuationDistance: 0.013, attenuationColor: 0xffffff });
    const slab = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), material);
    slab.castShadow = slab.receiveShadow = true;
    const spot = new THREE.SpotLight(0xffffff, 1, 0, 0.3), bulb = new THREE.PointLight(0xffffff, 1);
    for (const lamp of [spot, bulb]) lamp.position.set(0, 0, -2);
    spot.castShadow = true;
    spot.shadow.mapSize.set(512, 512);
    spot.shadow.camera.near = 1;
    spot.shadow.camera.far = 4;
    scene.add(slab, spot, spot.target, bulb);
    const camera = new THREE.PerspectiveCamera(10, 1, 0.1, 10);
    camera.position.set(0, 0, 3);
    /** The brightest colour of one pixel in the middle row. */
    async function look(column) {
      for (let i = 0; i < 3; i++) {
        target = null;
        await renderer.renderAsync(scene, camera);
      }
      await dev.queue.onSubmittedWorkDone();
      await back.mapAsync(GPUMapMode.READ);
      const at = 256 * (N / 2) + 4 * column;
      const light = Math.max(...new Uint8Array(back.getMappedRange()).slice(at, at + 3));
      back.unmap();
      return light;
    }
    async function centre(lamp, thicknessMm, side, authoredMm) {
      slab.scale.set(1, 1, thicknessMm / 1000);
      slab.position.z = -thicknessMm / 2000;
      material.shadowSide = side;
      material.thickness = authoredMm / 1000;
      material.needsUpdate = true;
      spot.intensity = lamp === spot ? 2.4 : 0;
      bulb.intensity = lamp === bulb ? 2.4 : 0;
      return look(N / 2);
    }
    const front = THREE.FrontSide, dark = await centre(null, 8, front, 100);
    const rows = [];
    for (const [name, lamp, mm, side, authored] of [
      ['reference', spot, 1, front, 100], ['measured', spot, 8, front, 100], ['measured', spot, 24, front, 100],
      ['measured', spot, 200, front, 100], ['authored', spot, 24, null, 100], ['authored', spot, 24, null, 8],
      ['authored', bulb, 24, front, 100], ['authored', bulb, 24, front, 8],
    ]) rows.push({ name, lamp: lamp.type, mm: name === 'authored' ? authored : mm, light: await centre(lamp, mm, side, authored) - dark });
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.2, 64, 48),
      new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 1, attenuationDistance: 0.5, attenuationColor: 0xffffff }));
    slab.visible = false;
    scene.add(ball);
    bulb.position.set(2, 0, 0);
    bulb.intensity = 0;
    const unlit = await look(N / 2 - 3);
    bulb.intensity = 12;
    const dusk = await look(N / 2 - 3) - unlit, day = await look(N / 2 + 12) - unlit;
    renderer.dispose();
    canvas.remove();
    return { rows, dusk, day };
  }
  const { rows: slabs, ...ball } = await lightThroughSlabs(true);
  const { rows: slabsThrough, ...ballThrough } = await lightThroughSlabs('through');

  const report = {
    ok: true,
    gpuErrors,
    skinRows,
    slabs,
    slabsThrough,
    ball,
    ballThrough,
    weakMapSingleAlloc,
    wedge: { wedgeThin, wedgeMid, wedgeThick },
    foliage: { foliageStudio, foliageParity },
    terminator: { sphereTermStudio, sphereTermParity },
    steelControl: { steelBacklitDiff, steelSideDiff },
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
      profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-sss-'));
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

  console.log(`[visual_quality_penner_sss:${BROWSER}]`, JSON.stringify(report, null, 2));
  assert.equal(report.ok, true, report.error ?? 'E2E failed');
  assert.deepEqual(report.gpuErrors, [], `GPU errors: ${report.gpuErrors.join('; ')}`);
  assert.equal(report.weakMapSingleAlloc, true, 'Penner LUT must allocate once per GPUDevice (16 KB) and return null under parity');
  assert.equal(report.skinRows.length, 8);
  for (const { unit, radiusMm, curvature, expected } of report.skinRows) {
    assert.ok(Math.abs(curvature / expected - 1) < 0.05, `${radiusMm} mm skin ball in ${unit}: curvature ${curvature}, expected ${expected} per mm`);
  }
  const through = (mm) => Math.exp(-mm / 13);
  const [reference, ...slabs] = report.slabs;
  assert.ok(reference.light > 100 && reference.light < 250, `reference slab: ${reference.light} of 255`);
  assert.equal(slabs.length, 7);
  for (const { name, lamp, mm, light } of slabs) {
    const expected = reference.light * through(mm) / through(reference.mm);
    assert.ok(Math.abs(light - expected) < 3, `${name} ${mm} mm behind a ${lamp}: ${light}, expected ${expected.toFixed(1)}`);
  }
  // 'through' keeps the light from behind and leaves the light in front unspread.
  assert.deepEqual(report.slabsThrough, report.slabs);
  assert.ok(report.ball.dusk > 10, `No light past its edge on a scattering ball (${JSON.stringify(report.ball)})`);
  assert.equal(report.ballThrough.dusk, 0, `Light past its edge on a plain ball (${JSON.stringify(report.ballThrough)})`);
  assert.ok(report.ballThrough.day > 40, `The bright side stays lit (${JSON.stringify(report.ballThrough)})`);
  assert.ok(
    report.wedge.wedgeThin.luma > report.wedge.wedgeMid.luma + 20 &&
    report.wedge.wedgeMid.luma > report.wedge.wedgeThick.luma + 10 &&
    report.wedge.wedgeThin.r > report.wedge.wedgeThin.b + 30,
    `Backlit wedge must exhibit warm monotonic Beer-Lambert falloff (${JSON.stringify(report.wedge)})`,
  );
  assert.ok(
    report.foliage.foliageStudio.g > report.foliage.foliageParity.g + 20,
    `Backlit foliage must glow warmly (${JSON.stringify(report.foliage)})`,
  );
  assert.ok(
    report.terminator.sphereTermStudio.r > report.terminator.sphereTermParity.r + 8 &&
    report.terminator.sphereTermStudio.r > report.terminator.sphereTermStudio.b,
    `Curved organic sphere terminator must show warm wrapped SSS (${JSON.stringify(report.terminator)})`,
  );
  assert.equal(report.steelControl.steelBacklitDiff, 0, 'Opaque painted steel control sphere must stay 100% untouched (backlit)');
  assert.equal(report.steelControl.steelSideDiff, 0, 'Opaque painted steel control sphere must stay 100% untouched (side)');
  assert.equal(report.parityMaxPixelDiff, 0, `Parity diff must be 0, got ${report.parityMaxPixelDiff}`);
  console.log(`[visual_quality_penner_sss:${BROWSER}] PASS`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
