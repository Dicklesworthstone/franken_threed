#!/usr/bin/env node
/**
 * Dual-browser differential render test for H1's `MeshToonNodeMaterial` lowered
 * natively by `crates/f3d-shader/src/toon_node.rs` (Bead `f3d-15a-early-shader-spike-7k8.3`).
 *
 * Compares:
 *  - Reference: pinned Three.js r186 `THREE.WebGPURenderer` + `THREE.MeshToonNodeMaterial`
 *  - Candidate: raw WebGPU rendering using ONLY the WGSL emitted by `f3d-shader::toon_node`
 *
 * Scenes tested (320x240, antialias: false, pixelRatio: 1, H1 light 0xffffff @ 3.4, bg 0xc1c1c1):
 *  1. `h1_geometry_set`: Box, Sphere, Cone, TorusKnot, Icosahedron + back-facing DoubleSide Plane
 *     with distinct per-object colors (`h1_toon_regular.wgsl`).
 *  2. `h1_instanced_color`: 6-instance `InstancedMesh` with varied rotations, non-uniform scale,
 *     and per-instance colors (`h1_toon_instanced_color.wgsl`).
 *  3. `h1_gradient_map`: Sphere + TorusKnot with a 4-stop `DataTexture` `gradientMap` (`h1_toon_gradient_map.wgsl`).
 *
 * Usage: node tests/e2e/shaders/h1_toon_diff.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {findChromeBinary} from '../webgpu_renderer/chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const browser = process.argv[2] ?? 'chrome';
assert.ok(['chrome', 'safari'].includes(browser));

const evDir = path.join(REPO_ROOT, 'evidence/15a.3');
const manifestPath = path.join(evDir, 'h1_toon_manifest.json');
assert.ok(fs.existsSync(manifestPath), `Missing ${manifestPath} — run F3D_PRINT_15A export first`);
const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));

const pageHtml = `<!doctype html><html><body><script>
const post = p => fetch('/result', {method: 'POST', body: JSON.stringify(p)}).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'window.error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)}));
</script><script type="module">
import * as THREE from '/upstream/build/three.webgpu.js';

const W = 320, H = 240;
const CHANNEL_TOL = 4;
const MAX_MISMATCH_PCT = 0.5;

function diffBuffers(ref, cand) {
  const n = W * H;
  let maxDiff = 0, sumAbs = 0, overTol = 0;
  for (let i = 0; i < n * 4; i += 4) {
    const dr = Math.abs(ref[i] - cand[i]);
    const dg = Math.abs(ref[i+1] - cand[i+1]);
    const db = Math.abs(ref[i+2] - cand[i+2]);
    const dm = Math.max(dr, dg, db);
    if (dm > maxDiff) maxDiff = dm;
    sumAbs += dr + dg + db;
    if (dm > CHANNEL_TOL) overTol++;
  }
  return {
    totalPixels: n,
    channelTol: CHANNEL_TOL,
    maxChannelDiff: maxDiff,
    meanAbsDiff: +(sumAbs / (n * 3)).toFixed(4),
    diffPixelsOverTol: overTol,
    mismatchPct: +((overTol / n) * 100).toFixed(4),
  };
}

function captureCanvas(canvas) {
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const ctx = c.getContext('2d'); ctx.drawImage(canvas, 0, 0);
  return new Uint8Array(ctx.getImageData(0, 0, W, H).data);
}

try {
  const manifest = await (await fetch('/manifest.json')).json();
  const variants = Object.fromEntries(manifest.variants.map(v => [v.label, v]));

  // Upstream pinned THREE.WebGPURenderer reference
  const refRenderer = new THREE.WebGPURenderer({antialias: false, alpha: false});
  refRenderer.setPixelRatio(1);
  refRenderer.setSize(W, H, false);
  refRenderer.outputColorSpace = THREE.SRGBColorSpace;
  refRenderer.toneMapping = THREE.NoToneMapping;
  await refRenderer.init();
  document.body.appendChild(refRenderer.domElement);

  // Raw WebGPU device executing our Rust-lowered toon_node WGSL
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const uncaptured = [];
  device.addEventListener('uncapturederror', ev => uncaptured.push(String(ev.error?.message ?? ev.error)));

  // Compile-check all lowered variants first
  const compileResults = [];
  for (const v of manifest.variants) {
    device.pushErrorScope('validation');
    const mod = device.createShaderModule({label: v.label, code: v.wgsl});
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter(m => m.type === 'error').map(m => m.lineNum + ':' + m.message);
    const valErr = await device.popErrorScope();
    compileResults.push({label: v.label, wgslBytes: v.wgsl.length, errors: errs, validationError: valErr?.message ?? null, passed: errs.length === 0 && !valErr});
  }

  const mkBuf = (arr, usage) => {
    const sz = Math.max(16, Math.ceil(arr.byteLength / 16) * 16);
    const b = device.createBuffer({size: sz, usage: usage | GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(b, 0, arr);
    return b;
  };
  async function readTex(tex) {
    const bpr = Math.ceil((W * 4) / 256) * 256;
    const rb = device.createBuffer({size: bpr * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({texture: tex}, {buffer: rb, bytesPerRow: bpr}, [W, H]);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(rb.getMappedRange());
    const out = new Uint8Array(W * H * 4);
    for (let y = 0; y < H; y++) out.set(src.subarray(y * bpr, y * bpr + W * 4), y * W * 4);
    rb.unmap(); rb.destroy();
    return out;
  }
  function packMat3Std140(m3) {
    const e = m3.elements;
    return [e[0], e[1], e[2], 0, e[3], e[4], e[5], 0, e[6], e[7], e[8], 0];
  }
  function uploadGeom(geom) {
    const pos = geom.getAttribute('position');
    const norm = geom.getAttribute('normal');
    const inter = new Float32Array(pos.count * 6);
    for (let i = 0; i < pos.count; i++) {
      inter[i*6+0] = pos.getX(i); inter[i*6+1] = pos.getY(i); inter[i*6+2] = pos.getZ(i);
      inter[i*6+3] = norm.getX(i); inter[i*6+4] = norm.getY(i); inter[i*6+5] = norm.getZ(i);
    }
    const vb = mkBuf(inter, GPUBufferUsage.VERTEX);
    const idxAttr = geom.getIndex();
    let ib = null, indexFormat = null, drawCount = pos.count;
    if (idxAttr) {
      const arr = idxAttr.array instanceof Uint32Array ? idxAttr.array : new Uint32Array(idxAttr.array);
      ib = mkBuf(arr, GPUBufferUsage.INDEX);
      indexFormat = 'uint32';
      drawCount = arr.length;
    }
    return {vb, ib, indexFormat, drawCount};
  }
  function makeFrameBuf(camera, light, ambientColor = [0, 0, 0]) {
    camera.updateMatrixWorld(true);
    const lightWorld = new THREE.Vector3().setFromMatrixPosition(light.matrixWorld);
    const targetWorld = new THREE.Vector3().setFromMatrixPosition(light.target.matrixWorld);
    const dirView = lightWorld.sub(targetWorld).transformDirection(camera.matrixWorldInverse).normalize();
    const lc = light.color;
    const ab = new ArrayBuffer(128);
    const f = new Float32Array(ab);
    const u = new Uint32Array(ab);
    f.set(camera.projectionMatrix.elements, 0);        // 0..64
    f.set([ambientColor[0], ambientColor[1], ambientColor[2], 0], 16); // 64..80
    u[20] = 1;                                         // 80..96 (dir_light_count = 1)
    f.set([dirView.x, dirView.y, dirView.z, 0], 24);   // 96..112
    f.set([lc.r * light.intensity, lc.g * light.intensity, lc.b * light.intensity, 0], 28); // 112..128
    return mkBuf(new Uint8Array(ab), GPUBufferUsage.UNIFORM);
  }
  const vLayout = [{
    arrayStride: 24,
    attributes: [
      {shaderLocation: 0, offset: 0, format: 'float32x3'},
      {shaderLocation: 1, offset: 12, format: 'float32x3'},
    ],
  }];
  const bgClear = {r: 0xc1/255, g: 0xc1/255, b: 0xc1/255, a: 1.0};

  const scenes = [];

  // Scene 1: H1 geometry set (Box, Sphere, Cone, TorusKnot, Icosahedron + back-facing DoubleSide Plane)
  {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xc1c1c1);
    const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 100);
    camera.position.set(0, 0.8, 7.2);
    camera.lookAt(0, 0, 0);
    // H1 exact light: DirectionalLight(0xffffff, 3.4) at default (0, 1, 0)
    const light = new THREE.DirectionalLight(0xffffff, 3.4);
    scene.add(light); scene.add(light.target);

    const specs = [
      [new THREE.BoxGeometry(1.1, 1.1, 1.1), 0xe05252, [-2.4, 1.0, 0], [0.4, 0.6, 0.2]],
      [new THREE.SphereGeometry(0.75, 24, 18), 0x3b82f6, [0, 1.0, 0], [0, 0, 0]],
      [new THREE.ConeGeometry(0.7, 1.3, 20), 0x22c55e, [2.4, 1.0, 0], [0.3, 0.2, -0.4]],
      [new THREE.TorusKnotGeometry(0.55, 0.18, 64, 12), 0xf59e0b, [-1.5, -1.0, 0], [0.5, 0.3, 0]],
      [new THREE.IcosahedronGeometry(0.75, 0), 0xa855f7, [0.9, -1.0, 0], [0.2, 0.7, 0.1]],
      // Back-facing plane rotated PI on Y to verify DoubleSide front_facing flip!
      [new THREE.PlaneGeometry(1.1, 1.1), 0x14b8a6, [2.6, -1.0, 0], [0.5, Math.PI, 0]],
    ];
    const meshes = specs.map(([g, hex, pos, rot]) => {
      const m = new THREE.Mesh(g, new THREE.MeshToonNodeMaterial({color: hex, side: THREE.DoubleSide}));
      m.position.set(...pos); m.rotation.set(...rot);
      scene.add(m);
      return m;
    });

    refRenderer.render(scene, camera);
    const refPx = captureCanvas(refRenderer.domElement);
    // Reference render updated camera.coordinateSystem = WebGPUCoordinateSystem & projectionMatrix!
    scene.updateMatrixWorld(true);

    device.pushErrorScope('validation');
    const mod = device.createShaderModule({code: variants.h1_toon_regular.wgsl});
    const pipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {module: mod, entryPoint: 'vs_main', buffers: vLayout},
      fragment: {module: mod, entryPoint: 'fs_main', targets: [{format: 'rgba8unorm'}]},
      depthStencil: {format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less-equal'},
      primitive: {topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none'},
    });
    const frameBuf = makeFrameBuf(camera, light);
    const col = device.createTexture({size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    const dep = device.createTexture({size: [W, H], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT});
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{view: col.createView(), loadOp: 'clear', clearValue: bgClear, storeOp: 'store'}],
      depthStencilAttachment: {view: dep.createView(), depthLoadOp: 'clear', depthClearValue: 1.0, depthStoreOp: 'store'},
    });
    pass.setPipeline(pipe);
    const cleanup = [frameBuf];
    for (const m of meshes) {
      const mv = new THREE.Matrix4().multiplyMatrices(camera.matrixWorldInverse, m.matrixWorld);
      const nm = new THREE.Matrix3().getNormalMatrix(mv);
      const ob = mkBuf(new Float32Array([...mv.elements, ...packMat3Std140(nm)]), GPUBufferUsage.UNIFORM);
      const c = m.material.color;
      const mb = mkBuf(new Float32Array([c.r, c.g, c.b, 1.0, 0, 0, 0, 1.0]), GPUBufferUsage.UNIFORM);
      const ug = uploadGeom(m.geometry);
      cleanup.push(ob, mb, ug.vb); if (ug.ib) cleanup.push(ug.ib);
      const bg0 = device.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: frameBuf}}, {binding: 1, resource: {buffer: ob}}]});
      const bg1 = device.createBindGroup({layout: pipe.getBindGroupLayout(1), entries: [{binding: 0, resource: {buffer: mb}}]});
      pass.setBindGroup(0, bg0); pass.setBindGroup(1, bg1); pass.setVertexBuffer(0, ug.vb);
      if (ug.ib) { pass.setIndexBuffer(ug.ib, ug.indexFormat); pass.drawIndexed(ug.drawCount); }
      else pass.draw(ug.drawCount);
    }
    pass.end();
    device.queue.submit([enc.finish()]);
    const candPx = await readTex(col);
    const valErr = await device.popErrorScope();
    col.destroy(); dep.destroy(); cleanup.forEach(b => b.destroy());
    const diff = diffBuffers(refPx, candPx);
    scenes.push({scene: 'h1_geometry_set', variant: 'h1_toon_regular', ...diff, validationError: valErr?.message ?? null, passed: !valErr && diff.mismatchPct <= MAX_MISMATCH_PCT});
  }

  // Scene 2: H1 InstancedMesh with per-instance matrices (incl. non-uniform scale) & colors
  {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xc1c1c1);
    const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 100);
    camera.position.set(0, 0.6, 6.8); camera.lookAt(0, 0, 0);
    const light = new THREE.DirectionalLight(0xffffff, 3.4);
    light.position.set(0.4, 1.0, 0.5);
    scene.add(light); scene.add(light.target);

    const geom = new THREE.SphereGeometry(0.65, 22, 16);
    const mat = new THREE.MeshToonNodeMaterial({color: 0xffffff, side: THREE.DoubleSide});
    const count = 6;
    const inst = new THREE.InstancedMesh(geom, mat, count);
    const dummy = new THREE.Object3D();
    const palette = [0xdc2626, 0x2563eb, 0x16a34a, 0xd97706, 0x9333ea, 0x0d9488];
    const storageData = new Float32Array(count * 20);
    for (let i = 0; i < count; i++) {
      dummy.position.set((i % 3 - 1) * 2.1, i < 3 ? 0.95 : -0.95, 0);
      dummy.rotation.set(i * 0.4, i * 0.6, 0.2);
      dummy.scale.set(1.0, 0.75 + 0.15 * (i % 3), 1.0);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
      const colObj = new THREE.Color(palette[i]);
      inst.setColorAt(i, colObj);
      storageData.set(dummy.matrix.elements, i * 20);
      storageData.set([colObj.r, colObj.g, colObj.b, 1.0], i * 20 + 16);
    }
    inst.instanceMatrix.needsUpdate = true;
    inst.instanceColor.needsUpdate = true;
    scene.add(inst);

    refRenderer.render(scene, camera);
    const refPx = captureCanvas(refRenderer.domElement);
    scene.updateMatrixWorld(true);

    device.pushErrorScope('validation');
    const mod = device.createShaderModule({code: variants.h1_toon_instanced_color.wgsl});
    const pipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {module: mod, entryPoint: 'vs_main', buffers: vLayout},
      fragment: {module: mod, entryPoint: 'fs_main', targets: [{format: 'rgba8unorm'}]},
      depthStencil: {format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less-equal'},
      primitive: {topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none'},
    });
    const frameBuf = makeFrameBuf(camera, light);
    const mv = new THREE.Matrix4().multiplyMatrices(camera.matrixWorldInverse, inst.matrixWorld);
    const nm = new THREE.Matrix3().getNormalMatrix(mv);
    const ob = mkBuf(new Float32Array([...mv.elements, ...packMat3Std140(nm)]), GPUBufferUsage.UNIFORM);
    const sb = mkBuf(storageData, GPUBufferUsage.STORAGE);
    const mb = mkBuf(new Float32Array([1, 1, 1, 1, 0, 0, 0, 1]), GPUBufferUsage.UNIFORM);
    const ug = uploadGeom(geom);
    const bg0 = device.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [
      {binding: 0, resource: {buffer: frameBuf}},
      {binding: 1, resource: {buffer: ob}},
      {binding: 2, resource: {buffer: sb}},
    ]});
    const bg1 = device.createBindGroup({layout: pipe.getBindGroupLayout(1), entries: [{binding: 0, resource: {buffer: mb}}]});
    const col = device.createTexture({size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    const dep = device.createTexture({size: [W, H], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT});
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{view: col.createView(), loadOp: 'clear', clearValue: bgClear, storeOp: 'store'}],
      depthStencilAttachment: {view: dep.createView(), depthLoadOp: 'clear', depthClearValue: 1.0, depthStoreOp: 'store'},
    });
    pass.setPipeline(pipe); pass.setBindGroup(0, bg0); pass.setBindGroup(1, bg1); pass.setVertexBuffer(0, ug.vb);
    pass.setIndexBuffer(ug.ib, ug.indexFormat); pass.drawIndexed(ug.drawCount, count);
    pass.end();
    device.queue.submit([enc.finish()]);
    const candPx = await readTex(col);
    const valErr = await device.popErrorScope();
    col.destroy(); dep.destroy(); frameBuf.destroy(); ob.destroy(); sb.destroy(); mb.destroy(); ug.vb.destroy(); ug.ib.destroy();
    const diff = diffBuffers(refPx, candPx);
    scenes.push({scene: 'h1_instanced_color', variant: 'h1_toon_instanced_color', ...diff, validationError: valErr?.message ?? null, passed: !valErr && diff.mismatchPct <= MAX_MISMATCH_PCT});
  }

  // Scene 3: MeshToonNodeMaterial with explicit 4-stop gradientMap DataTexture
  {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xc1c1c1);
    const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 100);
    camera.position.set(0, 0, 4.2); camera.lookAt(0, 0, 0);
    const light = new THREE.DirectionalLight(0xffffff, 3.0);
    light.position.set(1, 1, 1);
    scene.add(light); scene.add(light.target);

    const rampBytes = new Uint8Array([50,50,50,255, 120,120,120,255, 190,190,190,255, 255,255,255,255]);
    const gradTex = new THREE.DataTexture(rampBytes, 4, 1, THREE.RGBAFormat);
    gradTex.minFilter = THREE.NearestFilter; gradTex.magFilter = THREE.NearestFilter;
    gradTex.generateMipmaps = false; gradTex.needsUpdate = true;

    const geom = new THREE.SphereGeometry(1.15, 32, 24);
    const mat = new THREE.MeshToonNodeMaterial({color: 0x4f8ef7, gradientMap: gradTex, side: THREE.DoubleSide});
    const mesh = new THREE.Mesh(geom, mat);
    scene.add(mesh);

    refRenderer.render(scene, camera);
    const refPx = captureCanvas(refRenderer.domElement);
    scene.updateMatrixWorld(true);

    device.pushErrorScope('validation');
    const mod = device.createShaderModule({code: variants.h1_toon_gradient_map.wgsl});
    const pipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {module: mod, entryPoint: 'vs_main', buffers: vLayout},
      fragment: {module: mod, entryPoint: 'fs_main', targets: [{format: 'rgba8unorm'}]},
      depthStencil: {format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less-equal'},
      primitive: {topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none'},
    });
    const gTex = device.createTexture({size: [4, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST});
    device.queue.writeTexture({texture: gTex}, rampBytes, {bytesPerRow: 16}, [4, 1]);
    const gSmp = device.createSampler({minFilter: 'nearest', magFilter: 'nearest', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge'});
    const frameBuf = makeFrameBuf(camera, light);
    const mv = new THREE.Matrix4().multiplyMatrices(camera.matrixWorldInverse, mesh.matrixWorld);
    const nm = new THREE.Matrix3().getNormalMatrix(mv);
    const ob = mkBuf(new Float32Array([...mv.elements, ...packMat3Std140(nm)]), GPUBufferUsage.UNIFORM);
    const c = mat.color;
    const mb = mkBuf(new Float32Array([c.r, c.g, c.b, 1, 0, 0, 0, 1]), GPUBufferUsage.UNIFORM);
    const ug = uploadGeom(geom);
    const bg0 = device.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: frameBuf}}, {binding: 1, resource: {buffer: ob}}]});
    const bg1 = device.createBindGroup({layout: pipe.getBindGroupLayout(1), entries: [
      {binding: 0, resource: {buffer: mb}},
      {binding: 1, resource: gTex.createView()},
      {binding: 2, resource: gSmp},
    ]});
    const col = device.createTexture({size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    const dep = device.createTexture({size: [W, H], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT});
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{view: col.createView(), loadOp: 'clear', clearValue: bgClear, storeOp: 'store'}],
      depthStencilAttachment: {view: dep.createView(), depthLoadOp: 'clear', depthClearValue: 1.0, depthStoreOp: 'store'},
    });
    pass.setPipeline(pipe); pass.setBindGroup(0, bg0); pass.setBindGroup(1, bg1); pass.setVertexBuffer(0, ug.vb);
    pass.setIndexBuffer(ug.ib, ug.indexFormat); pass.drawIndexed(ug.drawCount);
    pass.end();
    device.queue.submit([enc.finish()]);
    const candPx = await readTex(col);
    const valErr = await device.popErrorScope();
    col.destroy(); dep.destroy(); gTex.destroy(); frameBuf.destroy(); ob.destroy(); mb.destroy(); ug.vb.destroy(); ug.ib.destroy();
    const diff = diffBuffers(refPx, candPx);
    scenes.push({scene: 'h1_gradient_map', variant: 'h1_toon_gradient_map', ...diff, validationError: valErr?.message ?? null, passed: !valErr && diff.mismatchPct <= MAX_MISMATCH_PCT});
  }

  device.destroy();
  refRenderer.dispose();
  await post({ok: true, userAgent: navigator.userAgent, compileResults, scenes, uncaptured});
} catch (err) {
  await post({ok: false, error: String(err) + ' | ' + String(err?.stack ?? '')});
}
</script></body></html>`;

const upstreamRoot = path.join(REPO_ROOT, 'upstream/three.js');
let resolveRes;
const done = new Promise(r => { resolveRes = r; });
const server = http.createServer((req, res) => {
  const p = new URL(req.url, 'http://127.0.0.1').pathname;
  if (req.method === 'POST' && p === '/result') {
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => { res.writeHead(200); res.end('ok'); resolveRes(JSON.parse(body)); });
    return;
  }
  if (p === '/manifest.json') { res.writeHead(200, {'content-type': 'application/json'}); res.end(JSON.stringify(manifest)); return; }
  if (p.startsWith('/upstream/')) {
    const rel = path.normalize(p.slice('/upstream/'.length));
    const full = path.join(upstreamRoot, rel);
    if (full.startsWith(upstreamRoot) && fs.existsSync(full) && fs.statSync(full).isFile()) {
      res.writeHead(200, {'content-type': 'application/javascript; charset=utf-8'});
      fs.createReadStream(full).pipe(res);
      return;
    }
  }
  if (p === '/') { res.writeHead(200, {'content-type': 'text/html; charset=utf-8'}); res.end(pageHtml); return; }
  res.writeHead(404); res.end('not found');
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const url = `http://127.0.0.1:${server.address().port}/`;
let proc = null;
if (browser === 'chrome') {
  const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_h1toon_chrome_'));
  proc = spawn(findChromeBinary(), [
    '--headless=new', '--no-first-run', '--no-default-browser-check',
    '--enable-unsafe-webgpu', `--user-data-dir=${prof}`, url,
  ], {stdio: 'ignore'});
} else {
  proc = spawn('open', ['-a', 'Safari', url], {stdio: 'ignore'});
}
try {
  const r = await Promise.race([
    done,
    new Promise((_, rej) => { const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser}`)), 90000); t.unref(); }),
  ]);
  assert.equal(r.ok, true, r.error);
  const allCompiled = r.compileResults.every(c => c.passed);
  const allScenes = r.scenes.every(s => s.passed);
  const record = {
    schema_version: '1.0.0',
    recorded_at: new Date().toISOString(),
    bead: 'f3d-15a-early-shader-spike-7k8.3',
    reference_oracle: 'pinned three.js r186 THREE.WebGPURenderer + MeshToonNodeMaterial',
    implementation_owner: 'new-rust-f3d-shader::toon_node+raw-webgpu',
    browser,
    user_agent: r.userAgent,
    compile_results: r.compileResults,
    scenes: r.scenes,
    node_coverage_summary: manifest.variants.map(v => ({
      label: v.label,
      fully_translated: v.fully_translated,
      translated_count: v.translated_count,
      fallback_count: v.fallback_count,
      coverage: v.coverage,
    })),
    uncaptured_errors: r.uncaptured,
    passed: allCompiled && allScenes && r.uncaptured.length === 0,
  };
  fs.writeFileSync(path.join(evDir, `h1_toon_${browser}.json`), JSON.stringify(record, null, 2) + '\n');
  console.log(JSON.stringify({
    browser,
    compiled: `${r.compileResults.filter(c => c.passed).length}/${r.compileResults.length}`,
    scenes: r.scenes,
    uncaptured: r.uncaptured,
  }, null, 2));
  assert.equal(record.passed, true, `H1 toon differential render failed on ${browser}`);
} finally {
  if (browser === 'chrome' && proc && proc.exitCode === null) {
    proc.kill('SIGTERM');
    const t = setTimeout(() => { if (proc.exitCode === null) proc.kill('SIGKILL'); }, 1000);
    t.unref();
  }
  proc?.unref?.();
  server.closeAllConnections?.();
  await new Promise(r => server.close(r));
}
