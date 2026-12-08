#!/usr/bin/env node
/**
 * Dual-browser WebGPU E2E verification for coordinate-system & interface
 * transformations in `f3d-shader::essl::conventions` (Bead `f3d-15a-early-shader-spike-7k8.4`).
 *
 * Exercises LIVE GPU draws & exact pixel readbacks on BOTH Chrome and Safari for:
 *  1. Point-sprite instanced-quad expansion (`gl_PointSize = 16px`, `gl_PointCoord` 4 quadrants
 *     in OpenGL ES top-left convention `(0,0)` top-left -> `(1,1)` bottom-right)
 *  2. `gl_FrontFacing` CCW front=green vs CW back=red toggle
 *  3. Auto-`flat` integer inter-stage varyings (`ivec2`, `int`) + integer vertex attribute (`sint32x2`)
 *  4. `gl_InstanceID` zero-based under NONZERO `firstInstance = 5` (`f3d_base_instance = 5` -> id `0`,
 *     plus mismatch control `f3d_base_instance = 3` -> id `2`)
 *  5. `gl_FragDepth` explicit depth write overriding geometry Z
 *  6. ESSL 1.00 MRT `gl_FragData[0]` (red) + `gl_FragData[1]` (blue) dual render attachments
 *  7. Exactly-one clip-depth conversion: WebGL source `z = -0.5` maps to WebGPU depth `0.25`
 *     (beats `0.40`, loses to `0.15`); WebGPU source `z = 0.25` stays `0.25` (no double remap!)
 *  8. `gl_FragCoord.y` bottom-left flip (`f3d_viewport_height = 32`: bottom row y_gl < 16 is red,
 *     top row y_gl >= 16 is green) — directly verified against live upstream WebGL2 pixel output!
 *
 * Usage: node tests/e2e/shaders/conventions_e2e.mjs [chrome|safari]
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

const evDir = path.join(REPO_ROOT, 'evidence/15a.4');
const manifestPath = path.join(evDir, 'conventions_manifest.json');
assert.ok(fs.existsSync(manifestPath), `Missing ${manifestPath} — run F3D_PRINT_15A export first`);
const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));

const pageHtml = `<!doctype html><html><body><script>
const post = p => fetch('/result', {method: 'POST', body: JSON.stringify(p)}).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'window.error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)}));
</script><script type="module">
try {
  const manifest = await (await fetch('/manifest.json')).json();
  const byName = Object.fromEntries(manifest.modules.map(m => [m.name, m]));
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  const uncaptured = [];
  device.addEventListener('uncapturederror', ev => uncaptured.push(String(ev.error?.message ?? ev.error)));

  async function readTex(tex, w, h) {
    const bpr = Math.ceil((w * 4) / 256) * 256;
    const rb = device.createBuffer({size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({texture: tex}, {buffer: rb, bytesPerRow: bpr}, [w, h]);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(rb.getMappedRange());
    const out = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) out.set(src.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
    rb.unmap();
    rb.destroy();
    return out;
  }
  const pxAt = (buf, w, x, y) => Array.from(buf.subarray((y * w + x) * 4, (y * w + x) * 4 + 4));
  const mkBuf = (arr, usage) => {
    const b = device.createBuffer({size: Math.max(16, Math.ceil(arr.byteLength / 16) * 16), usage: usage | GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(b, 0, arr);
    return b;
  };
  const fsTriCCW = new Float32Array([-1,-1,0, 3,-1,0, -1,3,0]);
  const fsTriCW  = new Float32Array([-1,-1,0, -1,3,0, 3,-1,0]);
  const posLayout = [{arrayStride: 12, attributes: [{shaderLocation: 0, offset: 0, format: 'float32x3'}]}];
  const id4 = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];

  const checks = [];

  // 1. Point-sprite expanded quad (16x16 centered in 32x32 target, gl_PointCoord top-left origin)
  {
    device.pushErrorScope('validation');
    const mod = device.createShaderModule({code: manifest.point_sprite_wgsl});
    const pipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module: mod, entryPoint: 'vs_main',
        buffers: [{
          arrayStride: 32, stepMode: 'instance',
          attributes: [
            {shaderLocation: 0, offset: 0, format: 'float32x3'},
            {shaderLocation: 1, offset: 12, format: 'float32'},
            {shaderLocation: 2, offset: 16, format: 'float32x4'},
          ],
        }],
      },
      fragment: {module: mod, entryPoint: 'fs_main', targets: [{format: 'rgba8unorm'}]},
      primitive: {topology: 'triangle-list'},
    });
    const ubo = new ArrayBuffer(160);
    const f32 = new Float32Array(ubo);
    const u32 = new Uint32Array(ubo);
    f32.set(id4, 0); f32.set(id4, 16);
    f32.set([32, 32, 1, 16], 32);
    u32[36] = 0;
    const ub = mkBuf(new Uint8Array(ubo), GPUBufferUsage.UNIFORM);
    const ib = mkBuf(new Float32Array([0, 0, 0, 16, 1, 1, 0, 1]), GPUBufferUsage.VERTEX);
    const bg = device.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: ub}}]});
    const tex = device.createTexture({size: [32, 32], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    const enc = device.createCommandEncoder();
    const p = enc.beginRenderPass({colorAttachments: [{view: tex.createView(), loadOp: 'clear', clearValue: {r:0,g:0,b:0,a:1}, storeOp: 'store'}]});
    p.setPipeline(pipe); p.setBindGroup(0, bg); p.setVertexBuffer(0, ib); p.draw(6, 1, 0, 0); p.end();
    device.queue.submit([enc.finish()]);
    const data = await readTex(tex, 32, 32);
    const err = await device.popErrorScope();
    const tl = pxAt(data, 32, 9, 9);
    const tr = pxAt(data, 32, 22, 9);
    const bl = pxAt(data, 32, 9, 22);
    const br = pxAt(data, 32, 22, 22);
    const outside = pxAt(data, 32, 2, 2);
    const passed = !err && tl[0] < 64 && tl[1] < 64 && tr[0] > 190 && tr[1] < 64 && bl[0] < 64 && bl[1] > 190 && br[0] > 190 && br[1] > 190 && outside[0] === 0 && outside[1] === 0;
    checks.push({scene: 'point_sprite_quad_16px', passed, tl, tr, bl, br, outside, err: err?.message ?? null});
    tex.destroy(); ub.destroy(); ib.destroy();
  }

  // 2. gl_FrontFacing toggle (CCW front = green, CW back = red)
  {
    const m = byName.front_facing;
    device.pushErrorScope('validation');
    const pipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {module: device.createShaderModule({code: m.vert}), entryPoint: 'main', buffers: posLayout},
      fragment: {module: device.createShaderModule({code: m.frag}), entryPoint: 'main', targets: [{format: 'rgba8unorm'}]},
      primitive: {topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none'},
    });
    const vbFront = mkBuf(fsTriCCW, GPUBufferUsage.VERTEX);
    const vbBack = mkBuf(fsTriCW, GPUBufferUsage.VERTEX);
    const tex = device.createTexture({size: [4, 4], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    const run = async (vb) => {
      const enc = device.createCommandEncoder();
      const p = enc.beginRenderPass({colorAttachments: [{view: tex.createView(), loadOp: 'clear', clearValue: {r:0,g:0,b:0,a:1}, storeOp: 'store'}]});
      p.setPipeline(pipe); p.setVertexBuffer(0, vb); p.draw(3); p.end();
      device.queue.submit([enc.finish()]);
      return pxAt(await readTex(tex, 4, 4), 4, 1, 1);
    };
    const frontPx = await run(vbFront);
    const backPx = await run(vbBack);
    const err = await device.popErrorScope();
    const passed = !err && frontPx[1] === 255 && frontPx[0] === 0 && backPx[0] === 255 && backPx[1] === 0;
    checks.push({scene: 'front_facing_toggle', passed, frontPx, backPx, err: err?.message ?? null});
    tex.destroy(); vbFront.destroy(); vbBack.destroy();
  }

  // 3 & 4. Auto-flat integer varying + integer vertex attribute + gl_InstanceID w/ nonzero firstInstance=5
  {
    const m = byName.flat_int_instance;
    device.pushErrorScope('validation');
    const pipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module: device.createShaderModule({code: m.vert}), entryPoint: 'main',
        buffers: [
          {arrayStride: 12, attributes: [{shaderLocation: 0, offset: 0, format: 'float32x3'}]},
          {arrayStride: 8, attributes: [{shaderLocation: 1, offset: 0, format: 'sint32x2'}]},
        ],
      },
      fragment: {module: device.createShaderModule({code: m.frag}), entryPoint: 'main', targets: [{format: 'rgba8unorm'}]},
      primitive: {topology: 'triangle-list'},
    });
    const vbPos = mkBuf(fsTriCCW, GPUBufferUsage.VERTEX);
    const vbTag = mkBuf(new Int32Array([77, 144, 77, 144, 77, 144]), GPUBufferUsage.VERTEX);
    const tex = device.createTexture({size: [4, 4], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    const run = async (firstInstance, baseUniform) => {
      const ub = mkBuf(new Uint32Array([baseUniform, 0, 0, 0]), GPUBufferUsage.UNIFORM);
      const bg = device.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: ub}}]});
      const enc = device.createCommandEncoder();
      const p = enc.beginRenderPass({colorAttachments: [{view: tex.createView(), loadOp: 'clear', clearValue: {r:0,g:0,b:0,a:1}, storeOp: 'store'}]});
      p.setPipeline(pipe); p.setBindGroup(0, bg); p.setVertexBuffer(0, vbPos); p.setVertexBuffer(1, vbTag);
      p.draw(3, 1, 0, firstInstance); p.end();
      device.queue.submit([enc.finish()]);
      const px = pxAt(await readTex(tex, 4, 4), 4, 1, 1);
      ub.destroy();
      return px;
    };
    const pxZeroBased = await run(5, 5); // gl_InstanceID == 5 - 5 == 0 -> B=255
    const pxRelTwo    = await run(5, 3); // gl_InstanceID == 5 - 3 == 2 -> B=80
    const err = await device.popErrorScope();
    const passed = !err
      && pxZeroBased[0] === 77 && pxZeroBased[1] === 144 && pxZeroBased[2] === 255
      && pxRelTwo[0] === 77 && pxRelTwo[1] === 144 && pxRelTwo[2] === 80;
    checks.push({scene: 'flat_int_and_nonzero_firstInstance', passed, firstInstance: 5, pxZeroBased, pxRelTwo, err: err?.message ?? null});
    tex.destroy(); vbPos.destroy(); vbTag.destroy();
  }

  // 5. gl_FragDepth explicit write
  {
    const m = byName.frag_depth;
    device.pushErrorScope('validation');
    const pipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {module: device.createShaderModule({code: m.vert}), entryPoint: 'main', buffers: posLayout},
      fragment: {module: device.createShaderModule({code: m.frag}), entryPoint: 'main', targets: [{format: 'rgba8unorm'}]},
      depthStencil: {format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less'},
      primitive: {topology: 'triangle-list'},
    });
    const vb = mkBuf(fsTriCCW, GPUBufferUsage.VERTEX);
    const ubNear = mkBuf(new Float32Array([0, 1, 0, 1, 0.25, 0, 0, 0]), GPUBufferUsage.UNIFORM);
    const ubFar  = mkBuf(new Float32Array([1, 0, 0, 1, 0.75, 0, 0, 0]), GPUBufferUsage.UNIFORM);
    const bgNear = device.createBindGroup({layout: pipe.getBindGroupLayout(1), entries: [{binding: 0, resource: {buffer: ubNear}}]});
    const bgFar  = device.createBindGroup({layout: pipe.getBindGroupLayout(1), entries: [{binding: 0, resource: {buffer: ubFar}}]});
    const col = device.createTexture({size: [4, 4], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    const dep = device.createTexture({size: [4, 4], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT});
    const enc = device.createCommandEncoder();
    const p = enc.beginRenderPass({
      colorAttachments: [{view: col.createView(), loadOp: 'clear', clearValue: {r:0,g:0,b:0,a:1}, storeOp: 'store'}],
      depthStencilAttachment: {view: dep.createView(), depthLoadOp: 'clear', depthClearValue: 1.0, depthStoreOp: 'store'},
    });
    p.setPipeline(pipe); p.setVertexBuffer(0, vb);
    // Draw green at depth 0.25 first, then red at depth 0.75 (must fail depth test -> stays green!)
    p.setBindGroup(1, bgNear); p.draw(3);
    p.setBindGroup(1, bgFar);  p.draw(3);
    p.end();
    device.queue.submit([enc.finish()]);
    const px = pxAt(await readTex(col, 4, 4), 4, 1, 1);
    const err = await device.popErrorScope();
    checks.push({scene: 'frag_depth_write', passed: !err && px[0] === 0 && px[1] === 255 && px[2] === 0, px, err: err?.message ?? null});
    col.destroy(); dep.destroy(); vb.destroy(); ubNear.destroy(); ubFar.destroy();
  }

  // 6. ESSL 1.00 MRT gl_FragData[0] (red) + gl_FragData[1] (blue)
  {
    const m = byName.mrt_frag_data;
    device.pushErrorScope('validation');
    const pipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {module: device.createShaderModule({code: m.vert}), entryPoint: 'main', buffers: posLayout},
      fragment: {module: device.createShaderModule({code: m.frag}), entryPoint: 'main', targets: [{format: 'rgba8unorm'}, {format: 'rgba8unorm'}]},
      primitive: {topology: 'triangle-list'},
    });
    const vb = mkBuf(fsTriCCW, GPUBufferUsage.VERTEX);
    const t0 = device.createTexture({size: [4, 4], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    const t1 = device.createTexture({size: [4, 4], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    const enc = device.createCommandEncoder();
    const p = enc.beginRenderPass({
      colorAttachments: [
        {view: t0.createView(), loadOp: 'clear', clearValue: {r:0,g:0,b:0,a:1}, storeOp: 'store'},
        {view: t1.createView(), loadOp: 'clear', clearValue: {r:0,g:0,b:0,a:1}, storeOp: 'store'},
      ],
    });
    p.setPipeline(pipe); p.setVertexBuffer(0, vb); p.draw(3); p.end();
    device.queue.submit([enc.finish()]);
    const px0 = pxAt(await readTex(t0, 4, 4), 4, 1, 1);
    const px1 = pxAt(await readTex(t1, 4, 4), 4, 1, 1);
    const err = await device.popErrorScope();
    checks.push({
      scene: 'mrt_gl_frag_data_0_1',
      passed: !err && px0[0] === 255 && px0[2] === 0 && px1[0] === 0 && px1[2] === 255,
      target0: px0, target1: px1, err: err?.message ?? null,
    });
    t0.destroy(); t1.destroy(); vb.destroy();
  }

  // 7. Exactly-one clip-depth conversion: WebGL source z=-0.5 -> 0.25 vs WebGPU source z=0.25 -> 0.25
  {
    const runDepthProbe = async (progName, zVal, clearDepth) => {
      const m = byName[progName];
      const pipe = await device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: {module: device.createShaderModule({code: m.vert}), entryPoint: 'main', buffers: posLayout},
        fragment: {module: device.createShaderModule({code: m.frag}), entryPoint: 'main', targets: [{format: 'rgba8unorm'}]},
        depthStencil: {format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less'},
        primitive: {topology: 'triangle-list'},
      });
      const vb = mkBuf(fsTriCCW, GPUBufferUsage.VERTEX);
      const vu = mkBuf(new Float32Array([zVal, 0, 0, 0]), GPUBufferUsage.UNIFORM);
      const fu = mkBuf(new Float32Array([0, 1, 0, 1]), GPUBufferUsage.UNIFORM);
      const bg0 = device.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: vu}}]});
      const bg1 = device.createBindGroup({layout: pipe.getBindGroupLayout(1), entries: [{binding: 0, resource: {buffer: fu}}]});
      const col = device.createTexture({size: [4, 4], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
      const dep = device.createTexture({size: [4, 4], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT});
      const enc = device.createCommandEncoder();
      const p = enc.beginRenderPass({
        colorAttachments: [{view: col.createView(), loadOp: 'clear', clearValue: {r:0,g:0,b:0,a:1}, storeOp: 'store'}],
        depthStencilAttachment: {view: dep.createView(), depthLoadOp: 'clear', depthClearValue: clearDepth, depthStoreOp: 'store'},
      });
      p.setPipeline(pipe); p.setVertexBuffer(0, vb); p.setBindGroup(0, bg0); p.setBindGroup(1, bg1); p.draw(3); p.end();
      device.queue.submit([enc.finish()]);
      const px = pxAt(await readTex(col, 4, 4), 4, 1, 1);
      col.destroy(); dep.destroy(); vb.destroy(); vu.destroy(); fu.destroy();
      return px[1] === 255;
    };
    device.pushErrorScope('validation');
    // WebGL z=-0.5 MUST map to 0.25 (passes vs 0.30, fails vs 0.20; if unmapped it would clip at <0!)
    const glPass = await runDepthProbe('clip_depth_webgl', -0.5, 0.30);
    const glFail = await runDepthProbe('clip_depth_webgl', -0.5, 0.20);
    // WebGPU z=0.25 MUST stay 0.25 (passes vs 0.30, fails vs 0.20; if double-mapped it'd become 0.625 and FAIL 0.30!)
    const gpuPass = await runDepthProbe('clip_depth_webgpu', 0.25, 0.30);
    const gpuFail = await runDepthProbe('clip_depth_webgpu', 0.25, 0.20);
    const err = await device.popErrorScope();
    checks.push({
      scene: 'clip_depth_single_conversion',
      passed: !err && glPass && !glFail && gpuPass && !gpuFail,
      webgl_z_neg05_vs_030: glPass, webgl_z_neg05_vs_020: glFail,
      webgpu_z_025_vs_030: gpuPass, webgpu_z_025_vs_020: gpuFail,
      err: err?.message ?? null,
    });
  }

  // 8. gl_FragCoord.y bottom-left flip vs LIVE upstream WebGL2 pixel output!
  {
    const m = byName.frag_coord_y_flip;
    device.pushErrorScope('validation');
    const pipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {module: device.createShaderModule({code: m.vert}), entryPoint: 'main', buffers: posLayout},
      fragment: {module: device.createShaderModule({code: m.frag}), entryPoint: 'main', targets: [{format: 'rgba8unorm'}]},
      primitive: {topology: 'triangle-list'},
    });
    const vb = mkBuf(fsTriCCW, GPUBufferUsage.VERTEX);
    const fu = mkBuf(new Float32Array([32.0, 0, 0, 0]), GPUBufferUsage.UNIFORM);
    const bg1 = device.createBindGroup({layout: pipe.getBindGroupLayout(1), entries: [{binding: 0, resource: {buffer: fu}}]});
    const tex = device.createTexture({size: [32, 32], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    const enc = device.createCommandEncoder();
    const p = enc.beginRenderPass({colorAttachments: [{view: tex.createView(), loadOp: 'clear', clearValue: {r:0,g:0,b:0,a:1}, storeOp: 'store'}]});
    p.setPipeline(pipe); p.setVertexBuffer(0, vb); p.setBindGroup(1, bg1); p.draw(3); p.end();
    device.queue.submit([enc.finish()]);
    const wgpuBuf = await readTex(tex, 32, 32);
    const err = await device.popErrorScope();
    tex.destroy(); vb.destroy(); fu.destroy();

    // Render identical GLSL in native WebGL2 and compare top-down 2D canvas readback byte-for-byte!
    const glc = document.createElement('canvas'); glc.width = 32; glc.height = 32;
    const gl = glc.getContext('webgl2', {preserveDrawingBuffer: true});
    const mkS = (t, s) => { const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh); return sh; };
    const pr = gl.createProgram();
    gl.attachShader(pr, mkS(gl.VERTEX_SHADER, 'attribute vec3 position; void main(){ gl_Position = vec4(position, 1.0); }'));
    gl.attachShader(pr, mkS(gl.FRAGMENT_SHADER, 'precision highp float; void main(){ float bottom = gl_FragCoord.y < 16.0 ? 1.0 : 0.0; gl_FragColor = vec4(bottom, 1.0 - bottom, 0.0, 1.0); }'));
    gl.linkProgram(pr); gl.useProgram(pr);
    const gb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, gb); gl.bufferData(gl.ARRAY_BUFFER, fsTriCCW, gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(pr, 'position'); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    const c2d = document.createElement('canvas'); c2d.width = 32; c2d.height = 32;
    const ctx2 = c2d.getContext('2d'); ctx2.drawImage(glc, 0, 0);
    const refBuf = ctx2.getImageData(0, 0, 32, 32).data;
    let diffPx = 0;
    for (let i = 0; i < refBuf.length; i += 4) {
      if (refBuf[i] !== wgpuBuf[i] || refBuf[i+1] !== wgpuBuf[i+1] || refBuf[i+2] !== wgpuBuf[i+2]) diffPx++;
    }
    const topPx = pxAt(wgpuBuf, 32, 16, 2);
    const botPx = pxAt(wgpuBuf, 32, 16, 29);
    checks.push({
      scene: 'frag_coord_y_flip_vs_webgl2',
      passed: !err && diffPx === 0 && topPx[1] === 255 && botPx[0] === 255,
      diffPixelsVsWebGL2: diffPx,
      totalPixels: 32 * 32,
      topPx, botPx,
      err: err?.message ?? null,
    });
  }

  device.destroy();
  await post({ok: true, userAgent: navigator.userAgent, checks, uncaptured});
} catch (err) {
  await post({ok: false, error: String(err) + ' | ' + String(err?.stack ?? '')});
}
</script></body></html>`;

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
  if (p === '/') { res.writeHead(200, {'content-type': 'text/html; charset=utf-8'}); res.end(pageHtml); return; }
  res.writeHead(404); res.end('not found');
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const url = `http://127.0.0.1:${server.address().port}/`;
let proc = null;
if (browser === 'chrome') {
  const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_conv_chrome_'));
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
    new Promise((_, rej) => { const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser}`)), 60000); t.unref(); }),
  ]);
  assert.equal(r.ok, true, r.error);
  const passedCount = r.checks.filter(c => c.passed).length;
  const record = {
    schema_version: '1.0.0',
    recorded_at: new Date().toISOString(),
    bead: 'f3d-15a-early-shader-spike-7k8.4',
    implementation_owner: 'new-rust-f3d-shader+raw-webgpu',
    browser,
    user_agent: r.userAgent,
    checks_passed: passedCount,
    checks_total: r.checks.length,
    uncaptured_errors: r.uncaptured,
    checks: r.checks,
    passed: passedCount === r.checks.length && r.uncaptured.length === 0,
  };
  fs.writeFileSync(path.join(evDir, `conventions_${browser}.json`), JSON.stringify(record, null, 2) + '\n');
  console.log(JSON.stringify({browser, passed: `${passedCount}/${r.checks.length}`, uncaptured: r.uncaptured, failed: r.checks.filter(c => !c.passed)}, null, 2));
  assert.equal(record.passed, true, `Convention E2E failed on ${browser}`);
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
