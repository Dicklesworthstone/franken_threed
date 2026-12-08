#!/usr/bin/env node
/**
 * Real-browser WebGPU compilation & smoke-render probe for WGSL emitted by
 * `crates/f3d-shader` (`essl` + `naga = "=31.0.1"`) across pinned Three.js r186
 * `ShaderLib` programs (Plan §9.4; Bead `f3d-15a-early-shader-spike-7k8.1`).
 *
 * Compiles every `*.vert.wgsl` and `*.frag.wgsl` pair in `<wgsl-dir>` via
 * `device.createShaderModule` + `getCompilationInfo()` (0 error messages allowed)
 * and renders a real offscreen pipeline smoke draw on `background` / `meshnormal`
 * (verifying non-zero output & zero uncaptured GPU validation errors).
 *
 * Usage: node tests/e2e/shaders/essl_corpus_probe.mjs <wgsl-dir> [chrome|safari]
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
const wgslDir = path.resolve(process.argv[2] ?? path.join(REPO_ROOT, 'evidence/15a.1/wgsl'));
const browser = process.argv[3] ?? 'chrome';
assert.ok(['chrome', 'safari'].includes(browser));
assert.ok(fs.existsSync(wgslDir), `Missing WGSL directory: ${wgslDir}`);

const vertFiles = fs.readdirSync(wgslDir).filter(f => f.endsWith('.vert.wgsl')).sort();
assert.ok(vertFiles.length >= 1, `No *.vert.wgsl files in ${wgslDir}`);
const corpus = vertFiles.map(vf => {
  const name = vf.slice(0, -'.vert.wgsl'.length);
  const ff = `${name}.frag.wgsl`;
  assert.ok(fs.existsSync(path.join(wgslDir, ff)), `Missing ${ff}`);
  return {
    name,
    vert: fs.readFileSync(path.join(wgslDir, vf), 'utf8'),
    frag: fs.readFileSync(path.join(wgslDir, ff), 'utf8'),
  };
});

const pageHtml = `<!doctype html><html><body><script>
const post = p => fetch('/result', {method: 'POST', body: JSON.stringify(p)}).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'window.error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)}));
</script><script type="module">
try {
  const corpus = await (await fetch('/corpus.json')).json();
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  const uncaptured = [];
  device.addEventListener('uncapturederror', ev => uncaptured.push(String(ev.error?.message ?? ev.error)));

  const results = [];
  for (const item of corpus) {
    const t0 = performance.now();
    device.pushErrorScope('validation');
    const vm = device.createShaderModule({label: item.name + '.vert', code: item.vert});
    const fm = device.createShaderModule({label: item.name + '.frag', code: item.frag});
    const [vi, fi] = await Promise.all([vm.getCompilationInfo(), fm.getCompilationInfo()]);
    const vErrs = vi.messages.filter(m => m.type === 'error').map(m => m.lineNum + ':' + m.message);
    const fErrs = fi.messages.filter(m => m.type === 'error').map(m => m.lineNum + ':' + m.message);
    const valErr = await device.popErrorScope();
    results.push({
      program: item.name,
      vertBytes: item.vert.length,
      fragBytes: item.frag.length,
      compileMs: +(performance.now() - t0).toFixed(3),
      vertErrors: vErrs,
      fragErrors: fErrs,
      validationError: valErr ? valErr.message : null,
      passed: vErrs.length === 0 && fErrs.length === 0 && !valErr,
    });
  }

  // Real pipeline creation + offscreen smoke draws on Rust/Naga-emitted meshbasic & meshnormal
  let smokePixel = null;
  let normalPixel = null;
  const id4 = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
  // Interleaved fullscreen triangle: position(vec3) + normal(vec3=[0,0,1]) + uv(vec2) = 8 floats (32B stride)
  const verts = new Float32Array([
    -1, -1, 0,  0, 0, 1,  0, 0,
     3, -1, 0,  0, 0, 1,  2, 0,
    -1,  3, 0,  0, 0, 1,  0, 2,
  ]);
  const vLayout = [{
    arrayStride: 32,
    attributes: [
      {shaderLocation: 0, offset: 0, format: 'float32x3'},
      {shaderLocation: 1, offset: 12, format: 'float32x3'},
      {shaderLocation: 2, offset: 24, format: 'float32x2'},
    ],
  }];
  const basic = corpus.find(c => c.name === 'meshbasic');
  if (basic) {
    device.pushErrorScope('validation');
    const vm = device.createShaderModule({code: basic.vert});
    const fm = device.createShaderModule({code: basic.frag});
    const pipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {module: vm, entryPoint: 'main', buffers: vLayout},
      fragment: {module: fm, entryPoint: 'main', targets: [{format: 'rgba8unorm'}]},
      primitive: {topology: 'triangle-list'},
    });
    const vb = device.createBuffer({size: verts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(vb, 0, verts);
    // Vertex F3dUniforms: modelViewMatrix (0) + projectionMatrix (64) + viewMatrix (128) = 192B
    const vUboData = new Float32Array([...id4, ...id4, ...id4]);
    const vUbo = device.createBuffer({size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(vUbo, 0, vUboData);
    // Fragment F3dUniforms: viewMatrix (0..64) + diffuse (64..76) + opacity (76..80) = 80B
    const fUboData = new Float32Array([...id4, 1.0, 0.0, 0.0, 1.0]);
    const fUbo = device.createBuffer({size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(fUbo, 0, fUboData);

    const bg0 = device.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: vUbo}}]});
    const bg1 = device.createBindGroup({layout: pipe.getBindGroupLayout(1), entries: [{binding: 0, resource: {buffer: fUbo}}]});
    const tex = device.createTexture({size: [4, 4], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    const rb = device.createBuffer({size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({colorAttachments: [{view: tex.createView(), loadOp: 'clear', clearValue: {r:0,g:0,b:0,a:1}, storeOp: 'store'}]});
    pass.setPipeline(pipe);
    pass.setVertexBuffer(0, vb);
    pass.setBindGroup(0, bg0);
    pass.setBindGroup(1, bg1);
    pass.draw(3);
    pass.end();
    enc.copyTextureToBuffer({texture: tex}, {buffer: rb, bytesPerRow: 256}, [1, 1]);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    smokePixel = Array.from(new Uint8Array(rb.getMappedRange()).slice(0, 4));
    rb.unmap();
    const smokeErr = await device.popErrorScope();
    if (smokeErr) uncaptured.push('smoke_basic:' + smokeErr.message);
    tex.destroy(); rb.destroy(); vb.destroy(); vUbo.destroy(); fUbo.destroy();
  }

  const normalProg = corpus.find(c => c.name === 'meshnormal');
  if (normalProg) {
    device.pushErrorScope('validation');
    const vm = device.createShaderModule({code: normalProg.vert});
    const fm = device.createShaderModule({code: normalProg.frag});
    const pipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {module: vm, entryPoint: 'main', buffers: vLayout},
      fragment: {module: fm, entryPoint: 'main', targets: [{format: 'rgba8unorm'}]},
      primitive: {topology: 'triangle-list'},
    });
    const vb = device.createBuffer({size: verts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(vb, 0, verts);
    // modelViewMatrix(0) + projectionMatrix(64) + viewMatrix(128) + normalMatrix std140 mat3x3 (192..240)
    const id3Std140 = [1,0,0,0, 0,1,0,0, 0,0,1,0];
    const vUboData = new Float32Array([...id4, ...id4, ...id4, ...id3Std140]);
    const vUbo = device.createBuffer({size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(vUbo, 0, vUboData);
    const fUbo = device.createBuffer({size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(fUbo, 0, new Float32Array([1.0, 0, 0, 0]));
    const bg0 = device.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: vUbo}}]});
    const bg1 = device.createBindGroup({layout: pipe.getBindGroupLayout(1), entries: [{binding: 0, resource: {buffer: fUbo}}]});
    const tex = device.createTexture({size: [4, 4], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    const rb = device.createBuffer({size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({colorAttachments: [{view: tex.createView(), loadOp: 'clear', clearValue: {r:0,g:0,b:0,a:1}, storeOp: 'store'}]});
    pass.setPipeline(pipe);
    pass.setVertexBuffer(0, vb);
    pass.setBindGroup(0, bg0);
    pass.setBindGroup(1, bg1);
    pass.draw(3);
    pass.end();
    enc.copyTextureToBuffer({texture: tex}, {buffer: rb, bytesPerRow: 256}, [1, 1]);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    normalPixel = Array.from(new Uint8Array(rb.getMappedRange()).slice(0, 4));
    rb.unmap();
    const normErr = await device.popErrorScope();
    if (normErr) uncaptured.push('smoke_normal:' + normErr.message);
    tex.destroy(); rb.destroy(); vb.destroy(); vUbo.destroy(); fUbo.destroy();
  }

  device.destroy();
  await post({
    ok: true,
    userAgent: navigator.userAgent,
    count: results.length,
    passedCount: results.filter(r => r.passed).length,
    results,
    smokePixel,
    normalPixel,
    uncaptured,
  });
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
    req.on('end', () => {
      try { const parsed = JSON.parse(body); res.writeHead(200); res.end('ok'); resolveRes(parsed); }
      catch (err) { res.writeHead(400); res.end(String(err)); }
    });
    return;
  }
  if (p === '/corpus.json') { res.writeHead(200, {'content-type': 'application/json'}); res.end(JSON.stringify(corpus)); return; }
  if (p === '/') { res.writeHead(200, {'content-type': 'text/html; charset=utf-8'}); res.end(pageHtml); return; }
  res.writeHead(404); res.end('not found');
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const url = `http://127.0.0.1:${server.address().port}/`;
let proc = null;
if (browser === 'chrome') {
  const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_essl_chrome_'));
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
  const outDir = path.join(REPO_ROOT, 'evidence/15a.1');
  fs.mkdirSync(outDir, {recursive: true});
  const record = {
    schema_version: '1.0.0',
    recorded_at: new Date().toISOString(),
    bead: 'f3d-15a-early-shader-spike-7k8.1',
    browser,
    user_agent: r.userAgent,
    programs_tested: r.count,
    programs_compiled_ok: r.passedCount,
    meshbasic_smoke_pixel_rgba: r.smokePixel,
    meshnormal_smoke_pixel_rgba: r.normalPixel,
    uncaptured_errors: r.uncaptured,
    results: r.results,
    passed: r.passedCount === r.count && r.uncaptured.length === 0,
  };
  fs.writeFileSync(path.join(outDir, `essl_corpus_${browser}.json`), JSON.stringify(record, null, 2) + '\n');
  console.log(JSON.stringify({
    browser,
    compiled: `${r.passedCount}/${r.count}`,
    smokePixel: r.smokePixel,
    normalPixel: r.normalPixel,
    uncaptured: r.uncaptured,
    failed: r.results.filter(x => !x.passed),
  }, null, 2));
  assert.equal(r.passedCount, r.count, `Failed WGSL compilation on ${browser}`);
  assert.deepEqual(r.uncaptured, [], `Uncaptured WebGPU errors on ${browser}`);
  assert.deepEqual(r.smokePixel, [255, 0, 0, 255], `Unexpected meshbasic smoke pixel: ${JSON.stringify(r.smokePixel)}`);
  assert.ok(
    r.normalPixel && Math.abs(r.normalPixel[0] - 128) <= 1 && Math.abs(r.normalPixel[1] - 128) <= 1 && r.normalPixel[2] === 255 && r.normalPixel[3] === 255,
    `Unexpected meshnormal smoke pixel: ${JSON.stringify(r.normalPixel)}`,
  );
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
