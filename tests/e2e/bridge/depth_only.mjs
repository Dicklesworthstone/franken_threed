// Actual JS packet decoder -> WebGPU depth samples versus independent raw WebGPU.
// This does not execute Rust/Wasm exports. No application bundle build is needed.
// CHROMIUM_PATH=/path/to/chromium PLAYWRIGHT_MODULE_DIR=/path/to/node_modules/ \
//   node tests/e2e/bridge/depth_only.mjs
// Optional F3D_CHROMIUM_PACKAGE supplies serverless Chromium args/extraction.
import assert from 'node:assert/strict';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import http from 'node:http';
import {createRequire} from 'node:module';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const {chromium} = createRequire(process.env.PLAYWRIGHT_MODULE_DIR ?? '/opt/node-tools/node_modules/')('playwright');
const server = http.createServer(async (request, response) => {
  try {
    const pathname = new URL(request.url, 'http://localhost').pathname;
    if (pathname === '/') { response.setHeader('Content-Type', 'text/html'); response.end('<!doctype html>'); return; }
    if (pathname === '/favicon.ico') { response.writeHead(204).end(); return; }
    const filename = path.resolve(repo, '.' + decodeURIComponent(pathname));
    if (!filename.startsWith(repo + path.sep)) { response.writeHead(403).end(); return; }
    response.setHeader('Content-Type', /\.m?js$/.test(filename) ? 'text/javascript' : 'application/octet-stream');
    response.end(await readFile(filename));
  } catch (error) { response.writeHead(404).end(String(error)); }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
let browser, timer;
try {
  const pack = process.env.F3D_CHROMIUM_PACKAGE ? (await import(process.env.F3D_CHROMIUM_PACKAGE)).default : null;
  browser = await chromium.launch({headless: true,
    executablePath: pack ? await pack.executablePath() : process.env.CHROMIUM_PATH,
    args: [...(pack?.args ?? ['--no-sandbox', '--no-zygote', '--in-process-gpu']), '--renderer-process-limit=1',
      '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']});
  const page = await browser.newPage({userAgent: 'OpenAI File Downloader, XaiImageApiFetch/1.0'}), browserErrors = [];
  page.on('pageerror', error => browserErrors.push(String(error)));
  page.on('console', message => { if (message.type() === 'error') browserErrors.push(message.text()); });
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  const result = await Promise.race([page.evaluate(async () => {
    if (!navigator.gpu) throw Error('navigator.gpu is unavailable');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw Error('navigator.gpu.requestAdapter() returned null');
    const device = await adapter.requestDevice(), errors = [];
    device.addEventListener('uncapturederror', event => { errors.push(event.error.message); event.preventDefault(); });
    const {WebGpuBridgeHost} = await import('/tests/fixtures/gpu_bridge/bridge_runtime.js');
    const width = 32, height = 16, stride = device.limits.minUniformBufferOffsetAlignment;
    const uniforms = new Float32Array(stride * 3 / 4);
    uniforms.set([.75, 0, 16, 0]); uniforms.set([.5, 16, 32, 0], stride / 4);
    uniforms.set([.25, 8, 24, 0], stride / 2);
    const shader = `
      @group(0) @binding(0) var<uniform> settings: vec4f;
      @vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
        let p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
        return vec4f(p[i], .125, 1);
      }
      @fragment fn fs_main(@builtin(position) p: vec4f) -> @builtin(frag_depth) f32 {
        if (p.x < settings.y || p.x >= settings.z || (u32(p.y) / 2u) % 2u == 1u) { discard; }
        return settings.x;
      }`;
    const shaderBytes = new TextEncoder().encode(shader);
    const payload = new Uint8Array(shaderBytes.length + uniforms.byteLength);
    payload.set(shaderBytes); payload.set(new Uint8Array(uniforms.buffer), shaderBytes.length);
    const packet = commands => {
      const commandSize = commands.reduce((n, [, fields]) => n + 2 + 4 * fields.length, 0);
      const bytes = new Uint8Array(16 + commandSize + payload.length), view = new DataView(bytes.buffer);
      view.setUint32(0, 0x50443346, true); view.setUint16(4, 1, true);
      view.setUint32(8, commands.length, true); view.setUint32(12, payload.length, true);
      let offset = 16;
      for (const [opcode, fields] of commands) {
        view.setUint16(offset, opcode, true); offset += 2;
        for (const field of fields) { view.setUint32(offset, field, true); offset += 4; }
      }
      bytes.set(payload, offset); return bytes;
    };
    const pass = ({draw = 0, offset = 0, fresh = true, load = true} = {}) => [13, [
      (fresh ? 1 << 24 : 0) | (1 << 8) | 2, 0, 0, 0, 0, 0,
      100, 0, draw, offset, 1, 99, load ? 1 : 0, 0x3f800000,
    ]];
    const scissor = (x, y, w, h) => [10, [x, y, w, h]];
    // Sampling every depth sample also works for multisampled images, which
    // cannot be copied directly into a buffer or resolved as color textures.
    async function readDepth(texture, sampleCount) {
      const size = width * height * sampleCount * 4;
      const output = device.createBuffer({size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC});
      const readback = device.createBuffer({size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
      try {
        const module = device.createShaderModule({code: `
          @group(0) @binding(0) var image: texture_depth_${sampleCount === 1 ? '2d' : 'multisampled_2d'};
          @group(0) @binding(1) var<storage, read_write> values: array<f32>;
          @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) p: vec3u) {
            if (p.x >= ${width}u || p.y >= ${height}u) { return; }
            for (var sample = 0u; sample < ${sampleCount}u; sample++) {
              values[(p.y * ${width}u + p.x) * ${sampleCount}u + sample] =
                textureLoad(image, vec2i(p.xy), ${sampleCount === 1 ? '0' : 'i32(sample)'});
            }
          }`});
        const pipeline = device.createComputePipeline({layout: 'auto', compute: {module, entryPoint: 'main'}});
        const group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0), entries: [
          {binding: 0, resource: texture.createView()}, {binding: 1, resource: {buffer: output}},
        ]});
        const encoder = device.createCommandEncoder(), compute = encoder.beginComputePass();
        compute.setPipeline(pipeline); compute.setBindGroup(0, group); compute.dispatchWorkgroups(width / 8, height / 8); compute.end();
        encoder.copyBufferToBuffer(output, 0, readback, 0, size); device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const words = Array.from(new Uint32Array(readback.getMappedRange())); readback.unmap(); return words;
      } finally { output.destroy(); readback.destroy(); }
    }
    async function bridge(sampleCount, wrongImplSkipBundleStateReset = false) {
      const host = new WebGpuBridgeHost({wrongImplSkipBundleStateReset}); host.device = device;
      host.lastRenderTargetId = 777;
      const context = {getCurrentTexture() { throw Error('Depth-only pass borrowed the canvas'); }};
      const execute = commands => host.executePacket(packet(commands), context);
      try {
        await execute([
          [1, [1, uniforms.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST]],
          [2, [1, 0, shaderBytes.length, uniforms.byteLength]],
          [23, [99, width, height, 4, GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, sampleCount]],
          [26, [100, 0, shaderBytes.length, 5, 0, 1, 16, 0, 4, 1, 2, 0, 0, 0, sampleCount]],
          [7, [42, 100, 0, 3, stride, 1, 5]], pass({load: false}),
        ]);
        const texture = host.textures.get(99), frames = [await readDepth(texture, sampleCount)];
        await execute([pass(), scissor(0, 0, width, height / 2), pass({draw: 3, fresh: false}),
          scissor(0, 0, width, height), [8, [1, 42]], pass({draw: 3, fresh: false})]);
        frames.push(await readDepth(texture, sampleCount));
        await execute([pass(), scissor(8, 4, 16, 8), pass({draw: 3, offset: stride * 2, fresh: false})]);
        frames.push(await readDepth(texture, sampleCount));
        return {frames, textureCount: host.textures.size, lastRenderTargetId: host.lastRenderTargetId};
      } finally {
        for (const buffer of host.buffers.values()) buffer.destroy();
        for (const texture of host.textures.values()) texture.destroy();
      }
    }
    // Independently issue the equivalent native commands; never decode or
    // translate bridge packets for this reference.
    async function reference(sampleCount, omitFragment = false) {
      const texture = device.createTexture({size: [width, height], sampleCount, format: 'depth32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING});
      const buffer = device.createBuffer({size: uniforms.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
      try {
        device.queue.writeBuffer(buffer, 0, uniforms);
        const module = device.createShaderModule({code: shader});
        const layout = device.createBindGroupLayout({entries: [{binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: {type: 'uniform', hasDynamicOffset: true, minBindingSize: 16}}]});
        const pipeline = device.createRenderPipeline({layout: device.createPipelineLayout({bindGroupLayouts: [layout]}),
          vertex: {module, entryPoint: 'vs_main'},
          ...(omitFragment ? {} : {fragment: {module, entryPoint: 'fs_main', targets: []}}),
          primitive: {topology: 'triangle-list'}, multisample: {count: sampleCount},
          depthStencil: {format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less'}});
        const group = device.createBindGroup({layout, entries: [{binding: 0, resource: {buffer, size: 16}}]});
        const bundle = device.createRenderBundleEncoder({colorFormats: [], depthStencilFormat: 'depth32float',
          depthReadOnly: false, stencilReadOnly: true, sampleCount});
        bundle.setPipeline(pipeline); bundle.setBindGroup(0, group, [stride]); bundle.draw(3);
        const recorded = bundle.finish(), frames = [];
        for (let stage = 0; stage < 3; stage++) {
          const encoder = device.createCommandEncoder();
          const render = encoder.beginRenderPass({colorAttachments: [], depthStencilAttachment: {
            view: texture.createView(), depthClearValue: 1, depthLoadOp: stage === 0 ? 'clear' : 'load', depthStoreOp: 'store'}});
          if (stage === 1) {
            render.setScissorRect(0, 0, width, height / 2); render.setPipeline(pipeline); render.setBindGroup(0, group, [0]); render.draw(3);
            render.setScissorRect(0, 0, width, height); render.executeBundles([recorded]);
            render.setPipeline(pipeline); render.setBindGroup(0, group, [0]); render.draw(3);
          } else if (stage === 2) {
            render.setScissorRect(8, 4, 16, 8); render.setPipeline(pipeline); render.setBindGroup(0, group, [stride * 2]); render.draw(3);
          }
          render.end(); device.queue.submit([encoder.finish()]); frames.push(await readDepth(texture, sampleCount));
        }
        return {frames};
      } finally { texture.destroy(); buffer.destroy(); }
    }
    try {
      const cases = [];
      for (const sampleCount of [1, 4]) {
        const direct = await reference(sampleCount), candidate = await bridge(sampleCount);
        const negative = await reference(sampleCount, true);
        cases.push({sampleCount, direct, candidate, omittedFragment: negative});
      }
      let missingBundleReset;
      try { await bridge(1, true); } catch (error) { missingBundleReset = String(error.message); }
      await device.queue.onSubmittedWorkDone();
      const {vendor, architecture, device: adapterDevice, description} = adapter.info;
      return {cases, errors, missingBundleReset, width, height,
        adapter: {vendor, architecture, device: adapterDevice, description}};
    } finally { device.destroy(); }
  }), new Promise((_, reject) => { timer = setTimeout(() => reject(Error('Depth-only GPU check timed out after 45 seconds')), 45000); })]);
  assert.deepEqual(browserErrors, [], 'Unexpected browser errors');
  assert.deepEqual(result.errors, [], 'Unexpected uncaptured GPU errors');
  for (const {sampleCount, direct, candidate, omittedFragment} of result.cases) {
    assert.deepEqual(candidate.frames, direct.frames, `${sampleCount}x bridge/direct depth samples`);
    assert.equal(candidate.textureCount, 1, 'The bridge must allocate only its depth image');
    assert.equal(candidate.lastRenderTargetId, 777, 'Depth-only passes must preserve prior color output identity');
    assert.notDeepEqual(omittedFragment.frames[1], direct.frames[1], 'Dropping the fragment stage must be observable');
    for (let stage = 0; stage < 3; stage++) {
      const expected = new Float32Array(result.width * result.height * sampleCount);
      for (let y = 0; y < result.height; y++) for (let x = 0; x < result.width; x++) {
        let depth = 1;
        if (stage > 0 && Math.floor(y / 2) % 2 === 0) {
          depth = x < 16 ? .75 : .5;
          if (stage === 2 && x >= 8 && x < 24 && y >= 4 && y < 12) depth = .25;
        }
        for (let sample = 0; sample < sampleCount; sample++) expected[(y * result.width + x) * sampleCount + sample] = depth;
      }
      assert.deepEqual(candidate.frames[stage], Array.from(new Uint32Array(expected.buffer)),
        `${sampleCount}x stage ${stage}: clear, discard holes, fragment depth, and load preservation`);
    }
  }
  assert.match(result.missingBundleReset ?? '', /pipeline.*(set|bound)|no.*pipeline/i, 'Skipping bundle state restoration must fail GPU validation');
  const summary = {case: 'bridge_depth_only', status: 'pass', route: 'JS packet decoder -> WebGPU (no Wasm execution)',
    browserVersion: browser.version(), adapter: result.adapter, sampleCounts: [1, 4],
    checkpoints: ['clear-only', 'direct-bundle-direct', 'load-and-scissor'],
    exactDepthSamples: result.width * result.height * 5 * 3,
    gpuErrors: 0, negativeControls: ['omitted-fragment-diverges', 'missing-bundle-reset-rejects']};
  if (process.env.F3D_DEPTH_ONLY_OUTPUT) {
    await mkdir(process.env.F3D_DEPTH_ONLY_OUTPUT, {recursive: true});
    await writeFile(path.join(process.env.F3D_DEPTH_ONLY_OUTPUT, 'result.json'), JSON.stringify({summary, result}));
  }
  console.log(JSON.stringify(summary));
} catch (error) {
  console.error(JSON.stringify({status: 'failed', message: String(error.message).slice(0, 6000)})); process.exitCode = 1;
} finally {
  clearTimeout(timer); await browser?.close(); await new Promise(resolve => server.close(resolve));
}
