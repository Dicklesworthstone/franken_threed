// Rust-produced MRT packets -> the production JS bridge -> real WebGPU pixels.
// No application bundle or Wasm export is used by this browser check.
// F3D_MRT_PACKET_DIR=/path/to/rust-packets CHROMIUM_PATH=/path/to/chromium \
//   PLAYWRIGHT_MODULE_DIR=/path/to/node_modules/ node tests/e2e/bridge/mrt.mjs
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
  assert.ok(process.env.F3D_MRT_PACKET_DIR, 'F3D_MRT_PACKET_DIR must name the Rust-generated packet directory');
  const packets = [];
  for (const sampleCount of [1, 4]) for (const depth of [false, true]) {
    const filename = `mrt-${sampleCount}-${depth ? 'depth' : 'color'}.bin`;
    packets.push({sampleCount, depth, filename, bytes: Array.from(await readFile(path.join(process.env.F3D_MRT_PACKET_DIR, filename)))});
  }
  const pack = process.env.F3D_CHROMIUM_PACKAGE ? (await import(process.env.F3D_CHROMIUM_PACKAGE)).default : null;
  browser = await chromium.launch({headless: true,
    executablePath: pack ? await pack.executablePath() : process.env.CHROMIUM_PATH,
    args: [...(pack?.args ?? ['--no-sandbox', '--no-zygote', '--in-process-gpu']), '--renderer-process-limit=1',
      '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']});
  const page = await browser.newPage({userAgent: 'OpenAI File Downloader, XaiImageApiFetch/1.0'}), browserErrors = [];
  page.on('pageerror', error => browserErrors.push(String(error)));
  page.on('console', message => { if (message.type() === 'error') browserErrors.push(message.text()); });
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  const result = await Promise.race([page.evaluate(async packets => {
    if (!navigator.gpu) throw Error('navigator.gpu is unavailable');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw Error('navigator.gpu.requestAdapter() returned null');
    const device = await adapter.requestDevice(), errors = [];
    device.addEventListener('uncapturederror', event => { errors.push(event.error.message); event.preventDefault(); });
    const {WebGpuBridgeHost} = await import('/tests/fixtures/gpu_bridge/bridge_runtime.js');
    const width = 32, height = 16, bytesPerRow = 256, bufferSize = bytesPerRow * height;
    const formats = ['rgba8unorm', 'bgra8unorm'], clear = [[.125, .25, .5, 1], [.5, .25, .125, 1]];
    const shader = `
      struct Settings { color: vec4f, region: vec4f };
      @group(0) @binding(0) var<uniform> settings: Settings;
      @vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
        let p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
        return vec4f(p[i], settings.region.z, 1);
      }
      struct Outputs { @location(0) first: vec4f, @location(1) second: vec4f };
      @fragment fn fs_main(@builtin(position) p: vec4f) -> Outputs {
        if (p.x < settings.region.x || p.x >= settings.region.y || (u32(p.y) / 2u) % 2u == 1u) { discard; }
        return Outputs(settings.color, vec4f(settings.color.g, settings.color.b, 1.0 - settings.color.r, 1.0));
      }`;
    const compact = bytes => {
      const pixels = [];
      for (let y = 0; y < height; y++) pixels.push(...bytes.subarray(y * bytesPerRow, y * bytesPerRow + width * 4));
      return pixels;
    };
    async function bridge(bytes, wrongImplSkipBundleStateReset = false) {
      const host = new WebGpuBridgeHost({wrongImplSkipBundleStateReset}); host.device = device;
      try {
        await host.executePacket(new Uint8Array(bytes), {getCurrentTexture() { throw Error('Offscreen MRT borrowed the canvas'); }});
        const frames = [];
        for (let stage = 0; stage < 2; stage++) {
          const images = [];
          for (let color = 0; color < 2; color++) images.push(compact(await host.readbackBuffer(50 + stage * 2 + color, bufferSize)));
          frames.push(images);
        }
        return {frames, lastRenderTargetId: host.lastRenderTargetId};
      } finally {
        for (const buffer of host.buffers.values()) buffer.destroy();
        for (const texture of host.textures.values()) texture.destroy();
      }
    }
    // This reference constructs its own resources and commands. It does not
    // inspect, decode, or translate the Rust packet to build its render passes.
    async function reference(sampleCount, withDepth, wrongWriteMask = false) {
      const colors = formats.map(format => device.createTexture({size: [width, height], format, sampleCount,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | (sampleCount === 1 ? GPUTextureUsage.COPY_SRC : 0)}));
      const resolves = sampleCount === 4 ? formats.map(format => device.createTexture({size: [width, height], format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC})) : [];
      const depth = withDepth ? device.createTexture({size: [width, height], format: 'depth32float', sampleCount,
        usage: GPUTextureUsage.RENDER_ATTACHMENT}) : null;
      const uniform = device.createBuffer({size: 1024, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
      const readbacks = Array.from({length: 4}, () => device.createBuffer({size: bufferSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST}));
      try {
        const values = new Float32Array(256);
        values.set([1, 0, 0, 1, 0, 16, .75, 0], 0);
        values.set([0, 1, 0, 1, 16, 32, .5, 0], 64);
        values.set([0, 0, 1, 1, 8, 24, .25, 0], 128);
        values.set([1, 1, 0, 1, 0, 32, .9, 0], 192);
        device.queue.writeBuffer(uniform, 0, values);
        const module = device.createShaderModule({code: shader});
        const layout = device.createBindGroupLayout({entries: [{binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: {type: 'uniform', hasDynamicOffset: true, minBindingSize: 32}}]});
        const pipeline = device.createRenderPipeline({layout: device.createPipelineLayout({bindGroupLayouts: [layout]}),
          vertex: {module, entryPoint: 'vs_main'}, fragment: {module, entryPoint: 'fs_main',
            targets: [{format: formats[0], writeMask: 15}, {format: formats[1], writeMask: wrongWriteMask ? 15 : 9}]},
          primitive: {topology: 'triangle-list'}, multisample: {count: sampleCount},
          depthStencil: withDepth ? {format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less'} : undefined});
        const group = device.createBindGroup({layout, entries: [{binding: 0, resource: {buffer: uniform, size: 32}}]});
        const bundle = device.createRenderBundleEncoder({colorFormats: formats, sampleCount,
          ...(withDepth ? {depthStencilFormat: 'depth32float', depthReadOnly: false, stencilReadOnly: true} : {})});
        bundle.setPipeline(pipeline); bundle.setBindGroup(0, group, [256]); bundle.draw(3);
        const recorded = bundle.finish(), encoder = device.createCommandEncoder();
        for (let stage = 0; stage < 2; stage++) {
          const render = encoder.beginRenderPass({colorAttachments: colors.map((texture, color) => ({
            view: texture.createView(), resolveTarget: resolves[color]?.createView(), clearValue: clear[color],
            loadOp: stage === 1 && color === 0 ? 'load' : 'clear',
            storeOp: stage === 1 && color === 1 && sampleCount === 4 ? 'discard' : 'store'})),
          depthStencilAttachment: depth ? {view: depth.createView(), depthClearValue: 1,
            depthLoadOp: stage === 0 ? 'clear' : 'load', depthStoreOp: 'store'} : undefined});
          render.setPipeline(pipeline);
          if (stage === 0) {
            render.setScissorRect(0, 0, width, height / 2); render.setBindGroup(0, group, [0]); render.draw(3);
            render.setScissorRect(0, 0, width, height); render.executeBundles([recorded]);
            render.setPipeline(pipeline); render.setBindGroup(0, group, [0]); render.draw(3);
          } else {
            render.setScissorRect(8, 4, 16, 8); render.setBindGroup(0, group, [512]); render.draw(3);
            render.setBindGroup(0, group, [768]); render.draw(3);
          }
          render.end();
          for (let color = 0; color < 2; color++) encoder.copyTextureToBuffer(
            {texture: resolves[color] ?? colors[color]}, {buffer: readbacks[stage * 2 + color], bytesPerRow}, [width, height]);
        }
        device.queue.submit([encoder.finish()]);
        const frames = [[], []];
        for (let index = 0; index < 4; index++) {
          await readbacks[index].mapAsync(GPUMapMode.READ);
          frames[Math.floor(index / 2)].push(compact(new Uint8Array(readbacks[index].getMappedRange()))); readbacks[index].unmap();
        }
        return {frames};
      } finally {
        uniform.destroy(); depth?.destroy();
        for (const resource of [...colors, ...resolves, ...readbacks]) resource.destroy();
      }
    }
    try {
      const cases = [];
      for (const {sampleCount, depth, filename, bytes} of packets) cases.push({sampleCount, depth, filename,
        direct: await reference(sampleCount, depth), candidate: await bridge(bytes)});
      const wrongMask = await reference(1, false, true);
      let missingBundleReset;
      try { await bridge(packets[0].bytes, true); } catch (error) { missingBundleReset = String(error.message); }
      await device.queue.onSubmittedWorkDone();
      const {vendor, architecture, device: adapterDevice, description} = adapter.info;
      return {cases, wrongMask, missingBundleReset, errors, width, height,
        adapter: {vendor, architecture, device: adapterDevice, description}};
    } finally { device.destroy(); }
  }, packets), new Promise((_, reject) => { timer = setTimeout(() => reject(Error('MRT GPU check timed out after 45 seconds')), 45000); })]);
  assert.deepEqual(browserErrors, [], 'Unexpected browser errors');
  assert.deepEqual(result.errors, [], 'Unexpected uncaptured GPU errors');
  for (const {sampleCount, depth, direct, candidate} of result.cases) {
    assert.deepEqual(candidate.frames, direct.frames, `${sampleCount}x depth=${depth}: both color outputs must match raw WebGPU exactly`);
    assert.equal(candidate.lastRenderTargetId, sampleCount === 4 ? 11 : 10, 'Default output remains the primary attachment');
    for (let stage = 0; stage < 2; stage++) {
      const expected = [[], []];
      for (let y = 0; y < result.height; y++) for (let x = 0; x < result.width; x++) {
        let first = [32, 64, 128, 255], second = [32, 64, 128, 255];
        if (Math.floor(y / 2) % 2 === 0) {
          first = x < 16 ? [255, 0, 0, 255] : [0, 255, 0, 255];
          if (stage === 0) second = [32, 64, x < 16 ? 0 : 255, 255];
          if (stage === 1 && x >= 8 && x < 24 && y >= 4 && y < 12) {
            first = depth ? [0, 0, 255, 255] : [255, 255, 0, 255];
            second = [32, 64, depth ? 0 : 255, 255];
          }
        }
        expected[0].push(...first); expected[1].push(...second);
      }
      assert.deepEqual(candidate.frames[stage], expected, `${sampleCount}x depth=${depth} stage${stage}: exact analytic RGBA/BGRA pixels`);
    }
  }
  assert.notDeepEqual(result.wrongMask.frames, result.cases[0].direct.frames, 'Ignoring the second color write mask must change pixels');
  assert.match(result.missingBundleReset ?? '', /pipeline.*(set|bound)|no.*pipeline/i, 'Skipping bundle state restoration must fail GPU validation');
  const summary = {case: 'bridge_mrt', status: 'pass', route: 'Rust-produced packets -> JS bridge -> WebGPU (no Wasm execution)',
    browserVersion: browser.version(), adapter: result.adapter, sampleCounts: [1, 4], optionalDepth: [false, true],
    formats: ['rgba8unorm', 'bgra8unorm'], checkpoints: ['direct-bundle-direct', 'independent-load-clear-and-depth'],
    exactColorBytes: result.cases.length * 2 * 2 * result.width * result.height * 4,
    gpuErrors: 0, negativeControls: ['wrong-write-mask-diverges', 'missing-bundle-reset-rejects']};
  if (process.env.F3D_MRT_OUTPUT) {
    await mkdir(process.env.F3D_MRT_OUTPUT, {recursive: true});
    await writeFile(path.join(process.env.F3D_MRT_OUTPUT, 'result.json'), JSON.stringify({summary, result}));
  }
  console.log(JSON.stringify(summary));
} catch (error) {
  console.error(JSON.stringify({status: 'failed', message: String(error.message).slice(0, 6000)})); process.exitCode = 1;
} finally {
  clearTimeout(timer); await browser?.close(); await new Promise(resolve => server.close(resolve));
}
