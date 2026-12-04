// Direct-module WebGPU comparison; no application or renderer bundle build.
// CHROMIUM_PATH=/path/to/chromium PLAYWRIGHT_MODULE_DIR=/path/to/node_modules/ \
//   node tests/e2e/webgpu_renderer/external_textures.mjs
// Optional F3D_CHROMIUM_PACKAGE supplies serverless Chromium args/extraction.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import http from 'node:http';
import {createRequire} from 'node:module';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const {chromium} = createRequire(process.env.PLAYWRIGHT_MODULE_DIR ?? '/opt/node-tools/node_modules/')('playwright');
const pin = '148ef33ecb6d2502ff796d4554abd1549c95d519';
const digest = value => createHash('sha256').update(value).digest('hex');
for (const file of ['build/three.core.js', 'build/three.webgpu.js']) {
  const expected = execFileSync('git', ['show', `${pin}:${file}`],
    {cwd: path.join(repo, 'upstream/three.js'), maxBuffer: 16 * 1024 * 1024});
  assert.equal(digest(await readFile(path.join(repo, 'upstream/three.js', file))), digest(expected), `Oracle changed: ${file}`);
}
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
const base = `http://127.0.0.1:${server.address().port}/`;
let browser;
const bounded = async (promise, label) => {
  let timer;
  try { return await Promise.race([promise, new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`${label} timed out after 45 seconds`)), 45000);
  })]); } finally { clearTimeout(timer); }
};

async function capture(mode) {
  const page = await browser.newPage({userAgent: 'OpenAI File Downloader, XaiImageApiFetch/1.0'}), browserErrors = [];
  page.on('pageerror', error => browserErrors.push(String(error)));
  page.on('console', message => { if (message.type() === 'error') browserErrors.push(message.text()); });
  try {
    await page.goto(base);
    const result = await bounded(page.evaluate(async mode => {
      // Identity-only adaptation shared with the existing native browser lanes.
      const createView = GPUTexture.prototype.createView;
      GPUTexture.prototype.createView = function (descriptor) {
        if (descriptor?.swizzle === 'rgba') { descriptor = {...descriptor}; delete descriptor.swizzle; }
        return createView.call(this, descriptor);
      };
      const T = await import('/upstream/three.js/build/three.webgpu.js'), N = T.TSL;
      const Renderer = mode === 'source' ? T.WebGPURenderer
        : (await import('/tools/ingest/three_renderer.mjs')).createWebGPURendererClass(T);
      const adapter = await navigator.gpu.requestAdapter(), device = await adapter.requestDevice();
      const errors = [], frames = [], copiedTargets = [], canvas = document.createElement('canvas'); document.body.appendChild(canvas);
      device.addEventListener('uncapturederror', event => { errors.push(event.error.message); event.preventDefault(); });
      const renderer = new Renderer({canvas, device, antialias: false, outputType: T.UnsignedByteType});
      let target, texture, geometry, material, kernel, first, second, copySource, cpuSource, sampledCopy, copyTarget;
      const width = 64, height = 32;
      const pattern = (size, seed) => Uint8Array.from({length: size * size * 4}, (_, i) => {
        const pixel = Math.floor(i / 4), channel = i % 4;
        return channel === 3 ? 255 : (seed + pixel * 17 + channel * 61) % 256;
      });
      const upload = (image, level, seed) => {
        const size = Math.max(1, 8 >> level), data = pattern(size, seed);
        device.queue.writeTexture({texture: image, mipLevel: level}, data, {bytesPerRow: size * 4}, [size, size]);
        return data;
      };
      const image = seed => {
        const result = device.createTexture({size: [8, 8], mipLevelCount: 4, format: 'rgba8unorm',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT});
        for (let level = 0; level < 4; level++) upload(result, level, seed + level * 31);
        return result;
      };
      const idle = async () => {
        if (mode === 'candidate') await renderer.waitForGPU();
        await device.queue.onSubmittedWorkDone();
      };
      try {
        await renderer.init(); renderer.setSize(width, height, false);
        renderer.outputColorSpace = T.LinearSRGBColorSpace; renderer.toneMapping = T.NoToneMapping;
        target = new T.RenderTarget(width, height, {type: T.UnsignedByteType, depthBuffer: false, generateMipmaps: false});
        target.texture.colorSpace = T.LinearSRGBColorSpace; renderer.setRenderTarget(target);
        first = image(7); second = image(139); texture = new T.ExternalTexture(first);
        const level = N.uniform(0);
        material = new T.MeshBasicNodeMaterial(); material.colorNode = N.texture(texture).level(level);
        geometry = new T.PlaneGeometry(2, 2);
        const scene = new T.Scene(); scene.add(new T.Mesh(geometry, material));
        const camera = new T.OrthographicCamera(-1, 1, 1, -1, .1, 10); camera.position.z = 1;
        const output = new T.StorageBufferAttribute(4, 4), values = N.storage(output, 'vec4', 4);
        const coordinates = N.ivec2(N.instanceIndex.mod(2), N.instanceIndex.div(2));
        kernel = N.Fn(() => { values.element(N.instanceIndex).assign(N.textureLoad(texture, coordinates, 1)); })().compute(4);
        renderer.initTexture(texture); await renderer.compileAsync(scene, camera);
        async function frame(name, selectedLevel) {
          level.value = selectedLevel; await renderer.renderAsync(scene, camera); await renderer.computeAsync(kernel); await idle();
          const pixels = await renderer.readRenderTargetPixelsAsync(target, 0, 0, width, height);
          const computed = await renderer.getArrayBufferAsync(output);
          if (!(pixels instanceof Uint8Array) || pixels.length !== width * height * 4) throw Error('Unexpected RGBA8 readback');
          if (!(computed instanceof ArrayBuffer) || computed.byteLength !== 64) throw Error('Unexpected storage readback');
          frames.push({name, pixels: Array.from(pixels), compute: Array.from(new Uint32Array(computed))});
        }
        await frame('base', 0); await frame('mip1', 1); await frame('mip3', 3);
        texture.sourceTexture = second; await frame('unrequested-pointer-change', 1);
        upload(first, 1, 223); await frame('producer-write', 1);
        texture.dispose(); renderer.initTexture(texture); await frame('disposed-and-reimported', 1);
        const box = (x, y, w, h) => new T.Box2(new T.Vector2(x, y), new T.Vector2(x + w, y + h));
        texture.image = {width: 8, height: 8}; texture.generateMipmaps = false;
        copySource = new T.ExternalTexture(first); copySource.image = {width: 8, height: 8}; copySource.generateMipmaps = false;
        renderer.copyTextureToTexture(copySource, texture, box(0, 0, 2, 2), new T.Vector2(1, 1), 1, 1);
        await frame('external-to-external-mip', 1);
        cpuSource = new T.DataTexture(pattern(4, 81), 4, 4); cpuSource.needsUpdate = true;
        renderer.copyTextureToTexture(cpuSource, texture, null, null, 0, 1);
        await frame('host-to-external-mip', 1);
        sampledCopy = new T.DataTexture(new Uint8Array(4 * 4 * 4), 4, 4); sampledCopy.needsUpdate = true;
        renderer.copyTextureToTexture(texture, sampledCopy, box(0, 0, 2, 2), new T.Vector2(1, 1), 1, 0);
        renderer.copyTextureToTexture(sampledCopy, texture, null, null, 0, 1);
        await frame('external-owned-round-trip', 1);
        // A 256-byte row keeps native readback padding outside this copy test.
        copyTarget = new T.RenderTarget(64, 4, {type: T.UnsignedByteType, depthBuffer: false, generateMipmaps: false});
        renderer.initRenderTarget(copyTarget);
        renderer.copyTextureToTexture(texture, copyTarget.texture, box(0, 0, 4, 4), null, 1, 0);
        await idle();
        copiedTargets.push(Array.from(await renderer.readRenderTargetPixelsAsync(copyTarget, 0, 0, 64, 4)));
        renderer.copyTextureToTexture(copyTarget.texture, texture, box(1, 1, 2, 2), new T.Vector2(0, 0), 0, 1);
        await frame('target-to-external-mip', 1);
        cpuSource.dispose(); cpuSource = new T.DataTexture(pattern(8, 41), 8, 8); cpuSource.needsUpdate = true;
        texture.generateMipmaps = true;
        renderer.copyTextureToTexture(cpuSource, texture);
        await frame('external-generated-mips', 1);
        texture.generateMipmaps = false;
        await idle();
        // Prove neither source disposal nor renderer teardown destroyed the
        // caller's two images. Read their bytes through raw WebGPU afterwards.
        texture.dispose(); target.dispose(); renderer.dispose(); await Promise.resolve();
        const readback = device.createBuffer({size: 2048, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
        const encoder = device.createCommandEncoder();
        encoder.copyTextureToBuffer({texture: first, mipLevel: 1}, {buffer: readback, bytesPerRow: 256}, [4, 4]);
        encoder.copyTextureToBuffer({texture: second, mipLevel: 1}, {buffer: readback, offset: 1024, bytesPerRow: 256}, [4, 4]);
        device.queue.submit([encoder.finish()]); await readback.mapAsync(GPUMapMode.READ);
        const bytes = new Uint8Array(readback.getMappedRange()), retained = [bytes[0], bytes[1024]];
        readback.unmap(); readback.destroy();
        return {frames, copiedTargets, errors, retained, route: renderer.info.f3d?.route,
          nativeBackend: renderer.backend?.isF3DBackend, width, height};
      } finally {
        kernel?.dispose(); texture?.dispose(); target?.dispose(); geometry?.dispose(); material?.dispose();
        copySource?.dispose(); cpuSource?.dispose(); sampledCopy?.dispose(); copyTarget?.dispose();
        renderer.dispose(); first?.destroy(); second?.destroy(); device.destroy(); canvas.remove();
      }
    }, mode), `${mode} external texture comparison`);
    assert.deepEqual(browserErrors, [], `${mode} browser errors`);
    assert.deepEqual(result.errors, [], `${mode} GPU errors`);
    return result;
  } finally { await page.close(); }
}

try {
  const pack = process.env.F3D_CHROMIUM_PACKAGE ? (await import(process.env.F3D_CHROMIUM_PACKAGE)).default : null;
  const executablePath = pack ? await pack.executablePath() : process.env.CHROMIUM_PATH;
  browser = await chromium.launch({headless: true, executablePath,
    args: [...(pack?.args ?? ['--no-sandbox', '--no-zygote', '--in-process-gpu']), '--renderer-process-limit=1',
      '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']});
  const page = await browser.newPage(); await page.goto(base);
  const host = await bounded(page.evaluate(async () => {
    if (!navigator.gpu) return {available: false, reason: 'navigator.gpu is unavailable', secureContext: isSecureContext};
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return {available: false, reason: 'navigator.gpu.requestAdapter() returned null'};
    const {vendor, architecture, device, description} = adapter.info;
    return {available: true, vendor, architecture, device, description};
  }), 'WebGPU adapter request');
  await page.close();
  console.log(JSON.stringify({phase: 'adapter', browserVersion: browser.version(), ...host}));
  assert.equal(host.available, true, host.reason);
  const source = await capture('source'); console.log(JSON.stringify({phase: 'source', frames: source.frames.length, gpuErrors: source.errors.length}));
  const candidate = await capture('candidate');
  assert.equal(candidate.route, 'general-webgpu'); assert.equal(candidate.nativeBackend, true);
  assert.deepEqual(candidate.frames, source.frames, 'Source/candidate pixels and computed values must match exactly');
  assert.deepEqual(candidate.copiedTargets, source.copiedTargets, 'Copies into native render targets must preserve exact bytes');
  assert.deepEqual(candidate.retained, source.retained); assert.equal(source.retained[0], 223);
  assert.deepEqual(source.frames[1].pixels, source.frames[3].pixels, 'Unrequested pointer edits must preserve the accepted import');
  for (const [a, b] of [[0, 1], [1, 2], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8], [8, 9], [9, 10]])
    assert.notDeepEqual(source.frames[a].pixels, source.frames[b].pixels, 'Mip, producer and replacement changes must affect pixels');
  assert.notDeepEqual(source.frames[3].compute, source.frames[4].compute, 'Compute must observe the native producer write');
  assert.notDeepEqual(source.frames[4].compute, source.frames[5].compute, 'Compute must observe the replacement import');
  const summary = {case: 'native_external_textures', status: 'pass', exactComparison: true,
    frames: candidate.frames.map(frame => frame.name), rgbaBytes: candidate.frames.length * candidate.width * candidate.height * 4,
    computeWords: candidate.frames.length * 16, copiedTargetBytes: candidate.copiedTargets.flat().length, gpuErrors: 0, retained: candidate.retained,
    browserVersion: browser.version(), adapter: host, sourcePin: pin, route: candidate.route};
  if (process.env.F3D_EXTERNAL_TEXTURE_OUTPUT) {
    await mkdir(process.env.F3D_EXTERNAL_TEXTURE_OUTPUT, {recursive: true});
    await writeFile(path.join(process.env.F3D_EXTERNAL_TEXTURE_OUTPUT, 'result.json'), JSON.stringify({summary, source, candidate}));
  }
  console.log(JSON.stringify(summary));
} catch (error) {
  console.error(JSON.stringify({status: 'failed', message: String(error.message).slice(0, 6000)})); process.exitCode = 1;
} finally {
  await browser?.close(); await new Promise(resolve => server.close(resolve));
}
