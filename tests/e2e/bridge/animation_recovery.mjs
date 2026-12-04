// Real native device loss and current-pose reconstruction. No recorded GPU API.
// CHROMIUM_PATH=/path/to/chromium PLAYWRIGHT_MODULE_DIR=/path/to/node_modules/ \
//   node tests/e2e/bridge/animation_recovery.mjs
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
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
  browser = await chromium.launch({headless: true, executablePath: pack ? await pack.executablePath() : process.env.CHROMIUM_PATH,
    // In-process GPU mode destroys the software device on native canvas readback.
    args: [...(pack?.args ?? ['--no-sandbox', '--no-zygote']).filter(argument =>
      argument !== '--in-process-gpu' && argument !== '--single-process'), '--renderer-process-limit=1',
      '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']});
  const page = await browser.newPage({userAgent: 'OpenAI File Downloader, XaiImageApiFetch/1.0'}), browserErrors = [];
  page.on('pageerror', error => browserErrors.push(String(error)));
  page.on('console', message => { if (message.type() === 'error') browserErrors.push(message.text()); });
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  const result = await Promise.race([page.evaluate(async () => {
    if (!navigator.gpu) throw Error('navigator.gpu is unavailable');
    const {createAnimationPlayer} = await import('/tools/ingest/animation_runtime.mjs');
    const {createAnimationController} = await import('/tools/ingest/animation_controller.mjs');
    const {createRecoverableGpuAnimationCanvas, createRecoverableGpuAnimationHdrCanvas} = await import('/tools/ingest/animation_canvas_recovery.mjs');
    const {imageBytes, pngBase64} = await import('/tools/ingest/fixtures/animation/image_fixture.mjs');
    let imageReads = 0;
    const textures = {readImage(index) {
      if (index !== 0) throw Error('Unexpected material image');
      imageReads++;
      return {bytes: imageBytes(pngBase64), mimeType: 'image/png'};
    }};
    const width = 64, height = 32, errors = [], losses = [], cases = [], adapters = [], devices = [];
    const gpu = {getPreferredCanvasFormat: () => navigator.gpu.getPreferredCanvasFormat(), async requestAdapter(settings) {
      const adapter = await navigator.gpu.requestAdapter(settings);
      if (!adapter) throw Error('No WebGPU adapter');
      adapters.push(adapter);
      return {features: adapter.features, limits: adapter.limits, async requestDevice(settings) {
        const device = await adapter.requestDevice(settings); devices.push(device);
        const generation = devices.length;
        device.lost.then(info => losses.push({generation, reason: info.reason, message: info.message}));
        device.addEventListener('uncapturederror', event => { errors.push(event.error.message); event.preventDefault(); });
        return device;
      }};
    }};
    const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const definition = {format: 'f3d-animation-v1', nodes: [{weights: [0]}, {}], skins: [{joints: [1]}],
      instances: [{node: 0, skin: 0}], clips: [{channels: [
        {node: 1, path: 'translation', times: [0, 2], values: [0, 0, 0, 0.6, 0, 0]},
        {node: 0, path: 'weights', times: [0, 2], values: [0, 1]},
      ]}]};
    const drawables = [{geometry: {node: 0, positions: [-0.6, -0.6, 0, 0.5, -0.6, 0, 0, 0.6, 0],
      joints: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], weights: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
      morphTargets: [{positions: [0, 0.2, 0, 0, 0.2, 0, 0, 0.2, 0]}]}, baseColor: [1, 1, 1, 1],
      texCoords: [0, 0, 1, 0, .5, 1], baseColorTexture: {textureIndex: 0, imageIndex: 0, colorSpace: 'srgb',
        sampler: {minFilter: 9987, magFilter: 9728}}}];
    const snapshot = (controller, action) => JSON.stringify({version: controller.pose.version, time: controller.time,
      actionTime: action.time, weight: action.weight, speed: action.timeScale, palette: [...controller.pose.jointMatrices],
      morph: [...controller.pose.morphWeights], events: controller.events.map(({type, direction}) => ({type, direction})),
      markers: controller.markerEvents.map(({name, time}) => ({name, time}))});
    const check = (condition, message) => { if (!condition) throw Error(message); };
    const pixels = async (app, phase) => {
      const device = app.device, buffer = device.createBuffer({size: width * height * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
      try {
        app.render(identity, {clearColor: [0, 0, 0, 1]});
        const encoder = device.createCommandEncoder();
        encoder.copyTextureToBuffer({texture: app.canvas.getContext('webgpu').getCurrentTexture()},
          {buffer, bytesPerRow: width * 4}, [width, height]);
        device.queue.submit([encoder.finish()]);
        await Promise.all([buffer.mapAsync(GPUMapMode.READ), app.whenIdle()]);
        const result = [...new Uint8Array(buffer.getMappedRange())]; buffer.unmap(); return result;
      } catch (error) {
        throw Error(JSON.stringify({phase, error: error.message, owner: app.lastError?.message, losses, errors}));
      } finally { buffer.destroy(); }
    };
    for (const hdr of [false, true]) {
      const sessions = [], controllers = [], actions = [];
      try {
        for (let i = 0; i < 2; i++) {
          const canvas = document.createElement('canvas'); canvas.width = width; canvas.height = height; document.body.append(canvas);
          const pose = createAnimationPlayer(definition), controller = createAnimationController(pose);
          const action = controller.createAction(0, {weight: 0.5, markers: [{name: 'step', time: 0.2}]}).play().fadeTo(1, 2).warp(1, 2, 2);
          controller.update(0.5); controllers.push(controller); actions.push(action);
          sessions.push(await (hdr ? createRecoverableGpuAnimationHdrCanvas : createRecoverableGpuAnimationCanvas)(canvas, controller, drawables,
            {gpu, textures, ...(hdr ? {renderTarget: {sampleCount: 4}, output: {toneMapping: 'agx'}} : {target: {sampleCount: 1}})}));
        }
        const [app, uninterrupted] = sessions, [controller, reference] = controllers, [action, referenceAction] = actions;
        const before = snapshot(controller, action), first = await pixels(app, 'initial candidate'), initialReference = await pixels(uninterrupted, 'initial reference');
        check(JSON.stringify(first) === JSON.stringify(initialReference), 'Independent initial poses differ');
        const pixelsWithColor = first.filter((_, i) => i % 4 === 0 &&
          Math.max(first[i], first[i + 1], first[i + 2]) - Math.min(first[i], first[i + 1], first[i + 2]) > 48).length;
        check(pixelsWithColor > 8, 'White material did not sample the colored PNG');
        const readsBeforeLoss = imageReads;
        const oldDevice = app.device, pendingLoss = app.whenLost(); oldDevice.destroy();
        const loss = await pendingLoss;
        check(loss.reason === 'destroyed' && app.state === 'lost', 'Native destroyed-device loss was not observed');
        check(!controller.disposed && !action.disposed && !controller.pose.disposed, 'Loss disposed CPU playback state');
        await app.recover();
        check(imageReads === readsBeforeLoss + 1, 'Replacement did not reload the material image exactly once');
        check(app.device !== oldDevice && app.generation === 2, 'Recovery reused the lost generation');
        check(snapshot(controller, action) === before, 'Recovery advanced or reset playback');
        check(app.lastFrameRendered === false, 'Recovery replayed a displayed frame');
        const recovered = await pixels(app, 'recovered');
        check(JSON.stringify(first) === JSON.stringify(recovered), 'Recovered current pose differs byte for byte');
        controller.update(0.25); reference.update(0.25);
        const advanced = await pixels(app, 'advanced candidate'), advancedReference = await pixels(uninterrupted, 'advanced reference');
        check(JSON.stringify(advanced) === JSON.stringify(advancedReference), 'Playback continuation differs from uninterrupted execution');
        check(JSON.stringify(advanced) !== JSON.stringify(first), 'The next animation update did not change the rendered pose');
        check(snapshot(controller, action) === snapshot(reference, referenceAction), 'Recovered playback clocks or events diverged');
        cases.push({hdr, pixelsWithColor, samples: hdr ? 4 : 1, generation: app.generation, lossReason: loss.reason, comparedBytes: width * height * 4 * 3});
      } finally {
        for (const app of sessions) { app.dispose(); app.canvas.remove(); }
        for (const controller of controllers) {
          check(!controller.disposed && !controller.pose.disposed, 'Canvas disposal took caller-owned playback state');
          controller.dispose(); controller.pose.dispose();
        }
      }
    }
    return {cases, imageReads, gpuErrors: errors, adapterRequests: adapters.length, deviceRequests: devices.length,
      distinctAdapters: new Set(adapters).size, distinctDevices: new Set(devices).size};
  }), new Promise((_, reject) => { timer = setTimeout(() => reject(Error('Animation recovery browser check timed out')), 45000); })]);
  assert.deepEqual(browserErrors, []); assert.deepEqual(result.gpuErrors, []);
  assert.equal(result.imageReads, 6);
  assert.equal(result.adapterRequests, 6); assert.equal(result.deviceRequests, 6);
  assert.equal(result.distinctAdapters, 6); assert.equal(result.distinctDevices, 6);
  console.log(JSON.stringify({case: 'animation_device_recovery', status: 'pass', browserVersion: browser.version(), ...result}));
} finally {
  clearTimeout(timer); await browser?.close(); await new Promise(resolve => server.close(resolve));
}
