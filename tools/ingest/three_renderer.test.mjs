/** Drop-in WebGPURenderer facade over real pinned r186 source objects and the
 * actual canvas/scene/renderer modules. GPU work goes to the byte-accurate
 * recording device: these tests prove command/queue behavior, not shader
 * execution, rasterized pixels or performance.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createWebGPURendererClass, createWebGLRendererClass, F3DRendererError} from './three_renderer.mjs';
import {withThreeCompute} from './three_compute.mjs';
import {withStorageTextureCopies} from './three_storage_texture_copy.mjs';
import {getThreePassState} from './three_pass_state.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
const root = process.env.F3D_THREE_ROOT ?? path.resolve('upstream/three.js');
const T = await import(pathToFileURL(path.join(root, 'build/three.webgpu.js')));
const WebGPURenderer = createWebGPURendererClass(T);

function canvasFixture() {
  const calls = [];
  let config;
  const context = {
    configure(d) { config = d; calls.push(['configure', d]); }, unconfigure() { calls.push(['unconfigure']); },
    getCurrentTexture() { const t = {width: canvas.width, height: canvas.height, dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, usage: config?.usage ?? 16, format: config?.format, swapchain: true, createView(d) { return {texture: t, ...d}; }}; calls.push(['acquire', t]); return t; },
  };
  const canvas = {width: 300, height: 150, style: {}, getContext() { return context; }};
  return {canvas, calls, acquired: () => calls.filter(c => c[0] === 'acquire').length};
}
function sceneFixture() {
  const scene = new T.Scene();
  const material = new T.MeshPhongMaterial({color: 0x3366cc});
  const mesh = new T.Mesh(new T.BoxGeometry(), material);
  scene.add(mesh, new T.AmbientLight(0xffffff, 1), new T.DirectionalLight(0xffffff, 2));
  const camera = new T.PerspectiveCamera(60, 2, 0.1, 100);
  camera.position.z = 4;
  return {scene, material, mesh, camera};
}
function recordingDevice() {
  const d = geometryDevice();
  Object.assign(d.limits, {maxTextureDimension2D: 8192, maxBindingsPerBindGroup: 1000});
  d.textures = [];
  d.createTexture = desc => { const t = {dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...desc, width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1], destroyed: false, createView(o = {}) { return {attachment: t, ...o}; }, destroy() { t.destroyed = true; }}; d.textures.push(t); return t; };
  d.createSampler = desc => ({...desc});
  d.queue.writeTexture = () => {};
  d.queue.copyExternalImageToTexture = () => {};
  d.createRenderPipeline = desc => ({...desc, getBindGroupLayout: () => ({})});
  // Keep depthless presentation diagnostics separate, while using the real
  // recording encoder for both vertex-index passes and source QuadMesh streams.
  d.outputPasses = [];
  d.canvasCopies = [];
  const encode = d.createCommandEncoder;
  d.createCommandEncoder = () => {
    const e = encode();
    return {...e, copyTextureToTexture(source, destination, extent) {
      assert.ok(source.texture.usage & 1); assert.ok(destination.texture.usage & 2);
      assert.equal(source.texture.sampleCount, 1); assert.equal(destination.texture.sampleCount, 1);
      d.canvasCopies.push({source, destination, extent});
    }, beginRenderPass(desc) {
      if (!desc.colorAttachments[0]?.view?.texture?.swapchain || desc.depthStencilAttachment) {
        const pass = e.beginRenderPass(desc), record = d.passes.at(-1);
        return {...pass, setViewport(...v) { record.viewport = v; }, setScissorRect(...r) { record.scissor = r; }};
      }
      const encoded = e.beginRenderPass(desc); d.passes.pop();
      const pass = {desc, draws: []}; d.outputPasses.push(pass);
      return {...encoded,
        setPipeline(pipeline) { pass.pipeline = pipeline; encoded.setPipeline(pipeline); },
        setBindGroup(index, group, offsets) { pass.group = group; encoded.setBindGroup(index, group, offsets); },
        draw(...args) { pass.draws.push(args[0]); encoded.draw(...args); },
        drawIndexed(...args) { pass.draws.push(args[0]); encoded.drawIndexed(...args); },
        executeBundles(bundles) {
          pass.draws.push(...bundles.flatMap(bundle => bundle.draws.map(draw => draw.args[0])));
          encoded.executeBundles(bundles);
        },
      };
    }};
  };
  return d;
}
async function create(parameters = {}) {
  const device = recordingDevice(), c = canvasFixture();
  const renderer = new WebGPURenderer({canvas: c.canvas, device, ...parameters});
  return {renderer, device, ...c};
}
const flush = async renderer => { while (renderer._drain) await renderer._drain; };
const privatePasses = d => d.passes.filter(pass => !pass.desc.colorAttachments[0]?.view?.texture?.swapchain);
const canvasPasses = d => d.passes.filter(pass => pass.desc.colorAttachments[0]?.view?.texture?.swapchain);
const deferred = () => {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return {promise, resolve, reject};
};
const hostTurn = () => new Promise(resolve => setImmediate(resolve));

test('async clears warn once per method, with init only for clearAsync', async t => {
  const {renderer} = await create(), previous = T.getConsoleFunction(), events = [];
  t.after(() => renderer.dispose());
  const init = renderer.init;
  renderer.init = function () { events.push('init'); return init.call(this); };
  renderer.clear = (...args) => { events.push(args); return {get then() { assert.fail('clear result observed'); }}; };
  T.setConsoleFunction((level, message) => {
    if (level === 'warn') events.push(message.match(/"(clear\w+Async|clearAsync)\(\)"/)?.[1]);
  });
  try {
    for (let i = 0; i < 2; i++) {
      const full = renderer.clearAsync(false, true, true);
      const color = renderer.clearColorAsync(), depth = renderer.clearDepthAsync(), stencil = renderer.clearStencilAsync();
      events.push('returned');
      await Promise.all([full, color, depth, stencil]);
    }
  } finally { T.setConsoleFunction(previous); }
  const color = [true, false, false], depth = [false, true, false], stencil = [false, false, true];
  assert.deepEqual(events, [
    'clearAsync', 'init', 'clearColorAsync', color, 'clearDepthAsync', depth, 'clearStencilAsync', stencil, 'returned', [false, true, true],
    'init', color, depth, stencil, 'returned', [false, true, true],
  ]);
});

test('native renderAsync warns once and dispatches through the public method only after init', async t => {
  const {renderer, acquired} = await create(), {scene, camera} = sceneFixture();
  const events = [], previous = T.getConsoleFunction(), init = renderer.init;
  t.after(() => renderer.dispose());
  renderer.init = function() { events.push('init'); return init.call(this); };
  renderer.render = function(root, view) {
    assert.equal(this, renderer); assert.equal(root, scene); assert.equal(view, camera);
    assert.equal(renderer._initialized, true); events.push('render');
    return {get then() { assert.fail('r186 ignores the render return value'); }};
  };
  T.setConsoleFunction((level, message) => {
    if (level === 'warn' && message.includes('renderAsync()')) events.push('warn');
  });
  try {
    const first = renderer.renderAsync(scene, camera);
    events.push('returned'); await first;
    const marker = new Error('render replaced'), second = renderer.renderAsync(scene, camera);
    renderer.render = () => { events.push('replaced'); throw marker; };
    await assert.rejects(second, error => error === marker);
  } finally { T.setConsoleFunction(previous); }
  assert.deepEqual(events, ['warn', 'init', 'returned', 'render', 'init', 'replaced']);
  assert.equal(acquired(), 0);
});

test('a nested async clear shares its submission and both calls finish ahead of a later upload', async t => {
  const {renderer, device} = await create(), started = deferred(), upload = deferred(), completed = [];
  t.after(() => { upload.resolve(); return renderer.dispose(); });
  await renderer.init();
  let nested;
  renderer.render = () => { nested = renderer.clearColorAsync().then(() => completed.push('clear')); };
  const drawing = renderer.renderAsync().then(() => completed.push('draw'));
  await renderer.init();
  const later = new Promise((resolve, reject) => renderer._enqueue({transfer: true, awaitSubmission: true,
    issue() { started.resolve(); return upload.promise; }, resolve, reject}));
  await started.promise;
  renderer.clear = () => {};
  const ignored = renderer.clearDepthAsync().then(() => completed.push('ignored'));
  await hostTurn();
  const submitted = device.submissions.length, finished = completed.slice();
  upload.resolve();
  await Promise.all([nested, drawing, ignored, later]);
  assert.ok(submitted);
  assert.deepEqual(finished, ['clear', 'draw', 'ignored']);
});

test('a ready native renderAsync reads the scene and render target on resumption', async t => {
  const {renderer, acquired, device} = await create(), {scene, mesh, camera} = sceneFixture();
  const target = new T.RenderTarget(16, 16), seen = [];
  t.after(async () => { target.dispose(); await renderer.dispose(); });
  await renderer.init();
  const init = t.mock.method(renderer, 'init');
  mesh.onBeforeRender = () => seen.push(mesh.position.x);
  const task = renderer.renderAsync(scene, camera);
  mesh.position.x = .25; renderer.setRenderTarget(target);
  await task;
  assert.equal(init.mock.callCount(), 1, 'preparing the first submission does not call public init again');
  assert.deepEqual(seen, [.25]);
  assert.ok(device.submissions.length);
  assert.equal(acquired(), 0);
});

test('native renderAsync completes its own submission independently of a later upload', async t => {
  const {renderer, acquired} = await create(), {scene, camera} = sceneFixture();
  const started = deferred(), upload = deferred(), completed = [];
  t.after(() => { upload.resolve(); return renderer.dispose(); });
  const drawing = renderer.renderAsync(scene, camera).then(() => completed.push('draw'));
  await renderer.init();
  const later = new Promise((resolve, reject) => renderer._enqueue({transfer: true, awaitSubmission: true,
    issue() { started.resolve(); return upload.promise; }, resolve, reject}));
  await started.promise;
  renderer.render = () => {};
  const ignored = renderer.renderAsync(scene, camera).then(() => completed.push('override'));
  await hostTurn();
  const beforeRelease = completed.slice();
  upload.resolve();
  await Promise.all([drawing, later, ignored]);
  assert.equal(acquired(), 1);
  assert.deepEqual(beforeRelease, ['draw', 'override']);
});

test('ready native init adopts the shared result at the same microtask as r186', async t => {
  const {renderer} = await create();
  t.after(() => renderer.dispose());
  await renderer.init();
  async function observe(r) {
    const events = [], scene = {}, camera = {};
    r.render = () => { events.push('draw'); };
    const a = r.init(), b = r.init();
    assert.notEqual(a, b);
    const drawing = r.renderAsync(scene, camera);
    const ready = b.then(value => { assert.equal(value, r); events.push('ready'); });
    for (let i = 0; i < 4; i++) { await Promise.resolve(); events.push(i); }
    await Promise.all([a, ready, drawing]);
    return events;
  }
  const source = Object.create(T.WebGPURenderer.prototype);
  source._initPromise = Promise.resolve(source);
  assert.deepEqual(await observe(renderer), await observe(source));
});

function deviceEventsFixture() {
  const device = recordingDevice(), loss = deferred(); let destroyed = 0;
  device.features = new Set(['core-features-and-limits']); device.lost = loss.promise;
  device.destroy = () => { destroyed++; loss.resolve({reason: 'destroyed', message: ''}); };
  return {device, loss, destroyed: () => destroyed};
}
async function sourceDeviceEvents(t, fixture, options = {}) {
  const source = new T.WebGPURenderer({canvas: canvasFixture().canvas, device: fixture.device, ...options});
  // The actual pinned backend wires its events without needing source render
  // managers or rasterization. GPU objects are the same recording boundary.
  await source.backend.init(source);
  t.after(async () => {
    fixture.device.onuncapturederror = null; fixture.loss.resolve({reason: 'destroyed'});
    await source.backend.dispose();
  });
  return source;
}

for (const core of [true, false])
test(`native device features match r186 canvas and target sample selection (core=${core})`, async t => {
  const reference = deviceEventsFixture(), {device} = deviceEventsFixture();
  if (!core) for (const d of [reference.device, device]) d.features.clear();
  const options = {antialias: true, trackTimestamp: true};
  const source = await sourceDeviceEvents(t, reference, options);
  const renderer = new WebGPURenderer({canvas: canvasFixture().canvas, device, ...options});
  const target = new T.RenderTarget(32, 32, {samples: 4});
  t.after(async () => { target.dispose(); await renderer.dispose(); });
  const backend = renderer.backend;
  assert.equal(backend.device, null);
  assert.equal(backend.compatibilityMode, null);
  assert.equal(renderer.samples, 4);
  assert.throws(() => { renderer.samples = 1; }, TypeError);
  await renderer.init();
  assert.equal(backend.device, device, 'a previously observed backend receives its device without another lookup');
  assert.equal(backend, renderer.backend);
  assert.equal(backend.compatibilityMode, source.backend.compatibilityMode);
  assert.equal(renderer.backend.trackTimestamp, source.backend.trackTimestamp);
  assert.equal(renderer.backend.hasTimestamp, source.backend.hasTimestamp);
  assert.equal(renderer.samples, source.samples);
  const {scene, camera} = sceneFixture();
  for (const colorSpace of [T.SRGBColorSpace, T.LinearSRGBColorSpace]) {
    source.outputColorSpace = renderer.outputColorSpace = colorSpace;
    assert.equal(renderer.currentSamples, source.currentSamples);
    device.passes.length = 0;
    await renderer.renderAsync(scene, camera);
    const pass = device.passes.find(p => p.desc.depthStencilAttachment && p.draws.length);
    const expected = source.backend.utils.getSampleCount(source.samples);
    assert.equal(pass.desc.depthStencilAttachment.view.attachment.sampleCount, expected);
    assert.equal(pass.draws[0].pipeline.multisample.count, expected);
    assert.equal(!!pass.desc.colorAttachments[0].resolveTarget, expected === 4);
  }
  renderer.setRenderTarget(target);
  assert.equal(renderer.currentSamples, target.samples);
  await renderer.renderAsync(scene, camera);
  assert.equal(device.passes.at(-1).desc.depthStencilAttachment.view.attachment.sampleCount, 4);
});

for (const samples of [2, 3, 8])
test(`native canvas conversion and explicit targets follow r186 sample mapping (${samples})`, async t => {
  const source = await sourceDeviceEvents(t, deviceEventsFixture(), {samples});
  const {device} = deviceEventsFixture();
  const renderer = new WebGPURenderer({canvas: canvasFixture().canvas, device, samples});
  const target = new T.RenderTarget(16, 8, {samples, storeMultisampledDepthBuffer: false});
  t.after(async () => { target.dispose(); await renderer.dispose(); });
  await renderer.init();
  const {scene, camera} = sceneFixture(), expected = source.backend.utils.getSampleCount(samples);
  assert.equal(renderer.backend.utils.getSampleCount(samples), expected);
  for (const output of [null, target]) {
    device.passes.length = 0;
    renderer.setRenderTarget(output);
    await renderer.renderAsync(scene, camera);
    assert.equal(renderer.samples, samples);
    assert.equal(renderer.currentSamples, output ? samples : 0);
    const pass = privatePasses(device)[0];
    assert.equal(pass.desc.colorAttachments[0].view.attachment.sampleCount, expected);
    assert.equal(!!pass.desc.colorAttachments[0].resolveTarget, expected === 4);
    assert.equal(pass.desc.depthStencilAttachment.view.attachment.sampleCount, expected);
    assert.equal(pass.draws[0].pipeline.multisample.count, expected);
    if (output) assert.equal(pass.desc.depthStencilAttachment.depthStoreOp, 'discard');
    else assert.equal(canvasPasses(device).length, 1);
  }
  for (const type of [T.FloatType, T.UnsignedIntType]) {
    const integer = type === T.UnsignedIntType;
    const output = new T.RenderTarget(4, 4, {samples, type, format: integer ? T.RedIntegerFormat : T.RGBAFormat});
    t.after(() => output.dispose());
    if (expected === 4) assert.throws(() => renderer.setRenderTarget(output), {code: 'THREE_TARGET_UNSUPPORTED'});
    else assert.doesNotThrow(() => renderer.setRenderTarget(output));
  }
});

test('native adapter requests r186 compatibility and XR options while WebGL preserves its profile', async t => {
  for (const native of [true, false]) {
    const requests = [], {device} = deviceEventsFixture();
    device.features.clear();
    const gpu = {async requestAdapter(options) {
      requests.push(options);
      return {features: new Set(['texture-compression-bc']), requestDevice: async () => device};
    }};
    const Renderer = (native ? createWebGPURendererClass : createWebGLRendererClass)(T, {gpu});
    const renderer = new Renderer({canvas: canvasFixture().canvas, powerPreference: 'low-power', antialias: true});
    t.after(() => renderer.dispose());
    if (native) renderer.xr.enabled = true;
    await renderer.init();
    assert.deepEqual(requests, [{powerPreference: 'low-power', ...(native ? {featureLevel: 'compatibility', xrCompatible: true} : {})}]);
    assert.equal(renderer.samples, native ? 0 : 4);
    assert.equal(renderer.hasFeature('texture-compression-bc'), false, 'adapter support is not an enabled device feature');
  }
});

for (const factory of [createWebGLRendererClass, createWebGPURendererClass])
test(`${factory.name} requests its device and format from the canvas window`, async t => {
  const child = deviceEventsFixture(), main = deviceEventsFixture(), requests = [];
  const gpu = {
    getPreferredCanvasFormat() { return 'rgba8unorm'; },
    async requestAdapter() {
      requests.push('child');
      return {requestDevice: async () => child.device};
    },
  };
  const firstAdapter = {gpu: {requestAdapter() { assert.fail('startup adapter was available'); }},
    adapter: {requestDevice: async () => main.device}};
  const Renderer = factory(T, {firstAdapter});
  for (const [host, fixture, format] of [[gpu, child, 'rgba8unorm'], [firstAdapter.gpu, main, 'bgra8unorm']]) {
    const {canvas, calls} = canvasFixture();
    animationHost(canvas);
    canvas.ownerDocument.defaultView.navigator = {gpu: host};
    const r = new Renderer({canvas});
    t.after(() => r.dispose());
    await r.init();
    const config = calls.find(([op]) => op === 'configure')[1];
    assert.equal(config.device, fixture.device);
    assert.equal(config.format, format);
    await r.dispose();
    assert.equal(fixture.destroyed(), 1);
  }
  assert.deepEqual(requests, ['child']);
});

test('an explicit GPU host and borrowed device take precedence over the canvas window', async t => {
  const owned = deviceEventsFixture(), borrowed = deviceEventsFixture();
  const gpu = {getPreferredCanvasFormat: () => 'rgba8unorm',
    requestAdapter: async () => ({requestDevice: async () => owned.device})};
  const Renderer = createWebGPURendererClass(T, {gpu});
  for (const device of [undefined, borrowed.device]) {
    const {canvas, calls} = canvasFixture();
    animationHost(canvas);
    canvas.ownerDocument.defaultView.navigator = {get gpu() { assert.fail('explicit host already selected'); }};
    const r = new Renderer({canvas, device});
    t.after(() => r.dispose());
    await r.init();
    const config = calls.find(([op]) => op === 'configure')[1];
    assert.equal(config.device, device ?? owned.device);
    assert.equal(config.format, 'rgba8unorm');
    await r.dispose();
  }
  assert.equal(owned.destroyed(), 1);
  assert.equal(borrowed.destroyed(), 0);
});

test('native hasFeature preserves the r186 initialization guard', async t => {
  const {renderer} = await create();
  t.after(() => renderer.dispose());
  const query = () => renderer.hasFeature('timestamp-query');
  assert.throws(query, /\.hasFeature\(\) called before the backend is initialized/);
  const pending = renderer.init();
  assert.throws(query, /\.hasFeature\(\) called before the backend is initialized/);
  await pending;
  assert.equal(query(), false);
});

test('source construction surface: render before init throws the source error', async () => {
  const {renderer, canvas} = await create();
  assert.equal(renderer.domElement, canvas); assert.equal(renderer.isWebGPURenderer, true);
  assert.equal(renderer.getClearAlpha(), 0); assert.equal(renderer.autoClear, true);
  assert.equal(renderer.outputColorSpace, T.SRGBColorSpace); assert.equal(renderer.toneMapping, T.NoToneMapping);
  const f = sceneFixture();
  assert.throws(() => renderer.render(f.scene, f.camera), /called before the backend is initialized/);
  renderer.setPixelRatio(2); renderer.setSize(200, 100);
  assert.equal(canvas.width, 400); assert.equal(canvas.height, 200); assert.equal(canvas.style.width, '200px');
  assert.deepEqual(renderer.getSize(new T.Vector2()).toArray(), [200, 100]);
  assert.deepEqual(renderer.getDrawingBufferSize(new T.Vector2()).toArray(), [400, 200]);
  assert.throws(() => new WebGPURenderer({forceWebGL: true}), {code: 'F3D_RENDERER_ROUTE'});
  // With the pinned upstream class supplied, a runtime WebGL request constructs it unchanged.
  const Routed = createWebGPURendererClass(T, {exactBackend: T.WebGPURenderer,
    gpu: {requestAdapter() { assert.fail('Construction must not request an adapter'); }}});
  globalThis.document ??= {createElementNS: () => ({width: 300, height: 150, style: {}, getContext() { return null; }})};
  const exact = new Routed({canvas: {width: 1, height: 1, style: {}, getContext() { return null; }}, forceWebGL: true});
  assert.ok(exact instanceof T.WebGPURenderer); assert.equal(exact.isF3DRenderer, undefined);
  assert.equal(new Routed({canvas: canvasFixture().canvas}).isF3DRenderer, true);
  assert.throws(() => new WebGPURenderer({canvas, bogus: 1}), {code: 'F3D_RENDERER_OPTIONS'});
});

test('ordinary first frame: render defers to preparation without presenting an empty texture', async () => {
  const {renderer, device, acquired, calls} = await create({antialias: true});
  await renderer.init();
  assert.equal(calls.find(c => c[0] === 'configure')[1].alphaMode, 'premultiplied');
  const f = sceneFixture();
  renderer.render(f.scene, f.camera);
  assert.equal(acquired(), 0, 'no swapchain texture is acquired before the scene is prepared');
  assert.equal(renderer.info.f3d.deferredRenders, 2, 'source scene and output graph prepare independently');
  await flush(renderer);
  assert.equal(acquired(), 1); assert.equal(renderer.info.f3d.presentedRenders, 1);
  assert.equal(device.submissions.length > 0, true);
  // Steady state: immediate synchronous submission with live source values.
  for (let i = 0; i < 3; i++) {
    f.mesh.rotation.y = 0.3 * i; f.material.color.setRGB(0.1 * i, 0.2, 0.3);
    renderer.info.reset(); // These synchronous calls occur in the same host frame.
    renderer.render(f.scene, f.camera);
  }
  assert.equal(acquired(), 4); assert.equal(renderer.info.f3d.deferredRenders, 2);
  assert.equal(renderer.info.render.drawCalls, 2, 'source statistics include the output quad');
  const pass = privatePasses(device).at(-1).desc;
  // Default alpha:true clears with the premultiplied transparent clear color.
  assert.deepEqual(pass.colorAttachments[0].clearValue, {r: 0, g: 0, b: 0, a: 0});
  assert.equal(pass.colorAttachments[0].loadOp, 'clear');
  assert.ok(pass.colorAttachments[0].resolveTarget, 'antialias resolves into the linear input of the output graph');
  assert.equal(canvasPasses(device).at(-1).desc.colorAttachments[0].loadOp, 'load');
  await renderer.waitForGPU(); renderer.dispose();
  assert.ok(calls.some(c => c[0] === 'unconfigure'));
});

test('disposing an unused renderer never requests a device or starts its frame clock', async () => {
  const c = canvasFixture(); let requests = 0;
  const Renderer = createWebGPURendererClass(T, {gpu: {requestAdapter() { requests++; return Promise.resolve(null); }}});
  const renderer = new Renderer({canvas: c.canvas});
  const disposal = renderer.dispose();
  assert.ok(disposal instanceof Promise);
  assert.equal(renderer.dispose(), disposal);
  await disposal;
  assert.equal(requests, 0);
  assert.equal(renderer.initialized, false);
  assert.equal(renderer.getAnimationLoop(), null);
  assert.equal(renderer.info.frame, 0);
  assert.deepEqual(c.calls, []);
});

test('standalone compute and texture-copy mixins clean their owners and preserve the base disposal result', async () => {
  for (const compute of [false, true]) {
    const completion = deferred(), events = [];
    class Base {
      constructor() {
        this._sampledTextureInputs = {dispose() { events.push('sampled'); }};
        this._storageTextures = {dispose() { events.push('storage'); }};
      }
      dispose() { events.push('base'); return completion.promise; }
    }
    const Renderer = compute ? withThreeCompute(Base, T) : withStorageTextureCopies(Base);
    const renderer = new Renderer();
    // Creating the real transfer owner does not require a native allocation.
    await assert.rejects(renderer.readStorageTexturePixelsAsync({}), {code: 'THREE_STORAGE_TRANSFER_ROUTE'});
    assert.equal(renderer.dispose(), completion.promise);
    assert.deepEqual(events, compute ? ['sampled', 'storage', 'base'] : ['base']);
    await assert.rejects(renderer.readStorageTexturePixelsAsync({}), {code: 'THREE_STORAGE_TRANSFER_DISPOSED'});
    completion.resolve(); await completion.promise;
  }
});

test('native public Info reset and disposal retain the pinned counters and object identities', async () => {
  const {renderer} = await create(), source = new T.WebGPURenderer({canvas: canvasFixture().canvas});
  const values = info => ({autoReset: info.autoReset, frame: info.frame, calls: info.calls,
    render: {...info.render}, compute: {...info.compute}, memory: {...info.memory}});
  const records = [source.info, renderer.info].map(info => {
    info.autoReset = false; info.frame = 17; info.calls = 23;
    for (const key of Object.keys(info.render)) info.render[key] = 29;
    for (const key of Object.keys(info.compute)) info.compute[key] = 31;
    for (const key of Object.keys(info.memory)) info.memory[key] = 37;
    const record = {info, render: info.render, compute: info.compute, memory: info.memory, memoryMap: info.memoryMap};
    info.reset(); return record;
  });
  assert.deepEqual(values(renderer.info), values(source.info));
  for (const {info} of records) info.dispose();
  assert.deepEqual(values(renderer.info), values(source.info));
  for (const {info, render, compute, memory, memoryMap} of records) {
    assert.equal(info.render, render); assert.equal(info.compute, compute); assert.equal(info.memory, memory);
    assert.notEqual(info.memoryMap, memoryMap);
  }
  assert.equal(renderer.info.f3d.route, 'general-webgpu');
  await renderer.dispose();
});

test('native disposal matches pinned Info, Inspector and target ordering and shares cleanup completion', async t => {
  const {renderer, canvas} = await create(), host = animationHost(canvas);
  const callback = () => assert.fail('Disposal must stop the next callback');
  await renderer.setAnimationLoop(callback);
  const source = new T.WebGPURenderer({canvas: canvasFixture().canvas}), gates = [deferred(), deferred()], events = [[], []];
  // Execute the actual pinned dispose method. Its private managers and backend
  // are controlled cleanup boundaries; no source GPU initialization is claimed.
  source._initialized = true;
  for (const name of ['_objects', '_geometries', '_pipelines', '_nodes', '_bindings', '_renderLists', '_renderContexts', '_textures'])
    source[name] = {dispose() {}};
  const {default: SourceAnimation} = await import(pathToFileURL(path.join(root, 'src/renderers/common/Animation.js')));
  source._animation = new SourceAnimation(source, source._nodes, source.info);
  await source.setAnimationLoop(callback);
  source.backend = {dispose() { events[0].push('backend'); return gates[0].promise; }};
  const release = renderer._release;
  renderer._release = function (dispose) { release.call(this, dispose); events[1].push('backend'); return gates[1].promise; };
  t.after(() => { for (const gate of gates) gate.resolve(); return renderer.dispose(); });
  for (const [index, value] of [source, renderer].entries()) {
    const target = new T.RenderTarget(2, 2);
    value.setRenderTarget(target); value.info.calls = 11; value.info.memory.total = 19;
    const clear = value.info.dispose.bind(value.info), select = value.setRenderTarget;
    value.info.dispose = () => { events[index].push('info'); clear(); };
    value.inspector.dispose = () => {
      assert.equal(value.info.calls, 0); assert.equal(value.info.memory.total, 0);
      assert.equal(value.getRenderTarget(), target); events[index].push('inspector');
    };
    value.setRenderTarget = function (...args) { events[index].push('target'); return select.apply(this, args); };
    const setLoop = value.setAnimationLoop;
    value.setAnimationLoop = function (next) { events[index].push('loop'); return setLoop.call(this, next); };
  }
  const original = source.dispose(), completion = renderer.dispose();
  assert.ok(original instanceof Promise); assert.ok(completion instanceof Promise);
  assert.equal(renderer.dispose(), completion);
  assert.deepEqual(events[1], events[0]); assert.deepEqual(events[1], ['info', 'inspector', 'backend']);
  assert.equal(host.scheduled.size, 0, 'stop cancels the next frame immediately');
  assert.equal(source.getAnimationLoop(), callback, 'the public selection survives until backend cleanup');
  assert.equal(renderer.getAnimationLoop(), source.getAnimationLoop());
  let complete = false; completion.then(() => { complete = true; });
  await hostTurn(); assert.equal(complete, false);
  for (const gate of gates) gate.resolve();
  assert.equal(await original, undefined); assert.equal(await completion, undefined);
  assert.deepEqual(events[1], events[0]); assert.deepEqual(events[1], ['info', 'inspector', 'backend', 'target', 'loop']);
  assert.equal(source.getAnimationLoop(), null); assert.equal(renderer.getAnimationLoop(), null);
  assert.equal(renderer.getRenderTarget(), null);
  assert.equal(renderer.getActiveCubeFace(), 0); assert.equal(renderer.getActiveMipmapLevel(), 0);
  assert.equal(renderer.dispose(), completion, 'completed disposal retains its original promise');
});

test('native disposal rejects cleanup failures without skipping independent owned resource release', async () => {
  for (const boundary of ['info', 'inspector', 'compute', 'release']) {
    const {renderer, device, calls} = await create(); await renderer.init();
    const marker = new Error(`${boundary} cleanup failed`), target = new T.RenderTarget(2, 2);
    renderer.setRenderTarget(target);
    let inspections = 0;
    renderer.inspector.dispose = () => { inspections++; if (boundary === 'inspector') throw marker; };
    if (boundary === 'info') renderer.info.dispose = () => { throw marker; };
    if (boundary === 'compute') {
      const storage = renderer._storageTextures;
      renderer._storageTextures = {dispose() { storage.dispose(); throw marker; }};
    }
    if (boundary === 'release') {
      const release = renderer._release;
      renderer._release = function (dispose) { release.call(this, dispose); return Promise.reject(marker); };
    }
    let completion;
    assert.doesNotThrow(() => { completion = renderer.dispose(); });
    await assert.rejects(completion, error => error === marker);
    assert.equal(renderer.dispose(), completion);
    assert.equal(inspections, boundary === 'info' ? 0 : 1, 'a throwing Info hook skips Inspector as in the source');
    assert.equal(renderer.getRenderTarget(), target, 'the source skips target reset after a cleanup failure');
    assert.ok(device.buffers.every(buffer => buffer.destroyed));
    assert.ok(device.textures.every(texture => texture.destroyed));
    assert.equal(calls.filter(call => call[0] === 'unconfigure').length, 1);
  }
});

test('native disposal settles held preparation before its pipeline or GPU queue completes', async t => {
  const {renderer, device, acquired} = await create(), f = sceneFixture(), pipeline = deferred(), started = deferred();
  await renderer.init();
  const compile = device.createRenderPipelineAsync.bind(device);
  device.createRenderPipelineAsync = descriptor => { started.resolve(); return pipeline.promise.then(() => compile(descriptor)); };
  const drawing = renderer.renderAsync(f.scene, f.camera); drawing.catch(() => {});
  await started.promise;
  let fenceCalls = 0;
  device.queue.onSubmittedWorkDone = () => { fenceCalls++; return new Promise(() => {}); };
  const disposal = renderer.dispose();
  t.after(() => { pipeline.resolve(); return disposal; });
  let completed = false; disposal.then(() => { completed = true; });
  await hostTurn();
  assert.equal(completed, true, 'owned preparation cancellation does not wait for the host pipeline');
  await disposal; await assert.rejects(drawing);
  assert.equal(fenceCalls, 0, 'cleanup completion is not a new GPU-idle fence');
  assert.equal(acquired(), 0); assert.equal(renderer._pending.length, 0);
  assert.ok(Object.values(renderer.info.memory).every(value => value === 0));
  pipeline.resolve(); await hostTurn();
  assert.equal(device.submissions.length, 0);
  assert.ok(device.buffers.every(buffer => buffer.destroyed));
  assert.ok(device.textures.every(texture => texture.destroyed));
  assert.ok(Object.values(renderer.info.memory).every(value => value === 0));
});

test('WebGL disposal remains synchronous while native cleanup failures are awaitable', async () => {
  const device = recordingDevice(), Renderer = createWebGLRendererClass(T), renderer = new Renderer({canvas: canvasFixture().canvas, device});
  await renderer.init();
  assert.equal(renderer.dispose(), undefined); assert.equal(renderer.dispose(), undefined);
  await renderer._disposePromise;
  const failed = new Renderer({canvas: canvasFixture().canvas, device: recordingDevice()}); await failed.init();
  const marker = new Error('synchronous WebGL cleanup'), storage = failed._storageTextures;
  failed._storageTextures = {dispose() { storage.dispose(); throw marker; }};
  assert.throws(() => failed.dispose(), error => error === marker);
  await assert.rejects(failed._disposePromise, error => error === marker);
});

test('synchronous adapter reentry shares one initialization and one owned device during core load', async () => {
  const c = canvasFixture(), loading = deferred(), core = deferred(), retired = [];
  let nested, requests = 0, devices = 0, loads = 0;
  const Renderer = createWebGPURendererClass(T, {
    gpu: {requestAdapter() {
      if (++requests === 1) nested = renderer.init();
      return Promise.resolve({requestDevice() {
        const device = recordingDevice(), id = ++devices;
        device.destroy = () => retired.push(id);
        return Promise.resolve(device);
      }});
    }},
    loadRustCore() { loads++; loading.resolve(); return core.promise; },
  });
  const renderer = new Renderer({canvas: c.canvas}), init = renderer.init();
  assert.equal(requests, 0, 'r186 awaits the base backend before requesting the adapter');
  await Promise.resolve();
  assert.ok(nested, 'the adapter request can reenter init before acquisition settles');
  const results = Promise.allSettled([init, nested]);
  await loading.promise;
  await renderer.dispose();
  core.resolve(null);
  const [outer, inner] = await results;
  assert.equal(outer.reason?.code, 'F3D_RENDERER_DISPOSED');
  assert.equal(inner.reason, outer.reason, 'both calls observe the same initialization failure');
  assert.deepEqual([requests, devices, loads], [1, 1, 1]);
  assert.notEqual(nested, init);
  assert.deepEqual(retired, [1]);
  assert.deepEqual(c.calls, []);
  assert.equal(renderer.initialized, false);
});

test('initialization disposal rejects a pending adapter without requesting a late device or canvas', async () => {
  const adapter = deferred(), c = canvasFixture(), device = recordingDevice();
  let requests = 0, destroyed = 0, rejected;
  device.destroy = () => { destroyed++; };
  const Renderer = createWebGPURendererClass(T, {gpu: {requestAdapter: () => adapter.promise}});
  const renderer = new Renderer({canvas: c.canvas});
  const init = renderer.init();
  const animation = renderer.setAnimationLoop(() => assert.fail('A disposed initialization cannot install a callback'));
  animation.catch(() => {});
  init.catch(error => { rejected = error; });
  const concurrent = renderer.init();
  assert.notEqual(concurrent, init);
  concurrent.catch(() => {});
  const disposal = renderer.dispose();
  await disposal;
  await hostTurn();
  const stopped = rejected;
  adapter.resolve({requestDevice() { requests++; return Promise.resolve(device); }});
  await assert.rejects(init, {code: 'F3D_RENDERER_DISPOSED'});
  await assert.rejects(animation, {code: 'F3D_RENDERER_DISPOSED'});
  await hostTurn();
  assert.equal(stopped?.code, 'F3D_RENDERER_DISPOSED', 'disposal settles init before the host adapter');
  assert.equal(requests, 0);
  assert.equal(destroyed, 0, 'no device was requested or owned');
  assert.deepEqual(c.calls, []);
  assert.equal(renderer.initialized, false);
  assert.equal(renderer.getAnimationLoop(), null);
  assert.equal(renderer.info.frame, 0);
  await assert.rejects(concurrent, error => error === stopped);
  await assert.rejects(renderer.init(), error => error === stopped, 'a disposed initialization cannot restart');
});

test('initialization disposal retires a late owned device once without publishing it', async () => {
  const acquisition = deferred(), requested = deferred(), c = canvasFixture(), device = recordingDevice();
  let destroyed = 0, rejected;
  device.destroy = () => { destroyed++; };
  const Renderer = createWebGPURendererClass(T, {gpu: {requestAdapter: async () => ({
    requestDevice() { requested.resolve(); return acquisition.promise; },
  })}});
  const renderer = new Renderer({canvas: c.canvas}), init = renderer.init();
  const animation = renderer.setAnimationLoop(() => assert.fail('A late device cannot revive a disposed loop'));
  animation.catch(() => {});
  init.catch(error => { rejected = error; });
  await requested.promise;
  const disposal = renderer.dispose();
  await disposal;
  await hostTurn();
  const stopped = rejected;
  acquisition.resolve(device);
  await assert.rejects(init, {code: 'F3D_RENDERER_DISPOSED'});
  await assert.rejects(animation, {code: 'F3D_RENDERER_DISPOSED'});
  await hostTurn();
  assert.equal(stopped?.code, 'F3D_RENDERER_DISPOSED', 'disposal does not await requestDevice');
  assert.equal(destroyed, 1);
  assert.equal(renderer._device, null, 'late ownership is retired before publication');
  assert.equal(renderer._ownsDevice, false);
  assert.deepEqual(c.calls, []);
  assert.equal(renderer.initialized, false);
  assert.equal(renderer.getAnimationLoop(), null);
  renderer.dispose();
  assert.equal(destroyed, 1);
});

test('initialization failure releases its canvas and owned device while preserving a borrowed device', async t => {
  for (const borrowed of [false, true]) {
    const c = canvasFixture(), device = recordingDevice(), failure = new Error('canvas configuration rejected');
    let destroyed = 0, requests = 0;
    device.destroy = () => { destroyed++; };
    const context = c.canvas.getContext(), configure = context.configure;
    context.configure = descriptor => { configure(descriptor); throw failure; };
    const Renderer = createWebGPURendererClass(T, {gpu: {requestAdapter: async () => ({
      requestDevice: async () => { requests++; return device; },
    })}});
    const renderer = new Renderer({canvas: c.canvas, ...(borrowed ? {device} : {})});
    t.after(() => renderer.dispose());
    const init = renderer.init();
    await assert.rejects(init, error => error === failure);
    assert.equal(renderer.initialized, false);
    assert.equal(renderer.info.frame, 0);
    assert.equal(requests, borrowed ? 0 : 1);
    assert.equal(destroyed, borrowed ? 0 : 1, 'failed initialization releases owned GPU state without manual dispose');
    assert.equal(c.calls.filter(call => call[0] === 'configure').length, 1);
    assert.equal(c.calls.filter(call => call[0] === 'unconfigure').length, 1);
    assert.ok(device.textures.every(texture => texture.destroyed));
    assert.ok(device.buffers.every(buffer => buffer.destroyed));
    await assert.rejects(renderer.init(), error => error === failure, 'subsequent calls retain the original failure');
    assert.equal(requests, borrowed ? 0 : 1);
    renderer.dispose();
    assert.equal(destroyed, borrowed ? 0 : 1);
  }
});

test('initialization disposal aborts pending canvas validation and cannot unconfigure a replacement', async t => {
  for (const borrowed of [false, true]) {
    const c = canvasFixture(), device = recordingDevice(), validation = deferred(), started = deferred();
    let destroyed = 0, rejected;
    device.destroy = () => { destroyed++; };
    const pop = device.popErrorScope.bind(device); let held = false;
    device.popErrorScope = () => {
      const result = pop();
      if (!held) { held = true; started.resolve(); return validation.promise; }
      return result;
    };
    const Renderer = createWebGPURendererClass(T, {gpu: {requestAdapter: async () => ({requestDevice: async () => device})}});
    const renderer = new Renderer({canvas: c.canvas, ...(borrowed ? {device} : {})});
    t.after(() => renderer.dispose());
    const init = renderer.init();
    init.catch(error => { rejected = error; });
    await started.promise;
    renderer.dispose();
    await hostTurn();
    const stopped = rejected, unconfigured = c.calls.filter(call => call[0] === 'unconfigure').length;
    const replacement = new WebGPURenderer({canvas: c.canvas, device: recordingDevice()});
    t.after(() => replacement.dispose());
    let replacementError;
    try { await replacement.init(); }
    catch (error) { replacementError = error; }
    finally { validation.resolve(null); }
    await assert.rejects(init, {code: 'F3D_RENDERER_DISPOSED'});
    await hostTurn();
    assert.equal(stopped?.code, 'F3D_RENDERER_DISPOSED', 'disposal settles init before canvas validation');
    assert.equal(unconfigured, 1, 'the pending session relinquishes its canvas promptly');
    assert.equal(destroyed, borrowed ? 0 : 1);
    assert.equal(renderer._session, null);
    assert.equal(renderer.initialized, false);
    assert.equal(renderer.info.frame, 0);
    assert.ok(device.textures.every(texture => texture.destroyed));
    assert.ok(device.buffers.every(buffer => buffer.destroyed));
    assert.equal(replacementError, undefined, 'the new owner initializes before the old validation resolves');
    assert.equal(c.calls.filter(call => call[0] === 'unconfigure').length, unconfigured);
    assert.equal(replacement.initialized, true);
    replacement.dispose();
  }
});

for (const info of [{reason: 'unknown', message: 'adapter removed'}, {reason: '', message: ''}, {reason: 'destroyed'}])
test(`native device callbacks preserve pinned payloads, receiver and live handlers (${info.reason || 'empty'})`, async t => {
  const original = deviceEventsFixture(), native = deviceEventsFixture();
  const source = await sourceDeviceEvents(t, original);
  const renderer = new WebGPURenderer({canvas: canvasFixture().canvas, device: native.device});
  t.after(() => renderer.dispose()); await renderer.init(); await renderer.init();
  const sourceErrors = [], errors = [], sourceLosses = [], losses = [];
  source.onError = function (value) { assert.equal(this, source); sourceErrors.push(value); };
  renderer.onError = function (value) { assert.equal(this, renderer); errors.push(value); };
  source.onDeviceLost = function (value) { assert.equal(this, source); sourceLosses.push(value); };
  renderer.onDeviceLost = function (value) { assert.equal(this, renderer); losses.push(value); };
  class GPUValidationError extends Error {}
  for (const event of [{error: new GPUValidationError('invalid binding')}, {error: null}]) {
    original.device.onuncapturederror(event); native.device.onuncapturederror(event);
    assert.deepEqual(errors.at(-1), sourceErrors.at(-1));
    assert.equal(errors.at(-1).originalEvent, event);
  }
  const failure = new Error('application error handler');
  source.onError = renderer.onError = () => { throw failure; };
  assert.throws(() => original.device.onuncapturederror({}), error => error === failure);
  assert.throws(() => native.device.onuncapturederror({}), error => error === failure);
  original.loss.resolve(info); native.loss.resolve(info); await hostTurn();
  assert.deepEqual(losses, sourceLosses);
  assert.equal(losses.length, info.reason === 'destroyed' ? 0 : 1);
  if (losses.length) assert.equal(losses[0].originalEvent, info);
  assert.equal(renderer._isDeviceLost, source._isDeviceLost);
  assert.equal(renderer._isDeviceLost, false, 'custom handlers retain the source choice of loss-state policy');
});

test('default native device diagnostics and post-loss work follow the pinned source', async t => {
  const original = deviceEventsFixture(), native = deviceEventsFixture();
  const source = await sourceDeviceEvents(t, original);
  const renderer = new WebGPURenderer({canvas: canvasFixture().canvas, device: native.device});
  t.after(() => renderer.dispose()); await renderer.init();
  const previous = T.getConsoleFunction(), logs = [];
  T.setConsoleFunction((...args) => logs.push(args)); t.after(() => T.setConsoleFunction(previous));
  const event = {error: new Error('uncaptured validation')};
  original.device.onuncapturederror(event); native.device.onuncapturederror(event);
  assert.deepEqual(logs[1], logs[0]); assert.equal(renderer._isDeviceLost, false);
  const info = {reason: 'unknown', message: 'GPU reset'};
  original.loss.resolve(info); native.loss.resolve(info); await hostTurn();
  assert.equal(logs.length, 4); assert.deepEqual(logs[3], logs[2]);
  assert.equal(source._isDeviceLost, true); assert.equal(renderer._isDeviceLost, true);
  // Only the source backend was initialized above. Post-loss public calls must
  // return before they need any of its other managers or validate scene inputs.
  source._initialized = true;
  const submissions = native.device.submissions.length;
  for (const operation of [r => r.render(null, null), r => r.compileAsync(null, null),
    r => r.compute(null), r => r.compileComputeAsync(null)]) {
    assert.equal(await operation(source), undefined); assert.equal(await operation(renderer), undefined);
  }
  assert.equal(native.device.submissions.length, submissions);
  assert.equal(renderer._pending.length, 0);
});

test('device loss during initialization reaches the application before failed-session cleanup', async t => {
  const native = deviceEventsFixture(), gate = deferred(), started = deferred(), c = canvasFixture();
  const renderer = new WebGPURenderer({canvas: c.canvas, device: native.device}), losses = [];
  renderer.onDeviceLost = info => losses.push(info);
  const pop = native.device.popErrorScope.bind(native.device); let held = false;
  native.device.popErrorScope = () => {
    const result = pop();
    if (!held) { held = true; started.resolve(); return gate.promise; }
    return result;
  };
  t.after(() => { gate.resolve(); renderer.dispose(); });
  const init = renderer.init(); init.catch(() => {}); await started.promise;
  const info = {reason: 'unknown', message: 'GPU reset during initialization'};
  native.loss.resolve(info);
  await assert.rejects(init, {code: 'GPU_CANVAS_DEVICE_LOST'});
  assert.equal(losses.length, 1); assert.equal(losses[0].originalEvent, info);
  assert.equal(native.device.onuncapturederror, null);
  assert.equal(native.destroyed(), 0, 'a supplied device remains borrowed after initialization fails');
});

for (const borrowed of [false, true]) for (const replaceHandler of [false, true])
test(`device callbacks retire on disposal without clobbering another handler (borrowed=${borrowed}, replaced=${replaceHandler})`, async t => {
  const native = deviceEventsFixture(), Renderer = createWebGPURendererClass(T, {gpu: {
    requestAdapter: async () => ({requestDevice: async () => native.device})}});
  const renderer = new Renderer({canvas: canvasFixture().canvas, ...(borrowed ? {device: native.device} : {})});
  t.after(() => renderer.dispose()); await renderer.init();
  let calls = 0;
  renderer.onDeviceLost = renderer.onError = () => { calls++; };
  const stale = native.device.onuncapturederror, replacement = () => {};
  if (replaceHandler) native.device.onuncapturederror = replacement;
  renderer.dispose(); renderer.dispose();
  assert.equal(native.device.onuncapturederror, replaceHandler ? replacement : null);
  assert.equal(native.destroyed(), borrowed ? 0 : 1);
  native.loss.resolve({reason: 'unknown', message: 'late device loss'});
  stale({error: new Error('late uncaptured error')}); await hostTurn();
  assert.equal(calls, 0, 'neither queued loss nor a retained event handler can revive the disposed owner');
});

test('clear color state, scene background and autoClear map to source clear semantics', async () => {
  const {renderer, device} = await create({alpha: false});
  const f = sceneFixture();
  await renderer.compileAsync(f.scene, f.camera);
  renderer.setClearColor(0xff0000, 0.5);
  renderer.render(f.scene, f.camera);
  const red = new T.Color(0xff0000);
  assert.deepEqual(privatePasses(device).at(-1).desc.colorAttachments[0].clearValue, {r: red.r, g: red.g, b: red.b, a: .5});
  f.scene.background = new T.Color(0x00ff00);
  renderer.render(f.scene, f.camera);
  const green = new T.Color(0x00ff00);
  assert.deepEqual(privatePasses(device).at(-1).desc.colorAttachments[0].clearValue, {r: green.r, g: green.g, b: green.b, a: 1});
  f.scene.background = null; renderer.autoClear = false;
  renderer.render(f.scene, f.camera);
  const last = privatePasses(device).at(-1).desc;
  assert.equal(last.colorAttachments[0].loadOp, 'load'); assert.equal(last.depthStencilAttachment.depthLoadOp, 'load');
  assert.equal(renderer.info.f3d.deferredRenders, 0, 'compileAsync prepared ahead of the first frame');
  renderer.dispose();
});

test('structural edits defer only the affected frames and preserve application callbacks', async () => {
  const {renderer, acquired} = await create();
  const f = sceneFixture();
  await renderer.compileAsync(f.scene, f.camera);
  renderer.render(f.scene, f.camera);
  assert.equal(acquired(), 1);
  const added = new T.Mesh(new T.SphereGeometry(0.5), new T.MeshLambertMaterial({color: 0xffaa00}));
  f.scene.add(added);
  renderer.render(f.scene, f.camera);
  assert.equal(acquired(), 1, 'a frame needing preparation does not present');
  renderer.render(f.scene, f.camera); // Both calls remain observable, including callbacks and target dependencies.
  assert.equal(renderer.info.f3d.deferredRenders, 4, 'each accepted frame retains its scene and output requests');
  // The first mesh and its output quad, then two meshes and a quad twice.
  assert.deepEqual([renderer.info.render.drawCalls, renderer.info.render.triangles], [8, 1959]);
  renderer.info.reset();
  await flush(renderer);
  assert.equal(acquired(), 3);
  assert.deepEqual([renderer.info.render.drawCalls, renderer.info.render.triangles], [0, 0]);
  renderer.render(f.scene, f.camera);
  assert.equal(acquired(), 4); assert.equal(renderer.info.f3d.deferredRenders, 4);
  assert.deepEqual([renderer.info.render.drawCalls, renderer.info.render.triangles], [3, 973]);
  renderer.dispose();
});

test('feature profile changes rebuild the scene owner at the preparation boundary', async () => {
  const {renderer, acquired} = await create();
  const f = sceneFixture();
  await renderer.compileAsync(f.scene, f.camera);
  const target = renderer._frameBufferTargets.get(renderer.getCanvasTarget()), destination = renderer._targets.capture(target);
  const before = destination._dispatcher.entry(f.scene).bridge;
  f.scene.fog = new T.Fog(0x000000, 1, 10);
  renderer.render(f.scene, f.camera);
  assert.equal(acquired(), 0);
  await flush(renderer);
  const after = destination._dispatcher.entry(f.scene).bridge;
  assert.notEqual(after, before); assert.equal(before.disposed, true); assert.equal(acquired(), 1);
  renderer.dispose();
});

test('unsupported source content surfaces as an explicit error instead of a silent omission', async () => {
  const {renderer} = await create();
  await renderer.init();
  const f = sceneFixture();
  f.mesh.material = new T.MeshDepthMaterial();
  assert.throws(() => renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_MATERIAL'});
  f.mesh.material = f.material;
  renderer.setRenderTarget(null);
  assert.throws(() => renderer.setRenderTarget(new T.RenderTarget(4, 4, {samples: -1})), {code: 'THREE_TARGET_UNSUPPORTED'});
  renderer.outputColorSpace = T.DisplayP3ColorSpace;
  assert.throws(() => renderer.render(f.scene, f.camera), F3DRendererError);
  renderer.dispose();
});

test('tone mapping compiles the source output graph over the linear scene target', async () => {
  const {renderer, device} = await create();
  renderer.toneMapping = T.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.5;
  const f = sceneFixture();
  f.scene.background = new T.Color(0x202020);
  await renderer.compileAsync(f.scene, f.camera);
  renderer.render(f.scene, f.camera);
  assert.equal(canvasPasses(device).length, 1, 'whole-image source output pass');
  assert.match(canvasPasses(device)[0].draws[0].pipeline.fragment.module.code, /acesFilmicToneMapping/);
  assert.ok(!privatePasses(device).at(-1).desc.colorAttachments[0].view.texture?.swapchain, 'scene renders offscreen');
  // Default alpha:true: the transparent clear reaches a premultiplied output pass.
  f.scene.background = null;
  renderer.render(f.scene, f.camera);
  assert.deepEqual(privatePasses(device).at(-1).desc.colorAttachments[0].clearValue, {r: 0, g: 0, b: 0, a: 0});
  renderer.dispose();
});

test('tone mapping can change after init: the output path is rebuilt on the same device', async () => {
  const {renderer, device} = await create();
  renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const f = sceneFixture();
  await renderer.compileAsync(f.scene, f.camera);
  renderer.render(f.scene, f.camera);
  const outputs = () => canvasPasses(device).filter(pass => pass.draws.some(draw => /agxToneMapping/.test(draw.pipeline.fragment.module.code)));
  assert.equal(outputs().length, 0);
  renderer.toneMapping = T.AgXToneMapping;
  renderer.render(f.scene, f.camera);
  await flush(renderer);
  assert.equal(outputs().length, 1, 'deferred frame presented through the source output pass');
  renderer.toneMapping = T.NoToneMapping;
  renderer.render(f.scene, f.camera);
  await flush(renderer);
  renderer.render(f.scene, f.camera);
  assert.equal(outputs().length, 1, 'direct path again');
  renderer.dispose();
});

test('viewport, scissor and clear() follow source CanvasTarget semantics', async () => {
  const {renderer, device} = await create();
  renderer.setPixelRatio(2); renderer.setSize(100, 50);
  const f = sceneFixture();
  await renderer.compileAsync(f.scene, f.camera);
  renderer.setViewport(10, 5, 40, 20);
  renderer.setScissor(-5, 0, 200, 20); renderer.setScissorTest(true);
  renderer.render(f.scene, f.camera);
  assert.deepEqual(renderer.getViewport(new T.Vector4()).toArray(), [10, 5, 40, 20]);
  // Pixel-ratio scaling, top-left origin, scissor clamped into the drawing buffer.
  assert.deepEqual(device.passes.at(-1).viewport, [20, 10, 80, 40, 0, 1]);
  assert.deepEqual(device.passes.at(-1).scissor, [0, 0, 200, 40]);
  renderer.setSize(100, 50); // setSize resets the viewport to the full canvas
  assert.deepEqual(renderer.getViewport(new T.Vector4()).toArray(), [0, 0, 100, 50]);
  renderer.autoClear = false;
  renderer.setScissorTest(false);
  renderer.setClearColor(0x00ff00, 1);
  renderer.clear();
  await flush(renderer);
  const clearPass = privatePasses(device).at(-1).desc;
  assert.equal(clearPass.colorAttachments[0].loadOp, 'clear');
  assert.equal(renderer.getMaxAnisotropy(), 16);
  renderer.dispose();
});

test('native initialization starts the frame clock and null stops callbacks without stopping node updates', async () => {
  const {renderer, canvas} = await create();
  const frames = [];
  let next = null;
  canvas.ownerDocument = {defaultView: {requestAnimationFrame(cb) { next = cb; return 7; }, cancelAnimationFrame() { next = null; }}};
  const f = sceneFixture();
  await renderer.setAnimationLoop(time => { frames.push(time); renderer.render(f.scene, f.camera); });
  assert.equal(renderer.initialized, true);assert.equal(renderer.info.frame,1);
  next(16); await flush(renderer); next(32);
  assert.deepEqual(frames, [16, 32]); assert.equal(renderer.info.frame, 3);
  await flush(renderer);
  next(48);
  assert.equal(renderer.info.f3d.presentedRenders, 3);
  await renderer.setAnimationLoop(null);
  assert.equal(typeof next,'function');assert.equal(renderer.getAnimationLoop(), null);
  next(64);assert.deepEqual(frames,[16,32,48]);assert.equal(renderer.info.frame,5);
  const staleTick=next;renderer.dispose();assert.equal(next,null);
  staleTick(80);assert.equal(renderer.info.frame,5,'an already scheduled callback cannot advance a disposed owner');
});

function animationHost(canvas) {
  const scheduled = new Map(); let serial = 0;
  canvas.ownerDocument = {defaultView: {
    requestAnimationFrame(callback) { const id = ++serial; scheduled.set(id, callback); return id; },
    cancelAnimationFrame(id) { scheduled.delete(id); }
  }};
  return {scheduled, step(time) {
    assert.equal(scheduled.size, 1, 'one source animation tick is scheduled');
    const [id, callback] = scheduled.entries().next().value;
    scheduled.delete(id); callback(time);
  }};
}

test('native animation callbacks own the loop, its contexts and the live next request', async t => {
  const {renderer, canvas} = await create(), host = animationHost(canvas);
  t.after(() => renderer.dispose());
  assert.throws(() => renderer.getAnimationLoop(), TypeError);
  const inspector = renderer.inspector, begin = inspector.begin, startup = [];
  inspector.begin = function (...args) {
    startup.push([renderer.initialized, renderer.getAnimationLoop(), renderer.info.frame]);
    return begin.apply(this, args);
  };
  let owner, next, stale;
  const frames = [], calls = [], frame = {};
  const context = {
    requestAnimationFrame(callback) { next = callback; return 13; },
    cancelAnimationFrame(id) { calls.push(['cancel', id]); },
  };
  function first(...args) {
    owner = this;
    assert.equal(this.renderer, renderer);
    assert.equal(this.info, renderer.info);
    assert.equal(this.nodes, renderer._nodes);
    assert.equal(this.getAnimationLoop(), first);
    assert.equal(this.getContext(), canvas.ownerDocument.defaultView);
    assert.equal(host.scheduled.has(this._requestId), true);
    stale = host.scheduled.get(this._requestId);
    frames.push(args);
    this.stop();
    this.setContext(context);
    this.setAnimationLoop(second);
    this.start();
  }
  function second(...args) { assert.equal(this, owner); frames.push(args); }
  await renderer.setAnimationLoop(first);
  inspector.begin = begin;
  assert.deepEqual(startup, [[false, null, 1]]);
  host.step(12);
  assert.equal(renderer.getAnimationLoop(), second);
  assert.equal(host.scheduled.size, 0);
  stale(15);
  next(21, frame);
  assert.deepEqual(frames, [[12, undefined], [undefined, undefined], [21, frame]]);
  owner.stop();
  next(24, frame);
  assert.equal(frames.length, 3);
  assert.deepEqual(calls, [['cancel', 13]]);
});

test('initial Inspector failure cancels the scheduled native tick', async t => {
  const {renderer, canvas} = await create(), host = animationHost(canvas);
  t.after(() => renderer.dispose());
  const failure = new Error('Inspector startup');
  renderer.inspector.begin = () => { throw failure; };
  await assert.rejects(renderer.init(), error => error === failure);
  assert.equal(renderer.initialized, false);
  assert.equal(host.scheduled.size, 0);
});

test('routed WebGL animation passes the single r186 timestamp argument', async t => {
  const c = canvasFixture(), host = animationHost(c.canvas), Renderer = createWebGLRendererClass(T);
  const renderer = new Renderer({canvas: c.canvas, device: recordingDevice()});
  t.after(() => renderer.dispose());
  let observed;
  renderer.setAnimationLoop(function (...args) { observed = [this, ...args]; });
  host.step(16);
  assert.deepEqual(observed, [undefined, 16]);
});

test('WebGL replacement keeps its pending frame ahead of a later observer', t => {
  const c = canvasFixture(), host = animationHost(c.canvas), Renderer = createWebGLRendererClass(T);
  const renderer = new Renderer({canvas: c.canvas, device: recordingDevice()});
  t.after(() => renderer.dispose());
  const events = [], raf = c.canvas.ownerDocument.defaultView;
  function next(time) { events.push(['new', this, time]); renderer.setAnimationLoop(null); }
  raf.requestAnimationFrame(() => renderer.setAnimationLoop(next));
  renderer.setAnimationLoop(() => assert.fail('replaced callback'));
  raf.requestAnimationFrame(time => events.push(['later', time]));
  // A browser runs only callbacks pending at the start of this frame.
  for (const [id, callback] of [...host.scheduled]) if (host.scheduled.delete(id)) callback(16);
  assert.deepEqual(events, [['new', undefined, 16], ['later', 16]]);
  assert.equal(host.scheduled.size, 0);
});

test('WebGL stop and restart with the same function invalidate the old tick', t => {
  const c = canvasFixture(), host = animationHost(c.canvas), Renderer = createWebGLRendererClass(T);
  const renderer = new Renderer({canvas: c.canvas, device: recordingDevice()});
  t.after(() => renderer.dispose());
  const frames = [], draw = time => frames.push(time);
  renderer.setAnimationLoop(draw);
  const stale = host.scheduled.values().next().value;
  renderer.setAnimationLoop(null);
  renderer.setAnimationLoop(draw);
  stale(16);
  host.step(32);
  assert.deepEqual(frames, [32]);
  renderer.dispose();
  assert.equal(host.scheduled.size, 0);
});

test('native animation stopped during initialization stays stopped like the pinned source', async t => {
  const gate = deferred(), c = canvasFixture(), device = recordingDevice(), host = animationHost(c.canvas);
  device.destroy = () => {};
  const Renderer = createWebGPURendererClass(T, {gpu: {requestAdapter: () => gate.promise}});
  const renderer = new Renderer({canvas: c.canvas});
  t.after(() => { gate.resolve({requestDevice: async () => device}); renderer.dispose(); });
  let callbackCalls = 0, sourceLoop = null, sourceStopped = false, stopped = false;
  const callback = () => { callbackCalls++; };
  // Run the pinned public method with only its initialization/animation owners
  // controlled, so the comparison keeps the source's actual await ordering.
  const source = {_initialized: false, init: () => gate.promise,
    _animation: {setAnimationLoop(value) { sourceLoop = value; }}};
  const sourceSetLoop = T.WebGPURenderer.prototype.setAnimationLoop;
  const sourceStart = sourceSetLoop.call(source, callback);
  const sourceStop = sourceSetLoop.call(source, null).then(() => { sourceStopped = true; });
  const start = renderer.setAnimationLoop(callback);
  const stop = renderer.setAnimationLoop(null).then(() => { stopped = true; });
  await hostTurn();
  const stoppedWhileInitializing = [sourceStopped, stopped];
  gate.resolve({requestDevice: async () => device});
  await Promise.all([sourceStart, sourceStop, start, stop]);
  assert.equal(sourceLoop, null);
  assert.equal(renderer.getAnimationLoop(), sourceLoop, 'a cold start cannot overwrite its later stop');
  assert.deepEqual(stoppedWhileInitializing, [false, false], 'both source setters wait for initialization');
  host.step(16);
  assert.equal(callbackCalls, 0, 'the cancelled callback never executes on a later frame');
  assert.equal(renderer.info.frame, 2, 'the source internal frame clock continues after stopping callbacks');
});

test('external renders spanning passive RAF ticks keep native shadows updating', async t => {
  const {renderer, canvas, device} = await create(), host = animationHost(canvas);
  t.after(() => renderer.dispose());
  const {scene, mesh, camera} = sceneFixture(), frames = [];
  renderer.shadowMap.enabled = true;
  scene.children.find(child => child.isDirectionalLight).castShadow = true;
  mesh.material = new T.MeshStandardNodeMaterial();
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.onBeforeShadow = () => frames.push(renderer.info.frame);
  await renderer.init();
  // The app owns its RAF and can finish each draw just after our internal
  // clock ticks. No renderer callback is waiting for submission here.
  const pending = renderer.renderAsync(scene, camera);
  await renderer.init(); // Resume renderAsync before advancing the source frame.
  assert.ok(renderer._pending.length);
  host.step(16);
  await pending;
  mesh.position.x = 0.25;
  const submit = t.mock.method(device.queue, 'submit');
  const fence = t.mock.method(device.queue, 'onSubmittedWorkDone');
  await renderer.renderAsync(scene, camera);
  await renderer.renderAsync(scene, camera);
  assert.deepEqual(frames, [1, 2], 'one shadow update per camera per source frame');
  assert.equal(submit.mock.callCount(), 5, 'one shadow and two color/output pairs');
  assert.equal(fence.mock.callCount(), submit.mock.callCount(), 'each pass already fences its borrowed inputs');
});

test('native animation waits for cold submission and resumes before GPU completion without losing accepted work', async t => {
  const {renderer, device, canvas, acquired} = await create(), host = animationHost(canvas);
  const frames = [], f = sceneFixture();
  let releasePipeline, pipelineStarted, finishGPU;
  const gate = new Promise(resolve => { releasePipeline = resolve; });
  const started = new Promise(resolve => { pipelineStarted = resolve; });
  device.completion = new Promise(resolve => { finishGPU = resolve; });
  t.after(() => { releasePipeline(); finishGPU(); renderer.dispose(); });
  await renderer.init();
  const createPipeline = device.createRenderPipelineAsync.bind(device);
  device.createRenderPipelineAsync = async descriptor => {
    pipelineStarted(); await gate; return createPipeline(descriptor);
  };
  await renderer.setAnimationLoop(time => { frames.push(time); renderer.render(f.scene, f.camera); });
  host.step(16); await started;
  assert.equal(renderer._pending.length, 2); assert.equal(acquired(), 0);
  host.step(32);
  assert.equal(host.scheduled.size, 0, 'preparation suspends admission of further animation frames');
  assert.deepEqual(frames, [16]); assert.equal(renderer.info.frame, 2);
  assert.equal(renderer._pending.length, 2, 'the accepted scene and output remain in their original FIFO slots');
  await renderer.setAnimationLoop(time => { frames.push(time * 10); renderer.render(f.scene, f.camera); });
  releasePipeline(); await flush(renderer);
  assert.equal(acquired(), 1, 'the accepted cold frame is submitted before resuming');
  assert.equal(host.scheduled.size, 1, 'GPU completion is still pending but submission can resume animation');
  host.step(48);
  assert.deepEqual(frames, [16, 480], 'resume uses the replacement callback and fresh host time');
  assert.equal(renderer.info.frame, 3); assert.equal(acquired(), 2);
  await renderer.setAnimationLoop(null); host.step(64);
  assert.equal(renderer.info.frame, 4, 'null callbacks preserve the source internal frame clock');
  assert.deepEqual(frames, [16, 480]);
});

test('native animation resumes after a preparation failure and disposal makes a waiting resume inert', async t => {
  for (const dispose of [false, true]) {
    const {renderer, device, canvas} = await create(), host = animationHost(canvas), f = sceneFixture();
    let releasePipeline, pipelineStarted;
    const gate = new Promise(resolve => { releasePipeline = resolve; });
    const started = new Promise(resolve => { pipelineStarted = resolve; });
    t.after(() => { releasePipeline(); renderer.dispose(); });
    await renderer.init();
    const failure = new Error('cold pipeline failed');
    device.createRenderPipelineAsync = async () => { pipelineStarted(); await gate; throw failure; };
    await renderer.setAnimationLoop(() => renderer.render(f.scene, f.camera));
    host.step(16); await started; host.step(32);
    const pending = renderer._drain;
    if (dispose) renderer.dispose();
    releasePipeline(); await pending.catch(() => {});
    if (dispose) {
      assert.equal(host.scheduled.size, 0); assert.equal(renderer.info.frame, 2);
    } else {
      assert.equal(host.scheduled.size, 1, 'a failed drain does not silently stop the source loop');
      assert.throws(() => host.step(48), /cold pipeline failed/);
      assert.equal(host.scheduled.size, 1, 'the next source tick was scheduled before the callback threw');
      renderer.dispose(); assert.equal(host.scheduled.size, 0);
    }
  }
});

test('WebGLRenderer surface: synchronous construction, frames before init are deferred, GL-only state fails', async () => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const WebGLRenderer = createWebGLRendererClass(TC);
  const device = recordingDevice(), c = canvasFixture();
  const renderer = new WebGLRenderer({canvas: c.canvas, device, antialias: false, powerPreference: 'default'});
  assert.equal(renderer.isWebGLRenderer, true); assert.equal(renderer.isWebGPURenderer, false);
  assert.equal(renderer.getClearAlpha(), 1, 'source WebGL default alpha:false');
  const scene = new TC.Scene(), mesh = new TC.Mesh(new TC.BoxGeometry(), new TC.MeshBasicMaterial({color: 0xff0000}));
  scene.add(mesh);
  const camera = new TC.PerspectiveCamera(50, 2, 0.1, 10); camera.position.z = 3;
  // compile(): the scene's materials, synchronously; preparation starts now.
  const compiled = renderer.compile(scene, camera);
  assert.ok(compiled instanceof Set && compiled.size === 1 && compiled.has(mesh.material));
  renderer.render(scene, camera); // before the device exists: no throw, deferred
  await flush(renderer);
  assert.equal(c.acquired(), 1);
  // r186 WebGLRenderer always creates an alpha:true context (alpha only sets the clear alpha).
  assert.equal(c.calls.find(x => x[0] === 'configure')[1].alphaMode, 'premultiplied');
  // Bottom-left viewport origin, rounded like gl.viewport.
  renderer.setPixelRatio(1); renderer.setSize(100, 50);
  renderer.setViewport(10, 5, 40, 20);
  renderer.render(scene, camera);
  await flush(renderer);
  renderer.render(scene, camera);
  assert.deepEqual(device.passes.at(-1).viewport, [10, 25, 40, 20, 0, 1]);
  // Renderer-level clipping planes enable the bridge clipping profile.
  renderer.clippingPlanes = [new TC.Plane(new TC.Vector3(1, 0, 0), 0)];
  renderer.render(scene, camera);
  await flush(renderer);
  assert.equal(renderer._dispatcher.entry(scene).clipping, true);
  for (const name of ['extensions', 'properties'])
    assert.throws(() => renderer[name], {code: 'F3D_RENDERER_UNSUPPORTED'});
  // WebGLState: only the true depth facts (CubeCamera/PMREM/Reflector reads).
  assert.equal(renderer.state.buffers.depth.getReversed(), false);
  renderer.state.buffers.depth.setMask(true);
  assert.throws(() => renderer.state.buffers.depth.setMask(false), {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.throws(() => renderer.state.buffers.stencil, {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.throws(() => renderer.state.viewport, {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.equal(renderer.capabilities.getMaxAnisotropy(), 16);
  assert.throws(() => renderer.capabilities.maxTextureSize, {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.throws(() => renderer.getContext(), {code: 'F3D_RENDERER_UNSUPPORTED'});
  renderer.dispose();
});

test('high-DPI WebGPU canvas keeps its four-sample scene and full-size output across a 4K to 5K resize', async t => {
  const {renderer, device, acquired} = await create({antialias: true}), {scene, camera} = sceneFixture();
  t.after(() => renderer.dispose());
  renderer.setPixelRatio(2);
  for (const [width, height] of [[3840, 2160], [5120, 2880]]) {
    renderer.setSize(width / 2, height / 2);
    await renderer.renderAsync(scene, camera);
    const pass = privatePasses(device).at(-1).desc, color = pass.colorAttachments[0];
    for (const [view, samples] of [[color.view, 4], [pass.depthStencilAttachment.view, 4], [color.resolveTarget, 1]]) {
      const texture = view.attachment;
      assert.deepEqual([texture.width, texture.height, texture.sampleCount], [width, height, samples]);
    }
    assert.equal(color.view.attachment.format, 'rgba16float');
  }
  assert.equal(acquired(), 2);
  const explicit = new T.RenderTarget(5120, 2880, {type: T.HalfFloatType, samples: 4});
  explicit.isPostProcessingRenderTarget = true;
  assert.throws(() => renderer._targets.ensure(renderer._targets.capture(explicit)), {code: 'THREE_TARGET_BUDGET'});
});

test('high-DPI WebGL canvas preserves native color, depth and resolve dimensions on WebGPU', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), {canvas} = canvasFixture(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas, device, antialias: true});
  t.after(() => renderer.dispose());
  renderer.setPixelRatio(2);
  renderer.setSize(1536, 1510);
  await renderer.renderAsync(new TC.Scene(), new TC.PerspectiveCamera());
  for (const [label, samples] of [['msaa', 4], ['depth', 4], ['preserved', 1]]) {
    const texture = device.textures.find(item => !item.destroyed && item.label === 'f3d-canvas-' + label);
    assert.deepEqual([texture.width, texture.height, texture.sampleCount], [3072, 3020, samples]);
  }
  assert.equal(device.outputPasses.at(-1).desc.label, 'f3d-canvas-gl-rows');
});

test('direct WebGL MSAA rasterizes in GL rows and flips the resolved color only at presentation', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas: c.canvas, device, antialias: true});
  const scene = new TC.Scene(), mesh = new TC.Mesh(new TC.BoxGeometry(), new TC.MeshBasicMaterial());
  const camera = new TC.PerspectiveCamera(50, 2, .1, 10);
  camera.position.z = 3; scene.add(mesh);
  t.after(() => { renderer.dispose(); mesh.geometry.dispose(); mesh.material.dispose(); });
  renderer.setViewport(10, 5, 40, 20);
  renderer.setScissor(12, 7, 20, 10); renderer.setScissorTest(true);
  await renderer.renderAsync(scene, camera);
  const draw = device.passes.find(p => p.desc.label === 'f3d-animation-draw' && p.draws.length);
  assert.deepEqual(draw.viewport, [10, 5, 40, 20, 0, 1]);
  assert.deepEqual(draw.scissor, [12, 7, 20, 10]);
  const {view, resolveTarget} = draw.desc.colorAttachments[0];
  assert.equal(view.attachment.sampleCount, 4);
  assert.equal(resolveTarget.attachment.label, 'f3d-canvas-preserved');
  const present = device.outputPasses.at(-1);
  assert.equal(present.desc.label, 'f3d-canvas-gl-rows');
  assert.equal(present.group.entries[0].resource.attachment, resolveTarget.attachment);
  assert.equal(c.acquired(), 1);
  assert.equal(renderer.info.render.calls, 1);
});

test('straight-alpha WebGL clears match the pinned Background and State and remain encoded until presentation', async () => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const {WebGLBackground} = await import(pathToFileURL(path.join(root, 'src/renderers/webgl/WebGLBackground.js')));
  const {WebGLState} = await import(pathToFileURL(path.join(root, 'src/renderers/webgl/WebGLState.js')));
  const clears = [], constants = new Map();
  const gl = new Proxy({
    clearColor(...value) { clears.push(value); }, createTexture: () => ({}),
    getParameter(name) {
      if (name === gl.VERSION) return 'WebGL 2.0';
      if (name === gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS) return 16;
      return [0, 0, 300, 150];
    },
  }, {get(object, key) {
    if (key in object) return object[key];
    if (/^[A-Z_0-9]+$/.test(key)) { if (!constants.has(key)) constants.set(key, constants.size + 1); return constants.get(key); }
    return () => {};
  }});
  const state = WebGLState(gl, {get: () => null});
  for (const alpha of [false, true]) for (const premultipliedAlpha of [false, true]) {
    const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC);
    const renderer = new Renderer({canvas: c.canvas, device, alpha, premultipliedAlpha});
    await renderer.init();
    const reference = WebGLBackground({getRenderTarget: () => null, outputColorSpace: TC.SRGBColorSpace}, null, state, null, alpha, premultipliedAlpha);
    for (const clearAlpha of [0, .25, .75, 1]) {
      const color = new TC.Color(.1, .4, .8);
      reference.setClearColor(color, clearAlpha); renderer.setClearColor(color, clearAlpha);
      assert.deepEqual(renderer._frame(new TC.Scene()).clearColor, clears.at(-1));
    }
    assert.equal(renderer._hdr, false); assert.equal(renderer._session.rendererOptions.format, 'bgra8unorm');
    // Like real context attributes, the construction value remains fixed.
    renderer.premultipliedAlpha = !premultipliedAlpha;
    assert.deepEqual(renderer._frame(new TC.Scene()).clearColor, clears.at(-1));
    renderer.dispose(); reference.dispose();
  }
});

for (const preserveDrawingBuffer of [false, true]) test(`straight-alpha facade renders and copies the original framebuffer, preserved=${preserveDrawingBuffer}`, async () => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC,
    {gpu: {getPreferredCanvasFormat: () => 'rgba8unorm'}});
  const renderer = new Renderer({canvas: c.canvas, device, alpha: true, premultipliedAlpha: false, preserveDrawingBuffer});
  const scene = new TC.Scene(), material = new TC.MeshBasicMaterial({color: 0xff0000, transparent: true, opacity: .5});
  const mesh = new TC.Mesh(new TC.BoxGeometry(), material), camera = new TC.PerspectiveCamera(50, 2, .1, 10);
  camera.position.z = 3; scene.add(mesh); renderer.setClearColor(new TC.Color(.1, .4, .8), .25);
  await renderer.renderAsync(scene, camera);
  const source = device.textures.find(t => t.label === 'f3d-canvas-preserved');
  assert.ok(source); assert.equal(source.format, 'rgba8unorm'); assert.equal(source.sampleCount, 1);
  const output = device.outputPasses.at(-1);
  assert.equal(output.desc.label, 'f3d-canvas-premultiply'); assert.deepEqual(output.draws, [3]);
  assert.equal(output.group.entries[0].resource.attachment, source);
  assert.deepEqual(output.pipeline.fragment.targets, [{format: 'rgba8unorm'}]);
  const drawing = device.passes.find(p => p.desc.colorAttachments[0].view.attachment === source && p.draws.length);
  assert.ok(drawing); assert.equal(drawing.desc.colorAttachments[0].clearValue.a, .25);
  assert.equal(device.canvasCopies.length, 0, 'presentation does not overwrite or copy premultiplied pixels back');
  const texture = new TC.FramebufferTexture(4, 4);
  renderer.copyFramebufferToTexture(texture); await flush(renderer);
  const copied = device.passes.find(pass => pass.draws.some(draw => draw.pipeline.label === 'WebGL framebuffer texel copy'));
  assert.ok(copied);
  const copy = copied.draws.find(draw => draw.pipeline.label === 'WebGL framebuffer texel copy');
  assert.equal(copy.groups.get(0).group.entries[0].resource.attachment, source);
  assert.notEqual(copied.desc.colorAttachments[0].view.attachment, source);
  assert.equal(source.swapchain, undefined); assert.equal(device.outputPasses.at(-1).group.entries[0].resource.attachment, source);
  renderer.dispose(); texture.dispose(); mesh.geometry.dispose(); material.dispose();
});

test('straight-alpha shader preparation errors retain the original canvas owner without whole-image HDR fallback', async () => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas: c.canvas, device, premultipliedAlpha: false});
  const scene = new TC.Scene(), material = new TC.MeshBasicMaterial(), geometry = new TC.BoxGeometry(), camera = new TC.PerspectiveCamera();
  scene.add(new TC.Mesh(geometry, material)); await renderer.renderAsync(scene, camera);
  const session = renderer._session, error = Object.assign(new Error('source program requires unavailable output'), {code: 'THREE_SCENE_TONE_MAPPING'});
  material.onBeforeCompile = () => { throw error; }; material.needsUpdate = true;
  renderer.toneMapping = TC.ACESFilmicToneMapping;
  await assert.rejects(renderer.compileAsync(scene, camera), e => e === error);
  assert.equal(renderer._session, session); assert.equal(renderer._hdr, false);
  assert.notEqual(renderer._hdrFallback, true); assert.equal(c.calls.some(call => call[0] === 'unconfigure'), false);
  renderer.dispose(); geometry.dispose(); material.dispose();
});

test('WebGL material and procedural geometry changes do not acquire unused canvas images', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas: c.canvas, device});
  const materials = [new TC.MeshBasicMaterial(), new TC.MeshPhongMaterial(), new TC.ShaderMaterial({
    vertexShader: 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'void main() { gl_FragColor = vec4(0.2, 0.6, 0.9, 1.0); }',
  })];
  const geometries = [new TC.BoxGeometry(), new TC.PlaneGeometry(1, 1, 3, 3)];
  const scene = new TC.Scene(), mesh = new TC.Mesh(geometries[0], materials[0]);
  const camera = new TC.PerspectiveCamera(50, 2, .1, 10); camera.position.z = 3;
  scene.add(mesh, new TC.AmbientLight());
  t.after(() => { renderer.dispose(); for (const value of [...materials, ...geometries]) value.dispose(); });
  await renderer.init(); renderer.render(scene, camera); await flush(renderer);
  assert.equal(c.acquired(), 1); assert.equal(device.submissions.length, 1);
  for (const change of [() => { mesh.material = materials[1]; }, () => { mesh.material = materials[2]; },
    () => { mesh.geometry = geometries[1]; }]) {
    const acquired = c.acquired(), submissions = device.submissions.length;
    change(); renderer.render(scene, camera);
    assert.equal(renderer._pending.length, 1, 'the changed source draw needs preparation');
    assert.equal(device.submissions.length, submissions);
    assert.equal(c.acquired(), acquired, 'deferred draws must leave the presented image untouched');
    await flush(renderer);
    assert.equal(device.submissions.length, submissions + 1);
    assert.equal(c.acquired(), acquired + 1, 'acquire once, when the prepared draw is submitted');
    renderer.render(scene, camera);
    assert.equal(device.submissions.length, submissions + 2, 'the warmed draw remains synchronous');
    assert.equal(c.acquired(), acquired + 2);
  }
});

const submittedSurfaceDraws = device => device.snapshots.flat().filter(draw => draw.streams.has(0));
function submittedMaterialWords(draw) {
  const {group, offsets} = draw.groups.get(0), resource = group.entries[0].resource;
  const layout = group.layout.entries[0].buffer, bytes = draw.contents.get(resource.buffer);
  const offset = (resource.offset ?? 0) + (offsets[0] ??
    (layout.type === 'read-only-storage' ? draw.args.at(-1) * layout.minBindingSize : 0));
  return new Float32Array(bytes.buffer, bytes.byteOffset + offset);
}
function submittedMaterialColor(draw) {
  return Array.from(submittedMaterialWords(draw).slice(16, 19));
}

test('WebGL keeps the accepted material and color through preparation and observes edits on reuse', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas: c.canvas, device}), gate = deferred(), started = deferred();
  const first = new TC.MeshBasicMaterial({color: 0xff0000, side: TC.FrontSide});
  const next = new TC.MeshBasicMaterial({color: 0x0000ff, side: TC.BackSide});
  const scene = new TC.Scene(), mesh = new TC.Mesh(new TC.PlaneGeometry(2, 2), first);
  const camera = new TC.PerspectiveCamera(50, 2, .1, 10); camera.position.z = 3;
  t.after(() => { gate.resolve(); renderer.dispose(); mesh.geometry.dispose(); first.dispose(); next.dispose(); });
  await renderer.compileAsync(scene, camera); scene.add(mesh);
  const createPipeline = device.createRenderPipelineAsync.bind(device);
  device.createRenderPipelineAsync = async descriptor => { started.resolve(); await gate.promise; return createPipeline(descriptor); };
  renderer.render(scene, camera); await started.promise;
  assert.equal(c.acquired(), 0); assert.equal(device.submissions.length, 0);
  mesh.material = next;
  first.color.setRGB(.25, .5, .75);
  gate.resolve(); await flush(renderer);
  const accepted = submittedSurfaceDraws(device);
  assert.equal(accepted.length, 1, 'the accepted frame completes once after its pipeline is ready');
  assert.equal(accepted[0].pipeline.primitive.cullMode, 'back', 'the accepted source material still selects the raster state');
  assert.deepEqual(submittedMaterialColor(accepted[0]), [1, 0, 0], 'the first draw predates the GUI edit');
  assert.equal(mesh.material, next, 'rendering never restores a stale selector onto the application object');
  assert.equal(c.acquired(), 1); assert.equal(renderer._deferredError, null);
  renderer.render(scene, camera); await flush(renderer);
  const draws = submittedSurfaceDraws(device);
  assert.equal(draws.length, 2); assert.equal(c.acquired(), 2);
  assert.equal(draws[1].pipeline.primitive.cullMode, 'front');
  assert.deepEqual(submittedMaterialColor(draws[1]), [0, 0, 1], 'the next accepted request sees the GUI selection');
  mesh.material = first;
  renderer.render(scene, camera); await flush(renderer);
  const reused = submittedSurfaceDraws(device);
  assert.equal(reused.length, 3); assert.equal(c.acquired(), 3);
  assert.equal(reused[2].pipeline.primitive.cullMode, 'back');
  assert.deepEqual(submittedMaterialColor(reused[2]), [.25, .5, .75], 'the edit is visible when the original material returns');
  assert.equal(renderer._deferredError, null); assert.equal(renderer._materialCaptureValues, 0);
});

test('WebGL accepted material-array slots survive in-place GUI edits during preparation', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas: c.canvas, device}), gate = deferred(), started = deferred();
  const materials = [0xff0000, 0x0000ff, 0x00ff00].map(color => new TC.MeshBasicMaterial({color}));
  const selected = materials.slice(0, 2), geometry = new TC.PlaneGeometry(2, 2);
  geometry.clearGroups(); geometry.addGroup(0, 3, 0); geometry.addGroup(3, 3, 1);
  const scene = new TC.Scene(), mesh = new TC.Mesh(geometry, selected);
  const camera = new TC.PerspectiveCamera(50, 2, .1, 10); camera.position.z = 3;
  t.after(() => { gate.resolve(); renderer.dispose(); geometry.dispose(); for (const material of materials) material.dispose(); });
  await renderer.compileAsync(scene, camera); scene.add(mesh);
  const createPipeline = device.createRenderPipelineAsync.bind(device);
  device.createRenderPipelineAsync = async descriptor => { started.resolve(); await gate.promise; return createPipeline(descriptor); };
  renderer.render(scene, camera); await started.promise;
  selected[0] = materials[2]; selected[1] = materials[0];
  gate.resolve(); await flush(renderer);
  const byGroup = draws => [...draws].sort((a, b) => a.args[2] - b.args[2]).map(submittedMaterialColor);
  assert.deepEqual(byGroup(submittedSurfaceDraws(device)), [[1, 0, 0], [0, 0, 1]]);
  assert.equal(mesh.material, selected); assert.deepEqual(selected, [materials[2], materials[0]]);
  assert.equal(c.acquired(), 1); assert.equal(renderer._deferredError, null);
  renderer.render(scene, camera); await flush(renderer);
  const draws = submittedSurfaceDraws(device);
  assert.equal(draws.length, 4); assert.equal(c.acquired(), 2);
  assert.deepEqual(byGroup(draws.slice(2)), [[0, 1, 0], [1, 0, 0]]);
  assert.equal(renderer._deferredError, null); assert.equal(renderer._materialCaptureValues, 0);
});

test('A shared material keeps render hooks on the second mesh when the first has none', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas: canvasFixture().canvas, device});
  const scene = new TC.Scene(), camera = new TC.PerspectiveCamera(50, 2, .1, 10);
  camera.position.z = 4;
  const geometry = new TC.BoxGeometry(), material = new TC.MeshBasicMaterial();
  const plain = new TC.Mesh(geometry, material), hooked = new TC.Mesh(geometry, material);
  plain.position.x = -1; hooked.position.x = 1;
  scene.add(plain, hooked);
  const calls = [];
  hooked.onBeforeRender = function () {
    assert.equal(this, hooked); calls.push('before');
    material.color.setRGB(.375, .125, .625);
  };
  hooked.onAfterRender = function () {
    assert.equal(this, hooked); calls.push('after');
    material.color.setRGB(1, 1, 1);
  };
  const hasTint = draw => {
    const layout = draw.groups.get(0).group.layout.entries[0].buffer;
    const words = submittedMaterialWords(draw).subarray(0, layout.minBindingSize / 4);
    return words.some((v, i) => v === .375 && words[i + 1] === .125 && words[i + 2] === .625);
  };
  t.after(() => { renderer.dispose(); geometry.dispose(); material.dispose(); });
  await renderer.renderAsync(scene, camera);
  assert.deepEqual(calls, ['before', 'after']);
  assert.deepEqual(submittedSurfaceDraws(device).map(hasTint), [false, true], 'only the hooked use receives its tint');
  scene.remove(plain); scene.add(plain);
  renderer.sortObjects = false;
  await renderer.renderAsync(scene, camera);
  assert.deepEqual(calls, ['before', 'after', 'before', 'after']);
  assert.deepEqual(submittedSurfaceDraws(device).map(hasTint), [false, true, true, false]);
  hooked.onBeforeRender = TC.Object3D.prototype.onBeforeRender;
  hooked.onAfterRender = TC.Object3D.prototype.onAfterRender;
  plain.onAfterRender = function () { assert.equal(this, plain); calls.push('late'); };
  await renderer.renderAsync(scene, camera);
  assert.deepEqual(calls, ['before', 'after', 'before', 'after', 'late']);
  assert.deepEqual(submittedSurfaceDraws(device).map(hasTint), [false, true, true, false, false, false]);
  plain.onAfterRender = TC.Object3D.prototype.onAfterRender;
  await renderer.renderAsync(scene, camera);
  const draws = submittedSurfaceDraws(device);
  assert.equal(draws.length, 7);
  assert.equal(draws.at(-1).args[1], 2, 'both meshes batch again once their hooks are gone');
  assert.deepEqual(calls, ['before', 'after', 'before', 'after', 'late']);
  const shader = draw => draw.pipeline.fragment.module.code;
  assert.ok(shader(draws[0]) !== shader(draws[1]), 'the two uses initially take distinct shading paths');
  assert.ok(shader(draws.at(-1)) === shader(draws[0]), 'removing callbacks restores the original shading path');
  assert.deepEqual(submittedMaterialColor(draws.at(-1)), [1, 1, 1]);
});

test('WebGL hooked draws retain original source identities and live shader uniforms across preparation', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas: c.canvas, device}), gate = deferred(), started = deferred();
  const tint = new TC.Vector3(.125, .25, .5), material = new TC.ShaderMaterial({uniforms: {tint: {value: tint}},
    vertexShader: 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform vec3 tint; void main() { gl_FragColor = vec4(tint, 1.0); }'});
  const scene = new TC.Scene(), mesh = new TC.Mesh(new TC.PlaneGeometry(2, 2), material);
  const camera = new TC.PerspectiveCamera(50, 2, .1, 10); camera.position.z = 3;
  const callbacks = [];
  mesh.onBeforeRender = function (actualRenderer, actualScene, actualCamera, geometry, selected) {
    assert.equal(this, mesh); assert.equal(actualRenderer, renderer); assert.equal(actualScene, scene);
    assert.equal(actualCamera, camera); assert.equal(geometry, mesh.geometry); assert.equal(selected, material);
    callbacks.push('before'); tint.x = .875;
  };
  mesh.onAfterRender = function () { callbacks.push('after'); };
  t.after(() => { gate.resolve(); renderer.dispose(); mesh.geometry.dispose(); material.dispose(); });
  await renderer.compileAsync(scene, camera); scene.add(mesh);
  const createPipeline = device.createRenderPipelineAsync.bind(device);
  device.createRenderPipelineAsync = async descriptor => { started.resolve(); await gate.promise; return createPipeline(descriptor); };
  renderer.render(scene, camera); await started.promise;
  assert.deepEqual(callbacks, [], 'preparation never replays draw callbacks');
  tint.set(.25, .625, .375);
  gate.resolve(); await flush(renderer);
  assert.deepEqual(callbacks, ['before', 'after']); assert.equal(c.acquired(), 1);
  const [draw] = submittedSurfaceDraws(device);
  const words = [...draw.groups.values()].flatMap(({group, offsets}) => group.layout.entries
    .filter(entry => entry.buffer?.type === 'uniform').sort((a, b) => a.binding - b.binding)
    .flatMap((entry, index) => {
      const resource = group.entries.find(binding => binding.binding === entry.binding).resource;
      const bytes = draw.contents.get(resource.buffer), offset = (resource.offset ?? 0) + (offsets[index] ?? 0);
      return Array.from(new Float32Array(bytes.buffer, bytes.byteOffset + offset, resource.size / 4));
    }));
  assert.ok(words.some((value, index) => value === .875 && words[index + 1] === .625 && words[index + 2] === .375),
    'the actual shader upload observes the same live uniform object after the draw callback');
  assert.equal(material.uniforms.tint.value, tint); assert.equal(renderer._materialCaptureValues, 0);
  assert.equal(renderer._deferredError, null);
});

test('WebGL animation preserves procedural updates across cold preparation and resumes before GPU completion', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), host = animationHost(c.canvas);
  const Renderer = createWebGLRendererClass(TC), renderer = new Renderer({canvas: c.canvas, device});
  const scene = new TC.Scene(), mesh = new TC.Mesh(new TC.BoxGeometry(), new TC.MeshPhongMaterial());
  const camera = new TC.PerspectiveCamera(50, 2, .1, 10); camera.position.z = 3;
  scene.add(mesh, new TC.AmbientLight(0xffffff));
  let releasePipeline, pipelineStarted, finishGPU;
  const gate = new Promise(resolve => { releasePipeline = resolve; });
  const started = new Promise(resolve => { pipelineStarted = resolve; });
  device.completion = new Promise(resolve => { finishGPU = resolve; });
  t.after(() => { releasePipeline(); finishGPU(); renderer.dispose(); });
  const createPipeline = device.createRenderPipelineAsync.bind(device);
  device.createRenderPipelineAsync = async descriptor => { pipelineStarted(); await gate; return createPipeline(descriptor); };
  const frames = [];
  const update = time => {
    frames.push(time); mesh.position.x = frames.length * .125;
    mesh.geometry.attributes.position.array[0] = frames.length * .25;
    mesh.geometry.attributes.position.needsUpdate = true;
    renderer.render(scene, camera);
  };
  assert.equal(renderer.setAnimationLoop(update), undefined, 'WebGL loop installation stays synchronous');
  host.step(16); await started;
  const version = mesh.geometry.attributes.position.version;
  assert.equal(renderer._pending.length, 1); assert.equal(c.acquired(), 0);
  host.step(32);
  assert.equal(host.scheduled.size, 0); assert.deepEqual(frames, [16]);
  assert.equal(mesh.position.x, .125); assert.equal(mesh.geometry.attributes.position.version, version);
  assert.equal(renderer._pending.length, 1, 'no extra mutable H2-style geometry frame was accepted');
  renderer.setAnimationLoop(update); host.step(48);
  assert.equal(host.scheduled.size, 0, 'replacement with the same function also suspends safely');
  releasePipeline(); await flush(renderer);
  assert.equal(c.acquired(), 1); assert.equal(host.scheduled.size, 1, 'one fresh RAF, with GPU execution still pending');
  host.step(64);
  assert.deepEqual(frames, [16, 64]); assert.equal(c.acquired(), 2); assert.equal(mesh.position.x, .25);
  assert.equal(device.canvasCopies.length, 0, 'GL history must not be copied upside down');
  assert.equal(device.outputPasses.length, 2, 'each accepted animation frame presents owned color once');
  const history = device.textures.find(texture => texture.label === 'f3d-canvas-preserved');
  assert.ok(history);
  for (const pass of device.outputPasses) {
    assert.equal(pass.desc.label, 'f3d-canvas-gl-rows');
    assert.deepEqual(pass.draws, [3]);
    assert.equal(pass.group.entries[0].resource.attachment, history, 'reuse bounded history storage');
    assert.match(pass.pipeline.fragment.module.code, /textureDimensions\(source\)\.y\) - 1 - i32\(position\.y\)/);
  }
  const scenePasses = device.passes.filter(pass => pass.desc.colorAttachments[0]?.view.attachment === history);
  assert.equal(scenePasses.length, 2, 'one pass per callback, without a preceding empty initialization');
  for (const {desc, draws} of scenePasses) {
    assert.ok(draws.length);
    assert.equal(desc.colorAttachments[0].loadOp, 'clear');
    assert.deepEqual(desc.colorAttachments[0].clearValue, {r: 0, g: 0, b: 0, a: 1});
    assert.equal(desc.depthStencilAttachment.depthLoadOp, 'clear');
    assert.equal(desc.depthStencilAttachment.depthClearValue, 1);
  }
  renderer.setAnimationLoop(null); assert.equal(host.scheduled.size, 0);
});

for (const abort of [false, true]) test(`queued WebGL animation presents its viewports together, last compile throws=${abort}`, async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), host = animationHost(c.canvas);
  const Renderer = createWebGLRendererClass(TC), renderer = new Renderer({canvas: c.canvas, device});
  const geometry = new TC.BoxGeometry(), materials = [new TC.MeshBasicMaterial(), new TC.MeshBasicMaterial()];
  const scenes = materials.map(material => new TC.Scene().add(new TC.Mesh(geometry, material)));
  const camera = new TC.PerspectiveCamera(50, 2, .1, 10); camera.position.z = 3;
  t.after(() => { renderer.dispose(); geometry.dispose(); materials.forEach(m => m.dispose()); });
  const acquired = [];
  materials[1].onBeforeCompile = () => {
    acquired.push(c.acquired());
    if (abort) throw new Error('last viewport failed');
  };
  renderer.autoClear = false;
  renderer.setAnimationLoop(() => {
    for (let i = 0; i < 4; i++) {
      renderer.setViewport((i % 2) * 150, (i >> 1) * 75, 150, 75);
      renderer.render(scenes[Number(i === 3)], camera);
    }
  });
  host.step(16);
  if (abort) await assert.rejects(flush(renderer), /last viewport failed/);
  else await flush(renderer);
  assert.deepEqual(acquired, [0], 'the canvas is still untouched while the final program compiles');
  const draws = device.passes.filter(p => p.desc.label === 'f3d-animation-draw' && p.draws.length);
  assert.deepEqual(draws.map(d => d.viewport.slice(0, 2)), [[0,0], [150,0], [0,75], [150,75]].slice(0, abort ? 3 : 4));
  assert.equal(c.acquired(), 1);
  assert.equal(device.outputPasses.length, 1, 'one presentation, including the issued prefix after an exception');
});

test('WebGL animation replacement, stop, disposal and failed preparation do not revive stale callbacks', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  for (const action of ['replace', 'stop', 'dispose', 'fail']) {
    const device = recordingDevice(), c = canvasFixture(), host = animationHost(c.canvas);
    const Renderer = createWebGLRendererClass(TC), renderer = new Renderer({canvas: c.canvas, device});
    const scene = new TC.Scene(); scene.add(new TC.Mesh(new TC.BoxGeometry(), new TC.MeshBasicMaterial()));
    const camera = new TC.PerspectiveCamera(50, 2, .1, 10); camera.position.z = 3;
    let releasePipeline, pipelineStarted;
    const gate = new Promise(resolve => { releasePipeline = resolve; });
    const started = new Promise(resolve => { pipelineStarted = resolve; });
    const failure = new Error('WebGL cold pipeline failed');
    const createPipeline = device.createRenderPipelineAsync.bind(device);
    device.createRenderPipelineAsync = async descriptor => {
      pipelineStarted(); await gate; if (action === 'fail') throw failure; return createPipeline(descriptor);
    };
    t.after(() => { releasePipeline(); renderer.dispose(); });
    const frames = [];
    renderer.setAnimationLoop(time => { frames.push(time); renderer.render(scene, camera); });
    host.step(16); await started; host.step(32);
    const pending = renderer._drain;
    if (action === 'replace') renderer.setAnimationLoop(time => { frames.push(time * 10); renderer.render(scene, camera); });
    if (action === 'stop') renderer.setAnimationLoop(null);
    if (action === 'dispose') renderer.dispose();
    releasePipeline(); await pending.catch(() => {});
    if (action === 'stop' || action === 'dispose') {
      assert.equal(host.scheduled.size, 0, action); assert.deepEqual(frames, [16]);
    } else if (action === 'replace') {
      assert.equal(host.scheduled.size, 1); host.step(48); assert.deepEqual(frames, [16, 480]);
    } else {
      assert.equal(host.scheduled.size, 1);
      assert.throws(() => host.step(48), /WebGL cold pipeline failed/);
      assert.equal(host.scheduled.size, 1, 'failure stays observable without silently killing the loop');
    }
    renderer.dispose(); assert.equal(host.scheduled.size, 0);
  }
});


test('source RenderTarget rendering and subsequent material sampling share owned GPU residency', async () => {
  const {renderer, acquired} = await create();
  const f = sceneFixture(), target = new T.RenderTarget(16, 8, {samples: 4});
  renderer.setRenderTarget(target);
  await renderer.compileAsync(f.scene, f.camera);
  renderer.render(f.scene, f.camera);
  assert.equal(acquired(), 0);
  const native = renderer._targets.capture(target);
  assert.equal(native.storage.rendererOptions.sampleCount, 4);
  const screen = new T.Scene();
  screen.add(new T.Mesh(new T.PlaneGeometry(2, 2), new T.MeshBasicMaterial({map: target.texture})));
  renderer.setRenderTarget(null);
  await renderer.compileAsync(screen, f.camera);
  renderer.render(screen, f.camera);
  assert.equal(acquired(), 1); assert.equal(native.copies, 1);
  const sampledView = native.view;
  renderer.setRenderTarget(target); renderer.render(f.scene, f.camera);
  renderer.setRenderTarget(null); renderer.render(screen, f.camera);
  assert.equal(native.view, sampledView); assert.equal(native.copies, 2);
  await renderer.waitForGPU(); target.dispose(); renderer.dispose();
});

for (const antialias of [false, true]) test(`canvas stencil supports native materials and independent automatic clears (MSAA ${antialias})`, async () => {
  const {renderer, device} = await create({stencil: true, antialias}), f = sceneFixture();
  Object.assign(f.material, {stencilWrite: true, stencilRef: 5, stencilZPass: T.ReplaceStencilOp});
  try {
    await renderer.compileAsync(f.scene, f.camera); renderer.setClearStencil(5);
    renderer.render(f.scene, f.camera);
    const first = privatePasses(device).at(-1);
    assert.equal(first.desc.depthStencilAttachment.view.attachment.format, 'depth24plus-stencil8');
    assert.equal(first.desc.depthStencilAttachment.view.attachment.sampleCount, antialias ? 4 : 1);
    assert.equal(first.desc.depthStencilAttachment.stencilLoadOp, 'clear');
    assert.equal(first.desc.depthStencilAttachment.stencilClearValue, 5);
    assert.equal(first.draws[0].stencilReference, 5);
    renderer.autoClearStencil = false; renderer.render(f.scene, f.camera);
    const preserved = privatePasses(device).at(-1).desc;
    assert.equal(preserved.colorAttachments[0].loadOp, 'clear');
    assert.equal(preserved.depthStencilAttachment.depthLoadOp, 'clear');
    assert.equal(preserved.depthStencilAttachment.stencilLoadOp, 'load');
    renderer.autoClear = false; renderer.autoClearStencil = true; renderer.render(f.scene, f.camera);
    const loaded = privatePasses(device).at(-1).desc;
    assert.equal(loaded.colorAttachments[0].loadOp, 'load');
    assert.equal(loaded.depthStencilAttachment.depthLoadOp, 'load');
    assert.equal(loaded.depthStencilAttachment.stencilLoadOp, 'load');
  } finally { renderer.dispose(); }
});

test('manual clear methods independently preserve color, depth and stencil', async () => {
  const {renderer, device} = await create({stencil: true}); await renderer.init();
  try {
    renderer.autoClear = false; renderer.setClearStencil(31);
    for (const [method, expected] of [['clearStencil', ['load', 'load', 'clear']],
      ['clearColor', ['clear', 'load', 'load']], ['clearDepth', ['load', 'clear', 'load']],
      ['clear', ['clear', 'clear', 'clear']], ['clearStencilAsync', ['load', 'load', 'clear']],
      ['clearColorAsync', ['clear', 'load', 'load']], ['clearDepthAsync', ['load', 'clear', 'load']],
      ['clearAsync', ['clear', 'clear', 'clear']]]) {
      await renderer[method](); await flush(renderer);
      const pass = privatePasses(device).at(-1).desc;
      assert.deepEqual([pass.colorAttachments[0].loadOp, pass.depthStencilAttachment.depthLoadOp,
        pass.depthStencilAttachment.stencilLoadOp], expected);
      if (expected[2] === 'clear') assert.equal(pass.depthStencilAttachment.stencilClearValue, 31);
    }
    renderer.clear(true, true, false); await flush(renderer);
    assert.equal(privatePasses(device).at(-1).desc.depthStencilAttachment.stencilLoadOp, 'load');
    const before = device.submissions.length; renderer.clear(false, false, false);
    assert.equal(device.submissions.length, before);
  } finally { renderer.dispose(); }
});

for (const method of ['clearStencil', 'clearStencilAsync']) test(`queued ${method} captures destination, value and masks before later calls`, async () => {
  const {renderer, device, acquired} = await create({stencil: true}); await renderer.init();
  const a = new T.RenderTarget(16, 8, {stencilBuffer: true}), b = new T.RenderTarget(16, 8, {stencilBuffer: true});
  try {
    renderer.setRenderTarget(a); renderer.setClearStencil(11); const first = renderer[method]();
    renderer.setRenderTarget(b); renderer.setClearStencil(22); const second = renderer[method]();
    renderer.setRenderTarget(null); renderer.setClearStencil(33); const third = renderer[method]();
    renderer.setClearStencil(99); await Promise.all([first, second, third]); await flush(renderer);
    const calls = privatePasses(device).map(p => p.desc);
    assert.deepEqual(calls.map(p => p.depthStencilAttachment.stencilClearValue), [11, 22, 33]);
    assert.ok(calls.every(p => p.colorAttachments[0].loadOp === 'load' && p.depthStencilAttachment.depthLoadOp === 'load'));
    assert.notEqual(calls[0].depthStencilAttachment.view.attachment, calls[1].depthStencilAttachment.view.attachment);
    assert.equal(acquired(), 1); assert.equal(renderer.getClearStencil(), 99);
  } finally { a.dispose(); b.dispose(); renderer.dispose(); }
});

test('native stencil clear covers the attachment and only the output draw is scissored', async () => {
  const {renderer, device} = await create({stencil: true}); await renderer.init();
  try {
    renderer.setScissor(4, 5, 20, 10); renderer.setScissorTest(true); renderer.setClearStencil(17);
    renderer.clearStencil(); await flush(renderer);
    const clear = privatePasses(device).at(-1);
    assert.equal(clear.scissor, undefined);
    assert.equal(clear.draws.length, 0);
    assert.equal(clear.desc.colorAttachments[0].loadOp, 'load');
    assert.equal(clear.desc.depthStencilAttachment.depthLoadOp, 'load');
    assert.equal(clear.desc.depthStencilAttachment.stencilLoadOp, 'clear');
    assert.equal(clear.desc.depthStencilAttachment.stencilClearValue, 17);
    assert.deepEqual(device.passes.at(-1).scissor, [4, 5, 20, 10]);
  } finally { renderer.dispose(); }
});

for (const antialias of [false, true]) for (const offscreen of [false, true])
  test(`WebGL locked partial stencil clears retain queued masks and buffer locks (${antialias ? 4 : 1} samples, ${offscreen ? 'target' : 'canvas'})`, async () => {
    const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
    const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC);
    const renderer = new Renderer({canvas: c.canvas, device, stencil: true, antialias});
    const target = offscreen ? new TC.WebGLRenderTarget(32, 16, {stencilBuffer: true, samples: antialias ? 4 : 0}) : null;
    try {
      await renderer.init(); renderer.setRenderTarget(target);
      const {color, depth, stencil} = getThreePassState(renderer).buffers;
      color.setMask(false); color.setLocked(true); depth.setMask(false); depth.setLocked(true);
      for (const [mask, value] of [[0x0f, 0x1b6], [0xf0, 0x23], [0x0f, 0x48]]) {
        stencil.setLocked(false); stencil.setMask(mask); stencil.setLocked(true);
        renderer.setClearStencil(value); renderer.clear();
      }
      renderer.setClearStencil(0);
      stencil.setLocked(false); stencil.setMask(0xffffffff);
      await flush(renderer);
      const clears = device.passes.filter(pass => pass.desc.label?.endsWith('/scissor-clear'));
      assert.equal(clears.length, 3);
      assert.deepEqual(clears.map(pass => pass.draws[0].pipeline.depthStencil.stencilWriteMask), [0x0f, 0xf0, 0x0f]);
      assert.deepEqual(clears.map(pass => pass.draws[0].stencilReference), [0xb6, 0x23, 0x48]);
      assert.equal(clears[0].draws[0].pipeline, clears[2].draws[0].pipeline);
      for (const pass of clears) {
        assert.equal(pass.draws[0].pipeline.multisample.count, antialias ? 4 : 1);
        assert.equal(pass.draws[0].pipeline.fragment.targets[0].writeMask, 0);
        assert.equal(pass.draws[0].pipeline.depthStencil.depthWriteEnabled, false);
        assert.equal(pass.desc.colorAttachments[0].loadOp, 'load');
        assert.equal(pass.desc.depthStencilAttachment.depthLoadOp, 'load');
        assert.equal(pass.desc.depthStencilAttachment.stencilLoadOp, 'load');
      }
      renderer.clearStencil(); await flush(renderer);
      assert.equal(device.passes.at(-1).desc.depthStencilAttachment.stencilLoadOp, 'clear', 'unlocking restores an ordinary full clear');
      assert.equal(device.passes.filter(pass => pass.desc.label?.endsWith('/scissor-clear')).length, 3);
      await renderer.waitForGPU();
    } finally { target?.dispose(); renderer.dispose(); }
  });

test('stencil clear values preserve public state and ignore dormant attachment controls', async () => {
  const {renderer, device} = await create({stencil: true}); await renderer.init();
  try {
    renderer.setClearStencil(300); await renderer.clearStencilAsync();
    assert.equal(privatePasses(device).at(-1).desc.depthStencilAttachment.stencilClearValue, 44);
    assert.equal(renderer.getClearStencil(), 300);
    renderer.setClearStencil(-1); const effects = device.submissions.length;
    assert.throws(() => renderer.clearStencil(), {code: 'F3D_RENDERER_MATERIAL'});
    assert.equal(device.submissions.length, effects);
    const target = new T.RenderTarget(8, 8);
    renderer.setRenderTarget(target); renderer.clearStencil();
    assert.equal(device.submissions.length, effects, 'a target without stencil has no stencil clear');
    renderer.clearDepth(); await flush(renderer);
    assert.equal(device.passes.at(-1).desc.depthStencilAttachment.stencilLoadOp, undefined);
    target.dispose();
  } finally { renderer.dispose(); }
});

test('clear initialization and asynchronous stencil completion follow the source API', async () => {
  const {renderer, device} = await create({stencil: true});
  try {
    assert.throws(() => renderer.clearStencil(), /clear\(\) called before the backend is initialized/);
    await assert.rejects(renderer.clearStencilAsync(), /clear\(\) called before the backend is initialized/);
    await renderer.clearAsync(false, false, true);
    assert.equal(privatePasses(device).at(-1).desc.depthStencilAttachment.stencilLoadOp, 'clear');
    assert.equal(renderer._drain, null, 'the async clear resolves after its deferred submission');
    renderer.setClearStencil(12); await renderer.clearStencilAsync();
    assert.equal(privatePasses(device).at(-1).desc.depthStencilAttachment.stencilClearValue, 12);
  } finally { renderer.dispose(); }
});

test('an asynchronous clear reports a preceding deferred failure before claiming success', async () => {
  const {renderer, device} = await create({stencil: true}); await renderer.init();
  try {
    const f = sceneFixture();
    const originalCreatePipelineAsync = device.createRenderPipelineAsync;
    let failOnce = true;
    device.createRenderPipelineAsync = desc => {
      if (failOnce) { failOnce = false; return Promise.reject(new Error('Simulated deferred pipeline preparation failure')); }
      return originalCreatePipelineAsync(desc);
    };
    renderer.render(f.scene, f.camera); await flush(renderer).catch(() => {});
    const submissions = device.submissions.length;
    await assert.rejects(renderer.clearStencilAsync(), /Simulated deferred pipeline preparation failure/);
    assert.equal(device.submissions.length, submissions);
    renderer.setClearStencil(19); await renderer.clearStencilAsync();
    assert.equal(privatePasses(device).at(-1).desc.depthStencilAttachment.stencilClearValue, 19);
  } finally { renderer.dispose(); }
});

test('waitForGPU captures owner high-water marks synchronously so pipelined frames do not stall earlier credits', async () => {
  const {renderer} = await create();
  await renderer.init();
  try {
    const f0 = deferred(), f1 = deferred();
    let current = f0.promise;
    let calls = 0;
    const origTargets = renderer._targets;
    renderer._targets = {whenIdle() { calls++; return current; }};
    try {
      const wait0 = renderer.waitForGPU();
      assert.equal(calls, 1, 'owner.whenIdle() is captured synchronously at waitForGPU() entry');
      // Simulate Frame 1 updating completion synchronously before any microtask runs.
      current = f1.promise;
      const wait1 = renderer.waitForGPU();
      assert.equal(calls, 2);
      let resolved0 = false, resolved1 = false;
      wait0.then(() => { resolved0 = true; });
      wait1.then(() => { resolved1 = true; });
      f0.resolve();
      await hostTurn();
      assert.equal(resolved0, true, 'Frame 0 credit resolves without waiting for Frame 1');
      assert.equal(resolved1, false, 'Frame 1 credit remains pending until Frame 1 settles');
      f1.resolve();
      await wait1;
      assert.equal(resolved1, true);
      // Synchronous throw from owner.whenIdle() still becomes an observed rejection.
      renderer._targets = {whenIdle() { throw new Error('sync owner failure'); }};
      await assert.rejects(() => renderer.waitForGPU(), /sync owner failure/);
    } finally { renderer._targets = origTargets; }
  } finally { renderer.dispose(); }
});

test('WebGL sampler variants share the source upload version but keep separate pixels', async t => {
  const GL = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const Renderer = createWebGLRendererClass(GL, {visualPreset: 'parity'});
  const device = recordingDevice(), renderer = new Renderer({canvas: canvasFixture().canvas, device});
  const a = new GL.DataTexture(Uint8Array.of(181, 2, 33, 255), 1, 1);
  a.needsUpdate = true;
  const b = a.clone();
  b.wrapS = GL.RepeatWrapping; b.needsUpdate = true;
  const scene = new GL.Scene(), camera = new GL.OrthographicCamera(-1, 1, 1, -1, 0, 2);
  camera.position.z = 1;
  const mesh = new GL.Mesh(new GL.PlaneGeometry(2, 2), new GL.MeshBasicMaterial({map: a}));
  scene.add(mesh);
  t.after(() => { a.dispose(); b.dispose(); mesh.geometry.dispose(); mesh.material.dispose(); renderer.dispose(); });
  const events = [], writes = [];
  device.queue.writeTexture = ({texture}, bytes) => {
    if (texture.label === 'f3d-three-textures') writes.push([texture, bytes[0]]);
  };
  a.onUpdate = b.onUpdate = texture => events.push(texture === a ? 'A' : 'B');
  const draw = map => { mesh.material.map = map; renderer.render(scene, camera); };
  draw(a); draw(b);
  a.image.data[0] = 33;
  a.needsUpdate = b.needsUpdate = true;
  draw(a); draw(b);
  assert.deepEqual(events, ['A', 'B', 'A']);
  await renderer.waitForGPU();
  const [[first], [second]] = writes;
  assert.notEqual(first, second);
  assert.deepEqual(writes, [[first, 181], [second, 181], [first, 33]]);
  a.image.data[0] = 60;
  a.needsUpdate = b.needsUpdate = true;
  draw(b); draw(a);
  await renderer.waitForGPU();
  assert.deepEqual(events, ['A', 'B', 'A', 'B']);
  assert.deepEqual(writes.slice(3), [[second, 60]]);
});

test('WebGL counts sampled images before upload callbacks and releases the last alias even with queued draws', async t => {
  const GL = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const Renderer = createWebGLRendererClass(GL, {visualPreset: 'parity'});
  const renderer = new Renderer({canvas: canvasFixture().canvas, device: recordingDevice()});
  const scene = new GL.Scene(), camera = new GL.OrthographicCamera(-1, 1, 1, -1, 0, 2);
  camera.position.z = 1;
  const map = new GL.DataTexture(Uint8Array.of(79, 82, 88, 255), 1, 1);
  const material = new GL.MeshBasicMaterial({map}), mesh = new GL.Mesh(new GL.PlaneGeometry(2, 2), material);
  scene.add(mesh);
  t.after(() => { map.dispose(); mesh.geometry.dispose(); material.dispose(); renderer.dispose(); });
  const {memory} = renderer.info, events = [];
  map.needsUpdate = true;
  map.onUpdate = () => events.push(memory.textures);
  const draw = () => { renderer.render(scene, camera); return memory.textures; };
  mesh.visible = false;
  assert.equal(draw(), 0);
  mesh.visible = true;
  assert.equal(draw(), 1);
  assert.equal(draw(), 1);
  const alias = material.map = map.clone();
  t.after(() => alias.dispose());
  alias.onUpdate = map.onUpdate;
  assert.equal(draw(), 1);
  alias.wrapS = GL.RepeatWrapping;
  assert.equal(draw(), 1, 'a sampler edit needs a new upload request');
  alias.needsUpdate = true;
  assert.equal(draw(), 2);
  assert.deepEqual(events, [1, 1, 2]);
  map.dispose();
  assert.equal(memory.textures, 1);
  await renderer.waitForGPU();
  assert.equal(memory.textures, 1);
  material.map = map;
  assert.equal(draw(), 2);
  await renderer.waitForGPU();
  assert.equal(memory.textures, 2);
  alias.dispose(); map.dispose();
  assert.equal(memory.textures, 0);
});

test('WebGL shares marked map pixels across scenes and targets until disposal, independently per renderer', async t => {
  const GL = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const Renderer = createWebGLRendererClass(GL), device = recordingDevice(), writes = [];
  device.queue.writeTexture = ({texture}, bytes) => {
    if (texture.label === 'f3d-three-textures') writes.push([texture, ...bytes]);
  };
  const renderer = new Renderer({canvas: canvasFixture().canvas, device});
  const other = new Renderer({canvas: canvasFixture().canvas, device});
  const data = Uint8Array.of(32, 54, 213, 255), map = new GL.DataTexture(data, 1, 1);
  const camera = new GL.OrthographicCamera(-1, 1, 1, -1, 0, 2);
  const a = new GL.WebGLRenderTarget(2, 2, {depthBuffer: false}), b = a.clone();
  const material = new GL.MeshBasicMaterial({map}), geometry = new GL.PlaneGeometry(2, 2);
  const first = new GL.Scene(), second = new GL.Scene();
  first.add(new GL.Mesh(geometry, material)); second.add(new GL.Mesh(geometry, material));
  t.after(() => {
    map.dispose(); a.dispose(); b.dispose(); material.dispose(); geometry.dispose();
    renderer.dispose(); other.dispose();
  });
  camera.position.z = 1;
  map.needsUpdate = true;
  const draw = async (scene, target, r = renderer) => {
    r.setRenderTarget(target); r.render(scene, camera); await r.waitForGPU();
  };
  await draw(first, a);
  data[0] = 191;
  await draw(second, a); await draw(second, b);
  assert.deepEqual(writes.map(w => w.slice(1)), [[32, 54, 213, 255]]);
  assert.equal(renderer.info.memory.textures, 3);
  await draw(first, null, other);
  assert.equal(other.info.memory.textures, 1);
  assert.notEqual(writes[0][0], writes[1][0]);
  map.needsUpdate = true;
  await draw(second, b);
  data[1] = 231;
  await draw(first, a);
  material.map = null; material.needsUpdate = true;
  await draw(first, a); await draw(second, a); await draw(second, b);
  material.map = map; material.needsUpdate = true;
  await draw(first, a);
  assert.equal(writes.length, 3);
  assert.equal(writes[0][0], writes[2][0]);
  assert.deepEqual(writes[2].slice(1), [191, 54, 213, 255]);
  map.dispose();
  assert.equal(renderer.info.memory.textures, 2);
  assert.equal(other.info.memory.textures, 0);
  assert.ok(writes.every(([texture]) => texture.destroyed));
  await draw(first, a);
  assert.deepEqual(writes[3].slice(1), [191, 231, 213, 255]);
  assert.equal(renderer.info.memory.textures, 3);
  // Aliases sharing a WebGL upload key own one image until the final
  // release. Changing a sampler and requesting it splits the storage.
  const alias = material.map = map.clone();
  await draw(second, b);
  assert.equal(renderer.info.memory.textures, 3);
  alias.wrapS = GL.RepeatWrapping; alias.needsUpdate = true;
  await draw(second, b);
  assert.equal(renderer.info.memory.textures, 4);
  map.dispose();
  assert.equal(renderer.info.memory.textures, 3);
  alias.dispose();
  assert.equal(renderer.info.memory.textures, 2);
});

for(const [webgl,studio] of [[true,true],[false,true],[true,false]])
test(`${studio?'Studio':'Parity'} keeps queued ${webgl?'WebGL':'WebGPU'} texture lifetimes separate when dispose precedes upload`,async t=>{
  const TC=webgl?await import(pathToFileURL(path.join(root,'build/three.module.js'))):T;
  const Renderer=(webgl?createWebGLRendererClass:createWebGPURendererClass)(TC,studio?{visualPreset:'studio',forwardStudio:true}:{});
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  t.after(()=>renderer.dispose());
  const camera=new TC.PerspectiveCamera(50,1,.1,20),scene=new TC.Scene();
  camera.position.z=2;
  const data=Uint8Array.of(255,0,0,255),map=new TC.DataTexture(data,1,1);
  scene.add(new TC.Mesh(new TC.PlaneGeometry(3,3),new TC.MeshBasicMaterial({map})));
  const writes=[];
  device.queue.writeTexture=({texture,origin},bytes)=>{
    if(texture.label==='f3d-three-textures')writes.push({texture,origin,rgba:[...bytes]});
  };
  await renderer.init();
  if(webgl)map.addUpdateRange(0,4);
  map.needsUpdate=true;
  const draw=()=>renderer.render(scene,camera);
  draw();draw();
  data.set([0,255,0,255]);map.dispose();draw();
  data.set([0,0,255,255]);map.dispose();draw();draw();
  assert.equal(renderer._dataMapBytes,12);
  await renderer.waitForGPU();
  assert.equal(renderer._dataMapBytes,0);
  assert.equal(map.version,1);
  assert.deepEqual(writes.map(w=>w.rgba),[[255,0,0,255],[0,255,0,255],[0,0,255,255]]);
  assert.deepEqual(writes.map(w=>w.origin),[webgl?[0,0,0]:undefined,undefined,undefined]);
  assert.equal(map.updateRanges.length,0);
  assert.deepEqual(writes.map(w=>w.texture.destroyed),[true,true,false]);
  map.dispose();assert.equal(writes[2].texture.destroyed,true);
  data.fill(255);draw();await renderer.waitForGPU();
  assert.deepEqual(writes[3].rgba,[255,255,255,255]);
  map.dispose();draw();map.dispose();draw();
  assert.equal(renderer._dataMapBytes,8);
  await renderer.dispose();
  await hostTurn();
  assert.equal(renderer._dataMapBytes,0);
  assert.equal(map._listeners.dispose.length,0);
});

test('WebGL geometry memory follows projection and disposal across queued scenes and targets', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const Renderer = createWebGLRendererClass(TC), device = recordingDevice();
  const r = new Renderer({canvas: canvasFixture().canvas, device}), memory = r.info.memory;
  t.after(() => r.dispose());
  const camera = new TC.PerspectiveCamera(60, 1, .1, 10), first = new TC.Scene(), second = new TC.Scene();
  camera.position.z = 3;
  const a = new TC.BoxGeometry(), b = new TC.PlaneGeometry(), mat = new TC.MeshBasicMaterial();
  const mesh = new TC.Mesh(b, mat.clone());
  first.add(new TC.Mesh(a, mat), new TC.Mesh(a, mat));
  second.add(mesh);
  r.render(first, camera);
  assert.equal(memory.geometries, 1, 'a shared source is live as soon as render returns');
  const target = new TC.WebGLRenderTarget(8, 8);
  r.setRenderTarget(target);
  r.render(second, camera);
  assert.equal(memory.geometries, 2);
  a.dispose(); a.dispose();
  assert.equal(memory.geometries, 1);
  await r.waitForGPU();
  assert.equal(memory.geometries, 1, 'retiring a private snapshot does not republish its source');
  r.render(first, camera);
  await r.waitForGPU();
  assert.equal(memory.geometries, 2, 'reuse starts a fresh residency');
  r.setRenderTarget(null); target.dispose();
  const other = new Renderer({canvas: canvasFixture().canvas, device});
  t.after(() => other.dispose());
  other.render(first, camera);
  await other.waitForGPU();
  assert.equal(other.info.memory.geometries, 1);
  a.dispose();
  assert.deepEqual([memory.geometries, other.info.memory.geometries], [1, 0]);
  b.dispose();
  assert.equal(memory.geometries, 0);
});

test('WebGL geometry memory includes the shared sprite quad on mixed and sprite-only draws', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const Renderer = createWebGLRendererClass(TC);
  const r = new Renderer({canvas: canvasFixture().canvas, device: recordingDevice()});
  t.after(() => r.dispose());
  const camera = new TC.PerspectiveCamera(60, 1, .1, 10), scene = new TC.Scene();
  camera.position.z = 3;
  const mesh = new TC.Mesh(new TC.PlaneGeometry(), new TC.MeshBasicMaterial());
  const sprite = new TC.Sprite();
  scene.add(mesh, sprite, new TC.Sprite());
  r.render(scene, camera);
  const accepted = r.info.memory.geometries;
  const quad = r._pending[0].materialFrame.instanceFrame.objects.get(sprite);
  sprite.center.set(0, .75);
  await r.waitForGPU();
  assert.deepEqual([accepted, r.info.memory.geometries], [2, 2]);
  assert.deepEqual(quad.center.toArray(), [.5, .5]);
  assert.deepEqual(sprite.center.toArray(), [0, .75]);
  scene.remove(mesh);
  mesh.geometry.dispose(); sprite.geometry.dispose();
  r.render(scene, camera);
  const reused = r.info.memory.geometries;
  await r.waitForGPU();
  assert.deepEqual([reused, r.info.memory.geometries], [1, 1]);
});

test('WebGL geometry memory counts projected inputs before material visibility and draw callbacks', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const r = new (createWebGLRendererClass(TC))({canvas: canvasFixture().canvas, device: recordingDevice()});
  t.after(() => r.dispose());
  const camera = new TC.PerspectiveCamera(60, 1, .1, 10), scene = new TC.Scene();
  camera.position.z = 3;
  const [shown, hidden, culled, masked, unpainted] = Array.from({length: 5}, () =>
    new TC.Mesh(new TC.PlaneGeometry(), new TC.MeshBasicMaterial()));
  hidden.visible = false;
  culled.position.x = 20;
  masked.layers.set(1);
  unpainted.material.visible = false;
  const observed = [];
  shown.onBeforeRender = renderer => observed.push(renderer.info.memory.geometries);
  scene.add(shown, hidden, culled, masked, unpainted);
  await r.init();
  await r.compileAsync(scene, camera);
  assert.equal(r.info.memory.geometries, 0, 'compile does not project');
  r.render(scene, camera);
  await r.waitForGPU();
  assert.deepEqual(observed, [2]);
  culled.position.x = 0;
  r.render(scene, camera);
  await r.waitForGPU();
  assert.deepEqual(observed, [2, 3]);
  unpainted.geometry.dispose();
  assert.equal(r.info.memory.geometries, 2);
});

for(const [webgl,studio] of [[true,true],[false,true],[true,false]])
test(`${studio?'Studio':'Parity'} shares published ${webgl?'WebGL':'WebGPU'} pixels with queued UVs after buffer transfer`,async t=>{
  const TC=webgl?await import(pathToFileURL(path.join(root,'build/three.module.js'))):T;
  const Renderer=(webgl?createWebGLRendererClass:createWebGPURendererClass)(TC,studio?{visualPreset:'studio',forwardStudio:true}:{});
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  t.after(()=>renderer.dispose());
  const camera=new TC.PerspectiveCamera(50,1,.1,20),scene=new TC.Scene();
  camera.position.z=2;
  const pixels=Uint8Array.of(255,0,0,255,0,255,0,255),map=new TC.DataTexture(pixels,2,1);
  map.needsUpdate=true;
  scene.add(new TC.Mesh(new TC.PlaneGeometry(3,3),new TC.MeshBasicMaterial({map})));
  const writes=[];
  device.queue.writeTexture=({texture,origin},bytes,layout,size)=>{
    if(texture.label==='f3d-three-textures')writes.push({texture,origin,width:size[0],rgba:[...bytes]});
  };
  await renderer.init();
  const draw=u=>{map.offset.x=u;renderer.render(scene,camera);};
  draw(.25);await renderer.waitForGPU();
  renderer.render(new TC.Scene(),camera);
  map.addUpdateRange(0,4);draw(.75);
  assert.equal(renderer._dataMapBytes,0);
  structuredClone(pixels.buffer,{transfer:[pixels.buffer]});
  draw(.25);map.offset.x=.75;
  await renderer.waitForGPU();
  assert.equal(map.matrix.elements[6],.25);
  assert.equal(writes.length,1);
  // Replacing the CPU Source alone does not request a new upload.
  const original=map.source;
  map.source=new TC.TextureSource({data:new Uint8Array(8),width:2,height:1});
  renderer.render(new TC.Scene(),camera);draw(.75);
  assert.equal(renderer._dataMapBytes,0);
  assert.equal(renderer._pendingDataMaps.get(map).source,original);
  map.image.data=Uint8Array.of(0,0,255,255,255,255,255,255);
  map.needsUpdate=true;draw(.25);
  assert.equal(renderer._dataMapBytes,8);
  map.dispose();map.image.data.fill(127);draw(.25);
  assert.equal(renderer._dataMapBytes,16);
  await renderer.waitForGPU();
  assert.equal(renderer._dataMapBytes,0);
  assert.deepEqual(writes.map(w=>w.width),[2,webgl?1:2,2]);
  assert.deepEqual(writes[1].rgba.slice(0,4),[0,0,255,255]);
  assert.notEqual(writes[0].texture,writes[1].texture);
  assert.equal(writes[0].texture.destroyed,true);
  assert.notEqual(writes[2].texture,writes[0].texture);
  assert.equal(map.updateRanges.length,webgl?0:1);
});

test('WebGL DataTexture upload is not replayed after a callback throws or a second material shares its storage', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const Renderer = createWebGLRendererClass(TC, {visualPreset: 'parity'});
  const device = recordingDevice(), renderer = new Renderer({canvas: canvasFixture().canvas, device});
  const camera = new TC.PerspectiveCamera(50, 1, .1, 20), scene = new TC.Scene();
  camera.position.z = 2;
  const pixels = Uint8Array.of(13, 57, 32, 255), map = new TC.DataTexture(pixels, 1, 1);
  map.needsUpdate = true;
  const mesh = new TC.Mesh(new TC.PlaneGeometry(), new TC.MeshBasicMaterial({map}));
  scene.add(mesh);
  t.after(() => { renderer.dispose(); mesh.geometry.dispose(); mesh.material.dispose(); map.dispose(); });
  const stop = new Error('after upload'), events = [], writes = [];
  device.queue.writeTexture = ({texture}, bytes) => {
    if (texture.label === 'f3d-three-textures') writes.push([...bytes].slice(0, 4));
  };
  map.onUpdate = () => { events.push('original'); pixels.fill(0); if (events.length === 1) throw stop; };
  const draw = () => renderer.render(scene, camera);
  assert.throws(draw, error => error === stop);
  assert.equal(renderer.info.render.calls, 0);
  draw();
  await renderer.waitForGPU();
  assert.deepEqual(events, ['original']);
  assert.deepEqual(writes, [[13, 57, 32, 255]]);
  const other = map.clone(), material = new TC.MeshBasicMaterial({map: other});
  t.after(() => { material.dispose(); other.dispose(); });
  other.onUpdate = () => events.push('peer');
  const pair = new TC.Scene();
  pair.add(mesh, new TC.Mesh(mesh.geometry, material));
  pixels.set([0, 80, 90, 255]); map.needsUpdate = true;
  renderer.render(pair, camera);
  assert.deepEqual(events, ['original', 'original']);
  await renderer.waitForGPU();
  assert.deepEqual(writes[1], [0, 80, 90, 255]);
  assert.equal(renderer._dataMapBytes, 0);
  const rejected = new TC.Scene();
  rejected.add(mesh);
  map.dispose();
  map.onUpdate = () => { throw stop; };
  map.wrapS = TC.RepeatWrapping;
  map.needsUpdate = true;
  assert.throws(() => renderer.render(rejected, camera), error => error === stop);
  assert.equal(renderer._dataMapBytes, 4);
  map.dispose();
  assert.equal(renderer._dataMapBytes, 0);
  assert.equal(renderer._pendingDataMaps.has(map), false);
});

test('WebGL retry keeps the color upload that preceded a throwing alpha map callback', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const Renderer = createWebGLRendererClass(TC, {visualPreset: 'parity'});
  const device = recordingDevice(), renderer = new Renderer({canvas: canvasFixture().canvas, device});
  const camera = new TC.PerspectiveCamera(50, 1, .1, 20), scene = new TC.Scene();
  camera.position.z = 2;
  const map = new TC.DataTexture(Uint8Array.of(79, 82, 88, 255), 1, 1);
  const alphaMap = new TC.DataTexture(Uint8Array.of(0, 255, 0, 255), 1, 1);
  const mesh = new TC.Mesh(new TC.PlaneGeometry(), new TC.MeshBasicMaterial({map, alphaMap}));
  scene.add(mesh);
  t.after(() => { renderer.dispose(); mesh.geometry.dispose(); mesh.material.dispose(); map.dispose(); alphaMap.dispose(); });
  const stop = new Error('alpha map uploaded'), events = [], writes = [];
  device.queue.writeTexture = ({texture}, bytes) => {
    if (texture.label === 'f3d-three-textures') writes.push([...bytes].slice(0, 4));
  };
  map.needsUpdate = alphaMap.needsUpdate = true;
  map.onUpdate = () => { events.push('color'); map.image.data.fill(0); };
  alphaMap.onUpdate = () => { events.push('alpha'); alphaMap.image.data.fill(0); throw stop; };
  const draw = () => renderer.render(scene, camera);
  assert.throws(draw, error => error === stop);
  assert.deepEqual(events, ['color', 'alpha']);
  assert.equal(renderer._dataMapBytes, 8);
  draw();
  await renderer.waitForGPU();
  assert.deepEqual(events, ['color', 'alpha']);
  assert.deepEqual(writes, [[79, 82, 88, 255], [0, 255, 0, 255]]);
  assert.equal(renderer._dataMapBytes, 0);
  map.image.data.set([19, 43, 11, 255]);
  map.needsUpdate = true;
  draw();
  await renderer.waitForGPU();
  assert.deepEqual(events, ['color', 'alpha', 'color']);
  assert.deepEqual(writes[2], [19, 43, 11, 255]);
});

test('WebGL DataTexture upload callbacks observe accepted bytes, versions and shared source residency', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const Renderer = createWebGLRendererClass(TC, {visualPreset: 'parity'});
  const device = recordingDevice(), renderer = new Renderer({canvas: canvasFixture().canvas, device});
  const camera = new TC.PerspectiveCamera(50, 1, .1, 20), scene = new TC.Scene();
  camera.position.z = 2;
  const data = Uint8Array.of(255, 0, 0, 255), map = new TC.DataTexture(data, 1, 1);
  const mesh = new TC.Mesh(new TC.PlaneGeometry(), new TC.MeshBasicMaterial({map}));
  scene.add(mesh);
  t.after(() => { renderer.dispose(); mesh.geometry.dispose(); mesh.material.dispose(); map.dispose(); });
  const events = [], writes = [];
  device.queue.writeTexture = ({texture}, bytes) => {
    if (texture.label === 'f3d-three-textures') writes.push([...bytes].slice(0, 4));
  };
  map.needsUpdate = true;
  let nextRange;
  function update(texture) {
    assert.equal(this, texture);
    events.push([texture === map, texture.version, texture.updateRanges.length, renderer.info.render.frame]);
    if (texture.version === 2 && nextRange) texture.updateRanges.push(nextRange);
    data.fill(0);
  }
  map.onUpdate = update;
  const draw = () => renderer.render(scene, camera);
  mesh.visible = false; draw();
  assert.deepEqual(events, []);
  mesh.visible = true; draw(); draw();
  assert.deepEqual(events, [[true, 1, 0, 2]]);
  data.set([0, 255, 0, 255]); map.addUpdateRange(0, 4); map.needsUpdate = true;
  nextRange = map.updateRanges[0];
  draw();
  assert.deepEqual(events[1], [true, 2, 0, 4]);
  await renderer.waitForGPU();
  assert.deepEqual(writes, [[255, 0, 0, 255], [0, 255, 0, 255]]);
  assert.equal(map.updateRanges[0], nextRange);
  data.set([0, 0, 255, 255]); map.needsUpdate = true; draw();
  assert.deepEqual(events[2], [true, 3, 0, 5]);
  await renderer.waitForGPU();
  const peer = map.clone(); peer.onUpdate = update;
  t.after(() => peer.dispose());
  data.set([0, 31, 255, 255]); mesh.material.map = peer; draw();
  assert.deepEqual(events[3], [false, 1, 0, 6]);
  map.dispose(); mesh.material.map = map; draw();
  await renderer.waitForGPU();
  assert.equal(events.length, 4, 'a live clone already published this source');
  map.dispose(); peer.dispose();
  data.set([253, 40, 30, 255]); draw();
  assert.deepEqual(events[4], [true, 3, 0, 8]);
  await renderer.waitForGPU();
  assert.deepEqual(writes.slice(2), [[0, 0, 255, 255], [0, 31, 255, 255], [253, 40, 30, 255]]);
  assert.equal(renderer._dataMapBytes, 0);
});

for(const webgl of [true,false])
test(`Studio retains published ${webgl?'WebGL':'WebGPU'} pixels across a room pipeline change`,async t=>{
  const TC=webgl?await import(pathToFileURL(path.join(root,'build/three.module.js'))):T;
  const Renderer=(webgl?createWebGLRendererClass:createWebGPURendererClass)(TC,{visualPreset:'studio',forwardStudio:true});
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  t.after(()=>renderer.dispose());
  device.createComputePipeline=desc=>({...desc,getBindGroupLayout:()=>({})});
  const writes=[];
  device.queue.writeTexture=({texture},bytes)=>{
    if(texture.label==='f3d-three-textures')writes.push({texture,rgba:[...bytes]});
  };
  const camera=new TC.PerspectiveCamera(50,1,.1,20),scene=new TC.Scene();
  camera.position.z=2;
  const data=Uint8Array.of(255,0,0,255),map=new TC.DataTexture(data,1,1);
  map.needsUpdate=true;
  const wall=new TC.Mesh(new TC.PlaneGeometry(3,3),new TC.MeshBasicMaterial({map}));
  const ceiling=new TC.Mesh(wall.geometry,new TC.MeshStandardMaterial());
  scene.add(wall);
  const compile=async root=>{
    await renderer.compileAsync(root,camera);
    return renderer._dispatcher.entry(root);
  };
  await renderer.init();
  const open=await compile(scene);
  data.set([0,0,255,255]);
  scene.add(ceiling);
  const invalid=ceiling.material.map=new TC.DataTexture(new Uint8Array(3),1,1);
  invalid.needsUpdate=true;
  await assert.rejects(compile(scene),{code:'THREE_TEXTURE_STORAGE'});
  assert.equal(renderer._dispatcher.entry(scene),open);
  assert.equal(writes[0].texture.destroyed,false);
  ceiling.material.map=null;
  const room=await compile(scene);
  assert.ok(room.room && open.bridge.disposed);
  assert.equal((await compile(scene)).bridge,room.bridge);
  scene.remove(ceiling);
  assert.ok(!(await compile(scene)).room && room.bridge.disposed);
  assert.deepEqual(writes.map(w=>w.rgba),[[255,0,0,255]]);
  assert.equal(writes[0].texture.destroyed,false);
  map.needsUpdate=true;
  await compile(scene);
  assert.deepEqual(writes[1].rgba,[0,0,255,255]);
  assert.equal(writes[0].texture,writes[1].texture);
  map.dispose();
  assert.equal(writes[0].texture.destroyed,true);
  await compile(scene);
  assert.notEqual(writes[2].texture,writes[0].texture);
  const other=new TC.Scene();
  other.add(wall.clone());
  data.set([0,255,0,255]); // No new version for the first renderer.
  const alternate=await compile(other);
  assert.equal(writes.length,3);
  assert.equal(alternate.textureState.owner.nativeTexture(map),writes[2].texture);
  renderer._dispatcher.retire(other);
  assert.equal(writes[2].texture.destroyed,false);
  // Even on one device, a separate renderer needs its own first upload.
  const second=new Renderer({canvas:canvasFixture().canvas,device});
  t.after(()=>second.dispose());
  await second.init();
  await second.compileAsync(other,camera);
  assert.equal(writes.length,4);
  assert.deepEqual(writes[3].rgba,[0,255,0,255]);
  assert.notEqual(writes[3].texture,writes[2].texture);
  await second.dispose();
  assert.equal(writes[3].texture.destroyed,true);
  assert.equal(writes[2].texture.destroyed,false);
  await renderer.dispose();
  assert.equal(writes[2].texture.destroyed,true);
});

for(const webgl of [true,false])
test(`Studio keeps the other scene's ${webgl?'WebGL':'WebGPU'} normal binding until that scene retires`,async t=>{
  const TC=webgl?await import(pathToFileURL(path.join(root,'build/three.module.js'))):T;
  const Renderer=(webgl?createWebGLRendererClass:createWebGPURendererClass)(TC,{visualPreset:'studio',forwardStudio:true});
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  t.after(()=>renderer.dispose());
  const camera=new TC.PerspectiveCamera(50,1,.1,20),a=new TC.Scene(),b=new TC.Scene();
  camera.position.z=2;
  const maps=[a,b].map(scene=>{
    const normalMap=new TC.DataTexture(Uint8Array.of(128,128),1,1,TC.RGFormat);
    normalMap.needsUpdate=true;
    scene.add(new TC.Mesh(new TC.PlaneGeometry(3,3),new TC.MeshPhongMaterial({normalMap})));
    return normalMap;
  });
  await renderer.init();
  await renderer.compileAsync(a,camera);
  const owner=renderer._dispatcher.entry(a).textureState.owner,first=owner.nativeTexture(maps[0]);
  await renderer.compileAsync(b,camera);
  const second=owner.nativeTexture(maps[1]);
  await renderer.compileAsync(a,camera);
  assert.equal(owner.diagnostics.uploads,2);
  assert.equal(owner.nativeTexture(maps[0]),first);
  assert.equal(second.destroyed,false);
  renderer._dispatcher.retire(b);
  assert.equal(second.destroyed,true);
  assert.equal(first.destroyed,false);
  renderer._dispatcher.retire(a);
  assert.equal(first.destroyed,true);
});

for(const webgl of [true,false])
test(`Studio switches ${webgl?'WebGL':'WebGPU'} panels without republishing CPU edits or losing cloned storage`,async t=>{
  const TC=webgl?await import(pathToFileURL(path.join(root,'build/three.module.js'))):T;
  const Renderer=(webgl?createWebGLRendererClass:createWebGPURendererClass)(TC,{
    visualPreset:'studio',forwardStudio:true,scene:{texture:{maxTextures:2,maxTextureBytes:16}},
  });
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  t.after(()=>renderer.dispose());
  const writes=[];
  device.queue.writeTexture=({texture},bytes)=>{
    if(texture.label==='f3d-three-textures')writes.push({texture,rgba:[...bytes]});
  };
  const camera=new TC.PerspectiveCamera(50,1,.1,20),scene=new TC.Scene();
  camera.position.z=2;
  const red=[255,0,0,255],green=[0,255,0,255],blue=[0,0,255,255];
  const data=Uint8Array.of(...red,...green),map=new TC.DataTexture(data,2,1);
  map.needsUpdate=true;
  const clone=map.clone(),material=new TC.MeshBasicMaterial({map});
  scene.add(new TC.Mesh(new TC.PlaneGeometry(3,3),material));
  await renderer.init();
  const prepare=tex=>{material.map=tex;return renderer.compileAsync(scene,camera);};
  const pixels=tex=>renderer._roomMaps.get(tex).pixels;
  const first=tex=>[...pixels(tex).slice(0,4)];
  await prepare(map);
  const original=pixels(map);
  await prepare(clone);
  data.set(blue);data.set(red,4);
  if(webgl)clone.addUpdateRange(0,4);
  clone.needsUpdate=true;
  await prepare(clone);
  assert.deepEqual(first(clone),blue);
  assert.deepEqual([...pixels(clone).slice(508,512)],webgl?green:red);
  assert.deepEqual([...original.slice(0,4)],red);
  data.fill(0);
  await prepare(map);
  assert.deepEqual(first(map),webgl?blue:red);
  assert.equal(writes.length,webgl?2:3);
  assert.equal(writes.at(-1).texture===writes[0].texture,webgl);
  const owner=renderer._dispatcher.entry(scene).textureState.owner;
  assert.equal(owner.diagnostics.textureBytes,webgl?8:16);
  const separate=map.clone();
  separate.wrapR=TC.RepeatWrapping;
  await assert.rejects(prepare(separate),{code:'THREE_TEXTURE_LIMIT'});
  assert.equal(owner.diagnostics.textures,2);
  clone.dispose();
  assert.equal(writes.at(-1).texture.destroyed,!webgl);
  await prepare(separate);
  assert.notEqual(writes.at(-1).texture,writes[0].texture);
  assert.deepEqual(first(separate),[0,0,0,0]);
  await prepare(map);
  assert.deepEqual(first(map),webgl?blue:red);
  map.dispose();separate.dispose();
  assert.equal(owner.diagnostics.textureBytes,0);
  assert.ok(writes.every(w=>w.texture.destroyed));
});

test('Studio retires pool and filtered room bindings when a scene becomes dry or loses its enclosure',async()=>{
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const device=recordingDevice();
  device.limits.maxStorageTexturesPerShaderStage=4;
  device.createComputePipeline=desc=>({...desc,getBindGroupLayout:()=>({})});
  const renderer=new Renderer({canvas:canvasFixture().canvas,device});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(60,2,.1,100);
  camera.position.z=4;
  const wall=new TC.Mesh(new TC.PlaneGeometry(6,6),new TC.MeshStandardMaterial());
  const pool=new TC.Mesh(new TC.PlaneGeometry(6,6),new TC.MeshStandardMaterial({transparent:true,opacity:.6}));
  pool.name='Pool Water';
  pool.rotation.x=-Math.PI/2;
  const prop=new TC.Mesh(new TC.SphereGeometry(),new TC.MeshStandardMaterial({roughness:.2,metalness:1}));
  scene.add(wall,pool,prop,new TC.DirectionalLight());
  const prepare=async()=>{
    await renderer.compileAsync(scene,camera);
    return renderer._dispatcher.entry(scene);
  };
  try{
    await renderer.init();
    const wet=await prepare();
    assert.ok(wet.room.water && wet.room.filteredContacts && wet.room.filteredProbes);
    pool.material=new TC.MeshStandardMaterial();
    const dry=await prepare();
    assert.ok(!dry.room.water && dry.room.filteredContacts && dry.room.filteredProbes);
    assert.ok(wet.bridge.disposed);
    assert.equal((await prepare()).bridge,dry.bridge);
    scene.remove(pool);
    const open=await prepare();
    assert.ok(!open.room);
    assert.ok(dry.bridge.disposed);
  }finally{renderer.dispose();}
});

test('a Studio pool retains opaque replay counts and observable callbacks only while visible',async()=>{
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const device=recordingDevice();
  device.limits.maxStorageTexturesPerShaderStage=4;
  device.createComputePipeline=desc=>({...desc,getBindGroupLayout:()=>({})});
  const encode=device.createCommandEncoder,work=[];
  device.createCommandEncoder=()=>({...encode(),copyTextureToBuffer(source){work.push(source.texture.label);},beginComputePass:()=>({
    setPipeline(p){work.push(p.label);},setBindGroup(){},dispatchWorkgroups(){},end(){}
  })});
  const renderer=new Renderer({canvas:canvasFixture().canvas,device});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(60,2,.1,100);
  const geometry=new TC.PlaneGeometry(6,6),opaque=new TC.MeshStandardMaterial();
  const water=new TC.MeshPhysicalMaterial({transmission:1,ior:1.333});
  const wall=new TC.Mesh(geometry,opaque),pool=new TC.Mesh(geometry,water);
  pool.rotation.x=-Math.PI/2;
  camera.position.set(0,1,4);camera.lookAt(0,0,0);
  scene.add(wall,pool,new TC.DirectionalLight());
  const trace=[];
  const draw=async(calls,events)=>{
    trace.length=0;
    await renderer.renderAsync(scene,camera);
    assert.deepEqual([renderer.info.render.calls,renderer.info.render.triangles],[calls,2*calls]);
    assert.deepEqual(trace,events);
  };
  try{
    await renderer.init();
    await draw(3,[]);
    assert.ok(renderer._dispatcher.entry(scene).room.water);
    assert.ok(work.length>0);
    opaque.onBeforeRender=r=>trace.push(r.getRenderTarget()?'offscreen':'main');
    await draw(3,['offscreen','main']);
    opaque.onBeforeRender=TC.Material.prototype.onBeforeRender;
    wall.onBeforeRender=r=>trace.push(r.getRenderTarget()?'offscreen':'main');
    wall.onAfterRender=()=>trace.push('after');
    await draw(3,['offscreen','after','main','after']);
    pool.visible=false;
    await draw(1,['main','after']);
  }finally{renderer.dispose();geometry.dispose();opaque.dispose();water.dispose();}
});

test('forward studio reports target transitions and keeps display lighting across data passes', async () => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const Renderer = createWebGLRendererClass(TC, {visualPreset: 'studio', forwardStudio: true});
  const renderer = new Renderer({canvas: canvasFixture().canvas, device: recordingDevice()});
  const scene = new TC.Scene(), camera = new TC.PerspectiveCamera(50, 2, 0.1, 10);
  camera.position.z = 3;
  scene.add(new TC.Mesh(new TC.BoxGeometry(), new TC.MeshBasicMaterial()));
  const rt = new TC.WebGLRenderTarget(12, 12);
  try {
    await renderer.init();
    await renderer.renderAsync(scene, camera);
    const info = renderer.info.f3d, display = info.visualTarget;
    assert.deepEqual(display, {renderer: 'WebGLRenderer', attachment: 'canvas', route: 'forward-studio', reason: 'display'});
    const lighting = info.visualPreset.staging;
    assert.ok(lighting);
    renderer.setRenderTarget(rt);
    await renderer.renderAsync(scene, camera);
    const data = info.visualTarget;
    assert.deepEqual(data, {renderer: 'WebGLRenderer', attachment: 'render-target', route: 'source-output', reason: 'offscreen'});
    await renderer.renderAsync(scene, camera);
    assert.equal(info.visualTarget, data);
    assert.equal(info.visualPreset.staging, lighting);
    renderer.setRenderTarget(null);
    await renderer.renderAsync(scene, camera);
    assert.deepEqual(info.visualTarget, display);
  } finally { rt.dispose(); renderer.dispose(); }
});

test('queued WebGL draws keep the accepted sky and environment in both loading directions', async () => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const Renderer = createWebGLRendererClass(TC, {visualPreset:'studio', forwardStudio:true});
  const device = recordingDevice(), renderer = new Renderer({canvas:canvasFixture().canvas, device});
  const sky = new TC.DataTexture(new Float32Array(8 * 4 * 4).fill(1), 8, 4, TC.RGBAFormat, TC.FloatType);
  sky.mapping = TC.EquirectangularReflectionMapping;
  sky.needsUpdate = true;
  const scene = new TC.Scene(), camera = new TC.PerspectiveCamera(50, 2, 0.1, 10);
  const mesh = new TC.Mesh(new TC.BoxGeometry(), new TC.MeshStandardMaterial());
  camera.position.z = 3;
  const uploads = () => device.textures.filter(t => t.label === 'f3d-source-environment').length;
  try {
    await renderer.init();
    const empty = renderer.renderAsync(scene, camera);
    scene.background = scene.environment = sky;
    scene.backgroundBlurriness = 0.35;
    scene.add(mesh);
    await empty;
    assert.equal(uploads(), 0, 'no early panorama upload on the accepted empty scene');
    const lit = renderer.renderAsync(scene, camera);
    scene.background = scene.environment = null;
    scene.environmentIntensity = 0;
    await lit;
    assert.equal(uploads(), 1, 'the accepted lit draw still owns its environment');
    assert.equal(scene.environment, null);
    assert.equal(scene.background, null);
    await renderer.renderAsync(scene, camera);
    assert.equal(uploads(), 1);
  } finally { renderer.dispose(); sky.dispose(); mesh.geometry.dispose(); mesh.material.dispose(); }
});

test('only the Studio display borrows a panorama for lighting and never writes scene.environment', async () => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const scene = new TC.Scene(), camera = new TC.PerspectiveCamera(50, 2, 0.1, 10);
  camera.position.z = 3;
  const sky = new TC.DataTexture(new Float32Array(8 * 4 * 4).fill(1), 8, 4, TC.RGBAFormat, TC.FloatType);
  sky.mapping = TC.EquirectangularReflectionMapping;
  sky.needsUpdate = true;
  scene.background = sky;
  const mesh = new TC.Mesh(new TC.BoxGeometry(), new TC.MeshStandardMaterial());
  scene.add(mesh);
  for (const options of [{visualPreset:'studio'}, {visualPreset:'studio',autoIbl:'none'}, {visualPreset:'parity'}]) {
    const Renderer = createWebGLRendererClass(TC, {forwardStudio:true, ...options});
    const device = recordingDevice(), renderer = new Renderer({canvas:canvasFixture().canvas, device});
    const rt = new TC.WebGLRenderTarget(12, 12);
    const uploads = () => device.textures.filter(t => t.label === 'f3d-source-environment').length;
    try {
      await renderer.init();
      renderer.setRenderTarget(rt);
      await renderer.renderAsync(scene,camera);
      assert.equal(uploads(),0);
      renderer.setRenderTarget(null);
      await renderer.renderAsync(scene,camera);
      const borrowed = options.visualPreset === 'studio' && options.autoIbl !== 'none';
      assert.equal(uploads(),Number(borrowed));
      assert.equal(renderer.info.f3d.autoIbl?.autoIblSource,borrowed?'scene.background':undefined);
      assert.equal(scene.environment,null);
    } finally { rt.dispose(); renderer.dispose(); }
  }
  sky.dispose();mesh.geometry.dispose();mesh.material.dispose();
});

test('forward Studio only grounds opaque model views without an authored floor', async () => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const Renderer = createWebGLRendererClass(TC, {visualPreset:'studio',forwardStudio:true});
  const scene = new TC.Scene(), camera = new TC.PerspectiveCamera(40, 2, .1, 30);
  camera.position.set(0,.4,4); camera.lookAt(0,0,0);
  const mesh = new TC.Mesh(new TC.SphereGeometry(), new TC.MeshStandardMaterial());
  const floor = new TC.Mesh(new TC.PlaneGeometry(12,12), mesh.material);
  floor.position.y = -1;
  floor.rotation.x = -Math.PI/2;
  scene.add(mesh);
  for (const alpha of [false,true]) {
    const renderer = new Renderer({canvas:canvasFixture().canvas,device:recordingDevice(),alpha});
    try {
      await renderer.init();
      const draw = async () => {
        await renderer.renderAsync(scene,camera);
        return renderer.info.f3d.visualPreset.studioSweep;
      };
      assert.equal(await draw(),!alpha);
      assert.deepEqual(scene.children,[mesh]);
      renderer.setClearAlpha(.5);
      assert.ok(!await draw());
      renderer.setClearAlpha(1);
      scene.add(floor);
      assert.ok(!await draw());
      scene.remove(floor);
      scene.background=new TC.Color(.125,.25,.5);
      assert.equal(await draw(),!alpha);
      if(!alpha)assert.deepEqual([...renderer._dispatcher.entry(scene).bridge.lastRenderMetadata.contactGround.slice(12)],[.125,.25,.5,1]);
      const neighbor=new TC.Mesh(mesh.geometry,mesh.material);
      neighbor.position.x=2.25;
      scene.add(neighbor);
      assert.equal(await draw(),!alpha);
      if(!alpha)assert.equal(renderer._dispatcher.entry(scene).bridge.lastRenderMetadata.contactGround.length,36);
      scene.add(floor);
      assert.equal(await draw(),false);
      scene.remove(floor,neighbor);
      scene.background=null;
    } finally { renderer.dispose(); }
  }
  mesh.geometry.dispose();mesh.material.dispose();floor.geometry.dispose();
});

test('Studio keeps off-camera casters and reuses a rigid surface when the camera turns',async()=>{
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(50,1,.1,100);
  const sun=new TC.DirectionalLight(0xffffff,3),box=new TC.BoxGeometry();
  const left=new TC.Mesh(box,new TC.MeshLambertMaterial({color:0xff0000}));
  const right=new TC.Mesh(box,new TC.MeshLambertMaterial({color:0x0000ff}));
  const blue=right.material,glass=new TC.MeshLambertMaterial({transparent:true,opacity:.25});
  sun.position.set(-9,6,4);camera.position.z=4;right.position.x=3;
  const hidden=new TC.Group(),masked=new TC.Mesh(box,blue);
  hidden.add(new TC.Mesh(box,blue));hidden.visible=false;masked.layers.set(1);
  hidden.position.x=masked.position.x=3;
  scene.background=new TC.Color(0xa5bddc);scene.add(sun,left,right,hidden,masked);
  try{
    await renderer.init();
    renderer.render(scene,camera);
    right.material=glass;
    right.visible=false;
    hidden.visible=true;masked.layers.set(0);
    await flush(renderer);
    right.material=blue;
    right.visible=true;
    hidden.visible=false;masked.layers.set(1);
    assert.equal(renderer._deferredError,null);
    const bridge=renderer._dispatcher.entry(scene).bridge,version=bridge.diagnostics.prepareVersion;
    assert.equal(bridge.diagnostics.shadowStats.casters,2,'both boxes cast on the first accepted frame');
    const colorDraws=()=>submittedSurfaceDraws(device).filter(d=>d.pipeline.fragment?.module.code.includes('fn projected_shadow('));
    assert.deepEqual(colorDraws().map(submittedMaterialColor),[[1,0,0]],'only the on-camera box reaches color');
    const draw=()=>{
      const before=device.submissions.length;
      renderer.render(scene,camera);
      assert.ok(device.submissions.length>before,'camera changes must submit synchronously');
      assert.equal(bridge.diagnostics.prepareVersion,version);
      return submittedMaterialColor(colorDraws().at(-1));
    };
    assert.deepEqual(draw(),[1,0,0]);
    const originalMap=bridge.diagnostics.shadowStats.mapVersion;
    const position=box.attributes.position;
    position.setX(0,position.getX(0)+.1);
    draw();
    assert.equal(bridge.diagnostics.shadowStats.mapVersion,originalMap,'a CPU-only edit must not change shared GPU depth');
    position.needsUpdate=true;
    draw();
    const uploaded=bridge.diagnostics.shadowStats.mapVersion;
    assert.ok(uploaded>originalMap,'uploading the shared position stream must refresh the depth map');
    draw();
    assert.equal(bridge.diagnostics.shadowStats.mapVersion,uploaded,'the new version stays resident');
    camera.position.x=3;
    assert.deepEqual(draw(),[0,0,1]);
    right.material.color.setRGB(0,.5,.25);
    assert.deepEqual(draw(),[0,.5,.25]);
    sun.position.x=9;
    assert.deepEqual(draw(),[0,.5,.25]);
    assert.equal(bridge.diagnostics.shadowStats.casters,2,'the moved light still sees both boxes');
    right.visible=false;camera.position.x=0;
    assert.deepEqual(draw(),[1,0,0]);
    assert.equal(bridge.diagnostics.shadowStats.casters,1,'a genuinely hidden object no longer casts');
    right.visible=true;camera.position.x=3;
    right.material.side=TC.DoubleSide;
    await renderer.renderAsync(scene,camera);
    assert.ok(bridge.diagnostics.prepareVersion>version,'a new raster state requires its own binding');
    assert.equal(bridge.diagnostics.shadowStats.casters,2,'repreparing the visible box retains its off-camera neighbor');
    assert.equal(bridge.diagnostics.materialBindings,2);
    right.material.dispose();
    assert.equal(bridge.diagnostics.materialBindings,1,'disposed bindings leave the live count immediately');
    await renderer.renderAsync(scene,camera);
    assert.equal(bridge.diagnostics.materialBindings,2,'the reused material gets a fresh binding');
    assert.equal(bridge.diagnostics.shadowStats.casters,2,'both boxes cast after material reuse');
    assert.deepEqual(submittedMaterialColor(colorDraws().at(-1)),[0,.5,.25]);
  }finally{
    renderer.dispose();box.dispose();left.material.dispose();blue.dispose();glass.dispose();
  }
});

test('Studio keeps a sheared caster crossing the fitted sun boundary and drops it when clear',async t=>{
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(50,2,.1,900);
  const sun=new TC.DirectionalLight(0xffdfaa,4),box=new TC.BoxGeometry(),paint=new TC.MeshLambertMaterial();
  const subject=new TC.Mesh(box,paint),edge=new TC.Mesh(box,paint),far=new TC.Mesh(box,paint);
  camera.position.z=6;sun.position.set(0,10,0);
  subject.scale.set(3,.1,3);
  // Keep the fitted map centered on the camera, even as the edge caster moves.
  far.position.x=-200;edge.position.x=50;
  scene.add(sun,subject,edge,far);
  t.after(()=>{renderer.dispose();box.dispose();paint.dispose();});
  await renderer.renderAsync(scene,camera);
  const surface=submittedSurfaceDraws(device).find(d=>d.pipeline.fragment?.module.code.includes('fn projected_shadow('));
  const buffer=surface.groups.get(1).group.entries.find(e=>e.binding===1).resource.buffer;
  const bytes=surface.contents.get(buffer),clip=new TC.Matrix4().fromArray(new Float32Array(bytes.buffer,bytes.byteOffset));
  const horizontal=clip.elements[0];
  assert.ok(Number.isFinite(horizontal)&&horizontal!==0,'the test projects world X onto the shadow map');
  const limit=(Math.sign(horizontal)-clip.elements[12])/horizontal;
  const stats=()=>renderer._dispatcher.entry(scene).bridge.diagnostics.shadowStats;
  renderer.render(scene,camera);
  assert.equal(stats().casters,1,'the two off-map meshes should be culled on the live pass');
  edge.matrixAutoUpdate=false;
  edge.matrix.set(1,1,1,limit+1.1, 0,.2,0,0, 0,0,.2,0, 0,0,0,1);
  edge.matrixWorldNeedsUpdate=true;
  await renderer.renderAsync(scene,camera);
  const corner=new TC.Vector3(-.5,-.5,-.5).applyMatrix4(edge.matrixWorld).applyMatrix4(clip);
  assert.ok(Math.abs(corner.x)<1&&Math.abs(corner.y)<1&&corner.z>0&&corner.z<1);
  assert.equal(stats().casters,2,'the near corner is inside even though the longest-column sphere misses');
  const version=stats().mapVersion;
  await renderer.renderAsync(scene,camera);
  assert.equal(stats().mapVersion,version);
  edge.matrix.elements[12]+=3;edge.matrixWorldNeedsUpdate=true;
  await renderer.renderAsync(scene,camera);
  assert.equal(stats().casters,1);
  assert.ok(stats().mapVersion>version);
  // The camera also sees a corner before the longest-column sphere enters.
  const right=camera.aspect*camera.position.z*Math.tan(TC.MathUtils.degToRad(camera.fov/2));
  const colorCount=()=>renderer._dispatcher.entry(scene).bridge.diagnostics.sourceDraws;
  assert.equal(colorCount(),1);
  edge.matrix.elements[12]=right+1.3;edge.matrixWorldNeedsUpdate=true;
  await renderer.renderAsync(scene,camera);
  const visibleCorner=new TC.Vector3(-.5,-.5,-.5).applyMatrix4(edge.matrixWorld).project(camera);
  assert.ok(Math.abs(visibleCorner.x)<1&&Math.abs(visibleCorner.y)<1&&Math.abs(visibleCorner.z)<1);
  assert.equal(colorCount(),2,'the camera must also retain a visible sheared corner');
  box.boundingSphere.radius*=2;
  edge.matrix.elements[12]+=1.4;edge.matrixWorldNeedsUpdate=true;
  await renderer.renderAsync(scene,camera);
  assert.equal(colorCount(),2,'a changed local sphere must reach the live frustum');
  box.boundingSphere.radius*=.5;
  await renderer.renderAsync(scene,camera);
  assert.equal(colorCount(),1,'shrinking the sphere must also be observed');
  // A supplied device initializes synchronously and hides the pre-init
  // selection made by the first animation frame in a compiled WebGL app.
  const ortho=new TC.OrthographicCamera(-right,right,right/2,-right/2,.1,900);
  ortho.position.copy(camera.position);
  for(const view of [camera,ortho]){
    const owned=recordingDevice();
    let destroyed=0;
    owned.destroy=()=>{destroyed++;};
    const Pending=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true,
      gpu:{requestAdapter:async()=>({requestDevice:async()=>owned})}});
    const cold=new Pending({canvas:canvasFixture().canvas});
    t.after(()=>{cold.dispose();assert.equal(destroyed,1);});
    edge.matrix.elements[12]=right+1.3;edge.matrixWorldNeedsUpdate=true;
    await renderer.renderAsync(scene,view);
    assert.equal(colorCount(),2);
    cold.render(scene,view);
    edge.matrix.elements[12]+=3;edge.matrixWorldNeedsUpdate=true;
    await flush(cold);
    assert.equal(cold._deferredError,null);
    assert.equal(cold._dispatcher.entry(scene).bridge.diagnostics.sourceDraws,2,'the first captured frame must match the live view');
    await renderer.renderAsync(scene,view);
    assert.equal(colorCount(),1,'only the subject remains in the camera');
  }
});

test('Studio fits the daylight map off origin, reuses it and respects authored shadow settings',async()=>{
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(50,2,.1,900);
  const sun=new TC.DirectionalLight(0xffdfaa,4),subject=new TC.Mesh(new TC.BoxGeometry(),new TC.MeshStandardMaterial());
  subject.scale.set(3,.1,3); // A slab supplies its own ground, disabling the studio sweep.
  sun.position.set(-9,6,4);
  const lightCamera=sun.shadow.camera,original=lightCamera.matrixWorld.clone();
  scene.background=new TC.Color(0xa5bddc);
  scene.add(sun,subject);
  const draw=async(view=camera)=>{
    const start=device.snapshots.length;
    await renderer.renderAsync(scene,view);
    const list=device.snapshots.slice(start).flat();
    const surface=list.find(d=>d.pipeline.fragment?.module.code.includes('fn projected_shadow('));
    const words=index=>{
      const buffer=surface.groups.get(1).group.entries.find(e=>e.binding===index).resource.buffer;
      const bytes=surface.contents.get(buffer);
      return new Float32Array(bytes.buffer,bytes.byteOffset);
    };
    const data=words(1);
    return {clip:new TC.Matrix4().fromArray(data),mode:data[23],bias:data[17],fill:words(0)[6],
      depth:list.find(d=>d.pipeline.label?.startsWith('f3d-three-shadow/'))?.pipeline.primitive};
  };
  try{
    await renderer.init();
    for(const x of [0,160]){
      camera.position.set(x,0,6);
      subject.position.x=x;
      const f=await draw();
      assert.equal(f.mode,6);
      assert.ok(f.fill>0&&f.fill<.2,`daylight fill ${f.fill} at ${x}`);
      const p=subject.position.clone().applyMatrix4(f.clip);
      assert.ok(Math.abs(p.x)<.8&&Math.abs(p.y)<.8&&p.z>0&&p.z<1);
      assert.equal(f.depth.frontFace,'cw');
      assert.equal(f.depth.cullMode,'front');
      assert.equal((await draw()).depth,undefined,'unchanged view reuses the static depth');
    }
    assert.ok(lightCamera.matrixWorld.equals(original));
    scene.background.set(0xf0f0f0);
    const neutral=await draw();
    assert.equal(neutral.mode,6,'a neutral backdrop must not pin the automatic map to the origin');
    assert.ok(neutral.fill>0&&neutral.fill<.2,'keep the sun dominant against a neutral backdrop');
    assert.equal(renderer.info.f3d.visualPreset.daylightSky,false,'a fitted map does not imply a sky');
    const center=subject.position.clone().applyMatrix4(neutral.clip);
    assert.ok(Math.max(Math.abs(center.x),Math.abs(center.y))<.8&&center.z>0&&center.z<1);
    subject.material.color.setRGB(.16,.35,.75);
    assert.equal((await draw()).depth,undefined,'opaque paint cannot change depth coverage');
    scene.background=null;
    assert.equal((await draw()).mode,6,'the default clear must also fit an off-origin subject');
    subject.material.alphaTest=.5;
    subject.material.opacity=.25;
    assert.ok((await draw()).depth,'cutout coverage must leave the solid depth path');
    subject.material.opacity=.75;
    assert.ok((await draw()).depth,'crossing the alpha threshold changes the silhouette');
    subject.material.alphaTest=0;
    subject.material.opacity=1;
    scene.background=new TC.Color(0xa5bddc);
    camera.position.z=180;
    const distant=await draw();
    const farPoint=subject.position.clone().applyMatrix4(distant.clip);
    assert.ok(Math.max(Math.abs(farPoint.x),Math.abs(farPoint.y))<.68,'a compact subject stays inside the unfaded region');
    const halfWidth=1/new TC.Vector3().setFromMatrixColumn(distant.clip.clone().transpose(),0).length();
    assert.ok(halfWidth<6.2,`a 3 by 3 slab wastes the daylight map at half-width ${halfWidth}`);
    // An unrelated caster prevents the compact-caster fit from masking an
    // oversized depth interval or an incorrectly centered zoom.
    const outlier=new TC.Mesh(subject.geometry,subject.material);
    outlier.position.x=-400;
    scene.add(outlier);
    const ortho=new TC.OrthographicCamera(36,44,3,-3,.1,600);
    ortho.zoom=2;
    ortho.updateProjectionMatrix();
    scene.background.set(0xf0f0f0);
    for(const x of [40,160]){
      ortho.position.set(x-40,0,160);
      subject.position.x=x;
      const frame=await draw(ortho);
      assert.equal(frame.mode,6,'automatic orthographic daylight');
      assert.equal(frame.fill,1,'a fitted orthographic sun keeps the Studio fill');
      const point=subject.position.clone().applyMatrix4(frame.clip);
      assert.ok(Math.max(Math.abs(point.x),Math.abs(point.y))<.68&&point.z>0&&point.z<1);
      const radius=1/new TC.Vector3().setFromMatrixColumn(frame.clip.clone().transpose(),0).length();
      assert.ok(radius<6,`orthographic fit spans empty space between camera and subject: ${radius}`);
      assert.ok(frame.depth,'panning to a new subject must refresh the map');
      assert.equal((await draw(ortho)).depth,undefined,'unchanged orthographic view reuses depth');
      assert.equal(renderer.info.f3d.visualPreset.daylightSky,false);
    }
    assert.ok(lightCamera.matrixWorld.equals(original));
    scene.remove(outlier);
    scene.background.set(0xa5bddc);
    subject.matrixAutoUpdate=false;
    subject.matrix.set(-3,2,1,160, 0,.1,0,0, 0,1,2,0, 0,0,0,1);
    subject.matrixWorldNeedsUpdate=true;
    const sheared=await draw();
    assert.ok(sheared.depth,'a changed caster transform must refresh the depth map');
    const clipFromLocal=sheared.clip.clone().multiply(subject.matrixWorld);
    for(const x of [-.5,.5])for(const y of [-.5,.5])for(const z of [-.5,.5]){
      const p=new TC.Vector3(x,y,z).applyMatrix4(clipFromLocal);
      assert.ok(Math.max(Math.abs(p.x),Math.abs(p.y))<.68&&p.z>0&&p.z<1,'sheared corners remain in the unfaded region');
    }
    subject.matrixAutoUpdate=true;
    camera.position.z=6;
    const stable=await draw();
    camera.position.x+=.03;
    assert.equal((await draw()).depth,undefined,'guard band covers a sub-step');
    subject.geometry.setDrawRange(0,6);
    assert.ok((await draw()).depth,'a shorter draw range must retire the previous silhouette');
    assert.equal((await draw()).depth,undefined,'a stable partial range stays resident');
    subject.geometry.drawRange={start:6,count:6};
    assert.ok((await draw()).depth,'a replaced range can move the start without changing its length');
    subject.geometry.setDrawRange(0,Infinity);
    assert.ok((await draw()).depth,'restoring the draw range must restore the full silhouette');
    sun.shadow.autoUpdate=false;
    sun.position.x=9;
    const frozen=await draw();
    assert.equal(frozen.mode,6);
    assert.equal(frozen.depth,undefined);
    assert.ok(frozen.clip.equals(stable.clip));
    sun.shadow.autoUpdate=true;
    assert.ok(!(await draw()).clip.equals(stable.clip));
    subject.scale.x=-3;
    assert.equal((await draw()).depth.frontFace,'ccw');
    subject.material.shadowSide=TC.BackSide;
    assert.equal((await draw()).depth.frontFace,'cw');
    sun.shadow.bias=-.001;
    const biased=await draw();
    assert.equal(biased.mode,5);
    assert.equal(biased.bias,Math.fround(.001));
    sun.shadow.bias=0;
    lightCamera.projectionMatrix.elements[12]=.25;
    assert.equal((await draw()).mode,4,'a custom light projection is authoritative');
    lightCamera.zoom=2;
    lightCamera.updateProjectionMatrix();
    const authored=await draw();
    assert.equal(authored.mode,4);
    assert.equal(authored.fill,1);
    assert.ok(Math.abs(subject.position.clone().applyMatrix4(authored.clip).x)>1);
    lightCamera.zoom=1;
    lightCamera.updateProjectionMatrix();
    assert.equal((await draw()).mode,6);
    sun.castShadow=subject.castShadow=subject.receiveShadow=renderer.shadowMap.enabled=true;
    const explicit=await draw();
    assert.equal(explicit.mode,3,'explicit shadows use the authored camera and bias policy');
    assert.ok(Math.abs(subject.position.clone().applyMatrix4(explicit.clip).x)>1);
    subject.castShadow=false;
    assert.equal((await draw()).mode,6,'dropping the last explicit caster resumes staging');
  }finally{renderer.dispose();subject.geometry.dispose();subject.material.dispose();}
});

test('Studio fades the whole Sky ground without shrinking or dropping tall shadows',async()=>{
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const {Sky}=await import(pathToFileURL(path.join(root,'examples/jsm/objects/Sky.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(55,2,.1,100);
  const sky=new Sky(),sun=sky.material.uniforms.sunPosition.value;
  // The two parts together must own over 80% of vertices including the Sky.
  const material=new TC.MeshStandardMaterial(),box=new TC.BoxGeometry(2,1,2,2,2,2).translate(0,.5,0);
  const parts=new TC.Group().add(new TC.Mesh(box,material),new TC.Mesh(box,material));
  sky.scale.setScalar(50);
  scene.add(sky,parts);
  const map=scene.environment=new TC.DataTexture(new Uint8Array(336*256*4).fill(255),336,256);
  map.mapping=TC.CubeUVReflectionMapping;map.needsUpdate=true;
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  async function draw(y,azimuth){
    const h=Math.sqrt(1-y*y),start=device.passes.length;
    sun.set(Math.cos(azimuth)*h,y,Math.sin(azimuth)*h);
    await renderer.renderAsync(scene,camera);
    const meta=renderer._dispatcher.entry(scene).bridge.lastRenderMetadata;
    const {input}=device.writes.findLast(w=>w.buffer.label==='Animation output parameters');
    const p=new Float32Array(input.buffer,input.byteOffset+input.byteLength-240);
    const shadows=device.passes.slice(start).filter(pass=>pass.desc.label==='F3D studio shadow');
    assert.equal(p[3],3);
    assert.equal(p[7],Math.fround(meta.studioShadow?.scale??0));
    assert.equal(Boolean(meta.contactGround),p[29]>0);
    if(!p[29])assert.equal(shadows.length,0);
    return [p[29],p[7],shadows.length];
  }
  try{
    await renderer.init();
    for(const scale of [1,2])for(const azimuth of [0,-2.4])for(const height of [1,2,8]){
      camera.position.set(0,scale,14*scale);
      parts.scale.set(scale,scale*height,scale);
      const ys=[.12003,.12001,.11999,.11997,Math.sin(6.8*Math.PI/180),.075,.03001,.03,.02999];
      const rows=[];
      for(const y of ys)rows.push(await draw(y,azimuth));
      assert.equal(rows[1][0],1,JSON.stringify({height,azimuth,scale,rows}));
      assert.ok(rows[2][0]>.99999 && rows[4][0]>.99);
      if(height===8 && !azimuth)assert.ok(rows[1][1]*320<4 && rows[5][0]<.26);
      if(height===1 && !azimuth)assert.ok(rows[5][0]>.49);
      assert.ok(rows[6][0]>0 && rows[6][0]<1e-6);
      assert.deepEqual(rows.slice(-2),[[0,0,0],[0,0,0]]);
      for(let i=ys.length-1;i>=0;i--)assert.deepEqual((await draw(ys[i],azimuth)).slice(0,2),rows[i].slice(0,2));
      assert.deepEqual(await draw(ys[0],azimuth),[1,rows[0][1],0]);
    }
    parts.children[1].position.x=1;
    assert.deepEqual(await draw(.1,0),[0,0,0]);
    assert.equal(scene.environment,map);
  }finally{renderer.dispose();map.dispose();box.dispose();material.dispose();sky.geometry.dispose();sky.material.dispose();}
});

test('Studio tracks the live r186 Sky independently of its captured environment',async()=>{
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const {Sky}=await import(pathToFileURL(path.join(root,'examples/jsm/objects/Sky.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(55,2,.1,100);
  const sky=new Sky(),values=sky.material.uniforms;
  sky.scale.setScalar(50);
  values.sunPosition.value.set(0,.6,-.8);
  scene.add(sky);
  const map=scene.environment=new TC.DataTexture(new Uint8Array(336*256*4).fill(255),336,256);
  map.mapping=TC.CubeUVReflectionMapping;map.needsUpdate=true;
  const device=recordingDevice();
  const renderer=new Renderer({canvas:canvasFixture().canvas,device});
  const draw=async()=>{
    await renderer.renderAsync(scene,camera);
    return renderer._dispatcher.entry(scene).bridge.lastRenderMetadata.contactSun;
  };
  try{
    await renderer.init();
    const first=await draw();
    assert.equal(first[11],1);
    const shade=()=>renderer._dispatcher.entry(scene).bridge.lastRenderMetadata.cloudShade;
    // At the origin the cloud gradient vanishes. Unit coverage leaves a
    // depth of 1/2. Density, not disc visibility, sets the transmission.
    values.cloudScale.value=0;
    values.cloudCoverage.value=1;
    values.cloudDensity.value=.5;
    values.time.value=0;
    renderer.render(scene,camera);
    values.cloudCoverage.value=0;
    await renderer.waitForGPU();
    const covered=shade();
    values.cloudCoverage.value=1;
    assert.ok(Math.abs(covered-(1-Math.exp(-3)))<1e-6,String(covered));
    camera.rotation.y=.2;
    values.showSunDisc.value=0;
    await draw();
    assert.equal(shade(),covered);
    values.time.value=83;
    await draw();
    assert.notEqual(shade(),covered);
    // The sky program reads both uniforms. Studio must not trigger an
    // extra call to an application getter when deriving its lighting.
    const reads={rayleigh:0,cloudScale:0};
    for(const name of Object.keys(reads)){
      const value=values[name].value;
      Object.defineProperty(values[name],'value',{configurable:true,get(){ reads[name]++; return value; }});
    }
    await draw();
    assert.ok(reads.rayleigh>0);
    assert.equal(reads.cloudScale,reads.rayleigh);
    for(const name of Object.keys(reads)){
      Object.defineProperty(values[name],'value',{writable:true,value:values[name].value});
    }
    for(const scale of [.0002,.002,.02]){
      values.cloudScale.value=scale;
      await draw();
      const moving=Math.fround(shade());
      values.cloudScale.value=Math.fround(scale);
      await draw();
      assert.equal(Math.fround(shade()),moving,'identical uploaded scales must give the same lighting at '+scale);
    }
    values.cloudDensity.value=0;
    await draw();
    assert.equal(shade(),0);
    values.cloudDensity.value=1;
    values.cloudCoverage.value=0;
    await draw();
    assert.equal(shade(),0);
    values.cloudDensity.value=0;
    values.time.value=2;
    camera.rotation.y=.4;
    const next=await draw();
    assert.deepEqual([next[3],next[7],next[11]],[0,0,0]);
    assert.notEqual(next[0],first[0]);
    assert.equal(scene.environment,map);
    // Queue different cameras, nonunit directions, cloud fields and disc
    // strength, then edit the live uniforms again before either presents.
    const before=device.writes.length,other=camera.clone();
    other.rotation.y=-.7;
    values.sunPosition.value.set(0,3,-4);
    values.cloudCoverage.value=.25;
    values.cloudDensity.value=.75;
    values.showSunDisc.value=.5;
    renderer.render(scene,camera);
    values.sunPosition.value.set(-12,5,0);
    values.cloudCoverage.value=1;
    values.cloudDensity.value=.125;
    values.showSunDisc.value=0;
    renderer.render(scene,other);
    values.sunPosition.value.set(0,-1,0);
    values.cloudCoverage.value=0;
    await renderer.waitForGPU();
    const contacts=device.writes.slice(before).filter(w=>w.buffer.label==='Animation output parameters')
      .map(({input})=>new Float32Array(input.buffer,input.byteOffset+input.byteLength-240));
    assert.equal(contacts.length,2);
    const [a,b]=contacts;
    assert.deepEqual([a[3],b[3]],[3,3]);
    assert.deepEqual([...a.slice(20,26)],[0,.6,-.8,.5,.25,.75].map(Math.fround));
    assert.deepEqual([...b.slice(20,26)],[-12/13,5/13,0,0,1,.125].map(Math.fround));
    assert.equal(a[8],Math.fround(camera.matrixWorld.elements[0]));
    assert.equal(b[8],Math.fround(other.matrixWorld.elements[0]));
    assert.notEqual(a[8],b[8]);
    assert.equal(await draw(),null);
    values.sunPosition.value.set(0,0,0);
    assert.equal(await draw(),null);
    values.sunPosition.value.set(1,1e-6,0);
    assert.equal((await draw())[9],Math.fround(1e-6));
    values.sunPosition.value.set(1e30,1e-30,0);
    assert.equal(await draw(),null,'a direction rounded onto the horizon cannot project a shadow');
    values.sunPosition.value.set(Number.NaN,1,0);
    assert.equal(await draw(),null);
    values.sunPosition.value.set(0,.6,-.8);
    const extra=new Sky();
    extra.scale.setScalar(50);extra.material.uniforms.sunPosition.value.set(0,1,0);
    scene.add(extra);
    assert.equal(await draw(),null,'ambiguous sky');
    scene.remove(extra);extra.geometry.dispose();extra.material.dispose();
    sky.material.fragmentShader+='\n// custom sky';
    sky.material.needsUpdate=true;
    assert.equal(await draw(),null);
  }finally{renderer.dispose();sky.geometry.dispose();sky.material.dispose();map.dispose();}
});

test('Studio fields require dense opaque depth, active environment illumination and a sky clear',async()=>{
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(55,2,.1,100);
  const field=new TC.InstancedMesh(new TC.BoxGeometry(),new TC.MeshStandardMaterial(),100);
  scene.add(field);
  camera.position.set(0,3,9);camera.lookAt(0,0,0);
  scene.background=new TC.Color(0xadd8e6);
  const map=scene.environment=new TC.DataTexture(new Uint8Array(336*256*4).fill(255),336,256);
  map.mapping=TC.CubeUVReflectionMapping;map.needsUpdate=true;
  const renderer=new Renderer({canvas:canvasFixture().canvas,device:recordingDevice()});
  const draw=async()=>{
    await renderer.renderAsync(scene,camera);
    return renderer._dispatcher.entry(scene).bridge.lastRenderMetadata.contactSky;
  };
  try{
    await renderer.init();
    assert.ok((await draw())[15]<0);
    field.count=1;
    assert.equal(await draw(),null);
    field.count=100;
    scene.environmentIntensity=0;
    assert.equal(await draw(),null);
    scene.environmentIntensity=1;
    field.material.depthWrite=false;
    assert.equal(await draw(),null);
    field.material.depthWrite=true;
    scene.background.setHex(0xfedcba);
    assert.equal(await draw(),null);
    scene.background.setHex(0xadd8e6);
    assert.ok((await draw())[15]<0);
    assert.deepEqual(scene.children,[field]);
  }finally{renderer.dispose();field.geometry.dispose();field.material.dispose();field.dispose();map.dispose();}
});

test('Studio follows daylight and resident paving while respecting authored backgrounds and depthless overlays',async()=>{
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(55,2,.1,600);
  camera.position.set(0,2,6);
  const sun=new TC.DirectionalLight(0xffe7bf,3);
  sun.position.set(0,3,-4);
  const floor=new TC.InstancedMesh(new TC.BoxGeometry(),new TC.MeshStandardMaterial({color:0x535555,roughness:.32}),1);
  floor.setMatrixAt(0,new TC.Matrix4().makeScale(30,.2,60).setPosition(0,-.1,0));
  scene.add(floor,sun);
  const blue=new TC.Color(0xb7c8da);
  scene.background=blue;
  for(const alpha of [false,true]){
    const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device,alpha});
    const material=()=>submittedMaterialWords(submittedSurfaceDraws(device).at(-1));
    const draw=async()=>{
      await renderer.renderAsync(scene,camera);
      const sky=renderer._dispatcher.entry(scene).bridge.lastRenderMetadata.contactSky;
      assert.equal(renderer.info.f3d.visualPreset.daylightSky,!!sky);
      return sky;
    };
    try{
      await renderer.init();
      const sky=await draw();
      assert.equal(material()[35],alpha?0:1);
      if(alpha){assert.equal(sky,null);continue;}
      assert.deepEqual([...sky.slice(8,11)],[...new Float32Array([-0,.6,-.8])]);
      assert.deepEqual([...material().slice(24,32)],[...sky.slice(8,15),sky[7]]);
      const shade=()=>renderer._dispatcher.entry(scene).bridge.lastRenderMetadata.cloudShade;
      const firstShade=shade();
      assert.equal(material()[47],Math.fround(1-firstShade));
      camera.rotation.y=.21;
      await draw();
      assert.equal(shade(),firstShade);
      camera.rotation.y=0;
      sun.position.set(2,1,5);
      await draw();
      assert.notEqual(shade(),firstShade);
      assert.equal(material()[47],Math.fround(1-shade()));
      sun.position.set(0,3,-4);
      await draw();
      assert.equal(shade(),firstShade);
      const code=submittedSurfaceDraws(device).at(-1).pipeline.fragment.module.code;
      assert.match(code,/exterior_finish\(input.panel/);
      assert.match(code,/if\(chip_keep>0\.0\)\{\s*let grain=/);
      assert.match(code,/if\(strata_keep>0\.0\)\{strata=\(cloud_noise/);
      assert.match(code,/var runoff=0\.5;\s*if\(streak_span<1\.0\)/);
      assert.match(code,/if\(detail>0\.0\)\{grain=cloud_noise/);
      assert.match(code,/daylight_sky\(ray,sun.xyz/);
      floor.material.emissive.setHex(0x442211);
      await draw();
      assert.equal(material()[35],0,'authored emission');
      floor.material.emissive.setHex(0);
      assert.equal(sky[18],-2);
      floor.instanceMatrix.array[13]=-.6;
      assert.equal((await draw())[18],-2,'unuploaded edit');
      assert.equal(material()[35],1);
      floor.instanceMatrix.needsUpdate=true;
      assert.equal((await draw())[18],-2.5);
      assert.equal((await draw()).length,24,'compact satin floors keep a continuous finish');
      const road=new TC.Matrix4().makeScale(10,.2,90);
      floor.setMatrixAt(0,road);
      assert.equal((await draw()).length,24,'a CPU-only resize cannot turn a floor into a street');
      floor.instanceMatrix.needsUpdate=true;
      assert.deepEqual([...(await draw()).slice(24)],[0,1,5,45]);
      road.premultiply(new TC.Matrix4().makeRotationY(Math.PI/3));
      floor.setMatrixAt(0,road);
      floor.instanceMatrix.needsUpdate=true;
      const turned=await draw();
      assert.deepEqual([...turned.slice(24)],[Math.fround(Math.sqrt(.75)),.5,5,45]);
      floor.material.name='asphalt';
      assert.equal((await draw()).length,24,'honor authored asphalt');
      floor.material.name='';
      floor.visible=false;
      assert.equal((await draw()).length,16,'an unobstructed sky stays visible');
      floor.visible=true;
      floor.material.roughness=.84;
      assert.equal((await draw()).length,16);
      camera.near=1;camera.far=20000;camera.updateProjectionMatrix();
      assert.equal((await draw())[15],Math.fround(850/20000));
      camera.near=.1;camera.far=600;camera.updateProjectionMatrix();
      floor.material.depthWrite=false;
      assert.equal(await draw(),null);
      floor.material.depthWrite=true;
      scene.fog=new TC.Fog(0xaaaaaa,2,16);
      assert.equal(await draw(),null);
      assert.equal(material()[35],0);
      scene.fog=null;
      scene.background=new TC.Color(0x00ff55);
      assert.equal(await draw(),null);
      scene.background=blue;
      sun.position.y=-3;
      assert.equal(await draw(),null);
      assert.equal(material()[35],0);
      sun.position.y=3;
      assert.ok(await draw());
      assert.equal(material()[35],1);
      const box=floor.geometry;
      try{
        for(const segments of [1,2]){
          const plane=new TC.PlaneGeometry(1,1,segments,segments);
          floor.geometry=plane;
          await draw();
          assert.equal(material()[35],segments===1?1:0,'only four corners define a simple panel');
          plane.dispose();
        }
      }finally{floor.geometry=box;}
    }finally{renderer.dispose();}
  }
  floor.geometry.dispose();floor.material.dispose();floor.dispose();
});

// Opaque surfaces may be coalesced into a single instanced draw. Inspect
// every submitted material row, including those after the dynamic offset.
function studioSurfaceRows(device,start){
  const rows=[];
  for(const draw of device.snapshots.slice(start).flat()){
    if(!draw.streams.has(0)||!draw.pipeline.fragment?.targets.length)continue;
    const words=submittedMaterialWords(draw),stride=draw.groups.get(0).group.layout.entries[0].buffer.minBindingSize/4;
    for(let i=0;i<draw.args[1];i++)rows.push({words:words.subarray(i*stride,(i+1)*stride),pipeline:draw.pipeline});
  }
  return rows;
}

test('Studio reuses opaque layouts without sharing emissive values or depth edits',async t=>{
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(55,2,.1,100);
  const box=new TC.BoxGeometry(),red=new TC.MeshLambertMaterial({color:0xff0000}),blue=new TC.MeshLambertMaterial({color:0x0000ff});
  const a=new TC.Mesh(box,red),b=new TC.Mesh(box,blue);
  camera.position.z=4;a.position.x=-1;b.position.x=1;
  scene.add(a,b,new TC.AmbientLight());
  t.after(()=>{renderer.dispose();box.dispose();red.dispose();blue.dispose();});
  const draw=async()=>{
    const start=device.snapshots.length;
    await renderer.renderAsync(scene,camera);
    return studioSurfaceRows(device,start).map(({words,pipeline})=>
      [words[16],words[18],words[61],pipeline.depthStencil.depthWriteEnabled]).sort((x,y)=>y[0]-x[0]);
  };
  const initial=[[1,0,0,true],[0,1,0,true]];
  assert.deepEqual(await draw(),initial);
  blue.emissive.setRGB(0,.5,0);blue.emissiveIntensity=1.5;
  assert.deepEqual(await draw(),[[1,0,0,true],[0,1,.75,true]]);
  red.depthWrite=false;
  assert.deepEqual(await draw(),[[1,0,0,false],[0,1,.75,true]]);
  red.depthWrite=true;blue.emissiveIntensity=0;red.dispose();box.dispose();
  assert.deepEqual(await draw(),initial);
});

test('Studio keeps named glazing local to each mesh when panels share geometry and paint',async t=>{
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(55,2,.1,600);
  const sun=new TC.DirectionalLight(0xffe7bf,3);
  scene.background=new TC.Color(0xb7c8da);
  sun.position.set(0,3,4);camera.position.set(0,1,6);
  const box=new TC.BoxGeometry(),paint=new TC.MeshStandardMaterial({color:0x263339,roughness:.16});
  const left=new TC.Mesh(box,paint),right=new TC.Mesh(box,paint);
  left.position.set(-1,1,0);right.position.set(1,1,0);
  left.scale.set(1.8,2,.1);right.scale.copy(left.scale);
  scene.add(sun,left,right);
  t.after(()=>{renderer.dispose();box.dispose();paint.dispose();});
  const panels=async()=>{
    const start=device.snapshots.length;
    await renderer.renderAsync(scene,camera);
    return studioSurfaceRows(device,start).map(({words})=>[words[39],words[43]]);
  };
  right.name='East window';
  const initial=await panels();
  assert.deepEqual(initial.map(([flag])=>flag),[0,1]);
  assert.equal(initial[0][1],0);
  left.name='Shopfront';right.name='Sign';
  const renamed=await panels();
  assert.deepEqual(renamed.map(([flag])=>flag),[1,0]);
  assert.notEqual(renamed[0][1],initial[1][1],'adjacent panes get distinct rooms');
  scene.remove(left);scene.add(left);renderer.sortObjects=false;
  camera.position.x=.4;left.position.y=1.2;
  assert.deepEqual(await panels(),[renamed[1],renamed[0]],'room follows the mesh through motion and reordering');
  paint.name='Glazing';
  assert.deepEqual(await panels(),[initial[1],renamed[0]]);
  paint.roughness=.65;
  assert.deepEqual(await panels(),[[0,0],[0,0]]);
});

test('Studio infers shop rows from resident glazing and restricts shades to matching batches',async()=>{
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(55,2,.1,600);
  const sun=new TC.DirectionalLight(0xffe7bf,3);
  scene.background=new TC.Color(0xb7c8da);
  sun.position.set(0,3,4);camera.position.set(0,3,11);
  const box=new TC.BoxGeometry();
  const panes=new TC.InstancedMesh(box,new TC.MeshStandardMaterial({color:0x263339,roughness:.16}),3);
  const lamps=new TC.InstancedMesh(box,new TC.MeshStandardMaterial({color:0xffb056,emissive:0xffb056}),3);
  const panel=(y,d=.12)=>new TC.Matrix4().makeScale(2,1.8,d).setPosition(0,y,0);
  for(let i=0;i<3;i++){
    panes.setMatrixAt(i,panel(1.5+i*2.6));
    lamps.setMatrixAt(i,panel(1.5+i*2.6).setPosition(2.5,1.5+i*2.6,0));
  }
  scene.add(sun,panes,lamps);
  const draw=async()=>{
    const start=device.snapshots.length;
    await renderer.renderAsync(scene,camera);
    const words=device.snapshots.slice(start).flat().filter(d=>d.streams.has(0)&&
      d.pipeline.fragment?.module.code.includes('fn window_light')).map(submittedMaterialWords);
    assert.equal(words.length,2);
    words.sort((a,b)=>a[16]-b[16]);
    return words.map(w=>[w[35],w[39],w[43]]);
  };
  try{
    await renderer.init();
    const rows=[[1,2,1.5],[1,-Math.fround(.9),0]];
    assert.deepEqual(await draw(),rows);
    lamps.material.name='Illuminated sign';
    assert.deepEqual(await draw(),[[1,2,1.5],[0,0,0]],'named emitters keep their authored appearance');
    lamps.material.name='';
    const other=new TC.BoxGeometry();
    lamps.geometry=other;
    try{
      assert.deepEqual(await draw(),[[1,2,1.5],[0,0,0]],'the same dimensions alone do not establish a match');
    }finally{lamps.geometry=box;other.dispose();}
    assert.deepEqual(await draw(),rows);
    camera.position.y=4;
    panes.setMatrixAt(0,panel(1.5,1));
    assert.deepEqual(await draw(),rows,'unuploaded edit and a camera move');
    panes.instanceMatrix.needsUpdate=true;
    assert.deepEqual(await draw(),[[1,0,0],[0,0,0]],'thick boxes');
    panes.setMatrixAt(0,panel(4.1));panes.setMatrixAt(2,panel(4.1));
    panes.instanceMatrix.needsUpdate=true;
    assert.deepEqual(await draw(),[[1,1,0],[0,0,0]],'a single row has no inferred storefront');
    panes.count=1;
    assert.deepEqual(await draw(),[[1,0,0],[0,0,0]]);
    panes.material.name='West window';
    assert.deepEqual(await draw(),[[1,1,0],[0,0,0]],'named glazing');
    panes.material.metalness=1;
    assert.deepEqual(await draw(),[[1,0,0],[0,0,0]],'metal');
  }finally{
    renderer.dispose();box.dispose();
    for(const batch of [panes,lamps]){batch.material.dispose();batch.dispose();}
  }
});

test('WebGL source counts use accepted ranges and all instances before any Studio trimming', async () => {
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const device=recordingDevice(), renderer=new Renderer({canvas:canvasFixture().canvas,device});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(45,2,.1,100);
  camera.position.z=4;
  const geometry=new TC.BoxGeometry(),material=new TC.MeshStandardMaterial();
  const boxes=new TC.InstancedMesh(geometry,material,1024);
  for(let i=0;i<boxes.count;i++)boxes.setMatrixAt(i,new TC.Matrix4().makeTranslation(i<128?0:60,0,0));
  scene.add(boxes);
  const draw=async()=>{
    await renderer.renderAsync(scene,camera);
    const {triangles,lines,points}=renderer.info.render;
    return [triangles,lines,points];
  };
  try{
    await renderer.init();
    assert.deepEqual(await draw(),[12*1024,0,0]);
    geometry.setDrawRange(3,12);
    assert.deepEqual(await draw(),[4*1024,0,0]);
    assert.equal(renderer.info.render.calls,1);
    boxes.count=513;
    boxes.frustumCulled=false;
    assert.deepEqual(await draw(),[4*513,0,0]);
    renderer.info.autoReset=false;
    assert.deepEqual(await draw(),[8*513,0,0]);
    assert.equal(renderer.info.render.calls,2);
    renderer.info.reset();
    assert.equal(renderer.info.render.calls,0);
    let before=0,after=0;
    boxes.onBeforeRender=()=>before++;
    boxes.onAfterRender=()=>after++;
    assert.deepEqual(await draw(),[4*513,0,0]);
    assert.deepEqual([before,after],[1,1]);
    renderer.info.autoReset=true;
    boxes.count=0;
    assert.deepEqual(await draw(),[0,0,0]);
    assert.equal(renderer.info.render.calls,0);
    boxes.count=2;
    boxes.material=geometry.groups.map(()=>material);
    geometry.setDrawRange(3,9); // 3 corners from group zero and 6 from group one
    assert.deepEqual(await draw(),[6,0,0]);
    scene.remove(boxes);
    const line=new TC.LineBasicMaterial(),points=new TC.PointsMaterial();
    try{
      geometry.setDrawRange(0,6);
      scene.add(new TC.LineSegments(geometry,line),new TC.Line(geometry,line),new TC.Points(geometry,points));
      assert.deepEqual(await draw(),[0,3+5,6]);
      assert.equal(renderer.info.render.calls,3);
    }finally{line.dispose();points.dispose();}
  }finally{renderer.dispose();boxes.dispose();geometry.dispose();material.dispose();}
});

test('WebGL counts touching groups but excludes disjoint color and shadow ranges', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const Renderer = createWebGLRendererClass(TC, {visualPreset: 'studio', forwardStudio: true});
  const renderer = new Renderer({canvas: canvasFixture().canvas, device: recordingDevice()});
  const scene = new TC.Scene(), camera = new TC.PerspectiveCamera(50, 2, .1, 20);
  const geometry = new TC.BoxGeometry(), material = new TC.MeshStandardMaterial();
  const mesh = new TC.Mesh(geometry, geometry.groups.map(() => material)), sun = new TC.DirectionalLight();
  camera.position.z = 4; sun.position.set(1, 2, 3);
  mesh.castShadow = mesh.receiveShadow = sun.castShadow = true;
  sun.shadow.mapSize.set(16, 8); scene.add(mesh, sun);
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = TC.BasicShadowMap;
  t.after(() => { renderer.dispose(); geometry.dispose(); material.dispose(); sun.shadow.dispose(); });
  const draw = async start => {
    geometry.setDrawRange(start, 6);
    await renderer.renderAsync(scene, camera);
    const {calls, triangles} = renderer.info.render;
    return [calls, triangles];
  };
  assert.deepEqual(await draw(13), [4, 4]);
  assert.deepEqual(await draw(12), [6, 4]);
  assert.deepEqual(await draw(36), [2, 0]);
  assert.deepEqual(await draw(37), [0, 0]);
  renderer.shadowMap.autoUpdate = false;
  assert.deepEqual(await draw(12), [3, 2]);
  assert.deepEqual(await draw(37), [0, 0]);
});

test('WebGL counts requested caster draws across shadow reuse and excludes private Studio passes', async () => {
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(45,2,.1,100);
  const box=new TC.Mesh(new TC.BoxGeometry(),new TC.MeshStandardMaterial()),sun=new TC.DirectionalLight();
  camera.position.z=4;sun.position.set(1,2,3);
  box.castShadow=box.receiveShadow=sun.castShadow=true;
  scene.add(box,sun);
  const draw=async()=>{
    await renderer.renderAsync(scene,camera);
    const {calls,triangles}=renderer.info.render;
    return [calls,triangles];
  };
  try{
    await renderer.init();
    renderer.shadowMap.enabled=true;
    const depthPasses=()=>device.passes.filter(p=>p.desc.label==='f3d-three-shadow').length;
    renderer.shadowMap.autoUpdate=false;
    sun.shadow.needsUpdate=true;
    assert.deepEqual(await draw(),[1,12],'a frozen first frame has no published depth');
    assert.equal(depthPasses(),0);
    assert.equal(sun.shadow.needsUpdate,true);
    sun.shadow.autoUpdate=sun.shadow.needsUpdate=false;
    renderer.shadowMap.needsUpdate=true;
    assert.deepEqual(await draw(),[1,12],'an idle light can skip the first renderer refresh');
    assert.equal(depthPasses(),0);
    assert.equal(renderer.shadowMap.needsUpdate,false);
    renderer.shadowMap.autoUpdate=sun.shadow.autoUpdate=true;
    assert.deepEqual(await draw(),[2,24]);
    assert.deepEqual(await draw(),[2,24],'a physical cache hit is still a source shadow update');
    const before=depthPasses();
    renderer.shadowMap.autoUpdate=false;
    box.position.x=.25;
    sun.shadow.needsUpdate=true;
    assert.deepEqual(await draw(),[1,12]);
    assert.equal(depthPasses(),before);
    assert.equal(sun.shadow.needsUpdate,true,'a global freeze leaves the light request pending');
    renderer.shadowMap.needsUpdate=true;
    assert.deepEqual(await draw(),[2,24]);
    assert.equal(depthPasses(),before+1);
    assert.equal(renderer.shadowMap.needsUpdate,false);
    assert.equal(sun.shadow.needsUpdate,false);
    assert.deepEqual(await draw(),[1,12]);
    renderer.shadowMap.autoUpdate=true;
    sun.shadow.autoUpdate=false;
    assert.deepEqual(await draw(),[1,12]);
    sun.shadow.needsUpdate=true;
    assert.deepEqual(await draw(),[2,24]);
    assert.deepEqual(await draw(),[1,12]);
    sun.shadow.autoUpdate=true;
    renderer.shadowMap.enabled=false;
    assert.deepEqual(await draw(),[1,12],'private Studio shadow work stays outside WebGLInfo');
  }finally{renderer.dispose();sun.shadow.dispose();box.geometry.dispose();box.material.dispose();}
});

test('Studio projects distinct poses once per caster change and skips authored lighting',async()=>{
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const Renderer=createWebGLRendererClass(TC,{visualPreset:'studio',forwardStudio:true});
  const device=recordingDevice(),renderer=new Renderer({canvas:canvasFixture().canvas,device});
  const scene=new TC.Scene(),camera=new TC.PerspectiveCamera(40,2,.1,30);
  const geometry=new TC.BoxGeometry(),material=new TC.MeshStandardMaterial();
  const a=new TC.Mesh(geometry,material),b=new TC.Mesh(geometry.toNonIndexed(),material);
  a.position.x=-1;b.position.x=1;b.scale.x=-1;scene.add(a,b);
  camera.position.set(1,1,5);camera.lookAt(0,0,0);
  const draw=async()=>{
    const start=device.passes.length;
    await renderer.renderAsync(scene,camera);
    return device.passes.slice(start).filter(p=>p.desc.label==='F3D studio shadow');
  };
  try{
    await renderer.init();
    const first=(await draw()).at(-1);
    assert.deepEqual(first.draws.map(d=>[d.indexed,...d.args]),[[true,36,1,0,0,0],[false,36,1,0,1]]);
    assert.equal(first.desc.colorAttachments.length,2,'the same caster pass also stores blocker heights');
    const buffer=first.draws[0].groups.get(0).group.entries[0].resource.buffer;
    const rows=new Float32Array(buffer.data);
    assert.ok(rows[3]<0 && rows[15]>0 && rows[0]===-rows[12]);
    const writes=()=>device.writes.filter(w=>w.buffer===buffer).length;
    const warm=writes();
    camera.position.x=-1;camera.lookAt(0,0,0);
    assert.equal((await draw()).length,0);
    assert.equal(writes(),warm);
    b.position.y=.2;
    assert.equal((await draw()).length,1);
    geometry.index.array[0]=geometry.index.array[1];
    assert.equal((await draw()).length,0);
    geometry.index.needsUpdate=true;
    assert.equal((await draw()).length,1);
    geometry.attributes.position.needsUpdate=true;
    assert.equal((await draw()).length,1);
    scene.add(new TC.DirectionalLight());
    b.position.y=.3;
    assert.equal((await draw()).length,0);
    assert.equal(renderer._dispatcher.entry(scene).bridge.lastRenderMetadata.studioShadow,null);
  }finally{renderer.dispose();geometry.dispose();b.geometry.dispose();material.dispose();}
  const masks=device.textures.filter(t=>t.label==='Studio key mask');
  assert.ok(masks.length>=2 && masks.every(t=>t.destroyed));
  const heights=device.textures.filter(t=>t.label==='Studio key height');
  assert.equal(heights.length,1);
  assert.ok(heights[0].destroyed);
});

test('resize during queued WebGL pipeline creation keeps accepted delivery and latest canvas size', async () => {
  const TC=await import(pathToFileURL(path.join(root,'build/three.module.js')));
  const device=recordingDevice(), {canvas,calls}=canvasFixture(), Renderer=createWebGLRendererClass(TC);
  const renderer=new Renderer({canvas,device});
  const scene=new TC.Scene(), camera=new TC.PerspectiveCamera(50,2,0.1,10);
  camera.position.z=3;
  scene.add(new TC.Mesh(new TC.BoxGeometry(),new TC.MeshBasicMaterial()));
  try{
    await renderer.init();
    const compile=device.createRenderPipelineAsync;
    let resized=false;
    device.createRenderPipelineAsync=async descriptor=>{
      const result=await compile(descriptor);
      if(!resized){
        resized=true;
        renderer.setSize(200,100);
        assert.equal(canvas.width,200);
      }
      return result;
    };
    await renderer.renderAsync(scene,camera);
    assert.ok(resized);
    assert.deepEqual([canvas.width,canvas.height],[200,100]);
    await renderer.renderAsync(scene,camera);
    assert.deepEqual(calls.filter(([k])=>k==='acquire').map(([,t])=>[t.width,t.height]),[[300,150],[200,100]]);
  }finally{renderer.dispose();}
});

test('WebGL fractional >= 1 render targets and odd-viewport canvas quadrants keep valid non-negative viewports', async () => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas: c.canvas, device});
  const scene = new TC.Scene(), camera = new TC.PerspectiveCamera(50, 800 / 457, 0.1, 10);
  camera.position.z = 3;
  scene.add(new TC.Mesh(new TC.BoxGeometry(), new TC.MeshBasicMaterial({color: 0xff0000})));
  await renderer.init();
  try {
    renderer.setPixelRatio(1);
    renderer.setSize(800, 457);
    const rt = new TC.WebGLRenderTarget(400, 228.5);
    renderer.setRenderTarget(rt);
    await renderer.renderAsync(scene, camera);
    const rtPass = device.passes.at(-1);
    assert.equal(rtPass.desc.colorAttachments[0].view.attachment.width, 400);
    assert.equal(rtPass.desc.colorAttachments[0].view.attachment.height, 228);
    // RenderTarget viewport truncates 228.5 -> 228 so vy === 0 (never -1)
    assert.equal(rtPass.viewport, undefined);

    // Upper-half quadrant on odd 457px canvas: Math.round overshoots (457 - 229 - 229 = -1),
    // clips to the visible top rows [0, 0, 400, 228] matching WebGLRenderer scissor alignment.
    renderer.setRenderTarget(null);
    renderer.setViewport(0, 228.5, 400, 228.5);
    renderer.setScissor(0, 228.5, 400, 228.5);
    renderer.setScissorTest(true);
    await renderer.renderAsync(scene, camera);
    assert.deepEqual(device.passes.at(-1).viewport, [0, 0, 400, 228, 0, 1]);
    assert.deepEqual(device.passes.at(-1).scissor, [0, 0, 400, 228]);
    rt.dispose();
  } finally { renderer.dispose(); }
});

test('WebGL composer targets rasterize and scissor in GL rows without changing the transfer function', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture();
  const Renderer = createWebGLRendererClass(TC, {webglComposer: true});
  const renderer = new Renderer({canvas: c.canvas, device});
  const camera = new TC.PerspectiveCamera(50, 2, .1, 10); camera.position.z = 3;
  const mesh = new TC.Mesh(new TC.BoxGeometry(), new TC.MeshBasicMaterial()), scene = new TC.Scene().add(mesh);
  const rt = new TC.WebGLRenderTarget(32, 24, {type: TC.HalfFloatType});
  t.after(() => { rt.dispose(); renderer.dispose(); mesh.geometry.dispose(); mesh.material.dispose(); });
  rt.viewport.set(0, 4, 16, 10); rt.scissor.set(1, 5, 12, 6); rt.scissorTest = true;
  renderer.setRenderTarget(rt);
  await renderer.renderAsync(scene, camera);
  const pass = device.passes.at(-1);
  assert.deepEqual(pass.viewport, [0, 4, 16, 10, 0, 1]);
  assert.deepEqual(pass.scissor, [1, 5, 12, 6]);
  assert.equal(pass.desc.colorAttachments[0].view.attachment.format, 'rgba16float');
  assert.doesNotMatch(pass.draws[0].pipeline.fragment.module.code, /fn f3d_srgb_oetf/);
  const uploads = [];
  device.queue.writeTexture = ({origin}, bytes) => uploads.push([origin.y, ...new Uint16Array(bytes.slice().buffer)]);
  const rows = new Uint16Array([1, 2, 3, 4, 5, 6, 7, 8]);
  await renderer.writeRenderTargetPixelsAsync(rt, rows, {y: 3, width: 1, height: 2});
  await renderer.writeRenderTargetPixelsAsync(rt, rows, {y: 3, width: 1, height: 2, flipY: false});
  assert.deepEqual(uploads, [[3, ...rows], [19, 5, 6, 7, 8, 1, 2, 3, 4]]);
  const to = new TC.WebGLRenderTarget(16, 12, {type: TC.HalfFloatType});
  t.after(() => to.dispose());
  await renderer.copyRenderTargetPixelsAsync(rt, to, {sourceY: 3, y: 1, width: 1, height: 2});
  const {source, destination} = device.canvasCopies.at(-1);
  assert.deepEqual([source.origin.y, destination.origin.y], [3, 1]);
});

test('WebGL composer keeps Phong lighting on the first draw before the first stencil mask', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture();
  const Renderer = createWebGLRendererClass(TC, {webglComposer: true, surfaceLighting: true});
  const renderer = new Renderer({canvas: c.canvas, device});
  const camera = new TC.PerspectiveCamera(50, 2, .1, 10); camera.position.z = 3;
  const mesh = new TC.Mesh(new TC.BoxGeometry(), new TC.MeshPhongMaterial());
  const scene = new TC.Scene().add(mesh, new TC.DirectionalLight());
  const rt = new TC.WebGLRenderTarget(32, 24, {stencilBuffer: true});
  t.after(() => { rt.dispose(); renderer.dispose(); mesh.geometry.dispose(); mesh.material.dispose(); });
  renderer.setRenderTarget(rt);
  renderer.render(scene, camera);
  const {color} = getThreePassState(renderer).buffers;
  color.setMask(false); color.setLocked(true);
  renderer.render(scene, camera);
  color.setLocked(false); color.setMask(true);
  renderer.render(scene, camera);
  await flush(renderer);
  const pipelines = device.passes.flatMap(p => p.draws.map(draw => draw.pipeline));
  assert.equal(pipelines.length, 3);
  assert.deepEqual(pipelines.map(p => p.fragment.targets[0].writeMask ?? 15), [15, 0, 15]);
  assert.ok(pipelines.every(p => p.fragment.module.code.includes('f3dAxial')));
  assert.equal(pipelines[0].fragment.module, pipelines[2].fragment.module);
});

test('WebGL composer rounds direct setters and floors each restored canvas rectangle', async t => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas: c.canvas, device});
  const camera = new TC.PerspectiveCamera(50, 2, .1, 10); camera.position.z = 3;
  const mesh = new TC.Mesh(new TC.BoxGeometry(), new TC.MeshBasicMaterial()), scene = new TC.Scene().add(mesh);
  const rt = new TC.WebGLRenderTarget(72.5, 46.5);
  t.after(() => { rt.dispose(); renderer.dispose(); mesh.geometry.dispose(); mesh.material.dispose(); });
  renderer.setDrawingBufferSize(303, 151, 1.5);
  const rect = new TC.Vector4(1, 3, 101, 51), current = () => renderer.getCurrentViewport(new TC.Vector4()).toArray();
  renderer.setViewport(rect); renderer.setScissor(rect); renderer.setScissorTest(true);
  assert.deepEqual(current(), [2, 5, 152, 77]);
  renderer.render(scene, camera);
  renderer.setRenderTarget(rt);
  assert.deepEqual(current(), rt.viewport.toArray());
  renderer.setRenderTarget(null);
  assert.deepEqual(current(), [1, 4, 151, 76]);
  assert.deepEqual(renderer.getViewport(new TC.Vector4()), rect);
  assert.deepEqual(renderer.getScissor(new TC.Vector4()), rect);
  renderer.render(scene, camera);
  renderer.setViewport(rect); renderer.render(scene, camera);
  renderer.setScissor(rect); renderer.render(scene, camera);
  await flush(renderer);
  const direct = [2, 144, 152, 77], restored = [1, 146, 151, 76];
  const draws = device.passes.filter(p => p.desc.label === 'f3d-animation-draw' && p.draws.length);
  assert.deepEqual(draws.map(p => [p.viewport.slice(0, 4), p.scissor]),
    [[direct, direct], [restored, restored], [direct, restored], [direct, direct]]);
});

test('WebGL offscreen target passes exclude hidden self-sampling meshes and flush prior target reads before later hooks overwrite them', async () => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas: c.canvas, device});
  const scene = new TC.Scene(), camera = new TC.PerspectiveCamera(50, 1, 0.1, 20);
  camera.position.z = 5;
  const rtA = new TC.WebGLRenderTarget(32, 32), rtB = new TC.WebGLRenderTarget(32, 32);
  const makeMirrorMat = (tex) => new TC.ShaderMaterial({
    uniforms: { tDiffuse: { value: tex } },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform sampler2D tDiffuse; varying vec2 vUv; void main(){ gl_FragColor = texture2D(tDiffuse, vUv); }',
  });
  const wall = new TC.Mesh(new TC.PlaneGeometry(2, 2), new TC.MeshBasicMaterial({color: 0xff0000}));
  const mirrorA = new TC.Mesh(new TC.PlaneGeometry(1, 1), makeMirrorMat(rtA.texture));
  const mirrorB = new TC.Mesh(new TC.PlaneGeometry(1, 1), makeMirrorMat(rtB.texture));
  mirrorA.renderOrder = 1; mirrorB.renderOrder = 2;
  scene.add(wall, mirrorA, mirrorB);
  const events = [];
  const origSubmit = device.queue.submit.bind(device.queue);
  device.queue.submit = (cmds) => { events.push('submit'); return origSubmit(cmds); };
  // 1. Visible self-sampling mesh MUST still reject with THREE_TARGET_FEEDBACK
  const badRenderer = new Renderer({canvas: canvasFixture().canvas, device: recordingDevice()});
  try {
    await badRenderer.init();
    badRenderer.setRenderTarget(rtA);
    await assert.rejects(() => badRenderer.renderAsync(scene, camera), {code: 'THREE_TARGET_FEEDBACK'});
  } finally { badRenderer.dispose(); }
  try {
    await renderer.init();
    // 2. Hidden self-sampling mesh (Reflector/CubeCamera pattern) succeeds cleanly
    mirrorA.visible = false;
    renderer.setRenderTarget(rtA);
    await renderer.renderAsync(scene, camera);
    mirrorA.visible = true;
    mirrorB.visible = false;
    renderer.setRenderTarget(rtB);
    await renderer.renderAsync(scene, camera);
    mirrorB.visible = true;

    // 3. Steady-state multi-Reflector pass: mirrorA reads rtA, then mirrorB.onBeforeRender overwrites rtA.
    // mirrorA's canvas draw MUST flush before mirrorB.onBeforeRender runs!
    let inHook = false;
    mirrorA.onBeforeRender = (r, s, cam) => {
      if (inHook) return;
      inHook = true;
      events.push('hookA');
      mirrorA.visible = false;
      const prev = r.getRenderTarget();
      try { r.setRenderTarget(rtA); r.render(s, cam); }
      finally { r.setRenderTarget(prev); mirrorA.visible = true; inHook = false; }
    };
    mirrorB.onBeforeRender = (r, s, cam) => {
      if (inHook) return;
      inHook = true;
      events.push('hookB');
      mirrorB.visible = false;
      const prev = r.getRenderTarget();
      try {
        // Overwrite rtA during mirrorB's hook (mirror-in-mirror reflection pattern)
        mirrorA.visible = false;
        r.setRenderTarget(rtA); r.render(s, cam);
        r.setRenderTarget(rtB); r.render(s, cam);
      } finally {
        mirrorA.visible = true;
        r.setRenderTarget(prev); mirrorB.visible = true; inHook = false;
      }
    };
    renderer.setRenderTarget(null);
    await renderer.renderAsync(scene, camera); // warm up canvas bridge
    events.length = 0;
    await renderer.renderAsync(scene, camera); // steady-state frame
    const idxHookA = events.indexOf('hookA');
    const idxHookB = events.indexOf('hookB');
    assert.ok(idxHookA >= 0 && idxHookB > idxHookA, `expected hookA then hookB, got ${JSON.stringify(events)}`);
    // Between hookA and hookB there must be at least 2 submits: rtA's offscreen pass + flushed canvas draw of mirrorA!
    const submitsBetween = events.slice(idxHookA + 1, idxHookB).filter(e => e === 'submit').length;
    assert.ok(submitsBetween >= 2, `expected mirrorA draw to flush before hookB overwrites rtA, got ${JSON.stringify(events)}`);
  } finally {
    rtA.dispose(); rtB.dispose(); renderer.dispose();
  }
});

test('WebGL mid-pass clearStencil inside onAfterRender executes on the active pass without GPU_CANVAS_REENTRANT', async () => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas: c.canvas, device, stencil: true});
  const scene = new TC.Scene(), camera = new TC.PerspectiveCamera(50, 1, 0.1, 20);
  camera.position.z = 5;
  const mat1 = new TC.MeshBasicMaterial({color: 0xff0000, stencilWrite: true});
  const mat2 = new TC.MeshBasicMaterial({color: 0x00ff00, stencilWrite: true});
  const m1 = new TC.Mesh(new TC.PlaneGeometry(1, 1), mat1);
  const m2 = new TC.Mesh(new TC.PlaneGeometry(1, 1), mat2);
  m1.renderOrder = 1; m2.renderOrder = 2;
  let cleared = 0;
  m1.onAfterRender = (r) => { cleared++; r.clearStencil(); };
  scene.add(m1, m2);
  try {
    await renderer.init();
    await renderer.renderAsync(scene, camera);
    device.passes.length = 0;
    cleared = 0;
    await renderer.renderAsync(scene, camera);
    assert.equal(cleared, 1, 'onAfterRender must run once');
    // Must split into: pass 1 (m1), pass 2 (stencil clear with color load + stencil clear), pass 3 (m2 with load)
    const stencilClearPass = device.passes.find(p =>
      p.desc.colorAttachments[0]?.loadOp === 'load' && p.desc.depthStencilAttachment?.stencilLoadOp === 'clear');
    assert.ok(stencilClearPass, 'expected mid-pass stencil clear pass on active attachment');
  } finally { renderer.dispose(); }
});

test('WebGL queued empty scene cannot draw a mesh that finishes loading during preparation', async () => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas: canvasFixture().canvas, device});
  const scene = new TC.Scene(), group = new TC.Group(), camera = new TC.PerspectiveCamera(50, 1, 0.1, 20);
  camera.position.z = 5;
  scene.add(group);
  const mesh = new TC.Mesh(new TC.BoxGeometry(), new TC.MeshBasicMaterial());
  mesh.position.x = 0.5;
  let calls = 0;
  mesh.onBeforeRender = () => { calls++; };
  const draws = () => device.passes.flatMap(p => p.draws).filter(d => d.indexed).map(d => d.args[0]);
  try {
    await renderer.init();
    const empty = renderer.renderAsync(scene, camera);
    group.add(mesh);
    scene.background = new TC.Color(0x225588);
    await empty;
    assert.deepEqual(draws(), []);
    assert.equal(calls, 0);
    assert.equal(mesh.matrixWorld.elements[12], 0, 'the earlier request cannot project a later child');
    const {f3d} = renderer.info;
    assert.equal(f3d.presentedRenders, 1);
    await renderer.renderAsync(scene, camera);
    assert.deepEqual(draws(), [36]);
    assert.equal(calls, 1);
    assert.equal(mesh.matrixWorld.elements[12], 0.5);
    assert.equal(f3d.presentedRenders, 2);
  } finally { renderer.dispose(); mesh.geometry.dispose(); mesh.material.dispose(); }
});

test('WebGL _drainPending retries cleanly when scene structure changes during async prepare (THREE_SCENE_CHANGED)', async () => {
  const TC = await import(pathToFileURL(path.join(root, 'build/three.module.js')));
  const device = recordingDevice(), c = canvasFixture(), Renderer = createWebGLRendererClass(TC);
  const renderer = new Renderer({canvas: c.canvas, device});
  const scene = new TC.Scene(), camera = new TC.PerspectiveCamera(50, 1, 0.1, 20);
  camera.position.z = 5;
  scene.add(new TC.Mesh(new TC.BoxGeometry(1, 1, 1), new TC.MeshBasicMaterial({color: 0xff0000})));
  // Simulate an async loader adding a mesh to the scene right while the first
  // createRenderPipelineAsync is awaiting (triggering THREE_SCENE_CHANGED inside prepareOnce).
  const origCreatePipelineAsync = device.createRenderPipelineAsync.bind(device);
  let mutatedOnce = false;
  device.createRenderPipelineAsync = async (...args) => {
    const pipeline = await origCreatePipelineAsync(...args);
    if (!mutatedOnce) {
      mutatedOnce = true;
      scene.add(new TC.Mesh(new TC.SphereGeometry(0.5, 8, 6), new TC.MeshBasicMaterial({color: 0x00ff00})));
    }
    return pipeline;
  };
  try {
    await renderer.init();
    await renderer.renderAsync(scene, camera);
    assert.equal(mutatedOnce, true, 'expected mid-prepare scene mutation to fire');
    assert.equal(renderer._deferredError, null, 'retry must not leave a deferred error');
  } finally { renderer.dispose(); }
});
