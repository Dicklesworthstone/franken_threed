/** Public texture preloading over the production native renderer. The existing
 * device seam records uploads, draws and dispatch bindings; it does not run WGSL. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import SourceInfo from '../../upstream/three.js/src/renderers/common/Info.js';
import SourceTextures from '../../upstream/three.js/src/renderers/common/Textures.js';
import {Texture as SourceTexture} from '../../upstream/three.js/src/textures/Texture.js';
import SourceTextureUtils from '../../upstream/three.js/src/renderers/webgpu/utils/WebGPUTextureUtils.js';
import SourceRenderLists from '../../upstream/three.js/src/renderers/common/RenderLists.js';

const N = T.TSL, Renderer = createWebGPURendererClass(T);
const deferred = () => { let resolve; const promise = new Promise(yes => {resolve = yes;}); return {promise, resolve}; };
const drawViews = draw => [...draw.groups.values()].flatMap(({group}) => group.entries)
  .map(entry => entry.resource).filter(resource => resource?.texture);
function fixture(t) {
  const device = geometryDevice(), textures = [], uploads = [], computes = [];
  device.features = new Set();
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureDimension3D: 256,
    maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => {
    const texture = {dimension: '2d', sampleCount: 1, ...descriptor,
      width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
      depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1, uploads: [],
      createView(options = {}) {return {texture: this, ...options};}, destroy() {this.destroyed = true;}};
    textures.push(texture); return texture;
  };
  device.createSampler = descriptor => ({...descriptor});
  device.queue.writeTexture = (destination, data, layout, size) => {
    const upload = {destination, bytes: new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength).slice(), layout, size};
    destination.texture.uploads.push(upload); destination.texture.pixels = upload.bytes.slice(); uploads.push(upload);
  };
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.createComputePipeline = device.createRenderPipeline;
  device.createComputePipelineAsync = async descriptor => device.createComputePipeline(descriptor);
  const encode = device.createCommandEncoder;
  device.createCommandEncoder = () => {
    const encoder = encode(), passes = [], copies = [];
    return {...encoder, beginComputePass(descriptor) {
      const pass = {descriptor, draws: [], groups: new Map(), dispatches: []}; passes.push(pass); computes.push(pass);
      return {setPipeline(value) {pass.pipeline = value;}, setBindGroup(index, group) {pass.groups.set(index, group);},
        dispatchWorkgroups(...size) {pass.dispatches.push(size);}, end() {}};
    }, copyTextureToTexture(source, destination, size) {copies.push({source, destination, size});},
    finish() {return [...encoder.finish(), ...passes, ...(copies.length ? [{draws: [], copies}] : [])];}};
  };
  const submit = device.queue.submit;
  device.queue.submit = commands => {
    for (const passes of commands) for (const pass of passes) for (const {source, destination} of pass.copies ?? [])
      destination.texture.pixels = source.texture.pixels?.slice();
    submit(commands);
  };
  let configuration;
  const canvas = {width: 16, height: 16, style: {}, getContext: () => ({configure(value) {configuration = value;},
    unconfigure() {}, getCurrentTexture: () => device.createTexture({size: [16, 16], format: configuration.format, usage: 16})})};
  const renderer = new Renderer({canvas, device}); renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 10); camera.position.z = 3;
  const geometry = new T.PlaneGeometry(), material = new T.MeshBasicNodeMaterial(), mesh = new T.Mesh(geometry, material);
  mesh.frustumCulled = false; scene.add(mesh);
  t.after(async () => {await renderer.dispose(); geometry.dispose(); material.dispose();});
  return {renderer, device, textures, uploads, computes, scene, camera, material};
}
function data(t, value = 17) {
  const texture = new T.DataTexture(new Uint8Array(16).fill(value), 2, 2);
  texture.needsUpdate = true; t.after(() => texture.dispose()); return texture;
}
function view(renderer, texture) {
  const owner = renderer._getSampledTextureInputs(), lease = owner.captureBinding({texture, isSampledTexture: true});
  let result;
  try {owner.withDispatch([lease], () => {result = owner.resolve(lease);}); return result;} finally {owner.release(lease);}
}

test('initTexture preserves the synchronous initialized prerequisite and upload callback boundary', async t => {
  const f = fixture(t), texture = data(t), events = [];
  let sourceError;
  try {T.Renderer.prototype.initTexture.call({_initialized: false}, texture);} catch (error) {sourceError = error;}
  assert.throws(() => f.renderer.initTexture(texture), error => error.constructor === sourceError.constructor && error.message === sourceError.message);
  assert.equal(f.uploads.length, 0);
  await f.renderer.init();
  texture.onUpdate = function (received) {
    events.push('updated'); assert.equal(this, texture); assert.equal(received, texture);
    assert.equal(f.uploads.length, 1, 'the upload precedes the source callback');
  };
  events.push('before'); assert.equal(f.renderer.initTexture(texture), undefined); events.push('after');
  assert.deepEqual(events, ['before', 'updated', 'after']);
  const first = view(f.renderer, texture);
  texture.image.data.fill(91);
  assert.equal(f.renderer.initTexture(texture), undefined);
  assert.equal(view(f.renderer, texture), first); assert.equal(f.uploads.length, 1);
  assert.deepEqual([...first.texture.uploads[0].bytes], Array(16).fill(17));
  assert.deepEqual(events, ['before', 'updated', 'after']);
});

test('preloaded texture history and residency feed both native graphics and compute', async t => {
  const f = fixture(t), texture = data(t, 39);
  await f.renderer.init(); f.renderer.initTexture(texture);
  const first = view(f.renderer, texture); texture.image.data.fill(201);
  f.material.colorNode = N.texture(texture).rgb;
  await f.renderer.renderAsync(f.scene, f.camera);
  const draw = f.device.snapshots.flat().find(draw => draw.pipeline.vertex.entryPoint === 'main' && draw.streams.size);
  assert.ok(drawViews(draw).some(value => value.texture === first.texture));
  const values = new T.StorageBufferAttribute(new Float32Array(4), 4), output = N.storage(values, 'vec4', 1);
  const kernel = N.Fn(() => {output.element(0).assign(N.textureLoad(texture, N.ivec2(0)));})().compute(1);
  t.after(() => kernel.dispose());
  await f.renderer.computeAsync(kernel); await f.renderer.waitForGPU();
  const sampled = [...f.computes.at(-1).groups.values()].flatMap(group => group.entries).map(entry => entry.resource);
  assert.ok(sampled.some(value => value?.texture === first.texture));
  assert.equal(f.uploads.length, 1); assert.deepEqual([...f.uploads[0].bytes], Array(16).fill(39));
  assert.equal(f.renderer.info.memoryMap.get(texture), 16);
  assert.equal(f.renderer.info.memory.textures, 1);
});

test('preloading during queued draw preparation keeps earlier and later accepted upload versions', async t => {
  const f = fixture(t), texture = data(t, 23), gate = deferred(), started = deferred();
  await f.renderer.init(); f.material.colorNode = N.texture(texture).rgb;
  const pipeline = f.device.createRenderPipelineAsync.bind(f.device);
  f.device.createRenderPipelineAsync = async descriptor => {started.resolve(); await gate.promise; return pipeline(descriptor);};
  const firstDraw = f.renderer.renderAsync(f.scene, f.camera); await started.promise;
  const events = []; texture.image.data.fill(73); texture.needsUpdate = true;
  texture.onUpdate = () => events.push('updated');
  assert.equal(f.renderer.initTexture(texture), undefined); events.push('returned');
  assert.deepEqual(events, ['updated', 'returned']);
  const preloaded = view(f.renderer, texture);
  const secondDraw = f.renderer.renderAsync(f.scene, f.camera); texture.image.data.fill(149);
  gate.resolve(); await Promise.all([firstDraw, secondDraw]);
  const draws = f.device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main' && draw.streams.size);
  assert.equal(draws.length, 2);
  const selected = draws.map(draw => drawViews(draw).find(value => value.texture.uploads.length)?.texture);
  assert.notEqual(selected[0], selected[1]); assert.equal(selected[1], preloaded.texture);
  assert.deepEqual(selected.map(texture => [...texture.uploads.at(-1).bytes]), [Array(16).fill(23), Array(16).fill(73)]);
});

test('initTextureAsync retains the deprecated alias and reads input after initialization', async t => {
  const f = fixture(t), texture = data(t, 11), gate = deferred(), warnings = [];
  t.mock.method(console, 'warn', (...args) => warnings.push(args));
  const init = f.renderer.init.bind(f.renderer);
  f.renderer.init = async () => {await gate.promise; return init();};
  const pending = f.renderer.initTextureAsync(texture);
  assert.ok(pending instanceof Promise); assert.equal(f.uploads.length, 0);
  texture.image.data.fill(81); gate.resolve(); assert.equal(await pending, undefined);
  assert.deepEqual([...f.uploads[0].bytes], Array(16).fill(81));
  await f.renderer.initTextureAsync(texture);
  assert.equal(f.uploads.length, 1); assert.equal(warnings.length, 1);
  assert.match(warnings[0].join(' '), /initTextureAsync\(\).*deprecated.*initTexture\(\)/);
});

test('storage, target, depth and framebuffer preloads use their existing allocation owners', async t => {
  const f = fixture(t); await f.renderer.init();
  const target = new T.RenderTarget(2, 2, {depthBuffer: false}), storage = new T.StorageTexture(2, 2);
  const depth = new T.DepthTexture(2, 2, T.UnsignedIntType), framebuffer = new T.FramebufferTexture(2, 2);
  framebuffer.type = T.HalfFloatType;
  t.after(() => {target.dispose(); storage.dispose(); depth.dispose(); framebuffer.dispose();});
  for (const texture of [storage, target.texture, depth, framebuffer]) {
    let callbacks = 0; texture.onUpdate = () => {callbacks++;};
    assert.equal(f.renderer.initTexture(texture), undefined);
    const first = view(f.renderer, texture), allocations = f.textures.length;
    f.renderer.initTexture(texture); assert.equal(view(f.renderer, texture), first);
    assert.equal(f.textures.length, allocations); assert.equal(callbacks, 0);
  }
  assert.equal(framebuffer.type, T.UnsignedByteType); assert.equal(f.uploads.length, 0);
});

for (const [kind, make] of [
  ['storage', () => new T.StorageTexture(4, 2)],
  ['depth', () => new T.DepthTexture(4, 2, T.UnsignedShortType)],
  ['framebuffer', () => Object.assign(new T.FramebufferTexture(4, 2), {type: T.HalfFloatType})],
  ['target color', () => new T.RenderTarget(4, 2, {depthBuffer: false}).texture],
]) test(kind + ' Info matches r186 across preload, rebind, disposal and reuse', async t => {
  const {device, renderer} = fixture(t); await renderer.init();
  const input = make(), oracle = make(), source = sourceTextureOwner(t, device);
  const state = (info, texture) => [info.memory.textures, info.memory.texturesSize, info.memory.total,
    info.memory.renderTargets, info.memoryMap.get(texture)];
  const compare = () => assert.deepEqual(state(renderer.info, input), state(source.info, oracle));
  const update = () => {source.update(oracle); renderer.initTexture(input); compare();};
  const dispose = () => {oracle.dispose(); input.dispose(); compare();};
  t.after(() => {input.renderTarget?.dispose(); oracle.renderTarget?.dispose();});
  update(); update();
  view(renderer, input); compare();
  input.needsUpdate = oracle.needsUpdate = true;
  if (kind === 'storage') {
    let failure;
    try { source.update(oracle); } catch (error) { failure = error; }
    assert.match(failure.message, /Texture already initialized/);
    assert.throws(() => renderer.initTexture(input), {name: failure.name, message: failure.message});
    compare();
  } else update();
  dispose(); update(); dispose();
});

test('rendering a preloaded target adopts its attachment once without a second Info charge', async t => {
  const {renderer} = fixture(t); await renderer.init();
  const target = new T.RenderTarget(4, 2, {depthBuffer: false}); t.after(() => target.dispose());
  const {memory} = renderer.info;
  const state = () => [memory.renderTargets, memory.textures, memory.texturesSize];
  renderer.initTexture(target.texture);
  assert.deepEqual(state(), [0, 1, 32]);
  renderer.setRenderTarget(target);
  renderer.clear();
  await renderer.waitForGPU();
  assert.deepEqual(state(), [1, 1, 32]);
  renderer.initTexture(target.texture);
  assert.deepEqual(state(), [1, 1, 32]);
  renderer.setRenderTarget(null); target.dispose();
  assert.deepEqual(state(), [0, 0, 0]);
});

test('immediate disposal of one preloaded color leaves its sibling and future target reads usable', async t => {
  const {renderer, device} = fixture(t);
  Object.assign(device.limits, {maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32});
  await renderer.init();
  const target = new T.RenderTarget(4, 2, {count: 2, depthBuffer: false}); t.after(() => target.dispose());
  const [first, second] = target.textures, {memory, memoryMap} = renderer.info;
  const state = () => [memory.renderTargets, memory.textures, memory.texturesSize, memoryMap.get(first), memoryMap.get(second)];
  renderer.initTexture(first); renderer.initTexture(second);
  assert.deepEqual(state(), [0, 2, 64, 32, 32]);
  first.dispose();
  assert.deepEqual(state(), [0, 1, 32, undefined, 32]);
  renderer.initTexture(first);
  await renderer.waitForGPU();
  assert.deepEqual(state(), [0, 2, 64, 32, 32]);
  renderer.setRenderTarget(target); renderer.clear(); await renderer.waitForGPU();
  assert.deepEqual(state(), [1, 2, 64, 32, 32]);
  renderer.setRenderTarget(null); target.dispose();
  assert.deepEqual(state(), [0, 0, 0, undefined, undefined]);
});

for (const samples of [0, 4]) test('disposing one rendered color preserves its sibling and target at samples=' + samples, async t => {
  const {renderer, device, textures} = fixture(t);
  Object.assign(device.limits, {maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32});
  await renderer.init();
  const target = new T.RenderTarget(4, 2, {count: 2, depthBuffer: false, samples});
  t.after(() => target.dispose());
  const [first, second] = target.textures, {memory, memoryMap} = renderer.info;
  const state = () => [memory.renderTargets, memory.textures, memory.texturesSize, memoryMap.get(first), memoryMap.get(second)];
  renderer.setRenderTarget(target); renderer.clear(); renderer.setRenderTarget(null);
  await renderer.waitForGPU();
  const a = view(renderer, first).texture, b = view(renderer, second).texture;
  const inputs = renderer._getSampledTextureInputs(), old = inputs.captureBinding({texture: first, isSampledTexture: true});
  const versions = [first.version, second.version], allocated = textures.length, gate = deferred();
  const bytes = renderer._targets.allocatedBytes;
  device.completion = gate.promise;
  try {
    first.dispose();
    assert.deepEqual(state(), [1, 1, 32, undefined, 32]);
    assert.equal(textures.length, allocated, 'disposal must not allocate');
    assert.throws(() => inputs.withDispatch([old], () => inputs.resolve(old)), {code: 'THREE_TARGET_STALE'});
    assert.equal(view(renderer, second).texture, b);
    assert.deepEqual(state(), [1, 1, 32, undefined, 32]);
    renderer.initTexture(first);
    assert.notEqual(view(renderer, first).texture, a);
    assert.deepEqual(state(), [1, 2, 64, 32, 32]);
    assert.ok(!a.destroyed && !b.destroyed);
    assert.ok(renderer._targets.allocatedBytes > bytes);
  } finally { inputs.release(old); gate.resolve(); }
  await renderer.waitForGPU();
  assert.ok(a.destroyed && !b.destroyed);
  assert.equal(renderer._targets.allocatedBytes, bytes);
  second.dispose();
  renderer.setRenderTarget(target); renderer.clear(); renderer.setRenderTarget(null);
  await renderer.waitForGPU();
  assert.deepEqual([first.version, second.version], versions);
  assert.deepEqual(state(), [1, 2, 64, 32, 32]);
  first.dispose(); renderer.initTexture(first);
  second.dispose(); renderer.initTexture(second);
  target.dispose();
  await renderer.waitForGPU();
  assert.deepEqual(state(), [0, 0, 0, undefined, undefined]);
  assert.equal(renderer._targets.allocatedBytes, 0);
});

for (const samples of [0, 4]) test('initTexture consumes only the requested rendered color version at samples=' + samples, async t => {
  const {renderer, device, textures} = fixture(t);
  Object.assign(device.limits, {maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32});
  const target = new T.RenderTarget(4, 2, {count: 2, samples});
  const [a, b] = target.textures;
  t.after(() => target.dispose());
  await renderer.init();
  renderer.setRenderTarget(target); renderer.clear(); renderer.setRenderTarget(null);
  await renderer.waitForGPU();
  const raw = texture => {
    const owner = renderer._targets, source = owner.captureNativeTexture(texture, {sampled: false});
    let result;
    owner.withNativeTexture(source, native => {result = native;});
    return result;
  };
  const first = raw(a), second = raw(b), before = textures.length;
  const bytes = renderer._targets.allocatedBytes, memory = {...renderer.info.memory};
  a.needsUpdate = b.needsUpdate = true;
  assert.equal(raw(b), second);
  renderer.initTexture(b);
  const changed = raw(b);
  assert.notEqual(changed, second);
  assert.equal(raw(a), first);
  renderer.initTexture(b);
  assert.equal(raw(b), changed);
  assert.equal(textures.length - before, samples ? 2 : 1);
  renderer.initTexture(a);
  assert.notEqual(raw(a), first);
  assert.equal(raw(b), changed);
  await renderer.waitForGPU();
  assert.ok(first.destroyed && second.destroyed && !changed.destroyed);
  assert.equal(renderer._targets.allocatedBytes, bytes);
  assert.deepEqual(renderer.info.memory, memory);
});

test('disposing a preloaded attachment still reports its outstanding allocation error', async t => {
  const {renderer, device} = fixture(t); await renderer.init();
  const target = new T.RenderTarget(4, 2, {depthBuffer: false}); t.after(() => target.dispose());
  const report = deferred(), pop = device.popErrorScope.bind(device);
  let first = true;
  device.popErrorScope = () => {
    const result = pop();
    if (!first) return result;
    first = false; return report.promise;
  };
  renderer.initTexture(target.texture);
  target.texture.dispose();
  report.resolve({message: 'preload allocation'});
  await assert.rejects(renderer.waitForGPU(), /preload allocation/);
});

for (const when of ['before', 'during', 'before rejected']) test('submitted source draw preserves completion across target disposal ' +
  when + ' GPU wait', async t => {
  const {renderer, device, scene, camera, material} = fixture(t);
  const target = new T.RenderTarget(4, 2, {depthBuffer: false}), gate = deferred();
  const failure = when === 'before rejected' ? new Error('queue completion failed') : null;
  t.after(() => target.dispose());
  await renderer.init();
  renderer.setRenderTarget(target); renderer.clear(); renderer.setRenderTarget(null);
  await renderer.waitForGPU();
  material.colorNode = N.texture(target.texture).rgb;
  device.completion = gate.promise;
  let wait, settled = false;
  try {
    await renderer.renderAsync(scene, camera);
    if (when !== 'during') target.dispose();
    wait = renderer.waitForGPU().then(() => {settled = true;}, error => {settled = error;});
    if (when === 'during') target.dispose();
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(settled, false);
  } finally { gate.resolve(failure ? Promise.reject(failure) : undefined); await wait; }
  assert.equal(settled, failure ?? true);
  if (failure) return;
  renderer.initTexture(target.texture); await renderer.waitForGPU();
  assert.equal(renderer.info.memoryMap.get(target.texture), 32);
  target.texture.dispose();
});

for (const point of ['push', 'view', 'pop']) test('storage preload unwinds a failed ' + point + ' on a borrowed device', async t => {
  const {renderer, device, textures} = fixture(t); await renderer.init();
  const texture = new T.StorageTexture(4, 2); t.after(() => texture.dispose());
  const stack = ['caller'], failure = new Error(point), create = device.createTexture;
  let pops = 0;
  device.pushErrorScope = filter => {
    if (point === 'push' && filter === 'validation') throw failure;
    stack.push(filter);
  };
  device.popErrorScope = () => {
    const filter = stack.pop(); pops++;
    if (filter === 'validation') {
      if (point === 'pop') throw failure;
      return Promise.resolve(null);
    }
    return Promise.reject(new Error('late scope'));
  };
  device.createTexture = descriptor => {
    const allocation = create(descriptor);
    if (point === 'view') allocation.createView = () => { throw failure; };
    return allocation;
  };
  assert.throws(() => renderer.initTexture(texture), error => error === failure);
  assert.deepEqual(stack, ['caller']);
  assert.equal(pops, point === 'push' ? 1 : 2);
  const allocated = textures.filter(value => value.label === 'f3d-storage-texture');
  assert.equal(allocated.length, point === 'push' ? 0 : 1);
  assert.ok(allocated.every(value => value.destroyed));
  assert.equal(renderer.info.memory.textures, 0);
  assert.equal(renderer.info.memoryMap.has(texture), false);
});

test('requested versions upload again and disposal releases preloaded residency', async t => {
  const f = fixture(t), texture = data(t, 31); await f.renderer.init();
  f.renderer.initTexture(texture); const first = view(f.renderer, texture).texture;
  texture.image.data.fill(47); texture.needsUpdate = true;
  f.renderer.initTexture(texture); const second = view(f.renderer, texture).texture;
  assert.notEqual(second, first); assert.deepEqual([...second.uploads[0].bytes], Array(16).fill(47));
  texture.dispose(); await f.renderer.waitForGPU(); assert.equal(second.destroyed, true);
  texture.image.data.fill(59); f.renderer.initTexture(texture);
  const reused = view(f.renderer, texture).texture;
  assert.notEqual(reused, second); assert.deepEqual([...reused.uploads[0].bytes], Array(16).fill(59));
});

test('native data preloads keep full two-dimensional uploads and accepted partial array layers', async t => {
  const f = fixture(t), ordinary = data(t, 13); await f.renderer.init();
  f.renderer.initTexture(ordinary);
  ordinary.image.data.fill(41); ordinary.addUpdateRange(0, 4); ordinary.needsUpdate = true;
  f.renderer.initTexture(ordinary);
  assert.deepEqual([...view(f.renderer, ordinary).texture.uploads[0].bytes], Array(16).fill(41));
  assert.deepEqual(ordinary.updateRanges, [{start: 0, count: 4}], 'native 2D upload does not consume WebGL row ranges');
  const array = new T.DataArrayTexture(new Uint8Array(32).fill(19), 2, 2, 2);
  array.needsUpdate = true; t.after(() => array.dispose()); f.renderer.initTexture(array);
  array.addUpdateRange(0, 4);
  const row = array.updateRanges[0];
  Object.defineProperty(row, 'start', {get() { assert.fail('WebGPU must not inspect WebGL rows'); }});
  array.image.data.fill(83); array.addLayerUpdate(1); array.needsUpdate = true;
  f.renderer.initTexture(array);
  const bytes = view(f.renderer, array).texture.uploads[0].bytes;
  assert.deepEqual([...bytes], [...Array(16).fill(19), ...Array(16).fill(83)]);
  assert.equal(f.renderer.info.memoryMap.get(array), 32);
  assert.equal(f.renderer.info.memory.texturesSize, 48);
  assert.equal(array.layerUpdates.size, 0, 'the acknowledged source layer request is consumed');
  assert.equal(array.updateRanges[0], row);
});

test('native compressed layer updates preserve pending WebGL row requests', async t => {
  const f = fixture(t);
  f.device.features.add('texture-compression-bc');
  await f.renderer.init();
  const pixels = new Uint8Array(32).fill(11);
  const texture = new T.CompressedArrayTexture([{width: 4, height: 4, data: pixels}], 4, 4, 2, T.RGBA_S3TC_DXT5_Format);
  t.after(() => texture.dispose());
  texture.addUpdateRange(0, 4); texture.needsUpdate = true;
  f.renderer.initTexture(texture);
  pixels.fill(37); texture.addLayerUpdate(1); texture.needsUpdate = true;
  f.renderer.initTexture(texture);
  assert.deepEqual([...view(f.renderer, texture).texture.uploads[0].bytes], [...Array(16).fill(11), ...Array(16).fill(37)]);
  assert.deepEqual(texture.updateRanges, [{start: 0, count: 4}]);
  assert.equal(texture.layerUpdates.size, 0);
});

function pendingCanvas(t) {
  const gate = deferred(); let captures = 0, closed = 0;
  class Canvas {constructor() {this.width = this.height = 2;}}
  class Bitmap extends Canvas {close() {closed++;}}
  const replacements = {OffscreenCanvas: Canvas, ImageBitmap: Bitmap,
    createImageBitmap: () => {captures++; return gate.promise;}};
  for (const [name, value] of Object.entries(replacements)) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, {configurable: true, writable: true, value});
    t.after(() => {if (previous) Object.defineProperty(globalThis, name, previous); else delete globalThis[name];});
  }
  const image = new Canvas(), texture = new T.CanvasTexture(image); t.after(() => texture.dispose());
  return {texture, image, gate, Bitmap, get captures() {return captures;}, get closed() {return closed;}};
}

test('a native draw copies the decoded image directly before the application can replace its pixels', async t => {
  const f = fixture(t); await f.renderer.init();
  class Image {
    width = 2; height = 2; naturalWidth = 2; naturalHeight = 2; complete = true; value = 17;
  }
  const old = Object.getOwnPropertyDescriptor(globalThis, 'HTMLImageElement');
  Object.defineProperty(globalThis, 'HTMLImageElement', {configurable: true, value: Image});
  t.after(() => {if (old) Object.defineProperty(globalThis, 'HTMLImageElement', old); else delete globalThis.HTMLImageElement;});
  const image = new Image(), texture = new T.Texture(image), copies = [];
  t.after(() => texture.dispose());
  texture.generateMipmaps = false; texture.needsUpdate = true;
  f.material.colorNode = N.texture(texture).rgb;
  f.device.queue.copyExternalImageToTexture = ({source}, {texture: gpu}) => {
    assert.equal(source, image); gpu.value = source.value; copies.push(gpu);
  };
  f.renderer.render(f.scene, f.camera);
  assert.equal(copies.length, 1);
  image.value = 93;
  f.renderer.render(f.scene, f.camera);
  assert.equal(copies.length, 1);
  texture.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(copies.map(gpu => gpu.value), [17, 93]);
  await f.renderer.waitForGPU();
  assert.deepEqual(f.device.snapshots.flat().flatMap(draw => drawViews(draw)
    .filter(v => copies.includes(v.texture)).map(v => v.texture.value)), [17, 17, 93]);
});

for (const hook of [false, true]) test(`initTexture uploads a ready canvas once before the first draw (hook=${hook})`, async t => {
  const f = fixture(t); await f.renderer.init();
  const pending = pendingCanvas(t), {texture, image} = pending;
  texture.generateMipmaps = false; image.value = 17;
  const events = [];
  f.device.queue.copyExternalImageToTexture = ({source}, {texture: gpu}) => {
    assert.equal(source, image); gpu.value = source.value; events.push(gpu.value);
  };
  if (hook) texture.onUpdate = function (value) {
    assert.equal(this, texture); assert.equal(value, texture); events.push('hook');
  };
  assert.equal(f.renderer.initTexture(texture), undefined);
  assert.deepEqual(events, hook ? [17, 'hook'] : [17]);
  const first = view(f.renderer, texture).texture;
  image.value = 93; f.renderer.initTexture(texture);
  f.material.colorNode = N.texture(texture).rgb;
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  assert.ok(f.device.snapshots.flat().some(draw => drawViews(draw).some(v => v.texture === first)));
  assert.equal(first.value, 17); assert.deepEqual(events, hook ? [17, 'hook'] : [17]);
  texture.needsUpdate = true; await f.renderer.initTextureAsync(texture);
  assert.equal(view(f.renderer, texture).texture.value, 93);
  assert.deepEqual(events, hook ? [17, 'hook', 93, 'hook'] : [17, 93]);
  assert.equal(pending.captures, 0); assert.equal(texture.image, image);
});

for (const hook of [false, true]) test(`compileAsync uploads a canvas before progress and preserves it for the first draw (hook=${hook})`, async t => {
  const f = fixture(t); await f.renderer.init();
  const pending = pendingCanvas(t), {texture, image} = pending, events = [];
  texture.generateMipmaps = false; image.value = 17;
  f.material.colorNode = N.texture(texture).rgb;
  f.device.queue.copyExternalImageToTexture = ({source}, {texture: gpu}) => {
    assert.equal(source, image); gpu.value = source.value; events.push(gpu.value);
  };
  if (hook) texture.onUpdate = function (input) {
    assert.equal(this, texture); assert.equal(input, texture);
    assert.equal(f.renderer._isPreCompiling, true); events.push('hook');
  };
  const compile = () => f.renderer.compileAsync(f.scene, f.camera, null, ({loaded, total}) => {
    events.push([loaded, total]); image.value = 93;
  });
  await compile();
  assert.deepEqual(events.splice(0), hook ? [17, 'hook', [1, 1]] : [17, [1, 1]]);
  await compile();
  assert.deepEqual(events.splice(0), [[1, 1]]);
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  const first = view(f.renderer, texture).texture;
  assert.ok(f.device.snapshots.flat().some(draw => drawViews(draw).some(v => v.texture === first)));
  assert.equal(first.value, 17); assert.deepEqual(events, []);
  texture.needsUpdate = true; await compile();
  assert.deepEqual(events, hook ? [93, 'hook', [1, 1]] : [93, [1, 1]]);
  assert.equal(view(f.renderer, texture).texture.value, 93);
  assert.equal(pending.captures, 0);
});

test('rejecting a pending compute image releases its later bitmap without publishing upload history', async t => {
  const f = fixture(t); await f.renderer.init();
  const pending = pendingCanvas(t), {texture, image, gate, Bitmap} = pending;
  const inputs = f.renderer._getSampledTextureInputs();
  assert.throws(() => inputs.captureDispatch(() => {
    const lease = inputs.captureBinding({texture, isSampledTexture: true});
    try { inputs.resolve(lease); } finally { inputs.release(lease); }
  }), {code: 'THREE_COMPUTE_TEXTURE_NOT_READY'});
  assert.equal(pending.captures, 1); assert.equal(f.uploads.length, 0);
  assert.deepEqual(f.renderer._getSampledTextureInputs().diagnostics, {textures: 0, versions: 0, snapshotBytes: 0});
  gate.resolve(new Bitmap()); await gate.promise; await Promise.resolve();
  assert.equal(pending.closed, 1, 'a rejected pending capture retires its private bitmap');
  assert.equal(texture.image, image, 'the application image is retained');
});

for (const compute of [false, true]) for (const lost of [false, true])
test(`${compute ? 'compute' : 'draw'} and a following compileAsync stop before bitmap delivery on ${lost ? 'device loss' : 'disposal'}`, async t => {
  const f = fixture(t); await f.renderer.init();
  const pending = pendingCanvas(t), {texture, image, gate, Bitmap} = pending;
  f.renderer.onDeviceLost = () => {};
  f.material.colorNode = N.texture(texture).rgb;
  let updates = 0, results, disposed = false;
  // A hook present at scene capture requires a synchronous direct copy.
  // Exercise the deferred bitmap and a hook installed while it is pending.
  const updated = () => {updates++;};
  if (compute) texture.onUpdate = updated;
  const inputs = f.renderer._getSampledTextureInputs(), submissions = f.device.submissions.length;
  let first;
  if (compute) {
    const output = N.storage(new T.StorageBufferAttribute(new Float32Array(4), 4), 'vec4', 1);
    const node = N.Fn(() => {output.element(0).assign(N.textureLoad(texture, N.ivec2(0)));})().compute(1);
    t.after(() => node.dispose());
    first = f.renderer.computeAsync(node);
  } else first = f.renderer.renderAsync(f.scene, f.camera);
  const operation = Promise.allSettled([first,
    f.renderer.compileAsync(f.scene, f.camera)]).then(values => {results = values;});
  const turn = () => new Promise(resolve => setImmediate(resolve));
  try {
    await turn();
    assert.equal(pending.captures, 1); assert.equal(inputs.diagnostics.snapshotBytes, 16);
    assert.equal(results, undefined); assert.ok(f.renderer._drain);
    if (!compute) texture.onUpdate = updated;
    if (lost) f.device.lose();
    else f.renderer.dispose().then(() => {disposed = true;});
    await turn();
    assert.ok(results, 'renderer work is still waiting for the host');
    for (const result of results) {
      assert.equal(result.status, 'rejected');
      assert.equal(result.reason.code, lost ? 'GPU_CANVAS_DEVICE_LOST' : 'F3D_RENDERER_DISPOSED');
    }
    if (!lost) assert.equal(disposed, true);
    assert.equal(f.renderer._drain, null);
    assert.equal(f.renderer._pending.length, 0);
    assert.equal(f.renderer._nodeCaptureBytes, 0);
    assert.equal(inputs.diagnostics.snapshotBytes, 0);
  } finally {
    gate.resolve(new Bitmap()); await operation; await turn();
  }
  assert.equal(pending.closed, 1); assert.equal(texture.image, image);
  assert.equal(updates, 0); assert.equal(f.device.submissions.length, submissions);
});

test('an active renderer reports the original bitmap failure', async t => {
  const f = fixture(t); await f.renderer.init();
  const {texture, gate} = pendingCanvas(t), error = new Error('bitmap failed');
  f.material.colorNode = N.texture(texture).rgb;
  const render = f.renderer.renderAsync(f.scene, f.camera);
  await Promise.resolve();
  gate.resolve(Promise.reject(error));
  await assert.rejects(render, cause => cause === error);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

function sourceTextureOwner(t, device) {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'GPUTextureUsage');
  Object.defineProperty(globalThis, 'GPUTextureUsage', {configurable: true, value: {COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16}});
  t.after(() => {if (previous) Object.defineProperty(globalThis, 'GPUTextureUsage', previous); else delete globalThis.GPUTextureUsage;});
  const data = new WeakMap(), operations = [];
  const backend = {device, get(texture) {let value = data.get(texture); if (!value) data.set(texture, value = {}); return value;},
    delete: texture => data.delete(texture), utils: {getPreferredCanvasFormat: () => 'bgra8unorm',
      getTextureSampleData: () => ({samples: 1, primarySamples: 1, isMSAA: false})}};
  const gpu = new SourceTextureUtils(backend);
  Object.assign(backend, {createDefaultTexture(texture) {gpu.createDefaultTexture(texture); operations.push('default');},
    createTexture(texture, options) {gpu.createTexture(texture, options); operations.push('allocate');},
    updateTexture() {operations.push('upload');}, generateMipmaps() {operations.push('mips');},
    destroyTexture: (texture, isDefault) => gpu.destroyTexture(texture, isDefault)});
  const info = new SourceInfo();
  const owner = new SourceTextures({getRenderTarget: () => null}, backend, info);
  return {update: texture => owner.updateTexture(texture), view: texture => backend.get(texture).texture, operations, info};
}

test('lost device retires texture allocations without disposing the public r186 images', async t => {
  const {renderer, device, textures} = fixture(t);
  await renderer.init();
  const source = sourceTextureOwner(t, device);
  const images = () => [data(t), new T.StorageTexture(4, 2), new T.DepthTexture(4, 2, T.UnsignedShortType),
    Object.assign(new T.FramebufferTexture(4, 2), {type: T.HalfFloatType})];
  const actual = images(), expected = images();
  const state = (info, inputs) => [info.memory.textures, info.memory.texturesSize,
    ...inputs.map(texture => info.memoryMap.get(texture))];
  const compare = () => assert.deepEqual(state(renderer.info, actual), state(source.info, expected));
  expected.forEach(source.update);
  const start = textures.length;
  for (const texture of actual) {
    renderer.initTexture(texture);
    texture.addEventListener('dispose', compare);
  }
  await renderer.waitForGPU();
  assert.ok(textures.length > start);
  compare();
  renderer.onDeviceLost = compare;
  device.lose();
  await device.lost;
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(textures.slice(start).every(texture => texture.destroyed));
  compare();
  for (const [i, texture] of actual.entries()) {
    expected[i].dispose(); texture.dispose(); compare();
    texture.removeEventListener('dispose', compare);
  }
});

test('sampled Info follows r186 public texture lifetimes across versions and shared uploads', async t => {
  const {renderer, device} = fixture(t); await renderer.init();
  const source = sourceTextureOwner(t, device), actual = renderer.info, expected = source.info;
  const pair = [data(t), data(t)], aliases = pair.map(texture => texture.clone());
  const state = (info, i) => [info.memory.textures, info.memory.texturesSize, info.memory.total,
    info.memoryMap.get(pair[i]), info.memoryMap.get(aliases[i])];
  const compare = () => assert.deepEqual(state(actual, 0), state(expected, 1));
  const update = ([input, oracle]) => {source.update(oracle); renderer.initTexture(input); compare();};
  const events = [[], []];
  pair.forEach((texture, i) => {
    texture.generateMipmaps = true;
    texture.onUpdate = () => events[i].push(state(i ? expected : actual, i));
  });
  update(pair); update(pair);
  pair.forEach(texture => {texture.needsUpdate = true;}); update(pair);
  update(aliases);
  pair.forEach(texture => texture.dispose()); compare();
  update(pair);
  assert.deepEqual(events[0], events[1]);
  aliases.forEach(texture => texture.dispose()); compare();
  pair.forEach(texture => texture.dispose()); compare();
});

test('sampled Info publishes only after a successful upload callback and resets on renderer disposal', async t => {
  const {renderer} = fixture(t), texture = data(t); await renderer.init();
  const {info} = renderer, failure = new Error('failed update');
  texture.onUpdate = () => { throw failure; };
  assert.throws(() => renderer.initTexture(texture), error => error === failure);
  assert.equal(info.memory.textures, 0);
  texture.onUpdate = null; texture.needsUpdate = true;
  renderer.initTexture(texture);
  assert.equal(info.memoryMap.get(texture), 16);
  await renderer.dispose(); texture.dispose();
  assert.equal(info.memoryMap.has(texture), false);
  assert.equal(info.memory.textures, 0);
  assert.equal(info.memory.texturesSize, 0);
});

for (const array of [false, true]) test(`onAfterRender sees the sampled lifetime and can request the same layer again (array=${array})`, async t => {
  const f = fixture(t); await f.renderer.init();
  const input = array ? layeredInput('array') : data(t), {memoryMap} = f.renderer.info;
  if (array) { t.after(() => input.dispose()); input.addLayerUpdate(1); }
  const size = input.image.data.byteLength, seen = [];
  f.material.colorNode = (array ? N.texture(input, N.vec2(.5)).depth(N.int(1)) : N.texture(input)).rgb;
  f.scene.children[0].onAfterRender = () => {
    seen.push([memoryMap.get(input), input.layerUpdates?.size ?? 0]);
    // Re-requesting the same layer must not be consumed by a delayed upload.
    if (array) input.addLayerUpdate(1);
  };
  for (let frame = 0; frame < (array ? 4 : 3); frame++) {
    if (frame === 1) { input.image.data.fill(94); input.needsUpdate = true; }
    if (frame === 2) { input.dispose(); assert.equal(memoryMap.has(input), false); }
    if (frame === 3) {
      input.source.dataReady = false; input.needsUpdate = true; f.renderer.initTexture(input);
      assert.deepEqual([...input.layerUpdates], [1], 'allocation alone consumes no layers');
      input.source.dataReady = true; input.needsUpdate = true;
    }
    f.renderer.render(f.scene, f.camera);
    assert.deepEqual(seen.splice(0), [[size, 0]]);
    assert.equal(memoryMap.get(input), size);
    await f.renderer.waitForGPU();
    if (array) assert.deepEqual([...input.layerUpdates], [1]);
  }
});

test('a disposed queued sample cannot publish or retire the replacement Info entry', async t => {
  const {renderer, device} = fixture(t), texture = data(t); await renderer.init();
  const inputs = renderer._getSampledTextureInputs(), info = renderer.info;
  const read = inputs.captureBinding({texture, isSampledTexture: true}, {sceneRead: true});
  const uses = [read]; inputs.retainSceneReads(uses);
  texture.dispose();
  texture.image = {data: new Uint8Array(32), width: 4, height: 2}; texture.needsUpdate = true;
  renderer.initTexture(texture);
  try {
    const view = inputs.withDispatch(uses, () => inputs.resolve(read));
    assert.equal(view.texture.width, 2);
  } finally { inputs.releaseSceneReads(uses); inputs.release(read); }
  assert.equal(info.memoryMap.get(texture), 32);
  assert.equal(info.memory.textures, 1);
  device.lose(); await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(inputs.diagnostics, {textures: 0, versions: 0, snapshotBytes: 0});
  assert.equal(info.memoryMap.get(texture), 32);
  assert.equal(info.memory.textures, 1);
  texture.dispose();
  assert.equal(info.memoryMap.has(texture), false);
  assert.equal(info.memory.textures, 0);
});

test('native defaults construct one source texture per renderer, requested format and cube family', async t => {
  const f = fixture(t), second = fixture(t);
  await f.renderer.init(); await second.renderer.init();
  const source = sourceTextureOwner(t, f.device), inputs = f.renderer._getSampledTextureInputs();
  // The source oracle and the application build have separate ID counters.
  const allocations = (run, Texture = T.Texture) => {
    const before = new Texture().id;
    run();
    return new Texture().id - before - 1;
  };
  const textures = [];
  const check = (Type, count, properties = {}) => {
    const input = Object.assign(new Type(), properties), oracle = Object.assign(new Type(), properties);
    textures.push(input, oracle);
    assert.equal(allocations(() => inputs.layoutOf({texture: input, isSampledTexture: true})), 0);
    const expected = allocations(() => source.update(oracle), SourceTexture);
    assert.equal(expected, count);
    assert.equal(allocations(() => f.renderer.initTexture(input)), expected);
    return input;
  };
  const a = check(T.Texture, 1), b = check(T.Texture, 0);
  const shared = view(f.renderer, a).texture;
  assert.equal(view(f.renderer, b).texture, shared);
  assert.equal(allocations(() => second.renderer.initTexture(a)), 1);
  assert.notEqual(view(second.renderer, a).texture, shared);
  check(T.Texture, 1, {colorSpace: T.SRGBColorSpace});
  check(T.CubeTexture, 1); check(T.CubeTexture, 0);
  check(T.CubeTexture, 1, {type: T.HalfFloatType});
  check(T.CubeTexture, 1, {colorSpace: T.SRGBColorSpace});
  const loading = check(T.DataTexture, 0);
  loading.image = {data: new Uint8Array([1, 2, 3, 4]), width: 1, height: 1};
  loading.needsUpdate = true; f.renderer.initTexture(loading);
  assert.notEqual(view(f.renderer, loading).texture, shared);
  f.renderer.copyTextureToTexture(loading, a);
  await f.renderer.waitForGPU();
  assert.notEqual(view(f.renderer, a).texture, shared);
  assert.deepEqual([...view(f.renderer, a).texture.pixels], [1, 2, 3, 4]);
  assert.equal(shared.pixels, undefined);
  a.dispose(); assert.equal(view(f.renderer, b).texture, shared);
  b.dispose(); check(T.Texture, 0);
  for (const texture of textures) texture.dispose();
});

test('native version-zero placeholders match source allocation formats without reading CPU pixels', async t => {
  const f = fixture(t); await f.renderer.init(); const source = sourceTextureOwner(t, f.device);
  for (const [format, type] of [[T.RGBAFormat, T.UnsignedByteType], [T.RedFormat, T.HalfFloatType],
    [T.RGIntegerFormat, T.IntType], [T.RGBAIntegerFormat, T.UnsignedIntType]]) {
    const input = new T.DataTexture(null, 8192, 8192, format, type), oracle = new T.DataTexture(null, 8192, 8192, format, type);
    let callbacks = 0; input.onUpdate = () => {callbacks++;};
    source.update(oracle); f.renderer.initTexture(input);
    const actual = view(f.renderer, input).texture, expected = source.view(oracle);
    assert.equal(f.renderer.info.memoryMap.get(input), source.info.memoryMap.get(oracle));
    assert.deepEqual([actual.width, actual.height, actual.format], [expected.width, expected.height, expected.format]);
    assert.deepEqual([actual.width, actual.height], [1, 1]); assert.equal(callbacks, 0);
    assert.equal(f.renderer._getSampledTextureInputs().diagnostics.snapshotBytes, 0);
    input.image = {width: 2, height: 2, data: new Uint8Array(16).fill(93)};
    f.renderer.initTexture(input); assert.equal(view(f.renderer, input).texture, actual);
    input.dispose(); oracle.dispose();
  }
  const empty = new T.Texture(); f.renderer.initTexture(empty);
  assert.equal(view(f.renderer, empty).texture.width, 1); empty.dispose();
  const color = new T.Texture(), expectedColor = new T.Texture();
  color.colorSpace = expectedColor.colorSpace = T.SRGBColorSpace;
  source.update(expectedColor); f.renderer.initTexture(color);
  assert.equal(view(f.renderer, color).texture.format, source.view(expectedColor).format);
  color.dispose(); expectedColor.dispose();
  assert.equal(f.uploads.length, 0);
});

test('native no-data allocation follows source callbacks and waits for another requested version', async t => {
  const f = fixture(t); await f.renderer.init(); const source = sourceTextureOwner(t, f.device);
  const input = data(t, 37), oracle = new T.DataTexture(new Uint8Array(16).fill(37), 2, 2);
  oracle.needsUpdate = true; input.source.dataReady = oracle.source.dataReady = false;
  const events = [], expected = []; input.onUpdate = texture => {assert.equal(texture, input); events.push('updated');};
  oracle.onUpdate = () => expected.push('updated');
  source.update(oracle); f.renderer.initTexture(input);
  const allocated = view(f.renderer, input).texture;
  assert.deepEqual([allocated.width, allocated.height, allocated.format], [source.view(oracle).width, source.view(oracle).height, source.view(oracle).format]);
  assert.deepEqual(events, expected); assert.equal(f.uploads.length, 0);
  input.source.dataReady = oracle.source.dataReady = true;
  source.update(oracle); f.renderer.initTexture(input);
  assert.equal(view(f.renderer, input).texture, allocated); assert.equal(f.uploads.length, 0); assert.deepEqual(events, expected);
  input.needsUpdate = oracle.needsUpdate = true;
  source.update(oracle); f.renderer.initTexture(input);
  assert.equal(f.uploads.length, 1); assert.deepEqual([...view(f.renderer, input).texture.pixels], Array(16).fill(37));
  assert.deepEqual(events, expected); oracle.dispose();
});

test('native no-data extents use source width/height fallback without decoded image bytes', async t => {
  const f = fixture(t); await f.renderer.init(); const source = sourceTextureOwner(t, f.device);
  for (const image of [{width: 0, height: 0, data: null}, {width: 3, height: 2, naturalWidth: 19, naturalHeight: 13}]) {
    const input = new T.Texture(image), oracle = new T.Texture(image);
    input.source.dataReady = oracle.source.dataReady = false; input.needsUpdate = oracle.needsUpdate = true;
    source.update(oracle); f.renderer.initTexture(input);
    const actual = view(f.renderer, input).texture, expected = source.view(oracle);
    assert.deepEqual([actual.width, actual.height], [expected.width, expected.height]);
    input.dispose(); oracle.dispose();
  }
  assert.equal(f.uploads.length, 0);
});

test('native no-data versions preserve earlier GPU pixels and queued texture generations', async t => {
  const f = fixture(t), input = data(t, 29); await f.renderer.init();
  const owner = f.renderer._getSampledTextureInputs(), first = owner.captureBinding({texture: input, isSampledTexture: true});
  assert.equal(f.uploads.length, 0, 'the earlier accepted draw has not prepared its texture yet');
  input.image.data.fill(91); input.source.dataReady = false; input.needsUpdate = true;
  f.renderer.initTexture(input); const deferred = view(f.renderer, input).texture;
  const before = owner.resolve(first).texture;
  assert.notEqual(deferred, before); assert.deepEqual([...deferred.pixels], Array(16).fill(29));
  assert.deepEqual([...owner.resolve(first).texture.pixels], Array(16).fill(29));
  input.source.dataReady = true; f.renderer.initTexture(input); assert.equal(view(f.renderer, input).texture, deferred);
  input.needsUpdate = true; f.renderer.initTexture(input);
  assert.deepEqual([...view(f.renderer, input).texture.pixels], Array(16).fill(91));
  assert.equal(f.uploads.length, 2); owner.release(first);
  input.dispose(); assert.equal(owner.diagnostics.snapshotBytes, 0);
  input.source.dataReady = false; f.renderer.initTexture(input);
  assert.equal(view(f.renderer, input).texture.pixels, undefined, 'a new no-data residency starts at WebGPU zero initialization');
});

test('native clones acknowledge their own requested image and retain it across sibling uploads', async t => {
  const f = fixture(t); await f.renderer.init();
  const source = sourceTextureOwner(t, f.device), calls = [], expected = [];
  const a = data(t, 11), b = a.clone(), x = data(t, 11), y = x.clone();
  t.after(() => { b.dispose(); y.dispose(); });
  for (const [name, input, oracle] of [['a', a, x], ['b', b, y]]) {
    input.onUpdate = function (received) { assert.equal(this, received); assert.equal(this, input); calls.push(name); };
    oracle.onUpdate = () => expected.push(name);
  }
  const read = (input, oracle, value) => {
    source.update(oracle); f.renderer.initTexture(input);
    const native = view(f.renderer, input).texture;
    assert.deepEqual([...native.pixels], Array(16).fill(value));
    assert.deepEqual(calls, expected);
    return native;
  };
  const first = read(a, x, 11);
  a.image.data.fill(22); x.image.data.fill(22);
  const second = read(b, y, 22);
  assert.notEqual(first, second);
  assert.equal(read(a, x, 11), first);
  b.image.data.fill(33); y.image.data.fill(33); b.needsUpdate = y.needsUpdate = true;
  read(b, y, 33); assert.equal(read(a, x, 11), first);
  a.dispose(); x.dispose(); a.image.data.fill(44); x.image.data.fill(44);
  read(a, x, 44); read(b, y, 33);
  assert.deepEqual(calls, ['a', 'b', 'b', 'a']);
});

test('native default and no-data texture aliases keep independent acknowledgement and disposal', async t => {
  const f = fixture(t), first = new T.Texture(); await f.renderer.init();
  const alias = first.clone(); alias.version = 0;
  f.renderer.initTexture(first); f.renderer.initTexture(alias);
  const originalDefault = view(f.renderer, first).texture;
  alias.dispose(); assert.equal(originalDefault.destroyed, undefined);
  const input = data(t, 51), sibling = input.clone(); input.source.dataReady = false;
  let a = 0, b = 0; input.onUpdate = () => {a++;}; sibling.onUpdate = () => {b++;};
  f.renderer.initTexture(input); f.renderer.initTexture(sibling);
  assert.deepEqual([a, b], [1, 1]); assert.equal(f.uploads.length, 0);
  const retained = view(f.renderer, sibling).texture;
  input.source.dataReady = true; input.needsUpdate = true; f.renderer.initTexture(input);
  assert.equal(view(f.renderer, sibling).texture, retained); assert.equal(retained.pixels, undefined);
  input.dispose(); assert.equal(retained.destroyed, undefined);
  sibling.dispose(); first.dispose();
});

test('native cube and array defaults use the pinned physical allocation without reading missing pixels', async t => {
  const f = fixture(t); await f.renderer.init(); const source = sourceTextureOwner(t, f.device);
  for (const [type, format, colorSpace] of [
    [T.UnsignedByteType, T.RGBAFormat, T.NoColorSpace],
    [T.HalfFloatType, T.RGBAFormat, T.NoColorSpace],
    [T.UnsignedByteType, T.RGBAFormat, T.SRGBColorSpace],
  ]) {
    const input = new T.CubeTexture(), oracle = new T.CubeTexture();
    Object.assign(input, {type, format, colorSpace}); Object.assign(oracle, {type, format, colorSpace});
    let callbacks = 0; input.onUpdate = () => { callbacks++; };
    source.update(oracle); f.renderer.initTexture(input);
    const actual = view(f.renderer, input).texture, expected = source.view(oracle);
    assert.deepEqual([actual.width, actual.height, actual.depthOrArrayLayers, actual.format],
      [expected.width, expected.height, expected.depthOrArrayLayers, expected.format]);
    assert.deepEqual([actual.width, actual.height, actual.depthOrArrayLayers, actual.format], [1, 1, 6, 'rgba8unorm']);
    assert.equal(view(f.renderer, input).dimension, 'cube'); assert.equal(callbacks, 0);
    input.images = Array.from({length: 6}, () => new T.DataTexture(new Uint8Array(16).fill(73), 2, 2));
    f.renderer.initTexture(input); assert.equal(view(f.renderer, input).texture, actual);
    input.dispose(); oracle.dispose();
  }
  const input = new T.DataArrayTexture(null, 8192, 8192, 8192), oracle = new T.DataArrayTexture(null, 8192, 8192, 8192);
  input.addLayerUpdate(8191);
  source.update(oracle); f.renderer.initTexture(input);
  const actual = view(f.renderer, input).texture, expected = source.view(oracle);
  assert.deepEqual([actual.width, actual.height, actual.depthOrArrayLayers, actual.format],
    [expected.width, expected.height, expected.depthOrArrayLayers, expected.format]);
  assert.deepEqual([actual.width, actual.height, actual.depthOrArrayLayers], [1, 1, 1]);
  assert.equal(view(f.renderer, input).dimension, '2d-array'); assert.deepEqual([...input.layerUpdates], [8191]);
  assert.equal(f.uploads.length, 0); assert.equal(f.renderer._getSampledTextureInputs().diagnostics.snapshotBytes, 0);
  input.dispose(); oracle.dispose();
  const integers = new T.DataArrayTexture(null, 64, 64, 3), expectedIntegers = new T.DataArrayTexture(null, 64, 64, 3);
  for (const texture of [integers, expectedIntegers]) {texture.format = T.RedIntegerFormat; texture.type = T.UnsignedIntType;}
  source.update(expectedIntegers); f.renderer.initTexture(integers);
  assert.equal(view(f.renderer, integers).texture.format, source.view(expectedIntegers).format);
  assert.equal(view(f.renderer, integers).texture.format, 'r32uint');
  assert.equal(f.renderer._getSampledTextureInputs().layoutOf({texture: integers, isSampledTexture: true}).texture.sampleType, 'uint');
  integers.dispose(); expectedIntegers.dispose();
});

function layeredInput(kind, value = 43) {
  const pixels = () => new Uint8Array(16).fill(value);
  const texture = kind === 'cube' ? new T.CubeTexture(Array.from({length: 6}, () => new T.DataTexture(pixels(), 2, 2)))
    : kind === 'array' ? new T.DataArrayTexture(new Uint8Array(48).fill(value), 2, 2, 3)
      : new T.Data3DTexture(new Uint8Array(48).fill(value), 2, 2, 3);
  texture.minFilter = texture.magFilter = T.NearestFilter; texture.generateMipmaps = false; texture.needsUpdate = true;
  return texture;
}

for (const kind of ['cube', 'array', 'volume'])
test('native ' + kind + ' no-data storage follows source extent, callbacks and readiness acknowledgement', async t => {
  const f = fixture(t); await f.renderer.init(); const source = sourceTextureOwner(t, f.device);
  const input = layeredInput(kind), oracle = layeredInput(kind);
  t.after(() => {input.dispose(); oracle.dispose();});
  input.source.dataReady = oracle.source.dataReady = false;
  if (kind === 'array') input.addLayerUpdate(2);
  let callbacks = 0, expectedCallbacks = 0; input.onUpdate = () => {callbacks++;}; oracle.onUpdate = () => {expectedCallbacks++;};
  source.update(oracle); f.renderer.initTexture(input);
  const actual = view(f.renderer, input).texture, expected = source.view(oracle);
  assert.deepEqual([actual.width, actual.height, actual.depthOrArrayLayers, actual.dimension, actual.format],
    [expected.width, expected.height, expected.depthOrArrayLayers, expected.dimension, expected.format]);
  assert.equal(callbacks, expectedCallbacks); assert.equal(callbacks, 1); assert.equal(f.uploads.length, 0);
  if (kind === 'array') assert.deepEqual([...input.layerUpdates], [2], 'skipped uploads do not consume the layer request');
  input.source.dataReady = oracle.source.dataReady = true;
  source.update(oracle); f.renderer.initTexture(input);
  assert.equal(view(f.renderer, input).texture, actual); assert.equal(f.uploads.length, 0); assert.equal(callbacks, expectedCallbacks);
  input.needsUpdate = oracle.needsUpdate = true; source.update(oracle); f.renderer.initTexture(input);
  assert.equal(f.uploads.length, kind === 'cube' ? 6 : 1); assert.equal(callbacks, expectedCallbacks);
  if (kind === 'array') assert.equal(input.layerUpdates.size, 0);
});

for (const kind of ['cube', 'array', 'volume'])
test('native ' + kind + ' pending versions seed all accepted GPU layers and keep queued reads', async t => {
  const f = fixture(t), input = layeredInput(kind, 27); t.after(() => input.dispose()); await f.renderer.init();
  const owner = f.renderer._getSampledTextureInputs(), first = owner.captureBinding({texture: input, isSampledTexture: true});
  assert.equal(f.uploads.length, 0);
  if (kind === 'cube') for (const face of input.images) face.image.data.fill(91);
  else input.image.data.fill(91);
  input.source.dataReady = false; input.needsUpdate = true;
  f.renderer.initTexture(input); const pending = view(f.renderer, input).texture, before = owner.resolve(first).texture;
  assert.notEqual(pending, before);
  const copies = f.device.submissions.flat(2).flatMap(pass => pass.copies ?? []);
  assert.deepEqual(copies.map(copy => copy.size), [[2, 2, kind === 'cube' ? 6 : 3]]);
  assert.deepEqual([...pending.pixels], Array(kind === 'cube' ? 16 : 48).fill(27));
  const uploads = f.uploads.length; input.source.dataReady = true; f.renderer.initTexture(input);
  assert.equal(view(f.renderer, input).texture, pending); assert.equal(f.uploads.length, uploads);
  input.needsUpdate = true; f.renderer.initTexture(input);
  assert.deepEqual([...view(f.renderer, input).texture.pixels], Array(kind === 'cube' ? 16 : 48).fill(91));
  assert.deepEqual([...owner.resolve(first).texture.pixels], Array(kind === 'cube' ? 16 : 48).fill(27));
  owner.release(first); input.dispose(); assert.equal(owner.diagnostics.snapshotBytes, 0);
  input.source.dataReady = false; f.renderer.initTexture(input);
  assert.equal(view(f.renderer, input).texture.pixels, undefined, 'disposed residency starts from zero');
});

// Execute pinned Renderer.compileAsync's projection and object queue. Its GPU
// managers are recording boundaries; source scene/list selection is unmodified.
function sourceCompilationRecorder() {
  const renderer = new T.WebGPURenderer({canvas: {width: 16, height: 16, style: {}}}), selected = [];
  renderer.outputColorSpace = T.LinearSRGBColorSpace; renderer._initialized = true;
  renderer._nodes = {nodeFrame: new T.NodeFrame(), getForRenderAsync: async object => {selected.push(object.object);},
    updateBefore() {}, updateForRender() {}, updateAfter() {}};
  renderer._renderLists = new SourceRenderLists();
  renderer._renderContexts = {get: () => ({})};
  renderer._objects = {get: object => ({object})};
  renderer._geometries = renderer._bindings = {updateForRender() {}};
  renderer._pipelines = {getForRender() {}};
  renderer._background = {update() {}};
  return {renderer, selected};
}

test('native public PMREM warmup honors source empty-geometry culling before real cube and panorama bakes', async t => {
  const f = fixture(t); await f.renderer.init(); const generator = new T.PMREMGenerator(f.renderer);
  const source = sourceCompilationRecorder(), original = new T.PMREMGenerator(source.renderer);
  t.after(() => {generator.dispose(); original.dispose(); source.renderer._renderLists.dispose();});
  await original.compileCubemapShader(); await original.compileEquirectangularShader();
  assert.equal(source.selected.length, 0, 'pinned public warmup culls both empty source meshes');
  const before = f.device.submissions.length, initialPipelines = f.device.pipelines.length;
  await generator.compileCubemapShader(); await generator.compileEquirectangularShader();
  await f.renderer.waitForGPU();
  const warmedPipelines = f.device.pipelines.slice(initialPipelines).filter(p => p.vertex.entryPoint === 'main');
  assert.equal(warmedPipelines.length, source.selected.length);
  assert.equal(f.device.submissions.length, before, 'public warmup submits no draw');
  assert.equal(f.uploads.length, 0, 'public warmup uploads no placeholder pixels');
  const pixels = new Uint8Array(16 * 16 * 4).fill(93);
  const cube = new T.CubeTexture(Array.from({length: 6}, () => new T.DataTexture(pixels.slice(), 16, 16)));
  cube.needsUpdate = true;
  const panorama = new T.DataTexture(new Uint16Array(64 * 32 * 4).fill(0x3800), 64, 32, T.RGBAFormat, T.HalfFloatType);
  panorama.mapping = T.EquirectangularReflectionMapping; panorama.minFilter = panorama.magFilter = T.LinearFilter; panorama.needsUpdate = true;
  const outputs = [generator.fromCubemap(cube), generator.fromEquirectangular(panorama)];
  await f.renderer.waitForGPU();
  const usedModules = new Set(f.device.snapshots.flat().filter(d => d.pipeline.vertex.entryPoint === 'main').flatMap(d => [d.pipeline.vertex.module, d.pipeline.fragment.module]));
  const uniqueSources = new Set([...usedModules].map(module => module.code));
  assert.equal(usedModules.size, uniqueSources.size, 'real bake pipelines reuse byte-identical device modules');
  t.diagnostic(JSON.stringify({warmupPipelines: warmedPipelines.length, actualModules: usedModules.size,
    actualUniqueSources: uniqueSources.size}));
  assert.equal(outputs.every(output => output.texture.isPMREMTexture), true);
  assert.ok(f.device.snapshots.flat().some(draw => draw.streams.size));
  for (const resource of [cube, panorama, ...outputs]) resource.dispose();
});

test('native cube pending versions preserve every authored mip and prior physical extent', async t => {
  const f = fixture(t), input = layeredInput('cube', 31); t.after(() => input.dispose()); await f.renderer.init();
  input.mipmaps = [new T.CubeTexture(Array.from({length: 6}, () => new T.DataTexture(new Uint8Array(4).fill(67), 1, 1)))];
  input.minFilter = T.NearestMipmapNearestFilter;
  const owner = f.renderer._getSampledTextureInputs(), first = owner.captureBinding({texture: input, isSampledTexture: true});
  input.source.dataReady = false; input.needsUpdate = true; f.renderer.initTexture(input);
  const pending = view(f.renderer, input).texture;
  assert.equal(pending.mipLevelCount, 2);
  const copies = f.device.submissions.flat(2).flatMap(pass => pass.copies ?? []);
  assert.deepEqual(copies.map(copy => copy.size), [[2, 2, 6], [1, 1, 6]]);
  assert.equal(f.uploads.length, 12, 'only the prior accepted six-face mip chain uploads');
  input.images = [{width: 64, height: 64}]; input.mipmaps = []; input.needsUpdate = true;
  f.renderer.initTexture(input);
  const retained = view(f.renderer, input).texture;
  assert.deepEqual([retained.width, retained.height, retained.depthOrArrayLayers, retained.mipLevelCount], [2, 2, 6, 2]);
  assert.equal(f.uploads.length, 12); owner.release(first);
});

test('native cube no-data allocation does not inspect incomplete face pixels', async t => {
  const f = fixture(t); await f.renderer.init(); const source = sourceTextureOwner(t, f.device);
  const input = new T.CubeTexture([{width: 2, height: 2, complete: false}]);
  const oracle = new T.CubeTexture([{width: 2, height: 2, complete: false}]);
  for (const texture of [input, oracle]) {
    texture.generateMipmaps = false; texture.minFilter = T.LinearFilter;
    texture.source.dataReady = false; texture.needsUpdate = true;
  }
  source.update(oracle); f.renderer.initTexture(input);
  const actual = view(f.renderer, input).texture, expected = source.view(oracle);
  assert.deepEqual([actual.width, actual.height, actual.depthOrArrayLayers],
    [expected.width, expected.height, expected.depthOrArrayLayers]);
  assert.equal(f.uploads.length, 0); input.dispose(); oracle.dispose();
});

test('native public compilation prepares only the pinned source camera and layer selection', async t => {
  const f = fixture(t); await f.renderer.init(); f.scene.clear();
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const selected = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicNodeMaterial());
  selected.material.colorNode = N.vec3(.25, .5, .75); selected.position.z = -.5;
  const outside = new T.Mesh(selected.geometry, new T.MeshBasicNodeMaterial()); outside.position.x = 100;
  const offLayer = new T.Mesh(selected.geometry, new T.MeshBasicNodeMaterial()); offLayer.layers.set(1);
  const empty = new T.Mesh(new T.BufferGeometry(), new T.MeshBasicNodeMaterial());
  // An unselected graph must not be inspected or built. Missing vector
  // attributes intentionally produce invalid WGSL if prematurely constructed.
  outside.material.colorNode = offLayer.material.colorNode = empty.material.colorNode =
    N.attribute('missingDirection').normalize();
  f.scene.add(selected, outside, offLayer, empty);
  t.after(() => {selected.geometry.dispose(); empty.geometry.dispose();
    for (const object of f.scene.children) object.material.dispose();});
  const source = sourceCompilationRecorder(); t.after(() => source.renderer._renderLists.dispose());
  const animationFrame = Object.getOwnPropertyDescriptor(globalThis, 'requestAnimationFrame');
  Object.defineProperty(globalThis, 'requestAnimationFrame', {configurable: true, value: callback => setImmediate(callback)});
  t.after(() => {if (animationFrame) Object.defineProperty(globalThis, 'requestAnimationFrame', animationFrame);
    else Reflect.deleteProperty(globalThis, 'requestAnimationFrame');});
  await source.renderer.compileAsync(f.scene, camera);
  assert.deepEqual(source.selected.map(object => object.id), [selected.id]);
  const inspected = [], capture = f.renderer._captureNodeFrame;
  f.renderer._captureNodeFrame = function (...args) {
    const result = capture.apply(this, args); inspected.push(...result.bindings.map(binding => binding.object)); return result;
  };
  await f.renderer.compileAsync(f.scene, camera);
  assert.deepEqual(inspected.map(object => object.id), source.selected.map(object => object.id), 'culled and off-layer graphs never enter native construction');
  assert.equal(f.uploads.length, 0);
});
