/** Command recordings prove that Inspector-visible backend methods perform
 * native work; the browser lane exercises the unchanged pinned Timeline UI. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {RendererInspector} from '../../upstream/three.js/examples/jsm/inspector/RendererInspector.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

function fixture(t, materialFactory = () => new T.MeshBasicNodeMaterial(), classOptions = {}) {
  const device = geometryDevice(); device.features = new Set();
  device.limits.maxTextureDimension2D = 8192;
  device.createTexture = descriptor => ({...descriptor, width: descriptor.size[0], height: descriptor.size[1],
    createView(options = {}) { return {texture: this, ...options}; }, destroy() {this.destroyed = true;}});
  device.createSampler = value => value;
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout() {return {};}});
  device.createComputePipeline = device.createRenderPipeline;
  device.createComputePipelineAsync = async descriptor => device.createComputePipeline(descriptor);
  device.computePasses = [];
  const encode = device.createCommandEncoder;
  device.createCommandEncoder = () => {
    const encoder = encode();
    return {...encoder, beginComputePass(descriptor) {
      const pass = {descriptor, dispatches: [], ended: false}; device.computePasses.push(pass);
      return {setPipeline(value) {pass.pipeline = value;}, setBindGroup() {},
        dispatchWorkgroups(...groups) {pass.dispatches.push(groups);},
        dispatchWorkgroupsIndirect(buffer, offset) {pass.dispatches.push({buffer, offset});},
        end() {pass.ended = true;}};
    }};
  };
  let configuration;
  const canvas = {width: 32, height: 32, style: {}, getContext: () => ({configure(value) {configuration = value;},
    unconfigure() {}, getCurrentTexture: () => device.createTexture({size: [32, 32], format: configuration.format, usage: 16})})};
  const Renderer = createWebGPURendererClass(T, classOptions), renderer = new Renderer({canvas, device});
  renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 20); camera.position.z = 4;
  const geometry = new T.PlaneGeometry(), material = materialFactory(), mesh = new T.Mesh(geometry, material);
  scene.add(mesh);
  if (material.isMeshToonNodeMaterial) scene.add(new T.DirectionalLight(0xffffff, 2), new T.AmbientLight(0xffffff, .2));
  const inspector = renderer.inspector;
  inspector.currentFrame = inspector.currentRender = inspector.currentCompute = inspector.currentContext = null;
  inspector.beginRender = (uid, source, selectedCamera) => {
    inspector.currentRender = {uid, name: source.name || 'Scene', scene: source, camera: selectedCamera};
    inspector.currentContext = inspector.currentRender;
  };
  inspector.finishRender = () => {inspector.currentRender = inspector.currentContext = null;};
  inspector.beginCompute = (uid, group) => {inspector.currentCompute = {uid, name: 'Compute Group', group};};
  inspector.finishCompute = () => {inspector.currentCompute = null;};
  t.after(() => {renderer.dispose(); geometry.dispose(); material.dispose();});
  return {renderer, device, scene, camera, geometry, material, mesh, inspector};
}

test('native backend exposes prototype operations that the pinned Inspector Timeline can wrap', t => {
  const {renderer} = fixture(t);
  const methods = Object.getOwnPropertyNames(Object.getPrototypeOf(renderer.backend));
  for (const method of ['beginRender', 'draw', 'finishRender', 'beginCompute', 'compute', 'finishCompute',
    'beginBundle', 'finishBundle', 'addBundle']) assert.ok(methods.includes(method), method);
});

function observe(f) {
  const backend = f.renderer.backend, originals = new Map(), events = [];
  for (const name of Object.getOwnPropertyNames(Object.getPrototypeOf(backend))) {
    if (name === 'constructor' || name.startsWith('_') || typeof backend[name] !== 'function') continue;
    const original = backend[name]; originals.set(name, original);
    backend[name] = function (...args) {
      events.push({name, target: args[0], node: name === 'compute' ? args[1] : null,
        dispatch: name === 'compute' ? args[4] : null,
        parameters: name === 'draw' ? args[0].getDrawParameters() : null,
        frame: f.renderer.info.frame, render: f.inspector.currentRender, compute: f.inspector.currentCompute});
      return original.apply(this, args);
    };
  }
  return {events, stop() {for (const [name, original] of originals) backend[name] = original;}};
}
const flush = async renderer => {while (renderer._drain) await renderer._drain;};
const deferred = () => {let resolve; const promise = new Promise(yes => {resolve = yes;}); return {promise, resolve};};

test('Inspector compute records and timestamp lookups retain the exact node or named group owner', async t => {
  const f = fixture(t), N = T.TSL;
  const values = new T.StorageBufferAttribute(new Uint32Array(8), 1), storage = N.storage(values, 'uint', 8);
  const kernel = N.Fn(() => {storage.element(N.instanceIndex).assign(N.instanceIndex);})().compute(8, [4]);
  kernel.name = 'Update particles'; t.after(() => kernel.dispose());
  const inspector = new RendererInspector(); inspector.resolveTimestamp = () => {};
  f.renderer.inspector = inspector;
  const calls = [], begin = inspector.beginCompute, finish = inspector.finishCompute;
  inspector.beginCompute = function (uid, owner) { calls.push({kind: 'begin', uid, owner}); return begin.call(this, uid, owner); };
  inspector.finishCompute = function (uid) { calls.push({kind: 'finish', uid}); return finish.call(this, uid); };
  await f.renderer.init(); await f.renderer.compileComputeAsync(kernel);
  f.renderer.info.frame = 3; inspector.begin();
  const single = [kernel], group = [kernel, kernel];
  single.name = 'One step'; group.name = 'Two steps';
  for (const owner of [kernel, single, group]) {
    f.renderer.compute(owner);
    const record = inspector.currentFrame.computes.at(-1);
    assert.equal(record.computeNode, owner, 'the unchanged Inspector must see the original source owner');
    assert.equal(record.name, owner.name);
    const [start, end] = calls.slice(-2);
    assert.equal(start.owner, owner); assert.equal(end.uid, start.uid);
    assert.equal(f.renderer.backend.getTimestampUID(owner), start.uid);
  }
  inspector.finish();
  await flush(f.renderer);
  assert.equal(f.device.computePasses.length, 3);
  assert.deepEqual(f.device.computePasses.map(pass => pass.dispatches.length), [1, 1, 2]);
});

test('Inspector render completion receives the UID of the accepted render', async t => {
  const f = fixture(t), calls = [];
  const begin = f.inspector.beginRender, finish = f.inspector.finishRender;
  f.inspector.beginRender = function (uid, ...args) { calls.push(['begin', uid]); return begin.call(this, uid, ...args); };
  f.inspector.finishRender = function (uid) { calls.push(['finish', uid]); return finish.call(this, uid); };
  await f.renderer.init(); f.renderer.info.frame = 4;
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(calls.map(([kind]) => kind), ['begin', 'finish']);
  assert.equal(calls[1][1], calls[0][1]); assert.ok(calls[1][1].endsWith(':f4'));
  await flush(f.renderer);
});

test('Inspector reports only executed output layers and preserves clear, compile and direct selectors', async t => {
  const {renderer: r, scene, camera, device} = fixture(t);
  device.limits.maxTextureArrayLayers = 256;
  const target = new T.RenderTarget(8, 6, {depth: 3});
  t.after(() => target.dispose());
  r.inspector = new RendererInspector();
  r.inspector.resolveTimestamp = () => {};
  const selectors = [], begin = r.inspector.beginRender;
  r.inspector.beginRender = function (...args) {
    selectors.push([r.getRenderTarget(), r.getActiveCubeFace()]);
    return begin.apply(this, args);
  };
  r.setOutputRenderTarget(target);
  await r.init();
  r.inspector.begin();
  r.render(scene, camera);
  const records = r.inspector.currentFrame.renders;
  assert.equal(records.length, 1);
  assert.equal(records[0].renderTarget, target);
  assert.equal(selectors[0][0], null);
  assert.equal(r.getRenderTarget(), null);
  r.outputColorSpace = T.SRGBColorSpace;
  await r.compileAsync(scene, camera);
  assert.equal(records.length, 1);
  r.clear();
  assert.equal(records.length, 4);
  assert.equal(r.getRenderTarget(), null);
  r.render(scene, camera);
  assert.equal(records.length, 8);
  assert.equal(r.getRenderTarget(), target);
  assert.ok(records[4].renderTarget.isPostProcessingRenderTarget);
  assert.equal(selectors[4][0], records[4].renderTarget);
  for (const i of [1, 2, 3, 5, 6, 7]) {
    assert.equal(records[i].renderTarget, target);
    assert.equal(selectors[i][0], i < 4 ? null : target);
    assert.equal(selectors[i][1], i < 4 ? i - 1 : i - 5);
    assert.equal(records[i].parent, i < 4 ? r.inspector.currentFrame : records[4]);
    assert.equal(records[i].scene.isQuadMesh, true);
  }
  assert.equal(new Set(records.map(p => p.uid)).size, records.length);
  await flush(r);
});

test('throwing output inspection unwinds both scopes and releases the failed capture', async t => {
  const {renderer: r, scene, camera, device} = fixture(t);
  r.outputColorSpace = T.SRGBColorSpace;
  const inspector = new RendererInspector();
  inspector.resolveTimestamp = () => {};
  r.inspector = inspector;
  await r.init();
  inspector.begin();
  const finish = inspector.finishRender;
  inspector.finishRender = function (uid) {
    const output = this.currentRender.scene.isQuadMesh;
    finish.call(this, uid);
    if (output) throw Error('output observation');
  };
  assert.throws(() => r.render(scene, camera), /output observation/);
  assert.equal(inspector.currentContext, inspector.currentFrame);
  assert.equal(r.getRenderTarget(), null);
  assert.equal(r.autoClear, true);
  assert.equal(device.passes.length, 0);
  const quad = inspector.currentFrame.renders[1].scene;
  const output = r._outputQuads.get(r._frameBufferTargets.get(r.getCanvasTarget()));
  assert.equal(quad, output.source);
  assert.notEqual(quad, output.current);
  assert.equal(r._outputQuadLeases.get(output.current).references, 0);
  inspector.finishRender = finish;
  r.render(scene, camera);
  await flush(r);
  assert.equal(r._outputQuadLeases.get(output.current).references, 0);
  assert.equal(device.passes.length, 2);
  assert.equal(inspector.currentContext, inspector.currentFrame);
});

for (const [kind, material] of [
  ['ordinary MeshToon', () => new T.MeshToonNodeMaterial()],
  ['authored node', () => new T.MeshBasicNodeMaterial({colorNode: T.TSL.vec3(.2, .4, .6)})],
]) test(`queued ${kind} passes expose captured source identities, draw ranges and Inspector frame context`, async t => {
  const f = fixture(t, material), watched = observe(f), gate = deferred(), started = deferred();
  await f.renderer.init();
  const pipeline = f.device.createRenderPipelineAsync.bind(f.device);
  f.device.createRenderPipelineAsync = async descriptor => {started.resolve(); await gate.promise; return pipeline(descriptor);};
  t.after(() => gate.resolve());
  f.renderer.info.frame = 3; f.geometry.setDrawRange(0, 3); f.renderer.render(f.scene, f.camera);
  await started.promise;
  f.renderer.info.frame = 4; f.geometry.setDrawRange(3, 3); f.renderer.render(f.scene, f.camera);
  f.renderer.info.frame = 99; f.geometry.setDrawRange(0, 6);
  assert.equal(f.inspector.currentRender, null); assert.equal(watched.events.length, 0);
  gate.resolve(); await flush(f.renderer);
  const draws = watched.events.filter(event => event.name === 'draw');
  assert.equal(draws.length, 2); assert.equal(f.device.encodedDrawCalls, 2);
  assert.deepEqual(draws.map(event => [event.frame, event.parameters.firstVertex, event.parameters.vertexCount]), [[3, 0, 3], [4, 3, 3]]);
  for (const event of draws) {
    assert.equal(event.target.object, f.mesh); assert.equal(event.target.material, f.material);
    assert.equal(event.target.geometry, f.geometry); assert.equal(event.render.camera, f.camera);
    assert.ok(event.render.uid.endsWith(`:f${event.frame}`));
  }
  assert.deepEqual(watched.events.filter(event => !event.name.includes('Bundle')).map(event => event.name),
    ['beginRender', 'draw', 'finishRender', 'beginRender', 'draw', 'finishRender']);
  assert.equal(f.renderer.info.frame, 99); assert.equal(f.inspector.currentRender, null);
  assert.equal(f.inspector.currentContext, null);
  const recorded = watched.events.length;
  watched.stop();
  assert.equal(f.renderer.backend._drawObject({}, {}), null, 'stopping inspection removes per-draw diagnostic allocation');
  f.renderer.render(f.scene, f.camera); await flush(f.renderer);
  assert.equal(watched.events.length, recorded); assert.equal(f.device.encodedDrawCalls, 3);
});

test('operation context restores absent fields on failure and never enters a replacement Inspector', t => {
  const f = fixture(t), marker = {name: 'accepted'};
  f.renderer.info.frame = 8; f.inspector.currentRender = marker;
  const scope = f.renderer.backend._capture({camera: f.camera});
  delete f.inspector.currentRender; f.renderer.info.frame = 12;
  const error = new Error('encoding failed');
  assert.throws(() => scope.run(() => {
    assert.equal(f.renderer.info.frame, 8); assert.equal(f.inspector.currentRender, marker); throw error;
  }), value => value === error);
  assert.equal(Object.hasOwn(f.inspector, 'currentRender'), false);
  assert.equal(f.renderer.info.frame, 12);
  const replacement = new T.InspectorBase(); f.renderer.inspector = replacement;
  const fields = Object.getOwnPropertyDescriptors(replacement);
  assert.equal(scope.run(() => {
    assert.equal(f.renderer.inspector, replacement); assert.equal(f.renderer.info.frame, 12); return 42;
  }), 42);
  assert.deepEqual(Object.getOwnPropertyDescriptors(replacement), fields);
});

test('inspecting fixed materials preserves physical instancing and exposes every grouped source', async t => {
  const f = fixture(t, () => new T.MeshToonNodeMaterial()), watched = observe(f);
  const second = new T.Mesh(f.geometry, f.material); second.position.x = .5; f.scene.add(second);
  await f.renderer.renderAsync(f.scene, f.camera);
  const draws = watched.events.filter(event => event.name === 'draw');
  assert.equal(draws.length, 1); assert.equal(f.device.encodedDrawCalls, 1);
  assert.equal(f.renderer.info.memory.geometries, 1, 'instanced fixed draws share a source geometry');
  assert.equal(draws[0].parameters.instanceCount, 2);
  assert.deepEqual(draws[0].target.sourceDraws.map(draw => draw.object), [f.mesh, second]);
  assert.equal(f.device.snapshots.flat()[0].args[1], 2, 'inspection preserves the real grouped GPU instance count');
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(f.device.encodedDrawCalls, 1, 'warm execution reuses the original physical bundle');
  assert.equal(watched.events.filter(event => event.name === 'draw').length, 1);
  assert.equal(watched.events.filter(event => event.name === 'addBundle').length, 2);
});

test('fixed allocator storage indices match Inspector draw parameters and encoded bundles', async t => {
  const runtime = {WasmUniformPageAllocator: class {
    constructor(alignment) {this.alignment = Number(alignment);this.used = null;}
    add_pages() {}
    begin() {this.used = null;}
    allocate(size) {
      const stride = Math.ceil(size / this.alignment) * this.alignment;
      const offset = this.used === null ? stride * 2 : Math.ceil(this.used / this.alignment) * this.alignment;
      this.used = offset + size;return Uint32Array.of(0, offset);
    }
    free() {}
  }};
  const f = fixture(t, () => new T.MeshToonNodeMaterial(), {loadRustCore: async () => runtime, maxDraws: 8});
  const second = new T.Mesh(f.geometry, f.material);second.position.x = .5;f.scene.add(second);
  const watched = observe(f);
  await f.renderer.renderAsync(f.scene, f.camera);
  const draw = watched.events.find(event => event.name === 'draw'), encoded = f.device.snapshots.flat()[0];
  assert.equal(draw.parameters.firstInstance, 2);assert.equal(encoded.args[4], 2);
  assert.equal(draw.parameters.instanceCount, 2);assert.equal(encoded.args[1], 2);
  assert.deepEqual(draw.target.sourceDraws.map(source => source.object), [f.mesh, second]);
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(watched.events.filter(event => event.name === 'draw').length, 1);
  assert.equal(f.device.snapshots.at(-1)[0].args[4], 2);
});

test('nested distinct compute groups retain their own pass and captured Inspector context', async t => {
  const f = fixture(t), watched = observe(f), N = T.TSL;
  const values = new T.StorageBufferAttribute(new Uint32Array(16), 1), storage = N.storage(values, 'uint', 16);
  const kernel = count => N.Fn(() => {storage.element(N.instanceIndex).assign(N.instanceIndex);})().compute(count, [4]);
  const first = kernel(8), second = kernel(12), inner = kernel(16);
  const outerGroup = [first, second], innerGroup = [inner];
  second.onInit(({renderer}) => renderer.compute(innerGroup));
  t.after(() => {first.dispose(); second.dispose(); inner.dispose();});
  await f.renderer.init(); f.renderer.info.frame = 5;
  f.renderer.compute(outerGroup);
  await flush(f.renderer);
  const events = watched.events.filter(event => event.name.includes('Compute') || event.name === 'compute');
  assert.deepEqual(events.map(event => event.name),
    ['beginCompute', 'compute', 'beginCompute', 'compute', 'finishCompute', 'compute', 'finishCompute']);
  assert.deepEqual(events.map(event => event.target),
    [outerGroup, outerGroup, innerGroup, innerGroup, innerGroup, outerGroup, outerGroup]);
  assert.deepEqual(events.filter(event => event.name === 'compute').map(event => event.node), [first, inner, second]);
  assert.equal(f.device.computePasses.length, 2);
  assert.deepEqual(f.device.computePasses.map(pass => pass.dispatches), [[[2, 1, 1], [3, 1, 1]], [[4, 1, 1]]]);
  assert.ok(f.device.computePasses.every(pass => pass.ended));
  for (const event of events) {
    assert.equal(event.compute.group, event.target);
    assert.equal(event.compute.uid, f.renderer.backend.getTimestampUID(event.target));
    assert.equal(event.frame, 5);
  }
  assert.equal(f.inspector.currentCompute, null);
});

test('queued compute reports the captured source dispatch and restores the surrounding Inspector context', async t => {
  const f = fixture(t), watched = observe(f), N = T.TSL;
  const values = new T.StorageBufferAttribute(new Uint32Array(8), 1), storage = N.storage(values, 'uint', 8);
  const kernel = N.Fn(() => {storage.element(N.instanceIndex).assign(N.instanceIndex);})().compute(8, [4]);
  await f.renderer.init(); await f.renderer.compileComputeAsync(kernel);
  // A render preparation keeps the following compute in the ordinary shared FIFO.
  const gate = deferred(), started = deferred(), pipeline = f.device.createRenderPipelineAsync.bind(f.device);
  f.device.createRenderPipelineAsync = async descriptor => {started.resolve(); await gate.promise; return pipeline(descriptor);};
  t.after(() => {gate.resolve(); kernel.dispose();});
  f.renderer.info.frame = 6; f.renderer.render(f.scene, f.camera); await started.promise;
  f.renderer.info.frame = 7; const dispatch = [2, 1, 1], group = [kernel]; group.name = 'Queued step';
  f.renderer.compute(group, dispatch);
  const acceptedUid = f.renderer.backend.getTimestampUID(group);
  group.length = 0; dispatch[0] = 1; f.renderer.info.frame = 12;
  assert.equal(f.device.computePasses.length, 1);
  assert.deepEqual(f.device.computePasses[0].dispatches, []);
  assert.equal(f.device.computePasses[0].ended, false, 'source begins recording before deferred uploads');
  assert.equal(f.inspector.currentCompute, null);
  gate.resolve(); await flush(f.renderer);
  const events = watched.events.filter(event => event.name.includes('Compute') || event.name === 'compute');
  assert.deepEqual(events.map(event => event.name), ['beginCompute', 'compute', 'finishCompute']);
  assert.deepEqual(events.map(event => event.frame), [7, 7, 7]);
  assert.ok(events.every(event => event.target === group), 'queued operations keep the original group identity');
  assert.ok(events.every(event => event.compute.group === group));
  assert.ok(events.every(event => event.compute.uid === acceptedUid));
  assert.equal(events[1].node, kernel); assert.deepEqual(events[1].dispatch, [2, 1, 1]);
  assert.ok(events[1].compute.uid.endsWith(':f7'));
  assert.deepEqual(f.device.computePasses[0].dispatches, [[2, 1, 1]]); assert.equal(f.device.computePasses[0].ended, true);
  assert.equal(f.renderer.info.frame, 12); assert.equal(f.inspector.currentCompute, null);
});

test('direct native draws stay outside an adjacent BundleGroup on recording and replay', async t => {
  const f = fixture(t), watched = observe(f), group = new T.BundleGroup();
  const bundled = new T.Mesh(f.geometry, f.material);
  group.add(bundled); f.scene.add(group);
  await f.renderer.init();
  for (const frame of [1, 2]) {
    f.renderer.info.frame = frame;
    f.renderer.render(f.scene, f.camera); await flush(f.renderer);
  }
  const draws = watched.events.filter(event => event.name === 'draw');
  assert.deepEqual(draws.map(event => [event.frame, event.target.object.id]),
    [[1, f.mesh.id], [1, bundled.id], [2, f.mesh.id]]);
  assert.deepEqual(f.device.bundleEncoders.map(bundle => bundle.draws.length), [1]);
  assert.equal(f.device.snapshots.flat().length, 4);
});

test('Timeline-visible bundle methods record real draws once and observe every warm execution', async t => {
  const f = fixture(t), group = new T.BundleGroup(), watched = observe(f);
  group.add(f.mesh); f.scene.add(group);
  await f.renderer.init(); f.renderer.info.frame = 1;
  const {info} = f.renderer;
  const counters = () => [info.render.drawCalls, info.render.triangles, info.memory.geometries];
  f.renderer.render(f.scene, f.camera); await flush(f.renderer);
  assert.deepEqual(counters(), [1, 2, 1]);
  info.reset();
  f.renderer.info.frame = 2; f.renderer.render(f.scene, f.camera); await flush(f.renderer);
  assert.deepEqual(counters(), [0, 0, 1]);
  assert.equal(info.f3d.nativeDrawCalls, 1);
  assert.equal(f.device.bundleEncoders.length, 1, 'the second frame reuses the actual native bundle');
  assert.equal(watched.events.filter(event => event.name === 'draw').length, 1);
  assert.equal(watched.events.filter(event => event.name === 'beginBundle').length, 1);
  assert.equal(watched.events.filter(event => event.name === 'finishBundle').length, 1);
  assert.deepEqual(watched.events.filter(event => event.name === 'addBundle').map(event => event.frame), [1, 2]);
  assert.equal(f.device.snapshots.flat().length, 2, 'both frames execute the recorded native draw');
  assert.equal(f.inspector.currentRender, null); assert.equal(f.renderer.info.frame, 2);
});

test('native Info is visible in source callbacks and tracks shared geometry across disposal and reuse', async t => {
  const f = fixture(t), {renderer, geometry, scene, camera} = f, {info} = renderer;
  const instances = new T.InstancedMesh(geometry, f.material, 3);
  instances.frustumCulled = false; instances.renderOrder = 1;
  scene.add(instances);
  await renderer.init();
  await renderer.compileAsync(scene, camera);
  const counters = () => [info.render.drawCalls, info.render.triangles, info.memory.geometries];
  assert.equal(info.render.drawCalls, 0);
  const inputs = () => [info.memory.attributes, info.memory.attributesSize, info.memory.indexAttributes,
    info.memory.indexAttributesSize];
  assert.deepEqual(inputs(), [2, 96, 1, 24], 'compile selects position and the instanced position view');
  assert.equal(info.memoryMap.has(geometry.attributes.uv), false);
  assert.deepEqual(info.memoryMap.get(geometry.index), {type: 'indexAttributes', size: 24});
  const seen = [];
  f.mesh.onAfterRender = instances.onAfterRender = () => seen.push(counters());
  renderer.render(scene, camera);
  assert.deepEqual(seen, [[1, 2, 1], [2, 8, 1]]);
  await flush(renderer);
  assert.deepEqual(counters(), [2, 8, 1]);
  renderer.clear(); await flush(renderer);
  assert.equal(info.memory.geometries, 1);
  geometry.dispose();
  assert.equal(info.memory.geometries, 0);
  assert.deepEqual(inputs(), [0, 0, 0, 0]);
  info.reset(); renderer.render(scene, camera); await flush(renderer);
  // r186 keeps the initialized geometry record after removing its listener.
  // Reuse creates new buffers without a second initGeometry call.
  assert.deepEqual(counters(), [2, 8, 0]);
  assert.deepEqual(inputs(), [2, 96, 1, 24]);
  geometry.dispose();
  assert.deepEqual(inputs(), [2, 96, 1, 24]);
  await renderer.dispose();
  assert.deepEqual(counters(), [0, 0, 0]);
  assert.deepEqual(inputs(), [0, 0, 0, 0]);
});

test('ordinary draw counters capture both sides and the accepted group ranges before submission', async t => {
  const {renderer, mesh, scene, camera, geometry, material} = fixture(t);
  const other = new T.MeshBasicMaterial({transparent: true, side: T.DoubleSide, forceSinglePass: false});
  t.after(() => other.dispose());
  geometry.addGroup(0, 3, 0); geometry.addGroup(3, 3, 1);
  mesh.material = [material, other];
  await renderer.init();
  const info = renderer.info, counts = () => [info.render.drawCalls, info.render.triangles];
  info.autoReset = false;
  renderer.render(scene, camera);
  assert.deepEqual(counts(), [3, 3]);
  geometry.setDrawRange(0, 3);
  renderer.render(scene, camera);
  // A touching range still calls draw with zero vertices on each side.
  assert.deepEqual(counts(), [6, 4]);
  geometry.setDrawRange(10, 3);
  await flush(renderer);
  assert.deepEqual(counts(), [6, 4]);
  renderer.render(scene, camera);
  assert.deepEqual(counts(), [6, 4]);
  geometry.setDrawRange(0, Infinity);
  other.visible = false;
  renderer.render(scene, camera);
  assert.deepEqual(counts(), [7, 5]);
  info.reset();
  await flush(renderer);
  assert.deepEqual(counts(), [0, 0]);
});

test('reset during preparation keeps prior bundle counts cleared without replaying hooks or warm draws', async t => {
  const f = fixture(t), {renderer, scene, camera} = f, {info} = renderer;
  const group = new T.BundleGroup();
  group.add(f.mesh); scene.add(group);
  let hooks = 0;
  f.mesh.onAfterRender = () => { hooks++; };
  await renderer.init();
  renderer.render(scene, camera);
  renderer.render(scene, camera);
  assert.equal(info.render.drawCalls, 1);
  assert.equal(info.render.triangles, 2);
  info.reset();
  assert.equal(info.render.drawCalls, 0);
  await flush(renderer);
  assert.equal(info.render.drawCalls, 0);
  assert.equal(info.render.triangles, 0);
  assert.equal(hooks, 1);
  assert.equal(f.device.snapshots.flat().length, 2);
});
