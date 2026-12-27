/** Real query descriptors and mapped nanoseconds, never CPU clock estimates. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {RendererInspector} from '../../upstream/three.js/examples/jsm/inspector/RendererInspector.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

function fixture(t, {supported = true, enabled = true, adaptive = false} = {}) {
  const device = geometryDevice(), querySets = [];
  device.features = new Set(supported ? ['timestamp-query'] : []);
  device.limits.maxTextureDimension2D = 8192;
  device.createTexture = descriptor => ({dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...descriptor,
    width: descriptor.size[0] ?? descriptor.size.width, height: descriptor.size[1] ?? descriptor.size.height,
    createView(options = {}) { return {texture: this, ...options}; }, destroy() {this.destroyed = true;}});
  device.createSampler = value => value;
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout() {return {};}});
  device.createComputePipeline = device.createRenderPipeline;
  device.createComputePipelineAsync = async descriptor => device.createComputePipeline(descriptor);
  if (adaptive) {
    device.createRenderPipelineAsync = device.createComputePipelineAsync;
    device.queue.writeTexture = () => {};
  }
  device.computePasses = [];
  device.dispatches = 0;
  device.createQuerySet = descriptor => {
    const query = {...descriptor, values: [0n, 0n], destroy() {this.destroyed = true;}};
    querySets.push(query); return query;
  };
  const allocate = device.createBuffer;
  device.createBuffer = descriptor => {
    const buffer = allocate(descriptor);
    if (descriptor.usage & 1) buffer.mapAsync = async () => device.onMap?.(descriptor.label);
    return buffer;
  };
  let clock = 1000000n;
  const encode = device.createCommandEncoder;
  device.createCommandEncoder = () => {
    const encoder = encode();
    return {...encoder, beginRenderPass(descriptor) {
      const pass = encoder.beginRenderPass(descriptor), timestamps = descriptor.timestampWrites;
      if (timestamps?.beginningOfPassWriteIndex !== undefined)
        timestamps.querySet.values[timestamps.beginningOfPassWriteIndex] = clock;
      clock += 250000n;
      return {...pass, end() {
        pass.end();
        if (timestamps?.endOfPassWriteIndex !== undefined) timestamps.querySet.values[timestamps.endOfPassWriteIndex] = clock;
      }};
    }, beginComputePass(descriptor = {}) {
      device.computePasses.push(descriptor);
      const timestamps = descriptor.timestampWrites;
      if (timestamps?.beginningOfPassWriteIndex !== undefined)
        timestamps.querySet.values[timestamps.beginningOfPassWriteIndex] = clock;
      // A single timed pass can contain multiple dispatches.
      function dispatch() { device.dispatches++; clock += 250000n; }
      return {setPipeline() {}, setBindGroup() {}, dispatchWorkgroups: dispatch, dispatchWorkgroupsIndirect: dispatch,
        end() { if (timestamps?.endOfPassWriteIndex !== undefined) timestamps.querySet.values[timestamps.endOfPassWriteIndex] = clock; }};
    }, resolveQuerySet(query, first, count, buffer, offset) {
      new BigUint64Array(buffer.data, offset, count).set(query.values.slice(first, first + count));
    }, copyBufferToBuffer(source, from, destination, to, size) {
      new Uint8Array(destination.data, to, size).set(new Uint8Array(source.data, from, size));
    }};
  };
  const makeCanvas = () => {
    let configured;
    return {width: 32, height: 32, style: {}, getContext: () => ({configure(value) { configured = value; },
      unconfigure() {}, getCurrentTexture: () => device.createTexture({size: [32, 32], format: configured.format, usage: 16})})};
  };
  const canvas = makeCanvas();
  const Renderer = createWebGPURendererClass(T, adaptive ? {visualPreset: 'studio', idleRefine: false,
    adaptiveGovernor: {targetFrameMs: 2, warmupFrames: 2}} : {});
  const renderer = new Renderer({canvas, device, trackTimestamp: enabled});
  renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 20); camera.position.z = 4;
  const geometry = new T.PlaneGeometry(), material = adaptive ? new T.MeshBasicMaterial() : new T.MeshBasicNodeMaterial();
  scene.add(new T.Mesh(geometry, material));
  t.after(() => {renderer.dispose(); geometry.dispose(); material.dispose();});
  return {renderer, scene, camera, device, querySets, makeCanvas};
}

test('adaptive canvas times scene through presentation with a single reusable query pair', async t => {
  const f = fixture(t, {adaptive: true, enabled: false});
  await f.renderer.compileAsync(f.scene, f.camera);
  for (let i = 0; i < 3; ++i) {
    f.renderer.render(f.scene, f.camera);
    await f.renderer.waitForGPU();
  }
  const gov = f.renderer.info.f3d.visualPreset.governor;
  assert.equal(gov.samplesObserved, 3);
  assert.ok(gov.ewmaMs > 2, 'includes intervening visual dispatches');
  assert.equal(gov.tierChanges.length, 1);
  assert.equal(gov.renderScale, .9);
  assert.deepEqual(gov.lastRaster, {width: 32, height: 32, requestedScale: .9, activeWidth: 28, activeHeight: 28});
  assert.deepEqual(f.querySets.map(q => q.count), [2]);
  assert.equal(f.renderer.info.render.timestamp, 0, 'private samples never publish to Inspector');
});

test('a delayed adaptive sample cannot cross resize and restore, or block later submissions', async t => {
  const {renderer, scene, camera, device, querySets} = fixture(t, {adaptive: true, enabled: false});
  await renderer.compileAsync(scene, camera);
  let release;
  device.onMap = label => label === 'f3d-timestamp-readback' && new Promise(resolve => { release = resolve; });
  renderer.render(scene, camera);
  assert.ok(release);
  renderer.render(scene, camera);
  assert.equal(renderer.info.f3d.presentedRenders, 2);
  assert.equal(querySets.length, 1);
  renderer.setSize(64, 32);
  renderer.setSize(32, 32);
  device.onMap = null;
  release();
  await renderer.waitForGPU();
  assert.equal(renderer.info.f3d.visualPreset.governor.samplesObserved, 0);
  assert.equal(renderer.info.f3d.visualPreset.governor.droppedSamples, 1);
  renderer.render(scene, camera);
  renderer.getCanvasTarget().setSize(32, 32); // Same extent does not invalidate this sample.
  await renderer.waitForGPU();
  assert.equal(renderer.info.f3d.visualPreset.governor.samplesObserved, 1);
  assert.equal(renderer.getRenderScale(), 1);
});

test('a manual scale edit retires a pending sample and rebases the next adaptive step', async t => {
  const {renderer, scene, camera} = fixture(t, {adaptive: true, enabled: false});
  await renderer.compileAsync(scene, camera);
  renderer.render(scene, camera);
  renderer.setRenderScale(.65);
  await renderer.waitForGPU();
  assert.equal(renderer.info.f3d.visualPreset.governor.samplesObserved, 0);
  for (let i = 0; i < 2; i++) {
    renderer.render(scene, camera);
    await renderer.waitForGPU();
  }
  assert.equal(renderer.info.f3d.visualPreset.governor.lastRaster.requestedScale, .65);
  assert.equal(renderer.getRenderScale(), .55, 'overload must not jump back up from .65 to .90');
});

test('adaptive sampling defers to Inspector, explicit viewports and devices without timestamps', async t => {
  for (const options of [{supported: false}, {enabled: true}, {viewport: true}]) {
    const {renderer, scene, camera, querySets} = fixture(t, {adaptive: true, enabled: false, ...options});
    await renderer.compileAsync(scene, camera);
    if (options.viewport) renderer.setViewport(0, 0, 24, 24);
    renderer.render(scene, camera);
    await renderer.waitForGPU();
    if (options.enabled) assert.ok(await renderer.resolveTimestampsAsync() > 0);
    else assert.equal(querySets.length, 0);
    assert.equal(renderer.info.f3d.visualPreset.governor.samplesObserved, 0);
    assert.equal(renderer.getRenderScale(), 1);
  }
});

test('adaptive timing failure leaves subsequent presentations at fixed quality', async t => {
  for (const allocation of [false, true]) {
    const {renderer, scene, camera, device} = fixture(t, {adaptive: true, enabled: false});
    await renderer.compileAsync(scene, camera);
    if (allocation) device.createQuerySet = () => { throw Error('no query sets'); };
    else device.onMap = label => { if (label === 'f3d-timestamp-readback') throw Error('failed read'); };
    for (let i = 0; i < 2; i++) {
      renderer.render(scene, camera);
      await renderer.waitForGPU();
    }
    assert.equal(renderer.info.f3d.presentedRenders, 2);
    assert.equal(renderer.info.f3d.visualPreset.governor.state, 'gated-no-timestamps');
    assert.equal(renderer.getRenderScale(), 1);
  }
});

test('native renderer exposes asynchronous GPU timestamp resolution and honors the source constructor option', t => {
  const f = fixture(t);
  assert.equal(typeof f.renderer.resolveTimestampsAsync, 'function');
  assert.equal(f.renderer.backend.trackTimestamp, true);
  assert.equal(f.querySets.length, 0);
});

test('native backend queries do not initialize the renderer and use the device selected at init', async t => {
  const {renderer, device} = fixture(t), {backend} = renderer;
  assert.equal(backend.renderer, null);
  assert.equal(backend.parameters.device, device);
  assert.equal(backend.parameters.alpha, true);
  assert.deepEqual(backend.parameters.requiredLimits, {});
  assert.throws(() => backend.hasFeature('timestamp-query'), TypeError);
  assert.equal(await backend.resolveTimestampsAsync(), undefined);
  assert.equal(renderer.hasInitialized(), false);
  const replacement = {...device, features: new Set(['texture-compression-bc'])};
  const feature = backend.hasFeature, calls = [];
  backend.hasFeature = function (name) {
    assert.equal(this, backend);
    assert.equal(this.renderer, renderer);
    assert.equal(this.device, replacement);
    calls.push(name);
    return feature.call(this, name);
  };
  const ready = renderer.init();
  assert.equal(backend.renderer, renderer);
  assert.equal(backend.device, null);
  assert.deepEqual(calls, []);
  backend.parameters.device = replacement;
  await ready;
  assert.deepEqual(calls, ['timestamp-query']);
  assert.equal(backend.trackTimestamp, false);
  renderer.hasFeature = renderer.resolveTimestampsAsync = () => assert.fail('direct backend call reentered renderer');
  assert.equal(backend.hasFeature('texture-compression-s3tc'), true);
  assert.equal(await backend.resolveTimestampsAsync(), undefined);
  assert.deepEqual(backend.getTimestampFrames('missing'), []);
  backend.trackTimestamp = true;
  assert.equal(await backend.resolveTimestampsAsync('missing'), undefined);
});

test('native renderer delegates queries to the live backend with the pinned receiver and defaults', async t => {
  const {renderer} = fixture(t, {enabled: false}), {backend} = renderer, calls = [];
  backend.hasFeature = function (name) { calls.push([this === backend, name]); return 17; };
  backend.resolveTimestampsAsync = function (type) { calls.push([this === backend, type]); return 31; };
  assert.throws(() => renderer.hasFeature('early'), /before the backend is initialized/);
  assert.equal(await renderer.resolveTimestampsAsync(), 31);
  assert.equal(renderer.hasFeature('sync'), 17);
  assert.equal(await renderer.hasFeatureAsync('async'), 17);
  assert.equal(await renderer.resolveTimestampsAsync('compute'), 31);
  assert.deepEqual(calls, [[true, 'render'], [true, 'sync'], [true, 'async'], [true, 'compute']]);
  const error = new Error('Inspector backend');
  backend.resolveTimestampsAsync = () => { throw error; };
  await assert.rejects(renderer.resolveTimestampsAsync(), value => value === error);
});

test('cold queued renders retain their captured frame and publish only mapped GPU duration', async t => {
  const f = fixture(t);
  const uids = [];
  f.renderer.inspector.beginRender = uid => uids.push(uid);
  await f.renderer.init();
  f.renderer.info.frame = 3;
  f.renderer.render(f.scene, f.camera);
  f.renderer.info.frame = 4;
  f.renderer.render(f.scene, f.camera);
  const resolving = f.renderer.resolveTimestampsAsync();
  assert.ok(resolving instanceof Promise);
  assert.equal(f.renderer.info.render.timestamp, 0);
  assert.equal(await resolving, .25);
  await f.renderer.waitForGPU();
  assert.deepEqual(f.renderer.backend.getTimestampFrames('render'), [3, 4]);
  for (const uid of uids) {
    assert.equal(f.renderer.backend.hasTimestampQuery(uid), true);
    assert.equal(f.renderer.backend.getTimestamp(uid), .25);
  }
  assert.equal(f.renderer.info.render.timestamp, .25);
  assert.equal(f.querySets.length, 1);
  assert.equal(await f.renderer.resolveTimestampsAsync('compute'), undefined);
  f.renderer.dispose();
  assert.ok(f.querySets.every(query => query.destroyed));
});

test('a warm native scissored render clears and draws in one timed pass', async t => {
  const f = fixture(t);
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(f.querySets.length, 0, 'compilation does not create a timing sample');
  f.renderer.setScissor(1, 2, 4, 5); f.renderer.setScissorTest(true);
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const writes = f.device.passes.filter(pass => pass.desc.timestampWrites).map(pass => pass.desc.timestampWrites);
  assert.equal(writes.length, 1);
  assert.equal(writes[0].querySet, f.querySets[0]);
  assert.equal(writes[0].beginningOfPassWriteIndex, 0);
  assert.equal(writes[0].endOfPassWriteIndex, 1);
  assert.equal(await f.renderer.backend.resolveTimestampsAsync('render'), .25);
});

test('unsupported devices and disabled tracking submit the same draws without query allocation', async t => {
  for (const options of [{supported: false}, {enabled: false}]) {
    const f = fixture(t, options);
    await f.renderer.init();
    f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
    assert.equal(await f.renderer.resolveTimestampsAsync(), undefined);
    assert.equal(f.renderer.info.render.timestamp, 0);
    assert.equal(f.querySets.length, 0);
    assert.ok(f.device.passes.some(pass => pass.draws.length));
    assert.equal(f.renderer.backend.hasTimestamp, true, 'the r186 WebGPU backend exposes the timestamp API');
    assert.equal(f.renderer.hasFeature('timestamp-query'), options.supported !== false);
    assert.equal(f.renderer.backend.trackTimestamp, false);
    if (options.enabled === false) {
      f.renderer.backend.trackTimestamp = true;
      f.renderer.render(f.scene, f.camera);
      assert.equal(await f.renderer.resolveTimestampsAsync(), .25);
    }
  }
});

test('a queued compute group measures its actual kernels under the captured Inspector UID', async t => {
  const f = fixture(t), uids = [], kernel = T.TSL.Fn(() => {})().compute(1);
  await f.renderer.init();
  f.renderer.inspector.beginCompute = uid => uids.push(uid);
  let release;
  f.renderer._preparing = new Promise(resolve => { release = resolve; });
  f.renderer.info.frame = 7;
  const issued = f.renderer.compute([kernel, kernel]);
  f.renderer.info.frame = 8;
  const resolving = f.renderer.resolveTimestampsAsync('compute');
  release(); await issued;
  assert.equal(await resolving, .5);
  assert.deepEqual(f.renderer.backend.getTimestampFrames('compute'), [7]);
  assert.equal(f.renderer.backend.getTimestamp(uids[0]), .5);
  assert.equal(f.renderer.info.compute.timestamp, .5);
  assert.equal(f.device.dispatches, 2);
  assert.equal(f.device.computePasses.length, 1);
  assert.equal(f.querySets.length, 1);
  assert.equal(f.device.computePasses[0].timestampWrites.querySet, f.querySets[0]);
});

test('Inspector observes the converted scene and child output with their own queued GPU timestamps', async t => {
  const {renderer: r, scene, camera} = fixture(t);
  const inspector = new RendererInspector();
  inspector.resolveTimestamp = () => {};
  r.inspector = inspector;
  r.outputColorSpace = T.SRGBColorSpace;
  const passes = [], begin = r.backend.beginRender;
  r.backend.beginRender = function (context, ...args) {
    passes.push([inspector.currentRender, this.getTimestampUID(context), context.camera, context.renderTarget]);
    return begin.call(this, context, ...args);
  };
  await r.init();
  r.info.frame = 7;
  inspector.begin();
  let target, after;
  scene.onBeforeRender = (renderer, root, view, value) => { target = value; };
  scene.onAfterRender = () => { after = inspector.currentRender; };
  r.render(scene, camera);
  const [parent, output] = inspector.currentFrame.renders;
  assert.ok(target?.isPostProcessingRenderTarget);
  assert.equal(parent.renderTarget, target);
  assert.equal(parent.scene, scene);
  assert.equal(parent.camera, camera);
  assert.equal(after, parent);
  assert.equal(output.scene.isQuadMesh, true);
  assert.equal(output.camera, output.scene.camera);
  assert.equal(output.name, 'Output Color Transform');
  assert.equal(output.renderTarget, null);
  assert.equal(output.parent, parent);
  assert.deepEqual(parent.children, [output]);
  assert.notEqual(parent.uid, output.uid);
  assert.equal(inspector.currentRender, null);
  inspector.finish();
  assert.equal(await r.resolveTimestampsAsync(), .5);
  for (const record of [parent, output]) {
    const pass = passes.find(([accepted]) => accepted === record);
    assert.ok(pass, record.name);
    assert.equal(pass[1], record.uid);
    assert.equal(pass[2], record.camera);
    assert.equal(pass[3], record.renderTarget);
    assert.equal(r.backend.getTimestamp(record.uid), .25);
  }
  assert.equal(inspector.currentRender, null);
});

test('Studio exposes the logical output quad without inventing a second native timestamp', async t => {
  const {renderer: r, scene, camera} = fixture(t, {adaptive: true});
  r.outputColorSpace = T.SRGBColorSpace;
  r.inspector = new RendererInspector();
  r.inspector.resolveTimestamp = () => {};
  await r.init();
  r.inspector.begin();
  let target;
  scene.onBeforeRender = (renderer, root, view, value) => { target = value; };
  r.render(scene, camera);
  const [parent, output] = r.inspector.currentFrame.renders;
  assert.ok(target?.isPostProcessingRenderTarget);
  assert.equal(parent.renderTarget, target);
  assert.equal(output.parent, parent);
  assert.equal(output.scene.isQuadMesh, true);
  assert.equal(output.renderTarget, null);
  await r.resolveTimestampsAsync();
  assert.equal(r.backend.hasTimestampQuery(parent.uid), true);
  assert.equal(r.backend.hasTimestampQuery(output.uid), false);
});

test('queued CanvasTarget switches preserve separate call timestamps in one logical frame', async t => {
  const f = fixture(t), uids = [];
  await f.renderer.init();
  f.renderer.inspector.beginRender = uid => uids.push(uid);
  const main = f.renderer.getCanvasTarget(), preview = new T.CanvasTarget(f.makeCanvas());
  f.renderer.info.frame = 9;
  f.renderer.render(f.scene, f.camera);
  f.renderer.setCanvasTarget(preview); f.renderer.render(f.scene, f.camera);
  f.renderer.setCanvasTarget(main); f.renderer.render(f.scene, f.camera);
  assert.equal(await f.renderer.resolveTimestampsAsync(), .75);
  assert.deepEqual(f.renderer.backend.getTimestampFrames('render'), [9]);
  assert.equal(new Set(uids).size, 3);
  assert.ok(uids.every(uid => f.renderer.backend.getTimestamp(uid) === .25));
  assert.equal(f.renderer.getCanvasTarget(), main);
});

for (const reason of ['disposal', 'device loss', 'map abort before loss'])
test(`${reason} interrupts a timestamp map and destroys owned queries and buffers`, async t => {
  const f = fixture(t);
  await f.renderer.compileAsync(f.scene, f.camera);
  if (reason !== 'disposal') {
    f.renderer.render(f.scene, f.camera);
    assert.equal(await f.renderer.resolveTimestampsAsync(), .25);
    f.renderer.info.render.timestamp = 99; // The public counter is not the pool's last measurement.
    f.renderer.info.frame++;
  }
  let issued, abortMap;
  const mapping = new Promise(resolve => { issued = resolve; });
  f.device.onMap = () => new Promise((_, reject) => { abortMap = reject; issued(); });
  f.renderer.render(f.scene, f.camera);
  const pending = f.renderer.resolveTimestampsAsync(); pending.catch(() => {});
  await mapping;
  if (reason !== 'disposal') {
    if (reason === 'device loss') f.device.lose();
    else abortMap(new DOMException('Buffer unmapped', 'AbortError'));
    assert.equal(await pending, .25);
    if (reason === 'map abort before loss') f.device.lose();
    assert.equal(f.renderer.info.render.timestamp, .25);
    assert.equal(await f.renderer.backend.resolveTimestampsAsync('render'), .25);
    assert.equal(await f.renderer.resolveTimestampsAsync('compute'), undefined);
    assert.deepEqual(f.renderer.backend.getTimestampFrames('render'), []);
    assert.throws(() => f.renderer._timestamps.begin('render', 'render:3:f3'),
      reason === 'device loss' ? {code: 'THREE_TIMESTAMP_LOST'} : {name: 'AbortError'});
  } else {
    f.renderer.dispose();
    await assert.rejects(pending, {code: 'THREE_TIMESTAMP_DISPOSED'});
  }
  assert.ok(f.querySets.every(query => query.destroyed));
  assert.ok(f.device.buffers.filter(buffer => buffer.label?.startsWith('f3d-timestamp')).every(buffer => buffer.destroyed));
});
