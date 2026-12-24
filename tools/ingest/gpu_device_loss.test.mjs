import assert from 'node:assert/strict';
import test from 'node:test';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {subscribeGpuDeviceLoss, waitForGpuWork} from './gpu_device_loss.mjs';
import {createGpuBufferGeometry} from './gpu_buffer_geometry.mjs';

function lossFixture() {
  let resolve, reject, subscriptions = 0;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  const then = promise.then.bind(promise);
  promise.then = (...args) => { subscriptions++; return then(...args); };
  return {promise, resolve, reject, get subscriptions() { return subscriptions; }};
}

test('completed operations share a single shutdown reaction across frames', async () => {
  const stopped = lossFixture();
  for (let frame = 0; frame < 2000; frame++) {
    assert.equal(await waitForGpuWork(Promise.resolve(frame), stopped.promise), frame);
  }
  const workFailure = new Error('validation');
  await assert.rejects(waitForGpuWork(Promise.reject(workFailure), stopped.promise), error => error === workFailure);
  const live = lossFixture();
  const waiting = [waitForGpuWork(live.promise, stopped.promise), waitForGpuWork(live.promise, stopped.promise)];
  assert.equal(stopped.subscriptions, 1);
  const lost = new Error('device lost');
  stopped.reject(lost);
  for (const pending of waiting) await assert.rejects(pending, error => error === lost);
  live.reject(new Error('late native failure'));
});

test('disposed owners remove subscriptions without accumulating native promise reactions', async () => {
  const lost = lossFixture(), seen = [];
  for (let index = 0; index < 1000; index++) {
    const release = subscribeGpuDeviceLoss(lost.promise, () => assert.fail('disposed owner'));
    release(); release();
  }
  subscribeGpuDeviceLoss(lost.promise, info => seen.push(info));
  assert.equal(lost.subscriptions, 1);
  const info = {reason: 'unknown', message: 'adapter removed'};
  lost.resolve(info); await Promise.resolve();
  assert.deepEqual(seen, [info]);
});

test('loss cleanup can retire another owner before its notification', async () => {
  const lost = lossFixture(), seen = [];
  let releaseSecond;
  subscribeGpuDeviceLoss(lost.promise, () => { seen.push('first'); releaseSecond(); });
  releaseSecond = subscribeGpuDeviceLoss(lost.promise, () => assert.fail('retired child'));
  subscribeGpuDeviceLoss(lost.promise, () => seen.push('third'));
  lost.resolve({reason: 'unknown'}); await Promise.resolve();
  assert.deepEqual(seen, ['first', 'third']);
});

for (const rejected of [false, true]) test(`late loss subscriptions remain asynchronous and cancellable (${rejected})`, async () => {
  const lost = lossFixture(), reason = new Error('native loss rejection'), seen = [];
  const receive = value => seen.push(value);
  subscribeGpuDeviceLoss(lost.promise, receive, receive);
  if (rejected) lost.reject(reason); else lost.resolve(reason);
  await Promise.resolve(); assert.deepEqual(seen, [reason]);
  subscribeGpuDeviceLoss(lost.promise, receive, receive);
  const release = subscribeGpuDeviceLoss(lost.promise, () => assert.fail('cancelled'), () => assert.fail('cancelled'));
  release(); assert.deepEqual(seen, [reason]);
  await Promise.resolve(); assert.deepEqual(seen, [reason, reason]);
  assert.equal(lost.subscriptions, 1);
});

test('geometry residency release preserves the loss subscription for legal reuse', async () => {
  const lost = lossFixture(), device = {
    lost: lost.promise, limits: {maxBufferSize: 65536},
    createBuffer: () => ({destroy() {}}), pushErrorScope() {}, popErrorScope: async () => null,
    queue: {writeBuffer() {}, onSubmittedWorkDone: async () => {}},
  };
  const geometry = {attributes: {position: {array: new Float32Array(9), count: 3, itemSize: 3, version: 0,
    updateRanges: [], clearUpdateRanges() { this.updateRanges = []; }, onUploadCallback() {}}}};
  const owner = createGpuBufferGeometry(device, geometry);
  await owner.whenIdle(); owner.release(); owner.update();
  assert.equal(owner.vertexCount, 3);
  lost.resolve({message: 'lost after residency recreation'}); await Promise.resolve();
  await assert.rejects(owner.whenIdle(), {code: 'GEOMETRY_GPU_LOST'});
  assert.equal(owner.bufferBytes, 0); owner.dispose();
});

test('disposed canvas, target, session and geometry graphs are collectible while their borrowed device stays live', () => {
  // Run with an explicit collector in a child so the normal test command needs
  // no V8 flags. These are real production owners over a recording GPU boundary,
  // not an assertion about actual driver allocation or rendered pixels.
  const source = `
    import assert from 'node:assert/strict';
    import {createGpuCanvasTarget} from './gpu_canvas.mjs';
    import {createGpuCanvasRenderer} from './gpu_canvas_renderer.mjs';
    import {createGpuRenderTarget} from './gpu_render_target.mjs';
    import {createGpuRenderTargetRenderer} from './gpu_render_target_renderer.mjs';
    import {createGpuBufferGeometry} from './gpu_buffer_geometry.mjs';
    import {createGpuAnimationBloom} from './animation_bloom.mjs';
    import {createGpuAnimationPostprocessor} from './animation_postprocess.mjs';
    import {createGpuAnimationPresentation} from './animation_presentation.mjs';
    import {gpuPostprocessFixture} from './fixtures/animation/gpu_postprocess_fixture.mjs';
    import {subscribeGpuDeviceLoss} from './gpu_device_loss.mjs';
    let lose, subscriptions = 0;
    const lost = new Promise(resolve => { lose = resolve; }), then = lost.then.bind(lost);
    lost.then = (...args) => { subscriptions++; return then(...args); };
    const device = {lost, limits: {maxTextureDimension2D: 4096, maxBufferSize: 65536},
      pushErrorScope() {}, popErrorScope: async () => null,
      queue: {onSubmittedWorkDone: async () => {}, writeBuffer() {}},
      createBuffer: () => ({destroy() {}}),
      createTexture: () => ({createView: () => ({}), destroy() {}}),
      destroy() { assert.fail('borrowed device'); }};
    const canvas = () => ({width: 16, height: 8, getContext: () => ({
      configure() {}, unconfigure() {}, getCurrentTexture() {}})});
    const factory = () => ({render() {}, dispose() {}, whenIdle: async () => {}});
    const hdr = gpuPostprocessFixture().device;
    hdr.lost = lost;
    const refs = [];
    async function cycle() {
      for (let index = 0; index < 50; index++) {
        const surface = canvas(), target = createGpuCanvasTarget(device, surface);
        await target.whenIdle(); target.dispose(); refs.push(new WeakRef(surface), new WeakRef(target));
        const session = await createGpuCanvasRenderer(canvas(), factory, {device});
        session.dispose(); refs.push(new WeakRef(session), new WeakRef(session.canvas));
        const output = createGpuRenderTarget(device);
        await output.whenIdle(); output.dispose(); refs.push(new WeakRef(output));
        const offscreen = await createGpuRenderTargetRenderer(device, factory);
        offscreen.dispose(); refs.push(new WeakRef(offscreen));
        const geometry = {attributes: {position: {array: new Float32Array(9), count: 3, itemSize: 3, version: 0,
          updateRanges: [], clearUpdateRanges() { this.updateRanges = []; }, onUploadCallback() {}}}};
        const gpu = createGpuBufferGeometry(device, geometry);
        await gpu.whenIdle(); gpu.dispose(); refs.push(new WeakRef(geometry), new WeakRef(gpu));
        for (const owner of [
          await createGpuAnimationBloom(hdr, {levels: 2}),
          await createGpuAnimationPostprocessor(hdr, {bloom: {levels: 2}}),
          await createGpuAnimationPresentation(hdr),
        ]) {
          await owner.whenIdle(); owner.dispose(); refs.push(new WeakRef(owner));
        }
      }
    }
    await cycle();
    for (let turn = 0; turn < 20; turn++) { await new Promise(setImmediate); global.gc(); }
    assert.equal(refs.filter(ref => ref.deref()).length, 0, 'disposed source graphs must not await device loss');
    assert.equal(subscriptions, 1, 'churn must not accumulate dormant promise reactions');
    // A faulty subscriber retains the rejection behavior of its independent
    // promise reaction and cannot prevent other live owners from cleaning up.
    const failure = new Error('cleanup failure'), errors = [];
    process.on('unhandledRejection', reason => errors.push(reason));
    let survivor = false;
    subscribeGpuDeviceLoss(device.lost, () => { throw failure; });
    subscribeGpuDeviceLoss(device.lost, () => { survivor = true; });
    lose({reason: 'unknown'}); await new Promise(setImmediate);
    assert.equal(survivor, true); assert.deepEqual(errors, [failure]);
  `;
  execFileSync(process.execPath, ['--expose-gc', '--input-type=module', '-e', source], {
    cwd: fileURLToPath(new URL('.', import.meta.url)), encoding: 'utf8', timeout: 20000,
  });
});

test('disposed texture, environment and recoverable canvas owners release their live device subscriptions', () => {
  const source = `
    import assert from 'node:assert/strict';
    import {createGpuThreeTextures} from './three_textures.mjs';
    import {createGpuThreeEnvironment} from './three_environment.mjs';
    import {createGpuThreeBackground} from './three_background.mjs';
    import {createThreeStorageTextures} from './three_storage_textures.mjs';
    import {createRecoverableGpuCanvasRenderer} from './gpu_canvas_recovery.mjs';
    import {T} from './fixtures/target_storage_copy_fixture.mjs';
    class DataTexture extends T.Texture {
      constructor() {
        super();
        Object.assign(this, {image: {data: new Uint16Array(32).fill(0x3c00), width: 4, height: 2},
          isDataTexture: true, type: T.HalfFloatType, internalFormat: null, mapping: 303,
          colorSpace: T.LinearSRGBColorSpace, premultiplyAlpha: false, unpackAlignment: 1,
          onUpdate: null, updateRanges: [], version: 1});
        this.source = {data: this.image, dataReady: true, version: 1};
      }
    }
    const three = {...T, REVISION: '186', DataTexture, EquirectangularReflectionMapping: 303};
    let lose, subscriptions = 0;
    const lost = new Promise(resolve => { lose = resolve; }), then = lost.then.bind(lost);
    lost.then = (...args) => { subscriptions++; return then(...args); };
    // Do not keep a test-side allocation log: only production owners may retain
    // these source graphs. Shader compilation/submission is a recorded boundary.
    const device = {lost, limits: {maxTextureDimension2D: 4096, maxBufferSize: 65536,
        minUniformBufferOffsetAlignment: 256},
      pushErrorScope() {}, popErrorScope: async () => null,
      queue: {onSubmittedWorkDone: async () => { if (device.failFence) throw new Error('injected completion failure'); },
        writeBuffer() {}, writeTexture() {}, submit() {}},
      createBuffer: () => ({destroy() {}}),
      createTexture: descriptor => {
        if (device.failTexture) throw new Error('injected allocation failure');
        return {...descriptor, width: descriptor.size[0], height: descriptor.size[1],
        depthOrArrayLayers: descriptor.size[2] ?? 1, dimension: descriptor.dimension ?? '2d',
        sampleCount: descriptor.sampleCount ?? 1, mipLevelCount: descriptor.mipLevelCount ?? 1,
        createView() { return {texture: this}; }, destroy() {}};
      },
      createSampler: () => ({}), createBindGroupLayout: () => ({}), createPipelineLayout: () => ({}),
      createShaderModule: () => ({}), createRenderPipelineAsync: async () => {
        if (device.failPipeline) throw new Error('injected compilation failure');
        return {};
      }, createBindGroup: () => ({}),
      createCommandEncoder: () => ({beginRenderPass: () => ({setPipeline() {}, setBindGroup() {}, draw() {}, end() {}}),
        finish: () => ({})}),
      destroy() { assert.fail('borrowed device'); }};
    const canvas = () => ({width: 4, height: 2, getContext: () => ({
      configure() {}, unconfigure() {}, getCurrentTexture() {}})});
    const factory = () => ({render() {}, dispose() {}, whenIdle: async () => {}});
    const environmentOptions = {three, size: 2, diffuseSize: 1, lutSize: 2, samples: 1};
    const refs = [];
    async function cycle() {
      for (let index = 0; index < 20; index++) {
        const panorama = new DataTexture(), backdrop = new DataTexture();
        const environment = await createGpuThreeEnvironment(device, panorama, environmentOptions);
        const background = await createGpuThreeBackground(device, backdrop, {three});
        const textures = createGpuThreeTextures(device, {three});
        const storage = createThreeStorageTextures(three, {getDevice: () => device});
        const texture = new T.StorageTexture(); storage.ensure(storage.capture(texture));
        await storage.whenIdle();
        const session = await createRecoverableGpuCanvasRenderer(canvas(), factory, {device});
        environment.dispose(); background.dispose(); textures.dispose(); storage.dispose(); session.dispose();
        for (const value of [panorama, backdrop, environment, background, textures, storage, texture, session, session.canvas])
          refs.push(new WeakRef(value));
      }
    }
    await cycle();
    async function failedConstruction() {
      const panorama = new DataTexture(), backdrop = new DataTexture(), surface = canvas();
      device.failPipeline = true;
      await assert.rejects(createGpuThreeEnvironment(device, panorama, environmentOptions), /injected compilation failure/);
      await assert.rejects(createGpuThreeBackground(device, backdrop, {three}), /injected compilation failure/);
      device.failPipeline = false;
      const storage = createThreeStorageTextures(three, {getDevice: () => device}), texture = new T.StorageTexture();
      device.failTexture = true;
      assert.throws(() => storage.ensure(storage.capture(texture)), /injected allocation failure/);
      device.failTexture = false;
      const textures = createGpuThreeTextures(device, {three});
      device.failFence = true;
      await assert.rejects(textures.whenIdle(), /injected completion failure/);
      device.failFence = false;
      await assert.rejects(createRecoverableGpuCanvasRenderer(surface, () => { throw new Error('injected factory failure'); },
        {device}), /injected factory failure/);
      for (const value of [panorama, backdrop, surface, storage, texture, textures]) refs.push(new WeakRef(value));
    }
    await failedConstruction();
    for (let turn = 0; turn < 20; turn++) { await new Promise(setImmediate); global.gc(); }
    assert.equal(refs.filter(ref => ref.deref()).length, 0, 'disposed texture and canvas graphs must not await device loss');
    assert.equal(subscriptions, 1, 'texture and recovery churn must share one native loss reaction');
    const environment = await createGpuThreeEnvironment(device, new DataTexture(), environmentOptions);
    const background = await createGpuThreeBackground(device, new DataTexture(), {three});
    const textures = createGpuThreeTextures(device, {three});
    const sampled = new DataTexture();
    textures.prepare([sampled]); sampled.dispose(); textures.prepare([sampled]);
    textures.retain([]); textures.prepare([sampled]);
    const storage = createThreeStorageTextures(three, {getDevice: () => device});
    const stored = new T.StorageTexture();
    storage.ensure(storage.capture(stored)); stored.dispose(); storage.ensure(storage.capture(stored));
    const session = await createRecoverableGpuCanvasRenderer(canvas(), factory, {device});
    lose({reason: 'unknown', message: 'device removed'}); await new Promise(setImmediate);
    assert.equal(environment.failed, true); assert.equal(environment.allocatedBytes, 0);
    assert.equal(background.failed, true); assert.equal(background.allocatedBytes, 0);
    assert.equal(textures.failed, true);
    await assert.rejects(storage.whenIdle(), {code: 'THREE_STORAGE_TEXTURE_DEVICE_LOST'});
    assert.equal(storage.allocatedBytes, 0);
    assert.equal(session.state, 'lost'); assert.equal(session.recoverable, true);
    environment.dispose(); background.dispose(); textures.dispose(); storage.dispose(); session.dispose();
  `;
  execFileSync(process.execPath, ['--expose-gc', '--input-type=module', '-e', source], {
    cwd: fileURLToPath(new URL('.', import.meta.url)), encoding: 'utf8', timeout: 20000,
  });
});

test('renderer, program and compute churn releases CPU arenas while the borrowed device stays live', () => {
  const source = `
    import assert from 'node:assert/strict';
    import {createGpuAnimationRenderer} from './animation_render.mjs';
    import {createProgramUniformArena} from './animation_program_uniforms.mjs';
    import {createThreeNodeProgramMeshes} from './three_node_program_gpu.mjs';
    import {createGpuCompute} from './gpu_compute.mjs';
    let lose, subscriptions = 0, liveBuffers = 0;
    const lost = new Promise(resolve => { lose = resolve; }), then = lost.then.bind(lost);
    lost.then = (...args) => { subscriptions++; return then(...args); };
    const refs = [];
    // No allocation log retains a disposed owner or its CPU shadow. This tests
    // production resource owners at a recording boundary, not GPU driver memory.
    const device = {lost, features: new Set(), limits: {
        minUniformBufferOffsetAlignment: 256, maxBufferSize: 2**26,
        maxUniformBufferBindingSize: 65536, maxDynamicUniformBuffersPerPipelineLayout: 8,
        maxBindGroups: 4, maxUniformBuffersPerShaderStage: 12, maxVertexBuffers: 8,
        maxVertexAttributes: 16, maxVertexBufferArrayStride: 2048,
        maxSamplersPerShaderStage: 16, maxSampledTexturesPerShaderStage: 16},
      pushErrorScope() {}, popErrorScope: async () => null,
      createBuffer(descriptor) {
        const bytes = new ArrayBuffer(descriptor.size); let destroyed = false;
        const buffer = {...descriptor, getMappedRange: () => bytes, unmap() {}, destroy() {
          if (!destroyed) { destroyed = true; liveBuffers--; }
        }};
        liveBuffers++; refs.push(new WeakRef(buffer)); return buffer;
      },
      createBindGroupLayout: descriptor => descriptor,
      createPipelineLayout: descriptor => descriptor, createBindGroup: descriptor => descriptor,
      createShaderModule: descriptor => descriptor,
      createRenderPipelineAsync: async descriptor => {
        if (device.failPipeline) throw new Error('injected initialization failure');
        return descriptor;
      },
      createCommandEncoder: () => ({}),
      queue: {onSubmittedWorkDone: async () => {}, writeBuffer() {}, submit() {}},
      destroy() { assert.fail('borrowed device'); }};
    const fail = (code, message) => { throw Object.assign(new Error(message), {code}); };
    const scoped = (_device, run) => {
      let value, error; try { value = run(); } catch (reason) { error = reason; }
      const errors = error ? Promise.reject(error) : Promise.resolve(); errors.catch(() => {});
      return {value, error, errors};
    };
    const programOptions = {device, maxDraws: 4, label: 'lifetime', fail, scoped};
    const nodeOptions = {...programOptions, format: 'rgba8unorm', depthFormat: null, sampleCount: 1};
    async function cycle() {
      for (let index = 0; index < 20; index++) {
        const renderer = await createGpuAnimationRenderer(device, {maxDraws: 4});
        const arena = createProgramUniformArena(device, programOptions);
        await arena.register(4096);
        const nodes = createThreeNodeProgramMeshes(nodeOptions);
        const compute = createGpuCompute(device), key = {}, data = new Float32Array(1024);
        compute.upload(key, data); await compute.whenIdle();
        renderer.dispose(); arena.dispose(); nodes.dispose(); compute.dispose();
        renderer.dispose(); arena.dispose(); nodes.dispose(); compute.dispose();
        for (const value of [renderer, arena, nodes, compute, key, data]) refs.push(new WeakRef(value));
      }
      // Failed initialization has no returned owner for the caller to dispose.
      device.failPipeline = true;
      await assert.rejects(createGpuAnimationRenderer(device, {maxDraws: 4}), /injected initialization failure/);
      device.failPipeline = false;
      const cancellation = new AbortController(), reason = new Error('already cancelled');
      cancellation.abort(reason);
      const cancelled = createGpuCompute(device, {signal: cancellation.signal});
      await assert.rejects(cancelled.whenIdle(), error => error === reason);
      refs.push(new WeakRef(cancelled));
    }
    await cycle();
    assert.equal(liveBuffers, 0, 'retired owners release every owned GPU allocation');
    for (let turn = 0; turn < 20; turn++) { await new Promise(setImmediate); global.gc(); }
    assert.equal(refs.filter(ref => ref.deref()).length, 0, 'retired CPU arenas must not wait for a healthy device to be lost');
    assert.equal(subscriptions, 1, 'renderer and compute churn share one native loss observer');
    const renderer = await createGpuAnimationRenderer(device, {maxDraws: 4});
    const arena = createProgramUniformArena(device, programOptions);
    await arena.register(4096);
    const nodes = createThreeNodeProgramMeshes(nodeOptions), compute = createGpuCompute(device);
    compute.upload({}, new Float32Array(16)); await compute.whenIdle();
    assert.ok(liveBuffers > 0);
    lose({reason: 'unknown', message: 'device removed'}); await new Promise(setImmediate);
    await assert.rejects(renderer.whenIdle(), {code: 'ANIMATION_RENDER_LOST'});
    await assert.rejects(arena.whenIdle(), {code: 'ANIMATION_RENDER_LOST'});
    assert.throws(() => nodes.begin(), {code: 'ANIMATION_RENDER_LOST'});
    await assert.rejects(compute.whenIdle(), {code: 'GPU_COMPUTE_DEVICE_LOST'});
    assert.equal(liveBuffers, 0, 'live owners still drain their allocations on real device loss');
    renderer.dispose(); arena.dispose(); nodes.dispose(); compute.dispose();
  `;
  execFileSync(process.execPath, ['--expose-gc', '--input-type=module', '-e', source], {
    cwd: fileURLToPath(new URL('.', import.meta.url)), encoding: 'utf8', timeout: 20000,
  });
});

test('disposed query, readback and transfer owners release their source graphs on a live borrowed device', () => {
  const source = `
    import assert from 'node:assert/strict';
    import * as T from '../../upstream/three.js/build/three.webgpu.js';
    import {createThreeTimestampQueries} from './three_timestamp_queries.mjs';
    import {createThreeOcclusionQueries} from './three_occlusion_queries.mjs';
    import {createThreeFramebufferTextures} from './three_framebuffer_textures.mjs';
    import {createThreeDepthTextures} from './three_depth_textures.mjs';
    import {createThreeComputeTargets} from './three_compute_targets.mjs';
    import {createStorageTextureTransfers} from './three_storage_texture_transfer.mjs';
    import {createGpuAnimationReadback} from './animation_readback.mjs';
    let lose, subscriptions = 0, queries = 0;
    const lost = new Promise(resolve => { lose = resolve; }), then = lost.then.bind(lost);
    lost.then = (...args) => { subscriptions++; return then(...args); };
    const device = {lost, features: new Set(['timestamp-query']),
      limits: {maxTextureDimension2D: 4096, maxBufferSize: 65536},
      pushErrorScope() {}, popErrorScope: async () => null,
      queue: {submit() {}, onSubmittedWorkDone: async () => {}},
      createQuerySet() {
        let destroyed = false; queries++;
        return {destroy() { if (!destroyed) { destroyed = true; queries--; } }};
      },
      createBuffer: () => ({destroy() {}}), createCommandEncoder: () => ({}),
      destroy() { assert.fail('borrowed device'); }};
    function group(signal) {
      // The accessors model their real renderer captures; no recording log is
      // allowed to retain the renderer, target table or source textures.
      const renderer = {_device: device, _initialized: true, isWebGPURenderer: true,
        _storageTextures: {}, _targetLifetime: {signal}, format: 'rgba8unorm'};
      const getDevice = () => renderer._device;
      const timestamps = createThreeTimestampQueries({getDevice, enabled: () => true, signal});
      const occlusion = createThreeOcclusionQueries({getDevice});
      const framebuffer = createThreeFramebufferTextures({three: T, device, signal, getFormat: () => renderer.format});
      const depth = createThreeDepthTextures({three: T, device, signal});
      const targets = {captureNativeTexture() {}, validateNativeTextures() {}, withNativeTextures() {}, assertCurrent() {}};
      const compute = createThreeComputeTargets({targets, device, signal});
      const transfers = createStorageTextureTransfers(renderer), readback = createGpuAnimationReadback(device);
      const color = new T.FramebufferTexture(2, 2), depthTexture = new T.DepthTexture(2, 2);
      return {renderer, targets, color, depthTexture, timestamps, occlusion, framebuffer, depth, compute, transfers, readback};
    }
    async function activate(g) {
      g.timestamps.begin('render', 'r:1:f1').writes();
      g.occlusion.begin(g.occlusion.context(null), {requested: true}).cancel();
      g.framebuffer.captureBinding({texture: g.color, isSampledTexture: true});
      g.depth.captureBinding({texture: g.depthTexture, isSampledTexture: true});
      await g.transfers.whenIdle();
    }
    function dispose(g) {
      for (const owner of [g.timestamps, g.occlusion, g.framebuffer, g.depth, g.compute, g.transfers, g.readback]) {
        owner.dispose(); owner.dispose();
      }
    }
    const refs = [];
    async function cycle() {
      for (let index = 0; index < 20; index++) {
        const g = group(new AbortController().signal);
        await activate(g); dispose(g);
        for (const value of Object.values(g)) refs.push(new WeakRef(value));
      }
      const cancellation = new AbortController(); cancellation.abort(new Error('already cancelled'));
      const g = group(cancellation.signal);
      // Already-cancelled owners must never install a dormant subscription.
      g.occlusion.dispose(); g.readback.dispose();
      for (const value of Object.values(g)) refs.push(new WeakRef(value));
    }
    await cycle();
    assert.equal(queries, 0);
    for (let turn = 0; turn < 20; turn++) { await new Promise(setImmediate); global.gc(); }
    assert.equal(refs.filter(ref => ref.deref()).length, 0, 'disposed renderer and texture captures must not await device loss');
    assert.equal(subscriptions, 1, 'all disposable owners share the existing native loss observer');
    const live = group(new AbortController().signal); await activate(live);
    // While the device and owners remain live, no completed frame should leave
    // another reaction attached to the same pending shutdown promise.
    const originalThen = Promise.prototype.then, seen = new WeakMap();
    let maxReactions = 0;
    Promise.prototype.then = function (...args) {
      const count = (seen.get(this) ?? 0) + 1;
      seen.set(this, count); maxReactions = Math.max(maxReactions, count);
      return Reflect.apply(originalThen, this, args);
    };
    try {
      for (let frame = 0; frame < 20; frame++) {
        await Promise.all([
          live.framebuffer.validationSnapshot([]), live.compute.validationSnapshot([]), live.depth.validationSnapshot(),
          live.framebuffer.whenIdle(), live.compute.whenIdle(), live.depth.whenIdle(), live.transfers.whenIdle(),
        ]);
      }
    } finally { Promise.prototype.then = originalThen; }
    assert.equal(maxReactions, 1, 'per-frame validation and idle must share shutdown observers');
    lose({reason: 'unknown', message: 'device removed'}); await new Promise(setImmediate);
    assert.throws(() => live.timestamps.begin('render', 'r:2:f2'), {code: 'THREE_TIMESTAMP_LOST'});
    await assert.rejects(live.occlusion.whenIdle(), /THREE_OCCLUSION_LOST/);
    await assert.rejects(live.framebuffer.whenIdle(), {code: 'THREE_FRAMEBUFFER_TEXTURE_LOST'});
    await assert.rejects(live.depth.whenIdle(), {code: 'THREE_DEPTH_TEXTURE_LOST'});
    await assert.rejects(live.compute.whenIdle(), {code: 'THREE_COMPUTE_TARGET_LOST'});
    await assert.rejects(live.transfers.whenIdle(), {code: 'THREE_STORAGE_TRANSFER_DEVICE_LOST'});
    await assert.rejects(live.readback.whenIdle(), {code: 'ANIMATION_READBACK_DEVICE_LOST'});
    assert.equal(queries, 0); dispose(live);
  `;
  execFileSync(process.execPath, ['--expose-gc', '--input-type=module', '-e', source], {
    cwd: fileURLToPath(new URL('.', import.meta.url)), encoding: 'utf8', timeout: 20000,
  });
});
