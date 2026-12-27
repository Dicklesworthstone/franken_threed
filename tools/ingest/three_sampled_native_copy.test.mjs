import test from 'node:test';
import assert from 'node:assert/strict';
import {createGpuThreeTextures} from './three_textures.mjs';
import {createThreeComputeTextures} from './three_compute_textures.mjs';
import {createThreeStorageTextures} from './three_storage_textures.mjs';
import {copyFixtures} from './three_sampled_copy_fixtures.mjs';
import {withStorageTextureCopies} from './three_storage_texture_copy.mjs';
import {cubeCopyFixture, box, point, checkRegion, pattern, failure, deferred} from './three_cube_target_copy_fixtures.mjs';
import * as Pinned from '../../upstream/three.js/build/three.webgpu.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

function setup(t) {
  const fixture = copyFixtures();
  const {T, device, storage} = fixture;
  const inputs = createThreeComputeTextures({storage,
    poolFactory: options => createGpuThreeTextures(device, {three: T, ...options})});
  t.after(() => inputs.dispose());
  return {...fixture, inputs, capture: texture => inputs.captureBinding({texture, isSampledTexture: true})};
}

/** Production public facade, sampled upload owner and target owner. Only the
 * device records byte copies; no GPU shader or browser-pixel claim is made. */
function cubeSetup(t, {native = true, producers = false, storageOptions = {}, poolOptions = {}} = {}) {
  const f = cubeCopyFixture(), {T, storage: stub} = copyFixtures(), {device} = f;
  T.CubeTexture = class CubeTexture extends T.Texture {
    constructor(faces) { super(); this.isCubeTexture = true; this.image = faces; }
  };
  const storage = producers ? createThreeStorageTextures(T, {getDevice: () => device, ...storageOptions}) : stub;
  device.lost = new Promise(() => {});
  device.createSampler = descriptor => ({descriptor});
  const allocate = device.createTexture;
  device.createTexture = descriptor => allocate({...descriptor, size: Array.isArray(descriptor.size)
    ? {width: descriptor.size[0], height: descriptor.size[1], depthOrArrayLayers: descriptor.size[2] ?? 1}
    : descriptor.size});
  device.queue.writeTexture = ({texture, mipLevel = 0, origin = [0, 0, 0]}, data, layout, size) => {
    const image = texture.levels[mipLevel], [x, y, z] = origin, [w, h, d = 1] = size;
    const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const row = w * texture.bytes, pitch = layout.bytesPerRow ?? row, rows = layout.rowsPerImage ?? h;
    for (let layer = 0; layer < d; layer++) for (let line = 0; line < h; line++) {
      const from = (layout.offset ?? 0) + (layer * rows + line) * pitch;
      const to = (((z + layer) * image.height + y + line) * image.width + x) * texture.bytes;
      image.data.set(bytes.subarray(from, from + row), to);
    }
    f.events.push('upload');
  };
  let pool;
  const inputs = createThreeComputeTextures({storage,
    poolFactory: options => pool = createGpuThreeTextures(device, {three: T, nativeCube: native, nativeMedia: native, ...options, ...poolOptions})});
  class Base {
    constructor() {
      Object.assign(this, f.renderer); this.isWebGPURenderer = this._initialized = true;
      if (producers) this._storageTextures = storage;
      this.inspections = []; this.inspector = {copyTextureToTexture: (...args) => this.inspections.push(args)};
    }
    _getSampledTextureInputs() { return inputs; }
    async waitForGPU() { await inputs.whenIdle(); await f.targets.whenIdle(); }
    dispose() { inputs.dispose(); f.targets.dispose(); if (producers) storage.dispose(); }
  }
  const renderer = new (withStorageTextureCopies(Base))();
  t.after(() => renderer.dispose());
  return {...f, T, inputs, renderer, storage, get pool() { return pool; }};
}

for (const [type, depth, first, count] of [['DataTexture', 1, 0, 1], ['DataArrayTexture', 6, 0, 6], ['Data3DTexture', 4, 1, 2]])
  test(`${type} CPU bytes fill selected authored cube faces through the public copy facade`, async t => {
    const f = cubeSetup(t), destination = f.target();
    const bytes = Uint8Array.from({length: 4 * 4 * depth * 4}, (_, i) => (7 + i * 13) % 251);
    const before = bytes.slice(), source = new f.T[type](bytes, 4, 4, depth), face = 6 - count;
    assert.equal(destination.texture.renderTarget, null, 'cube association comes from the target registry');
    assert.equal(f.renderer.copyTextureToTexture(source, destination.texture,
      box(1, 1, first, 2, 2, count), point(0, 0, face), 0, 1), undefined);
    assert.equal(f.commands.length, 1); assert.equal(f.renderer.inspections.length, 1);
    checkRegion(f.commands[0].from.texture, f.native(destination), {destinationLevel: 1,
      sourceOrigin: [1, 1, first], destinationOrigin: [0, 0, face], size: [2, 2, count]});
    assert.deepEqual(bytes, before); assert.equal(source.image.data, bytes);
    assert.equal(f.textures.length, 2, 'one source residency and the shared target allocation');
    assert.equal(destination.entry.storage.diagnostics.mipGenerations, 0);
    assert.equal(destination.entry.references, 0); await f.renderer.waitForGPU();
  });

test('queued public cube writes preserve authored source mips and each captured CPU version', async t => {
  const f = cubeSetup(t), destination = f.target(), source = new f.T.DataTexture(new Uint8Array(64), 4, 4);
  source.mipmaps = [4, 2, 1].map(width => ({width, height: width,
    data: Uint8Array.from({length: width * width * 4}, (_, i) => i + width)}));
  const region = box(0, 0, 0, 1, 1, 1), position = point(0, 0, 5);
  f.renderer._preparing = true;
  f.renderer.copyTextureToTexture(source, destination.texture, region, position, 2, 2);
  source.mipmaps[2].data.fill(19); source.needsUpdate = true;
  f.renderer.copyTextureToTexture(source, destination.texture, region, position, 2, 2);
  source.mipmaps[2].data.fill(91); region.min.x = 99; position.z = 99;
  destination.texture.generateMipmaps = true; // Later CubeCamera policy cannot rewrite the queued call.
  assert.equal(f.commands.length, 0); f.flush();
  assert.equal(f.commands.length, 2); assert.notEqual(f.commands[0].from.texture, f.commands[1].from.texture);
  assert.deepEqual([...f.commands[0].from.texture.levels[2].data], [1, 2, 3, 4]);
  assert.deepEqual([...f.commands[1].from.texture.levels[2].data], [19, 19, 19, 19]);
  checkRegion(f.commands[1].from.texture, f.native(destination), {sourceLevel: 2, destinationLevel: 2,
    destinationOrigin: [0, 0, 5], size: [1, 1, 1]});
  assert.deepEqual([...source.mipmaps[2].data], [91, 91, 91, 91]);
  assert.equal(destination.entry.references, 0); await f.renderer.waitForGPU();
});

test('native borrows share sampled residency and preserve distinct queued pixel versions', async t => {
  const {T, inputs, capture, events, textures} = setup(t);
  const source = new T.DataTexture(Uint8Array.of(1, 2, 3, 4), 1, 1);
  let uploaded = 0; source.onUpdate = () => { uploaded++; };
  const old = capture(source);
  source.image.data.fill(8); source.needsUpdate = true;
  const next = capture(source);
  const oldNative = inputs.withTexture(old, native => native);
  assert.equal(inputs.resolve(old).texture, oldNative);
  const nextNative = inputs.withTexture(next, native => native);
  assert.notEqual(nextNative, oldNative);
  assert.deepEqual(events.map(e => e.bytes), [[1, 2, 3, 4], [8, 8, 8, 8]]);
  assert.ok(textures.every(texture => texture.descriptor.usage & 1), 'native copies need COPY_SRC');
  assert.equal(inputs.withTexture(old, native => native), oldNative);
  assert.equal(uploaded, 2);
  inputs.release(old); inputs.release(next);
  await inputs.whenIdle();
});

test('unmarked CPU edits never replace the sampled history used by a copy', t => {
  const {T, inputs, capture, events} = setup(t);
  const source = new T.DataTexture(Uint8Array.of(1, 2, 3, 4), 1, 1), first = capture(source);
  const native = inputs.withTexture(first, value => value);
  source.image.data.fill(99);
  const second = capture(source);
  assert.equal(inputs.withTexture(second, value => value), native);
  assert.deepEqual(events.map(e => e.bytes), [[1, 2, 3, 4]]);
});

test('row deltas compose only marked bytes with the preceding sampled version', t => {
  const {T, inputs, capture, events} = setup(t);
  const source = new T.DataTexture(Uint8Array.from({length: 16}, (_, i) => i), 2, 2);
  const first = capture(source); inputs.resolve(first);
  source.image.data.fill(90); source.updateRanges.push({start: 8, count: 4}); source.needsUpdate = true;
  const second = capture(source); inputs.withTexture(second, () => {});
  assert.deepEqual(events.at(-1).bytes, [0, 1, 2, 3, 4, 5, 6, 7, 90, 90, 90, 90, 12, 13, 14, 15]);
  assert.equal(source.updateRanges.length, 0);
});

test('array layer deltas retain unmarked layers in copy-visible history', t => {
  const {T, inputs, capture, events} = setup(t);
  const source = new T.DataArrayTexture(Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8), 1, 1, 2);
  inputs.resolve(capture(source));
  source.image.data.fill(20); source.layerUpdates.add(1); source.needsUpdate = true;
  const lease = capture(source); inputs.withTexture(lease, () => {});
  assert.deepEqual(events.at(-1).bytes, [1, 2, 3, 4, 20, 20, 20, 20]);
  assert.equal(source.layerUpdates.size, 0);
});

test('captured copy shapes survive later source descriptor and mip edits', t => {
  const {T, inputs, capture} = setup(t);
  const source = new T.DataTexture(new Uint8Array(64), 4, 4);
  source.mipmaps = [{data: new Uint8Array(64), width: 4, height: 4}, {data: new Uint8Array(16), width: 2, height: 2}];
  const lease = capture(source);
  source.image = {data: new Uint8Array(4), width: 1, height: 1}; source.mipmaps = []; source.needsUpdate = true;
  const shape = inputs.copyShape(lease);
  assert.deepEqual(shape, {width: 4, height: 4, depth: 1, mipLevelCount: 2, format: 'rgba8unorm', viewDimension: '2d'});
  assert.ok(Object.isFrozen(shape));
  inputs.withTexture(lease, native => assert.equal(native.descriptor.mipLevelCount, 2));
});

test('arrays, volumes and integer texels expose their real native copy dimensions', t => {
  const {T, inputs, capture} = setup(t);
  for (const [Type, dimension] of [[T.DataArrayTexture, '2d-array'], [T.Data3DTexture, '3d']]) {
    const source = new Type(new Uint32Array(8), 1, 1, 2);
    source.format = T.RGBAIntegerFormat; source.type = T.UnsignedIntType;
    const lease = capture(source), shape = inputs.copyShape(lease);
    assert.equal(shape.viewDimension, dimension); assert.equal(shape.depth, 2); assert.equal(shape.format, 'rgba32uint');
    inputs.withTexture(lease, native => {
      assert.equal(native.descriptor.dimension, dimension === '3d' ? '3d' : '2d');
      assert.ok(native.descriptor.usage & 1);
    });
  }
});

test('borrow rejects foreign, sampler, released and disposed leases before invoking the callback', t => {
  const {T, inputs, capture} = setup(t), source = new T.DataTexture(new Uint8Array(4), 1, 1);
  const sampler = inputs.captureBinding({texture: source, isSampler: true});
  for (const lease of [{}, sampler]) {
    assert.throws(() => inputs.copyShape(lease), {code: 'THREE_COMPUTE_TEXTURE_BINDING'});
    assert.throws(() => inputs.withTexture(lease, () => assert.fail()), {code: 'THREE_COMPUTE_TEXTURE_BINDING'});
  }
  const released = capture(source); inputs.release(released);
  assert.throws(() => inputs.withTexture(released, () => assert.fail()), {code: 'THREE_COMPUTE_TEXTURE_STALE'});
  const dead = capture(source); source.dispose();
  assert.throws(() => inputs.copyShape(dead), {code: 'THREE_COMPUTE_TEXTURE_STALE'});
});

test('native borrows reject reentry and asynchronous callbacks and then release the guard', t => {
  const {T, inputs, capture} = setup(t), source = new T.DataTexture(new Uint8Array(4), 1, 1);
  const lease = capture(source);
  inputs.withTexture(lease, () => {
    assert.throws(() => capture(source), {code: 'THREE_COMPUTE_TEXTURE_REENTRY'});
    assert.throws(() => inputs.withTexture(lease, () => {}), {code: 'THREE_COMPUTE_TEXTURE_REENTRY'});
  });
  assert.throws(() => inputs.withTexture(lease, async () => {}), {code: 'THREE_COMPUTE_TEXTURE_ASYNC_USE'});
  assert.doesNotThrow(() => inputs.withTexture(lease, () => {}));
});

test('source disposal during a borrow is detected and retires storage after the callback', t => {
  const {T, inputs, capture} = setup(t), source = new T.DataTexture(new Uint8Array(4), 1, 1);
  const lease = capture(source); let native;
  assert.throws(() => inputs.withTexture(lease, value => {
    native = value; source.dispose(); assert.equal(value.dead, false);
  }), {code: 'THREE_COMPUTE_TEXTURE_STALE'});
  assert.equal(native.dead, true);
  assert.equal(inputs.diagnostics.snapshotBytes, 0);
});

test('failed capture admission rolls back copied history and byte accounting', t => {
  const {T, inputs, capture, events} = setup(t), source = new T.DataTexture(Uint8Array.of(1, 2, 3, 4), 1, 1);
  const first = capture(source); inputs.resolve(first);
  const baseline = inputs.diagnostics;
  source.image.data.fill(8); source.needsUpdate = true;
  assert.throws(() => inputs.captureDispatch(() => {
    const rejected = capture(source);
    try { inputs.copyShape(rejected); throw new Error('queue full'); }
    finally { inputs.release(rejected); }
  }), /queue full/);
  assert.deepEqual(inputs.diagnostics, baseline);
  inputs.withTexture(first, () => {});
  assert.equal(events.length, 1);
});

const rgba = values => Uint8Array.from(values.flatMap(value => [value, value, value, 255]));
function sampledNative(f, texture) {
  const lease = f.inputs.captureBinding({texture, isSampledTexture: true});
  try { return f.inputs.withTexture(lease, value => value); }
  finally { f.inputs.release(lease); }
}

function mipTexture(T, width, height, value = 1) {
  const texture = new T.DataTexture(rgba(Array(width * height).fill(value)), width, height);
  texture.minFilter = T.NearestMipmapNearestFilter;
  texture.mipmaps = Array.from({length: 1 + Math.floor(Math.log2(Math.max(width, height)))}, (_, level) => {
    const w = Math.max(1, width >> level), h = Math.max(1, height >> level);
    return {width: w, height: h, data: rgba(Array(w * h).fill(value + level))};
  });
  return texture;
}

function sampledCube(T, width = 4, {mips = false, generated = false} = {}) {
  const faces = (size, level) => Array.from({length: 6}, (_, face) =>
    new T.DataTexture(rgba(Array(size * size).fill(1 + face + level * 10)), size, size));
  const cube = new T.CubeTexture(faces(width, 0));
  if (mips) for (let size = width >> 1, level = 1; size > 0; size >>= 1, level++)
    cube.mipmaps.push(new T.CubeTexture(faces(size, level)));
  cube.generateMipmaps = generated;
  cube.minFilter = mips || generated ? T.NearestMipmapNearestFilter : T.NearestFilter;
  return cube;
}

// The existing byte-copy fixture cannot execute mip shaders. Record only their
// selected attachments here; actual filtered values belong to the GPU oracle.
function recordMipPasses(f) {
  const passes = [], encoder = f.device.createCommandEncoder;
  f.device.createShaderModule = descriptor => descriptor;
  f.device.createRenderPipeline = () => ({getBindGroupLayout: () => ({})});
  f.device.createBindGroup = descriptor => descriptor;
  f.device.createCommandEncoder = () => ({...encoder(), beginRenderPass(descriptor) {
    passes.push(descriptor);
    return {setPipeline() {}, setBindGroup() {}, draw() {}, end() {}};
  }});
  return passes;
}

for (const [type, depth, first, count] of [['DataTexture', 1, 0, 1], ['DataArrayTexture', 6, 2, 3], ['Data3DTexture', 4, 1, 2]])
test(`${type} base copies regenerate the allocated cube pyramid after the complete face range`, async t => {
  const f = cubeSetup(t), passes = recordMipPasses(f), destination = f.target({generateMipmaps: true});
  const bytes = Uint8Array.from({length: 4 * 4 * depth * 4}, (_, i) => (13 + i * 17) % 251);
  const before = bytes.slice(), source = new f.T[type](bytes, 4, 4, depth), face = 6 - count;
  assert.equal(f.renderer.copyTextureToTexture(source, destination.texture,
    box(1, 1, first, 2, 2, count), point(0, 0, face)), undefined);
  assert.equal(f.commands.length, 1, 'one copy covers the complete accepted face range');
  assert.equal(f.events.filter(event => event === 'submit').length, 2, 'the copy precedes one complete cube mip submission');
  checkRegion(f.commands[0].from.texture, f.native(destination), {
    sourceOrigin: [1, 1, first], destinationOrigin: [0, 0, face], size: [2, 2, count]});
  assert.deepEqual(passes.map(pass => {
    const view = pass.colorAttachments[0].view.view;
    return [view.baseMipLevel, view.baseArrayLayer, view.arrayLayerCount];
  }), [1, 2].flatMap(level => Array.from({length: 6}, (_, layer) => [level, layer, 1])));
  assert.equal(destination.entry.storage.diagnostics.mipGenerations, 1);
  assert.equal(destination.entry.references, 0); assert.equal(f.textures.length, 2);
  assert.deepEqual(bytes, before); assert.equal(destination.texture.generateMipmaps, true);
  await f.renderer.waitForGPU();
});

for (const producer of ['target', 'storage']) test(`${producer} base copy regenerates once after all selected cube faces`, async t => {
  const f = cubeSetup(t), passes = recordMipPasses(f), destination = f.target({generateMipmaps: true});
  const source = producer === 'target' ? f.target() : f.storageTexture();
  const native = producer === 'target' ? f.native(source) : source.entry.native;
  pattern(native);
  const copiesBeforeSubmit = [];
  f.device.onSubmit = () => copiesBeforeSubmit.push(f.commands.length);
  f.copy(source, destination, box(0, 0, 1, 4, 4, 3), point(0, 0, 3));
  assert.equal(passes.length, 12); assert.equal(destination.entry.storage.diagnostics.mipGenerations, 1);
  assert.equal(copiesBeforeSubmit.at(-1), f.commands.length);
  checkRegion(native, f.native(destination), {sourceOrigin: [0, 0, 1], destinationOrigin: [0, 0, 3], size: [4, 4, 3]});
  await f.renderer.waitForGPU();
});

for (const [width, mips] of [[1, 1], [8, 1], [8, 2]])
test(`generated cube copies retain their ${width}-texel allocation with ${mips} mip levels`, async t => {
  const f = cubeSetup(t), passes = recordMipPasses(f);
  const destination = f.target({width, height: width, mips, generateMipmaps: false});
  f.targets.ensure(destination.entry);
  const original = f.native(destination), bytes = f.targets.allocatedBytes;
  destination.texture.generateMipmaps = true;
  const source = new f.T.DataTexture(rgba([31]), 1, 1);
  f.renderer.copyTextureToTexture(source, destination.texture, null, point(0, 0, 5));
  assert.equal(f.native(destination), original, 'generation never replaces an existing cube allocation');
  assert.equal(original.levels.length, mips); assert.equal(f.targets.allocatedBytes, bytes);
  assert.equal(passes.length, (mips - 1) * 6);
  assert.equal(destination.entry.storage.diagnostics.mipGenerations, mips > 1 ? 1 : 0);
  assert.equal(destination.entry.references, 0);
  assert.deepEqual(original.levels[0].data.subarray(5 * width * width * 4, 5 * width * width * 4 + 4), rgba([31]));
  await f.renderer.waitForGPU();
});

test('queued cube base copies retain each accepted pixel version and mip-generation policy', async t => {
  const f = cubeSetup(t), passes = recordMipPasses(f), destination = f.target({generateMipmaps: true});
  const source = new f.T.DataTexture(rgba([21]), 1, 1), position = point(0, 0, 1);
  f.renderer._preparing = true;
  f.renderer.copyTextureToTexture(source, destination.texture, null, position);
  source.image.data.set(rgba([41])); source.needsUpdate = true;
  destination.texture.generateMipmaps = false; position.z = 4;
  f.renderer.copyTextureToTexture(source, destination.texture, null, position);
  source.image.data.fill(99); destination.texture.generateMipmaps = true; position.z = 99;
  assert.equal(f.commands.length, 0); assert.equal(destination.entry.references, 2);
  f.flush();
  assert.deepEqual(f.commands.map(command => command.to.origin), [[0, 0, 1], [0, 0, 4]]);
  assert.deepEqual(f.commands.map(command => [...command.from.texture.levels[0].data]), [[21, 21, 21, 255], [41, 41, 41, 255]]);
  assert.equal(passes.length, 12, 'only the first accepted copy regenerates mips');
  assert.equal(f.events.filter(event => event === 'submit').length, 3); assert.equal(destination.entry.references, 0);
  assert.equal(destination.entry.storage.diagnostics.mipGenerations, 1);
  await f.renderer.waitForGPU();
});

test('disposed generated cube destinations release queued sampled captures before any upload', async t => {
  const f = cubeSetup(t), passes = recordMipPasses(f), destination = f.target({generateMipmaps: true});
  const source = new f.T.DataTexture(rgba([21]), 1, 1);
  f.renderer._preparing = true;
  f.renderer.copyTextureToTexture(source, destination.texture, null, point(0, 0, 5));
  destination.dispose(); f.flush();
  assert.equal(f.commands.length, 0); assert.equal(passes.length, 0); assert.equal(f.textures.length, 0);
  assert.equal(destination.entry.references, 0);
  // Accepted upload versions stay cached for a live source. Disposal must now
  // release that cache because the rejected destination left no retained lease.
  source.dispose(); assert.equal(f.inputs.diagnostics.snapshotBytes, 0);
  await assert.rejects(f.renderer.waitForGPU());
});

test('ordinary sampled mip copies preserve complete authored pyramids and isolate uploaded Source aliases', async t => {
  const f = cubeSetup(t), source = mipTexture(f.T, 8, 4, 21), destination = mipTexture(f.T, 4, 2, 1);
  const alias = mipTexture(f.T, 4, 2, 1); alias.source = destination.source; alias.mipmaps = destination.mipmaps;
  const original = sampledNative(f, destination); assert.equal(sampledNative(f, alias), original);
  const before = destination.mipmaps.map(mip => mip.data.slice());
  destination.mipmaps.forEach(mip => mip.data.fill(99));
  f.renderer.copyTextureToTexture(source, destination, box(0, 0, 0, 2, 1, 1), point(0, 0, 0), 2, 1);
  const copied = sampledNative(f, destination);
  assert.notEqual(copied, original);
  assert.deepEqual(copied.levels.map(level => [...level.data]), [[...before[0]], [...rgba([23, 23])], [...before[2]]]);
  assert.deepEqual(original.levels.map(level => [...level.data]), before.map(bytes => [...bytes]));
  assert.equal(sampledNative(f, alias), original);
  assert.deepEqual(f.commands.slice(0, 3).map(command => [command.from.mipLevel, command.to.mipLevel, command.size]),
    [[0, 0, [4, 2, 1]], [1, 1, [2, 1, 1]], [2, 2, [1, 1, 1]]]);
  const allocated = f.textures.length, count = f.commands.length;
  f.renderer.copyTextureToTexture(source, destination, box(1, 0, 0, 1, 1, 1), point(0, 0, 0), 1, 2);
  assert.equal(sampledNative(f, destination), copied);
  assert.equal(f.textures.length, allocated); assert.equal(f.commands.length, count + 1);
  assert.deepEqual(copied.levels[2].data, rgba([22]));
  assert.ok(destination.mipmaps.every(mip => mip.data.every(byte => byte === 99)), 'GPU patches never rewrite authored CPU mips');
  destination.dispose();
  f.renderer.copyTextureToTexture(source, destination, box(0, 0, 0, 1, 1, 1), point(0, 0, 0), 2, 2);
  const recreated = sampledNative(f, destination);
  assert.ok(recreated.levels[0].data.every(byte => byte === 99));
  assert.ok(recreated.levels[1].data.every(byte => byte === 99));
  assert.deepEqual(recreated.levels[2].data, rgba([23]));
  assert.equal(sampledNative(f, alias), original, 'fresh destination residency must not revive or overwrite alias pixels');
  await f.renderer.waitForGPU();
});

test('queued mip copies preserve captured source versions, selected levels and requested destination replacement', async t => {
  const f = cubeSetup(t), source = mipTexture(f.T, 4, 4, 20), destination = mipTexture(f.T, 4, 4, 1);
  f.renderer._preparing = true;
  const region = box(0, 0, 0, 1, 1, 1), position = point(0, 0, 0);
  f.renderer.copyTextureToTexture(source, destination, region, position, 2, 2);
  source.mipmaps[2].data.set(rgba([31])); source.needsUpdate = true;
  f.renderer.copyTextureToTexture(source, destination, region, position, 2, 1);
  source.mipmaps[2].data.fill(99); destination.mipmaps.forEach(mip => mip.data.fill(99));
  region.max.x = 99; position.x = 99;
  f.flush();
  const copied = sampledNative(f, destination);
  assert.deepEqual(copied.levels[0].data, rgba(Array(16).fill(1)));
  assert.deepEqual(copied.levels[1].data, rgba([31, 2, 2, 2]));
  assert.deepEqual(copied.levels[2].data, rgba([22]));
  destination.needsUpdate = true;
  const replacement = sampledNative(f, destination);
  assert.ok(replacement.levels.every(level => level.data.every(byte => byte === 99)));
  await f.renderer.waitForGPU();
});

test('sampled base copies regenerate mips while authored nonzero writes retain their level and call-time policy', async t => {
  const f = cubeSetup(t), passes = recordMipPasses(f), source = new f.T.DataTexture(rgba([21]), 1, 1);
  const destination = new f.T.DataTexture(rgba(Array(16).fill(1)), 4, 4);
  destination.generateMipmaps = true; destination.minFilter = f.T.NearestMipmapNearestFilter;
  sampledNative(f, destination); assert.equal(passes.length, 2);
  f.renderer.copyTextureToTexture(source, destination, null, point(0, 0, 0), 0, 1);
  assert.equal(passes.length, 2, 'nonzero source destination levels never generate a pyramid');
  assert.deepEqual(sampledNative(f, destination).levels[1].data.subarray(0, 4), rgba([21]));
  f.renderer._preparing = true;
  f.renderer.copyTextureToTexture(source, destination, null, point(0, 0, 0));
  destination.generateMipmaps = false;
  f.renderer.copyTextureToTexture(source, destination, null, point(1, 1, 0));
  destination.generateMipmaps = true;
  f.flush();
  assert.equal(passes.length, 4, 'only the first queued base copy captured generation');
  assert.deepEqual(passes.slice(2).map(pass => pass.colorAttachments[0].view.view.baseMipLevel), [1, 2]);
  await f.renderer.waitForGPU();
});

test('native authored mip uploads retain generateMipmaps and a base copy can replace their lower levels', async t => {
  const f = cubeSetup(t), passes = recordMipPasses(f), destination = mipTexture(f.T, 4, 4, 1);
  const source = new f.T.DataTexture(rgba([21]), 1, 1);
  destination.generateMipmaps = true;
  let observed; destination.onUpdate = texture => { observed = texture.generateMipmaps; };
  sampledNative(f, destination);
  assert.equal(observed, true); assert.equal(destination.generateMipmaps, true);
  assert.equal(passes.length, 0, 'source upload uses authored mip contents');
  f.renderer.copyTextureToTexture(source, destination, null, point(0, 0, 0));
  assert.equal(passes.length, 2, 'source base-copy policy regenerates even an authored chain');
  assert.equal(destination.generateMipmaps, true);
  await f.renderer.waitForGPU();
});

test('ordinary sampled copies retain resident patches and isolate Source aliases without CPU mutation', async t => {
  const f = cubeSetup(t), source = new f.T.DataTexture(rgba([11, 12, 13, 14]), 2, 2);
  let fences = 0;
  f.device.queue.onSubmittedWorkDone = async () => { fences++; };
  const destination = new f.T.DataTexture(rgba(Array(16).fill(7)), 4, 4);
  const alias = new f.T.DataTexture(new Uint8Array(64), 4, 4); alias.source = destination.source;
  let uploads = 0; destination.onUpdate = () => { uploads++; };
  const original = sampledNative(f, destination);
  assert.equal(sampledNative(f, alias), original);
  const sourcePixels = source.image.data.slice(), destinationPixels = destination.image.data.slice();
  assert.equal(f.renderer.copyTextureToTexture(source, destination, null, point(1, 1, 0)), undefined);
  const copied = sampledNative(f, destination);
  assert.notEqual(copied, original);
  assert.deepEqual(copied.levels[0].data, rgba([7, 7, 7, 7, 7, 11, 12, 7, 7, 13, 14, 7, 7, 7, 7, 7]));
  assert.deepEqual(sampledNative(f, alias).levels[0].data, destinationPixels);
  const allocated = f.textures.length, commands = f.commands.length;
  source.image.data.fill(99); // Unrequested edits cannot change the copy source.
  f.renderer.copyTextureToTexture(source, destination, null, point(0, 0, 0));
  assert.equal(sampledNative(f, destination), copied);
  assert.equal(f.textures.length, allocated, 'warm patches reuse both native allocations');
  assert.equal(f.commands.length, commands + 1, 'warm patches encode only the requested rectangle');
  assert.equal(fences, 0, 'copies retain issued validation without a submitted-work fence per patch');
  assert.deepEqual(copied.levels[0].data, rgba([11, 12, 7, 7, 13, 14, 12, 7, 7, 13, 14, 7, 7, 7, 7, 7]));
  assert.deepEqual(destination.image.data, destinationPixels); assert.equal(uploads, 1);
  assert.equal(destination.version, 1); assert.equal(destination.source.version, 1);
  assert.deepEqual(sourcePixels, rgba([11, 12, 13, 14]));
  destination.minFilter = f.T.LinearFilter;
  assert.equal(sampledNative(f, destination), copied, 'an unrequested sampler edit cannot erase copied GPU pixels');
  destination.image.data.set(rgba(Array(16).fill(61))); destination.needsUpdate = true;
  assert.deepEqual(sampledNative(f, destination).levels[0].data, rgba(Array(16).fill(61)));
  assert.deepEqual(sampledNative(f, alias).levels[0].data, destinationPixels, 'a destination upload does not refresh an unchanged Source alias');
  destination.dispose();
  f.renderer.copyTextureToTexture(source, destination, null, point(1, 1, 0));
  assert.deepEqual(sampledNative(f, alias).levels[0].data, destinationPixels, 'destination recreation leaves the alias resident');
  await f.renderer.waitForGPU();
});

for (const flipY of [false,true])
test(`the generic row-update owner preserves GPU patches outside explicitly uploaded ranges (flipY=${flipY})`, async t => {
  const f = cubeSetup(t, {native: false}), source = new f.T.DataTexture(rgba([21]), 1, 1);
  const destination = new f.T.DataTexture(rgba([1, 2, 3, 4]), 2, 2);
  destination.flipY = flipY;
  let uploads = 0; destination.onUpdate = () => { uploads++; };
  f.renderer.copyTextureToTexture(source, destination, null, point(0, 0, 0));
  const old = f.inputs.captureBinding({texture: destination, isSampledTexture: true});
  const oldNative = f.inputs.withTexture(old, value => value);
  destination.image.data.set(rgba([91, 92, 93, 94]));
  destination.updateRanges.push({start: 8, count: 4}); destination.needsUpdate = true;
  const next = sampledNative(f, destination);
  assert.notEqual(next, oldNative);
  assert.deepEqual(next.levels[0].data, rgba(flipY ? [21, 4, 93, 2] : [21, 2, 93, 4]));
  assert.deepEqual(oldNative.levels[0].data, rgba(flipY ? [21, 4, 1, 2] : [21, 2, 3, 4]), 'earlier captured version retains its GPU contents');
  assert.equal(destination.updateRanges.length, 0); assert.equal(uploads, 2);
  destination.needsUpdate = true;
  const full = sampledNative(f, destination);
  assert.deepEqual(full.levels[0].data, rgba(flipY ? [93, 94, 91, 92] : [91, 92, 93, 94])); assert.equal(uploads, 3);
  f.inputs.release(old); await f.renderer.waitForGPU();
});

test('first destination copy preserves an earlier sampled upload across unrequested CPU and Source replacement', t => {
  const f = cubeSetup(t), source = new f.T.DataTexture(rgba([11]), 1, 1);
  const destination = new f.T.DataTexture(rgba([1, 2, 3, 4]), 2, 2);
  const alias = new f.T.DataTexture(null); alias.source = destination.source;
  const original = sampledNative(f, destination); sampledNative(f, alias);
  destination.image.data.fill(77);
  destination.source = {data: {width: 2, height: 2, data: rgba([81, 82, 83, 84])}, version: 0, dataReady: true};
  f.renderer.copyTextureToTexture(source, destination, null, point(1, 0, 0));
  assert.deepEqual(sampledNative(f, destination).levels[0].data, rgba([1, 11, 3, 4]));
  assert.equal(sampledNative(f, alias), original);
  assert.deepEqual(original.levels[0].data, rgba([1, 2, 3, 4]));
  destination.needsUpdate = true;
  assert.deepEqual(sampledNative(f, destination).levels[0].data, rgba([81, 82, 83, 84]));
});

test('ordinary sampled destinations remain refused on the WebGL renderer surface before capture or allocation', t => {
  const f = cubeSetup(t), source = new f.T.DataTexture(rgba([11]), 1, 1);
  const destination = new f.T.DataTexture(rgba([1, 2, 3, 4]), 2, 2);
  f.renderer._shaderEncodedOutput = true;
  assert.throws(() => f.renderer.copyTextureToTexture(source, destination), {code: 'THREE_STORAGE_COPY_ROUTE'});
  assert.equal(f.textures.length, 0); assert.equal(f.commands.length, 0);
  assert.equal(f.inputs.diagnostics.snapshotBytes, 0);
});

test('queued native copies preserve initialization and full source uploads even when row ranges were supplied', async t => {
  const f = cubeSetup(t), source = new f.T.DataTexture(rgba([31]), 1, 1);
  const destination = new f.T.DataTexture(rgba([1, 2, 3, 4]), 2, 2);
  const uploads = [], write = f.device.queue.writeTexture;
  f.device.queue.writeTexture = (...args) => { uploads.push(args[3].slice()); write(...args); };
  f.renderer._preparing = true;
  f.renderer.copyTextureToTexture(source, destination, null, point(0, 0, 0));
  destination.image.data.set(rgba([81, 82, 83, 84]));
  destination.updateRanges.push({start: 8, count: 4}); destination.needsUpdate = true;
  source.image.data.set(rgba([32])); source.needsUpdate = true;
  f.renderer.copyTextureToTexture(source, destination, null, point(1, 1, 0));
  source.image.data.fill(99); destination.image.data.fill(99);
  assert.equal(f.textures.length, 0); assert.equal(f.commands.length, 0);
  f.flush();
  assert.deepEqual(sampledNative(f, destination).levels[0].data, rgba([81, 82, 83, 32]));
  assert.deepEqual(uploads, [[1, 1, 1], [2, 2, 1], [1, 1, 1], [2, 2, 1]], 'native r186 uploads the complete requested destination version');
  assert.deepEqual(destination.updateRanges, [{start: 8, count: 4}], 'native r186 leaves WebGL row ranges untouched');
  assert.equal(f.renderer.inspections.length, 2);
  await f.renderer.waitForGPU();
});

test('SHARED bindings observe a copied destination without changing an earlier captured binding', async t => {
  const f = cubeSetup(t), source = new f.T.DataTexture(rgba([41]), 1, 1);
  const destination = new f.T.DataTexture(rgba([1, 2, 3, 4]), 2, 2);
  const before = f.inputs.captureBinding({texture: destination, isSampledTexture: true});
  const original = f.inputs.resolve(before);
  f.renderer.copyTextureToTexture(source, destination, null, point(1, 0, 0));
  const shared = f.inputs.captureShared(before); assert.ok(shared);
  assert.notEqual(f.inputs.resolve(shared), original);
  assert.deepEqual(f.inputs.resolve(shared).texture.levels[0].data, rgba([1, 41, 3, 4]));
  assert.deepEqual(original.texture.levels[0].data, rgba([1, 2, 3, 4]));
  const sampler = f.inputs.captureBinding({texture: destination, isSampler: true, samplerIdentity: {}});
  const originalSampler = f.inputs.resolve(sampler);
  destination.source = {data: {width: 2, height: 2, data: rgba([11, 12, 13, 14])}, version: 0, dataReady: true};
  destination.minFilter = destination.magFilter = f.T.LinearFilter;
  destination.flipY = true; destination.needsUpdate = true;
  f.renderer.copyTextureToTexture(source, destination, null, point(0, 0, 0));
  const replacement = f.inputs.captureShared(shared, {copiesOnly: true}); assert.ok(replacement);
  assert.deepEqual(f.inputs.resolve(replacement).texture.levels[0].data, rgba([41, 14, 11, 12]));
  assert.equal(f.inputs.captureShared(sampler, {copiesOnly: true}), null);
  assert.equal(f.inputs.resolve(sampler), originalSampler, 'a warm binding keeps its old sampler while requested uploads change pixels');
  for (const lease of [before, shared, replacement, sampler]) f.inputs.release(lease);
  await f.renderer.waitForGPU();
});

test('new sampler bindings use live parameters without replacing copied storage or changing an existing sampler', async t => {
  const f = cubeSetup(t), source = new f.T.DataTexture(rgba([41]), 1, 1);
  const destination = new f.T.DataTexture(rgba([1, 2, 3, 4]), 2, 2);
  const identity = {};
  const sampler = samplerIdentity => {
    const lease = f.inputs.captureBinding({texture: destination, isSampler: true, samplerIdentity});
    try { return f.inputs.resolve(lease); } finally { f.inputs.release(lease); }
  };
  const first = sampler(identity); assert.equal(first.descriptor.minFilter, 'nearest');
  destination.minFilter = f.T.LinearFilter;
  f.renderer.copyTextureToTexture(source, destination, null, point(1, 0, 0));
  const native = sampledNative(f, destination), allocated = f.textures.length;
  assert.equal(sampler(identity), first, 'an existing source sampler updates only with its texture version');
  assert.equal(sampler({}).descriptor.minFilter, 'linear', 'a new material binding observes the live sampler');
  assert.equal(sampledNative(f, destination), native); assert.equal(f.textures.length, allocated);
  assert.deepEqual(native.levels[0].data, rgba([1, 41, 3, 4]));
  destination.needsUpdate = true;
  assert.equal(sampler(identity).descriptor.minFilter, 'linear');
  assert.deepEqual(sampledNative(f, destination).levels[0].data, rgba([1, 2, 3, 4]));
  await f.renderer.waitForGPU();
});

test('pending decoded-image copies expose captured metadata but cannot allocate or upload before bitmap readiness', async t => {
  const saved = new Map(['HTMLImageElement', 'ImageBitmap', 'createImageBitmap']
    .map(key => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
  class HTMLImageElement {
    constructor() { this.naturalWidth = this.width = 2; this.naturalHeight = this.height = 2;
      this.complete = true; this.pixels = rgba([1, 2, 3, 4]); }
  }
  class ImageBitmap {
    constructor(image) { this.width = image.width; this.height = image.height; this.pixels = image.pixels.slice(); this.closed = false; }
    close() { this.closed = true; }
  }
  let deliver, bitmap;
  Object.assign(globalThis, {HTMLImageElement, ImageBitmap, createImageBitmap(image) {
    bitmap = new ImageBitmap(image); return new Promise(resolve => { deliver = () => resolve(bitmap); });
  }});
  t.after(() => { for (const [key, descriptor] of saved)
    if (descriptor) Object.defineProperty(globalThis, key, descriptor); else Reflect.deleteProperty(globalThis, key); });
  const f = setup(t), uploaded = [];
  f.device.queue.copyExternalImageToTexture = ({source}) => uploaded.push([...source.pixels]);
  const texture = new f.T.Texture(); texture.image = new HTMLImageElement();
  const lease = f.inputs.captureCopyDestination(texture), shape = f.inputs.copyShape(lease);
  assert.deepEqual(shape, {width: 2, height: 2, depth: 1, mipLevelCount: 1, format: 'rgba8unorm', viewDimension: '2d'});
  texture.image.pixels.fill(99);
  assert.equal(f.inputs.layoutOf({texture, isSampledTexture: true}).texture.viewDimension, '2d');
  const sampler = f.inputs.captureBinding({texture, isSampler: true, samplerIdentity: {}});
  assert.throws(() => f.inputs.resolve(lease), {code: 'THREE_COMPUTE_TEXTURE_NOT_READY'});
  assert.throws(() => f.inputs.validateCopyAllocations([lease]), {code: 'THREE_TEXTURE_NOT_READY'});
  assert.equal(f.textures.length, 0); assert.equal(uploaded.length, 0);
  deliver(); await f.inputs.preparation([lease, sampler]);
  f.inputs.resolve(lease); f.inputs.resolve(sampler);
  assert.deepEqual(uploaded, [[...rgba([1, 2, 3, 4])]]);
  f.inputs.release(lease); f.inputs.release(sampler); texture.dispose();
  assert.equal(bitmap.closed, true);
});

test('ordinary copy feedback, unsupported destinations and invalid regions reject before allocation', t => {
  for (const change of [
    f => ({source: f.destination}),
    f => { f.destination.type = f.T.HalfFloatType; f.destination.image.data = new Uint16Array(16); return {}; },
    f => { f.destination.mipmaps = [{width: 1, height: 1, data: rgba([1])}]; return {}; },
    () => ({position: point(2, 0, 0)}),
    () => ({destinationLevel: 1}),
  ]) {
    const f = cubeSetup(t); f.source = new f.T.DataTexture(rgba([1]), 1, 1);
    f.destination = new f.T.DataTexture(rgba([1, 2, 3, 4]), 2, 2);
    const args = change(f);
    assert.throws(() => f.renderer.copyTextureToTexture(args.source ?? f.source, f.destination,
      null, args.position ?? null, 0, args.destinationLevel ?? 0));
    assert.equal(f.textures.length, 0); assert.equal(f.commands.length, 0);
    assert.equal(f.inputs.diagnostics.snapshotBytes, 0);
    assert.equal(f.inputs.diagnostics.versions, 0);
  }
});

test('queued ordinary destination disposal invalidates copies and permits fresh reused storage', async t => {
  const f = cubeSetup(t), source = new f.T.DataTexture(rgba([51]), 1, 1);
  const destination = new f.T.DataTexture(rgba([1, 2, 3, 4]), 2, 2);
  f.renderer._preparing = true;
  f.renderer.copyTextureToTexture(source, destination, null, point(0, 0, 0));
  destination.dispose(); f.flush();
  assert.equal(f.textures.length, 0); assert.equal(f.commands.length, 0);
  await assert.rejects(f.renderer.waitForGPU(), {code: 'THREE_COMPUTE_TEXTURE_STALE'});
  // The source Texture remains reusable after its own dispose; the renderer's
  // failed FIFO still reports the rejected operation at its public boundary.
  const lease = f.inputs.captureBinding({texture: destination, isSampledTexture: true});
  assert.deepEqual(f.inputs.resolve(lease).texture.levels[0].data, rgba([1, 2, 3, 4]));
  f.inputs.release(lease);
});

function gpuSource(f, {dimension = '2d', width = 4, height = width, depth = 4, mips = false} = {}) {
  const texture = new f.T.Texture(undefined, width, height, dimension === '2d' ? undefined : depth);
  texture.isStorageTexture = true; texture.isArrayTexture = dimension === '2d-array'; texture.is3DTexture = dimension === '3d';
  texture.generateMipmaps = mips; texture.mipmapsAutoUpdate = false;
  return texture;
}
function storageNative(f, texture) { return f.storage.withTexture(f.storage.capture(texture), value => value); }
function targetNative(f, source, index = 0) {
  const captured = f.targets.captureNativeTexture(source.target.textures[index], {sampled: false});
  let native; f.targets.withNativeTexture(captured, value => { native = value; }); return native;
}

test('storage producers patch the same ordinary residency used by sampled consumers and Source aliases', async t => {
  const f = cubeSetup(t, {producers: true}), source = gpuSource(f, {width: 2}), nativeSource = storageNative(f, source);
  const destination = new f.T.DataTexture(rgba(Array(16).fill(7)), 4, 4);
  const alias = new f.T.DataTexture(null); alias.source = destination.source;
  const original = sampledNative(f, destination); sampledNative(f, alias);
  const cpu = destination.image.data.slice(); let fences = 0;
  f.device.queue.onSubmittedWorkDone = async () => { fences++; };
  nativeSource.levels[0].data.set(rgba([11, 12, 13, 14]));
  assert.equal(f.renderer.copyTextureToTexture(source, destination, null, point(1, 1, 0)), undefined);
  const copied = sampledNative(f, destination), allocated = f.textures.length, commands = f.commands.length;
  assert.notEqual(copied, original);
  assert.deepEqual(copied.levels[0].data, rgba([7, 7, 7, 7, 7, 11, 12, 7, 7, 13, 14, 7, 7, 7, 7, 7]));
  nativeSource.levels[0].data.set(rgba([21, 22, 23, 24]));
  f.renderer.copyTextureToTexture(source, destination, null, point(0, 0, 0));
  assert.equal(sampledNative(f, destination), copied); assert.equal(f.textures.length, allocated);
  assert.equal(f.commands.length, commands + 1, 'a warm producer patch encodes only the requested raw copy');
  assert.deepEqual(copied.levels[0].data, rgba([21, 22, 7, 7, 23, 24, 12, 7, 7, 13, 14, 7, 7, 7, 7, 7]));
  assert.equal(sampledNative(f, alias), original); assert.deepEqual(original.levels[0].data, cpu);
  assert.deepEqual(destination.image.data, cpu); assert.equal(destination.version, 1); assert.equal(fences, 0);
  await f.renderer.waitForGPU();
});

for (const dimension of ['2d', '2d-array', '3d']) test(`storage ${dimension} source copies one explicit mip-local plane into ordinary 2D`, async t => {
  const f = cubeSetup(t, {producers: true}), source = gpuSource(f, {dimension, mips: true});
  const nativeSource = storageNative(f, source); pattern(nativeSource);
  const destination = new f.T.DataTexture(new Uint8Array(4 * 4 * 4).fill(213), 4, 4);
  const z = dimension === '2d' ? 0 : 1;
  f.renderer.copyTextureToTexture(source, destination, box(0, 0, z, 2, 2, 1), point(1, 1, 0), 1);
  const copied = sampledNative(f, destination);
  checkRegion(nativeSource, copied, {sourceLevel: 1, sourceOrigin: [0, 0, z], destinationOrigin: [1, 1, 0], size: [2, 2, 1]});
  assert.equal(f.commands.at(-1).from.texture, nativeSource);
  assert.equal(f.textures.length, 2, 'raw source is shared with compute, not copied into an upload replica');
  await f.renderer.waitForGPU();
});

for (const options of [
  {dimension: '2d', mips: 1},
  {dimension: '2d', mips: 1, count: 2},
  {dimension: 'cube', mips: 3},
  {dimension: '2d-array', depth: 3, mips: 3},
  {dimension: '3d', depth: 4, mips: 3},
]) test(`target ${options.dimension}/${options.count ?? 1} color feeds an ordinary destination from native storage`, async t => {
  const f = cubeSetup(t, {producers: true}), source = f.target(options), index = (options.count ?? 1) - 1;
  const nativeSource = targetNative(f, source, index); pattern(nativeSource, 41);
  const destination = new f.T.DataTexture(new Uint8Array(4 * 4 * 4).fill(213), 4, 4);
  const level = options.mips > 1 ? 1 : 0, z = options.dimension === '2d' ? 0 : 1;
  f.renderer.copyTextureToTexture(source.target.textures[index], destination, box(0, 0, z, 2, 2, 1), point(1, 1, 0), level);
  checkRegion(nativeSource, sampledNative(f, destination), {sourceLevel: level, sourceOrigin: [0, 0, z],
    destinationOrigin: [1, 1, 0], size: [2, 2, 1]});
  assert.equal(f.commands.at(-1).from.texture, nativeSource); assert.equal(source.entry.references, 0);
  assert.equal(source.entry.colorSamples.size, 0, 'a raw copy never requests target sampling replicas');
  assert.equal(f.textures.length, (options.count ?? 1) + 1);
  await f.renderer.waitForGPU();
});

test('view-compatible sRGB target bytes reach an ordinary linear allocation without conversion', async t => {
  const f = cubeSetup(t, {producers: true}), source = f.target({dimension: '2d', mips: 1, format: 'rgba8unorm-srgb'});
  const nativeSource = targetNative(f, source); pattern(nativeSource);
  const destination = new f.T.DataTexture(new Uint8Array(64), 4, 4);
  f.renderer.copyTextureToTexture(source.texture, destination);
  assert.deepEqual(sampledNative(f, destination).levels[0].data, nativeSource.levels[0].data);
  assert.equal(f.commands.at(-1).from.texture.descriptor.format, 'rgba8unorm-srgb');
  assert.equal(f.commands.at(-1).to.texture.descriptor.format, 'rgba8unorm');
  await f.renderer.waitForGPU();
});

test('native omitted regions copy only the first layer and retain the source base-image extent', t => {
  const f = cubeSetup(t, {producers: true}), source = gpuSource(f, {dimension: '2d-array', mips: true});
  const nativeSource = storageNative(f, source); pattern(nativeSource);
  const destination = new f.T.DataTexture(new Uint8Array(64), 4, 4);
  f.renderer.copyTextureToTexture(source, destination);
  checkRegion(nativeSource, sampledNative(f, destination), {size: [4, 4, 1]});
  assert.deepEqual(f.commands.at(-1).size, [4, 4, 1]);
  const before = f.commands.length;
  assert.throws(() => f.renderer.copyTextureToTexture(source, destination, null, null, 1), {code: 'THREE_STORAGE_COPY_BOUNDS'});
  assert.equal(f.commands.length, before, 'nonzero source mip cannot silently shrink an omitted source region');
});

for (const kind of ['storage', 'sampled', 'target']) for (const dimension of ['2d-array', '3d'])
test(`${kind} ${dimension} omitted regions reach ordinary target and storage destinations without copying sibling slices`, async t => {
  const f = cubeSetup(t, {producers: true});
  let source, nativeSource;
  if (kind === 'storage') {
    source = gpuSource(f, {dimension}); nativeSource = storageNative(f, source); pattern(nativeSource);
  } else if (kind === 'sampled') {
    const Type = dimension === '3d' ? f.T.Data3DTexture : f.T.DataArrayTexture;
    source = new Type(Uint8Array.from({length: 4 * 4 * 4 * 4}, (_, index) => (index * 17 + 13) % 251), 4, 4, 4);
    nativeSource = sampledNative(f, source);
  } else {
    const target = f.target({dimension, depth: 4}); source = target.texture;
    nativeSource = targetNative(f, target); pattern(nativeSource);
  }
  const target = f.target({dimension: '2d', mips: 1}), storage = gpuSource(f);
  f.renderer.copyTextureToTexture(source, target.texture);
  f.renderer.copyTextureToTexture(source, storage);
  for (const native of [targetNative(f, target), storageNative(f, storage)])
    checkRegion(nativeSource, native, {size: [4, 4, 1]});
  assert.deepEqual(f.commands.slice(-2).map(command => command.size), [[4, 4, 1], [4, 4, 1]]);
  assert.deepEqual(f.renderer.inspections, [[source, target.texture], [source, storage]]);
  await f.renderer.waitForGPU();
});

test('queued producer copies observe GPU bytes at their FIFO position and freeze boxes and destination initialization', async t => {
  const f = cubeSetup(t, {producers: true}), source = gpuSource(f, {width: 2}), nativeSource = storageNative(f, source);
  const destination = new f.T.DataTexture(rgba([1, 2, 3, 4]), 2, 2), region = box(0, 0, 0, 1, 1, 1), position = point(0, 0, 0);
  const enqueue = value => f.renderer._enqueue({issue() { nativeSource.levels[0].data.set(rgba([value, value + 1, value + 2, value + 3])); }, resolve() {}, reject: assert.fail});
  f.renderer._preparing = true;
  enqueue(31); f.renderer.copyTextureToTexture(source, destination, region, position);
  enqueue(61); position.x = 1; f.renderer.copyTextureToTexture(source, destination, region, position);
  position.x = 99; region.min.x = 99; destination.image.data.fill(199);
  assert.equal(f.commands.length, 0); f.flush();
  assert.deepEqual(sampledNative(f, destination).levels[0].data, rgba([31, 61, 3, 4]));
  assert.equal(f.commands.length, 2); await f.renderer.waitForGPU();
});

test('producer profile and both owner budgets reject before either side allocates', t => {
  for (const kind of ['route', 'bounds', 'format', 'source-budget', 'destination-budget', 'source-mip', 'destination-mip']) {
    const f = cubeSetup(t, {producers: true, storageOptions: kind === 'source-budget' ? {maxBytes: 4} : {},
      poolOptions: kind === 'destination-budget' ? {maxTextureBytes: 4} : {}});
    const source = gpuSource(f, {width: 2}), destination = new f.T.DataTexture(new Uint8Array(16), 2, 2);
    if (kind === 'route') f.renderer._shaderEncodedOutput = true;
    if (kind === 'format') { destination.type = f.T.HalfFloatType; destination.image.data = new Uint16Array(16); }
    assert.throws(() => f.renderer.copyTextureToTexture(source, destination, null,
      kind === 'bounds' ? point(1, 0, 0) : null, kind === 'source-mip' ? 1 : 0, kind === 'destination-mip' ? 1 : 0), undefined, kind);
    assert.equal(f.textures.length, 0, kind); assert.equal(f.commands.length, 0, kind);
    assert.equal(f.inputs.diagnostics.versions, 0, kind);
  }
});

for (const kind of ['storage', 'target']) test(`${kind} producer disposal cancels queued sampled copies without submitting`, async t => {
  const f = cubeSetup(t, {producers: true}), source = kind === 'storage' ? gpuSource(f) : f.target({dimension: '2d', mips: 1});
  const texture = kind === 'storage' ? source : source.texture;
  const destination = new f.T.DataTexture(new Uint8Array(64), 4, 4);
  f.renderer._preparing = true; f.renderer.copyTextureToTexture(texture, destination);
  source.dispose();
  if (kind === 'target') assert.equal(source.entry.references, 0);
  f.flush(); assert.equal(f.commands.length, 0); assert.equal(f.textures.length, 0);
  await assert.rejects(f.renderer.waitForGPU());
});

test('a rejected queued target copy rolls back sampled history and releases the source generation', t => {
  const f = cubeSetup(t, {producers: true}), source = f.target({dimension: '2d', mips: 1});
  const destination = new f.T.DataTexture(new Uint8Array(64), 4, 4);
  f.renderer._preparing = true; f.renderer.queueError = failure('FULL'); f.renderer._enqueue = () => { throw f.renderer.queueError; };
  assert.throws(() => f.renderer.copyTextureToTexture(source.texture, destination), {code: 'FULL'});
  assert.equal(source.entry.references, 0); assert.equal(f.textures.length, 0); assert.equal(f.commands.length, 0);
  assert.equal(f.inputs.diagnostics.versions, 0); assert.equal(f.inputs.isCopyDestination(destination), false);
});

test('producer validation reaches sampled completion without a queue fence', async t => {
  const f = cubeSetup(t, {producers: true}), source = gpuSource(f, {width: 2});
  const destination = new f.T.DataTexture(new Uint8Array(16), 2, 2), prior = deferred();
  const validation = Object.getOwnPropertyDescriptor(f.storage, 'validation').get;
  Object.defineProperty(f.storage, 'validation', {get() { return Promise.all([validation.call(this), prior.promise]); }});
  f.device.queue.onSubmittedWorkDone = () => { throw new Error('Copy inserted a queue completion fence'); };
  f.renderer.copyTextureToTexture(source, destination);
  const copied = f.pool.validation;
  prior.reject(failure('PRODUCER_GPU'));
  await assert.rejects(copied, {code: 'PRODUCER_GPU'});
  f.device.queue.onSubmittedWorkDone = async () => {};
});

test('source resize before a queued copy rejects without allocating the sampled destination', async t => {
  const f = cubeSetup(t, {producers: true}), source = gpuSource(f);
  const destination = new f.T.DataTexture(new Uint8Array(64), 4, 4);
  f.renderer._preparing = true; f.renderer.copyTextureToTexture(source, destination);
  source.image.width = 8; f.flush();
  assert.equal(f.textures.length, 0); assert.equal(f.commands.length, 0);
  await assert.rejects(f.renderer.waitForGPU(), {code: 'THREE_STORAGE_TEXTURE_STALE'});
});

for (const type of ['DataArrayTexture', 'Data3DTexture'])
test(`ordinary ${type} destinations preserve sibling slices and uploaded Source aliases`, async t => {
  const f = cubeSetup(t), source = new f.T.Data3DTexture(
    Uint8Array.from({length: 6 * 4 * 5 * 4}, (_, i) => (i * 17 + 13) % 251), 6, 4, 5);
  const destination = new f.T[type](new Uint8Array(4 * 3 * 4 * 4).fill(213), 4, 3, 4);
  const alias = new f.T[type](null); alias.source = destination.source;
  const original = sampledNative(f, destination); assert.equal(sampledNative(f, alias), original);
  const cpu = destination.image.data.slice(); destination.image.data.fill(99);
  f.renderer.copyTextureToTexture(source, destination, box(2, 1, 1, 2, 2, 2), point(1, 0, 2));
  const copied = sampledNative(f, destination), nativeSource = f.commands.at(-1).from.texture;
  assert.notEqual(copied, original); assert.equal(sampledNative(f, alias), original);
  checkRegion(nativeSource, copied, {sourceOrigin: [2, 1, 1], destinationOrigin: [1, 0, 2], size: [2, 2, 2]});
  assert.deepEqual(original.levels[0].data, cpu);
  assert.deepEqual(f.commands[0].size, [4, 3, 4], 'detachment seeds every destination slice');
  const allocated = f.textures.length, count = f.commands.length;
  f.renderer.copyTextureToTexture(source, destination, box(0, 0, 0, 1, 1, 1), point(0, 0, 0));
  assert.equal(sampledNative(f, destination), copied); assert.equal(f.textures.length, allocated);
  assert.equal(f.commands.length, count + 1, 'warm writes reuse the private GPU allocation');
  assert.ok(destination.image.data.every(value => value === 99));
  await f.renderer.waitForGPU();
});

test('ordinary array destinations retain every mip and layer when copying a volume target mip', async t => {
  const f = cubeSetup(t), passes = recordMipPasses(f);
  const source = f.target({dimension: '3d', width: 8, height: 8, depth: 8, mips: 4});
  const nativeSource = targetNative(f, source); pattern(nativeSource);
  const destination = new f.T.DataArrayTexture(new Uint8Array(16 * 8 * 5 * 4).fill(213), 16, 8, 5);
  destination.generateMipmaps = true; destination.minFilter = f.T.NearestMipmapNearestFilter;
  const original = sampledNative(f, destination), alias = new f.T.DataArrayTexture(null); alias.source = destination.source;
  alias.generateMipmaps = true; alias.minFilter = destination.minFilter;
  assert.equal(sampledNative(f, alias), original); assert.equal(passes.length, 20);
  f.renderer.copyTextureToTexture(source.texture, destination, box(1, 0, 1, 2, 2, 2), point(1, 0, 3), 1, 2);
  const copied = sampledNative(f, destination);
  checkRegion(nativeSource, copied, {sourceLevel: 1, destinationLevel: 2,
    sourceOrigin: [1, 0, 1], destinationOrigin: [1, 0, 3], size: [2, 2, 2]});
  assert.deepEqual(f.commands.slice(0, 5).map(command => command.size),
    [[16, 8, 5], [8, 4, 5], [4, 2, 5], [2, 1, 5], [1, 1, 5]]);
  assert.ok(original.levels.every(level => level.data.every(value => value === 213)));
  assert.equal(sampledNative(f, alias), original); assert.equal(source.entry.references, 0);
  assert.equal(passes.length, 20, 'a nonzero destination write does not regenerate mips');
  const count = f.commands.length;
  assert.throws(() => f.renderer.copyTextureToTexture(source.texture, destination,
    box(0, 0, 4, 1, 1, 1), point(0, 0, 0), 1, 2), {code: 'THREE_STORAGE_COPY_BOUNDS'});
  assert.equal(f.commands.length, count, 'source mip Z shrinks independently from destination array layers');
  await f.renderer.waitForGPU();
});

test('partial array uploads retain GPU layers through a no-data version and later patches', t => {
  const f = cubeSetup(t), texture = new f.T.DataArrayTexture(rgba([11, 22, 33]), 1, 1, 3);
  const read = () => sampledNative(f, texture).levels[0].data;
  assert.deepEqual(read(), rgba([11, 22, 33]));
  texture.source.dataReady = false; texture.wrapS = f.T.RepeatWrapping; texture.needsUpdate = true;
  texture.image.data.set(rgba([54, 54, 54])); texture.layerUpdates.add(0);
  assert.deepEqual(read(), rgba([11, 22, 33]));
  assert.deepEqual([...texture.layerUpdates], [0]);
  texture.source.dataReady = true; texture.needsUpdate = true;
  assert.deepEqual(read(), rgba([54, 22, 33]));
  texture.image.data.set(rgba([79, 79, 79])); texture.layerUpdates.add(2); texture.needsUpdate = true;
  assert.deepEqual(read(), rgba([54, 22, 79]));
  assert.equal(texture.layerUpdates.size, 0);
});

test('partial array uploads seed earlier GPU patches and replace only the requested layer', async t => {
  const f = cubeSetup(t), source = new f.T.DataTexture(new Uint8Array(4).fill(41), 1, 1);
  const destination = new f.T.DataArrayTexture(new Uint8Array(2 * 2 * 3 * 4).fill(7), 2, 2, 3);
  let uploads = 0; destination.onUpdate = () => uploads++;
  f.renderer.copyTextureToTexture(source, destination, null, point(0, 0, 0));
  f.renderer.copyTextureToTexture(source, destination, null, point(1, 1, 1));
  const lease = f.inputs.captureBinding({texture: destination, isSampledTexture: true});
  const previous = f.inputs.withTexture(lease, value => value), before = previous.levels[0].data.slice();
  destination.wrapS = f.T.RepeatWrapping;
  destination.image.data.fill(99); destination.layerUpdates.add(2); destination.needsUpdate = true;
  const next = sampledNative(f, destination), expected = before.slice(); expected.fill(99, 32, 48);
  assert.notEqual(next, previous); assert.deepEqual(next.levels[0].data, expected);
  assert.deepEqual(previous.levels[0].data, before); assert.equal(destination.layerUpdates.size, 0);
  assert.equal(uploads, 2); assert.deepEqual(f.commands.at(-1).size, [2, 2, 3]);
  assert.equal(previous.destroyed, 0, 'an accepted old read retains its complete native generation');
  f.inputs.release(lease); await f.renderer.waitForGPU();
  assert.equal(previous.destroyed, 1);
});

for (const hook of [false, true]) test(`queued copies reach untouched layers after an inline layer upload (hook=${hook})`, t => {
  const f = cubeSetup(t), src = new f.T.DataTexture(rgba([41]), 1, 1);
  const dst = new f.T.DataArrayTexture(rgba([11, 22, 33, 44]), 1, 1, 4);
  const old = sampledNative(f, dst).levels[0].data;
  f.renderer._preparing = true;
  f.renderer.copyTextureToTexture(src, dst, null, point(0, 0, 0));
  f.renderer.copyTextureToTexture(src, dst, null, point(0, 0, 3));
  dst.image.data.set(rgba([99, 99, 99, 99])); dst.layerUpdates.add(1); dst.needsUpdate = true;
  const calls = [];
  if (hook) dst.onUpdate = () => calls.push([dst.layerUpdates.size, f.events.at(-1)]);
  const lease = f.inputs.captureDispatch(() =>
    f.inputs.captureBinding({texture: dst, isSampledTexture: true}, {sceneRead: true}));
  try {
    assert.deepEqual(calls, hook ? [[0, 'upload']] : []);
    assert.equal(dst.layerUpdates.size, 0);
    dst.layerUpdates.add(1); dst.image.data.fill(72);
    f.flush();
    const pixels = f.inputs.withTexture(lease, value => value.levels[0].data);
    assert.deepEqual(pixels, rgba([41, 99, 33, 41]));
    assert.deepEqual([...dst.layerUpdates], [1]);
    assert.deepEqual(old, rgba([11, 22, 33, 44]));
    assert.equal(calls.length, Number(hook));
  } finally { f.inputs.release(lease); }
});

test('queued array base copies capture generation flags and refresh every layer after each accepted write', async t => {
  const f = cubeSetup(t), passes = recordMipPasses(f);
  const source = new f.T.DataTexture(new Uint8Array(4).fill(21), 1, 1);
  const destination = new f.T.DataArrayTexture(new Uint8Array(4 * 4 * 3 * 4).fill(7), 4, 4, 3);
  destination.generateMipmaps = true; destination.minFilter = f.T.NearestMipmapNearestFilter;
  sampledNative(f, destination); assert.equal(passes.length, 6);
  f.renderer._preparing = true;
  f.renderer.copyTextureToTexture(source, destination, null, point(0, 0, 2));
  destination.generateMipmaps = false; source.image.data.fill(31); source.needsUpdate = true;
  f.renderer.copyTextureToTexture(source, destination, null, point(1, 0, 1));
  destination.generateMipmaps = true; source.image.data.fill(99); f.flush();
  const copied = sampledNative(f, destination);
  assert.deepEqual([...copied.levels[0].data.subarray(128, 132)], [21, 21, 21, 21]);
  assert.deepEqual([...copied.levels[0].data.subarray(68, 72)], [31, 31, 31, 31]);
  assert.equal(passes.length, 12, 'only the first queued copy regenerates the three two-level chains');
  assert.deepEqual(passes.slice(6).map(pass => [pass.colorAttachments[0].view.view.baseArrayLayer,
    pass.colorAttachments[0].view.view.baseMipLevel]), [[0, 1], [0, 2], [1, 1], [1, 2], [2, 1], [2, 2]]);
  await f.renderer.waitForGPU();
});

test('layered omitted copy regions match the pinned native one-slice default', async t => {
  for (const type of ['DataArrayTexture', 'Data3DTexture']) {
    const f = cubeSetup(t), source = new f.T[type](new Uint8Array(2 * 2 * 3 * 4).fill(31), 2, 2, 3);
    const destination = new f.T[type](new Uint8Array(3 * 3 * 4 * 4).fill(213), 3, 3, 4);
    const oracle = [], copies = [];
    const backend = {get: texture => ({texture}), textureUtils: {generateMipmaps() { assert.fail(); }},
      device: {createCommandEncoder() { return {copyTextureToTexture(from, to, size) {
        copies.push({from: {...from, origin: {...from.origin}}, to: {...to, origin: {...to.origin}}, size: {...size}});
      }, finish() { return copies; }}; }, queue: {submit(batch) { oracle.push(...batch.flat()); }}}};
    Pinned.WebGPUBackend.prototype.copyTextureToTexture.call(backend, source, destination, null, new Pinned.Vector3(1, 1, 2));
    f.renderer.copyTextureToTexture(source, destination, null, point(1, 1, 2));
    const actual = f.commands.at(-1), reference = oracle[0];
    assert.deepEqual(actual.size, [reference.size.width, reference.size.height, reference.size.depthOrArrayLayers]);
    assert.deepEqual(actual.to.origin, [reference.to.origin.x, reference.to.origin.y, reference.to.origin.z]);
    checkRegion(actual.from.texture, sampledNative(f, destination), {destinationOrigin: [1, 1, 2], size: [2, 2, 1]});
    await f.renderer.waitForGPU();
  }
});

for (const type of ['Data3DTexture', 'DataArrayTexture'])
  test(`${type} retains GPU-authored mip levels across queued base uploads`, async t => {
    const f = cubeSetup(t), size = 4, layers = 4;
    const destination = new f.T[type](new Uint8Array(size * size * layers * 4).fill(7), size, size, layers);
    // r186 reads only the length for these texture types. Accessing an entry
    // during admission, deferred snapshotting or upload would invoke user code.
    destination.mipmaps = new Array(3);
    Object.defineProperty(destination.mipmaps, 1, {get() { assert.fail('unexpected layered mip payload read'); }});
    destination.generateMipmaps = true;
    let uploads = 0; destination.onUpdate = () => uploads++;
    const source = new f.T.DataTexture(rgba([31]), 1, 1);
    const initial = sampledNative(f, destination);
    assert.deepEqual(initial.levels.map(level => level.depth), type === 'Data3DTexture' ? [4, 2, 1] : [4, 4, 4]);
    assert.ok(initial.levels[0].data.every(byte => byte === 7));
    assert.ok(initial.levels[1].data.every(byte => byte === 213), 'the recording allocation sentinel is untouched');
    f.renderer._preparing = true;
    f.renderer.copyTextureToTexture(source, destination, null, point(0, 0, 1), 0, 1);
    const captured = f.inputs.captureBinding({texture: destination, isSampledTexture: true});
    destination.image.data.fill(42);
    if (type === 'DataArrayTexture') destination.layerUpdates.add(2);
    destination.needsUpdate = true;
    const next = f.inputs.captureBinding({texture: destination, isSampledTexture: true});
    destination.image.data.fill(99);
    f.flush();
    const old = f.inputs.withTexture(captured, value => value);
    const updated = f.inputs.withTexture(next, value => value);
    const expectedMip = initial.levels[1].data.slice(); expectedMip.set(rgba([31]), 2 * 2 * 4);
    assert.deepEqual(old.levels[1].data, expectedMip); assert.deepEqual(updated.levels[1].data, expectedMip);
    assert.ok(old.levels[0].data.every(byte => byte === 7));
    const expectedBase = old.levels[0].data.slice();
    if (type === 'DataArrayTexture') expectedBase.fill(42, 128, 192);
    else expectedBase.fill(42);
    assert.deepEqual(updated.levels[0].data, expectedBase);
    assert.equal(uploads, 2); assert.equal(destination.generateMipmaps, true);
    f.inputs.release(captured); f.inputs.release(next); await f.renderer.waitForGPU();
  });

test('layered copy admission rejects unsupported mips, feature limits and aggregate budgets before uploads', t => {
  for (const mode of ['volume-generation', 'array-budget', 'array-layers', 'volume-size', 'array-mips', 'volume-mips']) {
    const f = cubeSetup(t, {poolOptions: mode === 'array-budget' ? {maxTextureBytes: 31} : {}});
    const source = new f.T.DataTexture(new Uint8Array(4), 1, 1);
    const volume = mode.startsWith('volume');
    const destination = new f.T[volume ? 'Data3DTexture' : 'DataArrayTexture'](new Uint8Array(32), 2, 2, 2);
    if (mode === 'volume-generation') destination.generateMipmaps = true;
    if (mode === 'array-layers') f.device.limits.maxTextureArrayLayers = 1;
    if (mode === 'volume-size') f.device.limits.maxTextureDimension3D = 1;
    if (mode.endsWith('-mips')) destination.mipmaps = new Array(3); // 2x2x2 admits at most two levels.
    assert.throws(() => f.renderer.copyTextureToTexture(source, destination), undefined, mode);
    assert.equal(f.textures.length, 0, mode); assert.equal(f.commands.length, 0, mode);
    assert.equal(f.inputs.diagnostics.snapshotBytes, 0, mode);
    assert.equal(f.inputs.isCopyDestination(destination), false, mode);
  }
});

test('ordinary array self-copies select disjoint layers while volume subresource feedback stays rejected', async t => {
  const f = cubeSetup(t), array = new f.T.DataArrayTexture(rgba([11, 12, 13, 14]), 1, 1, 4);
  const alias = new f.T.DataArrayTexture(null); alias.source = array.source;
  const original = sampledNative(f, array); sampledNative(f, alias);
  f.renderer.copyTextureToTexture(array, array, box(0, 0, 0, 1, 1, 2), point(0, 0, 2));
  assert.deepEqual(sampledNative(f, array).levels[0].data, rgba([11, 12, 11, 12]));
  assert.deepEqual(original.levels[0].data, rgba([11, 12, 13, 14]));
  const command = f.commands.at(-1); assert.equal(command.from.texture, command.to.texture);
  const allocated = f.textures.length, volume = new f.T.Data3DTexture(rgba([1, 2, 3, 4]), 1, 1, 4);
  assert.throws(() => f.renderer.copyTextureToTexture(volume, volume,
    box(0, 0, 0, 1, 1, 1), point(0, 0, 3)), {code: 'THREE_STORAGE_COPY_FEEDBACK'});
  assert.equal(f.textures.length, allocated); assert.equal(f.inputs.isCopyDestination(volume), false);
  await f.renderer.waitForGPU();
});

for (const [type, preload] of [['DataArrayTexture'], ['Data3DTexture'], ['DataArrayTexture', true], ['CompressedArrayTexture', true]])
test(`actual renderer FIFO retains pinned ${type} copy versions and later layer uploads${preload ? ' through initTexture' : ''}`, async t => {
  const f = cubeSetup(t), gate = deferred();
  const initialization = geometryDevice();
  for (const [key, value] of Object.entries(initialization)) if (!(key in f.device)) f.device[key] = value;
  for (const [key, value] of Object.entries(initialization.queue)) if (!(key in f.device.queue)) f.device.queue[key] = value;
  for (const [key, value] of Object.entries(initialization.limits)) if (!(key in f.device.limits)) f.device.limits[key] = value;
  const context = {configure() {}, unconfigure() {}, getCurrentTexture() { assert.fail('Copies must not acquire the canvas'); }};
  const canvas = {width: 16, height: 16, style: {}, getContext: () => context};
  const Renderer = createWebGPURendererClass(Pinned), renderer = new Renderer({canvas, device: f.device});
  t.after(() => { gate.resolve(); return renderer.dispose(); }); await renderer.init();
  const source = new Pinned.DataTexture(new Uint8Array(4).fill(31), 1, 1); source.needsUpdate = true;
  const pixels = new Uint8Array(48).fill(7), mip = new Uint8Array(12).fill(13);
  const authored = type === 'CompressedArrayTexture';
  const destination = authored ? new Pinned.CompressedArrayTexture([
    {width: 2, height: 2, data: pixels}, {width: 1, height: 1, data: mip}], 2, 2, 3, Pinned.RGBAFormat)
    : new Pinned[type](pixels, 2, 2, 3);
  destination.needsUpdate = true;
  if (preload) {
    if (!authored) destination.mipmaps = [{width: 2, height: 2}, {width: 1, height: 1}];
    renderer.initTexture(destination);
  }
  renderer._enqueue({transfer: true, awaitSubmission: true, issue: () => gate.promise, resolve() {}, reject: assert.fail});
  const position = new Pinned.Vector3(0, 0, 0);
  renderer.copyTextureToTexture(source, destination, null, position);
  if (preload) for (let layer = 0; layer < 3; layer++)
    renderer.copyTextureToTexture(source, destination, null, new Pinned.Vector3(0, 0, layer), 0, 1);
  if (destination.layerUpdates) {
    pixels.fill(99); mip.fill(81); destination.addLayerUpdate(2); destination.needsUpdate = true;
    if (preload) {
      let uploads = 0; destination.onUpdate = () => uploads++;
      renderer.initTexture(destination); renderer.initTexture(destination);
      assert.equal(uploads, 1); assert.equal(destination.layerUpdates.size, 0);
    }
  }
  source.image.data.fill(41); source.needsUpdate = true; position.set(1, 1, 1);
  renderer.copyTextureToTexture(source, destination, null, position);
  source.image.data.fill(199); pixels.fill(199); mip.fill(199); position.z = 99;
  assert.equal(f.commands.length, 0, 'the existing renderer FIFO blocks both copy submissions');
  gate.resolve(); while (renderer._drain) await renderer._drain;
  const inputs = renderer._getSampledTextureInputs(), lease = inputs.captureBinding({texture: destination, isSampledTexture: true});
  const native = inputs.withTexture(lease, value => value), expected = new Uint8Array(48).fill(7);
  expected.fill(31, 0, 4); expected.fill(41, 28, 32);
  if (destination.layerUpdates) expected.fill(99, 32, 48);
  assert.deepEqual(native.levels[0].data, expected);
  // An authored chain overwrites the requested layer at every mip. A
  // reserved chain receives only level zero and keeps the GPU's mip copy.
  if (preload) assert.deepEqual(native.levels[1].data, new Uint8Array(12).fill(31).fill(authored ? 81 : 31, 8));
  assert.ok((authored ? destination.mipmaps[0] : destination.image).data.every(value => value === 199));
  if (destination.layerUpdates) assert.equal(destination.layerUpdates.size, 0);
  inputs.release(lease); await renderer.waitForGPU();
  const owned = f.textures.slice(); renderer.dispose();
  assert.ok(owned.every(texture => texture.destroyed === 1), 'all old and current copy allocations retire once');
});

for (const producer of ['sampled', 'storage', 'target'])
test(`${producer} producers write ordinary CubeTexture faces and authored mips without changing sibling pixels`, async t => {
  const f = cubeSetup(t, {producers: true}), destination = sampledCube(f.T, 4, {mips: true});
  const source = producer === 'sampled' ? sampledCube(f.T, 4, {mips: true})
    : producer === 'storage' ? gpuSource(f, {dimension: '2d-array', depth: 6, mips: true})
      : f.target({dimension: 'cube'});
  const nativeSource = producer === 'sampled' ? sampledNative(f, source)
    : producer === 'storage' ? storageNative(f, source) : targetNative(f, source);
  pattern(nativeSource, 41);
  destination.flipY = true;
  const original = sampledNative(f, destination), before = original.levels.map(level => level.data.slice());
  const alias = sampledCube(f.T, 4, {mips: true}); alias.source = destination.source;
  alias.mipmaps = destination.mipmaps; alias.flipY = true;
  assert.equal(sampledNative(f, alias), original);
  f.renderer.copyTextureToTexture(producer === 'target' ? source.texture : source, destination,
    box(1, 0, 1, 1, 2, 3), point(0, 0, 2), 1, 1);
  const copied = sampledNative(f, destination);
  assert.notEqual(copied, original); assert.equal(copied.levels[0].depth, 6);
  const expected = before.map(data => data.slice());
  for (let face = 0; face < 3; face++) for (let y = 0; y < 2; y++) {
    const from = (((1 + face) * 2 + y) * 2 + 1) * 4, to = (((2 + face) * 2 + y) * 2) * 4;
    expected[1].set(nativeSource.levels[1].data.subarray(from, from + 4), to);
  }
  assert.deepEqual(copied.levels.map(level => level.data), expected, 'native face indices are not flipped again by the copy');
  assert.deepEqual(original.levels.map(level => level.data), before);
  assert.equal(sampledNative(f, alias), original);
  assert.equal(f.commands.at(-1).from.texture, nativeSource, 'the producer is borrowed directly');
  assert.deepEqual(f.commands.slice(-4, -1).map(command => command.size), [[4, 4, 6], [2, 2, 6], [1, 1, 6]]);
  const lease = f.inputs.captureBinding({texture: destination, isSampledTexture: true});
  assert.equal(f.inputs.resolve(lease).view.dimension, 'cube');
  f.inputs.release(lease); await f.renderer.waitForGPU();
});

test('ordinary cube copies preserve GPU history until an explicit source upload replaces every face', async t => {
  const f = cubeSetup(t), destination = sampledCube(f.T, 2), source = new f.T.DataTexture(rgba([31]), 1, 1);
  let updates = 0; destination.onUpdate = () => updates++;
  f.renderer.copyTextureToTexture(source, destination, null, point(1, 0, 5));
  const first = sampledNative(f, destination), before = first.levels[0].data.slice(), allocated = f.textures.length;
  for (const face of destination.image) face.image.data.fill(99);
  f.renderer.copyTextureToTexture(source, destination, null, point(0, 1, 2));
  const expected = before.slice(); expected.set(rgba([31]), (2 * 4 + 2) * 4);
  assert.equal(sampledNative(f, destination), first); assert.equal(f.textures.length, allocated);
  assert.deepEqual(first.levels[0].data, expected); assert.equal(updates, 1);
  const held = f.inputs.captureBinding({texture: destination, isSampledTexture: true});
  destination.needsUpdate = true;
  const replacement = sampledNative(f, destination);
  assert.notEqual(replacement, first); assert.ok(replacement.levels[0].data.every(value => value === 99));
  assert.deepEqual(first.levels[0].data, expected); assert.equal(updates, 2);
  f.inputs.release(held); await f.renderer.waitForGPU();
});

test('ordinary cube self-copies allow disjoint faces and mips and reject same-subresource feedback', async t => {
  const f = cubeSetup(t), cube = sampledCube(f.T, 2, {mips: true});
  f.renderer.copyTextureToTexture(cube, cube, box(0, 0, 0, 2, 2, 2), point(0, 0, 4));
  const native = sampledNative(f, cube);
  assert.deepEqual(native.levels[0].data.subarray(4 * 16), native.levels[0].data.subarray(0, 2 * 16));
  assert.equal(f.commands.at(-1).from.texture, f.commands.at(-1).to.texture);
  f.renderer.copyTextureToTexture(cube, cube, box(0, 0, 1, 1, 1, 2), point(0, 0, 1), 0, 1);
  assert.deepEqual(native.levels[1].data.subarray(4, 12), rgba([2, 3]));
  const submitted = f.commands.length;
  for (const [region, position] of [[box(0, 0, 1, 1, 1, 2), point(0, 0, 2)],
    [box(0, 0, 0, 1, 1, 1), point(1, 1, 0)]])
    assert.throws(() => f.renderer.copyTextureToTexture(cube, cube, region, position), {code: 'THREE_STORAGE_COPY_FEEDBACK'});
  assert.equal(f.commands.length, submitted); await f.renderer.waitForGPU();
});

test('queued ordinary cube copies retain each accepted face, source version and mip-generation policy', async t => {
  const f = cubeSetup(t), passes = recordMipPasses(f), destination = sampledCube(f.T, 4, {generated: true});
  const source = new f.T.DataTexture(rgba([31]), 1, 1);
  sampledNative(f, destination); assert.equal(passes.length, 12);
  f.renderer._preparing = true;
  const position = point(0, 0, 2);
  f.renderer.copyTextureToTexture(source, destination, null, position);
  destination.generateMipmaps = false; source.image.data.set(rgba([41])); source.needsUpdate = true;
  position.z = 3; f.renderer.copyTextureToTexture(source, destination, null, position);
  position.z = 99; destination.generateMipmaps = true; source.image.data.fill(199);
  f.flush(); const native = sampledNative(f, destination);
  assert.deepEqual(native.levels[0].data.subarray(2 * 64, 2 * 64 + 4), rgba([31]));
  assert.deepEqual(native.levels[0].data.subarray(3 * 64, 3 * 64 + 4), rgba([41]));
  assert.deepEqual(passes.slice(12).map(pass => {
    const view = pass.colorAttachments[0].view.view; return [view.baseArrayLayer, view.baseMipLevel];
  }), Array.from({length: 6}, (_, face) => [[face, 1], [face, 2]]).flat());
  assert.equal(native.levels.length, 3); await f.renderer.waitForGPU();
});

test('ordinary cube copy descriptors match the pinned native backend for face ranges and independently selected mips', async t => {
  const f = cubeSetup(t), source = sampledCube(f.T, 4, {mips: true}), destination = sampledCube(f.T, 8, {mips: true});
  const region = new Pinned.Box3(new Pinned.Vector3(0, 0, 1), new Pinned.Vector3(2, 2, 4));
  const position = new Pinned.Vector3(0, 0, 2), oracle = [];
  const backend = {get: texture => ({texture}), textureUtils: {generateMipmaps() { assert.fail(); }},
    device: {createCommandEncoder() { return {copyTextureToTexture(from, to, size) {
      oracle.push({from: {...from, origin: {...from.origin}}, to: {...to, origin: {...to.origin}}, size: {...size}});
    }, finish() { return []; }}; }, queue: {submit() {}}}};
  Pinned.WebGPUBackend.prototype.copyTextureToTexture.call(backend, source, destination, region, position, 1, 2);
  f.renderer.copyTextureToTexture(source, destination, region, position, 1, 2);
  const actual = f.commands.at(-1), expected = oracle[0];
  assert.deepEqual(actual.from.origin, Object.values(expected.from.origin));
  assert.deepEqual(actual.to.origin, Object.values(expected.to.origin));
  assert.deepEqual(actual.size, Object.values(expected.size));
  assert.equal(actual.from.mipLevel, expected.from.mipLevel); assert.equal(actual.to.mipLevel, expected.to.mipLevel);
  await f.renderer.waitForGPU();
});

test('rejected ordinary cube copies leave no provisional destinations, snapshots or GPU allocations', t => {
  for (const mode of ['face', 'level', 'budget', 'layers', 'queue']) {
    const f = cubeSetup(t, {poolOptions: mode === 'budget' ? {maxTextureBytes: 95} : {}});
    const destination = sampledCube(f.T, 2), source = new f.T.DataTexture(rgba([31]), 1, 1);
    if (mode === 'layers') f.device.limits.maxTextureArrayLayers = 5;
    if (mode === 'queue') { f.renderer._preparing = true; f.renderer._enqueue = () => { throw failure('QUEUE_FULL'); }; }
    assert.throws(() => f.renderer.copyTextureToTexture(source, destination, null,
      point(0, 0, mode === 'face' ? 6 : 0), 0, mode === 'level' ? 1 : 0), undefined, mode);
    assert.equal(f.inputs.isCopyDestination(destination), false, mode);
    assert.equal(f.inputs.diagnostics.snapshotBytes, 0, mode);
    assert.equal(f.textures.length, 0, mode); assert.equal(f.commands.length, 0, mode);
  }
});

test('actual renderer FIFO writes pinned CubeTexture faces and cancels disposed queued cubes', async t => {
  const f = cubeSetup(t), initialization = geometryDevice();
  for (const [key, value] of Object.entries(initialization)) if (!(key in f.device)) f.device[key] = value;
  for (const [key, value] of Object.entries(initialization.queue)) if (!(key in f.device.queue)) f.device.queue[key] = value;
  for (const [key, value] of Object.entries(initialization.limits)) if (!(key in f.device.limits)) f.device.limits[key] = value;
  const context = {configure() {}, unconfigure() {}, getCurrentTexture() { assert.fail('Copies must not acquire the canvas'); }};
  const canvas = {width: 16, height: 16, style: {}, getContext: () => context};
  const Renderer = createWebGPURendererClass(Pinned), renderer = new Renderer({canvas, device: f.device});
  t.after(() => renderer.dispose()); await renderer.init();
  const faces = Array.from({length: 6}, (_, face) => new Pinned.DataTexture(rgba(Array(4).fill(face + 1)), 2, 2));
  const destination = new Pinned.CubeTexture(faces); destination.generateMipmaps = false;
  destination.minFilter = destination.magFilter = Pinned.NearestFilter; destination.needsUpdate = true;
  const source = new Pinned.DataTexture(rgba([31]), 1, 1); source.needsUpdate = true;
  const gate = deferred(), position = new Pinned.Vector3(1, 0, 2);
  renderer._enqueue({transfer: true, awaitSubmission: true, issue: () => gate.promise, resolve() {}, reject: assert.fail});
  assert.equal(renderer.copyTextureToTexture(source, destination, null, position), undefined);
  position.set(0, 1, 5); source.image.data.set(rgba([41])); source.needsUpdate = true;
  renderer.copyTextureToTexture(source, destination, null, position);
  source.image.data.fill(199); position.z = 99; for (const face of faces) face.image.data.fill(199);
  assert.equal(f.commands.length, 0); gate.resolve(); while (renderer._drain) await renderer._drain;
  const inputs = renderer._getSampledTextureInputs(), lease = inputs.captureBinding({texture: destination, isSampledTexture: true});
  const native = inputs.withTexture(lease, value => value);
  const expected = rgba(Array.from({length: 6}, (_, face) => Array(4).fill(face + 1)).flat());
  expected.set(rgba([31]), (2 * 4 + 1) * 4); expected.set(rgba([41]), (5 * 4 + 2) * 4);
  assert.deepEqual(native.levels[0].data, expected); assert.equal(inputs.resolve(lease).view.dimension, 'cube');
  assert.ok(faces.every(face => face.image.data.every(value => value === 199)));
  inputs.release(lease); await renderer.waitForGPU();
  const blocked = deferred(), submitted = f.commands.length;
  renderer._enqueue({transfer: true, awaitSubmission: true, issue: () => blocked.promise, resolve() {}, reject: assert.fail});
  renderer.copyTextureToTexture(source, destination, null, new Pinned.Vector3(0, 0, 0));
  destination.dispose(); blocked.resolve(); while (renderer._drain) await renderer._drain;
  assert.equal(f.commands.length, submitted); await assert.rejects(renderer.waitForGPU(), {code: 'THREE_COMPUTE_TEXTURE_STALE'});
  const owned = f.textures.slice(); renderer.dispose();
  assert.ok(owned.every(texture => texture.destroyed === 1));
});

async function pinnedCopySetup(t) {
  const f = cubeSetup(t), initialization = geometryDevice();
  for (const [key, value] of Object.entries(initialization)) if (!(key in f.device)) f.device[key] = value;
  for (const [key, value] of Object.entries(initialization.queue)) if (!(key in f.device.queue)) f.device.queue[key] = value;
  for (const [key, value] of Object.entries(initialization.limits)) if (!(key in f.device.limits)) f.device.limits[key] = value;
  const context = {configure() {}, unconfigure() {}, getCurrentTexture() { assert.fail('Copies must not acquire the canvas'); }};
  const Renderer = createWebGPURendererClass(Pinned);
  const renderer = new Renderer({canvas: {width: 16, height: 16, style: {}, getContext: () => context}, device: f.device});
  t.after(() => renderer.dispose()); await renderer.init();
  return {...f, renderer, inputs: renderer._getSampledTextureInputs()};
}
function pinnedTargetNative(renderer, texture) {
  const captured = renderer._targets.captureNativeTexture(texture, {sampled: false});
  let native; renderer._targets.withNativeTexture(captured, value => { native = value; }); return native;
}

const detachedTargetKinds = [
  {kind: 'cube', create: () => new Pinned.CubeRenderTarget(4, {depthBuffer: false}), dimension: 'cube', depths: [6, 6, 6]},
  {kind: 'array', create: () => new Pinned.RenderTarget(4, 4, {depth: 4, depthBuffer: false}), dimension: '2d-array', depths: [4, 4, 4]},
  {kind: 'volume', create: () => new Pinned.RenderTarget3D(4, 4, 4, {depthBuffer: false}), dimension: '3d', depths: [4, 2, 1]},
];

for (const {kind, create, dimension, depths} of detachedTargetKinds)
test(`detached pinned ${kind} target clones own writable faces or slices and independent mip storage`, async t => {
  const f = await pinnedCopySetup(t), target = create(), a = target.texture.clone(), b = target.texture.clone();
  t.after(() => { a.dispose(); b.dispose(); target.dispose(); });
  const publicSource = target.texture.source, publicImage = target.texture.image;
  // The source allocates by mip count; it never reads these unbacked entries.
  const mipmaps = new Array(kind === 'cube' ? 2 : 3);
  let updates = 0;
  for (const texture of [a, b]) {
    texture.mipmaps = mipmaps; texture.minFilter = Pinned.NearestMipmapNearestFilter;
    texture.onUpdate = () => updates++;
  }
  if (kind === 'cube') {
    const allocated = f.textures.length;
    for (const texture of [target.texture, a]) {
      assert.equal(texture.renderTarget, null);
      assert.equal(f.renderer._targets.isDetachedColorTexture(texture), false);
      assert.throws(() => sampledNative(f, texture), {code: 'THREE_TARGET_SOURCE'});
    }
    assert.equal(f.textures.length, allocated, 'cold cubes require registration before sampling any allocation');
  }
  f.renderer.initRenderTarget(target);
  assert.equal(f.renderer._targets.isDetachedColorTexture(target.texture), false);
  assert.equal(f.renderer._targets.isDetachedColorTexture(a), true);
  const source = pinnedTargetNative(f.renderer, target.texture), first = sampledNative(f, a), second = sampledNative(f, b);
  assert.equal(new Set([source, first, second]).size, 3);
  for (const native of [first, second]) {
    assert.deepEqual(native.levels.map(level => [level.width, level.height, level.depth]),
      depths.map((depth, level) => [4 >> level, 4 >> level, depth]));
    assert.equal(native.descriptor.dimension ?? '2d', kind === 'volume' ? '3d' : '2d');
  }
  const lease = f.inputs.captureBinding({texture: a, isSampledTexture: true});
  assert.equal(f.inputs.resolve(lease).view.dimension, dimension);
  assert.deepEqual(f.inputs.copyShape(lease), {width: 4, height: 4, depth: depths[0], mipLevelCount: 3,
    format: 'rgba8unorm', viewDimension: kind === 'cube' ? '2d-array' : dimension});
  f.inputs.release(lease);
  if (kind === 'array') {
    assert.equal(a.isArrayTexture, true); assert.equal(a.isDataArrayTexture, undefined);
    assert.equal(a.wrapR, undefined, 'source ordinary array textures retain their implicit clamp mode');
  }
  pattern(source, 31);
  f.renderer.copyTextureToTexture(target.texture, a, box(1, 1, 1, 2, 2, 2), point(0, 0, 0), 0, 1);
  assert.equal(f.commands.at(-1).from.texture, source); assert.equal(f.commands.at(-1).to.texture, first);
  checkRegion(source, first, {sourceOrigin: [1, 1, 1], destinationLevel: 1, size: [2, 2, 2]});
  assert.ok(second.levels.every(level => level.data.every(value => value === 213)), 'the sibling allocation remains untouched');
  f.renderer.copyTextureToTexture(a, b, box(0, 0, 0, 2, 2, 2), point(0, 0, 0), 1, 1);
  assert.equal(f.commands.at(-1).from.texture, first); assert.equal(f.commands.at(-1).to.texture, second);
  checkRegion(first, second, {sourceLevel: 1, destinationLevel: 1, size: [2, 2, 2]});
  source.levels[0].data.fill(213);
  f.renderer.copyTextureToTexture(b, target.texture, box(0, 0, 0, 2, 2, 2), point(1, 1, 1), 1, 0);
  assert.equal(f.commands.at(-1).from.texture, second); assert.equal(f.commands.at(-1).to.texture, source);
  checkRegion(second, source, {sourceLevel: 1, destinationOrigin: [1, 1, 1], size: [2, 2, 2]});
  assert.equal(f.commands.length, 3, 'copies reuse the independent allocations without GPU seeding');
  for (const texture of [a, b]) {
    assert.equal(texture.source, publicSource); assert.equal(texture.image, publicImage);
    assert.equal(texture.renderTarget, kind === 'cube' ? null : target); assert.equal(texture.isRenderTargetTexture, true);
    assert.equal(texture.mipmaps, mipmaps); assert.equal(texture.generateMipmaps, false);
    assert.equal(target.textures.includes(texture), false);
  }
  assert.equal(updates, 0); assert.equal(f.events.filter(event => event === 'upload').length, 0);
  await f.renderer.waitForGPU();
  target.dispose();
  assert.equal(sampledNative(f, a), first); assert.equal(sampledNative(f, b), second);
  assert.equal(source.destroyed, 1); assert.equal(first.destroyed, 0); assert.equal(second.destroyed, 0);
  const beforeReinitialize = f.textures.length;
  f.renderer.initRenderTarget(target);
  const recreated = pinnedTargetNative(f.renderer, target.texture);
  assert.equal(f.textures.length, beforeReinitialize + 1);
  assert.notEqual(recreated, source); assert.notEqual(recreated, first); assert.notEqual(recreated, second);
  assert.equal(f.renderer._targets.isDetachedColorTexture(target.texture), false);
  assert.equal(sampledNative(f, a), first); assert.equal(sampledNative(f, b), second);
  const allocated = f.textures.slice(); f.renderer.dispose();
  assert.ok(allocated.every(texture => texture.destroyed === 1), 'renderer disposal retires every independent image once');
});

for (const {kind, create, depths} of detachedTargetKinds)
test(`queued detached pinned ${kind} copies retain captured generations across a requested resize`, async t => {
  const f = await pinnedCopySetup(t), target = create(), source = target.texture.clone(), destination = target.texture.clone();
  t.after(() => { source.dispose(); destination.dispose(); target.dispose(); });
  let updates = 0;
  for (const texture of [source, destination]) {
    texture.mipmaps = new Array(kind === 'cube' ? 2 : 3); texture.onUpdate = () => updates++;
  }
  if (kind === 'cube') f.renderer.initRenderTarget(target);
  const sourceLease = f.inputs.captureBinding({texture: source, isSampledTexture: true});
  const destinationLease = f.inputs.captureBinding({texture: destination, isSampledTexture: true});
  const oldSource = f.inputs.withTexture(sourceLease, value => value), oldDestination = f.inputs.withTexture(destinationLease, value => value);
  pattern(oldSource, 41);
  const gate = deferred(), region = box(0, 0, 0, 1, 1, 1), position = point(1, 1, 1);
  f.renderer._enqueue({transfer: true, awaitSubmission: true, issue: () => gate.promise, resolve() {}, reject: assert.fail});
  f.renderer.copyTextureToTexture(source, destination, region, position, 1, 1);
  source.image = kind === 'cube' ? Array.from({length: 6}, () => ({width: 8, height: 8})) : {width: 8, height: 4, depth: 8};
  source.source.dataReady = false; source.needsUpdate = true; destination.needsUpdate = true;
  const nextSource = sampledNative(f, source), nextDestination = sampledNative(f, destination);
  assert.notEqual(nextSource, oldSource); assert.notEqual(nextDestination, oldDestination);
  assert.deepEqual(nextDestination.levels.map(level => [level.width, level.height, level.depth]),
    [0, 1, 2].map(level => [8 >> level, (kind === 'cube' ? 8 : 4) >> level,
      kind === 'cube' ? 6 : kind === 'volume' ? 8 >> level : 8]));
  assert.ok(nextDestination.levels.every(level => level.data.every(value => value === 213)), 'needsUpdate never seeds old target pixels');
  pattern(nextSource, 71);
  f.renderer.copyTextureToTexture(source, destination, box(1, 1, 1, 1, 1, 1), point(0, 0, 0), 1, 1);
  region.min.x = 999; position.z = 999;
  source.image = kind === 'cube' ? [{width: 1, height: 1}] : {width: 1, height: 1, depth: 1};
  if (kind === 'cube') {
    source.source = new Pinned.Source(source.image);
    assert.equal(source.renderTarget, null); assert.notEqual(source.source, target.texture.source);
    assert.equal(f.renderer._targets.isDetachedColorTexture(source), true, 'recognized clones keep ownership across unrequested Source replacement');
  }
  assert.equal(sampledNative(f, source), nextSource); assert.equal(sampledNative(f, destination), nextDestination);
  assert.equal(oldSource.destroyed, 0); assert.equal(oldDestination.destroyed, 0);
  gate.resolve(); await f.renderer.waitForGPU();
  assert.equal(f.commands.length, 2);
  assert.deepEqual(f.commands.map(command => [command.from.texture, command.to.texture]),
    [[oldSource, oldDestination], [nextSource, nextDestination]]);
  checkRegion(oldSource, oldDestination, {sourceLevel: 1, destinationLevel: 1, destinationOrigin: [1, 1, 1], size: [1, 1, 1]});
  checkRegion(nextSource, nextDestination, {sourceLevel: 1, destinationLevel: 1, sourceOrigin: [1, 1, 1], size: [1, 1, 1]});
  assert.deepEqual(oldDestination.levels.map(level => level.depth), depths);
  assert.equal(updates, 0); assert.equal(f.events.filter(event => event === 'upload').length, 0);
  f.inputs.release(sourceLease); f.inputs.release(destinationLease);
  assert.equal(oldSource.destroyed, 1); assert.equal(oldDestination.destroyed, 1);
  assert.equal(nextSource.destroyed, 0); assert.equal(nextDestination.destroyed, 0);
});

test('detached pinned volume allocation uses width and height for generated mip counts and accepts explicit lower-level copies', async t => {
  const f = await pinnedCopySetup(t), target = new Pinned.RenderTarget3D(2, 2, 8, {depthBuffer: false});
  const texture = target.texture.clone(), source = target.texture.clone(); texture.generateMipmaps = true;
  t.after(() => { texture.dispose(); source.dispose(); target.dispose(); });
  let updates = 0; texture.onUpdate = source.onUpdate = () => updates++;
  const native = sampledNative(f, texture);
  assert.deepEqual(native.levels.map(level => [level.width, level.height, level.depth]), [[2, 2, 8], [1, 1, 4]]);
  assert.ok(native.levels.every(level => level.data.every(value => value === 213)));
  const sourceNative = sampledNative(f, source); pattern(sourceNative, 31);
  assert.throws(() => f.renderer.copyTextureToTexture(source, texture), {code: 'THREE_COMPUTE_TEXTURE_COPY'});
  assert.equal(f.commands.length, 0);
  f.renderer.copyTextureToTexture(source, texture, box(1, 1, 2, 1, 1, 4), point(0, 0, 0), 0, 1);
  checkRegion(sourceNative, native, {sourceOrigin: [1, 1, 2], destinationLevel: 1, size: [1, 1, 4]});
  assert.equal(texture.generateMipmaps, true, 'a nonzero copy never rewrites the source generation policy');
  assert.equal(f.commands.length, 1); assert.equal(f.events.filter(event => event === 'upload').length, 0); assert.equal(updates, 0);
  await f.renderer.waitForGPU();
});

test('detached pinned cube target clones reject compressed faces before creating sampled allocations', async t => {
  const f = await pinnedCopySetup(t), target = new Pinned.CubeRenderTarget(4, {depthBuffer: false});
  f.renderer.initRenderTarget(target);
  const texture = target.texture.clone(), face = new Pinned.CompressedTexture([], 4, 4);
  texture.image = Array(6).fill(face);
  t.after(() => { texture.dispose(); face.dispose(); target.dispose(); });
  const allocated = f.textures.length;
  assert.equal(f.renderer._targets.isDetachedColorTexture(texture), true);
  assert.throws(() => sampledNative(f, texture), {code: 'THREE_TEXTURE_SOURCE'});
  assert.equal(f.textures.length, allocated); assert.equal(f.commands.length, 0);
  assert.equal(f.events.filter(event => event === 'upload').length, 0);
});

test('detached pinned volume allocation validates width against the native 3D limit', async t => {
  const f = await pinnedCopySetup(t), target = new Pinned.RenderTarget3D(4, 2, 2, {depthBuffer: false});
  f.device.limits.maxTextureDimension3D = 2;
  const texture = target.texture.clone(), allocated = f.textures.length;
  t.after(() => { texture.dispose(); target.dispose(); });
  assert.throws(() => sampledNative(f, texture), {code: 'THREE_TEXTURE_VALUE', message: 'THREE_TEXTURE_VALUE: Invalid image width'});
  assert.equal(f.textures.length, allocated); assert.equal(f.commands.length, 0);
});

test('detached pinned target clones own independent writable images without changing public source metadata', async t => {
  const f = await pinnedCopySetup(t), target = new Pinned.RenderTarget(2, 2, {depthBuffer: false});
  const a = target.texture.clone(), b = target.texture.clone();
  t.after(() => { a.dispose(); b.dispose(); target.dispose(); });
  let updates = 0; a.onUpdate = b.onUpdate = () => updates++;
  assert.equal(a.source, target.texture.source); assert.equal(b.source, a.source);
  f.renderer.initRenderTarget(target);
  const source = pinnedTargetNative(f.renderer, target.texture), first = sampledNative(f, a), second = sampledNative(f, b);
  assert.equal(new Set([source, first, second]).size, 3);
  assert.deepEqual([first, second].map(texture => texture.levels[0].data.length), [16, 16]);
  assert.equal(f.renderer._targets.isDetachedColorTexture(target.texture), false);
  assert.equal(f.renderer._targets.isDetachedColorTexture(a), true);
  source.levels[0].data.set(rgba([11, 12, 13, 14]));
  f.renderer.copyTextureToTexture(target.texture, a);
  assert.equal(f.commands.at(-1).from.texture, source); assert.equal(f.commands.at(-1).to.texture, first);
  assert.deepEqual(first.levels[0].data, rgba([11, 12, 13, 14]));
  assert.ok(second.levels[0].data.every(value => value === 213), 'the recording allocation sentinel in its sibling is untouched');
  f.renderer.copyTextureToTexture(a, b);
  assert.equal(f.commands.at(-1).from.texture, first); assert.equal(f.commands.at(-1).to.texture, second);
  source.levels[0].data.fill(91);
  f.renderer.copyTextureToTexture(b, target.texture);
  assert.equal(f.commands.at(-1).from.texture, second); assert.equal(f.commands.at(-1).to.texture, source);
  assert.deepEqual(source.levels[0].data, rgba([11, 12, 13, 14]));
  assert.equal(f.commands.length, 3, 'each copy reuses its independent allocation without seeding another image');
  assert.equal(updates, 0); assert.equal(f.events.filter(event => event === 'upload').length, 0);
  for (const texture of [a, b]) {
    assert.equal(texture.renderTarget, target); assert.equal(texture.isRenderTargetTexture, true);
    assert.equal(texture.source, target.texture.source); assert.equal(target.textures.includes(texture), false);
  }
  await f.renderer.waitForGPU();
});

for (const dataReady of [true, false])
test(`detached pinned target needsUpdate starts unseeded storage with dataReady=${dataReady}`, async t => {
  const f = await pinnedCopySetup(t), target = new Pinned.RenderTarget(2, 2, {depthBuffer: false});
  const texture = target.texture.clone(); texture.generateMipmaps = true; texture.minFilter = Pinned.NearestMipmapNearestFilter;
  t.after(() => { texture.dispose(); target.dispose(); });
  let updates = 0; texture.onUpdate = () => updates++;
  const old = f.inputs.captureBinding({texture, isSampledTexture: true}), first = f.inputs.withTexture(old, value => value);
  assert.equal(first.levels.length, 2); first.levels[0].data.fill(31); first.levels[1].data.fill(41);
  texture.source.dataReady = dataReady; texture.needsUpdate = true;
  const next = sampledNative(f, texture);
  assert.notEqual(next, first); assert.equal(next.levels.length, 2);
  assert.ok(next.levels.every(level => level.data.every(value => value === 213)), 'no older GPU mip or CPU image seeds the new generation');
  assert.ok(first.levels[0].data.every(value => value === 31)); assert.ok(first.levels[1].data.every(value => value === 41));
  assert.equal(first.destroyed, 0, 'the accepted old lease retains its own image');
  texture.image = {width: 4, height: 2}; texture.needsUpdate = true;
  const resized = sampledNative(f, texture);
  assert.notEqual(resized, next); assert.deepEqual([resized.levels[0].width, resized.levels[0].height], [4, 2]);
  assert.ok(resized.levels.every(level => level.data.every(value => value === 213)));
  assert.equal(f.commands.length, 0); assert.equal(f.events.filter(event => event === 'upload').length, 0); assert.equal(updates, 0);
  assert.equal(texture.renderTarget, target); assert.equal(texture.isRenderTargetTexture, true);
  f.inputs.release(old); await f.renderer.waitForGPU();
});

test('registered pinned PassNode histories remain target-owned while detached copies use independent storage', async t => {
  const f = await pinnedCopySetup(t), pass = new Pinned.PassNode(Pinned.PassNode.COLOR, new Pinned.Scene(), new Pinned.PerspectiveCamera(),
    {depthBuffer: false, type: Pinned.UnsignedByteType});
  pass.setSize(2, 2); pass.getTextureNode('output'); pass.getPreviousTextureNode('output');
  const current = pass.getTexture('output'), previous = pass.getPreviousTexture('output'), detached = current.clone();
  t.after(() => { detached.dispose(); pass.dispose(); });
  f.renderer._targets.registerNativePass(pass);
  const currentNative = pinnedTargetNative(f.renderer, current), previousNative = pinnedTargetNative(f.renderer, previous);
  assert.notEqual(currentNative, previousNative);
  currentNative.levels[0].data.fill(27); previousNative.levels[0].data.fill(43);
  for (const [texture, expected] of [[current, currentNative], [previous, previousNative]]) {
    assert.equal(f.renderer._targets.isDetachedColorTexture(texture), false);
    const lease = f.inputs.captureBinding({texture, isSampledTexture: true});
    f.inputs.withDispatch([lease], () => assert.equal(f.inputs.resolve(lease).texture, expected));
    assert.throws(() => f.inputs.copyShape(lease), {code: 'THREE_COMPUTE_TEXTURE_BINDING'});
    f.inputs.release(lease);
  }
  assert.equal(f.renderer._targets.isDetachedColorTexture(detached), true);
  f.renderer.copyTextureToTexture(previous, detached);
  assert.deepEqual(sampledNative(f, detached).levels[0].data, previousNative.levels[0].data);
  pass.toggleTexture('output'); f.renderer._targets.registerNativePass(pass);
  assert.equal(pass.renderTarget.texture, previous);
  assert.equal(f.renderer._targets.isDetachedColorTexture(current), false);
  assert.equal(pinnedTargetNative(f.renderer, current), currentNative);
  f.renderer.copyTextureToTexture(current, detached);
  assert.deepEqual(sampledNative(f, detached).levels[0].data, currentNative.levels[0].data);
  assert.equal(detached.renderTarget, pass.renderTarget); assert.equal(detached.isRenderTargetTexture, true);
  await f.renderer.waitForGPU();
});

for (const {kind, create} of [{kind: '2d', create: () => new Pinned.RenderTarget(2, 2, {depthBuffer: false})}, ...detachedTargetKinds])
for (const disposed of ['source', 'destination'])
test(`application disposal of a detached pinned ${kind} ${disposed} still cancels its queued ordinary copy`, async t => {
  const f = await pinnedCopySetup(t), target = create(), gate = deferred();
  const source = target.texture.clone(), destination = target.texture.clone();
  t.after(() => { source.dispose(); destination.dispose(); target.dispose(); });
  if (kind === 'cube') f.renderer.initRenderTarget(target);
  sampledNative(f, source).levels[0].data.fill(31);
  f.renderer._enqueue({transfer: true, awaitSubmission: true, issue: () => gate.promise, resolve() {}, reject: assert.fail});
  try {
    f.renderer.copyTextureToTexture(source, destination, box(0, 0, 0, 1, 1, 1), point(0, 0, 0));
    (disposed === 'source' ? source : destination).dispose();
  } finally { gate.resolve(); }
  while (f.renderer._drain) await f.renderer._drain;
  assert.equal(f.commands.length, 0);
  await assert.rejects(f.renderer.waitForGPU(), {code: 'THREE_COMPUTE_TEXTURE_STALE'});
});
