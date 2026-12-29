/** Native texture upload contracts against the pinned source helpers.
 * The existing byte recorder executes uploads, not shaders or browser copies.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.core.js';
import SourceTextureUtils from '../../upstream/three.js/src/renderers/webgpu/utils/WebGPUTextureUtils.js';
import {createGpuThreeTextures, inspectThreeTexture} from './three_textures.mjs';
import {createThreeComputeTextures} from './three_compute_textures.mjs';
import {device} from './tests/volume_texture_test_fixture.mjs';

const raw = value => new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
function nativePool(t, options = {}) {
  const gpu = device(), pool = createGpuThreeTextures(gpu, {three: T, nativeMedia: true, nativeCube: true, ...options});
  t.after(() => pool.dispose()); return {gpu, pool};
}
function source(texture, format = 'rgba8unorm') {
  const writes = [], copies = [], flips = [], samplers = [], records = new Map();
  const image = texture.image;
  records.set(texture, {texture: {}, textureDescriptorGPU: {format,
    size: {width: image.width, height: image.height, depthOrArrayLayers: image.depth ?? 1}}});
  const utils = new SourceTextureUtils({get(value) {
    if (!records.has(value)) records.set(value, {}); return records.get(value);
  }, device: {createSampler(desc) { const sampler = {...desc}; samplers.push(sampler); return sampler; }, queue: {
    writeTexture(destination, data, layout, size) {
      writes.push({level: destination.mipLevel, layer: destination.origin.z,
        layout: {...layout}, size: {...size}, bytes: raw(data).slice()});
    },
    copyExternalImageToTexture(input, output, size) {
      copies.push({input: {...input}, output: {...output}, size: {...size}});
    },
  }}});
  // Record the exact source flip boundary. GPU filtering is not simulated.
  utils._flipY = (texture, descriptor, layer) => flips.push(layer);
  return {writes, copies, flips, samplers,
    upload() { utils.updateTexture(texture, {image}); },
    sampler() { utils.updateSampler({texture, textureNode: {}}); return samplers.at(-1); }};
}

for (const kind of ['2d', 'array', 'volume']) for (const [Type, type, suffix] of [
  [Uint8Array, T.UnsignedByteType, '8unorm'], [Uint16Array, T.HalfFloatType, '16float'],
  [Float32Array, T.FloatType, '32float'],
]) test(`native ${kind} ${suffix} uploads use source tight rows and ignore data premultiplication`, t => {
  const {gpu, pool} = nativePool(t);
  for (const [channels, format, prefix] of [[1, T.RedFormat, 'r'], [2, T.RGFormat, 'rg'], [4, T.RGBAFormat, 'rgba']]) {
    const layers = kind === '2d' ? 1 : 3;
    const pixels = new Type(3 * 2 * layers * channels + 4).subarray(2, -2);
    pixels.set(Array.from({length: pixels.length}, (_, i) => i + 1));
    const texture = kind === '2d' ? new T.DataTexture(pixels, 3, 2, format, type)
      : new T[kind === 'array' ? 'DataArrayTexture' : 'Data3DTexture'](pixels, 3, 2, layers);
    Object.assign(texture, {format, type, unpackAlignment: 8, premultiplyAlpha: true}); texture.needsUpdate = true;
    const before = raw(pixels).slice(), oracle = source(texture, prefix + suffix); oracle.upload();
    pool.prepare([texture]);
    assert.deepEqual(pool.nativeTexture(texture).levels[0], before);
    assert.deepEqual(raw(pixels), before); assert.equal(texture.unpackAlignment, 8);
    assert.equal(texture.premultiplyAlpha, true);
    for (const write of oracle.writes) assert.equal(write.layout.bytesPerRow, 3 * channels * Type.BYTES_PER_ELEMENT);
    assert.equal(gpu.writes.at(-1).layout.bytesPerRow, oracle.writes[0].layout.bytesPerRow);
    assert.equal(pool.inspect(texture).alignment, 1);
  }
});

test('native ignored unpack and alpha metadata share an existing residency without another upload', t => {
  const {gpu, pool} = nativePool(t), texture = new T.DataTexture(new Uint8Array([1, 2, 3, 4, 5, 6]), 3, 2, T.RedFormat);
  texture.needsUpdate = true; pool.prepare([texture]); const allocation = pool.nativeTexture(texture);
  texture.unpackAlignment = 8; texture.premultiplyAlpha = true; pool.update([texture]);
  assert.equal(pool.nativeTexture(texture), allocation); assert.equal(gpu.writes.length, 1);
  assert.deepEqual([...allocation.levels[0]], [1, 2, 3, 4, 5, 6]);
});

test('native flipped array updates preserve selection order, unrequested layers and CPU bytes', t => {
  const {gpu, pool} = nativePool(t), pixels = Uint8Array.from({length: 18}, (_, i) => i + 1);
  const texture = new T.DataArrayTexture(pixels, 3, 2, 3);
  Object.assign(texture, {format: T.RedFormat, flipY: true, unpackAlignment: 8, premultiplyAlpha: true}); texture.needsUpdate = true;
  const oracle = source(texture, 'r8unorm'); oracle.upload(); pool.prepare([texture]);
  assert.deepEqual(oracle.flips, [0, 1, 2]);
  assert.deepEqual([...pool.nativeTexture(texture).levels[0]], [4,5,6,1,2,3,10,11,12,7,8,9,16,17,18,13,14,15]);
  const before = pool.nativeTexture(texture).levels[0].slice(); pixels.fill(41);
  texture.addLayerUpdate(2); texture.addLayerUpdate(0); texture.needsUpdate = true;
  const selected = source(texture, 'r8unorm'); selected.upload();
  assert.deepEqual(selected.writes.map(write => write.layer), [2, 0]);
  assert.deepEqual(selected.writes.map(write => write.layout.offset), [12, 0]);
  texture.addLayerUpdate(2); texture.addLayerUpdate(0); pool.update([texture]);
  assert.deepEqual(gpu.writes.slice(-2).map(write => write.dest.origin[2]), [2, 0]);
  assert.deepEqual(pool.nativeTexture(texture).levels[0].slice(6, 12), before.slice(6, 12));
  assert.ok(pixels.every(value => value === 41)); assert.equal(texture.layerUpdates.size, 0);
});

test('native partial array upload uses tight layer offsets without flipping', t => {
  const {gpu, pool} = nativePool(t), pixels = Uint8Array.from({length: 18}, (_, i) => i + 1);
  const texture = new T.DataArrayTexture(pixels, 3, 2, 3);
  texture.format = T.RedFormat; texture.unpackAlignment = 8; texture.addLayerUpdate(1); texture.needsUpdate = true;
  pool.prepare([texture]);
  assert.deepEqual([...pool.nativeTexture(texture).levels[0]], [0,0,0,0,0,0,7,8,9,10,11,12,0,0,0,0,0,0]);
  assert.deepEqual(gpu.writes[0].size, [3, 2, 1]); assert.equal(gpu.writes[0].layout.bytesPerRow, 3);
});

test('native row requests stay inert on volume and cube uploads', t => {
  const {pool} = nativePool(t);
  const bytes = () => Uint8Array.from({length: 16}, (_, i) => i + 1);
  const volume = new T.Data3DTexture(bytes(), 2, 1, 2);
  const cube = new T.CubeTexture(Array.from({length: 6}, () => new T.DataTexture(bytes(), 2, 2)));
  cube.generateMipmaps = false; cube.minFilter = T.NearestFilter;
  for (const texture of [volume, cube]) {
    texture.addUpdateRange(0, 4); texture.needsUpdate = true;
    const oracle = source(texture); oracle.upload();
    pool.prepare([texture]);
    const image = pool.nativeTexture(texture).levels[0];
    assert.equal(oracle.writes.length, texture === cube ? 6 : 2);
    for (const {layer, bytes, layout} of oracle.writes) {
      const stride = image.length / oracle.writes.length;
      assert.deepEqual(image.slice(layer * stride, (layer + 1) * stride), bytes.slice(layout.offset, layout.offset + stride));
    }
    assert.deepEqual(texture.updateRanges, [{start: 0, count: 4}]);
  }
});

for (const count of [2, 3]) test(`native authored ${count}-level data flips only the source base, with matching parity`, t => {
  const {gpu, pool} = nativePool(t), pixels = Uint8Array.from({length: 16}, (_, i) => i + 1);
  const texture = new T.DataTexture(pixels, 4, 4, T.RedFormat);
  texture.mipmaps = [texture.image, {width: 2, height: 2, data: new Uint8Array([21,22,23,24])},
    {width: 1, height: 1, data: new Uint8Array([31])}].slice(0, count);
  Object.assign(texture, {flipY: true, generateMipmaps: true, minFilter: T.LinearMipmapLinearFilter}); texture.needsUpdate = true;
  const oracle = source(texture, 'r8unorm'); oracle.upload(); pool.prepare([texture]);
  assert.equal(oracle.flips.length, count); assert.ok(oracle.flips.every(layer => layer === 0));
  const native = pool.nativeTexture(texture);
  assert.deepEqual([...native.levels[0]], count === 2 ? [...pixels] : [13,14,15,16,9,10,11,12,5,6,7,8,1,2,3,4]);
  assert.deepEqual([...native.levels[1]], [21,22,23,24]);
  assert.equal(gpu.passes.length, 0); assert.equal(texture.generateMipmaps, true);
  assert.equal(native.levels.length, count);
});

for (const minFilter of [T.NearestFilter, T.LinearFilter, T.NearestMipmapNearestFilter,
  T.NearestMipmapLinearFilter, T.LinearMipmapNearestFilter, T.LinearMipmapLinearFilter])
  test(`native sampler ${minFilter} matches source LOD and anisotropy on an incomplete chain`, t => {
    const {pool} = nativePool(t), texture = new T.DataTexture(new Uint8Array(4 * 4 * 4), 4, 4);
    texture.mipmaps = [texture.image, {width: 2, height: 2, data: new Uint8Array(16)}];
    Object.assign(texture, {minFilter, magFilter: T.LinearFilter, anisotropy: 8}); texture.needsUpdate = true;
    const expected = source(texture).sampler(); pool.prepare([texture]); const actual = pool.binding(texture).sampler;
    for (const field of ['minFilter', 'magFilter', 'mipmapFilter', 'lodMinClamp', 'lodMaxClamp', 'maxAnisotropy'])
      assert.equal(actual[field], expected[field], field);
  });

test('native compressed RGBA mips also ignore unpack padding and use the source sampler profile', t => {
  const {pool} = nativePool(t), texture = new T.CompressedTexture([
    {width: 1, height: 2, data: new Uint8Array([1,2,3,4,5,6,7,8])},
    {width: 1, height: 1, data: new Uint8Array([9,10,11,12])},
  ], 1, 2, T.RGBAFormat);
  Object.assign(texture, {unpackAlignment: 8, minFilter: T.NearestMipmapLinearFilter, anisotropy: 4}); texture.needsUpdate = true;
  pool.prepare([texture]); assert.deepEqual([...pool.nativeTexture(texture).levels[0]], [1,2,3,4,5,6,7,8]);
  assert.equal(pool.binding(texture).sampler.maxAnisotropy, 1); assert.equal(pool.binding(texture).sampler.lodMaxClamp, 32);
});

function bitmapHost(t) {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'ImageBitmap');
  class Bitmap { constructor() { this.width = this.height = 2; } close() { assert.fail('caller bitmap must remain open'); } }
  Object.defineProperty(globalThis, 'ImageBitmap', {value: Bitmap, configurable: true});
  t.after(() => { if (previous) Object.defineProperty(globalThis, 'ImageBitmap', previous); else delete globalThis.ImageBitmap; });
  return Bitmap;
}

test('native ImageBitmap copies preserve source orientation and alpha flags without owning the image', t => {
  const Bitmap = bitmapHost(t);
  const {gpu, pool} = nativePool(t), copies = [];
  gpu.queue.copyExternalImageToTexture = (input, output, size) => copies.push({input, output, size});
  for (const flipY of [false, true]) for (const premultiplyAlpha of [false, true]) {
    const bitmap = new Bitmap(), texture = new T.Texture(bitmap);
    Object.assign(texture, {flipY, premultiplyAlpha, generateMipmaps: false, minFilter: T.LinearFilter}); texture.needsUpdate = true;
    const oracle = source(texture); oracle.upload(); pool.prepare([texture]);
    const actual = copies.at(-1), expected = oracle.copies[0];
    assert.equal(actual.input.source, bitmap); assert.equal(actual.input.flipY, expected.input.flipY);
    assert.equal(actual.output.premultipliedAlpha, expected.output.premultipliedAlpha);
    assert.equal(texture.image, bitmap);
  }
});

for (const preload of [false, true])
test(`native ${preload ? 'initTexture' : 'scene'} bitmaps upload once per version without retaining a CPU snapshot`, t => {
  const Bitmap = bitmapHost(t), gpu = device(), copies = [];
  gpu.queue.copyExternalImageToTexture = ({source}) => copies.push(source);
  const owner = createThreeComputeTextures({storage: {}, maxSnapshotBytes: 1,
    poolFactory: options => createGpuThreeTextures(gpu, {three: T, nativeMedia: true, ...options})});
  t.after(() => owner.dispose());
  const bitmap = new Bitmap(), texture = new T.Texture(bitmap);
  Object.assign(texture, {generateMipmaps: false, minFilter: T.LinearFilter, needsUpdate: true});
  const binding = {texture, isSampledTexture: true};
  const read = () => {
    const lease = owner.captureBinding(binding, {preload, sceneRead: !preload});
    if (preload) owner.withDispatch([lease], () => owner.resolve(lease), {preload});
    return lease;
  };
  assert.throws(() => owner.captureBinding(binding), /maxSnapshotBytes/, 'queued compute still needs private pixels');
  const first = read();
  assert.equal(copies[0], bitmap, 'the queue copy precedes return to the application');
  bitmap.width = bitmap.height = 0; // ImageBitmap.close()
  const warm = read();
  assert.equal(owner.resolve(warm), owner.resolve(first));
  texture.image = new Bitmap();
  texture.needsUpdate = true;
  const next = read();
  assert.equal(copies.length, 2);
  assert.equal(copies[1], texture.image);
  assert.notEqual(owner.resolve(next), owner.resolve(first));
  assert.equal(owner.diagnostics.snapshotBytes, 0);
  for (const lease of [first, warm, next]) owner.release(lease);
  texture.dispose();
});

test('warm draws leave the texture pool alone and a late rejected upload restores the previous version', t => {
  const {pool} = nativePool(t);
  let sweeps = 0;
  const counted = Object.create(pool, {retain: {value(textures) { sweeps++; return pool.retain(textures); }}});
  const owner = createThreeComputeTextures({storage: {}, poolFactory: () => counted});
  t.after(() => owner.dispose());
  const texture = new T.DataTexture(new Uint8Array(16).fill(11), 2, 2);
  texture.needsUpdate = true;
  const capture = () => owner.captureBinding({texture, isSampledTexture: true});
  const first = owner.captureDispatch(capture), initial = owner.resolve(first);
  const before = sweeps;
  for (let i = 0; i < 3; i++) owner.captureDispatch(() => {
    const warm = capture();
    assert.equal(owner.resolve(warm), initial);
    owner.release(warm);
  });
  assert.equal(sweeps, before);
  assert.throws(() => owner.captureDispatch(() => {
    const warm = capture();
    texture.image.data.fill(33); texture.needsUpdate = true;
    const changed = capture();
    owner.release(warm); owner.release(changed);
    throw new Error('later draw failed');
  }), /later draw failed/);
  assert.equal(owner.resolve(first).texture.levels[0][0], 11);
  assert.equal(owner.diagnostics.snapshotBytes, 16);
  texture.image.data.fill(55);
  const retry = owner.captureDispatch(capture);
  assert.equal(owner.resolve(retry).texture.levels[0][0], 55);
  owner.release(first); owner.release(retry); texture.dispose();
  assert.equal(owner.diagnostics.snapshotBytes, 0);
});

test('successive native data uploads keep the view only after the last previous reader retires', t => {
  const {gpu, pool} = nativePool(t);
  const owner = createThreeComputeTextures({storage: {}, poolFactory: () => pool}); t.after(() => owner.dispose());
  const texture = new T.DataTexture(new Uint16Array(16), 4, 1, T.RGBAFormat, T.HalfFloatType);
  const calls = [], capture = () => owner.captureBinding({texture, isSampledTexture: true}, {sceneRead: true});
  function update(value) {
    texture.image.data.fill(value); texture.needsUpdate = true;
    texture.onUpdate = () => calls.push(value);
    return capture();
  }
  const first = update(1), view = owner.resolve(first);
  const second = owner.captureDispatch(() => {
    const next = update(2);
    owner.release(first);
    return next;
  });
  texture.image.data.fill(55);
  assert.equal(owner.resolve(second), view);
  assert.equal(new Uint16Array(view.texture.levels[0].buffer)[0], 2);
  assert.deepEqual(calls, [1, 2]);
  const third = update(3), nextView = owner.resolve(third);
  assert.notEqual(nextView, view, 'a queued reader still owns the earlier view');
  assert.equal(new Uint16Array(owner.resolve(second).texture.levels[0].buffer)[0], 2);
  owner.release(second); owner.release(third);
  assert.throws(() => owner.captureDispatch(() => {
    owner.release(update(4)); throw new Error('reject this capture');
  }), /reject this capture/);
  assert.equal(new Uint16Array(nextView.texture.levels[0].buffer)[0], 3);
  const fifth = update(5);
  assert.equal(owner.resolve(fifth), nextView);
  assert.deepEqual(calls, [1, 2, 3, 5]);
  assert.equal(gpu.writes.length, 4);
  owner.release(fifth); texture.dispose();
  assert.equal(owner.diagnostics.snapshotBytes, 0);
});

test('an alias, a changed sampler and disposal each keep native data updates off the old allocation', t => {
  const {pool} = nativePool(t);
  const owner = createThreeComputeTextures({storage: {}, poolFactory: () => pool}); t.after(() => owner.dispose());
  const a = new T.DataTexture(new Uint8Array(16).fill(1), 2, 2);
  a.needsUpdate = true;
  const b = a.clone();
  const view = texture => {
    const lease = owner.captureBinding({texture, isSampledTexture: true});
    try { return owner.resolve(lease); } finally { owner.release(lease); }
  };
  const original = view(a);
  assert.equal(view(b), original);
  a.image.data.fill(2); a.needsUpdate = true;
  const changed = view(a);
  assert.notEqual(changed, original);
  assert.equal(view(b).texture.levels[0][0], 1);
  assert.equal(changed.texture.levels[0][0], 2);
  a.wrapS = T.RepeatWrapping; a.needsUpdate = true;
  const wrapped = view(a);
  assert.notEqual(wrapped, changed);
  a.dispose(); a.needsUpdate = true;
  assert.notEqual(view(a), wrapped);
  assert.ok(wrapped.texture.destroyed);
});

test('identical native clones share frozen bytes but own upload callbacks and later refreshes', t => {
  const {gpu, pool} = nativePool(t);
  const owner = createThreeComputeTextures({storage: {}, poolFactory: () => pool}); t.after(() => owner.dispose());
  const a = new T.Data3DTexture(new Uint8Array(8).fill(11), 1, 1, 2); a.needsUpdate = true;
  const b = a.clone(), calls = [], failure = new Error('upload callback');
  a.onUpdate = () => calls.push('a');
  b.onUpdate = () => { calls.push('b'); throw failure; };
  const capture = texture => owner.captureBinding({texture, isSampledTexture: true});
  const first = capture(a), alias = capture(b);
  const original = owner.resolve(first);
  assert.throws(() => owner.captureDispatch(() => owner.resolve(alias)), error => error === failure);
  assert.equal(owner.resolve(alias).texture, original.texture);
  assert.deepEqual(calls, ['a', 'b']); assert.equal(gpu.writes.length, 1);
  assert.equal(owner.diagnostics.snapshotBytes, 8);
  b.onUpdate = null; b.image.data.fill(33); b.needsUpdate = true;
  const update = capture(b);
  assert.equal(owner.captureShared(first), null);
  const refreshed = owner.captureShared(alias);
  assert.equal(owner.resolve(refreshed), owner.resolve(update));
  assert.equal(owner.resolve(refreshed).texture.levels[0][0], 33);
  assert.equal(owner.resolve(first).texture.levels[0][0], 11);
  for (const use of [first, alias, update, refreshed]) owner.release(use);
  a.dispose(); b.dispose(); assert.equal(owner.diagnostics.snapshotBytes, 0);
});

test('native clones check every authored mip before sharing an immutable upload', t => {
  const {pool} = nativePool(t);
  const owner = createThreeComputeTextures({storage: {}, poolFactory: () => pool}); t.after(() => owner.dispose());
  const a = new T.DataTexture(new Uint8Array(16).fill(11), 2, 2);
  a.mipmaps = [a.image, {width: 1, height: 1, data: new Uint8Array(8).fill(22).subarray(3, 7)}];
  a.needsUpdate = true;
  const b = a.clone(), first = owner.captureBinding({texture: a, isSampledTexture: true});
  b.mipmaps[1].data[3] = 33;
  const second = owner.captureBinding({texture: b, isSampledTexture: true});
  b.mipmaps[1].data.fill(99);
  assert.deepEqual([...owner.resolve(first).texture.levels[1]], [22, 22, 22, 22]);
  assert.deepEqual([...owner.resolve(second).texture.levels[1]], [22, 22, 22, 33]);
  owner.release(first); owner.release(second);
});

test('new native sampler bindings see live controls without uploading unrequested pixels', t => {
  const {gpu, pool} = nativePool(t);
  const owner = createThreeComputeTextures({storage: {}, poolFactory: () => pool}); t.after(() => owner.dispose());
  const texture = new T.DataTexture(new Uint8Array(4).fill(11), 1, 1);
  texture.needsUpdate = true;
  const resolve = binding => {
    const lease = owner.captureBinding({texture, ...binding});
    try { return owner.resolve(lease); } finally { owner.release(lease); }
  };
  const sampler = samplerIdentity => resolve({isSampler: true, samplerIdentity});
  const id = {}, first = sampler(id), pixels = resolve({isSampledTexture: true});
  texture.wrapS = T.RepeatWrapping;
  texture.image.data.fill(55);
  assert.equal(sampler(id), first);
  assert.equal(sampler({}).addressModeU, 'repeat');
  assert.equal(resolve({isSampledTexture: true}), pixels);
  assert.equal(gpu.writes.length, 1);
  assert.deepEqual([...pixels.texture.levels[0]], [11, 11, 11, 11]);
  texture.dispose();
  assert.equal(sampler(id).addressModeU, 'repeat');
  assert.deepEqual([...resolve({isSampledTexture: true}).texture.levels[0]], [55, 55, 55, 55]);
});

function captureSampler(owner, binding) {
  const lease = owner.captureBinding(binding);
  owner.captureSamplerGroups([binding], [{lease}]);
  return lease;
}

for (const grouped of [false, true]) test(`rejected sampler capture cannot publish a selection (single map: ${grouped})`, t => {
  const {gpu, pool} = nativePool(t);
  const owner = createThreeComputeTextures({storage: {}, poolFactory: () => pool}); t.after(() => owner.dispose());
  const texture = new T.DataTexture(new Uint8Array(4).fill(11), 1, 1);
  texture.needsUpdate = true;
  const initial = owner.captureBinding({texture, isSampledTexture: true});
  owner.resolve(initial); owner.release(initial);
  const binding = {texture, isSampler: true, samplerIdentity: {}, samplerGroup: grouped ? [0] : null}, sentinel = new Error('reject');
  assert.throws(() => owner.captureDispatch(() => {
    const attempt = captureSampler(owner, binding); owner.release(attempt);
    throw sentinel;
  }), error => error === sentinel);
  texture.wrapS = T.RepeatWrapping;
  const retry = owner.captureDispatch(() => captureSampler(owner, binding));
  assert.equal(owner.resolve(retry).addressModeU, 'repeat'); owner.release(retry);
  texture.wrapS = T.ClampToEdgeWrapping;
  const accepted = captureSampler(owner, binding);
  assert.equal(owner.resolve(accepted).addressModeU, 'repeat'); owner.release(accepted);
  assert.equal(gpu.writes.length, 1);
});

test('rejecting a two-map exchange cannot cache either sampler for the next draw', t => {
  const {pool} = nativePool(t);
  const owner = createThreeComputeTextures({storage: {}, poolFactory: () => pool}); t.after(() => owner.dispose());
  const a = new T.DataTexture(new Uint8Array(4), 1, 1);
  a.needsUpdate = true;
  const b = a.clone(), samplerGroup = [0, 1], ids = [{}, {}];
  const capture = (textures, reject = false) => owner.captureDispatch(() => {
    const bindings = textures.map((texture, i) => ({texture, isSampler: true, samplerIdentity: ids[i], samplerGroup}));
    const captured = bindings.map(binding => ({lease: owner.captureBinding(binding)}));
    try {
      owner.captureSamplerGroups(bindings, captured);
      if (reject) throw new Error('reject exchange');
      return captured.map(({lease}) => owner.resolve(lease).addressModeU);
    } finally { for (const {lease} of captured) owner.release(lease); }
  });
  assert.deepEqual(capture([a, b]), ['clamp-to-edge', 'clamp-to-edge']);
  a.wrapS = T.RepeatWrapping;
  assert.throws(() => capture([b, a], true), /reject exchange/);
  a.wrapS = T.MirroredRepeatWrapping; b.wrapS = T.RepeatWrapping;
  assert.deepEqual(capture([b, a]), ['repeat', 'mirror-repeat']);
  assert.deepEqual(capture([a, b]), ['clamp-to-edge', 'clamp-to-edge']);
});

test('disposal clears previously visited bind groups without invalidating independent samplers', t => {
  const {pool} = nativePool(t);
  const owner = createThreeComputeTextures({storage: {}, poolFactory: () => pool}); t.after(() => owner.dispose());
  const first = new T.DataTexture(new Uint8Array(4), 1, 1);
  first.needsUpdate = true;
  const second = first.clone(), third = first.clone();
  const shared = {samplerGroup: [0], samplerIdentity: {}}, independent = {samplerGroup: [0], samplerIdentity: {}};
  const mode = (texture, binding) => {
    const lease = captureSampler(owner, {texture, isSampler: true, ...binding});
    try { return owner.resolve(lease).addressModeU; } finally { owner.release(lease); }
  };
  for (const id of [shared, independent]) assert.equal(mode(first, id), 'clamp-to-edge');
  mode(second, shared); mode(third, shared); mode(third, independent);
  second.dispose();
  first.wrapS = T.RepeatWrapping;
  assert.equal(mode(first, shared), 'repeat');
  assert.equal(mode(first, independent), 'clamp-to-edge');
  first.dispose();
  assert.equal(mode(first, independent), 'repeat');
  first.wrapS = T.ClampToEdgeWrapping;
  assert.equal(mode(first, independent), 'repeat');
  first.needsUpdate = true;
  assert.equal(mode(first, independent), 'repeat', 'reuse after dispose resets the sampler version like an exchange');
});

test('queued native sampled captures retain tight bytes, version history and selected array layers', t => {
  const {gpu, pool} = nativePool(t);
  const owner = createThreeComputeTextures({storage: {}, poolFactory: () => pool}); t.after(() => owner.dispose());
  const texture = new T.DataArrayTexture(Uint8Array.from({length: 12}, (_, i) => i + 1), 3, 2, 2);
  Object.assign(texture, {format: T.RedFormat, flipY: true, unpackAlignment: 8, premultiplyAlpha: true}); texture.needsUpdate = true;
  const binding = {texture, isSampledTexture: true}, first = owner.captureBinding(binding);
  const firstView = owner.resolve(first), before = firstView.texture.levels[0].slice();
  texture.wrapT = T.RepeatWrapping;
  texture.image.data.fill(67); texture.addLayerUpdate(1); texture.needsUpdate = true;
  const second = owner.captureBinding(binding); texture.image.data.fill(99);
  const secondView = owner.resolve(second);
  assert.deepEqual(firstView.texture.levels[0], before);
  assert.deepEqual(secondView.texture.levels[0].slice(0, 6), before.slice(0, 6));
  assert.deepEqual([...secondView.texture.levels[0].slice(6)], Array(6).fill(67));
  assert.equal(texture.layerUpdates.size, 0); assert.ok(gpu.writes.length >= 3);
  owner.release(first); owner.release(second);
  assert.equal(owner.diagnostics.snapshotBytes, 12, 'the latest accepted version seeds later partial updates');
  owner.dispose(); assert.equal(owner.diagnostics.snapshotBytes, 0);
});

test('native invalid source flips and existing WebGL upload boundaries remain explicit', t => {
  const {gpu, pool} = nativePool(t), volume = new T.Data3DTexture(new Uint8Array(8), 2, 2, 2);
  volume.format = T.RedFormat; volume.flipY = true; volume.needsUpdate = true;
  assert.throws(() => pool.prepare([volume]), {code: 'THREE_TEXTURE_FORMAT'}); assert.equal(gpu.textures.length, 0);
  const legacy = new T.DataTexture(new Uint8Array([1,0,0,0,2]), 1, 2, T.RedFormat);
  legacy.unpackAlignment = 4; legacy.needsUpdate = true;
  assert.equal(inspectThreeTexture(legacy, T).alignment, 4);
  legacy.premultiplyAlpha = true;
  assert.throws(() => inspectThreeTexture(legacy, T), {code: 'THREE_TEXTURE_FORMAT'});
});
