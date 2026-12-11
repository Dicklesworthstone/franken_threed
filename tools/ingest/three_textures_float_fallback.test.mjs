/** Native float32 admission with actual r186 textures and the existing byte
 * recorder. Recorded uploads do not execute sampling shaders.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.core.js';
import {createGpuThreeTextures, inspectThreeTexture} from './three_textures.mjs';
import {createThreeComputeTextures} from './three_compute_textures.mjs';
import {device} from './tests/volume_texture_test_fixture.mjs';

const kinds = ['2d', 'array', 'volume'];
const raw = value => new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
const view = kind => kind === '2d' ? '2d' : kind === 'array' ? '2d-array' : '3d';
const controls = texture => ({
  magFilter: texture.magFilter, minFilter: texture.minFilter, flipY: texture.flipY,
  generateMipmaps: texture.generateMipmaps, unpackAlignment: texture.unpackAlignment,
  premultiplyAlpha: texture.premultiplyAlpha, anisotropy: texture.anisotropy,
});

function floatTexture(kind = '2d', channels = 1, {width = 3, height = 2, linear = true} = {}) {
  const layers = kind === '2d' ? 1 : 3;
  const pixels = new Float32Array(width * height * layers * channels + 4).subarray(2, -2);
  const bits = new Uint32Array(pixels.buffer, pixels.byteOffset, pixels.length);
  // Preserve offsets, signed zero, a NaN payload, infinities and finite values.
  const patterns = [0x80000000, 0x7fc12345, 0x7f800000, 0xff800000, 0x3f100000, 0xbf100000];
  for (let i = 0; i < bits.length; i++) bits[i] = patterns[i % 6] + (i % 6 >= 4 ? i : 0);
  const format = channels === 1 ? T.RedFormat : channels === 2 ? T.RGFormat : T.RGBAFormat;
  const texture = kind === '2d' ? new T.DataTexture(pixels, width, height, format, T.FloatType)
    : new T[kind === 'array' ? 'DataArrayTexture' : 'Data3DTexture'](pixels, width, height, layers);
  Object.assign(texture, {format, type: T.FloatType, unpackAlignment: 8, premultiplyAlpha: true,
    flipY: false, generateMipmaps: false, magFilter: linear ? T.LinearFilter : T.NearestFilter,
    minFilter: linear ? T.LinearFilter : T.NearestFilter});
  texture.needsUpdate = true;
  return {texture, pixels, layers};
}

function poolFor(t, {nativeMedia = true, features = []} = {}) {
  const gpu = device({features});
  const pool = createGpuThreeTextures(gpu, {three: T, nativeMedia, nativeCube: true});
  t.after(() => pool.dispose());
  return {gpu, pool};
}

for (const kind of kinds) for (const channels of [1, 2, 4])
  test('native ' + kind + ' ' + channels + 'ch f32 linear uploads preserve bytes and controls', t => {
    const {texture, pixels, layers} = floatTexture(kind, channels);
    const bytes = raw(pixels).slice(), before = controls(texture), {gpu, pool} = poolFor(t);
    pool.prepare([texture]);
    const description = pool.inspect(texture), binding = pool.binding(texture);
    assert.deepEqual(pool.nativeTexture(texture).levels[0], bytes);
    assert.deepEqual(raw(pixels), bytes);
    assert.deepEqual(controls(texture), before);
    assert.deepEqual([description.width, description.height, description.layers, description.bytes],
      [3, 2, layers, bytes.length]);
    assert.equal(description.alignment, 1);
    assert.equal(description.format, (channels === 1 ? 'r' : channels === 2 ? 'rg' : 'rgba') + '32float');
    assert.equal(description.viewDimension, view(kind));
    assert.equal(description.sampleType, 'unfilterable-float');
    assert.equal(binding.sampleType, 'unfilterable-float');
    assert.equal(binding.filtering, false);
    assert.equal(description.sampler.magFilter, 'linear');
    assert.equal(description.sampler.minFilter, 'linear');
    assert.deepEqual(binding.samplerDescriptor, description.sampler);
    assert.equal(gpu.writes.length, 1);
    assert.equal(gpu.writes[0].layout.bytesPerRow, 3 * channels * 4);
    assert.equal(gpu.writes[0].layout.rowsPerImage, kind === '2d' ? undefined : 2);
    assert.equal(gpu.passes.length, 0);
  });

for (const kind of kinds) test('WebGL ' + kind + ' f32 linear still requires the device feature', () => {
  const {texture} = floatTexture(kind);
  texture.premultiplyAlpha = false; texture.unpackAlignment = 1;
  assert.throws(() => inspectThreeTexture(texture, T, {nativeMedia: false}),
    {code: 'THREE_TEXTURE_SAMPLER'});
});

for (const kind of kinds) test('native ' + kind + ' generated f32 mips still require the device feature', () => {
  const {texture} = floatTexture(kind, 1, {width: 4, height: 4});
  texture.generateMipmaps = true;
  assert.throws(() => inspectThreeTexture(texture, T, {nativeMedia: true}),
    {code: 'THREE_TEXTURE_MIPS'});
});

for (const kind of ['array', 'volume']) test('native ' + kind + ' f32 flipY stays unsupported', () => {
  const {texture} = floatTexture(kind, 1, {linear: false});
  texture.flipY = true;
  assert.throws(() => inspectThreeTexture(texture, T, {nativeMedia: true}),
    {code: 'THREE_TEXTURE_FORMAT'});
});

test('native f32 cube linear sampling still requires the device feature', () => {
  const faces = Array.from({length: 6}, () => floatTexture('2d', 4, {width: 2, height: 2}).texture);
  const texture = new T.CubeTexture(faces);
  Object.assign(texture, {type: T.FloatType, format: T.RGBAFormat, generateMipmaps: false,
    magFilter: T.LinearFilter, minFilter: T.LinearFilter});
  texture.needsUpdate = true;
  assert.throws(() => inspectThreeTexture(texture, T, {nativeMedia: true, nativeCube: true}),
    {code: 'THREE_TEXTURE_SAMPLER'});
});

for (const nativeMedia of [false, true]) for (const kind of kinds)
  test((nativeMedia ? 'native ' : 'WebGL ') + kind + ' feature-present f32 keeps filterable uploads', t => {
    const {texture, pixels, layers} = floatTexture(kind, 2);
    texture.unpackAlignment = 1; texture.premultiplyAlpha = false;
    const bytes = raw(pixels).slice(), before = controls(texture);
    const {gpu, pool} = poolFor(t, {nativeMedia, features: ['float32-filterable']});
    pool.prepare([texture]);
    const description = pool.inspect(texture), binding = pool.binding(texture);
    assert.deepEqual(pool.nativeTexture(texture).levels[0], bytes);
    assert.deepEqual(raw(pixels), bytes);
    assert.deepEqual(controls(texture), before);
    assert.deepEqual([description.width, description.height, description.layers, description.bytes],
      [3, 2, layers, bytes.length]);
    assert.equal(description.format, 'rg32float');
    assert.equal(description.viewDimension, view(kind));
    assert.equal(description.sampleType, 'float');
    assert.equal(binding.sampleType, 'float');
    assert.equal(binding.filtering, true);
    assert.equal(description.sampler.magFilter, 'linear');
    assert.equal(description.sampler.minFilter, 'linear');
    assert.deepEqual(binding.samplerDescriptor, description.sampler);
    assert.equal(gpu.writes.length, 1);
    assert.equal(gpu.writes[0].layout.bytesPerRow, 24);
    assert.equal(gpu.writes[0].layout.rowsPerImage, kind === '2d' ? undefined : 2);
    assert.equal(gpu.passes.length, 0);
  });

test('native authored f32 mip chain preserves trilinear controls and every level', t => {
  const {texture} = floatTexture('2d', 1, {width: 4, height: 2});
  texture.minFilter = T.LinearMipmapLinearFilter;
  texture.mipmaps = [
    {data: Float32Array.from({length: 8}, (_, i) => i + 0.125), width: 4, height: 2},
    {data: new Float32Array([11.25, -0]), width: 2, height: 1},
    {data: new Float32Array([22.5]), width: 1, height: 1},
  ];
  texture.needsUpdate = true;
  const before = controls(texture), {gpu, pool} = poolFor(t);
  pool.prepare([texture]);
  const description = pool.inspect(texture), resident = pool.nativeTexture(texture);
  assert.equal(description.levels, 3);
  assert.equal(description.sampleType, 'unfilterable-float');
  assert.equal(description.sampler.magFilter, 'linear');
  assert.equal(description.sampler.minFilter, 'linear');
  assert.equal(description.sampler.mipmapFilter, 'linear');
  assert.deepEqual(controls(texture), before);
  for (let level = 0; level < 3; level++)
    assert.deepEqual(resident.levels[level], raw(texture.mipmaps[level].data));
  assert.equal(gpu.writes.length, 3);
  assert.deepEqual(gpu.writes.map(write => write.layout.bytesPerRow), [16, 8, 4]);
  assert.equal(gpu.passes.length, 0);
});

function inputsFor(t, options) {
  const {gpu, pool} = poolFor(t, options);
  const inputs = createThreeComputeTextures({storage: {}, poolFactory: () => pool});
  t.after(() => inputs.dispose());
  return {gpu, pool, inputs};
}

for (const kind of kinds) test('native ' + kind + ' f32 load binding needs no hardware filtering sampler', t => {
  const {texture} = floatTexture(kind), {inputs} = inputsFor(t);
  // r186 SampledTexture also advertises isSampler.
  assert.deepEqual(inputs.layoutOf({texture, isSampler: true, isSampledTexture: true}),
    {texture: {sampleType: 'unfilterable-float', viewDimension: view(kind), multisampled: false}});
});

test('native f32 linear sampler rejection cannot retain failed capture versions', t => {
  const {texture} = floatTexture(), {gpu, inputs} = inputsFor(t);
  const binding = {texture, isSampler: true};
  assert.throws(() => inputs.layoutOf(binding), {code: 'THREE_COMPUTE_TEXTURE_SAMPLER'});
  for (let version = 0; version < 3; version++) {
    assert.throws(() => inputs.captureBinding(binding), {code: 'THREE_COMPUTE_TEXTURE_SAMPLER'});
    assert.deepEqual(inputs.diagnostics, {textures: 0, versions: 0, snapshotBytes: 0});
    texture.needsUpdate = true;
  }
  assert.equal(gpu.writes.length, 0);
});

test('native f32 nearest sampler binding stays non-filtering', t => {
  const {texture} = floatTexture('2d', 1, {linear: false}), {inputs} = inputsFor(t);
  assert.deepEqual(inputs.layoutOf({texture, isSampler: true}), {sampler: {type: 'non-filtering'}});
});

test('native feature-present f32 linear sampler binding stays filtering', t => {
  const {texture} = floatTexture(), {inputs} = inputsFor(t, {features: ['float32-filterable']});
  assert.deepEqual(inputs.layoutOf({texture, isSampler: true}), {sampler: {type: 'filtering'}});
});

test('queued native f32 load bindings retain two immutable upload payloads', t => {
  const {texture, pixels} = floatTexture('array'), {inputs} = inputsFor(t);
  const binding = {texture, isSampler: true, isSampledTexture: true};
  const firstBytes = raw(pixels).slice(), first = inputs.captureBinding(binding);
  pixels.fill(7.5); texture.needsUpdate = true;
  const secondBytes = raw(pixels).slice(), second = inputs.captureBinding(binding);
  pixels.fill(99);
  const unrequestedBytes = raw(pixels).slice();
  try {
    const firstView = inputs.resolve(first), secondView = inputs.resolve(second);
    assert.notEqual(firstView.texture, secondView.texture);
    assert.deepEqual(firstView.texture.levels[0], firstBytes);
    assert.deepEqual(secondView.texture.levels[0], secondBytes);
    assert.deepEqual(raw(pixels), unrequestedBytes);
  } finally {
    inputs.release(first); inputs.release(second);
  }
});
