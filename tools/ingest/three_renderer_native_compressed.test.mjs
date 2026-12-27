/** Compressed source textures through native graphics and the shared upload owner.
 * The recording device checks source WGSL, bindings and captured mip histories;
 * it does not execute WGSL or establish browser pixel parity.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import SourceSampler from '../../upstream/three.js/src/renderers/common/nodes/NodeSampler.js';
import {KTX2Loader} from '../../upstream/three.js/examples/jsm/loaders/KTX2Loader.js';
import {DisplayP3ColorSpace, DisplayP3ColorSpaceImpl, LinearDisplayP3ColorSpace,
  LinearDisplayP3ColorSpaceImpl, LinearRec2020ColorSpace, LinearRec2020ColorSpaceImpl,
  ExtendedSRGBColorSpace, ExtendedSRGBColorSpaceImpl} from '../../upstream/three.js/examples/jsm/math/ColorSpaces.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {inspectThreeTexture} from './three_textures.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const N = T.TSL, Renderer = createWebGPURendererClass(T);
function fixture(t, features = ['texture-compression-bc']) {
  const device = geometryDevice(), textures = [], writes = [], captures = [];
  device.features = new Set(features);
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = desc => {
    const value = {dimension: '2d', sampleCount: 1, ...desc,
      width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1],
      depthOrArrayLayers: desc.size.depthOrArrayLayers ?? desc.size[2] ?? 1,
      createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }};
    textures.push(value); return value;
  };
  device.createSampler = desc => ({...desc});
  device.queue.writeTexture = (destination, data, layout, size) => writes.push({destination,
    bytes: new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength).slice(),
    layout: {...layout}, size: [...size]});
  let configured;
  const canvas = {width: 32, height: 32, style: {}, getContext: () => ({
    configure(value) { configured = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [32, 32], format: configured.format, usage: 16}); },
  })};
  const renderer = new Renderer({canvas, device}); renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const material = new T.MeshBasicNodeMaterial(), object = new T.Mesh(new T.PlaneGeometry(), material);
  object.frustumCulled = false;
  const scene = new T.Scene(); scene.add(object);
  const camera = new T.PerspectiveCamera(50, 1, .1, 20); camera.position.z = 4;
  const capture = renderer._captureNodeFrame;
  renderer._captureNodeFrame = function(request) {
    const value = capture.call(this, request); if (value) captures.push(value); return value;
  };
  t.after(() => { renderer.dispose(); object.geometry.dispose(); material.dispose(); });
  return {renderer, device, material, object, scene, camera, textures, writes, captures};
}
function compressed(t, {kind = '2d', width = 8, height = 8, layers = 3, levels = 3,
  format = T.RGBA_S3TC_DXT1_Format, type = T.UnsignedByteType, blockWidth = 4, blockHeight = 4,
  blockBytes = 8, colorSpace = T.NoColorSpace} = {}) {
  const chain = face => Array.from({length: levels}, (_, level) => {
    const w = Math.max(1, width >> level), h = Math.max(1, height >> level);
    const length = Math.ceil(w / blockWidth) * Math.ceil(h / blockHeight) * blockBytes * (kind === 'array' ? layers : 1);
    const data = new Uint8Array(length + 8).subarray(4, length + 4); data.fill(10 + face + level);
    return {width: w, height: h, data};
  });
  const value = kind === 'cube'
    ? new T.CompressedCubeTexture(Array.from({length: 6}, (_, face) => ({width, height, mipmaps: chain(face)})), format, type)
    : kind === 'array' ? new T.CompressedArrayTexture(chain(0), width, height, layers, format, type)
      : new T.CompressedTexture(chain(0), width, height, format, type);
  value.colorSpace = colorSpace; value.needsUpdate = true; t.after(() => value.dispose()); return value;
}
const rawBytes = data => new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
function blockView(data, Kind) {
  const offset = Kind === DataView ? 3 : Kind.BYTES_PER_ELEMENT * 3;
  const buffer = new ArrayBuffer(offset + data.byteLength + 8); new Uint8Array(buffer).fill(239);
  new Uint8Array(buffer, offset, data.byteLength).set(rawBytes(data));
  return Kind === DataView ? new DataView(buffer, offset, data.byteLength)
    : new Kind(buffer, offset, data.byteLength / Kind.BYTES_PER_ELEMENT);
}
function hdrLoaderOutput(t, kind) {
  // Synthetic transcode bytes, but the real retained loader constructs all
  // public textures. Its UASTC_HDR -> BC6H worker uses Uint16Array/HalfFloatType.
  const width = 8, height = 8;
  const faces = Array.from({length: kind === 'cube' ? 6 : 1}, (_, face) => ({width, height,
    mipmaps: Array.from({length: 3}, (_, level) => {
      const w = width >> level, h = height >> level;
      const bytes = new Uint8Array(Math.ceil(w / 4) * Math.ceil(h / 4) * 16).fill(10 + face + level);
      return {width: w, height: h, data: blockView(bytes, Uint16Array)};
    })}));
  const texture = new KTX2Loader()._createTextureFrom({type: 'transcode', data: {
    faces, width, height, format: T.RGB_BPTC_UNSIGNED_Format, type: T.HalfFloatType, dfdFlags: 0,
  }}, {faceCount: faces.length, layerCount: 0,
    dataFormatDescriptor: [{colorPrimaries: 1, transferFunction: 1}]});
  t.after(() => texture.dispose()); return texture;
}
const draws = f => f.device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main');
const entries = draw => [...draw.groups.values()].flatMap(({group}) => group.entries);
const sampledView = draw => entries(draw).find(entry => entry.resource?.texture).resource;
const layouts = draw => draw.pipeline.layout.bindGroupLayouts.flatMap(group => group.entries);
const uploaded = (f, texture) => f.writes.filter(write => write.destination.texture === texture);
function sample(f, texture) {
  const node = texture.isCubeTexture ? N.cubeTexture(texture, N.vec3(1, .5, .25))
    : texture.isCompressedArrayTexture ? N.texture(texture, N.vec2(.25, .75)).depth(1)
      : N.texture(texture, N.vec2(.25, .75));
  f.material.colorNode = node.rgb; return node;
}
function assertSource(f, descriptor) {
  const builder = new T.WGSLNodeBuilder(f.object, f.renderer);
  builder.scene = f.scene; builder.camera = f.camera; builder.build();
  const canonical = shader => shader.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(descriptor.vertex), canonical(builder.vertexShader));
  assert.equal(canonical(descriptor.fragment), canonical(builder.fragmentShader));
}

for (const profile of [
  {name: 'BC1 sRGB 2D', colorSpace: T.SRGBColorSpace, native: 'bc1-rgba-unorm'},
  {name: 'ETC2 array', kind: 'array', format: T.RGBA_ETC2_EAC_Format, blockBytes: 16,
    features: ['texture-compression-etc2'], native: 'etc2-rgba8unorm'},
  {name: 'ASTC cube', kind: 'cube', format: T.RGBA_ASTC_4x4_Format, blockBytes: 16,
    features: ['texture-compression-astc'], native: 'astc-4x4-unorm'},
  {name: 'BC6H half HDR', format: T.RGB_BPTC_UNSIGNED_Format, type: T.HalfFloatType, blockBytes: 16, native: 'bc6h-rgb-ufloat'},
  {name: 'BC6H float HDR', format: T.RGB_BPTC_SIGNED_Format, type: T.FloatType, blockBytes: 16, native: 'bc6h-rgb-float'},
  {name: 'RGBA8 loader fallback', format: T.RGBAFormat, blockWidth: 1, blockHeight: 1, blockBytes: 4,
    features: [], native: 'rgba8unorm'},
]) test(`native ${profile.name} preserves source WGSL, authored mips and shared layout`, async t => {
  const f = fixture(t, profile.features), texture = compressed(t, profile); sample(f, texture);
  await f.renderer.init(); await f.renderer.renderAsync(f.scene, f.camera);
  const draw = draws(f)[0], view = sampledView(draw), dimension = profile.kind === 'array' ? '2d-array' : profile.kind ?? '2d';
  assertSource(f, f.captures[0].draws[0].binding.nodeProgram);
  assert.deepEqual(layouts(draw).filter(entry => entry.texture).map(entry => entry.texture),
    [{sampleType: 'float', viewDimension: dimension, multisampled: false}]);
  assert.equal(view.texture.format, profile.native);
  assert.equal(view.format, profile.native + (profile.colorSpace === T.SRGBColorSpace ? '-srgb' : ''));
  assert.equal(view.texture.usage & 7, 7); assert.equal(view.texture.mipLevelCount, 3);
  const chains = texture.isCubeTexture ? texture.image.map(face => face.mipmaps) : [texture.mipmaps];
  const writes = uploaded(f, view.texture); assert.equal(writes.length, chains.length * 3);
  for (const [face, chain] of chains.entries()) for (const [level, mip] of chain.entries()) {
    const write = writes.find(value => value.destination.mipLevel === level && value.destination.origin[2] === face);
    assert.deepEqual(write.bytes, mip.data);
    assert.deepEqual(write.size, [Math.ceil(mip.width / (profile.blockWidth ?? 4)) * (profile.blockWidth ?? 4),
      Math.ceil(mip.height / (profile.blockHeight ?? 4)) * (profile.blockHeight ?? 4), texture.isCompressedArrayTexture ? 3 : 1]);
  }
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('a version-zero compressed map starts with default storage before its first requested BC1 upload', async t => {
  const f = fixture(t), input = new T.CompressedTexture([], 8, 8, T.RGBAFormat);
  t.after(() => input.dispose());
  sample(f, input); await f.renderer.init();
  const versions = [];
  input.onUpdate = t => versions.push(t.version);
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(versions, []);
  assert.equal(f.renderer.info.memoryMap.get(input), 1);
  input.format = T.RGBA_S3TC_DXT1_Format;
  input.mipmaps = compressed(t).mipmaps;
  input.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(versions, [1]);
  await f.renderer.waitForGPU();
  const [blank, ready] = draws(f).map(draw => sampledView(draw).texture);
  assert.deepEqual([blank.width, blank.height, blank.format, uploaded(f, blank).length], [1, 1, 'rgba8unorm', 0]);
  assert.deepEqual([ready.width, ready.height, ready.format, uploaded(f, ready).length], [8, 8, 'bc1-rgba-unorm', 3]);
});

test('deferred BC1 storage charges each block and layer without requiring CPU payloads', t => {
  const input = compressed(t, {kind: 'array'}), features = new Set(['texture-compression-bc']);
  input.source.dataReady = false;
  input.mipmaps = [{}, {}, {}];
  const inspect = maxTextureBytes => inspectThreeTexture(input, T, {nativeMedia: true, features, maxTextureBytes});
  assert.equal(inspect(144).bytes, 144); // (32 + 8 + 8) bytes per layer
  assert.throws(() => inspect(143), {code: 'THREE_TEXTURE_LIMIT'});
  assert.throws(() => inspectThreeTexture(input, T, {features}), {code: 'THREE_TEXTURE_NOT_READY'});
  input.mipmaps = [];
  assert.equal(inspect(96).levels, 1);
  input.source.dataReady = true;
  assert.throws(() => inspect(96), {code: 'THREE_TEXTURE_NOT_READY'});
});

for (const kind of ['2d', 'array']) test(`deferred compressed ${kind} uploads preserve allocated mips, callbacks and pending layers`, async t => {
  const f = fixture(t), input = compressed(t, {kind}), mips = input.mipmaps;
  const copies = [], updates = [], encode = f.device.createCommandEncoder;
  f.device.createCommandEncoder = desc => Object.assign(encode(desc), {
    copyTextureToTexture(source, target, extent) { copies.push({source, target, extent}); }
  });
  input.onUpdate = value => updates.push([value.version, value.source.dataReady, f.renderer.info.memoryMap.get(value)]);
  const render = () => f.renderer.render(f.scene, f.camera);
  const deferred = mips.map(({width, height}) => ({width, height, get data() { throw Error('unrequested blocks'); }}));
  input.mipmaps = deferred; input.source.dataReady = false;
  sample(f, input); await f.renderer.init();
  render();
  assert.deepEqual(updates, [[1, false, undefined]]);
  assert.equal(f.renderer.info.memoryMap.get(input), 1);
  input.mipmaps = mips; input.source.dataReady = true; render();
  input.needsUpdate = true; render();
  input.addLayerUpdate?.(1);
  input.source.dataReady = false; input.mipmaps = deferred; input.needsUpdate = true; render();
  if (kind === 'array') assert.deepEqual([...input.layerUpdates], [1]);
  input.source.dataReady = true; input.mipmaps = mips; render();
  input.needsUpdate = true; render();
  assert.deepEqual(updates, [[1, false, undefined], [2, true, 1], [3, false, 1], [4, true, 1]]);
  if (kind === 'array') assert.equal(input.layerUpdates.size, 0);
  await f.renderer.waitForGPU();
  const [blank, untouched, ready, kept, retained, last] = draws(f).map(draw => sampledView(draw).texture);
  assert.equal(blank.mipLevelCount, 3); assert.equal(blank, untouched); assert.equal(kept, retained);
  assert.deepEqual([blank, ready, kept, last].map(texture => uploaded(f, texture).length), [0, 3, 0, 3]);
  const preserved = copies.filter(copy => copy.source.texture === ready && copy.target.texture === kept);
  const layers = kind === 'array' ? 3 : 1;
  assert.deepEqual(preserved.map(copy => copy.extent), [[8, 8, layers], [4, 4, layers], [4, 4, layers]]);
  assert.deepEqual(preserved.map(copy => copy.target.mipLevel), [0, 1, 2]);
  if (kind === 'array') assert.ok(uploaded(f, last).every(write => write.destination.origin[2] === 1));
});

test('compressed material maps with authored opacity retain source UV and color conversion', async t => {
  const f = fixture(t), texture = compressed(t, {colorSpace: T.SRGBColorSpace}); f.material.map = texture;
  f.material.opacityNode = N.uniform(.5);
  texture.offset.set(.125, .25); texture.repeat.set(2, 3);
  await f.renderer.init(); await f.renderer.renderAsync(f.scene, f.camera);
  const draw = draws(f)[0]; assertSource(f, f.captures[0].draws[0].binding.nodeProgram);
  assert.equal(sampledView(draw).format, 'bc1-rgba-unorm-srgb');
  assert.match(draw.pipeline.fragment.module.code, /textureSample/);
});

test('registered compressed map spaces retain the source material graph without extra gamut conversion', async t => {
  const definitions = {[DisplayP3ColorSpace]: DisplayP3ColorSpaceImpl,
    [LinearDisplayP3ColorSpace]: LinearDisplayP3ColorSpaceImpl,
    [LinearRec2020ColorSpace]: LinearRec2020ColorSpaceImpl, [ExtendedSRGBColorSpace]: ExtendedSRGBColorSpaceImpl};
  const old = new Map(Object.keys(definitions).map(space => [space, T.ColorManagement.spaces[space]]));
  T.ColorManagement.define(definitions);
  t.after(() => { for (const [space, value] of old) {
    if (value === undefined) delete T.ColorManagement.spaces[space]; else T.ColorManagement.spaces[space] = value;
  } });
  const f = fixture(t); await f.renderer.init();
  for (const space of Object.keys(definitions)) for (const slot of ['map', 'alphaMap']) {
    const texture = compressed(t, {colorSpace: space}), material = new T.MeshBasicMaterial({[slot]: texture});
    t.after(() => material.dispose()); f.object.material = material;
    await f.renderer.renderAsync(f.scene, f.camera);
    assertSource(f, f.captures.at(-1).draws[0].binding.nodeProgram);
    assert.equal(sampledView(draws(f).at(-1)).format,
      'bc1-rgba-unorm' + (T.ColorManagement.getTransfer(space) === T.SRGBTransfer ? '-srgb' : ''));
    assert.equal(texture.colorSpace, space);
  }
});

test('queued compressed mip and sampler captures preserve acknowledged bytes and source identity', async t => {
  const f = fixture(t), texture = compressed(t), updates = [], image = texture.image, source = texture.source, mips = texture.mipmaps;
  texture.onUpdate = value => updates.push(value); sample(f, texture); await f.renderer.init();
  const sampler = new SourceSampler('compressed', {value: texture});
  assert.equal(sampler.update(), true);
  f.renderer.render(f.scene, f.camera);
  for (const mip of mips) mip.data.fill(53);
  f.renderer.render(f.scene, f.camera);
  texture.wrapS = T.RepeatWrapping;
  assert.equal(sampler.update(), false, 'r186 retains the sampled mip chain and sampler until needsUpdate');
  f.renderer.render(f.scene, f.camera);
  for (const mip of mips) mip.data.fill(91); texture.needsUpdate = true; texture.wrapS = T.MirroredRepeatWrapping;
  assert.equal(sampler.update(), true);
  f.renderer.render(f.scene, f.camera);
  for (const mip of mips) mip.data.fill(127); texture.wrapS = T.ClampToEdgeWrapping;
  await f.renderer.waitForGPU();
  const rendered = draws(f), natives = rendered.map(draw => sampledView(draw).texture);
  assert.equal(rendered.length, 4); assert.equal(natives[0], natives[1]); assert.equal(natives[1], natives[2]);
  assert.notEqual(natives[2], natives[3]);
  for (let i = 0; i < 4; i++) for (const write of uploaded(f, natives[i]))
    assert.ok(write.bytes.every(value => value === (i === 3 ? 91 : 10 + write.destination.mipLevel)));
  assert.deepEqual(rendered.map(draw => entries(draw).find(entry => entry.resource?.addressModeU).resource.addressModeU),
    ['clamp-to-edge', 'clamp-to-edge', 'clamp-to-edge', 'mirror-repeat']);
  assert.deepEqual(updates, [texture, texture]);
  assert.equal(texture.source, source); assert.equal(texture.image, image); assert.equal(texture.mipmaps, mips);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued compressed cube faces retain every captured mip without a top-level mipmaps array', async t => {
  const f = fixture(t), texture = compressed(t, {kind: 'cube'}), image = texture.image;
  sample(f, texture); assert.equal(texture.mipmaps, undefined); await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  for (const face of image) for (const mip of face.mipmaps) mip.data.fill(73);
  texture.needsUpdate = true; f.renderer.render(f.scene, f.camera);
  for (const face of image) for (const mip of face.mipmaps) mip.data.fill(99);
  await f.renderer.waitForGPU();
  const [a, b] = draws(f).map(draw => sampledView(draw).texture); assert.notEqual(a, b);
  for (const write of uploaded(f, a))
    assert.ok(write.bytes.every(value => value === 10 + write.destination.origin[2] + write.destination.mipLevel));
  assert.equal(uploaded(f, a).length, 18); assert.equal(uploaded(f, b).length, 18);
  assert.ok(uploaded(f, b).every(write => write.bytes.every(value => value === 73)));
  assert.equal(texture.image, image); assert.equal(texture.mipmaps, undefined); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('compressed HDR type changes rebuild source filtering code while retaining the float GPU layout', async t => {
  const f = fixture(t), texture = compressed(t, {format: T.RGB_BPTC_UNSIGNED_Format, type: T.FloatType, blockBytes: 16});
  sample(f, texture); await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  texture.type = T.HalfFloatType; f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  const [a, b] = f.captures.map(frame => frame.draws[0].binding.nodeProgram); assert.notEqual(a, b);
  assert.match(a.fragment, /textureLoad/); assert.match(b.fragment, /textureSample/);
  assert.ok(draws(f).every(draw => layouts(draw).filter(entry => entry.texture).every(entry => entry.texture.sampleType === 'float')));
  assertSource(f, b);
});

for (const kind of ['2d', 'cube']) test(`retained KTX2Loader HDR ${kind} output preserves typed block histories and source shading`, async t => {
  const f = fixture(t), texture = hdrLoaderOutput(t, kind), updates = [];
  const chains = kind === 'cube' ? texture.image.map(face => face.mipmaps) : [texture.mipmaps];
  const views = chains.flatMap(chain => chain.map(mip => mip.data));
  assert.ok(views.every(data => data instanceof Uint16Array && data.byteOffset === 6));
  assert.equal(texture.type, T.HalfFloatType); assert.equal(texture.colorSpace, T.LinearSRGBColorSpace);
  texture.onUpdate = value => updates.push(value); sample(f, texture); await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  for (const data of views) rawBytes(data).fill(73);
  texture.needsUpdate = true; f.renderer.render(f.scene, f.camera);
  for (const data of views) rawBytes(data).fill(99);
  await f.renderer.waitForGPU();
  const [first, second] = draws(f).map(draw => sampledView(draw).texture);
  assert.notEqual(first, second); assert.equal(first.format, 'bc6h-rgb-ufloat');
  assert.equal(first.mipLevelCount, 3); assertSource(f, f.captures[1].draws[0].binding.nodeProgram);
  assert.match(draws(f)[0].pipeline.fragment.module.code, /textureSample/);
  const count = chains.length * 3;
  assert.equal(uploaded(f, first).length, count); assert.equal(uploaded(f, second).length, count);
  for (const write of uploaded(f, first))
    assert.ok(write.bytes.every(value => value === 10 + write.destination.origin[2] + write.destination.mipLevel));
  assert.ok(uploaded(f, second).every(write => write.bytes.every(value => value === 73)));
  assert.deepEqual(chains.flatMap(chain => chain.map(mip => mip.data)), views);
  assert.equal(texture.type, T.HalfFloatType); assert.deepEqual(updates, [texture, texture]);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('typed HDR array snapshots merge byte ranges across view types without leaking later edits', async t => {
  const f = fixture(t), texture = compressed(t, {kind: 'array', format: T.RGB_BPTC_UNSIGNED_Format,
    type: T.HalfFloatType, blockBytes: 16});
  for (const mip of texture.mipmaps) mip.data = blockView(mip.data, Uint16Array);
  sample(f, texture); await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  for (const [Kind, layer, value] of [[Uint32Array, 1, 71], [DataView, 2, 91]]) {
    for (const mip of texture.mipmaps) { mip.data = blockView(mip.data, Kind); rawBytes(mip.data).fill(value); }
    // Declare this queued request's layer set independently of earlier uploads
    // whose asynchronous acknowledgments have not cleared the public Set yet.
    texture.clearLayerUpdates();
    texture.addLayerUpdate(layer); texture.needsUpdate = true; f.renderer.render(f.scene, f.camera);
  }
  for (const mip of texture.mipmaps) rawBytes(mip.data).fill(127);
  await f.renderer.waitForGPU();
  const natives = draws(f).map(draw => sampledView(draw).texture); assert.equal(new Set(natives).size, 3);
  for (const [frame, native] of natives.entries()) for (const write of uploaded(f, native)) {
    const slice = write.bytes.length / 3, old = 10 + write.destination.mipLevel;
    assert.deepEqual([...write.bytes], [...Array(slice).fill(old),
      ...Array(slice).fill(frame >= 1 ? 71 : old), ...Array(slice).fill(frame >= 2 ? 91 : old)]);
  }
  assert.ok(texture.mipmaps.every(mip => mip.data instanceof DataView && mip.data.byteOffset === 3));
  assert.equal(texture.layerUpdates.size, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('retained HDR KTX2 output still requires the enabled BC feature before allocation', async t => {
  const f = fixture(t, []), texture = hdrLoaderOutput(t, '2d'); sample(f, texture);
  await f.renderer.init(); const allocated = f.textures.length;
  await assert.rejects(f.renderer.renderAsync(f.scene, f.camera), {code: 'THREE_TEXTURE_FEATURE'});
  assert.equal(f.textures.length, allocated); assert.equal(f.writes.length, 0);
});

test('first compressed array uploads keep layer selection independent across shared mips', async t => {
  const f = fixture(t), a = compressed(t, {kind: 'array'}), b = a.clone();
  t.after(() => b.dispose());
  const node = sample(f, a), updates = [];
  a.onUpdate = b.onUpdate = value => updates.push(value);
  a.addLayerUpdate(0); b.addLayerUpdate(1); await f.renderer.init();
  for (const texture of [a, b, a]) {
    node.value = texture; f.renderer.render(f.scene, f.camera);
  }
  await f.renderer.waitForGPU();
  const views = draws(f).map(draw => sampledView(draw).texture);
  assert.equal(views[0], views[2]); assert.notEqual(views[0], views[1]);
  for (const [layer, view] of views.slice(0, 2).entries()) {
    const writes = uploaded(f, view); assert.equal(writes.length, a.mipmaps.length);
    for (const {bytes, destination} of writes) {
      const size = bytes.length / 3, expected = new Uint8Array(bytes.length);
      expected.fill(10 + destination.mipLevel, layer * size, (layer + 1) * size);
      assert.deepEqual(bytes, expected);
    }
  }
  assert.deepEqual(updates, [a, b]);
  assert.equal(a.layerUpdates.size + b.layerUpdates.size, 0);
});

test('queued compressed array updates replace marked layers in every mip without exposing stale CPU edits', async t => {
  const f = fixture(t), texture = compressed(t, {kind: 'array'}), reads = [];
  let updates = 0;
  const scale = N.uniform(1).onObjectUpdate(() => { updates++; return 1; });
  f.material.colorNode = sample(f, texture).rgb.mul(scale); await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  for (const key of ['getUpdateType', 'updateReference']) {
    const method = scale[key];
    Object.defineProperty(scale, key, {get() { reads.push(key); return method; }});
  }
  texture.wrapS = T.RepeatWrapping;
  for (const mip of texture.mipmaps) mip.data.fill(71);
  texture.addLayerUpdate(1); texture.needsUpdate = true; f.renderer.render(f.scene, f.camera);
  for (const mip of texture.mipmaps) mip.data.fill(99);
  await f.renderer.waitForGPU();
  const rendered = draws(f), first = sampledView(rendered[0]).texture, second = sampledView(rendered[1]).texture;
  assert.notEqual(first, second);
  assert.equal(updates, 2);
  assert.deepEqual(reads, ['getUpdateType', 'updateReference']);
  assert.deepEqual(rendered.map(draw => entries(draw).find(entry => entry.resource?.addressModeU).resource.addressModeU),
    ['clamp-to-edge', 'repeat']);
  assert.equal(uploaded(f, second).length, texture.mipmaps.length);
  for (const write of uploaded(f, second)) {
    const slice = write.bytes.length / 3, old = 10 + write.destination.mipLevel;
    assert.deepEqual([...write.bytes], [...Array(slice).fill(old), ...Array(slice).fill(71), ...Array(slice).fill(old)]);
  }
  assert.equal(texture.layerUpdates.size, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('compatible compressed replacements share programs while array family changes rebuild the view', async t => {
  const f = fixture(t), a = compressed(t), b = compressed(t, {width: 16});
  const node = sample(f, a); await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  node.value = b; f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  assert.equal(f.captures[0].draws[0].binding.nodeProgram, f.captures[1].draws[0].binding.nodeProgram);
  assert.deepEqual(draws(f).map(draw => sampledView(draw).texture.width), [8, 16]);
  const array = compressed(t, {kind: 'array'}); node.value = array; node.depthNode = N.int(1);
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  assert.notEqual(f.captures[1].draws[0].binding.nodeProgram, f.captures[2].draws[0].binding.nodeProgram);
  assert.equal(sampledView(draws(f)[2]).dimension, '2d-array');
  assert.match(draws(f)[2].pipeline.fragment.module.code, /texture_2d_array<f32>/);
});

for (const [name, change, code] of [
  ['missing compression feature', () => {}, 'THREE_TEXTURE_FEATURE'],
  ['invalid mip block bytes', texture => { texture.mipmaps[1].data = new Uint8Array(1); }, 'THREE_TEXTURE_STORAGE'],
  ['unregistered color space', texture => { texture.colorSpace = 'unregistered-texture-space'; }, 'THREE_TEXTURE_COLOR'],
  ['forged compressed array class', texture => { texture.isCompressedArrayTexture = true; }, 'THREE_NODE_PROGRAM_TEXTURE'],
]) test(`native compressed admission refuses ${name} before texture allocation`, async t => {
  const f = fixture(t, name === 'missing compression feature' ? [] : ['texture-compression-bc']), texture = compressed(t);
  change(texture); sample(f, texture); await f.renderer.init(); const allocations = f.textures.length;
  await assert.rejects(f.renderer.renderAsync(f.scene, f.camera), {code});
  assert.equal(f.textures.length, allocations); assert.equal(f.writes.length, 0); assert.equal(draws(f).length, 0);
});

test('hasFeature maps r186 GPUFeatureMap aliases (s3tc->bc, etc1->etc2) on renderer and backend', async t => {
  const fBc = fixture(t, ['texture-compression-bc']);
  await fBc.renderer.init();
  assert.equal(fBc.renderer.hasFeature('texture-compression-bc'), true);
  assert.equal(fBc.renderer.hasFeature('texture-compression-s3tc'), true);
  assert.equal(fBc.renderer._backend.hasFeature('texture-compression-s3tc'), true);
  assert.equal(fBc.renderer.hasFeature('texture-compression-etc1'), false);
  assert.equal(fBc.renderer.hasFeature('texture-compression-etc2'), false);
  assert.equal(await fBc.renderer.hasFeatureAsync('texture-compression-s3tc'), true);

  const fEtc = fixture(t, ['texture-compression-etc2']);
  await fEtc.renderer.init();
  assert.equal(fEtc.renderer.hasFeature('texture-compression-etc2'), true);
  assert.equal(fEtc.renderer.hasFeature('texture-compression-etc1'), true);
  assert.equal(fEtc.renderer._backend.hasFeature('texture-compression-etc1'), true);
  assert.equal(fEtc.renderer.hasFeature('texture-compression-s3tc'), false);
});
