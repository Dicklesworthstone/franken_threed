/** Native graphics use the same versioned array-texture residency as compute. */
import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {createThreeNodePrograms} from './three_node_program.mjs';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {inspectThreeTexture} from './three_textures.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const N = T.TSL, Renderer = createWebGPURendererClass(T);
function arrayTexture(type = T.UnsignedByteType, value = 1, layers = 3, format = T.RGBAFormat) {
  const Scalar = type === T.IntType ? Int32Array : type === T.UnsignedIntType ? Uint32Array
    : type === T.FloatType ? Float32Array : type === T.HalfFloatType ? Uint16Array : Uint8Array;
  const channels = format === T.RedIntegerFormat ? 1 : format === T.RGIntegerFormat ? 2 : 4;
  const texture = new T.DataArrayTexture(new Scalar(2 * 2 * layers * channels).fill(value), 2, 2, layers);
  Object.assign(texture, {type, format}); texture.needsUpdate = true; return texture;
}
function compiler(t, filterable = false) {
  const renderer = {library: new T.StandardNodeLibrary(), contextNode: N.context(),
    coordinateSystem: T.WebGPUCoordinateSystem, debug: {diagnostics: {keywords: false}},
    depth: true, lighting: {enabled: true}, currentSamples: 1, info: {calls: 1},
    backend: {hasFeature: () => false,
      utils: {getTextureSampleData: () => ({samples: 1, primarySamples: 1, isMSAA: false})}},
    hasFeature: name => name === 'float32-filterable' && filterable,
    getRenderTarget: () => null, getMRT: () => null, _nodes: {nodeFrame: new T.NodeFrame()},
    _getSampledTextureInputs: () => ({layoutOf({texture}) {
      const shape = inspectThreeTexture(texture, T, {float32Filterable: filterable});
      return {texture: {sampleType: shape.sampleType, viewDimension: shape.viewDimension, multisampled: false}};
    }})};
  const owner = createThreeNodePrograms({three: T, renderer}); t.after(() => owner.dispose());
  const material = new T.MeshBasicNodeMaterial(), object = new T.Mesh(new T.PlaneGeometry(), material);
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 30);
  scene.add(object); scene.updateMatrixWorld(); camera.position.z = 4;
  camera.coordinateSystem = T.WebGPUCoordinateSystem; camera.updateProjectionMatrix(); camera.updateMatrixWorld();
  const context = {object, material, scene, camera, renderId: 1, frameId: 1};
  return {renderer, owner, material, object, scene, camera, context,
    compile: () => owner.compile(material, object, context)};
}
const textureLayouts = descriptor => descriptor.groups.flatMap(group => group.entries).filter(entry => entry.texture);

for (const [type, filterable, sampleType] of [[T.UnsignedByteType, false, 'float'],
  [T.HalfFloatType, false, 'float'], [T.FloatType, false, 'unfilterable-float'], [T.FloatType, true, 'float']]) {
  test(`native array sampling retains source WGSL and ${sampleType} bindings for type ${type}, feature ${filterable}`, t => {
    const f = compiler(t, filterable), source = arrayTexture(type);
    f.material.colorNode = N.texture(source, N.vec2(.25, .75)).depth(N.int(2)).rgb;
    const descriptor = f.compile();
    assert.match(descriptor.fragment, /texture_2d_array<f32>/);
    const builder = new T.WGSLNodeBuilder(f.object, f.renderer);
    builder.scene = f.scene; builder.camera = f.camera; builder.build();
    assert.equal(descriptor.vertex, builder.vertexShader); assert.equal(descriptor.fragment, builder.fragmentShader);
    assert.deepEqual(textureLayouts(descriptor).map(entry => entry.texture),
      [{sampleType, viewDimension: '2d-array', multisampled: false}]);
    const draw = f.owner.captureDraw(descriptor, f.context);
    assert.equal(draw.textures.find(binding => binding.isSampledTexture).texture, source);
  });
}

test('native vertex array loads do not require float32 filtering or sampler bindings', t => {
  const f = compiler(t), source = arrayTexture(T.FloatType, .125);
  f.material.positionNode = N.positionLocal.add(N.textureLoad(source, N.ivec2(0)).depth(N.int(1)).xyz);
  f.material.colorNode = N.vec3(.5);
  const descriptor = f.compile();
  assert.match(descriptor.vertex, /texture_2d_array<f32>/); assert.match(descriptor.vertex, /textureLoad/);
  assert.equal(textureLayouts(descriptor)[0].texture.sampleType, 'unfilterable-float');
  assert.equal(f.owner.captureDraw(descriptor, f.context).textures.some(binding => binding.isSampler && !binding.isSampledTexture), false);
});

for (const signed of [false, true]) for (const format of [T.RedIntegerFormat, T.RGIntegerFormat, T.RGBAIntegerFormat])
test(`integer array ${signed ? 'signed' : 'unsigned'} format ${format}: exact source loads in both graphics stages`, t => {
  const f = compiler(t), source = arrayTexture(signed ? T.IntType : T.UnsignedIntType, 1, 3, format);
  const loaded = N.textureLoad(source, N.ivec2(1, 0)).depth(N.int(2));
  const selected = loaded.x.equal(signed ? N.int(-16777217) : N.uint(0xffffffff)).select(1, 0);
  f.material.positionNode = N.positionLocal.add(N.vec3(selected).mul(.125));
  f.material.colorNode = N.vec3(selected);
  const descriptor = f.compile(), builder = new T.WGSLNodeBuilder(f.object, f.renderer);
  builder.scene = f.scene; builder.camera = f.camera; builder.build();
  assert.equal(descriptor.vertex, builder.vertexShader); assert.equal(descriptor.fragment, builder.fragmentShader);
  for (const shader of [descriptor.vertex, descriptor.fragment]) {
    assert.match(shader, signed ? /texture_2d_array<i32>/ : /texture_2d_array<u32>/);
    assert.match(shader, /textureLoad\(/); assert.doesNotMatch(shader, /textureSample/);
  }
  const entries = textureLayouts(descriptor);
  assert.ok(entries.length > 0); assert.equal(entries.reduce((visibility, entry) => visibility | entry.visibility, 0), 3);
  assert.ok(entries.every(entry => entry.texture.sampleType === (signed ? 'sint' : 'uint') &&
    entry.texture.viewDimension === '2d-array' && entry.texture.multisampled === false));
  assert.equal(descriptor.groups.flatMap(group => group.entries).some(entry => entry.sampler), false);
  const bindings = f.owner.captureDraw(descriptor, f.context).textures;
  assert.ok(bindings.length > 0); assert.ok(bindings.every(binding => binding.texture === source && binding.isSampledTexture));
});

test('integer UV reads use the source coordinate wrapping and invalidate on a changed array wrap', t => {
  const f = compiler(t), source = arrayTexture(T.UnsignedIntType, 1, 3, T.RGBAIntegerFormat);
  const loaded = N.texture(source, N.vec2(.5)).depth(N.int(1));
  f.material.colorNode = N.vec3(loaded.x);
  const first = f.compile();
  assert.match(first.fragment, /textureLoad\(/);
  assert.doesNotMatch(first.fragment, /textureSample/);
  assert.equal(first.groups.flatMap(group => group.entries).some(entry => entry.sampler), false);
  source.wrapS = T.RepeatWrapping;
  assert.throws(() => f.owner.captureDraw(first, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const next = f.compile();
  assert.notEqual(next.fragment, first.fragment);
  const builder = new T.WGSLNodeBuilder(f.object, f.renderer);
  builder.scene = f.scene; builder.camera = f.camera; builder.build();
  assert.equal(next.fragment, builder.fragmentShader);
});

test('integer UV reads with explicit levels refuse the float filtering helper', t => {
  const f = compiler(t), source = arrayTexture(T.IntType, 1, 3, T.RGBAIntegerFormat);
  source.minFilter = source.magFilter = T.LinearFilter;
  const loaded = N.texture(source, N.vec2(.5)).depth(N.int(1)).level(0);
  f.material.colorNode = N.vec3(loaded.x);
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'});
});

for (const [name, mutate, sampled = false] of [
  ['filtered node with gradients', () => {}, true],
  ['signed byte shader typing', texture => { texture.type = T.ByteType; texture.image.data = new Int8Array(48); }],
  ['unsigned byte shader typing', texture => { texture.type = T.UnsignedByteType; texture.image.data = new Uint8Array(48); }],
  ['signed short shader typing', texture => { texture.type = T.ShortType; texture.image.data = new Int16Array(48); }],
  ['unsigned short shader typing', texture => { texture.type = T.UnsignedShortType; texture.image.data = new Uint16Array(48); }],
  ['normalization', texture => { texture.normalized = true; }],
  ['color conversion', texture => { texture.colorSpace = T.SRGBColorSpace; }],
]) test(`integer arrays retain admission refusal for ${name}`, t => {
  const f = compiler(t), source = arrayTexture(T.UnsignedIntType, 1, 3, T.RGBAIntegerFormat);
  mutate(source);
  const loaded = (sampled ? N.texture(source, N.vec2(.5)).grad(N.vec2(.1), N.vec2(.1))
    : N.textureLoad(source, N.ivec2(0))).depth(N.int(1));
  f.material.colorNode = N.vec3(loaded.x);
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'});
});

test('array replacement reuses compatible programs but a changed view invalidates captured layout', t => {
  const f = compiler(t), source = arrayTexture(), node = N.texture(source, N.vec2(.5)).depth(N.int(1));
  f.material.colorNode = node.rgb;
  const first = f.compile(), replacement = arrayTexture(T.UnsignedByteType, 7, 4);
  node.value = replacement;
  assert.equal(f.compile(), first);
  assert.equal(f.owner.captureDraw(first, f.context).textures.find(binding => binding.isSampledTexture).texture, replacement);
  const flat = new T.DataTexture(new Uint8Array(16), 2, 2); flat.needsUpdate = true; node.value = flat;
  assert.throws(() => f.owner.captureDraw(first, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.throws(() => f.compile(), {code: 'THREE_NODE_PROGRAM_TEXTURE'});
});

test('array admission keeps actual source classes, nearest float32 sampling and layer-view agreement', t => {
  const f = compiler(t), source = arrayTexture(T.FloatType);
  source.minFilter = source.magFilter = T.LinearFilter;
  f.material.colorNode = N.texture(source).depth(N.int(0)).rgb;
  assert.throws(() => f.compile(), {code: 'THREE_NODE_PROGRAM_TEXTURE'});
  const forged = new T.DataTexture(new Uint8Array(16), 2, 2); forged.isDataArrayTexture = true;
  f.material.colorNode = N.texture(forged).depth(N.int(0)).rgb;
  assert.throws(() => f.compile(), {code: 'THREE_NODE_PROGRAM_TEXTURE'});
});

function recording(t) {
  const device = geometryDevice(); device.features = new Set(); device.textureWrites = [];
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => ({dimension: '2d', sampleCount: 1, ...descriptor,
    width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
    depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1,
    createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }});
  device.createSampler = descriptor => ({...descriptor});
  device.queue.writeTexture = (destination, data, layout, size) => device.textureWrites.push({
    texture: destination.texture, origin: destination.origin, size, layout,
    bytes: new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength).slice()});
  let configuration;
  const canvas = {width: 32, height: 32, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [32, 32], format: configuration.format, usage: 16}); }
  })};
  const renderer = new Renderer({canvas, device}); t.after(() => renderer.dispose());
  const material = new T.MeshBasicNodeMaterial(), scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 30);
  camera.position.z = 4; scene.add(new T.Mesh(new T.PlaneGeometry(), material));
  return {device, renderer, material, scene, camera};
}
const views = draw => [...draw.groups.values()].flatMap(({group}) => group.entries)
  .map(entry => entry.resource).filter(resource => resource?.texture);

test('queued native array draws preserve partial layer histories instead of unmarked CPU writes', async t => {
  const f = recording(t); await f.renderer.init();
  const source = arrayTexture();
  f.material.colorNode = N.texture(source, N.vec2(.5)).depth(N.int(1)).rgb.mul(N.uniform(1).setName('nativeArrayHistory'));
  f.renderer.render(f.scene, f.camera);
  source.image.data.fill(9); source.addLayerUpdate(1); source.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  source.image.data.fill(99);
  while (f.renderer._drain) await f.renderer._drain;
  const draws = f.device.snapshots.flat().filter(draw => draw.pipeline.fragment.module.code.includes('nativeArrayHistory'));
  assert.equal(draws.length, 2);
  const first = views(draws[0]).find(view => view.dimension === '2d-array');
  const second = views(draws[1]).find(view => view.dimension === '2d-array');
  assert.ok(first); assert.ok(second); assert.notEqual(first.texture, second.texture);
  assert.equal(first.texture.depthOrArrayLayers, 3);
  const a = f.device.textureWrites.find(write => write.texture === first.texture).bytes;
  const b = f.device.textureWrites.find(write => write.texture === second.texture).bytes;
  assert.deepEqual([...a], Array(48).fill(1));
  assert.deepEqual([...b], [...Array(16).fill(1), ...Array(16).fill(9), ...Array(16).fill(1)]);
  assert.equal(source.layerUpdates.size, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const signed of [false, true])
test(`queued ${signed ? 'signed' : 'unsigned'} integer arrays share exact upload histories between graphics stages`, async t => {
  const f = recording(t); await f.renderer.init();
  const Scalar = signed ? Int32Array : Uint32Array, channels = signed ? 2 : 4;
  const source = arrayTexture(signed ? T.IntType : T.UnsignedIntType, 0, 3,
    signed ? T.RGIntegerFormat : T.RGBAIntegerFormat);
  const extremes = signed ? [-2147483648, 2147483647, -16777217, -1] : [0xffffffff, 0x80000000, 0x01000001, 0x7fffffff];
  source.image.data = new Scalar(source.image.data.length + 4).subarray(2, -2);
  source.image.data.set(Array.from(source.image.data, (_, i) => extremes[i % extremes.length]));
  const initial = [...source.image.data], loaded = N.textureLoad(source, N.ivec2(1, 0)).depth(N.int(1));
  const selected = loaded.x.equal(signed ? N.int(-1) : N.uint(0xffffffff)).select(1, 0);
  f.material.positionNode = N.positionLocal.add(N.vec3(selected).mul(.125));
  f.material.colorNode = N.vec3(selected).mul(N.uniform(1).setName('nativeIntegerArrayHistory'));
  f.renderer.render(f.scene, f.camera);
  const marked = signed ? -16777219 : 0xfffffffd;
  source.image.data.fill(marked); source.addLayerUpdate(1); source.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  source.image.data.fill(99); f.renderer.render(f.scene, f.camera);
  while (f.renderer._drain) await f.renderer._drain;
  const draws = f.device.snapshots.flat().filter(draw => draw.pipeline.fragment.module.code.includes('nativeIntegerArrayHistory'));
  assert.equal(draws.length, 3);
  const native = draws.map(draw => {
    const stageViews = views(draw).filter(view => view.dimension === '2d-array');
    assert.ok(stageViews.length > 0); assert.ok(stageViews.every(view => view.texture === stageViews[0].texture));
    const layouts = [...draw.groups.values()].flatMap(({group}) => group.layout.entries);
    assert.equal(layouts.some(entry => entry.sampler), false);
    assert.equal(layouts.filter(entry => entry.texture).reduce((visibility, entry) => visibility | entry.visibility, 0), 3);
    return stageViews[0].texture;
  });
  assert.notEqual(native[0], native[1]); assert.equal(native[1], native[2]);
  const words = texture => {
    const [write] = f.device.textureWrites.filter(value => value.texture === texture);
    assert.ok(write); return [...new Scalar(write.bytes.buffer, write.bytes.byteOffset, write.bytes.byteLength / 4)];
  };
  const updated = [...initial]; updated.fill(marked, 4 * channels, 8 * channels);
  assert.deepEqual(words(native[0]), initial); assert.deepEqual(words(native[1]), updated);
  assert.equal(f.device.textureWrites.filter(write => native.includes(write.texture)).length, 2);
  assert.ok(native.every(texture => texture.format === `${signed ? 'rg' : 'rgba'}32${signed ? 'sint' : 'uint'}`));
  assert.equal(source.layerUpdates.size, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.ok(source.image.data.every(value => value === 99), 'capture preserves caller-owned CPU data');
});

test('actual native graphics bind nearest float32 arrays without the optional filtering feature', async t => {
  const f = recording(t); await f.renderer.init();
  const source = arrayTexture(T.FloatType, .125);
  f.material.colorNode = N.textureLoad(source, N.ivec2(0)).depth(N.int(2)).rgb.mul(N.uniform(1).setName('nativeFloatArray'));
  f.renderer.render(f.scene, f.camera);
  while (f.renderer._drain) await f.renderer._drain;
  const draw = f.device.snapshots.flat().find(value => value.pipeline.fragment.module.code.includes('nativeFloatArray'));
  assert.ok(draw);
  assert.ok([...draw.groups.values()].some(({group}) => group.layout.entries.some(entry =>
    entry.texture?.sampleType === 'unfilterable-float' && entry.texture.viewDimension === '2d-array')));
  const view = views(draw).find(value => value.dimension === '2d-array');
  assert.equal(view.texture.format, 'rgba32float');
  const bytes = f.device.textureWrites.find(write => write.texture === view.texture).bytes;
  assert.ok([...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)].every(value => value === .125));
});

test('queued instance morph draws retain marked weight versions and ignore later unmarked CPU changes', async t => {
  const f = recording(t); await f.renderer.init();
  const geometry = new T.PlaneGeometry(); geometry.morphTargetsRelative = true;
  geometry.morphAttributes.position = [0, 1].map(axis => new T.Float32BufferAttribute(
    Array.from(geometry.attributes.position.array, (_, component) => component % 3 === axis ? .25 : 0), 3));
  const source = new T.Mesh(geometry), mesh = new T.InstancedMesh(geometry, f.material, 3);
  for (let i = 0; i < 3; i++) mesh.setMatrixAt(i, new T.Matrix4().makeTranslation((i - 1) * .6, 0, 0));
  const setWeights = (a, b) => {
    for (let i = 0; i < 3; i++) {
      source.morphTargetInfluences[0] = a + i * .25; source.morphTargetInfluences[1] = b - i * .25;
      mesh.setMorphAt(i, source);
    }
  };
  f.scene.remove(f.scene.children[0]); f.scene.add(mesh);
  f.material.colorNode = N.vec3(.5).mul(N.uniform(1).setName('nativeInstanceMorphHistory'));
  setWeights(.25, .75); mesh.morphTexture.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  setWeights(1.25, -.5); mesh.morphTexture.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  setWeights(99, 99);
  f.renderer.render(f.scene, f.camera);
  while (f.renderer._drain) await f.renderer._drain;
  const draws = f.device.snapshots.flat().filter(draw => draw.pipeline.fragment.module.code.includes('nativeInstanceMorphHistory'));
  assert.equal(draws.length, 3);
  const weights = draws.map(draw => views(draw).find(view => view.texture.format === 'r32float').texture);
  assert.notEqual(weights[0], weights[1]); assert.equal(weights[1], weights[2]);
  const values = texture => {
    const bytes = f.device.textureWrites.find(write => write.texture === texture).bytes;
    return [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)];
  };
  assert.deepEqual(values(weights[0]), [1, .25, .75, 1, .5, .5, 1, .75, .25]);
  assert.deepEqual(values(weights[1]), [1, 1.25, -.5, 1, 1.5, -.75, 1, 1.75, -1]);
  assert.deepEqual([...mesh.morphTexture.image.data], [1, 99, 99, 1, 99.25, 98.75, 1, 99.5, 98.5]);
  assert.ok(draws.every(draw => draw.pipeline.vertex.module.code.includes('texture_2d_array<f32>')));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});
