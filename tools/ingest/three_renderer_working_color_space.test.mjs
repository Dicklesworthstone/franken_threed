/** Ordinary source materials in registered linear working spaces.
 * The recording device checks source WGSL, captured values and upload history;
 * it does not execute shaders or establish browser pixel parity. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {DisplayP3ColorSpace, LinearDisplayP3ColorSpace, LinearRec2020ColorSpace,
  DisplayP3ColorSpaceImpl, LinearDisplayP3ColorSpaceImpl, LinearRec2020ColorSpaceImpl}
  from '../../upstream/three.js/examples/jsm/math/ColorSpaces.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import SourceRenderObject from '../../upstream/three.js/src/renderers/common/RenderObject.js';

const N = T.TSL, Renderer = createWebGPURendererClass(T);
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
const submitted = f => f.device.snapshots.flat().filter(draw => draw.streams.size);
const words = packets => packets.flatMap(bytes => [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)]);
const canonical = shader => shader.replace(/NodeBuffer_\d+/g, 'NodeBuffer');

function register(t) {
  const definitions = {[DisplayP3ColorSpace]: DisplayP3ColorSpaceImpl,
    [LinearDisplayP3ColorSpace]: LinearDisplayP3ColorSpaceImpl, [LinearRec2020ColorSpace]: LinearRec2020ColorSpaceImpl};
  const previous = new Map(Object.keys(definitions).map(key => [key, T.ColorManagement.spaces[key]]));
  const working = T.ColorManagement.workingColorSpace, enabled = T.ColorManagement.enabled;
  T.ColorManagement.define(definitions);
  t.after(() => {
    T.ColorManagement.workingColorSpace = working; T.ColorManagement.enabled = enabled;
    for (const [key, value] of previous) {
      if (value === undefined) delete T.ColorManagement.spaces[key]; else T.ColorManagement.spaces[key] = value;
    }
  });
}

async function fixture(t, Material = T.MeshNormalMaterial) {
  register(t);
  const device = geometryDevice(), writes = [], captures = [];
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => ({dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, mipLevelCount: 1, ...descriptor,
    width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
    createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }});
  device.createSampler = descriptor => ({...descriptor});
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.queue.writeTexture = (destination, bytes) => writes.push({texture: destination.texture,
    bytes: new Uint8Array(bytes.buffer ?? bytes, bytes.byteOffset ?? 0, bytes.byteLength).slice()});
  let configured;
  const canvas = {width: 32, height: 24, style: {}, getContext: () => ({
    configure(value) { configured = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [32, 24], format: configured.format, usage: configured.usage}); },
  })};
  const renderer = new Renderer({canvas, device}); renderer.outputColorSpace = T.LinearSRGBColorSpace;
  // An ordinary offscreen target isolates the material's working space from
  // the separately constructed canvas output conversion.
  await renderer.init();
  const target = new T.RenderTarget(32, 24, {type: T.HalfFloatType}); renderer.setRenderTarget(target);
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 4 / 3, .1, 20); camera.position.z = 4;
  const geometry = new T.PlaneGeometry(), material = new Material(), object = new T.Mesh(geometry, material);
  object.frustumCulled = false; scene.add(object);
  const capture = renderer._captureNodeFrame;
  renderer._captureNodeFrame = function (request) {
    const value = capture.call(this, request); if (value) captures.push(value); return value;
  };
  t.after(() => { renderer.dispose(); target.dispose(); geometry.dispose(); material.dispose(); });
  return {device, renderer, target, scene, camera, geometry, material, object, writes, captures};
}

function source(f, object = f.object) {
  const builder = new T.WGSLNodeBuilder(object, f.renderer);
  builder.scene = f.scene; builder.camera = f.camera;
  builder.lightsNode = N.lights(f.scene.children.filter(child => child.isLight)); builder.build();
  return builder;
}
function assertSource(draw, builder) {
  assert.equal(canonical(draw.binding.nodeProgram.vertex), canonical(builder.vertexShader));
  assert.equal(canonical(draw.binding.nodeProgram.fragment), canonical(builder.fragmentShader));
}
function conversion(shader) {
  const match = /mat3x3<f32>\(\s*([^)]*)\)/.exec(shader.slice(shader.indexOf('@fragment')));
  return match ? match[1].split(',').map(value => Math.fround(Number(value.trim()))) : null;
}
function sourceRenderObject(f) {
  return Object.assign(Object.create(SourceRenderObject.prototype), {
    renderer: f.renderer, material: f.material, object: f.object, geometry: f.geometry,
    context: {id: 1}, clippingContextCacheKey: '0/0', scene: f.scene, camera: f.camera,
    _nodes: {getCacheKey: () => 0},
  });
}

for (const space of [LinearDisplayP3ColorSpace, LinearRec2020ColorSpace])
test(`ordinary MeshNormalMaterial uses the pinned normal-to-${space} conversion`, async t => {
  const f = await fixture(t); T.ColorManagement.workingColorSpace = space;
  f.renderer.render(f.scene, f.camera);
  const draw = f.captures.at(-1).draws.find(value => value.object === f.object);
  assert.ok(draw, 'an ordinary normal material selects native source construction');
  assertSource(draw, source(f));
  assert.deepEqual(conversion(draw.binding.nodeProgram.fragment),
    T.ColorManagement._getMatrix(new T.Matrix3(), T.SRGBColorSpace, space).elements.map(Math.fround));
  await drain(f.renderer);
  assert.equal(submitted(f).length, 1); assert.equal(submitted(f)[0].pipeline.vertex.entryPoint, 'main');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('ordinary normal conversions follow the source layout key and retain independent mesh streams', async t => {
  const f = await fixture(t), oracle = sourceRenderObject(f);
  const geometries = [f.geometry, new T.IcosahedronGeometry(.3), new T.TorusKnotGeometry(.4, .05, 32, 8)];
  for (const geometry of geometries.slice(1)) {
    f.scene.add(new T.Mesh(geometry, f.material));
    t.after(() => geometry.dispose());
  }
  const keys = geometries.map(geometry => {
    oracle.geometry = geometry;
    return oracle.getGeometryCacheKey();
  });
  assert.equal(keys[0], keys[2]);
  assert.notEqual(keys[0], keys[1]);
  async function frame(conversions) {
    // Each conversion consumes a public material ID and four random UUID words.
    const before = new T.Material().id;
    f.renderer.render(f.scene, f.camera);
    await drain(f.renderer);
    assert.equal(new T.Material().id - before - 1, conversions);
    const draws = submitted(f).slice(-3);
    assert.deepEqual(draws.map(d => [d.indexed, d.args[0]]),
      geometries.map(g => [!!g.index, (g.index ?? g.attributes.position).count]));
    assert.equal(new Set(draws.map(d => d.streams.get(0))).size, 3);
  }
  await frame(2);
  await frame(0);
  f.material.dispose();
  await frame(2);
});

for (const Material of [T.MeshStandardMaterial, T.MeshPhysicalMaterial])
test(`${Material.name} preserves P3 working colors, source lighting and native sampled bytes`, async t => {
  const f = await fixture(t, Material); T.ColorManagement.workingColorSpace = LinearDisplayP3ColorSpace;
  f.material.color.setRGB(.75, .25, .5, T.SRGBColorSpace);
  f.material.emissive.setRGB(.125, .375, .625, T.SRGBColorSpace); f.material.roughness = .4375;
  const image = new Uint8Array([32, 64, 128, 255, 192, 160, 96, 255]);
  const texture = new T.DataTexture(image, 2, 1); texture.colorSpace = DisplayP3ColorSpace;
  texture.needsUpdate = true; f.material.map = texture; t.after(() => texture.dispose());
  const light = new T.DirectionalLight(0xffffff, 2); light.position.set(1, 2, 3);
  light.color.setRGB(.1875, .3125, .6875, T.SRGBColorSpace); f.scene.add(light, new T.AmbientLight(0xffffff, .25));
  f.renderer.render(f.scene, f.camera);
  const draw = f.captures.at(-1).draws.find(value => value.object === f.object);
  assertSource(draw, source(f));
  const accepted = draw.nodeUniforms.map(bytes => bytes.slice()), values = words(accepted);
  for (const value of [...f.material.color, ...f.material.emissive].map(Math.fround)) assert.ok(values.includes(value));
  const uploadedColor = [...f.material.color]; f.material.color.setRGB(.9, .1, .2); image.fill(9);
  await drain(f.renderer);
  assert.deepEqual(draw.nodeUniforms, accepted);
  assert.notDeepEqual([...f.material.color], uploadedColor, 'later source colors cannot change accepted uniforms');
  const upload = f.writes.find(write => write.bytes.byteLength === 8);
  assert.deepEqual(upload.bytes, new Uint8Array([32, 64, 128, 255, 192, 160, 96, 255]));
  const views = [...submitted(f)[0].groups.values()].flatMap(({group}) => group.entries)
    .map(entry => entry.resource).filter(resource => resource?.texture === upload.texture);
  assert.equal(views.length, 1); assert.equal(views[0].format, 'rgba8unorm-srgb');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued working-space changes preserve source graph caches and the native geometry owner', async t => {
  const f = await fixture(t), position = f.geometry.attributes.position;
  const oracle = sourceRenderObject(f), sourceKey = oracle.getCacheKey();
  position.array.fill(.125); T.ColorManagement.workingColorSpace = LinearDisplayP3ColorSpace;
  f.renderer.render(f.scene, f.camera);
  const first = f.captures.at(-1).draws[0], p3 = first.binding.nodeProgram;
  assertSource(first, source(f));
  T.ColorManagement.workingColorSpace = T.LinearSRGBColorSpace;
  assert.equal(oracle.getCacheKey(), sourceKey, 'the pinned source cache key ignores the global working space');
  position.array.fill(99); f.renderer.render(f.scene, f.camera);
  const retained = f.captures.at(-1).draws[0];
  assert.equal(retained.binding.nodeProgram, p3, 'source RenderObject keys do not include global color management');
  assert.notEqual(p3.fragment, source(f).fragment, 'a fresh source graph now selects a different conversion');
  f.material.dispose(); f.renderer.render(f.scene, f.camera);
  const rebuilt = f.captures.at(-1).draws[0]; assertSource(rebuilt, source(f));
  assert.notEqual(rebuilt.binding.nodeProgram, p3); assert.equal(conversion(rebuilt.binding.nodeProgram.fragment), null);
  position.array[0] = .625; position.addUpdateRange(0, 1); position.needsUpdate = true;
  f.renderer.render(f.scene, f.camera); position.array.fill(-99);
  await drain(f.renderer);
  const draws = submitted(f); assert.equal(draws.length, 4);
  assert.ok(draws.every(draw => draw.pipeline.vertex.entryPoint === 'main'));
  const location = p3.attributes.find(attribute => attribute.name === 'position').location;
  const positions = draws.map(draw => {
    const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(attribute => attribute.shaderLocation === location));
    const bytes = draw.contents.get(draw.streams.get(slot));
    return [...new Float32Array(bytes.buffer, bytes.byteOffset, 3)];
  });
  assert.deepEqual(positions, [[.125, .125, .125], [.125, .125, .125], [.125, .125, .125], [.625, .125, .125]]);
  assert.equal(position.updateRanges.length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const Material of [T.MeshNormalMaterial, T.MeshNormalNodeMaterial])
test(`${Material.name} retains its first default-working-space graph across queued P3 changes`, async t => {
  const f = await fixture(t, Material), oracle = sourceRenderObject(f), key = oracle.getCacheKey();
  f.renderer.render(f.scene, f.camera);
  const first = f.captures.at(-1).draws[0], initial = first.binding.nodeProgram;
  assertSource(first, source(f)); assert.equal(conversion(initial.fragment), null);
  T.ColorManagement.workingColorSpace = LinearDisplayP3ColorSpace;
  assert.equal(oracle.getCacheKey(), key);
  f.renderer.render(f.scene, f.camera);
  assert.equal(f.captures.at(-1).draws[0].binding.nodeProgram, initial,
    'ordinary normals retain the actual source conversion without requiring disposal');
  assert.notEqual(canonical(initial.fragment), canonical(source(f).fragmentShader));
  // Disposal remains a source reconstruction boundary when the application
  // wants a new conversion, rather than a requirement for continued rendering.
  f.material.dispose();
  f.renderer.render(f.scene, f.camera);
  const rebuilt = f.captures.at(-1).draws[0]; assertSource(rebuilt, source(f));
  assert.notEqual(rebuilt.binding.nodeProgram, initial);
  assert.notEqual(conversion(rebuilt.binding.nodeProgram.fragment), null);
  await drain(f.renderer);
  assert.equal(submitted(f).length, 3);
  assert.ok(submitted(f).every(draw => draw.pipeline.vertex.entryPoint === 'main'));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const legacy of ['normal-only morph', 'nonstandard palette'])
test(`ordinary normal selection preserves a mixed scene's existing ${legacy} owner`, async t => {
  const f = await fixture(t), geometry = f.geometry.clone(), material = new T.MeshNormalMaterial();
  const count = geometry.attributes.position.count;
  geometry.setAttribute('skinIndex', new T.Uint16BufferAttribute(new Uint16Array(count * 4), 4));
  geometry.setAttribute('skinWeight', new T.Float32BufferAttribute(Array.from({length: count * 4}, (_, i) => i % 4 === 0 ? 1 : 0), 4));
  if (legacy === 'normal-only morph') geometry.morphAttributes.normal = [geometry.attributes.normal.clone()];
  const mesh = new T.SkinnedMesh(geometry, material), bone = new T.Bone(); mesh.add(bone); mesh.bind(new T.Skeleton([bone]));
  if (legacy === 'nonstandard palette') mesh.skeleton.boneMatrices = new Float64Array(mesh.skeleton.boneMatrices);
  mesh.frustumCulled = false; f.scene.add(mesh);
  t.after(() => { geometry.dispose(); material.dispose(); mesh.skeleton.dispose(); });
  const capture = () => f.renderer._captureNodeFrame({scene: f.scene, camera: f.camera, destination: f.renderer,
    overrideMaterial: null, captureCameras: true, renderId: 1});
  const first = capture();
  assert.equal(first.draws.length, 0); assert.equal(first.objects.has(mesh), false);
  assert.equal(first.objects.has(f.object), false, 'a normal companion must not promote a legacy deformation');
  f.renderer._releaseRequest({nodeFrame: first});
  T.ColorManagement.workingColorSpace = LinearDisplayP3ColorSpace;
  assert.throws(capture, {code: 'THREE_NODE_PROGRAM_COLOR_SPACE_CACHE'});
  T.ColorManagement.workingColorSpace = T.LinearSRGBColorSpace;
  const retained = capture(); assert.equal(retained.draws.length, 0);
  f.renderer._releaseRequest({nodeFrame: retained});
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.device.submissions.length, 0);
});
