/** Exact r186 half-wrapper uploads, plus public queued renderer submissions.
 * The recording device establishes bytes/layouts, not rasterized pixel parity. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {Float16BufferAttribute as SourceFloat16BufferAttribute} from '../../upstream/three.js/src/core/BufferAttribute.js';
import SourceWebGPUAttributeUtils from '../../upstream/three.js/src/renderers/webgpu/utils/WebGPUAttributeUtils.js';
import {inspectThreeNodeSharedAttribute} from './three_node_attributes.mjs';
import {createThreeNodeBundleGeometry} from './three_node_bundle_geometry.mjs';
import {createGpuProgramGeometry, programGeometrySnapshot} from './gpu_buffer_geometry.mjs';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const Renderer = createWebGPURendererClass(T), N = T.TSL;
const reject = (code, message) => { throw Object.assign(new Error(message), {code}); };
const values = components => Uint16Array.from({length: components * 4}, (_, i) => [0x3555, 0x8000, 1, 0xba00][i % 4]);
function oracle(t, components) {
  const previous = globalThis.GPUBufferUsage;
  globalThis.GPUBufferUsage = {...previous, INDEX: 16};
  t.after(() => { globalThis.GPUBufferUsage = previous; });
  // Source formats key on the constructor, not its flag: use the source class
  // alongside the source utility, rather than the separately bundled class.
  const attribute = new SourceFloat16BufferAttribute(values(components), components);
  const record = {}, device = geometryDevice();
  const uploader = new SourceWebGPUAttributeUtils({device, get: () => record});
  return {attribute, create() { uploader.createAttribute(attribute, 32); },
    update() { uploader.updateAttribute(attribute); },
    layout() { return uploader.createShaderVertexBuffers({getAttributes: () => [attribute]})[0]; },
    words() { return [...new Uint32Array(record.buffer.data)]; }};
}

test('half wrapper admission is limited to the exact source-valid public vec2/vec4 class', () => {
  for (const components of [1, 2, 3, 4]) {
    const attribute = new T.Float16BufferAttribute(values(components), components);
    if (components === 2 || components === 4) {
      const before = inspectThreeNodeSharedAttribute(T, attribute, reject);
      assert.equal(before.scalar, Uint32Array);
      attribute.array = new Uint32Array(attribute.array);
      assert.equal(inspectThreeNodeSharedAttribute(T, attribute, reject).signature, before.signature);
    } else assert.throws(() => inspectThreeNodeSharedAttribute(T, attribute, reject), {code: 'ATTRIBUTE'});
    attribute.normalized = true;
    assert.throws(() => inspectThreeNodeSharedAttribute(T, attribute, reject), {code: 'ATTRIBUTE'});
  }
  class Derived extends T.Float16BufferAttribute {}
  const forged = new T.BufferAttribute(new Uint32Array(8), 2); forged.isFloat16BufferAttribute = true;
  for (const attribute of [forged, new Derived(values(2), 2)])
    assert.throws(() => inspectThreeNodeSharedAttribute(T, attribute, reject), {code: 'ATTRIBUTE'});
});

for (const components of [2, 4]) test(`half wrapper vec${components} history and native layout match the actual source uploader`, t => {
  const reference = oracle(t, components), attribute = new T.Float16BufferAttribute(values(components), components);
  // Retain a nonzero-offset public view to check the initial copy's byte bounds.
  const original = new Uint16Array(new ArrayBuffer(attribute.array.byteLength + 8), 4, attribute.array.length);
  original.set(attribute.array); attribute.array = original;
  const initial = [...original], geometry = new T.BufferGeometry().setAttribute('value', attribute);
  const histories = createThreeNodeBundleGeometry(T), device = geometryDevice(), packets = [];
  t.after(() => { for (const packet of packets) packet.release(); histories.dispose(); });
  for (const target of [attribute, reference.attribute]) {
    target.addUpdateRange(1, 1);
    Object.defineProperty(target, 'onUploadCallback', {get() { throw new Error('native uploads must not inspect the callback'); }});
  }
  const capture = id => {
    const packet = histories.capture(geometry, id); packets.push(packet);
    assert.deepEqual([...packet.geometry.attributes.value.array], reference.words());
    const gpu = createGpuProgramGeometry(device, packet.geometry,
      [{name: 'value', location: 0, locations: 1, components, scalar: 'float'}], {attributeTypes: 'webgpu'});
    const snapshot = programGeometrySnapshot(gpu, device);
    assert.deepEqual(snapshot.layouts, [reference.layout()]);
    assert.deepEqual([...new Uint32Array(snapshot.vertexBuffers[0].data)], reference.words());
    gpu.dispose();
    return packet;
  };
  reference.create(); const first = capture(1), promoted = attribute.array;
  assert.ok(promoted instanceof Uint32Array); assert.notEqual(promoted, original);
  assert.deepEqual([...original], initial); assert.deepEqual([...promoted], initial);
  assert.equal(attribute.version, 0); assert.equal(attribute.itemSize, components);
  assert.deepEqual(attribute.updateRanges, [{start: 1, count: 1}], 'initial upload retains ranges');
  assert.equal(reference.layout().arrayStride, components * 4);
  assert.equal(reference.layout().attributes[0].format, `float16x${components}`);
  for (const target of [attribute, reference.attribute]) { target.array.fill(0x3c004000); target.needsUpdate = true; }
  reference.update(); const partial = capture(2);
  assert.deepEqual(attribute.updateRanges, []); assert.equal(attribute.array, promoted);
  assert.deepEqual([...first.geometry.attributes.value.array], initial, 'queued initial bytes remain immutable');
  const expected = initial.slice(); expected[1] = 0x3c004000;
  assert.deepEqual([...partial.geometry.attributes.value.array], expected, 'partial ranges use promoted words, not decoded halves');
  for (const target of [attribute, reference.attribute]) {
    target.array.fill(0x38003400); target.addUpdateRange(0, 1); target.needsUpdate = true;
  }
  capture(2); assert.deepEqual(attribute.updateRanges, [{start: 0, count: 1}], 'a logical render captures each owner once');
  reference.update(); const next = capture(3);
  expected[0] = 0x38003400; assert.deepEqual([...next.geometry.attributes.value.array], expected);
  attribute.array.fill(0x34003000); capture(4);
  assert.deepEqual([...next.geometry.attributes.value.array], expected, 'unmarked live edits cannot change accepted bytes');
  for (const target of [attribute, reference.attribute]) {
    target.array.fill(0x3c003800); target.addUpdateRange(1, 0); target.needsUpdate = true;
  }
  reference.update(); capture(5);
  assert.deepEqual(reference.words(), expected, 'empty ranges remain empty after source promotion');
  assert.equal(attribute.version, reference.attribute.version);
  geometry.dispose(); reference.attribute.array.set(attribute.array); reference.update();
  const reused = capture(6);
  assert.deepEqual([...reused.geometry.attributes.value.array], [...attribute.array], 'disposal permits a fresh full upload');
  assert.equal(attribute.array, promoted); assert.deepEqual([...original], initial);
});

test('half wrapper history budgets are checked before public promotion or range consumption', t => {
  const attribute = new T.Float16BufferAttribute(values(4), 4), original = attribute.array;
  attribute.addUpdateRange(1, 1); attribute.needsUpdate = true;
  const geometry = new T.BufferGeometry().setAttribute('value', attribute);
  const histories = createThreeNodeBundleGeometry(T, {maxBytes: original.byteLength});
  t.after(() => histories.dispose());
  assert.throws(() => histories.capture(geometry, 1), {code: 'THREE_NODE_BUNDLE_GEOMETRY_LIMIT'});
  assert.equal(attribute.array, original); assert.equal(attribute.version, 1);
  assert.deepEqual(attribute.updateRanges, [{start: 1, count: 1}]); assert.equal(histories.diagnostics.allocatedBytes, 0);
});

function fixture(t) {
  const device = geometryDevice();
  device.limits.maxTextureDimension2D = 8192; device.limits.maxBindingsPerBindGroup = 1000;
  device.createTexture = desc => ({dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...desc,
    width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1],
    createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }});
  device.createSampler = desc => ({...desc});
  let configured;
  const canvas = {width: 64, height: 64, style: {}, getContext: () => ({configure(value) { configured = value; },
    unconfigure() {}, getCurrentTexture: () => device.createTexture({size: [64, 64], format: configured.format, usage: 16})})};
  const renderer = new Renderer({canvas, device}); t.after(() => renderer.dispose());
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4;
  const mesh = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicNodeMaterial()); mesh.frustumCulled = false; scene.add(mesh);
  return {device, renderer, scene, camera, mesh};
}
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
function drawn(f, name) {
  return f.device.snapshots.flat().flatMap(draw => {
    const location = new RegExp(`@location\\(\\s*(\\d+)\\s*\\)\\s*${name}\\s*:`).exec(draw.pipeline.vertex.module.code);
    if (draw.pipeline.vertex.entryPoint !== 'main' || !location) return [];
    const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(a => a.shaderLocation === Number(location[1])));
    const buffer = draw.streams.get(slot), layout = draw.pipeline.vertex.buffers[slot];
    return [{layout, words: [...new Uint32Array(draw.contents.get(buffer).buffer)]}];
  });
}

test('ordinary vertex-colored materials select native half-wrapper history from their first draw', async t => {
  const f = fixture(t), reference = oracle(t, 4), attribute = new T.Float16BufferAttribute(values(4), 4);
  f.mesh.material = new T.MeshBasicMaterial({vertexColors: true}); f.mesh.geometry.setAttribute('color', attribute);
  await f.renderer.init(); reference.create();
  const initial = reference.words(); f.renderer.render(f.scene, f.camera);
  assert.ok(attribute.array instanceof Uint32Array, 'ordinary materials use source-native promotion without an authored TSL slot');
  for (const target of [attribute, reference.attribute]) {
    target.array.fill(0x3c003800); target.addUpdateRange(0, 1); target.needsUpdate = true;
  }
  reference.update(); const partial = reference.words(); f.renderer.render(f.scene, f.camera);
  attribute.array.fill(0x34003000); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const submitted = drawn(f, 'color'); assert.equal(submitted.length, 3);
  assert.deepEqual(submitted.map(draw => draw.words), [initial, partial, partial]);
  for (const draw of submitted) {
    assert.equal(draw.layout.arrayStride, 16); assert.equal(draw.layout.attributes[0].format, 'float16x4');
  }
  assert.deepEqual(attribute.updateRanges, []); assert.equal(attribute.version, 1);
  f.mesh.geometry.dispose(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(drawn(f, 'color').at(-1).words, [...attribute.array]); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const components of [2, 4]) for (const extension of [false, true]) for (const eager of [false, true])
test(`public half wrapper vec${components} ${extension ? 'named extension' : 'bufferAttribute node'} retains queued uploads and reuse (compile=${eager})`, async t => {
  const f = fixture(t), reference = oracle(t, components), attribute = new T.Float16BufferAttribute(values(components), components);
  class Extension extends T.MeshBasicNodeMaterial {
    setupOutput(builder, output) { return super.setupOutput(builder, output.mul(.75)); }
  }
  if (extension) { f.mesh.material = new Extension(); f.mesh.geometry.setAttribute('halfValue', attribute); }
  const input = extension ? N.attribute('halfValue', `vec${components}`) : N.bufferAttribute(attribute);
  f.mesh.material.colorNode = components === 2 ? N.vec3(input, .5) : input.xyz;
  let uploads = 0; attribute.onUpload(() => { uploads++; });
  const original = attribute.array, initial = [...original], expected = [];
  await f.renderer.init();
  if (eager) {
    await f.renderer.compileAsync(f.scene, f.camera);
    assert.ok(attribute.array instanceof Uint32Array, 'source compileAsync also updates geometry uploads');
    assert.equal(f.device.snapshots.flat().length, 0, 'preparation does not draw');
  } else assert.equal(attribute.array, original, 'lazy construction leaves upload mutations for the first draw');
  reference.create(); expected.push(reference.words()); f.renderer.render(f.scene, f.camera);
  const promoted = attribute.array; assert.ok(promoted instanceof Uint32Array);
  for (const target of [attribute, reference.attribute]) {
    target.array.fill(0x3c003800); target.addUpdateRange(1, 1); target.needsUpdate = true;
  }
  reference.update(); expected.push(reference.words()); f.renderer.render(f.scene, f.camera);
  attribute.array.fill(0x34003000); expected.push(reference.words()); f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  const name = extension ? 'halfValue' : input.name, submitted = drawn(f, name);
  assert.equal(submitted.length, 3); assert.deepEqual(submitted.map(draw => draw.words), expected);
  for (const draw of submitted) {
    assert.equal(draw.layout.arrayStride, reference.layout().arrayStride);
    assert.equal(draw.layout.attributes[0].format, reference.layout().attributes[0].format);
  }
  assert.equal(attribute.array, promoted); assert.deepEqual([...original], initial);
  assert.equal(attribute.version, 1); assert.deepEqual(attribute.updateRanges, []); assert.equal(uploads, 0);
  if (!extension) { assert.equal(input.value, attribute); assert.equal(input.attribute, attribute); }
  f.mesh.geometry.dispose(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(drawn(f, name).at(-1).words, [...attribute.array]);
  assert.equal(attribute.array, promoted); assert.equal(attribute.version, 1); assert.equal(f.renderer._nodeCaptureBytes, 0);
});
