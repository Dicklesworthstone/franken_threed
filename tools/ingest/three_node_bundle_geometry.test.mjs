import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import SourceWebGPUAttributeUtils from '../../upstream/three.js/src/renderers/webgpu/utils/WebGPUAttributeUtils.js';
import {createThreeNodeBundleGeometry, isSameResidencyBundleReplacement} from './three_node_bundle_geometry.mjs';
import {createThreeNodeBundles} from './three_node_bundles.mjs';
import {createGpuProgramGeometry, programGeometrySnapshot,
  canReplaceImmutableProgramGeometry, replaceImmutableProgramGeometry} from './gpu_buffer_geometry.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {createComputeAttributeOwner, captureComputeAttributeView, computeAttributeSnapshot,
  snapshotComputeAttributeView, refreshComputeAttributeView} from './gpu_compute_attributes.mjs';

const positionProgram = [{name: 'position', location: 0, locations: 1, components: 3, scalar: 'float'}];
function geometry() {
  return new T.BufferGeometry().setAttribute('position', new T.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
}
function histories(t, options) {
  const value = createThreeNodeBundleGeometry(T, options); t.after(() => value.dispose()); return value;
}

test('bundle geometry shares unchanged generations across captures and freezes source ranges', t => {
  const owner = histories(t), source = geometry(), a = owner.capture(source, 1);
  source.attributes.position.array[0] = 7;
  const encode = t.mock.method(JSON, 'stringify');
  const b = owner.capture(source, 2);
  encode.mock.restore();
  assert.equal(encode.mock.callCount(), 0, 'a matching single layout needs no serialized key');
  assert.equal(a.geometry, b.geometry); assert.notEqual(a, b);
  assert.equal(a.geometry.attributes.position.array[0], 0);
  assert.equal(owner.diagnostics.allocatedBytes, 36);
  source.setDrawRange(1, 2);
  const c = owner.capture(source, 3);
  assert.notEqual(c.geometry, a.geometry);
  assert.equal(c.geometry.attributes.position.array, a.geometry.attributes.position.array);
  assert.deepEqual(a.geometry.drawRange, {start: 0, count: Infinity});
  assert.deepEqual(c.geometry.drawRange, {start: 1, count: 2});
  assert.ok(Object.isFrozen(c.geometry)); assert.ok(Object.isFrozen(c.geometry.attributes));
  a.release(); b.release(); c.release();
});

test('the single geometry variant still distinguishes live attribute layouts and source selection', t => {
  const owner = histories(t), source = geometry(), position = source.attributes.position;
  source.setAttribute('normal', position);
  const initial = owner.capture(source, 1, ['position']);
  const normal = owner.capture(source, 1, ['normal']);
  assert.equal(normal.geometry.attributes.position, undefined);
  assert.equal(normal.geometry.attributes.normal.array, initial.geometry.attributes.position.array);
  const fresh = geometry(), first = owner.capture(fresh, 2);
  fresh.attributes.position.normalized = true;
  const changed = owner.capture(fresh, 2);
  assert.equal(first.geometry.attributes.position.normalized, false);
  assert.equal(changed.geometry.attributes.position.normalized, true);
  for (const packet of [initial, normal, first, changed]) packet.release();
});

test('a new draw range can reuse retired storage only with the same attribute layout', t => {
  const owner = histories(t), source = geometry(), position = source.attributes.position;
  const first = owner.capture(source, 1);
  source.setDrawRange(1, 2); position.needsUpdate = true;
  const second = owner.capture(source, 2);
  assert.equal(isSameResidencyBundleReplacement(first.geometry, second.geometry), false);
  first.release();
  assert.equal(isSameResidencyBundleReplacement(first.geometry, second.geometry), true);
  source.setDrawRange(0, 3); position.normalized = true; position.needsUpdate = true;
  const third = owner.capture(source, 3);
  second.release();
  assert.equal(isSameResidencyBundleReplacement(second.geometry, third.geometry), false);
  third.release();
});

test('resident shader inputs retain the first upload of a render across shadow and color selections', t => {
  const owner = histories(t), source = geometry().setIndex([0, 1, 2]), position = source.attributes.position;
  source.setAttribute('normal', position.clone());
  const shadow = ['position'], color = ['position', 'normal'];
  const first = owner.capture(source, 1, shadow), lit = owner.capture(source, 1, color);
  const warm = owner.capture(source, 2, shadow);
  assert.equal(warm.geometry, first.geometry);
  position.array[0] = 3; position.needsUpdate = true;
  const later = owner.capture(source, 2, color);
  assert.equal(later.geometry, lit.geometry);
  assert.equal(later.geometry.attributes.position.array[0], 0);
  const updated = owner.capture(source, 3, color);
  assert.equal(updated.geometry.attributes.position.array[0], 3);
  assert.equal(updated.takeUploadedBytes(), position.array.byteLength);
  source.index.needsUpdate = true;
  source.index.array[0] = 2;
  const indexed = owner.capture(source, 4, color);
  assert.equal(indexed.geometry.index.array[0], 2);
  assert.equal(updated.geometry.index.array[0], 0);
  position.normalized = true;
  const edited = owner.capture(source, 5, color);
  assert.equal(edited.geometry.attributes.position.normalized, true);
  position.addUpdateRange(0, position.array.length + 1);
  assert.throws(() => owner.capture(source, 6, color), {code: 'THREE_NODE_BUNDLE_GEOMETRY_ATTRIBUTE'});
  for (const lease of [first, lit, warm, later, updated, indexed, edited]) lease.release();
});

test('bundle replay checks each current owner once and observes later index and render changes', t => {
  const owner = histories(t), source = geometry().setIndex([0, 1, 2]), position = source.attributes.position;
  position.setUsage(T.DynamicDrawUsage);
  const names = ['position'], first = owner.capture(source, 1, names);
  const replay = (id, held) => owner.capture(source, id, names, null, held, null, false, first.geometry, true);
  const warm = replay(2, first);
  assert.notEqual(warm, first);
  position.array[0] = 3;
  const get = t.mock.method(WeakMap.prototype, 'get');
  const repeated = replay(2, warm);
  get.mock.restore();
  assert.equal(repeated, warm);
  for (const input of [position, source.index])
    assert.equal(get.mock.calls.filter(call => call.arguments[0] === input).length, 1);
  assert.equal(repeated.geometry.attributes.position.array[0], 0);
  source.setIndex([2, 1, 0]);
  const replaced = replay(2, warm);
  assert.equal(replaced.geometry.index.array[0], 2);
  assert.equal(replaced.geometry.attributes.position.array[0], 0);
  const nested = replay(3, replaced);
  assert.equal(nested.geometry.attributes.position.array[0], 3);
  position.array[0] = 5;
  const resumed = replay(2, nested);
  assert.equal(resumed.geometry.attributes.position.array[0], 5);
  assert.equal(first.geometry.attributes.position.array[0], 0);
  assert.equal(first.geometry.index.array[0], 0);
  for (const packet of [first, warm, replaced, nested, resumed]) packet.release();
});

test('a capture reports only the bytes it uploaded, once; resident generations report nothing', t => {
  const owner = histories(t), source = geometry();
  const first = owner.capture(source, 1);
  assert.equal(first.takeUploadedBytes(), 36);
  assert.equal(first.takeUploadedBytes(), 0, 'a capture takes its upload once');
  const resident = owner.capture(source, 2), kept = first.retain();
  assert.equal(resident.takeUploadedBytes(), 0, 'an unchanged generation stays resident');
  assert.equal(kept.takeUploadedBytes(), 0, 'a retained lease carries no upload');
  source.attributes.position.array[0] = 3; source.attributes.position.needsUpdate = true;
  const mutated = owner.capture(source, 3);
  assert.equal(mutated.takeUploadedBytes(), 36, 'a mutated generation is a new upload');
  // Two geometries sharing one attribute in one render upload it once.
  const shared = new T.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3);
  const a = new T.BufferGeometry().setAttribute('position', shared), b = new T.BufferGeometry().setAttribute('position', shared);
  const viewA = owner.capture(a, 4), viewB = owner.capture(b, 4);
  assert.equal(viewA.takeUploadedBytes() + viewB.takeUploadedBytes(), 36);
  // The history budget still charges each generation once, whoever holds it.
  assert.equal(owner.diagnostics.allocatedBytes, 36 * 3);
  for (const lease of [first, resident, kept, mutated, viewA, viewB]) lease.release();
});

test('draws share operations only for the same view and retire their own holds', t => {
  const owner = histories(t), source = geometry();
  const first = owner.capture(source, 1), second = owner.capture(source, 2), held = second.retain();
  for (const op of ['recordReads', 'retain', 'refreshUploaded', 'refreshStorage']) {
    assert.equal(first[op], second[op], op);
    assert.equal(second[op], held[op], op);
  }
  assert.equal(second.takeUploadedBytes(), 0);
  assert.equal(first.takeUploadedBytes(), 36);
  const {release} = first;
  release(); release(); second.release();
  source.attributes.position.array[0] = 8;
  source.attributes.position.needsUpdate = true;
  const next = owner.capture(source, 3), refreshed = held.refreshUploaded();
  assert.equal(held.geometry.attributes.position.array[0], 0);
  assert.equal(refreshed.geometry.attributes.position.array[0], 8);
  assert.equal(refreshed.retain, next.retain);
  assert.notEqual(held.retain, next.retain);
  assert.equal(refreshed.takeUploadedBytes(), 0);
  assert.equal(next.takeUploadedBytes(), 36);
  assert.equal(next.refreshUploaded(), null);
  source.dispose();
  assert.equal(owner.diagnostics.allocatedBytes, 72);
  held.release();
  assert.throws(first.retain, {code: 'THREE_NODE_BUNDLE_GEOMETRY_RELEASED'});
  assert.equal(owner.diagnostics.allocatedBytes, 36);
  refreshed.release(); next.release();
  assert.throws(next.refreshUploaded, {code: 'THREE_NODE_BUNDLE_GEOMETRY_RELEASED'});
  assert.equal(owner.diagnostics.allocatedBytes, 0);
});

test('source version increases, partial ranges and DynamicDrawUsage obey one upload per render', t => {
  const owner = histories(t), source = geometry(), attribute = source.attributes.position;
  attribute.addUpdateRange(0, 1);
  const first = owner.capture(source, 1);
  assert.deepEqual(attribute.updateRanges, [{start: 0, count: 1}], 'initial allocation does not consume ranges');
  attribute.array.fill(9); attribute.needsUpdate = true;
  const sameRender = owner.capture(source, 1);
  assert.equal(sameRender.geometry, first.geometry);
  const second = owner.capture(source, 2);
  assert.deepEqual([...second.geometry.attributes.position.array], [9, 0, 0, 1, 0, 0, 0, 1, 0]);
  assert.deepEqual(attribute.updateRanges, []);
  attribute.version = 0; attribute.array.fill(4);
  const decreased = owner.capture(source, 3);
  assert.equal(decreased.geometry, second.geometry, 'version decreases do not request a source upload');
  attribute.setUsage(T.DynamicDrawUsage);
  const dynamic = owner.capture(source, 4);
  assert.deepEqual([...dynamic.geometry.attributes.position.array], Array(9).fill(4));
  attribute.array.fill(5);
  const repeated = owner.capture(source, 4);
  assert.equal(repeated.geometry, dynamic.geometry);
  const next = owner.capture(source, 5);
  assert.deepEqual([...next.geometry.attributes.position.array], Array(9).fill(5));
  for (const packet of [first, sameRender, second, decreased, dynamic, repeated, next]) packet.release();
});

test('dynamic shadow and color captures share only identical float images, including signed zeros and NaN bits', t => {
  const owner = histories(t), source = geometry();
  const array = new Float32Array(3 * 8192 + 4).subarray(4);
  const position = new T.BufferAttribute(array, 3).setUsage(T.DynamicDrawUsage);
  const words = new Uint32Array(array.buffer, array.byteOffset, array.length);
  words[20] = 0x7fc00001;
  source.setAttribute('position', position);
  const a = owner.capture(source, 1), b = owner.capture(source, 2);
  assert.equal(b.geometry, a.geometry);
  assert.ok(a.geometry.attributes.position.array === b.geometry.attributes.position.array);
  assert.equal(b.takeUploadedBytes(), 0);
  assert.equal(owner.diagnostics.allocatedBytes, array.byteLength);
  array[12345] = -0;
  const c = owner.capture(source, 3);
  assert.equal(a.geometry.attributes.position.array[12345], 0);
  assert.equal(c.geometry.attributes.position.array[12345], -0);
  words[20] = 0x7fc00002;
  const d = owner.capture(source, 4);
  assert.equal(new Uint32Array(c.geometry.attributes.position.array.buffer)[20], 0x7fc00001);
  assert.equal(new Uint32Array(d.geometry.attributes.position.array.buffer)[20], 0x7fc00002);
  array[1] = 9; position.addUpdateRange(2, 1);
  const e = owner.capture(source, 5);
  assert.equal(e.geometry.attributes.position.array[1], 0);
  assert.deepEqual(position.updateRanges, []);
  for (const packet of [a, b, c, d, e]) packet.release();
});

test('dynamic shadow and color passes reuse full index images, including narrow subviews and inactive tails', t => {
  for (const [Type, offset, length] of [[Uint16Array, 0, 12288], [Uint16Array, 1, 12289], [Uint8Array, 1, 16385], [Uint32Array, 0, 6144]]) {
    const owner = histories(t), source = geometry();
    const array = new Type(length + offset).subarray(offset);
    array.set([0, 1, 2]);
    const index = new T.BufferAttribute(array, 1).setUsage(T.DynamicDrawUsage);
    source.setIndex(index); source.setDrawRange(0, 3);
    const first = owner.capture(source, 1);
    assert.ok(index.array instanceof Uint32Array);
    assert.equal(index.array === array, Type === Uint32Array);
    index.needsUpdate = true;
    const same = owner.capture(source, 2);
    assert.equal(same.geometry, first.geometry);
    assert.equal(same.takeUploadedBytes(), 0);
    index.array[length - 1] = 0xffff;
    const edited = owner.capture(source, 3);
    assert.equal(edited.geometry.index.array[length - 1], 0xffff);
    assert.equal(same.geometry.index.array[length - 1], 0);
    index.addUpdateRange(0, 2);
    index.array[0] = 1; index.array[2] = 0;
    const partial = owner.capture(source, 4);
    assert.deepEqual([...partial.geometry.index.array.subarray(0, 3)], [1, 1, 2]);
    assert.deepEqual(index.updateRanges, []);
    for (const packet of [first, same, edited, partial]) packet.release();
  }
});

test('identical dynamic captures fit one generation and a changed image waits for a new render', t => {
  const array = new Float32Array(3 * 8192);
  const owner = histories(t, {maxBytes: array.byteLength});
  const position = new T.BufferAttribute(array, 3).setUsage(T.DynamicDrawUsage);
  const source = geometry().setAttribute('position', position);
  const a = owner.capture(source, 1, ['position']);
  position.needsUpdate = true;
  const b = owner.capture(source, 2, ['position']);
  assert.equal(b.geometry, a.geometry);
  assert.equal(b.takeUploadedBytes(), 0);
  array[3] = -0;
  const c = owner.capture(source, 2, ['position']);
  assert.equal(c.geometry, b.geometry);
  assert.equal(c.geometry.attributes.position.array[3], 0);
  assert.throws(() => owner.capture(source, 3, ['position']), {code: 'THREE_NODE_BUNDLE_GEOMETRY_LIMIT'});
  array[3] = 0;
  const d = owner.capture(source, 3);
  assert.equal(d.geometry, a.geometry);
  for (const packet of [a, b, c, d]) packet.release();
});

test('an earlier range hook can change the next dynamic image before its upload', t => {
  const owner = histories(t), source = geometry(), position = source.attributes.position;
  const normal = new T.BufferAttribute(new Float32Array(3 * 8192), 3).setUsage(T.DynamicDrawUsage);
  source.setAttribute('normal', normal);
  const first = owner.capture(source, 1);
  position.needsUpdate = true;
  position.addUpdateRange(0, 1);
  position.clearUpdateRanges = () => { position.updateRanges.length = 0; normal.array[0] = 7; };
  const second = owner.capture(source, 2);
  assert.equal(first.geometry.attributes.normal.array[0], 0);
  assert.equal(second.geometry.attributes.normal.array[0], 7);
  first.release(); second.release();
});

test('selected native inputs leave unused attributes and their pending ranges fresh until first use', t => {
  const owner = histories(t), source = geometry();
  const color = new T.BufferAttribute(new Uint8Array([10,20,30,40,50,60,70,80,90]), 3, true);
  source.setAttribute('color', color); color.addUpdateRange(0, 3); color.needsUpdate = true;
  const first = owner.capture(source, 1, ['position']);
  assert.deepEqual(Object.keys(first.geometry.attributes), ['position']);
  assert.equal(owner.diagnostics.owners, 1); assert.equal(first.bytes, 36);
  color.array.fill(90); source.attributes.position.array[0] = 7;
  const second = owner.capture(source, 2, ['position', 'color']);
  assert.ok(second.geometry.attributes.color.array instanceof Uint8Array);
  assert.equal(second.geometry.attributes.color.normalized, true);
  assert.deepEqual([...second.geometry.attributes.color.array], Array(9).fill(90));
  assert.equal(second.geometry.attributes.position.array[0], 0);
  assert.deepEqual(color.updateRanges, [{start: 0, count: 3}], 'first upload keeps source ranges');
  color.array.fill(120); color.needsUpdate = true;
  const inactive = owner.capture(source, 3, ['position']);
  assert.deepEqual(color.updateRanges, [{start: 0, count: 3}], 'inactive inputs consume neither versions nor ranges');
  const active = owner.capture(source, 4, ['position', 'color']);
  assert.deepEqual([...active.geometry.attributes.color.array], [120,120,120,90,90,90,90,90,90]);
  assert.deepEqual(color.updateRanges, []);
  for (const packet of [first, second, inactive, active]) packet.release();
});

test('private interleaved and instanced views leave the application UUID sequence untouched', t => {
  const owner = histories(t), source = new T.BufferGeometry();
  const data = new T.InterleavedBuffer(new Float32Array(12), 6);
  const offsets = new T.InstancedInterleavedBuffer(new Float32Array(6), 3, 2);
  source.setAttribute('position', new T.InterleavedBufferAttribute(data, 3, 0));
  source.setAttribute('normal', new T.InterleavedBufferAttribute(data, 3, 3));
  source.setAttribute('offset', new T.InterleavedBufferAttribute(offsets, 3, 0));
  const random = t.mock.method(Math, 'random');
  const first = owner.capture(source, 1);
  data.array[0] = 1;
  data.needsUpdate = true;
  const next = owner.capture(source, 2);
  random.mock.restore();
  assert.equal(random.mock.callCount(), 0);
  const {position, normal, offset} = first.geometry.attributes;
  assert.equal(position.data, normal.data);
  assert.notEqual(position.data, data);
  assert.ok(position.data instanceof T.InterleavedBuffer);
  assert.ok(offset.data instanceof T.InstancedInterleavedBuffer);
  assert.equal(offset.data.meshPerAttribute, 2);
  assert.notEqual(offset.data.updateRanges, offsets.updateRanges);
  assert.equal(position.getX(0), 0);
  assert.equal(next.geometry.attributes.position.getX(0), 1);
  first.release(); next.release();
});

test('a selected interleaved input uploads the whole owner and preserves stale bytes for later views', t => {
  const owner = histories(t), source = new T.BufferGeometry();
  const data = new T.InterleavedBuffer(new Float32Array([0,0,0,.25,.5,1,1,0,0,.5,.75,1]), 6);
  source.setAttribute('position', new T.InterleavedBufferAttribute(data, 3, 0));
  source.setAttribute('normal', new T.InterleavedBufferAttribute(data, 3, 3));
  const first = owner.capture(source, 1, ['position']);
  data.array[3] = 99;
  const second = owner.capture(source, 2, ['normal']);
  assert.equal(second.geometry.attributes.position, undefined);
  assert.equal(second.geometry.attributes.normal.data.array, first.geometry.attributes.position.data.array);
  assert.equal(second.geometry.attributes.normal.getX(0), .25);
  assert.equal(second.geometry.vertexCount, 2); assert.equal(second.bytes, data.array.byteLength);
  assert.equal(owner.diagnostics.owners, 1);
  first.release(); second.release();
});

test('vertex-index programs retain source nonindexed draw counts without capturing position bytes', t => {
  const owner = histories(t), source = geometry(), first = owner.capture(source, 1, []), device = geometryDevice();
  assert.deepEqual(Object.keys(first.geometry.attributes), []); assert.equal(first.bytes, 0);
  assert.equal(owner.diagnostics.owners, 0); assert.equal(first.geometry.vertexCount, 3);
  const gpu = createGpuProgramGeometry(device, first.geometry, [], {attributeTypes: 'webgpu'});
  t.after(() => gpu.dispose()); assert.equal(programGeometrySnapshot(gpu, device).vertexCount, 3);
  source.attributes.position.array.fill(7);
  const selected = owner.capture(source, 2, ['position']);
  assert.deepEqual([...selected.geometry.attributes.position.array], Array(9).fill(7));
  first.release(); selected.release();
});

test('alternating shader input selections reuse immutable views and share uploaded generations', t => {
  const owner = histories(t, {maxBytes: 108}), source = geometry(), packets = [];
  source.setAttribute('normal', new T.Float32BufferAttribute(Array(9).fill(.5), 3));
  const capture = (renderId, inputs) => { const packet = owner.capture(source, renderId, inputs); packets.push(packet); return packet; };
  const empty = capture(1, []), positions = capture(2, ['position']), both = capture(3, ['position', 'normal']);
  const encode = t.mock.method(JSON, 'stringify');
  assert.equal(capture(4, []).geometry, empty.geometry);
  assert.equal(capture(5, ['position']).geometry, positions.geometry);
  assert.equal(capture(6, ['position', 'normal']).geometry, both.geometry);
  encode.mock.restore();
  assert.equal(encode.mock.callCount(), 0, 'alternating resident selections reuse their layout keys');
  assert.equal(both.geometry.attributes.position.array, positions.geometry.attributes.position.array);
  assert.equal(owner.diagnostics.allocatedBytes, 72, 'input variants charge their shared uploads once');
  source.attributes.position.array[0] = 7; source.attributes.position.needsUpdate = true;
  const next = capture(7, ['position']);
  assert.notEqual(next.geometry, positions.geometry);
  assert.equal(next.geometry.attributes.position.array[0], 7);
  assert.equal(positions.geometry.attributes.position.array[0], 0);
  assert.equal(capture(8, []).geometry, empty.geometry, 'unused uploads do not invalidate the vertex-index view');
  const nextBoth = capture(9, ['position', 'normal']);
  assert.equal(nextBoth.geometry.attributes.position.array, next.geometry.attributes.position.array);
  assert.equal(both.geometry.attributes.position.array[0], 0);
  assert.equal(capture(10, ['position']).geometry, next.geometry);
  for (const packet of packets) packet.release();
  assert.equal(owner.diagnostics.allocatedBytes, 72, 'retired upload generations leave the byte budget');
  source.dispose(); assert.equal(owner.diagnostics.allocatedBytes, 0);
});

test('layout variant caching stays bounded while accepted views survive eviction and disposal', t => {
  const owner = histories(t), source = geometry(), first = owner.capture(source, 1);
  const firstGeometry = first.geometry; first.release();
  let recent;
  for (let i = 1; i <= 32; i++) {
    source.setDrawRange(i, 1);
    const packet = owner.capture(source, i + 1); recent = packet.geometry; packet.release();
  }
  assert.throws(() => first.retain(), {code: 'THREE_NODE_BUNDLE_GEOMETRY_RELEASED'});
  const kept = owner.capture(source, 34);
  assert.equal(kept.geometry, recent); assert.equal(owner.diagnostics.allocatedBytes, 36);
  source.setDrawRange(0, Infinity);
  const recreated = owner.capture(source, 35); assert.notEqual(recreated.geometry, firstGeometry);
  owner.dispose(); assert.equal(owner.diagnostics.allocatedBytes, 36);
  assert.deepEqual(kept.geometry.drawRange, {start: 32, count: 1});
  kept.release(); recreated.release(); assert.equal(owner.diagnostics.allocatedBytes, 0);
});

test('cached layout variants do not pin superseded uploads against the history byte budget', t => {
  const owner = histories(t, {maxBytes: 72}), source = geometry(), attribute = source.attributes.position;
  owner.capture(source, 0).release();
  for (let i = 1; i <= 12; i++) {
    source.setDrawRange(i, 1); attribute.array[0] = i; attribute.needsUpdate = true;
    const current = owner.capture(source, i);
    assert.equal(current.geometry.attributes.position.array[0], i); current.release();
    owner.capture(source, i, []).release();
    assert.equal(owner.diagnostics.allocatedBytes, 36, 'only the current upload remains without accepted older leases');
  }
  owner.dispose(); assert.equal(owner.diagnostics.allocatedBytes, 0);
});

test('disposing a geometry invalidates shared attributes that were unused by its own shader', t => {
  const owner = histories(t), a = geometry(), b = geometry();
  const color = new T.Float32BufferAttribute(Array(9).fill(.25), 3);
  a.setAttribute('color', color); b.setAttribute('color', color);
  const first = owner.capture(a, 1, ['position']), shared = owner.capture(b, 1, ['position', 'color']);
  color.array.fill(.75); a.dispose();
  const next = owner.capture(b, 2, ['position', 'color']);
  assert.deepEqual([...shared.geometry.attributes.color.array], Array(9).fill(.25));
  assert.deepEqual([...next.geometry.attributes.color.array], Array(9).fill(.75));
  first.release(); shared.release(); next.release();
});

test('interleaved, integer, index and instance layouts reach the existing GPU geometry owner', t => {
  const owner = histories(t), source = new T.InstancedBufferGeometry();
  const data = new T.InterleavedBuffer(new Float32Array([0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0]), 6);
  source.setAttribute('position', new T.InterleavedBufferAttribute(data, 3, 0));
  source.setAttribute('normal', new T.InterleavedBufferAttribute(data, 3, 3));
  source.setAttribute('ids', new T.InstancedBufferAttribute(new Uint16Array([4, 8, 12, 16]), 2, false, 3));
  source.setIndex(new T.BufferAttribute(new Uint32Array([0, 1]), 1));
  const captured = owner.capture(source, 1), view = captured.geometry;
  assert.equal(view.attributes.position.data, view.attributes.normal.data);
  assert.notEqual(view.attributes.position.data, data);
  assert.equal(view.attributes.normal.offset, 3); assert.equal(view.attributes.position.data.stride, 6);
  assert.equal(view.attributes.ids.meshPerAttribute, 3);
  assert.ok(source.attributes.ids.array instanceof Uint32Array, 'native first upload promotes the public separate integer stream');
  assert.ok(view.attributes.ids.array instanceof Uint32Array); assert.ok(view.index.array instanceof Uint32Array);
  assert.equal(captured.bytes, 72); assert.equal(owner.diagnostics.allocatedBytes, 72);
  const device = geometryDevice(), gpu = createGpuProgramGeometry(device, view, [...positionProgram,
    {name: 'normal', location: 1, locations: 1, components: 3, scalar: 'float'},
    {name: 'ids', location: 2, locations: 1, components: 2, scalar: 'uint'}], {attributeTypes: 'webgpu'});
  t.after(() => gpu.dispose());
  const snapshot = programGeometrySnapshot(gpu, device);
  assert.equal(snapshot.layouts[0].arrayStride, 24); assert.equal(snapshot.layouts[1].stepMode, 'instance');
  assert.equal(snapshot.instanceCapacity, 2, 'native WebGPU ignores source instance divisors');
  assert.equal(snapshot.indexFormat, 'uint32'); assert.equal(snapshot.vertexCount, 2);
  assert.deepEqual([...new Uint32Array(snapshot.vertexBuffers[1].data)], [4, 8, 12, 16]);
  data.array.fill(99); data.needsUpdate = true; gpu.update();
  assert.equal(new Float32Array(snapshot.vertexBuffers[0].data)[0], 0, 'later source edits cannot change the accepted view');
  captured.release();
});

test('private generated streams and half-float flags join ordinary attributes without rewriting source arrays', t => {
  const owner = histories(t), source = geometry(), original = source.attributes.position.array;
  const generated = new T.InstancedBufferAttribute(new Float32Array([1, 2, 3, 4]), 4);
  const half = new T.Float16BufferAttribute(new Uint16Array([0x3c00, 0x4000, 0x4200]), 1);
  const program = {geometry: source, get attributes() { return {...source.attributes, generated, half}; },
    index: new T.BufferAttribute(new Uint16Array([0, 1, 2]), 1), drawRange: source.drawRange};
  const a = owner.capture(program, 1);
  generated.array = new Float32Array([5, 6, 7, 8]); generated.needsUpdate = true;
  source.attributes.position.array[0] = 9; source.attributes.position.needsUpdate = true;
  const b = owner.capture(program, 2);
  assert.deepEqual([...a.geometry.attributes.generated.array], [1, 2, 3, 4]);
  assert.deepEqual([...b.geometry.attributes.generated.array], [5, 6, 7, 8]);
  assert.equal(a.geometry.attributes.position.array[0], 0); assert.equal(b.geometry.attributes.position.array[0], 9);
  assert.equal(source.attributes.position.array, original);
  assert.equal(b.geometry.attributes.half.isFloat16BufferAttribute, true);
  assert.deepEqual([...b.geometry.attributes.half.array], [...half.array]);
  assert.ok(b.geometry.index.array instanceof Uint16Array);
  a.release(); b.release();
});

test('queued generations and independent retain leases share the bounded history budget', t => {
  const owner = histories(t, {maxBytes: 72}), source = geometry(), a = owner.capture(source, 1), held = a.retain();
  a.release(); a.release();
  const another = a.retain(); another.release();
  source.attributes.position.array[0] = 4; source.attributes.position.needsUpdate = true;
  const b = owner.capture(source, 2);
  assert.equal(owner.diagnostics.allocatedBytes, 72);
  source.attributes.position.array[0] = 8; source.attributes.position.addUpdateRange(0, 1); source.attributes.position.needsUpdate = true;
  assert.throws(() => owner.capture(source, 3), {code: 'THREE_NODE_BUNDLE_GEOMETRY_LIMIT'});
  assert.deepEqual(source.attributes.position.updateRanges, [{start: 0, count: 1}]);
  assert.equal(held.geometry.attributes.position.array[0], 0);
  held.release(); assert.equal(owner.diagnostics.allocatedBytes, 36);
  assert.throws(() => a.retain(), {code: 'THREE_NODE_BUNDLE_GEOMETRY_RELEASED'});
  const c = owner.capture(source, 3);
  assert.equal(c.geometry.attributes.position.array[0], 8); assert.equal(b.geometry.attributes.position.array[0], 4);
  b.release(); c.release(); owner.dispose(); assert.equal(owner.diagnostics.allocatedBytes, 0);
});

test('source disposal forwards residency events while accepted data survives and later captures start fresh', t => {
  const owner = histories(t), source = geometry(), first = owner.capture(source, 1), device = geometryDevice();
  const gpu = createGpuProgramGeometry(device, first.geometry, positionProgram, {attributeTypes: 'webgpu'});
  t.after(() => gpu.dispose());
  source.attributes.position.array[0] = 7;
  source.dispose();
  assert.throws(() => programGeometrySnapshot(gpu, device), {code: 'GEOMETRY_GPU_RELEASED'});
  assert.equal(first.geometry.attributes.position.array[0], 0);
  gpu.update(); assert.equal(new Float32Array(programGeometrySnapshot(gpu, device).vertexBuffers[0].data)[0], 0);
  const next = owner.capture(source, 2);
  assert.equal(next.geometry.attributes.position.array[0], 7);
  owner.dispose(); assert.equal(owner.diagnostics.allocatedBytes, 72, 'accepted leases survive owner disposal');
  first.release(); next.release(); assert.equal(owner.diagnostics.allocatedBytes, 0);
  assert.throws(() => owner.capture(source, 3), {code: 'THREE_NODE_BUNDLE_GEOMETRY_DISPOSED'});
});

test('shared refresh follows uploaded generations while freezing layouts and allocation boundaries', t => {
  const owner = histories(t), source = geometry(), attribute = source.attributes.position;
  const alias = new T.BufferGeometry().setAttribute('position', attribute);
  source.setDrawRange(1, 2); const first = owner.capture(source, 1);
  const empty = owner.capture(source, 1, []);
  assert.equal(first.refreshUploaded(true), null);
  attribute.array.fill(7); attribute.addUpdateRange(0, 1); attribute.needsUpdate = true;
  assert.equal(first.refreshUploaded(), null, 'a CPU edit alone does not publish an image');
  // A version getter can reenter after the range was uploaded, before the
  // alias finishes capturing its own layout. It must see the new image.
  const version = attribute.version;
  let during;
  Object.defineProperty(attribute, 'version', {configurable: true, get() {
    if (!attribute.updateRanges.length && during === undefined) during = first.refreshUploaded(true);
    return version;
  }});
  const uploaded = owner.capture(alias, 2);
  Object.defineProperty(attribute, 'version', {writable: true, value: version});
  assert.equal(during.geometry.attributes.position.getX(0), 7);
  assert.equal(during.geometry.attributes.position.getY(0), 0);
  during.release();
  source.setDrawRange(0, 1); attribute.itemSize = 1; attribute.count = 9;
  const refreshed = first.refreshUploaded(true), reused = first.refreshUploaded(true);
  assert.equal(refreshed.geometry, reused.geometry, 'unchanged refreshes reuse private geometry identities');
  assert.equal(refreshed.geometry.attributes.position.itemSize, 3);
  assert.equal(refreshed.geometry.attributes.position.count, 3);
  assert.deepEqual(refreshed.geometry.drawRange, {start: 1, count: 2});
  assert.deepEqual([...refreshed.geometry.attributes.position.array], [7, 0, 0, 1, 0, 0, 0, 1, 0]);
  assert.deepEqual(first.geometry.attributes.position.array, new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]));
  attribute.itemSize = 3; attribute.count = 3; attribute.array.fill(9); alias.dispose();
  assert.equal(refreshed.refreshUploaded(), null);
  const replacement = owner.capture(alias, 3);
  assert.equal(refreshed.refreshUploaded(true), null, 'new allocations do not rewrite already recorded bindings');
  const rebound = refreshed.refreshUploaded();
  assert.deepEqual([...rebound.geometry.attributes.position.array], Array(9).fill(9));
  assert.deepEqual(rebound.geometry.drawRange, {start: 1, count: 2});
  owner.dispose();
  for (const packet of [first, empty, uploaded, refreshed, reused, replacement, rebound]) packet.release();
  assert.equal(owner.diagnostics.allocatedBytes, 0);
});

test('invalid ranges, mutable storage layouts and unproven GPU storage inputs fail before publishing new histories', t => {
  const owner = histories(t), source = geometry(), first = owner.capture(source, 1), attribute = source.attributes.position;
  attribute.addUpdateRange(8, 2); attribute.needsUpdate = true;
  assert.throws(() => owner.capture(source, 2), {code: 'THREE_NODE_BUNDLE_GEOMETRY_ATTRIBUTE'});
  assert.equal(owner.diagnostics.allocatedBytes, 36);
  attribute.clearUpdateRanges(); attribute.array = new Float32Array(12); attribute.count = 4;
  assert.throws(() => owner.capture(source, 2), {code: 'THREE_NODE_BUNDLE_GEOMETRY_CHANGED'});
  const storage = geometry(); storage.attributes.position.isStorageBufferAttribute = true;
  assert.throws(() => owner.capture(storage, 2), {code: 'THREE_NODE_BUNDLE_GEOMETRY_ATTRIBUTE'});
  assert.equal(first.geometry.attributes.position.count, 3); first.release();
});

test('immutable geometry retains captured GPU versions without copying simulation arrays or changing CPU histories', async t => {
  const owner = histories(t), source = geometry(), device = geometryDevice();
  const storage = new T.StorageInstancedBufferAttribute(new Float32Array([1,2,3,0,4,5,6,0]), 4);
  const publication = createComputeAttributeOwner(device); t.after(() => publication.dispose());
  const buffer = device.createBuffer({size: storage.array.byteLength, usage: 128 | 32});
  let waits = 0;
  const publish = () => publication.publish(storage, buffer, storage.array, storage.version,
    () => {}, () => { waits++; return Promise.resolve(); });
  publish();
  const mutableView = Object.create(storage);
  captureComputeAttributeView(device, storage, mutableView).install();
  const program = {geometry: source, attributes: {...source.attributes, offsets: mutableView}, drawRange: source.drawRange};
  const first = owner.capture(program, 1), firstView = first.geometry.attributes.offsets;
  assert.notEqual(firstView, mutableView); assert.ok(Object.isFrozen(firstView));
  assert.equal(firstView.array, storage.array, 'GPU metadata retains the source identity without a CPU clone');
  assert.equal(first.bytes, 36); assert.equal(owner.diagnostics.allocatedBytes, 36);
  const firstGpu = computeAttributeSnapshot(device, firstView);
  assert.equal(firstGpu.buffer, buffer); assert.equal(firstGpu.arrayStride, 16);

  storage.array.fill(7); storage.needsUpdate = true;
  captureComputeAttributeView(device, storage, mutableView).install();
  const second = owner.capture(program, 2), secondView = second.geometry.attributes.offsets;
  assert.notEqual(second.geometry, first.geometry); assert.notEqual(secondView, firstView);
  assert.equal(firstView.version, 0); assert.equal(secondView.version, 1);
  assert.equal(first.geometry.attributes.position.array, second.geometry.attributes.position.array);
  assert.equal(owner.diagnostics.allocatedBytes, 36, 'storage bytes do not consume the CPU snapshot budget');
  assert.throws(() => computeAttributeSnapshot(device, secondView), {code: 'COMPUTE_ATTRIBUTE_UNPREPARED'});
  assert.equal(computeAttributeSnapshot(device, firstView).buffer, buffer);
  publish();
  assert.equal(computeAttributeSnapshot(device, secondView).buffer, buffer);
  assert.throws(() => firstGpu.assertCurrent(), {code: 'COMPUTE_ATTRIBUTE_UNPREPARED'});
  await firstGpu.whenIdle(); assert.equal(waits, 1, 'retirement waits the old allocation without reading an obsolete content version');
  captureComputeAttributeView(device, storage, mutableView).install();
  const warm = owner.capture(program, 3);
  assert.equal(warm.geometry, second.geometry, 'unchanged storage proofs preserve native geometry cache identity');
  assert.equal(device.writes.length, 0, 'metadata capture never uploads CPU simulation arrays');
  for (const frame of [first, second, warm]) frame.release();
});

test('GPU view proofs retain accepted shape and reject forged or nonscalar index uses', t => {
  const owner = histories(t), source = geometry(), device = geometryDevice();
  const storage = new T.StorageBufferAttribute(new Uint32Array([1,2,3,4,5,6,7,8]), 4);
  const publication = createComputeAttributeOwner(device); t.after(() => publication.dispose());
  const buffer = device.createBuffer({size: storage.array.byteLength, usage: 128 | 32});
  publication.publish(storage, buffer, storage.array, 0, () => {}, () => Promise.resolve());
  const view = Object.create(storage), forged = Object.create(storage);
  captureComputeAttributeView(device, storage, view).install();
  Object.assign(forged, view);
  assert.equal(snapshotComputeAttributeView(forged), null);
  source.setAttribute('indicesAsVertex', forged);
  assert.throws(() => owner.capture(source, 1), {code: 'THREE_NODE_BUNDLE_GEOMETRY_ATTRIBUTE'});
  assert.equal(owner.diagnostics.allocatedBytes, 0);
  source.setAttribute('indicesAsVertex', view);
  view.count = 99; view.itemSize = 1; view.array = new Uint32Array(99);
  const accepted = owner.capture(source, 1), captured = accepted.geometry.attributes.indicesAsVertex;
  assert.equal(captured.count, 2); assert.equal(captured.itemSize, 4); assert.equal(captured.array, storage.array);
  assert.equal(computeAttributeSnapshot(device, captured, {integer: true}).buffer, buffer);
  assert.throws(() => computeAttributeSnapshot(geometryDevice(), captured, {integer: true}), {code: 'COMPUTE_ATTRIBUTE_OWNER'});
  source.setIndex(view);
  assert.throws(() => owner.capture(source, 2), {code: 'THREE_NODE_BUNDLE_GEOMETRY_ATTRIBUTE'});
  assert.equal(owner.diagnostics.allocatedBytes, 36); accepted.release();
});

for (const Type of [Int8Array, Uint8Array, Int16Array, Uint16Array,
  ...(typeof Float16Array === 'function' ? [Float16Array] : [])]) for (const components of [2, 3, 4])
for (const interleaved of [false, true])
test(`native ${Type.name} vec${components} ${interleaved ? 'interleaved' : 'separate'} ranges match pinned upload bytes`, t => {
  const owner = histories(t), source = new T.BufferGeometry(), device = geometryDevice(), records = new Map();
  const backend = {device, get(key) { if (!records.has(key)) records.set(key, {}); return records.get(key); }};
  const uploader = new SourceWebGPUAttributeUtils(backend), stride = interleaved ? 8 : components, offset = interleaved ? 4 : 0;
  const make = () => {
    const array = new Type(new ArrayBuffer((4 * stride + 8) * Type.BYTES_PER_ELEMENT), 4 * Type.BYTES_PER_ELEMENT, 4 * stride);
    for (let i = 0; i < array.length; i++) array[i] = i + 10;
    const normalized = typeof Float16Array !== 'function' || Type !== Float16Array;
    return interleaved ? new T.InterleavedBufferAttribute(new T.InterleavedBuffer(array, stride), components, offset, normalized)
      : new T.BufferAttribute(array, components, normalized);
  };
  const reference = make(), attribute = make(), referenceOwner = interleaved ? reference.data : reference;
  const inputOwner = interleaved ? attribute.data : attribute, original = reference.array, initial = [...original], packets = [];
  source.setAttribute('value', attribute);
  const padded = !interleaved && components * Type.BYTES_PER_ELEMENT % 4 !== 0;
  const firstRange = padded ? {start: 1, count: 0} : {start: offset, count: 4 / Type.BYTES_PER_ELEMENT};
  for (const target of [referenceOwner, inputOwner]) target.addUpdateRange(firstRange.start, firstRange.count);
  uploader.createAttribute(reference, 32);
  const layout = uploader.createShaderVertexBuffers({getAttributes: () => [reference]})[0];
  assert.equal(layout.arrayStride, interleaved ? stride * Type.BYTES_PER_ELEMENT : Math.ceil(components * Type.BYTES_PER_ELEMENT / 4) * 4);
  assert.equal(layout.attributes[0].offset, offset * Type.BYTES_PER_ELEMENT);
  if (typeof Float16Array === 'function' && Type === Float16Array)
    assert.equal(layout.attributes[0].format, `float16x${components === 3 ? 4 : components}`);
  const compare = renderId => {
    const packet = owner.capture(source, renderId, ['value']); packets.push(packet);
    const gpu = new Type(backend.get(referenceOwner).buffer.data), raw = [];
    if (interleaved) raw.push(...gpu.slice(0, attribute.array.length));
    else for (let vertex = 0; vertex < attribute.count; vertex++)
      raw.push(...gpu.slice(vertex * layout.arrayStride / Type.BYTES_PER_ELEMENT,
        vertex * layout.arrayStride / Type.BYTES_PER_ELEMENT + components));
    assert.deepEqual([...packet.geometry.attributes.value.array], raw);
    return packet;
  };
  const first = compare(1);
  assert.deepEqual(inputOwner.updateRanges, [firstRange], 'first upload keeps ranges, including empty interior ranges');
  for (const target of [referenceOwner, inputOwner]) { target.array.fill(70); target.needsUpdate = true; }
  uploader.updateAttribute(reference); compare(2);
  assert.deepEqual(inputOwner.updateRanges, []); assert.deepEqual(referenceOwner.updateRanges, []);
  assert.deepEqual([...first.geometry.attributes.value.array], initial, 'accepted older bytes remain immutable');
  const range = padded ? {start: components - 1, count: 2} : {start: offset, count: 4 / Type.BYTES_PER_ELEMENT};
  for (const target of [referenceOwner, inputOwner]) {
    target.array.fill(90); target.addUpdateRange(range.start, range.count); target.needsUpdate = true;
  }
  const held = compare(2);
  assert.deepEqual(inputOwner.updateRanges, [range], 'one upload per logical render retains later pending ranges');
  uploader.updateAttribute(reference); const updated = compare(3);
  assert.notEqual(updated.geometry, held.geometry);
  assert.deepEqual(inputOwner.updateRanges, []);
  if (padded) {
    for (const target of [referenceOwner, inputOwner]) {
      target.array.fill(110); target.addUpdateRange(components, 0); target.needsUpdate = true;
    }
    uploader.updateAttribute(reference);
    assert.deepEqual(compare(4).geometry.attributes.value.array, updated.geometry.attributes.value.array,
      'an empty range at a vertex boundary uploads no components');
  }
  assert.equal(reference.array, original); assert.equal(reference.itemSize, components, 'native padding stays private');
  for (const packet of packets) packet.release();
});

for (const Type of [Uint8Array, Uint16Array])
test(`native raw interleaved ${Type.name} joints preserve pinned uploads and source range alignment`, t => {
  const owner = histories(t), geometry = new T.BufferGeometry(), device = geometryDevice(), records = new Map();
  const backend = {device, get(key) { if (!records.has(key)) records.set(key, {}); return records.get(key); }};
  const uploader = new SourceWebGPUAttributeUtils(backend);
  const make = () => new T.InterleavedBufferAttribute(new T.InterleavedBuffer(new Type(
    [0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0]), 8), 4, 4);
  const reference = make(), attribute = make(), input = attribute.data, source = reference.data, packets = [];
  geometry.setAttribute('skinIndex', attribute); uploader.createAttribute(reference, 32);
  const compare = id => {
    const packet = owner.capture(geometry, id, ['skinIndex']); packets.push(packet);
    assert.deepEqual(packet.geometry.attributes.skinIndex.array, new Type(backend.get(source).buffer.data));
    return packet;
  };
  const first = compare(1);
  for (const target of [input, source]) {
    target.array.fill(7); target.array.set([1,0,0,0], 4); target.addUpdateRange(4,4); target.needsUpdate = true;
  }
  uploader.updateAttribute(reference); compare(2);
  assert.deepEqual([...first.geometry.attributes.skinIndex.array], [0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0]);
  input.addUpdateRange(5,1); input.needsUpdate = true;
  assert.throws(() => owner.capture(geometry, 3, ['skinIndex']), /four-byte offsets and sizes/);
  assert.deepEqual(input.updateRanges, [{start:5,count:1}], 'invalid narrow writes do not consume pending updates');
  for (const packet of packets) packet.release();
});

test('native unpadded normalized ranges preserve first-upload behavior and refuse source-invalid alignment', t => {
  const owner = histories(t), source = new T.BufferGeometry();
  const attribute = new T.BufferAttribute(new Uint8Array([10, 20, 30, 40]), 4, true);
  source.setAttribute('color', attribute); attribute.addUpdateRange(1, 1);
  const record = {}, uploader = new SourceWebGPUAttributeUtils({device: geometryDevice(), get: () => record});
  uploader.createAttribute(attribute, 32);
  const first = owner.capture(source, 1); assert.deepEqual(attribute.updateRanges, [{start: 1, count: 1}]);
  attribute.array.fill(90); attribute.needsUpdate = true;
  assert.throws(() => uploader.updateAttribute(attribute), 'source queue rejects the same unaligned write');
  assert.throws(() => owner.capture(source, 2), {code: 'THREE_NODE_BUNDLE_GEOMETRY_ATTRIBUTE'});
  assert.deepEqual(attribute.updateRanges, [{start: 1, count: 1}]);
  assert.deepEqual([...first.geometry.attributes.color.array], [10, 20, 30, 40]);
  attribute.clearUpdateRanges(); attribute.addUpdateRange(0, 4);
  const next = owner.capture(source, 2); assert.deepEqual([...next.geometry.attributes.color.array], [90, 90, 90, 90]);
  assert.deepEqual(attribute.updateRanges, []); first.release(); next.release();
});

for (const components of [2, 4]) test(`native Float16Array vec${components} preserves source update alignment`,
  {skip: typeof Float16Array !== 'function'}, t => {
    const owner = histories(t), source = new T.BufferGeometry();
    const attribute = new T.BufferAttribute(new Float16Array(components * 2).fill(.25), components);
    const reference = attribute.clone();
    source.setAttribute('value', attribute);
    for (const input of [reference, attribute]) input.addUpdateRange(1, 1);
    const record = {}, uploader = new SourceWebGPUAttributeUtils({device: geometryDevice(), get: () => record});
    uploader.createAttribute(reference, 32);
    const first = owner.capture(source, 1);
    for (const input of [reference, attribute]) { input.array.fill(.75); input.needsUpdate = true; }
    assert.throws(() => uploader.updateAttribute(reference), 'the source rejects this unaligned two-byte write');
    assert.throws(() => owner.capture(source, 2), {code: 'THREE_NODE_BUNDLE_GEOMETRY_ATTRIBUTE'});
    assert.deepEqual(attribute.updateRanges, [{start: 1, count: 1}]);
    assert.deepEqual([...first.geometry.attributes.value.array], Array(components * 2).fill(.25));
    for (const input of [reference, attribute]) { input.clearUpdateRanges(); input.addUpdateRange(0, 2); }
    uploader.updateAttribute(reference);
    const next = owner.capture(source, 2);
    assert.deepEqual([...next.geometry.attributes.value.array], [...new Float16Array(record.buffer.data)]);
    assert.deepEqual(attribute.updateRanges, []); first.release(); next.release();
  });

for (const [Type, before, after] of [[Uint8Array, 3, 4], [Uint8Array, 4, 3], [Uint8Array, 2, 3], [Int16Array, 3, 2]])
test(`native ${Type.name} resident ${before}-to-${after} component padding changes require a new owner`, t => {
  const owner = histories(t), source = new T.BufferGeometry(), attribute = new T.BufferAttribute(new Type(12).fill(10), before, true);
  source.setAttribute('value', attribute); const first = owner.capture(source, 1);
  attribute.itemSize = after; attribute.count = 12 / after; attribute.array.fill(90);
  attribute.addUpdateRange(0, 4); attribute.needsUpdate = true;
  assert.throws(() => owner.capture(source, 2), {code: 'THREE_NODE_BUNDLE_GEOMETRY_CHANGED'});
  assert.deepEqual(attribute.updateRanges, [{start: 0, count: 4}]);
  assert.deepEqual([...first.geometry.attributes.value.array], Array(12).fill(10));
  source.setAttribute('value', new T.BufferAttribute(attribute.array, after, true));
  const replaced = owner.capture(source, 2);
  assert.deepEqual([...replaced.geometry.attributes.value.array], Array(12).fill(90));
  first.release(); replaced.release();
});

for (const Type of [Float32Array, Uint16Array])
test(`native ${Type.name} unpadded reinterpretation retains its legal raw layout`, t => {
  const owner = histories(t), source = new T.BufferGeometry(), normalized = Type === Uint16Array;
  const attribute = new T.BufferAttribute(new Type(12).fill(10), normalized ? 2 : 3, normalized);
  source.setAttribute('value', attribute); const first = owner.capture(source, 1);
  attribute.itemSize = 4; attribute.count = 3; attribute.array.fill(90); attribute.needsUpdate = true;
  const next = owner.capture(source, 2);
  assert.deepEqual([...next.geometry.attributes.value.array], Array(12).fill(90));
  assert.deepEqual([...first.geometry.attributes.value.array], Array(12).fill(10));
  first.release(); next.release();
});

test('captured scalar storage indices keep accepted topology without copying CPU bytes', t => {
  const owner = histories(t), source = geometry(), device = geometryDevice();
  const indices = new T.StorageBufferAttribute(new Uint32Array([0, 1, 2]), 1);
  const publication = createComputeAttributeOwner(device); t.after(() => publication.dispose());
  const buffer = device.createBuffer({size: indices.array.byteLength, usage: 128 | 32 | 16});
  publication.publish(indices, buffer, indices.array, 0, () => {}, () => Promise.resolve());
  const mutable = Object.create(indices);
  captureComputeAttributeView(device, indices, mutable).install(); source.setIndex(mutable);
  // Accepted metadata belongs to the captured proof, not this mutable adapter.
  mutable.array = new Uint32Array(12); mutable.itemSize = 4; mutable.count = 3; mutable.version = 99;
  const packet = owner.capture(source, 1), accepted = packet.geometry.index;
  assert.ok(Object.isFrozen(accepted)); assert.notEqual(accepted, mutable);
  assert.equal(accepted.array, indices.array); assert.equal(accepted.itemSize, 1); assert.equal(accepted.count, 3);
  assert.equal(accepted.version, 0); assert.equal(packet.bytes, 36); assert.equal(owner.diagnostics.allocatedBytes, 36);
  const gpu = createGpuProgramGeometry(device, packet.geometry, positionProgram, {attributeTypes: 'webgpu'});
  t.after(() => gpu.dispose());
  const snapshot = programGeometrySnapshot(gpu, device);
  assert.equal(snapshot.indexBuffer, buffer); assert.equal(snapshot.indexFormat, 'uint32');
  assert.equal(snapshot.indexCount, 3); assert.equal(snapshot.readIndex, null);
  assert.equal(device.writes.filter(write => write.buffer === buffer).length, 0);
  packet.release(); gpu.dispose(); assert.equal(buffer.destroyed, false);
});

test('raw scalar storage indices acquire stable views through the renderer capture owner', t => {
  const owner = histories(t), source = geometry(), device = geometryDevice();
  const indices = new T.StorageBufferAttribute(new Uint32Array([0, 1, 2]), 1);
  source.setIndex(indices);
  assert.throws(() => owner.capture(source, 1), /renderer storage owner/);
  assert.equal(owner.diagnostics.allocatedBytes, 0, 'an uncaptured index cannot publish CPU histories');
  const seen = [];
  const capture = (attribute, view) => {
    seen.push({attribute, view}); return captureComputeAttributeView(device, attribute, view);
  };
  const first = owner.capture(source, 1, null, capture), warm = owner.capture(source, 2, null, capture);
  assert.equal(first.geometry, warm.geometry); assert.equal(seen.length, 2);
  assert.equal(seen[0].attribute, indices); assert.equal(seen[0].view, seen[1].view);
  indices.array.fill(2); indices.needsUpdate = true;
  const next = owner.capture(source, 3, null, capture);
  assert.equal(seen[2].view, seen[0].view); assert.notEqual(next.geometry, first.geometry);
  assert.equal(first.geometry.index.version, 0); assert.equal(next.geometry.index.version, 1);
  assert.equal(next.geometry.attributes.position.array, first.geometry.attributes.position.array);
  assert.equal(owner.diagnostics.allocatedBytes, 36, 'GPU index bytes never enter the CPU history budget');
  for (const packet of [first, warm, next]) packet.release();
});

test('storage index refresh follows final admitted versions and preserves accepted CPU generations and ranges', t => {
  const owner = histories(t), source = geometry(), device = geometryDevice();
  const indices = new T.StorageBufferAttribute(new Uint32Array([0, 1, 2]), 1);
  source.setIndex(indices); source.setDrawRange(1, 2);
  const publication = createComputeAttributeOwner(device); t.after(() => publication.dispose());
  const buffer = device.createBuffer({size: indices.array.byteLength, usage: 128 | 32 | 16});
  publication.publish(indices, buffer, indices.array, 0, () => {}, () => Promise.resolve());
  const packet = owner.capture(source, 1, null, (attribute, view) => captureComputeAttributeView(device, attribute, view));
  const oldIndex = packet.geometry.index, oldGpu = computeAttributeSnapshot(device, oldIndex, {index: true});
  const oldPositions = packet.geometry.attributes.position;
  source.attributes.position.array.fill(99); source.setDrawRange(0, 1);
  indices.needsUpdate = true;
  const refresh = attribute => refreshComputeAttributeView(device, indices, attribute, 1);
  const updated = packet.refreshStorage(refresh), warm = packet.refreshStorage(refresh);
  assert.ok(updated); assert.equal(warm.geometry, updated.geometry);
  assert.equal(updated.geometry.attributes.position, oldPositions);
  assert.deepEqual(updated.geometry.drawRange, {start: 1, count: 2});
  assert.equal(updated.geometry.index.version, 1); assert.equal(oldIndex.version, 0);
  assert.equal(updated.bytes, 36); assert.equal(owner.diagnostics.allocatedBytes, 36);
  assert.throws(() => computeAttributeSnapshot(device, updated.geometry.index, {index: true}), /UNPREPARED/);
  oldGpu.assertCurrent();
  publication.publish(indices, buffer, indices.array, 1, () => {}, () => Promise.resolve());
  assert.equal(computeAttributeSnapshot(device, updated.geometry.index, {index: true}).buffer, buffer);
  assert.throws(() => oldGpu.assertCurrent(), /UNPREPARED/);
  assert.equal(updated.refreshStorage(refresh), null);
  owner.dispose(); assert.equal(owner.diagnostics.allocatedBytes, 36);
  for (const lease of [packet, updated, warm]) lease.release();
  assert.equal(owner.diagnostics.allocatedBytes, 0);
});

test('native storage index capture rejects signed and nonscalar profiles before invoking its upload owner', t => {
  const owner = histories(t), source = geometry(); let captures = 0;
  const capture = () => { captures++; throw new Error('unexpected upload capture'); };
  for (const [array, itemSize] of [[new Int16Array([0, 1, -1]), 1], [new Int32Array(3), 1],
    [new Float32Array(3), 1], [new Uint32Array(6), 2]]) {
    source.setIndex(new T.StorageBufferAttribute(array, itemSize));
    assert.throws(() => owner.capture(source, 1, null, capture), /fixed scalar unsigned/);
  }
  assert.equal(captures, 0); assert.equal(owner.diagnostics.allocatedBytes, 0);
});

test('replay keeps the recorded vertex selection until re-recording even as the index changes', t => {
  const bundles = createThreeNodeBundles(T), source = geometry().setIndex([0, 1, 2]);
  t.after(() => bundles.dispose());
  source.setAttribute('other', new T.Float32BufferAttribute([4, 5, 6], 1));
  let name = 'position', reads = 0;
  const inputs = [{get name() { reads++; return name; }}];
  const capture = (id, recorded) => bundles.captureGeometry(source, null, id, inputs, null, null, null, false, recorded, true);
  const first = capture(1);
  name = 'other';
  const warm = capture(2, first.geometry);
  assert.equal(warm.geometry, first.geometry);
  source.setIndex(null);
  const changed = capture(3, first.geometry);
  assert.equal(changed.geometry.index, null);
  assert.deepEqual(Object.keys(changed.geometry.attributes), ['position']);
  assert.equal(reads, 1, 'only recording selects shader inputs');
  const recorded = capture(4);
  assert.deepEqual(Object.keys(recorded.geometry.attributes), ['other']);
  name = 'position';
  source.setIndex([2, 0, 1]);
  const indexed = capture(5, recorded.geometry);
  const repeated = capture(6, recorded.geometry);
  assert.equal(indexed.geometry.index.array[0], 2);
  assert.deepEqual(Object.keys(indexed.geometry.attributes), ['other']);
  assert.equal(repeated.geometry, indexed.geometry);
  assert.equal(reads, 2);
  for (const packet of [first, warm, changed, recorded, indexed, repeated]) packet.release();
});

test('source bundle capture forwards the index upload owner after generated attributes are installed', t => {
  const bundles = createThreeNodeBundles(T), source = geometry(), device = geometryDevice();
  t.after(() => bundles.dispose());
  const indices = new T.StorageBufferAttribute(new Uint32Array([0, 1, 2]), 1);
  source.setIndex(indices);
  const order = [], attributes = {install() { order.push('attributes'); }};
  const packet = bundles.captureGeometry(source, attributes, 1, positionProgram, (attribute, view, index) => {
    order.push('index'); assert.equal(attribute, indices); assert.equal(index, true);
    return captureComputeAttributeView(device, attribute, view);
  });
  assert.deepEqual(order, ['attributes', 'index']);
  assert.ok(packet.geometry.index.isStorageBufferAttribute);
  assert.equal(packet.geometry.index.version, 0);
  assert.deepEqual(Object.keys(packet.geometry.attributes), ['position']);
  assert.equal(packet.bytes, 36);
  const retained = packet.retain(); packet.release(); bundles.dispose();
  assert.equal(retained.geometry.index.count, 3, 'a queued packet retains its index metadata after bundle retirement');
  retained.release();
});

test('public index promotion converts restart on first upload only and respects the capture budget', t => {
  const source = geometry().setIndex(new T.BufferAttribute(new Uint16Array([0, 1, 0xffff]), 1));
  const index = source.index, original = index.array;
  const small = histories(t, {maxBytes: 47});
  assert.throws(() => small.capture(source, 1), {code: 'THREE_NODE_BUNDLE_GEOMETRY_LIMIT'});
  assert.equal(index.array, original);
  const owner = histories(t), first = owner.capture(source, 1);
  assert.equal(source.index, index);
  assert.deepEqual(index.array, new Uint32Array([0, 1, 0xffffffff]));
  assert.equal(first.takeUploadedBytes(), 48);
  assert.equal(index.version, 0);
  original[0] = 2;
  index.array[2] = 0xffff;
  index.needsUpdate = true;
  const next = owner.capture(source, 2);
  assert.deepEqual(first.geometry.index.array, new Uint32Array([0, 1, 0xffffffff]));
  assert.deepEqual(next.geometry.index.array, new Uint32Array([0, 1, 0xffff]));
  first.release(); next.release();
});

test('moving vertices keep the captured widened triangle indices until the source requests an index update', t => {
  const owner = histories(t), source = geometry().setIndex([0, 1, 2]), device = geometryDevice();
  const first = owner.capture(source, 1);
  const gpu = createGpuProgramGeometry(device, first.geometry, positionProgram,
    {attributeTypes: 'webgpu', topology: 'triangles', sceneOwnedBuffers: true});
  t.after(() => gpu.dispose());
  const initial = programGeometrySnapshot(gpu, device), writes = device.writes.length;
  assert.equal(initial.indexFormat, 'uint32');
  first.release();

  source.index.array[1] = 0xffff; // Still CPU-only.
  source.attributes.position.setX(0, 5);
  source.attributes.position.needsUpdate = true;
  const moved = owner.capture(source, 2);
  assert.ok(isSameResidencyBundleReplacement(first.geometry, moved.geometry));
  assert.ok(replaceImmutableProgramGeometry(gpu, device, moved.geometry));
  const next = programGeometrySnapshot(gpu, device);
  assert.equal(next.readIndex(1), 1);
  assert.equal(device.writes.length, writes + 1, 'only position requires a queue write');
  assert.equal(next.indexRevision, initial.indexRevision);
  moved.release();

  source.index.needsUpdate = true;
  const changed = owner.capture(source, 3);
  assert.ok(isSameResidencyBundleReplacement(moved.geometry, changed.geometry));
  assert.ok(replaceImmutableProgramGeometry(gpu, device, changed.geometry));
  const last = programGeometrySnapshot(gpu, device);
  assert.equal(device.writes.length, writes + 2);
  assert.equal(last.indexRevision, initial.indexRevision + 1);
  assert.equal(last.readIndex(1), 0xffff, 'a later edit to the widened array is a vertex index');
  changed.release();
});

test('moving positions preserve converted color residency and honor a later color upload', t => {
  const owner = histories(t), source = geometry(), device = geometryDevice();
  const color = new T.Uint8BufferAttribute([255, 0, 0, 0, 255, 0, 0, 0, 255], 3, true);
  source.setAttribute('color', color);
  const program = [...positionProgram, {...positionProgram[0], name: 'color', location: 1}];
  const first = owner.capture(source, 1);
  const gpu = createGpuProgramGeometry(device, first.geometry, program, {attributeTypes: 'webgpu', sceneOwnedBuffers: true});
  t.after(() => gpu.dispose());
  first.release();
  color.array[0] = 0;
  source.attributes.position.setX(0, 2); source.attributes.position.needsUpdate = true;
  const second = owner.capture(source, 2), writes = device.writes.length;
  assert.ok(canReplaceImmutableProgramGeometry(gpu, device, second.geometry));
  assert.ok(replaceImmutableProgramGeometry(gpu, device, second.geometry));
  assert.equal(device.writes.length, writes + 1);
  assert.equal(second.geometry.attributes.color.array[0], 255);
  second.release();
  color.needsUpdate = true;
  const third = owner.capture(source, 3);
  assert.ok(replaceImmutableProgramGeometry(gpu, device, third.geometry));
  assert.equal(device.writes.length, writes + 2);
  assert.equal(new Float32Array(device.writes.at(-1).input.buffer)[0], 0);
  third.release();
});

function movingViews(t) {
  const owner = histories(t), device = geometryDevice(), source = geometry();
  const position = new T.BufferAttribute(new Float32Array(3 * 8192), 3);
  source.setAttribute('position', position).setAttribute('normal', position.clone());
  const programs = [positionProgram, [...positionProgram, {...positionProgram[0], name: 'normal', location: 1}]];
  const views = (frame, partial = false) => {
    if (partial) {
      position.array[7] = frame; position.array[8] = 99; position.addUpdateRange(7, 1);
    } else position.array.fill(frame);
    position.needsUpdate = true;
    return programs.map(program => owner.capture(source, frame, program.map(attribute => attribute.name)));
  };
  const handles = views(1).map((lease, i) => {
    const gpu = createGpuProgramGeometry(device, lease.geometry, programs[i], {attributeTypes: 'webgpu', sceneOwnedBuffers: true});
    t.after(() => gpu.dispose()); lease.release();
    return gpu;
  });
  function select(i, pair) {
    assert.ok(replaceImmutableProgramGeometry(handles[i], device, pair[i].geometry));
    pair[i].release();
    return programGeometrySnapshot(handles[i], device).vertexBuffers[0];
  }
  return {device, handles, views, select};
}

test('shadow and color share one immutable vertex upload and split before a different generation', t => {
  const {device, handles, views, select} = movingViews(t);
  const count = device.buffers.length, before = device.writes.length;
  const second = views(2), a = select(0, second), b = select(1, second);
  assert.equal(device.writes.length, before + 1);
  assert.ok(a === b);
  const third = views(3), c = select(1, third);
  assert.ok(c !== a);
  assert.equal(new Float32Array(a.data)[1], 2, 'shadow still owns its earlier image');
  assert.equal(new Float32Array(c.data)[1], 3);
  assert.ok(select(0, third) === c);
  assert.equal(device.writes.length, before + 2);
  assert.equal(device.buffers.length, count);
  handles[1].dispose();
  assert.equal(c.destroyed, false);
  handles[0].dispose();
  assert.ok(device.buffers.every(buffer => buffer.destroyed));
});

test('returning to sparse edits trims the spare against its own last uploaded bytes', t => {
  const {device, views, select} = movingViews(t);
  for (const pair of [views(2), views(3, true)]) {
    select(0, pair); select(1, pair);
  }
  const fourth = views(4, true), before = device.writes.length;
  for (const i of [0, 1]) {
    const buffer = select(i, fourth);
    assert.deepEqual([...new Float32Array(buffer.data, 28, 2)], [4, 2]);
  }
  assert.deepEqual(device.writes.slice(before).map(write => write.input.byteLength), [4, 4]);
});

test('a failed shared vertex upload is reported by both native passes', async t => {
  const {device, handles, views, select} = movingViews(t);
  const second = views(2);
  device.scopeError = {message: 'shared vertex upload failed'};
  select(0, second);
  device.scopeError = null;
  select(1, second);
  await Promise.all(handles.map(handle => assert.rejects(handle.whenIdle(), /shared vertex upload failed/)));
  assert.ok(device.buffers.every(buffer => buffer.destroyed));
});

test('private replacements scope their writes together and surface validation failures outside source hooks', async t => {
  const owner = histories(t), source = geometry(), device = geometryDevice();
  source.setAttribute('normal', source.attributes.position.clone());
  const program = [...positionProgram, {...positionProgram[0], name: 'normal', location: 1}];
  const first = owner.capture(source, 1);
  const gpu = createGpuProgramGeometry(device, first.geometry, program, {attributeTypes: 'webgpu', sceneOwnedBuffers: true});
  t.after(() => gpu.dispose());
  await gpu.whenIdle(); first.release();
  source.attributes.position.setX(0, 5); source.attributes.position.needsUpdate = true;
  source.attributes.normal.setZ(0, 7); source.attributes.normal.needsUpdate = true;
  const second = owner.capture(source, 2), before = device.writes.length;
  const scopes = t.mock.method(device, 'pushErrorScope');
  const listenerDepths = [];
  for (const method of ['removeEventListener', 'addEventListener']) {
    const original = source[method];
    t.mock.method(source, method, function (...args) {
      listenerDepths.push(device.scopes.length);
      return original.apply(this, args);
    });
  }
  device.scopeError = {message: 'invalid replacement'};
  assert.ok(replaceImmutableProgramGeometry(gpu, device, second.geometry));
  assert.equal(device.writes.length, before + 2);
  assert.deepEqual(listenerDepths, [0, 0]);
  assert.equal(device.scopes.length, 0);
  await assert.rejects(gpu.whenIdle(), /invalid replacement/);
  assert.equal(gpu.failed, true);
  assert.equal(scopes.mock.callCount(), 2);
  second.release();
});

test('retired same-residency bundle replacements update GPU buffers in place without reallocating or aliasing live leases', t => {
  const owner = histories(t), source = geometry(), device = geometryDevice();
  source.setAttribute('color', new T.Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1], 3));
  const program = [
    ...positionProgram,
    {name: 'color', location: 1, locations: 1, components: 3, scalar: 'float'},
  ];
  const first = owner.capture(source, 1);
  const gpu = createGpuProgramGeometry(device, first.geometry, program, {attributeTypes: 'webgpu', sceneOwnedBuffers: true});
  t.after(() => gpu.dispose());
  const snap0 = programGeometrySnapshot(gpu, device);
  assert.equal(gpu.diagnostics.allocations, 2);
  const writesBefore = device.writes.length;

  // Mutate position while first lease is STILL live (e.g. BundleGroup or queued render).
  source.attributes.position.array[0] = 5;
  source.attributes.position.needsUpdate = true;
  const second = owner.capture(source, 2);
  assert.equal(isSameResidencyBundleReplacement(first.geometry, second.geometry), false,
    'live leases must never be overwritten in place');

  // Once the previous frame submits and releases its lease, prev is retired and eligible.
  first.release();
  assert.equal(isSameResidencyBundleReplacement(first.geometry, second.geometry), true);
  assert.equal(canReplaceImmutableProgramGeometry(gpu, device, second.geometry), true);
  assert.equal(replaceImmutableProgramGeometry(gpu, device, second.geometry), true);
  const snap1 = programGeometrySnapshot(gpu, device);
  assert.equal(snap1.source, second.geometry);
  assert.equal(gpu.diagnostics.allocations, 2, 'in-place replacement must reuse existing GPU buffers');
  assert.deepEqual(snap1.vertexBuffers, snap0.vertexBuffers);
  // Only position changed; unchanged color attribute must skip redundant queue.writeBuffer.
  assert.equal(device.writes.length, writesBefore + 1);
  const lastWrite = device.writes.at(-1).input;
  assert.equal(new Float32Array(lastWrite.buffer, lastWrite.byteOffset, 1)[0], 5);

  // Disposing source geometry starts a new residency token, rejecting same-residency replacement.
  second.release();
  source.dispose();
  const afterDispose = owner.capture(source, 3);
  assert.equal(isSameResidencyBundleReplacement(second.geometry, afterDispose.geometry), false);
  afterDispose.release();
});

test('immutable vertex replacements borrow only the captured image and preserve stale gaps and earlier generations', t => {
  const owner = histories(t), device = geometryDevice(), source = geometry();
  const position = new T.BufferAttribute(new Float32Array(3 * 8192), 3);
  source.setAttribute('position', position);
  const first = owner.capture(source, 1);
  const gpu = createGpuProgramGeometry(device, first.geometry, positionProgram, {attributeTypes: 'webgpu', sceneOwnedBuffers: true});
  t.after(() => gpu.dispose());
  first.release();
  const write = t.mock.method(device.queue, 'writeBuffer');
  position.array[7] = -0; position.array[8] = 23;
  position.addUpdateRange(7, 1); position.needsUpdate = true;
  const second = owner.capture(source, 2), frozen = second.geometry.attributes.position.array;
  assert.ok(replaceImmutableProgramGeometry(gpu, device, second.geometry));
  const [buffer, offset, image, start, length] = write.mock.calls[0].arguments;
  assert.ok(image.buffer === frozen.buffer && image.buffer !== position.array.buffer);
  assert.deepEqual([offset, start, length], [28, 28, 4]);
  assert.deepEqual([...new Float32Array(buffer.data, 28, 2)], [-0, 0]);
  second.release();
  position.array[7] = 1; position.needsUpdate = true;
  const third = owner.capture(source, 3);
  assert.ok(replaceImmutableProgramGeometry(gpu, device, third.geometry));
  assert.deepEqual([...new Float32Array(buffer.data, 28, 2)], [1, 23]);
  assert.deepEqual([...frozen.subarray(7, 9)], [-0, 0]);
  third.release();
});
