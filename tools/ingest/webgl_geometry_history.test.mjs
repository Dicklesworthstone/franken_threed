import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../../upstream/three.js/build/three.module.js';
import {WebGLAttributes} from '../../upstream/three.js/src/renderers/webgl/WebGLAttributes.js';
import {WebGLGeometries} from '../../upstream/three.js/src/renderers/webgl/WebGLGeometries.js';
import {createWebGLInstanceHistory} from './webgl_instance_history.mjs';
import {createThreePassInstances} from './three_pass_instances.mjs';
import {createThreePassGeometry} from './three_pass_geometry.mjs';
import {captureThreeMaterialState} from './three_material_snapshot.mjs';
import {createGpuBufferGeometry, bufferGeometrySnapshot} from './gpu_buffer_geometry.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

function oracle() {
  let bound;
  return WebGLAttributes({createBuffer: () => ({}), bindBuffer(_target, buffer) { bound = buffer; },
    bufferData(_target, array) { bound.bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength).slice(); },
    bufferSubData(_target, offset, array, start = 0, count = 0) {
      const width = array.BYTES_PER_ELEMENT;
      bound.bytes.set(new Uint8Array(array.buffer, array.byteOffset + width * start, width * (count || array.length - start)), offset);
    }, deleteBuffer() {}});
}

for (const Type of [Float32Array, Int16Array, Uint8Array, Uint16Array, Uint32Array])
test(`raw ${Type.name} geometry history matches pinned WebGLAttributes upload ranges`, () => {
  const history = createWebGLInstanceHistory({geometry: true});
  const source = new T.BufferAttribute(new Type([0, 1, 2, 3, 4, 5]), 1), reference = source.clone(), gl = oracle();
  const compare = () => {
    gl.update(reference, 0);
    const array = history.capture(source);
    assert.deepEqual(new Uint8Array(array.buffer, array.byteOffset, array.byteLength), gl.get(reference).buffer.bytes);
    assert.deepEqual(source.updateRanges, reference.updateRanges);
  };
  // Initial upload leaves ranges intact; a versionless edit stays CPU-only.
  source.addUpdateRange(1, 1); reference.addUpdateRange(1, 1); compare();
  source.array[0] = reference.array[0] = 9; compare();
  const sourceRange = source.updateRanges[0], referenceRange = reference.updateRanges[0];
  for (const attribute of [source, reference]) {
    attribute.array[1] = 7; attribute.array[2] = 8; attribute.array[3] = 6;
    attribute.addUpdateRange(3, 1); attribute.needsUpdate = true;
  }
  compare(); assert.deepEqual(sourceRange, referenceRange); assert.deepEqual(sourceRange, {start: 1, count: 3});
  for (const attribute of [source, reference]) {
    attribute.array[2] = 9; attribute.array[5] = 10; attribute.addUpdateRange(2, 0); attribute.needsUpdate = true;
  }
  compare(); history.dispose();
});

test('live geometry owners and queued history share normalized colors, byte indices and upload callbacks', () => {
  const device = geometryDevice(), history = createWebGLInstanceHistory({geometry: true}), geometry = new T.BufferGeometry();
  const position = new T.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]), 3);
  const color = new T.BufferAttribute(new Uint8Array([255, 128, 0, 255, 128, 0, 255, 128, 0]), 3, true);
  const index = new T.BufferAttribute(new Uint8Array([0, 1, 2]), 1);
  geometry.setAttribute('position', position); geometry.setAttribute('color', color); geometry.setIndex(index);
  const calls = []; for (const attribute of [position, color, index]) attribute.onUpload(function () { assert.equal(this, attribute); calls.push(attribute); });
  const first = createGpuBufferGeometry(device, geometry, {instanceHistory: history});
  assert.deepEqual(calls, [position, color, index]);
  color.array[0] = 0; color.array[1] = 64; color.addUpdateRange(1, 1); color.needsUpdate = true;
  index.array[0] = 2; index.array[1] = 2; index.addUpdateRange(1, 1); index.needsUpdate = true;
  history.capture(color); history.capture(index);
  const second = createGpuBufferGeometry(device, geometry, {instanceHistory: history}); first.update();
  assert.deepEqual(calls, [position, color, index, color, index], 'replica creation restores bytes without repeating source effects');
  for (const gpu of [first, second]) {
    const snapshot = bufferGeometrySnapshot(gpu, device);
    assert.deepEqual([...new Float32Array(snapshot.vertexBuffers[1].data)].slice(0, 3), [1, Math.fround(64 / 255), 0]);
    assert.deepEqual([...new Uint32Array(snapshot.indexBuffer.data)].slice(0, 3), [0, 2, 2]);
  }
  first.dispose(); second.dispose(); geometry.dispose(); history.dispose();
});

test('queued geometry byte limits refuse before acknowledging updates and recover after release', () => {
  const owner = createThreePassInstances(T, {maxBytes: 48}), scene = new T.Scene(), camera = new T.PerspectiveCamera();
  const geometry = new T.BufferGeometry().setAttribute('position', new T.BufferAttribute(new Float32Array(9), 3));
  const mesh = new T.Mesh(geometry, new T.MeshBasicMaterial()); mesh.frustumCulled = false; scene.add(mesh);
  const frame = () => captureThreeMaterialState(T, scene, {camera, selectionOnly: true, allowInstances: true});
  const first = owner.capture(scene, camera, frame());
  geometry.attributes.position.addUpdateRange(0, 1); geometry.attributes.position.needsUpdate = true;
  assert.throws(() => owner.capture(scene, camera, frame()), {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.deepEqual(geometry.attributes.position.updateRanges, [{start: 0, count: 1}]);
  assert.equal(owner.pendingBytes, 36); first.release();
  const next = owner.capture(scene, camera, frame()); assert.deepEqual(geometry.attributes.position.updateRanges, []);
  next.release(); assert.equal(owner.pendingBytes, 0); owner.dispose(); mesh.material.dispose(); geometry.dispose();
});

test('disposing a geometry preserves replaced attributes still shared by another geometry', () => {
  const device = geometryDevice(), history = createWebGLInstanceHistory({geometry: true}), gl = oracle();
  const shared = new T.BufferAttribute(new Float32Array([.25, 0, 0]), 3), reference = shared.clone();
  const a = new T.BufferGeometry().setAttribute('position', shared), b = new T.BufferGeometry().setAttribute('position', shared);
  const first = createGpuBufferGeometry(device, a, {instanceHistory: history});
  const second = createGpuBufferGeometry(device, b, {instanceHistory: history}); gl.update(reference, 0);
  const replacement = new T.BufferAttribute(new Float32Array([.75, 0, 0]), 3), referenceReplacement = replacement.clone();
  a.setAttribute('position', replacement); first.update(); gl.update(referenceReplacement, 0);
  shared.array[0] = reference.array[0] = 9;
  a.dispose(); gl.remove(referenceReplacement); second.update(); gl.update(reference, 0);
  assert.deepEqual(new Uint8Array(second.vertexBuffer.data), gl.get(reference).buffer.bytes);
  assert.equal(new Float32Array(second.vertexBuffer.data)[0], .25);
  first.dispose(); second.dispose(); b.dispose(); history.dispose();
});

function wireframeOracle(geometry) {
  const manager = WebGLGeometries({}, {remove() {}}, {memory: {geometries: 0}}, {releaseStatesOfGeometry() {}});
  return () => { manager.get(null, geometry); return manager.getWireframeAttribute(geometry); };
}

test('queued edge history matches pinned version triggers across private geometry replacements and disposal', () => {
  const owner = createThreePassInstances(T), scene = new T.Scene(), camera = new T.PerspectiveCamera();
  const geometry = new T.BufferGeometry().setAttribute('position', new T.BufferAttribute(new Float32Array(18), 3));
  geometry.attributes.position.version = 5;
  const reference = geometry.clone(); reference.attributes.position.version = 5;
  const expected = wireframeOracle(reference), mesh = new T.Mesh(geometry, new T.MeshBasicMaterial({wireframe: true}));
  mesh.frustumCulled = false; scene.add(mesh);
  const compare = () => {
    const frame = captureThreeMaterialState(T, scene, {camera, selectionOnly: true, allowInstances: true});
    const packet = owner.capture(scene, camera, frame); packet.install();
    const actual = owner.history.wireframeGeometry(packet.geometryView(geometry)).index, result = expected();
    assert.deepEqual(actual.array, result.array); packet.release(); return [...actual.array];
  };
  const initial = compare();
  for (const g of [geometry, reference]) g.setIndex([5, 4, 3]);
  assert.deepEqual(compare(), initial, 'index version zero cannot replace cached nonindexed version five');
  for (const g of [geometry, reference]) g.index.version = 5;
  assert.deepEqual(compare(), initial);
  for (const g of [geometry, reference]) g.index.version = 6;
  const indexed = compare(); assert.deepEqual(indexed, [5, 4, 4, 3, 3, 5]);
  for (const g of [geometry, reference]) g.setIndex([0, 1, 2]);
  assert.deepEqual(compare(), indexed, 'same/lower-version identity replacement retains edges');
  for (const g of [geometry, reference]) { g.setIndex(null); g.attributes.position.needsUpdate = true; }
  assert.deepEqual(compare(), indexed, 'index removal and position updates retain cached edges');
  geometry.dispose(); reference.dispose(); assert.deepEqual(compare(), initial, 'public disposal resets the edge cache');
  owner.dispose(); geometry.dispose(); reference.dispose(); mesh.material.dispose();
});

test('wireframe index width follows the pinned position-count threshold only at regeneration', () => {
  const history = createWebGLInstanceHistory({geometry: true}), captures = createThreePassGeometry(T, history);
  const geometry = new T.BufferGeometry().setAttribute('position', new T.BufferAttribute(new Float32Array(65535 * 3), 3));
  geometry.setIndex([0, 1, 2]);
  const reference = geometry.clone(), expected = wireframeOracle(reference);
  const compare = () => {
    const actual = captures.wireframeGeometry(geometry).index.array, result = expected().array;
    assert.equal(actual.constructor, result.constructor); assert.deepEqual(actual, result); return actual.constructor;
  };
  assert.equal(compare(), Uint32Array);
  geometry.attributes.position.count = reference.attributes.position.count = 65534;
  assert.equal(compare(), Uint32Array);
  geometry.index.needsUpdate = true; reference.index.needsUpdate = true;
  assert.equal(compare(), Uint16Array);
  captures.dispose(); history.dispose(); geometry.dispose(); reference.dispose();
});

test('wireframe packet and preparation budgets include edges without acknowledging the unused original index', () => {
  const geometry = new T.BufferGeometry().setAttribute('position', new T.BufferAttribute(new Float32Array(9), 3)).setIndex([0, 1, 2]);
  const mesh = new T.Mesh(geometry, new T.MeshBasicMaterial({wireframe: true})), scene = new T.Scene(), camera = new T.PerspectiveCamera();
  mesh.frustumCulled = false; scene.add(mesh); geometry.index.addUpdateRange(0, 1); geometry.index.needsUpdate = true;
  const frame = () => captureThreeMaterialState(T, scene, {camera, selectionOnly: true, allowInstances: true});
  const small = createThreePassInstances(T, {maxBytes: 47});
  assert.throws(() => small.capture(scene, camera, frame()), {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.equal(small.history.bytes, 0); assert.equal(small.pendingBytes, 0); small.dispose();
  const exact = createThreePassInstances(T, {maxBytes: 48}), packet = exact.capture(scene, camera, frame());
  assert.equal(packet.bytes, 48); assert.equal(exact.history.bytes, 36);
  assert.deepEqual(geometry.index.updateRanges, [{start: 0, count: 1}]); packet.release(); exact.dispose();
  const history = createWebGLInstanceHistory({geometry: true}), captures = createThreePassGeometry(T, history, {maxBytes: 16});
  const another = geometry.clone(); captures.wireframeGeometry(geometry, {accept: false});
  assert.throws(() => captures.wireframeGeometry(another, {accept: false}), {code: 'GEOMETRY_GPU_HISTORY'});
  geometry.dispose(); captures.wireframeGeometry(another, {accept: false}); captures.wireframeGeometry(another);
  assert.throws(() => captures.wireframeGeometry(geometry), {code: 'GEOMETRY_GPU_HISTORY'});
  captures.dispose(); history.dispose(); geometry.dispose(); another.dispose(); mesh.material.dispose();
});

test('a queued interleaved pass preserves the public random sequence and shared layout', t => {
  const history = createWebGLInstanceHistory({geometry: true}), captures = createThreePassGeometry(T, history);
  const geometry = new T.BufferGeometry(), owner = new T.InterleavedBuffer(new Float32Array(18), 6);
  geometry.setAttribute('position', new T.InterleavedBufferAttribute(owner, 3, 0));
  geometry.setAttribute('normal', new T.InterleavedBufferAttribute(owner, 3, 3));
  owner.array[3] = .5;
  const random = t.mock.method(Math, 'random');
  const shape = captures.inspect(geometry, 128);
  captures.validate(new Map([[geometry, shape]]));
  const packet = captures.capture(shape, new Map([[owner, history.capture(owner)]]));
  owner.array.fill(1);
  packet.install();
  random.mock.restore();
  assert.equal(random.mock.callCount(), 0);
  const {position, normal} = packet.view.attributes;
  assert.notEqual(position.data, owner);
  assert.equal(position.data, normal.data);
  assert.equal(normal.getX(0), .5);
  assert.equal(position.getX(0), 0);
  geometry.dispose(); captures.dispose(); history.dispose();
});

test('submitting disposed queued wireframes does not resurrect source identities', () => {
  const history = createWebGLInstanceHistory({geometry: true}), captures = createThreePassGeometry(T, history, {maxGeometries: 1});
  for (let i = 0; i < 8; i++) {
    const geometry = new T.BufferGeometry().setAttribute('position', new T.BufferAttribute(new Float32Array(9), 3)).setIndex([0, 1, 2]);
    const shape = captures.inspect(geometry, 128); shape.edgePlan = captures.edgePlan(geometry);
    captures.validate(new Map([[geometry, shape]]));
    const packet = captures.capture(shape, new Map([[geometry.attributes.position, history.capture(geometry.attributes.position)]]));
    geometry.dispose(); packet.install();
    assert.deepEqual([...captures.wireframeGeometry(packet.view).index.array], [0, 1, 1, 2, 2, 0]);
    packet.release();
    assert.equal(geometry._listeners.dispose.length, 0, 'submitting a retired generation cannot restore its public listener');
  }
  captures.dispose(); history.dispose();
});

test('wireframe size changes retire only private index residency after the submitted draw boundary', () => {
  const device = geometryDevice(), history = createWebGLInstanceHistory({geometry: true}), captures = createThreePassGeometry(T, history);
  const geometry = new T.PlaneGeometry(); geometry.attributes.position.array[0] = .25;
  const wireframe = captures.wireframeGeometry(geometry);
  const gpu = createGpuBufferGeometry(device, wireframe, {maxAttributes: 4, maxBytes: 4096, instanceHistory: history});
  geometry.attributes.position.array[0] = 9;
  for (let i = 1; i <= 140; i++) {
    const previous = bufferGeometrySnapshot(gpu, device), finish = history.beginPrivateSubmission();
    const indices = Array.from({length: i * 3}, (_, j) => j % 3);
    geometry.setIndex(indices); geometry.index.version = i;
    captures.wireframeGeometry(geometry); gpu.update();
    const next = bufferGeometrySnapshot(gpu, device);
    assert.equal(next.indexCount, i * 6);
    assert.equal(gpu.diagnostics.residentAttributes, 4);
    assert.equal(previous.indexBuffer.destroyed, false, 'earlier encoded draws retain their edge buffer until submission');
    assert.equal(new Float32Array(next.vertexBuffers[0].data)[0], .25, 'edge retirement must preserve source vertex upload history');
    assert.equal(next.vertexBuffers[0], previous.vertexBuffers[0]);
    finish();
    assert.equal(previous.indexBuffer.destroyed, true);
    assert.equal(gpu.bufferBytes, 128 + Math.max(4, Math.ceil(indices.length * 4 / 4) * 4));
  }
  assert.equal(device.buffers.filter(buffer => !buffer.destroyed).length, 4);
  gpu.dispose(); captures.dispose(); history.dispose(); geometry.dispose();
  assert.equal(device.buffers.filter(buffer => !buffer.destroyed).length, 0);
});

test('failed private wireframe uploads release both current and deferred index residency', () => {
  const device = geometryDevice(), history = createWebGLInstanceHistory({geometry: true}), captures = createThreePassGeometry(T, history);
  const geometry = new T.PlaneGeometry(), wireframe = captures.wireframeGeometry(geometry);
  const gpu = createGpuBufferGeometry(device, wireframe, {instanceHistory: history});
  const previous = bufferGeometrySnapshot(gpu, device).indexBuffer, finish = history.beginPrivateSubmission();
  geometry.setIndex([0, 1, 2]); geometry.index.version = 1; captures.wireframeGeometry(geometry);
  device.writeError = new Error('failed private index upload');
  assert.throws(() => gpu.update(), /failed private index upload/);
  assert.equal(gpu.bufferBytes, 0); assert.equal(previous.destroyed, true);
  assert.equal(device.buffers.filter(buffer => !buffer.destroyed).length, 0);
  finish(); finish(); assert.equal(gpu.bufferBytes, 0, 'closing a failed submission cannot double release its retired bytes');
  gpu.dispose(); captures.dispose(); history.dispose(); geometry.dispose();
});

test('disposing a private wireframe view preserves replaced attributes still shared by a solid geometry', () => {
  const device = geometryDevice(), history = createWebGLInstanceHistory({geometry: true}), captures = createThreePassGeometry(T, history), gl = oracle();
  const shared = new T.BufferAttribute(new Float32Array([.25, 0, 0, 1, 0, 0, 0, 1, 0]), 3), reference = shared.clone();
  const a = new T.BufferGeometry().setAttribute('position', shared), b = new T.BufferGeometry().setAttribute('position', shared);
  const first = createGpuBufferGeometry(device, captures.wireframeGeometry(a), {instanceHistory: history});
  const second = createGpuBufferGeometry(device, b, {instanceHistory: history}); gl.update(reference, 0);
  a.setAttribute('position', new T.BufferAttribute(new Float32Array(9), 3));
  shared.array[0] = reference.array[0] = 9;
  a.dispose(); second.update(); gl.update(reference, 0);
  assert.deepEqual(new Uint8Array(second.vertexBuffer.data), gl.get(reference).buffer.bytes);
  assert.equal(new Float32Array(second.vertexBuffer.data)[0], .25);
  first.dispose(); second.dispose(); captures.dispose(); history.dispose(); b.dispose();
});

test('identical full Float32 requests reuse queued bytes and preserve later uploads to other residents', () => {
  const history = createWebGLInstanceHistory({geometry: true});
  const words = new Uint32Array(30004).subarray(2, 30002);
  words[10] = 0x7fc00021;
  words[27] = 0x80000000;
  const source = new T.BufferAttribute(new Float32Array(words.buffer, words.byteOffset, words.length), 3);
  let calls = 0;
  const callback = () => { calls++; };
  source.onUpload(callback);
  const first = history.capture(source);
  assert.deepEqual(new Uint32Array(first.buffer), words);
  source.needsUpdate = true;
  const queued = history.upload(source, image => assert.ok(image === first), callback);
  assert.ok(queued.array === first);
  const unexpected = () => assert.fail('unchanged bytes already resident');
  source.needsUpdate = true;
  const current = history.upload(source, unexpected, callback, queued.revision, unexpected);
  assert.ok(current.revision > queued.revision);
  source.needsUpdate = true;
  const behind = history.upload(source, image => assert.ok(image === first), callback, queued.revision, unexpected);
  assert.equal(behind.version, source.version);
  assert.equal(calls, 4);
  // The unused end of a full-capacity mesh still belongs to the upload.
  words[words.length - 1] = 0x80000000;
  source.needsUpdate = true;
  const second = history.capture(source);
  assert.ok(Object.is(second.at(-1), -0));
  assert.ok(Object.is(first.at(-1), 0));
  words[10] = 0x7fc00022;
  words[27] = 1;
  words[words.length - 1] = 0;
  source.needsUpdate = true;
  const third = history.capture(source);
  assert.deepEqual(new Uint32Array(third.buffer), words);
  assert.ok(Object.is(second.at(-1), -0));
  assert.equal(new Uint32Array(second.buffer)[10], 0x7fc00021);
  assert.equal(new Uint32Array(third.buffer)[10], 0x7fc00022);
  assert.equal(calls, 6);
  history.dispose();
});

test('a lagging destination sees one full Float32 image throughout a nested write', () => {
  const history = createWebGLInstanceHistory({geometry: true});
  const source = new T.BufferAttribute(new Float32Array(30000), 3);
  const noop = () => {};
  const live = history.upload(source, noop, null, -1, noop);
  source.needsUpdate = true;
  history.upload(source, image => {
    source.array[9] = 5;
    source.needsUpdate = true;
    history.upload(source, noop, null, live.revision, noop);
    assert.equal(image[9], 0);
  }, null, -1, noop);
  history.dispose();
});

test('resident uploads snapshot only the merged words before any device call', () => {
  const history = createWebGLInstanceHistory({geometry: true}), gl = oracle();
  const a = new T.BufferAttribute(new Float32Array(30001).subarray(1), 3), b = a.clone();
  const gpu = new Uint32Array(a.array.length), spans = [];
  const sink = data => gpu.set(new Uint32Array(data.buffer));
  const span = (start, words) => { spans.push([start, words.length]); gpu.set(words, start); };
  let rev = history.upload(a, sink, null, -1, span).revision;
  gl.update(b, 0);
  for (const attr of [a, b]) {
    const words = new Uint32Array(attr.array.buffer, attr.array.byteOffset);
    words[8] = 0x80000000; words[9] = 1; words[10] = 0x7fc00021;
    words[400] = 42; words[29999] = 17;
    attr.addUpdateRange(29998, 0); attr.addUpdateRange(10, 1); attr.addUpdateRange(8, 1);
    attr.needsUpdate = true;
  }
  const first = a.updateRanges[2];
  gl.update(b, 0);
  rev = history.upload(a, () => assert.fail('unexpected full image'), () => {
    assert.equal(a.updateRanges.length, 0);
  }, rev, (start, words) => {
    a.array[29999] = 91;
    span(start, words);
  }).revision;
  assert.deepEqual(first, {start: 8, count: 3});
  assert.deepEqual(spans, [[8, 3], [29998, 2]]);
  assert.deepEqual(new Uint8Array(gpu.buffer), gl.get(b).buffer.bytes);
  // A later full request must still pick up both the gap and the late edit.
  a.needsUpdate = true;
  history.upload(a, sink, null, rev, span);
  assert.deepEqual(gpu, new Uint32Array(a.array.buffer, a.array.byteOffset));
  history.dispose();
});

test('full resident updates skip a large identical middle and snapshot both ends before writing', () => {
  const d = geometryDevice(), history = createWebGLInstanceHistory({geometry: true}), gl = oracle();
  const n = 90000, a = new T.BufferAttribute(new Float32Array(n + 1).subarray(1), 3);
  const words = new Uint32Array(a.array.buffer, a.array.byteOffset, n);
  words.fill(0x7fc00011, 100, n - 100);
  const b = a.clone(), expected = new Uint32Array(b.array.buffer);
  const g = new T.BufferGeometry().setAttribute('position', a);
  const gpu = createGpuBufferGeometry(d, g, {sceneOwnedBuffers: true, instanceHistory: history});
  const buffer = gpu.vertexBuffer;
  gl.update(b, 0);
  let callbacks = 0;
  a.onUpload(() => callbacks++);
  const update = () => {
    const begin = d.writes.length;
    a.needsUpdate = b.needsUpdate = true;
    gl.update(b, 0); gpu.update();
    assert.equal(gpu.vertexBuffer, buffer);
    assert.deepEqual(new Uint8Array(buffer.data), gl.get(b).buffer.bytes);
    return d.writes.slice(begin).map(w => [w.offset, w.input.byteLength]);
  };
  words[1] = expected[1] = 0x80000000;
  words[n-1] = expected[n-1] = 0x7fc00456;
  const send = d.queue.writeBuffer;
  d.queue.writeBuffer = (...args) => {
    send(...args);
    words[n-1] = 12; // too late for the second write of this request
  };
  assert.deepEqual(update(), [[4, 4], [(n-1)*4, 4]]);
  d.queue.writeBuffer = send;
  expected[n-1] = 12;
  assert.deepEqual(update(), [[(n-1)*4, 4]]);
  assert.deepEqual(update(), []);
  words.fill(1); expected.fill(1);
  assert.deepEqual(update(), [[0, n*4]]);
  assert.equal(callbacks, 4);
  gpu.dispose(); history.dispose();
});

for (const full of [false, true]) test(`failed sparse submission keeps the previous image available to other residents (full=${full})`, () => {
  const d = geometryDevice(), history = createWebGLInstanceHistory({geometry: true});
  const a = new T.BufferAttribute(new Float32Array(30000), 3);
  const g = new T.BufferGeometry().setAttribute('position', a);
  const options = {sceneOwnedBuffers: true, instanceHistory: history};
  const first = createGpuBufferGeometry(d, g, options), second = createGpuBufferGeometry(d, g, options);
  const tail = full ? 29999 : 900;
  a.array[2] = 2; a.array[tail] = 9;
  if (!full) { a.addUpdateRange(2, 1); a.addUpdateRange(tail, 1); }
  a.needsUpdate = true;
  const send = d.queue.writeBuffer;
  d.queue.writeBuffer = (...args) => {
    if (args[1] === tail * 4) throw Error('second range failed');
    send(...args);
  };
  assert.throws(() => first.update(), /second range failed/);
  assert.equal(a.updateRanges.length, full ? 0 : 2);
  d.queue.writeBuffer = send;
  a.clearUpdateRanges(); a.addUpdateRange(tail, 1);
  second.update();
  const expected = new Float32Array(30000); expected[tail] = 9;
  assert.deepEqual(new Float32Array(second.vertexBuffer.data), expected);
  assert.deepEqual(history.capture(a), expected);
  first.dispose(); second.dispose(); history.dispose();
});

for (const update of [false, true])
test(`same-attribute onUpload reentry matches WebGLAttributes on ${update ? 'update' : 'creation'}`, () => {
  function replay(reference) {
    const a = new T.BufferAttribute(new Float32Array([0, 7]), 1);
    const history = createWebGLInstanceHistory({geometry: true}), gl = oracle();
    let resident, nested, calls = 0;
    function upload() {
      if (reference) {
        gl.update(a, 0);
        return new Float32Array(gl.get(a).buffer.bytes.buffer).slice();
      }
      let destination;
      const state = history.upload(a, image => { destination = image.slice(); }, () => a.onUploadCallback());
      resident = destination;
      return state.array;
    }
    const before = update ? upload() : null;
    a.array[0] = 1; a.needsUpdate = true;
    a.onUpload(() => {
      if (++calls !== 1) return;
      a.array[0] = 2; a.needsUpdate = true;
      nested = upload();
      // The outer callback acknowledges this version without another write.
      a.array[0] = 3; a.needsUpdate = true;
    });
    const outer = upload();
    const live = reference ? outer : resident;
    const next = upload();
    if (!reference) assert.equal(history.bytes, a.array.byteLength);
    history.dispose();
    return {before, nested, outer, live, next, calls};
  }
  const expected = replay(true);
  assert.equal(expected.calls, 2);
  assert.equal(expected.next[0], update ? 2 : 1);
  assert.deepEqual(replay(false), expected);
});

test('a throwing first onUpload does not publish a new buffer or lose a completed nested creation', () => {
  for (const nested of [false, true]) {
    const a = new T.BufferAttribute(new Float32Array([1]), 1);
    const history = createWebGLInstanceHistory({geometry: true, maxAttributes: 1});
    a.onUpload(() => {
      a.onUpload(() => {});
      if (nested) { a.array[0] = 2; history.capture(a); }
      throw Error('upload failed');
    });
    assert.throws(() => history.capture(a), /upload failed/);
    assert.equal(history.hasImage(a), nested);
    assert.equal(history.bytes, nested ? 4 : 0);
    a.array[0] = 3;
    assert.equal(history.capture(a)[0], nested ? 2 : 3);
    history.dispose();
  }
});

test('nested uploads leave pending ranges and previously captured images intact', () => {
  const history = createWebGLInstanceHistory({geometry: true});
  const a = new T.BufferAttribute(new Float32Array(30000), 3), b = a.clone();
  const noop = () => {};
  const revA = history.upload(a, noop, null, -1, noop).revision;
  const revB = history.upload(b, noop, null, -1, noop).revision;
  a.array[1] = 3; a.array[6] = 4; a.addUpdateRange(1, 1); a.addUpdateRange(6, 1); a.needsUpdate = true;
  b.array.fill(7, 0, 10); b.addUpdateRange(0, 10); b.needsUpdate = true;
  const actual = [];
  const rev = history.upload(a, noop, null, revA, (start, words) => {
    if (start === 1) history.upload(b, noop, null, revB, noop);
    actual.push(new Float32Array(words.buffer, words.byteOffset, words.length)[0]);
  }).revision;
  assert.deepEqual(actual, [3, 4]);
  assert.deepEqual(history.capture(b), b.array);
  const queued = history.capture(a);
  a.array[1] = 10; a.addUpdateRange(1, 1); a.needsUpdate = true;
  history.upload(a, noop, null, rev, noop);
  assert.equal(queued[1], 3);
  assert.equal(history.capture(a)[1], 10);
  history.dispose();
});

test('growing Float32 surfaces preserve the last changed word across reverse block and window boundaries', () => {
  const windowWords = 65536, n = 3 * windowWords + 113;
  const storage = new Uint32Array(n + 8).fill(0xffffffff);
  const words = storage.subarray(3, n + 3).fill(0);
  const a = new T.BufferAttribute(new Float32Array(words.buffer, words.byteOffset, n), 1);
  const history = createWebGLInstanceHistory({geometry: true});
  const gpu = new Uint32Array(n), spans = [];
  const sink = data => gpu.set(new Uint32Array(data.buffer, data.byteOffset, data.length));
  const write = (start, data) => { spans.push([start, data.length]); gpu.set(data, start); };
  words[71] = 1;
  let revision = history.upload(a, sink, null, -1, write).revision;
  function update(expected) {
    spans.length = 0;
    a.needsUpdate = true;
    revision = history.upload(a, sink, null, revision, write).revision;
    assert.deepEqual(spans, expected);
    assert.deepEqual(gpu, words);
  }
  for (const boundary of [113, n - 2 * windowWords, n - windowWords, n - 16]) {
    for (const offset of [-17, -16, -1, 0, 1, 15]) {
      const i = boundary + offset;
      const expected = i - 73 >= 16384 ? [[72, 1], [i, 1]] : [[72, i - 71]];
      words[72] = 1;
      words[i] = 0x80000000;
      update(expected);
      words[i] = 0x7fc00123;
      update([[i, 1]]);
      words[72] = words[i] = 0;
      update(expected);
    }
  }
  history.dispose();
});

test('resident Float32 zero-tail verifier preserves -0.0, subnormals, NaN payloads, and tail growth/shrinkage', t => {
  const history = createWebGLInstanceHistory({geometry: true});
  const len = 80003; // Nonaligned end of a large allocation.
  const arr = new Float32Array(len);
  const words = new Uint32Array(arr.buffer);
  arr[0] = 1.5; arr[100] = 2.5;
  const attr = new T.BufferAttribute(arr, 1);
  attr.needsUpdate = true;
  const gpu = new Uint32Array(len);
  const spans = [];
  const sink = accepted => gpu.set(new Uint32Array(accepted.buffer, accepted.byteOffset, accepted.length));
  const writeSpan = (start, changed) => { spans.push([start, changed.length]); gpu.set(changed, start); };
  let rev = history.upload(attr, sink, null, -1, writeSpan).revision;
  assert.deepEqual(gpu, words);

  // A prefix-only edit checks the unused capacity in place.
  arr[50] = -3.25; attr.needsUpdate = true; spans.length = 0;
  const set = t.mock.method(Uint8Array.prototype, 'set');
  rev = history.upload(attr, sink, null, rev, writeSpan).revision;
  set.mock.restore();
  assert.equal(set.mock.calls.some(({arguments: [source]}) => source.buffer === arr.buffer), false);
  assert.deepEqual(spans, [[50, 1]]);
  assert.deepEqual(gpu, words);

  // -0.0 in the far zero tail (past 256 KiB chunk boundary) must not be trimmed as +0.0.
  arr[len - 1] = -0.0; attr.needsUpdate = true; spans.length = 0;
  rev = history.upload(attr, sink, null, rev, writeSpan).revision;
  assert.equal(gpu[len - 1], 0x80000000);
  assert.deepEqual(spans, [[len - 1, 1]]);

  // Reset far tail to +0.0, shrinking zero-tail bound cleanly.
  arr[len - 1] = 0.0; attr.needsUpdate = true; spans.length = 0;
  rev = history.upload(attr, sink, null, rev, writeSpan).revision;
  assert.equal(gpu[len - 1], 0);

  // Subnormal inside chunk 1, every 16-byte lane of a 64-byte block, and chunk 2 + quiet NaN payloads.
  for (const idx of [101, 105, 109, 113, 1200, 65535, 65536, 70001, len - 2]) {
    words[idx] = 1; attr.needsUpdate = true;
    rev = history.upload(attr, sink, null, rev, writeSpan).revision;
    assert.equal(gpu[idx], 1, `failed to detect subnormal at index ${idx}`);
    words[idx] = 0; attr.needsUpdate = true;
    rev = history.upload(attr, sink, null, rev, writeSpan).revision;
    assert.equal(gpu[idx], 0, `failed to clear index ${idx}`);
  }
  words[70001] = 0x7fc00123; attr.needsUpdate = true;
  rev = history.upload(attr, sink, null, rev, writeSpan).revision;
  assert.equal(gpu[70001], 0x7fc00123);
  words[70001] = 0x7fc00456; attr.needsUpdate = true;
  rev = history.upload(attr, sink, null, rev, writeSpan).revision;
  assert.equal(gpu[70001], 0x7fc00456);

  // A nonzero byteOffset with a large zero-tail shrink.
  const backing = new ArrayBuffer((len + 37) * 4);
  const sub = new Float32Array(backing, 37 * 4, len);
  const subWords = new Uint32Array(backing, 37 * 4, len);
  sub[0] = 4.0;
  sub[len - 1] = 9.0;
  const subAttr = new T.BufferAttribute(sub, 1);
  subAttr.needsUpdate = true;
  const subGpu = new Uint32Array(len);
  const subSink = accepted => subGpu.set(new Uint32Array(accepted.buffer, accepted.byteOffset, accepted.length));
  const subWrite = (start, changed) => subGpu.set(changed, start);
  let subRev = history.upload(subAttr, subSink, null, -1, subWrite).revision;
  assert.equal(subGpu[len - 1], subWords[len - 1]);
  sub[len - 1] = 0.0; subAttr.needsUpdate = true;
  subRev = history.upload(subAttr, subSink, null, subRev, subWrite).revision;
  assert.equal(subGpu[len - 1], 0);
  subWords[65540] = 1; subAttr.needsUpdate = true;
  subRev = history.upload(subAttr, subSink, null, subRev, subWrite).revision;
  assert.equal(subGpu[65540], 1);

  // Reentrant writeSpan uploading a second large Float32 attribute must not overwrite the outer scratch span.
  const arrA = new Float32Array(20000), arrB = new Float32Array(20000);
  arrA[0] = 1; arrB[0] = 2;
  const attrA = new T.BufferAttribute(arrA, 1), attrB = new T.BufferAttribute(arrB, 1);
  attrA.needsUpdate = true; attrB.needsUpdate = true;
  const gpuA = new Uint32Array(20000), gpuB = new Uint32Array(20000);
  let revB = history.upload(attrB, a => gpuB.set(new Uint32Array(a.buffer, a.byteOffset, a.length)), null, -1, (s, w) => gpuB.set(w, s)).revision;
  let revA = history.upload(attrA, a => gpuA.set(new Uint32Array(a.buffer, a.byteOffset, a.length)), null, -1, (s, w) => gpuA.set(w, s)).revision;
  arrA[10] = 7.5; attrA.needsUpdate = true;
  arrB[10] = -9.25; attrB.needsUpdate = true;
  revA = history.upload(attrA, a => gpuA.set(new Uint32Array(a.buffer, a.byteOffset, a.length)), null, revA, (s, w) => {
    revB = history.upload(attrB, a => gpuB.set(new Uint32Array(a.buffer, a.byteOffset, a.length)), null, revB, (sb, wb) => gpuB.set(wb, sb)).revision;
    gpuA.set(w, s);
  }).revision;
  assert.equal(new Float32Array(gpuA.buffer)[10], 7.5);
  assert.equal(new Float32Array(gpuB.buffer)[10], -9.25);

  history.dispose();
});
