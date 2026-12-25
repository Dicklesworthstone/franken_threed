import test from 'node:test';
import assert from 'node:assert/strict';
import {
  PROBE_GI_POLICY,
  createGpuProbeGiEngine,
  createProbeGeometryCache,
  toroidalProbeIndex,
  computeToroidalProbeVolume,
  probeVertexBounds,
  probeFaceMask,
  probeDrawFaces,
  drawProbeFace,
  PROBE_CAPTURE_NEAR,
  shouldCullSubTexelProbeMesh,
  selectDirtyProbeCaptureBatch,
  probeRelightCount,
  createProbeRelightUniforms,
  createProbeGiConvergenceState,
  computeBitmaskComplementarityIndirect,
  packProbeGiSampleUniforms,
  PROBE_GI_SAMPLE_UNIFORM_BYTES,
} from './gpu_probe_gi.mjs';
import { resolveVisualPreset } from './visual_preset.mjs';
import { createGpuReflectionProbeSystem } from './gpu_reflection_probes.mjs';
import { geometryDevice } from './fixtures/gpu_geometry_device.mjs';

function probeDevice() {
  const device = geometryDevice();
  device.createSampler = d => d;
  device.createTexture = () => ({ createView: () => ({}), destroy() {} });
  device.queue.writeTexture = () => {};
  device.createRenderPipelineAsync = device.createComputePipelineAsync = async p => ({...p, getBindGroupLayout: () => ({})});
  return device;
}
function probeEncoder(device) {
  const encoder = device.createCommandEncoder();
  encoder.beginComputePass = () => ({setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {}});
  return encoder;
}
function probeScene() {
  const probeMeshes = [0, 1, 2].map(x => ({
    worldMatrix: [1,0,0,0, 0,1,0,0, 0,0,1,0, x,0,0,1], albedo: [1,1,1], emissive: [0,0,0],
    geometry: {
      attributes: {position: {array: new Float32Array([x,0,0, 1,0,0, 0,1,0]), count: 3, itemSize: 3, version: 1}},
      index: {array: new Uint16Array([0,1,2, 2,1,0]), count: 6, version: 1}, drawRange: {start: 3, count: 3},
    },
  }));
  return {probeMeshes, sceneBounds: {min: [-2,-2,-2], max: [2,2,2]}};
}

test('probe geometry upload failure releases only the failed pair and retry preserves accepted streams', () => {
  for (const failure of ['vertex', 'allocate index', 'index', 'rewrite', 'overlap']) {
    const device = probeDevice(), cache = createProbeGeometryCache(device, {lend: true});
    const g = probeScene().probeMeshes[0].geometry, pos = g.attributes.position;
    const use = {submitted: false}, create = device.createBuffer, write = device.queue.writeBuffer;
    const old = ['rewrite', 'overlap'].includes(failure) && cache.getOrUploadGeometry(g, use);
    if (old) {
      use.submitted = failure === 'rewrite';
      pos.array[0] = 0.75; // no upload request
      g.attributes.normal = {array: new Float32Array([1,0,0, 1,0,0, 1,0,0]), count: 3, itemSize: 3, version: 1};
      g.index.array[0] = 2;
      g.index.version++;
    }
    device.createBuffer = d => {
      if (failure === 'allocate index' && d.size === 12) throw Error(failure);
      return create(d);
    };
    device.queue.writeBuffer = (buffer, ...args) => {
      if (buffer.size === (failure === 'vertex' ? 96 : 12)) throw Error(failure);
      write(buffer, ...args);
    };
    const next = {submitted: false};
    assert.throws(() => cache.getOrUploadGeometry(g, next), {message: failure});
    assert.deepEqual(device.buffers.filter(b => !b.destroyed), failure === 'overlap' ? [old.vbuf, old.ibuf] : []);
    if (old) {
      // The first write succeeded before the index write failed.
      assert.equal(new Float32Array(old.vbuf.data)[3], failure === 'rewrite' ? 1 : 0);
      const loan = cache.borrowGeometry(device, g, old.vKey, pos, undefined, undefined, g.index, use);
      assert.equal(loan, failure === 'overlap' ? old : null);
      if (loan) assert.equal(new Uint16Array(loan.ibuf.data)[0], 0);
    }
    device.createBuffer = create;
    device.queue.writeBuffer = write;
    const retry = cache.getOrUploadGeometry(g, next);
    assert.equal(new Float32Array(retry.vbuf.data)[0], 0);
    assert.equal(new Float32Array(retry.vbuf.data)[3], old ? 1 : 0);
    assert.equal(new Uint16Array(retry.ibuf.data)[0], old ? 2 : 0);
    assert.equal(cache.getOrUploadGeometry(g, next), retry);
    for (const b of device.buffers) if (b.destroyed) b.destroy = () => assert.fail('disposed twice');
    cache.dispose();
    assert.ok(retry.vbuf.destroyed && retry.ibuf.destroyed);
    if (failure === 'overlap') assert.ok(!old.vbuf.destroyed && !old.ibuf.destroyed);
  }
});

test('each probe filters all levels in order and reuses its bindings across captures', async t => {
  const device = probeDevice(), scene = probeScene();
  const probes = await createGpuReflectionProbeSystem(device, {maxProbes: 1, mipLevels: 5});
  t.after(() => probes.dispose());
  const captures = [];
  for (const sceneGeomSig of ['first', 'changed']) {
    const encoder = probeEncoder(device), groups = [];
    let count = 0;
    encoder.beginComputePass = () => {
      count++;
      let group, pipeline;
      return {
        setPipeline(p) { pipeline = p; },
        setBindGroup(i, g) { group = g; },
        dispatchWorkgroups(x, y, z) {
          assert.equal(z, 6);
          assert.ok(pipeline.label.endsWith(groups.length < 4 ? '/mip' : '/fis'));
          groups.push(group);
        },
        end() {},
      };
    };
    const result = probes.encodeCaptureIfNeeded(encoder, {probeGiScene: {...scene, sceneGeomSig}});
    device.queue.submit([encoder.finish()]);
    assert.equal(result.passesDispatched, 7);
    assert.equal(count, 1);
    assert.equal(new Set(groups).size, 9);
    captures.push(groups);
  }
  captures[0].forEach((group, i) => assert.equal(group, captures[1][i]));
});

test('a failed reflection array expansion keeps the last complete room and can retry', async t => {
  const device = probeDevice(), scene = probeScene(), arrays = [];
  const probes = await createGpuReflectionProbeSystem(device, {maxProbes: 2});
  t.after(() => probes.dispose());
  const large = {...scene, sceneBounds: {min: [-9,-2,-2], max: [9,2,2]}};
  let failure;
  device.createTexture = d => {
    if (failure === 'allocation') throw Error(failure);
    const texture = {destroyed: 0, destroy() { this.destroyed++; }, createView(view) {
      if (failure === 'view' && view.baseArrayLayer === 6) throw Error(failure);
      return view;
    }};
    arrays.push(texture);
    return texture;
  };
  device.createBindGroup = d => {
    if (failure === 'binding' && d.entries.at(-1).resource.baseArrayLayer === 6) throw Error(failure);
    return d;
  };
  const capture = probeGiScene => {
    const encoder = probeEncoder(device), submission = {submitted: false};
    const result = probes.encodeCaptureIfNeeded(encoder, {probeGiScene, submission});
    device.queue.submit([encoder.finish()]); submission.submitted = true;
    return result;
  };
  assert.equal(capture(scene).probeCount, 1);
  for (failure of ['allocation', 'view', 'binding']) {
    assert.throws(() => capture(large), e => e.message === failure);
    assert.equal(probes.activeProbeCount, 1);
    assert.equal(probes.provenance.allocatedProbes, 1);
    assert.equal(capture(scene).capturedThisFrame, false);
    assert.equal(arrays[0].destroyed, 0);
    for (const tex of arrays.slice(1)) assert.equal(tex.destroyed, 1);
  }
  failure = null;
  const fence = Promise.withResolvers();
  device.completion = fence.promise;
  assert.equal(capture(large).probeCount, 2);
  assert.equal(capture(large).capturedThisFrame, false);
  assert.equal(arrays[0].destroyed, 0);
  fence.reject(Error('device lost'));
  await new Promise(setImmediate);
  assert.equal(arrays[0].destroyed, 1);
  assert.equal(arrays.at(-1).destroyed, 0);
  probes.dispose();
  for (const tex of arrays) assert.equal(tex.destroyed, 1);
});

test('a dropped encoder does not qualify its reflection capture for reuse', async t => {
  const device = probeDevice(), probeGiScene = probeScene();
  const probes = await createGpuReflectionProbeSystem(device);
  t.after(() => probes.dispose());
  for (const [submit, expected] of [[false, true], [true, true], [true, false]]) {
    const encoder = probeEncoder(device), submission = {submitted: false};
    assert.equal(probes.encodeCaptureIfNeeded(encoder, {probeGiScene, submission}).capturedThisFrame, expected);
    if (submit) { device.queue.submit([encoder.finish()]); submission.submitted = true; }
  }
});

test('reflection and GI share one upload per mesh until its attributes change', async () => {
  const device = probeDevice(), scene = probeScene(), {probeMeshes} = scene;
  const reflections = await createGpuReflectionProbeSystem(device, {maxProbes: 1});
  const gi = await createGpuProbeGiEngine(device);
  const encoder = probeEncoder(device);
  reflections.encodeCaptureIfNeeded(encoder, {probeGiScene: scene});
  const original = device.passes[0].draws;
  const changed = probeMeshes[1].geometry.attributes.position;
  changed.array[0] = 4;
  changed.version++;
  // Replacing an array can leave both the version and count unchanged.
  probeMeshes[2].geometry.index.array = new Uint16Array([0,1,2, 1,2,0]);
  gi.encodeFrame(encoder, {...scene, reflectionGeometry: reflections.borrowGeometry});
  const faces = device.passes.find(p => p.desc.label.endsWith('/minicube-capture')).draws;
  // A different subset reaches each GI face. Match the original draw slots.
  const indirect = probeMeshes.map((_, i) => faces.find(d => d.groups.get(1).offsets[0] === i * 256));
  assert.equal(device.writes.filter(w => w.buffer.usage & (0x10 | 0x20)).length, 10);
  assert.equal(indirect[0].streams.get(0), original[0].streams.get(0));
  assert.equal(indirect[0].index.buffer, original[0].index.buffer);
  assert.deepEqual(indirect[0].args, [3, 1, 3]);
  assert.equal(new Float32Array(original[1].streams.get(0).data)[0], 1);
  assert.equal(new Float32Array(indirect[1].streams.get(0).data)[0], 4);
  assert.equal(new Uint16Array(original[2].index.buffer.data)[3], 2);
  assert.equal(new Uint16Array(indirect[2].index.buffer.data)[3], 1);
  device.queue.submit([encoder.finish()]);
  gi.dispose();
  assert.equal(original[0].index.buffer.destroyed, false);
  reflections.dispose();
  assert.equal(original[0].index.buffer.destroyed, true);
});

test('cube masks retain seams and uncertain inputs under the actual uploaded transform', () => {
  const box = probeVertexBounds(new Float32Array([1,0,0, 0,0,0,0,0]), null, 1);
  const eye = [0,0,0], model = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  for (let f = 0; f < 6; f++) {
    model.fill(0, 0, 3); model[f >> 1] = f % 2 ? -1 : 1;
    assert.equal(probeFaceMask(box, model, 0, eye), 1 << f);
  }
  model[0] = 1; model[1] = -1;
  assert.equal(probeFaceMask(box, model, 0, eye), 1 | 8 | 32);
  assert.equal(probeFaceMask(box, model, 0, [1,-1,-1]), 63);
  model[3] = .5;
  assert.equal(probeFaceMask(box, model, 0, eye), 63);
  assert.equal(probeVertexBounds(new Float32Array(8), new Uint16Array([1]), 1), null);
  const invalid = new Float32Array(16); invalid[8] = NaN;
  assert.equal(probeVertexBounds(invalid, null, 2), null);
});

test('a tilted box just off each cube seam stays on the correct face, with near-plane ties retained', () => {
  const eye = [0,0,0], box = [0,0,0,.7,0,0];
  const m = new Float32Array(16); m[15] = 1;
  for (let a = 0; a < 6; ++a) for (let b = 0; b < 6; ++b) {
    const i = a >> 1, j = b >> 1;
    if (i === j) continue;
    m.fill(0, 0, 15);
    m[12+i] = m[i] = a % 2 ? -1 : 1;
    m[12+j] = m[j] = b % 2 ? -1 : 1;
    assert.equal(probeFaceMask(box, m, 0, eye), (1 << a) | (1 << b));
    m[12+i] *= 1.1;
    assert.equal(probeFaceMask(box, m, 0, eye), 1 << a);
  }
  m.fill(0, 0, 15); m[12] = PROBE_CAPTURE_NEAR;
  assert.equal(probeFaceMask(box, m, 0, eye, PROBE_CAPTURE_NEAR), 1);
  m[12] *= .5;
  assert.equal(probeFaceMask(box, m, 0, eye, PROBE_CAPTURE_NEAR), 0);
});

test('a probe skips only the largest long gap, in order, and resets the split for the next eye', () => {
  const block = 3072, right = [1,0,0,.1,.1,.1], left = [-1,0,0,.1,.1,.1];
  const boxes = Array(20).fill(left);
  boxes[0] = boxes[9] = boxes[19] = right;
  const dr = {drawIndex:0, drawFirst:3, drawCount:20*block-12, gpuGeo:{bounds:{boxes}, ibuf:{}}};
  const model = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  function draw(x) {
    const calls = [];
    dr.faces = probeDrawFaces(dr, model, [x,0,0]);
    drawProbeFace({setBindGroup(){}, setVertexBuffer(){}, setIndexBuffer(){},
      drawIndexed(...args) { calls.push(args); }}, dr, 0);
    return calls;
  }
  assert.deepEqual(draw(0), [[10*block-3,1,3],[block-9,1,19*block]]);
  assert.deepEqual(draw(-3), [[dr.drawCount,1,3]]);
  dr.drawFirst = 1;
  assert.deepEqual(draw(0), [[dr.drawCount,1,1]]);
});

test('reflection faces use uploaded positions until the next geometry version', async t => {
  const device = probeDevice(), scene = probeScene();
  const reflections = await createGpuReflectionProbeSystem(device, {maxProbes: 1});
  t.after(() => reflections.dispose());
  const {position} = scene.probeMeshes[0].geometry.attributes;
  const capture = sig => {
    const encoder = probeEncoder(device), start = device.passes.length;
    scene.sceneGeomSig = sig;
    reflections.encodeCaptureIfNeeded(encoder, {probeGiScene: scene});
    device.queue.submit([encoder.finish()]);
    return device.passes.slice(start).map(pass => pass.draws.some(d => d.groups.get(1).offsets[0] === 0));
  };
  position.array.set([1.5,0,0, 1.5,.2,0, 1.5,0,.2]);
  const positiveX = [true,false,false,false,false,false];
  assert.deepEqual(capture('first'), positiveX);
  position.array.set([-1.5,0,0, -1.5,.2,0, -1.5,0,.2]);
  assert.deepEqual(capture('unpublished'), positiveX);
  position.version++;
  assert.deepEqual(capture('published'), [false,true,false,false,false,false]);
});

for (const indirect of [false, true]) test(`${indirect ? 'GI' : 'reflections'} track replaced probe attributes and ranges independently of scene transforms`, async t => {
  const device = probeDevice(), scene = probeScene(), {geometry} = scene.probeMeshes[0];
  const owner = indirect ? await createGpuProbeGiEngine(device, {grid: [2,2,2]})
    : await createGpuReflectionProbeSystem(device);
  t.after(() => owner.dispose());
  const capture = () => {
    const encoder = probeEncoder(device), submission = {submitted:false}, start = device.passes.length;
    encoder.copyBufferToBuffer = () => {}; // the optional GI convergence readback
    if (indirect) owner.encodeFrame(encoder, {...scene, submission});
    else owner.encodeCaptureIfNeeded(encoder, {probeGiScene: scene, submission});
    device.queue.submit([encoder.finish()]); submission.submitted = true;
    return device.passes.slice(start).flatMap(p => p.draws).find(d => d.groups.get(1).offsets[0] === 0);
  };
  const vertex = draw => { assert.ok(draw, 'missing capture'); return new Float32Array(draw.streams.get(0).data)[0]; };
  assert.equal(vertex(capture()), 0);
  for (let i = 0; i < 8; i++) capture();
  assert.equal(capture(), undefined);
  const a = geometry.attributes;
  a.position = {...a.position, array: a.position.array.slice()};
  a.position.array[0] = .25;
  assert.equal(vertex(capture()), .25);
  a.position.array[0] = .75; // not requested by the index update
  geometry.index.array[3] = 1; geometry.index.version++;
  const indexed = capture();
  assert.equal(new Uint16Array(indexed.index.buffer.data)[3], 1);
  assert.equal(vertex(indexed), .25);
  geometry.drawRange.start = 0;
  assert.equal(capture().args[2], 0);
  geometry.index.array[3] = 2;
  a.normal = {array: new Float32Array(9).fill(.5), itemSize: 3, count: 3, version: 0};
  a.uv = {array: new Float32Array(6).fill(.25), itemSize: 2, count: 3, version: 0};
  const shaded = capture();
  assert.deepEqual([...new Float32Array(shaded.streams.get(0).data, 0, 8)], [.25,0,0,.5,.5,.5,.25,.25]);
  assert.equal(new Uint16Array(shaded.index.buffer.data)[3], 1);
  a.normal.array.fill(1);
  a.uv = {...a.uv, array: new Float32Array(6).fill(.75)};
  assert.deepEqual([...new Float32Array(capture().streams.get(0).data, 0, 8)], [.25,0,0,.5,.5,.5,.75,.75]);
  a.normal = a.uv = undefined;
  assert.equal(vertex(capture()), .25);
  a.position.version++;
  assert.equal(vertex(capture()), .75);
});

test('long indexed probe ranges keep interior gaps, partial blocks and topology changes', async t => {
  const device = probeDevice(), scene = probeScene(), mesh = scene.probeMeshes[0];
  const reflections = await createGpuReflectionProbeSystem(device, {maxProbes: 1});
  t.after(() => reflections.dispose());
  const {position} = mesh.geometry.attributes, {index, drawRange} = mesh.geometry;
  position.array.set([1.5,0,0, -1.5,0,0, 1.5,.2,0]);
  const block = 3072;
  index.array = new Uint16Array(index.count = 4 * block);
  index.array.fill(1, block, 2 * block);
  index.array.fill(1, 3 * block);
  drawRange.start = 3;
  drawRange.count = index.count - 12;
  function capture(sig) {
    const encoder = probeEncoder(device), start = device.passes.length, submission = {submitted:false};
    scene.sceneGeomSig = sig;
    reflections.encodeCaptureIfNeeded(encoder, {probeGiScene: scene, submission});
    device.queue.submit([encoder.finish()]); submission.submitted = true;
    return device.passes.slice(start).map(pass => pass.draws.find(d => d.groups.get(1).offsets[0] === 0)?.args);
  }
  const right = [3 * block - 3, 1, 3], left = [3 * block - 9, 1, block];
  assert.deepEqual(capture('partial').slice(0,2), [right, left]);
  position.array[0] = -1.5; position.array[3] = 1.5; position.version++;
  assert.deepEqual(capture('refit').slice(0,2), [left, right]);
  index.array.fill(1); index.version++;
  assert.deepEqual(capture('replace').slice(0,2), [[drawRange.count,1,3], undefined]);
  drawRange.start = 1;
  assert.ok(capture('crossing').every(args => args?.[0] === drawRange.count && args[2] === 1));
});

test('GI alone reuses a submitted position stream and snapshots overlapping captures', async t => {
  const device = probeDevice(), scene = probeScene();
  const gi = await createGpuProbeGiEngine(device);
  t.after(() => gi.dispose());
  const geometry = scene.probeMeshes[0].geometry, pos = geometry.attributes.position;
  geometry.index = null;
  geometry.drawRange = {start: 0, count: 3};
  function capture(x) {
    const encoder = probeEncoder(device), submission = {submitted: false}, start = device.passes.length;
    pos.array[0] = x;
    pos.version++;
    gi.encodeFrame(encoder, {...scene, sceneGeomSig: String(pos.version), submission});
    const pass = device.passes.slice(start).find(p => p.desc.label.endsWith('/minicube-capture'));
    const vertex = pass.draws.find(d => d.groups.get(1).offsets[0] === 0).streams.get(0);
    return {vertex, submit() {
      device.queue.submit([encoder.finish()]);
      submission.submitted = true;
    }};
  }
  const first = capture(1); first.submit();
  assert.deepEqual([...new Float32Array(first.vertex.data, 0, 8)], [1,0,0, 0,1,0, 0,0]);
  const second = capture(2); second.submit();
  const unchanged = capture(2);
  assert.equal(first.vertex, second.vertex);
  assert.equal(unchanged.vertex, second.vertex);
  assert.deepEqual(device.writes.filter(w => w.buffer === first.vertex).map(w => w.input.byteLength), [96, 4]);
  const overlap = capture(3);
  assert.notEqual(overlap.vertex, unchanged.vertex);
  await device.queue.onSubmittedWorkDone();
  assert.equal(unchanged.vertex.destroyed, false, 'queue completion does not cover an open encoder');
  assert.equal(new Float32Array(unchanged.vertex.data)[0], 2);
  assert.equal(new Float32Array(overlap.vertex.data)[0], 3);
  unchanged.submit(); overlap.submit();
});

test('animated probe meshes reuse buffers only after the last encoded read is submitted', async t => {
  const device = probeDevice(), scene = probeScene();
  const reflections = await createGpuReflectionProbeSystem(device, {maxProbes: 1});
  t.after(() => reflections.dispose());
  const {attributes, index} = scene.probeMeshes[0].geometry;
  const {position} = attributes;
  attributes.normal = {array: new Float32Array([0,-0,1, 0,1,0, 1,0,0]), itemSize: 3, count: 3, version: 1};
  function capture(x) {
    const encoder = probeEncoder(device), submission = {submitted: false}, start = device.passes.length;
    position.array[0] = x; position.version++;
    scene.sceneGeomSig = String(x);
    reflections.encodeCaptureIfNeeded(encoder, {probeGiScene: scene, submission});
    const draw = device.passes[start].draws[0];
    return {vertex: draw.streams.get(0), index: draw.index.buffer, submit() {
      device.queue.submit([encoder.finish()]);
      submission.submitted = true;
    }};
  }
  const first = capture(1); first.submit();
  assert.deepEqual([...new Float32Array(first.vertex.data, 0, 8)], [1,0,0, 0,-0,1, 0,0]);
  const second = capture(2);
  assert.equal(second.vertex, first.vertex); assert.equal(second.index, first.index);
  assert.deepEqual(device.writes.filter(w => w.buffer === first.vertex).map(w => w.input.byteLength), [96, 4]);
  assert.equal(device.writes.filter(w => w.buffer === first.index).length, 1);
  index.array[3] = 1; index.version++;
  const third = capture(3);
  assert.notEqual(third.vertex, second.vertex); assert.notEqual(third.index, second.index);
  assert.equal(new Float32Array(second.vertex.data)[0], 2);
  assert.equal(new Uint16Array(second.index.data)[3], 2);
  second.submit(); third.submit();
  assert.equal(new Float32Array(third.vertex.data)[0], 3);
  assert.equal(new Uint16Array(third.index.data)[3], 1);
  index.array = new Uint32Array([77, ...index.array, 88]).subarray(1, 7); index.version++;
  const fourth = capture(4); fourth.submit();
  assert.notEqual(fourth.index, third.index);
  assert.equal(new Uint32Array(fourth.index.data)[3], 1);
  position.array[8] = -0;
  index.array[5] = 2; index.version++;
  const last = capture(5); last.submit();
  assert.equal(last.index, fourth.index);
  assert.equal(new Uint32Array(last.index.data)[5], 2);
  assert.equal(new Float32Array(last.vertex.data)[18], -0);
  assert.equal(device.writes.findLast(w => w.buffer === last.index).offset, 20);
  index.array[4] = 0; index.version++;
  const edited = capture(5.5); edited.submit();
  assert.equal(edited.index, last.index);
  assert.deepEqual([...new Uint32Array(edited.index.data)], [0,1,2,1,0,2]);
  assert.equal(device.writes.findLast(w => w.buffer === last.index).offset, 16);
  // A cached reflection can still lend its submitted geometry to a newer
  // GI pass. Rewriting before that second read is submitted would corrupt it.
  const gi = await createGpuProbeGiEngine(device), encoder = probeEncoder(device), loan = {submitted: false};
  t.after(() => gi.dispose());
  gi.encodeFrame(encoder, {...scene, reflectionGeometry: (...args) => reflections.borrowGeometry(...args, loan)});
  const borrowed = device.passes.find(p => p.desc.label.endsWith('/minicube-capture')).draws[0];
  assert.equal(borrowed.streams.get(0), last.vertex);
  const next = capture(6);
  assert.notEqual(next.vertex, last.vertex);
  assert.equal(new Float32Array(last.vertex.data)[0], 5.5);
  device.queue.submit([encoder.finish()]); loan.submitted = true;
  next.submit();
});

test('relight pressure preserves the full anchor and never wraps a dispatch into the next sweep', () => {
  for (const count of [256, 512]) {
    assert.equal(probeRelightCount(count, 0, .5, true), count);
    assert.equal(probeRelightCount(count, 0, 1, false), 128);
    assert.equal(probeRelightCount(count, 0, .5, false), 64);
    assert.equal(probeRelightCount(count, count - 64, 1, false), 64);
  }
  assert.equal(probeRelightCount(150, 128, .5, false), 22);
});

test('only complete sweeps after the latest scene edit can freeze probe updates', () => {
  const conv = createProbeGiConvergenceState();
  conv.nextRelightHysteresis({ capturedCount: 256 });
  for (const invalidate of [conv.onLightChanged, conv.onGeometryCaptured, conv.onHardReset]) {
    const sweepRevision = conv.revision;
    invalidate();
    conv.nextRelightHysteresis({ capturedCount: 256 });
    conv.recordSweepDelta(0, { sweepRevision });
    assert.equal(conv.recordSweepDelta(0), 'converging');
    assert.equal(conv.recordSweepDelta(0), 'frozen');
  }
});

test('probe invalidation tracks the packed light and bound views independently of batch position', () => {
  const uniforms = createProbeRelightUniforms();
  const lamp = { position: [1, 2, 3], color: [.1, .2, .3], distance: 10, decay: 2 };
  const scene = { punctualLights: [lamp], skyFallback: [.1, .2, .3], envIntensity: 1 };
  const changed = () => uniforms.updateLighting(scene);
  assert.equal(changed(), false);
  uniforms.u32[5] = 64;
  uniforms.f32[19] = .5;
  lamp.color[1] = Math.fround(lamp.color[1]);
  assert.equal(changed(), false);
  for (const [v, key] of [[lamp.color, 1], [lamp.color, 2], [lamp, 'distance'], [lamp, 'decay'],
    [lamp.position, 2], [scene.skyFallback, 0]]) {
    v[key] += .0001;
    assert.equal(changed(), true);
    assert.equal(changed(), false);
  }
  scene.envDiffuseView = {};
  assert.equal(changed(), true);
  scene.skyFallback[0] = .25;
  assert.equal(changed(), false);
  scene.envDiffuseView = {};
  assert.equal(changed(), true);
  scene.envIntensity = .5;
  assert.equal(changed(), true);
  scene.punctualLights.length = 0;
  assert.equal(changed(), true);
  assert.equal(uniforms.u32[9], 0);
});

test('F3D-VQ2.17 unit: toroidal clipmap scroll, sub-texel cull, frame-0 anchor, convergence-freeze & bitmask complementarity', () => {
  // 1. Preset gating & honesty
  assert.equal(resolveVisualPreset('parity').gi.enabled, false);
  assert.equal(resolveVisualPreset('studio').gi.enabled, true);
  assert.equal(resolveVisualPreset('cinematic').gi.enabled, true);
  assert.equal(PROBE_GI_POLICY.isParity, false);
  assert.equal(PROBE_GI_POLICY.allowParityBenchmarkClaim, false);
  assert.equal(PROBE_GI_POLICY.coreWebGpu100Percent, true);

  // 2. Finite room fit stays stable without thrash; giant world activates toroidal clipmap
  const roomBounds = { min: [-3, 0, -3], max: [3, 3.5, 3] };
  const roomVol0 = computeToroidalProbeVolume({ cameraPos: [0, 1.5, 2], sceneBounds: roomBounds, grid: [8, 4, 8] });
  assert.equal(roomVol0.mode, 'scene-fit');
  assert.equal(roomVol0.probeCount, 256);
  assert.equal(roomVol0.fullReset, true);
  assert.equal(roomVol0.dirtySlots.length, 256);
  // Small camera movement inside room incurs ZERO dirty probes!
  const roomVol1 = computeToroidalProbeVolume({ cameraPos: [0.5, 1.6, 1.8], sceneBounds: roomBounds, grid: [8, 4, 8], prevVolume: roomVol0 });
  assert.equal(roomVol1.fullReset, false);
  assert.equal(roomVol1.dirtySlots.length, 0);

  // Large 400m outdoor terrain -> camera-centered toroidal clipmap scrolling
  const outdoorBounds = { min: [-200, -5, -200], max: [200, 60, 200] };
  const clip0 = computeToroidalProbeVolume({ cameraPos: [0, 2, 0], sceneBounds: outdoorBounds, grid: [8, 4, 8], maxSpan: 28 });
  assert.equal(clip0.mode, 'toroidal-clipmap');
  assert.equal(clip0.fullReset, true);
  // Move camera by exactly 1 X cell -> ONLY 1 boundary slice (4 * 8 = 32 probes) is dirtied, NOT all 256!
  const clip1 = computeToroidalProbeVolume({
    cameraPos: [clip0.cellSize[0], 2, 0],
    sceneBounds: outdoorBounds,
    grid: [8, 4, 8],
    maxSpan: 28,
    prevVolume: clip0,
  });
  assert.equal(clip1.mode, 'toroidal-clipmap');
  assert.equal(clip1.fullReset, false);
  assert.equal(clip1.dirtySlots.length, 32, `Expected 1 toroidal X-slice (32 probes), got ${clip1.dirtySlots.length}`);
  assert.equal(toroidalProbeIndex(0, 0, 0, [8, 4, 8], [-1, 0, 0]), 7);

  // 3. Sub-texel < 5 deg angular span culler
  assert.equal(shouldCullSubTexelProbeMesh({ center: [10, 0, 0], radius: 0.1 }, [0, 0, 0]), true); // ~1.1 deg -> culled
  assert.equal(shouldCullSubTexelProbeMesh({ center: [2, 0, 0], radius: 0.5 }, [0, 0, 0]), false); // ~28 deg -> kept
  assert.equal(shouldCullSubTexelProbeMesh({ center: [0.1, 0, 0], radius: 0.5 }, [0, 0, 0]), false); // probe inside -> kept

  // 4. Frame-0 synchronous center anchor & triangle-budget streaming
  const dirty = new Set(Array.from({ length: 256 }, (_, i) => i));
  const f0Batch = selectDirtyProbeCaptureBatch({
    dirtySet: dirty,
    slotPositions: roomVol0.slotPositions,
    cameraPos: [0, 1.5, 0],
    maxProbesPerFrame: 4,
    maxTrianglesPerFrame: 200000,
    sceneTriangles: 5000,
    isFrame0: true,
  });
  assert.equal(f0Batch.length, 1, 'Frame 0 must capture exactly 1 center anchor probe synchronously');
  dirty.delete(f0Batch[0]);
  const streamBatch = selectDirtyProbeCaptureBatch({
    dirtySet: dirty,
    slotPositions: roomVol0.slotPositions,
    cameraPos: [0, 1.5, 0],
    maxProbesPerFrame: 4,
    maxTrianglesPerFrame: 200000,
    sceneTriangles: 15000, // 15K * 6 = 90K tris/probe -> caps to 2 probes/frame!
    isFrame0: false,
  });
  assert.equal(streamBatch.length, 2, 'Triangle budget must throttle streaming to 2 probes/frame for 15K-tri scene');

  // 5. Convergence & auto-freeze hysteresis state machine
  const conv = createProbeGiConvergenceState({ probeCount: 256, maxDeltaThreshold: 1e-3, freezeConfirmSweeps: 2 });
  assert.equal(conv.state, 'cold');
  assert.equal(conv.nextRelightHysteresis({ capturedCount: 1 }), 0.0, 'Cold burst must use h=0.0');
  for (let i = 0; i < 24; i++) conv.nextRelightHysteresis({ capturedCount: 256 });
  assert.equal(conv.state, 'converging');
  assert.equal(conv.nextRelightHysteresis({ capturedCount: 256 }), 0.5, 'Steady tracking must use h=0.5');
  assert.equal(conv.recordSweepDelta(0.0005, { allCaptured: true }), 'converging');
  assert.equal(conv.recordSweepDelta(0.0004, { allCaptured: true }), 'frozen');
  assert.equal(conv.isFrozen, true);
  assert.equal(conv.nextRelightHysteresis({ capturedCount: 256 }), null, 'Frozen state must emit 0 relight passes (0.00 ms)');
  // Light rotation immediately wakes GI!
  conv.onLightChanged({ hardCut: false });
  assert.equal(conv.state, 'converging');
  assert.equal(conv.nextRelightHysteresis({ capturedCount: 256 }), 0.5);

  // 6. Bitmask complementarity energy conservation & indoor rough-specular suppression
  // White furnace check: eFar = PI, vis = 1, ssgi = 0, albedo = 1 -> indirectDiffuse = 1.0 exactly!
  const wf = computeBitmaskComplementarityIndirect({
    eFar: [Math.PI, Math.PI, Math.PI],
    visUnoccludedFraction: 1.0,
    ssgiOccluded: [0, 0, 0],
    envDiffuseSh: [1, 1, 1],
    albedo: [1, 1, 1],
    metalness: 0,
    matAo: 1,
    roughness: 0.9,
    specEnvRad: [1, 1, 1],
    probeWeight: 1.0,
  });
  assert.ok(Math.abs(wf.indirectDiffuse[0] - 1.0) < 1e-6, `White furnace mismatch: ${wf.indirectDiffuse[0]}`);
  assert.ok(Math.abs(wf.roughSpecScale - 1.0) < 1e-6, 'White furnace roughSpecScale must be 1.0');

  // Shadowed indoor rough floor under bright outdoor sky -> rough specular suppressed strongly!
  const indoorRough = computeBitmaskComplementarityIndirect({
    eFar: [0.08 * Math.PI, 0.08 * Math.PI, 0.08 * Math.PI],
    visUnoccludedFraction: 0.9,
    ssgiOccluded: [0, 0, 0],
    envDiffuseSh: [1.2, 1.4, 1.8],
    albedo: [0.5, 0.5, 0.5],
    metalness: 0,
    matAo: 1,
    roughness: 0.80,
    specEnvRad: [1.2, 1.4, 1.8],
    probeWeight: 1.0,
  });
  const indoorMirror = computeBitmaskComplementarityIndirect({
    eFar: [0.08 * Math.PI, 0.08 * Math.PI, 0.08 * Math.PI],
    visUnoccludedFraction: 0.9,
    ssgiOccluded: [0, 0, 0],
    envDiffuseSh: [1.2, 1.4, 1.8],
    albedo: [0.5, 0.5, 0.5],
    metalness: 1.0,
    matAo: 1,
    roughness: 0.10,
    specEnvRad: [1.2, 1.4, 1.8],
    probeWeight: 1.0,
  });
  assert.ok(indoorRough.roughSpecScale < 0.25, `Shadowed indoor rough floor must suppress sky glow, got ${indoorRough.roughSpecScale}`);
  assert.equal(indoorMirror.roughSpecScale, 1.0, 'Mirror chrome (roughness=0.10) must not be damped by rough-specular normalization');

  // 7. Sample uniform packing & full-hemisphere streaming settle-to-freeze path
  const uBuf = packProbeGiSampleUniforms({ active: true, grid: [8, 4, 8], cols: 16, rows: 16, scroll: [-2, 1, 3] });
  assert.equal(uBuf.byteLength, PROBE_GI_SAMPLE_UNIFORM_BYTES);
  assert.equal(new Int32Array(uBuf)[8], -2);

  // Verify realistic streaming fill (frames 0..63) triggers fast post-capture settle (h=0.2) then steady (h=0.5) & freezes!
  const streamConv = createProbeGiConvergenceState({ probeCount: 256, maxDeltaThreshold: 1e-3, freezeConfirmSweeps: 2 });
  for (let f = 0; f < 24; f++) assert.equal(streamConv.nextRelightHysteresis({ capturedCount: 1 + f * 4 }), 0.0);
  // While still streaming (< 256 captured), uses fast propagation h=0.2 and refuses premature freeze!
  assert.equal(streamConv.nextRelightHysteresis({ capturedCount: 120 }), 0.2);
  assert.equal(streamConv.recordSweepDelta(0.0001, { allCaptured: false }), 'cold');
  // Once all 256 probes captured, transitions to 'converging' with 8 fast-settle dispatches at h=0.2, then h=0.5!
  for (let s = 0; s < 8; s++) assert.equal(streamConv.nextRelightHysteresis({ capturedCount: 256 }), 0.2);
  assert.equal(streamConv.state, 'converging');
  assert.equal(streamConv.nextRelightHysteresis({ capturedCount: 256 }), 0.5);
  assert.equal(streamConv.recordSweepDelta(0.0004, { allCaptured: true }), 'converging');
  assert.equal(streamConv.recordSweepDelta(0.0003, { allCaptured: true }), 'frozen');
  assert.equal(streamConv.nextRelightHysteresis({ capturedCount: 256 }), null);
});
