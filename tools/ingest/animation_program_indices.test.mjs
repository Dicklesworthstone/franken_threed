// Whole geometry/program modules, recording GPU resources; no shader execution.
import test from 'node:test';
import assert from 'node:assert/strict';
const root = process.env.F3D_INDEX_TEST_ROOT ? new URL(`file://${process.env.F3D_INDEX_TEST_ROOT}/`) : new URL('./', import.meta.url);
const {createGpuProgramGeometry, programGeometrySnapshot, createGpuBufferGeometry} = await import(new URL('gpu_buffer_geometry.mjs', root));
const {createProgramMeshes} = await import(new URL('animation_program_mesh.mjs', root));
import {createProgramIndexLowering} from './animation_program_indices.mjs';
import {compileEsslProgram} from './essl_wgsl.mjs';
import {createWebGLInstanceHistory} from './webgl_instance_history.mjs';
const raster = {blend: null, writeMask: 15, frontFace: 'ccw', cullMode: 'none', depthCompare: 'less-equal', depthWriteEnabled: true};
function attribute(array, extra = {}) {
  return {array, itemSize: 1, count: array.length, version: 0, updateRanges: [], normalized: false,
    onUploadCallback() {}, clearUpdateRanges() { this.updateRanges.length = 0; }, ...extra};
}
function fixture(t, {data = [0,1,2,3,4,5], C = Uint16Array, indexed = true, maxBytes = 1 << 20, maxEntries = 16} = {}) {
  const buffers = [], descriptors = [], cleanup = []; let fence = Promise.resolve(), failMapping = false;
  const device = {features: new Set(), limits: {maxBufferSize: 1 << 20, maxUniformBufferBindingSize: 65536}, lost: new Promise(() => {}),
    pushErrorScope() {}, popErrorScope: async () => null,
    queue: {onSubmittedWorkDone() { return fence; }, writeBuffer(b, offset, data, start = 0, size) {
      const width = data.BYTES_PER_ELEMENT ?? 1;
      b.bytes.set(new Uint8Array(data.buffer ?? data, (data.byteOffset ?? 0) + start * width, size === undefined ? data.byteLength - start * width : size * width), offset);
    }},
    createBuffer(d) { const b = {...d, bytes: new Uint8Array(d.size), dead: false, destroy() { this.dead = true; },
      getMappedRange() { if (failMapping) throw Error('mapping failed'); return this.bytes.buffer; }, unmap() {}}; buffers.push(b); return b; },
    createBindGroupLayout: d => d, createBindGroup: d => d, createPipelineLayout: d => d, createShaderModule: d => d,
    async createRenderPipelineAsync(d) { descriptors.push(d); return d; }};
  const source = {attributes: {}, index: indexed ? attribute(new C(data)) : null, drawRange: {start: 0, count: data.length}};
  const gpu = createGpuProgramGeometry(device, source, []);
  const fail = (code, message) => { throw Object.assign(Error(message), {code}); };
  const owner = createProgramMeshes({device, format: 'rgba32float', depthFormat: 'depth24plus', sampleCount: 1,
    maxDraws: maxEntries, label: 'flat-test', fail, lost: device.lost, maxIndexBytes: maxBytes,
    scoped(_d, fn) { return {value: fn(), errors: Promise.resolve()}; }});
  t.after(() => { for (const close of cleanup) close(); owner.dispose(); gpu.dispose(); assert.ok(buffers.every(b => b.dead)); });
  const add = (topology, flat = true) => owner.add(gpu, {program: {vertex: '// fixture', fragment: '// fixture',
    reflection: {uniformBufferSize: 16, textures: [], outputs: [{location: 0}], varyings: [{flat}]}}, raster, topology,
    ...(indexed && topology === 'line-strip' ? {stripIndexFormat: C === Uint16Array ? 'uint16' : 'uint32'} : {})});
  const stage = (r, options = {}) => { const c = {}; owner.stage(r, {programUniforms: new Uint8Array(16), ...options}, c); return c; };
  return {device, source, gpu, owner, add, stage, buffers, descriptors, cleanup,
    hold() { let release; fence = new Promise(r => { release = r; }); return release; },
    breakMapping() { failMapping = true; }};
}
const words = c => c.indexBuffer ? [...new Uint32Array(c.indexBuffer.bytes.buffer)].slice(c.first, c.first + c.count) : [];
for (const indexed of [false, true]) for (const C of [Uint8Array, Uint16Array, Uint32Array]) {
  for (const [topology, expected] of [['triangles', [2,0,1,5,3,4]], ['lines', [1,0,3,2,5,4]], ['line-strip', [1,0,2,1,3,2,4,3,5,4]]]) {
    test(`${topology}/${C.name}/${indexed}: preserves primitive order and last-vertex values`, async t => {
      const f = fixture(t, {indexed, C}); const r = await f.add(topology); f.owner.begin(); const c = f.stage(r);
      assert.deepEqual(words(c), expected); assert.equal(c.first, 0); assert.equal(c.indexFormat, 'uint32');
      assert.equal(c.pipeline.primitive.topology, topology === 'triangles' ? 'triangle-list' : 'line-list');
      assert.equal(c.pipeline.primitive.stripIndexFormat, undefined);
    });
  }
}
for (const C of [Uint8Array, Uint16Array, Uint32Array]) {
  const restart = 2 ** (8 * C.BYTES_PER_ELEMENT) - 1;
  for (const [topology, expected] of [['triangles', [2,0,1,6,4,5]], ['lines', [1,0,5,4,7,6]], ['line-strip', [1,0,2,1,5,4,6,5,7,6]]]) {
    test(`${C.name}/${topology}: restart markers do not become vertices or bridge strips`, async t => {
      const f = fixture(t, {C, data: [restart,0,1,2,restart,restart,4,5,6,7,restart,9]}); const r = await f.add(topology);
      assert.deepEqual(words(f.stage(r)), expected);
    });
  }
}
for (const topology of ['triangles', 'lines', 'line-strip']) {
  test(`${topology}: draw and geometry ranges bound grouping before lowering`, async t => {
    const f = fixture(t, {data: [9,8,7,6,5,4,3,2]}); const r = await f.add(topology);
    f.source.drawRange = {start: 2, count: 5};
    const c = f.stage(r, {first: 1, count: 5}); // indices 2..5, not an old full-buffer phase
    assert.deepEqual(words(c), topology === 'triangles' ? [5,7,6] : topology === 'lines' ? [6,7,4,5] : [6,7,5,6,4,5]);
  });
}
test('first lowering observes resident bytes, not unversioned CPU edits or replacement arrays', async t => {
  const f = fixture(t); const r = await f.add('triangles');
  f.source.index.array.fill(99); f.source.index.array = new Uint16Array([8,8,8,8,8,8]);
  assert.deepEqual(words(f.stage(r)), [2,0,1,5,3,4]);
});
test('partial uploads do not expose unselected edits; source-only versions do not invalidate', async t => {
  const f = fixture(t); const r = await f.add('triangles'); const first = f.stage(r);
  f.source.index.array.fill(9); f.source.index.version++;
  assert.equal(f.stage(r).indexBuffer, first.indexBuffer);
  f.source.index.updateRanges.push({start: 1, count: 1}); f.gpu.update();
  const second = f.stage(r); assert.deepEqual(words(second), [2,0,9,5,3,4]);
  assert.notEqual(second.indexBuffer, first.indexBuffer); assert.equal(first.indexBuffer.dead, false);
});
test('successful uploads followed by a callback failure still advance index history', async t => {
  const f = fixture(t); const r = await f.add('triangles'); const first = f.stage(r);
  f.source.index.array[2] = 12; f.source.index.version++; f.source.index.updateRanges.push({start: 2, count: 1});
  f.source.index.onUploadCallback = () => { throw Error('callback failed'); };
  assert.throws(() => f.gpu.update(), /callback failed/);
  assert.deepEqual(words(f.stage(r)), [12,0,1,5,3,4]); assert.equal(first.indexBuffer.dead, false);
});
test('released CPU index arrays remain usable for new lowered ranges and no-op updates', async t => {
  const f = fixture(t); const r = await f.add('line-strip');
  f.source.index.array = null; f.gpu.update();
  assert.deepEqual(words(f.stage(r, {first: 2, count: 3})), [3,2,4,3]);
});
test('ordinary index residency also survives an onUpload array release', t => {
  const f = fixture(t); const index = attribute(new Uint16Array([0,1,2]));
  index.onUploadCallback = () => { index.array = null; };
  const position = attribute(new Float32Array(9), {itemSize: 3, count: 3});
  const g = createGpuBufferGeometry(f.device, {attributes: {position}, index}); f.cleanup.push(() => g.dispose());
  assert.doesNotThrow(() => g.update()); assert.equal(g.bufferBytes, 44);
});
async function faceFixture(t, {ids = true, maxBytes, limits, both = true, smooth = false, bump = false} = {}) {
  const f = fixture(t, {maxBytes, data: [1, 3, 0, 2, 65535, 2, 0, 3]});
  Object.assign(f.device.limits, limits);
  const varying = bump ? 'vBumpMapUv' : smooth ? 'vNormal' : 'vViewPosition';
  const type = bump ? 'vec2' : 'vec3';
  const program = compileEsslProgram(
    `#version 300 es
    in vec3 position; in vec3 normal; out ${type} ${varying};
    void main() { ${varying} = ${type}(position + normal); gl_Position = vec4(position, ${ids ? 'float(gl_VertexID)' : '1.0'}); }`,
    `#version 300 es
    precision highp float; in ${type} ${varying}; out vec4 color;
    void main() { ${bump ? `
      color = vec4(dFdx(vBumpMapUv), ${both ? 'dFdy(vBumpMapUv)' : 'vBumpMapUv'});` : smooth ? `
      vec3 nonPerturbedNormal = normalize(vNormal);
      vec3 dxy = max(abs(dFdx(nonPerturbedNormal)), abs(${both ? 'dFdy(nonPerturbedNormal)' : 'nonPerturbedNormal'}));
      color = vec4(dxy, 1.0);` : `
      color = vec4(normalize(cross(dFdx(vViewPosition), ${both ? 'dFdy(vViewPosition)' : 'vViewPosition'})), 1.0);`}
    }`);
  assert.equal(!!program.reflection.viewPositionDerivatives, !smooth && !bump && both);
  assert.equal(!!program.reflection.normalDerivatives, smooth && both);
  assert.equal(!!program.reflection.bumpDerivatives, bump && both);
  f.source.attributes.position = attribute(Float32Array.from({length: 12}, (_, i) => i), {itemSize:3, count:4});
  const gpu = createGpuProgramGeometry(f.device, f.source, program.reflection.attributes, {sceneOwnedBuffers:true});
  f.cleanup.push(() => gpu.dispose());
  const record = await f.owner.add(gpu, {program, raster});
  f.owner.begin();
  return {...f, gpu, draw: (opts = {}) => f.stage(record, {first: 1, ...opts})};
}
test('view derivatives keep source vertex IDs across restarts, winding changes and later uploads', async t => {
  const f = await faceFixture(t);
  const a = f.draw(), ids = c => [...new Uint32Array(c.vertexBuffers.at(-1).bytes.buffer)];
  assert.equal(a.indexBuffer, null);
  assert.equal(a.count, 6);
  assert.deepEqual(ids(a), [3, 0, 2, 2, 0, 3]);
  assert.deepEqual([...new Float32Array(a.vertexBuffers[0].bytes.buffer)].slice(0, 6), [9, 10, 11, 0, 1, 2]);
  assert.equal(a.pipeline.vertex.buffers[1].arrayStride, 0);
  assert.equal(a.pipeline.vertex.buffers[2].attributes[0].format, 'uint32');
  assert.match(a.pipeline.vertex.module.code, /@location\(2\) f3d_vertex_index: u32/);
  f.source.index.array[1] = 1;
  const b = f.draw({frontFaceCW: true});
  assert.equal(b.vertexBuffers[2], a.vertexBuffers[2]);
  assert.equal(b.pipeline.primitive.frontFace, 'cw');
  f.source.index.version++; f.source.index.updateRanges.push({start: 1, count: 1});
  f.gpu.update();
  assert.deepEqual(ids(f.draw()), [1, 0, 2, 2, 0, 3]);
  assert.deepEqual(ids(a), [3, 0, 2, 2, 0, 3]);
  assert.equal(a.vertexBuffers[2].dead, false);
});
for (const bump of [false, true])
test(`r186 ${bump ? 'bump mapping' : 'geometry roughness'} uses independent corners with source IDs only for paired derivatives`, async t => {
  for (const ids of [false, true]) {
    const f = await faceFixture(t, {smooth: !bump, bump, ids}), c = f.draw();
    assert.equal(c.indexBuffer, null);
    assert.equal(c.count, 6);
    assert.equal(c.vertexBuffers.length, ids ? 3 : 2);
    if (ids) assert.deepEqual([...new Uint32Array(c.vertexBuffers.at(-1).bytes.buffer)], [3, 0, 2, 2, 0, 3]);
  }
  const single = await faceFixture(t, {smooth: !bump, bump, both: false});
  assert.deepEqual(words(single.draw()), [3, 0, 2, 2, 0, 3]);
});
test('view derivatives without IDs reuse the normal vertex layout and preserve default attributes', async t => {
  const f = await faceFixture(t, {ids: false}), c = f.draw();
  assert.equal(c.indexBuffer, null);
  assert.equal(c.vertexBuffers.length, 2);
  assert.equal(f.descriptors.length, 2);
});
test('source ID draws keep native indexing when input slots or corner bytes run out, or only one derivative is used', async t => {
  // 24 restart bytes + 72 position bytes fit, but a further 24 ID bytes do not.
  for (const options of [{maxBytes: 119}, {limits: {maxVertexBuffers: 2}}, {limits: {maxVertexAttributes: 2}}, {both: false}]) {
    const f = await faceFixture(t, options), c = f.draw();
    assert.deepEqual(words(c), [3, 0, 2, 2, 0, 3]);
    assert.equal(c.vertexBuffers.length, 2);
    assert.match(c.pipeline.vertex.module.code, /@builtin\(vertex_index\) f3d_vertex_index: u32/);
    assert.equal(f.buffers.some(b => /\/(cube-corners|corner-ids)$/.test(b.label)), false);
  }
});
async function cubeFixture(t, maxBytes, vertexIndex = false, explicitLod = false, {
  data = [3, 1, 2, 0, 2, 1], vertices = 4, instanceHistory, C = Uint16Array, instanced,
} = {}) {
  const f = fixture(t, {maxBytes, data, C});
  if (instanced !== undefined) {
    f.source.isInstancedBufferGeometry = instanced;
    f.source.attributes.shift = attribute(new Float32Array([7, 9]), {isInstancedBufferAttribute:true, meshPerAttribute:2});
  }
  const program = compileEsslProgram(
    `#version 300 es
    ${instanced !== undefined ? 'in float shift;' : ''}
    in vec3 position; out vec3 dir;
    void main() { dir = position${instanced !== undefined ? ' + vec3(shift)' : ''}; gl_Position = vec4(position, ${vertexIndex ? 'float(gl_VertexID)' : '1.0'}); }`,
    `#version 300 es
    precision highp float; in vec3 dir; uniform samplerCube env; out vec4 color;
    void main() { color = ${explicitLod ? 'textureLod(env, dir, 0.0)' : 'texture(env, dir)'}; }`);
  assert.equal(!!program.reflection.implicitCubeLod, !explicitLod);
  const array = new Float32Array(vertices * 3);
  array.set([0,1,2, 3,4,5, 6,7,8, 9,10,11]);
  const position = f.source.attributes.position = attribute(array, {itemSize:3, count:vertices});
  const gpu = createGpuProgramGeometry(f.device, f.source, program.reflection.attributes, {sceneOwnedBuffers:true, instanceHistory});
  f.cleanup.push(() => gpu.dispose());
  const r = await f.owner.add(gpu, {program, raster, textures:[{view:{}, sampler:{}, samplerDescriptor:{lodMaxClamp:5}}]});
  f.owner.begin();
  return {...f, position, gpu, draw: (opts = {}) => f.stage(r, {programUniforms:new Uint8Array(program.reflection.uniformBufferSize), ...opts})};
}
for (const instanced of [true, false]) {
  test(`cube expansion preserves instance slots and divisors (instanced geometry: ${instanced})`, async t => {
    const data = [3,1,2,65535,0,2,1];
    const f = await cubeFixture(t, instanced ? 96 : 120, false, false, {instanced, data});
    const g = programGeometrySnapshot(f.gpu, f.device);
    const slot = g.layouts.findIndex(l => l.stepMode === 'instance'), vertex = 1 - slot;
    const resident = g.vertexBuffers[slot];
    const draw = () => f.draw({instanceCount: instanced ? 6 : 4});
    const first = draw();
    assert.equal(first.indexBuffer, null);
    assert.equal(first.instanceCount, 4);
    assert.equal(first.vertexBuffers[slot], resident);
    assert.deepEqual([...new Float32Array(resident.bytes.buffer)], [7,7,9,9]);
    const expanded = first.vertexBuffers[vertex];
    assert.deepEqual([...new Float32Array(expanded.bytes.buffer)].filter((_, i) => i%3 === 0), [9,3,6,0,6,3]);
    const shift = f.source.attributes.shift;
    shift.array[1] = 13; shift.version++; f.gpu.update();
    assert.equal(draw().vertexBuffers[vertex], expanded);
    assert.deepEqual([...new Float32Array(resident.bytes.buffer)], [7,7,13,13]);
    const release = f.hold(); f.owner.begin();
    f.position.array[9] = 90; f.position.version++; f.gpu.update();
    assert.deepEqual(words(draw()), [3,1,2,0,2,1]);
    release(); await Promise.resolve(); await Promise.resolve();
    assert.equal(expanded.dead, true);
    assert.equal(resident.dead, false);
    f.breakMapping();
    assert.throws(draw, /mapping failed/);
    assert.equal(resident.dead, false);
    assert.equal(f.buffers.at(-1).dead, true);
  });
}
test('implicit cube LOD expands only submitted corners and tracks resident vertex and index changes', async t => {
  const f = await cubeFixture(t, 1024);
  const draw = () => f.draw({first:1, count:4});
  const a = draw();
  assert.equal(a.indexBuffer, null); assert.equal(a.first, 0); assert.equal(a.count, 3);
  const values = command => [...new Float32Array(command.vertexBuffers[0].bytes.buffer)];
  assert.deepEqual(values(a), [3,4,5, 6,7,8, 0,1,2]);
  f.owner.begin(); f.gpu.update();
  assert.equal(draw().vertexBuffers[0], a.vertexBuffers[0]);
  f.position.array[3] = 33; f.position.array[4] = 44;
  f.position.updateRanges.push({start:3,count:1}); f.position.version++; f.gpu.update();
  const b = draw();
  assert.deepEqual(values(b), [33,4,5, 6,7,8, 0,1,2]);
  assert.equal(values(a)[0], 3);
  f.source.index.array[1] = 3; f.source.index.version++; f.gpu.update();
  assert.deepEqual(values(draw()), [9,10,11, 6,7,8, 0,1,2]);
});
test('cube corners reflect accepted writes even when the upload callback throws', async t => {
  for (const shared of [false, true]) {
    const instanceHistory = shared ? createWebGLInstanceHistory({geometry:true}) : null;
    const f = await cubeFixture(t, 1024, false, false, {vertices:8192, instanceHistory});
    if (shared) f.cleanup.push(() => instanceHistory.dispose());
    const first = f.draw(), error = new Error('after vertex upload');
    let calls = 0;
    f.position.onUploadCallback = () => {
      calls++;
      f.position.array[3] = 99;
      assert.equal(new Float32Array(f.draw().vertexBuffers[0].bytes.buffer)[3], 33);
      throw error;
    };
    f.position.array[3] = 33; f.position.version++;
    assert.throws(() => f.gpu.update(), e => e === error);
    assert.equal(calls, 1);
    const accepted = f.draw();
    assert.equal(new Float32Array(accepted.vertexBuffers[0].bytes.buffer)[3], 33);
    assert.equal(new Float32Array(first.vertexBuffers[0].bytes.buffer)[3], 3);
    assert.equal(f.draw().vertexBuffers[0], accepted.vertexBuffers[0]);
    f.position.onUploadCallback = () => { calls++; };
    f.gpu.update();
    assert.equal(calls, 2);
    assert.equal(new Float32Array(f.draw().vertexBuffers[0].bytes.buffer)[3], 99);
  }
});
test('implicit cube LOD keeps independent corners after a large scene stream changes sparsely', async t => {
  const history = createWebGLInstanceHistory({geometry:true});
  const f = await cubeFixture(t, 1024, false, false, {vertices:8192, instanceHistory:history});
  f.cleanup.push(() => history.dispose());
  const values = command => {
    assert.equal(command.indexBuffer, null);
    return [...new Float32Array(command.vertexBuffers[0].bytes.buffer)];
  };
  const first = f.draw();
  f.position.array[3] = 33;
  f.position.version++; f.gpu.update();
  const changed = f.draw();
  assert.deepEqual(values(changed), [9,10,11, 33,4,5, 6,7,8, 0,1,2, 6,7,8, 33,4,5]);
  assert.equal(values(first)[3], 3);
  f.position.array[4] = 44; // Outside the requested range, still 4 on the GPU.
  f.position.array[5] = -0;
  f.position.updateRanges.push({start:5, count:1});
  f.position.version++; f.gpu.update();
  const partial = f.draw();
  assert.deepEqual(values(partial).slice(-3), [33,4,-0]);
  assert.deepEqual(values(changed).slice(-3), [33,4,5]);
  f.gpu.update();
  assert.equal(f.draw().vertexBuffers[0], partial.vertexBuffers[0]);
});
for (const C of [Uint8Array, Uint16Array, Uint32Array]) {
  test(`implicit cube LOD expands only complete triangles between ${C.name} restarts`, async t => {
    const marker = 2 ** (8 * C.BYTES_PER_ELEMENT) - 1;
    const data = [3, 1, 2, marker, 0, 1, 2, 3, marker, marker, 3, 2, 0, 1];
    const f = await cubeFixture(t, 1024, false, false, {data, C});
    f.source.index.array[4] = 2; // The unrequested edit must stay invisible.
    const a = f.draw({first:1, count:13});
    assert.equal(a.indexBuffer, null); assert.equal(a.count, 6);
    assert.deepEqual([...new Float32Array(a.vertexBuffers[0].bytes.buffer)],
      [0,1,2, 3,4,5, 6,7,8, 9,10,11, 6,7,8, 0,1,2]);
    assert.equal(f.draw({first:1, count:13}).vertexBuffers[0], a.vertexBuffers[0]);
    const ids = await cubeFixture(t, 1024, true, false, {data, C});
    assert.deepEqual(words(ids.draw({first:1, count:13})), [0,1,2,3,2,0]);
  });
}

test('implicit cube LOD resumes expansion when the previous frame releases its bytes', async t => {
  const f = await cubeFixture(t, 72);
  const first = f.draw(), release = f.hold();
  f.position.array[3] = 23; f.position.version++; f.gpu.update();
  f.owner.begin();
  assert.equal(f.draw().indexBuffer, programGeometrySnapshot(f.gpu, f.device).indexBuffer);
  assert.equal(first.vertexBuffers[0].dead, false);
  release(); await Promise.resolve(); await Promise.resolve();
  assert.equal(first.vertexBuffers[0].dead, true);
  const recovered = f.draw();
  assert.equal(recovered.indexBuffer, null);
  assert.equal(new Float32Array(recovered.vertexBuffers[0].bytes.buffer)[3], 23);
});

test('restarted cube draws keep lowered indices while waiting and clean up failed corner mappings', async t => {
  const data = [0,1,2,65535,3,1,0];
  const f = await cubeFixture(t, 96, false, false, {data});
  const first = f.draw(), release = f.hold();
  f.position.array[0] = -3; f.position.version++; f.gpu.update();
  f.owner.begin();
  const waiting = f.draw();
  assert.deepEqual(words(waiting), [0,1,2,3,1,0]);
  assert.equal(f.draw().indexBuffer, waiting.indexBuffer);
  release(); await Promise.resolve(); await Promise.resolve();
  assert.equal(first.vertexBuffers[0].dead, true);
  const recovered = f.draw();
  assert.equal(recovered.indexBuffer, null);
  assert.equal(new Float32Array(recovered.vertexBuffers[0].bytes.buffer)[0], -3);
  assert.equal(waiting.indexBuffer.dead, false);
  const broken = await cubeFixture(t, 96, false, false, {data});
  broken.breakMapping();
  assert.throws(() => broken.draw(), /mapping failed/);
  assert.equal(broken.buffers.at(-1).dead, true);
});

test('a changed pose releases corners from earlier draw ranges without dropping their index history', async t => {
  const f = await cubeFixture(t, 72);
  const a = f.draw({first:0, count:3}), b = f.draw({first:3, count:3});
  const release = f.hold(); f.owner.begin();
  f.position.array[0] = 12; f.position.version++; f.gpu.update();
  assert.ok(f.draw().indexBuffer);
  release(); await Promise.resolve(); await Promise.resolve();
  assert.ok(a.vertexBuffers[0].dead && b.vertexBuffers[0].dead);
  assert.equal(f.draw().indexBuffer, null);
});

test('repeated vertex changes cannot crowd out required restart indices', async t => {
  const data = [0,1,2,65535,3,1,0];
  for (const budget of [72,96]) {
    const f = await cubeFixture(t, budget, false, false, {data});
    const first = f.draw(), release = f.hold();
    f.owner.begin();
    let fallback;
    for (let i = 1; i <= 4; i++) {
      f.position.array[0] = i; f.position.version++; f.gpu.update();
      const staged = f.draw();
      assert.deepEqual(words(staged), [0,1,2,3,1,0]);
      fallback ??= staged.indexBuffer;
      assert.equal(staged.indexBuffer, fallback);
    }
    const charged = () => f.buffers.filter(b => !b.dead && /\/(cube-corners|lowered-indices)$/.test(b.label))
      .reduce((total, b) => total + b.size, 0);
    assert.equal(charged(), budget === 72 ? 24 : 96);
    release(); await Promise.resolve(); await Promise.resolve();
    assert.equal(charged(), 24);
    assert.equal(fallback.dead, false);
    const current = f.draw();
    if (budget === 96) {
      assert.equal(first.indexBuffer, null);
      assert.equal(current.indexBuffer, null);
      assert.equal(new Float32Array(current.vertexBuffers[0].bytes.buffer)[0], 4);
    } else assert.equal(current.indexBuffer, fallback);
    assert.ok(charged() <= budget);
  }
});

test('explicit cube LOD, observable vertex IDs and over-budget corners keep native indexed commands', async t => {
  for (const args of [[1024,false,true], [1024,true,false], [32,false,false]]) {
    const f = await cubeFixture(t, ...args);
    const command = f.draw();
    assert.equal(command.indexBuffer, programGeometrySnapshot(f.gpu, f.device).indexBuffer);
    assert.equal(command.count, 6);
  }
});

test('mixed line and triangle programs never collide in the index cache', async t => {
  const f = fixture(t); const [tri, line] = await Promise.all([f.add('triangles'), f.add('lines')]);
  f.owner.begin(); const a = f.stage(tri), b = f.stage(line);
  assert.deepEqual(words(a), [2,0,1,5,3,4]); assert.deepEqual(words(b), [1,0,3,2,5,4]);
  assert.notEqual(a.indexBuffer, b.indexBuffer); assert.equal(a.indexBuffer.dead, false);
});
test('replaced index storage invalidates lowering without changing program layout', async t => {
  const f = fixture(t); const r = await f.add('triangles'); const a = f.stage(r);
  f.source.index = attribute(new Uint32Array([6,7,8,9,10,11])); f.gpu.update();
  assert.deepEqual(words(f.stage(r)), [8,6,7,11,9,10]); assert.equal(a.indexBuffer.dead, false);
});
test('superseded same-frame buffers retire only after the next frame fence', async t => {
  const f = fixture(t); const r = await f.add('triangles'); f.owner.begin(); const a = f.stage(r);
  f.source.index.array[0] = 7; f.source.index.version++; f.gpu.update(); const b = f.stage(r);
  assert.equal(a.indexBuffer.dead, false); const release = f.hold(); f.owner.begin();
  await Promise.resolve(); assert.equal(a.indexBuffer.dead, false);
  release(); await Promise.resolve(); await Promise.resolve(); assert.equal(a.indexBuffer.dead, true);
  assert.equal(b.indexBuffer.dead, false); assert.equal(f.stage(r).indexBuffer, b.indexBuffer);
});
test('retired buffers remain charged until their completion fence settles', async t => {
  const f = fixture(t, {maxBytes: 48}); const r = await f.add('triangles'); f.owner.begin(); f.stage(r);
  f.source.index.array[0] = 7; f.source.index.version++; f.gpu.update(); f.stage(r);
  f.source.index.array[0] = 8; f.source.index.version++; f.gpu.update();
  assert.throws(() => f.stage(r), {code: 'ANIMATION_RENDER_LIMIT'});
  const release = f.hold(); f.owner.begin(); assert.throws(() => f.stage(r), {code: 'ANIMATION_RENDER_LIMIT'});
  release(); await Promise.resolve(); await Promise.resolve(); assert.deepEqual(words(f.stage(r)), [2,8,1,5,3,4]);
});
test('empty strips and incomplete lists allocate no lowered buffer', async t => {
  const f = fixture(t); const r = await f.add('line-strip'); const before = f.buffers.length;
  for (const count of [0,1]) assert.equal(f.stage(r, {count}).count, 0);
  assert.equal(f.buffers.length, before);
});
test('unchanged topology is reused across frames; smooth strips retain native strip pipelines', async t => {
  const f = fixture(t); const flat = await f.add('triangles'), smooth = await f.add('line-strip', false);
  f.owner.begin(); const a = f.stage(flat); f.owner.begin(); assert.equal(f.stage(flat).indexBuffer, a.indexBuffer);
  const b = f.stage(smooth); assert.equal(b.pipeline.primitive.topology, 'line-strip');
  assert.equal(b.pipeline.primitive.stripIndexFormat, 'uint16'); assert.equal(b.indexFormat, 'uint16');
});
test('index allocation and mapping failures release the new resource', async t => {
  const f = fixture(t); const r = await f.add('triangles'); f.breakMapping();
  assert.throws(() => f.stage(r), /mapping failed/); assert.equal(f.buffers.at(-1).dead, true);
});
test('entry bounds and size limits reject before allocating unbounded buffers', t => {
  const f = fixture(t); const cache = createProgramIndexLowering(f.device, {label: 'bounds', fail: (code, message) => { throw Object.assign(Error(message), {code}); }, maxBytes: 64, maxEntries: 1});
  f.cleanup.push(() => cache.dispose()); const s = programGeometrySnapshot(f.gpu, f.device); cache.begin();
  cache.prepare(f.gpu, s, 'triangles', 0, 3); const before = f.buffers.length;
  assert.throws(() => cache.prepare(f.gpu, s, 'lines', 0, 4), {code: 'ANIMATION_RENDER_LIMIT'});
  assert.equal(f.buffers.length, before);
  assert.throws(() => cache.prepare({}, {indexBuffer: null, vertexCount: 1e9}, 'line-strip', 0, 1e9), {code: 'ANIMATION_RENDER_LIMIT'});
});
