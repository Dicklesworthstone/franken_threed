// Whole program/geometry owners with recording GPU resources; no shader execution.
import test from 'node:test';
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
import {createProgramUniformArena, snapshotSharedUniform} from './animation_program_uniforms.mjs';
const root = process.env.F3D_UNIFORM_TEST_ROOT ? pathToFileURL(process.env.F3D_UNIFORM_TEST_ROOT + '/') : new URL('./', import.meta.url);
const {createProgramMeshes} = await import(new URL('animation_program_mesh.mjs', root));
const {createGpuProgramGeometry} = await import(new URL('gpu_buffer_geometry.mjs', root));
const fail = (code, message) => { throw Object.assign(Error(message), {code}); };
function fixture(t, {maxDraws = 32, maxBytes = 1 << 22, maxBufferSize = 1 << 22, alignment = 256, maxBinding = 65536} = {}) {
  const buffers = [], groups = [], pipelines = [], writes = [], clean = [], scopes = [];
  let scopeGate = Promise.resolve(), pipelineGate = Promise.resolve(), lose, scopeError = null, allocationError = null, groupError = null;
  const device = {limits: {maxBufferSize, maxUniformBufferBindingSize: maxBinding, minUniformBufferOffsetAlignment: alignment},
    features: new Set(), lost: new Promise(resolve => { lose = resolve; }),
    pushErrorScope(kind) { scopes.push(kind); }, popErrorScope() { scopes.pop(); return Promise.resolve(null); },
    createBuffer(d) {
      if (allocationError) throw allocationError;
      assert.ok(d.size <= maxBufferSize); assert.equal(d.size % 4, 0);
      const b = {...d, bytes: new Uint8Array(d.size), dead: false, destroy() { this.dead = true; },
        getMappedRange() { return this.bytes.buffer; }, unmap() {}}; buffers.push(b); return b;
    },
    createBindGroupLayout: d => d, createPipelineLayout: d => d, createShaderModule: d => d,
    createBindGroup(d) {
      if (groupError) throw groupError;
      for (const entry of d.entries) if (entry.resource.buffer) {
        assert.ok(entry.resource.size <= maxBinding); assert.ok(entry.resource.size <= entry.resource.buffer.size);
        assert.equal(entry.resource.buffer.dead, false);
      }
      groups.push(d); return d;
    },
    async createRenderPipelineAsync(d) { pipelines.push(d); await pipelineGate; return d; },
    createRenderPipeline(d) { pipelines.push(d); return d; },
    queue: {onSubmittedWorkDone: async () => {}, writeBuffer(buffer, offset, data, start = 0, length) {
      assert.equal(buffer.dead, false); const w = data.BYTES_PER_ELEMENT ?? 1;
      const bytes = new Uint8Array(data.buffer ?? data, (data.byteOffset ?? 0) + start * w,
        length === undefined ? data.byteLength - start * w : length * w);
      assert.equal(bytes.byteLength % 4, 0); buffer.bytes.set(bytes, offset);
      writes.push({buffer, offset, bytes: bytes.slice()});
    }},
  };
  function scoped(_device, fn) {
    device.pushErrorScope('validation'); device.pushErrorScope('out-of-memory');
    let value, error; try { value = fn(); } catch (e) { error = e; }
    device.popErrorScope(); device.popErrorScope();
    const reported = scopeError;
    const errors = scopeGate.then(() => { if (error) throw error; if (reported) throw reported; });
    return {value, error, errors};
  }
  const gpu = createGpuProgramGeometry(device, {attributes: {}, drawRange: {start: 0, count: 3}}, []);
  const owner = createProgramMeshes({device, format: 'rgba32float', depthFormat: null, sampleCount: 1, maxDraws,
    label: 'uniform-test', fail, scoped, lost: device.lost, maxUniformBytes: maxBytes});
  const raster = {blend: null, frontFace: 'ccw', cullMode: 'none', writeMask: 15};
  const program = size => ({vertex: '// compiled vertex fixture', fragment: '// compiled fragment fixture',
    reflection: {textures: [], outputs: [{location: 0}], uniformBufferSize: size}});
  const add = (size, options = {}) => owner.add(gpu, {program: program(size), raster, ...options});
  const stage = (record, value, input = {}) => {
    const bytes = new Uint8Array(record.reflection.uniformBufferSize).fill(value), command = {};
    owner.stage(record, {programUniforms: bytes, ...input}, command); return command;
  };
  t.after(() => { for (const close of clean) close(); owner.dispose(); gpu.dispose(); assert.ok(buffers.every(b => b.dead)); assert.equal(scopes.length, 0); });
  return {device, owner, gpu, add, stage, program, raster, buffers, groups, pipelines, writes, clean, lose, scoped,
    arena(options = {}) { const a = createProgramUniformArena(device, {maxDraws, label: 'uniform-test', fail, scoped, maxBytes, ...options}); clean.push(() => a.dispose()); return a; },
    holdScopes() { let release; scopeGate = new Promise(r => { release = r; }); return release; },
    holdPipelines() { let release; pipelineGate = new Promise(r => { release = r; }); return release; },
    errors({scope = null, allocation = null, group = null} = {}) { scopeError = scope; allocationError = allocation; groupError = group; }};
}
function contents(command) {
  const {group, offset} = command.program, {buffer, size} = group.entries[0].resource;
  assert.equal(group.layout, command.pipeline.layout.bindGroupLayouts[0]);
  assert.ok(offset + size <= buffer.size);
  return buffer.bytes.slice(offset, offset + size);
}
for (const size of [4096, 32768, 65536]) {
  test(`${size}-byte shaders support every configured draw, not a guessed 1 KiB average`, async t => {
    const f = fixture(t), r = await f.add(size), commands = [];
    const allocations = [f.buffers.length, f.groups.length];
    f.owner.begin(); for (let i = 0; i < 32; i++) commands.push(f.stage(r, i + 1));
    f.owner.write();
    assert.deepEqual([f.buffers.length, f.groups.length], allocations, 'submission allocates neither buffers nor groups');
    commands.forEach((c, i) => assert.deepEqual(contents(c), new Uint8Array(size).fill(i + 1)));
    assert.ok(f.owner.uniformDiagnostics.allocatedBytes <= 1 << 22);
  });
}
test('per-buffer limits split capacity into native pages, never one oversized allocation', async t => {
  const f = fixture(t, {maxDraws: 8, maxBufferSize: 65536}), r = await f.add(32768), commands = [];
  f.owner.begin(); for (let i = 0; i < 8; i++) commands.push(f.stage(r, i)); f.owner.write();
  assert.equal(new Set(commands.map(c => c.program.group.entries[0].resource.buffer)).size, 4);
  commands.forEach((c, i) => assert.equal(contents(c)[0], i));
  assert.equal(f.owner.uniformDiagnostics.pages, 4);
});
for (const alignment of [32, 64, 128, 256]) {
  test(`uses supplied ${alignment}-byte alignment and non-overlapping mixed-size packets`, async t => {
    const f = fixture(t, {alignment, maxDraws: 8}), small = await f.add(20), large = await f.add(32768);
    const commands = Array.from({length: 8}, (_, i) => f.stage(i % 2 ? large : small, i + 10)); f.owner.write();
    for (const [i, c] of commands.entries()) {
      assert.equal(c.program.offset % alignment, 0); assert.ok(contents(c).every(x => x === i + 10));
    }
  });
}
test('concurrent programs of the same reflected size share validated layouts and page bindings', async t => {
  const f = fixture(t, {maxDraws: 8}); const records = await Promise.all(Array.from({length: 12}, () => f.add(32768)));
  const commands = records.slice(0, 8).map((r, i) => f.stage(r, i)); f.owner.write();
  assert.equal(new Set(records.map(r => r.pipelines.normal.layout.bindGroupLayouts[0])).size, 1);
  assert.equal(new Set(commands.map(c => c.program.group)).size, 1);
  assert.equal(f.groups.length, 1); assert.equal(f.owner.uniformDiagnostics.bindings, 1);
});
test('growth preserves already staged bytes, original bindings, and every earlier command', async t => {
  const f = fixture(t, {maxDraws: 8, maxBufferSize: 65536}), small = await f.add(16);
  const first = f.stage(small, 1), original = first.program.group;
  const large = await f.add(65536); const second = f.stage(large, 2); f.owner.write();
  assert.equal(first.program.group, original); assert.ok(contents(first).every(x => x === 1)); assert.ok(contents(second).every(x => x === 2));
  assert.equal(original.entries[0].resource.buffer.dead, false);
  f.owner.begin(); const reused = f.stage(small, 3); f.owner.write();
  assert.equal(reused.program.group, original); assert.equal(reused.program.offset, first.program.offset);
});
test('all registered block layouts are bound on newly added pages', async t => {
  const f = fixture(t, {maxDraws: 8, maxBufferSize: 65536}), small = await f.add(32768), large = await f.add(65536);
  const commands = [];
  for (let i = 0; i < 4; i++) commands.push(f.stage(large, i + 1));
  for (let i = 0; i < 4; i++) commands.push(f.stage(small, i + 5));
  f.owner.write(); commands.forEach((c, i) => assert.ok(contents(c).every(x => x === i + 1)));
});
test('tight byte limits fail explicitly without losing draw slots or prior packet contents', async t => {
  const f = fixture(t, {maxDraws: 8, maxBytes: 65536}), small = await f.add(16), large = await f.add(32768);
  const a = f.stage(large, 1); assert.throws(() => f.stage(large, 2, {programUniforms: new Uint8Array(8)}), {code: 'ANIMATION_RENDER_VALUE'});
  const b = f.stage(large, 2);
  assert.throws(() => f.stage(small, 3), {code: 'ANIMATION_RENDER_LIMIT'});
  f.owner.write(); assert.equal(contents(a)[0], 1); assert.equal(contents(b)[0], 2);
  assert.equal(f.owner.uniformDiagnostics.draws, 2);
  assert.equal(f.owner.uniformDiagnostics.allocatedBytes, 65536);
  f.owner.begin(); const c = f.stage(small, 4); f.owner.write(); assert.equal(contents(c)[0], 4);
});
test('draw count is independent of the available bytes and resets at begin', async t => {
  const f = fixture(t, {maxDraws: 2}), r = await f.add(16); f.stage(r, 1); f.stage(r, 2);
  assert.throws(() => f.stage(r, 3), {code: 'ANIMATION_RENDER_LIMIT'});
  f.owner.begin(); f.stage(r, 4); assert.equal(f.owner.uniformDiagnostics.draws, 1);
});
test('subarray snapshots preserve raw float bits after mutation and detachment', async t => {
  const f = fixture(t), r = await f.add(16);
  const data = new Uint32Array([123, 0x7f800001, 0xffc12345, 0x80000000, 0x7f800000, 456]);
  const expected = new Uint8Array(data.buffer, 4, 16).slice(), command = {};
  f.owner.stage(r, {programUniforms: new Uint8Array(data.buffer, 4, 16)}, command);
  data.fill(0); structuredClone(data.buffer, {transfer: [data.buffer]}); f.owner.write();
  assert.deepEqual(contents(command), expected);
  assert.throws(() => f.stage(r, 0, {programUniforms: new Uint8Array(new SharedArrayBuffer(16))}), {code: 'ANIMATION_RENDER_VALUE'});
  assert.equal(f.owner.uniformDiagnostics.draws, 1);
});
test('program groups reuse only a validated layout and its ordered GPU views and samplers', async t => {
  const f = fixture(t), program = f.program(16);
  program.reflection.textures = [
    {sampleType: 'float', dimension: 'cube', viewDimension: '2d-array', textureBinding: 0, samplerBinding: 1},
    {sampleType: 'float', dimension: '2d', textureBinding: 2, samplerBinding: 3},
  ];
  const atlas = {view: {}, cubeArrayView: {}, sampler: {}}, map = {view: {}, sampler: {}};
  const add = () => f.add(16, {program, textures: [{...atlas}, {...map}]});
  const first = await add();
  atlas.view = {};
  const again = await add();
  assert.equal(first.textureGroup, again.textureGroup);
  const a = f.stage(first, 17), b = f.stage(again, 32);
  f.owner.write();
  assert.equal(contents(a)[0], 17); assert.equal(contents(b)[0], 32);
  atlas.cubeArrayView = {};
  const changed = await add();
  assert.notEqual(changed.textureGroup, first.textureGroup);
  assert.equal(changed.textureGroup.entries[0].resource, atlas.cubeArrayView);
  map.sampler = {};
  const error = Error('invalid sampled binding');
  f.errors({scope: error}); await assert.rejects(add(), e => e === error);
  const rejected = f.groups.at(-1);
  f.errors();
  const retry = await add();
  assert.notEqual(retry.textureGroup, rejected);
  assert.notEqual(retry.textureGroup, changed.textureGroup);
  assert.equal(retry.textureGroup.entries[3].resource, map.sampler);
  assert.equal((await add()).textureGroup, retry.textureGroup);
  program.reflection.textures[1].textureBinding = 4;
  assert.notEqual((await add()).textureGroup, retry.textureGroup);
});

test('registration snapshots shader, texture and raster inputs before uniform growth yields', async t => {
  const f = fixture(t), release = f.holdScopes();
  const program = f.program(16), view = {}, sampler = {}, texture = {view, sampler, sampleType: 'float'};
  program.reflection.textures = [{sampleType: 'float', dimension: '2d', textureBinding: 0, samplerBinding: 1}];
  const raster = {...f.raster, blendConstant: [0.1,0.2,0.3,0.4]};
  const pending = f.owner.add(f.gpu, {program, raster, textures: [texture]});
  program.vertex = 'changed'; program.reflection.uniformBufferSize = 65536; program.reflection.textures[0].dimension = 'cube';
  raster.writeMask = 0; raster.blendConstant[0] = 0.9; texture.view = {};
  release(); const r = await pending;
  assert.equal(r.reflection.uniformBufferSize, 16); assert.equal(r.pipelines.normal.vertex.module.code, '// compiled vertex fixture');
  assert.equal(r.pipelines.normal.fragment.targets[0].writeMask, 15); assert.equal(r.blendConstant[0], 0.1);
  assert.equal(r.textureGroup.entries[0].resource, view); assert.equal(r.textureGroup.layout.entries[0].texture.viewDimension, '2d');
});
for (const failure of ['scope', 'allocation', 'group']) {
  test(`${failure} failure rolls back unpublished growth and leaves existing programs drawable`, async t => {
    const f = fixture(t, {maxDraws: 8, maxBufferSize: 65536}), r = await f.add(16), before = f.owner.uniformDiagnostics.allocatedBytes;
    const error = Error(failure); f.errors({[failure]: error}); await assert.rejects(f.add(65536), e => e === error);
    assert.equal(f.owner.uniformDiagnostics.allocatedBytes, before);
    f.errors(); const c = f.stage(r, 9); f.owner.write(); assert.equal(contents(c)[0], 9);
    const retry = await f.add(65536); f.owner.begin(); f.stage(retry, 10); f.owner.write();
  });
}
for (const during of ['registration', 'pipeline']) {
  test(`disposal interrupts ${during} and cannot publish or resurrect native resources`, async t => {
    const f = fixture(t), release = during === 'registration' ? f.holdScopes() : f.holdPipelines();
    const pending = f.add(32768); const rejected = assert.rejects(pending, {code: 'ANIMATION_RENDER_DISPOSED'});
    for (let i = 0; i < 12; i++) await Promise.resolve();
    f.owner.dispose(); await rejected; release();
    assert.equal(f.owner.uniformDiagnostics.allocatedBytes, 0);
    await assert.rejects(f.add(16), {code: 'ANIMATION_RENDER_DISPOSED'});
  });
}
test('device loss interrupts registration, drains unpublished buffers and preserves its error', async t => {
  const f = fixture(t), release = f.holdScopes(); const pending = f.add(32768);
  const rejected = assert.rejects(pending, {code: 'ANIMATION_RENDER_LOST'});
  await Promise.resolve(); f.lose({message: 'fixture loss'}); await rejected; release();
  assert.equal(f.owner.uniformDiagnostics.allocatedBytes, 0);
});
test('invalid reflected sizes never allocate or consume a valid registration', async t => {
  const f = fixture(t); const before = f.buffers.length;
  for (const size of [0, 2, 15, 17, NaN, Infinity, -16, 65540]) await assert.rejects(f.add(size), {code: 'ANIMATION_RENDER_LIMIT'});
  assert.equal(f.buffers.length, before); assert.equal(f.groups.length, 0); await f.add(16);
});
test('arena capacities validate before allocation; foreign binding tokens are refused', async t => {
  const f = fixture(t), before = f.buffers.length;
  for (const patch of [{maxDraws: 0}, {maxDraws: 65537}, {maxBytes: 3}, {maxBytes: NaN}])
    assert.throws(() => f.arena(patch), {code: 'ANIMATION_RENDER_LIMIT'});
  assert.equal(f.buffers.length, before);
  const a = f.arena(), b = f.arena(); const binding = await a.register(16);
  assert.throws(() => b.stage(binding, new Uint8Array(16)), {code: 'ANIMATION_RENDER_VALUE'});
});
test('empty frames write nothing and a smaller next frame uploads only its used prefix', async t => {
  const f = fixture(t, {maxDraws: 8, maxBufferSize: 65536}), r = await f.add(65536), s = await f.add(16);
  for (let i = 0; i < 8; i++) f.stage(r, i); f.owner.write(); assert.equal(f.writes.length, 8);
  f.owner.begin(); f.owner.write(); assert.equal(f.writes.length, 8);
  f.stage(s, 99); f.owner.write(); assert.equal(f.writes.length, 9); assert.equal(f.writes.at(-1).bytes.length, 16);
});

test('abandoned frames cannot publish their staging shadow to subsequent draws', async t => {
  const f = fixture(t), small = await f.add(16), large = await f.add(512);
  const frame = (...values) => {
    f.owner.begin();
    return values.map(value => f.stage(small, value));
  };
  const before = frame(1, 2, 3); f.owner.write();
  frame(1, 9, 10); // Preparation failed before queue writes.
  frame(1); f.owner.write();
  assert.equal(f.writes.length, 1);
  assert.equal(contents(before[1])[0], 2);
  const after = frame(1, 9, 10); f.owner.write();
  assert.equal(f.writes.length, 2); assert.equal(f.writes[1].offset, 256);
  assert.equal(contents(after[1])[0], 9); assert.equal(contents(after[2])[0], 10);

  f.owner.begin(); f.stage(large, 77); // Overwrites previously unused padding.
  frame(1, 9, 10); f.owner.write();
  f.owner.begin();
  const wide = f.stage(large, 77); f.owner.write();
  assert.ok(contents(wide).every(value => value === 77));
});

test('retrying a partially queued frame writes only pages still pending', async t => {
  const f = fixture(t, {maxDraws: 2, maxBufferSize: 65536}), record = await f.add(65536);
  const first = f.stage(record, 12), second = f.stage(record, 42);
  const write = f.device.queue.writeBuffer;
  f.device.queue.writeBuffer = (...args) => {
    if (f.writes.length === 1) throw new Error('queue interrupted');
    write(...args);
  };
  assert.throws(() => f.owner.write(), /queue interrupted/);
  assert.equal(contents(first)[0], 12); assert.equal(contents(second)[0], 0);
  f.device.queue.writeBuffer = write;
  f.owner.write(); f.owner.write();
  assert.equal(f.writes.length, 2);
  assert.equal(contents(second)[0], 42);
});

test('scalar uniform blocks retain their native four-byte binding size', async t => {
  const f = fixture(t, {maxDraws: 2}), r = await f.add(4);
  const a = f.stage(r, 1), b = f.stage(r, 2); f.owner.write();
  assert.equal(contents(a).length, 4); assert.equal(contents(b)[0], 2);
});
test('immediate registration publishes native programs synchronously while retaining distinct draw slices', async t => {
  const f = fixture(t), release = f.holdScopes();
  const record = f.owner.addImmediate(f.gpu, {program: f.program(32), raster: f.raster});
  assert.equal(record.program, true); assert.equal(record.then, undefined); assert.equal(f.pipelines.length, 2);
  const first = f.stage(record, 17), second = f.stage(record, 29); f.owner.write();
  assert.equal(contents(first)[0], 17); assert.equal(contents(second)[0], 29);
  release(); await f.owner.whenIdle();
});
test('delayed immediate validation failures remain observable and stop later program draws', async t => {
  const f = fixture(t), release = f.holdScopes(), failure = Error('delayed native validation');
  f.errors({scope: failure});
  const record = f.owner.addImmediate(f.gpu, {program: f.program(16), raster: f.raster});
  f.owner.begin(); f.stage(record, 1); f.owner.write();
  release(); await assert.rejects(f.owner.whenIdle(), error => error === failure);
  assert.throws(() => f.owner.begin(), error => error === failure);
});
test('immediate uniform growth refuses overlapping asynchronous registration without duplicating resources', async t => {
  const f = fixture(t), arena = f.arena(), release = f.holdScopes();
  const pending = arena.register(16);
  assert.throws(() => arena.registerImmediate(32), {code: 'ANIMATION_RENDER_REENTRANT'});
  release(); await pending;
  const immediate = arena.registerImmediate(32); arena.stage(immediate, new Uint8Array(32)); arena.write(); await arena.whenIdle();
});
test('device loss interrupts an outstanding pipeline with the loss error, not an invalid result', async t => {
  const f = fixture(t), release = f.holdPipelines(), pending = f.add(32768);
  const rejected = assert.rejects(pending, {code: 'ANIMATION_RENDER_LOST'});
  for (let i = 0; i < 12; i++) await Promise.resolve();
  f.lose({message: 'pipeline loss'}); await rejected; release();
});

test('multi-binding packets can exceed the single UBO limit without creating an oversized binding', async t => {
  const f = fixture(t, {maxDraws: 2, maxBytes: 262144, maxBufferSize: 262144}), arena = f.arena();
  const size = 65552, binding = await arena.registerPacket(size), expected = new Uint8Array(size).fill(17);
  assert.equal(binding.layout, null); assert.equal(f.groups.length, 0);
  assert.throws(() => arena.register(size), {code: 'ANIMATION_RENDER_LIMIT'});
  const input = expected.slice(), first = arena.stage(binding, input);
  input.fill(0); structuredClone(input.buffer, {transfer: [input.buffer]});
  const second = arena.stage(binding, new Uint8Array(size).fill(29)); arena.write();
  assert.deepEqual(first.resource.buffer.bytes.slice(first.offset, first.offset + size), expected);
  assert.ok(second.resource.buffer.bytes.slice(second.offset, second.offset + size).every(value => value === 29));
  assert.deepEqual([first.group, second.group], [null, null]);
  assert.deepEqual([first.offset, second.offset], [0, 65792]);
  assert.equal(f.groups.length, 0); assert.ok(arena.diagnostics.allocatedBytes <= 262144);
  const allocated = f.buffers.length;
  assert.throws(() => arena.registerPacket(262148), {code: 'ANIMATION_RENDER_LIMIT'});
  assert.equal(f.buffers.length, allocated);
});

test('packet and standalone registrations share pages while retaining separate binding contracts', async t => {
  const f = fixture(t, {maxDraws: 3, maxBytes: 262144, maxBufferSize: 262144}), arena = f.arena();
  const packet = await arena.registerPacket(16), first = arena.stage(packet, new Uint8Array(16).fill(3));
  const standalone = await arena.register(16), second = arena.stage(standalone, new Uint8Array(16).fill(5));
  assert.notEqual(packet, standalone); assert.equal(packet.layout, null); assert.ok(standalone.layout);
  const large = await arena.registerPacket(65552), third = arena.stage(large, new Uint8Array(65552).fill(7));
  arena.write();
  assert.equal(first.group, null); assert.equal(second.group.entries[0].resource.buffer, first.resource.buffer);
  for (const [command, expected] of [[first, 3], [second, 5], [third, 7]])
    assert.ok(command.resource.buffer.bytes.slice(command.offset, command.offset + command.resource.size).every(value => value === expected));
  assert.ok(f.groups.every(group => group.entries[0].resource.size === 16));
  arena.begin(); const reused = arena.stage(standalone, new Uint8Array(16).fill(11));
  assert.equal(reused.group, second.group); assert.equal(reused.offset, 0);
});

// Scripted allocator responses exercise the host boundary independently of the
// Rust first-fit algorithm. Native Rust tests cover allocation and bounds; these
// cases establish that actual buffers/bindings/history follow its decisions.
function externalAllocator(slices) {
  const state = {slices, calls: [], additions: [], created: 0, disposed: 0, begins: 0, rejectAddition: null};
  state.factory = options => {
    state.created++; state.options = options; let next = 0;
    return {
      addPages(capacities) {
        if (state.rejectAddition) throw state.rejectAddition;
        assert.ok(capacities instanceof Uint32Array);
        state.additions.push([...capacities]);
      },
      allocate(bytes) {
        state.calls.push(bytes);
        const slice = state.slices[next++];
        return slice ? {pageIndex: slice[0], offset: slice[1]} : null;
      },
      begin() { next = 0; state.begins++; },
      dispose() { state.disposed++; },
    };
  };
  return state;
}

test('aligned program runs keep partial tail slots and release unused padding for a wider binding', async t => {
  const f = fixture(t, {maxDraws: 4, maxBytes: 784}), planner = externalAllocator([[0, 768]]), runs = [];
  const arena = f.arena({createUniformPageAllocator: options => ({...planner.factory(options), programRuns: true,
    allocateRun(stride, count) { runs.push([stride, count]); return {pageIndex: 0, offset: 0, stride, count}; }})});
  const small = await arena.registerPacket(16), wide = await arena.registerPacket(272);
  const draw = (value, shared = false) => arena.stage(small, new Uint8Array(16).fill(value), shared);
  const first = [draw(1), draw(2), draw(3), draw(4)];
  arena.write();
  assert.deepEqual(first.map(d => d.offset), [0, 256, 512, 768]);
  assert.deepEqual(runs, [[256, 3]]);
  assert.deepEqual(planner.calls, [16]);
  arena.begin(); planner.slices[0] = [0, 512];
  const next = [draw(5), draw(6, true), draw(6, true), arena.stage(wide, new Uint8Array(272).fill(7))];
  arena.write();
  assert.deepEqual(next.map(d => d.offset), [0, 256, 256, 512]);
  assert.deepEqual(next.map(d => d.resource.buffer.bytes[d.offset]), [5, 6, 6, 7]);
  assert.deepEqual(runs, [[256, 3], [256, 3], [256, 2]]);
  assert.deepEqual(planner.calls, [16, 272]);
});

test('wide program runs keep the short final slot and replay a mixed prefix at its actual byte boundary', async t => {
  const f = fixture(t, {maxDraws: 4, maxBytes: 1872}), planner = externalAllocator([[0, 1536]]), runs = [];
  const arena = f.arena({createUniformPageAllocator: options => ({...planner.factory(options), programRuns: true,
    allocateRun(stride, count) { runs.push([stride, count]); return {pageIndex: 0, offset: 0, stride, count}; }})});
  const wide = await arena.register(336), small = await arena.register(16), larger = await arena.register(896);
  function frame(bindings, offsets) {
    arena.begin();
    const draws = bindings.map((b, i) => arena.stage(b, new Uint8Array(b.size).fill(i + 1)));
    arena.write();
    assert.deepEqual(draws.map(d => d.offset), offsets);
    draws.forEach(({offset, resource}, i) => {
      assert.ok(resource.buffer.bytes.slice(offset, offset + resource.size).every(x => x === i + 1));
    });
  }
  frame([wide, wide, wide, wide], [0, 512, 1024, 1536]);
  assert.deepEqual(runs, [[512, 3]]);
  assert.deepEqual(planner.calls, [336]);
  planner.slices[0] = [0, 768];
  for (let i = 0; i < 2; i++) frame([wide, small, larger], [0, 512, 768]);
  assert.deepEqual(runs, [[512, 3], [512, 3], [256, 3], [256, 3]]);
  assert.deepEqual(planner.calls, [336, 896, 896]);
  assert.equal(planner.begins, 4, 'only the first straddle needs a cursor reset');
});

test('program runs span changing aligned widths without scalar allocation or a cursor reset', async t => {
  const f = fixture(t, {maxDraws: 8}), planner = externalAllocator([]), runs = [];
  const arena = f.arena({createUniformPageAllocator: options => ({...planner.factory(options), programRuns: true,
    allocateRun(stride, count) { runs.push([stride, count]); return {pageIndex: 0, offset: 0, stride, count}; }})});
  const small = await arena.registerPacket(144), wide = await arena.registerPacket(896);
  for (const [bindings, offsets] of [
    [[small, wide, small, small, small], [0, 256, 1280, 1536, 1792]],
    [[small, small, small, wide, small], [0, 256, 512, 768, 1792]],
  ]) {
    arena.begin();
    const draws = bindings.map((b, i) => arena.stage(b, new Uint8Array(b.size).fill(i + 1)));
    arena.write();
    assert.deepEqual(draws.map(d => d.offset), offsets);
    for (const [i, d] of draws.entries())
      assert.ok(d.resource.buffer.bytes.slice(d.offset, d.offset + bindings[i].size).every(x => x === i + 1));
  }
  assert.deepEqual(runs, [[256, 8], [256, 8]]);
  assert.equal(planner.begins, 2);
  assert.deepEqual(planner.calls, []);
});

test('declined first-page runs retain scalar allocation and malformed runs never publish bytes', async t => {
  const f = fixture(t), planner = externalAllocator([[0, 0]]);
  let run = null;
  const arena = f.arena({createUniformPageAllocator: options => ({...planner.factory(options), programRuns: true, allocateRun: () => run})});
  const binding = await arena.register(16), bytes = new Uint8Array(16).fill(11);
  assert.equal(arena.stage(binding, bytes).offset, 0); arena.write();
  assert.deepEqual(planner.calls, [16]);
  arena.begin(); run = {pageIndex: 0, offset: 256, stride: 256, count: 32};
  assert.throws(() => arena.stage(binding, bytes.fill(99)), {code: 'ANIMATION_RENDER_VALUE'});
  arena.write(); assert.equal(f.writes.length, 1);
});

test('external page allocator receives validated growth and owns stable draw offsets', async t => {
  const f = fixture(t, {maxDraws: 8, maxBufferSize: 65536, alignment: 64});
  const planner = externalAllocator([[0, 0], [1, 0]]);
  const arena = f.arena({createUniformPageAllocator: planner.factory});
  const release = f.holdScopes(), pending = arena.register(16);
  await Promise.resolve(); assert.equal(planner.created, 0, 'unvalidated pages cannot enter Rust');
  release(); const small = await pending;
  assert.deepEqual(planner.options, {alignment: 64, maxBytes: 1 << 22});
  const first = arena.stage(small, new Uint8Array(16).fill(11));
  const large = await arena.register(65536), second = arena.stage(large, new Uint8Array(65536).fill(23));
  arena.write();
  assert.equal(first.resource.buffer, f.buffers[0]);
  assert.equal(second.resource.buffer, f.buffers[1]);
  assert.ok(first.resource.buffer.bytes.slice(0, 16).every(x => x === 11));
  assert.ok(second.resource.buffer.bytes.every(x => x === 23));
  assert.deepEqual(planner.additions, [[65536], Array(7).fill(65536)]);
  arena.begin(); const repeated = arena.stage(small, new Uint8Array(16).fill(11)); arena.write();
  assert.equal(repeated.group, first.group); assert.equal(repeated.offset, first.offset);
  assert.equal(f.writes.length, 2, 'identical bytes still elide uploads across frames');
  assert.equal(planner.created, 1); arena.dispose(); assert.equal(planner.disposed, 1);
});

test('uniform slice addresses stay stable across byte updates but never across pages or layouts', async t => {
  const f = fixture(t, {maxDraws: 3, maxBufferSize: 512}), arena = f.arena();
  const block = await arena.register(16), packed = await arena.registerPacket(16), wide = await arena.registerPacket(32);
  const bytes = new Uint8Array(16).fill(3);
  const first = arena.stage(block, bytes), middle = arena.stage(block, bytes), last = arena.stage(block, bytes);
  arena.write();
  assert.equal(first.offset, last.offset);
  assert.notEqual(first.resource.buffer, last.resource.buffer);
  assert.deepEqual(middle.offsets, [256]);
  for (const item of [first, first.offsets, first.resource]) assert.ok(Object.isFrozen(item));
  arena.begin();
  assert.equal(arena.stage(block, bytes.fill(9), true), first);
  assert.equal(arena.stage(block, bytes, true), first);
  const moved = arena.stage(block, bytes.fill(11));
  arena.write();
  assert.equal(first.resource.buffer.bytes[0], 9);
  assert.equal(moved.offset, 256);
  assert.equal(moved.resource.buffer.bytes[256], 11);
  assert.equal(last.resource.buffer.bytes[0], 3);
  arena.begin();
  const other = arena.stage(packed, bytes);
  assert.equal(other.group, null);
  assert.notEqual(other, first);
  arena.write(); arena.begin();
  assert.equal(arena.stage(wide, new Uint8Array(32)).resource.size, 32);
});

test('shared byte-identical packets reuse Rust slices and changed bytes reserve another range', async t => {
  const f = fixture(t), planner = externalAllocator([[0, 0], [0, 256], [0, 512]]);
  const arena = f.arena({createUniformPageAllocator: planner.factory}), binding = await arena.registerPacket(16);
  const first = arena.stage(binding, new Uint8Array(16).fill(17), true);
  const identical = arena.stage(binding, new Uint8Array(16).fill(17), true);
  const changed = arena.stage(binding, new Uint8Array(16).fill(29), true);
  const ordinary = arena.stage(binding, new Uint8Array(16).fill(31)); arena.write();
  assert.equal(identical.offset, first.offset); assert.equal(identical.resource.buffer, first.resource.buffer);
  assert.deepEqual([changed.offset, ordinary.offset], [256, 512]);
  assert.deepEqual(planner.calls, [16, 16, 16]); assert.equal(arena.diagnostics.draws, 4);
  for (const [draw, value] of [[first, 17], [changed, 29], [ordinary, 31]])
    assert.ok(draw.resource.buffer.bytes.slice(draw.offset, draw.offset + 16).every(x => x === value));
});

function countWordViews(packet, stage) {
  const Words = globalThis.Uint32Array;
  let views = 0;
  globalThis.Uint32Array = new Proxy(Words, {construct(target, args) {
    if (args[0] === packet.buffer) views++;
    return Reflect.construct(target, args);
  }});
  try { stage(); } finally { globalThis.Uint32Array = Words; }
  return views;
}

test('one repeated camera view still observes writes and distinct subranges of the same buffer', async t => {
  const arena = fixture(t).arena(), binding = await arena.registerPacket(176);
  const camera = new Uint8Array(176), first = arena.stage(binding, camera, true);
  let changed;
  const views = countWordViews(camera, () => {
    for (let i = 0; i < 12; i++) assert.equal(arena.stage(binding, camera, true), first);
    camera[175] = 128;
    changed = arena.stage(binding, camera, true);
  });
  const backing = new Uint8Array(352);
  backing.set(camera); backing[351] = 65;
  assert.equal(arena.stage(binding, backing.subarray(0, 176), true), changed);
  const next = arena.stage(binding, backing.subarray(176), true);
  arena.write();
  assert.deepEqual([first, changed, next].map(s => s.resource.buffer.bytes[s.offset + 175]), [0, 128, 65]);
  assert.ok(views <= 1, `created ${views} comparison views of the same camera`);
});

test('private camera snapshots keep one address and isolate source edits and per-view patches', async t => {
  const arena = fixture(t).arena(), binding = await arena.registerPacket(176);
  const history = {bytes: new Uint8Array(176)}, a = snapshotSharedUniform(history);
  assert.equal(history.published, true);
  assert.ok(a instanceof Uint8Array);
  const first = arena.stage(binding, a, true);
  assert.equal(countWordViews(history.bytes, () => {
    for (let i = 0; i < 10; i++) assert.equal(arena.stage(binding, a, true), first);
  }), 0, 'repeated private packets do not create comparison views');
  history.bytes = history.bytes.slice();
  history.bytes[175] = 128;
  const patched = a.slice();
  patched[0] = 7;
  assert.equal(arena.stage(binding, a, true), first);
  assert.deepEqual(a.slice(), new Uint8Array(176));
  const b = snapshotSharedUniform(history);
  assert.notEqual(b, a);
  const second = arena.stage(binding, b, true);
  const third = arena.stage(binding, patched, true);
  const fourth = arena.stage(binding, a, true);
  assert.throws(() => arena.stage(binding, {...a}, true), /fixed unshared/);
  arena.write();
  assert.equal(arena.diagnostics.draws, 15);
  const bytes = s => s.resource.buffer.bytes.slice(s.offset, s.offset + 176);
  assert.deepEqual([first, second, third, fourth].map(bytes), [a.slice(), history.bytes, patched, a.slice()]);
  arena.begin();
  assert.equal(arena.stage(binding, b, true).offset, first.offset);
  arena.begin(); // Abandon the staged change before upload.
  assert.equal(arena.stage(binding, a, true).offset, first.offset);
  arena.write();
  assert.deepEqual(bytes(first), a.slice());
});

test('retained object packets reuse comparison views across frames without reusing equality', async t => {
  const arena = fixture(t).arena(), binding = await arena.registerPacket(144);
  const packet = new Uint8Array(144), other = new Uint8Array(144).fill(7);
  function draw() {
    arena.begin();
    const slice = arena.stage(binding, packet);
    arena.stage(binding, other);
    arena.write();
    return slice.resource.buffer.bytes.slice(slice.offset, slice.offset + 144);
  }
  draw();
  const views = countWordViews(packet, () => {
    for (let i = 0; i < 5; i++) assert.deepEqual(draw(), packet);
    packet[143] = 128; // +0 to -0 in the last word.
    assert.deepEqual(draw(), packet);
    packet[0] = 1;
    assert.deepEqual(draw(), packet);
  });
  assert.ok(views <= 1, `created ${views} views for the same retained object`);
});

test('a moving uniform behind a stable prefix can reject unequal packets before making word views', async t => {
  const arena = fixture(t).arena(), binding = await arena.registerPacket(144);
  const packet = new Uint8Array(144);
  for (let i = 0; i < 8; i++) arena.stage(binding, packet);
  arena.write(); arena.begin();
  const slices = [];
  const views = countWordViews(packet, () => {
    packet[32] = 5;
    for (let i = 0; i < 7; i++) slices.push(arena.stage(binding, packet));
    packet[32] = 0; packet[143] = 8;
    slices.push(arena.stage(binding, packet));
  });
  arena.write();
  assert.deepEqual(slices.map(s => s.resource.buffer.bytes[s.offset + 32]), [5, 5, 5, 5, 5, 5, 5, 0]);
  assert.equal(slices[7].resource.buffer.bytes[slices[7].offset + 143], 8);
  assert.ok(views <= 2, `created ${views} comparison views behind a stable prefix`);
});

test('failed GPU page growth never advances the external allocator', async t => {
  const f = fixture(t, {maxDraws: 8, maxBufferSize: 65536});
  const planner = externalAllocator([[0, 0], [0, 256]]);
  const arena = f.arena({createUniformPageAllocator: planner.factory}), small = await arena.register(16);
  const first = arena.stage(small, new Uint8Array(16).fill(3));
  const failure = Error('GPU rejected new pages'); f.errors({scope: failure});
  await assert.rejects(arena.register(65536), error => error === failure); f.errors();
  assert.deepEqual(planner.additions, [[65536]]);
  const second = arena.stage(small, new Uint8Array(16).fill(5)); arena.write();
  assert.equal(second.resource.buffer, first.resource.buffer); assert.equal(second.offset, 256);
  assert.equal(arena.diagnostics.allocatedBytes, 65536);
});

for (const immediate of [false, true]) test(`external allocator growth rejection rolls back ${immediate ? 'immediate' : 'async'} GPU pages`, async t => {
  const f = fixture(t, {maxDraws: 8, maxBufferSize: 65536});
  const planner = externalAllocator([[0, 0], [0, 256]]);
  const arena = f.arena({createUniformPageAllocator: planner.factory}), small = await arena.register(16);
  const first = arena.stage(small, new Uint8Array(16).fill(7));
  const failure = Error('allocator rejected growth'); planner.rejectAddition = failure;
  if (immediate) assert.throws(() => arena.registerImmediate(65536), error => error === failure);
  else await assert.rejects(arena.register(65536), error => error === failure);
  assert.equal(arena.diagnostics.allocatedBytes, 65536);
  assert.ok(f.buffers.slice(1).every(buffer => buffer.dead)); assert.equal(planner.disposed, 0);
  planner.rejectAddition = null;
  const next = arena.stage(small, new Uint8Array(16).fill(9)); arena.write();
  assert.equal(first.resource.buffer, next.resource.buffer); assert.equal(next.offset, 256);
  await arena.register(65536); assert.equal(planner.additions.length, 2);
});

test('deferred draw reservation rolls back failed pages and retries without displacing a live binding', async t => {
  const f = fixture(t), arena = f.arena({initialDraws: 1});
  const block = await arena.register(4096), bytes = new Uint8Array(4096);
  arena.begin(1);
  const first = arena.stage(block, bytes.fill(7)); arena.write();
  const failure = Error('new group rejected');
  f.errors({group: failure});
  assert.throws(() => arena.begin(32), e => e === failure);
  assert.equal(arena.diagnostics.allocatedBytes, 65536);
  assert.equal(f.buffers.at(-1).dead, true);
  f.errors();
  arena.begin(32);
  const next = Array.from({length: 32}, (_, i) => arena.stage(block, bytes.fill(i + 1)));
  assert.equal(next[0].group, first.group);
  assert.equal(first.resource.buffer.bytes[0], 7);
  arena.write(); await arena.whenIdle();
  next.forEach((s, i) => assert.equal(s.resource.buffer.bytes[s.offset], i + 1));
});

test('a late scope rejection during synchronous page growth retires the arena', async t => {
  const f = fixture(t), arena = f.arena({initialDraws: 1});
  await arena.register(4096);
  const failure = Error('late validation'), release = f.holdScopes();
  f.errors({scope: failure});
  arena.begin(32);
  assert.equal(arena.drawCapacity, 32);
  const rejected = assert.rejects(arena.whenIdle(), e => e === failure);
  release(); await rejected;
  assert.throws(() => arena.begin(1), e => e === failure);
  assert.equal(arena.diagnostics.allocatedBytes, 0);
});

test('single-pass capacity accounts for alignment and wider packets under a byte cap', async t => {
  const arena = fixture(t, {maxDraws: 8, maxBytes: 784}).arena();
  await arena.register(16);
  assert.equal(arena.drawCapacity, 4);
  const wide = await arena.registerPacket(260);
  assert.equal(arena.drawCapacity, 2);
  const bytes = new Uint8Array(260);
  assert.equal(arena.stage(wide, bytes).offset, 0);
  assert.equal(arena.stage(wide, bytes).offset, 512);
  assert.throws(() => arena.stage(wide, bytes), {code: 'ANIMATION_RENDER_LIMIT'});
});

test('external allocator preserves abandoned-frame upload histories and exhaustion errors', async t => {
  const f = fixture(t, {maxDraws: 8, maxBytes: 65536});
  const planner = externalAllocator([[0, 0], [0, 256]]);
  const arena = f.arena({createUniformPageAllocator: planner.factory}), binding = await arena.register(16);
  const stage = value => arena.stage(binding, new Uint8Array(16).fill(value));
  stage(1); const second = stage(2); arena.write();
  arena.begin(); stage(1); stage(9); // Discard these commands before any queue write.
  arena.begin(); stage(1); arena.write();
  assert.equal(f.writes.length, 1); assert.equal(second.resource.buffer.bytes[256], 2);
  stage(9); assert.throws(() => stage(13), {code: 'ANIMATION_RENDER_LIMIT'}); arena.write();
  assert.equal(f.writes.length, 2); assert.equal(f.writes[1].offset, 256);
  assert.equal(second.resource.buffer.bytes[256], 9); assert.equal(arena.diagnostics.draws, 2);
});

test('sparse uniform writes skip only the largest proven gap and retry only the pending tail', async t => {
  const f = fixture(t, {maxDraws: 1024}), offsets = [0, 66048, 230400];
  const planner = externalAllocator(offsets.map(offset => [0, offset]));
  const arena = f.arena({createUniformPageAllocator: planner.factory}), binding = await arena.register(16);
  const stage = (...values) => {
    arena.begin();
    for (const value of values) arena.stage(binding, new Uint8Array(16).fill(value));
  };
  const writes = () => f.writes.splice(0).map(w => [w.offset, w.bytes.length]);
  stage(1, 2, 3); arena.write();
  assert.deepEqual(writes(), [[0, 230416]], 'cold padding has no prior upload');
  const write = f.device.queue.writeBuffer;
  f.device.queue.writeBuffer = (...args) => {
    if (args[1] === offsets[2]) throw Error('tail interrupted');
    write(...args);
  };
  stage(4, 5, 6);
  assert.throws(() => arena.write(), /tail interrupted/);
  assert.deepEqual(writes(), [[0, 66064]]);
  assert.deepEqual(offsets.map(i => f.buffers[0].bytes[i]), [4, 5, 3]);
  f.device.queue.writeBuffer = write;
  arena.write(); arena.write();
  assert.deepEqual(writes(), [[230400, 16]]);
  assert.deepEqual(offsets.map(i => f.buffers[0].bytes[i]), [4, 5, 6]);
  stage(7, 5, 8); // Abandon both spans before submission.
  stage(7, 5, 8); arena.write();
  assert.deepEqual(writes(), [[0, 230416]]);
  stage(7, 5, 8); arena.write();
  assert.deepEqual(writes(), []);
});

test('native multi-block packets retain borrowed bindings with external allocation', async t => {
  const f = fixture(t, {maxDraws: 2, maxBytes: 262144, maxBufferSize: 262144});
  const planner = externalAllocator([[0, 0], [0, 65792]]);
  const arena = f.arena({createUniformPageAllocator: planner.factory}), binding = await arena.registerPacket(65552);
  const first = arena.stage(binding, new Uint8Array(65552).fill(1));
  const second = arena.stage(binding, new Uint8Array(65552).fill(2)); arena.write();
  assert.equal(first.group, null); assert.equal(second.group, null); assert.equal(f.groups.length, 0);
  assert.equal(first.resource.buffer, second.resource.buffer); assert.equal(second.offset, 65792);
  assert.ok(second.resource.buffer.bytes.slice(second.offset, second.offset + 65552).every(x => x === 2));
});

test('device loss releases the external allocator once and blocks later reservations', async t => {
  const f = fixture(t), planner = externalAllocator([[0, 0]]);
  const arena = f.arena({createUniformPageAllocator: planner.factory}), binding = await arena.register(16);
  arena.stage(binding, new Uint8Array(16)); f.lose({message: 'fixture loss'});
  await assert.rejects(arena.whenIdle(), {code: 'ANIMATION_RENDER_LOST'});
  assert.equal(planner.disposed, 1);
  assert.throws(() => arena.stage(binding, new Uint8Array(16)), {code: 'ANIMATION_RENDER_LOST'});
  arena.dispose(); assert.equal(planner.disposed, 1); assert.deepEqual(planner.calls, [16]);
});
