// Real program/geometry owners and draw encoders with a recording GPUDevice.
// These are native-command and ownership tests, not shader/pixel execution.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createProgramMeshes} from './animation_program_mesh.mjs';
import {createGpuProgramGeometry} from './gpu_buffer_geometry.mjs';
import {createAnimationRenderBundleCache, encodeAnimationRenderSpans} from './animation_render_bundles.mjs';

const FACE = {compare: 'equal', failOp: 'replace', depthFailOp: 'increment-wrap', passOp: 'decrement-clamp'};
function raster(reference = 7) {
  return {blend: null, writeMask: 15, cullMode: 'none', frontFace: 'ccw',
    depthWriteEnabled: false, depthCompare: 'less-equal',
    stencil: {front: {...FACE}, back: {...FACE}, readMask: 0x3f, writeMask: 0xf0}, stencilReference: reference};
}
function fixture(t, {depthFormat = 'depth24plus-stencil8', format = 'rgba8unorm', sampleCount = 1, indexed = false, points = false, preparedPrograms} = {}) {
  const descriptors = [], buffers = [], writes = [], scopes = [];
  let pipelineGate = Promise.resolve(), pipelineFailure = null;
  const device = {features: new Set(['depth32float-stencil8']), limits: {maxBufferSize: 1 << 20, maxUniformBufferBindingSize: 65536},
    lost: new Promise(() => {}), pushErrorScope() {}, popErrorScope: async () => null,
    queue: {writeBuffer(buffer, offset, data, start = 0, length = data.byteLength) {
      const bytes = new Uint8Array(data.buffer ?? data, (data.byteOffset ?? 0) + start, length);
      new Uint8Array(buffer.bytes).set(bytes, offset); writes.push({buffer, offset, bytes: bytes.slice()});
    }, onSubmittedWorkDone: async () => {}},
    createBuffer(d) { const b = {bytes: new ArrayBuffer(d.size), getMappedRange() { return this.bytes; }, unmap() {}, destroy() { this.dead = true; }}; buffers.push(b); return b; },
    createBindGroupLayout: d => d, createBindGroup: d => d, createPipelineLayout: d => d, createShaderModule: d => d,
    createRenderPipeline(d) { descriptors.push(d); return d; },
    async createRenderPipelineAsync(d) { descriptors.push(d); await pipelineGate; if (pipelineFailure) throw pipelineFailure; return d; },
    createRenderBundleEncoder(d) {
      assert.equal(d.stencilReadOnly, false);
      const draws = []; let pipeline;
      return {setPipeline(p) { pipeline = p; }, setBindGroup() {}, setVertexBuffer() {}, setIndexBuffer() {},
        draw(...args) { draws.push({pipeline, args, indexed: false}); }, drawIndexed(...args) { draws.push({pipeline, args, indexed: true}); },
        finish() { return {draws}; }};
    }};
  const index = indexed ? {array: new Uint16Array([0, 1, 2]), itemSize: 1, count: 3, version: 0, onUploadCallback() {}} : null;
  const gpu = createGpuProgramGeometry(device, {attributes: {}, index, drawRange: {start: 0, count: 3}}, []);
  const program = {vertex: '// fixture', fragment: '// fixture', reflection: {points, textures: [], outputs: [{location: 0}], uniformBufferSize: 16}};
  const owner = createProgramMeshes({device, format, depthFormat, sampleCount, preparedPrograms, maxDraws: 8, label: 'program-stencil',
    fail(code, message) { throw Object.assign(Error(message), {code}); },
    scoped(_device, operation) { scopes.push(true); return {value: operation(), errors: Promise.resolve()}; }, lost: device.lost});
  const add = (state = raster()) => owner.add(gpu, {program, raster: state, topology: points ? 'points' : 'triangles'});
  const stage = (record, words = [1, 2, 3, 4]) => {
    const command = {}; owner.stage(record, {programUniforms: new Uint8Array(new Float32Array(words).buffer)}, command); return command;
  };
  t.after(() => { owner.dispose(); gpu.dispose(); assert.ok(buffers.every(b => b.dead)); });
  return {device, owner, gpu, program, add, stage, descriptors, buffers, writes, scopes,
    hold() { let resolve; pipelineGate = new Promise(r => { resolve = r; }); return resolve; },
    failPipeline(error) { pipelineFailure = error; }};
}
for (const depthFormat of ['depth24plus-stencil8', 'depth32float-stencil8']) for (const sampleCount of [1, 4]) {
  test(`${depthFormat}/${sampleCount}: both winding pipelines receive stencil operations and masks`, async t => {
    const f = fixture(t, {depthFormat, sampleCount}); const record = await f.add();
    assert.equal(f.descriptors.length, 2);
    for (const d of f.descriptors) {
      assert.equal(d.depthStencil.format, depthFormat);
      assert.deepEqual(d.depthStencil.stencilFront, FACE); assert.deepEqual(d.depthStencil.stencilBack, FACE);
      assert.equal(d.depthStencil.stencilReadMask, 0x3f); assert.equal(d.depthStencil.stencilWriteMask, 0xf0);
      assert.equal(d.depthStencil.depthWriteEnabled, false); assert.equal(d.multisample.count, sampleCount);
    }
    assert.equal(record.pipelines.normal.primitive.frontFace, 'ccw');
    assert.equal(record.pipelines.flipped.primitive.frontFace, 'cw');
    assert.equal(f.stage(record).stencilReference, 7);
  });
}
for (const operation of ['keep', 'zero', 'replace', 'invert', 'increment-clamp', 'decrement-clamp', 'increment-wrap', 'decrement-wrap']) {
  test(`compiled program preserves ${operation} for all stencil outcomes`, async t => {
    const f = fixture(t), r = raster(); r.stencil.front = r.stencil.back = {compare: 'always', failOp: operation, depthFailOp: operation, passOp: operation};
    await f.add(r);
    for (const d of f.descriptors) assert.deepEqual(d.depthStencil.stencilFront, r.stencil.front);
  });
}
for (const depthFormat of [null, 'depth16unorm', 'depth24plus', 'depth32float']) {
  test(`${depthFormat}: a source stencil test has no effect without stencil storage`, async t => {
    const f = fixture(t, {depthFormat}); const record = await f.add();
    for (const d of f.descriptors) assert.equal(d.depthStencil?.stencilFront, undefined);
    assert.equal(f.stage(record).stencilReference, null);
  });
}
test('stencil reference and face state are captured before awaiting pipelines', async t => {
  const f = fixture(t), release = f.hold(), r = raster(13); const pending = f.add(r);
  r.stencilReference = 88; r.stencil.front.compare = 'never'; r.stencil.writeMask = 0;
  release(); const record = await pending;
  assert.equal(f.stage(record).stencilReference, 13);
  assert.equal(record.pipelines.normal.depthStencil.stencilFront.compare, 'equal');
  assert.equal(record.pipelines.normal.depthStencil.stencilWriteMask, 0xf0);
});
test('invalid stencil inputs fail before geometry lookup, scopes, or program allocation', async t => {
  const f = fixture(t); const before = [f.buffers.length, f.scopes.length, f.descriptors.length];
  for (const patch of [{stencilReference: 0x100000000}, {stencilReference: -1}, {stencil: {readMask: -1}},
    {stencil: {front: {compare: 'invalid'}}}, {stencil: {back: {passOp: 'invalid'}}}]) {
    await assert.rejects(f.owner.add(null, {program: f.program, raster: {...raster(), ...patch}}), {code: 'ANIMATION_RASTER_INPUT'});
  }
  assert.deepEqual([f.buffers.length, f.scopes.length, f.descriptors.length], before);
  assert.equal((await f.add()).stencilReference, 7);
});
for (const options of [{indexed: true}, {points: true}, {format: null}, {format: 'rgba32float'}]) {
  test(`stencil survives ${JSON.stringify(options)} program draw preparation`, async t => {
    const f = fixture(t, options); const r = await f.add(raster(0)); const command = f.stage(r);
    assert.equal(command.stencilReference, 0);
    assert.equal(command.count, options.points ? 6 : 3);
    if (options.points) assert.equal(command.instanceCount, 3);
    if (options.indexed) assert.ok(command.indexBuffer);
  });
}
for (const bundled of [false, true]) {
  test(`references are applied in source order with ${bundled ? 'cached bundles' : 'direct draws'}`, async t => {
    const f = fixture(t), records = await Promise.all([f.add(raster(9)), f.add(raster(2)), f.add(raster(0))]);
    const cache = bundled ? createAnimationRenderBundleCache(f.device, {format: 'rgba8unorm', depthFormat: 'depth24plus-stencil8', sampleCount: 1, stride: 256, maxDraws: 8}) : null;
    t.after(() => cache?.dispose());
    const trace = []; let reference = -1;
    const pass = {setStencilReference(value) { reference = value; }, setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, setIndexBuffer() {},
      draw() { trace.push(reference); }, drawIndexed() { trace.push(reference); }, executeBundles(bundles) { for (const b of bundles) for (const _ of b.draws) trace.push(reference); }};
    const parameters = {stride: 256, instancing: false, lightGroup: null};
    for (let frame = 0; frame < 2; frame++) {
      f.owner.begin(); const commands = records.map(r => f.stage(r));
      assert.deepEqual(commands.map(c => c.program.offset), [0, 256, 512]);
      assert.equal(encodeAnimationRenderSpans(pass, commands, commands.length, parameters, cache), 3);
      f.owner.write();
    }
    assert.deepEqual(trace, [9, 2, 0, 9, 2, 0]);
    if (bundled) { assert.equal(cache.diagnostics.builds, 3); assert.equal(cache.diagnostics.reuses, 3); }
  });
}
test('a disabled stencil material has no stencil state and cannot write the attachment', async t => {
  const f = fixture(t), r = raster(); delete r.stencil; delete r.stencilReference;
  const record = await f.add(r);
  assert.equal(record.stencilReference, null);
  for (const d of f.descriptors) assert.equal(d.depthStencil.stencilFront, undefined);
});
test('disposal releases immediate program idle even if shader diagnostics never resolve', async t => {
  const f = fixture(t);
  f.device.createShaderModule = () => ({getCompilationInfo: () => new Promise(() => {})});
  const record = f.owner.addImmediate(f.gpu, {program: f.program, raster: raster()});
  assert.ok(record.pipelines.normal);
  const idle = f.owner.whenIdle();
  f.owner.dispose();
  await assert.rejects(Promise.race([idle, new Promise(resolve => setImmediate(resolve))]),
    {code: 'ANIMATION_RENDER_DISPOSED'});
});

test('a second winding throw cannot orphan a rejected first pipeline', async t => {
  const f = fixture(t), fail = Error('second winding'), create = f.device.createRenderPipelineAsync;
  let reject, calls = 0;
  f.device.createRenderPipelineAsync = () => {
    if (++calls === 2) throw fail;
    return new Promise((_, r) => { reject = r; });
  };
  await assert.rejects(f.add(), e => e === fail);
  assert.equal(calls, 2);
  reject(Error('late first winding'));
  await new Promise(resolve => setImmediate(resolve));
  f.device.createRenderPipelineAsync = create;
  assert.ok((await f.add()).pipelines.flipped);
});

test('native pipeline rejection is propagated instead of accepting a stencil mesh', async t => {
  const f = fixture(t), error = Error('native validation failed'); f.failPipeline(error);
  await assert.rejects(f.add(), e => e === error);
  f.failPipeline(null);
  await f.add();
  assert.equal(f.descriptors.length, 4, 'a rejected pair must be rebuilt');
});
test('a compatible prepared program shares pipelines but binds only the selected draw resources', async t => {
  const preparedPrograms = [], f = fixture(t, {preparedPrograms});
  const other = {...f.program, fragment: '// textured', reflection: {...f.program.reflection, uniformBufferSize: 32,
    textures: [{textureBinding: 0, samplerBinding: 1, dimension: 'cube', sampleType: 'float'}]}};
  preparedPrograms.push(f.program, other, {...other, vertex: '// other layout', reflection: {...other.reflection, attributes: [{location: 3}]}});
  const groups = [];
  f.device.createBindGroup = g => { groups.push(g); return g; };
  await f.add();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(f.descriptors.length, 4);
  assert.equal(groups.length, 1, 'only the first uniform group is bound');
  const texture = {view: {}, sampler: {}};
  const draw = await f.owner.add(f.gpu, {program: other, textures: [texture], raster: raster(11)});
  assert.equal(f.descriptors.length, 4);
  assert.equal(draw.pipelines.normal, f.descriptors[2]);
  assert.equal(draw.pipelines.flipped, f.descriptors[3]);
  assert.equal(draw.uniformBinding.layout, draw.pipelines.normal.layout.bindGroupLayouts[0]);
  assert.equal(draw.textureGroup.entries[0].resource, texture.view);
  assert.equal(draw.stencilReference, 11);
});
for (const rejectPrediction of [false, true])
test(`selection during preparation ${rejectPrediction ? 'retries a failed' : 'shares a validated'} winding pair`, async t => {
  const preparedPrograms = [], f = fixture(t, {preparedPrograms});
  const other = {...f.program, fragment: '// preparing'};
  preparedPrograms.push(f.program, other);
  const compile = f.device.createRenderPipelineAsync, gate = Promise.withResolvers();
  let attempts = 0;
  f.device.createRenderPipelineAsync = async descriptor => {
    if (descriptor.fragment.module.code === other.fragment && ++attempts <= 2) await gate.promise;
    return compile(descriptor);
  };
  await f.add();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(attempts, 2);
  const draw = f.owner.add(f.gpu, {program: other, raster: raster(13)});
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(attempts, 2, 'overlapping selection must not issue a duplicate pair');
  if (rejectPrediction) gate.reject(Error('speculative compilation failed'));
  else gate.resolve();
  const selected = await draw;
  assert.equal(attempts, rejectPrediction ? 4 : 2);
  assert.equal(selected.stencilReference, 13);
  assert.equal(selected.pipelines.normal, f.descriptors[2]);
  assert.equal(selected.pipelines.flipped, f.descriptors[3]);
});
test('a failed predicted pair leaves the current program live and retries on selection', async t => {
  const preparedPrograms = [], f = fixture(t, {preparedPrograms});
  const other = {...f.program, fragment: '// prediction'};
  preparedPrograms.push(f.program, other);
  const compile = f.device.createRenderPipelineAsync;
  let attempts = 0;
  f.device.createRenderPipelineAsync = d => d.fragment.module.code === other.fragment && ++attempts === 1
    ? Promise.reject(Error('unavailable')) : compile(d);
  const first = await f.add();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(attempts, 2);
  assert.equal((await f.add()).pipelines.normal, first.pipelines.normal);
  await f.owner.add(f.gpu, {program: other, raster: raster()});
  assert.equal(attempts, 4);
});
test('revisiting a program reuses both winding pipelines with fresh draw state', async t => {
  const f = fixture(t), a = await f.add(raster(3));
  for (const patch of [{depthCompare: 'greater'}, {writeMask: 0}, {frontFace: 'cw'},
    {stencil: {...raster().stencil, writeMask: 1}}]) {
    const changed = await f.add({...raster(), ...patch});
    assert.notEqual(changed.pipelines.normal, a.pipelines.normal);
  }
  const b = f.owner.addImmediate(f.gpu, {program: f.program, raster: raster(19)});
  assert.equal(b.pipelines.normal, a.pipelines.normal);
  assert.equal(b.pipelines.flipped, a.pipelines.flipped);
  f.owner.begin();
  const first = f.stage(a), next = f.stage(b, [4, 3, 2, 1]);
  assert.deepEqual([first.stencilReference, next.stencilReference], [3, 19]);
  assert.notEqual(first.program.offset, next.program.offset);
  await f.owner.whenIdle();
});
test('texture replacements rebind resources and sample type changes rebuild the layout', async t => {
  const f = fixture(t);
  f.program.reflection.textures = [{textureBinding: 0, samplerBinding: 1, dimension: '2d', sampleType: 'float'}];
  const add = texture => f.owner.add(f.gpu, {program: f.program, raster: raster(), textures: [texture]});
  const a = await add({view: {}, sampler: {}}), next = {view: {}, sampler: {}}, b = await add(next);
  assert.equal(b.pipelines.normal, a.pipelines.normal);
  assert.notEqual(a.textureGroup, b.textureGroup);
  assert.equal(b.textureGroup.entries[0].resource, next.view);
  assert.equal(b.textureGroup.entries[1].resource, next.sampler);
  const c = await add({...next, sampleType: 'unfilterable-float'});
  assert.notEqual(c.pipelines.normal, b.pipelines.normal);
});
test('validated immediate pairs can be reused, evicted and drawn after eviction', async t => {
  const f = fixture(t);
  const first = f.owner.addImmediate(f.gpu, {program: f.program, raster: raster()});
  await f.owner.whenIdle();
  assert.equal((await f.add()).pipelines.normal, first.pipelines.normal);
  for (let i = 1; i <= 64; i++) await f.add({...raster(), depthBias: i});
  assert.notEqual((await f.add()).pipelines.normal, first.pipelines.normal);
  f.owner.begin();
  assert.equal(f.stage(first).pipeline, first.pipelines.normal);
});
test('mutable numeric inputs cannot reuse a previous WebGPU conversion', async t => {
  const f = fixture(t), depthBias = {value: 1, valueOf() { return this.value; }};
  const first = await f.add({...raster(), depthBias});
  depthBias.value++;
  assert.notEqual((await f.add({...raster(), depthBias})).pipelines.normal, first.pipelines.normal);
});
