import test from 'node:test';
import assert from 'node:assert/strict';
import {createGpuCompute} from './gpu_compute.mjs';
import {captureComputeStorage} from './gpu_compute_attributes.mjs';

// Real production owners run against an independent byte-addressed command
// recorder. This is not a WGSL interpreter or a hardware performance benchmark.
function gpu() {
  let lose;
  const scopes = [], uncaptured = [];
  const calls = {groups: [], layouts: [], buffers: [], submits: [], passes: [], fences: 0};
  const device = {
    limits: {maxBindGroups: 4, maxBindingsPerBindGroup: 16, maxBufferSize: 4096,
      maxStorageBufferBindingSize: 4096, maxUniformBufferBindingSize: 4096, maxComputeWorkgroupsPerDimension: 65535},
    lost: new Promise(resolve => { lose = resolve; }),
    pushErrorScope(filter) { scopes.push({filter, error: null}); },
    popErrorScope() {
      const scope = scopes.pop(), error = this.error; this.error = null;
      assert.ok(scope, 'error scopes must be balanced');
      return scope.result ?? Promise.resolve(scope.error ?? error ?? null);
    },
    raiseError(filter, error) {
      const scope = scopes.findLast(scope => scope.filter === filter);
      if (scope) scope.error = error; else uncaptured.push({filter, error});
    },
    deferScope(filter) {
      const scope = scopes.findLast(scope => scope.filter === filter);
      if (!scope) return error => uncaptured.push({filter, error});
      let resolve;
      scope.result = new Promise(yes => { resolve = yes; });
      return resolve;
    },
    createBuffer(descriptor) {
      const buffer = {...descriptor, bytes: new Uint8Array(descriptor.size), destroyed: false,
        destroy() { this.destroyed = true; }, unmap() {}, mapAsync() { return Promise.resolve(); },
        getMappedRange() { assert.equal(this.destroyed, false); return this.bytes.buffer; }};
      calls.buffers.push(buffer); return buffer;
    },
    createShaderModule(descriptor) { return descriptor; },
    createBindGroupLayout(descriptor) { return descriptor; },
    createPipelineLayout(descriptor) { return descriptor; },
    createComputePipeline(descriptor) {
      const pipeline = {descriptor, getBindGroupLayout(index) {
        calls.layouts.push({pipeline, index}); return {pipeline, index};
      }};
      return pipeline;
    },
    createComputePipelineAsync(descriptor) { return Promise.resolve(this.createComputePipeline(descriptor)); },
    createBindGroup(descriptor) {
      this.onCreateGroup?.();
      if (this.throwGroup) { this.throwGroup = false; throw new Error('bind group creation failed'); }
      const group = {layout: descriptor.layout,
        entries: descriptor.entries.map(({binding, resource}) => ({binding,
          resource: Object.prototype.toString.call(resource) === '[object Object]' && 'buffer' in resource ? {...resource} : resource}))};
      calls.groups.push(group); return group;
    },
    createCommandEncoder() {
      const commands = [];
      return {
        beginComputePass() {
          const pass = {pipeline: null, groups: new Map(),
            setPipeline(pipeline) { this.pipeline = pipeline; },
            setBindGroup(index, group) { this.groups.set(index, group); },
            dispatchWorkgroups(...size) { this.direct = size; },
            dispatchWorkgroupsIndirect(buffer, offset) { this.indirect = {buffer, offset}; },
            end() {
              calls.passes.push(this);
              commands.push(() => {
                // Optional deterministic kernel model: dst = src + 1. Read at
                // submission, never at group creation, using independent bytes.
                if (this.pipeline.descriptor.compute.module.code !== 'increment') return;
                const entries = this.groups.get(0).entries;
                const source = entries.find(entry => entry.binding === 0).resource;
                const destination = entries.find(entry => entry.binding === 1).resource;
                assert.equal(source.buffer.destroyed, false); assert.equal(destination.buffer.destroyed, false);
                const sourceOffset = source.offset ?? 0, destinationOffset = destination.offset ?? 0;
                const size = source.size ?? source.buffer.size - sourceOffset;
                const from = new Uint32Array(source.buffer.bytes.buffer, sourceOffset, size / 4);
                const to = new Uint32Array(destination.buffer.bytes.buffer, destinationOffset, size / 4);
                for (let i = 0; i < from.length; i++) to[i] = from[i] + 1;
              });
            }};
          return pass;
        },
        copyBufferToBuffer(source, from, destination, to, size) {
          commands.push(() => destination.bytes.set(source.bytes.slice(from, from + size), to));
        },
        finish() { return commands; },
      };
    },
    queue: {
      writeBuffer(buffer, offset, data, start = 0, length = data.byteLength - start) {
        buffer.bytes.set(new Uint8Array(data.buffer, data.byteOffset + start, length), offset);
      },
      submit(commandBuffers) { calls.submits.push(commandBuffers); for (const commands of commandBuffers) for (const command of commands) command(); },
      onSubmittedWorkDone() { calls.fences++; return Promise.resolve(); },
    },
  };
  return {device, calls, lose, scopes, uncaptured};
}
function setup(options) {
  const state = gpu();
  const owner = createGpuCompute(state.device, options);
  const pipeline = owner.prepareSync({code: 'noop'});
  const aKey = {}, bKey = {};
  const a = owner.upload(aKey, new Uint32Array([1, 2, 3, 4]));
  const b = owner.upload(bKey, new Uint32Array(4));
  return {...state, owner, pipeline, a, b, aKey, bKey};
}
const entries = (a, b) => [{binding: 0, resource: {buffer: a}}, ...(b ? [{binding: 1, resource: {buffer: b}}] : [])];
const group = (a, b, index = 0) => [{index, entries: entries(a, b)}];
const tagged = type => ({[Symbol.toStringTag]: type});
const words = buffer => [...new Uint32Array(buffer.bytes.buffer)];
const flush = async () => { for (let i = 0; i < 8; i++) await Promise.resolve(); };

test('128 identical dispatches create one group and one pipeline layout handle, without fences', async () => {
  const {owner, pipeline, a, b, calls} = setup();
  for (let i = 0; i < 128; i++) owner.dispatch(pipeline, group(a, b), [4]);
  assert.equal(calls.groups.length, 1); assert.equal(calls.layouts.length, 1);
  assert.equal(owner.cachedBindGroupCount, 1); assert.equal(calls.fences, 0);
  assert.equal(calls.passes.length, 128); assert.equal(new Set(calls.passes.map(p => p.groups.get(0))).size, 1);
  assert.ok(calls.passes.every(pass => pass.direct.join(',') === '4,1,1'));
  await owner.whenIdle(); owner.dispose();
});

test('cache hits observe new uploads, not bytes captured when the group was created', async () => {
  const {owner, a, b, aKey, bKey, calls} = setup();
  const pipeline = owner.prepareSync({code: 'increment'});
  owner.dispatch(pipeline, group(a, b), [4]);
  assert.deepEqual(words(b), [2, 3, 4, 5]);
  assert.equal(owner.upload(aKey, new Uint32Array([21, 22, 23, 24]), 1), a);
  owner.dispatch(pipeline, group(a, b), [4]);
  assert.deepEqual([...new Uint32Array(await owner.read(bKey))], [22, 23, 24, 25]);
  assert.equal(calls.groups.length, 1); owner.dispose();
});

test('a completed readback does not wait for validation of later uploads', async () => {
  const {owner, aKey, device, calls} = setup();
  await owner.validationSnapshot();
  let finishMapping, finishLaterValidation;
  const mapping = new Promise(resolve => { finishMapping = resolve; });
  const createBuffer = device.createBuffer;
  device.createBuffer = descriptor => {
    const buffer = createBuffer(descriptor);
    if (descriptor.label === 'f3d-compute-readback') buffer.mapAsync = () => mapping;
    return buffer;
  };
  let completed = false, result;
  const reading = owner.read(aKey).then(value => { completed = true; result = value; });
  try {
    const writeBuffer = device.queue.writeBuffer;
    device.queue.writeBuffer = (...args) => {
      finishLaterValidation = device.deferScope('validation');
      return writeBuffer(...args);
    };
    owner.upload(aKey, new Uint32Array([21, 22, 23, 24]), 1);
    finishMapping();
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(completed, true, 'later GPU validation is outside this readback submission');
    assert.deepEqual([...new Uint32Array(result)], [1, 2, 3, 4], 'the copy retains its earlier GPU bytes');
    assert.equal(calls.buffers.at(-1).destroyed, true, 'completed mapping releases its staging allocation');
    assert.equal(calls.fences, 0, 'mapping completion requires no additional queue fence');
    await reading;
  } finally {
    finishMapping(); finishLaterValidation(null); owner.dispose();
    await reading.catch(() => {});
  }
});

test('readback waits for its own copy validation and never publishes rejected bytes', async () => {
  const {owner, aKey, device, calls} = setup();
  await owner.validationSnapshot();
  let finishValidation;
  const submit = device.queue.submit;
  device.queue.submit = commands => {
    finishValidation = device.deferScope('validation');
    return submit(commands);
  };
  const output = new Uint32Array([90, 91, 92, 93]);
  let settled = false;
  const reading = owner.read(aKey, output.buffer);
  reading.then(() => { settled = true; }, () => { settled = true; });
  try {
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(settled, false, 'completed mapping is not a validation result');
    assert.deepEqual([...output], [90, 91, 92, 93]);
    finishValidation({message: 'copy rejected'});
    await assert.rejects(reading, {code: 'GPU_COMPUTE_VALIDATION', message: 'GPU_COMPUTE_VALIDATION: copy rejected'});
    assert.deepEqual([...output], [90, 91, 92, 93], 'failed readbacks leave caller storage untouched');
    assert.equal(calls.buffers.at(-1).destroyed, true);
  } finally {
    finishValidation(null); owner.dispose();
    await reading.catch(() => {});
  }
});

test('GPU ping-pong keeps two groups and consumes evolving native bytes', async () => {
  const {owner, a, b, calls} = setup();
  const pipeline = owner.prepareSync({code: 'increment'});
  for (let i = 0; i < 30; i++) owner.dispatch(pipeline, i % 2 ? group(b, a) : group(a, b), [4]);
  assert.deepEqual(words(a), [31, 32, 33, 34]);
  assert.equal(calls.groups.length, 2); assert.equal(calls.layouts.length, 1);
  await owner.whenIdle(); owner.dispose();
});

test('automatic layouts never share groups across pipeline identities', async () => {
  const {owner, pipeline, a, calls} = setup();
  const second = owner.prepareSync({code: 'different shader'});
  for (const p of [pipeline, second, pipeline, second]) owner.dispatch(p, group(a), [1]);
  assert.equal(calls.groups.length, 2); assert.equal(calls.layouts.length, 2);
  assert.notEqual(calls.passes[0].groups.get(0), calls.passes[1].groups.get(0));
  await owner.whenIdle(); owner.dispose();
});

test('asynchronously prepared pipelines use the same binding cache', async () => {
  const {owner, a, calls} = setup();
  const pipeline = await owner.prepare({code: 'async shader'});
  owner.dispatch(pipeline, group(a), [1]); owner.dispatch(pipeline, group(a), [2]);
  assert.equal(calls.groups.length, 1); await owner.whenIdle(); owner.dispose();
});

test('repeated auto-layout dispatch reuses its shader key but respects edits and eviction', async () => {
  const {device} = gpu(), owner = createGpuCompute(device, {maxPipelines: 2});
  const shader = {code: 'stable source'};
  const first = await owner.prepare(shader);
  const stringify = JSON.stringify;
  let repeated = 0;
  JSON.stringify = function (value, ...rest) {
    if (value?.[0] === shader.code) repeated++;
    return stringify(value, ...rest);
  };
  try {
    assert.equal(owner.prepareSync(shader), first);
    assert.equal(await owner.prepare(shader), first);
  } finally { JSON.stringify = stringify; }
  assert.equal(repeated, 0);
  assert.equal(owner.prepareSync({...shader}), first);
  shader.entryPoint = 'second';
  const second = owner.prepareSync(shader);
  assert.notEqual(second, first);
  const tuple = JSON.stringify([shader.code, shader.entryPoint, null]);
  assert.notEqual(owner.prepareSync({code: tuple}), second);
  shader.code = 'changed source';
  assert.notEqual(owner.prepareSync(shader), second);
  const original = {code: 'stable source'};
  assert.notEqual(owner.prepareSync(original), first);
  shader.bindGroupLayouts = [{entries: [{binding: 0, visibility: 4, buffer: {type: 'uniform'}}]}];
  const explicit = owner.prepareSync(shader);
  shader.bindGroupLayouts[0].entries[0].buffer.type = 'storage';
  assert.notEqual(owner.prepareSync(shader), explicit);
  await owner.whenIdle(); owner.dispose();
});

test('pipeline residency is an LRU cache, not a lifetime shader quota', async () => {
  const {owner, pipeline, a, calls} = setup({maxPipelines: 2});
  owner.dispatch(pipeline, group(a), [1]);
  const hot = owner.prepareSync({code: 'hot'});
  owner.dispatch(hot, group(a), [1]);
  for (let index = 0; index < 12; index++) {
    assert.equal(owner.prepareSync({code: 'hot'}), hot);
    const next = owner.prepareSync({code: `variant ${index}`});
    owner.dispatch(next, group(a), [1]);
    assert.equal(owner.cachedPipelineCount, 2);
    assert.equal(owner.cachedBindGroupCount, 2, 'eviction releases the retired pipeline bindings');
  }
  assert.notEqual(owner.prepareSync({code: 'noop'}), pipeline, 'an evicted source is compiled again');
  owner.dispatch(pipeline, group(a), [1]);
  assert.equal(calls.passes.at(-1).pipeline, pipeline, 'held prepared handles remain usable after eviction');
  await owner.whenIdle(); owner.dispose();
  assert.equal(owner.cachedPipelineCount, 0);
});

test('asynchronous preparation reclaims completed entries and refreshes LRU use', async () => {
  const {device} = gpu(), owner = createGpuCompute(device, {maxPipelines: 2});
  const hot = await owner.prepare({code: 'hot'});
  for (let index = 0; index < 12; index++) {
    assert.equal(await owner.prepare({code: 'hot'}), hot);
    const next = await owner.prepare({code: `variant ${index}`});
    owner.dispatch(next, [], [1]);
    assert.equal(owner.cachedPipelineCount, 2);
  }
  assert.equal(owner.prepareSync({code: 'hot'}), hot);
  owner.dispose();
});

test('pipeline eviction never makes an unresolved native compile budget unbounded', async () => {
  const {device} = gpu(), owner = createGpuCompute(device, {maxPipelines: 2});
  const waiting = [];
  device.createComputePipelineAsync = descriptor => new Promise(resolve => {
    waiting.push(() => resolve(device.createComputePipeline(descriptor)));
  });
  const first = owner.prepare({code: 'first'}), second = owner.prepare({code: 'second'});
  await flush();
  assert.equal(waiting.length, 2);
  assert.equal(owner.prepare({code: 'first'}), first, 'the same pending key shares its native compilation');
  assert.throws(() => owner.prepare({code: 'third'}), {code: 'GPU_COMPUTE_BUDGET'});
  assert.equal(waiting.length, 2, 'rejection precedes another native compile');
  waiting[0](); const retained = await first;
  const third = owner.prepare({code: 'third'});
  await flush(); assert.equal(waiting.length, 3);
  assert.equal(owner.cachedPipelineCount, 2);
  waiting[1](); waiting[2](); await Promise.all([second, third]);
  owner.dispatch(retained, [], [1]); owner.dispose();
});

test('eviction during a same-key sync/async race returns a valid uncached handle', async () => {
  const {device} = gpu(), owner = createGpuCompute(device, {maxPipelines: 1});
  let finish;
  device.createComputePipelineAsync = descriptor => new Promise(resolve => {
    finish = () => resolve(device.createComputePipeline(descriptor));
  });
  const pending = owner.prepare({code: 'shared'});
  await flush();
  const synchronous = owner.prepareSync({code: 'shared'});
  const replacement = owner.prepareSync({code: 'replacement'});
  assert.throws(() => owner.prepare({code: 'too early'}), {code: 'GPU_COMPUTE_BUDGET'},
    'replacing and evicting the cache key cannot cancel the outstanding native compile');
  finish(); const asynchronous = await pending;
  assert.ok(asynchronous);
  assert.equal(owner.prepareSync({code: 'replacement'}), replacement, 'late completion does not republish an evicted key');
  for (const pipeline of [synchronous, asynchronous]) owner.dispatch(pipeline, [], [1]);
  assert.equal(owner.cachedPipelineCount, 1); owner.dispose();
});

test('failed native compilation frees its pending slot and permits retry', async () => {
  const {device} = gpu(), owner = createGpuCompute(device, {maxPipelines: 1});
  const original = device.createComputePipelineAsync;
  const failure = new Error('native compilation failed');
  device.createComputePipelineAsync = () => Promise.reject(failure);
  await assert.rejects(owner.prepare({code: 'retry'}), error => error === failure);
  assert.equal(owner.cachedPipelineCount, 0);
  device.createComputePipelineAsync = original;
  const pipeline = await owner.prepare({code: 'retry'});
  owner.dispatch(pipeline, [], [1]); owner.dispose();
});

test('evicting a synchronous pipeline retains its outstanding validation obligation', async () => {
  const {device} = gpu(), owner = createGpuCompute(device, {maxPipelines: 1});
  let finish;
  const createPipeline = device.createComputePipeline;
  device.createComputePipeline = descriptor => {
    finish = device.deferScope('validation');
    return createPipeline(descriptor);
  };
  const first = owner.prepareSync({code: 'unvalidated'});
  device.createComputePipeline = createPipeline;
  const second = owner.prepareSync({code: 'replacement'});
  finish({message: 'evicted pipeline was invalid'});
  await assert.rejects(owner.whenIdle(), {code: 'GPU_COMPUTE_VALIDATION'});
  assert.equal(owner.cachedPipelineCount, 0);
  for (const pipeline of [first, second])
    assert.throws(() => owner.dispatch(pipeline, [], [1]), {code: 'GPU_COMPUTE_VALIDATION'});
});

test('binding group indices are part of the key', () => {
  const {owner, pipeline, a, calls} = setup();
  for (const index of [0, 1, 0, 1]) owner.dispatch(pipeline, group(a, null, index), [1]);
  assert.equal(calls.groups.length, 2); assert.equal(calls.layouts.length, 2); owner.dispose();
});

test('entry order and fresh wrapper identity do not prevent reuse', () => {
  const {owner, pipeline, a, b, calls} = setup();
  owner.dispatch(pipeline, group(a, b), [1]);
  owner.dispatch(pipeline, [{index: 0, entries: entries(a, b).reverse()}], [1]);
  assert.equal(calls.groups.length, 1);
  assert.deepEqual(calls.groups[0].entries.map(entry => entry.binding), [0, 1]); owner.dispose();
});

test('a warm group reuses its binding key across dispatches and fresh descriptors', () => {
  const {owner, pipeline, a, b, calls} = setup({maxCachedBindGroups: 1});
  owner.dispatch(pipeline, group(a, b), [1]);
  const stringify = JSON.stringify;
  let rebuilt = 0;
  JSON.stringify = function (value, ...rest) {
    if (value?.[0]?.[1] === 'buffer') rebuilt++;
    return stringify(value, ...rest);
  };
  try {
    owner.dispatch(pipeline, group(a, b), [2]);
    owner.dispatch(pipeline, [{index: 0, entries: entries(a, b).reverse()}], [3]);
  } finally { JSON.stringify = stringify; }
  assert.equal(rebuilt, 0);
  owner.dispatch(pipeline, group(a, b, 1), [4]);
  owner.dispatch(pipeline, group(a, b), [5]);
  assert.equal(calls.groups.length, 3, 'another slot can evict the last group');
  owner.dispose();
});

test('binding slots distinguish resource alias partitions', () => {
  const {owner, pipeline, a, b, calls} = setup();
  for (const [from, to] of [[a, a], [a, b], [b, a], [a, a]]) owner.dispatch(pipeline, group(from, to), [1]);
  assert.equal(calls.groups.length, 3); owner.dispose();
});

test('buffer offsets and sizes remain part of each group and select exact bytes', () => {
  const {owner, a, b, calls} = setup();
  const pipeline = owner.prepareSync({code: 'increment'});
  for (const offset of [0, 8, 0]) owner.dispatch(pipeline, [{index: 0, entries: [
    {binding: 0, resource: {buffer: a, offset, size: 8}},
    {binding: 1, resource: {buffer: b, offset, size: 8}},
  ]}], [2]);
  assert.deepEqual(words(b), [2, 3, 4, 5]); assert.equal(calls.groups.length, 2); owner.dispose();
});

test('omitted buffer size does not alias a narrower explicit binding', () => {
  const {owner, pipeline, a, calls} = setup();
  for (const size of [undefined, 4, 8, undefined]) owner.dispatch(pipeline, [{index: 0,
    entries: [{binding: 0, resource: {buffer: a, size}}]}], [1]);
  assert.equal(calls.groups.length, 3); owner.dispose();
});

test('mutating caller descriptors cannot mutate an older cached binding', () => {
  const {owner, pipeline, a, b, calls} = setup();
  const groups = group(a), resource = groups[0].entries[0].resource;
  owner.dispatch(pipeline, groups, [1]);
  resource.buffer = b; resource.offset = 4; resource.size = 4;
  owner.dispatch(pipeline, groups, [1]);
  assert.equal(calls.groups[0].entries[0].resource.buffer, a);
  assert.equal(calls.groups[0].entries[0].resource.offset, 0);
  assert.equal(calls.groups[0].entries[0].resource.size, undefined);
  owner.dispatch(pipeline, group(a), [1]); assert.equal(calls.groups.length, 2); owner.dispose();
});

test('stable native texture views and samplers reuse their binding group', () => {
  const {owner, pipeline, a, calls} = setup();
  const view = tagged('GPUTextureView'), sampler = tagged('GPUSampler');
  const make = () => [{index: 0, entries: [...entries(a), {binding: 1, resource: sampler}, {binding: 2, resource: view}]}];
  owner.dispatch(pipeline, make(), [1]); view.contentVersion = 4; owner.dispatch(pipeline, make(), [1]);
  assert.equal(calls.groups.length, 1); owner.dispose();
});

for (const type of ['GPUTextureView', 'GPUSampler']) test(`${type} replacements cannot reuse an older identity`, () => {
  const {owner, pipeline, calls} = setup();
  const one = tagged(type), two = tagged(type);
  for (const resource of [one, two, one]) owner.dispatch(pipeline, [{index: 0, entries: [{binding: 0, resource}]}], [1]);
  assert.equal(calls.groups.length, 2); owner.dispose();
});

for (const resource of [tagged('GPUExternalTexture'), {}, tagged('GPUTexture')]) test(`volatile or unknown ${Object.prototype.toString.call(resource)} bypasses caching`, () => {
  const {owner, pipeline, calls} = setup();
  for (let i = 0; i < 4; i++) owner.dispatch(pipeline, [{index: 0, entries: [{binding: 0, resource}]}], [1]);
  assert.equal(calls.groups.length, 4); assert.equal(owner.cachedBindGroupCount, 0); owner.dispose();
});

test('external texture anywhere in a mixed group prevents caching that group', () => {
  const {owner, pipeline, a, calls} = setup();
  const resource = tagged('GPUExternalTexture');
  for (let i = 0; i < 3; i++) owner.dispatch(pipeline, [{index: 0,
    entries: [...entries(a), {binding: 1, resource}]}], [1]);
  assert.equal(calls.groups.length, 3); assert.equal(owner.cachedBindGroupCount, 0); owner.dispose();
});

for (const type of ['GPUTextureView', 'GPUSampler', 'GPUExternalTexture']) test(`custom buffer properties do not turn ${type} into a buffer binding`, () => {
  const {owner, pipeline, a, calls} = setup();
  const resource = {...tagged(type), buffer: a};
  // A real GPU interface is used as-is despite arbitrary application metadata.
  const groups = [{index: 0, entries: [{binding: 0, resource}]}];
  for (let i = 0; i < 2; i++) owner.dispatch(pipeline, groups, [1]);
  assert.equal(calls.groups.length, type === 'GPUExternalTexture' ? 2 : 1);
  assert.equal(calls.groups[0].entries[0].resource, resource);
  assert.equal(owner.cachedBindGroupCount, type === 'GPUExternalTexture' ? 0 : 1);
  owner.dispose();
});

test('LRU eviction is bounded and cache hits refresh recency', () => {
  const {owner, pipeline, a, b, calls} = setup({maxCachedBindGroups: 2});
  const c = owner.upload({}, new Uint32Array(4));
  for (const buffer of [a, b, a, c, a, b]) {
    owner.dispatch(pipeline, group(buffer), [1]); assert.ok(owner.cachedBindGroupCount <= 2);
  }
  assert.equal(calls.groups.length, 4); assert.equal(calls.layouts.length, 1); owner.dispose();
});

test('releasing one buffer evicts only groups that reference it', () => {
  const {owner, pipeline, a, b, aKey, bKey, calls} = setup();
  for (const gs of [group(a), group(b), group(a, b)]) owner.dispatch(pipeline, gs, [1]);
  assert.equal(owner.cachedBindGroupCount, 3); owner.release(aKey);
  assert.equal(a.destroyed, true); assert.equal(owner.cachedBindGroupCount, 1);
  owner.dispatch(pipeline, group(b), [1]); assert.equal(calls.groups.length, 3);
  owner.release(bKey); assert.equal(owner.cachedBindGroupCount, 0); owner.dispose();
});

test('resizing a buffer evicts its old groups and preserves unrelated groups', () => {
  const {owner, pipeline, a, b, aKey, calls} = setup();
  owner.dispatch(pipeline, group(a), [1]); owner.dispatch(pipeline, group(b), [1]);
  const next = owner.upload(aKey, new Uint32Array(8), 1);
  assert.notEqual(next, a); assert.equal(a.destroyed, true); assert.equal(owner.cachedBindGroupCount, 1);
  owner.dispatch(pipeline, group(next), [1]); owner.dispatch(pipeline, group(b), [1]);
  assert.equal(calls.groups.length, 3); owner.dispose();
});

test('uniform/storage allocation changes cannot reuse destroyed buffers', () => {
  const {owner, pipeline, a, aKey, calls} = setup();
  owner.dispatch(pipeline, group(a), [1]);
  const next = owner.upload(aKey, new Uint32Array(4), 1, {uniform: true});
  assert.equal(owner.cachedBindGroupCount, 0); assert.equal(a.destroyed, true);
  owner.dispatch(pipeline, group(next), [1]); assert.equal(calls.groups.length, 2); owner.dispose();
});

test('failed replacement admission leaves the existing group usable', () => {
  const {owner, pipeline, a, aKey, calls} = setup({maxBytes: 48});
  owner.dispatch(pipeline, group(a), [1]);
  assert.throws(() => owner.upload(aKey, new Uint32Array(8), 1), {code: 'GPU_COMPUTE_BUDGET'});
  owner.dispatch(pipeline, group(a), [1]); assert.equal(calls.groups.length, 1);
  assert.equal(a.destroyed, false); owner.dispose();
});

test('disabled cache keeps fresh groups but bounded pipeline-local layout handles', () => {
  const {owner, pipeline, a, calls} = setup({maxCachedBindGroups: 0});
  for (let i = 0; i < 5; i++) owner.dispatch(pipeline, group(a), [1]);
  assert.equal(calls.groups.length, 5); assert.equal(calls.layouts.length, 1);
  assert.equal(owner.cachedBindGroupCount, 0); owner.dispose();
});

for (const value of [-1, 1.5, NaN, Infinity, '2', null]) test(`invalid cache limit ${String(value)} fails at creation`, () => {
  assert.throws(() => createGpuCompute(gpu().device, {maxCachedBindGroups: value}), {code: 'GPU_COMPUTE_OPTIONS'});
});

const malformed = [null, {}, [{index: -1, entries: []}], [{index: 4, entries: []}],
  [{index: 0, entries: []}, {index: 0, entries: []}], [{index: 0, entries: null}],
  [{index: 0, entries: [{binding: 16, resource: {}}]}],
  [{index: 0, entries: [{binding: 0, resource: {}}, {binding: 0, resource: {}}]}],
  [{index: 0, entries: [{binding: 0, resource: null}]}]];
for (const [index, groups] of malformed.entries()) test(`invalid binding descriptors ${index} fail before GPU allocation/submission`, () => {
  const {owner, pipeline, calls} = setup();
  assert.throws(() => owner.dispatch(pipeline, groups, [1]), {code: 'GPU_COMPUTE_BINDINGS'});
  assert.equal(calls.groups.length, 0); assert.equal(calls.layouts.length, 0);
  assert.equal(calls.submits.length, 0); owner.dispose();
});

test('a bad later group cannot allocate a valid prefix', () => {
  const {owner, pipeline, a, calls} = setup();
  assert.throws(() => owner.dispatch(pipeline, [...group(a), {index: 2, entries: [{binding: 0, resource: null}]}], [1]),
    {code: 'GPU_COMPUTE_BINDINGS'});
  assert.equal(calls.groups.length, 0); assert.equal(calls.layouts.length, 0); owner.dispose();
});

test('sparse group/entry arrays are rejected before a valid prefix allocates', () => {
  const {owner, pipeline, a, calls} = setup();
  const sparseGroups = [group(a)[0], , {index: 2, entries: []}];
  const sparseEntries = [{index: 0, entries: [entries(a)[0], , {binding: 2, resource: {buffer: a}}]}];
  for (const groups of [sparseGroups, sparseEntries])
    assert.throws(() => owner.dispatch(pipeline, groups, [1]), {code: 'GPU_COMPUTE_BINDINGS'});
  assert.equal(calls.groups.length, 0); assert.equal(calls.layouts.length, 0); owner.dispose();
});

test('evicted reverse indices do not over-evict newer unrelated groups', () => {
  const {owner, pipeline, a, b, aKey, bKey, calls} = setup({maxCachedBindGroups: 1});
  owner.dispatch(pipeline, group(a, b), [1]);
  owner.dispatch(pipeline, group(b), [1]);
  owner.release(aKey);
  assert.equal(owner.cachedBindGroupCount, 1);
  owner.dispatch(pipeline, group(b), [1]); assert.equal(calls.groups.length, 2);
  owner.release(bKey); assert.equal(owner.cachedBindGroupCount, 0); owner.dispose();
});

test('cache state is private to each compute owner, even on a shared device', () => {
  const {device, calls} = gpu();
  const one = createGpuCompute(device), two = createGpuCompute(device);
  const first = one.prepareSync({code: 'noop'}), second = two.prepareSync({code: 'noop'});
  const native = one.upload({}, new Uint32Array(4));
  one.dispatch(first, group(native), [1]); two.dispatch(second, group(native), [1]);
  assert.equal(calls.groups.length, 2);
  one.dispose(); assert.equal(two.cachedBindGroupCount, 1); two.dispose();
});

test('aborting the owner cancels its cache and leaves borrowed resources caller-owned', async () => {
  const controller = new AbortController();
  const {owner, pipeline, a} = setup({signal: controller.signal});
  owner.dispatch(pipeline, group(a), [1]);
  const error = new Error('cancelled compute'); controller.abort(error);
  assert.equal(owner.cachedBindGroupCount, 0);
  await assert.rejects(owner.whenIdle(), cause => cause === error);
});

for (const range of [{offset: -1}, {offset: 0.5}, {size: 0}, {size: Infinity}]) test(`invalid buffer range ${JSON.stringify(range)} fails without cache mutation`, () => {
  const {owner, pipeline, a, calls} = setup();
  assert.throws(() => owner.dispatch(pipeline, [{index: 0, entries: [{binding: 0, resource: {buffer: a, ...range}}]}], [1]),
    {code: 'GPU_COMPUTE_BINDINGS'});
  assert.equal(calls.groups.length, 0); owner.dispose();
});

test('indirect dispatch reuses bindings and retains the owned indirect buffer/offset', () => {
  const {owner, pipeline, a, calls} = setup();
  const indirect = owner.upload({}, new Uint32Array([999, 2, 3, 4]));
  for (let i = 0; i < 4; i++) owner.dispatch(pipeline, group(a), {buffer: indirect, offset: 4});
  assert.equal(calls.groups.length, 1);
  assert.ok(calls.passes.every(pass => pass.indirect.buffer === indirect && pass.indirect.offset === 4)); owner.dispose();
});

test('invalid indirect arguments leave cached bindings and submissions unchanged', () => {
  const {owner, pipeline, a, calls} = setup();
  owner.dispatch(pipeline, group(a), [1]);
  assert.throws(() => owner.dispatch(pipeline, group(a), {buffer: a, offset: 8}), {code: 'GPU_COMPUTE_DISPATCH'});
  assert.equal(calls.groups.length, 1); assert.equal(calls.submits.length, 1); owner.dispose();
});

test('an encoded indirect dispatch retains its buffer without admitting new uses after retirement', () => {
  const {owner, pipeline, a, aKey, b, calls} = setup();
  const pending = owner.createDispatchGroup();
  pending.dispatch(pipeline, group(b), {buffer: a});
  owner.release(aKey);
  assert.equal(a.destroyed, false);
  const uniform = owner.upload(aKey, new Uint32Array([1, 1, 1]), 1, {uniform: true});
  for (const buffer of [a, uniform])
    assert.throws(() => owner.dispatch(pipeline, group(b), {buffer}), {code: 'GPU_COMPUTE_DISPATCH'});
  pending.submit();
  assert.equal(calls.passes.length, 1);
  assert.equal(calls.passes[0].indirect.buffer, a);
  assert.equal(a.destroyed, true);
  owner.dispose();
});

test('partial updates preserve untouched bytes while retaining the binding', () => {
  const {owner, a, b, aKey, calls} = setup();
  const pipeline = owner.prepareSync({code: 'increment'});
  owner.dispatch(pipeline, group(a, b), [4]);
  owner.upload(aKey, new Uint32Array([90, 20, 91, 92]), 1, {ranges: [{start: 1, count: 1}]});
  owner.dispatch(pipeline, group(a, b), [4]);
  assert.deepEqual(words(b), [2, 21, 4, 5]); assert.equal(calls.groups.length, 1); owner.dispose();
});

test('graphics storage publication still borrows the same compute buffer after cache hits', async () => {
  const {owner, pipeline, calls, device} = setup();
  const attribute = {isStorageBufferAttribute: true, array: new Float32Array([1, 2, 3, 4]), itemSize: 4, count: 1, version: 0};
  const native = owner.upload(attribute, attribute.array);
  const lease = captureComputeStorage(device, attribute);
  owner.dispatch(pipeline, group(native), [1]); owner.dispatch(pipeline, group(native), [1]);
  assert.equal(lease.resolve().buffer, native); assert.equal(calls.groups.length, 1);
  await lease.whenIdle(); owner.dispose();
  assert.throws(() => lease.assertCurrent(), {code: 'GPU_COMPUTE_DISPOSED'});
});

test('disposal clears cache references and prevents reuse', () => {
  const {owner, pipeline, a} = setup();
  owner.dispatch(pipeline, group(a), [1]); owner.dispose();
  assert.equal(owner.cachedBindGroupCount, 0); assert.equal(owner.bufferCount, 0);
  assert.throws(() => owner.dispatch(pipeline, group(a), [1]), {code: 'GPU_COMPUTE_DISPOSED'});
});

test('device loss clears the cache and retains the terminal error', async () => {
  const {owner, pipeline, a, lose} = setup();
  owner.dispatch(pipeline, group(a), [1]); lose({message: 'lost recorder'}); await flush();
  assert.equal(owner.cachedBindGroupCount, 0);
  await assert.rejects(owner.whenIdle(), {code: 'GPU_COMPUTE_DEVICE_LOST'});
});

for (const synchronous of [false, true]) test(`queue completion ${synchronous ? 'throw' : 'rejection'} terminates compute ownership`, async () => {
  const {owner, pipeline, a, aKey, device, calls} = setup();
  owner.dispatch(pipeline, group(a), [1]);
  await owner.validationSnapshot();
  const failure = new Error('queue completion failed');
  device.queue.onSubmittedWorkDone = () => {
    if (synchronous) throw failure;
    return Promise.reject(failure);
  };
  await assert.rejects(owner.whenIdle(), error => error === failure);
  assert.equal(owner.bufferCount, 0); assert.equal(owner.allocatedBytes, 0);
  assert.equal(owner.cachedBindGroupCount, 0); assert.equal(owner.cachedPipelineCount, 0);
  assert.ok(calls.buffers.every(buffer => buffer.destroyed));
  for (const run of [() => owner.upload(aKey, new Uint32Array(4), 1),
    () => owner.prepareSync({code: 'later'}), () => owner.dispatch(pipeline, group(a), [1])])
    assert.throws(run, error => error === failure, 'failed queue completion cannot leave a usable compute owner');
  await assert.rejects(owner.whenIdle(), error => error === failure);
  owner.dispose();
});

test('scoped GPU validation failure clears cached groups', async () => {
  const {owner, pipeline, a, device} = setup();
  await owner.whenIdle();
  device.error = {message: 'invalid bind group'};
  owner.dispatch(pipeline, group(a), [1]);
  await assert.rejects(owner.whenIdle(), {code: 'GPU_COMPUTE_VALIDATION'});
  assert.equal(owner.cachedBindGroupCount, 0); assert.equal(a.destroyed, true);
});

for (const [filter, code] of [['out-of-memory', 'GPU_COMPUTE_OUT_OF_MEMORY'], ['internal', 'GPU_COMPUTE_INTERNAL']]) {
  test(`${filter} storage allocation failure retires the compute owner`, async () => {
    const {owner, pipeline, a, device, calls, scopes, uncaptured} = setup();
    owner.dispatch(pipeline, group(a), [1]);
    await owner.validationSnapshot();
    const createBuffer = device.createBuffer, key = {};
    device.createBuffer = descriptor => {
      device.raiseError(filter, {message: 'storage allocation failed'});
      return createBuffer(descriptor);
    };
    owner.upload(key, new Uint32Array([5, 6, 7, 8]));
    assert.equal(scopes.length, 0, 'all error scopes close before yielding');
    assert.deepEqual(uncaptured, [], 'allocation failure belongs to its compute operation');
    await assert.rejects(owner.validationSnapshot(), {code});
    assert.equal(owner.bufferCount, 0); assert.equal(owner.allocatedBytes, 0);
    assert.equal(owner.cachedBindGroupCount, 0); assert.equal(owner.cachedPipelineCount, 0);
    assert.ok(calls.buffers.every(buffer => buffer.destroyed));
    assert.throws(() => owner.getBuffer(key), {code});
    assert.throws(() => owner.dispatch(pipeline, group(a), [1]), {code});
    await assert.rejects(owner.whenIdle(), {code});
    owner.dispose();
  });

  for (const synchronous of [false, true]) test(`${filter} invalidates ${synchronous ? 'source-synchronous' : 'asynchronous'} pipeline preparation before async success`, async () => {
    const {device, calls, scopes, uncaptured} = gpu(), owner = createGpuCompute(device);
    let finish, settled = false;
    const createPipeline = device.createComputePipeline;
    device.createComputePipeline = descriptor => {
      finish = device.deferScope(filter);
      return createPipeline(descriptor);
    };
    const pipeline = synchronous ? owner.prepareSync({code: 'failed pipeline'}) : null;
    const preparing = owner.prepare({code: 'failed pipeline'});
    preparing.then(() => { settled = true; }, () => { settled = true; });
    try {
      await new Promise(resolve => setImmediate(resolve));
      assert.equal(settled, false, 'a returned native handle is not validated preparation');
      assert.equal(scopes.length, 0, 'pending error results do not leave scopes installed');
      finish({message: 'pipeline allocation failed'});
      await assert.rejects(preparing, {code});
      assert.deepEqual(uncaptured, []);
      assert.equal(owner.cachedPipelineCount, 0);
      assert.equal(owner.cachedBindGroupCount, 0);
      assert.equal(calls.submits.length, 0);
      if (pipeline) assert.throws(() => owner.dispatch(pipeline, [], [1]), {code});
      assert.throws(() => owner.prepareSync({code: 'failed pipeline'}), {code});
    } finally {
      finish?.(null); owner.dispose(); await preparing.catch(() => {});
    }
  });

  test(`${filter} readback submission failure never publishes mapped bytes`, async () => {
    const {owner, aKey, device, calls, scopes, uncaptured} = setup();
    await owner.validationSnapshot();
    let finish, settled = false;
    const createEncoder = device.createCommandEncoder;
    device.createCommandEncoder = () => {
      finish = device.deferScope(filter);
      return createEncoder();
    };
    const output = new Uint32Array([90, 91, 92, 93]);
    const reading = owner.read(aKey, output.buffer);
    reading.then(() => { settled = true; }, () => { settled = true; });
    try {
      await new Promise(resolve => setImmediate(resolve));
      assert.equal(settled, false, 'completed mapping must still join its submission errors');
      assert.deepEqual([...output], [90, 91, 92, 93]);
      assert.equal(scopes.length, 0);
      finish({message: 'readback command allocation failed'});
      await assert.rejects(reading, {code});
      assert.deepEqual(uncaptured, []);
      assert.deepEqual([...output], [90, 91, 92, 93]);
      assert.ok(calls.buffers.every(buffer => buffer.destroyed));
      assert.equal(owner.allocatedBytes, 0); assert.equal(owner.bufferCount, 0);
    } finally {
      finish?.(null); owner.dispose(); await reading.catch(() => {});
    }
  });
}

for (const stage of ['internal', 'validation', 'pop', 'operation + pop'])
test(`compute preserves the borrowed scope and original error on failed ${stage}`, async () => {
  const {device, scopes, calls} = gpu(), owner = createGpuCompute(device);
  const push = device.pushErrorScope.bind(device), pop = device.popErrorScope.bind(device);
  const operation = Error('allocate'), scope = Error(stage);
  push('internal');
  device.pushErrorScope = type => { if (type === stage) throw scope; push(type); };
  device.popErrorScope = () => {
    const type = scopes.at(-1).filter;
    const result = pop();
    if (stage.endsWith('pop') && type === 'validation') throw scope;
    return result;
  };
  if (stage === 'operation + pop') device.createBuffer = () => { throw operation; };
  assert.throws(() => owner.upload({}, new Uint32Array(4)), e => e === (stage === 'operation + pop' ? operation : scope));
  assert.deepEqual(scopes.map(s => s.filter), ['internal']);
  assert.equal(owner.bufferCount, 0);
  assert.ok(calls.buffers.every(b => b.destroyed), 'a failed pop must not leak an unregistered buffer');
  assert.equal(await pop(), null);
  owner.dispose();
});

test('a thrown pop abandons asynchronous compilation and observes its late rejection', async () => {
  const {device, scopes} = gpu(), owner = createGpuCompute(device);
  const pop = device.popErrorScope.bind(device), compile = device.createComputePipelineAsync;
  const scope = Error('pop'), pending = Promise.withResolvers();
  device.createComputePipelineAsync = () => {
    device.popErrorScope = () => { device.popErrorScope = pop; pop(); throw scope; };
    return pending.promise;
  };
  const shader = {code: 'delayed pipeline'};
  await assert.rejects(owner.prepare(shader), error => error === scope);
  assert.equal(scopes.length, 0);
  assert.equal(owner.cachedPipelineCount, 0);
  device.createComputePipelineAsync = compile;
  const pipeline = await owner.prepare(shader);
  pending.reject(Error('abandoned compilation'));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(owner.prepareSync(shader), pipeline);
  owner.dispose();
});

test('a failed error scope retires compute without waiting for another scope result', async () => {
  const {device, scopes, uncaptured} = gpu(), owner = createGpuCompute(device);
  let finishValidation;
  const createPipeline = device.createComputePipeline;
  device.createComputePipeline = descriptor => {
    finishValidation = device.deferScope('validation');
    device.raiseError('out-of-memory', {message: 'pipeline allocation failed first'});
    return createPipeline(descriptor);
  };
  owner.prepareSync({code: 'failed before validation settled'});
  try {
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(uncaptured, []); assert.equal(scopes.length, 0);
    assert.equal(owner.cachedPipelineCount, 0, 'a different pending result cannot delay terminal cleanup');
    await assert.rejects(owner.whenIdle(), {code: 'GPU_COMPUTE_OUT_OF_MEMORY'});
  } finally { finishValidation(null); owner.dispose(); }
});

test('synchronous creation errors are not inserted into the cache', () => {
  const {owner, pipeline, a, device, calls} = setup();
  device.throwGroup = true;
  assert.throws(() => owner.dispatch(pipeline, group(a), [1]), /bind group creation failed/);
  assert.equal(owner.cachedBindGroupCount, 0); assert.equal(calls.submits.length, 0);
  owner.dispatch(pipeline, group(a), [1]); assert.equal(calls.groups.length, 1); owner.dispose();
});

test('disposal during group creation cannot republish cache entries or submit', () => {
  const {owner, pipeline, a, device, calls} = setup();
  device.onCreateGroup = () => owner.dispose();
  assert.throws(() => owner.dispatch(pipeline, group(a), [1]), {code: 'GPU_COMPUTE_DISPOSED'});
  assert.equal(owner.cachedBindGroupCount, 0); assert.equal(calls.submits.length, 0);
});

test('empty bind groups are cacheable without allocating any native buffers', () => {
  const {device, calls} = gpu(), owner = createGpuCompute(device);
  const pipeline = owner.prepareSync({code: 'empty'});
  for (let i = 0; i < 3; i++) owner.dispatch(pipeline, [{index: 0, entries: []}], [1]);
  assert.equal(calls.groups.length, 1); assert.equal(calls.buffers.length, 0); owner.dispose();
});

test('programs without bind groups retain direct dispatch behavior', () => {
  const {owner, pipeline, calls} = setup();
  owner.dispatch(pipeline, [], [0, 2, 1]);
  assert.equal(calls.groups.length, 0); assert.deepEqual(calls.passes[0].direct, [0, 2, 1]); owner.dispose();
});

test('cache eviction does not destroy borrowed texture or sampler resources', () => {
  const {owner, pipeline} = setup({maxCachedBindGroups: 1});
  let destroyed = 0;
  const first = {...tagged('GPUTextureView'), destroy() { destroyed++; }};
  const second = tagged('GPUTextureView');
  for (const resource of [first, second]) owner.dispatch(pipeline, [{index: 0, entries: [{binding: 0, resource}]}], [1]);
  owner.dispose(); assert.equal(destroyed, 0);
});
