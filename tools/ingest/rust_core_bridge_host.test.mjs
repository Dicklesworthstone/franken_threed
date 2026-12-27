import test from 'node:test';
import assert from 'node:assert/strict';
import {runInNewContext} from 'node:vm';
import {createRustCoreWebGpuBridge} from './rust_core_bridge.mjs';

// Host protocol fixture, not an implementation/parity claim for Rust transforms.
// The actual scene and staging algorithms have separate native Rust tests.
function fixture(options = {}) {
  const buffers = [], writes = [], completions = [], captures = [], acknowledgements = [], versions = [];
  let core, failWrite = false, loseDevice;
  class SceneCore {
    constructor() { core = this; this.nodes = []; this.dirty = new Set(); this.cursor = 0; this.slot = -1; this.calls = 0; this.freed = 0; this.pending = null; }
    add_node(parent, x, y, z) { const id = this.nodes.length; this.nodes.push({parent, xyz: [x, y, z]}); this.dirty.add(id); return id; }
    set_trs(id, x, y, z) { this.nodes[id].xyz = [x, y, z]; this.dirty.add(id); }
    begin_frame(epoch) { assert.equal(typeof epoch, 'bigint'); this.epoch = epoch; this.slot = Number((epoch - 1n) % 3n); this.cursor = 0; return this.slot; }
    allocate(bytes) { const offset = Math.ceil(this.cursor / 256) * 256; this.cursor = offset + bytes; return offset; }
    propagate_and_pack_staging() {
      if (this.pending) return this.pending.bytes.slice();
      const ids = [...this.dirty].sort((a, b) => a - b), bytes = new Uint8Array(ids.length * 48), rows = new Float32Array(bytes.buffer);
      ids.forEach((id, i) => { const xyz = this.nodes[id].xyz; rows.set([1, 0, 0, xyz[0], 0, 1, 0, xyz[1], 0, 0, 1, xyz[2]], i * 12); });
      const meta = [this.slot, bytes.length ? this.allocate(bytes.length) : 0, bytes.length, ids.length];
      this.meta = meta; this.ids = ids;
      if (bytes.length) { this.pending = {bytes, ids, meta}; this.dirty.clear(); captures.push(this.pending); }
      return bytes.slice();
    }
    last_staging_meta() { return Uint32Array.from(this.meta); }
    last_dirty_slots() { return Uint32Array.from(this.ids); }
    acknowledge_staging_upload(epoch, offset) {
      assert.equal(epoch, this.epoch); assert.equal(offset, this.pending.meta[1]); acknowledgements.push(offset); this.pending = null;
    }
    discard_staging_upload(epoch, offset) {
      assert.equal(epoch, this.epoch); assert.equal(offset, this.pending.meta[1]);
      for (const id of this.pending.ids) this.dirty.add(id);
      this.pending = null;
    }
    invalidate_scene_uploads() { assert.equal(this.pending, null); this.nodes.forEach((_, id) => this.dirty.add(id)); }
    stage_uniform_slice(length, version) { assert.equal(typeof version, 'bigint'); versions.push(version); return [this.slot, this.allocate(length), length]; }
    finish_frame() { assert.ok(!this.pending); return [this.slot, this.cursor]; }
    cancel_frame() { this.pending = null; this.nodes.forEach((_, id) => this.dirty.add(id)); return [this.slot, this.cursor]; }
    retire_completed_epoch(epoch) { assert.equal(typeof epoch, 'bigint'); this.calls++; return 1; }
    stats_words() { return [this.nodes.length, this.ids?.length ?? 0, 0, this.calls, 0, 3]; }
    free() { this.freed++; }
  }
  const device = {
    limits: {maxBufferSize: 65536, maxStorageBufferBindingSize: 65536, minUniformBufferOffsetAlignment: 256, ...options.limits},
    lost: new Promise(resolve => { loseDevice = resolve; }),
    createBuffer(descriptor) {
      if (options.failAllocation === buffers.length + 1) throw new Error('allocation failed');
      const buffer = {descriptor, bytes: new Uint8Array(descriptor.size), destroyed: 0, destroy() { this.destroyed++; }};
      buffers.push(buffer); return buffer;
    },
    queue: {
      writeBuffer(buffer, offset, bytes) { if (failWrite) { failWrite = false; throw new Error('write failed'); } buffer.bytes.set(bytes, offset); writes.push({buffer, offset, bytes: bytes.slice()}); },
      submit(commands) { for (const command of commands) for (const operation of command) operation(); },
      onSubmittedWorkDone() { return new Promise((resolve, reject) => completions.push({resolve, reject})); },
    },
  };
  function encoder() {
    const operations = [], copies = [], draws = [];
    return {
      copies, draws,
      copyBufferToBuffer(source, sourceOffset, destination, destinationOffset, size) {
        copies.push({source, sourceOffset, destination, destinationOffset, size});
        operations.push(() => destination.bytes.set(source.bytes.slice(sourceOffset, sourceOffset + size), destinationOffset));
      },
      draw(table) { operations.push(() => draws.push(new Float32Array(table.buffer.bytes.slice(0, table.byteLength).buffer))); },
      finish() { return operations; },
    };
  }
  let bridge;
  function create() { return bridge = createRustCoreWebGpuBridge({wasm: {WasmSceneCoreBridge: SceneCore}, device, nodeCapacity: 2, stagingSlotBytes: 4096, ...options.bridge}); }
  if (!options.defer) create();
  return {device, buffers, writes, captures, acknowledgements, versions, completions, encoder, create,
    get bridge() { return bridge; }, get core() { return core; }, failNextWrite() { failWrite = true; }, loseDevice};
}
const rotation = [0, 0, 0, 1], scale = [1, 1, 1];
const add = (f, xyz) => f.bridge.addNode(-1, xyz, rotation, scale);
async function submit(f, encoder) { f.device.queue.submit([encoder.finish()]); const frame = f.bridge.finishFrame(); f.completions.at(-1).resolve(); await frame.completionPromise; return frame; }

test('automatic ring sizing fits a declared H1 scene, bounded by device limits and explicit budgets', async () => {
  const limits = {maxBufferSize: 1 << 20, maxStorageBufferBindingSize: 1 << 19};
  const bridge = {nodeCapacity: 4000, stagingSlotBytes: undefined};
  const f = fixture({bridge, limits});
  for (let i = 0; i < 4000; i++) add(f, [i, 0, 0]);
  assert.deepEqual(f.buffers.map(b => b.descriptor.size), [192000, 192000, 192000]);
  f.bridge.beginFrame();
  const capture = f.bridge.flushDirtyTransformsToStaging(), encoder = f.encoder();
  const table = f.bridge.encodeTransformUpdates(encoder);
  assert.equal(table.upload, capture); assert.equal(f.writes.length, 1);
  assert.equal(f.bridge.getTelemetry().lastFrameDirtyCount, 4000);
  encoder.draw(table); await submit(f, encoder);
  assert.equal(encoder.draws[0][3999 * 12 + 3], 3999); f.bridge.dispose();
  for (const [budget, binding, expected] of [[4096, 192000, 4096], [undefined, 96004, 96000]]) {
    const small = fixture({bridge: {...bridge, stagingSlotBytes: budget}, limits: {...limits, maxStorageBufferBindingSize: binding}});
    assert.equal(small.buffers[0].descriptor.size, expected); small.bridge.dispose();
  }
});

test('scalar poses send the validated indexed values once, regardless of array iterators', () => {
  const f = fixture();
  let reads = 0;
  const position = [0, 2, -0];
  Object.defineProperty(position, 0, {get: () => ++reads});
  const node = add(f, position);
  assert.deepEqual(f.core.nodes[node].xyz, [1, 2, -0]);
  const quaternion = new Float64Array(rotation);
  quaternion[Symbol.iterator] = () => { throw Error('unexpected iterator'); };
  f.bridge.setTrs(node, position, quaternion, scale);
  assert.equal(reads, 2);
  assert.deepEqual(f.core.nodes[node].xyz, [2, 2, -0]);
  const invalid = [1, '2', 3];
  invalid[Symbol.iterator] = () => [1, 2, 3].values();
  assert.throws(() => add(f, invalid), /RUST_CORE_VALUE/);
  assert.throws(() => f.bridge.setTrs(node, invalid, rotation, scale), /RUST_CORE_VALUE/);
  assert.equal(f.core.nodes.length, 1);
  assert.deepEqual(f.core.nodes[node].xyz, [2, 2, -0]);
  f.bridge.dispose();
});

test('disposal from a pose getter cannot call back into a freed scene', () => {
  for (const adding of [true, false]) {
    const f = fixture(), node = add(f, [1, 2, 3]);
    const position = [4, 5, 6];
    Object.defineProperty(position, 2, {get() { f.bridge.dispose(); return 6; }});
    assert.throws(() => adding ? add(f, position) : f.bridge.setTrs(node, position, rotation, scale), /RUST_CORE_DISPOSED/);
    assert.equal(f.core.freed, 1);
    assert.equal(f.core.nodes.length, 1);
    assert.deepEqual(f.core.nodes[node].xyz, [1, 2, 3]);
  }
});

test('dense pose packets preserve active captures, scalar compatibility and source subviews', async () => {
  for (const bulk of [true, false]) {
    const f = fixture(), encoder = f.encoder(), calls = [];
    for (const x of [1,2,3]) add(f, [x,0,0]);
    if (bulk) f.core.set_trs_batch = (first, rows) => {
      calls.push([first, rows.length]);
      for (let i = 0; i < rows.length; i += 10) f.core.set_trs(first + i / 10, ...rows.subarray(i, i + 10));
    };
    const packet = new Float64Array([NaN, 4,5,6,...rotation,...scale, 7,8,9,...rotation,...scale, NaN]);
    const set = f.bridge.setTrsBatch, rows = packet.subarray(1,21);
    f.bridge.beginFrame(); encoder.draw(f.bridge.encodeTransformUpdates(encoder));
    assert.throws(() => set(1, new Float32Array(10)), /Float64Array/);
    assert.throws(() => set(1, rows.subarray(1)), /RUST_CORE_VALUE/);
    assert.throws(() => set(2, rows), /RUST_CORE_VALUE/);
    if (!bulk) assert.throws(() => set(1, packet.subarray(2)), /nonfinite/);
    assert.equal(f.core.dirty.size, 0);
    set(3, new Float64Array()); set(1, rows); packet.fill(-2);
    assert.deepEqual(calls, bulk ? [[1,20]] : []);
    const updated = f.bridge.encodeTransformUpdates(encoder);
    assert.deepEqual(updated.upload.dirtySlots, [1,2]);
    encoder.draw(updated); await submit(f, encoder);
    assert.deepEqual(encoder.draws.map(a => [a[3], a[15], a[27]]), [[1,2,3],[1,4,7]]);
    f.bridge.dispose();
  }
});

test('a first persistent draw consumes a complete staging capture and subsequent sparse changes in order', async () => {
  const f = fixture(); add(f, [3, 0, 0]); const node = add(f, [5, 0, 0]);
  f.bridge.beginFrame(); f.bridge.flushDirtyTransformsToStaging();
  f.bridge.setTrs(node, [7, 0, 0], rotation, scale);
  const encoder = f.encoder(); encoder.draw(f.bridge.encodeTransformUpdates(encoder)); await submit(f, encoder);
  assert.deepEqual(f.writes.map(write => write.bytes.length), [96, 48]);
  assert.deepEqual([encoder.draws[0][3], encoder.draws[0][15]], [3, 7]); f.bridge.dispose();
});

test('encoding after a failed staging-only write retries before collecting later edits', async () => {
  const f = fixture(); const node = add(f, [1, 0, 0]); f.bridge.beginFrame();
  f.bridge.flushDirtyTransformsToStaging(); await submit(f, f.encoder());
  f.bridge.beginFrame(); f.bridge.setTrs(node, [2, 0, 0], rotation, scale); f.failNextWrite();
  assert.throws(() => f.bridge.flushDirtyTransformsToStaging(), /write failed/);
  f.bridge.setTrs(node, [3, 0, 0], rotation, scale);
  const encoder = f.encoder(); encoder.draw(f.bridge.encodeTransformUpdates(encoder)); await submit(f, encoder);
  assert.deepEqual(f.writes.map(w => new Float32Array(w.bytes.buffer)[3]), [1, 2, 3]);
  assert.equal(encoder.draws[0][3], 3); f.bridge.dispose();
});

test('persistent Rust scene table keeps unchanged nodes across ring slots and sparse copies', async () => {
  const f = fixture(); add(f, [10, 2, 3]); const b = add(f, [20, 4, 5]);
  f.bridge.beginFrame(); const first = f.encoder(); let table = f.bridge.encodeTransformUpdates(first); first.draw(table);
  await submit(f, first);
  f.bridge.setTrs(b, [30, 6, 7], rotation, scale);
  f.bridge.beginFrame(); const second = f.encoder(); table = f.bridge.encodeTransformUpdates(second); second.draw(table);
  assert.equal(second.copies.length, 1); assert.equal(second.copies[0].destinationOffset, 48);
  await submit(f, second);
  assert.equal(second.draws[0][3], 10); assert.equal(second.draws[0][15], 30);
  assert.deepEqual(f.writes.map(write => write.bytes.length), [96, 48]);
  f.bridge.beginFrame(); const idle = f.encoder(); f.bridge.encodeTransformUpdates(idle); await submit(f, idle);
  assert.equal(idle.copies.length, 0); assert.equal(f.writes.length, 2); f.bridge.dispose();
});

test('two transform states in one submission use ordered copies and disjoint staging slices', async () => {
  const f = fixture(); const node = add(f, [1, 0, 0]); f.bridge.beginFrame(); const encoder = f.encoder();
  const first = f.bridge.encodeTransformUpdates(encoder); encoder.draw(first);
  f.bridge.setTrs(node, [9, 0, 0], rotation, scale);
  const second = f.bridge.encodeTransformUpdates(encoder); encoder.draw(second);
  assert.equal(first.buffer, second.buffer); assert.notEqual(first.upload.offset, second.upload.offset);
  await submit(f, encoder); assert.deepEqual(encoder.draws.map(draw => draw[3]), [1, 9]); f.bridge.dispose();
});

test('lazy persistent residency reconstructs transforms already consumed by staging-only clients', async () => {
  const f = fixture(); add(f, [6, 0, 0]); f.bridge.beginFrame(); f.bridge.flushDirtyTransformsToStaging(); await submit(f, f.encoder());
  f.bridge.beginFrame(); const encoder = f.encoder(); const table = f.bridge.encodeTransformUpdates(encoder); encoder.draw(table);
  await submit(f, encoder); assert.equal(encoder.draws[0][3], 6); assert.equal(table.upload.dirtyCount, 1); f.bridge.dispose();
});

test('scene table growth preserves earlier bindings and retires its old buffer after completion', async () => {
  const f = fixture(); add(f, [4, 0, 0]); f.bridge.beginFrame(); const encoder = f.encoder();
  const first = f.bridge.encodeTransformUpdates(encoder); encoder.draw(first);
  add(f, [5, 0, 0]); add(f, [6, 0, 0]);
  const grown = f.bridge.encodeTransformUpdates(encoder); encoder.draw(grown);
  assert.notEqual(grown.buffer, first.buffer); assert.equal(first.buffer.destroyed, 0);
  f.device.queue.submit([encoder.finish()]); const frame = f.bridge.finishFrame();
  assert.equal(first.buffer.destroyed, 0); assert.equal(encoder.draws[0][3], 4);
  assert.deepEqual([encoder.draws[1][3], encoder.draws[1][15], encoder.draws[1][27]], [4, 5, 6]);
  f.completions[0].resolve(); await frame.completionPromise; assert.equal(first.buffer.destroyed, 1); f.bridge.dispose();
});

test('abandoned transform copies are restored after frame cancellation', async () => {
  const f = fixture(); add(f, [8, 0, 0]); f.bridge.beginFrame(); f.bridge.encodeTransformUpdates(f.encoder());
  f.bridge.cancelFrame(); f.bridge.beginFrame(); const next = f.encoder(); const table = f.bridge.encodeTransformUpdates(next); next.draw(table);
  await submit(f, next); assert.equal(next.draws[0][3], 8); assert.equal(table.upload.dirtyCount, 1); f.bridge.dispose();
});

test('failed staging writes retain the original capture until successful retry', () => {
  const f = fixture(); const node = add(f, [2, 0, 0]); f.bridge.beginFrame(); f.failNextWrite();
  assert.throws(() => f.bridge.flushDirtyTransformsToStaging(), /write failed/);
  assert.equal(f.acknowledgements.length, 0); assert.equal(f.captures.length, 1);
  f.bridge.setTrs(node, [7, 0, 0], rotation, scale);
  const old = f.bridge.flushDirtyTransformsToStaging();
  assert.equal(f.captures.length, 1); assert.equal(new Float32Array(f.writes[0].bytes.buffer)[3], 2);
  const current = f.bridge.flushDirtyTransformsToStaging();
  assert.notEqual(old.offset, current.offset); assert.equal(new Float32Array(f.writes[1].bytes.buffer)[3], 7);
  f.bridge.cancelFrame(); f.bridge.dispose();
});

test('discard keeps earlier commands and reserves the failed range until submission', async () => {
  for (const defer of [false, true]) {
    const f = fixture(), node = add(f, [3,0,0]); add(f, [8,0,0]);
    let encoder = f.encoder();
    f.bridge.beginFrame();
    encoder.draw(f.bridge.encodeTransformUpdates(encoder));
    assert.equal(f.bridge.discardPendingTransformUpload(), false);
    f.bridge.setTrs(node, [12,0,0], rotation, scale); f.failNextWrite();
    assert.throws(() => f.bridge.encodeTransformUpdates(encoder), /write failed/);
    f.bridge.setTrs(node, [22,0,0], rotation, scale);
    assert.equal(f.bridge.discardPendingTransformUpload(), true);
    assert.equal(f.bridge.discardPendingTransformUpload(), false);
    const first = encoder.draws;
    if (defer) {
      await submit(f, encoder);
      f.bridge.beginFrame(); encoder = f.encoder();
    }
    encoder.draw(f.bridge.encodeTransformUpdates(encoder)); await submit(f, encoder);
    assert.deepEqual([first[0][3], first[0][15]], [3,8]);
    assert.deepEqual([encoder.draws.at(-1)[3], encoder.draws.at(-1)[15]], [22,8]);
    assert.deepEqual(f.captures.map(c => c.meta[1]), [0,256,defer ? 0 : 512]);
    assert.deepEqual(f.acknowledgements, [0,defer ? 0 : 512]);
    assert.equal(f.bridge.getTelemetry().stagingUploadsTotal, 2);
    assert.equal(f.bridge.getTelemetry().lastFrameBytes, defer ? 48 : 144);
    f.bridge.dispose();
  }
});

test('a refused discard retains the retry and accepted queue writes cannot be discarded', () => {
  const f = fixture(); add(f, [6,0,0]); f.bridge.beginFrame();
  const flush = f.bridge.flushDirtyTransformsToStaging;
  f.failNextWrite(); assert.throws(flush, /write failed/);
  f.core.discard_staging_upload = undefined;
  assert.throws(f.bridge.discardPendingTransformUpload, /missing staging discard/);
  f.core.discard_staging_upload = () => { throw Error('epoch mismatch'); };
  assert.throws(f.bridge.discardPendingTransformUpload, /epoch mismatch/);
  f.core.acknowledge_staging_upload = () => { throw Error('ack failed'); };
  assert.throws(flush, /ack failed/);
  assert.equal(f.writes.length, 1);
  assert.equal(f.bridge.discardPendingTransformUpload(), false);
  f.bridge.cancelFrame();
  assert.throws(f.bridge.discardPendingTransformUpload, /NO_FRAME/);
  f.bridge.beginFrame();
  assert.equal(f.bridge.discardPendingTransformUpload(), false);
  f.bridge.cancelFrame(); f.bridge.dispose();
});

test('acknowledgement retries never repeat accepted queue writes or discard later edits', async () => {
  const f = fixture(), node = add(f, [3,0,0]); add(f, [8,0,0]);
  const encoder = f.encoder(), acknowledge = f.core.acknowledge_staging_upload.bind(f.core);
  let attempts = 0;
  f.core.acknowledge_staging_upload = (...args) => {
    if (++attempts <= 2) throw Error('ack interrupted');
    acknowledge(...args);
  };
  f.bridge.beginFrame();
  assert.throws(f.bridge.flushDirtyTransformsToStaging, /ack interrupted/);
  assert.equal(f.bridge.getTelemetry().lastFrameBytes, 96);
  f.bridge.setTrs(node, [22,0,0], rotation, scale);
  assert.throws(() => f.bridge.encodeTransformUpdates(encoder), /ack interrupted/);
  assert.equal(f.bridge.discardPendingTransformUpload(), false);
  assert.equal(f.writes.length, 1);
  encoder.draw(f.bridge.encodeTransformUpdates(encoder)); await submit(f, encoder);
  assert.deepEqual(f.writes.map(w => w.offset), [0,256]);
  assert.deepEqual(f.acknowledgements, [0,256]);
  assert.deepEqual([encoder.draws[0][3],encoder.draws[0][15]], [22,8]);
  assert.equal(f.bridge.getTelemetry().lastFrameBytes, 144);
  f.bridge.dispose();
});

test('first persistent encode can retry a failed upload without invalidating its pending Rust capture', async () => {
  const f = fixture(); add(f, [12, 0, 0]); f.bridge.beginFrame(); const encoder = f.encoder(); f.failNextWrite();
  assert.throws(() => f.bridge.encodeTransformUpdates(encoder), /write failed/);
  const table = f.bridge.encodeTransformUpdates(encoder); encoder.draw(table);
  assert.equal(f.captures.length, 1); await submit(f, encoder); assert.equal(encoder.draws[0][3], 12); f.bridge.dispose();
});

test('returned staging metadata cannot mutate the later persistent copy plan', () => {
  const f = fixture(); add(f, [3, 0, 0]); f.bridge.beginFrame(); const capture = f.bridge.flushDirtyTransformsToStaging();
  assert.throws(() => { capture.offset = 512; }, TypeError);
  assert.throws(() => { capture.dirtySlots[0] = 9; }, TypeError); f.bridge.cancelFrame(); f.bridge.dispose();
});

test('uniforms preserve u64 versions, copy typed-array subviews and reject lossy inputs', () => {
  const f = fixture(); f.bridge.beginFrame(); const values = new Float32Array([99, 1, 2, 3, 4, 99]);
  const slice = f.bridge.stageUniformBytes(values.subarray(1, 5), 0x100000001n);
  assert.equal(slice.offset % 256, 0); assert.deepEqual([...new Float32Array(f.writes[0].bytes.buffer)], [1, 2, 3, 4]);
  assert.deepEqual(f.versions, [0x100000001n]);
  for (const bad of [-1, 1.5, Number.MAX_SAFE_INTEGER + 1, 1n << 64n])
    assert.throws(() => f.bridge.stageUniformBytes(values, bad), /RUST_CORE_VALUE/);
  const partial = f.bridge.stageUniformBytes(Uint8Array.of(7, 8, 9));
  assert.equal(partial.byteLength, 3); assert.equal(partial.alignedLength, 4);
  assert.deepEqual([...f.writes.at(-1).bytes], [7, 8, 9, 0]);
  assert.throws(() => f.bridge.beginFrame(), /RUST_CORE_ACTIVE_FRAME/);
  assert.throws(() => f.bridge.setTrs(0x100000000, [0, 0, 0], rotation, scale), /RUST_CORE_VALUE/);
  f.bridge.cancelFrame(); f.bridge.dispose();
});

test('uniform staging follows native view bounds across realms without invoking shadowing getters', () => {
  const f = fixture({limits: {maxUniformBufferBindingSize: 4}}); f.bridge.beginFrame();
  const views = runInNewContext(`{
    const data = Uint8Array.of(99, 11, 22, 33, 77);
    [data.subarray(1, 4), new DataView(data.buffer, 1, 3)]
  }`);
  let reads = 0;
  for (const view of views) {
    const source = view.buffer;
    for (const [key, value] of [['buffer', source], ['byteOffset', 0], ['byteLength', 5]])
      Object.defineProperty(view, key, {get() { reads++; return value; }});
    const slice = f.bridge.stageUniformBytes(view);
    assert.equal(slice.byteLength, 3);
    assert.deepEqual([...f.writes.at(-1).bytes], [11, 22, 33, 0]);
  }
  assert.equal(reads, 0);
  for (const view of [new Uint8Array(0), new DataView(new ArrayBuffer(8))]) {
    Object.defineProperty(view, 'byteLength', {value: 4});
    assert.throws(() => f.bridge.stageUniformBytes(view), /RUST_CORE_VALUE/);
  }
  assert.equal(f.writes.length, 2);
  assert.equal(f.versions.length, 2);
  f.bridge.cancelFrame(); f.bridge.dispose();
});

test('partial construction failure releases both GPU buffers and the Wasm owner', () => {
  const f = fixture({defer: true, failAllocation: 2}); assert.throws(f.create, /allocation failed/);
  assert.equal(f.buffers[0].destroyed, 1); assert.equal(f.core.freed, 1);
  const loss = fixture({defer: true});
  Object.defineProperty(loss.device, 'lost', {get() { throw new Error('loss observer failed'); }});
  assert.throws(loss.create, /loss observer failed/);
  assert.equal(loss.core.freed, 1);
  assert.ok(loss.buffers.every(buffer => buffer.destroyed === 1));
});

function submitGrowingTable(f) {
  f.bridge.beginFrame();
  const encoder = f.encoder();
  add(f, [1, 0, 0]);
  const old = f.bridge.encodeTransformUpdates(encoder).buffer;
  add(f, [2, 0, 0]); add(f, [3, 0, 0]);
  f.bridge.encodeTransformUpdates(encoder);
  f.device.queue.submit([encoder.finish()]);
  return {old, ...f.bridge.finishFrame()};
}

for (const late of ['resolve', 'reject'])
test(`queue acknowledgement retires earlier submissions despite late ${late}`, {timeout: 2000}, async () => {
  const f = fixture(), first = submitGrowingTable(f);
  f.bridge.beginFrame(); f.device.queue.submit([]); const second = f.bridge.finishFrame();
  f.bridge.beginFrame(); f.device.queue.submit([]); const third = f.bridge.finishFrame();
  assert.throws(() => f.bridge.retireCompletedEpoch(1n), /RUST_CORE_UNACKNOWLEDGED/);
  assert.equal(f.core.calls, 0); assert.equal(first.old.destroyed, 0);
  f.completions[1].resolve();
  assert.equal(await second.completionPromise, 2n);
  assert.equal(first.old.destroyed, 1); assert.equal(await first.completionPromise, 1n);
  assert.equal(f.bridge.retireCompletedEpoch(2), 0);
  assert.throws(() => f.bridge.retireCompletedEpoch(3n), /RUST_CORE_UNACKNOWLEDGED/);
  f.completions[0][late](new Error('stale queue callback')); await Promise.resolve();
  assert.equal(f.core.freed, 0);
  assert.equal(f.core.calls, 1); assert.equal(first.old.destroyed, 1);
  f.completions[2].resolve(); assert.equal(await third.completionPromise, 3n);
  assert.equal(f.core.calls, 2); f.bridge.dispose();
});

test('device loss stops use and late completion never enters a freed Wasm owner', {timeout: 2000}, async () => {
  const f = fixture(), frame = submitGrowingTable(f), calls = f.core.calls;
  f.loseDevice({message: 'test loss'}); await Promise.resolve();
  assert.throws(() => f.bridge.beginFrame(), /RUST_CORE_DEVICE_LOST/); assert.equal(f.core.freed, 1);
  await assert.rejects(frame.completionPromise, /RUST_CORE_DEVICE_LOST: test loss/);
  assert.equal(frame.old.destroyed, 1);
  f.completions[0].resolve(); await Promise.resolve(); assert.equal(f.core.calls, calls);
  assert.ok(f.buffers.every(buffer => buffer.destroyed === 1)); f.bridge.dispose(); assert.equal(f.core.freed, 1);
});

test('queue and retirement failures or disposal reject all pending epochs without recycling', {timeout: 2000}, async () => {
  for (const mode of ['queue', 'retire', 'dispose']) {
    const f = fixture(), first = submitGrowingTable(f);
    f.bridge.beginFrame(); f.device.queue.submit([]); const second = f.bridge.finishFrame();
    const expected = mode === 'dispose' ? /RUST_CORE_DISPOSED/ : new RegExp(mode + ' failed');
    if (mode === 'dispose') f.bridge.dispose();
    if (mode === 'queue') f.completions[1].reject(new Error('queue failed'));
    if (mode === 'retire') {
      f.core.retire_completed_epoch = () => { throw 'retire failed'; }; // wasm-bindgen JsValue string
      f.completions[1].resolve();
    }
    await assert.rejects(second.completionPromise, expected);
    await assert.rejects(first.completionPromise, expected);
    assert.throws(() => f.bridge.beginFrame(), expected);
    for (const completion of f.completions) completion.resolve();
    await Promise.resolve();
    assert.equal(f.core.calls, 0); assert.equal(f.core.freed, 1);
    assert.ok(f.buffers.every(buffer => buffer.destroyed === 1));
  }
});

test('a synchronous failure after submission cannot leave an accepted frame cancellable', {timeout: 2000}, async () => {
  for (const mode of ['watch', 'motion', 'finish']) {
    const f = fixture(), first = submitGrowingTable(f);
    f.bridge.beginFrame(); f.device.queue.submit([]);
    if (mode === 'watch') f.device.queue.onSubmittedWorkDone = () => { throw new Error('watch failed'); };
    if (mode === 'finish') f.core.finish_frame = () => { throw new Error('finish failed'); };
    const expected = mode === 'motion' ? /missing motion snapshot/ : new RegExp(mode + ' failed');
    assert.throws(() => f.bridge.finishFrame({presentMotion: mode === 'motion'}), expected);
    assert.throws(() => f.bridge.cancelFrame(), expected);
    await assert.rejects(first.completionPromise, expected);
    assert.equal(f.bridge.getTelemetry().framesSubmitted, 2);
    assert.equal(f.core.freed, 1); assert.ok(f.buffers.every(buffer => buffer.destroyed === 1));
  }
});
