// Host ABI/plan-reuse tests. The fixture models the documented first-fit page
// contract; these tests do not claim execution of the native Rust allocator.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createRustUniformPageOwner} from './rust_uniform_pages.mjs';

function runtime({runs = true} = {}) {
  const cores = [];
  class Core {
    constructor(alignment, maximum) {
      assert.equal(typeof alignment, 'bigint'); assert.equal(typeof maximum, 'bigint');
      this.alignment = Number(alignment); this.maximum = Number(maximum);
      this.pages = []; this.calls = []; this.freed = 0; this.result = null;
      this.corrupt = null;
      if (!runs) this.allocate_run = undefined;
      cores.push(this);
    }
    add_pages(capacities) {
      this.calls.push(['add_pages', ...capacities]);
      const total = this.pages.reduce((n, page) => n + page.capacity, 0) + capacities.reduce((n, size) => n + size, 0);
      if (capacities.some(size => !Number.isInteger(size) || size < 4 || size % 4) || total > this.maximum)
        throw new Error('invalid page growth');
      this.pages.push(...Array.from(capacities, capacity => ({capacity, cursor: 0})));
    }
    reserve(bytes) {
      if (!Number.isInteger(bytes) || bytes < 4 || bytes % 4) throw new Error('invalid byte length');
      if (bytes > 0xffffffff) return [];
      for (const [index, page] of this.pages.entries()) {
        const offset = Math.ceil(page.cursor / this.alignment) * this.alignment;
        if (offset + bytes <= page.capacity) { page.cursor = offset + bytes; return [index, offset]; }
      }
      return [];
    }
    returned(result) {
      if (this.corrupt) { result = this.corrupt(result); this.corrupt = null; }
      return this.result = Uint32Array.from(result);
    }
    allocate(bytes) { this.calls.push(['allocate', bytes]); return this.returned(this.reserve(bytes)); }
    allocate_run(stride, count) {
      this.calls.push(['allocate_run', stride, count]);
      const slice = this.reserve(stride * count);
      return this.returned(slice.length ? [...slice, stride, count] : slice);
    }
    begin() { this.calls.push(['begin']); for (const page of this.pages) page.cursor = 0; }
    free() { this.calls.push(['free']); assert.equal(this.freed++, 0); }
  }
  return {wasm: {WasmUniformPageAllocator: Core}, cores};
}

function fixture(t, {alignment = 256, capacities = [1024, 1024], maxBytes = 8192, runs = true} = {}) {
  const r = runtime({runs}), owner = createRustUniformPageOwner(r.wasm);
  const allocator = owner.createUniformPageAllocator({alignment, maxBytes});
  allocator.addPages(Uint32Array.from(capacities));
  t.after(() => owner.dispose());
  return {...r, owner, allocator, core: r.cores[0]};
}

const pair = slice => slice === null ? null : [slice.pageIndex, slice.offset];
const allocateAll = (allocator, sizes) => sizes.map(size => pair(allocator.allocate(size)));

test('stable mixed-size submission windows reuse Rust page decisions without ABI calls', t => {
  const f = fixture(t), sizes = [16, 300, 4, 512];
  const expected = [[0, 0], [0, 256], [0, 768], [1, 0]];
  assert.deepEqual(allocateAll(f.allocator, sizes), expected);
  const before = f.owner.getTelemetry(), calls = f.core.calls.length;
  for (let frame = 0; frame < 4; frame++) {
    f.allocator.begin();
    assert.deepEqual(allocateAll(f.allocator, sizes), expected);
  }
  const after = f.owner.getTelemetry();
  assert.equal(f.core.calls.length, calls);
  assert.equal(after.wasmCalls, before.wasmCalls);
  assert.equal(after.planReuses - before.planReuses, 16);
  assert.equal(after.allocations - before.allocations, 16);
  assert.equal(after.allocatedBytes - before.allocatedBytes, 4 * sizes.reduce((a, b) => a + b, 0));
});

test('shorter, empty, extended and changed windows agree with uncached first-fit allocation', t => {
  const f = fixture(t), reference = runtime(), scalar = new reference.wasm.WasmUniformPageAllocator(256n, 8192n);
  scalar.add_pages(Uint32Array.of(1024, 1024));
  for (const sizes of [[16, 300, 4, 512], [16], [], [16, 300, 4, 512],
    [16, 512, 4], [512, 16, 4, 64], [512, 16, 4, 64, 128], [4], [], [4]]) {
    f.allocator.begin(); scalar.begin();
    const expected = sizes.map(size => { const value = scalar.allocate(size); return value.length ? Array.from(value) : null; });
    assert.deepEqual(allocateAll(f.allocator, sizes), expected, JSON.stringify(sizes));
  }
  assert.ok(f.owner.getTelemetry().planRebuilds > 0);
});

test('divergence reconstructs the accepted prefix without moving previously returned slices', t => {
  const f = fixture(t);
  allocateAll(f.allocator, [16, 16, 16]);
  f.allocator.begin();
  const first = f.allocator.allocate(16), calls = f.core.calls.length;
  assert.deepEqual(pair(first), [0, 0]);
  assert.deepEqual(pair(f.allocator.allocate(512)), [0, 256]);
  assert.deepEqual(f.core.calls.slice(calls), [['begin'], ['allocate', 16], ['allocate', 512]]);
  assert.deepEqual(pair(first), [0, 0]);
  assert.deepEqual(pair(f.allocator.allocate(16)), [0, 768]);
  const rebuilt = f.core.calls.length;
  f.allocator.begin(); assert.deepEqual(allocateAll(f.allocator, [16, 512, 16]), [[0, 0], [0, 256], [0, 768]]);
  assert.equal(f.core.calls.length, rebuilt);
});

test('validated page growth during replay preserves prefix offsets and exposes new capacity', t => {
  const f = fixture(t, {capacities: [512]});
  allocateAll(f.allocator, [16, 16]); f.allocator.begin();
  const first = f.allocator.allocate(16);
  f.allocator.addPages(Uint32Array.of(1024));
  assert.deepEqual(pair(f.allocator.allocate(256)), [0, 256]);
  assert.deepEqual(pair(f.allocator.allocate(512)), [1, 0]);
  assert.deepEqual(pair(first), [0, 0]);
  const calls = f.core.calls.length;
  f.allocator.begin(); assert.deepEqual(allocateAll(f.allocator, [16, 256, 512]), [[0, 0], [0, 256], [1, 0]]);
  assert.equal(f.core.calls.length, calls);
});

test('exhaustion consumes no slice and cannot become a cached refusal after growth', t => {
  const f = fixture(t, {capacities: [512]});
  assert.deepEqual(pair(f.allocator.allocate(16)), [0, 0]);
  assert.equal(f.allocator.allocate(512), null);
  assert.deepEqual(pair(f.allocator.allocate(16)), [0, 256]);
  f.allocator.begin(); assert.deepEqual(pair(f.allocator.allocate(16)), [0, 0]);
  assert.equal(f.allocator.allocate(512), null);
  f.allocator.addPages(Uint32Array.of(1024));
  assert.deepEqual(pair(f.allocator.allocate(512)), [1, 0]);
  assert.deepEqual(pair(f.allocator.allocate(16)), [0, 256]);
  f.allocator.begin();
  assert.deepEqual(allocateAll(f.allocator, [16, 512, 16]), [[0, 0], [1, 0], [0, 256]]);
});

test('failed append leaves an existing immutable plan usable', t => {
  const f = fixture(t, {capacities: [512], maxBytes: 1024});
  allocateAll(f.allocator, [16, 16]); f.allocator.begin();
  assert.throws(() => f.allocator.addPages(Uint32Array.of(0)), /invalid page growth/);
  assert.throws(() => f.allocator.addPages(Uint32Array.of(1024)), /invalid page growth/);
  const calls = f.core.calls.length;
  assert.deepEqual(allocateAll(f.allocator, [16, 16]), [[0, 0], [0, 256]]);
  assert.equal(f.core.calls.length, calls);
  assert.equal(f.owner.getTelemetry().pageCount, 1);
});

test('run and scalar reservations share a plan without conflating equal byte lengths', t => {
  const f = fixture(t, {alignment: 64, capacities: [512]});
  function frame(count) {
    return [f.allocator.allocate(20), f.allocator.allocateRun(64, count), f.allocator.allocate(4)];
  }
  const original = frame(3), before = f.core.calls.length;
  f.allocator.begin(); assert.deepEqual(frame(3), original); assert.equal(f.core.calls.length, before);
  f.allocator.begin();
  const changed = frame(4);
  assert.deepEqual(changed.map(pair), [[0, 0], [0, 64], [0, 320]]);
  assert.deepEqual(changed[1], {pageIndex: 0, offset: 64, stride: 64, count: 4});
  f.allocator.begin(); assert.deepEqual(pair(f.allocator.allocate(20)), [0, 0]);
  assert.deepEqual(pair(f.allocator.allocate(256)), [0, 64]);
  assert.deepEqual(pair(f.allocator.allocate(4)), [0, 320]);
  assert.equal(f.owner.getTelemetry().runReservations, 3);
});

test('returned metadata and Wasm result views cannot mutate a later cached slice', t => {
  const f = fixture(t), first = f.allocator.allocate(16);
  if (!Object.isFrozen(first)) { first.offset = 999; first.pageIndex = 999; }
  f.core.result.fill(999);
  f.allocator.begin(); const again = f.allocator.allocate(16);
  assert.deepEqual(pair(again), [0, 0]); assert.notEqual(again, first);
});

test('scalar-only generated packages also replay plans while preserving their optional ABI', t => {
  const f = fixture(t, {runs: false});
  assert.equal(f.allocator.allocateRun, undefined);
  const expected = allocateAll(f.allocator, [16, 300]), calls = f.core.calls.length;
  f.allocator.begin(); assert.deepEqual(allocateAll(f.allocator, [16, 300]), expected);
  assert.equal(f.core.calls.length, calls);
  f.allocator.begin(); assert.deepEqual(pair(f.allocator.allocate(16)), [0, 0]);
  assert.deepEqual(pair(f.allocator.allocate(512)), [0, 256]);
  assert.ok(f.core.calls.every(call => call[0] !== 'allocate_run'));
});

test('each allocator has independent plan state and disposal blocks cached access', t => {
  const f = fixture(t), other = f.owner.createUniformPageAllocator({alignment: 64, maxBytes: 2048});
  other.addPages(Uint32Array.of(512));
  allocateAll(f.allocator, [16, 16]); allocateAll(other, [16, 16]);
  f.allocator.begin(); other.begin();
  assert.deepEqual(allocateAll(f.allocator, [16, 16]), [[0, 0], [0, 256]]);
  assert.deepEqual(allocateAll(other, [16, 16]), [[0, 0], [0, 64]]);
  f.allocator.dispose(); f.allocator.dispose();
  assert.throws(() => f.allocator.begin(), /RUST_CORE_DISPOSED/);
  assert.throws(() => f.allocator.allocate(16), /RUST_CORE_DISPOSED/);
  other.begin(); assert.deepEqual(pair(other.allocate(16)), [0, 0]);
  f.owner.dispose(); f.owner.dispose();
  assert.throws(() => other.allocate(16), /RUST_CORE_DISPOSED/);
  assert.throws(() => other.begin(), /RUST_CORE_DISPOSED/);
  assert.equal(f.core.freed, 1); assert.equal(f.cores[1].freed, 1);
});

test('a changed ABI replay result rejects reconstruction before returning an overlapping tail', t => {
  const f = fixture(t);
  allocateAll(f.allocator, [16, 16]); f.allocator.begin();
  const prefix = f.allocator.allocate(16);
  f.core.corrupt = result => [result[0], result[1] + 256];
  assert.throws(() => f.allocator.allocate(512), /RUST_CORE_WASM_ABI/);
  assert.deepEqual(pair(prefix), [0, 0]);
  assert.throws(() => f.allocator.allocate(16), /RUST_CORE_WASM_ABI/);
});

test('a long same-stride accepted prefix reconstructs through two allocation ABI calls', t => {
  const f = fixture(t, {alignment: 64, capacities: [16384], maxBytes: 32768});
  const prefix = Array(128).fill(16);
  allocateAll(f.allocator, [...prefix, 16]); f.allocator.begin();
  const accepted = allocateAll(f.allocator, prefix), calls = f.core.calls.length;
  const before = f.owner.getTelemetry();
  assert.deepEqual(pair(f.allocator.allocate(64)), [0, 8192]);
  assert.deepEqual(f.core.calls.slice(calls), [
    ['begin'], ['allocate_run', 64, 127], ['allocate', 16], ['allocate', 64],
  ]);
  assert.deepEqual(accepted, prefix.map((_, index) => [0, index * 64]));
  const after = f.owner.getTelemetry();
  assert.equal(after.planBatchReplays - before.planBatchReplays, 1);
  assert.equal(after.allocations - before.allocations, 1);
  assert.equal(after.runReservations, before.runReservations, 'internal restoration is not a caller run reservation');
});

test('bulk prefix restoration respects page boundaries, unequal payloads and tight final tails', t => {
  const capacities = [132, 132, 260], prefix = [4, 60, 4, 12, 52, 4, 4, 56, 4];
  const f = fixture(t, {alignment: 64, capacities, maxBytes: 1024});
  allocateAll(f.allocator, [...prefix, 4]); f.allocator.begin();
  const accepted = allocateAll(f.allocator, prefix), calls = f.core.calls.length;
  const changed = [pair(f.allocator.allocate(64)), pair(f.allocator.allocate(4))];
  const reference = runtime(), scalar = new reference.wasm.WasmUniformPageAllocator(64n, 1024n);
  scalar.add_pages(Uint32Array.from(capacities));
  const expected = [...prefix, 64, 4].map(size => Array.from(scalar.allocate(size)));
  assert.deepEqual([...accepted, ...changed], expected);
  assert.deepEqual(changed, [[2, 192], [2, 256]]);
  const replay = f.core.calls.slice(calls);
  assert.deepEqual(replay.filter(call => call[0] === 'allocate_run'), Array.from({length: 3}, () => ['allocate_run', 64, 2]));
  assert.equal(replay.length, 9, 'one reset, two prefix calls per page, and two changed-tail allocations');
  assert.equal(f.owner.getTelemetry().planBatchReplays, 3);

  // A smaller changed request must still backfill a hole in an earlier page.
  const hole = fixture(t, {alignment: 16, capacities: [36, 128]});
  allocateAll(hole.allocator, [28, 20, 28, 24, 8]); hole.allocator.begin();
  assert.deepEqual(allocateAll(hole.allocator, [28, 20, 28, 24, 4]),
    [[0, 0], [1, 0], [1, 32], [1, 64], [0, 32]]);
  assert.equal(hole.owner.getTelemetry().planBatchReplays, 1);
});

test('an inconsistent bulk descriptor stops reconstruction before its scalar tail or changed request', t => {
  const f = fixture(t, {alignment: 64, capacities: [1024]});
  allocateAll(f.allocator, [16, 16, 16, 16]); f.allocator.begin();
  allocateAll(f.allocator, [16, 16, 16]);
  const calls = f.core.calls.length;
  f.core.corrupt = result => [result[0], result[1], result[2] + 64, result[3]];
  assert.throws(() => f.allocator.allocate(512), /RUST_CORE_WASM_ABI/);
  assert.deepEqual(f.core.calls.slice(calls), [['begin'], ['allocate_run', 64, 2]]);
  assert.equal(f.owner.getTelemetry().planBatchReplays, 0);
  assert.throws(() => f.allocator.allocate(16), /RUST_CORE_WASM_ABI/);
  assert.equal(f.core.calls.length, calls + 2);
});
