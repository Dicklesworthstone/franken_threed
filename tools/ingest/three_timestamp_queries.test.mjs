import assert from 'node:assert/strict';
import test from 'node:test';
import {createThreeTimestampQueries} from './three_timestamp_queries.mjs';

const deferred = () => { let resolve, reject; const promise = new Promise((done, fail) => { resolve = done; reject = fail; }); return {promise, resolve, reject}; };
function fixture(t, options = {}) {
  const lost = deferred(), queries = [], buffers = [], scopes = [];
  const d = {features: new Set(['timestamp-query']), lost: lost.promise, scopes,
    pushErrorScope(type) { scopes.push(type); }, popErrorScope() { assert.ok(scopes.pop()); return Promise.resolve(d.invalid ?? null); },
    createQuerySet(descriptor) {
      const query = {...descriptor, values: Array.from({length: descriptor.count}, (_, i) => i % 2 ? 1750000n : 1000000n),
        destroy() {assert.ok(!this.destroyed); this.destroyed = true;}};
      queries.push(query); return query;
    },
    createBuffer(descriptor) {
      const buffer = {...descriptor, data: new ArrayBuffer(descriptor.size),
        async mapAsync(_mode, offset, size) { this.mapped = [offset, size]; if (d.map) await d.map; },
        getMappedRange(offset, size) {
          assert.deepEqual([offset, size], this.mapped);
          return this.data.slice(offset, offset + size);
        },
        unmap() {this.unmapped = true;}, destroy() {this.destroyed = true;}};
      buffers.push(buffer); return buffer;
    },
    createCommandEncoder() { return {
      resolveQuerySet(query, start, count, buffer, offset) {new BigUint64Array(buffer.data, offset, count).set(query.values.slice(start, start + count));},
      copyBufferToBuffer(source, from, target, to, size) {new Uint8Array(target.data, to, size).set(new Uint8Array(source.data, from, size));},
      finish() { return {}; },
    }; },
    queue: {submit() {}},
  };
  const owner = createThreeTimestampQueries({getDevice: () => d, enabled: () => true, ...options});
  t.after(() => owner.dispose());
  return {owner, d, queries, buffers, lost};
}

for (const stage of ['push', 'pop']) test('timestamp allocation restores a borrowed scope on failed ' + stage, t => {
  const {d, queries, owner} = fixture(t);
  const error = Error(stage), push = d.pushErrorScope, pop = d.popErrorScope;
  push('internal');
  if (stage === 'push') d.pushErrorScope = kind => {
    if (kind === 'validation') throw error;
    push(kind);
  };
  else d.popErrorScope = () => {
    const pending = pop();
    if (d.scopes.length === 2) throw error;
    return pending;
  };
  assert.throws(() => owner.begin('render', 'r:1:f5').writes(), e => e === error);
  assert.deepEqual(d.scopes, ['internal']);
  assert.equal(owner.pendingCount, 0);
  assert.deepEqual(queries.map(q => q.destroyed), stage === 'push' ? [] : [true]);
});

test('one logical call writes start once, preserves its last pass end and publishes milliseconds', async t => {
  const f = fixture(t), context = {}, token = f.owner.begin('render', 'r:1:f5', context);
  const first = token.writes(), last = token.writes();
  assert.equal(first.querySet, last.querySet);
  assert.deepEqual([first.beginningOfPassWriteIndex, last.beginningOfPassWriteIndex, last.endOfPassWriteIndex], [0, undefined, 1]);
  assert.equal(f.owner.getTimestampUID(context), 'r:1:f5');
  assert.equal(f.owner.hasTimestampQuery('r:1:f5'), false);
  assert.equal(await f.owner.resolve(), .75);
  assert.equal(f.owner.getTimestamp('r:1:f5'), .75);
  assert.deepEqual(f.owner.getTimestampFrames('render'), [5]);
  assert.equal(f.owner.pendingCount, 0);
  f.owner.dispose();
  assert.ok(f.queries.every(query => query.destroyed)); assert.ok(f.buffers.every(buffer => buffer.destroyed && (!(buffer.usage & 1) || buffer.unmapped)));
});

test('compute calls share a mapped range, retain distinct end indices and skip cancelled slots across reuse', async t => {
  const f = fixture(t);
  for (let frame = 0; frame < 20; frame++) {
    const a = f.owner.begin('compute', `a:f${frame}`), b = f.owner.begin('compute', `b:f${frame}`);
    const first = a.writes(), cancelled = f.owner.begin('compute', `unused:f${frame}`);
    cancelled.writes();
    const last = b.writes();
    assert.equal(first.querySet, last.querySet);
    assert.deepEqual([first.beginningOfPassWriteIndex, last.beginningOfPassWriteIndex, b.writes().endOfPassWriteIndex], [0, 4, 5]);
    cancelled.cancel();
    first.querySet.values[5] = BigInt(frame + 2) * 1000000n;
    assert.equal(await f.owner.resolve('compute'), frame + 1.75);
    assert.equal(f.owner.getTimestamp(`a:f${frame}`), .75);
    assert.equal(f.owner.getTimestamp(`b:f${frame}`), frame + 1);
    assert.equal(f.owner.hasTimestampQuery(`unused:f${frame}`), false);
    assert.throws(() => a.writes(), /STALE/);
  }
  assert.equal(f.queries.length, 1);
  assert.equal(f.buffers.length, 2);
  f.owner.dispose();
  assert.ok([...f.queries, ...f.buffers].every(resource => resource.destroyed));
});

test('cancelling during readback preserves the remaining calls in the same mapping', async t => {
  const f = fixture(t), gate = deferred(); f.d.map = gate.promise;
  const cancelled = f.owner.begin('compute', 'a:f1');
  cancelled.writes();
  f.owner.begin('compute', 'b:f1').writes();
  const pending = f.owner.resolve('compute');
  cancelled.cancel();
  gate.resolve();
  assert.equal(await pending, .75);
  assert.equal(f.owner.hasTimestampQuery('a:f1'), false);
  assert.equal(f.owner.getTimestamp('b:f1'), .75);
  assert.equal(f.owner.pendingCount, 0);
});

test('failed readback retires both the sealed range and later pending calls', async t => {
  const f = fixture(t), gate = deferred(); f.d.map = gate.promise;
  const first = f.owner.begin('compute', 'a:f0').writes();
  const pending = f.owner.resolve('compute');
  const second = f.owner.begin('compute', 'b:f1').writes();
  assert.equal(first.querySet, second.querySet);
  assert.ok(second.beginningOfPassWriteIndex > first.endOfPassWriteIndex);
  gate.reject(new Error('map failed'));
  await assert.rejects(pending, /map failed/);
  assert.equal(f.owner.pendingCount, 0);
  assert.ok([...f.queries, ...f.buffers].every(resource => resource.destroyed));
  assert.deepEqual(f.owner.getTimestampFrames('compute'), []);
});

test('overlapping frames use disjoint slots and never overwrite a live readback', async t => {
  const f = fixture(t);
  for (let frame = 0; frame < 12; frame += 2) {
    const gate = deferred(); f.d.map = gate.promise;
    const a = f.owner.begin('render', `r:f${frame}`).writes();
    a.querySet.values[a.endOfPassWriteIndex] = 2500000n;
    const pending = f.owner.resolve();
    const b = f.owner.begin('render', `r:f${frame + 1}`).writes();
    assert.equal(a.querySet, b.querySet);
    assert.ok(b.beginningOfPassWriteIndex > a.endOfPassWriteIndex);
    b.querySet.values[b.endOfPassWriteIndex] = 3750000n;
    assert.equal(f.owner.resolve(), pending);
    gate.resolve();
    assert.equal(await pending, 1.5);
    assert.equal(f.owner.hasTimestampQuery(`r:f${frame + 1}`), false);
    assert.equal(await f.owner.resolve(), 2.75);
  }
  assert.equal(f.queries.length, 1);
  assert.equal(f.buffers.length, 2);
  f.owner.dispose();
  assert.ok([...f.queries, ...f.buffers].every(resource => resource.destroyed));
});

test('a live tail can span a full page and a fresh page after cancellation', async t => {
  const f = fixture(t, {maxQueries: 6}), gate = deferred();
  f.d.map = gate.promise;
  const first = f.owner.begin('render', 'a:f1').writes();
  const pending = f.owner.resolve();
  const cancelled = f.owner.begin('render', 'b:f2');
  cancelled.writes(); cancelled.cancel();
  const tail = f.owner.begin('render', 'c:f2').writes();
  const next = f.owner.begin('render', 'd:f2').writes();
  assert.equal(tail.querySet, first.querySet);
  assert.equal(tail.beginningOfPassWriteIndex, 4);
  assert.notEqual(next.querySet, tail.querySet);
  assert.equal(f.owner.begin('render', 'e:f2').writes(), undefined);
  tail.querySet.values[5] = 4000000n;
  next.querySet.values[1] = 6000000n;
  gate.resolve();
  assert.equal(await pending, .75);
  assert.equal(await f.owner.resolve(), 8);
  assert.equal(f.owner.getTimestamp('c:f2'), 3);
  assert.equal(f.owner.getTimestamp('d:f2'), 5);
  assert.equal(f.owner.hasTimestampQuery('b:f2'), false);
  assert.equal(f.owner.pendingCount, 0);
});

test('render and compute snapshots remain independent while later calls continue during mapping', async t => {
  const f = fixture(t), gate = deferred(); f.d.map = gate.promise;
  f.owner.begin('render', 'r:1:f1').writes(); f.owner.begin('compute', 'c:1:f1').writes();
  const first = f.owner.resolve('render');
  f.owner.begin('render', 'r:2:f2').writes();
  assert.equal(f.owner.resolve('render'), first);
  gate.resolve(); await first;
  assert.deepEqual(f.owner.getTimestampFrames('render'), [1]);
  assert.equal(f.owner.hasTimestampQuery('r:2:f2'), false);
  assert.equal(await f.owner.resolve('compute'), .75);
  assert.deepEqual(f.owner.getTimestampFrames('compute'), [1]);
  assert.equal(await f.owner.resolve('render'), .75);
  assert.deepEqual(f.owner.getTimestampFrames('render'), [2]);
  assert.equal(f.owner.hasTimestampQuery('r:1:f1'), false);
});

test('Inspector rolls full per-type pools while the first map is still live', async t => {
  const warnings = [], gate = deferred();
  const f = fixture(t, {maxQueries: 4, autoResolve: true, warn: message => warnings.push(message)});
  f.d.map = gate.promise;
  function submit(type, id) {
    const token = f.owner.begin(type, `${type}:${id}:f1`);
    const writes = token.writes();
    assert.ok(writes);
    token.validate(Promise.resolve());
    return writes.querySet;
  }
  const first = submit('render', 1);
  submit('render', 2);
  const compute = submit('compute', 1);
  assert.equal(f.buffers.length, 0);
  const tail = submit('render', 3);
  assert.notEqual(first, tail);
  assert.equal(f.buffers.length, 2);
  const reading = f.owner.resolve('render');
  // r186 resets the intermediate offsets when a second full pool cannot
  // be mapped yet. Only the sealed snapshot and newest tail are visible.
  for (let i = 4; i <= 15; i++) assert.equal(submit('render', i), tail);
  assert.equal(f.queries.length, 3);
  assert.equal(f.owner.pendingCount, 4);
  assert.equal(submit('compute', 2), compute);
  assert.notEqual(submit('compute', 3), compute);
  const computing = f.owner.resolve('compute');
  assert.equal(f.owner.hasTimestampQuery('render:1:f1'), false);
  gate.resolve();
  assert.equal(await reading, 1.5);
  assert.equal(await computing, 1.5);
  assert.equal(f.owner.hasTimestampQuery('render:1:f1'), true);
  assert.equal(f.owner.hasTimestampQuery('render:15:f1'), false);
  assert.equal(await f.owner.resolve('render'), .75);
  assert.equal(f.owner.hasTimestampQuery('render:14:f1'), false);
  assert.equal(f.owner.hasTimestampQuery('render:15:f1'), true);
  assert.equal(await f.owner.resolve('compute'), .75);
  assert.equal(f.owner.pendingCount, 0);
  assert.deepEqual(warnings, []);
});

test('Inspector never auto-resolves a pair still being encoded', async t => {
  const f = fixture(t, {maxQueries: 2, autoResolve: true});
  const first = f.owner.begin('render', 'a:f1');
  first.writes();
  assert.equal(f.owner.begin('render', 'b:f1').writes(), undefined);
  assert.equal(f.buffers.length, 0);
  assert.equal(first.writes().endOfPassWriteIndex, 1);
  first.validate(Promise.resolve());
  assert.ok(f.owner.begin('render', 'c:f1').writes());
  assert.equal(await f.owner.resolve(), .75);
  assert.equal(f.owner.hasTimestampQuery('a:f1'), true);
});

test('capacity exhaustion preserves draws and reports unavailable calls without overwriting live queries', async t => {
  const f = fixture(t, {maxQueries: 2, maxFrames: 2});
  const first = f.owner.begin('render', 'r:1:f1'); first.writes();
  for (let frame = 2; frame <= 4; frame++) assert.equal(f.owner.begin('render', `r:1:f${frame}`).writes(), undefined);
  assert.equal(f.queries.length, 1); assert.equal(f.owner.pendingCount, 1);
  assert.equal(await f.owner.resolve(), 0);
  assert.deepEqual(f.owner.getTimestampFrames('render'), [3, 4]);
  assert.equal(f.owner.hasTimestampQuery('r:1:f4'), false);
  f.owner.begin('compute', 'c:1:f5').writes();
  assert.equal(await f.owner.resolve('compute'), .75);
});

test('query validation and device loss reject maps and release every native allocation', async t => {
  {
    const f = fixture(t); f.d.invalid = {message: 'invalid timestamp query'};
    f.owner.begin('render', 'r:1:f1').writes();
    await assert.rejects(f.owner.resolve(), /invalid timestamp query/);
    assert.equal(f.owner.pendingCount, 0); assert.ok(f.queries.every(query => query.destroyed));
  }
  {
    const f = fixture(t); f.d.map = new Promise(() => {});
    f.owner.begin('compute', 'c:1:f2').writes();
    const pending = f.owner.resolve('compute'); pending.catch(() => {});
    f.lost.resolve({message: 'GPU removed'});
    await assert.rejects(pending, /GPU removed/);
    assert.equal(f.owner.pendingCount, 0); assert.ok(f.buffers.every(buffer => buffer.destroyed));
  }
});

test('delayed validation of a measured pass must succeed before timestamps become available', async t => {
  const f = fixture(t), validation = deferred(), token = f.owner.begin('compute', 'c:1:f2');
  token.writes(); token.validate(validation.promise);
  const pending = f.owner.resolve('compute'); pending.catch(() => {});
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(f.owner.hasTimestampQuery('c:1:f2'), false);
  validation.reject(Error('invalid measured dispatch'));
  await assert.rejects(pending, /invalid measured dispatch/);
  assert.equal(f.owner.pendingCount, 0);
  assert.ok(f.queries.every(query => query.destroyed));
});

for (const phase of ['query', 'resolve']) for (const scope of ['validation', 'out-of-memory']) {
  test(`${phase} timestamp ${scope} failure rejects pending mapping without waiting for a sibling scope`, async t => {
    const f = fixture(t), sibling = deferred(), mapping = deferred();
    f.d.map = mapping.promise;
    const originalPop = f.d.popErrorScope;
    let failed = false;
    f.d.popErrorScope = () => {
      const active = f.d.scopes.at(-1);
      const result = originalPop();
      if (phase === 'query' ? f.buffers.length === 0 : f.buffers.length > 0) {
        if (active === scope) { failed = true; return Promise.resolve({message: 'invalid timestamp work'}); }
        return sibling.promise;
      }
      return result;
    };
    f.owner.begin('render', 'r:1:f1').writes();
    const result = f.owner.resolve();
    const outcome = await Promise.race([
      result.then(() => null, error => error),
      new Promise(resolve => setImmediate(() => resolve(null))),
    ]);
    assert.equal(failed, true);
    assert.match(outcome?.message ?? '', /invalid timestamp work/);
    assert.equal(f.owner.pendingCount, 0);
    assert.equal(f.owner.hasTimestampQuery('r:1:f1'), false);
    assert.deepEqual(f.owner.getTimestampFrames('render'), []);
    assert.ok(f.queries.every(query => query.destroyed));
    assert.ok(f.buffers.every(buffer => buffer.destroyed && !buffer.unmapped));
    sibling.reject(new Error('late scope failure')); mapping.resolve();
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(f.owner.hasTimestampQuery('r:1:f1'), false);
    assert.throws(() => f.owner.begin('render', 'r:2:f2'), /invalid timestamp work/);
  });
}
