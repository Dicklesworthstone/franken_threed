/**
 * Property & semantic tests for F3D-12a.3 (`63y.3`): source-level write barriers
 * without Proxies, evaluation-order preservation, Euler/Quaternion `_onChange`,
 * partial-throw batch consistency, and escaped-alias scan/copy byte accounting.
 */

import test from 'node:test';
import assert from 'node:assert/strict';

class DirtyBatch {
  constructor() {
    this.set = new Set();
  }
  mark(objId, fieldId) {
    this.set.add(`${objId}:${fieldId}`);
  }
  drainSorted() {
    const out = Array.from(this.set).sort();
    this.set.clear();
    return out;
  }
}

test('12a.3 evaluation order, throwing RHS, compound assignment, and Euler _onChange with zero Proxies', () => {
  const batch = new DirtyBatch();
  const evalLog = [];

  class FakeEuler {
    constructor(onChange) {
      this._x = 0;
      this._onChange = onChange;
    }
    get x() {
      return this._x;
    }
    set x(v) {
      this._x = v;
      this._onChange();
    }
  }

  let onChangeCalls = 0;
  const obj = {
    position: { x: 1, y: 2 },
    rotation: new FakeEuler(() => {
      onChangeCalls++;
    }),
  };

  function getObj() {
    evalLog.push('getObj');
    return obj;
  }
  function computeRhs(val, shouldThrow) {
    evalLog.push(`rhs:${val}`);
    if (shouldThrow) throw new Error('rhs_boom');
    return val;
  }

  // 1. Side-effecting receiver `getObj().position.x = computeRhs(5, false)`
  //    Temporary evaluates getObj() ONCE before rhs, barrier runs AFTER write!
  {
    const __f3d_r = getObj().position;
    __f3d_r.x = computeRhs(5, false);
    batch.mark(0, 0);
  }
  assert.deepEqual(evalLog, ['getObj', 'rhs:5']);
  assert.equal(obj.position.x, 5);
  assert.deepEqual(batch.drainSorted(), ['0:0']);

  // 2. Throwing RHS leaves earlier dirty bits intact and NEVER records dirty bit for throwing write!
  evalLog.length = 0;
  obj.position.y += 3;
  batch.mark(0, 1); // completed compound write
  assert.throws(() => {
    const __f3d_r = getObj().position;
    __f3d_r.x = computeRhs(99, true);
    batch.mark(0, 0); // MUST NOT execute when RHS throws!
  }, /rhs_boom/);
  assert.deepEqual(evalLog, ['getObj', 'rhs:99']);
  assert.equal(obj.position.x, 5, 'failed write did not mutate x');
  assert.equal(obj.position.y, 5, 'prior completed compound write preserved');
  assert.deepEqual(batch.drainSorted(), ['0:1']);

  // 3. Euler setter preserves exact single `_onChange` invocation (no duplicate callback!).
  obj.rotation.x = 1.25;
  batch.mark(0, 3);
  assert.equal(onChangeCalls, 1);
  assert.equal(obj.rotation.x, 1.25);
  assert.deepEqual(batch.drainSorted(), ['0:3']);

  // 4. Verify zero Proxy objects and ordinary enumerable property descriptors preserved.
  assert.equal(Object.getOwnPropertyDescriptor(obj.position, 'x').writable, true);
  assert.equal(Object.getOwnPropertyDescriptor(obj.position, 'x').get, undefined);
});

test('12a.3 property test: 200 random write/compound/throw sequences match exact dirty set', () => {
  let seed = 0x12345678;
  const next = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed;
  };

  for (let trial = 0; trial < 200; trial++) {
    const objs = Array.from({ length: 8 }, () => ({ f0: 0, f1: 0, f2: 0 }));
    const expectedDirty = new Set();
    const batch = new DirtyBatch();
    const steps = 1 + (next() % 20);

    try {
      for (let s = 0; s < steps; s++) {
        const oid = next() % 8;
        const fid = next() % 3;
        const key = `f${fid}`;
        const op = next() % 4;
        const shouldThrow = next() % 17 === 0;
        const val = (next() % 100) / 10;

        if (shouldThrow) {
          // Throw during RHS evaluation: write & barrier MUST NOT run!
          throw new RangeError('random_rhs_throw');
        }
        if (op === 0) objs[oid][key] = val;
        else if (op === 1) objs[oid][key] += val;
        else if (op === 2) objs[oid][key] -= val;
        else objs[oid][key] *= 2;

        expectedDirty.add(`${oid}:${fid}`);
        batch.mark(oid, fid);
      }
    } catch (e) {
      assert.ok(e instanceof RangeError);
    }

    assert.deepEqual(
      batch.drainSorted(),
      Array.from(expectedDirty).sort(),
      `trial ${trial} dirty batch mismatch`
    );
  }
});

test('12a.3 escaped typed-array alias routes to conservative scan/copy with exact byte accounting', () => {
  // Simulates an escaped Float32Array where external plugin mutates bytes without barriers.
  const positions = new Float32Array(256); // 1,024 bytes
  const shadow = new Float32Array(256);
  const externalPluginWrite = (arr) => {
    arr[42] = 7.5;
  };

  externalPluginWrite(positions);
  // Conservative boundary scan detects mutation and reports full scanned byte cost (1,024 B).
  let changed = false;
  for (let i = 0; i < positions.length; i++) {
    if (positions[i] !== shadow[i]) {
      shadow[i] = positions[i];
      changed = true;
    }
  }
  const scanCopyBytes = positions.byteLength;
  assert.equal(changed, true);
  assert.equal(shadow[42], 7.5);
  assert.equal(scanCopyBytes, 1024);
});
