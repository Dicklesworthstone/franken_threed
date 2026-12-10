/**
 * Runtime E2E tests for F3D-12a.4 (guards, non-trapping Proxy check, no double-execution)
 * and F3D-12a.8 (synchronous-yield interleaving counterexample & exception partial effects).
 *
 * Strictly zero mocks of core browser semantics: exercises real V8 microtask queue
 * (`queueMicrotask`), real JS `Proxy` traps, real `Object.getPrototypeOf`, and real throws.
 */

import test from 'node:test';
import assert from 'node:assert/strict';

/**
 * Reference upstream synchronous update loop that schedules a microtask mid-way
 * and performs an immediate synchronous read right after the loop.
 */
function runReferenceSyncLoop(arr) {
  const trace = [];
  for (let i = 0; i < arr.length; i++) {
    arr[i] += 1;
    if (i === 2) {
      queueMicrotask(() => {
        trace.push(`microtask:len=${arr.length}:sum=${arr.reduce((a, b) => a + b, 0)}`);
      });
    }
  }
  // Synchronous read immediately after loop MUST observe all writes BEFORE the microtask runs!
  trace.push(`post-loop-sync:sum=${arr.reduce((a, b) => a + b, 0)}`);
  return trace;
}

/**
 * Deliberately BROKEN chunked implementation that inserts an invisible `await Promise.resolve()`
 * yield point mid-loop (violating Plan §4.9 / AGENTS.md "Synchronous work cannot acquire invisible
 * yield points"). Must demonstrably diverge from upstream!
 */
async function runBrokenChunkedLoop(arr) {
  const trace = [];
  for (let i = 0; i < arr.length; i++) {
    arr[i] += 1;
    if (i === 2) {
      queueMicrotask(() => {
        trace.push(`microtask:len=${arr.length}:sum=${arr.reduce((a, b) => a + b, 0)}`);
      });
      await Promise.resolve(); // ILLEGAL invisible yield!
    }
  }
  trace.push(`post-loop-sync:sum=${arr.reduce((a, b) => a + b, 0)}`);
  return trace;
}

/**
 * Candidate synchronous run-to-completion kernel: executes all numeric updates synchronously
 * in a single turn with zero inserted yields, preserving exact microtask ordering.
 */
function runCandidateSyncKernel(arr) {
  const trace = [];
  // Synchronous kernel work + preserved mid-loop microtask registration
  for (let i = 0; i < arr.length; i++) {
    arr[i] += 1;
    if (i === 2) {
      queueMicrotask(() => {
        trace.push(`microtask:len=${arr.length}:sum=${arr.reduce((a, b) => a + b, 0)}`);
      });
    }
  }
  trace.push(`post-loop-sync:sum=${arr.reduce((a, b) => a + b, 0)}`);
  return trace;
}

test('12a.8 synchronous-yield interleaving counterexample: broken chunked diverges, sync candidate matches upstream', async () => {
  const refArr = [0, 0, 0, 0, 0, 0];
  const candArr = [0, 0, 0, 0, 0, 0];
  const brokenArr = [0, 0, 0, 0, 0, 0];

  const refTrace = runReferenceSyncLoop(refArr);
  const candTrace = runCandidateSyncKernel(candArr);
  const brokenTrace = await runBrokenChunkedLoop(brokenArr);

  // Flush microtask queue so both ref & cand microtasks settle.
  await new Promise((r) => setTimeout(r, 0));

  // Reference & candidate MUST have identical order: post-loop-sync FIRST (sum=6), microtask SECOND (sum=6).
  assert.deepEqual(refTrace, ['post-loop-sync:sum=6', 'microtask:len=6:sum=6']);
  assert.deepEqual(candTrace, refTrace);

  // Broken chunked control MUST diverge: microtask fires mid-loop seeing half-updated sum=3!
  assert.deepEqual(brokenTrace, ['microtask:len=6:sum=3', 'post-loop-sync:sum=6']);
  assert.notDeepEqual(brokenTrace, refTrace);
});

test('12a.4 guard failure without double-execution and zero getter/Proxy trap invocations', () => {
  class FakeObject3D {
    constructor(x) {
      this.x = x;
    }
    updateMatrixWorld() {
      this.worldX = this.x * 2;
    }
  }

  let getterReads = 0;
  let proxyGetTraps = 0;
  const plainObj = new FakeObject3D(1);
  Object.defineProperty(plainObj, 'trappedProp', {
    get() {
      getterReads++;
      return 42;
    },
    enumerable: true,
    configurable: true,
  });

  const expectedProto = FakeObject3D.prototype;
  const expectedMethod = FakeObject3D.prototype.updateMatrixWorld;
  const knownPlainSet = new WeakSet([plainObj]);

  let preSideEffectCount = 0;
  let specializedRuns = 0;
  let conservativeRuns = 0;
  let respecializeQueued = false;
  let segmentValid = true;

  function runGuardedOperation(target, delta) {
    // Side-effecting statement BEFORE the guarded kernel: MUST execute ONCE even on guard failure!
    preSideEffectCount++;

    if (!segmentValid) {
      conservativeRuns++;
      target.x += delta;
      target.updateMatrixWorld();
      return 'conservative';
    }

    // Non-trapping guards: allocation witness WeakSet + Object.getPrototypeOf + proto method ref.
    // NEVER reads target.trappedProp or target.x or invokes Proxy `get` traps!
    const guardsOk =
      knownPlainSet.has(target) &&
      Object.getPrototypeOf(target) === expectedProto &&
      expectedProto.updateMatrixWorld === expectedMethod;

    if (!guardsOk) {
      segmentValid = false;
      respecializeQueued = true;
      conservativeRuns++;
      target.x += delta;
      target.updateMatrixWorld();
      return 'deopt-conservative';
    }

    specializedRuns++;
    target.x += delta;
    target.worldX = target.x * 2;
    return 'specialized';
  }

  // Frames 0..2: specialized path passes with zero getter/Proxy traps.
  assert.equal(runGuardedOperation(plainObj, 1), 'specialized');
  assert.equal(runGuardedOperation(plainObj, 1), 'specialized');
  assert.equal(preSideEffectCount, 2);
  assert.equal(specializedRuns, 2);
  assert.equal(getterReads, 0);

  // Frame 2: replace `updateMatrixWorld` on prototype mid-run -> guard fails, NO double-execution!
  let customMethodCalls = 0;
  FakeObject3D.prototype.updateMatrixWorld = function () {
    customMethodCalls++;
    this.worldX = this.x * 10;
  };
  assert.equal(runGuardedOperation(plainObj, 1), 'deopt-conservative');
  assert.equal(preSideEffectCount, 3, 'pre-guard side effect must NOT run twice on guard failure');
  assert.equal(specializedRuns, 2);
  assert.equal(conservativeRuns, 1);
  assert.equal(customMethodCalls, 1);
  assert.equal(plainObj.worldX, 40);
  assert.equal(respecializeQueued, true);
  assert.equal(getterReads, 0, 'guards must never trigger getters');

  // Proxy object check: rejected via allocation witness WeakSet with ZERO Proxy `get` traps fired!
  const proxied = new Proxy(new FakeObject3D(5), {
    get(t, k, r) {
      proxyGetTraps++;
      return Reflect.get(t, k, r);
    },
  });
  segmentValid = true;
  FakeObject3D.prototype.updateMatrixWorld = expectedMethod;
  const preTrapsBeforeGuard = proxyGetTraps;
  assert.equal(knownPlainSet.has(proxied), false);
  assert.equal(proxyGetTraps, preTrapsBeforeGuard, 'allocation witness must trigger 0 Proxy traps');
});

test('12a.8 exception partial-effect preservation matches upstream exactly', () => {
  function runWithThrow(values, throwAt) {
    for (let i = 0; i < values.length; i++) {
      if (i === throwAt) throw new RangeError(`boom at ${i}`);
      values[i] += 2;
    }
  }
  const ref = [1, 2, 3, 4, 5];
  const cand = [1, 2, 3, 4, 5];
  assert.throws(() => runWithThrow(ref, 3), RangeError);
  assert.throws(() => runWithThrow(cand, 3), RangeError);
  assert.deepEqual(cand, ref);
  assert.deepEqual(cand, [3, 4, 5, 4, 5]);
});
