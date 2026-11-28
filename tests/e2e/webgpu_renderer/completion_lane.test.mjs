import test from 'node:test';
import assert from 'node:assert/strict';
import {setImmediate as nextTurn} from 'node:timers/promises';
import {completeWebGL2, measureCompletedFrames} from './completion_lane.mjs';

test('starts after drain, advances once per credit and stops after both final completions', async () => {
  const fences = [], updates = [], samples = [];
  let clock = 500;
  const result = measureCompletedFrames({frames: 4, update: frame => updates.push(frame),
    complete: () => new Promise(resolve => fences.push(resolve)), now: () => { samples.push(clock); return clock; }});
  assert.deepEqual(updates, []);
  assert.deepEqual(samples, []);
  fences.shift()(); await nextTurn();
  assert.deepEqual(updates, [0, 1]);
  assert.deepEqual(samples, [500]);
  const oldest = fences.shift();
  fences.shift()(); await nextTurn();
  assert.deepEqual(updates, [0, 1]);
  oldest(); await nextTurn();
  assert.deepEqual(updates, [0, 1, 2, 3]);
  fences.shift()(); await nextTurn();
  assert.deepEqual(samples, [500]);
  clock = 700; fences.shift()();
  assert.deepEqual(await result, {completedFrames: 4, elapsedMs: 200, completedFramesPerSecond: 20});
});

test('a rejected credit invalidates the run and invalid counts submit no work', async () => {
  let completions = 0;
  const update = () => {};
  const complete = async () => { if (++completions === 2) throw Error('lost'); };
  await assert.rejects(measureCompletedFrames({frames: 8, update, complete}), /lost/);
  assert.equal(completions, 3);
  for (const frames of [0, 1.2, Infinity, 10001]) {
    await assert.rejects(measureCompletedFrames({frames, update, complete}), RangeError);
  }
  assert.equal(completions, 3);
});

test('GL fences flush once, poll with zero timeout, yield on timeout and clean up every exit', async () => {
  for (const end of ['satisfied', 'signaled', 'failed', 'lost']) {
    const trace = [], fence = {}, statuses = ['timeout', end];
    const gl = {SYNC_GPU_COMMANDS_COMPLETE: 1, TIMEOUT_EXPIRED: 'timeout',
      CONDITION_SATISFIED: 'satisfied', ALREADY_SIGNALED: 'signaled',
      fenceSync(...args) { assert.deepEqual(args, [1, 0]); return fence; },
      flush() { trace.push('flush'); }, isContextLost: () => statuses[0] === 'lost',
      clientWaitSync(...args) { assert.deepEqual(args, [fence, 0, 0]); trace.push('poll'); return statuses.shift(); },
      deleteSync(value) { assert.equal(value, fence); trace.push('delete'); }};
    const result = completeWebGL2(gl, async () => { trace.push('yield'); });
    if (end === 'failed' || end === 'lost') await assert.rejects(result);
    else await result;
    assert.deepEqual(trace, end === 'lost' ? ['flush', 'poll', 'yield', 'delete'] : ['flush', 'poll', 'yield', 'poll', 'delete']);
  }
  await assert.rejects(completeWebGL2({fenceSync: () => null}), /create/);
});
