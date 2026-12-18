import test from 'node:test';
import assert from 'node:assert/strict';
import {setImmediate as nextTurn} from 'node:timers/promises';
import {completeWebGL2, completeWebGPU, measureCompletedFrames} from './completion_lane.mjs';

test('clock-free canvas checks drain two credits, propagate failures and report no timing', async () => {
  let steps = 0, completions = 0;
  const options = {frames: 3, update: () => { steps++; }, checkOnly: true, trace: true,
    now: () => assert.fail('clock sampled during correctness check')};
  const result = await measureCompletedFrames({...options, complete: async () => { completions++; }});
  assert.deepEqual(result, {completedFrames: 3, maxObservedInFlight: 2});
  assert.equal(steps, 3);
  assert.equal(completions, 4); // Initial drain and one acknowledgement per step.
  await assert.rejects(measureCompletedFrames({...options, complete: async () => {
    if (steps === 5) throw new Error('lost canvas');
  }}), /lost canvas/);
});

test('traces reject absent, out-of-order and out-of-window completion times', async () => {
  for (const times of [[null, 2], [1, NaN], [1, undefined], [-1, 1], [2, 1], [1, 21], [1, Infinity]]) {
    const clock = [0, ...times, 20];
    await assert.rejects(measureCompletedFrames({frames: 1, trace: true, now: () => clock.shift(),
      update() {}, complete() {}}), /Invalid completion timestamps for frame 0/);
  }
});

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

test('trace mode records per-frame submit/ack/credits/api events and caps in-flight work at 2 under delayed acks', async () => {
  const resolvers = [];
  let inFlight = 0, maxInFlight = 0, clock = 100;
  const run = measureCompletedFrames({
    frames: 4,
    trace: true,
    api: 'webgpu',
    now: () => clock,
    update: () => { inFlight++; maxInFlight = Math.max(maxInFlight, inFlight); },
    complete: () => new Promise(resolve => resolvers.push(() => { if (inFlight > 0) inFlight--; resolve(); })),
  });
  // Drain ack
  resolvers.shift()(); await nextTurn();
  assert.equal(inFlight, 2);
  assert.equal(resolvers.length, 2);
  // Delay acks: advance clock without resolving -> third frame MUST stay blocked
  clock = 160; await nextTurn();
  assert.equal(inFlight, 2);
  assert.equal(maxInFlight, 2);
  resolvers.shift()(); await nextTurn();
  clock = 210; resolvers.shift()(); await nextTurn();
  clock = 260; resolvers.shift()(); await nextTurn();
  clock = 310; resolvers.shift()();
  const out = await run;
  assert.equal(out.completedFrames, 4);
  assert.equal(out.maxObservedInFlight, 2);
  assert.equal(out.api, 'webgpu');
  assert.equal(out.events.length, 4);
  for (let i = 0; i < 4; i++) {
    assert.equal(out.events[i].frame, i);
    assert.equal(out.events[i].api, 'webgpu');
    assert.ok(out.events[i].ack_ts >= out.events[i].submit_ts);
    assert.ok(out.events[i].credits >= 1 && out.events[i].credits <= 2);
  }
});

test('completeWebGPU validates device queue and forwards onSubmittedWorkDone result/rejection', async () => {
  await assert.rejects(completeWebGPU(null), /unavailable/);
  let called = 0;
  await completeWebGPU({queue: {onSubmittedWorkDone: async () => { called++; }}});
  assert.equal(called, 1);
  await assert.rejects(completeWebGPU({queue: {onSubmittedWorkDone: async () => { throw new Error('device lost'); }}}), /device lost/);
});
