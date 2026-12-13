import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createSeededRandom,
  hashState,
  parseInputScript,
  installDeterministicClock,
  calibrateHarnessOverhead,
} from './deterministic_harness.mjs';

test('PRNG and canonical state hash are strictly deterministic across runs', () => {
  const a = createSeededRandom(42), b = createSeededRandom(42);
  const seqA = Array.from({ length: 16 }, () => a.next());
  const seqB = Array.from({ length: 16 }, () => b.next());
  assert.deepEqual(seqA, seqB);
  assert.equal(a.calls, 16);
  assert.ok(seqA.every(v => v >= 0 && v < 1));
  assert.equal(hashState({ b: 1, a: [2, 3] }), hashState({ a: [2, 3], b: 1 }));
  assert.notEqual(hashState(0), hashState(-0));
  assert.equal(hashState(NaN), hashState(NaN));
});

test('installDeterministicClock isolates app clock from real measurement clock and replays scripted events', () => {
  const received = [];
  const fakeCanvas = {
    dispatchEvent(ev) { received.push({ type: ev.type, clientX: ev.clientX ?? null }); return true; },
  };
  const fakeInput = {
    value: '10',
    dispatchEvent(ev) { received.push({ type: ev.type, value: this.value }); return true; },
  };
  const fakeHost = {
    performance: { now: () => 9999.5 },
    Date: { now: () => 1234567890 },
    Math: { random: () => 0.999 },
    Event: class { constructor(type, init) { this.type = type; Object.assign(this, init); } },
    PointerEvent: class { constructor(type, init) { this.type = type; Object.assign(this, init); } },
    document: { querySelector: sel => sel === 'input#blobs' ? fakeInput : fakeCanvas },
  };
  const script = [
    { frame: 2, type: 'gui-value', selector: 'input#blobs', value: 25 },
    { frame: 1, type: 'pointermove', selector: 'canvas', init: { clientX: 80 } },
  ];

  function runOnce() {
    received.length = 0;
    const h = installDeterministicClock({ host: fakeHost, seed: 777, stepMs: 16, manualRaf: true, script });
    const trace = [];
    const tick = (ts) => {
      trace.push({ ts, perfNow: fakeHost.performance.now(), dateNow: fakeHost.Date.now(), r: fakeHost.Math.random() });
      h.checkpoint({ ts, events: received.length, r: trace.at(-1).r });
      fakeHost.requestAnimationFrame(tick);
    };
    fakeHost.requestAnimationFrame(tick);
    h.stepFrame();
    h.stepFrame();
    h.stepFrame();
    assert.equal(h.measure.now(), 9999.5, 'real wall clock must stay unpatched');
    const jsonl = h.toJsonLines().trim().split('\n').map(l => JSON.parse(l));
    h.restore();
    assert.equal(fakeHost.performance.now(), 9999.5);
    assert.equal(fakeHost.Math.random(), 0.999);
    return { trace, received: [...received], hashes: jsonl.map(r => [r.frame, r.ts_app, r.kind, r.state_hash]) };
  }

  const r1 = runOnce();
  const r2 = runOnce();
  assert.deepEqual(r1, r2);
  assert.deepEqual(r1.received, [
    { type: 'pointermove', clientX: 80 },
    { type: 'input', value: '25' },
    { type: 'change', value: '25' },
  ]);
  assert.equal(r1.trace[0].ts, 16);
  assert.equal(r1.trace[2].ts, 48);
});

test('parseInputScript rejects malformed entries and calibrateHarnessOverhead reports timings', () => {
  assert.throws(() => parseInputScript({}), /array/);
  assert.throws(() => parseInputScript([{ frame: -1, type: 'click' }]), /frame/);
  let acc = 0;
  const cal = calibrateHarnessOverhead(t => { acc += Math.sin(t) + Math.random(); }, { frames: 200 });
  assert.ok(Number.isFinite(acc));
  assert.equal(cal.frames, 200);
  assert.ok(cal.detached_ms >= 0 && cal.attached_ms >= 0);
});

test('manualRaf=false batches same-frame callbacks, honors cancelAnimationFrame, and restore removes absent globals', () => {
  const nativeQueue = new Map();
  let nextNative = 1;
  const events = [];
  const fakeHost = {
    performance: { now: () => 42 },
    Date: { now: () => 5000 },
    Math: { random: () => 0.5 },
    Event: class { constructor(type, init) { this.type = type; Object.assign(this, init); } },
    document: { querySelector: () => ({ dispatchEvent(ev) { events.push(ev.type); } }) },
    requestAnimationFrame(cb) { const id = nextNative++; nativeQueue.set(id, cb); return id; },
    cancelAnimationFrame(id) { nativeQueue.delete(id); },
  };
  const h = installDeterministicClock({
    host: fakeHost, seed: 9, stepMs: 10, manualRaf: false,
    script: [{ frame: 1, type: 'click', selector: 'canvas' }],
  });
  const seen = [];
  fakeHost.requestAnimationFrame(ts => seen.push(['a', ts]));
  const cancelId = fakeHost.requestAnimationFrame(ts => seen.push(['cancelled', ts]));
  fakeHost.requestAnimationFrame(ts => seen.push(['b', ts]));
  assert.equal(nativeQueue.size, 1, 'same-frame callbacks must share one native rAF');
  fakeHost.cancelAnimationFrame(cancelId);
  for (const [id, fn] of [...nativeQueue.entries()]) { nativeQueue.delete(id); fn(999); }
  assert.deepEqual(seen, [['a', 10], ['b', 10]]);
  assert.deepEqual(events, ['click']);
  assert.equal(h.status().frame, 1);

  // Cancelling the sole callback cancels the armed native rAF too.
  const lone = fakeHost.requestAnimationFrame(() => {});
  assert.equal(nativeQueue.size, 1);
  fakeHost.cancelAnimationFrame(lone);
  assert.equal(nativeQueue.size, 0);
  h.restore();

  // Host originally lacking rAF/cAF must not retain mock globals after restore().
  const nodeLikeHost = { Date: { now: () => 100 }, Math: { random: () => 0.25 } };
  const h2 = installDeterministicClock({ host: nodeLikeHost, manualRaf: true });
  assert.equal(h2.measure.now(), 100);
  h2.stepFrame();
  assert.equal(h2.measure.now(), 100, 'fallback measure.now must not read patched Date.now');
  h2.restore();
  assert.equal('requestAnimationFrame' in nodeLikeHost, false);
  assert.equal('cancelAnimationFrame' in nodeLikeHost, false);

  // DataView and undefined normalization hash cleanly.
  const dv = new DataView(new Uint8Array([1, 2, 3]).buffer);
  assert.equal(hashState(dv), hashState(new Uint8Array([1, 2, 3])));
  assert.equal(hashState({ a: 1, b: undefined }), hashState({ a: 1 }));
});
