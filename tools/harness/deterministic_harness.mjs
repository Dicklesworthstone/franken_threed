/**
 * Shared deterministic harness for FrankenThreeD reference and candidate pages
 * (Plan §1.3, §14.5, §16.2–§16.4; Bead F3D-03.1).
 *
 * Patches ONLY application-visible clock/random sources (`performance.now`,
 * `Date.now`, `requestAnimationFrame` timestamps, `Math.random`) while preserving
 * an unpatched wall clock `measure.now()` for throughput measurement.
 * Replays JSON input scripts at logical frame indices through real DOM events.
 */

/** Deterministic Mulberry32 PRNG returning floats in [0, 1). */
export function createSeededRandom(seed = 0x51a7f3d) {
  let state = seed >>> 0;
  let calls = 0;
  function next() {
    calls++;
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  return Object.freeze({
    next,
    get calls() { return calls; },
    get state() { return state; },
  });
}

/** Deterministic FNV-1a 32-bit hex digest over canonical JSON state snapshot. */
export function hashState(value) {
  const text = canonicalJson(value);
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

function canonicalJson(v) {
  if (v === undefined) return 'null';
  if (v === null || typeof v !== 'object') {
    if (typeof v === 'number') {
      if (Number.isNaN(v)) return '"NaN"';
      if (!Number.isFinite(v)) return v > 0 ? '"Infinity"' : '"-Infinity"';
      if (Object.is(v, -0)) return '"-0"';
      return String(v);
    }
    if (typeof v === 'bigint') return JSON.stringify(v.toString() + 'n');
    return JSON.stringify(v);
  }
  if (ArrayBuffer.isView(v)) {
    const view = v instanceof DataView ? new Uint8Array(v.buffer, v.byteOffset, v.byteLength) : v;
    const out = [];
    for (let i = 0; i < view.length; i++) out.push(canonicalJson(view[i]));
    return '[' + out.join(',') + ']';
  }
  if (Array.isArray(v)) return '[' + v.map(canonicalJson).join(',') + ']';
  const keys = Object.keys(v).filter(k => v[k] !== undefined).sort();
  return '{' + keys.map(k => JSON.stringify(k) + ':' + canonicalJson(v[k])).join(',') + '}';
}

/** Validate and normalize a frame-indexed DOM input script. */
export function parseInputScript(raw) {
  const list = typeof raw === 'string' ? JSON.parse(raw) : raw;
  if (!Array.isArray(list)) throw new Error('Input script must be a JSON array');
  const events = list.map((ev, i) => {
    if (!ev || typeof ev !== 'object') throw new Error(`Script entry ${i} must be an object`);
    if (!Number.isSafeInteger(ev.frame) || ev.frame < 0) throw new Error(`Script entry ${i} needs non-negative integer frame`);
    if (typeof ev.type !== 'string' || !ev.type) throw new Error(`Script entry ${i} needs non-empty type`);
    return {
      frame: ev.frame,
      type: ev.type,
      selector: typeof ev.selector === 'string' ? ev.selector : null,
      init: ev.init && typeof ev.init === 'object' ? { ...ev.init } : {},
      value: ev.value,
      order: i,
    };
  });
  events.sort((a, b) => a.frame - b.frame || a.order - b.order);
  return events;
}

/**
 * Install deterministic clock + seeded PRNG on `host` (defaults to globalThis).
 * Returns `{ measure, stepFrame, dispatchFrameEvents, checkpoint, toJsonLines, restore, status }`.
 */
export function installDeterministicClock({
  host = globalThis,
  seed = 1337,
  stepMs = 1000 / 60,
  startEpochMs = 1700000000000,
  manualRaf = false,
  script = [],
} = {}) {
  if (!(stepMs > 0) || !Number.isFinite(stepMs)) throw new Error('stepMs must be positive finite');
  const origDateNow = host.Date.now.bind(host.Date);
  const origPerf = host.performance;
  const origPerfNowDesc = origPerf ? Object.getOwnPropertyDescriptor(origPerf, 'now') : undefined;
  const origPerfNow = origPerf?.now ? origPerf.now.bind(origPerf) : () => origDateNow();
  const origRandom = host.Math.random;
  const origRafDesc = Object.getOwnPropertyDescriptor(host, 'requestAnimationFrame');
  const origCafDesc = Object.getOwnPropertyDescriptor(host, 'cancelAnimationFrame');
  const origRaf = host.requestAnimationFrame?.bind(host) ?? null;
  const origCaf = host.cancelAnimationFrame?.bind(host) ?? null;

  // Unpatched real wall clock strictly isolated from app-visible time.
  const measure = Object.freeze({
    now: () => origPerfNow(),
    epochNow: () => origDateNow(),
  });

  const prng = createSeededRandom(seed);
  const parsedScript = parseInputScript(script);
  let scriptCursor = 0;
  let frame = 0;
  let appMs = 0;
  let nextRafId = 1;
  const pendingRaf = new Map();
  let activeBatch = null;
  let scheduledNativeRafId = null;
  const records = [];
  let restored = false;

  if (origPerf) {
    Object.defineProperty(origPerf, 'now', {
      configurable: true,
      writable: true,
      value: () => appMs,
    });
  }
  host.Date.now = () => Math.floor(startEpochMs + appMs);
  host.Math.random = () => prng.next();

  if (manualRaf || !origRaf) {
    host.requestAnimationFrame = (cb) => {
      const id = nextRafId++;
      pendingRaf.set(id, cb);
      return id;
    };
    host.cancelAnimationFrame = (id) => {
      pendingRaf.delete(id);
      activeBatch?.delete(id);
    };
  } else {
    host.requestAnimationFrame = (cb) => {
      const id = nextRafId++;
      pendingRaf.set(id, cb);
      if (scheduledNativeRafId === null) {
        scheduledNativeRafId = origRaf(() => {
          scheduledNativeRafId = null;
          if (!restored && pendingRaf.size > 0) stepFrame();
        });
      }
      return id;
    };
    host.cancelAnimationFrame = (id) => {
      pendingRaf.delete(id);
      activeBatch?.delete(id);
      if (pendingRaf.size === 0 && scheduledNativeRafId !== null && origCaf) {
        const nativeId = scheduledNativeRafId;
        scheduledNativeRafId = null;
        origCaf(nativeId);
      }
    };
  }

  function dispatchDomEvent(ev) {
    const doc = host.document;
    const target = ev.selector && doc?.querySelector ? doc.querySelector(ev.selector) : (doc?.querySelector?.('canvas') ?? host);
    if (!target) throw new Error(`Input script target not found: ${ev.selector}`);
    if (ev.type === 'gui-value' && 'value' in target) {
      target.value = String(ev.value);
      const EventCtor = host.Event;
      if (EventCtor && typeof target.dispatchEvent === 'function') {
        target.dispatchEvent(new EventCtor('input', { bubbles: true }));
        target.dispatchEvent(new EventCtor('change', { bubbles: true }));
      }
      return;
    }
    const ctorName = ev.type.startsWith('pointer') ? 'PointerEvent'
      : ev.type.startsWith('mouse') || ev.type === 'click' ? 'MouseEvent'
      : ev.type === 'wheel' ? 'WheelEvent'
      : ev.type.startsWith('key') ? 'KeyboardEvent'
      : 'Event';
    const Ctor = host[ctorName] ?? host.Event;
    if (Ctor && typeof target.dispatchEvent === 'function') {
      target.dispatchEvent(new Ctor(ev.type, { bubbles: true, cancelable: true, ...ev.init }));
    }
  }

  function dispatchFrameEvents(targetFrame = frame) {
    const fired = [];
    while (scriptCursor < parsedScript.length && parsedScript[scriptCursor].frame <= targetFrame) {
      const ev = parsedScript[scriptCursor++];
      dispatchDomEvent(ev);
      const row = {
        frame: targetFrame,
        ts_app: appMs,
        ts_wall: measure.now(),
        kind: 'event',
        state_hash: null,
        event: { type: ev.type, selector: ev.selector, ...(ev.value !== undefined ? { value: ev.value } : {}) },
      };
      records.push(row);
      fired.push(row);
    }
    return fired;
  }

  function stepFrame() {
    frame++;
    appMs = frame * stepMs;
    dispatchFrameEvents(frame);
    const batch = new Map(pendingRaf);
    pendingRaf.clear();
    const prevBatch = activeBatch;
    activeBatch = batch;
    let callbacks = 0;
    try {
      for (const [id, cb] of batch) {
        batch.delete(id);
        callbacks++;
        cb(appMs);
      }
    } finally {
      activeBatch = prevBatch;
    }
    return { frame, ts_app: appMs, ts_wall: measure.now(), callbacks };
  }

  function checkpoint(state, label = 'checkpoint') {
    const row = {
      frame,
      ts_app: appMs,
      ts_wall: measure.now(),
      kind: label,
      state_hash: hashState(state),
      state,
      random_calls: prng.calls,
      event: null,
    };
    records.push(row);
    return row;
  }

  function toJsonLines() {
    return records.map(r => JSON.stringify(r)).join('\n') + (records.length ? '\n' : '');
  }

  function restore() {
    if (restored) return;
    restored = true;
    if (scheduledNativeRafId !== null && origCaf) {
      origCaf(scheduledNativeRafId);
      scheduledNativeRafId = null;
    }
    pendingRaf.clear();
    if (origPerf) {
      if (origPerfNowDesc) Object.defineProperty(origPerf, 'now', origPerfNowDesc);
      else delete origPerf.now;
    }
    host.Date.now = origDateNow;
    host.Math.random = origRandom;
    if (origRafDesc) Object.defineProperty(host, 'requestAnimationFrame', origRafDesc);
    else delete host.requestAnimationFrame;
    if (origCafDesc) Object.defineProperty(host, 'cancelAnimationFrame', origCafDesc);
    else delete host.cancelAnimationFrame;
  }

  return {
    measure,
    stepFrame,
    dispatchFrameEvents,
    checkpoint,
    records,
    toJsonLines,
    restore,
    status: () => ({ seed, stepMs, frame, appMs, randomCalls: prng.calls, pendingRaf: pendingRaf.size, restored }),
  };
}

/** Measure matched overhead of running `workFn` with harness attached vs detached. */
export function calibrateHarnessOverhead(workFn, { frames = 500, seed = 1337, stepMs = 1000 / 60 } = {}) {
  const realNow = () => performance.now();
  for (let i = 0; i < 20; i++) workFn(i * stepMs);
  const d0 = realNow();
  for (let i = 0; i < frames; i++) workFn(i * stepMs);
  const detachedMs = realNow() - d0;

  const h = installDeterministicClock({ seed, stepMs, manualRaf: true });
  try {
    const a0 = h.measure.now();
    for (let i = 0; i < frames; i++) {
      globalThis.requestAnimationFrame(workFn);
      h.stepFrame();
    }
    const attachedMs = h.measure.now() - a0;
    return {
      frames,
      detached_ms: +detachedMs.toFixed(4),
      attached_ms: +attachedMs.toFixed(4),
      overhead_ms_total: +(attachedMs - detachedMs).toFixed(4),
      overhead_us_per_frame: +(((attachedMs - detachedMs) * 1000) / frames).toFixed(3),
    };
  } finally {
    h.restore();
  }
}
