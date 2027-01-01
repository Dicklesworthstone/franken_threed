/** GPU timestamps for the retained r186 Inspector. One pair measures one
 * logical call across its actual native passes: the first pass writes start,
 * each subsequent pass replaces end. No clock estimate or timing-only pass.
 * Pending queries and published frames are bounded independently. */
import {scopedGpuOperation, subscribeGpuDeviceLoss, waitForGpuWork} from './gpu_device_loss.mjs';

export class ThreeTimestampError extends Error {
  constructor(code, message) {
    super(`THREE_TIMESTAMP_${code}: ${message}`);
    this.name = 'ThreeTimestampError'; this.code = `THREE_TIMESTAMP_${code}`;
  }
}
const fail = (code, message) => { throw new ThreeTimestampError(code, message); };
const types = ['render', 'compute'];

export function nominalTimestampGridUs() {
  // The negotiated feature does not declare resolution. A browser name
  // alone cannot certify the nominal 100 us Dawn grid for a live sample.
  return /(?:Chrome|Chromium)\//.test(globalThis.navigator?.userAgent) ? 100 : null;
}

// Opt-in, one visual frame at a time. The inspector keeps its own queries and
// logical-call IDs. Readback is requested explicitly, outside frame submission.
export function createVisualPassTimings(device, wasm) {
  const supported = device.features.has('timestamp-query');
  const nominalQuantizationUs = supported ? nominalTimestampGridUs() : null;
  const ring = new wasm.WasmVisualTelemetry(supported, undefined);
  const queries = createThreeTimestampQueries({getDevice: () => device, enabled: () => true, maxQueries: 128});
  let sample = null, disposed = false;
  return Object.freeze({
    get requested() { return sample !== null && !sample.resolving; },
    request(frame) {
      if (disposed || sample || !Number.isSafeInteger(frame) || frame < 0 || frame > 0xffffffff)
        fail('SAMPLE', 'Expected one outstanding visual frame');
      sample = {frame, entries: [], skippedPasses: 0, resolving: false};
    },
    wrap(encoder) {
      if (!sample || sample.resolving || !supported) return encoder;
      const {frame, entries} = sample;
      function timed(descriptor = {}) {
        // Only one query pair is legal per pass. Preserve source Inspector writes.
        if (descriptor.timestampWrites || entries.length >= 64) {
          sample.skippedPasses++;
          return descriptor;
        }
        const uid = `visual:${entries.length}:f${frame}`;
        const timestampWrites = queries.begin('render', uid).writes();
        entries.push({uid, label: descriptor.label ?? 'visual'});
        return {...descriptor, timestampWrites};
      }
      return {
        beginComputePass: descriptor => encoder.beginComputePass(timed(descriptor)),
        beginRenderPass: descriptor => encoder.beginRenderPass(timed(descriptor)),
        copyBufferToBuffer: (...args) => encoder.copyBufferToBuffer(...args),
        finish: (...args) => encoder.finish(...args),
      };
    },
    async resolve() {
      if (disposed || !sample || sample.resolving) fail('SAMPLE', 'No pending visual frame');
      const {frame, entries} = sample;
      sample.resolving = true;
      try {
        await queries.resolve('render');
        if (disposed) fail('DISPOSED', 'Visual telemetry is disposed');
        const passes = entries.map(({uid, label}) => {
          if (!queries.hasTimestampQuery(uid)) fail('VALUE', 'Visual timestamp did not resolve');
          return {label, ns: Math.round(queries.getTimestamp(uid) * 1e6)};
        });
        const total = ring.record(frame, BigUint64Array.from(passes, pass => BigInt(pass.ns)));
        const matchesNominalGrid = nominalQuantizationUs && passes.length
          ? passes.every(p => p.ns % (1000 * nominalQuantizationUs) === 0) : null;
        return {frame, passes, skippedPasses: sample.skippedPasses, nominalQuantizationUs, matchesNominalGrid,
          totalNs: total === undefined ? null : Number(total),
          unavailable: !supported ? 'FeatureNotEnabled' : !passes.length ? 'NoPassExecuted' : null};
      } finally { sample = null; }
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      queries.dispose();
      ring.free();
    },
  });
}

export function createThreeTimestampQueries({getDevice, enabled, signal = null, maxQueries = 2048,
  maxFrames = 512, autoResolve = false, warn = () => {}} = {}) {
  if (typeof getDevice !== 'function' || typeof enabled !== 'function' ||
      !Number.isSafeInteger(maxQueries) || maxQueries < 2 || maxQueries % 2 ||
      !Number.isSafeInteger(maxFrames) || maxFrames < 1) fail('OPTIONS', 'Expected device/tracking accessors and positive query limits');
  const records = new Set(), contexts = new WeakMap();
  const states = new Map(types.map(type => [type, {pending: new Set(), skipped: new Set(), page: null, idle: [],
    frames: [], values: new Map(), last: 0, seen: false, resolving: null}]));
  let terminal = null, readAborted = false, watchedDevice = null, rejectStopped, releaseDeviceLoss = null;
  const stopped = new Promise((_, reject) => { rejectStopped = reject; }); stopped.catch(() => {});
  const live = () => { if (terminal) throw terminal; };
  const stateOf = type => { if (!states.has(type)) fail('TYPE', 'Timestamp type must be render or compute'); return states.get(type); };
  // One Metal sample buffer per logical call can exhaust the device in a
  // handful of frames. Seal only the used range at resolve. Later passes
  // may write unused pairs, but no live index or mapping can be recycled.
  const pageSize = Math.min(maxQueries, 2048);
  function acquire(d, type, state) {
    if (state.page && state.page.next < pageSize) return state.page;
    if (state.idle.length) {
      state.page = state.idle.pop();
    } else {
      let query;
      try {
        const validation = checked(d, () => {
          query = d.createQuerySet({label: `f3d-${type}-timestamp`, type: 'timestamp', count: pageSize});
        });
        state.page = {query, validation, next: 0, owners: 0};
      } catch (error) { query?.destroy(); throw error; }
    }
    return state.page;
  }
  function destroyPage(page) {
    page.query.destroy(); page.resolve?.destroy(); page.read?.destroy();
  }
  function release(record) {
    if (!records.delete(record)) return;
    const {page, state} = record;
    if (--page.owners) return;
    if (state.page === page) state.page = null;
    // Keep room for a second page when the first fills during a read.
    if (terminal || state.idle.length >= 2) destroyPage(page);
    else {
      page.next = 0;
      state.idle.push(page);
    }
  }
  function stop(error) {
    if (terminal) return;
    terminal = error; rejectStopped(error);
    releaseDeviceLoss?.(); releaseDeviceLoss = null;
    for (const record of records) release(record);
    for (const state of states.values()) {
      for (const page of state.idle) destroyPage(page);
      state.idle.length = 0;
      state.interrupted = state.pending.size > 0 || state.resolving !== null;
      state.pending.clear(); state.skipped.clear(); state.frames = []; state.values.clear();
    }
    signal?.removeEventListener('abort', abort);
  }
  const abort = () => stop(signal.reason ?? new ThreeTimestampError('ABORTED', 'Renderer lifetime ended'));
  if (signal?.aborted) abort(); else signal?.addEventListener('abort', abort, {once: true});
  function device() {
    live(); const value = getDevice();
    if (!value?.features?.has('timestamp-query')) return null;
    if (watchedDevice && watchedDevice !== value) fail('DEVICE', 'Timestamp queries cannot migrate between devices');
    if (!watchedDevice) {
      watchedDevice = value;
      if (value.lost?.then) releaseDeviceLoss = subscribeGpuDeviceLoss(value.lost,
        info => stop(new ThreeTimestampError('LOST', info?.message ?? 'WebGPU device lost')), stop);
    }
    return value;
  }
  function checked(d, run) {
    const {checks} = scopedGpuOperation(d, run, invalid => {
      throw new ThreeTimestampError('GPU', invalid.message ?? 'GPU timestamp validation failed');
    }, {throwOnPop:true});
    const validation = Promise.all(checks);
    validation.catch(stop);
    return validation;
  }
  function skip(state, frame) {
    state.skipped.add(frame);
    if (state.skipped.size > maxFrames) state.skipped.delete(state.skipped.values().next().value);
  }
  function rollPool(type, state) {
    // Only submitted passes precede a resolve on the queue. A nested draw
    // must never seal a parent encoder's unfinished pair.
    for (const record of state.pending) if (!record.submitted) return;
    if (!state.resolving) {
      resolve(type).catch(stop);
      live();
      return;
    }
    // As in r186 allocateQueriesForContext, a full pool during a pending
    // read starts a fresh offset table. Retire only the intervening calls,
    // never the snapshot owned by the live mapping.
    for (const record of state.pending) release(record);
    state.pending.clear();
    state.skipped.clear();
  }
  function begin(type, uid, context = null) {
    live(); const state = stateOf(type), match = typeof uid === 'string' && uid.match(/:f(\d+)$/);
    if (!match || !Number.isSafeInteger(Number(match[1]))) fail('UID', 'Timestamp UID must include its captured frame');
    if (context && typeof context === 'object') contexts.set(context, uid);
    if (!enabled()) return null;
    const frame = Number(match[1]); let record = null, cancelled = false;
    return Object.freeze({
      writes() {
        live(); if (cancelled) return undefined;
        const d = device(); if (!d) return undefined;
        let first = false;
        if (!record) {
          if (autoResolve && state.pending.size * 2 >= maxQueries) rollPool(type, state);
          // Inspector owns an independent pool per type. Explicit visual
          // telemetry budgets still cap all outstanding pairs, including maps.
          if ((autoResolve ? state.pending : records).size * 2 >= maxQueries) {
            // Instrumentation must never block a synchronous draw or reuse a
            // query still owned by an outstanding mapping operation. A later
            // resolution marks this call unavailable to the Inspector.
            skip(state, frame); cancelled = true;
            warn('WebGPURenderer: Timestamp query capacity exceeded.'); return undefined;
          }
          let page;
          try { page = acquire(d, type, state); }
          catch (error) { stop(error); throw error; }
          record = {uid, frame, state, page, index: page.next, validation: page.validation};
          page.next += 2; page.owners++;
          records.add(record); state.pending.add(record); state.seen = true;
          first = true;
        } else if (!state.pending.has(record)) fail('STALE', 'Cannot append passes after resolving their timestamp');
        record.submitted = false;
        return {querySet: record.page.query, ...(first ? {beginningOfPassWriteIndex: record.index} : {}), endOfPassWriteIndex: record.index + 1};
      },
      validate(validation) {
        if (record && !cancelled) {
          record.submitted = true;
          record.validation = Promise.all([record.validation, validation]);
          record.validation.catch(stop);
        }
      },
      cancel() {
        cancelled = true;
        // Once sealed the mapping also belongs to other calls. Keep their
        // range alive but exclude this sample from publication.
        if (record) record.cancelled = true;
        if (record && state.pending.delete(record)) { release(record); skip(state, frame); }
      },
    });
  }
  function resolve(type = 'render') {
    live(); const state = stateOf(type);
    if (!enabled() || !device()) return Promise.resolve(undefined);
    if (state.resolving) return state.resolving;
    const batch = [...state.pending], skipped = [...state.skipped];
    if (!batch.length && !skipped.length) return Promise.resolve(state.seen ? state.last : undefined);
    // Pending records are in allocation order. Freeze each span before
    // page.next can advance. state.resolving serializes the copies and
    // mappings for this type, while rendering can keep appending pairs.
    const ranges = new Map();
    for (const {page, index} of batch) {
      if (!ranges.has(page)) ranges.set(page, {first: index, count: page.next - index});
    }
    state.pending.clear(); state.skipped.clear();
    const run = (async () => {
      try {
        const d = device();
        const submitted = checked(d, () => {
          if (!batch.length) return;
          const encoder = d.createCommandEncoder({label: `f3d-${type}-timestamp-readback`});
          for (const [page, {first, count}] of ranges) {
            page.resolve ??= d.createBuffer({label: 'f3d-timestamp-resolve', size: pageSize * 8, usage: 512 | 4});
            page.read ??= d.createBuffer({label: 'f3d-timestamp-readback', size: pageSize * 8, usage: 8 | 1});
            encoder.resolveQuerySet(page.query, first, count, page.resolve, 0);
            encoder.copyBufferToBuffer(page.resolve, 0, page.read, 0, count * 8);
          }
          d.queue.submit([encoder.finish()]);
        });
        await waitForGpuWork(Promise.all([submitted, ...batch.map(record => record.validation),
          ...Array.from(ranges, ([page, {count}]) => page.read.mapAsync(1, 0, count * 8))]), stopped);
        live();
        const values = new Map(), totals = new Map(), frames = new Set(skipped);
        for (const [page, range] of ranges)
          range.times = new BigUint64Array(page.read.getMappedRange(0, range.count * 8));
        for (const record of batch) {
          frames.add(record.frame);
          if (record.cancelled) continue;
          const {first, times} = ranges.get(record.page);
          const index = record.index - first;
          const duration = Number(times[index + 1] - times[index]) / 1e6;
          if (!Number.isFinite(duration) || duration < 0) fail('VALUE', 'GPU returned invalid timestamp ordering');
          values.set(record.uid, (values.get(record.uid) ?? 0) + duration);
          totals.set(record.frame, (totals.get(record.frame) ?? 0) + duration);
        }
        for (const page of ranges.keys()) page.read.unmap();
        state.frames = [...frames].sort((a, b) => a - b).slice(-maxFrames);
        const kept = new Set(state.frames);
        state.values = new Map([...values].filter(([uid]) => kept.has(Number(uid.match(/:f(\d+)$/)[1]))));
        state.last = totals.get(state.frames.at(-1)) ?? 0;
        return state.last;
      } catch (error) {
        // A destroyed device can reject mapAsync before device.lost settles.
        if (!terminal && error?.name === 'AbortError') readAborted = true;
        stop(error); throw error;
      } finally { for (const record of batch) release(record); }
    })();
    state.resolving = run;
    run.finally(() => { if (state.resolving === run) state.resolving = null; }).catch(() => {});
    return run;
  }
  // r186's public query pool returns its previous duration on a failed
  // readback. Never feed that duration to the raw telemetry resolver or
  // attach it to the frame whose mapping was interrupted.
  async function resolveForInspector(type, report) {
    try { return await resolve(type); }
    catch (error) {
      const lost = error instanceof ThreeTimestampError && error.code === 'THREE_TIMESTAMP_LOST';
      if (error !== terminal || (!lost && !readAborted)) throw error;
      const state = stateOf(type);
      if (!state.seen || !enabled()) return undefined;
      if (state.interrupted) {
        state.interrupted = false;
        report('Error resolving queries:', error);
      }
      return state.last;
    }
  }
  return Object.freeze({begin, resolve, resolveForInspector,
    get supported() { return !!getDevice()?.features?.has('timestamp-query'); },
    getTimestampUID: context => contexts.get(context),
    getTimestampFrames: type => stateOf(type).frames,
    hasTimestampQuery: uid => [...states.values()].some(state => state.values.has(uid)),
    getTimestamp(uid) {
      for (const state of states.values()) if (state.values.has(uid)) return state.values.get(uid);
      warn(`TimestampQueryPool: No timestamp available for uid ${uid}.`); return 0;
    },
    get pendingCount() { return records.size; },
    dispose() { stop(new ThreeTimestampError('DISPOSED', 'Timestamp owner is disposed')); },
  });
}
