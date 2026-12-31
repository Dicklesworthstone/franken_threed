/** Native render-target inputs for the r186 TSL graphics and compute routes.
 * Capture target generation and sampler state now; observe GPU contents at the
 * renderer FIFO slot. Never snapshot GPU pixels, flip UVs, allocate source IDs,
 * or own/destroy the renderer's target storage. All native views are borrowed
 * through submission, including every source in a multi-target dispatch.
 */
import {scopedGpuOperation, subscribeGpuDeviceLoss, waitForGpuWork} from './gpu_device_loss.mjs';

export class ThreeComputeTargetError extends Error {
  constructor(code, message) {
    super(`THREE_COMPUTE_TARGET_${code}: ${message}`);
    this.name = 'ThreeComputeTargetError'; this.code = `THREE_COMPUTE_TARGET_${code}`;
  }
}
const fail = (code, message) => { throw new ThreeComputeTargetError(code, message); };
const positive = n => Number.isSafeInteger(n) && n > 0;
const samplerFields = ['addressModeU', 'addressModeV', 'addressModeW', 'magFilter', 'minFilter',
  'mipmapFilter', 'lodMinClamp', 'lodMaxClamp', 'compare', 'maxAnisotropy'];

function sameBinding(a, b) {
  const x = a.source, y = b.source;
  return a.sampler === b.sampler && x.entry === y.entry && x.device === y.device &&
    x.depth === y.depth && x.colorIndex === y.colorIndex && x.viewDimension === y.viewDimension &&
    x.sampleType === y.sampleType && x.sampleData.samples === y.sampleData.samples &&
    x.sampleData.primarySamples === y.sampleData.primarySamples && x.sampleData.isMSAA === y.sampleData.isMSAA &&
    samplerFields.every(key => x.sampler[key] === y.sampler[key]);
}

export function createThreeComputeTargets({targets, device, signal = null,
  maxBindings = 4096, maxSamplers = 256, maxPending = 1024} = {}) {
  if (!targets || !['captureNativeTexture', 'validateNativeTextures', 'withNativeTextures', 'assertCurrent'].every(key => typeof targets[key] === 'function') ||
      !device?.queue || ![maxBindings, maxSamplers, maxPending].every(positive))
    fail('OPTIONS', 'Expected the renderer target owner, GPUDevice and positive resource limits');
  const records = new Set(), leases = new WeakSet(), shared = new WeakMap();
  const samplers = new Map(), views = new WeakMap(), pending = new Set();
  let leased = new WeakMap();
  const validations = new Set();
  let terminal = null, disposed = false, active = null, rejectStop, releaseDeviceLoss = null;
  const stopped = new Promise((_, reject) => { rejectStop = reject; }); stopped.catch(() => {});
  function stop(error) {
    if (terminal) return;
    // Preserve driver/producer errors from other realms, including DOMException.
    terminal = error && (typeof error === 'object' || typeof error === 'function')
      ? error : new ThreeComputeTargetError('ABORTED', String(error ?? 'Renderer lifetime ended'));
    releaseDeviceLoss?.(); releaseDeviceLoss = null;
    for (const record of records) { record.peers?.delete(record); record.releaseGeneration?.(); }
    leased = new WeakMap();
    records.clear(); samplers.clear(); rejectStop(terminal);
    signal?.removeEventListener('abort', onAbort);
  }
  const onAbort = () => stop(signal.reason);
  if (signal?.aborted) onAbort(); else signal?.addEventListener('abort', onAbort, {once: true});
  if (!terminal && device.lost?.then) releaseDeviceLoss = subscribeGpuDeviceLoss(device.lost,
    info => stop(new ThreeComputeTargetError('LOST', info?.message ?? 'WebGPU device lost')), stop);
  const live = () => {
    if (disposed) fail('DISPOSED', 'Compute target inputs are disposed');
    if (terminal) throw terminal;
    if (signal?.aborted) throw signal.reason ?? new ThreeComputeTargetError('ABORTED', 'Renderer lifetime ended');
  };
  function watch(promise, validation = false) {
    const task = Promise.resolve(promise).catch(error => { stop(error); throw error; });
    pending.add(task);
    if (validation) validations.add(task);
    task.finally(() => { pending.delete(task); validations.delete(task); }).catch(() => {});
  }
  function describe(binding, capture = true) {
    live();
    if (!binding?.isSampler && !binding?.isSampledTexture) fail('BINDING', 'Expected a texture or sampler binding');
    if (binding.store) fail('ACCESS', 'Render-target inputs are read-only; use StorageTexture for compute writes');
    const inspect = !capture && typeof targets.describeNativeTexture === 'function'
      ? targets.describeNativeTexture : targets.captureNativeTexture;
    const source = inspect.call(targets, binding.texture, {comparison: binding.comparison === true});
    if (source.device !== device) fail('DEVICE', 'Compute and render targets must use the same GPUDevice');
    const sampler = binding.isSampler && !binding.isSampledTexture;
    const layout = sampler ? {sampler: {type: source.sampler.compare !== undefined ? 'comparison'
      : source.sampleType === 'depth' || source.sampleType === 'unfilterable-float' ? 'non-filtering' : 'filtering'}}
      : {texture: {sampleType: source.sampleType, viewDimension: source.viewDimension,
        multisampled: source.sampleData.primarySamples > 1}};
    return {source, sampler, layout};
  }
  function validate(snapshot, previous = null) {
    live();
    const record = leased.get(snapshot);
    if (!record) fail('STALE', 'Compute target binding was released or belongs to another owner');
    if (!previous || previous !== record.source.entry) targets.assertCurrent(record.source.entry);
    if (record.source.device !== device || record.source.entry.session && record.source.entry.session.device !== device)
      fail('DEVICE', 'The captured target belongs to another GPUDevice');
    return record;
  }
  function validateDispatch(snapshots) {
    // A sampler, view and subsequent draws often use the same generation.
    // Check every lease. Never carry the shape check across a borrow or run().
    let previous;
    for (const snapshot of snapshots) previous = validate(snapshot, previous).source.entry;
  }
  function lease(record) {
    const snapshot = Object.freeze({});
    record.refs++; leases.add(snapshot); leased.set(snapshot, record); return snapshot;
  }
  function install(record, peers) {
    record.refs = 0; record.peers = peers;
    record.releaseGeneration = targets.retainGeneration?.(record.source.entry);
    records.add(record); peers?.add(record); return lease(record);
  }
  function native(run) {
    try { return run(); } catch (error) { stop(error); throw error; }
  }
  function checked(run) {
    // A callback exception is local to this borrow. Still watch its device
    // reports, and only stop the owner on a native operation or scope failure.
    let failure;
    const {checks} = native(() => scopedGpuOperation(device, () => {
      try { run(); } catch (error) { failure = {error}; }
    }, error => fail('GPU', error.message ?? 'Native compute target binding failed'), {throwOnPop: true}));
    watch(Promise.all(checks), true);
    if (failure) throw failure.error;
  }
  return {
    owns(snapshot) { return leases.has(snapshot); },
    isDetachedColorTexture(texture) { live(); return targets.isDetachedColorTexture?.(texture) === true; },
    layoutOf(binding) { return describe(binding, false).layout; },
    sampleData(texture) { return describe({texture, isSampledTexture: true}, false).source.sampleData; },
    captureBinding(binding, {sharedBinding = false} = {}) {
      if (active) fail('REENTRY', 'Cannot capture target inputs during a borrowed dispatch');
      const record = describe(binding);
      // The graphics/compute texture owner may retain the same immutable binding for many draws.
      // Each use still has its own opaque lifetime; raw independent acquisitions keep their slot.
      let peers;
      if (sharedBinding) {
        peers = shared.get(record.source.texture);
        if (peers) for (const peer of peers) if (sameBinding(peer, record)) return lease(peer);
      }
      if (records.size >= maxBindings) fail('BUDGET', 'Queued render-target bindings exceed maxBindings');
      if (sharedBinding && !peers) { peers = new Set(); shared.set(record.source.texture, peers); }
      return install(record, peers);
    },
    captureCopy(texture) {
      live();
      if (active) fail('REENTRY', 'Cannot capture a depth copy during a borrowed dispatch');
      const source = targets.captureNativeTexture(texture, {sampled: false});
      if (!source.depth) fail('SOURCE', 'Raw depth copies require a target depth texture');
      if (source.device !== device) fail('DEVICE', 'Depth copies must use the renderer device');
      if (records.size >= maxBindings) fail('BUDGET', 'Queued target copies exceed maxBindings');
      return install({source, copy: true, sampler: false, layout: null});
    },
    copyShape(snapshot) {
      const record = validate(snapshot), {source} = record;
      if (!record.copy) fail('BINDING', 'Expected a captured raw depth copy');
      const shape = source.entry.shape;
      return Object.freeze({width: shape.width, height: shape.height, depth: shape.depthLayers ?? 1,
        mipLevelCount: 1, format: shape.depthFormat, sampleCount: source.sampleData.primarySamples,
        viewDimension: source.viewDimension});
    },
    copySignal(snapshot) { return validate(snapshot).source.entry.lifetime?.signal ?? null; },
    nativeTexture(snapshot) {
      const {source} = validate(snapshot);
      if (!active?.tokens.has(snapshot)) fail('BORROW', 'Borrow target depth inside its submitted dispatch');
      const texture = active.textures.get(source.entry)?.get(source.texture);
      if (!texture) fail('BORROW', 'The captured native depth image has not been borrowed');
      return texture;
    },
    layout(snapshot) { return validate(snapshot).layout; },
    validateDispatch,
    // Large synchronous bakes can fill the completion budget while their
    // captured draws drain. Wait outside the borrow, only when the next
    // dispatch's validation and distinct producers would exceed the limit.
    preparation(snapshots) {
      if (!pending.size || pending.size + snapshots.length + 1 <= maxPending) return null;
      const owners = new Set();
      for (const snapshot of snapshots) {
        const entry = leased.get(snapshot)?.source.entry;
        if (entry) owners.add(entry.historyGroup ?? entry);
      }
      return owners.size && pending.size + owners.size + 1 > maxPending ? this.whenIdle() : null;
    },
    withDispatch(snapshots, run, targetRead) {
      live();
      if (typeof run !== 'function') fail('CALLBACK', 'Expected a synchronous submitted-use callback');
      if (active) fail('REENTRY', 'Cannot reenter a borrowed compute dispatch');
      if (!snapshots.length) return run();
      const sources = new Map();
      let previous;
      for (const snapshot of snapshots) {
        const {source} = validate(snapshot, previous);
        previous = source.entry;
        const owner = source.entry.historyGroup ?? source.entry;
        let group = sources.get(owner);
        if (!group) sources.set(owner, group = new Map());
        group.set(source.texture, source);
      }
      if (pending.size + sources.size + 1 > maxPending) fail('BUDGET', 'Too many target submissions are awaiting completion');
      // Hold each native owner once, even when the kernel uses several texture
      // and sampler bindings for the same source. No borrow crosses an await.
      const list = [...sources.values()].map(group => [...group.values()]), borrowed = new Map();
      targets.validateNativeTextures(list.flat());
      active = {tokens: new Set(snapshots), textures: new Map()};
      const visit = i => {
        if (i === list.length) {
          validateDispatch(snapshots);
          const result = run();
          if (result?.then) {
            Promise.resolve(result).catch(() => {});
            fail('ASYNC_USE', 'Submit compute work before returning from the native target borrow');
          }
          return;
        }
        const group = list[i], source = group[0];
        targets.withNativeTextures(group, textures => {
          borrowed.set(source.entry, source.entry.storage);
          for (const member of group) active.textures.set(member.entry, textures);
          visit(i + 1);
        }, targetRead);
      };
      const previousFence = targetRead?.fence;
      let drawFence;
      try {
        checked(() => visit(0));
        if (targetRead?.fence !== previousFence && targetRead.fence?.device === device)
          drawFence = targetRead.fence;
      } finally {
        active = null;
        // Every native borrow has unwound. Producers share this dispatch's
        // queue position, but each owns its validation and retirement checks.
        let done;
        const fence = drawFence ?? (borrowed.size > 1
          ? {device, get done() { return (done ??= device.queue.onSubmittedWorkDone()); }}
          : undefined);
        for (const [entry, storage] of borrowed) {
          // initTexture creates a view, with no submitted consumer. Snapshot its
          // checks without tying later reads to the lifetime of that allocation.
          try {
            const completion = targetRead?.preload ? storage.validation : storage.whenIdle(fence, {submitted: true});
            watch(Promise.all([entry.validation, completion]));
          }
          catch (error) { watch(Promise.reject(error)); }
        }
      }
    },
    resolve(snapshot) {
      const {source, sampler} = validate(snapshot);
      if (!active?.tokens.has(snapshot)) fail('BORROW', 'Resolve target inputs only inside their submitted dispatch');
      if (sampler) {
        const key = JSON.stringify(source.sampler);
        let value = samplers.get(key);
        if (!value) {
          value = native(() => device.createSampler(source.sampler));
          if (samplers.size >= maxSamplers) samplers.delete(samplers.keys().next().value);
        } else samplers.delete(key);
        samplers.set(key, value); return value;
      }
      const texture = active.textures.get(source.entry)?.get(source.texture);
      if (!texture) fail('BORROW', 'The native source has not been borrowed');
      let view = views.get(texture);
      if (!view) {
        view = native(() => texture.createView({dimension: source.viewDimension, baseMipLevel: 0,
          mipLevelCount: source.depth ? 1 : source.entry.shape.colors[source.colorIndex].mipLevelCount,
          ...(['cube', '2d-array'].includes(source.viewDimension) ? {baseArrayLayer: 0,
            arrayLayerCount: source.depth ? source.entry.shape.depthLayers ?? source.entry.shape.layers : source.entry.shape.layers} : {}),
          ...(source.depth ? {aspect: 'depth-only'} : {})}));
        views.set(texture, view);
      }
      return view;
    },
    release(snapshot) {
      const record = leased.get(snapshot);
      if (!record) return;
      leased.delete(snapshot);
      if (--record.refs === 0) {
        record.peers?.delete(record); records.delete(record); record.releaseGeneration?.();
      }
    },
    async validationSnapshot(snapshots) {
      live();
      const dependencies = [...validations], sources = new Set();
      let previous;
      for (const snapshot of snapshots) {
        previous = validate(snapshot, previous).source.entry;
        sources.add(previous);
      }
      for (const entry of sources) dependencies.push(entry.validation, entry.storage?.validation);
      await waitForGpuWork(Promise.all(dependencies), stopped); live();
    },
    async whenIdle() { live(); await waitForGpuWork(Promise.all([...pending]), stopped); live(); },
    get diagnostics() { return {bindings: records.size, samplers: samplers.size, pending: pending.size}; },
    dispose() { if (!disposed) { disposed = true; stop(new ThreeComputeTargetError('DISPOSED', 'Compute target inputs are disposed')); } },
  };
}
