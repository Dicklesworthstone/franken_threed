/** Public renderer transfers share its render/readback submission FIFO.
 * Upload bytes/options and source target generations are captured at the call.
 * Copies capture GPU content at their ordered submission, without CPU readback.
 * Completion includes native validation and the submitted-work fence, but never
 * blocks the FIFO on GPU completion. Cancellation cannot undo submitted writes.
 * The controller also installs the source initRenderTarget/copyTextureToTexture
 * methods on this renderer instance (never on a global/prototype). Source void
 * calls report asynchronous failures at the next renderer boundary; the Async
 * extensions return the same completion promises. Both use this one owner/FIFO.
 * Explicit mip/depth readback extensions also use this FIFO and request limit;
 * native readback owns the shared per-device staging/output byte budget. Pending
 * reads propagate renderer, target and caller cancellation to native mapping.
 * Target-owned DepthTextures use the same source copy APIs. The depth extension
 * preserves color/stencil and requires explicit consent for format conversion.
 * Explicit target APIs also admit cube faces: face selects the destination or
 * readback layer, sourceFace selects the copy source. Each cube endpoint must
 * supply its face, independently of the active render face. Source-shaped
 * texture copies remain 2D; cube operations use target identities directly.
 * destinationMipLevel selects an authored destination for explicit raw copies;
 * source-shaped copies use their dstLevel argument. Higher WebGL source mips
 * currently require zero origins when also copying to a nonzero destination.
 * colorIndex/sourceColorIndex select MRT attachments in explicit color APIs.
 * Texture-shaped copies derive those indices from the supplied source identities,
 * never from the active draw or the primary attachment's format.
 * This is general WebGPU execution, not shader/pixel equivalence evidence.
 */
import {inspectGpuTargetWrite, inspectGpuTargetCopy, gpuTargetColorFormat, gpuTargetCopyOverlaps} from './gpu_target_transfer.mjs';
import {inspectGpuDepthCopy} from './gpu_depth_transfer.mjs';
import {GpuTargetReadbackError, readGpuTargetPixels, webGPUReadbackBytes} from './gpu_target_readback.mjs';
import {assertThreeNativeTextureWrite} from './three_node_shadows.mjs';

export function createThreeRendererTransfers(renderer, ErrorType, {
  maxBytes = 128 * 1024 * 1024, maxRequests = 64, glTargetRows = false,
} = {}) {
  const fail = (code, message) => { throw new ErrorType(code, message); };
  if (![maxBytes, maxRequests].every(n => Number.isSafeInteger(n) && n > 0))
    fail('OPTIONS', 'Expected positive renderer transfer byte and request limits');
  const active = new Set(), watchers = new Map();
  let allocatedBytes = 0;
  const live = () => {
    if (renderer._disposed) fail('DISPOSED', 'Renderer is disposed');
    if (renderer._deferredError) throw renderer._deferredError;
  };
  function transferEntry(target) {
    return renderer._targets.capture(target);
  }
  function options(value) {
    if (!value || typeof value !== 'object' || Array.isArray(value) ||
        ![Object.prototype, null].includes(Object.getPrototypeOf(value)))
      fail('OPTIONS', 'Expected plain renderer transfer options');
    const copy = Object.create(null);
    let signal;
    for (const key of Reflect.ownKeys(value)) {
      const descriptor = Object.getOwnPropertyDescriptor(value, key);
      if (typeof key !== 'string' || !Object.hasOwn(descriptor, 'value'))
        fail('OPTIONS', 'Renderer transfer options cannot contain symbols or accessors');
      if (key === 'signal') signal = descriptor.value;
      else copy[key] = descriptor.value;
    }
    if (signal !== undefined && (!signal || typeof signal.aborted !== 'boolean' ||
        typeof signal.addEventListener !== 'function' || typeof signal.removeEventListener !== 'function'))
      fail('OPTIONS', 'Expected AbortSignal');
    if (copy.flipY === undefined) copy.flipY = renderer._bottomLeftOrigin === true;
    if (glTargetRows && typeof copy.flipY === 'boolean') copy.flipY = !copy.flipY;
    return {value: copy, signal};
  }
  const stopped = signal => signal.reason ?? new ErrorType('ABORTED', 'Renderer transfer cancelled');
  function unwatch(state) {
    for (const signal of state.signals) {
      const watcher = watchers.get(signal);
      if (watcher?.states.delete(state) && watcher.states.size === 0) {
        signal.removeEventListener('abort', watcher.abort);
        watchers.delete(signal);
      }
    }
  }
  function watch(state) {
    for (const signal of state.signals) {
      let watcher = watchers.get(signal);
      if (!watcher) {
        watcher = {states: new Set(), abort: null};
        watcher.abort = () => {
          const error = stopped(signal);
          for (const pending of [...watcher.states]) pending.reject(error);
        };
        watchers.set(signal, watcher);
        signal.addEventListener('abort', watcher.abort, {once: true});
      }
      watcher.states.add(state);
      if (signal.aborted) { state.reject(stopped(signal)); break; }
    }
  }
  function schedule(entries, signal, bytes, makeAction, readback = false, publish = null) {
    live();
    const signals = [...new Set([renderer._targetLifetime.signal, ...entries.map(entry => entry.lifetime.signal), signal].filter(Boolean))];
    for (const current of signals) if (current.aborted) throw stopped(current);
    if (active.size >= maxRequests || bytes > maxBytes - allocatedBytes)
      fail('LIMIT', 'Pending renderer transfers exceed their shared request or byte budget');
    let resolve, reject;
    const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
    const cancellation = readback ? new AbortController() : null;
    const state = {signals, action: null, value: null, publish, done: false, promise, reject: null};
    const releaseEntries = [];
    const finish = (error, result, failed = false) => {
      if (state.done) return;
      state.done = true; state.action = state.value = state.publish = null;
      active.delete(state); allocatedBytes -= bytes; unwatch(state);
      for (const release of releaseEntries.splice(0)) release();
      if (failed) reject(error); else resolve(result);
    };
    state.reject = error => {
      if (state.done) return;
      cancellation?.abort(error);
      finish(error, undefined, true);
    };
    active.add(state); allocatedBytes += bytes;
    // Observe internal failures even when callers use fire-and-forget source
    // wrappers. The returned promise still rejects for an awaiting caller.
    promise.catch(() => {});
    try {
      // Source effects can resize again before an accepted copy or readback
      // submits. Its generation must outlive the preceding render's leases,
      // including validation and publication. Explicit disposal still aborts
      // the same lifetime signal and releases every transfer lease here.
      for (const entry of new Set(entries)) releaseEntries.push(renderer._targets.retainGeneration(entry));
      watch(state);
      if (state.done) return promise;
      state.action = makeAction(cancellation?.signal);
      makeAction = null;
      const request = {
        transfer: true,
        issue() {
          if (state.done) return undefined;
          live();
          for (const entry of entries) renderer._targets.assertCurrent(entry);
          const action = state.action;
          state.action = null;
          // Native readback submits before returning its mapping promise. No
          // await here: the next render/copy can submit while mapping is pending.
          const submission = {};
          const result = action(submission);
          if (submission.snapshot && !state.done) {
            // The copy now belongs to a private staging buffer. Source
            // disposal cannot change its bytes or cancel its validation.
            unwatch(state);
            state.signals = [renderer._targetLifetime.signal];
            if (entries.length && signal) state.signals.push(signal);
            state.snapshot = true;
            watch(state);
          }
          if (result && typeof result.then === 'function') {
            Promise.resolve(result).catch(() => {});
            if (!readback) fail('TRANSFER', 'Target transfer submission must be synchronous');
          }
          // Mapping can finish before the producer's validation/completion.
          // Keep private bytes in cancellable state, not in Promise.all's
          // results: a stalled fence must not retain them after cancellation
          // has released this request's byte reservation.
          const ready = readback ? Promise.resolve(result).then(value => { if (!state.done) state.value = value; }) : result;
          // A depth copy already captured the queue position to retire its
          // uniform. Capture a color copy after any generated mips. Never
          // share across requests, even between the same two targets.
          const device = renderer._device;
          if (submission.fence === undefined && result === true && entries.length > 1 && device) {
            let done;
            submission.fence = {device, get done() {
              try { return done ??= Promise.resolve(device.queue.onSubmittedWorkDone()); }
              catch (error) { return done = Promise.reject(error); }
            }};
          }
          // Empty regions and a depth encode which failed before issue have
          // validation outcomes, but no new queue position to acknowledge.
          const unissued = result === false || submission.fence === null;
          const completion = Promise.all([ready, ...entries.flatMap(entry => [entry.validation,
            unissued ? entry.storage?.validation : entry.storage?.whenIdle(submission.fence, {submitted: state.snapshot})])]);
          return completion.then(([value]) => value);
        },
        resolve(result) { Promise.resolve(result).then(value => {
          if (state.done) return;
          try {
            if (readback) {
              for (const current of state.signals) if (current.aborted) throw stopped(current);
              if (!state.snapshot) for (const entry of entries) renderer._targets.assertCurrent(entry);
              value = state.publish ? state.publish(state.value) : state.value;
            }
            finish(null, value);
          } catch (error) { state.reject(error); }
        }, state.reject); },
        reject: state.reject,
      };
      // Same fast path as readback: no await is allowed before submission.
      if (renderer._initialized && !renderer._drain && !renderer._preparing && renderer._pending.length === 0)
        request.resolve(request.issue());
      else renderer._enqueue(request);
    } catch (error) { state.reject(error); }
    finally { makeAction = null; }
    return promise;
  }
  const api = Object.freeze({
    get pendingRequests() { return active.size; },
    get allocatedBytes() { return allocatedBytes; },
    async whenIdle() { await Promise.all([...active].map(state => state.promise)); },
    preloadTarget(entry) {
      if (entry.preloading) return;
      const pending = initializeEntry(entry);
      entry.preloading = true;
      pending.catch(error => {
        // A disposed preload has no observer and no bytes to publish. Do
        // not poison the next generation. Actual device failures still surface.
        if (error !== entry.lifetime.signal.reason || error?.code !== 'THREE_TARGET_STALE') deferred(error);
      }).finally(() => { entry.preloading = false; });
    },
    // Renderer mixins can delegate source-shaped target copies to this same
    // owner even when their prototype method prevents instance installation.
    copyTexture(...args) { return copyTexture(...args); },
    async readTexture(texture, region) {
      live();
      const source = renderer._getSampledTextureInputs().captureReadback(texture);
      const controller = new AbortController();
      const dispose = () => controller.abort(new GpuTargetReadbackError('STALE', 'Texture disposed during readback'));
      try {
        texture.addEventListener('dispose', dispose);
        const {width, height, depth, format, viewDimension} = source.shape;
        const shape = {width, height, format, layers: depth, volume: viewDimension === '3d', mipLevelCount: 1};
        const resident = {shape, withTexture: run => source.withTexture(run),
          get validation() { return source.validation(); }};
        return await readPixels(null, {...region, signal: controller.signal}, {resident, sourceLayout: true});
      } finally {
        texture.removeEventListener('dispose', dispose);
        source.release?.();
      }
    },
    readPixels(target, supplied = {}) {
      try { return readPixels(target, supplied, {sourceLayout: renderer._bottomLeftOrigin !== true}); }
      catch (error) { return Promise.reject(error); }
    },
    writePixels(target, data, supplied = {}) {
      try {
        live();
        const {value, signal} = options(supplied), entry = transferEntry(target);
        const plan = inspectGpuTargetWrite(entry.shape, data, value);
        assertThreeNativeTextureWrite(renderer, (target.textures ?? [target.texture])[plan.colorIndex]);
        // Pick built-in constructors, not a caller-controlled data.constructor.
        const Type = data instanceof Float32Array ? Float32Array : data instanceof Uint32Array ? Uint32Array
          : data instanceof Int32Array ? Int32Array : data instanceof Uint16Array ? Uint16Array : Uint8Array;
        const uploadOptions = Object.freeze({...value, colorIndex: plan.colorIndex, destinationMipLevel: plan.destinationMipLevel,
          width: plan.size.width, height: plan.size.height,
          offset: 0, bytesPerRow: plan.rowBytes});
        return schedule([entry], signal, plan.packedBytes, () => {
          // Copy bytes rather than float values (preserves NaN/half-float bits).
          // Strip input row padding; never retain the caller's unused tail.
          const packed = new Uint8Array(plan.packedBytes);
          if (!plan.empty) for (let row = 0; row < plan.size.height; row++)
            packed.set(plan.data.subarray(row * plan.bytesPerRow, row * plan.bytesPerRow + plan.rowBytes), row * plan.rowBytes);
          plan.data = null;
          const snapshot = new Type(packed.buffer);
          return () => renderer._targets.writePixels(entry, snapshot, uploadOptions);
        });
      } catch (error) { return Promise.reject(error); }
    },
    copyDepth(source, destination, supplied = {}) {
      try {
        live();
        assertThreeNativeTextureWrite(renderer, destination?.depthTexture);
        const {value, signal} = options(supplied);
        const from = transferEntry(source), to = transferEntry(destination);
        const plan = inspectGpuDepthCopy({...from.shape, sampleDepth: from.shape.depthTexture !== null}, to.shape, value);
        const fromDepth = from.depthEntry ?? from, toDepth = to.depthEntry ?? to;
        if ((fromDepth === toDepth || fromDepth.historyGroup && fromDepth.historyGroup === toDepth.historyGroup) &&
            plan.sourceFace === plan.face)
          fail('TRANSFER', 'Depth copies cannot read and write the same depth subresource');
        const copyOptions = Object.freeze({...value, width: plan.width, height: plan.height});
        // An alias can have no color residency of its own. The underlying
        // depth owners still have validation, lifetime and retirement work.
        const entries = [...new Set([from, to, fromDepth, toDepth])];
        return schedule(entries, signal, 0, () => submission =>
          renderer._targets.copyDepth(from, to, copyOptions, submission));
      } catch (error) { return Promise.reject(error); }
    },
    copyColor(source, destination, supplied = {}) {
      return copyColor(source, destination, supplied);
    },
  });
  function copyColor(source, destination, supplied = {}, generateMipmaps = null) {
    try {
      live();
      const {value, signal} = options(supplied);
      const from = transferEntry(source), to = transferEntry(destination);
      const plan = inspectGpuTargetCopy(from.shape, to.shape, value);
      if (from === to && plan.sourceColorIndex === plan.colorIndex && gpuTargetCopyOverlaps(from.shape, plan))
        fail('TRANSFER', 'Copies cannot read and write overlapping color subresources');
      assertThreeNativeTextureWrite(renderer, (destination.textures ?? [destination.texture])[plan.colorIndex]);
      const copyOptions = Object.freeze({...value, width: plan.size.width, height: plan.size.height,
        sourceMipLevel: plan.sourceMipLevel, destinationMipLevel: plan.destinationMipLevel,
        sourceColorIndex: plan.sourceColorIndex, colorIndex: plan.colorIndex});
      return schedule(from === to ? [from] : [from, to], signal, 0, () => () =>
        renderer._targets.copyColor(from, to, copyOptions, {generateMipmaps}));
    } catch (error) { return Promise.reject(error); }
  }
  // Keep source APIs next to the transfer owner, not a second submission path.
  // The renderer constructor creates this controller after its target owner and
  // FIFO. WebGL chooses its bottom-left origin later in the subclass constructor,
  // so sample that flag at the call, never when installing these methods.
  function textureEntry(texture, depth = false) {
    const target = texture?.renderTarget;
    // Source DepthTexture has its own ownership pointer, not the color-only
    // isRenderTargetTexture flag. Never mutate a source texture to admit it.
    if (texture?.isTexture !== true || !target || (depth
      ? texture.isDepthTexture !== true || target.depthTexture !== texture
      : texture.isRenderTargetTexture !== true || !(target.textures ?? [target.texture]).includes(texture)))
      fail('UNSUPPORTED', 'Texture copies require matching target-owned 2D color or depth textures');
    const entry = transferEntry(target);
    if (entry.shape.cube)
      fail('UNSUPPORTED', 'Cube texture copies require explicit target sourceFace/face options');
    return entry;
  }
  function initialize(target) {
    live();
    return initializeEntry(renderer._targets.capture(target));
  }
  function initializeEntry(entry) {
    return schedule([entry], undefined, 0, () => () => { renderer._targets.ensure(entry); });
  }
  function copyTexture(source, destination, sourceRegion = null, destinationPosition = null,
    sourceLevel = 0, destinationLevel = 0) {
    live();
    assertThreeNativeTextureWrite(renderer, destination);
    if (sourceRegion !== null && (!sourceRegion.min || !sourceRegion.max ||
        (sourceRegion.isBox3 && (sourceRegion.min.z !== 0 || sourceRegion.max.z !== 1))))
      fail('UNSUPPORTED', 'Expected a 2D source region or a single depth-zero slice');
    if (destinationPosition !== null && destinationPosition.z !== undefined && destinationPosition.z !== 0)
      fail('UNSUPPORTED', 'Texture copies require destination depth zero');
    const depth = source?.isDepthTexture === true || destination?.isDepthTexture === true;
    if (depth && (sourceLevel !== 0 || destinationLevel !== 0)) fail('UNSUPPORTED', 'Depth textures have only mip level zero');
    const from = textureEntry(source, depth), to = textureEntry(destination, depth);
    if (from === to && depth) fail('TRANSFER', 'In-place depth copies are not admitted');
    const value = {...(depth ? {} : {sourceMipLevel: sourceLevel, destinationMipLevel: destinationLevel,
      sourceColorIndex: (from.shape.textures ?? [source.renderTarget.texture]).indexOf(source),
      colorIndex: (to.shape.textures ?? [destination.renderTarget.texture]).indexOf(destination)}), flipY: renderer._bottomLeftOrigin === true,
      sourceX: sourceRegion === null ? 0 : sourceRegion.min.x,
      sourceY: sourceRegion === null ? 0 : sourceRegion.min.y,
      x: destinationPosition === null ? 0 : destinationPosition.x,
      y: destinationPosition === null ? 0 : destinationPosition.y,
      ...(sourceRegion === null ? {} : {width: sourceRegion.max.x - sourceRegion.min.x,
        height: sourceRegion.max.y - sourceRegion.min.y})};
    if (!depth && destinationLevel !== 0 && sourceLevel > 0 && renderer._bottomLeftOrigin === true) {
      // r186 WebGLRenderer's higher-source-mip branch passes width/height as
      // blitFramebuffer endpoints, not origin + extent. Offset rectangles can
      // therefore scale or reverse the copy; a raw copy cannot emulate them.
      // Keep the newly admitted destination-mip path at zero origins until an
      // equivalent blit exists. Explicit target copies retain raw semantics.
      if (value.sourceX !== 0 || value.sourceY !== 0 || value.x !== 0 || value.y !== 0)
        fail('UNSUPPORTED', 'WebGL copies between nonzero mips require zero source and destination origins');
      // Its default source extent floors image dimensions without clamping
      // one-dimensional tails back to one. Preserve that zero-area no-op.
      if (sourceRegion === null) {
        value.width = Math.floor((source.image?.width ?? from.shape.width) / 2 ** sourceLevel);
        value.height = Math.floor((source.image?.height ?? from.shape.height) / 2 ** sourceLevel);
      }
    }
    // Validate before the void source call returns. Copy only scalar options;
    // later edits to a caller's Box2/Vector2 must not retarget a queued copy.
    if (depth) {
      const plan = inspectGpuDepthCopy({...from.shape, sampleDepth: from.shape.depthTexture !== null}, to.shape, value);
      return api.copyDepth(source.renderTarget, destination.renderTarget,
        {...value, width: plan.width, height: plan.height});
    }
    const plan = inspectGpuTargetCopy(from.shape, to.shape, value);
    // Source WebGL copies filter this color after a base-level write. Capture
    // its live policy now; explicit target copies keep their allocation policy.
    const generateMipmaps = renderer._bottomLeftOrigin === true && to.shape.textures?.length > 1 && destinationLevel === 0
      ? destination.generateMipmaps === true : null;
    return copyColor(source.renderTarget, destination.renderTarget,
      {...value, width: plan.size.width, height: plan.size.height}, generateMipmaps);
  }
  function readPixels(target, supplied, {mipLevel = 0, depth = false, sourceLayout = false, resident = null}) {
    live();
    const {value, signal} = options(supplied);
    const allowed = ['x', 'y', 'width', 'height', 'face', 'flipY', 'output', 'maxBytes', 'maxInFlightBytes',
      ...(depth ? ['sampleIndex'] : ['colorIndex'])];
    for (const name of Object.keys(value))
      if (!allowed.includes(name)) fail('OPTIONS', `Unknown renderer readback option: ${name}`);
    const colorIndex = value.colorIndex === undefined ? 0 : value.colorIndex;
    const entry = resident ?? renderer._targets.capture(target, sourceLayout ? {readColorIndex: colorIndex} : undefined);
    const format = depth ? null : gpuTargetColorFormat(entry.shape, colorIndex, fail);
    // Never infer a cube layer from mutable renderer state, even for an empty
    // read. Validate before queueing or allocating native storage/staging.
    const face = value.face === undefined && !entry.shape.cube ? 0 : value.face;
    // A private depth buffer may be shared by all six cube faces. Validate
    // against the public target until an attached depth image owns the layers.
    const baseLayers = (depth && entry.shape.depthTexture ? entry.shape.depthLayers : entry.shape.layers) ??
      (entry.shape.cube ? 6 : 1);
    const layers = !depth && entry.shape.volume ? Math.max(1, Math.floor(baseLayers / 2 ** mipLevel)) : baseLayers;
    if (!Number.isSafeInteger(face) || face < 0 || face >= layers)
      fail('FACE', entry.shape.cube ? 'Cube readback requires an explicit face from zero to five'
        : !depth && entry.shape.volume ? 'Volume readback requires an in-range mip slice'
          : layers > 1 ? 'Array readback requires an in-range layer' : '2D readback requires face zero');
    if (depth && !entry.shape.depthTexture)
      fail('UNSUPPORTED', 'Attach a source DepthTexture before requesting depth readback');
    const levels = depth ? 1 : entry.shape.colorMipLevelCounts?.[colorIndex] ?? entry.shape.mipLevelCount;
    if (!Number.isSafeInteger(mipLevel) || mipLevel < 0 || mipLevel >= levels)
      fail('REGION', 'Readback mip level is not allocated');
    const w = Math.max(1, Math.floor(entry.shape.width / 2 ** mipLevel));
    const h = Math.max(1, Math.floor(entry.shape.height / 2 ** mipLevel));
    const {x = 0, y = 0, width = w - x, height = h - y} = value;
    if (![x, y, width, height].every(n => Number.isSafeInteger(n) && n >= 0) || x > w - width || y > h - height)
      fail('REGION', 'Readback bounds must be non-negative integers inside the selected mip');
    if (typeof value.flipY !== 'boolean' || ['maxBytes', 'maxInFlightBytes'].some(name =>
      value[name] !== undefined && (!Number.isSafeInteger(value[name]) || value[name] < 1)))
      fail('OPTIONS', 'Invalid renderer readback orientation or byte budget');
    if (depth) {
      const sampleIndex = value.sampleIndex === undefined && entry.shape.sampleCount === 1 ? 0 : value.sampleIndex;
      if (!Number.isSafeInteger(sampleIndex) || sampleIndex < 0 || sampleIndex >= entry.shape.sampleCount)
        fail('UNSUPPORTED', 'Depth readback requires an explicit in-range sampleIndex for multisampled targets');
    }
    // Native mapping writes into its own bounded result. The caller's array is
    // published only after every producer fence and the final generation check,
    // preserving it when cancellation occurs after mapping has already finished.
    const Type = depth || format.endsWith('32float') ? Float32Array : format.endsWith('16float') ? Uint16Array
      : format.endsWith('32sint') ? Int32Array : format.endsWith('32uint') || format === 'rg11b10ufloat' ? Uint32Array : Uint8Array;
    const components = depth || ['r16float', 'r32float', 'r32sint', 'r32uint', 'r8unorm', 'rg11b10ufloat'].includes(format) ? 1
      : ['rg16float', 'rg32float', 'rg32sint', 'rg32uint'].includes(format) ? 2 : 4;
    const elements = width * height * components, output = value.output;
    const bytes = sourceLayout ? webGPUReadbackBytes(width * components * Type.BYTES_PER_ELEMENT, height)
      : elements * Type.BYTES_PER_ELEMENT;
    if (!Number.isSafeInteger(elements) || !Number.isSafeInteger(bytes))
      throw new GpuTargetReadbackError('BUDGET', 'Readback output exceeds safe integer precision');
    const validateOutput = () => {
      if (output !== undefined && (!(output instanceof Type) || output.length < elements))
        throw new GpuTargetReadbackError('OUTPUT', 'Output array has the wrong component type or insufficient capacity');
    };
    validateOutput();
    const captured = Object.freeze({...value, output: undefined, x, y, width, height, mipLevel, face, ...(depth ? {} : {colorIndex})});
    return schedule(resident ? [] : [entry], signal, bytes, combinedSignal => submission => {
      if (!resident) renderer._targets.ensure(entry);
      if (sourceLayout && output === undefined) {
        const storage = resident ?? entry.storage;
        return readGpuTargetPixels({device: renderer._device, width: entry.shape.width, height: entry.shape.height,
          diagnostics: entry.shape, get validation() { return storage.validation; },
          withTexture(run, options) {
            storage.withTexture(run, options);
            submission.snapshot = true;
          }}, {...captured, sourceLayout, signal: combinedSignal});
      }
      return depth ? entry.storage.readDepthPixels({...captured, signal: combinedSignal})
        : entry.storage.readPixels({...captured, sourceLayout, signal: combinedSignal});
    }, true, output === undefined ? null : result => {
      // A caller may detach or resize its buffer while the copy is pending.
      validateOutput();
      new Uint8Array(output.buffer, output.byteOffset, bytes)
        .set(new Uint8Array(result.buffer, result.byteOffset, bytes));
      return output;
    });
  }
  const deferred = error => { if (!renderer._disposed) renderer._deferredError ??= error; };
  const promised = operation => (...args) => {
    try { return operation(...args); } catch (error) { return Promise.reject(error); }
  };
  // Preserve explicit subclass implementations. r186 WebGLRenderer likewise
  // exposes its source transfer functions as instance methods.
  const methods = {
    initRenderTarget(target) { initialize(target).catch(deferred); },
    initRenderTargetAsync: promised(initialize),
    copyTextureToTexture(...args) { copyTexture(...args).catch(deferred); },
    copyTextureToTextureAsync: promised(copyTexture),
    copyRenderTargetDepthPixelsAsync: api.copyDepth,
    readRenderTargetMipPixelsAsync: promised((target, mipLevel = 0, supplied = {}) => readPixels(target, supplied, {mipLevel})),
    readRenderTargetDepthPixelsAsync: promised((target, supplied = {}) => readPixels(target, supplied, {depth: true})),
  };
  for (const [name, method] of Object.entries(methods))
    if (typeof renderer[name] !== 'function') renderer[name] = method;
  return api;
}
