/**
 * Rust/Wasm scene transforms and ordered WebGPU staging.
 * (`tools/ingest/rust_core_bridge.mjs`).
 *
 * Connects World A (`crates/f3d-runtime` linking `f3d-core`, `f3d-math`,
 * `f3d-scene`, `f3d-graph`, `f3d-gpu`, `asupersync` inside ONE Wasm instance)
 * to World B's WebGPU execution path:
 * - Uses the caller's initialized Wasm module; it never instantiates another runtime.
 * - All dirty transform propagation and 48B `AffineRows` packing run in Rust/Wasm;
 *   copy-out `Uint8Array` bytes are detached from linear memory before any JS
 *   host callback or `queue.writeBuffer` call (Plan §6.6 borrow-release rule).
 * - Issues ONE bulk `queue.writeBuffer` per capture for dirty scene transforms
 *   into the active 3-frame persistent `GPUBuffer` staging ring slot.
 * - Enforces Red-A / Blue-B queue-ordering safety via strictly disjoint 256B-aligned
 *   staging ring slices before a single `device.queue.submit()`.
 * - Encodes sparse updates into a persistent 48-byte-per-node transform table.
 *   Copies precede their consuming draws, including multiple states in one submit.
 * - Reports this bridge's Rust ownership, not ownership of an entire renderer.
 */

export const RUST_CORE_RING_SLOTS = 3;
export const RUST_CORE_DEFAULT_STAGING_BYTES = 65536;
export const RUST_CORE_TRANSFORM_BYTES = 48;
const typedArray = Object.getPrototypeOf(Float64Array.prototype);
const typedArrayKind = Object.getOwnPropertyDescriptor(typedArray, Symbol.toStringTag).get;
const typedArrayLength = Object.getOwnPropertyDescriptor(typedArray, 'length').get;
const viewAccessors = prototype => ({
  buffer: Object.getOwnPropertyDescriptor(prototype, 'buffer').get,
  offset: Object.getOwnPropertyDescriptor(prototype, 'byteOffset').get,
  length: Object.getOwnPropertyDescriptor(prototype, 'byteLength').get,
});
const typedBytes = viewAccessors(typedArray), dataBytes = viewAccessors(DataView.prototype);

// This bridge is shipped as a standalone module. Keep native promise reactions
// outside its scope so retirement can detach both paths from the Wasm owner.
function observeUntilRetired(promise, fulfill, reject) {
  promise.then(value => fulfill?.(value), reason => reject?.(reason));
  return () => { fulfill = reject = null; };
}

function uint(value, name, maximum = 0xffffffff, minimum = 0) {
  if (!Number.isSafeInteger(value) || value < minimum || value > maximum)
    throw new RangeError(`RUST_CORE_VALUE: ${name} is outside its integer range`);
  return value;
}

function epochValue(value) {
  if (typeof value === 'number') value = BigInt(uint(value, 'epoch/version', Number.MAX_SAFE_INTEGER, 1));
  if (typeof value !== 'bigint' || value < 1n || value > 0xffffffffffffffffn)
    throw new RangeError('RUST_CORE_VALUE: epoch/version must be a positive u64');
  return value;
}

// The scalar ABI consumes indexed values. An iterator can disagree with
// them, and a getter can change a component (or dispose the owner) on read.
function transformVector(value, length) {
  const size = Array.isArray(value) ? value.length : typedArrayKind.call(value) && typedArrayLength.call(value);
  if (size === length) {
    const copy = [value[0], value[1], value[2]];
    if (length === 4) copy[3] = value[3];
    if (copy.every(Number.isFinite)) return copy;
  }
  throw new TypeError('RUST_CORE_VALUE: TRS needs finite position[3], quaternion[4] and scale[3]');
}

/**
 * Creates a single-instance WebGPU scene & 3-frame staging ring executor backed
 * by an initialized `f3d_runtime` wasm-bindgen module (`WasmSceneCoreBridge`).
 */
export function createRustCoreWebGpuBridge({
  wasm,
  device,
  nodeCapacity = 256,
  stagingSlotBytes,
}) {
  if (typeof wasm?.WasmSceneCoreBridge !== 'function') {
    throw new TypeError(
      'RUST_CORE_MISSING_WASM: initialized f3d_runtime wasm module exporting WasmSceneCoreBridge is required',
    );
  }
  if (!device || typeof device.createBuffer !== 'function' || typeof device.queue?.writeBuffer !== 'function' ||
      typeof device.queue?.onSubmittedWorkDone !== 'function') {
    throw new TypeError('RUST_CORE_MISSING_DEVICE: valid WebGPU GPUDevice is required');
  }

  uint(nodeCapacity, 'node capacity', 0xffffffff, 1);
  const bufferLimit = Math.min(0xffffffff, device.limits?.maxBufferSize ?? 0xffffffff);
  const uniformLimit = device.limits?.maxUniformBufferBindingSize ?? 65536;
  const maxSceneBytes = Math.floor(Math.min(bufferLimit,
    device.limits?.maxStorageBufferBindingSize ?? 0xffffffff) / RUST_CORE_TRANSFORM_BYTES) * RUST_CORE_TRANSFORM_BYTES;
  if (maxSceneBytes < RUST_CORE_TRANSFORM_BYTES) throw new RangeError('RUST_CORE_VALUE: device cannot bind one transform');
  // By default one frame can stage the whole declared table. Larger scenes,
  // extra captures and uniforms can still request a specific per-slot budget.
  if (stagingSlotBytes === undefined) {
    stagingSlotBytes = Math.max(Math.min(RUST_CORE_DEFAULT_STAGING_BYTES, bufferLimit - bufferLimit % 4),
      Math.min(nodeCapacity * RUST_CORE_TRANSFORM_BYTES, maxSceneBytes));
  }
  uint(stagingSlotBytes, 'staging capacity', bufferLimit, 256);
  if (stagingSlotBytes % 4 || (device.limits?.minUniformBufferOffsetAlignment ?? 256) > 256)
    throw new RangeError('RUST_CORE_VALUE: staging requires four-byte sizes and at most 256-byte uniform alignment');
  const core = new wasm.WasmSceneCoreBridge(nodeCapacity, stagingSlotBytes);
  const ringBuffers = [];
  try { for (let i = 0; i < RUST_CORE_RING_SLOTS; i++) {
    ringBuffers.push(
      device.createBuffer({
        label: `f3d-rust-core-staging-slot-${i}`,
        size: stagingSlotBytes,
        usage: 64 | 128 | 8 | 4,
      }),
    );
  } } catch (error) { for (const buffer of ringBuffers) buffer.destroy(); core.free(); throw error; }

  let disposed = false;
  let terminalError = null;
  let nextEpoch = 1n;
  let activeSlot = -1;
  let activeEpoch = 0n;
  // A fresh Rust scene starts with every inserted node dirty. Only losing
  // acknowledged copies can leave the persistent table behind Rust's state.
  let nodeCount = 0, sceneBuffer = null, sceneCapacity = 0, sceneNeedsFullUpload = false;
  let pendingWrite = null;
  let transformCopies = [], retiredBuffers = [];
  const pendingFrames = new Map();
  let releaseLoss;
  let completedEpoch = 0n;
  let framesSubmitted = 0;
  let stagingUploadsTotal = 0;
  let lastFrameUploads = 0;
  let lastFrameDirtyCount = 0;
  let lastFrameBytes = 0;

  function ensureLive() {
    if (terminalError) throw terminalError;
    if (disposed) throw new Error('RUST_CORE_DISPOSED: RustCoreWebGpuBridge has been disposed');
  }

  function ensureFrame() {
    ensureLive();
    if (activeSlot < 0) throw new Error('RUST_CORE_NO_FRAME: call beginFrame() first');
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    releaseLoss?.();
    const error = terminalError ?? new Error('RUST_CORE_DISPOSED: RustCoreWebGpuBridge has been disposed');
    for (const frame of pendingFrames.values()) {
      frame.release?.();
      frame.reject(error);
      for (const buffer of frame.retired) buffer.destroy();
    }
    pendingFrames.clear();
    for (const buffer of [...ringBuffers, ...retiredBuffers]) buffer.destroy();
    sceneBuffer?.destroy();
    retiredBuffers = []; transformCopies = [];
    core.free();
  }

  function stop(reason) {
    if (disposed) return;
    // wasm-bindgen can throw a string. Preserve the operation's failure
    // instead of reporting a device loss for every non-Error rejection.
    terminalError = reason instanceof Error ? reason : new Error(String(reason));
    dispose();
  }
  try {
    const lost = device.lost;
    if (lost) releaseLoss = observeUntilRetired(lost,
      info => stop(new Error(`RUST_CORE_DEVICE_LOST: ${info?.message ?? 'WebGPU device lost'}`)), stop);
  } catch (error) { dispose(); throw error; }

  function acknowledge(epoch) {
    // A later queue acknowledgement covers all earlier submissions. Late
    // callbacks after loss, disposal or a higher acknowledgement own nothing.
    if (!pendingFrames.has(epoch)) return;
    try { core.retire_completed_epoch(epoch); }
    catch (error) { stop(error); return; }
    completedEpoch = epoch;
    for (const [prior, frame] of pendingFrames) {
      if (prior > epoch) break;
      pendingFrames.delete(prior);
      frame.release?.();
      for (const buffer of frame.retired) buffer.destroy();
      frame.resolve(prior);
    }
  }

  function acknowledgeUpload(upload) {
    core.acknowledge_staging_upload(activeEpoch, upload.offset);
    pendingWrite = null;
    transformCopies.push(upload);
    if (upload.dirtyCount === nodeCount) sceneNeedsFullUpload = false;
    return upload;
  }

  function flush() {
    ensureFrame();
    // The queue effect precedes the Rust acknowledgement. Retrying the
    // latter must never issue a second write to the accepted slice.
    if (pendingWrite?.accepted) return acknowledgeUpload(pendingWrite.upload);
    // wasm-bindgen returns owned bytes. Copy before any further Wasm/host call
    // as well, so an injected adapter cannot retain a view across memory growth.
    const packedBytes = Uint8Array.from(core.propagate_and_pack_staging());
    const meta = core.last_staging_meta();
    const dirtySlots = Object.freeze(Array.from(core.last_dirty_slots()));
    const [slot, offset, alignedLength, dirtyCount] = meta;
    if (slot !== activeSlot || dirtyCount !== dirtySlots.length || packedBytes.byteLength !== dirtyCount * RUST_CORE_TRANSFORM_BYTES ||
        !Number.isSafeInteger(offset) || offset < 0 || offset % 4 || offset + packedBytes.byteLength > stagingSlotBytes ||
        alignedLength < packedBytes.byteLength || dirtySlots.some((id, i) => !Number.isInteger(id) || id < 0 || id >= nodeCount || i > 0 && id <= dirtySlots[i - 1]))
      throw new Error('RUST_CORE_ABI: invalid transform staging descriptor');
    const upload = Object.freeze({slot, offset, alignedLength, byteLength: packedBytes.byteLength, dirtyCount, dirtySlots,
      buffer: ringBuffers[slot]});
    lastFrameDirtyCount = dirtyCount;
    if (packedBytes.byteLength) {
      // Failed writes leave the same immutable Rust capture pending for retry.
      try { device.queue.writeBuffer(upload.buffer, offset, packedBytes); }
      catch (error) { pendingWrite = {upload, accepted: false}; throw error; }
      pendingWrite = {upload, accepted: true};
      stagingUploadsTotal++; lastFrameUploads++; lastFrameBytes += packedBytes.byteLength;
      return acknowledgeUpload(upload);
    }
    return upload;
  }

  return Object.freeze({
    addNode(parentIdx, t, r, s, localRadius = 1.0) {
      ensureLive();
      t = transformVector(t, 3);
      r = transformVector(r, 4);
      s = transformVector(s, 3);
      ensureLive();
      if (!Number.isFinite(localRadius) || localRadius < 0) throw new RangeError('RUST_CORE_VALUE: radius must be finite and nonnegative');
      parentIdx ??= -1;
      uint(parentIdx, 'parent index', Math.min(nodeCount - 1, 0x7fffffff), -1);
      if ((nodeCount + 1) * RUST_CORE_TRANSFORM_BYTES > maxSceneBytes)
        throw new RangeError('RUST_CORE_LIMIT: scene transform table exceeds device limits');
      const index = core.add_node(
        parentIdx,
        t[0], t[1], t[2],
        r[0], r[1], r[2], r[3],
        s[0], s[1], s[2],
        localRadius,
      );
      if (index !== nodeCount) throw new Error('RUST_CORE_ABI: unexpected dense scene node index');
      nodeCount++;
      return index;
    },

    setTrs(idx, t, r, s) {
      ensureLive();
      uint(idx, 'node index', nodeCount - 1);
      t = transformVector(t, 3);
      r = transformVector(r, 4);
      s = transformVector(s, 3);
      ensureLive();
      core.set_trs(
        idx,
        t[0], t[1], t[2],
        r[0], r[1], r[2], r[3],
        s[0], s[1], s[2],
      );
    },

    /** Synchronous dense local poses in position xyz, quaternion xyzw,
     * scale xyz order. The input can be reused as soon as this returns. */
    setTrsBatch(first, values) {
      ensureLive();
      uint(first, 'first node index', nodeCount);
      if (typedArrayKind.call(values) !== 'Float64Array')
        throw new TypeError('RUST_CORE_VALUE: a TRS batch requires Float64Array');
      const length = typedArrayLength.call(values);
      if (length % 10 || length / 10 > nodeCount - first)
        throw new RangeError('RUST_CORE_VALUE: expected ten components per live node');
      // Copy before wasm-bindgen can grow memory and detach a caller view.
      const rows = new Float64Array(values);
      if (!length) return;
      if (typeof core.set_trs_batch === 'function') return core.set_trs_batch(first, rows);
      // Older runtime packages expose only the scalar entry point.
      if (!rows.every(Number.isFinite)) throw new TypeError('RUST_CORE_VALUE: nonfinite TRS component');
      for (let i = 0; i < length; i += 10) core.set_trs(first + i / 10, ...rows.subarray(i, i + 10));
    },

    beginFrame() {
      ensureLive();
      if (activeSlot >= 0) throw new Error('RUST_CORE_ACTIVE_FRAME: finish or cancel the active frame first');
      const epoch = epochValue(nextEpoch);
      activeSlot = core.begin_frame(epoch);
      nextEpoch++;
      activeEpoch = epoch;
      lastFrameUploads = 0;
      lastFrameDirtyCount = 0;
      lastFrameBytes = 0;
      transformCopies = [];
      return {epoch, slot: activeSlot, buffer: ringBuffers[activeSlot]};
    },

    /**
     * Runs Rust/Wasm `f3d-scene` dirty transform propagation + 48B `AffineRows`
     * packing and performs at most one bulk write per capture. Multiple captures
     * in a frame occupy disjoint storage. A failed host write can be retried.
     */
    flushDirtyTransformsToStaging: flush,

    /** Drop only a capture whose queue write threw synchronously. Its range
     * stays reserved. Earlier commands survive, and Rust keeps the rows dirty
     * for a fresh capture of the latest pose, even in a later frame. */
    discardPendingTransformUpload() {
      ensureFrame();
      if (!pendingWrite || pendingWrite.accepted) return false;
      if (typeof core.discard_staging_upload !== 'function')
        throw new Error('RUST_CORE_ABI: missing staging discard binding');
      core.discard_staging_upload(activeEpoch, pendingWrite.upload.offset);
      pendingWrite = null;
      return true;
    },

    /** Read the last propagated pose against the last presented pose. The
     * first 96 bytes per moved slot are current and previous AffineRows.
     * wasm-bindgen returns an owned copy, independent of later captures. */
    motionAffinePairs() {
      ensureFrame();
      const bytes = core.motion_affine_pairs();
      const stride = 2 * RUST_CORE_TRANSFORM_BYTES;
      const count = bytes.byteLength / (stride + 4);
      if (!Number.isSafeInteger(count) || count > nodeCount)
        throw new Error('RUST_CORE_ABI: invalid motion packet length');
      const slots = new Uint32Array(bytes.buffer, bytes.byteOffset + count * stride, count);
      return {slots, pairs: bytes.subarray(0, count * stride), stride};
    },

    /** Call outside a render pass, immediately before draws consuming this
     * table. Unchanged nodes survive ring rotation. A later capture encodes
     * later copies, so two draws in one submission can observe different TRS. */
    encodeTransformUpdates(encoder) {
      ensureFrame();
      if (typeof encoder?.copyBufferToBuffer !== 'function')
        throw new TypeError('RUST_CORE_VALUE: a live command encoder is required');
      // Finish an immutable retry before invalidating or collecting newer
      // dirty rows. A transform may have changed since the failed write.
      if (pendingWrite) flush();
      if (sceneNeedsFullUpload) {
        core.invalidate_scene_uploads();
        transformCopies = []; sceneNeedsFullUpload = false;
      }
      const current = flush();
      const upload = transformCopies.at(-1) ?? current;
      lastFrameDirtyCount = upload.dirtyCount;
      if (!sceneBuffer || nodeCount > sceneCapacity) {
        const capacity = Math.min(Math.floor(maxSceneBytes / RUST_CORE_TRANSFORM_BYTES),
          Math.max(nodeCount, nodeCapacity, sceneCapacity * 2));
        const buffer = device.createBuffer({label: 'f3d-rust-core-scene-transforms',
          size: capacity * RUST_CORE_TRANSFORM_BYTES, usage: 128 | 4 | 8});
        if (sceneBuffer) {
          try { encoder.copyBufferToBuffer(sceneBuffer, 0, buffer, 0, sceneCapacity * RUST_CORE_TRANSFORM_BYTES); }
          catch (error) { buffer.destroy(); throw error; }
          retiredBuffers.push(sceneBuffer);
        }
        sceneBuffer = buffer; sceneCapacity = capacity;
      }
      for (const capture of transformCopies) {
        // Consecutive sparse slots become one GPU copy; holes retain resident bytes.
        for (let start = 0; start < capture.dirtySlots.length;) {
          let end = start + 1;
          while (end < capture.dirtySlots.length && capture.dirtySlots[end] === capture.dirtySlots[end - 1] + 1) end++;
          encoder.copyBufferToBuffer(capture.buffer, capture.offset + start * RUST_CORE_TRANSFORM_BYTES,
            sceneBuffer, capture.dirtySlots[start] * RUST_CORE_TRANSFORM_BYTES, (end - start) * RUST_CORE_TRANSFORM_BYTES);
          start = end;
        }
      }
      transformCopies = []; sceneNeedsFullUpload = false;
      return {buffer: sceneBuffer, nodeCount, byteLength: nodeCount * RUST_CORE_TRANSFORM_BYTES,
        stride: RUST_CORE_TRANSFORM_BYTES, upload};
    },

    /**
     * Stages an immutable, 256B-aligned disjoint uniform payload inside the
     * active staging ring slot (guarantees Red-A / Blue-B draws before one
     * `queue.submit()` NEVER alias each other's uniform memory).
     */
    stageUniformBytes(bytes, version = activeEpoch) {
      ensureFrame();
      // Own properties can shadow all three bounds and run application code.
      // Use the actual view slots, including for DataViews from another realm.
      const access = typedArrayKind.call(bytes) ? typedBytes : dataBytes;
      const rawLength = ArrayBuffer.isView(bytes) ? access.length.call(bytes) : 0;
      if (!rawLength || rawLength > uniformLimit)
        throw new RangeError('RUST_CORE_VALUE: uniform bytes require a nonempty view within binding limits');
      // Preserve partial payloads while meeting queue.writeBuffer's four-byte
      // copy alignment; padding must never include bytes beyond the input view.
      const u8 = new Uint8Array(Math.ceil(rawLength / 4) * 4);
      u8.set(new Uint8Array(access.buffer.call(bytes), access.offset.call(bytes), rawLength));
      const [slot, offset, alignedLen] = core.stage_uniform_slice(u8.byteLength, epochValue(version));
      if (slot !== activeSlot || !Number.isInteger(offset) || offset < 0 || offset % 256 || offset + u8.byteLength > stagingSlotBytes)
        throw new Error('RUST_CORE_ABI: invalid uniform staging descriptor');
      device.queue.writeBuffer(ringBuffers[slot], offset, u8);
      stagingUploadsTotal += 1;
      lastFrameUploads += 1;
      lastFrameBytes += u8.byteLength;
      return {slot, offset, byteLength: rawLength, alignedLength: alignedLen, buffer: ringBuffers[slot]};
    },

    /**
     * Call only after queue.submit() has accepted the frame's command buffers.
     * Marks the active frame submitted and wires `device.queue.onSubmittedWorkDone()`
     * to retire through this epoch in Rust `f3d-gpu::StagingRing`. Pending
     * completions reject on loss, disposal or a failed submission observer.
     */
    finishFrame({presentMotion = false} = {}) {
      ensureFrame();
      const epoch = activeEpoch;
      framesSubmitted += 1;
      activeSlot = -1;
      try {
        const [slot, bytesUsed] = core.finish_frame();
        if (presentMotion) {
          if (typeof core.snapshot_previous_transforms !== 'function')
            throw new Error('RUST_CORE_ABI: missing motion snapshot binding');
          core.snapshot_previous_transforms();
        }
        if (transformCopies.length) sceneNeedsFullUpload = true;
        transformCopies = [];
        const completionPromise = new Promise((resolve, reject) => {
          pendingFrames.set(epoch, {resolve, reject, retired: retiredBuffers});
        });
        retiredBuffers = [];
        completionPromise.catch(() => {});
        pendingFrames.get(epoch).release = observeUntilRetired(
          device.queue.onSubmittedWorkDone(), () => acknowledge(epoch), stop);
        return {epoch, slot, bytesUsed, completionPromise};
      } catch (error) {
        // Submission was already accepted. Its slot cannot be cancelled or
        // reused if the runtime or completion observer failed to take it.
        stop(error);
        throw error;
      }
    },

    /** Repeating an acknowledged retirement is idempotent. An epoch number
     * alone cannot establish completion of a GPU submission. */
    retireCompletedEpoch(epoch) {
      ensureLive();
      if (epochValue(epoch) > completedEpoch)
        throw new RangeError('RUST_CORE_UNACKNOWLEDGED: queue has not completed this epoch');
      return 0;
    },

    /** Abandon the frame and discard its command encoder. Accepted earlier
     * submissions remain alive; the next frame uploads a complete scene table. */
    cancelFrame() {
      ensureFrame();
      const [slot, bytesUsed] = core.cancel_frame();
      activeSlot = -1; pendingWrite = null; transformCopies = []; sceneNeedsFullUpload = true;
      return {slot, bytesUsed};
    },

    getTelemetry() {
      const words = disposed ? [0, 0, 0, 0, 0, RUST_CORE_RING_SLOTS] : Array.from(core.stats_words());
      return Object.freeze({
        route: 'specialized-webgpu',
        implementationOwner: 'rust-wasm-f3d-runtime',
        singleWasmInstance: true,
        liveNodes: words[0],
        lastFrameDirtyCount,
        inFlightRingSlots: words[2],
        wasmCoreCalls: words[3],
        stagingBytesAllocated: words[4],
        ringSlots: words[5],
        framesSubmitted,
        stagingUploadsTotal,
        lastFrameUploads,
        lastFrameBytes,
        sceneBufferBytes: sceneCapacity * RUST_CORE_TRANSFORM_BYTES,
      });
    },

    dispose,
  });
}
