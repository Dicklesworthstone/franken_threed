/**
 * Production Single-Instance Rust/Wasm + 3-Frame Staging Ring Host Bridge
 * (`tools/ingest/rust_core_bridge.mjs`).
 *
 * Connects World A (`crates/f3d-runtime` linking `f3d-core`, `f3d-math`,
 * `f3d-scene`, `f3d-graph`, `f3d-gpu`, `asupersync` inside ONE Wasm instance)
 * to World B's WebGPU execution path:
 * - Zero duplicate Asupersync instances (explicit single-instance guard).
 * - All dirty transform propagation and 48B `AffineRows` packing run in Rust/Wasm;
 *   copy-out `Uint8Array` bytes are detached from linear memory before any JS
 *   host callback or `queue.writeBuffer` call (Plan §6.6 borrow-release rule).
 * - Issues ONE bulk `queue.writeBuffer` per frame for dirty scene transforms
 *   into the active 3-frame persistent `GPUBuffer` staging ring slot.
 * - Enforces Red-A / Blue-B queue-ordering safety via strictly disjoint 256B-aligned
 *   staging ring slices before a single `device.queue.submit()`.
 * - Records honest `info.f3d` ownership telemetry (`route: 'specialized-webgpu'`,
 *   `implementationOwner: 'rust-wasm-f3d-runtime'`, `wasmCoreCalls`, `stagingBytesUploaded`).
 */

export const RUST_CORE_RING_SLOTS = 3;
export const RUST_CORE_DEFAULT_STAGING_BYTES = 65536;

/**
 * Creates a single-instance WebGPU scene & 3-frame staging ring executor backed
 * by an initialized `f3d_runtime` wasm-bindgen module (`WasmSceneCoreBridge`).
 */
export function createRustCoreWebGpuBridge({
  wasm,
  device,
  nodeCapacity = 256,
  stagingSlotBytes = RUST_CORE_DEFAULT_STAGING_BYTES,
}) {
  if (typeof wasm?.WasmSceneCoreBridge !== 'function') {
    throw new TypeError(
      'RUST_CORE_MISSING_WASM: initialized f3d_runtime wasm module exporting WasmSceneCoreBridge is required',
    );
  }
  if (!device || typeof device.createBuffer !== 'function' || typeof device.queue?.writeBuffer !== 'function') {
    throw new TypeError('RUST_CORE_MISSING_DEVICE: valid WebGPU GPUDevice is required');
  }

  const core = new wasm.WasmSceneCoreBridge(nodeCapacity >>> 0, stagingSlotBytes >>> 0);
  const ringBuffers = [];
  for (let i = 0; i < RUST_CORE_RING_SLOTS; i++) {
    ringBuffers.push(
      device.createBuffer({
        label: `f3d-rust-core-staging-slot-${i}`,
        size: stagingSlotBytes,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      }),
    );
  }

  let disposed = false;
  let nextEpoch = 1;
  let activeSlot = -1;
  let activeEpoch = 0;
  let framesSubmitted = 0;
  let stagingUploadsTotal = 0;
  let lastFrameUploads = 0;
  let lastFrameDirtyCount = 0;
  let lastFrameBytes = 0;

  function ensureLive() {
    if (disposed) throw new Error('RUST_CORE_DISPOSED: RustCoreWebGpuBridge has been disposed');
  }

  return Object.freeze({
    addNode(parentIdx, t, r, s, localRadius = 1.0) {
      ensureLive();
      return core.add_node(
        parentIdx ?? -1,
        t[0], t[1], t[2],
        r[0], r[1], r[2], r[3],
        s[0], s[1], s[2],
        localRadius,
      );
    },

    setTrs(idx, t, r, s) {
      ensureLive();
      core.set_trs(
        idx >>> 0,
        t[0], t[1], t[2],
        r[0], r[1], r[2], r[3],
        s[0], s[1], s[2],
      );
    },

    beginFrame() {
      ensureLive();
      const epoch = nextEpoch++;
      activeSlot = core.begin_frame(epoch);
      activeEpoch = epoch;
      lastFrameUploads = 0;
      lastFrameDirtyCount = 0;
      lastFrameBytes = 0;
      return {epoch, slot: activeSlot, buffer: ringBuffers[activeSlot]};
    },

    /**
     * Runs Rust/Wasm `f3d-scene` dirty transform propagation + 48B `AffineRows`
     * packing and performs AT MOST ONE `device.queue.writeBuffer` bulk upload
     * for all dirty transforms in this frame.
     */
    flushDirtyTransformsToStaging() {
      ensureLive();
      if (activeSlot < 0) throw new Error('RUST_CORE_NO_FRAME: call beginFrame() before flushing');
      // Copy-out Uint8Array detached from Wasm linear memory before calling GPU host!
      const packedBytes = core.propagate_and_pack_staging();
      const meta = core.last_staging_meta(); // [slot, offset, alignedLen, dirtyCount]
      const dirtySlots = Array.from(core.last_dirty_slots());
      lastFrameDirtyCount = meta[3];
      if (packedBytes.byteLength === 0) {
        return {slot: activeSlot, offset: 0, byteLength: 0, dirtyCount: 0, dirtySlots, buffer: ringBuffers[activeSlot]};
      }
      const offset = meta[1];
      device.queue.writeBuffer(ringBuffers[activeSlot], offset, packedBytes);
      stagingUploadsTotal += 1;
      lastFrameUploads += 1;
      lastFrameBytes += packedBytes.byteLength;
      return {
        slot: activeSlot,
        offset,
        byteLength: packedBytes.byteLength,
        alignedLength: meta[2],
        dirtyCount: meta[3],
        dirtySlots,
        buffer: ringBuffers[activeSlot],
      };
    },

    /**
     * Stages an immutable, 256B-aligned disjoint uniform payload inside the
     * active staging ring slot (guarantees Red-A / Blue-B draws before one
     * `queue.submit()` NEVER alias each other's uniform memory).
     */
    stageUniformBytes(bytes, version = activeEpoch) {
      ensureLive();
      if (activeSlot < 0) throw new Error('RUST_CORE_NO_FRAME: call beginFrame() before staging');
      const raw = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const [slot, offset, alignedLen] = core.stage_uniform_slice(raw.byteLength, version >>> 0);
      if (raw.byteLength > 0) {
        // WebGPU queue.writeBuffer requires a 4-byte multiple upload size.
        let upload = raw;
        if ((raw.byteLength & 3) !== 0) {
          const paddedLen = (raw.byteLength + 3) & ~3;
          upload = new Uint8Array(paddedLen);
          upload.set(raw);
        }
        device.queue.writeBuffer(ringBuffers[slot], offset, upload);
        stagingUploadsTotal += 1;
        lastFrameUploads += 1;
        lastFrameBytes += upload.byteLength;
      }
      return {slot, offset, byteLength: raw.byteLength, alignedLength: alignedLen, buffer: ringBuffers[slot]};
    },

    /**
     * Marks the active frame submitted and wires `device.queue.onSubmittedWorkDone()`
     * to retire this epoch cleanly in Rust `f3d-gpu::StagingRing`.
     */
    finishFrame() {
      ensureLive();
      if (activeSlot < 0) throw new Error('RUST_CORE_NO_FRAME: call beginFrame() before finishFrame()');
      const epoch = activeEpoch;
      const [slot, bytesUsed] = core.finish_frame();
      activeSlot = -1;
      framesSubmitted += 1;
      const completionPromise = device.queue.onSubmittedWorkDone().then(() => {
        if (!disposed) {
          core.retire_completed_epoch(epoch);
        }
        return epoch;
      });
      return {epoch, slot, bytesUsed, completionPromise};
    },

    retireCompletedEpoch(epoch) {
      ensureLive();
      return core.retire_completed_epoch(epoch >>> 0);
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
      });
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      for (const b of ringBuffers) b.destroy();
      core.free();
    },
  });
}
