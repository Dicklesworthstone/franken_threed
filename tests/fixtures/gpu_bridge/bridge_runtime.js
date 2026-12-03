/**
 * bridge_runtime.js - Production Static WebGPU Host Bridge Runtime
 *
 * F3D Bulk WebGPU Bridge implementation:
 * - Pre-device feature and limit negotiation
 * - Synchronous error-scope stack discipline: push, encode, finish, submit, pop synchronously; then await
 * - Bounds-checked binary coarse packet decoder (zero eval/new Function)
 * - Fresh canvas swapchain texture acquisition per render interval
 * - Per-use versioned slices for queue-ordering snapshot isolation (Red-A / Blue-B)
 */

export const PACKET_MAGIC = 0x50443346; // 'F3DP' in little-endian
export const PACKET_VERSION = 1;

export const OPCODE_CREATE_BUFFER = 1;
export const OPCODE_WRITE_BUFFER = 2;
export const OPCODE_CREATE_PIPELINE = 3;
export const OPCODE_RENDER_PASS = 4;
export const OPCODE_COPY_TEXTURE_TO_BUFFER = 5;
export const OPCODE_CREATE_TEXTURE = 6;
export const OPCODE_RECORD_BUNDLE = 7;
export const OPCODE_EXECUTE_BUNDLES = 8;
export const OPCODE_SET_VIEWPORT = 9;
export const OPCODE_SET_SCISSOR_RECT = 10;
export const OPCODE_SET_DRAW_PARAMETERS = 11;
export const OPCODE_CREATE_PIPELINE_DEPTH = 12;
export const OPCODE_RENDER_PASS_DEPTH = 13;
export const OPCODE_CREATE_PIPELINE_CULL = 14;
export const OPCODE_CREATE_PIPELINE_DEPTH_CULL = 15;
export const OPCODE_CREATE_PIPELINE_DEPTH_CULL_COLOR = 16;
export const OPCODE_WRITE_TEXTURE = 17;
export const OPCODE_CREATE_PIPELINE_TEXTURED = 18;
export const OPCODE_RECORD_BUNDLE_BATCH = 19;
export const OPCODE_COPY_BUFFER_TO_BUFFER = 20;
export const OPCODE_CREATE_COMPUTE_PIPELINE = 21;
export const OPCODE_DISPATCH_COMPUTE = 22;
export const OPCODE_CREATE_TEXTURE_MULTISAMPLED = 23;
export const OPCODE_CREATE_PIPELINE_MULTISAMPLED = 24;
export const OPCODE_RENDER_PASS_RESOLVE = 25;
export const OPCODE_CREATE_PIPELINE_DEPTH_MULTISAMPLED = 26;
export const OPCODE_RENDER_PASS_DEPTH_RESOLVE = 27;
export const OPCODE_COPY_TEXTURE_TO_BUFFER_LAYOUT = 28;
export const OPCODE_COPY_BUFFER_TO_TEXTURE = 29;
export const OPCODE_COPY_TEXTURE_TO_TEXTURE = 30;
export const OPCODE_SET_INDEXED_DRAW_PARAMETERS = 31;
export const OPCODE_RELEASE_RESOURCE = 32;
export const OPCODE_DISPATCH_COMPUTE_INDIRECT = 33;
export const OPCODE_SET_INDIRECT_DRAW_PARAMETERS = 34;
export const OPCODE_SET_INDEXED_INDIRECT_DRAW_PARAMETERS = 35;
export const OPCODE_CREATE_PIPELINE_MRT = 36;
export const OPCODE_RENDER_PASS_MRT = 37;
export const OPCODE_RECORD_BUNDLE_MRT = 38;

export const BINDING_TYPE_UNIFORM = 0;
export const BINDING_TYPE_STORAGE_READ = 1;
export const BINDING_TYPE_STORAGE_READ_WRITE = 2;

export const SAMPLER_FILTER_NEAREST = 0;
export const SAMPLER_FILTER_LINEAR = 1;

export const SAMPLER_FILTER_NAMES = {
  0: "nearest",
  1: "linear",
};

export const ADDRESS_MODE_CLAMP_TO_EDGE = 0;
export const ADDRESS_MODE_REPEAT = 1;

export const ADDRESS_MODE_NAMES = {
  0: "clamp-to-edge",
  1: "repeat",
};

export const CULL_MODE_NAMES = {
  0: "none",
  1: "front",
  2: "back",
};

export const FRONT_FACE_NAMES = {
  0: "ccw",
  1: "cw",
};

export const TARGET_OFFSCREEN = 0;
export const TARGET_CANVAS = 1;
export const TARGET_DEPTH_ONLY = 2;

export const TARGET_FORMAT_PREFERRED_CANVAS = 0;
export const TARGET_FORMAT_BGRA8UNORM = 1;
export const TARGET_FORMAT_RGBA8UNORM = 2;
export const TARGET_FORMAT_DEPTH_ONLY = 5;

export const TEXTURE_FORMAT_BGRA8UNORM = 1;
export const TEXTURE_FORMAT_RGBA8UNORM = 2;
export const TEXTURE_FORMAT_DEPTH24PLUS = 3;
export const TEXTURE_FORMAT_DEPTH32FLOAT = 4;

export const DEPTH_COMPARE_NEVER = 1;
export const DEPTH_COMPARE_LESS = 2;
export const DEPTH_COMPARE_EQUAL = 3;
export const DEPTH_COMPARE_LESS_EQUAL = 4;
export const DEPTH_COMPARE_GREATER = 5;
export const DEPTH_COMPARE_NOT_EQUAL = 6;
export const DEPTH_COMPARE_GREATER_EQUAL = 7;
export const DEPTH_COMPARE_ALWAYS = 8;

export const DEPTH_COMPARE_NAMES = [
  null,
  "never",
  "less",
  "equal",
  "less-equal",
  "greater",
  "not-equal",
  "greater-equal",
  "always",
];

export const TEXTURE_USAGE_COPY_SRC = 1;
export const TEXTURE_USAGE_COPY_DST = 2;
export const TEXTURE_USAGE_TEXTURE_BINDING = 4;
export const TEXTURE_USAGE_STORAGE_BINDING = 8;
export const TEXTURE_USAGE_RENDER_ATTACHMENT = 16;

import { ensureSafePacketBytes, isDetached } from "./memory_transport.js";

function colorResolveView(source, destination) {
  if (!source || !destination || source === destination ||
      source.sampleCount !== 4 || destination.sampleCount !== 1 ||
      source.width !== destination.width || source.height !== destination.height ||
      source.format !== destination.format ||
      !(source.usage & TEXTURE_USAGE_RENDER_ATTACHMENT) ||
      !(destination.usage & TEXTURE_USAGE_RENDER_ATTACHMENT)) {
    throw new Error(
      "RenderPassResolve: requires a 4x source and matching single-sample render-attachment destination",
    );
  }
  return destination.createView();
}

export class WebGpuBridgeHost {
  /**
   * @param {Object} [options={}]
   * @param {boolean} [options.wrongImplSkipBundleStateReset=false] - vqa.7 wrong-implementation toggle for the bundle-then-direct counterexample; default off; never set by production paths.
   * @param {boolean} [options.wrongImplSkipReadbackDeviceCheck=false] - vqa.7 wrong-implementation toggle; default off.
   */
  constructor(options = {}) {
    this.adapter = null;
    this.device = null;
    this.capabilityRecord = null;
    this.deviceGeneration = 0;
    this.deviceRequest = 0;
    this.deviceWaiters = new Set();
    this.buffers = new Map();
    this.textures = new Map();
    this.pipelines = new Map();
    this.bindGroups = new Map();
    this.bundles = new Map();
    this.computePipelines = new Map();
    this.pendingPreparations = new WeakMap();
    this.pendingWrites = new WeakMap();
    this.bundleResources = new WeakMap();
    this.retiringResources = new Map();
    this.destroyedResources = new WeakSet();
    this.retiredDevices = new WeakSet();
    this.readbackPins = new WeakSet();
    this.bufferEpochs = new Map();
    this.errorScopeActive = false;
    this.lastRenderTargetId = null;
    this.wrongImplSkipBundleStateReset = options.wrongImplSkipBundleStateReset === true;
    this.wrongImplSkipReadbackDeviceCheck = options.wrongImplSkipReadbackDeviceCheck === true;
  }

  // Release the caller as soon as its generation ends, even if a native map
  // or scope never settles. Only outstanding operations subscribe to turnover.
  waitForDevice(work, device, generation, message) {
    let cancel;
    const result = new Promise((resolve, reject) => {
      cancel = () => reject(new Error(message));
      Promise.resolve(work).then(resolve, reject);
      if (device !== this.device || generation !== this.deviceGeneration) cancel();
      else this.deviceWaiters.add(cancel);
    });
    return result.finally(() => this.deviceWaiters.delete(cancel));
  }

  cancelDeviceWaits() {
    for (const cancel of this.deviceWaiters) cancel();
    this.deviceWaiters.clear();
  }

  clearDeviceResources() {
    this.buffers.clear();
    this.textures.clear();
    this.pipelines.clear();
    this.bindGroups.clear();
    this.bundles.clear();
    this.computePipelines.clear();
    this.pendingPreparations = new WeakMap();
    this.pendingWrites = new WeakMap();
    this.bundleResources = new WeakMap();
    this.bufferEpochs.clear();
    this.lastRenderTargetId = null;
    this.flushRetirements();
  }

  // Logical release detaches a numeric ID. Cached native bindings and active
  // mappings can continue owning that exact residency independently of the ID.
  resourceIsPinned(resource) {
    if (this.readbackPins.has(resource)) return true;
    for (const value of this.buffers.values()) if (value === resource) return true;
    for (const value of this.textures.values()) if (value === resource) return true;
    for (const pipeline of this.pipelines.values()) if (pipeline.texture === resource) return true;
    for (const bundle of this.bundles.values()) {
      if (this.bundleResources.get(bundle)?.includes(resource)) return true;
    }
    return false;
  }

  retireResource(resource, device = this.device, generation = this.deviceGeneration) {
    if (!resource || typeof resource.destroy !== "function" ||
        this.destroyedResources.has(resource) || this.retiringResources.has(resource)) return;
    const record = { resource, device, generation, waiting: false, destroyed: false, lastUse: 0 };
    this.retiringResources.set(resource, record);
    if (this.retiredDevices.has(device)) this.destroyRetiredResource(record);
  }

  destroyRetiredResource(record) {
    if (record.destroyed) return;
    record.destroyed = true;
    this.destroyedResources.add(record.resource);
    if (this.retiringResources.get(record.resource) === record) this.retiringResources.delete(record.resource);
    record.resource.destroy();
  }

  finishDeviceRetirements(device, generation) {
    for (const record of this.retiringResources.values()) {
      if (record.device === device && record.generation === generation) this.destroyRetiredResource(record);
    }
  }

  // Call after synchronous packet recording/submission, never at a release
  // opcode. The queue high-water mark also covers earlier writes when a later
  // command fails before submit. One acknowledgement covers each eligible batch.
  flushRetirements() {
    if (this.errorScopeActive) return;
    const batches = new Map();
    for (const record of this.retiringResources.values()) {
      if (record.waiting || record.destroyed || this.resourceIsPinned(record.resource)) continue;
      // Without a completion observation, destruction cannot be authorized.
      if (typeof record.device?.queue?.onSubmittedWorkDone !== "function") continue;
      let batch = batches.get(record.device);
      if (!batch) batches.set(record.device, batch = []);
      record.waiting = true;
      batch.push({ record, lastUse: record.lastUse });
    }
    for (const [device, batch] of batches) {
      const finish = () => {
        for (const { record, lastUse } of batch) {
          record.waiting = false;
          if (!record.destroyed && record.lastUse === lastUse &&
              !this.resourceIsPinned(record.resource)) this.destroyRetiredResource(record);
        }
        // A native alias may have been used again after this high-water mark.
        // Its next acknowledgement must include that later submission.
        this.flushRetirements();
      };
      let completion;
      try {
        completion = device.queue.onSubmittedWorkDone();
      } catch {
        for (const { record } of batch) record.waiting = false;
        // A missing acknowledgement cannot authorize destruction. Device
        // teardown can still terminally reclaim these captured identities.
        continue;
      }
      // Rejection is terminal cleanup, not successful GPU completion. Both
      // paths only act on captured objects, including a replaced live device.
      Promise.resolve(completion).then(finish, finish);
    }
  }

  /** Stop owned work before requesting destruction; device.lost is asynchronous. */
  destroyDevice() {
    // Also cancel a pending request that has not published a device yet.
    this.deviceRequest++;
    this.cancelDeviceWaits();
    const records = [...this.retiringResources.values()];
    const devices = new Set(records.map((record) => record.device).filter(Boolean));
    if (this.device) devices.add(this.device);
    this.clearDeviceResources();
    this.device = null;
    this.adapter = null;
    this.capabilityRecord = null;
    this.deviceGeneration++;
    let cleanupError;
    for (const device of devices) {
      try {
        device.destroy();
      } catch (error) {
        cleanupError ??= error;
      }
      this.retiredDevices.add(device);
    }
    for (const record of records) {
      try {
        this.destroyRetiredResource(record);
      } catch (error) {
        cleanupError ??= error;
      }
    }
    if (cleanupError) throw cleanupError;
  }

  /**
   * Negotiate features and limits before requesting a device.
   * If a required feature is missing or limits cannot be satisfied,
   * throws a structured error and does not create a device.
   */
  async negotiateAndCreateDevice(requiredProfile = {}) {
    const request = ++this.deviceRequest;
    if (!navigator.gpu) {
      throw new Error("WebGPU is not supported in this browser environment");
    }

    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: requiredProfile.powerPreference || "high-performance",
    });

    if (!adapter) {
      throw new Error("Failed to acquire a WebGPU adapter");
    }
    if (request !== this.deviceRequest) {
      throw new Error("WebGPU device request superseded by a newer request");
    }

    const adapterFeatures = new Set(adapter.features);
    const requiredFeatures = requiredProfile.requiredFeatures || [];

    // Verify all required features are supported
    for (const feat of requiredFeatures) {
      if (!adapterFeatures.has(feat)) {
        throw new Error(
          `Negotiation failed: required WebGPU feature '${feat}' is not supported by adapter`,
        );
      }
    }

    // Verify and forward required limits
    const reqLimits = {
      ...(requiredProfile.minLimits || {}),
      ...(requiredProfile.requiredLimits || {}),
    };
    const adapterLimits = adapter.limits;
    const requiredLimits = {};

    for (const [key, requestedVal] of Object.entries(reqLimits)) {
      if (requestedVal === undefined || requestedVal === null) continue;
      const availableVal = adapterLimits[key];
      if (availableVal === undefined) {
        throw new Error(`Negotiation failed: unknown or unsupported WebGPU limit '${key}'`);
      }
      if (key.startsWith("min")) {
        if (availableVal > requestedVal) {
          throw new Error(
            `Negotiation failed: ${key} alignment mismatch (requested ${requestedVal}, adapter requires ${availableVal})`,
          );
        }
      } else {
        if (availableVal < requestedVal) {
          throw new Error(
            `Negotiation failed: ${key} insufficient (requested ${requestedVal}, available ${availableVal})`,
          );
        }
      }
      requiredLimits[key] = requestedVal;
    }

    // Request the device with only explicitly negotiated features and limits
    const deviceDescriptor = {
      requiredFeatures: requiredFeatures,
      requiredLimits: requiredLimits,
    };

    const device = await adapter.requestDevice(deviceDescriptor);
    if (request !== this.deviceRequest) {
      device.destroy();
      throw new Error("WebGPU device request superseded by a newer request");
    }

    // Assert the resulting device actually meets the requested profile
    try {
      const deviceLimits = device.limits;
      for (const [key, requestedVal] of Object.entries(requiredLimits)) {
        const actualVal = deviceLimits[key];
        if (key.startsWith("min")) {
          if (actualVal > requestedVal) {
            throw new Error(
              `Device limit verification failed: ${key} does not meet requested profile (requested ${requestedVal}, device has ${actualVal})`,
            );
          }
        } else {
          if (actualVal < requestedVal) {
            throw new Error(
              `Device limit verification failed: ${key} does not meet requested profile (requested ${requestedVal}, device has ${actualVal})`,
            );
          }
        }
      }
      for (const feat of requiredFeatures) {
        if (!device.features.has(feat)) {
          throw new Error(
            `Device feature verification failed: required WebGPU feature '${feat}' is not enabled on device`,
          );
        }
      }
    } catch (error) {
      device.destroy();
      throw error;
    }

    // Attach uncapturederror listener
    device.addEventListener("uncapturederror", (event) => {
      console.error("[f3d-bridge] Uncaptured WebGPU error:", event.error);
    });

    // Record verified device capabilities
    let adapterInfo = { vendor: "unknown", architecture: "unknown", description: "unknown" };
    if (adapter.info) {
      adapterInfo = {
        vendor: adapter.info.vendor || "unknown",
        architecture: adapter.info.architecture || "unknown",
        description: adapter.info.description || "unknown",
      };
    }

    const capabilityRecord = {
      hostEnvironment: navigator.userAgent,
      webgpuSupported: true,
      adapter: adapterInfo,
      isFallbackAdapter: adapter.isFallbackAdapter || false,
      enabledFeatures: Array.from(device.features),
      limits: {
        maxTextureDimension2D: device.limits.maxTextureDimension2D,
        maxBufferSize: device.limits.maxBufferSize,
        maxBindGroups: device.limits.maxBindGroups,
        minUniformBufferOffsetAlignment: device.limits.minUniformBufferOffsetAlignment,
        minStorageBufferOffsetAlignment: device.limits.minStorageBufferOffsetAlignment,
      },
      adapterLimits: {
        maxTextureDimension2D: adapter.limits.maxTextureDimension2D,
        maxBufferSize: adapter.limits.maxBufferSize,
        maxBindGroups: adapter.limits.maxBindGroups,
        minUniformBufferOffsetAlignment: adapter.limits.minUniformBufferOffsetAlignment,
        minStorageBufferOffsetAlignment: adapter.limits.minStorageBufferOffsetAlignment,
      },
      requiredLimits: requiredLimits,
      preferredCanvasFormat: navigator.gpu.getPreferredCanvasFormat(),
    };

    // Publish only a fully verified device. Numeric IDs never retain residency
    // from the previous device, even when the new device reuses those IDs.
    this.publishDevice(adapter, device, capabilityRecord);

    return capabilityRecord;
  }

  publishDevice(adapter, device, capabilityRecord) {
    // Replacing a live device is different from losing it: its submitted work
    // and active mappings still own the old allocations until completion.
    for (const buffer of this.buffers.values()) this.retireResource(buffer);
    for (const texture of this.textures.values()) this.retireResource(texture);
    this.cancelDeviceWaits();
    this.clearDeviceResources();
    this.adapter = adapter;
    this.device = device;
    this.capabilityRecord = capabilityRecord;
    const generation = ++this.deviceGeneration;
    device.lost.then(() => {
      this.retiredDevices.add(device);
      this.finishDeviceRetirements(device, generation);
      // A late loss notification from a retired device must not clear its successor.
      if (this.device !== device || this.deviceGeneration !== generation) return;
      this.cancelDeviceWaits();
      this.clearDeviceResources();
      this.device = null;
      this.adapter = null;
      this.capabilityRecord = null;
      this.deviceGeneration++;
    });
  }

  /**
   * vqa.7 test seam that deterministically replaces a live device; never called by production paths.
   *
   * @param {GPUAdapter} adapter
   * @param {GPUDevice} device
   */
  installDeviceForTest(adapter, device) {
    this.publishDevice(adapter, device, null);
  }

  /**
   * Enforces synchronous push -> execute -> pop error scope discipline.
   * Interleaving or awaiting inside syncAction is strictly detected and rejected.
   */
  async withErrorScopes(kinds, syncAction) {
    if (this.errorScopeActive) {
      throw new Error(
        "Error-scope serialization violation: concurrent task attempted to interleave error scopes",
      );
    }

    this.errorScopeActive = true;
    const device = this.device;
    const deviceGeneration = this.deviceGeneration;
    if (!device) {
      this.errorScopeActive = false;
      throw new Error("Cannot execute error scopes: device not initialized");
    }

    let pushed = 0, syncResult, failure, failed = false;
    const checks = [];
    try {
      for (const kind of kinds) {
        device.pushErrorScope(kind);
        pushed++;
      }
      syncResult = syncAction();
      if (syncResult && typeof syncResult.then === "function") {
        void Promise.resolve(syncResult).catch(() => {});
        throw new Error(
          "Error-scope violation: syncAction returned a Promise. Awaits inside error-scope body are strictly forbidden",
        );
      }
    } catch (error) {
      failed = true;
      failure = error;
    } finally {
      while (pushed-- > 0) {
        try {
          const check = Promise.resolve(device.popErrorScope()).then(error => {
            if (error) throw new Error(`WebGPU error scope reported error: ${error.message || error}`);
          });
          checks.push(check);
        } catch (error) {
          if (!failed) { failed = true; failure = error; }
        }
      }
      this.errorScopeActive = false;
    }
    // A known decode or native validation failure is already conclusive.
    // Consume all scope results without waiting on a stalled sibling to fail.
    const validation = Promise.all(checks);
    if (failed) {
      void validation.catch(() => {});
      throw failure;
    }
    const stale = "WebGPU device changed before scoped work completed";
    await this.waitForDevice(validation, device, deviceGeneration, stale);
    if (this.device !== device || this.deviceGeneration !== deviceGeneration) throw new Error(stale);
    return syncResult;
  }

  /**
   * Decodes and executes a coarse checked packet binary buffer.
   *
   * Invariant: Command recording, canvas texture view acquisition, commandEncoder.finish(),
   * and queue.submit() all execute SYNCHRONOUSLY inside the pushed error scopes.
   * Error scopes are popped immediately after submit() and awaited afterwards.
   * onSubmitted runs synchronously after those pops. It observes issued queue
   * effects, not GPU completion or successful asynchronous validation.
   * Zero eval / new Function.
   */
  async executePacket(packetBytes, canvasContext = null, onSubmitted = null) {
    if (onSubmitted !== null && typeof onSubmitted !== "function") {
      throw new TypeError("onSubmitted must be a function or null");
    }
    if (!this.device) {
      throw new Error("Device not initialized");
    }

    ensureSafePacketBytes(packetBytes);

    const headerLen = 16;
    if (packetBytes.byteLength < headerLen) {
      throw new Error("Packet buffer too small for header");
    }

    const dataView = new DataView(
      packetBytes.buffer,
      packetBytes.byteOffset,
      packetBytes.byteLength,
    );

    const magic = dataView.getUint32(0, true);
    if (magic !== PACKET_MAGIC) {
      throw new Error(
        `Invalid packet magic: 0x${magic.toString(16)} (expected 0x${PACKET_MAGIC.toString(16)})`,
      );
    }

    const version = dataView.getUint16(4, true);
    if (version !== PACKET_VERSION) {
      throw new Error(`Unsupported packet version: ${version}`);
    }

    const commandCount = dataView.getUint32(8, true);
    const dataLen = dataView.getUint32(12, true);

    const dataBlockStart = packetBytes.byteLength - dataLen;
    if (dataBlockStart < headerLen) {
      throw new Error("Malformed packet: data payload overlaps header");
    }

    const dataPayload = packetBytes.subarray(dataBlockStart);

    // Native creation is synchronous, but validity is not. Later packets may
    // issue against provisional allocations, pipelines or bundles without yielding. Their
    // validation receipt must also await its producer. Keep the exact objects
    // so a late failure cannot remove a newer replacement using the same ID.
    const device = this.device;
    const deviceGeneration = this.deviceGeneration;
    const preparations = this.pendingPreparations;
    const writes = this.pendingWrites;
    const preparation = { promise: null };
    const dependencies = new Set();
    const created = [];
    const written = new Set();
    const encodedWrites = new Set();
    const publishPrepared = (cache, id, value) => {
      const previous = cache.get(id);
      if (previous !== value && (cache === this.buffers || cache === this.textures)) {
        this.retireResource(previous, device, deviceGeneration);
      }
      cache.set(id, value);
      preparations.set(value, preparation);
      created.push({ cache, id, value });
    };
    const usePrepared = (value, consumesContent = true) => {
      if (this.destroyedResources.has(value)) {
        throw new Error("Resource residency has already been retired");
      }
      const retirement = this.retiringResources.get(value);
      if (retirement) retirement.lastUse++;
      const producer = preparations.get(value);
      if (producer && producer !== preparation) dependencies.add(producer.promise);
      // Earlier encoded writes in this packet already captured any dependency
      // on old contents. A following read sees those writes, including a full
      // overwrite that intentionally recovered from a failed prior writer.
      const writer = consumesContent && !encodedWrites.has(value) && writes.get(value);
      if (writer && writer !== preparation) dependencies.add(writer.promise);
      return value;
    };
    const publishWrite = (value) => {
      writes.set(value, preparation);
      written.add(value);
    };
    // A full independent overwrite can recover valid storage after a failed
    // writer. Partial writes still depend on the untouched contents. Allocation
    // validity is always required, even when no old texels or bytes are read.
    const fullTextureWrite = (texture, mip, layer, width, height, layers) =>
      width > 0 && height > 0 && layers > 0 && mip === 0 && layer === 0 &&
      texture?.mipLevelCount === 1 && width === texture.width && height === texture.height &&
      layers === texture.depthOrArrayLayers;
    const fullBufferWrite = (buffer, offset, size) => size > 0 && offset === 0 && size === buffer?.size;
    const finishPreparation = (failed) => {
      for (const { cache, id, value } of created) {
        // Keep failed native identities invalid through aliases after the
        // original numeric ID is removed or reused for a new allocation.
        if (!failed && preparations.get(value) === preparation) preparations.delete(value);
        if (failed && this.device === device && this.deviceGeneration === deviceGeneration &&
            cache.get(id) === value) {
          cache.delete(id);
          if (cache === this.buffers) this.bufferEpochs.delete(id);
          if (cache === this.textures && this.lastRenderTargetId === id) this.lastRenderTargetId = null;
        }
        // Even a displaced allocation remains owned by its failed producer.
        // Detach all failed cache entries before reconsidering their pins.
        if (failed && (cache === this.buffers || cache === this.textures)) {
          this.retireResource(value, device, deviceGeneration);
        }
      }
      created.length = 0;
      for (const value of written) {
        // A later overwrite may already own this object. Never erase its receipt.
        if (!failed && writes.get(value) === preparation) writes.delete(value);
      }
      written.clear();
      this.flushRetirements();
    };

    // Synchronous execution block inside error scopes
    let submitted = false;
    const completion = this.withErrorScopes(["validation", "out-of-memory"], () => {
      // Upfront uploads precede all encoded work. Once recording starts, uploads
      // must occupy their packet position so earlier reads see the earlier bytes.
      let commandEncoder = null;
      const encoder = () => (commandEncoder ??= device.createCommandEncoder());
      const stagingBuffers = [];
      const encodedEpochs = new Map();
      try {
        let cursor = headerLen;
        let currentPassEncoder = null;
        let currentPassTargetKey = null;
        let currentPassSampleCount = 1;
        let currentMrtLayout = null;
        let frameCanvasTexture = null;
        let frameCanvasView = null;
        let pendingDrawParameters = null;
        let pendingIndexedDrawParameters = null;
        let pendingIndirectDrawParameters = null;
        const pendingParameterName = () => pendingIndirectDrawParameters?.name ||
          (pendingIndexedDrawParameters ? "SetIndexedDrawParameters" : "SetDrawParameters");
        let passState = {
          pipelineId: null,
          uniformBufferId: null,
          dynamicOffset: null,
          vertexBufferId: null,
          boundPipelineId: null,
        };
        // Per-executePacket bind-group cache keyed by pipelineRecord -> (GPUBuffer | null) -> GPUBindGroup.
        // Descriptors use buffer offset 0 with dynamicOffset supplied at setBindGroup time.
        const packetBindGroups = new Map();

        const indirectDrawParameters = (bufferId, offsetBig, argumentBytes, name) => {
          if (offsetBig + BigInt(argumentBytes) > BigInt(Number.MAX_SAFE_INTEGER)) {
            throw new RangeError(`${name}: argument range exceeds Number.MAX_SAFE_INTEGER`);
          }
          const offset = Number(offsetBig);
          if (offset % 4 !== 0) throw new RangeError(`${name}: argument offset must be aligned to 4 bytes`);
          const buffer = usePrepared(this.buffers.get(bufferId));
          if (bufferId === 0 || !buffer) throw new Error(`${name}: unknown indirect bufferId ${bufferId}`);
          if (!(buffer.usage & 0x0100) ||
              (buffer.mapState !== undefined && buffer.mapState !== "unmapped")) {
            throw new Error(`${name}: argument buffer requires INDIRECT usage and an unmapped state`);
          }
          if (offset + argumentBytes > buffer.size) throw new RangeError(`${name}: argument range exceeds the buffer bounds`);
          return { name, buffer, offset };
        };
        const issueDraw = (count, parameters, indexed, indirect) => {
          // Argument counts stay on the GPU. WebGPU requires firstInstance = 0
          // unless the device negotiated "indirect-first-instance"; retain its
          // native behavior without inspecting arguments or a CPU fallback.
          if (!indexed) {
            if (indirect) currentPassEncoder.drawIndirect(indirect.buffer, indirect.offset);
            else currentPassEncoder.draw(count, ...parameters);
            return;
          }
          // Both operands are u32, so this calculation is exact in a JS number.
          // The index binding size may contain a trailing partial index.
          if (!indirect && (indexed.firstIndex + count) * indexed.indexWidth > indexed.size) {
            throw new RangeError("DrawIndexed: index range exceeds the bound buffer slice");
          }
          // Bind on every indexed draw: executeBundles resets index bindings,
          // and a following ordinary draw must not inherit indexed parameters.
          currentPassEncoder.setIndexBuffer(
            indexed.buffer, indexed.format, indexed.offset, indexed.size,
          );
          if (indirect) {
            currentPassEncoder.drawIndexedIndirect(indirect.buffer, indirect.offset);
          } else {
            currentPassEncoder.drawIndexed(
              count, indexed.instanceCount, indexed.firstIndex,
              indexed.baseVertex, indexed.firstInstance,
            );
          }
        };

        const colorFormat = (code) => {
          if (code === 0) return this.capabilityRecord?.preferredCanvasFormat || "bgra8unorm";
          if (code === 1) return "bgra8unorm";
          if (code === 2) return "rgba8unorm";
          throw new Error("Invalid MRT color formatCode: " + code);
        };
        const validateMrtCount = (count, bytesPerColor, name) => {
          if (count < 1 || count > (device.limits.maxColorAttachments ?? 8)) {
            throw new Error(name + ": color count exceeds the device attachment limit");
          }
          if (cursor + count * bytesPerColor > dataBlockStart) {
            throw new Error("Truncated " + name + " color attachments");
          }
        };
        // The same binding cache and indexed/indirect issuer serve every
        // attachment layout. executeBundles resets this state for all of them.
        const drawWithBindings = (pipelineRecord, pipelineId, vertexBufferId, vertexCount,
          dynamicOffset, uniformBufferId, drawParameters, indexedParameters, indirectParameters, name) => {
          if (passState.pipelineId !== pipelineId) {
            currentPassEncoder.setPipeline(pipelineRecord.pipeline);
            passState.pipelineId = pipelineId;
            // The new pipeline may require a different layout or binding size
            // even when the underlying buffer and dynamic offset are unchanged.
            passState.uniformBufferId = null;
            passState.dynamicOffset = null;
            passState.boundPipelineId = null;
          }

          const hasUniform = pipelineRecord.hasUniformBuffer;
          const isTextured = Boolean(
            pipelineRecord.isTextured || (pipelineRecord.texture && pipelineRecord.sampler),
          );
          if (isTextured) usePrepared(pipelineRecord.texture);
          if (hasUniform || isTextured) {
            const needsRebind = hasUniform
              ? passState.uniformBufferId !== uniformBufferId ||
                passState.dynamicOffset !== dynamicOffset ||
                passState.boundPipelineId !== pipelineId
              : passState.boundPipelineId !== pipelineId;
            if (needsRebind) {
              let uniformBuf = null;
              if (hasUniform) {
                uniformBuf = usePrepared(this.buffers.get(uniformBufferId));
                if (!uniformBuf) {
                  throw new Error(
                    `${name}: uniform buffer ${uniformBufferId} missing for pipeline`,
                  );
                }
              }

              let pipelineBindGroups = packetBindGroups.get(pipelineRecord);
              if (!pipelineBindGroups) {
                pipelineBindGroups = new Map();
                packetBindGroups.set(pipelineRecord, pipelineBindGroups);
              }

              let bindGroup = pipelineBindGroups.get(uniformBuf);
              if (!bindGroup) {
                const bindGroupEntries = [];
                if (hasUniform) {
                  bindGroupEntries.push({
                    binding: 0,
                    resource: {
                      buffer: uniformBuf,
                      offset: 0,
                      size: pipelineRecord.uniformSize || 48,
                    },
                  });
                }
                if (isTextured) {
                  bindGroupEntries.push(
                    {
                      binding: 1,
                      resource:
                        pipelineRecord.textureView || pipelineRecord.texture.createView(),
                    },
                    {
                      binding: 2,
                      resource: pipelineRecord.sampler,
                    },
                  );
                }
                bindGroup = this.device.createBindGroup({
                  layout: pipelineRecord.bindGroupLayout,
                  entries: bindGroupEntries,
                });
                pipelineBindGroups.set(uniformBuf, bindGroup);
              }

              if (hasUniform) {
                currentPassEncoder.setBindGroup(0, bindGroup, [dynamicOffset]);
                passState.uniformBufferId = uniformBufferId;
                passState.dynamicOffset = dynamicOffset;
              } else {
                currentPassEncoder.setBindGroup(0, bindGroup);
              }
              passState.boundPipelineId = pipelineId;
            }
          }

          if (vertexBufferId > 0) {
            if (passState.vertexBufferId !== vertexBufferId) {
              const vb = usePrepared(this.buffers.get(vertexBufferId));
              if (!vb) {
                throw new Error(`${name}: unknown vertexBufferId ${vertexBufferId}`);
              }
              currentPassEncoder.setVertexBuffer(0, vb);
              passState.vertexBufferId = vertexBufferId;
            }
          }

          issueDraw(vertexCount, drawParameters, indexedParameters, indirectParameters);
        };

        const getCanvasView = () => {
          if (!frameCanvasView && canvasContext) {
            frameCanvasTexture = canvasContext.getCurrentTexture();
            frameCanvasView = frameCanvasTexture.createView();
          }
          return frameCanvasView;
        };

        const closeActivePass = () => {
          if (currentPassEncoder) {
            currentPassEncoder.end();
            currentPassEncoder = null;
            currentPassTargetKey = null;
            currentPassSampleCount = 1;
            currentMrtLayout = null;
            passState = {
              pipelineId: null,
              uniformBufferId: null,
              dynamicOffset: null,
              vertexBufferId: null,
              boundPipelineId: null,
            };
          }
        };

        for (let i = 0; i < commandCount; i++) {
          if (cursor + 2 > dataBlockStart) {
            throw new Error(`Truncated command at index ${i}: cursor exceeded command block`);
          }

          const opcode = dataView.getUint16(cursor, true);
          cursor += 2;
          if (
            (pendingDrawParameters || pendingIndexedDrawParameters || pendingIndirectDrawParameters) &&
            opcode !== OPCODE_RENDER_PASS &&
            opcode !== OPCODE_RENDER_PASS_DEPTH &&
            opcode !== OPCODE_RENDER_PASS_RESOLVE &&
            opcode !== OPCODE_RENDER_PASS_DEPTH_RESOLVE &&
            opcode !== OPCODE_RENDER_PASS_MRT
          ) {
            throw new Error(
              `${pendingParameterName()} must immediately precede a render-pass draw command`,
            );
          }

          switch (opcode) {
            case OPCODE_RELEASE_RESOURCE: {
              closeActivePass();
              if (cursor + 8 > dataBlockStart) {
                throw new Error("Truncated RELEASE_RESOURCE fields at command " + i);
              }
              const kind = dataView.getUint32(cursor, true);
              const id = dataView.getUint32(cursor + 4, true);
              cursor += 8;
              const cache = [this.buffers, this.textures, this.pipelines, this.computePipelines, this.bundles][kind];
              if (!cache) throw new Error("ReleaseResource: invalid resource kind " + kind);
              const value = cache.get(id);
              cache.delete(id);
              if (kind === 0) {
                this.bufferEpochs.delete(id);
                encodedEpochs.delete(id);
              }
              if (kind === 1 && this.lastRenderTargetId === id) this.lastRenderTargetId = null;
              if (kind === 0 || kind === 1) this.retireResource(value, device, deviceGeneration);
              break;
            }

            case OPCODE_CREATE_BUFFER: {
              closeActivePass();
              if (cursor + 12 > dataBlockStart) {
                throw new Error(`Truncated CREATE_BUFFER fields at command ${i}`);
              }
              const bufferId = dataView.getUint32(cursor, true);
              const size = dataView.getUint32(cursor + 4, true);
              const usage = dataView.getUint32(cursor + 8, true);
              cursor += 12;

              const alignedSize = Math.ceil(Math.max(size, 16) / 4) * 4;
              const buffer = this.device.createBuffer({
                size: alignedSize,
                usage: usage,
              });
              publishPrepared(this.buffers, bufferId, buffer);
              this.bufferEpochs.delete(bufferId);
              encodedEpochs.delete(bufferId);
              break;
            }

            case OPCODE_WRITE_BUFFER: {
              closeActivePass();
              if (cursor + 16 > dataBlockStart) {
                throw new Error(`Truncated WRITE_BUFFER fields at command ${i}`);
              }
              const bufferId = dataView.getUint32(cursor, true);
              const offset = dataView.getUint32(cursor + 4, true);
              const dataOffset = dataView.getUint32(cursor + 8, true);
              const dataLength = dataView.getUint32(cursor + 12, true);
              cursor += 16;

              const buffer = this.buffers.get(bufferId);
              if (!buffer) {
                throw new Error(`WriteBuffer: unknown bufferId ${bufferId}`);
              }
              usePrepared(buffer, !fullBufferWrite(buffer, offset, dataLength));
              if (dataOffset + dataLength > dataPayload.byteLength) {
                throw new Error(
                  `WriteBuffer: data slice out of bounds (offset ${dataOffset} + len ${dataLength} > payload ${dataPayload.byteLength})`,
                );
              }

              const chunk = dataPayload.subarray(dataOffset, dataOffset + dataLength);
              if (isDetached(chunk)) {
                throw new Error("WriteBuffer: data slice is detached");
              }
              if (!commandEncoder) {
                device.queue.writeBuffer(buffer, offset, chunk);
                if (dataLength) {
                  this.bufferEpochs.delete(bufferId);
                  publishWrite(buffer);
                }
              } else {
                if (offset % 4 !== 0 || dataLength % 4 !== 0 || offset + dataLength > buffer.size)
                  throw new RangeError("WriteBuffer: copy must be aligned and fit in the destination");
                const stagingBuffer = device.createBuffer({
                  size: Math.max(dataLength, 4),
                  usage: GPUBufferUsage.COPY_SRC,
                  mappedAtCreation: true,
                });
                stagingBuffers.push(stagingBuffer);
                new Uint8Array(stagingBuffer.getMappedRange()).set(chunk);
                stagingBuffer.unmap();
                commandEncoder.copyBufferToBuffer(stagingBuffer, 0, buffer, offset, dataLength);
                if (dataLength) {
                  encodedEpochs.set(bufferId, { epochHi: 0, epochLo: 0, preparation });
                  encodedWrites.add(buffer);
                }
              }
              break;
            }

            case OPCODE_CREATE_TEXTURE:
            case OPCODE_CREATE_TEXTURE_MULTISAMPLED: {
              closeActivePass();
              const isMultisampledCommand = opcode === OPCODE_CREATE_TEXTURE_MULTISAMPLED;
              const fieldBytes = isMultisampledCommand ? 24 : 20;
              if (cursor + fieldBytes > dataBlockStart) {
                throw new Error(`Truncated CREATE_TEXTURE fields at command ${i}`);
              }
              const textureId = dataView.getUint32(cursor, true);
              const width = dataView.getUint32(cursor + 4, true);
              const height = dataView.getUint32(cursor + 8, true);
              const formatCode = dataView.getUint32(cursor + 12, true);
              const usage = dataView.getUint32(cursor + 16, true);
              const sampleCount = isMultisampledCommand ? dataView.getUint32(cursor + 20, true) : 1;
              cursor += fieldBytes;
              if (sampleCount !== 1 && sampleCount !== 4) {
                throw new Error(`CreateTexture: unsupported sample count ${sampleCount}`);
              }

              let format;
              let isDepth = false;
              if (formatCode === 1) {
                format = "bgra8unorm";
              } else if (formatCode === 2) {
                format = "rgba8unorm";
              } else if (formatCode === 3) {
                format = "depth24plus";
                isDepth = true;
              } else if (formatCode === 4) {
                format = "depth32float";
                isDepth = true;
              } else {
                throw new Error(`Invalid texture formatCode: ${formatCode}`);
              }

              const texture = this.device.createTexture({
                size: [width, height, 1],
                format: format,
                usage: usage,
                sampleCount,
              });
              publishPrepared(this.textures, textureId, texture);
              if (!isDepth) {
                this.lastRenderTargetId = textureId;
              }
              break;
            }

            case OPCODE_WRITE_TEXTURE: {
              closeActivePass();
              if (cursor + 24 > dataBlockStart) {
                throw new Error(`Truncated WRITE_TEXTURE fields at command ${i}`);
              }
              const textureId = dataView.getUint32(cursor, true);
              const width = dataView.getUint32(cursor + 4, true);
              const height = dataView.getUint32(cursor + 8, true);
              const bytesPerRow = dataView.getUint32(cursor + 12, true);
              const dataOffset = dataView.getUint32(cursor + 16, true);
              const dataLength = dataView.getUint32(cursor + 20, true);
              cursor += 24;

              const texture = this.textures.get(textureId);
              if (!texture) {
                throw new Error(`WriteTexture: unknown textureId ${textureId}`);
              }
              usePrepared(texture, !fullTextureWrite(texture, 0, 0, width, height, 1));

              const format = texture.format;
              if (format !== "rgba8unorm" && format !== "bgra8unorm") {
                throw new Error(`WriteTexture: unsupported texture format ${format}`);
              }

              if (width === 0 || height === 0) {
                throw new Error(`WriteTexture: invalid texture dimensions ${width}x${height}`);
              }
              const bytesPerTexel = 4;
              const minRowBytes = width * bytesPerTexel;
              if (bytesPerRow < minRowBytes) {
                throw new Error(
                  `WriteTexture: bytesPerRow ${bytesPerRow} less than row width ${minRowBytes}`,
                );
              }
              const minDataLength =
                height > 1 ? (height - 1) * bytesPerRow + minRowBytes : minRowBytes;
              if (dataLength < minDataLength) {
                throw new Error(
                  `WriteTexture: dataLength ${dataLength} insufficient for dimensions ${width}x${height} and bytesPerRow ${bytesPerRow}`,
                );
              }

              if (dataOffset + dataLength > dataPayload.byteLength) {
                throw new Error(
                  `WriteTexture: data slice out of bounds (offset ${dataOffset} + len ${dataLength} > payload ${dataPayload.byteLength})`,
                );
              }

              const chunk = dataPayload.subarray(dataOffset, dataOffset + dataLength);
              if (isDetached(chunk)) {
                throw new Error("WriteTexture: data slice is detached");
              }

              const alignedBytesPerRow = Math.ceil(minRowBytes / 256) * 256;
              const stagingBufferSize = Math.max(alignedBytesPerRow * height, 16);

              const stagingBuffer = this.device.createBuffer({
                size: stagingBufferSize,
                usage: GPUBufferUsage.COPY_SRC,
                mappedAtCreation: true,
              });
              stagingBuffers.push(stagingBuffer);
              const mapped = new Uint8Array(stagingBuffer.getMappedRange());
              for (let r = 0; r < height; r++) {
                const srcRowStart = r * bytesPerRow;
                const dstRowStart = r * alignedBytesPerRow;
                mapped.set(chunk.subarray(srcRowStart, srcRowStart + minRowBytes), dstRowStart);
              }
              stagingBuffer.unmap();

              encoder().copyBufferToTexture(
                {
                  buffer: stagingBuffer,
                  offset: 0,
                  bytesPerRow: alignedBytesPerRow,
                  rowsPerImage: height,
                },
                { texture: texture },
                [width, height, 1],
              );
              if (width > 0 && height > 0) encodedWrites.add(texture);
              break;
            }

            case OPCODE_CREATE_PIPELINE:
            case OPCODE_CREATE_PIPELINE_CULL:
            case OPCODE_CREATE_PIPELINE_MULTISAMPLED: {
              closeActivePass();
              const hasCullFields = opcode === OPCODE_CREATE_PIPELINE_CULL;
              const hasSampleCount = opcode === OPCODE_CREATE_PIPELINE_MULTISAMPLED;
              const expectedHeaderSize = hasCullFields ? 40 : hasSampleCount ? 36 : 32;
              if (cursor + expectedHeaderSize > dataBlockStart) {
                throw new Error(`Truncated CREATE_PIPELINE fields at command ${i}`);
              }
              const pipelineId = dataView.getUint32(cursor, true);
              const codeOffset = dataView.getUint32(cursor + 4, true);
              const codeLen = dataView.getUint32(cursor + 8, true);
              const formatCode = dataView.getUint32(cursor + 12, true);
              const hasVertexBuffer = dataView.getUint32(cursor + 16, true) === 1;
              const hasUniformBuffer = dataView.getUint32(cursor + 20, true) === 1;
              const explicitUniformSize = dataView.getUint32(cursor + 24, true);
              const explicitVertexStride = dataView.getUint32(cursor + 28, true);
              const sampleCount = hasSampleCount ? dataView.getUint32(cursor + 32, true) : 1;
              if (sampleCount !== 1 && sampleCount !== 4) {
                throw new Error(`CreatePipeline: unsupported sample count ${sampleCount}`);
              }
              let cullModeCode = 0;
              let frontFaceCode = 0;
              if (hasCullFields) {
                cullModeCode = dataView.getUint32(cursor + 32, true);
                frontFaceCode = dataView.getUint32(cursor + 36, true);
              }
              cursor += expectedHeaderSize;

              if (cullModeCode > 2 || !(cullModeCode in CULL_MODE_NAMES)) {
                throw new Error(`CreatePipeline: invalid cull_mode ${cullModeCode}`);
              }
              const cullMode = CULL_MODE_NAMES[cullModeCode];

              if (frontFaceCode > 1 || !(frontFaceCode in FRONT_FACE_NAMES)) {
                throw new Error(`CreatePipeline: invalid front_face ${frontFaceCode}`);
              }
              const frontFace = FRONT_FACE_NAMES[frontFaceCode];

              if (codeOffset + codeLen > dataPayload.byteLength) {
                throw new Error(
                  `CreatePipeline: shader code slice out of bounds (offset ${codeOffset} + len ${codeLen} > payload ${dataPayload.byteLength})`,
                );
              }

              let format;
              if (formatCode === 0) {
                format = this.capabilityRecord?.preferredCanvasFormat || "bgra8unorm";
              } else if (formatCode === 1) {
                format = "bgra8unorm";
              } else if (formatCode === 2) {
                format = "rgba8unorm";
              } else {
                throw new Error(`Invalid pipeline target formatCode: ${formatCode}`);
              }

              const codeBytes = dataPayload.subarray(codeOffset, codeOffset + codeLen);
              const shaderCode = new TextDecoder().decode(codeBytes);

              const shaderModule = this.device.createShaderModule({ code: shaderCode });

              const uniformSize =
                explicitUniformSize > 0 ? explicitUniformSize : hasUniformBuffer ? 48 : 0;

              let bindGroupLayout = null;
              if (hasUniformBuffer) {
                bindGroupLayout = this.device.createBindGroupLayout({
                  entries: [
                    {
                      binding: 0,
                      visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
                      buffer: {
                        type: "uniform",
                        hasDynamicOffset: true,
                        minBindingSize: uniformSize,
                      },
                    },
                  ],
                });
              }

              const pipelineLayout = this.device.createPipelineLayout({
                bindGroupLayouts: bindGroupLayout ? [bindGroupLayout] : [],
              });

              // Default layout matches f3d_core::layout::VERTEX_POS_UV_STRIDE (20 bytes: pos vec3<f32> at 0 + uv vec2<f32> at 12)
              const vertexStride = explicitVertexStride > 0 ? explicitVertexStride : 20;
              const vertexBuffers = hasVertexBuffer
                ? [
                    {
                      arrayStride: vertexStride,
                      attributes:
                        vertexStride === 32
                          ? [
                              { shaderLocation: 0, offset: 0, format: "float32x3" },
                              { shaderLocation: 1, offset: 12, format: "float32x3" },
                              { shaderLocation: 2, offset: 24, format: "float32x2" },
                            ]
                          : [
                              { shaderLocation: 0, offset: 0, format: "float32x3" },
                              {
                                shaderLocation: 1,
                                offset: 12,
                                format: vertexStride === 28 ? "float32x4" : "float32x2",
                              },
                            ],
                    },
                  ]
                : [];

              const pipeline = this.device.createRenderPipeline({
                layout: pipelineLayout,
                vertex: {
                  module: shaderModule,
                  entryPoint: "vs_main",
                  buffers: vertexBuffers,
                },
                fragment: {
                  module: shaderModule,
                  entryPoint: "fs_main",
                  targets: [{ format: format }],
                },
                primitive: {
                  topology: "triangle-list",
                  cullMode,
                  frontFace,
                },
                multisample: { count: sampleCount },
              });

              publishPrepared(this.pipelines, pipelineId, {
                pipeline,
                bindGroupLayout,
                hasUniformBuffer,
                uniformSize,
                hasDepth: false,
                sampleCount,
              });
              break;
            }

            case OPCODE_CREATE_PIPELINE_MRT:
            case OPCODE_CREATE_PIPELINE_DEPTH:
            case OPCODE_CREATE_PIPELINE_DEPTH_CULL:
            case OPCODE_CREATE_PIPELINE_DEPTH_CULL_COLOR:
            case OPCODE_CREATE_PIPELINE_DEPTH_MULTISAMPLED: {
              closeActivePass();
              const isMrt = opcode === OPCODE_CREATE_PIPELINE_MRT;
              const hasSampleCount = isMrt || opcode === OPCODE_CREATE_PIPELINE_DEPTH_MULTISAMPLED;
              const hasColorFields = opcode === OPCODE_CREATE_PIPELINE_DEPTH_CULL_COLOR || hasSampleCount;
              const hasCullFields = opcode === OPCODE_CREATE_PIPELINE_DEPTH_CULL || hasColorFields;
              const expectedHeaderSize = isMrt ? 56 : hasSampleCount ? 60 : hasColorFields ? 56 : hasCullFields ? 52 : 44;
              if (cursor + expectedHeaderSize > dataBlockStart) {
                throw new Error(`Truncated CREATE_PIPELINE_DEPTH fields at command ${i}`);
              }
              const pipelineId = dataView.getUint32(cursor, true);
              const codeOffset = dataView.getUint32(cursor + 4, true);
              const codeLen = dataView.getUint32(cursor + 8, true);
              const formatCode = dataView.getUint32(cursor + 12, true);
              const hasVertexBuffer = dataView.getUint32(cursor + 16, true) === 1;
              const hasUniformBuffer = dataView.getUint32(cursor + 20, true) === 1;
              const explicitUniformSize = dataView.getUint32(cursor + 24, true);
              const explicitVertexStride = dataView.getUint32(cursor + 28, true);
              const depthFormatCode = dataView.getUint32(cursor + 32, true);
              const depthWriteEnabled = dataView.getUint32(cursor + 36, true) === 1;
              const depthCompareCode = dataView.getUint32(cursor + 40, true);
              let cullModeCode = 0;
              let frontFaceCode = 0;
              let writeMask = 0xf;
              if (hasCullFields) {
                cullModeCode = dataView.getUint32(cursor + 44, true);
                frontFaceCode = dataView.getUint32(cursor + 48, true);
              }
              if (hasColorFields && !isMrt) {
                writeMask = dataView.getUint32(cursor + 52, true);
              }
              const sampleCount = hasSampleCount ? dataView.getUint32(cursor + (isMrt ? 52 : 56), true) : 1;
              if (sampleCount !== 1 && sampleCount !== 4) {
                throw new Error(`CreatePipelineDepth: unsupported sample count ${sampleCount}`);
              }
              cursor += expectedHeaderSize;
              const colorTargets = [];
              if (isMrt) {
                validateMrtCount(formatCode, 8, "CreatePipelineMrt");
                for (let color = 0; color < formatCode; color++) {
                  const format = colorFormat(dataView.getUint32(cursor, true));
                  const mask = dataView.getUint32(cursor + 4, true);
                  if (mask > 0xf) throw new Error("CreatePipelineMrt: invalid color write mask");
                  colorTargets.push({ format, writeMask: mask });
                  cursor += 8;
                }
              }

              if (cullModeCode > 2 || !(cullModeCode in CULL_MODE_NAMES)) {
                throw new Error(`CreatePipelineDepth: invalid cull_mode ${cullModeCode}`);
              }
              const cullMode = CULL_MODE_NAMES[cullModeCode];

              if (frontFaceCode > 1 || !(frontFaceCode in FRONT_FACE_NAMES)) {
                throw new Error(`CreatePipelineDepth: invalid front_face ${frontFaceCode}`);
              }
              const frontFace = FRONT_FACE_NAMES[frontFaceCode];

              if (codeOffset + codeLen > dataPayload.byteLength) {
                throw new Error(
                  `CreatePipelineDepth: shader code slice out of bounds (offset ${codeOffset} + len ${codeLen} > payload ${dataPayload.byteLength})`,
                );
              }

              const depthOnly = !isMrt && formatCode === TARGET_FORMAT_DEPTH_ONLY;
              let format;
              if (!isMrt) {
                if (formatCode === 0) format = this.capabilityRecord?.preferredCanvasFormat || "bgra8unorm";
                else if (formatCode === 1) format = "bgra8unorm";
                else if (formatCode === 2) format = "rgba8unorm";
                else if (!depthOnly) throw new Error("Invalid pipeline target formatCode: " + formatCode);
              }

              let depthFormat;
              if (isMrt && depthFormatCode === 0) {
                if (depthWriteEnabled || depthCompareCode !== 0) {
                  throw new Error("CreatePipelineMrt: absent depth format requires disabled depth writes and comparison");
                }
              } else if (depthFormatCode === 3) {
                depthFormat = "depth24plus";
              } else if (depthFormatCode === 4) {
                depthFormat = "depth32float";
              } else {
                throw new Error(`CreatePipelineDepth: invalid depth formatCode ${depthFormatCode}`);
              }

              if (depthFormat && (depthCompareCode < 1 || depthCompareCode > 8)) {
                throw new Error(
                  `CreatePipelineDepth: invalid depth_compare code ${depthCompareCode}`,
                );
              }
              const depthCompare = DEPTH_COMPARE_NAMES[depthCompareCode];

              const codeBytes = dataPayload.subarray(codeOffset, codeOffset + codeLen);
              const shaderCode = new TextDecoder().decode(codeBytes);

              const shaderModule = this.device.createShaderModule({ code: shaderCode });

              const uniformSize =
                explicitUniformSize > 0 ? explicitUniformSize : hasUniformBuffer ? 48 : 0;

              let bindGroupLayout = null;
              if (hasUniformBuffer) {
                bindGroupLayout = this.device.createBindGroupLayout({
                  entries: [
                    {
                      binding: 0,
                      visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
                      buffer: {
                        type: "uniform",
                        hasDynamicOffset: true,
                        minBindingSize: uniformSize,
                      },
                    },
                  ],
                });
              }

              const pipelineLayout = this.device.createPipelineLayout({
                bindGroupLayouts: bindGroupLayout ? [bindGroupLayout] : [],
              });

              const vertexStride = explicitVertexStride > 0 ? explicitVertexStride : 20;
              const vertexBuffers = hasVertexBuffer
                ? [
                    {
                      arrayStride: vertexStride,
                      attributes:
                        vertexStride === 32
                          ? [
                              { shaderLocation: 0, offset: 0, format: "float32x3" },
                              { shaderLocation: 1, offset: 12, format: "float32x3" },
                              { shaderLocation: 2, offset: 24, format: "float32x2" },
                            ]
                          : [
                              { shaderLocation: 0, offset: 0, format: "float32x3" },
                              {
                                shaderLocation: 1,
                                offset: 12,
                                format: vertexStride === 28 ? "float32x4" : "float32x2",
                              },
                            ],
                    },
                  ]
                : [];

              const pipeline = this.device.createRenderPipeline({
                layout: pipelineLayout,
                vertex: {
                  module: shaderModule,
                  entryPoint: "vs_main",
                  buffers: vertexBuffers,
                },
                fragment: {
                  module: shaderModule,
                  entryPoint: "fs_main",
                  // Keep the fragment stage: discard and frag_depth still affect depth-only passes.
                  targets: isMrt ? colorTargets : depthOnly ? [] : [{ format: format, writeMask: writeMask }],
                },
                primitive: {
                  topology: "triangle-list",
                  cullMode,
                  frontFace,
                },
                depthStencil: depthFormat ? {
                  format: depthFormat,
                  depthWriteEnabled: depthWriteEnabled,
                  depthCompare: depthCompare,
                } : undefined,
                multisample: { count: sampleCount },
              });

              publishPrepared(this.pipelines, pipelineId, {
                pipeline,
                bindGroupLayout,
                hasUniformBuffer,
                uniformSize,
                hasDepth: Boolean(depthFormat),
                colorFormats: isMrt ? colorTargets.map(target => target.format) : undefined,
                depthOnly,
                depthFormat,
                depthWriteEnabled,
                depthCompare,
                cullMode,
                frontFace,
                writeMask,
                sampleCount,
              });
              break;
            }

            case OPCODE_CREATE_PIPELINE_TEXTURED: {
              closeActivePass();
              if (cursor + 44 > dataBlockStart) {
                throw new Error(`Truncated CREATE_PIPELINE_TEXTURED fields at command ${i}`);
              }
              const pipelineId = dataView.getUint32(cursor, true);
              const codeOffset = dataView.getUint32(cursor + 4, true);
              const codeLen = dataView.getUint32(cursor + 8, true);
              const formatCode = dataView.getUint32(cursor + 12, true);
              const hasVertexBuffer = dataView.getUint32(cursor + 16, true) === 1;
              const hasUniformBuffer = dataView.getUint32(cursor + 20, true) === 1;
              const explicitUniformSize = dataView.getUint32(cursor + 24, true);
              const explicitVertexStride = dataView.getUint32(cursor + 28, true);
              const textureId = dataView.getUint32(cursor + 32, true);
              const samplerFilterCode = dataView.getUint32(cursor + 36, true);
              const addressModeCode = dataView.getUint32(cursor + 40, true);
              cursor += 44;

              if (samplerFilterCode > 1 || !(samplerFilterCode in SAMPLER_FILTER_NAMES)) {
                throw new Error(
                  `CreatePipelineTextured: invalid sampler_filter ${samplerFilterCode}`,
                );
              }
              const samplerFilter = SAMPLER_FILTER_NAMES[samplerFilterCode];

              if (addressModeCode > 1 || !(addressModeCode in ADDRESS_MODE_NAMES)) {
                throw new Error(`CreatePipelineTextured: invalid address_mode ${addressModeCode}`);
              }
              const addressMode = ADDRESS_MODE_NAMES[addressModeCode];

              const texture = usePrepared(this.textures.get(textureId), false);
              if (!texture) {
                throw new Error(`CreatePipelineTextured: unknown textureId ${textureId}`);
              }

              if (codeOffset + codeLen > dataPayload.byteLength) {
                throw new Error(
                  `CreatePipelineTextured: shader code slice out of bounds (offset ${codeOffset} + len ${codeLen} > payload ${dataPayload.byteLength})`,
                );
              }

              let format;
              if (formatCode === 0) {
                format = this.capabilityRecord?.preferredCanvasFormat || "bgra8unorm";
              } else if (formatCode === 1) {
                format = "bgra8unorm";
              } else if (formatCode === 2) {
                format = "rgba8unorm";
              } else {
                throw new Error(`Invalid pipeline target formatCode: ${formatCode}`);
              }

              const codeBytes = dataPayload.subarray(codeOffset, codeOffset + codeLen);
              const shaderCode = new TextDecoder().decode(codeBytes);

              const shaderModule = this.device.createShaderModule({ code: shaderCode });

              const uniformSize =
                explicitUniformSize > 0 ? explicitUniformSize : hasUniformBuffer ? 48 : 0;

              const sampler = this.device.createSampler({
                magFilter: samplerFilter,
                minFilter: samplerFilter,
                addressModeU: addressMode,
                addressModeV: addressMode,
              });

              const bindGroupLayoutEntries = [];
              if (hasUniformBuffer) {
                bindGroupLayoutEntries.push({
                  binding: 0,
                  visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
                  buffer: {
                    type: "uniform",
                    hasDynamicOffset: true,
                    minBindingSize: uniformSize,
                  },
                });
              }
              bindGroupLayoutEntries.push(
                {
                  binding: 1,
                  visibility: GPUShaderStage.FRAGMENT,
                  texture: {
                    sampleType: "float",
                    viewDimension: "2d",
                    multisampled: false,
                  },
                },
                {
                  binding: 2,
                  visibility: GPUShaderStage.FRAGMENT,
                  sampler: {
                    type: "filtering",
                  },
                },
              );

              const bindGroupLayout = this.device.createBindGroupLayout({
                entries: bindGroupLayoutEntries,
              });

              const pipelineLayout = this.device.createPipelineLayout({
                bindGroupLayouts: [bindGroupLayout],
              });

              const vertexStride = explicitVertexStride > 0 ? explicitVertexStride : 20;
              const vertexBuffers = hasVertexBuffer
                ? [
                    {
                      arrayStride: vertexStride,
                      attributes:
                        vertexStride === 32
                          ? [
                              { shaderLocation: 0, offset: 0, format: "float32x3" },
                              { shaderLocation: 1, offset: 12, format: "float32x3" },
                              { shaderLocation: 2, offset: 24, format: "float32x2" },
                            ]
                          : [
                              { shaderLocation: 0, offset: 0, format: "float32x3" },
                              {
                                shaderLocation: 1,
                                offset: 12,
                                format: vertexStride === 28 ? "float32x4" : "float32x2",
                              },
                            ],
                    },
                  ]
                : [];

              const pipeline = this.device.createRenderPipeline({
                layout: pipelineLayout,
                vertex: {
                  module: shaderModule,
                  entryPoint: "vs_main",
                  buffers: vertexBuffers,
                },
                fragment: {
                  module: shaderModule,
                  entryPoint: "fs_main",
                  targets: [{ format: format }],
                },
                primitive: {
                  topology: "triangle-list",
                  cullMode: "none",
                  frontFace: "ccw",
                },
              });

              publishPrepared(this.pipelines, pipelineId, {
                pipeline,
                bindGroupLayout,
                hasUniformBuffer,
                uniformSize,
                hasDepth: false,
                isTextured: true,
                texture,
                sampler,
                textureView: texture.createView(),
              });
              break;
            }

            case OPCODE_RENDER_PASS:
            case OPCODE_RENDER_PASS_RESOLVE: {
              const hasResolve = opcode === OPCODE_RENDER_PASS_RESOLVE;
              const fieldBytes = hasResolve ? 48 : 44;
              const parameterName = pendingParameterName();
              const indirectParameters = pendingIndirectDrawParameters;
              const indexedParameters = pendingIndexedDrawParameters || indirectParameters?.indexed || null;
              const hasDrawParameters = pendingDrawParameters !== null || indexedParameters !== null || indirectParameters !== null;
              const drawParameters = pendingDrawParameters || [1, 0, 0];
              pendingDrawParameters = null;
              pendingIndexedDrawParameters = null;
              pendingIndirectDrawParameters = null;
              if (cursor + fieldBytes > dataBlockStart) {
                throw new Error(`Truncated RENDER_PASS fields at command ${i}`);
              }
              const rawTargetType = dataView.getUint32(cursor, true);
              const targetKind = rawTargetType & 0xff;
              if (targetKind !== TARGET_OFFSCREEN && targetKind !== TARGET_CANVAS) {
                throw new Error(
                  `RenderPass: invalid target kind ${targetKind} in 0x${rawTargetType.toString(16)}`,
                );
              }
              const loadOpCode = (rawTargetType >> 8) & 0xff;
              if (loadOpCode > 2) {
                throw new Error(`RenderPass: invalid load_op code ${loadOpCode}`);
              }
              const storeOpCode = (rawTargetType >> 16) & 0xff;
              if (storeOpCode > 1) {
                throw new Error(`RenderPass: invalid store_op code ${storeOpCode}`);
              }
              const passFlags = (rawTargetType >> 24) & 0xff;
              if ((passFlags & ~1) !== 0) {
                throw new Error(`RenderPass: unknown pass flags 0x${passFlags.toString(16)}`);
              }

              const targetId = dataView.getUint32(cursor + 4, true);
              const cr = dataView.getFloat32(cursor + 8, true);
              const cg = dataView.getFloat32(cursor + 12, true);
              const cb = dataView.getFloat32(cursor + 16, true);
              const ca = dataView.getFloat32(cursor + 20, true);
              const pipelineId = dataView.getUint32(cursor + 24, true);
              const vertexBufferId = dataView.getUint32(cursor + 28, true);
              const vertexCount = dataView.getUint32(cursor + 32, true);
              const dynamicOffset = dataView.getUint32(cursor + 36, true);
              const uniformBufferId = dataView.getUint32(cursor + 40, true) || 1;
              const resolveTargetId = hasResolve ? dataView.getUint32(cursor + 44, true) : null;
              cursor += fieldBytes;
              if (hasResolve && targetKind !== TARGET_OFFSCREEN) {
                throw new Error(
                  "RenderPassResolve: multisampled canvas sources are not implemented",
                );
              }

              if (targetKind === TARGET_OFFSCREEN) {
                this.lastRenderTargetId = hasResolve ? resolveTargetId : targetId;
              }

              const isNewPass = (passFlags & 1) !== 0;
              const targetKey = `${targetKind}:${targetId}:none${hasResolve ? `:resolve:${resolveTargetId}` : ""}`;
              if (hasDrawParameters && (isNewPass || currentPassTargetKey !== targetKey)) {
                throw new Error(`${parameterName} cannot cross a render-pass boundary`);
              }
              if (!currentPassEncoder || currentPassTargetKey !== targetKey || isNewPass) {
                closeActivePass();

                let targetView;
                let sourceTexture = null;
                if (targetKind === TARGET_CANVAS) {
                  if (!canvasContext) {
                    throw new Error("RenderPass: canvas target requires a canvas context");
                  }
                  // Canvas swapchain view is acquired at most once per packet execution (§8.5, [S48])
                  targetView = getCanvasView();
                } else if (targetKind === TARGET_OFFSCREEN) {
                  const texture = this.textures.get(targetId);
                  if (!texture) {
                    throw new Error(`RenderPass: unknown offscreen targetId ${targetId}`);
                  }
                  usePrepared(texture, loadOpCode === 1 ||
                    !fullTextureWrite(texture, 0, 0, texture.width, texture.height, 1));
                  sourceTexture = texture;
                  targetView = texture.createView();
                } else {
                  throw new Error(`Invalid render pass targetKind: ${targetKind}`);
                }

                const loadOp = loadOpCode === 1 ? "load" : "clear";
                const storeOp = storeOpCode === 1 ? "discard" : "store";
                const colorAttachmentDesc = {
                  view: targetView,
                  loadOp,
                  storeOp,
                };
                if (loadOp === "clear") {
                  colorAttachmentDesc.clearValue = { r: cr, g: cg, b: cb, a: ca };
                }
                const resolveTexture = hasResolve ? this.textures.get(resolveTargetId) : null;
                if (hasResolve) {
                  usePrepared(resolveTexture, !fullTextureWrite(resolveTexture, 0, 0,
                    sourceTexture.width, sourceTexture.height, 1));
                  colorAttachmentDesc.resolveTarget = colorResolveView(sourceTexture, resolveTexture);
                }

                currentPassEncoder = encoder().beginRenderPass({
                  colorAttachments: [colorAttachmentDesc],
                });
                if (sourceTexture) encodedWrites.add(sourceTexture);
                if (resolveTexture) encodedWrites.add(resolveTexture);
                currentPassTargetKey = targetKey;
                currentPassSampleCount = sourceTexture?.sampleCount ?? 1;
                passState = {
                  pipelineId: null,
                  uniformBufferId: null,
                  dynamicOffset: null,
                  vertexBufferId: null,
                  boundPipelineId: null,
                };
              }

              if (vertexCount > 0 || indexedParameters !== null || indirectParameters !== null) {
                const pipelineRecord = usePrepared(this.pipelines.get(pipelineId));
                if (!pipelineRecord) {
                  throw new Error(`RenderPass: unknown pipelineId ${pipelineId}`);
                }
                if ((pipelineRecord.sampleCount ?? 1) !== currentPassSampleCount) {
                  throw new Error(
                    "RenderPass: pipeline sample count does not match the color attachment",
                  );
                }

                drawWithBindings(pipelineRecord, pipelineId, vertexBufferId, vertexCount,
                  dynamicOffset, uniformBufferId, drawParameters, indexedParameters, indirectParameters, "RenderPass");
              }
              break;
            }

            case OPCODE_RENDER_PASS_MRT: {
              const parameterName = pendingParameterName();
              const indirectParameters = pendingIndirectDrawParameters;
              const indexedParameters = pendingIndexedDrawParameters || indirectParameters?.indexed || null;
              const hasDrawParameters = pendingDrawParameters !== null || indexedParameters !== null || indirectParameters !== null;
              const drawParameters = pendingDrawParameters || [1, 0, 0];
              pendingDrawParameters = null;
              pendingIndexedDrawParameters = null;
              pendingIndirectDrawParameters = null;
              if (cursor + 40 > dataBlockStart) throw new Error("Truncated RENDER_PASS_MRT fields");
              const passFlags = dataView.getUint32(cursor, true);
              const colorCount = dataView.getUint32(cursor + 4, true);
              const pipelineId = dataView.getUint32(cursor + 8, true);
              const vertexBufferId = dataView.getUint32(cursor + 12, true);
              const vertexCount = dataView.getUint32(cursor + 16, true);
              const dynamicOffset = dataView.getUint32(cursor + 20, true);
              const uniformBufferId = dataView.getUint32(cursor + 24, true) || 1;
              const depthTargetId = dataView.getUint32(cursor + 28, true);
              const depthOps = dataView.getUint32(cursor + 32, true);
              const depthClearValue = dataView.getFloat32(cursor + 36, true);
              cursor += 40;
              validateMrtCount(colorCount, 28, "RenderPassMrt");
              if (passFlags > 1) throw new Error("RenderPassMrt: invalid pass flags");
              const depthLoad = depthOps & 0xff, depthStore = (depthOps >>> 8) & 0xff;
              const depthReadOnly = (depthOps >>> 16) & 0xff;
              if (depthLoad > 2 || depthStore > 1 || depthReadOnly > 1 || (depthOps >>> 24) !== 0 ||
                  (!depthTargetId && depthOps !== 0)) {
                throw new Error("RenderPassMrt: invalid depth operations");
              }
              if (depthTargetId && (!Number.isFinite(depthClearValue) || depthClearValue < 0 || depthClearValue > 1)) {
                throw new Error("RenderPassMrt: invalid depth clear value");
              }
              const colors = [];
              let canvasCount = 0;
              for (let color = 0; color < colorCount; color++) {
                const packed = dataView.getUint32(cursor, true);
                const kind = packed & 0xff, load = (packed >>> 8) & 0xff, store = (packed >>> 16) & 0xff;
                const id = dataView.getUint32(cursor + 4, true);
                const clear = Array.from({length: 4}, (_, channel) => dataView.getFloat32(cursor + 8 + channel * 4, true));
                const resolveId = dataView.getUint32(cursor + 24, true);
                cursor += 28;
                if ((kind !== TARGET_OFFSCREEN && kind !== TARGET_CANVAS) || load > 2 || store > 1 ||
                    (packed >>> 24) !== 0 || !clear.every(Number.isFinite)) {
                  throw new Error("RenderPassMrt: invalid color attachment operations");
                }
                if (kind === TARGET_CANVAS && (++canvasCount > 1 || resolveId !== 0)) {
                  throw new Error("RenderPassMrt: at most one canvas attachment without a resolve target is supported");
                }
                colors.push({kind, id, load, store, clear, resolveId});
              }
              const targetKey = "mrt:" + colors.map(color => [color.kind, color.id, color.resolveId].join(":")).join("|") +
                ":depth:" + depthTargetId;
              const isNewPass = (passFlags & 1) !== 0;
              if (hasDrawParameters && (isNewPass || currentPassTargetKey !== targetKey)) {
                throw new Error(parameterName + " cannot cross a render-pass boundary");
              }
              if (!currentPassEncoder || currentPassTargetKey !== targetKey || isNewPass) {
                closeActivePass();
                const attachments = [], formats = [], used = new Set(), writesThisPass = [];
                let width, height, sampleCount, depthFormat;
                const attachmentTexture = (id, depth = false, nativeTexture = null) => {
                  const texture = nativeTexture ?? this.textures.get(id);
                  if (!texture) throw new Error("RenderPassMrt: unknown attachment texture " + id);
                  if (used.has(texture)) throw new Error("RenderPassMrt: attachment textures must not alias");
                  used.add(texture);
                  if (!(texture.usage & TEXTURE_USAGE_RENDER_ATTACHMENT) ||
                      !(depth ? ["depth24plus", "depth32float"] : ["rgba8unorm", "bgra8unorm"]).includes(texture.format)) {
                    throw new Error("RenderPassMrt: attachment has an incompatible format or usage");
                  }
                  if (width !== undefined && (texture.width !== width || texture.height !== height)) {
                    throw new Error("RenderPassMrt: attachment dimensions must match");
                  }
                  if (sampleCount !== undefined && texture.sampleCount !== sampleCount) {
                    throw new Error("RenderPassMrt: attachment sample counts must match");
                  }
                  width = texture.width; height = texture.height; sampleCount = texture.sampleCount;
                  return texture;
                };
                for (const color of colors) {
                  let texture, view, format;
                  if (color.kind === TARGET_CANVAS) {
                    if (!canvasContext) throw new Error("RenderPassMrt: canvas target requires a canvas context");
                    view = getCanvasView();
                    format = attachmentTexture(color.id, false, frameCanvasTexture).format;
                  } else {
                    texture = attachmentTexture(color.id);
                    usePrepared(texture, color.load === 1 || !fullTextureWrite(texture, 0, 0, texture.width, texture.height, 1));
                    view = texture.createView(); format = texture.format; writesThisPass.push(texture);
                  }
                  const attachment = {view, loadOp: color.load === 1 ? "load" : "clear", storeOp: color.store === 1 ? "discard" : "store"};
                  if (attachment.loadOp === "clear") attachment.clearValue = color.clear;
                  if (color.resolveId) {
                    const resolve = this.textures.get(color.resolveId);
                    if (used.has(resolve)) throw new Error("RenderPassMrt: attachment textures must not alias");
                    attachment.resolveTarget = colorResolveView(texture, resolve);
                    used.add(resolve);
                    usePrepared(resolve, !fullTextureWrite(resolve, 0, 0, texture.width, texture.height, 1));
                    writesThisPass.push(resolve);
                  }
                  attachments.push(attachment); formats.push(format);
                }
                let depthStencilAttachment;
                if (depthTargetId) {
                  const depth = attachmentTexture(depthTargetId, true);
                  usePrepared(depth, depthReadOnly === 1 || depthLoad === 1 || !fullTextureWrite(depth, 0, 0, depth.width, depth.height, 1));
                  depthFormat = depth.format;
                  depthStencilAttachment = {view: depth.createView(), depthReadOnly: depthReadOnly === 1};
                  if (!depthReadOnly) {
                    depthStencilAttachment.depthLoadOp = depthLoad === 1 ? "load" : "clear";
                    depthStencilAttachment.depthStoreOp = depthStore === 1 ? "discard" : "store";
                    if (depthLoad !== 1) depthStencilAttachment.depthClearValue = depthClearValue;
                    writesThisPass.push(depth);
                  }
                }
                currentPassEncoder = encoder().beginRenderPass({colorAttachments: attachments, depthStencilAttachment});
                for (const texture of writesThisPass) encodedWrites.add(texture);
                currentPassTargetKey = targetKey;
                currentPassSampleCount = sampleCount;
                currentMrtLayout = {formats, depthFormat, depthReadOnly: depthReadOnly === 1};
                const first = colors[0];
                if (first.kind === TARGET_OFFSCREEN) this.lastRenderTargetId = first.resolveId || first.id;
                passState = {pipelineId: null, uniformBufferId: null, dynamicOffset: null, vertexBufferId: null, boundPipelineId: null};
              }
              if (vertexCount > 0 || indexedParameters !== null || indirectParameters !== null) {
                const pipelineRecord = usePrepared(this.pipelines.get(pipelineId));
                if (!pipelineRecord) throw new Error("RenderPassMrt: unknown pipelineId " + pipelineId);
                if (pipelineRecord.colorFormats?.length !== currentMrtLayout.formats.length ||
                    currentMrtLayout.formats.some((format, index) => pipelineRecord.colorFormats[index] !== format) ||
                    pipelineRecord.depthFormat !== currentMrtLayout.depthFormat) {
                  throw new Error("RenderPassMrt: pipeline attachment layout does not match the pass");
                }
                if ((pipelineRecord.sampleCount ?? 1) !== currentPassSampleCount) {
                  throw new Error("RenderPassMrt: pipeline sample count does not match the attachments");
                }
                if (currentMrtLayout.depthReadOnly && pipelineRecord.depthWriteEnabled) {
                  throw new Error("RenderPassMrt: pipeline writes a read-only depth attachment");
                }
                drawWithBindings(pipelineRecord, pipelineId, vertexBufferId, vertexCount,
                  dynamicOffset, uniformBufferId, drawParameters, indexedParameters, indirectParameters, "RenderPassMrt");
              }
              break;
            }

            case OPCODE_RENDER_PASS_DEPTH:
            case OPCODE_RENDER_PASS_DEPTH_RESOLVE: {
              const hasResolve = opcode === OPCODE_RENDER_PASS_DEPTH_RESOLVE;
              const fieldBytes = hasResolve ? 60 : 56;
              const parameterName = pendingParameterName();
              const indirectParameters = pendingIndirectDrawParameters;
              const indexedParameters = pendingIndexedDrawParameters || indirectParameters?.indexed || null;
              const hasDrawParameters = pendingDrawParameters !== null || indexedParameters !== null || indirectParameters !== null;
              const drawParameters = pendingDrawParameters || [1, 0, 0];
              pendingDrawParameters = null;
              pendingIndexedDrawParameters = null;
              pendingIndirectDrawParameters = null;
              if (cursor + fieldBytes > dataBlockStart) {
                throw new Error(`Truncated RENDER_PASS_DEPTH fields at command ${i}`);
              }
              const rawTargetType = dataView.getUint32(cursor, true);
              const targetKind = rawTargetType & 0xff;
              const depthOnly = targetKind === TARGET_DEPTH_ONLY;
              if (targetKind !== TARGET_OFFSCREEN && targetKind !== TARGET_CANVAS && !depthOnly) {
                throw new Error(
                  `RenderPassDepth: invalid target kind ${targetKind} in 0x${rawTargetType.toString(16)}`,
                );
              }
              const loadOpCode = (rawTargetType >> 8) & 0xff;
              if (loadOpCode > 2) {
                throw new Error(`RenderPassDepth: invalid load_op code ${loadOpCode}`);
              }
              const storeOpCode = (rawTargetType >> 16) & 0xff;
              if (storeOpCode > 1) {
                throw new Error(`RenderPassDepth: invalid store_op code ${storeOpCode}`);
              }
              const passFlags = (rawTargetType >> 24) & 0xff;
              if ((passFlags & ~1) !== 0) {
                throw new Error(`RenderPassDepth: unknown pass flags 0x${passFlags.toString(16)}`);
              }

              const targetId = dataView.getUint32(cursor + 4, true);
              const cr = dataView.getFloat32(cursor + 8, true);
              const cg = dataView.getFloat32(cursor + 12, true);
              const cb = dataView.getFloat32(cursor + 16, true);
              const ca = dataView.getFloat32(cursor + 20, true);
              const pipelineId = dataView.getUint32(cursor + 24, true);
              const vertexBufferId = dataView.getUint32(cursor + 28, true);
              const vertexCount = dataView.getUint32(cursor + 32, true);
              const dynamicOffset = dataView.getUint32(cursor + 36, true);
              const uniformBufferId = dataView.getUint32(cursor + 40, true) || 1;
              const depthTargetId = dataView.getUint32(cursor + 44, true);
              const packedDepthOps = dataView.getUint32(cursor + 48, true);
              const depthClearValue = dataView.getFloat32(cursor + 52, true);
              const resolveTargetId = hasResolve ? dataView.getUint32(cursor + 56, true) : null;
              cursor += fieldBytes;
              if (depthOnly && (targetId !== 0 || depthTargetId === 0)) {
                throw new Error("RenderPassDepth: depth-only passes require color target ID zero and a nonzero depth target");
              }
              if (hasResolve && targetKind !== TARGET_OFFSCREEN) {
                throw new Error("RenderPassDepthResolve: multisampled color source must be offscreen");
              }

              const depthLoadOpCode = packedDepthOps & 0xff;
              const depthStoreOpCode = (packedDepthOps >> 8) & 0xff;
              const depthReadOnlyCode = (packedDepthOps >> 16) & 0xff;
              const reservedDepthFlags = (packedDepthOps >> 24) & 0xff;

              if (depthLoadOpCode > 2) {
                throw new Error(`RenderPassDepth: invalid depth_load_op code ${depthLoadOpCode}`);
              }
              if (depthStoreOpCode > 1) {
                throw new Error(`RenderPassDepth: invalid depth_store_op code ${depthStoreOpCode}`);
              }
              if (depthReadOnlyCode > 1) {
                throw new Error(
                  `RenderPassDepth: invalid depth_read_only code ${depthReadOnlyCode}`,
                );
              }
              if (reservedDepthFlags !== 0) {
                throw new Error(
                  `RenderPassDepth: reserved depth flags must be 0, received ${reservedDepthFlags}`,
                );
              }

              if (targetKind === TARGET_OFFSCREEN) {
                this.lastRenderTargetId = hasResolve ? resolveTargetId : targetId;
              }

              const isNewPass = (passFlags & 1) !== 0;
              const targetKey = `${targetKind}:${targetId}:depth:${depthTargetId}${hasResolve ? `:resolve:${resolveTargetId}` : ""}`;
              if (hasDrawParameters && (isNewPass || currentPassTargetKey !== targetKey)) {
                throw new Error(`${parameterName} cannot cross a render-pass boundary`);
              }

              if (!currentPassEncoder || currentPassTargetKey !== targetKey || isNewPass) {
                closeActivePass();

                let targetView, sourceTexture = null;
                if (targetKind === TARGET_CANVAS) {
                  if (!canvasContext) {
                    throw new Error("RenderPassDepth: canvas target requires a canvas context");
                  }
                  // Canvas swapchain view is acquired at most once per packet execution (§8.5, [S48])
                  targetView = getCanvasView();
                } else if (targetKind === TARGET_OFFSCREEN) {
                  const texture = this.textures.get(targetId);
                  if (!texture) {
                    throw new Error(`RenderPassDepth: unknown offscreen targetId ${targetId}`);
                  }
                  usePrepared(texture, loadOpCode === 1 ||
                    !fullTextureWrite(texture, 0, 0, texture.width, texture.height, 1));
                  sourceTexture = texture;
                  targetView = texture.createView();
                } else if (!depthOnly) {
                  throw new Error(`Invalid render pass targetKind: ${targetKind}`);
                }

                const depthTexture = this.textures.get(depthTargetId);
                if (!depthTexture) {
                  throw new Error(`RenderPassDepth: unknown depthTargetId ${depthTargetId}`);
                }
                usePrepared(depthTexture, depthReadOnlyCode === 1 || depthLoadOpCode === 1 ||
                  !fullTextureWrite(depthTexture, 0, 0, depthTexture.width, depthTexture.height, 1));
                const sampleCount = depthOnly ? depthTexture.sampleCount : sourceTexture?.sampleCount ?? 1;
                if (depthTexture.sampleCount !== sampleCount ||
                    (sourceTexture && (sourceTexture.width !== depthTexture.width ||
                      sourceTexture.height !== depthTexture.height))) {
                  throw new Error("RenderPassDepth: depth and color attachment size/sample count must match");
                }
                const depthView = depthTexture.createView();

                const loadOp = loadOpCode === 1 ? "load" : "clear";
                const storeOp = storeOpCode === 1 ? "discard" : "store";
                const colorAttachmentDesc = {
                  view: targetView,
                  loadOp,
                  storeOp,
                };
                if (loadOp === "clear") {
                  colorAttachmentDesc.clearValue = { r: cr, g: cg, b: cb, a: ca };
                }
                const resolveTexture = hasResolve ? this.textures.get(resolveTargetId) : null;
                if (hasResolve) {
                  usePrepared(resolveTexture, !fullTextureWrite(resolveTexture, 0, 0,
                    sourceTexture.width, sourceTexture.height, 1));
                  colorAttachmentDesc.resolveTarget = colorResolveView(sourceTexture, resolveTexture);
                }

                const depthReadOnly = depthReadOnlyCode === 1;

                const depthAttachmentDesc = {
                  view: depthView,
                  depthReadOnly,
                };
                if (!depthReadOnly) {
                  const depthLoadOp = depthLoadOpCode === 1 ? "load" : "clear";
                  const depthStoreOp = depthStoreOpCode === 1 ? "discard" : "store";
                  depthAttachmentDesc.depthLoadOp = depthLoadOp;
                  depthAttachmentDesc.depthStoreOp = depthStoreOp;
                  if (depthLoadOp === "clear") {
                    depthAttachmentDesc.depthClearValue = depthClearValue;
                  }
                }

                currentPassEncoder = encoder().beginRenderPass({
                  colorAttachments: depthOnly ? [] : [colorAttachmentDesc],
                  depthStencilAttachment: depthAttachmentDesc,
                });
                if (sourceTexture) encodedWrites.add(sourceTexture);
                if (resolveTexture) encodedWrites.add(resolveTexture);
                if (!depthReadOnly) encodedWrites.add(depthTexture);
                currentPassTargetKey = targetKey;
                currentPassSampleCount = sampleCount;
                passState = {
                  pipelineId: null,
                  uniformBufferId: null,
                  dynamicOffset: null,
                  vertexBufferId: null,
                  boundPipelineId: null,
                };
              }

              if (vertexCount > 0 || indexedParameters !== null || indirectParameters !== null) {
                const pipelineRecord = usePrepared(this.pipelines.get(pipelineId));
                if (!pipelineRecord) {
                  throw new Error(`RenderPassDepth: unknown pipelineId ${pipelineId}`);
                }
                if (Boolean(pipelineRecord.depthOnly) !== depthOnly || (depthOnly && !pipelineRecord.hasDepth)) {
                  throw new Error("RenderPassDepth: pipeline color layout does not match the pass");
                }
                if ((pipelineRecord.sampleCount ?? 1) !== currentPassSampleCount) {
                  throw new Error("RenderPassDepth: pipeline sample count does not match the attachment");
                }

                drawWithBindings(pipelineRecord, pipelineId, vertexBufferId, vertexCount,
                  dynamicOffset, uniformBufferId, drawParameters, indexedParameters, indirectParameters, "RenderPassDepth");
              }
              break;
            }

            case OPCODE_COPY_TEXTURE_TO_BUFFER:
            case OPCODE_COPY_TEXTURE_TO_BUFFER_LAYOUT: {
              closeActivePass();
              const explicitLayout = opcode === OPCODE_COPY_TEXTURE_TO_BUFFER_LAYOUT;
              const fieldBytes = explicitLayout ? 28 : 24;
              if (cursor + fieldBytes > dataBlockStart) {
                throw new Error(`Truncated COPY_TEXTURE_TO_BUFFER fields at command ${i}`);
              }
              const textureId = dataView.getUint32(cursor, true);
              const bufferId = dataView.getUint32(cursor + 4, true);
              const width = dataView.getUint32(cursor + 8, true);
              const height = dataView.getUint32(cursor + 12, true);
              const epochHi = dataView.getUint32(cursor + 16, true);
              const epochLo = dataView.getUint32(cursor + 20, true);
              const bytesPerRow = explicitLayout ? dataView.getUint32(cursor + 24, true)
                : Math.ceil(width * 4 / 256) * 256;
              cursor += fieldBytes;

              const texture = usePrepared(this.textures.get(textureId));
              const buffer = this.buffers.get(bufferId);
              if (!texture || !buffer) {
                throw new Error("CopyTextureToBuffer: invalid texture or buffer id");
              }
              const replacesContents = height > 0 && (height === 1 || bytesPerRow === width * 4) &&
                fullBufferWrite(buffer, 0, width * height * 4);
              usePrepared(buffer, !replacesContents);

              if (explicitLayout) {
                const rowBytes = width * 4;
                // No padding is required after the last copied row.
                const requiredBytes = height > 0 ? (height - 1) * bytesPerRow + rowBytes : 0;
                if (bytesPerRow % 256 !== 0 || bytesPerRow < rowBytes ||
                    !Number.isSafeInteger(requiredBytes) || requiredBytes > buffer.size) {
                  throw new Error("CopyTextureToBuffer: invalid row layout or destination buffer bounds");
                }
                if (texture.dimension !== "2d" || texture.sampleCount !== 1 ||
                    width > texture.width || height > texture.height ||
                    !["rgba8unorm", "rgba8unorm-srgb", "bgra8unorm", "bgra8unorm-srgb", "depth32float"].includes(texture.format) ||
                    (texture.format === "depth32float" && (width !== texture.width || height !== texture.height))) {
                  throw new Error("CopyTextureToBuffer: unsupported texture format, sample count, dimension or extent");
                }
                if (!(texture.usage & TEXTURE_USAGE_COPY_SRC) || !(buffer.usage & 8) ||
                    (buffer.mapState !== undefined && buffer.mapState !== "unmapped")) {
                  throw new Error("CopyTextureToBuffer: source/destination copy usage or buffer map state is invalid");
                }
              }

              encoder().copyTextureToBuffer(
                { texture: texture },
                { buffer: buffer, bytesPerRow: bytesPerRow, rowsPerImage: height },
                [width, height, 1],
              );
              if (width > 0 && height > 0) {
                encodedEpochs.set(bufferId, { epochHi, epochLo, preparation });
                encodedWrites.add(buffer);
              }
              break;
            }

            case OPCODE_COPY_BUFFER_TO_TEXTURE: {
              closeActivePass();
              if (cursor + 20 > dataBlockStart) {
                throw new Error(`Truncated COPY_BUFFER_TO_TEXTURE fields at command ${i}`);
              }
              const bufferId = dataView.getUint32(cursor, true);
              const textureId = dataView.getUint32(cursor + 4, true);
              const width = dataView.getUint32(cursor + 8, true);
              const height = dataView.getUint32(cursor + 12, true);
              const bytesPerRow = dataView.getUint32(cursor + 16, true);
              cursor += 20;
              const buffer = usePrepared(this.buffers.get(bufferId));
              const texture = this.textures.get(textureId);
              if (!buffer || !texture) throw new Error("CopyBufferToTexture: invalid buffer or texture id");
              usePrepared(texture, !fullTextureWrite(texture, 0, 0, width, height, 1));
              const rowBytes = width * 4;
              const requiredBytes = height > 0 ? (height - 1) * bytesPerRow + rowBytes : 0;
              if (bytesPerRow % 256 !== 0 || bytesPerRow < rowBytes ||
                  !Number.isSafeInteger(requiredBytes) || requiredBytes > buffer.size) {
                throw new Error("CopyBufferToTexture: invalid row layout or source buffer bounds");
              }
              if (texture.dimension !== "2d" || texture.sampleCount !== 1 ||
                  width > texture.width || height > texture.height ||
                  !["rgba8unorm", "rgba8unorm-srgb", "bgra8unorm", "bgra8unorm-srgb"].includes(texture.format)) {
                throw new Error("CopyBufferToTexture: unsupported texture format, sample count, dimension or extent");
              }
              if (!(buffer.usage & 4) || !(texture.usage & TEXTURE_USAGE_COPY_DST) ||
                  (buffer.mapState !== undefined && buffer.mapState !== "unmapped")) {
                throw new Error("CopyBufferToTexture: source/destination copy usage or buffer map state is invalid");
              }
              encoder().copyBufferToTexture(
                { buffer, bytesPerRow, rowsPerImage: height },
                { texture }, [width, height, 1],
              );
              if (width > 0 && height > 0) encodedWrites.add(texture);
              break;
            }

            case OPCODE_COPY_TEXTURE_TO_TEXTURE: {
              closeActivePass();
              if (cursor + 36 > dataBlockStart) {
                throw new Error(`Truncated COPY_TEXTURE_TO_TEXTURE fields at command ${i}`);
              }
              const sourceId = dataView.getUint32(cursor, true);
              const sourceMip = dataView.getUint32(cursor + 4, true);
              const sourceLayer = dataView.getUint32(cursor + 8, true);
              const destinationId = dataView.getUint32(cursor + 12, true);
              const destinationMip = dataView.getUint32(cursor + 16, true);
              const destinationLayer = dataView.getUint32(cursor + 20, true);
              const width = dataView.getUint32(cursor + 24, true);
              const height = dataView.getUint32(cursor + 28, true);
              const layers = dataView.getUint32(cursor + 32, true);
              cursor += 36;
              const source = usePrepared(this.textures.get(sourceId));
              const destination = this.textures.get(destinationId);
              if (!source || !destination) throw new Error("CopyTextureToTexture: invalid source or destination texture id");
              usePrepared(destination, !fullTextureWrite(destination, destinationMip, destinationLayer, width, height, layers));
              const formats = ["rgba8unorm", "rgba8unorm-srgb", "bgra8unorm", "bgra8unorm-srgb", "depth24plus", "depth32float"];
              if (source.dimension !== "2d" || destination.dimension !== "2d" ||
                  !formats.includes(source.format) || !formats.includes(destination.format) ||
                  source.format.replace(/-srgb$/, "") !== destination.format.replace(/-srgb$/, "") ||
                  ![1, 4].includes(source.sampleCount) || source.sampleCount !== destination.sampleCount) {
                throw new Error("CopyTextureToTexture: incompatible texture dimensions, formats or sample counts");
              }
              if (!(source.usage & TEXTURE_USAGE_COPY_SRC) || !(destination.usage & TEXTURE_USAGE_COPY_DST)) {
                throw new Error("CopyTextureToTexture: source/destination copy usage is invalid");
              }
              if (sourceMip >= source.mipLevelCount || destinationMip >= destination.mipLevelCount ||
                  sourceLayer + layers > 0xffffffff || destinationLayer + layers > 0xffffffff ||
                  sourceLayer + layers > source.depthOrArrayLayers || destinationLayer + layers > destination.depthOrArrayLayers) {
                throw new Error("CopyTextureToTexture: mip level or array layer range is out of bounds");
              }
              const sourceWidth = Math.max(1, Math.floor(source.width / 2 ** sourceMip));
              const sourceHeight = Math.max(1, Math.floor(source.height / 2 ** sourceMip));
              const destinationWidth = Math.max(1, Math.floor(destination.width / 2 ** destinationMip));
              const destinationHeight = Math.max(1, Math.floor(destination.height / 2 ** destinationMip));
              if (width > sourceWidth || width > destinationWidth || height > sourceHeight || height > destinationHeight) {
                throw new Error("CopyTextureToTexture: copy extent is out of bounds");
              }
              if ((source.sampleCount > 1 || source.format.startsWith("depth")) &&
                  (width !== sourceWidth || width !== destinationWidth || height !== sourceHeight || height !== destinationHeight)) {
                throw new Error("CopyTextureToTexture: multisample and depth copies require complete XY subresources");
              }
              if (source === destination && sourceMip === destinationMip &&
                  sourceLayer < destinationLayer + layers && destinationLayer < sourceLayer + layers) {
                throw new Error("CopyTextureToTexture: source and destination subresources overlap");
              }
              encoder().copyTextureToTexture(
                { texture: source, mipLevel: sourceMip, origin: [0, 0, sourceLayer] },
                { texture: destination, mipLevel: destinationMip, origin: [0, 0, destinationLayer] },
                [width, height, layers],
              );
              if (width > 0 && height > 0 && layers > 0) encodedWrites.add(destination);
              break;
            }

            case OPCODE_COPY_BUFFER_TO_BUFFER: {
              closeActivePass();
              if (cursor + 40 > dataBlockStart) {
                throw new Error(`Truncated COPY_BUFFER_TO_BUFFER fields at command ${i}`);
              }

              const MAX_SAFE_INTEGER_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);

              const sourceBufferId = dataView.getUint32(cursor, true);
              const srcOffsetBig = dataView.getBigUint64(cursor + 4, true);
              const destinationBufferId = dataView.getUint32(cursor + 12, true);
              const dstOffsetBig = dataView.getBigUint64(cursor + 16, true);
              const sizeBig = dataView.getBigUint64(cursor + 24, true);
              const epochLo = dataView.getUint32(cursor + 32, true);
              const epochHi = dataView.getUint32(cursor + 36, true);
              cursor += 40;

              if (srcOffsetBig > MAX_SAFE_INTEGER_BIGINT) {
                throw new Error(
                  `CopyBufferToBuffer: source_offset ${srcOffsetBig} exceeds Number.MAX_SAFE_INTEGER`,
                );
              }
              if (dstOffsetBig > MAX_SAFE_INTEGER_BIGINT) {
                throw new Error(
                  `CopyBufferToBuffer: destination_offset ${dstOffsetBig} exceeds Number.MAX_SAFE_INTEGER`,
                );
              }
              if (sizeBig > MAX_SAFE_INTEGER_BIGINT) {
                throw new Error(
                  `CopyBufferToBuffer: size ${sizeBig} exceeds Number.MAX_SAFE_INTEGER`,
                );
              }

              const sourceOffset = Number(srcOffsetBig);
              const destinationOffset = Number(dstOffsetBig);
              const size = Number(sizeBig);

              if (sourceOffset % 4 !== 0) {
                throw new Error(
                  `CopyBufferToBuffer: source_offset (${sourceOffset}) must be a multiple of 4`,
                );
              }
              if (destinationOffset % 4 !== 0) {
                throw new Error(
                  `CopyBufferToBuffer: destination_offset (${destinationOffset}) must be a multiple of 4`,
                );
              }
              if (size % 4 !== 0) {
                throw new Error(`CopyBufferToBuffer: size (${size}) must be a multiple of 4`);
              }

              if (
                srcOffsetBig + sizeBig > MAX_SAFE_INTEGER_BIGINT ||
                !Number.isSafeInteger(sourceOffset + size)
              ) {
                throw new Error(
                  `CopyBufferToBuffer: source range calculation overflows safe integer bounds`,
                );
              }
              if (
                dstOffsetBig + sizeBig > MAX_SAFE_INTEGER_BIGINT ||
                !Number.isSafeInteger(destinationOffset + size)
              ) {
                throw new Error(
                  `CopyBufferToBuffer: destination range calculation overflows safe integer bounds`,
                );
              }

              const srcBuffer = usePrepared(this.buffers.get(sourceBufferId));
              if (!srcBuffer) {
                throw new Error(`CopyBufferToBuffer: unknown source bufferId ${sourceBufferId}`);
              }
              const dstBuffer = this.buffers.get(destinationBufferId);
              if (!dstBuffer) {
                throw new Error(
                  `CopyBufferToBuffer: unknown destination bufferId ${destinationBufferId}`,
                );
              }
              usePrepared(dstBuffer, !fullBufferWrite(dstBuffer, destinationOffset, size));

              const COPY_SRC =
                typeof GPUBufferUsage !== "undefined" && GPUBufferUsage.COPY_SRC
                  ? GPUBufferUsage.COPY_SRC
                  : 0x0004;
              const COPY_DST =
                typeof GPUBufferUsage !== "undefined" && GPUBufferUsage.COPY_DST
                  ? GPUBufferUsage.COPY_DST
                  : 0x0008;

              if ((srcBuffer.usage & COPY_SRC) === 0) {
                throw new Error(
                  `CopyBufferToBuffer: source buffer ${sourceBufferId} lacks COPY_SRC usage (usage: 0x${srcBuffer.usage.toString(16)})`,
                );
              }
              if ((dstBuffer.usage & COPY_DST) === 0) {
                throw new Error(
                  `CopyBufferToBuffer: destination buffer ${destinationBufferId} lacks COPY_DST usage (usage: 0x${dstBuffer.usage.toString(16)})`,
                );
              }

              if (sourceOffset + size > srcBuffer.size) {
                throw new Error(
                  `CopyBufferToBuffer: source range out of bounds (offset ${sourceOffset} + size ${size} = ${sourceOffset + size} > buffer size ${srcBuffer.size})`,
                );
              }
              if (destinationOffset + size > dstBuffer.size) {
                throw new Error(
                  `CopyBufferToBuffer: destination range out of bounds (offset ${destinationOffset} + size ${size} = ${destinationOffset + size} > buffer size ${dstBuffer.size})`,
                );
              }

              if (srcBuffer === dstBuffer || sourceBufferId === destinationBufferId) {
                throw new Error(
                  `CopyBufferToBuffer: source and destination buffers must be distinct objects (source: ${sourceBufferId}, destination: ${destinationBufferId})`,
                );
              }

              encoder().copyBufferToBuffer(
                srcBuffer,
                sourceOffset,
                dstBuffer,
                destinationOffset,
                size,
              );
              if (size > 0) {
                encodedEpochs.set(destinationBufferId, { epochHi, epochLo, preparation });
                encodedWrites.add(dstBuffer);
              }
              break;
            }

            case OPCODE_RECORD_BUNDLE_MRT:
            case OPCODE_RECORD_BUNDLE:
            case OPCODE_RECORD_BUNDLE_BATCH: {
              closeActivePass();
              const isMrt = opcode === OPCODE_RECORD_BUNDLE_MRT;
              const isBatch = isMrt || opcode === OPCODE_RECORD_BUNDLE_BATCH;
              const fieldBytes = isBatch ? 36 : 28;
              if (cursor + fieldBytes > dataBlockStart) {
                throw new Error(`Truncated RECORD_BUNDLE fields at command ${i}`);
              }
              const bundleId = dataView.getUint32(cursor, true);
              const pipelineId = dataView.getUint32(cursor + 4, true);
              const vertexBufferId = dataView.getUint32(cursor + 8, true);
              const vertexCount = dataView.getUint32(cursor + 12, true);
              const dynamicOffset = dataView.getUint32(cursor + 16, true);
              const uniformBufferId = dataView.getUint32(cursor + 20, true) || 1;
              const targetFormatCode = dataView.getUint32(cursor + 24, true);
              const drawCount = isBatch ? dataView.getUint32(cursor + 28, true) : 1;
              const offsetStride = isBatch ? dataView.getUint32(cursor + 32, true) : 0;
              cursor += fieldBytes;
              let colorFormats;
              if (isMrt) {
                validateMrtCount(targetFormatCode, 4, "RecordBundleMrt");
                colorFormats = [];
                for (let color = 0; color < targetFormatCode; color++) {
                  colorFormats.push(colorFormat(dataView.getUint32(cursor, true)));
                  cursor += 4;
                }
              }
              const lastOffset =
                drawCount === 0 ? dynamicOffset : dynamicOffset + (drawCount - 1) * offsetStride;
              if (drawCount > 0 && (!Number.isSafeInteger(lastOffset) || lastOffset > 0xffffffff)) {
                throw new Error("RecordBundleBatch: dynamic offset overflow");
              }

              const depthOnly = !isMrt && targetFormatCode === TARGET_FORMAT_DEPTH_ONLY;
              let format;
              if (isMrt) {
                // The complete ordered color layout was decoded above.
              } else if (targetFormatCode === 0) {
                format = this.capabilityRecord?.preferredCanvasFormat || "bgra8unorm";
              } else if (targetFormatCode === 1) {
                format = "bgra8unorm";
              } else if (targetFormatCode === 2) {
                format = "rgba8unorm";
              } else if (!depthOnly) {
                throw new Error(`Invalid bundle target formatCode: ${targetFormatCode}`);
              }

              const pipelineRecord = usePrepared(this.pipelines.get(pipelineId));
              if (!pipelineRecord) {
                throw new Error(`RecordBundle: unknown pipelineId ${pipelineId}`);
              }
              if (Boolean(pipelineRecord.depthOnly) !== depthOnly || (depthOnly && !pipelineRecord.hasDepth)) {
                throw new Error("RecordBundle: pipeline color layout does not match the bundle");
              }
              if (isMrt && (pipelineRecord.colorFormats?.length !== colorFormats.length ||
                  colorFormats.some((format, index) => pipelineRecord.colorFormats[index] !== format))) {
                throw new Error("RecordBundleMrt: pipeline color layout does not match the bundle");
              }
              const sampleCount = pipelineRecord.sampleCount ?? 1;
              if (sampleCount !== 1 && sampleCount !== 4) {
                throw new Error(`RecordBundle: unsupported sample count ${sampleCount}`);
              }
              const uniformBuf = pipelineRecord.hasUniformBuffer
                ? usePrepared(this.buffers.get(uniformBufferId), false)
                : null;
              if (pipelineRecord.hasUniformBuffer && !uniformBuf) {
                throw new Error(
                  `RecordBundle: uniform buffer ${uniformBufferId} missing for pipeline`,
                );
              }
              if (isBatch && pipelineRecord.hasUniformBuffer && drawCount > 0) {
                const alignment = this.device.limits.minUniformBufferOffsetAlignment;
                if (
                  dynamicOffset % alignment !== 0 ||
                  (drawCount > 1 && offsetStride % alignment !== 0) ||
                  lastOffset + (pipelineRecord.uniformSize || 48) > uniformBuf.size
                ) {
                  throw new Error(
                    "RecordBundleBatch: uniform offsets exceed buffer bounds or device alignment",
                  );
                }
              }

              const bundleDescriptor = { colorFormats: isMrt ? colorFormats : depthOnly ? [] : [format] };
              if (sampleCount !== 1) bundleDescriptor.sampleCount = sampleCount;
              if (pipelineRecord.hasDepth) {
                // Bundle layout must match the depth attachment. A bundle whose
                // pipeline never writes depth may execute in either a read-only
                // or writable pass; a depth-writing bundle requires the latter.
                bundleDescriptor.depthStencilFormat = pipelineRecord.depthFormat;
                bundleDescriptor.depthReadOnly = !pipelineRecord.depthWriteEnabled;
                bundleDescriptor.stencilReadOnly = true;
              }
              const bundleEncoder = this.device.createRenderBundleEncoder(bundleDescriptor);

              bundleEncoder.setPipeline(pipelineRecord.pipeline);

              const hasUniform = pipelineRecord.hasUniformBuffer;
              const isTextured = Boolean(
                pipelineRecord.isTextured || (pipelineRecord.texture && pipelineRecord.sampler),
              );
              // Bundles retain native objects, not their numeric IDs. Revisit
              // their current content receipts whenever the bundle executes.
              const resources = [];
              if (uniformBuf) resources.push(uniformBuf);
              if (isTextured) resources.push(usePrepared(pipelineRecord.texture, false));
              let bindGroup = null;
              if (hasUniform || isTextured) {
                const bindGroupEntries = [];
                if (hasUniform) {
                  bindGroupEntries.push({
                    binding: 0,
                    resource: {
                      buffer: uniformBuf,
                      offset: 0,
                      size: pipelineRecord.uniformSize || 48,
                    },
                  });
                }
                if (isTextured) {
                  bindGroupEntries.push(
                    {
                      binding: 1,
                      resource: pipelineRecord.textureView || pipelineRecord.texture.createView(),
                    },
                    {
                      binding: 2,
                      resource: pipelineRecord.sampler,
                    },
                  );
                }
                bindGroup = this.device.createBindGroup({
                  layout: pipelineRecord.bindGroupLayout,
                  entries: bindGroupEntries,
                });
                if (hasUniform) {
                  if (drawCount > 0) bundleEncoder.setBindGroup(0, bindGroup, [dynamicOffset]);
                } else {
                  bundleEncoder.setBindGroup(0, bindGroup);
                }
              }

              if (vertexBufferId > 0) {
                const vb = usePrepared(this.buffers.get(vertexBufferId), false);
                if (!vb) {
                  throw new Error(`RecordBundle: unknown vertexBufferId ${vertexBufferId}`);
                }
                bundleEncoder.setVertexBuffer(0, vb);
                resources.push(vb);
              }

              for (let draw = 0; draw < drawCount; draw++) {
                if (draw > 0 && hasUniform) {
                  bundleEncoder.setBindGroup(0, bindGroup, [dynamicOffset + draw * offsetStride]);
                }
                if (vertexCount > 0) bundleEncoder.draw(vertexCount, 1, 0, 0);
              }

              const bundle = bundleEncoder.finish();
              this.bundleResources.set(bundle, resources);
              publishPrepared(this.bundles, bundleId, bundle);
              break;
            }

            case OPCODE_EXECUTE_BUNDLES: {
              if (cursor + 4 > dataBlockStart) {
                throw new Error(`Truncated EXECUTE_BUNDLES fields at command ${i}`);
              }
              const bundleCount = dataView.getUint32(cursor, true);
              cursor += 4;
              if (cursor + bundleCount * 4 > dataBlockStart) {
                throw new Error(`Truncated EXECUTE_BUNDLES list at command ${i}`);
              }
              const bundleIds = [];
              for (let b = 0; b < bundleCount; b++) {
                bundleIds.push(dataView.getUint32(cursor + b * 4, true));
              }
              cursor += bundleCount * 4;

              if (!currentPassEncoder) {
                // Open pass on enclosing render pass target if not already open
                let targetType = TARGET_OFFSCREEN;
                let targetId = 0;
                let clearColor = [0, 0, 0, 1];
                let scanCursor = cursor;
                let foundTarget = false;

                while (scanCursor + 2 <= dataBlockStart) {
                  const nextOp = dataView.getUint16(scanCursor, true);
                  scanCursor += 2;
                  if (nextOp === OPCODE_RENDER_PASS) {
                    if (scanCursor + 44 <= dataBlockStart) {
                      targetType = dataView.getUint32(scanCursor, true) & 0xff;
                      targetId = dataView.getUint32(scanCursor + 4, true);
                      clearColor = [
                        dataView.getFloat32(scanCursor + 8, true),
                        dataView.getFloat32(scanCursor + 12, true),
                        dataView.getFloat32(scanCursor + 16, true),
                        dataView.getFloat32(scanCursor + 20, true),
                      ];
                      foundTarget = true;
                    }
                    break;
                  } else if (nextOp === OPCODE_RENDER_PASS_MRT) {
                    throw new Error("ExecuteBundles: MRT bundles require an explicit RenderPassMrt opener");
                  } else if (nextOp === OPCODE_RENDER_PASS_DEPTH || nextOp === OPCODE_RENDER_PASS_DEPTH_RESOLVE) {
                    throw new Error(
                      "ExecuteBundles: depth bundles require an explicit RenderPassDepth opener",
                    );
                  } else if (nextOp === OPCODE_RENDER_PASS_RESOLVE) {
                    throw new Error(
                      "ExecuteBundles: resolve passes require an explicit RenderPassResolve opener",
                    );
                  } else if (nextOp === OPCODE_CREATE_BUFFER) {
                    scanCursor += 12;
                  } else if (nextOp === OPCODE_WRITE_BUFFER) {
                    scanCursor += 16;
                  } else if (nextOp === OPCODE_CREATE_TEXTURE) {
                    scanCursor += 20;
                  } else if (nextOp === OPCODE_CREATE_TEXTURE_MULTISAMPLED) {
                    scanCursor += 24;
                  } else if (nextOp === OPCODE_WRITE_TEXTURE) {
                    scanCursor += 24;
                  } else if (nextOp === OPCODE_CREATE_PIPELINE) {
                    scanCursor += 32;
                  } else if (nextOp === OPCODE_CREATE_PIPELINE_MULTISAMPLED) {
                    scanCursor += 36;
                  } else if (nextOp === OPCODE_CREATE_PIPELINE_CULL) {
                    scanCursor += 40;
                  } else if (nextOp === OPCODE_CREATE_PIPELINE_MRT) {
                    if (scanCursor + 56 > dataBlockStart) break;
                    scanCursor += 56 + dataView.getUint32(scanCursor + 12, true) * 8;
                  } else if (nextOp === OPCODE_CREATE_PIPELINE_DEPTH) {
                    scanCursor += 44;
                  } else if (nextOp === OPCODE_CREATE_PIPELINE_DEPTH_CULL) {
                    scanCursor += 52;
                  } else if (nextOp === OPCODE_CREATE_PIPELINE_DEPTH_CULL_COLOR) {
                    scanCursor += 56;
                  } else if (nextOp === OPCODE_CREATE_PIPELINE_DEPTH_MULTISAMPLED) {
                    scanCursor += 60;
                  } else if (nextOp === OPCODE_CREATE_PIPELINE_TEXTURED) {
                    scanCursor += 44;
                  } else if (nextOp === OPCODE_COPY_TEXTURE_TO_BUFFER) {
                    scanCursor += 24;
                  } else if (nextOp === OPCODE_COPY_TEXTURE_TO_BUFFER_LAYOUT) {
                    scanCursor += 28;
                  } else if (nextOp === OPCODE_COPY_BUFFER_TO_TEXTURE) {
                    scanCursor += 20;
                  } else if (nextOp === OPCODE_COPY_TEXTURE_TO_TEXTURE) {
                    scanCursor += 36;
                  } else if (nextOp === OPCODE_RECORD_BUNDLE) {
                    scanCursor += 28;
                  } else if (nextOp === OPCODE_RECORD_BUNDLE_MRT) {
                    if (scanCursor + 36 > dataBlockStart) break;
                    scanCursor += 36 + dataView.getUint32(scanCursor + 24, true) * 4;
                  } else if (nextOp === OPCODE_RECORD_BUNDLE_BATCH) {
                    scanCursor += 36;
                  } else if (nextOp === OPCODE_COPY_BUFFER_TO_BUFFER) {
                    scanCursor += 40;
                  } else if (nextOp === OPCODE_CREATE_COMPUTE_PIPELINE) {
                    if (scanCursor + 30 <= dataBlockStart) {
                      const bindingCount = dataView.getUint32(scanCursor + 22, true);
                      scanCursor += 30 + bindingCount * 16;
                    } else {
                      break;
                    }
                  } else if (nextOp === OPCODE_DISPATCH_COMPUTE || nextOp === OPCODE_DISPATCH_COMPUTE_INDIRECT) {
                    if (scanCursor + 22 <= dataBlockStart) {
                      const bindingCount = dataView.getUint32(scanCursor + 18, true);
                      scanCursor += 22 + bindingCount * 48;
                    } else {
                      break;
                    }
                  } else if (nextOp === OPCODE_SET_VIEWPORT) {
                    scanCursor += 24;
                  } else if (nextOp === OPCODE_SET_SCISSOR_RECT) {
                    scanCursor += 16;
                  } else if (nextOp === OPCODE_SET_DRAW_PARAMETERS) {
                    scanCursor += 12;
                  } else if (nextOp === OPCODE_SET_INDEXED_DRAW_PARAMETERS) {
                    scanCursor += 40;
                  } else if (nextOp === OPCODE_SET_INDIRECT_DRAW_PARAMETERS) {
                    scanCursor += 12;
                  } else if (nextOp === OPCODE_SET_INDEXED_INDIRECT_DRAW_PARAMETERS) {
                    scanCursor += 36;
                  } else if (nextOp === OPCODE_EXECUTE_BUNDLES) {
                    if (scanCursor + 4 <= dataBlockStart) {
                      const cnt = dataView.getUint32(scanCursor, true);
                      scanCursor += 4 + cnt * 4;
                    } else {
                      break;
                    }
                  } else {
                    break;
                  }
                }

                if (!foundTarget && this.lastRenderTargetId) {
                  targetType = TARGET_OFFSCREEN;
                  targetId = this.lastRenderTargetId;
                  foundTarget = true;
                }

                if (!foundTarget) {
                  throw new Error("ExecuteBundles: no active render pass and no target found");
                }

                let targetView, sourceTexture = null;
                if (targetType === TARGET_CANVAS) {
                  if (!canvasContext) {
                    throw new Error("ExecuteBundles: canvas target requires a canvas context");
                  }
                  targetView = getCanvasView();
                } else {
                  const texture = this.textures.get(targetId);
                  if (!texture) {
                    throw new Error(`ExecuteBundles: unknown offscreen targetId ${targetId}`);
                  }
                  usePrepared(texture, !fullTextureWrite(texture, 0, 0, texture.width, texture.height, 1));
                  if (texture.sampleCount !== 1) {
                    throw new Error("ExecuteBundles: multisampled attachments require an explicit render-pass opener");
                  }
                  targetView = texture.createView();
                  sourceTexture = texture;
                }

                currentPassEncoder = encoder().beginRenderPass({
                  colorAttachments: [
                    {
                      view: targetView,
                      clearValue: {
                        r: clearColor[0],
                        g: clearColor[1],
                        b: clearColor[2],
                        a: clearColor[3],
                      },
                      loadOp: "clear",
                      storeOp: "store",
                    },
                  ],
                });
                if (sourceTexture) encodedWrites.add(sourceTexture);
                currentPassTargetKey = `${targetType}:${targetId}:none`;
                passState = {
                  pipelineId: null,
                  uniformBufferId: null,
                  dynamicOffset: null,
                  vertexBufferId: null,
                  boundPipelineId: null,
                };
              }

              const bundleList = [];
              for (const bId of bundleIds) {
                const b = usePrepared(this.bundles.get(bId));
                if (!b) {
                  throw new Error(`ExecuteBundles: unknown bundleId ${bId}`);
                }
                for (const resource of this.bundleResources.get(b) || []) usePrepared(resource);
                bundleList.push(b);
              }

              currentPassEncoder.executeBundles(bundleList);

              // WebGPU Spec Invariant: executeBundles clears pass state!
              // Any following direct draw MUST explicitly rebind pipeline, bind groups, and vertex buffers.
              if (!this.wrongImplSkipBundleStateReset) {
                passState = {
                  pipelineId: null,
                  uniformBufferId: null,
                  dynamicOffset: null,
                  vertexBufferId: null,
                  boundPipelineId: null,
                };
              }
              break;
            }

            case OPCODE_SET_VIEWPORT: {
              if (!currentPassEncoder) {
                throw new Error("SetViewport: no active render pass");
              }
              if (cursor + 24 > dataBlockStart) {
                throw new Error(`Truncated SET_VIEWPORT fields at command ${i}`);
              }
              const x = dataView.getFloat32(cursor, true);
              const y = dataView.getFloat32(cursor + 4, true);
              const width = dataView.getFloat32(cursor + 8, true);
              const height = dataView.getFloat32(cursor + 12, true);
              const minDepth = dataView.getFloat32(cursor + 16, true);
              const maxDepth = dataView.getFloat32(cursor + 20, true);
              cursor += 24;

              currentPassEncoder.setViewport(x, y, width, height, minDepth, maxDepth);
              break;
            }

            case OPCODE_SET_DRAW_PARAMETERS: {
              if (!currentPassEncoder) {
                throw new Error("SetDrawParameters: no active render pass");
              }
              if (cursor + 12 > dataBlockStart) {
                throw new Error(`Truncated SET_DRAW_PARAMETERS fields at command ${i}`);
              }
              pendingDrawParameters = [
                dataView.getUint32(cursor, true),
                dataView.getUint32(cursor + 4, true),
                dataView.getUint32(cursor + 8, true),
              ];
              cursor += 12;
              break;
            }

            case OPCODE_SET_INDIRECT_DRAW_PARAMETERS: {
              if (!currentPassEncoder) throw new Error("SetIndirectDrawParameters: no active render pass");
              if (cursor + 12 > dataBlockStart) throw new Error(`Truncated SET_INDIRECT_DRAW_PARAMETERS fields at command ${i}`);
              pendingIndirectDrawParameters = indirectDrawParameters(
                dataView.getUint32(cursor, true), dataView.getBigUint64(cursor + 4, true), 16,
                "SetIndirectDrawParameters",
              );
              cursor += 12;
              break;
            }

            case OPCODE_SET_INDEXED_DRAW_PARAMETERS:
            case OPCODE_SET_INDEXED_INDIRECT_DRAW_PARAMETERS: {
              const indirect = opcode === OPCODE_SET_INDEXED_INDIRECT_DRAW_PARAMETERS;
              const name = indirect ? "SetIndexedIndirectDrawParameters" : "SetIndexedDrawParameters";
              const fieldBytes = indirect ? 36 : 40;
              if (!currentPassEncoder) {
                throw new Error(`${name}: no active render pass`);
              }
              if (cursor + fieldBytes > dataBlockStart) {
                throw new Error(`Truncated ${indirect ? "SET_INDEXED_INDIRECT_DRAW_PARAMETERS" : "SET_INDEXED_DRAW_PARAMETERS"} fields at command ${i}`);
              }
              const bufferId = dataView.getUint32(cursor, true);
              const formatCode = dataView.getUint32(cursor + 4, true);
              const offsetBig = dataView.getBigUint64(cursor + 8, true);
              const sizeBig = dataView.getBigUint64(cursor + 16, true);
              const instanceCount = indirect ? null : dataView.getUint32(cursor + 24, true);
              const firstIndex = indirect ? null : dataView.getUint32(cursor + 28, true);
              const baseVertex = indirect ? null : dataView.getInt32(cursor + 32, true);
              const firstInstance = indirect ? null : dataView.getUint32(cursor + 36, true);
              const indirectBufferId = indirect ? dataView.getUint32(cursor + 24, true) : null;
              const indirectOffsetBig = indirect ? dataView.getBigUint64(cursor + 28, true) : 0n;
              cursor += fieldBytes;
              if (formatCode !== 0 && formatCode !== 1) {
                throw new Error(`${name}: unsupported index format ${formatCode}`);
              }
              const maxSafe = BigInt(Number.MAX_SAFE_INTEGER);
              if (offsetBig > maxSafe || sizeBig > maxSafe || offsetBig + sizeBig > maxSafe) {
                throw new RangeError(`${name}: index buffer range exceeds Number.MAX_SAFE_INTEGER`);
              }
              const buffer = usePrepared(this.buffers.get(bufferId));
              if (bufferId === 0 || !buffer) {
                throw new Error(`${name}: unknown index bufferId ${bufferId}`);
              }
              const indexWidth = formatCode === 0 ? 2 : 4;
              const offset = Number(offsetBig), size = Number(sizeBig);
              if (!(buffer.usage & 16) ||
                  (buffer.mapState !== undefined && buffer.mapState !== "unmapped")) {
                throw new Error(`${name}: index buffer requires INDEX usage and an unmapped state`);
              }
              if (offset % indexWidth !== 0 || offset + size > buffer.size) {
                throw new RangeError(`${name}: index buffer alignment or binding bounds are invalid`);
              }
              const indexed = {
                buffer, format: formatCode === 0 ? "uint16" : "uint32",
                offset, size, indexWidth, instanceCount, firstIndex, baseVertex, firstInstance,
              };
              if (indirect) {
                pendingIndirectDrawParameters = {
                  ...indirectDrawParameters(indirectBufferId, indirectOffsetBig, 20, name), indexed,
                };
              } else pendingIndexedDrawParameters = indexed;
              break;
            }

            case OPCODE_SET_SCISSOR_RECT: {
              if (!currentPassEncoder) {
                throw new Error("SetScissorRect: no active render pass");
              }
              if (cursor + 16 > dataBlockStart) {
                throw new Error(`Truncated SET_SCISSOR_RECT fields at command ${i}`);
              }
              const x = dataView.getUint32(cursor, true);
              const y = dataView.getUint32(cursor + 4, true);
              const width = dataView.getUint32(cursor + 8, true);
              const height = dataView.getUint32(cursor + 12, true);
              cursor += 16;

              currentPassEncoder.setScissorRect(x, y, width, height);
              break;
            }

            case OPCODE_CREATE_COMPUTE_PIPELINE: {
              closeActivePass();
              if (cursor + 30 > dataBlockStart) {
                throw new RangeError(`Truncated CREATE_COMPUTE_PIPELINE header at command ${i}`);
              }
              const _pad0 = dataView.getUint16(cursor, true);
              const pipelineId = dataView.getUint32(cursor + 2, true);
              const codeOffset = dataView.getUint32(cursor + 6, true);
              const codeLen = dataView.getUint32(cursor + 10, true);
              const entryPointOffset = dataView.getUint32(cursor + 14, true);
              const entryPointLen = dataView.getUint32(cursor + 18, true);
              const bindingCount = dataView.getUint32(cursor + 22, true);
              const _pad1 = dataView.getUint32(cursor + 26, true);
              cursor += 30;

              if (cursor + bindingCount * 16 > dataBlockStart) {
                throw new RangeError(
                  `Truncated CREATE_COMPUTE_PIPELINE binding list at command ${i} (needs ${bindingCount * 16} bytes)`,
                );
              }

              if (codeOffset + codeLen > dataPayload.byteLength) {
                throw new RangeError(
                  `CreateComputePipeline: WGSL code out of bounds (offset ${codeOffset} + len ${codeLen} > payload ${dataPayload.byteLength})`,
                );
              }
              const codeBytes = dataPayload.subarray(codeOffset, codeOffset + codeLen);
              const wgslCode = new TextDecoder("utf-8").decode(codeBytes);

              let entryPoint = "main";
              if (entryPointLen > 0) {
                if (entryPointOffset + entryPointLen > dataPayload.byteLength) {
                  throw new RangeError(
                    `CreateComputePipeline: entry_point out of bounds (offset ${entryPointOffset} + len ${entryPointLen} > payload ${dataPayload.byteLength})`,
                  );
                }
                const epBytes = dataPayload.subarray(
                  entryPointOffset,
                  entryPointOffset + entryPointLen,
                );
                entryPoint = new TextDecoder("utf-8").decode(epBytes);
              }

              const layoutEntries = [];
              const bindingSpecs = new Map();
              let storageBufferCount = 0;

              for (let b = 0; b < bindingCount; b++) {
                const bindingIndex = dataView.getUint32(cursor, true);
                const bindingType = dataView.getUint32(cursor + 4, true);
                const minBindingSize = dataView.getUint32(cursor + 8, true);
                const _pad = dataView.getUint32(cursor + 12, true);
                cursor += 16;

                if (bindingSpecs.has(bindingIndex)) {
                  throw new Error(`CreateComputePipeline: duplicate binding index ${bindingIndex}`);
                }

                let bufferType;
                if (bindingType === BINDING_TYPE_UNIFORM) {
                  bufferType = "uniform";
                } else if (bindingType === BINDING_TYPE_STORAGE_READ) {
                  bufferType = "read-only-storage";
                  storageBufferCount++;
                } else if (bindingType === BINDING_TYPE_STORAGE_READ_WRITE) {
                  bufferType = "storage";
                  storageBufferCount++;
                } else {
                  throw new TypeError(
                    `CreateComputePipeline: invalid binding_type ${bindingType} at index ${b}`,
                  );
                }

                const entry = {
                  binding: bindingIndex,
                  visibility: GPUShaderStage.COMPUTE,
                  buffer: {
                    type: bufferType,
                  },
                };
                if (minBindingSize > 0) {
                  entry.buffer.minBindingSize = minBindingSize;
                }
                layoutEntries.push(entry);
                bindingSpecs.set(bindingIndex, { bindingIndex, bindingType, minBindingSize });
              }

              if (
                this.device.limits &&
                this.device.limits.maxStorageBuffersPerShaderStage !== undefined
              ) {
                if (storageBufferCount > this.device.limits.maxStorageBuffersPerShaderStage) {
                  throw new RangeError(
                    `CreateComputePipeline: storage buffer count ${storageBufferCount} exceeds device limit maxStorageBuffersPerShaderStage (${this.device.limits.maxStorageBuffersPerShaderStage})`,
                  );
                }
              }

              const shaderModule = this.device.createShaderModule({ code: wgslCode });
              const bindGroupLayout = this.device.createBindGroupLayout({ entries: layoutEntries });
              const pipelineLayout = this.device.createPipelineLayout({
                bindGroupLayouts: [bindGroupLayout],
              });
              const computePipeline = this.device.createComputePipeline({
                layout: pipelineLayout,
                compute: {
                  module: shaderModule,
                  entryPoint: entryPoint,
                },
              });

              publishPrepared(this.computePipelines, pipelineId, {
                pipeline: computePipeline,
                bindGroupLayout: bindGroupLayout,
                bindingSpecs: bindingSpecs,
              });
              break;
            }

            case OPCODE_DISPATCH_COMPUTE:
            case OPCODE_DISPATCH_COMPUTE_INDIRECT: {
              closeActivePass();
              const indirect = opcode === OPCODE_DISPATCH_COMPUTE_INDIRECT;
              const commandName = indirect ? "DISPATCH_COMPUTE_INDIRECT" : "DISPATCH_COMPUTE";
              if (cursor + 22 > dataBlockStart) {
                throw new RangeError(`Truncated ${commandName} header at command ${i}`);
              }
              const _pad0 = dataView.getUint16(cursor, true);
              const pipelineId = dataView.getUint32(cursor + 2, true);
              const workgroupCountX = indirect ? null : dataView.getUint32(cursor + 6, true);
              const workgroupCountY = indirect ? null : dataView.getUint32(cursor + 10, true);
              const workgroupCountZ = indirect ? null : dataView.getUint32(cursor + 14, true);
              const indirectBufferId = indirect ? dataView.getUint32(cursor + 6, true) : null;
              const indirectOffsetBig = indirect ? dataView.getBigUint64(cursor + 10, true) : 0n;
              const bindingCount = dataView.getUint32(cursor + 18, true);
              cursor += 22;

              if (cursor + bindingCount * 48 > dataBlockStart) {
                throw new RangeError(
                  `Truncated ${commandName} binding records at command ${i} (needs ${bindingCount * 48} bytes)`,
                );
              }
              if (indirect && (pipelineId === 0 || indirectBufferId === 0)) {
                throw new RangeError("DispatchComputeIndirect: pipeline and indirect buffer IDs must be nonzero");
              }

              const pipelineRecord = usePrepared(this.computePipelines.get(pipelineId));
              if (!pipelineRecord) {
                throw new Error(`DispatchCompute: unknown compute pipelineId ${pipelineId}`);
              }

              if (
                !indirect &&
                this.device.limits &&
                this.device.limits.maxComputeWorkgroupsPerDimension !== undefined
              ) {
                const maxDim = this.device.limits.maxComputeWorkgroupsPerDimension;
                if (
                  workgroupCountX > maxDim ||
                  workgroupCountY > maxDim ||
                  workgroupCountZ > maxDim
                ) {
                  throw new RangeError(
                    `DispatchCompute: workgroup count (${workgroupCountX}, ${workgroupCountY}, ${workgroupCountZ}) exceeds device limit maxComputeWorkgroupsPerDimension (${maxDim})`,
                  );
                }
              }

              const MAX_SAFE_INTEGER_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);
              let indirectBuffer = null;
              let indirectOffset = 0;
              if (indirect) {
                // Argument bytes stay on the GPU. Their contents are validated
                // by WebGPU at execution; only the buffer slice is decoded here.
                if (indirectOffsetBig + 12n > MAX_SAFE_INTEGER_BIGINT) {
                  throw new RangeError("DispatchComputeIndirect: argument range exceeds Number.MAX_SAFE_INTEGER");
                }
                indirectOffset = Number(indirectOffsetBig);
                if (indirectOffset % 4 !== 0) {
                  throw new RangeError("DispatchComputeIndirect: argument offset must be aligned to 4 bytes");
                }
                indirectBuffer = usePrepared(this.buffers.get(indirectBufferId));
                if (!indirectBuffer) {
                  throw new Error(`DispatchComputeIndirect: unknown indirect bufferId ${indirectBufferId}`);
                }
                if (!(indirectBuffer.usage & 0x0100) ||
                    (indirectBuffer.mapState !== undefined && indirectBuffer.mapState !== "unmapped")) {
                  throw new Error("DispatchComputeIndirect: argument buffer requires INDIRECT usage and an unmapped state");
                }
                if (indirectOffset + 12 > indirectBuffer.size) {
                  throw new RangeError("DispatchComputeIndirect: argument range exceeds the buffer bounds");
                }
              }
              const parsedBindings = [];
              const seenBindingIndices = new Set();

              for (let b = 0; b < bindingCount; b++) {
                const bindingIndex = dataView.getUint32(cursor, true);
                const bufferId = dataView.getUint32(cursor + 4, true);
                const offsetBig = dataView.getBigUint64(cursor + 8, true);
                const sizeBig = dataView.getBigUint64(cursor + 16, true);
                const bindingType = dataView.getUint32(cursor + 24, true);
                const _pad = dataView.getUint32(cursor + 28, true);
                const epochLo = dataView.getUint32(cursor + 32, true);
                const epochHi = dataView.getUint32(cursor + 36, true);
                const dataVersionBig = dataView.getBigUint64(cursor + 40, true);
                cursor += 48;

                if (seenBindingIndices.has(bindingIndex)) {
                  throw new Error(`DispatchCompute: duplicate binding index ${bindingIndex}`);
                }
                seenBindingIndices.add(bindingIndex);

                const spec = pipelineRecord.bindingSpecs.get(bindingIndex);
                if (!spec) {
                  throw new Error(
                    `DispatchCompute: pipeline ${pipelineId} has no binding specification for index ${bindingIndex}`,
                  );
                }

                if (bindingType !== spec.bindingType) {
                  throw new TypeError(
                    `DispatchCompute: binding index ${bindingIndex} type mismatch: dispatch has ${bindingType}, pipeline expects ${spec.bindingType}`,
                  );
                }

                if (offsetBig > MAX_SAFE_INTEGER_BIGINT) {
                  throw new RangeError(
                    `DispatchCompute: binding ${bindingIndex} offset exceeds Number.MAX_SAFE_INTEGER`,
                  );
                }
                if (sizeBig > MAX_SAFE_INTEGER_BIGINT) {
                  throw new RangeError(
                    `DispatchCompute: binding ${bindingIndex} size exceeds Number.MAX_SAFE_INTEGER`,
                  );
                }
                const offset = Number(offsetBig);
                const size = Number(sizeBig);

                if (size === 0) {
                  throw new RangeError(
                    `DispatchCompute: binding ${bindingIndex} size must be greater than 0`,
                  );
                }
                if (
                  (bindingType === BINDING_TYPE_STORAGE_READ ||
                    bindingType === BINDING_TYPE_STORAGE_READ_WRITE) &&
                  size % 4 !== 0
                ) {
                  throw new RangeError(
                    `DispatchCompute: storage buffer binding ${bindingIndex} size ${size} must be a multiple of 4 bytes`,
                  );
                }
                if (spec.minBindingSize > 0 && size < spec.minBindingSize) {
                  throw new RangeError(
                    `DispatchCompute: binding ${bindingIndex} size ${size} is smaller than pipeline minBindingSize (${spec.minBindingSize})`,
                  );
                }

                const buffer = usePrepared(this.buffers.get(bufferId));
                if (!buffer) {
                  throw new Error(
                    `DispatchCompute: unknown bufferId ${bufferId} for binding ${bindingIndex}`,
                  );
                }

                if (bindingType === BINDING_TYPE_UNIFORM) {
                  const align =
                    (this.device.limits && this.device.limits.minUniformBufferOffsetAlignment) ||
                    256;
                  if (offset % align !== 0) {
                    throw new RangeError(
                      `DispatchCompute: uniform buffer ${bufferId} offset ${offset} must be aligned to ${align}`,
                    );
                  }
                  if (
                    this.device.limits &&
                    this.device.limits.maxUniformBufferBindingSize !== undefined &&
                    size > this.device.limits.maxUniformBufferBindingSize
                  ) {
                    throw new RangeError(
                      `DispatchCompute: uniform buffer ${bufferId} binding size ${size} exceeds maxUniformBufferBindingSize (${this.device.limits.maxUniformBufferBindingSize})`,
                    );
                  }
                } else if (
                  bindingType === BINDING_TYPE_STORAGE_READ ||
                  bindingType === BINDING_TYPE_STORAGE_READ_WRITE
                ) {
                  const align =
                    (this.device.limits && this.device.limits.minStorageBufferOffsetAlignment) ||
                    256;
                  if (offset % align !== 0) {
                    throw new RangeError(
                      `DispatchCompute: storage buffer ${bufferId} offset ${offset} must be aligned to ${align}`,
                    );
                  }
                  if (
                    this.device.limits &&
                    this.device.limits.maxStorageBufferBindingSize !== undefined &&
                    size > this.device.limits.maxStorageBufferBindingSize
                  ) {
                    throw new RangeError(
                      `DispatchCompute: storage buffer ${bufferId} binding size ${size} exceeds maxStorageBufferBindingSize (${this.device.limits.maxStorageBufferBindingSize})`,
                    );
                  }
                } else {
                  throw new TypeError(
                    `DispatchCompute: invalid binding_type ${bindingType} at binding index ${b}`,
                  );
                }

                if (offset + size > buffer.size) {
                  throw new RangeError(
                    `DispatchCompute: buffer ${bufferId} binding range out of bounds (offset ${offset} + size ${size} = ${offset + size} > buffer size ${buffer.size})`,
                  );
                }

                if (bindingType === BINDING_TYPE_UNIFORM) {
                  const UNIFORM =
                    typeof GPUBufferUsage !== "undefined" && GPUBufferUsage.UNIFORM
                      ? GPUBufferUsage.UNIFORM
                      : 0x0040;
                  if ((buffer.usage & UNIFORM) === 0) {
                    throw new Error(`DispatchCompute: buffer ${bufferId} lacks UNIFORM usage`);
                  }
                } else {
                  const STORAGE =
                    typeof GPUBufferUsage !== "undefined" && GPUBufferUsage.STORAGE
                      ? GPUBufferUsage.STORAGE
                      : 0x0080;
                  if ((buffer.usage & STORAGE) === 0) {
                    throw new Error(`DispatchCompute: buffer ${bufferId} lacks STORAGE usage`);
                  }
                }

                parsedBindings.push({
                  bindingIndex,
                  bufferId,
                  buffer,
                  offset,
                  size,
                  bindingType,
                  epochHi,
                  epochLo,
                });
              }

              if (seenBindingIndices.size !== pipelineRecord.bindingSpecs.size) {
                for (const reqIndex of pipelineRecord.bindingSpecs.keys()) {
                  if (!seenBindingIndices.has(reqIndex)) {
                    throw new Error(
                      `DispatchCompute: missing binding index ${reqIndex} required by pipeline ${pipelineId}`,
                    );
                  }
                }
              }

              for (let b = 0; b < parsedBindings.length; b++) {
                const pb = parsedBindings[b];
                if (pb.bindingType === BINDING_TYPE_STORAGE_READ_WRITE) {
                  // A dispatch usage scope covers the whole native buffer,
                  // including aliases whose bound byte ranges do not overlap.
                  if (indirect && pb.buffer === indirectBuffer) {
                    throw new Error("DispatchComputeIndirect: argument buffer cannot also be bound as writable storage");
                  }
                  encodedEpochs.set(pb.bufferId, { epochHi: pb.epochHi, epochLo: pb.epochLo, preparation });
                  encodedWrites.add(pb.buffer);
                }
              }

              const bindGroupEntries = parsedBindings.map((pb) => ({
                binding: pb.bindingIndex,
                resource: {
                  buffer: pb.buffer,
                  offset: pb.offset,
                  size: pb.size,
                },
              }));

              const bindGroup = this.device.createBindGroup({
                layout: pipelineRecord.bindGroupLayout,
                entries: bindGroupEntries,
              });

              const pass = encoder().beginComputePass();
              pass.setPipeline(pipelineRecord.pipeline);
              pass.setBindGroup(0, bindGroup);
              if (indirect) {
                pass.dispatchWorkgroupsIndirect(indirectBuffer, indirectOffset);
              } else {
                pass.dispatchWorkgroups(workgroupCountX, workgroupCountY, workgroupCountZ);
              }
              pass.end();
              break;
            }

            default:
              throw new Error(`Unknown opcode: ${opcode}`);
          }
        }

        if (pendingDrawParameters || pendingIndexedDrawParameters || pendingIndirectDrawParameters) {
          throw new Error(`${pendingParameterName()} has no following RenderPass or RenderPassDepth`);
        }
        closeActivePass();
        frameCanvasTexture = null;
        frameCanvasView = null;
        // Finish and submit synchronously inside the error scope
        const commandBuffer = encoder().finish();
        this.device.queue.submit([commandBuffer]);
        submitted = true;
        for (const value of encodedWrites) publishWrite(value);
        // Recording can fail after a copy or dispatch. Publish its epoch only
        // after submit returns, and retain the validation receipt for readback.
        for (const [id, epoch] of encodedEpochs) this.bufferEpochs.set(id, epoch);
      } finally {
        for (const sb of stagingBuffers) {
          sb.destroy();
        }
      }
    });
    preparation.promise = Promise.all([completion, ...dependencies]).then(
      () => finishPreparation(false),
      (error) => { finishPreparation(true); throw error; },
    );
    // withErrorScopes already completed its synchronous push/encode/submit/pop
    // body. A release earlier in the packet can now observe the correct queue
    // high-water mark, including encoded uses that preceded the release.
    this.flushRetirements();
    // Keep bookkeeping in queue-effect order even when scope promises settle
    // in another order. Never invoke the observer while device scopes are open.
    try {
      if (submitted && onSubmitted !== null) {
        const observation = onSubmitted();
        if (observation && typeof observation.then === "function") {
          // Reject async observers without leaving their rejection unowned.
          void Promise.resolve(observation).catch(() => {});
          throw new TypeError("onSubmitted must complete synchronously");
        }
      }
    } catch (error) {
      // The already-issued work still owns its asynchronous scope results.
      await preparation.promise.catch(() => {});
      throw error;
    }
    await preparation.promise;
  }

  /**
   * Reads back data from a map-readable buffer.
   */
  async readbackBuffer(bufferId, byteLength) {
    const device = this.device;
    const deviceGeneration = this.deviceGeneration;
    if (!device) throw new Error("readbackBuffer: device not initialized");
    const buffer = this.buffers.get(bufferId);
    if (!buffer) {
      throw new Error(`readbackBuffer: unknown bufferId ${bufferId}`);
    }
    if (this.destroyedResources.has(buffer)) {
      throw new Error("readbackBuffer: resource residency has already been retired");
    }

    // WebGPU permits one mapping per native buffer. A failed second map must
    // not unmap the first reader, even when two packet IDs alias that buffer.
    if (this.readbackPins.has(buffer) || buffer.mapState === "pending" || buffer.mapState === "mapped") {
      throw new Error("readbackBuffer: buffer already has an active mapping");
    }

    // Capture metadata with this buffer: a later packet can reuse its numeric ID
    // while mapAsync is pending, but must not relabel these older GPU bytes.
    const allocation = this.pendingPreparations.get(buffer);
    const content = this.pendingWrites.get(buffer);
    const { epochHi, epochLo, preparation } = this.bufferEpochs.get(bufferId) || { epochHi: 0, epochLo: 0 };
    this.readbackPins.add(buffer);
    const retirement = this.retiringResources.get(buffer);
    if (retirement) retirement.lastUse++;
    let copy;
    try {
      // mapAsync can succeed on an older buffer value when an invalid command
      // buffer was discarded. Never stamp those bytes with the failed writer's epoch.
      // Observe failures concurrently so a stalled map cannot hide a rejected
      // producer; the finally block also cancels a still-pending mapping.
      const mapped = Promise.all([
        buffer.mapAsync(GPUMapMode.READ, 0, byteLength),
        allocation?.promise, content?.promise, preparation?.promise,
      ]);
      if (this.wrongImplSkipReadbackDeviceCheck) await mapped;
      else await this.waitForDevice(mapped, device, deviceGeneration,
        "readbackBuffer: device changed before mapping completed");
      if (
        !this.wrongImplSkipReadbackDeviceCheck &&
        (this.device !== device || this.deviceGeneration !== deviceGeneration)
      ) {
        throw new Error("readbackBuffer: device changed before mapping completed");
      }
      copy = new Uint8Array(buffer.getMappedRange(0, byteLength).slice(0));
    } finally {
      try {
        buffer.unmap();
      } finally {
        this.readbackPins.delete(buffer);
        this.flushRetirements();
      }
    }

    copy.epochHi = epochHi;
    copy.epochLo = epochLo;
    copy.bufferId = bufferId;
    copy.deviceGeneration = deviceGeneration;
    copy.data = copy;
    return copy;
  }
}
