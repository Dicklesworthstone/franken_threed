/** r186 TSL compute on F3D-owned WebGPU pipelines and storage.
 * WGSLNodeBuilder and NodeFrame are retained source shader/update preparation;
 * no upstream renderer or backend is constructed or used to submit commands.
 * Initialized calls capture their uniforms, storage upload versions and dispatch
 * sizes before joining the renderer FIFO. Deferred GPU submission must not turn
 * distinct application updates into repeated execution of the last state.
 * StorageTexture kernels share native residency with scene materials. Ready
 * CPU data textures also provide read-only, call-time-versioned sampled inputs.
 * Native color and depth RenderTarget inputs borrow their attachments through
 * the FIFO submission, including both aspects of one target. No UV replica,
 * readback or CPU upload is introduced. Sampled image/canvas inputs retain
 * private call-time pixels through the same source texture owner. */
import {createGpuCompute, captureGpuReadback} from './gpu_compute.mjs';
import {captureComputeAttributeView, refreshComputeAttributeView} from './gpu_compute_attributes.mjs';
import {copyComputeBufferToTarget} from './gpu_compute_texture_copy.mjs';
import {createThreeStorageTextures, inspectThreeStorageTexture} from './three_storage_textures.mjs';
import {createGpuThreeTextures} from './three_textures.mjs';
import {createThreeComputeTextures, nativeShaderTextureLayout} from './three_compute_textures.mjs';
import {createThreeComputeTargets} from './three_compute_targets.mjs';
import {createThreeFramebufferTextures} from './three_framebuffer_textures.mjs';
import {createThreeDepthTextures} from './three_depth_textures.mjs';
import {withStorageTextureCopies} from './three_storage_texture_copy.mjs';
import {assertThreeNativeComputeOutsideCapture, assertThreeNativeTextureWrite} from './three_node_shadows.mjs';

export class ThreeComputeError extends Error {
  constructor(code, message) {
    super(`THREE_COMPUTE_${code}: ${message}`);
    this.name = 'ThreeComputeError'; this.code = `THREE_COMPUTE_${code}`;
  }
}
const fail = (code, message) => { throw new ThreeComputeError(code, message); };
// r186's yieldToMain is internal to the WebGPU bundle. Use its host boundary
// only in public asynchronous compilation. Offline builders have neither API.
export function yieldThreeCompilation() {
  const scheduler = globalThis.self?.scheduler;
  if (typeof scheduler?.yield === 'function') return scheduler.yield();
  if (typeof requestAnimationFrame === 'function') return new Promise(resolve => requestAnimationFrame(resolve));
}

const listOf = (nodes, compile = false) => {
  const list = Array.isArray(nodes) ? nodes : [nodes];
  // r186 validates only the first dispatch up front. Initialization can
  // replace or append later work. Public compilation checks the whole input.
  if (compile ? !list.length || list.some(node => node?.isComputeNode !== true) : list[0]?.isComputeNode !== true)
    fail('SOURCE', 'Expected a ComputeNode or a nonempty array of ComputeNodes');
  return list;
};

// r186 accounts for the public handle on first use, even if range validation
// fails. A release only unmaps it. Disposal ends this renderer's entry.
function trackReadback(info, target) {
  if (!target?.isReadbackBuffer || !info.createReadbackBuffer || info.memoryMap.has(target)) return;
  info.createReadbackBuffer(target);
  const owner = new WeakRef(info), entry = info.memoryMap.get(target);
  function dispose() {
    target.removeEventListener('dispose', dispose);
    const current = owner.deref();
    if (current?.memoryMap.get(target) === entry) current.destroyReadbackBuffer(target);
  }
  target.addEventListener('dispose', dispose);
}

function createThreeCompute(renderer, three) {
  if (three.REVISION !== '186' || typeof three.WGSLNodeBuilder !== 'function' || !renderer._nodes?.nodeFrame?.updateNode)
    fail('SOURCE', 'Supply the pinned r186 three/webgpu namespace for TSL compute');
  const device = renderer._device, frame = renderer._nodes.nodeFrame;
  const textureOwner = renderer._getSampledTextureInputs();
  const gpu = createGpuCompute(device, {signal: renderer._targetLifetime.signal,
    onReadbackChange(count, bytes) {
      const memory = renderer.info.memory;
      // Standalone adapters without r186 Info expose physical totals only.
      if (!memory || renderer._disposed || renderer.info.createReadbackBuffer) return;
      memory.total += bytes - memory.readbackBuffersSize;
      memory.readbackBuffers = count; memory.readbackBuffersSize = bytes;
    }});
  const programs = new Map(), listeners = new Map(), building = new Set();
  const uniformKeys = new WeakMap(), uniformVersions = new WeakMap(), stages = new Map();
  const captured = new WeakMap(), uploaded = new WeakMap(), payloads = new Set(), compiling = new Set();
  const uploadLayouts = new WeakMap();
  const readLeases = new WeakMap(), readResources = new WeakMap();
  const transfers = new Set();
  let transferFailure = null;
  const maxSnapshotBytes = 128 * 1024 * 1024;
  let disposed = false, uniformVersion = 0, snapshotBytes = 0, issuing = false, capturingReads = false;
  function live() {
    if (disposed || renderer._disposed) fail('DISPOSED', 'Renderer compute execution is disposed');
  }
  function validateAttribute(attribute) {
    if (!(attribute?.isStorageBufferAttribute || attribute?.isStorageInstancedBufferAttribute || attribute?.isIndirectStorageBufferAttribute) ||
        attribute.isInterleavedBufferAttribute || attribute.normalized || !ArrayBuffer.isView(attribute.array) ||
        !Number.isSafeInteger(attribute.itemSize) || attribute.itemSize < 1 || !Number.isSafeInteger(attribute.count) || attribute.count < 1 ||
        attribute.array.length !== attribute.count * attribute.itemSize)
      fail('STORAGE', 'Expected an unnormalized storage attribute with a positive item stride and a complete typed array');
    if (![Float32Array, Int32Array, Uint32Array, Int16Array, Uint16Array, Int8Array, Uint8Array].includes(attribute.array.constructor))
      fail('STORAGE', 'Storage attributes require f32 or integer components');
  }
  function normalize(attribute, update, index = false) {
    live(); validateAttribute(attribute);
    // r186 StructTypeNode supplies its padded stride in 32-bit words. Preserve
    // those bytes, including mixed integer fields and matrix-column padding;
    // a storage item need not be a vertex-sized scalar/vector (H8 uses 20 words).
    let array = attribute.array, layout = uploadLayouts.get(attribute);
    if (!layout) {
      if (array instanceof Int8Array || array instanceof Int16Array) array = new Int32Array(array);
      else if (array instanceof Uint8Array || array instanceof Uint16Array) {
        array = new Uint32Array(array);
        // The source remaps restart indices only while promoting an initial
        // INDEX allocation. Later Uint32 updates and shader/compute-first
        // storage allocations keep 65535 as an ordinary value.
        if (index) for (let i = 0; i < array.length; i++)
          if (array[i] === 0xffff) array[i] = 0xffffffff;
      }
      layout = {itemSize: attribute.itemSize, paddedItemSize: attribute.itemSize === 3 ? 4 : null};
      uploadLayouts.set(attribute, layout);
    }
    if (update && layout.paddedItemSize !== null) {
      // The pinned uploader retains its original input stride even after the
      // first public array replacement. Reapply that same layout on accepted
      // updates; interpreting the now-four-word array as an already-packed
      // input would change both public and GPU-visible source histories.
      const {itemSize, paddedItemSize} = layout;
      const padded = new array.constructor(attribute.count * paddedItemSize);
      for (let i = 0; i < attribute.count; i++) padded.set(array.subarray(i * itemSize, i * itemSize + itemSize), i * paddedItemSize);
      array = padded; attribute.itemSize = paddedItemSize;
    }
    attribute.array = array;
    return array;
  }
  function free(record) {
    if (!record.data) return;
    if (record.pendingUniform) carryUniformRanges(record);
    gpu.releaseUpload(record.admission); record.admission = null;
    snapshotBytes -= record.charged; record.charged = 0; record.data = null; payloads.delete(record);
  }
  function snapshot(key, array, version, uniform, deferred, ranges = []) {
    if (!ArrayBuffer.isView(array) || array instanceof DataView) fail('BUFFER', 'Expected a typed uniform or storage buffer');
    const previous = !uniform && captured.get(key);
    // Native Attributes.update observes DynamicDrawUsage at each admitted
    // geometry/binding update, even when needsUpdate never advanced version.
    // Give that use its own payload identity, including synchronous compute:
    // the GPU owner must not deduplicate an edited array at the same version.
    const dynamic = !uniform && key.usage === three.DynamicDrawUsage;
    if (!uniform && !dynamic && previous?.version === version &&
        (previous.data || uploaded.get(key) === previous)) return previous;
    const copy = deferred || dynamic, charged = copy ? array.byteLength : 0;
    if (charged > maxSnapshotBytes - snapshotBytes) fail('BUDGET', 'Queued compute uploads exceed the snapshot byte budget');
    const data = copy ? new array.constructor(array) : array;
    const admission = !uniform && copy ? gpu.captureUpload(key, data, version) : null;
    const proof = uniform ? null : Object.freeze({attribute: key, identity: dynamic ? null : Object.freeze({})});
    const record = {key, proof, source: array, byteLength: array.byteLength, scalar: array.constructor,
      itemSize: key.itemSize, count: key.count, version, uniform, dynamic, data, charged, ranges, admission, refs: 0};
    snapshotBytes += charged; payloads.add(record);
    captured.set(key, record);
    return record;
  }
  function uniformRecord(binding, key, deferred, changed) {
    // A false result refers to the last capture, which may still be in
    // the FIFO, not the older GPU bytes.
    const previous = captured.get(key);
    if (changed === false && previous &&
        (previous.data || uploaded.get(key) === previous && gpu.getBuffer(key))) return previous;
    const source = binding.buffer;
    const array = source instanceof ArrayBuffer ? new Uint8Array(source) : source;
    // null means allocation without an upload. An empty range list on a
    // changed buffer, in contrast, requests every word.
    const ranges = changed === false ? null : [];
    // r186 reuses the range objects and clears the list after binding.
    // Capture by value and join neighbours only. CPU edits in gaps stay private.
    if (ranges) for (const {start, count} of binding.updateRanges ?? []) {
      const last = ranges.at(-1);
      if (last && last.start + last.count === start) last.count += count;
      else ranges.push({start, count});
    }
    const record = snapshot(key, array, ++uniformVersion, true, deferred, ranges);
    if (previous && !previous.issued && previous.scalar === record.scalar &&
        previous.byteLength === record.byteLength && ranges?.length !== 0) record.pendingUniform = previous;
    return record;
  }
  function carryUniformRanges(record) {
    // A synchronous write can throw after update() has advanced the source
    // value cache. Resolve the predecessor at issuance, since an earlier
    // queued dispatch may have succeeded in between. Never fill a gap.
    const pending = record.pendingUniform;
    record.pendingUniform = null;
    if (pending.issued) return;
    if (pending.pendingUniform) carryUniformRanges(pending);
    if (!pending.ranges) return;
    if (!record.ranges || !pending.ranges.length) record.ranges = pending.ranges;
    else {
      const combined = pending.ranges.concat(record.ranges).sort((a, b) => a.start - b.start);
      record.ranges = [];
      for (const {start, count} of combined) {
        const last = record.ranges.at(-1);
        if (last && start <= last.start + last.count) last.count = Math.max(last.count, start + count - last.start);
        else record.ranges.push({start, count});
      }
    }
  }
  function deferUpload(record) {
    if (!record.data || record.charged) return;
    const charged = record.data.byteLength;
    if (charged > maxSnapshotBytes - snapshotBytes) fail('BUDGET', 'Queued compute uploads exceed the snapshot byte budget');
    const data = new record.data.constructor(record.data);
    const admission = record.uniform ? null : gpu.captureUpload(record.key, data, record.version);
    record.data = data; record.admission = admission; record.charged = charged;
    snapshotBytes += charged;
  }
  function upload(record) {
    if (record.pendingUniform) carryUniformRanges(record);
    const {key, version, uniform, ranges} = record;
    if (uploaded.get(key) === record) {
      const buffer = gpu.getBuffer(key);
      if (buffer) return buffer;
    }
    if (!record.data) fail('STALE', 'A consumed upload snapshot cannot recreate released storage');
    const buffer = gpu.upload(key, record.data, version, {uniform, ranges, admission: record.admission});
    if (uniform) record.issued = true;
    uploaded.set(key, record);
    // Ranges are consumed at capture, where the source admits the update.
    // Deferred submission must not erase newer requests at the same version.
    // r186's native uploader leaves the WebGL-only onUpload callback inert.
    return buffer;
  }
  function attributeRecord(attribute, deferred, indirect = false, index = false) {
    // Ordinary indirect BufferAttributes retain their raw words. Storage-backed
    // inputs retain the source backend's shared normalization (including vec3
    // padding), so compute and drawing observe the same allocation/layout.
    if (indirect && (!(attribute instanceof three.BufferAttribute) || attribute.isInterleavedBufferAttribute ||
        attribute.normalized || ![Uint32Array, Int32Array].includes(attribute.array?.constructor) ||
        !Number.isSafeInteger(attribute.itemSize) || attribute.itemSize < 1 ||
        !Number.isSafeInteger(attribute.count) || attribute.count < 1 ||
        attribute.array.length !== attribute.itemSize * attribute.count))
      fail('INDIRECT', 'Indirect drawing requires a complete unnormalized source 32-bit integer buffer attribute');
    const plainIndirect = indirect && !attribute.isStorageBufferAttribute && !attribute.isStorageInstancedBufferAttribute;
    const version = attribute.version ?? 0, previous = captured.get(attribute);
    const initialized = !!(previous?.data || gpu.getBuffer(attribute));
    const update = !previous || previous.version !== version || attribute.usage === three.DynamicDrawUsage;
    const array = plainIndirect ? attribute.array : normalize(attribute, update, index);
    let ranges = (attribute.updateRanges ?? []).map(({start, count}) => ({start, count}));
    if (!Number.isSafeInteger(version) || version < 0 || ranges.some(({start, count}) =>
      !Number.isSafeInteger(start) || start < 0 || !Number.isSafeInteger(count) || count < 0 || start + count > array.length))
      fail('STORAGE', 'Expected a nonnegative storage version and in-bounds update ranges');
    const layout = !plainIndirect && uploadLayouts.get(attribute);
    if (initialized && layout?.paddedItemSize != null) {
      const {itemSize, paddedItemSize} = layout;
      ranges = ranges.map(({start, count}) => {
        const first = Math.floor(start / itemSize), last = Math.ceil((start + count) / itemSize);
        return {start: first * paddedItemSize, count: (last - first) * paddedItemSize};
      });
      if (ranges.some(({start, count}) => start + count > array.length))
        fail('STORAGE', 'Padded storage update ranges exceed the source allocation');
    }
    const record = snapshot(attribute, array, version, false, deferred, ranges);
    // r186 Attributes records the first use, after backend stride/type
    // promotion. Compute bindings and geometry can share this same allocation.
    const info = renderer.info;
    if (info.memoryMap && !info.memoryMap.has(attribute)) {
      if (index) info.createIndexAttribute(attribute);
      else if (indirect || attribute.isIndirectStorageBufferAttribute) info.createIndirectStorageAttribute(attribute);
      else info.createStorageAttribute(attribute);
    }
    // The first source allocation uploads everything without consuming ranges.
    // Later admitted updates consume them now, before another binding/current
    // callback can observe this attribute. Clearing at deferred submission would
    // both repeat old ranges and erase newer requests at an unchanged version.
    if (record !== previous && initialized && ranges.length) attribute.clearUpdateRanges?.();
    return record;
  }
  function readRecord(lease) {
    live();
    const value = readLeases.get(lease);
    if (!value || value.released) fail('STALE', 'Native graphics storage lease is foreign or released');
    return value.record;
  }
  function validateReads(leases) {
    live();
    const histories = new Map(), records = new Set(), accesses = new Map();
    const access = (attribute, writable) => {
      const previous = accesses.get(attribute);
      if (previous !== undefined && previous !== writable)
        fail('STORAGE_CONFLICT', 'One native render pass cannot combine writable storage with a read-only or vertex/index use of the same attribute');
      accesses.set(attribute, writable);
    };
    for (const lease of leases) {
      const record = readRecord(lease), value = readLeases.get(lease);
      let history = histories.get(record.key);
      if (!history) {
        history = {first: record, last: record, records: new Set(), geometryUploads: new Set(), generated: false, indirect: false};
        histories.set(record.key, history);
      }
      if (!history.records.has(record)) { history.records.add(record); history.last = record; }
      history.generated ||= value.vertex === true;
      history.indirect ||= value.indirect === true;
      if (value.geometryUpload) history.geometryUploads.add(record);
      const first = history.first;
      if (first.byteLength !== record.byteLength || first.scalar !== record.scalar ||
          first.itemSize !== record.itemSize || first.count !== record.count)
        fail('READ_CONFLICT', 'Multiple host upload versions require one unchanged storage allocation layout');
      if (!record.data && (uploaded.get(record.key) !== record || !gpu.getBuffer(record.key)))
        fail('STALE', 'Native graphics storage residency was released before its captured use');
      access(record.key, value.writable);
      records.add(record);
    }
    // The first geometry upload may follow shader-storage uploads or retained
    // bundle reads. Only new geometry admissions consume that source gate;
    // already accepted reads must follow the final allocation without another
    // upload. Combined generated-vertex/indirect histories stay outside this
    // profile, including their shared first-geometry-use gate.
    for (const history of histories.values()) if (history.records.size > 1 && history.generated &&
        (history.indirect || history.geometryUploads.size > 1))
      fail('READ_CONFLICT', 'One render requires a single new geometry upload without combined indirect aliases');
    // Consume admission provenance only after the complete history succeeds.
    // Repeated preparation and warm bundle wrappers can retain the same opaque
    // lease; that accepted use is no longer a fresh geometry upload. Versions,
    // allocation identities and immutable draw proofs remain unchanged.
    for (const lease of leases) readLeases.get(lease).geometryUpload = false;
    // r186 updates shader storage during object traversal, then submits the
    // render encoder at finishRender. All draws sharing that allocation see
    // the accumulated uploads, including partial ranges, at submission time.
    // Keep every admitted upload in source order; choosing only the last CPU
    // snapshot would discard earlier ranges or overwrite GPU-authored bytes.
    return {records, histories};
  }
  function admittedRead(previous) {
    // Retained bindings observe uploads admitted before this logical render.
    // Never scan current CPU data or select a later queued version at submit.
    const pending = captured.get(previous.key), resident = uploaded.get(previous.key);
    return pending && (pending.data || pending === resident) ? pending : resident ?? previous;
  }
  const storageReads = Object.freeze({
    captureDispatch(run) {
      live();
      if (capturingReads || issuing) fail('REENTRY', 'Cannot reenter native storage capture or upload');
      capturingReads = true;
      try { return run(); } finally { capturingReads = false; }
    },
    capture(attribute, {writable = false, indirect = false, index = false} = {}) {
      live();
      if (issuing) fail('REENTRY', 'Cannot capture native storage from an upload callback');
      if (typeof writable !== 'boolean' || typeof indirect !== 'boolean' || typeof index !== 'boolean' ||
          writable && (indirect || index) || indirect && index)
        fail('STORAGE', 'Native storage access must be a captured boolean and index/indirect use must be distinct and read-only');
      const record = attributeRecord(attribute, true, indirect, index), lease = Object.freeze({});
      record.refs++; readLeases.set(lease, {record, writable, indirect, vertex: false, released: false});
      return lease;
    },
    retain(lease) {
      const record = readRecord(lease), value = readLeases.get(lease), next = Object.freeze({});
      record.refs++; readLeases.set(next, {...value, geometryUpload: false, released: false});
      return next;
    },
    uploadIdentity(lease) {
      return readRecord(lease).proof;
    },
    refreshIndirect(lease) {
      const previous = readRecord(lease);
      if (!readLeases.get(lease).indirect) fail('INDIRECT', 'Expected a captured indirect argument use');
      // Reused source bindings still read the current GPU allocation. Select
      // only an upload already admitted before this render: never scan current
      // CPU data, and never resolve a later queued compute version at submit.
      const record = admittedRead(previous);
      if (record.byteLength !== previous.byteLength)
        fail('INDIRECT', 'A reused indirect command cannot replace its captured buffer allocation size');
      const next = Object.freeze({});
      record.refs++; readLeases.set(next, {record, writable: false, indirect: true, released: false});
      return next;
    },
    refreshStorage(lease) {
      const previous = readRecord(lease), record = admittedRead(previous);
      if (record === previous) return null;
      if (record.byteLength !== previous.byteLength)
        fail('STORAGE', 'A retained storage binding cannot replace its captured buffer allocation size');
      const value = readLeases.get(lease), next = Object.freeze({});
      record.refs++; readLeases.set(next, {record, writable: value.writable, indirect: value.indirect,
        vertex: value.vertex, released: false});
      return next;
    },
    captureIndirectAlias(lease, indirectLease) {
      const previous = readRecord(lease), record = readRecord(indirectLease);
      if (!readLeases.get(indirectLease).indirect) fail('INDIRECT', 'Expected a captured indirect argument use');
      if (previous.key !== record.key) return null;
      if (record.byteLength !== previous.byteLength)
        fail('INDIRECT', 'A reused indirect storage alias cannot replace its captured buffer allocation size');
      // Retained shader/vertex bindings alias the same source GPU allocation.
      // Follow this draw's admitted indirect history, never a later CPU edit
      // or queued dispatch. Preserve access so writable aliases still fail.
      const value = readLeases.get(lease), next = Object.freeze({});
      record.refs++; readLeases.set(next, {record, writable: value.writable, indirect: value.indirect,
        vertex: value.vertex, released: false});
      return next;
    },
    validate(leases) {
      const {records, histories} = validateReads(leases);
      // Geometry retains the submitted allocation's final content version,
      // not a later mutable CPU request. Derive new immutable views; existing
      // queued geometry proofs keep their original strict version checks.
      return Object.freeze({refreshVertexAttribute(lease, view) {
        const record = readRecord(lease);
        if (!records.has(record) || !readLeases.get(lease).vertex)
          fail('STORAGE', 'Vertex history refresh requires this render\'s captured vertex use');
        return refreshComputeAttributeView(device, record.key, view, histories.get(record.key).last.version);
      }});
    },
    vertexAttribute(lease, view) {
      const record = readRecord(lease);
      const value = readLeases.get(lease);
      value.vertex = true; value.geometryUpload = true;
      return captureComputeAttributeView(device, record.key, view, record.version);
    },
    refreshVertexAttribute(lease, view) {
      const record = readRecord(lease);
      return refreshComputeAttributeView(device, record.key, view, record.version);
    },
    withReads(leases, run) {
      const {records, histories} = validateReads(leases);
      if (issuing || capturingReads) fail('REENTRY', 'Cannot submit native storage during capture or upload');
      issuing = true;
      try {
        // Geometry preparation may already have published this complete
        // history at the FIFO boundary. Never replay its earlier uploads over
        // the final resident version or over GPU results produced since then.
        const resident = new Map();
        for (const [attribute, history] of histories)
          if (uploaded.get(attribute) === history.last) resident.set(attribute, gpu.getBuffer(attribute));
        for (const record of records) {
          const buffer = resident.get(record.key) ?? upload(record);
          let resource = readResources.get(buffer);
          if (!resource) { resource = Object.freeze({buffer}); readResources.set(buffer, resource); }
          record.resource = resource;
        }
        return run();
      } finally { issuing = false; }
    },
    resolve(lease) {
      const record = readRecord(lease);
      if (!issuing || !record.resource) fail('STORAGE', 'Resolve native storage only during its submitted read interval');
      return record.resource;
    },
    release(lease) {
      const value = readLeases.get(lease);
      if (!value || value.released) return;
      value.released = true;
      if (--value.record.refs === 0) free(value.record);
    },
  });
  function retainUniforms(groups) {
    // WGSLNodeBuilder can return the same binding to several kernels.
    // The last live program ends the allocation generation. An older FIFO
    // request may still need that generation until it submits.
    const uniforms = new Map();
    for (const group of groups) for (const binding of group.bindings) {
      if (!binding.isUniformBuffer || uniforms.has(binding)) continue;
      let key = uniformKeys.get(binding);
      if (!key) uniformKeys.set(binding, key = {programs: 0, selected: 0, retained: 0});
      key.programs++; key.retained++;
      uniforms.set(binding, key);
    }
    return uniforms;
  }
  function releaseUniforms(entry) {
    for (const key of entry.uniforms.values()) if (--key.retained === 0) gpu.release(key);
  }
  // A node update can still observe the previous pipeline. Publish the new
  // bindings only on selection, independently of old uses awaiting the FIFO.
  function releaseBuffers(selection) {
    for (const [binding, key] of selection.buffers)
      if (--key.selected === 0) renderer.info.destroyUniformBuffer(binding);
    selection.buffers.clear();
  }
  function releaseStage(stage) {
    if (stage && --stage.usedTimes === 0) {
      stages.delete(stage.code);
      if (renderer.info.memoryMap.has(stage)) renderer.info.destroyProgram(stage);
    }
  }
  function selectStage({selection, shader}) {
    if (!renderer.info.memoryMap || selection.stage?.code === shader.code) return;
    releaseStage(selection.stage);
    const stage = stages.get(shader.code) ?? shader;
    selection.stage = stage;
    if (stage.usedTimes++ === 0) {
      stages.set(stage.code, stage);
      renderer.info.createProgram(stage);
    }
  }
  function forget(node, replacing = false) {
    const entry = programs.get(node);
    if (entry) {
      entry.retired = true;
      if (!replacing) {
        releaseStage(entry.selection.stage);
        releaseBuffers(entry.selection);
      }
      for (const [binding, key] of entry.uniforms) if (--key.programs === 0) {
        uniformKeys.delete(binding);
        binding.release?.();
      }
      if (!entry.uses) releaseUniforms(entry);
    }
    // Storage is renderer-owned, not owned by one kernel.
    programs.delete(node);
  }
  function initialize(node) {
    let owner = listeners.get(node);
    if (owner?.initialized) return;
    if (!owner) {
      if (listeners.size >= 256) fail('BUDGET', 'Compute nodes exceed the renderer program budget');
      owner = {unbuilt: 0, dispose() {
        node.removeEventListener?.('dispose', owner.dispose); listeners.delete(node);
        forget(node);
        // Each r186 attempt installs a disposal listener before building.
        // Bindings.deleteForCompute looks up missing bindings synchronously,
        // which can run authored setup again without creating a pipeline.
        for (let i = 0; i < owner.unbuilt; i++) createBuilder(node).build().getBindings();
      }};
      listeners.set(node, owner); node.addEventListener?.('dispose', owner.dispose);
    }
    owner.initialized = true;
    try { node.onInitFunction?.call(node, {renderer}); }
    catch (error) { if (listeners.get(node) === owner) owner.dispose(); throw error; }
    live();
    if (listeners.get(node) !== owner) fail('STALE', 'Compute node was disposed during initialization');
  }
  function workgroupSize(node) {
    const size = node.workgroupSize, limits = device.limits ?? {};
    if (!Array.isArray(size) || size.length < 1 || size.length > 3 ||
        size.some((n, i) => !Number.isSafeInteger(n) || n < 1 ||
          n > (limits[['maxComputeWorkgroupSizeX', 'maxComputeWorkgroupSizeY', 'maxComputeWorkgroupSizeZ'][i]] ?? [256, 256, 64][i])) ||
        size.reduce((a, b) => a * b, 1) > (limits.maxComputeInvocationsPerWorkgroup ?? 256))
      fail('DISPATCH', 'Compute workgroup size exceeds device limits');
    return size;
  }
  function textureBinding(binding) {
    // NodeSampledTexture/NodeSampler update their cached .texture from .value.
    // Select the live value even before binding.update() is called for this turn.
    const texture = binding.textureNode ? binding.textureNode.value : binding.texture;
    return {texture,
      isSampler: binding.isSampler, isSampledTexture: binding.isSampledTexture,
      samplerIdentity: binding.isSampler && !binding.isSampledTexture ? binding : null,
      comparison: texture?.isDepthTexture === true && texture.compareFunction !== null &&
        binding.textureNode?.isSampleCompare?.() === true && renderer.hasCompatibility(three.Compatibility.TEXTURE_COMPARE),
      store: binding.store, access: binding.access, mipLevel: binding.mipLevel};
  }
  function shaderLayout(selection, layout) {
    const texture = nativeShaderTextureLayout(renderer, selection.texture, layout.texture);
    return texture === layout.texture ? layout : {...layout, texture};
  }
  function textureLayout(binding) {
    const selection = textureBinding(binding);
    // Reject incompatible pending readers during cold program preparation and
    // warm signature checks. Layout reflection stays read-only; actual binding
    // capture follows later and must preserve the same accepted residency.
    assertThreeNativeComputeOutsideCapture(renderer, [selection.texture], null,
      texture => textureOwner.storageIdentityOf?.(texture) ?? null);
    return shaderLayout(selection, textureOwner.layoutOf(selection));
  }
  function textureSignature(groups) {
    return JSON.stringify(groups.map(group => group.bindings.map(binding =>
      binding.isSampledTexture || binding.isSampler
        ? textureLayout(binding) : null)));
  }
  function matchesLayout({groups, bufferCounts, signature}) {
    if (!bufferCounts) return textureSignature(groups) === signature;
    // Auto-layout kernels need no texture descriptors. Check their shape
    // and live binding kinds both before and after source update callbacks.
    if (groups.length !== bufferCounts.length) return false;
    for (let i = 0; i < groups.length; i++) {
      const bindings = groups[i].bindings;
      if (bindings.length !== bufferCounts[i]) return false;
      for (const binding of bindings) if (binding.isSampledTexture || binding.isSampler) return false;
    }
    return true;
  }
  class NativeComputeNodeBuilder extends three.WGSLNodeBuilder {
    getUniformFromNode(node, ...args) {
      // TextureNode asks for its uniform before selecting array coordinates.
      // Prepare target-owned depth metadata here so even Fn-created textures
      // use the effective source dimension on their first compute-only use.
      if (node.value?.isDepthTexture === true && node.value.renderTarget != null)
        textureOwner.sampleData(node.value);
      return super.getUniformFromNode(node, ...args);
    }
  }
  function createBuilder(node) {
    const builder = new NativeComputeNodeBuilder(null, renderer);
    builder.compute = node;
    const created = renderer.debug?.onNodeBuilderCreated;
    if (created != null) created(builder, node);
    return builder;
  }
  const programKey = node => `${node.version}/${node.workgroupSize.join(',')}`;
  function program(node, asynchronous = false) {
    live(); workgroupSize(node);
    if (building.has(node)) fail('REENTRY', 'A compute node cannot initialize or compile itself recursively');
    building.add(node);
    try {
      initialize(node);
      const key = programKey(node), owner = listeners.get(node);
      const entry = programs.get(node);
      if (entry?.key === key && matchesLayout(entry)) return entry;
      const publish = builder => {
        live();
        // A synchronous dispatch can build its own current version while
        // the async builder is suspended. Never replace a newer selection.
        if (listeners.get(node) !== owner || programKey(node) !== key || renderer._isDeviceLost)
          fail('STALE', 'Compute node changed during shader construction');
        const current = programs.get(node);
        if (current !== entry) {
          if (current?.key === key && matchesLayout(current)) return current;
          fail('STALE', 'Compute program replaced during shader construction');
        }
        return installProgram(node, key, builder, entry?.selection);
      };
      const failed = error => {
        if (!entry && !programs.has(node) && listeners.get(node) === owner) {
          owner.initialized = false;
          owner.unbuilt++;
        }
        throw error;
      };
      let builder;
      try {
        builder = createBuilder(node);
        if (asynchronous && (typeof globalThis.self?.scheduler?.yield === 'function' || typeof requestAnimationFrame === 'function'))
          return builder.buildAsync().then(publish, failed);
        builder.build();
      } catch (error) { failed(error); }
      return publish(builder);
    } finally { building.delete(node); }
  }
  function installProgram(node, key, builder, selection) {
    const groups = builder.getBindings();
    let textures = false;
    for (const group of groups) for (const binding of group.bindings) {
      if (binding.isStorageBuffer) validateAttribute(binding.attribute);
      else if (binding.isSampledTexture || binding.isSampler) { textures = true; textureLayout(binding); }
      else if (!binding.isUniformBuffer) fail('BINDING', 'Expected storage/uniform buffers or admitted texture bindings');
    }
    forget(node, true);
    const entry = {key, builder, groups, uses: 0, retired: false, selected: false,
      selection: selection ?? {stage: null, buffers: new Map()},
      bufferCounts: textures ? null : groups.map(group => group.bindings.length),
      signature: textures ? textureSignature(groups) : null,
      uniforms: retainUniforms(groups),
      shader: {code: builder.computeShader, stage: 'compute', name: node.name, usedTimes: 0,
        label: node.name || 'f3d-tsl-compute'}};
    programs.set(node, entry); return entry;
  }
  function withFrame(node, run, renderId = renderer.info.calls) {
    const previous = Object.fromEntries(['renderer', 'compute', 'renderId', 'scene', 'object', 'camera', 'material']
      .map(key => [key, frame[key]]));
    Object.assign(frame, {renderer, compute: node, renderId, scene: null, object: null, camera: null, material: null});
    try { return run(); } finally { Object.assign(frame, previous); }
  }
  function update(entry, stage) {
    const names = {before: ['updateBeforeNodes', 'updateBeforeNode'], current: ['updateNodes', 'updateNode'], after: ['updateAfterNodes', 'updateAfterNode']};
    const [nodes, method] = names[stage];
    // NodeManager resets context for each before/after node. Ordinary compute
    // updates use getNodeFrame(), whose compute and render objects are null.
    const context = {renderer, compute: stage === 'current' ? null : entry.builder.compute,
      scene: null, object: null, camera: null, material: null};
    if (stage === 'current') Object.assign(frame, context);
    for (const node of entry.builder[nodes] ?? []) {
      if (stage !== 'current') Object.assign(frame, context);
      frame[method](node);
    }
  }
  function capture(node, entry, override, deferred, timestamp = null, operations = null) {
    if (entry.retired) fail('STALE', 'Compute node changed during its update');
    // Validate live binding identities before capturing any upload histories.
    // onInit kernels enter this same boundary independently of their parent.
    const resources = entry.groups.flatMap(group => group.bindings.map(binding => binding.isStorageBuffer
      ? binding.attribute : binding.isSampledTexture || binding.isSampler ? textureBinding(binding).texture : null)).filter(Boolean);
    const dispatch = override ?? node.dispatchSize ?? node.count;
    if (dispatch?.isIndirectStorageBufferAttribute) resources.push(dispatch);
    const storageUploadIdentity = attribute => {
      const previous = captured.get(attribute), array = attribute.array;
      if (previous && !previous.dynamic && attribute.usage !== three.DynamicDrawUsage &&
          previous.version === attribute.version && previous.byteLength === array?.byteLength &&
          previous.scalar === array?.constructor && previous.itemSize === attribute.itemSize && previous.count === attribute.count)
        return previous.proof.identity;
      return null;
    };
    const storageTextureIdentity = texture => textureOwner.storageIdentityOf?.(texture) ?? null;
    const parentCapture = assertThreeNativeComputeOutsideCapture(renderer, resources, storageUploadIdentity, storageTextureIdentity);
    const acceptedResources = parentCapture ? [] : null;
    const held = new Set(), textureUses = [], epoch = listeners.get(node);
    let released = false;
    entry.uses++;
    const hold = record => { if (!held.has(record)) { held.add(record); record.refs++; } return record; };
    function release() {
      if (released) return; released = true;
      for (const record of held) if (--record.refs === 0) free(record);
      for (const texture of textureUses) textureOwner.release(texture);
      if (--entry.uses === 0 && entry.retired) releaseUniforms(entry);
    }
    try {
      if (!entry.selected) {
        releaseBuffers(entry.selection);
        entry.selected = true;
      }
      const groups = entry.groups.map((group, index) => ({index, entries: group.bindings.map((binding, slot) => {
        if (binding.isSampledTexture || binding.isSampler) {
          binding.update?.();
          // A binding update can retarget or resize its source. Recheck before
          // the texture owner may retire any earlier draw's captured residency.
          const selection = textureBinding(binding);
          if (parentCapture) assertThreeNativeComputeOutsideCapture(renderer, [selection.texture], storageUploadIdentity, storageTextureIdentity);
          acceptedResources?.push(selection.texture);
          const texture = textureOwner.captureBinding(selection);
          textureUses.push(texture);
          const layout = shaderLayout(selection, textureOwner.layout(texture));
          return {binding: slot, texture, layout: {binding: slot, visibility: 4, ...layout}};
        }
        let record;
        if (binding.isStorageBuffer) {
          record = hold(attributeRecord(binding.attribute, deferred));
          acceptedResources?.push(record.key);
        }
        else {
          // r186 NodeManager.updateGroup gates both the source update and
          // consumption of ranges. A manual group can keep edits pending
          // across dispatches, including ones queued after compilation.
          const group = binding.groupNode;
          const versioned = group && group.updateType !== 'object';
          const version = versioned ? group.version : null;
          const key = entry.uniforms.get(binding);
          if (!key) fail('PREPARE', 'Compute uniform binding changed during node updates');
          if (!entry.retired && renderer.info.memoryMap && !entry.selection.buffers.has(binding)) {
            entry.selection.buffers.set(binding, key);
            if (key.selected++ === 0) renderer.info.createUniformBuffer(binding);
          }
          const update = !versioned || uniformVersions.get(binding) !== version;
          if (versioned && update) uniformVersions.set(binding, version);
          record = hold(uniformRecord(binding, key, deferred, update ? binding.update?.() : false));
          if (update && binding.updateRanges?.length) binding.clearUpdateRanges?.();
        }
        const writable = binding.isStorageBuffer && binding.access !== 'readOnly';
        if (entry.bufferCounts) return {binding: slot, record, writable};
        return {binding: slot, record, writable, layout: {binding: slot, visibility: 4,
          buffer: {type: binding.isStorageBuffer ? (writable ? 'storage' : 'read-only-storage') : 'uniform'}}};
      })}));
      if (!matchesLayout(entry))
        fail('PREPARE', 'Texture binding layout changed during node updates; prepare the new node layout before dispatch');
      textureOwner.validateDispatch(textureUses);
      const shader = textureUses.length ? {...entry.shader,
        bindGroupLayouts: groups.map(group => ({entries: group.entries.map(binding => binding.layout)}))} : entry.shader;
      const size = override ?? node.dispatchSize ?? node.count;
      let direct, indirect, dispatchSize = size;
      if (size?.isIndirectStorageBufferAttribute) {
        indirect = hold(attributeRecord(size, deferred));
        acceptedResources?.push(indirect.key);
      }
      else if (Array.isArray(size)) {
        if (size.length < 1 || size.length > 3) fail('DISPATCH', 'Expected one to three workgroup dimensions');
        // Snapshot once, after this kernel's updates. The backend uses 1
        // for a falsy y or z, while a zero x still suppresses the dispatch.
        direct = [size[0], size[1], size[2]];
        if (operations) dispatchSize = direct.slice(0, size.length);
        direct[1] ||= 1; direct[2] ||= 1;
      } else {
        if (!Number.isSafeInteger(size) || size < 0) fail('DISPATCH', 'Expected a nonnegative invocation count, workgroup dimensions or indirect storage attribute');
        const count = Math.ceil(size / workgroupSize(node).reduce((a, b) => a * b, 1));
        const limit = device.limits?.maxComputeWorkgroupsPerDimension ?? 65535;
        direct = count > limit ? [limit, Math.ceil(count / limit), 1] : [count, 1, 1];
      }
      if (direct && direct.some(n => !Number.isSafeInteger(n) || n < 0 || n > (device.limits?.maxComputeWorkgroupsPerDimension ?? 65535)))
        fail('DISPATCH', 'Workgroup counts must fit the device limits');
      // Uniform/binding access can run source getters. Recheck the records that
      // were actually captured before accepting any queue effects, so a late
      // host update cannot reuse the earlier unchanged-history admission.
      assertThreeNativeComputeOutsideCapture(renderer, acceptedResources ?? resources, attribute => {
        let identity = null;
        for (const record of held) if (!record.uniform && record.key === attribute) {
          if (record.dynamic || identity !== null && identity !== record.proof.identity) return null;
          identity = record.proof.identity;
        }
        return identity;
      }, resource => {
        let identity = null;
        for (const use of textureUses) {
          const proof = textureOwner.capturedStorageIdentity?.(use);
          if (proof?.texture !== resource) continue;
          if (identity !== null && identity !== proof.identity) return null;
          identity = proof.identity;
        }
        return identity;
      });
      const operation = operations ? {scope: operations, node, dispatchSize} : null;
      const preparation = textureOwner.preparation(textureUses);
      // Decide from the captured payloads: an unchanged alias can retain a
      // pending HTML snapshot after its live source becomes a canvas. Every
      // upload in this call must survive the image-readiness boundary too.
      if (preparation && !deferred) for (const record of held) deferUpload(record);
      if (entry.retired || listeners.get(node) !== epoch) fail('STALE', 'Compute node changed while capturing its queued use');
      selectStage(entry);
      const issue = (dispatch = true, dispatchGroup = null) => {
        live();
        // Source compute submits before returning. A later node disposal only
        // retires its cache; an accepted dispatch keeps this program and its
        // captured bindings alive through entry.uses until submission finishes.
        // Compilation still requires the initialized generation to remain live.
        if (!dispatch && listeners.get(node) !== epoch) fail('STALE', 'Compute node was disposed before its queued use');
        if (issuing) fail('REENTRY', 'Cannot submit compute from an upload callback');
        textureOwner.validateDispatch(textureUses);
        issuing = true;
        try { textureOwner.withDispatch(textureUses, () => {
          const bindings = groups.map(group => ({index: group.index, entries: group.entries.map(({binding, record, texture, writable}) =>
            ({binding, writable, resource: texture ? textureOwner.resolveForCompute(texture) : {buffer: upload(record)}}))}));
          const dimensions = indirect ? {buffer: upload(indirect), offset: 0} : direct;
          textureOwner.validateDispatch(textureUses);
          if (dispatch) {
            const pipeline = gpu.prepareSync(shader);
            if (dispatchGroup) dispatchGroup.dispatch(pipeline, bindings, dimensions, operation);
            else gpu.dispatch(pipeline, bindings, dimensions, timestamp, operation);
          }
        }); } finally { issuing = false; }
      };
      return {release, shader, asynchronous: preparation !== null,
        validate: () => textureOwner.validateDispatch(textureUses),
        async validation() {
          await Promise.all([gpu.validationSnapshot(), textureOwner.validationSnapshot(textureUses)]);
        },
        issue(dispatch = true, dispatchGroup = null) {
          return preparation ? preparation.then(() => issue(dispatch, dispatchGroup)) : issue(dispatch, dispatchGroup);
        }};
    } catch (error) { release(); throw error; }
  }
  function compute(group, override, schedule, deferred) {
    live();
    assertThreeNativeComputeOutsideCapture(renderer);
    if (issuing || capturingReads) fail('REENTRY', 'Cannot compute from an upload callback or native storage capture');
    renderer.info.calls++; renderer.info.compute.calls++; renderer.info.compute.frameCalls++;
    const renderId = renderer.info.calls;
    const uid = `compute:${renderer.info.compute.frameCalls}:f${renderer.info.frame}`;
    // The source owns one encoder/pass for the complete public list. Uploads
    // still happen at each binding update, but every encoded kernel observes
    // the final shared allocation when this group is submitted.
    const timestamp = renderer._timestamps?.begin('compute', uid, group);
    renderer.inspector?.beginCompute?.(uid, group);
    const list = listOf(group);
    const operations = renderer.backend?._capture?.(group);
    const commands = gpu.createDispatchGroup(timestamp, operations);
    const pending = [], requests = [];
    const track = result => {
      if (result?.then) {
        const done = Promise.resolve(result);
        done.catch(() => {}); pending.push(done);
      }
    };
    const release = () => { for (const request of requests) request.release(); };
    const encode = request => {
      try {
        const result = request.issue(true, commands);
        return result?.then ? Promise.resolve(result).catch(error => {
          commands.abort(error); throw error;
        }) : result;
      } catch (error) { commands.abort(error); throw error; }
    };
    try {
      // Beginning command recording has no queue effect. Keep the source
      // backend/timestamp boundary before onInit and update callbacks even
      // when earlier renderer work delays the captured uploads.
      commands.begin();
      for (const node of list) {
        const entry = program(node);
        withFrame(node, () => {
          update(entry, 'before'); update(entry, 'current');
          textureOwner.captureDispatch(() => {
            const request = capture(node, entry, override, deferred(), timestamp, operations);
            requests.push(request);
            track(schedule(() => encode(request), request.asynchronous));
          });
          // An after-update readback or nested compute submits before this
          // group's still-unsubmitted commands, exactly as in r186.
          update(entry, 'after');
        }, renderId);
      }
      track(schedule(() => commands.submit()));
    } catch (error) {
      // A failed source callback abandons the whole encoder, not earlier
      // queue writes or nested submissions. Keep accepted payloads alive
      // until their already-reserved upload positions have settled.
      const abandon = () => { commands.abort(error); release(); };
      if (pending.length) Promise.allSettled(pending).then(abandon).catch(() => {});
      else abandon();
      throw error;
    }
    const completion = pending.length ? Promise.allSettled(pending).then(results => {
      const failed = results.find(result => result.status === 'rejected');
      if (failed) throw failed.reason;
    }).finally(() => { commands.abort(); release(); }) : undefined;
    if (completion) completion.catch(() => {});
    else release();
    renderer.inspector?.finishCompute?.(uid);
    return completion;
  }
  async function compile(nodes, onProgress, turn) {
    const list = listOf(nodes, true), total = list.length;
    let loaded = 0;
    for (const node of list) {
      live();
      const entry = await program(node, true);
      if (loaded === 0 && turn && !(await turn)) return;
      live();
      if (programs.get(node) !== entry) fail('STALE', 'Compute node changed before binding');
      const request = withFrame(node, () => {
        update(entry, 'before'); update(entry, 'current');
        return textureOwner.captureDispatch(() => capture(node, entry, null, false));
      });
      try {
        await request.issue(false);
        // Native resource creation returns before its validation scopes settle.
        // Join this issuance snapshot as well as pipeline preparation, without
        // fencing the GPU queue or waiting for scopes issued by later work.
        await Promise.all([gpu.prepare(request.shader), request.validation()]);
        live(); request.validate();
        if (programs.get(node) !== entry) fail('STALE', 'Compute node changed during asynchronous compilation');
        withFrame(node, () => update(entry, 'after'));
        loaded++;
        if (onProgress) onProgress(typeof ProgressEvent === 'function'
          ? new ProgressEvent('progress', {lengthComputable: true, loaded, total})
          : {type: 'progress', lengthComputable: true, loaded, total});
      } catch (error) {
        // Disposal is a public compute failure even when another resource
        // owner's cancellation happens to settle before the pipeline promise.
        live(); throw error;
      } finally { request.release(); }
      // Compute yields between kernels only, after releasing this capture.
      if (loaded < total) await yieldThreeCompilation();
    }
  }
  return {compute, gpu, storageReads,
    textureSampleData(texture) {
      return textureOwner.sampleData(texture);
    },
    compile(...args) {
      const task = compile(...args); compiling.add(task);
      task.finally(() => compiling.delete(task)).catch(() => {}); return task;
    },
    copyToTarget(attribute, destination, options) {
      live();
      if (transfers.size >= 64) fail('BUDGET', 'Too many compute-to-target copies are awaiting completion');
      const buffer = gpu.getBuffer(attribute);
      if (!buffer) fail('STORAGE', 'Compute must upload or produce this storage attribute before copying it');
      const task = copyComputeBufferToTarget(device, buffer, renderer._targets, destination, options,
        {signal: renderer._targetLifetime.signal, sourceCompletion: fence => Promise.all([gpu.whenIdle(fence), textureOwner.whenIdle(fence)])});
      transfers.add(task);
      task.catch(error => { transferFailure ??= error; }).finally(() => transfers.delete(task)).catch(() => {});
      return task;
    },
    async whenIdle(fence) {
      if (transferFailure) throw transferFailure;
      await Promise.all([...compiling, ...transfers, gpu.whenIdle(fence)]);
    },
    read(attribute, request) {
      live(); validateAttribute(attribute);
      // Submit the buffer snapshot before capturing texture-owner completion,
      // then validate both owners before publishing caller-visible bytes.
      return gpu.readCaptured(attribute, request, () => textureOwner.whenIdle());
    },
    dispose() {
      if (disposed) return; disposed = true;
      for (const [node, owner] of listeners) node.removeEventListener?.('dispose', owner.dispose);
      for (const record of payloads) free(record);
      listeners.clear(); programs.clear(); stages.clear(); gpu.dispose();
    }};
}

/** All GPU work joins the renderer FIFO. Source updates and upload snapshots
 * are taken at the initialized call, not replayed when preparation finishes.
 * Before init(), source preparation follows upstream's asynchronous boundary. */
export function withThreeCompute(Base, THREE, textureLimits, onConstruct) {
  const coordinatedWait = typeof Base.prototype._gpuWaitOwners === 'function';
  Base = withStorageTextureCopies(Base);
  const owners = new WeakMap(), computeCompletions = new WeakMap();
  const owner = renderer => {
    let value = owners.get(renderer);
    if (!value) { value = createThreeCompute(renderer, THREE); owners.set(renderer, value); }
    return value;
  };
  function check(renderer) {
    if (renderer._disposed) fail('DISPOSED', 'Renderer is disposed');
    if (!renderer.isWebGPURenderer) fail('ROUTE', 'TSL compute requires the WebGPU renderer surface');
    if (renderer._deferredError) { const error = renderer._deferredError; renderer._deferredError = null; throw error; }
  }
  function submit(renderer, issue, awaitSubmission = false, animationBarrier = false) {
    check(renderer);
    if (renderer._computeTurn) return renderer._computeTurn.submit(issue, awaitSubmission);
    if (!awaitSubmission && renderer._initialized && !renderer._drain && !renderer._preparing) return issue();
    let resolve, reject;
    const pending = new Promise((a, b) => { resolve = a; reject = b; });
    // Reserve outside the Promise executor: a full FIFO is a synchronous
    // capture failure, not an accepted texture version with a rejected promise.
    renderer._enqueue({transfer: true, awaitSubmission, animationBarrier, issue, resolve, reject});
    return pending;
  }
  // r186 calls the public compute method and ignores its return value. Wait
  // for the actual submission it made, without joining later renderer work.
  function dispatch(renderer, nodes, dispatchSize) {
    const previous = computeCompletions.get(renderer), completion = {};
    computeCompletions.set(renderer, completion);
    try { renderer.compute(nodes, dispatchSize); }
    finally {
      if (previous) computeCompletions.set(renderer, previous);
      else computeCompletions.delete(renderer);
    }
    return completion.pending;
  }
  return class WebGPURenderer extends Base {
    constructor(...args) {
      super(...args);
      if (!this.isF3DRenderer) return; // Preserve an exact-backend constructor return.
      if (THREE.TSL?.context && !this.contextNode) this.contextNode = THREE.TSL.context();
      // r186's builder reads this configuration for every declaration, even
      // with keyword diagnostics disabled. Preserve application-supplied flags.
      this.debug ??= {};
      this.debug.checkShaderErrors ??= true;
      this.debug.diagnostics ??= {};
      this.debug.diagnostics.keywords ??= false;
      this._storageTextures = createThreeStorageTextures(THREE, {
        getDevice: () => this._device, signal: this._targetLifetime.signal,
        info: !this._shaderEncodedOutput && this.info?._trackTexture ? this.info : null,
      });
      // Compose the renderer's existing borrowed-texture seam once, before any
      // scene dispatcher is prepared. No source objects or GPU APIs are patched.
      const targets = this._targets;
      if (targets?.bindingsFor) {
        const bindingsFor = targets.bindingsFor.bind(targets);
        targets.bindingsFor = (destination, retained, capturedEntry) => bindingsFor(destination,
          this._storageTextures.bindingsFor(retained), capturedEntry);
      }
      // The pinned WGSL builder asks its backend for texture sample metadata.
      // Report the captured target's MSAA state and its resolved primary view.
      if (this._backend) {
        this._backend.utils ??= {};
        const getTextureSampleData = texture => {
          if (!texture?.isStorageTexture) return this._getSampledTextureInputs().sampleData(texture);
          inspectThreeStorageTexture(texture, THREE);
          return {samples: 1, primarySamples: 1, isMSAA: false};
        };
        // Native program admission may share texture descriptions between this
        // query and its layout query only while this exact owner answers it.
        Object.defineProperty(getTextureSampleData, Symbol.for('f3d.nativeSampleData'), {value: true});
        this._backend.utils.getTextureSampleData = getTextureSampleData;
        this._backend.hasFeature ??= name => this.hasFeature(name);
        // Match the pinned WebGPU backend's depth comparison compatibility
        // policy. TextureNode retains its source shader fallback on Android.
        const textureCompare = typeof navigator === 'undefined' || !/Android/.test(navigator.userAgent);
        this._backend.hasCompatibility = name => name === THREE.Compatibility.TEXTURE_COMPARE && textureCompare;
      }
      onConstruct?.(this);
    }
    get highPrecision() {
      const data = this.contextNode.value;
      return data.modelViewMatrix === THREE.TSL.highpModelViewMatrix &&
        data.modelNormalViewMatrix === THREE.TSL.highpModelNormalViewMatrix;
    }
    set highPrecision(value) {
      const data = this.contextNode.value;
      if (value === true) {
        data.modelViewMatrix = THREE.TSL.highpModelViewMatrix;
        data.modelNormalViewMatrix = THREE.TSL.highpModelNormalViewMatrix;
      } else if (this.highPrecision) {
        delete data.modelViewMatrix;
        delete data.modelNormalViewMatrix;
      }
    }
    hasCompatibility(name) {
      if (!this._initialized) throw new Error('THREE.Renderer: .hasCompatibility() called before the backend is initialized. Use "await renderer.init();" before using this method.');
      return this._backend.hasCompatibility(name);
    }
    initTexture(texture) {
      if (!this._initialized) throw new Error('THREE.Renderer: .initTexture() called before the backend is initialized. Use "await renderer.init();" before using this method.');
      check(this);
      assertThreeNativeTextureWrite(this, texture);
      const textures = this._getSampledTextureInputs();
      // Initialization is a synchronous source upload boundary, including its
      // onUpdate callback. The same immutable versions feed queued graphics and
      // compute; a preload never creates a second texture residency authority.
      textures.captureDispatch(() => {
        if (texture?.isFramebufferTexture)
          textures.prepareFramebuffer(texture, this.getRenderTarget()?.texture.type ?? THREE.UnsignedByteType);
        const captured = textures.captureBinding({texture, isSampledTexture: true}, {preload: true});
        try {
          if (textures.preparation([captured]))
            fail('NOT_READY', 'Synchronous texture initialization requires an immutable decoded image or ready data');
          // A partial array upload can finish before the queued copy that
          // supplies its untouched layers. Only an ordered read needs those.
          if (!captured.preloadedLayers)
            textures.withDispatch([captured], () => textures.resolve(captured), {preload: true});
        } finally { textures.release(captured); }
      });
    }
    async initTextureAsync(texture) {
      THREE.warnOnce('Renderer: "initTextureAsync()" has been deprecated. Use "initTexture()" and "await renderer.init();" when creating the renderer.');
      await this.init();
      this.initTexture(texture);
    }
    /** Native graphics and compute observe the same captured texture versions.
     * This owner reuses the existing uploader and borrows target/storage images;
     * shader compilation does not initialize a compute pipeline or executor. */
    _getSampledTextureInputs() {
      // The owned texture adapter also serves WebGL-authored framebuffer maps;
      // public compute entry points still enforce the native renderer surface.
      if (this._shaderEncodedOutput) { if (this._disposed) fail('DISPOSED', 'Renderer is disposed'); }
      else check(this);
      if (!this._device) fail('DEVICE', 'Initialize the renderer before capturing sampled texture inputs');
      const info = !this._shaderEncodedOutput && this.info?._trackTexture ? this.info : null;
      return this._sampledTextureInputs ??= createThreeComputeTextures({storage: this._storageTextures, lost: this._device.lost,
        info,
        waitForImage: this._waitForImage?.bind(this),
        htmlCanvas: this._shaderEncodedOutput ? null : () => this.domElement,
        poolFactory: ({imageSnapshots, mediaSnapshots, nativeTargetDescriptors}) => createGpuThreeTextures(this._device, {three: THREE, imageSnapshots, mediaSnapshots, nativeTargetDescriptors,
          // Scene limits also bound this separate sampled residency. CPU snapshots keep their own budget.
          maxTextureBytes: textureLimits?.maxTextureBytes, maxTextures: textureLimits?.maxTextures, maxPixels: textureLimits?.maxPixels,
          nativeCube: this._shaderEncodedOutput !== true, nativeMedia: this._shaderEncodedOutput !== true}),
        targetFactory: () => createThreeComputeTargets({targets: this._targets, device: this._device,
          signal: this._targetLifetime.signal}),
        framebufferFactory: () => createThreeFramebufferTextures({three: THREE, device: this._device, info,
          // Only a copy supplies a source attachment format. Ordinary
          // binding, initTexture and compileAsync use the canvas preference.
          getFormat: () => this._preferredFormat ?? 'bgra8unorm', signal: this._targetLifetime.signal, webgl: this._shaderEncodedOutput === true,
          submitInitialization: request => {
            if (this._programDrawContext) {
              this._programDrawContext.flush();
              try { request.issue(); } finally { this._releaseRequest(request); }
              return;
            }
            if (this._webglSubmissionDepth > 0 || this._inlineFramebufferInit || !this._drain && !this._preparing && !this._pending.length) {
              try { request.issue(); } finally { this._releaseRequest(request); }
            } else this._enqueue(request);
          }}),
        depthFactory: () => createThreeDepthTextures({three: THREE, device: this._device, info,
          getSamples: () => this._framebufferCopySamples ?? this.currentSamples, signal: this._targetLifetime.signal})});
    }
    /** Graphics leases share compute's authoritative allocation and upload
     * history. Static unchanged versions retain GPU-produced bytes; source
     * DynamicDrawUsage requests an upload at each admitted update boundary. */
    _getStorageInputs() {
      check(this);
      if (!this._device) fail('DEVICE', 'Initialize the renderer before capturing storage inputs');
      return owner(this).storageReads;
    }
    _computeLoss() {
      // Match the stateful compute policy in f3d-gpu's loss table. Keep
      // only public attribute IDs and sizes, never dead GPU or scene handles.
      const storage = owners.get(this)?.gpu.gpuWrittenStorage();
      if (!storage?.length) return null;
      return {recoveryClass: 'ReportLoss', state: 'stateful_compute_simulation_buffers',
        buffers: storage.map(({key, byteLength}) => ({attributeId: key.id, byteLength}))};
    }
    compute(nodes, dispatchSize = null) {
      if (this._isDeviceLost === true) return;
      check(this);
      if (!this._initialized) {
        (THREE.warn ?? (message => console.warn('THREE.' + message)))(
          'Renderer: ".compute()" called before the backend is initialized. Try using ".computeAsync()" instead.');
        return this.computeAsync(nodes, dispatchSize);
      }
      assertThreeNativeComputeOutsideCapture(this);
      const completion = computeCompletions.get(this);
      const result = owner(this).compute(nodes, dispatchSize, (issue, asynchronous) => submit(this, issue, asynchronous, true),
        () => this._computeTurn ? !!this._computeTurn.pending : !!(this._drain || this._preparing));
      if (completion) completion.pending = result;
      result?.catch(error => { this._deferredError ??= error; });
    }
    async computeAsync(nodes, dispatchSize = null) {
      // Join the same initialization boundary as renderAsync. Reserving a
      // slot sooner lets a later kernel overwrite an earlier draw's input.
      if (!this._initialized) await this.init();
      const pending = dispatch(this, nodes, dispatchSize);
      if (pending) await pending;
    }
    async compileComputeAsync(nodes, onProgress = null) {
      if (this._isDeviceLost === true) return;
      // Compilation can defer its resource capture until after the callback's
      // parent scope has ended. Only compute() captures and validates the full
      // dispatch synchronously, so compilation keeps its callback boundary.
      assertThreeNativeComputeOutsideCapture(this, null, null, null, false);
      check(this);
      if (onProgress !== null && typeof onProgress !== 'function') fail('OPTIONS', 'onProgress must be a function');
      if (!this._initialized) await this.init();
      // Once initialized, the first iteration and onInit run synchronously.
      // Queue only the binding and upload work behind earlier submissions.
      let enter;
      const turn = new Promise(resolve => { enter = resolve; });
      const compilation = owner(this).compile(nodes, onProgress, turn);
      compilation.catch(() => {});
      try { await submit(this, () => { enter(true); return compilation; }, true); }
      finally { enter(false); } // Abandoned FIFO slot or a rejected enqueue.
    }
    /** F3D extension: copy GPU storage bytes into a selected target color/mip/layer.
     * The texture can then be sampled by ordinary scene materials. No CPU
     * readback/re-upload or format conversion; row layout is expressed in bytes.
     * x/y are top-left coordinates; flipY reverses rows within the copied region. */
    async copyStorageBufferToRenderTargetAsync(attribute, target, options = {}) {
      check(this);
      if (!attribute || !(attribute.isStorageBufferAttribute || attribute.isStorageInstancedBufferAttribute || attribute.isIndirectStorageBufferAttribute))
        fail('STORAGE', 'Expected a source storage buffer attribute');
      if (!options || typeof options !== 'object' || Array.isArray(options)) fail('OPTIONS', 'Expected copy options');
      const copiedOptions = {...options}, {colorIndex = 0} = copiedOptions;
      assertThreeNativeTextureWrite(this, (target?.textures ?? [target?.texture])[colorIndex]);
      const destination = this._targets.capture(target);
      const release = this._targets.retainGeneration(destination);
      try { return await submit(this, () => owner(this).copyToTarget(attribute, destination, copiedOptions)); }
      finally { release(); }
    }
    async getArrayBufferAsync(attribute, target = null, offset = 0, count = -1) {
      check(this);
      trackReadback(this.info, target);
      if (offset % 4 !== 0 || count > 0 && count % 4 !== 0)
        throw new Error('THREE.Renderer: "getArrayBufferAsync()" offset and count must be a multiple of 4.');
      // The standalone compute adapter has no renderer backend. In a complete
      // renderer an override can satisfy the read without mapping any handle.
      if (this._backend?.isF3DBackend) return await this.backend.getArrayBufferAsync(attribute, target, offset, count);
      return this._readStorageBuffer(attribute, target, offset, count);
    }
    async _readStorageBuffer(attribute, target, offset, count) {
      check(this);
      // Reserve source ReadbackBuffer state at the public call, even when an
      // earlier render/compile has delayed this copy's FIFO submission slot.
      const request = captureGpuReadback(target, offset, count);
      let success = false;
      try {
        if (!this._initialized) await this.init();
        const result = await submit(this, () => owner(this).read(attribute, request));
        success = true; return result;
      } finally { request.finish(success); }
    }
    _gpuWaitOwners() {
      const list = coordinatedWait ? super._gpuWaitOwners() : [];
      // The sampled owner includes storage, even for compute-only programs.
      list.push(owners.get(this), this._sampledTextureInputs ?? this._storageTextures);
      return list;
    }
    async waitForGPU() {
      await super.waitForGPU();
      if (!coordinatedWait) await Promise.all(this._gpuWaitOwners().map(owner => owner?.whenIdle()));
    }
    _disposeResources(dispose) {
      dispose(() => owners.get(this)?.dispose());
      dispose(() => this._sampledTextureInputs?.dispose());
      dispose(() => this._storageTextures?.dispose());
      super._disposeResources?.(dispose);
    }
    dispose() {
      // The integrated renderer coordinates failures and its completion
      // promise. Standalone mixin bases retain their own disposal contract.
      if (typeof super._disposeWithResources === 'function') return super.dispose();
      owners.get(this)?.dispose();
      this._sampledTextureInputs?.dispose();
      this._storageTextures?.dispose();
      return super.dispose();
    }
  };
}
