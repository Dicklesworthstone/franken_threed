/** Captured source vertex streams for native node programs.
 * The pinned Instance/BufferAttribute nodes own their public attributes. Keep
 * their WebGPU version/range history at the logical render boundary, then give
 * the existing geometry uploader private owners containing that history. A
 * queued render can install its bytes without rewriting application attributes.
 * Public attribute inputs instead retain their original owner for the shared
 * ordinary-geometry capture, which owns their queued bytes and upload history.
 */
// A compiler-created view can retire independently of the public geometry.
// Keep the lifetime information off application objects.
const generatedViews = new WeakMap();
export const generatedViewLifetime = view => generatedViews.get(view);

// Upload views are identified by object identity. Calling the public
// InterleavedBuffer constructor consumes four application randoms for a UUID
// that these private owners never serialize or expose.
export function privateInterleavedBuffer(three, array, stride, instanced = false, divisor = 1) {
  const Type = instanced ? three.InstancedInterleavedBuffer : three.InterleavedBuffer;
  const owner = Object.create(Type.prototype);
  owner.isInterleavedBuffer = true;
  owner.array = array; owner.stride = stride; owner.count = array.length / stride;
  owner.usage = three.StaticDrawUsage;
  owner.version = 0; owner.updateRanges = [];
  if (instanced) {
    owner.isInstancedInterleavedBuffer = true;
    owner.meshPerAttribute = divisor;
  }
  return owner;
}

export function inspectThreeNodeStorageAttribute(three, attribute, reject) {
  const arrayType = attribute?.array?.constructor;
  const scalar = arrayType === Int8Array || arrayType === Int16Array ? Int32Array
    : arrayType === Uint8Array || arrayType === Uint16Array ? Uint32Array : arrayType;
  if (!(attribute instanceof three.BufferAttribute) ||
      !(attribute.isStorageBufferAttribute === true || attribute.isStorageInstancedBufferAttribute === true) ||
      attribute.isInterleavedBufferAttribute || attribute.normalized ||
      ![Float32Array, Int32Array, Uint32Array].includes(scalar) ||
      !(attribute.array.buffer instanceof ArrayBuffer) || attribute.array.buffer.resizable ||
      !Number.isSafeInteger(attribute.itemSize) || attribute.itemSize < 1 || attribute.itemSize > 4 ||
      !Number.isSafeInteger(attribute.count) || attribute.count < 1 ||
      attribute.array.length !== attribute.itemSize * attribute.count ||
      !Number.isSafeInteger(attribute.version) || attribute.version < 0 ||
      attribute.isInstancedBufferAttribute && attribute.meshPerAttribute !== 1)
    reject('ATTRIBUTE', 'Native storage vertex inputs require source f32/integer scalar/vector attributes and instance divisor one');
  // The source uploader promotes narrow integers to 32 bits and gives vec3
  // values a fourth alignment word. Keep one signature across those public
  // layout changes so generated vertices borrow the same shader/compute owner.
  const stride = attribute.itemSize === 3 ? 4 : attribute.itemSize;
  return {gpu: true, owner: attribute, array: attribute.array, interleaved: false,
    instanced: attribute.isInstancedBufferAttribute === true, stride, offset: 0,
    signature: JSON.stringify([scalar.name, attribute.count, stride,
      attribute.isInstancedBufferAttribute === true, attribute.meshPerAttribute])};
}

export function inspectThreeNodeSharedAttribute(three, attribute, reject) {
  return inspectAttribute(three, attribute, reject, true);
}
function inspectAttribute(three, attribute, reject, shared = false) {
  if (attribute?.isStorageBufferAttribute || attribute?.isStorageInstancedBufferAttribute)
    return inspectThreeNodeStorageAttribute(three, attribute, reject);
  const interleaved = attribute?.isInterleavedBufferAttribute === true;
  const owner = interleaved ? attribute.data : attribute, array = owner?.array;
  const normalized = shared && attribute?.normalized === true &&
    [Int8Array, Uint8Array, Int16Array, Uint16Array].includes(array?.constructor);
  // Native separate uploads promote byte/word integers; interleaved inputs
  // retain their source array. Both public node inputs and named geometry
  // must share that upload history. Private raw-array nodes are interleaved.
  const narrowInteger = (shared || interleaved) && attribute?.normalized === false &&
    !attribute.isFloat16BufferAttribute && [Int8Array, Uint8Array, Int16Array, Uint16Array].includes(array?.constructor);
  // The exact public half wrapper selects float16x2/x4 even after the source
  // uploader promotes its Uint16 array to Uint32. Scalar/vec3/normalized
  // wrappers have incompatible source formats and cannot enter this path.
  const halfWrapper = shared && !interleaved && attribute?.constructor === three.Float16BufferAttribute &&
    attribute instanceof three.Float16BufferAttribute && attribute.isFloat16BufferAttribute === true &&
    attribute.normalized === false && [2, 4].includes(attribute.itemSize) &&
    [Uint16Array, Uint32Array].includes(array?.constructor);
  // Native Float16Array vectors use their own source float16 formats.
  const half = shared && typeof Float16Array === 'function' && array?.constructor === Float16Array &&
    attribute?.normalized === false && !attribute.isFloat16BufferAttribute && attribute.itemSize >= 2;
  if (!normalized && !narrowInteger && !half && !halfWrapper && (![Float32Array, Int32Array, Uint32Array].includes(array?.constructor) || attribute?.normalized) ||
      attribute?.isFloat16BufferAttribute && !halfWrapper ||
      !(array.buffer instanceof ArrayBuffer) || array.buffer.resizable ||
      !Number.isSafeInteger(array.length) || !Number.isSafeInteger(attribute?.count) || attribute.count < 0 ||
      !Number.isSafeInteger(attribute?.itemSize) || attribute.itemSize < 1 || attribute.itemSize > 4 ||
      normalized && (attribute.itemSize < 2 || attribute.isFloat16BufferAttribute) ||
      narrowInteger && interleaved && attribute.itemSize < 2 ||
      !shared && attribute.gpuType === three.IntType ||
      !Number.isSafeInteger(owner.version) || owner.version < 0)
    reject('ATTRIBUTE', 'Native vertex inputs require fixed 32-bit streams, shared Float16Array/integer vectors, or source-valid Float16BufferAttribute vec2/vec4 inputs');
  try { new Uint8Array(array.buffer, 0, 0); }
  catch { reject('ATTRIBUTE', 'Native generated attribute storage is detached'); }
  const stride = interleaved ? owner.stride : attribute.itemSize, offset = interleaved ? attribute.offset : 0;
  // Source WebGPU selects interleaved step mode from the owner only. A raw
  // BufferAttributeNode's instanced flag does not promote its plain owner.
  // Public instance streams retain that same source step mode regardless of
  // the WebGL-only meshPerAttribute divisor. Their ordinary upload owner must
  // keep the original records, without expanding or copying them here.
  const instanced = interleaved ? owner.isInstancedInterleavedBuffer === true : attribute.isInstancedBufferAttribute === true;
  if (!Number.isSafeInteger(stride) || stride < attribute.itemSize || stride > 512 ||
      !Number.isSafeInteger(offset) || offset < 0 || offset + attribute.itemSize > stride ||
      array.length !== attribute.count * stride || (!shared && instanced && owner.meshPerAttribute !== 1))
    reject('ATTRIBUTE', 'Native generated streams require a complete source stride and instance divisor one');
  // WebGPUAttributeUtils rounds narrow vector formats to four-byte groups.
  // Separate inputs receive source padding; interleaved inputs must already
  // contain that space and satisfy native vertex offset/stride alignment.
  const bytes = array.BYTES_PER_ELEMENT, formatBytes = Math.ceil(attribute.itemSize * bytes / 4) * 4;
  if (interleaved && (stride * bytes % 4 || offset * bytes % 4 || offset * bytes + formatBytes > stride * bytes))
    reject('ATTRIBUTE', 'Shared native interleaved inputs require aligned source vertex formats');
  // First upload changes a separate public narrow array to this 32-bit type.
  // That source transition is one layout, not a graph invalidation.
  const scalar = halfWrapper ? Uint32Array : narrowInteger && !interleaved
    ? array.constructor === Int8Array || array.constructor === Int16Array ? Int32Array : Uint32Array
    : array.constructor;
  return {owner, array, scalar, interleaved, instanced, stride, offset,
    signature: JSON.stringify([scalar.name, array.length, attribute.count, stride, offset, attribute.itemSize,
      interleaved, instanced, owner.meshPerAttribute, attribute.normalized, attribute.gpuType, halfWrapper])};
}

export function createThreeNodeAttributes(three, {maxBytes = 64 * 1024 * 1024, fail} = {}) {
  const reject = (code, message) => {
    if (fail) return fail(code, message);
    throw new Error(`THREE_NODE_ATTRIBUTES_${code}: ${message}`);
  };
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 4) reject('LIMIT', 'Invalid native attribute history budget');
  const owners = new Map(), geometries = new Map(), views = new WeakMap();
  let allocatedBytes = 0, disposed = false;
  const live = () => { if (disposed) reject('DISPOSED', 'Native attribute histories are disposed'); };
  const shape = (attribute, shared = false) => inspectAttribute(three, attribute, reject, shared);
  function register(descriptor, geometry, attributes) {
    live();
    if (views.has(descriptor)) reject('ATTRIBUTE', 'Native generated geometry is already registered');
    const sources = attributes.map(({name, attribute, shared = false}) =>
      ({name, attribute, shared, ...shape(attribute, shared)}));
    const ordinaryOwners = new Set(Object.values(geometry.attributes).map(attribute =>
      attribute.isInterleavedBufferAttribute ? attribute.data : attribute));
    if (sources.some(source => !source.gpu && !source.shared && ordinaryOwners.has(source.owner)))
      reject('ATTRIBUTE', 'Native generated streams cannot also be ordinary geometry sources');
    const newOwners = new Map();
    for (const source of sources) {
      if (source.gpu || source.shared) continue;
      const previous = owners.get(source.owner);
      if (previous && previous.bytes !== source.array.byteLength)
        reject('CHANGED', 'Replace a generated attribute when changing its resident storage size');
      if (!previous) newOwners.set(source.owner, source.array.byteLength);
    }
    const addedBytes = [...newOwners.values()].reduce((sum, bytes) => sum + bytes, 0);
    if (addedBytes > maxBytes - allocatedBytes) reject('LIMIT', 'Native generated attribute histories exceed their byte budget');
    let geometryState = geometries.get(geometry);
    if (!geometryState && sources.length) {
      const owned = new Set();
      const onDispose = () => {
        geometries.delete(geometry); geometry.removeEventListener('dispose', onDispose);
        for (const owner of owned) {
          const record = owners.get(owner); if (!record) continue;
          // Source geometry disposal destroys even shared attribute residency.
          // Pending packets retain their old arrays; the next use uploads anew.
          record.snapshot = null; record.version = -1; record.renderId = null;
          record.geometries.delete(geometry);
          if (!record.geometries.size) { owners.delete(owner); allocatedBytes -= record.bytes; }
        }
      };
      geometryState = {owned, onDispose}; geometries.set(geometry, geometryState);
      geometry.addEventListener('dispose', onDispose);
    }
    const privateOwners = new Map(), mapped = {}, gpuSources = [];
    for (const source of sources) {
      if (source.shared) {
        // This is an application-owned input, possibly also selected by an
        // ordinary geometry attribute. Preserve its identity so the shared
        // geometry capture consumes its upload history once at the source
        // boundary. It also owns queued bytes, budgets and disposal.
        mapped[source.name] = source.attribute;
        continue;
      }
      if (source.gpu) {
        // Metadata view only: the storage owner supplies the actual vertex
        // allocation. Do not clone or upload the source CPU simulation array.
        const view = Object.create(source.attribute);
        mapped[source.name] = view; gpuSources.push({...source, view});
        continue;
      }
      let record = owners.get(source.owner);
      if (!record) {
        record = {bytes: source.array.byteLength, geometries: new Set(), snapshot: null, version: -1, renderId: null};
        owners.set(source.owner, record); allocatedBytes += record.bytes;
      }
      record.geometries.add(geometry); geometryState.owned.add(source.owner);
      let target = privateOwners.get(source.owner);
      if (!target) {
        let owner;
        if (source.interleaved) owner = privateInterleavedBuffer(three, source.array, source.stride, source.instanced);
        else owner = source.instanced
          ? new three.InstancedBufferAttribute(source.array, source.attribute.itemSize, false, 1)
          : new three.BufferAttribute(source.array, source.attribute.itemSize);
        target = {owner, record, source: source.owner, installed: null};
        privateOwners.set(source.owner, target);
      }
      mapped[source.name] = source.interleaved
        ? new three.InterleavedBufferAttribute(target.owner, source.attribute.itemSize, source.offset, false)
        : target.owner;
    }
    const view = {geometry, get attributes() { return {...geometry.attributes, ...mapped}; }, get index() { return geometry.index; },
      get drawRange() { return geometry.drawRange; }, morphAttributes: geometry.morphAttributes,
      isInstancedBufferGeometry: geometry.isInstancedBufferGeometry === true};
    generatedViews.set(view, {listeners: new Set(),
      publicInputsOnly: sources.every(source => source.shared && !source.gpu && ordinaryOwners.has(source.owner)),
      nodeInputs: sources.filter(source => source.shared && !source.gpu).map(source => new WeakRef(source.owner)),
      privateInputs: new Set([...privateOwners.values()].map(target => target.owner))});
    views.set(descriptor, {sources, privateOwners, gpuSources, view});
    return view;
  }
  function stateOf(descriptor) {
    live(); const state = views.get(descriptor);
    if (!state) reject('ATTRIBUTE', 'Native generated geometry is not registered');
    return state;
  }
  function validate(descriptor) {
    const state = stateOf(descriptor);
    // Validate the entire selection before consuming a later stream's ranges.
    for (const source of state.sources) {
      const current = shape(source.attribute, source.shared);
      if (current.owner !== source.owner || current.signature !== source.signature)
        reject('CHANGED', 'Native generated attribute identity or layout changed; compile the graph again');
    }
    for (const {owner: source, gpu} of state.sources) {
      if (gpu) continue;
      if (!Array.isArray(source.updateRanges) || source.updateRanges.some(range =>
        !Number.isSafeInteger(range?.start) || range.start < 0 || !Number.isSafeInteger(range?.count) ||
        range.count < 0 || range.start + range.count > source.array.length))
        reject('ATTRIBUTE', 'Native generated attributes require bounded source update ranges');
    }
    return state;
  }
  function capture(descriptor, renderId, captureVertexAttribute = null) {
    const state = validate(descriptor);
    if (state.gpuSources.length && typeof captureVertexAttribute !== 'function')
      reject('ATTRIBUTE', 'Native storage vertex streams require the renderer storage owner');
    if (!Number.isSafeInteger(renderId) || renderId < 0) reject('ATTRIBUTE', 'Native attribute capture requires a logical render id');
    // Native interleaved uploads retain their narrow elements. Validate every
    // pending upload before consuming any stream's ranges or storage updates.
    // First uploads ignore ranges, and one render uploads each owner only once.
    for (const {source, record} of state.privateOwners.values()) {
      if (record.snapshot && record.renderId !== renderId &&
          (record.version < source.version || source.usage === three.DynamicDrawUsage) &&
          source.array.BYTES_PER_ELEMENT < 4 && source.updateRanges.some(({start, count}) =>
            start * source.array.BYTES_PER_ELEMENT % 4 || count * source.array.BYTES_PER_ELEMENT % 4))
        reject('ATTRIBUTE', 'Native interleaved attribute update ranges require four-byte offsets and sizes');
    }
    const vertexPackets = state.gpuSources.map(source => captureVertexAttribute(source.attribute, source.view));
    let bytes = 0;
    const selected = [];
    for (const target of state.privateOwners.values()) {
      const {source, record} = target;
      if (record.renderId !== renderId || !record.snapshot) {
        if (!record.snapshot || record.version < source.version || source.usage === three.DynamicDrawUsage) {
          const first = !record.snapshot, ranges = source.updateRanges;
          const data = first || !ranges.length ? source.array.slice() : record.snapshot.slice();
          if (!first && ranges.length) {
            for (const {start, count} of ranges) data.set(source.array.subarray(start, start + count), start);
            source.clearUpdateRanges();
          }
          record.snapshot = data; record.version = source.version;
        }
        record.renderId = renderId;
      }
      selected.push({target, data: record.snapshot}); bytes += record.bytes;
    }
    return Object.freeze({bytes, install() {
      live();
      for (const packet of vertexPackets) packet.install();
      for (const {target, data} of selected) if (target.installed !== data) {
        target.owner.array = data; target.owner.needsUpdate = true; target.installed = data;
      }
    }});
  }
  function release(descriptor) {
    // Keep source versions and accepted packets, including compile-only
    // requests that have yet to install their attributes.
    const state = generatedViews.get(views.get(descriptor)?.view);
    if (!state?.listeners) return;
    const listeners = state.listeners;
    state.listeners = null;
    for (const retire of listeners) retire();
  }
  return Object.freeze({register, capture, release, validate(descriptor) { validate(descriptor); },
    geometry: descriptor => stateOf(descriptor).view,
    storage: descriptor => stateOf(descriptor).gpuSources.map(source => source.attribute),
    byteLength: descriptor => [...stateOf(descriptor).privateOwners.values()].reduce((sum, target) => sum + target.record.bytes, 0),
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const [geometry, state] of geometries) geometry.removeEventListener('dispose', state.onDispose);
      geometries.clear(); owners.clear(); allocatedBytes = 0;
    },
    get diagnostics() { return Object.freeze({owners: owners.size, allocatedBytes, maxBytes}); }});
}
