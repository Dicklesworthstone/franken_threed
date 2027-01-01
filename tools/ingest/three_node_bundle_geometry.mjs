/** CPU attribute histories retained by source BundleGroup draws. Every view is
 * immutable after capture; queued packets never install into a newer view.
 * Baselines and retained views share array generations, charged once per copy.
 */
import {snapshotComputeAttributeView} from './gpu_compute_attributes.mjs';
import {declareImmutableGeometrySource, firstChangedWord, nativePaddedItemSize} from './gpu_buffer_geometry.mjs';
import {generatedViewLifetime, privateInterleavedBuffer} from './three_node_attributes.mjs';
import {isWireframeIndex} from './three_node_wireframe.mjs';

// A native scene packet owns its draw bounds. Range-only changes must not
// invalidate the immutable vertex/index view or read the public getter again.
const FULL_RANGE = Object.freeze({start: 0, count: Infinity});
function constantNormals(array) {
  if (!(array instanceof Float32Array) || !ArrayBuffer.isView(array) || !array.length || array.length % 3) return false;
  for (let i = 3; i < array.length; i++) if (array[i] !== array[i - 3]) return false;
  return true;
}

// Each captured view's geometry, so a consumer can tell a retired view (no
// cache variant or lease holds it) from one a later draw can still select,
// and which view a storage view's GPU metadata replaces for its draws.
const viewsOf = new WeakMap();
/** True when the bundle view that produced this geometry has retired. */
export const isRetiredBundleGeometry = geometry => viewsOf.get(geometry)?.refs === 0;
/** For a storage view's geometry, the geometry of the view it refreshes; otherwise null. */
export const bundleGeometryBase = geometry => viewsOf.get(geometry)?.base?.geometry ?? null;
// A FULL update can upload the current index while the bundle still binds
// the old one. Neither an allocation change nor disposal rewrites a command.
export function sameBundleBindings(recorded, uploaded) {
  if (recorded === uploaded) return true;
  const a = viewsOf.get(recorded), b = viewsOf.get(uploaded);
  if (!a || !b || a.selected.length !== b.selected.length) return false;
  return a.selected.every((source, i) => {
    const next = b.selected[i];
    return source.name === next.name && source.owner === next.owner &&
      source.generation.residency === next.generation.residency;
  });
}
function sameLayout(view, selected, vertexCount, instanced) {
  return view.geometry.vertexCount === vertexCount && view.geometry.isInstancedBufferGeometry === instanced &&
    view.selected.length === selected.length && selected.every(({name, shape}, i) => {
      const last = view.selected[i];
      return name === last.name && shape.length === last.shape.length && shape.every((value, j) => value === last.shape[j]);
    });
}
/** True when `next` is a pure-CPU immutable view over the same bundle geometry
 * state, layout, attribute owners and residency tokens as a retired `prev`.
 * Zero live leases on `prev` proves no BundleGroup, queued render or sibling
 * draw can read `prev` again, so updating its GPU buffer in place is race-free. */
export const isSameResidencyBundleReplacement = (prev, next) => {
  const a = viewsOf.get(prev), b = viewsOf.get(next);
  if (!a || !b || a === b || a.refs !== 0 || a.base || b.base || a.state !== b.state) return false;
  // A range belongs to the recorded draw, not to the allocation. Keep the
  // full key for view selection and compare layout alone on a range change.
  if (a.key !== b.key && !sameLayout(a, b.selected, next.vertexCount, next.isInstancedBufferGeometry)) return false;
  for (let i = 0; i < a.selected.length; i++) {
    const sa = a.selected[i], sb = b.selected[i];
    if (sa.gpu || sb.gpu || sa.name !== sb.name || sa.owner !== sb.owner || sa.generation.residency !== sb.generation.residency)
      return false;
  }
  return true;
};

export function createThreeNodeBundleGeometry(three, {maxBytes = 64 * 1024 * 1024, fail, onGeometry} = {}) {
  const reject = (code, message) => {
    if (fail) return fail(code, message);
    const error = new Error(`THREE_NODE_BUNDLE_GEOMETRY_${code}: ${message}`);
    error.code = `THREE_NODE_BUNDLE_GEOMETRY_${code}`; throw error;
  };
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 1) reject('LIMIT', 'Invalid bundle geometry history budget');
  const owners = new WeakMap(), records = new Set(), geometries = new Map(), disposedSources = new WeakSet(), indexViews = new WeakMap();
  let allocatedBytes = 0, disposed = false, uploadEpoch = null;
  const live = () => { if (disposed) reject('DISPOSED', 'Bundle geometry histories are disposed'); };
  const keep = generation => { generation.refs++; };
  const drop = generation => { if (--generation.refs === 0) allocatedBytes -= generation.array.byteLength; };
  // An attribute removed from its geometry can still return with unrequested
  // CPU edits. Keep its last upload while it is reachable, just like r186's
  // Attributes map. The byte ledger must not itself keep the owner alive.
  const finalizer = new FinalizationRegistry(retireOwner);
  function retireOwner(record) {
    if (!records.delete(record)) return;
    finalizer.unregister(record);
    const owner = record.ref.deref();
    if (owner) owners.delete(owner);
    for (const state of record.geometries) state.owned.delete(record);
    record.geometries.clear();
    if (record.generation) drop(record.generation);
    record.generation = null;
  }
  function associate(state, record) {
    if (state.owned.has(record)) return;
    record.geometries.add(state);
    state.owned.add(record);
  }
  const dropView = view => {
    if (--view.refs !== 0) return;
    if (view.storageView) dropView(view.storageView);
    for (const generation of view.generations) drop(generation);
  };
  function rememberView(view) {
    const variants = view.state.variants, previous = variants.get(view.key);
    if (previous && previous !== view) dropView(previous);
    variants.delete(view.key); variants.set(view.key, view);
    // One source geometry can serve several shader input selections, notably
    // the shared QuadMesh geometry used by scene and output passes. Keep their
    // immutable views warm without retaining unbounded layout/range variants.
    while (variants.size > 8) {
      const [key, oldest] = variants.entries().next().value;
      variants.delete(key); dropView(oldest);
    }
  }
  // A capture that created generations owns their upload until its fence: the
  // first capture to take this lease's uploaded bytes is charged for them once.
  // Resident generations are already charged once, to this history's budget.
  function lease(view, uploadedBytes = 0) {
    const ops = view.operations ??= viewOperations(view);
    view.refs++; let released = false;
    return Object.freeze({geometry: view.geometry, bytes: view.bytes,
      recordReads: ops.recordReads,
      takeUploadedBytes() { const taken = uploadedBytes; uploadedBytes = 0; return taken; },
      retain: ops.retain, refreshUploaded: ops.refreshUploaded, refreshStorage: ops.refreshStorage,
      release() { if (!released) { released = true; dropView(view); } }});
  }
  // A dynamic group can have thousands of independent observers of one view.
  // These operations capture only the view, never a particular observer's hold.
  function viewOperations(view) {
    let checkedEpoch;
    return {
      // A cached draw reads these source owners even if the public geometry
      // now names other attributes. Storage upload identities remain per use.
      recordReads(record, uploads) {
        for (const {owner} of view.selected) record(owner, uploads?.get(owner) ?? null);
      },
      // A retired program's wrapper can still name a view retained by a bundle.
      retain() { if (view.refs === 0) reject('RELEASED', 'Bundle geometry view has retired'); return lease(view); },
      refreshUploaded(sameResidency = false) {
        if (view.refs === 0) reject('RELEASED', 'Bundle geometry view has retired');
        // Many observers can hold the same immutable view. Only publishing a
        // generation can make a previously current selection need a refresh.
        if (uploadEpoch && checkedEpoch === uploadEpoch) return null;
        let selected, current = true;
        for (let i = 0; i < view.selected.length; i++) {
          const source = view.selected[i];
          const generation = !source.gpu && owners.get(source.owner)?.generation;
          if (!generation || generation === source.generation) continue;
          current = false;
          if (sameResidency && generation.residency !== source.generation.residency) continue;
          selected ??= view.selected.slice();
          selected[i] = {...source, generation};
        }
        // A different residency can still be selected by a later unrestricted
        // refresh. Never remember a match that depended on that restriction.
        if (current) checkedEpoch = uploadEpoch ??= {};
        if (!selected) return null;
        const latest = view.state.variants.get(view.key);
        if (latest && selected.every((source, index) =>
          source.owner === latest.selected[index].owner && source.generation === latest.selected[index].generation)) {
          rememberView(latest); return lease(latest);
        }
        // Refresh only bytes already uploaded by another source draw. Retain
        // this accepted layout/range, without reading any live CPU attributes.
        const next = makeView(view.state, selected, view.geometry.drawRange,
          view.geometry.vertexCount, view.geometry.isInstancedBufferGeometry, view.key);
        if (latest === view || !latest && view.state.active) {
          rememberView(next);
          return lease(next);
        }
        const result = lease(next); dropView(next); return result;
      },
      refreshStorage(refresh) {
        if (view.refs === 0) reject('RELEASED', 'Bundle geometry view has retired');
        const attributes = {}; let changed = false;
        for (const [name, attribute] of Object.entries(view.geometry.attributes)) {
          const next = refresh(attribute) ?? attribute;
          attributes[name] = next; changed ||= next !== attribute;
        }
        const index = view.geometry.index && (refresh(view.geometry.index) ?? view.geometry.index);
        changed ||= index !== view.geometry.index;
        if (!changed) return null;
        const previous = view.storageView;
        if (previous && previous.geometry.index === index &&
            Object.entries(attributes).every(([name, attribute]) => previous.geometry.attributes[name] === attribute))
          return lease(previous);
        // Only GPU metadata changes. Keep the exact retained CPU generations
        // and ranges instead of recapturing live vertex or index bytes.
        for (const generation of view.generations) keep(generation);
        const selected = view.selected.map(source => {
          if (!source.gpu) return source;
          const attribute = source.name === null ? index : attributes[source.name];
          return {...source, attribute, generation: attribute};
        });
        const next = {refs: 1, operations: null, state: view.state, key: view.key, selected, generations: view.generations, bytes: view.bytes, base: view,
          geometry: Object.freeze({...view.geometry, attributes: Object.freeze(attributes), index})};
        viewsOf.set(next.geometry, next);
        if (previous) dropView(previous);
        view.storageView = next;
        return lease(next);
      },
    };
  }
  function checkedRanges(owner, array) {
    const ranges = owner.updateRanges;
    if (!Array.isArray(ranges) || ranges.some(range => !Number.isSafeInteger(range?.start) || range.start < 0 ||
        !Number.isSafeInteger(range.count) || range.count < 0 || range.start + range.count > array.length))
      reject('ATTRIBUTE', 'Bundle attribute update ranges must fit their source array');
    return ranges;
  }
  function inspect(attribute) {
    const interleaved = attribute?.isInterleavedBufferAttribute === true;
    const owner = interleaved ? attribute.data : attribute, array = owner?.array;
    if (attribute?.isStorageBufferAttribute || attribute?.isStorageInstancedBufferAttribute ||
        owner?.isStorageBufferAttribute || owner?.isStorageInstancedBufferAttribute) {
      const view = !interleaved && snapshotComputeAttributeView(attribute);
      if (!view) reject('ATTRIBUTE', 'GPU storage attributes require their live storage owner');
      return {gpu: true, attribute: view, owner: attribute,
        shape: [view.count, view.itemSize, view.itemSize, 0, false, view.gpuType,
          false, view.isInstancedBufferAttribute === true, false, 1]};
    }
    if (!ArrayBuffer.isView(array) || array instanceof DataView || !(array.buffer instanceof ArrayBuffer) || array.buffer.resizable ||
        !Number.isSafeInteger(owner.version) || owner.version < 0 ||
        !Number.isSafeInteger(attribute.count) || attribute.count < 0 ||
        !Number.isSafeInteger(attribute.itemSize) || attribute.itemSize < 1 || attribute.itemSize > 16)
      reject('ATTRIBUTE', 'Bundle geometry requires fixed CPU buffer attributes');
    try { new Uint8Array(array.buffer, 0, 0); } catch { reject('ATTRIBUTE', 'Bundle attribute storage is detached'); }
    const stride = interleaved ? owner.stride : attribute.itemSize, offset = interleaved ? attribute.offset : 0;
    if (!Number.isSafeInteger(stride) || stride < attribute.itemSize || !Number.isSafeInteger(offset) || offset < 0 ||
        offset + attribute.itemSize > stride || attribute.count && (attribute.count - 1) * stride + offset + attribute.itemSize > array.length)
      reject('ATTRIBUTE', 'Bundle attribute layout exceeds its source storage');
    // Native source uploads do not observe BufferAttribute.onUploadCallback;
    // the private owner must not inherit or invoke an application callback.
    checkedRanges(owner, array);
    const half = typeof Float16Array === 'function' && array.constructor === Float16Array;
    const promoted = !interleaved && attribute.normalized === false
      ? array.constructor === Int8Array || array.constructor === Int16Array ? Int32Array
        : array.constructor === Uint8Array || array.constructor === Uint16Array ? Uint32Array : null
      : null;
    const rangeItemSize = nativePaddedItemSize(attribute, array);
    return {attribute, owner, array, interleaved, stride, offset, usage: owner.usage, rangeItemSize, half, promoted,
      shape: [attribute.count, attribute.itemSize, stride, offset, attribute.normalized, attribute.gpuType,
        attribute.isFloat16BufferAttribute === true, attribute.isInstancedBufferAttribute === true,
        owner.isInstancedInterleavedBuffer === true, owner.meshPerAttribute]};
  }
  function inspectIndex(attribute, captureIndexAttribute) {
    const captured = snapshotComputeAttributeView(attribute), shape = captured ?? attribute;
    const storage = shape?.isStorageBufferAttribute || shape?.isStorageInstancedBufferAttribute;
    if (!storage) return inspect(attribute);
    // Raw narrow unsigned indices enter the source's first-allocation
    // promotion through the storage owner. Accepted GPU views stay Uint32.
    if (!(shape.array instanceof Uint32Array || !captured &&
        (shape.array instanceof Uint16Array || shape.array instanceof Uint8Array)) || shape.itemSize !== 1 ||
        shape.isInterleavedBufferAttribute || shape.normalized ||
        !Number.isSafeInteger(shape.count) || shape.count < 1 ||
        shape.array.length !== shape.count || !(shape.array.buffer instanceof ArrayBuffer) ||
        shape.array.buffer.resizable || !Number.isSafeInteger(shape.version) || shape.version < 0)
      reject('ATTRIBUTE', 'Native storage indices require fixed scalar unsigned source attributes');
    if (captured) return inspect(attribute);
    if (typeof captureIndexAttribute !== 'function')
      reject('ATTRIBUTE', 'Native storage indices require the renderer storage owner');
    let view = indexViews.get(attribute);
    if (!view) { view = Object.create(attribute); indexViews.set(attribute, view); }
    // Use the same first-geometry-use upload gate as generated vertex inputs.
    // A later shader-storage update may advance this allocation before submit;
    // refreshStorage derives the final immutable index proof for that render.
    captureIndexAttribute(attribute, view, true).install();
    return inspect(view);
  }
  function reuseView(view, held) {
    if (view.state.variants.size > 1) rememberView(view);
    return held?.geometry === view.geometry ? held : lease(view);
  }
  // The common mesh already has the exact immutable selection for its shader.
  // Direct draws match the public layout. Replay matches recorded owners and
  // returns either a resident lease or the inputs needing an upload.
  function residentView(geometry, names, renderId, held, packetRange, cached, fillIndex) {
    const state = geometries.get(geometry);
    if (!state) return null;
    const attributes = cached ? null : geometry.attributes;
    const index = fillIndex === undefined ? geometry.index : fillIndex, range = packetRange ? FULL_RANGE : geometry.drawRange;
    if (!range) return null;
    const vertexCount = cached ? cached.geometry.vertexCount : attributes.position?.count ?? geometry.vertexCount;
    // A recorded selection ends with its optional index. Only the vertex
    // slots stay fixed on replay, even when a live index appears or goes away.
    const slots = cached ? cached.selected.length - (cached.geometry.index ? 1 : 0) : names.length;
    variants: for (const view of state.variants.values()) {
      const prior = view.geometry;
      if (view.selected.length !== slots + (index ? 1 : 0) ||
          prior.drawRange.start !== range.start || prior.drawRange.count !== range.count ||
          prior.isInstancedBufferGeometry !== (geometry.isInstancedBufferGeometry === true) ||
          prior.vertexCount !== vertexCount) continue;
      let current = !!cached;
      for (let i = 0; i < view.selected.length; i++) {
        const source = view.selected[i], name = i === slots ? null : cached ? cached.selected[i].name : names[i];
        const a = name === null ? index : cached ? cached.selected[i].attribute : attributes[name], shape = source.shape;
        if (name !== source.name || source.gpu || source.interleaved || a !== source.owner) continue variants;
        const record = owners.get(a);
        if (record?.generation !== source.generation || record.provisional) continue variants;
        if (cached) {
          if (record.renderId !== renderId) current = false;
          continue;
        }
        if (a.isInterleavedBufferAttribute || a.isStorageBufferAttribute || a.isStorageInstancedBufferAttribute ||
            a.array !== source.array || !a.array.byteLength || a.count !== shape[0] || a.itemSize !== shape[1] ||
            a.normalized !== shape[4] || a.gpuType !== shape[5] || (a.isFloat16BufferAttribute === true) !== shape[6] ||
            (a.isInstancedBufferAttribute === true) !== shape[7] || a.isInstancedInterleavedBuffer || a.meshPerAttribute !== shape[9] ||
            !Array.isArray(a.updateRanges) || a.updateRanges.length) continue variants;
        if (record.version !== a.version ||
            a.usage === three.DynamicDrawUsage && record.renderId !== renderId ||
            record.type !== a.array.constructor || record.length !== a.array.length) continue variants;
      }
      // Replay matched every recorded slot and the live index. If all their
      // uploads are current, there is nothing left to check or mark.
      if (current) return reuseView(view, held);
      // A replay already owns the vertex layout. Geometries.updateAttribute
      // consults Attributes once per render call, even for dynamic buffers.
      // Match the complete view first so rejected variants never run getters.
      // Two shader slots can refer to one public buffer. Keep the slot list
      // intact and visit each upload owner in first-use order.
      const inputs = view.selected.length === view.generations.size ? view.selected :
        view.inputs ??= [...new Map(view.selected.map(source => [source.owner, source])).values()];
      let updates;
      if (cached) for (const {owner, generation} of inputs) {
        const record = owners.get(owner);
        if (record?.generation !== generation) return null;
        if (record.renderId === renderId) continue;
        const version = owner.version;
        if (record.version < version || owner.usage === three.DynamicDrawUsage) {
          const array = owner.array;
          if (!Number.isSafeInteger(version) || version < 0 || !ArrayBuffer.isView(array) ||
              !(array.buffer instanceof ArrayBuffer) || array.buffer.resizable || array.buffer.detached ||
              array.constructor !== record.type || array.length !== record.length)
            reject('CHANGED', 'Replace a bundle attribute when changing its storage layout');
          (updates ??= new Map()).set(owner, {array, ranges: checkedRanges(owner, array)});
        }
        if (record.generation !== generation) return null;
      }
      // The upload still goes through the shared budget, range and generation
      // owner. Never change the descriptors held by earlier queued draws.
      if (updates) return {selection: view.selected.map(source => ({
        ...source, acceptedVersion: undefined, ranges: undefined, upload: updates.has(source.owner),
        ...updates.get(source.owner),
      }))};
      // Mark the whole selection only after every attribute matched. A later
      // draw in this render must still see this upload if the CPU edits a slot.
      for (const source of inputs) owners.get(source.owner).renderId = renderId;
      return reuseView(view, held);
    }
    return null;
  }
  function sameUploadImage(source, record, ranges) {
    const {array} = source;
    if (ranges.length || !record.provisional && (source.usage !== three.DynamicDrawUsage || array.byteLength < 16 * 1024)) return false;
    // Compare indices before widening. Identical raw indices imply identical
    // restart tokens and the same complete GPU image, even outside drawRange.
    const index = source.name === null && (array instanceof Uint16Array || array instanceof Uint32Array || array instanceof Uint8Array);
    if (!(array instanceof Float32Array) && !index) return false;
    const last = record.generation.array;
    if ((array.byteOffset | last.byteOffset | array.byteLength) & 3) {
      for (let i = 0; i < array.length; i++) if (array[i] !== last[i]) return false;
      return true;
    }
    const count = array.byteLength / 4;
    const prev = new Int32Array(last.buffer, last.byteOffset, count);
    const next = new Int32Array(array.buffer, array.byteOffset, count);
    return firstChangedWord(prev, next, 0, count) === count;
  }
  function selectInputs(geometry, attributeNames, captureIndexAttribute, cached, fillIndex) {
    // Geometries.updateAttributes uploads only the RenderObject's shader inputs.
    // An unused attribute must remain fresh until its first selected draw; one
    // selected interleaved view still uploads its complete shared owner.
    const attributes = cached ? cached.selected.filter(source => source.name !== null)
      .map(({name, attribute, gpu}) => [name, gpu ? geometry.attributes[name] : attribute])
      : attributeNames === null ? Object.entries(geometry.attributes)
      : [...new Set(attributeNames)].map(name => [name, geometry.attributes[name]]).filter(([, attribute]) => attribute !== undefined);
    const selection = attributes.map(([name, attribute]) => ({name, ...inspect(attribute)}));
    const index = fillIndex === undefined ? geometry.index : fillIndex;
    if (index) {
      const source = inspectIndex(index, captureIndexAttribute);
      // Source-generated edges have their own INDEX upload. Widen the
      // edge buffer without touching the unselected fill index.
      const wireframe = isWireframeIndex(index);
      if (source.promoted !== Uint32Array || index.itemSize !== 1 ||
          !wireframe && geometry.geometry && geometry.geometry.index !== index) source.promoted = null;
      selection.push({name: null, wireframe, ...source});
    }
    return selection;
  }
  const ambientNormals = new WeakMap();
  function capture(geometry, renderId, attributeNames = null, captureIndexAttribute = null, held = null, draw = null, ambientNormal = false,
      recorded = null, packetRange = false, fillIndex) {
    live();
    const cached = recorded && viewsOf.get(recorded);
    if (!geometry || !cached && !geometry.attributes || !Number.isSafeInteger(renderId) || renderId < 0)
      reject('GEOMETRY', 'Bundle geometry capture needs attributes and a logical render id');
    // compileAsync prewarms the output pass. Its QuadMesh shares public
    // geometry, but r186 first selects those attributes on an actual draw.
    const privateOutput = draw?.privateOutput === true;
    // _renderBundle refreshes the recorded RenderObject directly. Its vertex
    // selection stays cached until RenderObjects.get runs on re-recording.
    // Geometries.getIndex, in contrast, selects the live index for uploads.
    const resident = !privateOutput && !ambientNormal && (cached || Array.isArray(attributeNames))
      ? residentView(geometry, attributeNames, renderId, held, packetRange, cached, fillIndex) : null;
    if (resident?.geometry) return resident;
    const selection = resident?.selection ?? selectInputs(geometry, attributeNames, captureIndexAttribute, cached, fillIndex);
    const unique = new Map();
    for (const source of selection) if (!source.gpu) unique.set(source.owner, source);
    if (ambientNormal) {
      // Reuse a selected interleaved owner or an existing public generation
      // without acknowledging a pending source update. Before first use keep
      // a separate history, with the same version and range rules.
      const normal = {name: 'normal', ...inspect(geometry.attributes.normal)};
      const owner = normal.owner;
      if (!normal.gpu && !unique.has(owner) && !owners.get(owner)?.generation) {
        let privateOwner = ambientNormals.get(owner);
        if (!privateOwner) ambientNormals.set(owner, privateOwner = {});
        privateOwner.version = owner.version; privateOwner.usage = owner.usage;
        privateOwner.updateRanges = owner.updateRanges;
        normal.owner = privateOwner; normal.promoted = null; normal.privateNormal = true;
        unique.set(privateOwner, normal);
      }
      selection.push(normal);
    }
    let addedBytes = 0;
    let created;
    for (const source of unique.values()) {
      const record = owners.get(source.owner);
      if (record?.generation && (record.type !== source.array.constructor || record.length !== source.array.length))
        reject('CHANGED', 'Replace a bundle attribute when changing its storage layout');
      if (record?.generation && record.rangeItemSize !== source.rangeItemSize)
        reject('CHANGED', 'Replace a native attribute when changing its resident padded vertex layout');
      source.previous = record;
      source.upload ??= !record?.generation || !privateOutput && (record.provisional || record.renderId !== renderId &&
        (record.version < source.owner.version || source.owner.usage === three.DynamicDrawUsage));
      if (source.upload && record?.generation && !record.provisional && !record.rangeItemSize &&
          source.array.BYTES_PER_ELEMENT < 4 && (source.shape[4] === true || source.interleaved || source.half) &&
          (source.ranges ?? source.owner.updateRanges).some(({start, count}) =>
            start * source.array.BYTES_PER_ELEMENT % 4 || count * source.array.BYTES_PER_ELEMENT % 4))
        reject('ATTRIBUTE', 'Native unpadded attribute update ranges require four-byte offsets and sizes');
      if (source.upload) addedBytes += !privateOutput && (!record?.generation || record.provisional) && source.promoted
        ? source.array.length * source.promoted.BYTES_PER_ELEMENT : source.array.byteLength;
    }
    // A shadow pass and a color pass can request exactly the same dynamic
    // bytes. Keep the view and charge no second generation. Stop at the first
    // actual upload: its range hooks can edit subsequent attributes.
    for (const source of unique.values()) if (source.upload) {
      const record = source.previous;
      if (!record?.generation || !record.provisional && source.usage !== three.DynamicDrawUsage) break;
      source.ranges ??= record.provisional ? [] : source.owner.updateRanges;
      if (!sameUploadImage(source, record, source.ranges)) break;
      source.acceptedVersion = source.owner.version;
      addedBytes -= source.array.byteLength;
      source.upload = false;
    }
    if (addedBytes > maxBytes - allocatedBytes) {
      // Collection can precede delivery of the finalizer.
      for (const record of records) if (!record.ref.deref()) retireOwner(record);
      if (addedBytes > maxBytes - allocatedBytes) reject('LIMIT', 'Bundle geometry histories exceed their byte budget');
    }
    // Validate and reserve the complete selection before consuming any ranges.
    for (const source of unique.values()) {
      let record = source.previous;
      if (!record) {
        record = {ref: new WeakRef(source.owner), generation: null, version: -1, renderId: null, geometries: new Set()};
        owners.set(source.owner, record); records.add(record);
        finalizer.register(source.owner, record, record);
      }
      if (privateOutput && record.generation) continue;
      if (source.acceptedVersion !== undefined) record.version = source.acceptedVersion;
      if (source.upload) {
        const first = !record.generation || record.provisional, ranges = source.ranges ?? source.owner.updateRanges;
        if (first) {
          // WebGPUAttributeUtils replaces separate unnormalized byte/word
          // attributes on their first upload. Preserve that public mutation at
          // capture, after admission, rather than at deferred GPU submission.
          // Interleaved storage and subsequent uploads keep the source type.
          if (source.promoted && !privateOutput) {
            const array = new source.promoted(source.array);
            // WebGPUAttributeUtils converts 0xffff during widening alone.
            // Byte 255 and later writes of 65535 are ordinary vertex indices.
            if (source.name === null && source.array instanceof Uint16Array)
              for (let i = 0; i < array.length; i++) if (array[i] === 0xffff) array[i] = 0xffffffff;
            source.owner.array = source.array = array;
          }
          // r186 pads separate normalized narrow and Float16Array vectors to
          // a four-byte vertex stride. Its later ranges upload whole affected vertices,
          // including edited components outside the requested component span.
          record.rangeItemSize = source.rangeItemSize;
        }
        if (!first && !source.ranges && sameUploadImage(source, record, ranges)) {
          record.version = source.owner.version;
          record.renderId = renderId;
          continue;
        }
        // Evict only superseded views. Accepted leases keep their own bytes.
        if (record.generation) for (const state of record.geometries) for (const [key, view] of state.variants) {
          if (!view.generations.has(record.generation)) continue;
          state.variants.delete(key); dropView(view);
        }
        const array = first || ranges.length === 0 ? source.array.slice() : record.generation.array.slice();
        if (!first && ranges.length) {
          for (const {start, count} of ranges) {
            const size = record.rangeItemSize, begin = size ? Math.floor(start / size) * size : start;
            const end = size ? Math.ceil((start + count) / size) * size : start + count;
            array.set(source.array.subarray(begin, end), begin);
          }
          if (!source.privateNormal) source.owner.clearUpdateRanges();
        }
        const residency = record.generation?.residency ?? {};
        if (record.generation) drop(record.generation);
        record.generation = {array, refs: 1, residency};
        uploadEpoch = null; // Invalidate before reading the public version, which may reenter.
        allocatedBytes += array.byteLength; record.version = source.owner.version;
        (created ??= new Set()).add(record.generation);
        record.type = source.array.constructor; record.length = source.array.length;
      }
      record.provisional = privateOutput;
      if (!privateOutput) record.renderId = renderId;
    }
    const lifetime = generatedViewLifetime(geometry);
    const base = geometryState(lifetime ? geometry.geometry : geometry, lifetime?.nodeInputs, draw);
    // A program can pin a selection of ordinary attributes (e.g. normalized
    // GLTF positions) without owning any of their storage. Share the source
    // cache only after capturing its selection. Layout, owner and upload
    // generation must still match below, including for queued draws.
    const state = lifetime && !lifetime.publicInputsOnly ? generatedState(base, geometry, lifetime) : base;
    const initial = base.initialInputs;
    if (initial && !initial.retired && draw?.initialInputs?.deref() === initial) {
      initial.named = [];
      for (const {name, attribute, owner, gpu} of selection)
        if (name !== null && !gpu && !lifetime?.privateInputs.has(owner) &&
            (!draw.program?.attributes || draw.program.attributes.some(input => input.name === name)) &&
            (geometry === base.source || Object.hasOwn(base.source.attributes, name))) initial.named.push([name, attribute]);
    }
    // Report the selected public inputs after promotion, including during
    // compileAsync. Immutable copies and storage views are separate owners.
    if (!privateOutput) onGeometry?.(base.source, ambientNormal ? selection.slice(0, -1) : selection, lifetime?.privateInputs, initial);
    // The descriptors belong to this capture. Resolve generations only after
    // upload and range processing, including interleaved aliases.
    for (const source of selection) {
      if (source.gpu) { source.generation = source.attribute; continue; }
      const record = owners.get(source.owner);
      associate(state, record);
      source.generation = record.generation;
    }
    const range = packetRange ? FULL_RANGE : geometry.drawRange ?? FULL_RANGE;
    // A vertex-index shader can omit position while source draw counts still
    // come from that attribute. Preserve the count without uploading its bytes.
    const vertexCount = cached ? cached.geometry.vertexCount : geometry.attributes.position?.count ?? geometry.vertexCount;
    const instanced = geometry.isInstancedBufferGeometry === true, {start, count} = range;
    // Reuse a layout key from the bounded set of at most eight views. Owner
    // and generation checks below still apply to every selected attribute.
    let key;
    for (const variant of state.variants.values()) {
      const prior = variant.geometry;
      if (prior.drawRange.start === start && prior.drawRange.count === count &&
          sameLayout(variant, selection, vertexCount, instanced)) { key = variant.key; break; }
    }
    key ??= JSON.stringify([selection.map(source => [source.name, ...source.shape]), start, count, instanced, vertexCount]);
    const previous = state.variants.get(key);
    if (previous && selection.every((source, i) => source.owner === previous.selected[i].owner &&
        source.generation === previous.selected[i].generation)) {
      return reuseView(previous, held);
    }
    const view = makeView(state, selection, range, vertexCount, instanced, key);
    rememberView(view);
    let uploadedBytes = 0;
    if (created) for (const generation of view.generations) if (created.has(generation)) uploadedBytes += generation.array.byteLength;
    const packet = lease(view, uploadedBytes);
    // A queued compile may first capture after its program retired.
    if (state !== base && !lifetime.listeners) state.retire();
    return packet;
  }
  function generatedState(base, geometry, lifetime) {
    const generated = base.generated ??= new Map();
    if (generated.has(geometry)) return generated.get(geometry);
    const state = {source: base.source, owned: new Set(), variants: new Map(), active: true};
    state.retire = () => {
      lifetime.listeners?.delete(state.retire);
      generated.delete(geometry);
      state.active = false;
      for (const view of state.variants.values()) dropView(view);
      state.variants.clear();
      for (const record of state.owned) {
        const owner = record.ref.deref();
        record.geometries.delete(state);
        if (!owner || lifetime.privateInputs.has(owner)) {
          retireOwner(record);
        } else {
          // Public attributes and indices retain their upload histories even
          // when the next shader no longer consumes them.
          associate(base, record);
        }
      }
      state.owned.clear();
    };
    generated.set(geometry, state);
    lifetime.listeners?.add(state.retire);
    return state;
  }
  function geometryState(geometry, nodeInputs, draw) {
    let state = geometries.get(geometry);
    if (!state) {
      let source = geometry;
      const seen = new Set();
      while (source.geometry && source.geometry !== source && !seen.has(source.geometry)) { seen.add(source); source = source.geometry; }
      state = {source, owned: new Set(), variants: new Map(), active: true};
      state.onDispose = () => {
        // r186 Geometries removes its first disposal listener but retains the
        // initialized record. Later uses upload missing residency without
        // rearming disposal, including uses through a newly compiled view.
        disposedSources.add(source);
        if (state.generated) for (const child of state.generated.values()) child.retire();
        state.active = false;
        for (const view of state.variants.values()) dropView(view);
        state.variants.clear();
        // Source disposal invalidates every current attribute, even one this
        // geometry never uploaded but another geometry shares. Inspect only
        // identities here; unused arrays must not acquire an upload history.
        const attributes = Object.values(source.attributes ?? {});
        if (geometry !== source) attributes.push(...Object.values(geometry.attributes));
        // A live RenderObject clears its selection before Geometries runs.
        // A retired one has removed that listener and retains its last inputs.
        if (state.initialInputs?.retired)
          for (const [, attribute] of state.initialInputs.named) attributes.push(attribute);
        const current = attributes.map(attribute =>
          attribute.isInterleavedBufferAttribute ? attribute.data : attribute);
        if (source.index) current.push(source.index);
        // Geometries.onDispose also visits the initializing render object's
        // node attributes.
        if (nodeInputs) for (const ref of nodeInputs) current.push(ref.deref());
        const removed = new Set(current.map(owner => owners.get(owner)).filter(Boolean));
        for (const owner of current) {
          const extra = owners.get(ambientNormals.get(owner));
          if (extra) removed.add(extra);
        }
        for (const record of state.owned) record.geometries.delete(state);
        state.owned.clear();
        for (const record of removed) {
          if (!record.geometries.size) { retireOwner(record); continue; }
          if (record.generation) { drop(record.generation); record.generation = null; }
          record.version = -1; record.renderId = null;
        }
        geometries.delete(geometry); source.removeEventListener?.('dispose', state.onDispose);
      };
      geometries.set(geometry, state);
    }
    if (!state.initialized && !draw?.privateOutput && !disposedSources.has(state.source)) {
      state.initialized = true;
      if (draw) {
        state.initialInputs = {geometry: state.source, retired: false};
        draw.initialInputs = new WeakRef(state.initialInputs);
      }
      state.source.addEventListener?.('dispose', state.onDispose);
    }
    return state;
  }
  function makeView(state, selected, range, vertexCount, instanced, key) {
    const privateOwners = new Map(), capturedAttributes = {}; let index = null;
    for (const source of selected) {
      if (source.gpu) {
        if (source.name === null) index = source.attribute; else capturedAttributes[source.name] = source.attribute;
        continue;
      }
      const [count, itemSize, stride, offset, normalized, gpuType, half, instanceAttribute, instanceBuffer, divisor] = source.shape;
      let owner = privateOwners.get(source.owner);
      if (!owner) {
        const array = source.generation.array;
        if (source.interleaved) {
          owner = privateInterleavedBuffer(three, array, stride, instanceBuffer, divisor ?? 1);
        } else {
          owner = instanceAttribute ? new three.InstancedBufferAttribute(array, itemSize, normalized, divisor ?? 1)
            : new three.BufferAttribute(array, itemSize, normalized);
          owner.gpuType = gpuType;
          if (half) owner.isFloat16BufferAttribute = true;
        }
        owner.count = count; owner.usage = source.usage;
        privateOwners.set(source.owner, owner);
      }
      const attribute = source.interleaved ? new three.InterleavedBufferAttribute(owner, itemSize, offset, normalized) : owner;
      if (source.interleaved && gpuType !== undefined) attribute.gpuType = gpuType;
      if (source.name === null) index = attribute; else capturedAttributes[source.name] = attribute;
    }
    const generations = new Set(selected.filter(source => !source.gpu).map(source => source.generation));
    for (const generation of generations) keep(generation);
    const geometry = Object.freeze({attributes: Object.freeze(capturedAttributes), index, drawRange: Object.freeze({...range}), vertexCount,
      isInstancedBufferGeometry: instanced,
      addEventListener: (...args) => state.source.addEventListener?.(...args),
      removeEventListener: (...args) => state.source.removeEventListener?.(...args)});
    // Private owners over copy-on-write generations: nothing in this view
    // changes after capture. GPU storage views keep their live checks.
    if (!selected.some(source => source.gpu)) declareImmutableGeometrySource(geometry, generations);
    const view = {refs: 1, operations: null, state, key, selected, generations,
      bytes: [...generations].reduce((sum, generation) => sum + generation.array.byteLength, 0), geometry};
    viewsOf.set(geometry, view);
    return view;
  }
  return Object.freeze({capture, hasHistory(owner) {
    const record = owners.get(owner);
    return !!record?.generation && !record.provisional;
  },
    hasConstantNormals(attribute) {
      if (!attribute || Object.getOwnPropertyDescriptor(attribute, 'itemSize')?.value !== 3 ||
          Object.getOwnPropertyDescriptor(attribute, 'usage')?.value !== three.StaticDrawUsage) return false;
      const record = owners.get(attribute);
      // First use uploads the whole array. Afterwards only the immutable
      // uploaded bytes describe the normal field, even after a CPU edit.
      if (!record?.generation || record.provisional)
        return constantNormals(Object.getOwnPropertyDescriptor(attribute, 'array')?.value);
      // A pending range upload can change the gradient. Let the ordered
      // path capture the ranges once, at the original upload boundary.
      if (record.version !== Object.getOwnPropertyDescriptor(attribute, 'version')?.value) return false;
      return record.generation.constantNormals ??= constantNormals(record.generation.array);
    },
    dispose() {
      if (disposed) return; disposed = true;
      for (const state of [...geometries.values()]) state.onDispose();
      for (const record of records) retireOwner(record);
      geometries.clear();
    },
    get diagnostics() { return Object.freeze({allocatedBytes, owners: records.size, geometries: geometries.size, maxBytes}); }});
}
