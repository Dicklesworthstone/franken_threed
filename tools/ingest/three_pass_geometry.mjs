import {threeMorphTargets, bindThreeMorphTargets, linkThreeMorphTargets} from './three_program.mjs';
import {linkDracoOcclusion} from './asset_gi_bake.mjs';
import {liveUploadArray, notifyWebGLAttributeUpload, retainWebGLGeometryAttributes} from './gpu_buffer_geometry.mjs';
import {privateInterleavedBuffer} from './three_node_attributes.mjs';

/** Private geometry selectors for queued WebGL draws. The shared upload owner
 * supplies GPU-visible raw bytes; these views never read later CPU edits and
 * never run application upload callbacks. Public BufferGeometry identities and
 * arrays remain untouched. Disposal retires a generation after its queued uses. */
export function createThreePassGeometry(three, history, {maxGeometries = 4096, maxBytes = 128 * 1024 * 1024} = {}) {
  const sources = new Map(), states = new Set(), views = new WeakMap();
  const morphViews = new WeakMap();
  let edgeBytes = 0, previewBytes = 0;
  const fail = message => { throw Object.assign(new Error(`GEOMETRY_GPU_HISTORY: ${message}`), {code: 'GEOMETRY_GPU_HISTORY'}); };
  const data = (object, key) => {
    for (let owner = object; owner; owner = Object.getPrototypeOf(owner)) {
      const descriptor = Object.getOwnPropertyDescriptor(owner, key);
      if (descriptor) return Object.hasOwn(descriptor, 'value') ? descriptor.value : undefined;
    }
  };
  const dataOnly = object => {
    if (!object || typeof object !== 'object') return false;
    const getDescriptor = Object.getOwnPropertyDescriptor, keys = Reflect.ownKeys(object);
    let valid = true;
    // Probe every key even after refusal to preserve proxy traps. Only string
    // keys contributed to Object.values on the descriptor map.
    for (let i = 0; i < keys.length; i++) {
      const key = keys[i], descriptor = getDescriptor(object, key);
      if (descriptor && typeof key === 'string' && !Object.hasOwn(descriptor, 'value')) valid = false;
    }
    return valid;
  };
  const integer = (value, max = Number.MAX_SAFE_INTEGER) => Number.isSafeInteger(value) && value >= 0 && value <= max;
  function attribute(source, vertexUploads, projecting = false) {
    const interleaved = data(source, 'isInterleavedBufferAttribute') === true;
    const owner = interleaved ? data(source, 'data') : source;
    const prototype = interleaved ? three.InterleavedBuffer.prototype : three.BufferAttribute.prototype;
    const callback = data(owner, 'onUploadCallback');
    if (projecting && typeof callback === 'function' && callback !== prototype.onUploadCallback)
      vertexUploads.set(owner, callback);
    if (!(source instanceof (interleaved ? three.InterleavedBufferAttribute : three.BufferAttribute)) ||
        !dataOnly(source) || !dataOnly(owner) || data(owner, 'isStorageBufferAttribute') ||
        data(owner, 'isStorageInstancedBufferAttribute') || data(owner, 'isGLBufferAttribute') ||
        callback !== (vertexUploads?.get(owner) ?? prototype.onUploadCallback) ||
        data(owner, 'clearUpdateRanges') !== prototype.clearUpdateRanges)
      fail('Queued geometry requires ordinary CPU attributes without upload hooks');
    // A released source can still have current bytes in this renderer.
    // capture validates the version before returning that retained image.
    const array = liveUploadArray(data(owner, 'array')) ?? (history.hasImage(owner) ? history.capture(owner) : null);
    if (!ArrayBuffer.isView(array) || array instanceof DataView || Object.getPrototypeOf(array) !== array.constructor.prototype ||
        ['buffer', 'byteOffset', 'byteLength', 'length', 'constructor', 'slice', 'subarray'].some(key => Object.hasOwn(array, key)))
      fail('Queued geometry requires ordinary typed-array storage');
    const itemSize = data(source, 'itemSize'), count = data(source, 'count');
    const stride = interleaved ? data(owner, 'stride') : itemSize, offset = interleaved ? data(source, 'offset') : 0;
    // InterleavedBufferAttribute.count is a pinned getter on its prototype.
    const selectedCount = interleaved ? data(owner, 'count') : count;
    if (!integer(itemSize, 16) || itemSize < 1 || !integer(stride, 512) || stride < itemSize ||
        !integer(offset) || offset + itemSize > stride || !integer(selectedCount, 0xffffffff) || selectedCount * stride > array.length)
      fail('Invalid queued geometry attribute layout');
    const ranges = data(owner, 'updateRanges');
    if (!Array.isArray(ranges) || Object.getPrototypeOf(ranges) !== Array.prototype || !dataOnly(ranges) ||
        ranges.some(range => !dataOnly(range) || !integer(data(range, 'start')) || !integer(data(range, 'count')) ||
          data(range, 'start') + data(range, 'count') > array.length)) fail('Invalid queued geometry upload ranges');
    const fields = {itemSize, normalized: data(source, 'normalized') === true, gpuType: data(source, 'gpuType'),
      isFloat16BufferAttribute: data(source, 'isFloat16BufferAttribute') === true,
      isInstancedBufferAttribute: data(source, 'isInstancedBufferAttribute') === true,
      meshPerAttribute: data(owner, 'meshPerAttribute'), stride, offset, interleaved,
      isInstancedInterleavedBuffer: data(owner, 'isInstancedInterleavedBuffer') === true};
    return {source, owner, array, fields, count: selectedCount, key: JSON.stringify(fields)};
  }
  function drawRange(source) {
    const range = data(source, 'drawRange');
    const start = data(range, 'start'), count = data(range, 'count');
    if (!dataOnly(range) || !integer(start) || count !== Infinity && !integer(count)) fail('Invalid queued geometry draw range');
    return {start, count};
  }
  function groupInputs(source, maxValues) {
    const groups = data(source, 'groups');
    if (!Array.isArray(groups) || Object.getPrototypeOf(groups) !== Array.prototype || !dataOnly(groups))
      fail('Queued geometry requires ordinary selectors');
    if (groups.length * 3 > maxValues) fail('Pending geometry selector capacity exceeded');
    return groups;
  }
  function groupRange(group, materialIndex = data(group, 'materialIndex')) {
    const start = data(group, 'start'), count = data(group, 'count');
    if (!dataOnly(group) || !integer(start) || count !== Infinity && !integer(count) || !integer(materialIndex))
      fail('Invalid queued geometry group');
    return {start, count, materialIndex};
  }
  function selectIndex(shape) {
    // WebGL binds the index in renderBufferDirect, after the attribute
    // uploads. Keep the already accepted vertex images when it changes.
    const source = data(shape.source, 'index');
    if (source == null ? shape.index === null : source === shape.index?.source) return false;
    shape.index = source == null ? null : attribute(source);
    finishSlots(shape);
    return true;
  }
  function finishSlots(shape) {
    shape.all.length = shape.attributes.length;
    if (shape.index) shape.all.push(shape.index);
    shape.limit = shape.index?.count ?? shape.attributes.find(([name]) => name === 'position')?.[1].count ?? Infinity;
  }
  function inspect(source, maxValues, vertexUploads) {
    if (!(source instanceof three.BufferGeometry) || !dataOnly(source) ||
        data(source, 'addEventListener') !== three.EventDispatcher.prototype.addEventListener ||
        data(source, 'removeEventListener') !== three.EventDispatcher.prototype.removeEventListener)
      fail('Queued geometry requires ordinary resource lifecycle methods');
    const attributes = data(source, 'attributes'), morphs = data(source, 'morphAttributes'), groups = groupInputs(source, maxValues);
    if (!dataOnly(attributes) || !dataOnly(morphs)) fail('Queued geometry requires ordinary selectors');
    const morphAttributes = {}, morphEntries = [];
    for (const [name, list] of Object.entries(morphs)) {
      if (!Array.isArray(list) || Object.getPrototypeOf(list) !== Array.prototype || !dataOnly(list))
        fail('Queued morph geometry requires ordinary target selectors');
      morphAttributes[name] = list.map(source => {
        const entry = attribute(source); morphEntries.push(entry);
        return entry;
      });
    }
    const values = (Object.keys(attributes).length + morphEntries.length) * 16 + groups.length * 3 + 4;
    if (values > maxValues) fail('Pending geometry selector capacity exceeded');
    const selected = Object.entries(attributes).map(([name, value]) => [name, attribute(value, vertexUploads)]);
    const range = drawRange(source);
    const selectedGroups = [];
    for (let i = 0; i < groups.length; i++) selectedGroups.push(groupRange(groups[i]));
    const morphCount = (morphAttributes.position ?? morphAttributes.normal ?? morphAttributes.color)?.length ?? 0;
    const morphStride = morphAttributes.color ? 3 : morphAttributes.normal ? 2 : morphAttributes.position ? 1 : 0;
    const morphWidth = (selected.find(([name]) => name === 'position')?.[1].count ?? 0) * morphStride;
    const morphBytes = Math.min(morphWidth, 8192) * Math.ceil(morphWidth / 8192) * morphCount * 16;
    if (!Number.isSafeInteger(morphBytes) || morphBytes > maxBytes) fail('Queued morph atlas capacity exceeded');
    const shape = {source, attributes: selected, all: selected.map(([, entry]) => entry),
      values, vertexUploads, groups: selectedGroups, drawRange: range,
      morphAttributes, morphEntries, morphBytes, morphStride, morphTargetsRelative: data(source, 'morphTargetsRelative') === true,
      instanced: data(source, 'isInstancedBufferGeometry') === true, instanceCount: data(source, 'instanceCount')};
    selectIndex(shape);
    return shape;
  }
  function validate(shapes) {
    if (sources.size + [...shapes.keys()].filter(source => !sources.has(source)).length > maxGeometries)
      fail('Queued geometry identity capacity exceeded');
    let selectedBytes = edgeBytes;
    for (const shape of shapes.values()) if (shape.edgePlan && !shape.edgePlan.cached)
      selectedBytes += shape.edgePlan.bytes - (sources.get(shape.source)?.edge?.array.byteLength ?? 0);
    if (selectedBytes > maxBytes) fail('Wireframe edge history capacity exceeded');
  }
  const matches = (a, b) => a.instanced === b.instanced && a.attributes.length === b.attributes.length &&
    a.attributes.every(([name, entry], i) => name === b.attributes[i][0] && sameAttribute(entry, b.attributes[i][1])) &&
    (a.index === null ? b.index === null : b.index !== null && sameAttribute(a.index, b.index));
  const sameAttribute = (a, b) => a.source === b.source && a.owner === b.owner && a.key === b.key && a.array.constructor === b.array.constructor;
  // Compute and ShaderLib must see the same generation. Expose the atlas's
  // packed RGBA texels as ordinary attributes, excluding end-of-layer padding.
  function atlasAttributes(shape, morph) {
    let attributes = morphViews.get(morph);
    if (attributes) return attributes;
    const {data, width, height} = morph.texture.image, stride = shape.morphStride * 4;
    const layers = [], offsets = {position: 0, normal: 4, color: 8};
    attributes = {};
    for (const [name, list] of Object.entries(shape.morphAttributes))
      attributes[name] = list.map(({count, fields}, i) => {
        const start = i * width * height * 4;
        const buffer = layers[i] ??= privateInterleavedBuffer(three, data.subarray(start, start + count * stride), stride);
        return new three.InterleavedBufferAttribute(buffer, fields.itemSize, offsets[name]);
      });
    morphViews.set(morph, attributes);
    return attributes;
  }
  function retire(state, force = false) {
    if (!state || state.closed) return;
    state.retired = true;
    state.releaseInputs?.();
    state.releaseInputs = null;
    if (force || !state.refs) {
      state.closed = true; retireWire(state); bindThreeMorphTargets(three, state.view, null);
      state.view.dispatchEvent({type: 'dispose'}); states.delete(state);
    }
  }
  function clearPreview(wire) {
    if (wire?.preview) { previewBytes -= wire.preview.edge.array.byteLength; wire.preview = null; }
  }
  function retireWire(owner) {
    clearPreview(owner.wire); owner.wire?.geometry.dispose(); owner.wire = null;
  }
  function sourceRecord(original) {
    let source = sources.get(original);
    if (source) return source;
    if (sources.size >= maxGeometries) fail('Queued geometry identity capacity exceeded');
    source = {state: null, edge: null, wire: null, dispose: null};
    source.dispose = () => {
      // Pinned WebGLGeometries removes current selectors and the separately
      // derived edge index; replacing a source attribute does not reset edges.
      for (const attribute of [...Object.values(original.attributes), original.index]) if (attribute)
        history.forget(attribute.isInterleavedBufferAttribute ? attribute.data : attribute);
      edgeBytes -= source.edge?.array.byteLength ?? 0;
      retireWire(source); original.removeEventListener('dispose', source.dispose);
      sources.delete(original); retire(source.state);
    };
    original.addEventListener('dispose', source.dispose); sources.set(original, source); return source;
  }
  function edgePlan(original) {
    const cached = sources.get(original)?.edge, index = original.index, position = original.attributes.position;
    if (cached && (index === null || !(cached.version < index.version)))
      return {cached, bytes: cached.array.byteLength};
    if (!position) fail('Wireframe geometry requires positions');
    const array = index ? index.array : position.array;
    if (!ArrayBuffer.isView(array) || array instanceof DataView) fail('Wireframe topology requires CPU index or position storage');
    const Type = position.count >= 65535 ? Uint32Array : Uint16Array;
    const triangles = index ? Math.ceil(array.length / 3) : Math.max(0, Math.ceil((array.length / 3 - 1) / 3));
    const length = triangles * 6, bytes = length * Type.BYTES_PER_ELEMENT;
    if (!Number.isSafeInteger(bytes) || bytes > maxBytes) fail('Wireframe edge history capacity exceeded');
    return {array, indexed: index !== null, version: index ? index.version : position.version, Type, length, bytes};
  }
  function buildEdges(plan) {
    const array = new plan.Type(plan.length);
    for (let offset = 0, triangle = 0; offset < array.length; offset += 6, triangle += 3) {
      const a = plan.indexed ? plan.array[triangle] : triangle;
      const b = plan.indexed ? plan.array[triangle + 1] : triangle + 1;
      const c = plan.indexed ? plan.array[triangle + 2] : triangle + 2;
      array.set([a, b, b, c, c, a], offset);
    }
    const attribute = new three.BufferAttribute(array, 1); attribute.version = plan.version;
    history.markPrivate(attribute); return attribute;
  }
  function acceptEdges(original, plan) {
    if (plan.cached) return plan.cached;
    const source = sourceRecord(original), bytes = edgeBytes - (source.edge?.array.byteLength ?? 0) + plan.bytes;
    if (bytes > maxBytes) fail('Wireframe edge history capacity exceeded');
    source.edge = buildEdges(plan); edgeBytes = bytes; return source.edge;
  }
  function wireframeGeometry(input, {accept = true} = {}) {
    const state = views.get(input), original = state?.original ?? input;
    const plan = state?.acceptedEdge ? null : edgePlan(original);
    // A queued generation can outlive public disposal. Its accepted edges are
    // sufficient; deriving them must not resurrect a source cache/listener.
    const owner = state ?? sourceRecord(original);
    const wire = owner.wire ??= {geometry: new three.BufferGeometry(), edge: null, preview: null};
    history.markPrivateGeometry(wire.geometry);
    // Compilation may preview layouts, but never establishes the source edge
    // version. First render still reads CPU edits made after compileAsync().
    let edge = state?.acceptedEdge ?? plan.cached;
    if (edge || accept) {
      edge ??= acceptEdges(original, plan); clearPreview(wire);
    } else {
      const previous = wire.preview;
      if (!previous || previous.plan.array !== plan.array || previous.plan.version !== plan.version ||
          previous.plan.length !== plan.length || previous.plan.Type !== plan.Type || previous.plan.indexed !== plan.indexed) {
        const bytes = previewBytes - (previous?.edge.array.byteLength ?? 0) + plan.bytes;
        if (bytes > maxBytes) fail('Wireframe preparation preview capacity exceeded');
        edge = buildEdges(plan); previewBytes = bytes; wire.preview = {plan, edge};
      } else edge = previous.edge;
    }
    const derived = wire.geometry;
    derived.attributes = input.attributes; derived.morphAttributes = input.morphAttributes;
    if (wire.edge !== edge) {
      let index = derived.index;
      // Stable-size updates reuse one private upload identity instead of
      // retaining another GPU index allocation on every procedural rebuild.
      if (!index || index.array.constructor !== edge.array.constructor || index.array.length !== edge.array.length) {
        if (index) history.retirePrivate(index);
        index = new three.BufferAttribute(edge.array, 1); history.markPrivate(index); derived.setIndex(index);
      } else { index.array = edge.array; index.count = edge.count; index.needsUpdate = true; }
      wire.edge = edge;
    }
    const range = input.drawRange;
    derived.setDrawRange(range.start * 2, range.count === Infinity ? Infinity : range.count * 2);
    return derived;
  }
  function makeState(shape) {
    const owners = new Map(), attributes = {};
    function view(entry) {
      const {owner, fields, array} = entry;
      let storage = owners.get(owner);
      if (!storage) {
        const empty = new array.constructor(0);
        storage = fields.interleaved ? privateInterleavedBuffer(three, empty, fields.stride)
          : new three.BufferAttribute(empty, fields.itemSize, fields.normalized);
        if (fields.isInstancedInterleavedBuffer) storage.isInstancedInterleavedBuffer = true;
        if (fields.meshPerAttribute !== undefined) storage.meshPerAttribute = fields.meshPerAttribute;
        history.markPrivate(storage, owner); owners.set(owner, storage);
      }
      const attribute = fields.interleaved
        ? new three.InterleavedBufferAttribute(storage, fields.itemSize, fields.offset, fields.normalized) : storage;
      attribute.isFloat16BufferAttribute = fields.isFloat16BufferAttribute;
      attribute.isInstancedBufferAttribute = fields.isInstancedBufferAttribute;
      if (fields.gpuType !== undefined) attribute.gpuType = fields.gpuType;
      return attribute;
    }
    for (const [name, entry] of shape.attributes) attributes[name] = view(entry);
    const index = shape.index ? view(shape.index) : null;
    const geometry = Object.create(shape.source, Object.fromEntries(Object.entries({attributes, index, _listeners: {},
      morphAttributes: {}, groups: [], drawRange: {start: 0, count: Infinity}, isInstancedBufferGeometry: shape.instanced,
      instanceCount: shape.instanceCount,
      addEventListener: three.EventDispatcher.prototype.addEventListener,
      removeEventListener: three.EventDispatcher.prototype.removeEventListener,
      dispatchEvent: three.EventDispatcher.prototype.dispatchEvent,
    }).map(([key, value]) => [key, {value, writable: true, configurable: true, enumerable: true}])));
    // Layout reuse needs identities and scalar descriptors, not a retained
    // alias to every array the source has since replaced or released.
    const layout = entry => ({source: entry.source, owner: entry.owner, key: entry.key, array: {constructor: entry.array.constructor}});
    const signature = {instanced: shape.instanced, attributes: shape.attributes.map(([name, entry]) => [name, layout(entry)]),
      index: shape.index ? layout(shape.index) : null};
    const state = {view: geometry, attributes, index, owners, shape: signature, refs: 0, retired: false, closed: false,
      original: shape.source, acceptedEdge: null, wire: null};
    linkDracoOcclusion(geometry, shape.source);
    views.set(geometry, state); states.add(state); return state;
  }
  function captureVertex(owner, callbacks, accepted) {
    // A later attribute's callback can change the version or replace the
    // resident image in a nested render before another geometry uses it.
    if (accepted.has(owner) && history.isCurrent(owner) &&
        history.imageRevision(owner, accepted.get(owner)) !== undefined) return false;
    // An earlier onUpload can install a new instanceColor, including its
    // own release callback. Guard the function selected at projection time.
    const callback = data(owner, 'onUploadCallback');
    const prototype = data(owner, 'isInterleavedBuffer') ? three.InterleavedBuffer.prototype : three.BufferAttribute.prototype;
    if (typeof callback === 'function' && callback !== prototype.onUploadCallback) callbacks.set(owner, callback);
    let invoked = false;
    const image = callbacks.has(owner)
      ? history.upload(owner, () => {}, () => {
        invoked = true;
        notifyWebGLAttributeUpload(owner, owner.array);
      }).array
      : history.capture(owner);
    accepted.set(owner, image);
    return invoked;
  }
  function captureVertices(shape, accepted, live, remaining) {
    // WebGLObjects visits each geometry once. Different geometries can
    // share a buffer, and the final upload feeds all their draws.
    if (shape.verticesCaptured) return false;
    shape.verticesCaptured = true;
    sourceRecord(shape.source);
    let invoked = false;
    if (!live) {
      for (const [, {owner}] of shape.attributes)
        if (captureVertex(owner, shape.vertexUploads, accepted)) invoked = true;
      return invoked;
    }
    // WebGLGeometries.update takes the attribute dictionary once but reads
    // each slot when visited. A callback can replace the very next stream.
    const slots = data(shape.source, 'attributes'), before = shape.attributes.length;
    if (!slots || typeof slots !== 'object') fail('Expected ordinary geometry attributes at upload');
    let count = 0;
    for (const name in slots) {
      if (!Object.hasOwn(slots, name)) fail('Expected own geometry attributes at upload');
      const current = data(slots, name), previous = shape.attributes[count];
      let entry = previous?.[1];
      if (previous?.[0] !== name || current !== entry.source ||
          entry.fields.interleaved && data(current, 'data') !== entry.owner) {
        if ((count + 1 - before) * 16 > remaining) fail('Pending geometry selector capacity exceeded');
        entry = attribute(current, shape.vertexUploads, true);
        shape.attributes[count] = [name, entry];
        shape.all[count] = entry;
        shape.verticesChanged = true;
      }
      if (captureVertex(entry.owner, shape.vertexUploads, accepted)) invoked = true;
      count++;
    }
    if (count !== before) {
      shape.values += (count - before) * 16;
      shape.attributes.length = count;
      shape.verticesChanged = true;
    }
    if (shape.verticesChanged) finishSlots(shape);
    return invoked;
  }
  function capture(shape, accepted) {
    const source = sourceRecord(shape.source), edge = shape.edgePlan ? acceptEdges(shape.source, shape.edgePlan) : null;
    if (!source.state || !matches(source.state.shape, shape)) {
      retire(source.state); source.state = makeState(shape);
    }
    const state = source.state, arrays = new Map(); state.refs++;
    history.markPrivateGeometry(state.view);
    for (const entry of shape.all) arrays.set(entry.owner, {array: accepted.get(entry.owner), count: entry.count});
    const morph = shape.morphSelected && shape.morphBytes ? threeMorphTargets(three, shape.source) : null;
    let released = false;
    return {view: state.view, morphAtlas: morph?.texture,
      install() {
        if (released || state.closed) fail('Queued geometry was released before submission');
        // Private pose attributes still own the original WebGL upload
        // history. A PMREM capture must not reread unmarked CPU edits.
        if (shape.deformed && history.device && !state.retired && !state.releaseInputs)
          state.releaseInputs = retainWebGLGeometryAttributes(history.device,
            [...state.owners.keys(), ...shape.morphEntries.map(entry => entry.owner)]);
        state.view.attributes = state.attributes; state.view.index = state.index;
        state.view.morphAttributes = morph ? atlasAttributes(shape, morph) : {};
        state.view.morphTargetsRelative = shape.morphTargetsRelative;
        bindThreeMorphTargets(three, state.view, morph);
        state.view.groups = shape.groups; state.view.drawRange = shape.drawRange; state.view.instanceCount = shape.instanceCount;
        state.view.isInstancedBufferGeometry = shape.instanced;
        state.acceptedEdge = edge;
        for (const [owner, {array, count}] of arrays) {
          const view = state.owners.get(owner); view.count = count;
          if (array && view.array !== array) { view.array = array; view.needsUpdate = true; }
        }
      },
      safe(capturedVertices) {
        const guarded = capturedVertices ? (shape.index ? [shape.index] : []) : shape.all;
        return [...guarded, ...shape.morphEntries].every(({owner, fields}) => data(owner, 'onUploadCallback') ===
          (shape.vertexUploads?.get(owner) ?? (fields.interleaved ? three.InterleavedBuffer.prototype : three.BufferAttribute.prototype).onUploadCallback)) &&
          shape.morphEntries.every(({source, fields}) => {
            const prototype = fields.interleaved ? three.InterleavedBufferAttribute.prototype :
              fields.isFloat16BufferAttribute ? three.Float16BufferAttribute.prototype : three.BufferAttribute.prototype;
            return ['getX', 'getY', 'getZ', 'getW'].every(key => data(source, key) === prototype[key]);
          });
      },
      release() {
        if (released) return;
        released = true; state.refs--;
        if (state.retired) retire(state);
        // Encoded draws can outlive the packet. Offer their storage to the
        // live owner only after submit, unless another capture intervened.
        else if (!state.refs) history.deferPrivateRelease(() => {
          if (!state.closed && !state.refs) history.markPrivateGeometry(state.view, state.owners);
        });
      },
    };
  }
  return {inspect, validate, capture, captureVertex, captureVertices, selectIndex, drawRange, groupInputs, groupRange, edgePlan, wireframeGeometry,
    live(source, previous) {
      const state = sources.get(source)?.state;
      if (!state || state.closed) return source;
      // Adjacent rigid draws may share the live mirror. A fresh call still
      // checks ownership and every selector, including drawRange replacement.
      // The caller never carries this hint across a frame or queued capture.
      if (previous === state.view && state.acceptedEdge === null &&
          previous.attributes === source.attributes && previous.index === source.index &&
          previous.groups === source.groups && previous.drawRange === source.drawRange &&
          previous.morphAttributes === source.morphAttributes && previous.morphTargetsRelative === source.morphTargetsRelative &&
          previous.instanceCount === source.instanceCount && previous.isInstancedBufferGeometry === (source.isInstancedBufferGeometry === true))
        return previous;
      if (!dataOnly(source)) return source;
      // Keep the prepared geometry identity when a callback-bearing draw moves
      // back to original live attributes. Upload history supplies the same raw
      // versions, and callbacks still receive the original public geometry.
      for (const key of ['attributes', 'index', 'morphAttributes', 'morphTargetsRelative', 'groups', 'drawRange', 'instanceCount']) state.view[key] = source[key];
      linkThreeMorphTargets(three, state.view, source);
      state.view.isInstancedBufferGeometry = source.isInstancedBufferGeometry === true;
      state.acceptedEdge = null;
      return state.view;
    },
    dispose() {
      for (const [source, state] of sources) { source.removeEventListener('dispose', state.dispose); retireWire(state); }
      sources.clear(); edgeBytes = 0; for (const state of states) retire(state, true);
    },
  };
}
