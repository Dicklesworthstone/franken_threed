/** Mutable CPU-authored BufferGeometry residency for the explicit GPU renderer.
 *
 * Float32 position/normal/tangent/uv/RGB(A) streams and Uint8/Uint16/Uint32 indices are
 * borrowed from ordinary Three.js BufferGeometry objects. Interleaved attributes
 * share one upload history, GPU allocation and vertex slot. Float32 streams are
 * uploaded byte-for-byte. Other element types (8/16/32-bit integers, normalized
 * or not, and Float16BufferAttribute halves) use the GL ES 3.0 float-attribute
 * conversion at upload: unsigned c/(2^n-1), signed max(c/(2^(n-1)-1), -1),
 * non-normalized integers as their value, halves decoded exactly; each stays
 * one f32 per element, so strides/offsets and upload ranges keep element units.
 * The converted shadow is the GPU-visible history; no source array is replaced.
 * Byte indices widen into uint32 storage. WebGL's fixed restart value 255 maps
 * to 0xffffffff; native WebGPU keeps 255 as a vertex, matching its source upload.
 * Native WebGPU triangle programs also widen Uint16 indices, mapping 65535
 * to 0xffffffff in the resident copy.
 *
 * update() observes the pinned WebGLAttributes upload contract, NOT arbitrary
 * CPU edits: first use accepts all bytes without clearing ranges. Private
 * streams may omit writes matching their initial zero contents. Later uploads
 * require a larger version, coalesce ranges exactly as r186, clear ranges before
 * onUpload, and acknowledge the version AFTER the callback. Four-byte padding
 * comes from the last GPU-visible shadow. A callback may throw after writes;
 * those writes stay visible and the version stays unacknowledged, as upstream.
 * Native WebGPU callers pass sourceAttributeCallbacks:false (program geometry
 * selects it from attributeTypes): r186's native backend never reads that
 * WebGL-only property. Live native updates honor DynamicDrawUsage and copy
 * each requested range in order, without merging gaps or extending zero counts.
 * An immutable source capture already owns its separate range history.
 * Separate normalized byte and short vectors in those captures use r186's
 * native vertex conversion and four-byte padded stride.
 * Native Float16BufferAttribute vec2/vec4 inputs retain the pinned uploader's
 * promoted Uint32 bytes and float16 vertex formats, with the promoted stride.
 * They bypass the WebGL half-to-Float32 conversion above.
 *
 * Explicit API, not a WebGLRenderer replacement or arbitrary-object optimizer.
 * Geometry shape/range validation errors are recoverable. Native errors/loss are
 * terminal. Submit every draw using a version BEFORE the next update(); recording
 * without submission does not capture GPU buffer contents. whenIdle() drains
 * uploads and errors; it does not imply that external draws were submitted.
 *
 * maxBytes bounds GPU allocations and, separately, byte-for-byte CPU shadows.
 * maxAttributes bounds retained source identities (including replaced ones).
 * Geometry.dispose() releases residency but permits update() to recreate it;
 * handle.dispose() permanently closes this adapter, never the source or device.
 * maxInitialBytes and update({maxAdditionalBytes}) let an owner enforce an
 * aggregate allocation budget. They cap additions before any writes/callbacks;
 * same-storage uploads need no additional bytes. Per-handle bounds still apply.
 *
 * Published Float32 StorageBufferAttribute streams borrow compute's allocation
 * directly, including padded vec3 positions/normals and instance matrices/RGB.
 * Compute/precompile is their upload boundary; geometry never uploads them.
 * Borrowed bytes are charged by compute, not duplicated in geometry/shadow
 * budgets. Provide conservative source bounds or disable frustum culling for
 * GPU-authored motion: no CPU readback is performed to recompute bounds.
 */
import {isComputeAttribute, computeAttributeSnapshot} from './gpu_compute_attributes.mjs';
import {subscribeGpuDeviceLoss, waitForGpuWork} from './gpu_device_loss.mjs';

export class BufferGeometryGpuError extends Error {
  constructor(code, message) { super(`${code}: ${message}`); this.name = 'BufferGeometryGpuError'; this.code = code; }
}
const fail = (code, message) => { throw new BufferGeometryGpuError('GEOMETRY_GPU_' + code, message); };
const states = new WeakMap(), instanceStates = new WeakMap();
const accounts = new WeakMap();
// Geometry views whose attribute objects, arrays, ranges and layout never change
// after creation, such as captured bundle generations. Once a residency has
// accepted one, a later update has nothing left to read, upload or validate.
const immutableSources = new WeakMap();
export function declareImmutableGeometrySource(geometry, generations) {
  immutableSources.set(geometry, generations);
  return geometry;
}

// Scene roots and passes can share the same captured vertices and indices.
// Each scene reserves its full byte budget, including room to split on write.
// Only the final owner may reuse or destroy the original GPU allocation.
const initialUploads = new WeakMap();
function leaveInitialUpload(record) {
  const image = record.initial;
  if (!image) return true;
  record.initial = null;
  return dropInitialUpload(image);
}
function dropInitialUpload(image) {
  if (--image.users) return false;
  initialUploads.delete(image.array);
  return true;
}

// The old pass can retire between synchronous capture and preparation of its
// replacement. Hold just the accepted immutable images across that gap. The
// receiving scene still checks the conversion and reserves its own budget.
export function retainGeometryUploads(device, leases) {
  const images = new Set();
  for (const {geometry} of leases) {
    for (const {array} of immutableSources.get(geometry) ?? []) {
      const image = initialUploads.get(array);
      if (image && image.device === device) images.add(image);
    }
  }
  if (!images.size) return null;
  for (const image of images) image.users++;
  return () => {
    for (const image of images) if (dropInitialUpload(image)) image.buffer.destroy();
    images.clear();
  };
}

// Two native layouts (usually depth and color) can select exactly the same
// private Float32Array generation. Keep both charged buffers. The first user
// to leave a pair takes the spare, so the remaining view never changes.
const residentImages = new WeakMap();
function leaveImage(record) {
  const image = record.image;
  if (!image) return;
  record.image = null;
  if (!image.spare) {
    residentImages.delete(image.array);
    return;
  }
  const spare = image.spare;
  image.spare = null;
  record.buffer = spare.buffer;
  record.shadow = spare.shadow;
  return spare.ready;
}

// Compare Int32 views of float data so signed zero and NaN payloads survive.
// Both immutable capture and physical upload use this exact byte test.
export function firstChangedWord(previous, next, start, end) {
  while (start + 8 <= end && ((next[start] ^ previous[start]) | (next[start + 1] ^ previous[start + 1]) |
    (next[start + 2] ^ previous[start + 2]) | (next[start + 3] ^ previous[start + 3]) |
    (next[start + 4] ^ previous[start + 4]) | (next[start + 5] ^ previous[start + 5]) |
    (next[start + 6] ^ previous[start + 6]) | (next[start + 7] ^ previous[start + 7])) === 0) start += 8;
  while (start < end && next[start] === previous[start]) start++;
  return start;
}
/** A ledger an owner (a source scene) shares with the residencies it creates.
 * Each residency charges every change of its bufferBytes and raises failed
 * once when it stops, so the owner can read the sum of its residencies' bytes
 * and learn that one failed without visiting them. holds() tells the owner
 * whether a handle reports here. */
export function createGpuResidencyAccount() {
  const handles = new WeakMap();
  let bytes = 0, failed = false;
  const account = Object.freeze({
    get bytes() { return bytes; },
    get failed() { return failed; },
    holds: handle => handles.has(handle),
    canReplay: handle => handles.get(handle)?.() ?? false,
  });
  accounts.set(account, {
    adopt(handle, canReplay) { handles.set(handle, canReplay); },
    charge(delta) { bytes += delta; },
    fail() { failed = true; },
  });
  return account;
}
// Separate WebGL scene bridges cannot reconstruct one another's uploaded
// bytes. PMREM's detached scene capture claims original attributes, while its
// private copies use the existing GPU owner normally.
const webglAttributeHistories = new WeakMap();
function webglHistory(device, attribute) {
  let attributes = webglAttributeHistories.get(device);
  if (!attributes) webglAttributeHistories.set(device, attributes = new WeakMap());
  let history = attributes.get(attribute);
  if (!history) attributes.set(attribute, history = {residents: 0, snapshot: null});
  return history;
}
export function claimWebGLGeometrySnapshot(device, attribute, owner) {
  const history = webglHistory(device, attribute);
  if (history.residents || history.snapshot && history.snapshot !== owner)
    fail('HISTORY', 'PMREM scene inputs already have a separate WebGL geometry owner');
  history.snapshot = owner;
  return () => { if (history.snapshot === owner) history.snapshot = null; };
}
/** Detached WebGL deformation inputs also own the source upload history even
 * though their GPU buffers contain decoded/copied values. Admit the complete
 * input set before retaining any owner; interleaved views share one lease. */
export function retainWebGLGeometryAttributes(device, attributes) {
  const histories = [...new Set(Array.from(attributes, ownerOf))].map(attribute => webglHistory(device, attribute));
  if (histories.some(history => history.snapshot))
    fail('HISTORY', 'PMREM-captured attributes require disposal before moving to a separate WebGL deformation owner');
  for (const history of histories) history.residents++;
  let released = false;
  return () => {
    if (released) return;
    released = true;
    for (const history of histories) history.residents--;
  };
}
const FIELDS = Object.freeze({position: [0, 3], normal: [1, 3], tangent: [2, 4], uv: [3, 2], color: [4, 0], uv1: [10, 2], uv2: [11, 2], uv3: [12, 2]});
const fixedInputs = Object.keys(FIELDS).map(name => Object.freeze({name}));
export const isFixedGeometryInput = name => Object.hasOwn(FIELDS, name);
export function fixedGeometryInputs(attributes) {
  return fixedInputs.filter(input => Object.hasOwn(attributes, input.name));
}
const align4 = n => Math.ceil(n / 4) * 4;
function integer(n, min, max, name) {
  if (!Number.isSafeInteger(n) || n < min || n > max) fail('SHAPE', `Invalid ${name}`);
  return n;
}
function storage(array) {
  if (!ArrayBuffer.isView(array) || array instanceof DataView ||
      !(array.buffer instanceof ArrayBuffer) || array.buffer.resizable) fail('STORAGE', 'Expected a fixed, unshared typed array');
  try { new Uint8Array(array.buffer, 0, 0); } catch { fail('STORAGE', 'Detached attribute storage'); }
}
function ownerOf(attribute) { return attribute.isInterleavedBufferAttribute ? attribute.data : attribute; }
// An onUpload callback can release storage by transferring the backing
// buffer. The public view stays in place. An attached empty view is still
// real storage and must pass the ordinary shape checks.
export function liveUploadArray(array) {
  if (ArrayBuffer.isView(array) && !(array instanceof DataView) && array.length === 0) {
    const buffer = array.buffer;
    if (buffer.detached === true) return null;
    if (buffer.detached === undefined) {
      try { new Uint8Array(buffer, 0, 0); } catch { return null; }
    }
  }
  return array;
}
// r186 keeps an uploaded buffer until the version changes. Remember only
// the shape here. The renderer still has to own the accepted bytes.
const RELEASED = new WeakMap();
function acknowledgeUpload(owner, array, notify) {
  // The callback can detach the array and advance the public version.
  // Keep the uploaded shape, but acknowledge only a successful return.
  const length = array.length, byteLength = array.byteLength, witness = new array.constructor(0);
  if (notify) owner.onUploadCallback();
  const version = owner.version;
  RELEASED.set(owner, {version, length, byteLength, witness});
  return version;
}
export function notifyWebGLAttributeUpload(owner, array) {
  acknowledgeUpload(owner, array, true);
}
function sourceArray(owner) {
  const array = liveUploadArray(owner?.array);
  if (array != null) { storage(array); return {array, kind: array, length: array.length, byteLength: array.byteLength, elementType: array.constructor}; }
  const r = RELEASED.get(owner);
  if (!r || !Number.isSafeInteger(owner?.version) || owner.version > r.version)
    fail('STORAGE', 'Attribute array was released before its pending upload');
  return {array: null, kind: r.witness, length: r.length, byteLength: r.byteLength, elementType: r.witness.constructor};
}
const INTEGER_TYPES = [[Int8Array, 127], [Uint8Array, 255], [Uint8ClampedArray, 255], [Int16Array, 32767], [Uint16Array, 65535],
  [Int32Array, 2147483647], [Uint32Array, 4294967295]];
function nativeNormalizedVector(source, itemSize) {
  const type = source.elementType, bytes = type.BYTES_PER_ELEMENT;
  if (![Int8Array, Uint8Array, Int16Array, Uint16Array].includes(type) ||
      itemSize < 2 || itemSize > 4 || source.length % itemSize) return null;
  // WebGPUAttributeUtils pads each separate vector before vertex fetch. The
  // original component count also matters when two formats both pad to x4.
  const arrayStride = align4(bytes * itemSize);
  const prefix = type === Int8Array || type === Int16Array ? 'snorm' : 'unorm';
  const format = `${prefix}${8 * bytes}x${arrayStride / bytes}`;
  return {key: `${format}/${itemSize}`, format, arrayStride, byteLength: source.length / itemSize * arrayStride};
}
function residentBytes(source, conversion) {
  return conversion?.byteLength ?? (conversion ? source.length * 4 : source.byteLength);
}
/** Element -> f32 conversion for one source storage, or null for exact Float32 bytes. */
function conversionOf(array, normalized, half) {
  if (half) {
    if (!(array instanceof Uint16Array)) fail('FORMAT', 'Float16 attributes require Uint16Array storage');
    return {key: 'half', element: halfToFloat};
  }
  if (array instanceof Float32Array) return null;
  // Native Float16Array (r186 uploads it as HALF_FLOAT): elements read as exact numbers.
  if (typeof Float16Array === 'function' && array instanceof Float16Array) return {key: 'Float16Array', element: v => v};
  const type = INTEGER_TYPES.find(([C]) => array instanceof C);
  if (!type) fail('FORMAT', 'Vertex streams require Float32, Float16 or 8/16/32-bit integer storage');
  const [C, max] = type, signed = C === Int8Array || C === Int16Array || C === Int32Array;
  // GL ES 3.0 2.1.6: signed normalized uses max(c / (2^(b-1) - 1), -1).
  const element = !normalized ? (v => v) : signed ? (v => Math.max(v / max, -1)) : (v => v / max);
  return {key: C.name + (normalized ? '/norm' : ''), element};
}
/** r186 IntType (constants.js): attributes with this gpuType bind with
 * vertexAttribIPointer, so integer shader inputs read exact integers. */
const INT_TYPE = 1013;
const DYNAMIC_DRAW_USAGE = 35048;
/** Element -> 32-bit integer for an integer program input. GL's IPointer
 * sign- or zero-extends the source element to 32 bits and the shader reads
 * those bits as int or uint; Int32Array/Uint32Array stores do the same. */
function integerConversionOf(array, scalar) {
  const type = INTEGER_TYPES.find(([C]) => array instanceof C);
  if (!type || type[0] === Uint8ClampedArray) fail('FORMAT', 'Integer attributes require 8/16/32-bit integer storage');
  return {key: `int:${type[0].name}:${scalar}`, element: v => v, integer: scalar === 'uint' ? Uint32Array : Int32Array};
}
function indexProfile(array, attributeTypes = 'webgl', topology) {
  if (array instanceof Uint8Array) return {format: 'uint32', bytes: 4,
    conversion: {key: `index:Uint8Array:${attributeTypes}`, integer: Uint32Array,
      // WebGL2 enables fixed-index restart for every indexed topology. The
      // pinned WebGPU uploader widens bytes without interpreting 255 as restart.
      element: attributeTypes === 'webgpu' ? v => v : v => v === 255 ? 0xffffffff : v}};
  // r186 WebGPUAttributeUtils expands Uint16 indices and maps the fixed
  // restart token. On Metal the index width can change the interpolation
  // and derivatives of triangle fragments even with identical source WGSL.
  if (array instanceof Uint16Array && attributeTypes === 'webgpu' && topology === 'triangles')
    return {format: 'uint32', bytes: 4, conversion: {
      key: 'index:Uint16Array:webgpu', integer: Uint32Array, element: v => v === 0xffff ? 0xffffffff : v,
    }};
  if (array instanceof Uint16Array) return {format: 'uint16', bytes: 2, conversion: null};
  if (array instanceof Uint32Array) return {format: 'uint32', bytes: 4, conversion: null};
  fail('FORMAT', 'Indices require Uint8Array, Uint16Array or Uint32Array');
}
const halfView = new DataView(new ArrayBuffer(4));
function halfToFloat(h) {
  const sign = h & 0x8000 ? -1 : 1, exponent = (h >> 10) & 31, mantissa = h & 1023;
  if (exponent === 0) return sign * mantissa * 2 ** -24;
  if (exponent === 31) return mantissa ? NaN : sign * Infinity;
  halfView.setUint32(0, ((h & 0x8000) << 16) | ((exponent + 112) << 23) | (mantissa << 13));
  return halfView.getFloat32(0);
}
function describe(geometry, device) {
  if (geometry?.isInstancedBufferGeometry || Object.values(geometry?.morphAttributes ?? {}).some(a => a.length))
    fail('SHAPE', 'Instancing and morph deformation require their existing GPU paths');
  const attributes = geometry?.attributes;
  if (!attributes || !attributes.position) fail('SHAPE', 'Geometry requires a position attribute');
  const owners = new Map();
  const vertexCount = integer(attributes.position.count, 0, 0xffffffff, 'vertex count');
  // Source insertion order is retained for upload callbacks, not shader slots.
  for (const name of Object.keys(attributes)) {
    if (!isFixedGeometryInput(name)) fail('SHAPE', `Unsupported geometry attribute: ${name}`);
    const attribute = attributes[name], owner = ownerOf(attribute), source = sourceArray(owner), array = source.array;
    if (attribute.isInstancedBufferAttribute || owner.isInstancedInterleavedBuffer) fail('SHAPE', 'Instance streams require the instancing path');
    const conversion = conversionOf(source.kind, attribute.normalized === true, attribute.isFloat16BufferAttribute === true);
    const [location, width] = FIELDS[name];
    const borrowed = isComputeAttribute(owner) ? computeAttributeSnapshot(device, owner) : null;
    // WGSL vec3 arrays have a four-component stride. The ordinary vertex
    // shaders still consume xyz, without binding their padding as a fourth lane.
    const itemSize = integer(borrowed && width === 3 && attribute.itemSize === 4 ? 3 : attribute.itemSize, 2, 4, 'item size');
    if (width ? itemSize !== width : itemSize !== 3 && itemSize !== 4) fail('SHAPE', `Invalid ${name} width`);
    const stride = borrowed ? borrowed.arrayStride / 4 : attribute.isInterleavedBufferAttribute ? integer(owner.stride, itemSize, 512, 'stride') : itemSize;
    const offset = attribute.isInterleavedBufferAttribute ? integer(attribute.offset, 0, stride - itemSize, 'attribute offset') : 0;
    const count = integer(attribute.count, vertexCount, 0xffffffff, 'attribute count');
    if (count * stride > source.length) fail('SHAPE', 'Attribute count exceeds storage');
    let entry = owners.get(owner);
    if (!entry) owners.set(owner, entry = {owner, array, source, stride, attributes: [], requiredBytes: 0, conversion, borrowed});
    if (entry.stride !== stride) fail('SHAPE', 'Shared attributes require one stride');
    if (entry.conversion?.key !== conversion?.key) fail('FORMAT', 'Attributes sharing interleaved storage require one conversion profile');
    entry.requiredBytes = Math.max(entry.requiredBytes, vertexCount ? ((vertexCount - 1) * stride + offset + itemSize) * 4 : 0);
    entry.attributes.push({shaderLocation: location, offset: offset * 4, format: 'float32x' + itemSize});
  }
  const index = geometry.index ?? null;
  let indexOwner = null, indexFormat = null, indexCount = 0;
  if (index) {
    if (index.isInterleavedBufferAttribute || index.itemSize !== 1 || index.normalized) fail('SHAPE', 'Expected scalar non-interleaved indices');
    indexOwner = index;
    const source = sourceArray(index);
    const borrowed = isComputeAttribute(index) ? computeAttributeSnapshot(device, index, {index: true}) : null;
    if (borrowed) {
      indexFormat = borrowed.indexFormat; indexCount = integer(index.count, 0, borrowed.count, 'index count');
      if (owners.has(index)) fail('SHAPE', 'Index and vertex source identities must be distinct');
      owners.set(index, {owner: index, array: source.array, source, stride: 0, attributes: [],
        requiredBytes: indexCount * 4, conversion: null, borrowed});
    } else {
      const profile = indexProfile(source.kind);
      indexFormat = profile.format;
      indexCount = integer(index.count, 0, source.length, 'index count');
      if (owners.has(index)) fail('SHAPE', 'Index and vertex source identities must be distinct');
      owners.set(index, {owner: index, array: source.array, source, stride: 0, attributes: [], requiredBytes: indexCount * profile.bytes, conversion: profile.conversion});
    }
  }
  const streams = [...owners.values()].filter(e => e.stride !== 0);
  // Stable layouts do not depend on object ids, buffer generations or insertion
  // order of source properties. Canonicalize only binding slots, not callbacks.
  streams.sort((a, b) => Math.min(...a.attributes.map(x => x.shaderLocation)) - Math.min(...b.attributes.map(x => x.shaderLocation)));
  const layouts = streams.map(e => Object.freeze({arrayStride: e.stride * 4, stepMode: 'vertex',
    attributes: Object.freeze(e.attributes.sort((a,b) => a.shaderLocation-b.shaderLocation).map(Object.freeze))}));
  const channels = Object.freeze({normal: !!attributes.normal, tangent: !!attributes.tangent,
    uv: !!attributes.uv, colorSize: attributes.color?.itemSize ?? 0,
    ...Object.fromEntries(['uv1', 'uv2', 'uv3'].filter(name => attributes[name]).map(name => [name, true]))});
  return {owners, streams, layouts: Object.freeze(layouts), signature: JSON.stringify(layouts), channels,
    vertexCount, indexOwner, indexFormat, indexCount};
}
function range(geometry, extent, draw, previous) {
  const source = geometry.drawRange ?? {start: 0, count: Infinity};
  const start = integer(source.start, 0, Number.MAX_SAFE_INTEGER, 'draw-range start');
  const length = source.count;
  const count = length === Infinity ? Infinity : integer(length, 0, Number.MAX_SAFE_INTEGER, 'draw-range count');
  if (!draw && !previous) return; // Residency admission only validates the range.
  const first = Math.min(start, extent), remaining = Math.min(count, extent - first);
  // A range starting exactly at the end still dispatches in WebGL. Keep
  // that distinction before clamping both cases to the same safe GPU range.
  const pastEnd = start > extent;
  const same = previous && Object.is(previous.drawRange.first, first) && Object.is(previous.drawRange.count, remaining);
  if (!draw && same && previous.drawRangePastEnd === pastEnd) return previous;
  draw ??= {...previous};
  draw.drawRange = same ? previous.drawRange : Object.freeze({first, count: remaining});
  draw.drawRangePastEnd = pastEnd;
  return draw;
}
function checkRanges(owner, length, sourceAttributeCallbacks) {
  const ranges = owner.updateRanges;
  if (!Array.isArray(ranges) || typeof owner.clearUpdateRanges !== 'function' ||
      sourceAttributeCallbacks && typeof owner.onUploadCallback !== 'function') {
    fail('SHAPE', 'Expected BufferAttribute upload methods and ranges');
  }
  for (let i = 0, n = ranges.length; i < n; i++) {
    const r = ranges[i];
    integer(r?.start, 0, length, 'range start');
    integer(r?.count, 0, length - r.start, 'range count');
  }
}
// r186 WebGPUAttributeUtils pads separate sub-word vectors to four-byte
// strides. A subsequent range selects every component of each touched vertex.
// Unnormalized byte/short integers are promoted before the padding decision.
export function nativePaddedItemSize(attribute, array) {
  if (array.BYTES_PER_ELEMENT >= 4 || attribute.isInterleavedBufferAttribute || attribute.isInterleavedBuffer) return 0;
  const size = attribute.itemSize;
  if (!(size > 1) || size * array.BYTES_PER_ELEMENT % 4 === 0) return 0;
  const half = typeof Float16Array === 'function' && array.constructor === Float16Array;
  return half || attribute.normalized === true &&
    [Int8Array, Uint8Array, Int16Array, Uint16Array].includes(array.constructor) ? size : 0;
}
// Deliberately the pinned source's +1, not an idealized half-open-range merge.
function mergeRanges(ranges) {
  ranges.sort((a,b) => a.start-b.start);
  let mergeIndex = 0;
  for (let i=1; i<ranges.length; i++) {
    const previous = ranges[mergeIndex], current = ranges[i];
    if (current.start <= previous.start + previous.count + 1) {
      previous.count = Math.max(previous.count, current.start + current.count - previous.start);
    } else ranges[++mergeIndex] = current;
  }
  ranges.length = mergeIndex + 1;
}

// Shadow, color and spatial queries can consume the same residency many
// times. Keep only its last frozen draw. Each update publishes a new key,
// but an onUpload callback can see writes before publication (even on throw).
const drawSnapshots = new WeakMap();
/** Internal renderer handshake; ordinary deformers return null. No public shape
 * duck-typing admits fake buffers or a foreign device into the mutable path. */
export function bufferGeometrySnapshot(handle, device) {
  const state = states.get(handle);
  if (!state) return null;
  if (state.device !== device) fail('DEVICE', 'Geometry belongs to a different device');
  state.live();
  const snapshot = state.current();
  if (!snapshot) fail('RELEASED', 'Call geometry.update() after releasing residency');
  snapshot.assertCurrent?.();
  const previous = drawSnapshots.get(snapshot);
  const unchanged = previous && previous.primaryRevision === snapshot.primaryRevision &&
    previous.indexRevision === snapshot.indexRevision;
  // Snapshot the revisions before reading a potentially effectful drawRange.
  const draw = unchanged ? null : {...snapshot, source: state.geometry};
  const result = range(state.geometry, snapshot.indexBuffer ? snapshot.indexCount : snapshot.vertexCount, draw, previous);
  if (result === previous) return previous;
  drawSnapshots.set(snapshot, result);
  return Object.freeze(result);
}

// A bit per referenced vertex and one box per 32 vertices. The boxes are
// conservative bounds only. A rotated model still touches the plane at an
// actual vertex. No view into mutable residency leaves the uploader.
function rigidBounds(p,offset,stride,count,index,upX,upY,upZ,previous){
  let b=previous;
  if(!b){
    const bits=new Uint32Array(Math.ceil(count/32)), boxes=new Float32Array(6*bits.length);
    if(index){
      for(let i=0;i<index.length;i++){
        const v=index[i];
        if(v>=count)return null;
        bits[v>>>5]|=1<<(v&31);
      }
    }else{
      bits.fill(0xffffffff);
      if(count%32)bits[bits.length-1]=(1<<(count%32))-1;
    }
    let l=Infinity,d=Infinity,n=Infinity,r=-Infinity,u=-Infinity,f=-Infinity;
    for(let i=0;i<bits.length;i++){
      if(!bits[i])continue;
      let x0=Infinity,y0=Infinity,z0=Infinity,x1=-Infinity,y1=-Infinity,z1=-Infinity;
      for(let mask=bits[i];mask;mask&=mask-1){
        const j=offset+stride*(32*i+31-Math.clz32(mask&-mask));
        x0=Math.min(x0,p[j]);x1=Math.max(x1,p[j]);
        y0=Math.min(y0,p[j+1]);y1=Math.max(y1,p[j+1]);
        z0=Math.min(z0,p[j+2]);z1=Math.max(z1,p[j+2]);
      }
      const k=6*i;
      boxes[k]=x0;boxes[k+1]=x1;boxes[k+2]=y0;boxes[k+3]=y1;boxes[k+4]=z0;boxes[k+5]=z1;
      l=Math.min(l,x0);r=Math.max(r,x1);
      d=Math.min(d,y0);u=Math.max(u,y1);
      n=Math.min(n,z0);f=Math.max(f,z1);
    }
    if(!Number.isFinite(r-l+u-d+f-n))return null;
    b={bits,boxes,x:(l+r)*.5,y:(u+d)*.5,z:(n+f)*.5,dx:(r-l)*.5,dy:(u-d)*.5,dz:(f-n)*.5};
  }
  const {bits,boxes}=b;
  const xs=upX<0?1:0,ys=upY<0?3:2,zs=upZ<0?5:4;
  let bottom=Infinity,top=-Infinity;
  for(let i=0;i<bits.length;i++){
    if(!bits[i])continue;
    const k=6*i;
    if(upX*boxes[k+xs]+upY*boxes[k+ys]+upZ*boxes[k+zs]>=bottom &&
       upX*boxes[k+(xs^1)]+upY*boxes[k+(ys^1)]+upZ*boxes[k+(zs^1)]<=top)continue;
    for(let mask=bits[i];mask;mask&=mask-1){
      const j=offset+stride*(32*i+31-Math.clz32(mask&-mask));
      const height=upX*p[j]+upY*p[j+1]+upZ*p[j+2];
      bottom=Math.min(bottom,height);top=Math.max(top,height);
    }
  }
  return {...b,upX,upY,upZ,bottom,top};
}

// Keep the GPU's original instance indices. Only blocks at the ends
// need inspection, and a camera change never invalidates their local boxes.
const INSTANCE_BLOCK = 128;
const BLOCK_BYTES = 6*Float64Array.BYTES_PER_ELEMENT + Uint8Array.BYTES_PER_ELEMENT;
function matrixWordIndex(index, base) {
  const row = Math.floor(index / 16), lane = index & 15;
  return lane < 12 ? row * 12 + lane : base + row * 4 + lane - 12;
}

function fitInstanceBlock(m, first, end, box, bounds, k, split) {
  const {x,y,z,dx,dy,dz} = box;
  let l=Infinity, r=-Infinity, d=Infinity, u=-Infinity, n=Infinity, f=-Infinity;
  const stride=split ? 12 : 16, translations=split ? m.length*3/4 : 12;
  for (let row=first; row<end; row++) {
    const i=row*stride,t=translations+row*(split ? 4 : 16);
    if (m[i+3]!==0 || m[i+7]!==0 || m[i+11]!==0 || m[t+3]!==1) return false;
    const cx=m[i]*x+m[i+4]*y+m[i+8]*z+m[t];
    const cy=m[i+1]*x+m[i+5]*y+m[i+9]*z+m[t+1];
    const cz=m[i+2]*x+m[i+6]*y+m[i+10]*z+m[t+2];
    // Expand for f32 dot rounding even under severe cancellation.
    const ex=Math.abs(m[i])*dx+Math.abs(m[i+4])*dy+Math.abs(m[i+8])*dz+Math.abs(m[t])*1e-6;
    const ey=Math.abs(m[i+1])*dx+Math.abs(m[i+5])*dy+Math.abs(m[i+9])*dz+Math.abs(m[t+1])*1e-6;
    const ez=Math.abs(m[i+2])*dx+Math.abs(m[i+6])*dy+Math.abs(m[i+10])*dz+Math.abs(m[t+2])*1e-6;
    l=Math.min(l,cx-ex); r=Math.max(r,cx+ex);
    d=Math.min(d,cy-ey); u=Math.max(u,cy+ey);
    n=Math.min(n,cz-ez); f=Math.max(f,cz+ez);
  }
  if (!(Math.max(Math.abs(l),Math.abs(r),Math.abs(d),Math.abs(u),Math.abs(n),Math.abs(f))<1e24)) return false;
  bounds[k]=l; bounds[k+1]=r; bounds[k+2]=d; bounds[k+3]=u; bounds[k+4]=n; bounds[k+5]=f;
  return true;
}

// Test the actual staged clip_from_local against all six WebGPU planes.
// Bound dot-product error before combining rows, including reversed depth.
function outsideInstanceBlock(b,k,m,o,projectionError,receivers) {
  const x=Math.max(Math.abs(b[k]),Math.abs(b[k+1]));
  const y=Math.max(Math.abs(b[k+2]),Math.abs(b[k+3]));
  const z=Math.max(Math.abs(b[k+4]),Math.abs(b[k+5]));
  const w=Math.abs(m[o+3])*x+Math.abs(m[o+7])*y+Math.abs(m[o+11])*z+Math.abs(m[o+15]);
  let slack=0;
  for (let j=0;j<3;j++) {
    const a=m[o+j], c=m[o+j+4], d=m[o+j+8], t=m[o+j+12];
    const eps=projectionError*(1+x+y+z)+2e-6*(1+w+Math.abs(a)*x+Math.abs(c)*y+Math.abs(d)*z+Math.abs(t));
    slack+=eps;
    for (let s=-1;s<=1;s+=2) {
      const h=j===2 && s===1 ? 0 : 1;
      const px=h*m[o+3]+s*a, py=h*m[o+7]+s*c, pz=h*m[o+11]+s*d;
      if (px*b[k+(px>0?1:0)] + py*b[k+(py>0?3:2)] + pz*b[k+(pz>0?5:4)] + h*m[o+15]+s*t < -eps)
        return true;
    }
  }
  if(receivers && m[o+3]===0 && m[o+7]===0 && m[o+11]===0 && m[o+15]===1){
    for(let i=0;i<receivers.length;i+=3){
      const u=receivers[i],v=receivers[i+1];
      const px=u*m[o]+v*m[o+1],py=u*m[o+4]+v*m[o+5],pz=u*m[o+8]+v*m[o+9];
      const low=px*b[k+(px<0?1:0)]+py*b[k+(py<0?3:2)]+pz*b[k+(pz<0?5:4)]+u*m[o+12]+v*m[o+13];
      if(low>receivers[i+2]+slack)return true;
    }
  }
  return false;
}

function createResidency(device, geometry, {
  maxBytes = 64 * 1024 * 1024, maxInitialBytes = maxBytes, maxAttributes = 128, label = 'f3d-buffer-geometry',
  sourceAttributeCallbacks = true, instanceHistory = null, sceneOwnedBuffers = false, account = null,
} = {}, describeSource = describe, sourceRange = range, registry = states) {
  integer(maxBytes, 1, Number.MAX_SAFE_INTEGER, 'byte budget');
  const ledger = account === null ? null : accounts.get(account);
  if (ledger === undefined) fail('OPTIONS', 'Expected a residency account from createGpuResidencyAccount');
  integer(maxInitialBytes, 0, maxBytes, 'initial allocation budget');
  integer(maxAttributes, 1, 65536, 'attribute budget');
  if (typeof sourceAttributeCallbacks !== 'boolean') fail('OPTIONS', 'Expected a boolean source attribute callback profile');
  if (typeof label !== 'string' || !device?.limits || typeof device.createBuffer !== 'function' ||
      typeof device.queue?.writeBuffer !== 'function' || typeof device.queue.onSubmittedWorkDone !== 'function' ||
      typeof device.pushErrorScope !== 'function' || typeof device.popErrorScope !== 'function' || typeof device.lost?.then !== 'function') {
    fail('DEVICE', 'Lend a live WebGPU device');
  }
  const maximum = integer(device.limits.maxBufferSize, 4, Number.MAX_SAFE_INTEGER, 'device buffer limit');
  let records = new Map(), retiredRecords = new Map(), allocatedBytes = 0, disposed = false, terminal = null, busy = false,
    current = null, version = 0, generation = 0, pending = Promise.resolve(), rejectStopped, releaseDeviceLoss = null;
  // The accepted state of an immutable source. Release, retirement and failure
  // clear current, so the next update reads the source again.
  const immutable = immutableSources.has(geometry);
  let settled = null, settledShape = null, separateColumn;
  const programHistory = registry === programStates && sourceAttributeCallbacks && sceneOwnedBuffers ? instanceHistory : null;
  let lastRead;
  function readCurrent() {
    if (programHistory) lastRead = programHistory.submissionId;
    return current;
  }
  const stopped = new Promise((_, reject) => { rejectStopped = reject; }); stopped.catch(() => {});
  const stats = {allocations: 0, uploads: 0, uploadedBytes: 0, updates: 0};
  if (registry===instanceStates || registry===programStates) stats.instanceRefits=0;
  // One cache per matrix residency. A changed geometry invalidates every
  // box. The byte per block records its fitted length (including a tail).
  let ranges=null;
  function visibleInstances(record, shape, clip, offset, count, projectionError=0, receivers=null, trialVertices=0, preferFine=false) {
    if (!shape?.positionBounds || shape.primaryRevision===undefined || !count ||
        !record || record.shadowStale || record.closed || record.borrowed || busy ||
        !Number.isInteger(count) || count<0 || count*64>record.logicalBytes || disposed || terminal) return null;
    for (let i=0;i<16;i++) if (!(Math.abs(clip[offset+i])<1e12)) return null;
    // Keep receiver blocks across color passes. A detailed draw with spare
    // slots only needs fine blocks while its active count remains small.
    const receiverBlocks=!!receivers || (ranges?.record===record && ranges.receiverBlocks);
    const fine=preferFine && Math.ceil(count/16)*BLOCK_BYTES<=maxBytes-allocatedBytes;
    const step=receiverBlocks || fine || record.logicalBytes<=512*64 ? 16 : INSTANCE_BLOCK;
    const blocks=Math.ceil(count/step);
    if (ranges?.record!==record || ranges.vertex!==shape.vertexBuffers[0] || ranges.index!==shape.indexBuffer ||
        ranges.vertexCount!==shape.vertexCount || ranges.indexCount!==shape.indexCount ||
        ranges.layout!==shape.signature || ranges.positions!==shape.primaryRevision ||
        ranges.indices!==shape.indexRevision) {
      const size=blocks*BLOCK_BYTES;
      if (allocatedBytes+size>maxBytes) return null;
      const local=shape.positionBounds(0,1,0);
      if (!local) return null;
      const {x,y,z,dx,dy,dz}=local, box={x,y,z,dx,dy,dz};
      for (const key of ['x','y','z']) {
        const extent='d'+key;
        box[extent]+=1e-6*(1+Math.abs(box[key])+box[extent]);
      }
      ranges={record,step,receiverBlocks,vertex:shape.vertexBuffers[0],index:shape.indexBuffer,layout:shape.signature,
        vertexCount:shape.vertexCount,indexCount:shape.indexCount,positions:shape.primaryRevision,indices:shape.indexRevision,box,
        matrices:new Float32Array(record.shadow.buffer),bounds:new Float64Array(blocks*6),lengths:new Uint8Array(blocks)};
    }else if(ranges.lengths.length<blocks){
      // Growing mesh.count reveals more of the same resident matrix buffer.
      // Preserve the fitted prefix. A short final block refits on length change.
      const capacity=Math.min(Math.ceil(record.logicalBytes/(64*step)),Math.floor((maxBytes-allocatedBytes)/BLOCK_BYTES),
        Math.max(blocks,2*ranges.lengths.length));
      if(capacity<blocks)return null;
      const bounds=new Float64Array(capacity*6),lengths=new Uint8Array(capacity);
      bounds.set(ranges.bounds);
      lengths.set(ranges.lengths);
      ranges.bounds=bounds;
      ranges.lengths=lengths;
    }
    // Changing block width changes which matrices each cached box covers.
    // Keep the geometry bounds and storage, but refit blocks on demand.
    if (ranges.step!==step) { ranges.lengths.fill(0); ranges.step=step; }
    ranges.receiverBlocks=receiverBlocks;
    const {matrices,bounds,lengths,box}=ranges;
    function outside(block) {
      const first=block*step, end=Math.min(count,first+step);
      if (lengths[block]!==end-first) {
        if (!fitInstanceBlock(matrices,first,end,box,bounds,6*block,!!record.column)) return null;
        lengths[block]=end-first;
        stats.instanceRefits++;
      }
      return outsideInstanceBlock(bounds,6*block,clip,offset,projectionError,receivers);
    }
    let lo=0, hi=blocks;
    while (lo<hi) {
      const skip=outside(lo);
      if (skip===null) return null;
      if (!skip) break;
      lo++;
    }
    if (lo===hi) return {first:0,count:0};
    while (hi>lo+1) {
      const skip=outside(hi-1);
      if (skip===null) return null;
      if (!skip) break;
      hi--;
    }
    const first=lo*step, end=Math.min(count,hi*step);
    const trimmed=first===0 && hi===blocks ? null : {first,count:end-first};
    if(!receivers && !trialVertices)return trimmed;
    if(hi-lo>3){
      if(!receivers){
        // Color ablation only. A probe can veto a scan, never a draw.
        // Charge the actual draw range after both ends have been trimmed.
        if(!Number.isSafeInteger(trialVertices))return trimmed;
        const references=trialVertices*(end-first);
        if(!Number.isSafeInteger(references) || references<=2**20)return trimmed;
        const n=hi-lo;
        let scan=false;
        for(let k=1;k<=5;k+=2){
          const skip=outside(lo+Math.floor(k*n/6));
          if(skip===null)return trimmed;
          if(skip){scan=true;break;}
        }
        if(!scan)return trimmed;
      }
      // Only split at substantial gaps, with at most four native draws.
      // Preserve firstInstance and order, including per-instance colors.
      const spans=[];
      let start=first,gap=0,omitted=0;
      // A gap is excluded only after it ends. Keep the unexamined tail.
      const limit=receivers?hi:Math.min(hi,lo+257);
      for(let j=lo+1;j<limit;j++){
        const skip=outside(j);
        if(skip===null)return receivers?null:trimmed;
        if(skip){gap++;continue;}
        if(gap>=2){
          spans.push(start,(j-gap)*step-start);
          omitted+=gap*step;
          start=j*step;
          if(spans.length===6)break;
        }
        gap=0;
      }
      if(spans.length && (receivers || 4*omitted>=end-first)){
        spans.push(start,end-start);
        return {first,count:end-first,spans};
      }
    }
    return trimmed;
  }
  const detached = new Map();
  const worldMatrix = new Float64Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
  // Every bufferBytes change goes through here so an account sees each delta.
  function setAllocatedBytes(bytes) {
    ledger?.charge(bytes - allocatedBytes);
    allocatedBytes = bytes;
    // A later attribute (for example instanceColor) can consume the
    // remaining shadow budget. Only the optional bounds can be evicted.
    if (ranges && bytes + ranges.bounds.byteLength + ranges.lengths.byteLength > maxBytes) ranges=null;
  }
  function destroyRecord(owner, record) {
    if (ranges?.record===record) ranges=null;
    if (record.closed) return;
    record.closed = true; record.releasePrivate?.(); retiredRecords.delete(record);
    if (!record.borrowed) {
      leaveImage(record);
      if (leaveInitialUpload(record)) record.buffer.destroy();
      record.column?.destroy(); setAllocatedBytes(allocatedBytes - record.shadow.byteLength);
      if (sourceAttributeCallbacks && owner) webglHistory(device, owner).residents--;
    }
  }
  function release() {
    for (const [owner, record] of records) destroyRecord(owner, record);
    for (const [record, owner] of retiredRecords) destroyRecord(owner, record);
    for (const [ref, record] of detached) destroyRecord(ref.deref(), record);
    detached.clear();
    records = new Map(); setAllocatedBytes(0); current = null; settled = null; settledShape = null; generation++;
  }
  function retirePrivate(owner, record) {
    if (busy) fail('REENTRANT', 'Cannot retire private geometry during an upload');
    if (records.get(owner) !== record) return;
    records.delete(owner); retiredRecords.set(record, owner); record.releasePrivate?.();
    current = null; generation++;
    // Wireframe layout replacement removes only its private edge index. Keep
    // encoded draws alive until the synchronous scene has submitted them, and
    // keep those bytes charged until that submission boundary closes.
    instanceHistory.deferPrivateRelease(() => destroyRecord(owner, record));
  }
  // Only scene-private buffers with a separate WebGL upload history can
  // be retired on deselection. A later reattachment replays accepted bytes.
  const restorable = owner => sceneOwnedBuffers && sourceAttributeCallbacks && instanceHistory?.hasImage?.(owner);
  // An overflow stream has no shared image. Keep its original residency
  // charged while its source is reachable, including any unrequested edits.
  function restoreDetached(owners) {
    for (const [ref, record] of detached) {
      const owner = ref.deref();
      if (owner && !owners.has(owner)) continue;
      detached.delete(ref);
      if (owner) records.set(owner, record);
      else {
        retiredRecords.set(record, null);
        instanceHistory.deferPrivateRelease(() => destroyRecord(null, record));
      }
    }
  }
  function retireReplaced(owners) {
    if (!sceneOwnedBuffers || !sourceAttributeCallbacks || !instanceHistory || records.size === owners.size) return;
    for (const [owner, record] of records) {
      if (owners.has(owner)) continue;
      if (instanceHistory.isUntracked?.(owner)) {
        records.delete(owner);
        detached.set(new WeakRef(owner), record);
        continue;
      }
      if (record.historyRevision === undefined || !restorable(owner)) continue;
      // A queued draw temporarily selects a private view of this exact
      // attribute. Keep the live buffer charged and separate from its snapshot.
      if (instanceHistory.hasSelectedView?.(owner, owners)) continue;
      // Draws recorded before an attribute swap may still need the old
      // buffer. Charge each generation until the outer submission closes.
      records.delete(owner);
      retiredRecords.set(record, owner);
      instanceHistory.deferPrivateRelease(() => destroyRecord(owner, record));
    }
  }
  function stop(error) {
    if (!terminal) {
      terminal = error; ledger?.fail(); releaseDeviceLoss?.(); releaseDeviceLoss = null;
      release(); rejectStopped(terminal);
    }
    return terminal;
  }
  function live() {
    if (disposed) fail('DISPOSED', 'Geometry adapter is disposed');
    if (terminal) throw terminal;
  }
  function native(fn) {
    // Public attribute getters, range hooks and onUpload callbacks may issue
    // unrelated work on this same device. Scope only our native operation so
    // those effects cannot be captured as a geometry failure. Close every
    // installed scope before returning to source code, even on setup failure.
    let result, caught, failed = false, scopes = 0;
    const reports = [];
    try {
      device.pushErrorScope('validation'); scopes++;
      device.pushErrorScope('out-of-memory'); scopes++;
      result = fn();
    } catch (error) { caught = error; failed = true; }
    finally {
      while (scopes > 0) {
        scopes--;
        try { reports.push(Promise.resolve(device.popErrorScope())); }
        catch (error) { reports.push(Promise.reject(error)); }
      }
    }
    // A known upload failure must retire residency even if a sibling scope
    // never settles. Successful uploads still wait for every scope below.
    const errors = Promise.all(reports.map(report => report.then(error => {
      if (error) throw new BufferGeometryGpuError('GEOMETRY_GPU_DEVICE', error.message || 'GPU upload failed');
    }))).catch(error => { throw stop(error); });
    pending = Promise.all([pending, errors]).then(() => {}); pending.catch(() => {});
    if (failed) throw stop(caught);
    return result;
  }
  function uploaded(record, bytes) {
    record.revision++;
    record.lastUpload = ++stats.uploads;
    stats.uploadedBytes += bytes;
  }
  function uploadShadow(record, from, to, batch) {
    const send = () => {
      device.queue.writeBuffer(record.buffer, from, record.shadow, from, to - from);
      if (sourceAttributeCallbacks && to > record.shadowEnd) record.shadowEnd = to;
      if (record.readonlyShadow) record.dense = to - from >= record.logicalBytes / 2;
      uploaded(record, to - from);
    };
    if (batch) batch.push(send);
    else native(send);
  }
  // Two contiguous vertex streams in the same shadow. Only the accepted
  // words can change. Fill gaps in either transfer from that stream's last
  // image, even when a source range crosses a column or row boundary.
  function writeMatrixColumns(record, start, words) {
    const shadow = new Uint32Array(record.shadow.buffer), base = shadow.length * 3 / 4;
    let first = base, end = 0, from = shadow.length, to = base;
    for (let i = 0; i < words.length; i++) {
      const k = matrixWordIndex(start + i, base);
      if (words[i] === shadow[k]) continue;
      shadow[k] = words[i];
      if (k < base) { if (k < first) first = k; end = k + 1; }
      else { if (k < from) from = k; to = k + 1; }
    }
    if (end <= first && to <= from) return;
    if (ranges?.record === record) {
      const span = 16 * ranges.step;
      ranges.lengths.fill(0, Math.floor(start / span), Math.ceil((start + words.length) / span));
    }
    native(() => {
      if (first < end) {
        device.queue.writeBuffer(record.buffer, first * 4, shadow, first, end - first);
        uploaded(record, (end - first) * 4);
      }
      if (from < to) {
        device.queue.writeBuffer(record.column, (from - base) * 4, shadow, from, to - from);
        uploaded(record, (to - from) * 4);
      }
    });
  }
  function write(record, array, start, end, fullUpload = false, batch = null) {
    if (record.column) return writeMatrixColumns(record, start,
      new Uint32Array(array.buffer, array.byteOffset + start * 4, end - start));
    if (record.divisor > 1) {
      if (start === end) return;
      const {stride, divisor, conversion, shadow} = record;
      // WebGPU steps once per instance. Repeat the complete source record, not
      // individual components, without changing the authored array or shader.
      // Only selected source elements change: neighboring elements in uploaded
      // rows retain their GPU-visible history, including unversioned CPU edits.
      const values = new (conversion?.integer ?? (conversion ? Float32Array : Uint32Array))(shadow.buffer);
      const source = conversion ? array : new Uint32Array(array.buffer, array.byteOffset, array.length);
      for (let row = Math.floor(start / stride); row < Math.ceil(end / stride); row++) {
        const from = Math.max(start, row * stride), to = Math.min(end, (row + 1) * stride);
        const base = row * divisor * stride;
        for (let i = from; i < to; i++) values[base + i - row * stride] = conversion ? conversion.element(source[i]) : source[i];
        for (let repeat = 1; repeat < divisor; repeat++)
          shadow.copyWithin((base + repeat * stride) * 4, base * 4, (base + stride) * 4);
      }
      const from = Math.floor(start / stride) * stride * divisor * 4;
      const to = Math.ceil(end / stride) * stride * divisor * 4;
      uploadShadow(record, from, to, batch);
      return;
    }
    if (record.conversion?.arrayStride) {
      if (start === end) return;
      const packed = new record.elementType(record.shadow.buffer), bytes = packed.BYTES_PER_ELEMENT;
      const width = record.conversion.arrayStride / bytes, size = record.stride;
      if (width === size) {
        packed.set(array.subarray(start, end), start);
        uploadShadow(record, Math.floor(start * bytes / 4) * 4, align4(end * bytes), batch);
      } else {
        // Native padded update ranges have already selected whole vertices.
        for (let i = start, j = start / size * width; i < end; i += size, j += width)
          for (let k = 0; k < size; k++) packed[j + k] = array[i + k];
        uploadShadow(record, start / size * record.conversion.arrayStride, end / size * record.conversion.arrayStride, batch);
      }
      return;
    }
    if (record.conversion) {
      if (end === start) return;
      const floats = new (record.conversion.integer ?? Float32Array)(record.shadow.buffer, start * 4, end - start), element = record.conversion.element;
      for (let i = start; i < end; i++) floats[i - start] = element(array[i]);
      uploadShadow(record, start * 4, end * 4, batch);
      return;
    }
    // Only the scene bridge owns these buffers exclusively. Public residency
    // handles can lend their buffer to another GPU writer. A full upload there
    // must overwrite it even when the CPU bytes match our previous shadow.
    // A fresh private buffer and its shadow both start at positive zero.
    // A failed callback may leave version -1 *after* a write, so distinguish
    // that retry from first use by the physical write revision.
    let from = start * array.BYTES_PER_ELEMENT, to = end * array.BYTES_PER_ELEMENT, acceptedEnd;
    if (sceneOwnedBuffers && fullUpload && !record.shadowStale && (record.version >= 0 || record.revision === 0) &&
        (array instanceof Float32Array && array.byteLength >= 64 * 1024 ||
         (array instanceof Uint32Array || array instanceof Uint16Array) && array.byteLength >= 16 * 1024 &&
         ((array.byteOffset | array.byteLength) & 3) === 0)) {
      // Two narrow indices share a queue word. Misaligned or padded views
      // retain the ordinary byte path so comparisons cannot cross the view.
      // A private WebGL history image can already have a verified zero
      // suffix. Include all possible nonzero words in the old residency,
      // including writes under a previous owner and partial uploads.
      acceptedEnd = sourceAttributeCallbacks && array instanceof Float32Array
        ? instanceHistory?.acceptedWordEnd?.(array) : undefined;
      const words = acceptedEnd === undefined ? array.byteLength / 4 : Math.max(acceptedEnd, record.shadowEnd / 4);
      const next = new Int32Array(array.buffer, array.byteOffset, words);
      const previous = new Int32Array(record.shadow.buffer, 0, next.length);
      end = next.length;
      // Compare exact 32-bit representations (preserving signed zeros and NaN
      // payloads) in unrolled int32 chunks to avoid scalar Uint32 boxing.
      // Only trim the edges, leaving at most one write per full upload.
      while (end >= start + 8 && ((next[end - 1] ^ previous[end - 1]) | (next[end - 2] ^ previous[end - 2]) |
        (next[end - 3] ^ previous[end - 3]) | (next[end - 4] ^ previous[end - 4]) |
        (next[end - 5] ^ previous[end - 5]) | (next[end - 6] ^ previous[end - 6]) |
        (next[end - 7] ^ previous[end - 7]) | (next[end - 8] ^ previous[end - 8])) === 0) end -= 8;
      while (start < end && next[end - 1] === previous[end - 1]) end--;
      from = firstChangedWord(previous, next, start, end) * 4;
      to = end * 4;
    }
    if (to === from) return;
    // The scene's immutable CPU generation already contains the full accepted
    // image, including stale gaps. Even after trimming equal edges, it can be
    // the read-only shadow. Never borrow public, padded or converted storage.
    const captured = immutable && sceneOwnedBuffers && !sourceAttributeCallbacks && fullUpload &&
      array instanceof Float32Array && array.byteLength === array.buffer.byteLength &&
      array.byteLength === record.shadow.byteLength && ranges?.record !== record;
    writeBytes(record, from, new Uint8Array(array.buffer, array.byteOffset + from, to - from), captured, batch);
    // The old tail is now cleared. A smaller surface need not revisit that
    // entire interval on every replacement. Partial writes extend it again.
    if (acceptedEnd !== undefined && !batch) record.shadowEnd = acceptedEnd * 4;
  }
  function writeBytes(record, from, bytes, captured = false, batch = null) {
    if (captured) record.shadow = new Uint8Array(bytes.buffer);
    else {
      if (record.readonlyShadow) record.shadow = record.shadow.slice();
      record.shadow.set(bytes, from);
    }
    record.readonlyShadow = captured;
    if (ranges?.record===record) {
      const span=64*ranges.step;
      ranges.lengths.fill(0,Math.floor(from/span),Math.ceil((from+bytes.byteLength)/span));
    }
    if (from === 0 && bytes.byteLength >= record.logicalBytes) record.shadowStale = false;
    const offset = Math.floor(from / 4) * 4, limit = align4(from + bytes.byteLength);
    uploadShadow(record, offset, limit, batch);
  }
  function writeAlignedWords(record, start, words, position) {
    if (record.column) return writeMatrixColumns(record, start, words);
    const bytes = new Uint8Array(words.buffer, words.byteOffset, words.byteLength);
    // Fixed positions feed instance culling and secondary views. Like program
    // corners and instance matrices, mirror only the accepted words, even
    // when an upload callback throws before the version is acknowledged.
    if (position || registry === programStates || registry === instanceStates && record.stride===16)
      return writeBytes(record, start * 4, bytes);
    record.shadowStale = true;
    native(() => device.queue.writeBuffer(record.buffer, start * 4, bytes, 0, bytes.byteLength));
    uploaded(record, bytes.byteLength);
  }
  function update({maxAdditionalBytes = maxBytes} = {}) {
    live(); if (busy) fail('REENTRANT', 'Cannot update geometry from an upload callback');
    integer(maxAdditionalBytes, 0, maxBytes, 'additional allocation budget');
    if (settled !== null && settled === current) { version++; stats.updates++; return handle; }
    busy = true;
    try {
      const shape = describeSource(geometry, device);
      sourceRange(geometry, shape.indexOwner ? shape.indexCount : shape.vertexCount);
      if (detached.size) restoreDetached(shape.owners);
      // Large private WebGL matrix streams can bind the fourth column
      // separately. Preserve all four locations, including the homogeneous
      // component. Missing GL defaults also consume native vertex slots.
      const matrix = registry === programStates && shape.streams.find(s => s.instanceMatrix);
      // Use the initial capacity for selection. Replacing a same-format
      // attribute or releasing its buffers does not replace the pipeline.
      const split = matrix?.directMatrix && sceneOwnedBuffers && !matrix.borrowed && matrix.attributes.length === 4 &&
        matrix.source.elementType === Float32Array && matrix.source.byteLength % 64 === 0 &&
        shape.streams.length + shape.channels.missing.length < device.limits.maxVertexBuffers &&
        (separateColumn ??= matrix.source.byteLength >= 64 * 1024) ? matrix : null;
      let addedBytes = 0, addedCount = 0, released;
      let ordinaryUploads = !!programHistory?.defaultVertexUpload;
      // Admission completes before any allocation, queue write, range mutation
      // or callback. An invalid later attribute cannot partly upload the frame.
      for (const entry of shape.owners.values()) {
        const {owner, source, requiredBytes, conversion, stride, borrowed, divisor = 1} = entry;
        integer(owner.version, 0, Number.MAX_SAFE_INTEGER, 'upload version');
        const snapshot = sourceAttributeCallbacks && webglHistory(device, owner).snapshot;
        if (snapshot) {
          const image = snapshot.skyImage?.(owner);
          if (!image || borrowed || conversion || divisor !== 1 ||
              image.array.constructor !== source.elementType || image.array.length !== source.length)
            fail('HISTORY', 'PMREM-captured attributes require disposal before moving to a separate WebGL scene owner');
          if (image.version < owner.version) checkRanges(owner, source.length, true);
          entry.skyImage = image;
        }
        const previous = records.get(owner);
        if (previous && !!previous.borrowed !== !!borrowed) fail('SHAPE', 'Replace the attribute when changing its CPU/compute ownership');
        if (borrowed) {
          borrowed.assertCurrent();
          if (conversion || divisor !== 1 || requiredBytes > borrowed.byteLength)
            fail('SHAPE', 'Shared storage cannot be converted, repeated or read beyond its GPU allocation');
          if (!previous) addedCount++;
          continue; // Compute owns allocation, uploads, callbacks and the budget.
        }
        const logical = residentBytes(source, conversion);
        const expanded = divisor > 1 ? Math.ceil(source.length / stride) * stride * divisor * 4 : logical;
        if (!Number.isSafeInteger(expanded)) fail('LIMIT', 'Expanded attribute size exceeds the safe integer range');
        const existing = records.get(owner), size = Math.max(4, align4(expanded));
        if (sourceAttributeCallbacks) {
          const callback = owner.onUploadCallback;
          if (typeof callback !== 'function') fail('SHAPE', 'Expected onUploadCallback');
          if (ordinaryUploads && callback !== programHistory.defaultVertexUpload) ordinaryUploads = false;
        }
        if (existing) {
          if (existing.version >= owner.version && requiredBytes > existing.logicalBytes) fail('SHAPE', 'Geometry counts exceed resident storage');
          if (existing.divisor !== divisor || ((divisor > 1 || existing.divisor > 1) && existing.stride !== stride))
            fail('FORMAT', 'Changing a resident instance divisor or expanded stride requires a new attribute or release()');
          if (existing.elementType !== source.elementType || existing.conversion?.key !== conversion?.key)
            fail('FORMAT', 'Changing a resident element type or normalization requires a new attribute');
          // Native Attributes.update checks usage only if the version did
          // not advance. Preserve that single read through the upload pass.
          entry.dynamicUpload = !sourceAttributeCallbacks && existing.version >= owner.version && owner.usage === DYNAMIC_DRAW_USAGE;
          if (existing.version < owner.version || entry.dynamicUpload) {
            if (source.array === null && entry.dynamicUpload) fail('STORAGE', 'Dynamic attribute requires live storage');
            if (existing.logicalBytes !== logical) fail('RESIZE', 'Resizing a resident attribute is not supported; replace the attribute');
            if (existing.version !== -1) checkRanges(owner, source.length, sourceAttributeCallbacks);
          }
        } else {
          if (source.array === null && !restorable(owner)) fail('STORAGE', 'A released attribute array cannot create a new residency');
          entry.rangeItemSize = sourceAttributeCallbacks ? 0 : nativePaddedItemSize(owner, source.kind);
          if (size > maximum) fail('LIMIT', 'Attribute exceeds maxBufferSize');
          // Indexed program corner readers still address streams by their old
          // attribute identities. Fixed meshes can take released raw storage
          // after submission, including the index and its aligned padding.
          const fixedIndexed = registry === states && current?.indexBuffer && shape.indexOwner;
          if ((fixedIndexed || (!current?.indexBuffer && !shape.indexOwner && source.elementType === Float32Array)) &&
              !conversion && divisor === 1 && sceneOwnedBuffers && sourceAttributeCallbacks && instanceHistory) {
            const donor = restorable(owner) && instanceHistory.eligible(entry)
              ? instanceHistory.releasedView?.(geometry, owner) : instanceHistory.idleSource?.(geometry, owner, registry === instanceStates);
            const prior = donor && !shape.owners.has(donor) && records.get(donor);
            if (prior && !prior.initial && !prior.borrowed && !prior.conversion && prior.divisor === 1 && !!prior.column === (entry === split) &&
                (prior.releasePrivate || (prior.historyRevision !== undefined && restorable(donor))) &&
                prior.elementType === source.elementType && prior.logicalBytes === logical && !prior.shadowStale) {
              (released ??= new Map()).set(owner, donor);
              continue;
            }
          }
          addedCount++; addedBytes += size;
        }
      }
      if (sourceAttributeCallbacks && instanceHistory)
        instanceHistory.prepareRaw(shape.owners.values());
      // Transfer same-size vertex slots before the first reader. Both live
      // owners need independent WebGL history. Check after prepareRaw since it
      // may decline a stream, and after ruling out hooks on *all* attributes.
      if (addedBytes >= 64 * 1024 && ordinaryUploads && !shape.indexOwner && !current?.indexBuffer &&
          current?.signature === shape.signature && programHistory.canReplaceBeforeDraw(lastRead)) {
        for (const [slot, entry] of shape.streams.entries()) {
          const {owner, source, stepMode, conversion} = entry;
          if (records.has(owner) || released?.has(owner) || stepMode !== 'vertex' || conversion ||
              source.elementType !== Float32Array || source.byteLength < 64 * 1024 || !programHistory.eligible(entry)) continue;
          for (const [donor, record] of records) {
            if (record.buffer !== current.vertexBuffers[slot] || record.initial || record.releasePrivate || record.historyRevision === undefined ||
                record.elementType !== Float32Array || record.logicalBytes !== source.byteLength || record.conversion ||
                record.shadowStale || !restorable(donor) || shape.owners.has(donor) ||
                programHistory.hasSelectedView(donor, shape.owners)) continue;
            (released ??= new Map()).set(owner, donor);
            addedBytes -= source.byteLength;
            addedCount--;
            break;
          }
        }
      }
      if (addedBytes > maxAdditionalBytes || allocatedBytes + addedBytes > maxBytes || records.size + detached.size + addedCount > maxAttributes) fail('LIMIT', 'Geometry residency budget exceeded');
      for (const entry of shape.owners.values()) {
        const {owner, borrowed} = entry;
        let array = liveUploadArray(owner.array);
        if (borrowed) {
          borrowed.assertCurrent();
          if (records.get(owner)?.buffer !== borrowed.buffer) generation++;
          records.set(owner, {buffer: borrowed.buffer, borrowed, logicalBytes: borrowed.byteLength, version: owner.version, revision: 0});
          continue;
        }
        if (array == null) {
          // A queued projection can accept a newer version and release the
          // CPU view before this live residency catches up. Replay only that
          // renderer's already accepted bytes, without calling onUpload again.
          const r = records.get(owner);
          if (r && r.version >= owner.version) continue;
          if (!restorable(owner) || !instanceHistory.isCurrent(owner))
            fail('STORAGE', 'Attribute array was released before its pending upload');
          array = instanceHistory.capture(owner);
        }
        // A previous onUpload may replace a later view without changing its
        // shape. Read that current view here, as the source uploader does.
        storage(array);
        if (array.constructor !== entry.source.elementType || array.length !== entry.source.length) {
          fail('SHAPE', 'An upload callback changed a later attribute storage shape');
        }
        integer(owner.version, 0, Number.MAX_SAFE_INTEGER, 'upload version');
        let record = records.get(owner);
        if (record && record.version !== -1 && (record.version < owner.version || entry.dynamicUpload))
          checkRanges(owner, array.length, sourceAttributeCallbacks);
        const fresh = !record;
        let imageResident = false, publishUpload = false;
        if (fresh) {
          const divisor = entry.divisor ?? 1;
          const size = Math.max(4, align4(divisor > 1 ? Math.ceil(array.length / entry.stride) * entry.stride * divisor * 4
            : residentBytes(array, entry.conversion)));
          const donor = released?.get(owner), prior = donor && records.get(donor);
          let historyRevision;
          if (prior) {
            // Admission reserved this buffer while idle. A hook can queue a
            // new packet but cannot update this busy residency. Leave such a
            // packet's CPU view intact; otherwise drop the old frame's alias.
            if (prior.releasePrivate && instanceHistory.releasedView(geometry, owner) === donor) {
              // A newer packet can install a view before its upload. Only
              // inherit the revision if the buffer holds this accepted image.
              if (prior.version === donor.version) historyRevision = instanceHistory.imageRevision?.(owner, donor.array);
              donor.array = null;
            } else if (prior.historyRevision !== undefined) {
              // Live to queued. An idle buffer can still lag behind the
              // snapshot accepted by another draw or another geometry.
              imageResident = prior.historyRevision === instanceHistory.imageRevision?.(donor, array);
            }
            if (ranges?.record===prior) ranges=null;
            prior.releasePrivate?.(); records.delete(donor); webglHistory(device, donor).residents--;
          }
          // Topology and spatial caches follow the physical bytes. A new
          // owner's source version and callback history are independent.
          // Ordinary scene captures share their immutable typed array across
          // attribute selections. Locations and strides can differ, but the
          // device and the exact byte conversion must both agree.
          // A live WebGL draw can join the same initial image as the queued
          // draws. Its own history check below still honors newer versions.
          const accepted = immutable && !sourceAttributeCallbacks ? array :
            shape.indexOwner && programHistory?.retainedImage?.(entry, array);
          const share = accepted && !prior && ledger && sceneOwnedBuffers && accepted.byteLength === array.byteLength &&
            (owner === shape.indexOwner || entry.stepMode === 'vertex' &&
              (entry.conversion?.arrayStride || entry.conversion?.integer || (!entry.conversion && array instanceof Float32Array)));
          const image = share ? initialUploads.get(accepted) : null;
          const initial = image && image.device === device && image.key === entry.conversion?.key ? image : null;
          publishUpload = share && !image;
          const shadow = prior?.shadow ?? initial?.shadow ?? new Uint8Array(size);
          const columnBytes = entry === split ? array.byteLength / 4 : 0;
          record = {buffer: prior?.buffer ?? initial?.buffer ?? native(() => device.createBuffer({label, size: size - columnBytes, usage: 4|8|16|32})),
            column: prior?.column,
            shadow, logicalBytes: residentBytes(array, entry.conversion), elementType: array.constructor,
            conversion: entry.conversion, divisor, stride: entry.stride, version: -1, historyRevision,
            rangeItemSize: entry.rangeItemSize,
            // A joining draw didn't issue the original writes. If it becomes
            // the last owner, trimming must still include the old nonzero tail.
            shadowEnd: prior?.shadowEnd ?? initial?.shadow.byteLength ?? 0, lastUpload: prior?.lastUpload,
            revision: owner === shape.indexOwner && prior ? prior.revision : 0};
          // Own the allocation even when an upload callback throws; retry the
          // initial upload without retaining an orphan native buffer.
          records.set(owner, record);
          if (!prior) setAllocatedBytes(allocatedBytes + size);
          if (initial) {
            initial.users++;
            record.initial = initial;
            if (programHistory) record.historyRevision = programHistory.imageRevision(owner, accepted);
            record.readonlyShadow = initial.readonlyShadow;
            record.revision = initial.revision;
            imageResident = true;
            followUpload(initial.ready);
          } else if (!prior) stats.allocations++;
          if (sourceAttributeCallbacks) webglHistory(device, owner).residents++;
          // The first buffer is already owned if the second allocation fails.
          if (!prior && columnBytes) {
            record.column = native(() => device.createBuffer({label, size: columnBytes, usage: 4|8|16|32}));
            stats.allocations++;
          }
          record.releasePrivate = instanceHistory?.onPrivateRetire?.(owner, () => retirePrivate(owner, record));
        }
        const sky = entry.skyImage;
        if (sky && record.version < sky.version) {
          // Seed from the last published image, never the potentially newer
          // CPU buffer. A recapture may also have consumed partial updates.
          write(record, sky.array, 0, sky.array.length, true);
          record.version = sky.version;
        }
        if (!sky && sourceAttributeCallbacks && instanceHistory?.eligible(entry)) {
          const position = registry === states && shape.streams[0] === entry;
          const writeSpan = !record.initial && sceneOwnedBuffers && !record.conversion && record.divisor === 1 &&
            array instanceof Float32Array && array.byteLength >= 64 * 1024
            ? (start, words) => writeAlignedWords(record, start, words, position)
            : undefined;
          const state = instanceHistory.upload(owner, (accepted, ranges) => {
            if (record.initial || !ranges) {
              if (record.initial) splitInitialUpload(record);
              write(record, accepted, 0, accepted.length, true);
              return;
            }
            for (const {start, count} of ranges) {
              write(record, accepted, start, count === 0 ? accepted.length : start + count);
            }
          }, () => notifyWebGLAttributeUpload(owner, array), record.historyRevision, writeSpan);
          record.version = state.version; record.historyRevision = state.revision;
        } else if (fresh && !sky) {
          if (!imageResident) write(record, array, 0, array.length, true);
          record.version = acknowledgeUpload(owner, array, sourceAttributeCallbacks);
          if (publishUpload && !initialUploads.has(array)) {
            record.initial = {array, device, key: entry.conversion?.key, users: 1, ready: pending,
              buffer: record.buffer, shadow: record.shadow, readonlyShadow: record.readonlyShadow, revision: record.revision};
            initialUploads.set(array, record.initial);
          }
        } else if (record.version < owner.version || entry.dynamicUpload) {
          const ranges = owner.updateRanges;
          // A captured view already contains the complete new image,
          // including stale neighbors of any partial public update.
          if (programHistory && record.initial) {
            splitInitialUpload(record);
            write(record, array, 0, array.length, true);
          } else if (record.version === -1 || ranges.length === 0) write(record, array, 0, array.length, true);
          else {
            if (sourceAttributeCallbacks) mergeRanges(ranges);
            const size = record.rangeItemSize;
            for (let i = 0, n = ranges.length; i < n; i++) {
              const {start, count} = ranges[i];
              // Only WebGL2's explicit length=0 copies the remaining view.
              const end = sourceAttributeCallbacks && count === 0 ? array.length : start + count;
              write(record, array, size ? Math.floor(start / size) * size : start,
                size ? Math.ceil(end / size) * size : end);
            }
            owner.clearUpdateRanges();
          }
          if (sky) {
            if (record.column) {
              const image = new Uint32Array(sky.array.buffer, sky.array.byteOffset, sky.array.length);
              const shadow = new Uint32Array(record.shadow.buffer), base = shadow.length * 3 / 4;
              for (let i = 0; i < image.length; i++) image[i] = shadow[matrixWordIndex(i, base)];
            } else new Uint8Array(sky.array.buffer, sky.array.byteOffset, sky.array.byteLength)
              .set(record.shadow.subarray(0, sky.array.byteLength));
            sky.version = owner.version;
          }
          record.version = acknowledgeUpload(owner, array, sourceAttributeCallbacks);
        }
      }
      const indexRecord = shape.indexOwner ? records.get(shape.indexOwner) : null;
      // Topology lowering reads the uploaded history, never the author's current
      // array. No mutable shadow view escapes. Revisions advance on actual writes,
      // including writes followed by a throwing upload callback.
      const Index = shape.indexFormat === 'uint16' ? Uint16Array : Uint32Array;
      const indexData = indexRecord && !indexRecord.borrowed ? new Index(indexRecord.shadow.buffer, 0, indexRecord.logicalBytes / Index.BYTES_PER_ELEMENT) : null;
      const shared = [...shape.owners.values()].flatMap(entry => entry.borrowed ? [entry.borrowed] : []);
      // Only private WebGL program streams can reproduce complete vertex bytes
      // from CPU residency. Exclude external GPU writers and never read the
      // application's current array.
      const vertexBuffers = shape.streams.map(e => records.get(e.owner).buffer);
      // Empty tables have no readable instance. Both slots may use the
      // existing minimum-sized empty allocation until a table is attached.
      const resident = matrix && records.get(matrix.owner);
      const column = resident?.column ?? (split && !resident.logicalBytes && resident.buffer);
      if (column) {
        const slot = shape.streams.indexOf(matrix), layouts = [...shape.layouts], attrs = layouts[slot].attributes;
        layouts[slot] = Object.freeze({arrayStride:48, stepMode:'instance', attributes:Object.freeze(attrs.slice(0,3))});
        layouts.push(Object.freeze({arrayStride:16, stepMode:'instance',
          attributes:Object.freeze([Object.freeze({...attrs[3], offset:0})])}));
        shape.layouts = Object.freeze(layouts);
        shape.signature = JSON.stringify([layouts, shape.channels.missing]);
        vertexBuffers.push(column);
      }
      Object.freeze(vertexBuffers);
      let corners = null, checkedUpload = stats.uploads;
      if (registry === programStates && sceneOwnedBuffers && sourceAttributeCallbacks && indexData &&
          !shared.length && shape.streams.some(stream => stream.stepMode === 'vertex') &&
          !shape.streams.some(stream => records.get(stream.owner).shadowStale)) {
        // An attribute can be replaced with a different, already resident one
        // without a new upload. Include stream identity as well as write history.
        const reuse = current?.corners && current.indexBuffer === indexRecord.buffer &&
          current.signature === shape.signature && current.vertexCount === shape.vertexCount &&
          vertexBuffers.every((buffer, i) => buffer === current.vertexBuffers[i]);
        corners = reuse ? current.corners : Object.freeze({
          copy(stream, first, count, destination, order) {
            const stride = shape.layouts[stream].arrayStride / 4;
            const source = new Uint32Array(records.get(shape.streams[stream].owner).shadow.buffer);
            for (let i = 0; i < count; i++) {
              const base = (order ? order[i] : indexData[first + i]) * stride;
              for (let j = 0; j < stride; j++) destination[i * stride + j] = source[base + j];
            }
          },
        });
      }
      // A CPU upload callback may have retired an earlier shared stream.
      for (const borrowed of shared) borrowed.assertCurrent();
      retireReplaced(shape.owners);
      // Small spatial queries need the exact stream consumed by this draw.
      // Do not expose the shadow or read an author's pending edits. Restrict
      // the copy to a packed position or instance matrix at binding zero.
      const primary = shape.streams[0], first = primary?.attributes?.[0];
      // Program inputs are assigned by reflection. Location zero alone
      // cannot distinguish a position from a normal or a color.
      const positions = (registry === states || primary?.programPosition === true) &&
        !shared.length && first?.shaderLocation === 0 && first.format === 'float32x3';
      const packed = !shared.length && !indexRecord?.shadowStale && (
        registry === states && positions && primary.stride === 3 && !first.offset ||
        registry === instanceStates && primary?.stride === 16 && first?.shaderLocation === 5);
      // In translated ShaderLib draws the matrix may precede position.
      // Keep nonzero position locations private to this range query.
      const pos = !shared.length && matrix && shape.streams.find(s=>s.instancePosition);
      const positionSlot = pos && shape.streams.indexOf(pos);
      function residentPositions(){
        const record = positions && records.get(primary.owner);
        return record && record.buffer === vertexBuffers[0] && !record.shadowStale &&
          !indexRecord?.shadowStale && (!indexRecord || records.get(shape.indexOwner) === indexRecord) ? record : null;
      }
      current = Object.freeze({
        assertCurrent() { for (const borrowed of shared) borrowed.assertCurrent(); },
        // Invalidate cached spatial queries on actual resident writes,
        // including a partial upload whose callback subsequently throws.
        get primaryRevision() {
          const record = residentPositions();
          return record ? (record.lastUpload ?? 0) : undefined;
        },
        // Only small rigid reflectors need this proof. CPU edits without
        // an upload must not change the mirror's filtering requirements.
        constantNormal: registry === states && !shared.length && shape.vertexCount <= 64 ? () => {
          for (let i = 0; i < shape.streams.length; i++) {
            const stream = shape.streams[i];
            const normal = stream.attributes.find(a => a.shaderLocation === 1 && a.format === 'float32x3');
            if (!normal) continue;
            const resident = records.get(stream.owner);
            if (!resident || resident.buffer !== vertexBuffers[i] || resident.shadowStale) return false;
            const data = new Float32Array(resident.shadow.buffer), start = normal.offset / 4;
            const length = Math.hypot(data[start], data[start+1], data[start+2]);
            if (!(length > 0 && Number.isFinite(length))) return false;
            for (let j = 1; j < shape.vertexCount; j++) {
              const at = start + j * stream.stride;
              if (data[at] !== data[start] || data[at+1] !== data[start+1] || data[at+2] !== data[start+2]) return false;
            }
            return true;
          }
          return false;
        } : null,
        // Full rigid draws only. Project height from the referenced vertices,
        // since a tilted local box can extend far below the visible model.
        positionBounds: positions ? (upX,upY,upZ,previous) => {
          const record=residentPositions();
          if(!record)return null;
          return rigidBounds(new Float32Array(record.shadow.buffer),first.offset/4,primary.stride,shape.vertexCount,
            indexData?.subarray(0,shape.indexCount),upX,upY,upZ,previous);
        } : null,
        // Size estimate for ranking secondary views only. Never cull or
        // infer solid coverage from a sample. Include complete triangles
        // at both ends even for very large, interleaved or partial draws.
        samplePositionSpan: positions ? (start,count) => {
          const record=residentPositions();
          if(!record || !Number.isSafeInteger(start) || start<0 || !Number.isSafeInteger(count) ||
             count<3 || start+count>(indexData?shape.indexCount:shape.vertexCount))return null;
          const xyz=new Float32Array(record.shadow.buffer);
          const triangles=Math.floor(count/3), samples=Math.min(triangles,32);
          let x0=Infinity,y0=Infinity,z0=Infinity,x1=-Infinity,y1=-Infinity,z1=-Infinity;
          for(let i=0;i<samples;i++){
            const offset=start+3*Math.floor(i*(triangles-1)/Math.max(1,samples-1));
            for(let j=offset;j<offset+3;j++){
              const v=indexData?indexData[j]:j;
              if(v>=shape.vertexCount)return null;
              const k=v*primary.stride+first.offset/4;
              x0=Math.min(x0,xyz[k]);x1=Math.max(x1,xyz[k]);
              y0=Math.min(y0,xyz[k+1]);y1=Math.max(y1,xyz[k+1]);
              z0=Math.min(z0,xyz[k+2]);z1=Math.max(z1,xyz[k+2]);
            }
          }
          return Number.isFinite(x1-x0+y1-y0+z1-z0)?[x1-x0,y1-y0,z1-z0]:null;
        } : null,
        ...(pos ? {
          programInstances(clip,count,error) {
            const p=records.get(pos.owner), m=records.get(matrix.owner);
            if (!p || p.shadowStale || p.buffer!==vertexBuffers[positionSlot] ||
                !m || m.buffer!==vertexBuffers[shape.streams.indexOf(matrix)] ||
                indexRecord && (indexRecord.shadowStale || records.get(shape.indexOwner)!==indexRecord)) return null;
            return visibleInstances(m,{
              signature:shape.signature,vertexBuffers:[p.buffer],indexBuffer:indexRecord?.buffer??null,
              vertexCount:shape.vertexCount,indexCount:shape.indexCount,primaryRevision:p.lastUpload??0,indexRevision:indexRecord?.revision??0,
              positionBounds:()=>rigidBounds(new Float32Array(p.shadow.buffer),0,3,shape.vertexCount,
                indexData?.subarray(0,shape.indexCount),0,1,0),
            },clip,0,count,error);
          },
        } : {}),
        ...(registry === instanceStates && packed ? {
          // Follow the selected buffer, including a queued attribute handed
          // back to the live mesh. Reads of the CPU array would expose edits
          // outside the ranges that have actually reached the GPU.
          matrixUpload() {
            const record = records.get(primary.owner);
            return record?.buffer === vertexBuffers[0] ? record.lastUpload : undefined;
          },
          visibleInstances(shape, clip, offset, count, receivers, trialVertices, preferFine) {
            const record=records.get(primary.owner);
            return record?.buffer===vertexBuffers[0] ? visibleInstances(record, shape, clip, offset, count, 0, receivers, trialVertices, preferFine) : null;
          },
        } : {}),
        copyPrimaryFloats: packed ? destination => {
          const record = records.get(primary.owner);
          if (!record || record.buffer !== vertexBuffers[0] || record.shadowStale || record.conversion ||
              record.elementType !== Float32Array || !(destination instanceof Float32Array) ||
              destination.byteLength > record.logicalBytes || indexRecord?.shadowStale ||
              (indexRecord && records.get(shape.indexOwner) !== indexRecord)) return false;
          Float32Array.prototype.set.call(destination, new Float32Array(record.shadow.buffer, 0, destination.length));
          return true;
        } : null,
        shared: Object.freeze(shared),
        get indexRevision() { return indexRecord?.revision ?? 0; },
        get corners() {
          // A draw inside a later onUpload callback can already see accepted
          // writes, even if that callback throws and this snapshot stays live.
          // Instance updates keep their original bindings. The index cache
          // checks indexRevision separately, so only vertex writes need a new reader.
          if (corners && checkedUpload !== stats.uploads) {
            if (shape.streams.some(s => s.stepMode === 'vertex' && records.get(s.owner)?.lastUpload > checkedUpload))
              corners = Object.freeze({copy: corners.copy});
            checkedUpload = stats.uploads;
          }
          return corners;
        },
        readIndex: indexData ? i => indexData[integer(i, 0, shape.indexCount - 1, 'resident index')] : null,
        layouts: shape.layouts, signature: shape.signature, channels: shape.channels,
        vertexBuffers,
        vertexCount: shape.vertexCount, indexBuffer: indexRecord?.buffer ?? null,
        indexFormat: shape.indexFormat, indexCount: shape.indexCount, generation,
        ...(shape.instanceCapacity !== undefined ? {instanceCapacity: shape.instanceCapacity, instanced: shape.instanced} : {})});
      settled = immutable && shared.length === 0 ? current : null;
      settledShape = settled ? shape : null;
      version++; stats.updates++;
      return handle;
    } finally { busy = false; }
  }
  // Preflight, draw lookup and commit can all see the same pair of private
  // immutable views. A different settled snapshot invalidates the whole plan.
  let replacementPlans;
  function planImmutableReplacement(nextGeometry) {
    if (!immutable || settled === null || settled !== current || !settledShape ||
        disposed || terminal || busy || sourceAttributeCallbacks || !sceneOwnedBuffers ||
        !immutableSources.has(nextGeometry) || nextGeometry === geometry) return null;
    const planned = replacementPlans?.get(nextGeometry);
    if (planned?.previous === settled) return planned;
    let nextShape;
    try { nextShape = describeSource(nextGeometry, device); } catch { return null; }
    if (nextShape.signature !== current.signature || nextShape.vertexCount !== current.vertexCount ||
        nextShape.indexFormat !== current.indexFormat || nextShape.indexCount !== current.indexCount ||
        nextShape.streams.length !== settledShape.streams.length ||
        Boolean(nextShape.indexOwner) !== Boolean(settledShape.indexOwner)) return null;
    const mapping = new Map(), mappedPrev = new Set();
    const matchEntry = (prevOwner, nextEntry) => {
      if (!prevOwner || !nextEntry || nextEntry.borrowed || nextEntry.array == null) return false;
      const record = records.get(prevOwner);
      if (!record || record.borrowed || record.closed) return false;
      if (nextEntry.source.elementType !== record.elementType ||
          nextEntry.conversion?.key !== record.conversion?.key ||
          (nextEntry.divisor ?? 1) !== record.divisor ||
          nextEntry.stride !== record.stride) return false;
      const logical = residentBytes(nextEntry.source, nextEntry.conversion);
      if (logical !== record.logicalBytes) return false;
      const existing = mapping.get(nextEntry.owner);
      if (existing) return existing.record === record;
      if (mappedPrev.has(prevOwner)) return false;
      mappedPrev.add(prevOwner);
      mapping.set(nextEntry.owner, {record, entry: nextEntry, sameArray: nextEntry.array === settledShape.owners.get(prevOwner).array});
      return true;
    };
    for (let i = 0; i < settledShape.streams.length; i++) {
      if (!matchEntry(settledShape.streams[i].owner, nextShape.streams[i])) return null;
    }
    if (settledShape.indexOwner) {
      if (!matchEntry(settledShape.indexOwner, nextShape.owners.get(nextShape.indexOwner))) return null;
    }
    if (mappedPrev.size !== records.size) return null;
    const plan = {previous: settled, nextShape, mapping};
    (replacementPlans ??= new WeakMap()).set(nextGeometry, plan);
    return plan;
  }
  function arrayMatchesShadow(array, record) {
    if (record.shadowStale || record.conversion || record.divisor !== 1) return false;
    const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
    if (bytes.byteLength !== record.logicalBytes) return false;
    const shadow = record.shadow;
    for (let i = 0; i < bytes.byteLength; i++) if (bytes[i] !== shadow[i]) return false;
    return true;
  }
  function followUpload(ready) {
    if (!ready || ready === pending) return;
    pending = Promise.all([pending, ready]).then(() => {}, error => { throw stop(error); });
    pending.catch(() => {});
  }
  function splitInitialUpload(record) {
    if (record.initial?.users > 1) {
      // Keep the old lease intact until allocation succeeds. On failure
      // native() retires this handle without invalidating its siblings.
      const size = record.shadow.byteLength, shadow = new Uint8Array(size);
      record.buffer = native(() => device.createBuffer({label, size, usage: 4|8|16|32}));
      record.shadow = shadow;
      record.readonlyShadow = false;
      stats.allocations++;
    }
    leaveInitialUpload(record);
  }
  function replaceImmutable(nextGeometry) {
    const plan = planImmutableReplacement(nextGeometry);
    if (!plan) return false;
    const {nextShape, mapping} = plan;
    busy = true;
    try {
      // The immutable plan maps each record exactly once. Stage all source
      // reads first, scope only the queue writes, then notify source listeners.
      const nextRecords = new Map(), batch = mapping.size > 1 ? [] : null;
      let swapped = false, publish;
      for (const [newOwner, {record, entry, sameArray}] of mapping) {
        // New positions can share immutable indices, normals, colors and UVs.
        // The plan already compared the GPU conversion for each source array.
        // Large float streams perform an exact word comparison in write().
        const array = entry.array;
        if (!sameArray || record.shadowStale) {
          const before = record.buffer;
          splitInitialUpload(record);
          followUpload(leaveImage(record));
          const shareable = entry.stride && !record.shadowStale && !record.conversion && record.divisor === 1 &&
            array instanceof Float32Array && array.byteLength >= 16 * 1024 &&
            array.byteLength === array.buffer.byteLength && array.byteLength === record.logicalBytes;
          const image = shareable && residentImages.get(array);
          if (image && image.device === device && !image.spare) {
            image.spare = {buffer: record.buffer, shadow: record.shadow, ready: pending};
            record.image = image;
            record.buffer = image.buffer;
            record.shadow = new Uint8Array(array.buffer);
            record.readonlyShadow = true;
            record.revision++;
            followUpload(image.ready);
          } else if (array instanceof Float32Array && array.byteLength >= 64 * 1024 || !arrayMatchesShadow(array, record)) {
            write(record, array, 0, array.length, true, batch);
            if (shareable && !image && record.readonlyShadow && record.shadow.buffer === array.buffer)
              (publish ??= []).push({array, record});
          }
          if (before !== record.buffer) swapped = true;
        }
        record.version = newOwner.version;
        nextRecords.set(newOwner, record);
      }
      if (batch?.length) native(() => {
        for (let i = 0; i < batch.length; i++) batch[i]();
      });
      // Publish only issued dense writes. Sparse updates can then keep
      // trimming against each stream's own most recent uploaded image.
      if (publish) for (const {array, record} of publish) if (record.dense && !residentImages.has(array)) {
        record.image = {array, device, buffer: record.buffer, ready: pending, spare: null};
        residentImages.set(array, record.image);
      }
      records = nextRecords;
      detachListener();
      geometry = nextGeometry;
      attachListener();
      const indexRecord = nextShape.indexOwner ? records.get(nextShape.indexOwner) : null;
      const Index = nextShape.indexFormat === 'uint16' ? Uint16Array : Uint32Array;
      const indexData = indexRecord && !indexRecord.borrowed
        ? new Index(indexRecord.shadow.buffer, 0, indexRecord.logicalBytes / Index.BYTES_PER_ELEMENT) : null;
      current = Object.freeze({
        assertCurrent: current.assertCurrent,
        shared: current.shared,
        get indexRevision() { return indexRecord?.revision ?? 0; },
        corners: null,
        readIndex: indexData ? i => indexData[integer(i, 0, nextShape.indexCount - 1, 'resident index')] : null,
        layouts: nextShape.layouts, signature: nextShape.signature, channels: nextShape.channels,
        vertexBuffers: swapped ? Object.freeze(nextShape.streams.map(stream => records.get(stream.owner).buffer)) : current.vertexBuffers,
        vertexCount: nextShape.vertexCount, indexBuffer: indexRecord?.buffer ?? null,
        indexFormat: nextShape.indexFormat, indexCount: nextShape.indexCount, generation,
        ...(nextShape.instanceCapacity !== undefined ? {instanceCapacity: nextShape.instanceCapacity, instanced: nextShape.instanced} : {}),
      });
      settled = current;
      settledShape = nextShape;
      version++; stats.updates++;
      return true;
    } catch (error) {
      current = null; settled = null; settledShape = null;
      throw error;
    } finally { busy = false; }
  }
  const onDispose = () => {
    if (busy) fail('REENTRANT', 'Cannot release geometry from an upload callback');
    if (!disposed && !terminal) {
      // WebGLGeometries removes the current selectors, not every attribute
      // formerly used by this residency. A replaced attribute may still be
      // shared by another geometry and must retain its GPU-visible history.
      if (sourceAttributeCallbacks && instanceHistory && !instanceHistory.isPrivateGeometry?.(geometry)) {
        const selected = geometry.isInstancedMesh ? [geometry.instanceMatrix, geometry.instanceColor]
          : [...Object.values(geometry.attributes ?? {}), geometry.index];
        for (const attribute of selected) if (attribute) instanceHistory.forget(ownerOf(attribute));
      }
      release();
    }
  };
  let listening = false;
  function attachListener() {
    const add = geometry.addEventListener;
    if (add == null) return;
    // A source override can register the callback before throwing.
    listening = true;
    Reflect.apply(add, geometry, ['dispose', onDispose]);
  }
  function detachListener() {
    if (listening) geometry.removeEventListener?.('dispose', onDispose);
    listening = false;
  }
  const handle = Object.freeze({
    update,
    get vertexBuffer() { return readCurrent()?.vertexBuffers[0] ?? null; },
    get vertexCount() { return current?.vertexCount ?? 0; },
    get activeCount() { return geometry?.isInstancedMesh ? geometry.count : (current?.vertexCount ?? 0); },
    get version() { return version; },
    get poseVersion() { return version; },
    get bufferBytes() { return allocatedBytes; },
    get shadowBytes() { return allocatedBytes + (ranges ? ranges.bounds.byteLength+ranges.lengths.byteLength : 0); },
    get diagnostics() {
      const values = {...stats, generation, residentAttributes: records.size + detached.size,
        sharedAttributes: current?.shared.length ?? 0};
      if (registry === instanceStates) values.matrixUpload = current?.matrixUpload?.();
      return Object.freeze(values);
    },
    get disposed() { return disposed; },
    get failed() { return terminal !== null; },
    worldMatrix,
    async whenIdle(fence) {
      live(); const uploaded = pending;
      const done = fence?.device === device ? fence.done : device.queue.onSubmittedWorkDone();
      try { await waitForGpuWork(Promise.all([uploaded, done, ...(current?.shared ?? []).map(borrowed => borrowed.whenIdle(fence))]), stopped); }
      catch (error) { if (!disposed && !terminal) stop(error); throw error; }
      live();
    },
    release() { live(); onDispose(); },
    dispose() {
      if (busy) fail('REENTRANT', 'Cannot dispose during upload');
      if (!disposed) {
        releaseDeviceLoss?.(); releaseDeviceLoss = null;
        disposed = true;
        try { detachListener(); }
        finally {
          release();
          rejectStopped(new BufferGeometryGpuError('GEOMETRY_GPU_DISPOSED', 'Geometry adapter is disposed'));
        }
      }
    },
  });
  registry.set(handle, {device, get geometry() { return geometry; }, live, current: readCurrent,
    settled: () => settled !== null && settled === current,
    canReplaceImmutable: nextGeometry => planImmutableReplacement(nextGeometry) !== null,
    replaceImmutable});
  ledger?.adopt(handle, () => {
    // A material switch can discard a fixed draw's copy only if no stream
    // depends on it as the sole history of GPU-visible bytes.
    if (!sceneOwnedBuffers || !sourceAttributeCallbacks || !instanceHistory || detached.size) return false;
    for (const [owner, record] of records)
      if (!record.borrowed && !record.releasePrivate && !restorable(owner)) return false;
    return true;
  });
  releaseDeviceLoss = subscribeGpuDeviceLoss(device.lost,
    info => { if (!disposed) stop(new BufferGeometryGpuError('GEOMETRY_GPU_LOST', info?.message || 'Device lost')); },
    error => { if (!disposed) stop(error); });
  try { update({maxAdditionalBytes: maxInitialBytes}); attachListener(); }
  catch (error) {
    try { handle.dispose(); } catch { /* Keep the original setup failure. */ }
    throw error;
  }
  return handle;
}

/** Source-program attribute residency: every attribute a compiled program reads
 * (reflection.attributes: {name, location, locations, components}) is taken from
 * geometry.attributes by name, at the program's location, with the same upload,
 * version, range and conversion contract as ordinary geometry. Instanced
 * attributes use stepMode 'instance'. meshPerAttribute > 1 repeats complete
 * records during versioned uploads, bounded by the existing GPU/shadow budgets;
 * matrix attributes keep one location per column. Divisors and expanded strides
 * are residency configuration: replace the attribute or release before changing
 * them. Released CPU arrays remain usable until the next required upload.
 * Attributes the geometry lacks are reported in
 * `missing` so the renderer binds GL's constant (0, 0, 0, 1) default instead. */
function describeProgram(program, attributeTypes, topology, privateAttribute) {
  return (geometry, device) => {
    const attributes = geometry?.attributes;
    if (!attributes) fail('SHAPE', 'Expected a BufferGeometry');
    // Programs read morph targets from WebGLMorphtargets' texture, not streams.
    const owners = new Map(), missing = [];
    const instanced = geometry.isInstancedBufferGeometry === true;
    let vertexCount = attributes.position || geometry.vertexCount !== undefined
      ? integer(attributes.position?.count ?? geometry.vertexCount, 0, 0xffffffff, 'vertex count') : null, instanceCapacity = Infinity;
    for (const a of program) {
      const usePrivate = privateAttribute && privateAttribute.name === a.name;
      const attribute = usePrivate ? privateAttribute.attribute : attributes[a.name];
      const integerInput = a.scalar !== 'float';
      if (!attribute) {
        if (integerInput) fail('FORMAT', `Integer attribute ${a.name} is missing; its GL default has no float constant stream`);
        for (let k = 0; k < a.locations; k++) missing.push(a.location + k);
        continue;
      }
      const owner = ownerOf(attribute), source = sourceArray(owner), array = source.array;
      // WebGL selects IPointer through gpuType; source WebGPU instead derives
      // integer inputs from the typed array and normalization. The native
      // builder has already reflected that type (including ordinary Uint16
      // skinIndex attributes), without changing the public attribute's gpuType.
      const intType = attributeTypes === 'webgpu' ? integerInput : attribute.gpuType === INT_TYPE;
      if (integerInput !== intType) fail('FORMAT', integerInput ? `Integer attribute ${a.name} needs gpuType IntType` : `Attribute ${a.name} has gpuType IntType but the program reads floats`);
      if (intType && (attribute.normalized === true || attribute.isFloat16BufferAttribute === true)) fail('FORMAT', `Integer attribute ${a.name} cannot be normalized or half-float`);
      const borrowed = isComputeAttribute(owner) ? computeAttributeSnapshot(device, owner, {integer: intType}) : null;
      const nativeHalf = attributeTypes === 'webgpu' && attribute.isFloat16BufferAttribute === true;
      if (nativeHalf && (borrowed || attribute.isInterleavedBufferAttribute || attribute.normalized !== false ||
          !(source.kind instanceof Uint32Array) || ![2, 4].includes(attribute.itemSize)))
        fail('FORMAT', 'Native half wrappers require source-promoted Uint32 vec2/vec4 storage');
      // r186 promotes the wrapper's public array to Uint32, but still reads
      // half-word vertex formats with the promoted stride. Keep those bytes
      // and formats intact; converting each Uint16 value would change pixels.
      const packed = attributeTypes === 'webgpu' && !borrowed && immutableSources.has(geometry) &&
        a.locations === 1 && !attribute.isInterleavedBufferAttribute && attribute.normalized === true
        ? nativeNormalizedVector(source, attribute.itemSize) : null;
      const conversion = packed ?? (borrowed || nativeHalf ? null : intType ? integerConversionOf(source.kind, a.scalar) :
        conversionOf(source.kind, attribute.normalized === true, attribute.isFloat16BufferAttribute === true));
      const perInstance = attribute.isInstancedBufferAttribute === true || owner.isInstancedInterleavedBuffer === true;
      // The pinned WebGPU backend uses instance step mode directly and ignores
      // meshPerAttribute. Repetition belongs only to the WebGL program route.
      const divisor = perInstance && attributeTypes !== 'webgpu'
        ? integer(owner.meshPerAttribute ?? attribute.meshPerAttribute, 1, 0xffffffff, 'meshPerAttribute') : 1;
      const itemSize = integer(attribute.itemSize, 1, 16, 'item size');
      if (borrowed && divisor !== 1) fail('FORMAT', 'Shared program attributes require instance divisor one');
      if (borrowed && intType && ((a.scalar === 'uint' && borrowed.scalar !== Uint32Array) || (a.scalar === 'int' && borrowed.scalar !== Int32Array)))
        fail('FORMAT', `Shared integer attribute ${a.name} storage signedness must match its shader input`);
      const columns = a.locations, width = a.locations > 1 || borrowed ? a.components : Math.min(itemSize, 4);
      if (borrowed && (!Number.isSafeInteger(width) || width < 1 || width > 4 || width > itemSize)) fail('SHAPE', 'Program input exceeds the shared attribute width');
      if (columns > 1 && itemSize !== columns * a.components) fail('SHAPE', `Matrix attribute ${a.name} needs itemSize ${columns * a.components}`);
      if (columns === 1 && itemSize > 4) fail('SHAPE', `Attribute ${a.name} itemSize exceeds a vector`);
      const stride = borrowed ? borrowed.arrayStride / 4 : attribute.isInterleavedBufferAttribute ? integer(owner.stride, itemSize, 512, 'stride') : itemSize;
      const offset = attribute.isInterleavedBufferAttribute ? integer(attribute.offset, 0, stride - itemSize, 'attribute offset') : 0;
      const count = integer(attribute.count, 0, 0xffffffff, 'attribute count');
      if (count && (count - 1) * stride + offset + itemSize > source.length) fail('SHAPE', 'Attribute count exceeds storage');
      if (perInstance) instanceCapacity = Math.min(instanceCapacity, integer(count * divisor, 0, 0xffffffff, 'instance capacity'));
      else vertexCount = vertexCount === null ? count : Math.min(vertexCount, count);
      let entry = owners.get(owner);
      if (!entry) owners.set(owner, entry = {owner, array, source, stride, divisor, attributes: [], requiredBytes: 0, conversion, borrowed, stepMode: perInstance ? 'instance' : 'vertex'});
      if (entry.stride !== stride || entry.divisor !== divisor || entry.stepMode !== (perInstance ? 'instance' : 'vertex')) fail('SHAPE', 'Shared attributes require one stride, divisor and step mode');
      if (entry.conversion?.key !== conversion?.key) fail('FORMAT', 'Attributes sharing interleaved storage require one conversion profile');
      if (attributeTypes === 'webgl' && a.name === 'position' && a.location === 0 &&
          columns === 1 && !perInstance && !conversion && !usePrivate)
        entry.programPosition = true;
      if (attributeTypes==='webgl' && !conversion && !usePrivate && !offset && !integerInput) {
        if (a.name==='position' && !perInstance && stride===3 && itemSize===3) entry.instancePosition=true;
        if (a.name==='instanceMatrix' && perInstance && columns===4 && stride===16 && divisor===1) {
          entry.instanceMatrix=true;
          entry.directMatrix=owner===attribute;
        }
      }
      entry.requiredBytes = Math.max(entry.requiredBytes, packed ? count * packed.arrayStride :
        count ? ((count - 1) * stride + offset + itemSize) * 4 : 0);
      for (let k = 0; k < columns; k++)
        entry.attributes.push({shaderLocation: a.location + k, offset: (offset + k * width) * 4,
          format: packed?.format ?? (nativeHalf ? 'float16' : intType ? (a.scalar === 'uint' ? 'uint32' : 'sint32') : 'float32') + (width === 1 ? '' : 'x' + width)});
    }
    const index = geometry.index ?? null;
    let indexOwner = null, indexFormat = null, indexCount = 0;
    if (index) {
      if (index.isInterleavedBufferAttribute || index.itemSize !== 1 || index.normalized) fail('SHAPE', 'Expected scalar non-interleaved indices');
      const source = sourceArray(index), borrowed = isComputeAttribute(index) ? computeAttributeSnapshot(device, index, {index: true}) : null;
      if (borrowed) {
        indexOwner = index; indexFormat = borrowed.indexFormat; indexCount = integer(index.count, 0, borrowed.count, 'index count');
        if (owners.has(index)) fail('SHAPE', 'Index and vertex source identities must be distinct');
        owners.set(index, {owner: index, array: source.array, source, stride: 0, attributes: [], requiredBytes: indexCount * 4, conversion: null, borrowed});
      } else {
        const profile = indexProfile(source.kind, attributeTypes, topology);
        indexOwner = index; indexFormat = profile.format;
        indexCount = integer(index.count, 0, source.length, 'index count');
        if (owners.has(index)) fail('SHAPE', 'Index and vertex source identities must be distinct');
        owners.set(index, {owner: index, array: source.array, source, stride: 0, attributes: [], requiredBytes: indexCount * profile.bytes, conversion: profile.conversion});
      }
    }
    const streams = [...owners.values()].filter(e => e.stride !== 0);
    streams.sort((x, y) => Math.min(...x.attributes.map(v => v.shaderLocation)) - Math.min(...y.attributes.map(v => v.shaderLocation)));
    const layouts = Object.freeze(streams.map(e => Object.freeze({arrayStride: e.conversion?.arrayStride ?? e.stride * 4, stepMode: e.stepMode,
      attributes: Object.freeze(e.attributes.sort((x, y) => x.shaderLocation - y.shaderLocation).map(Object.freeze))})));
    // r186 renderBufferDirect: without index or position, the draw range alone
    // bounds the vertex count (an infinite range draws nothing).
    if (vertexCount === null) {
      const r = geometry.drawRange;
      vertexCount = r && Number.isSafeInteger(r.count) ? integer(r.count, 0, 0xffffffff, 'draw-range count') + integer(r.start, 0, 0xffffffff, 'draw-range start') : 0;
    }
    return {owners, streams, layouts, signature: JSON.stringify([layouts, missing]), channels: Object.freeze({missing: Object.freeze(missing)}),
      vertexCount, instanced, instanceCapacity, indexOwner, indexFormat, indexCount};
  };
}
const programStates = new WeakMap();
export function createGpuProgramGeometry(device, geometry, programAttributes, options) {
  const attributeTypes = options?.attributeTypes ?? 'webgl';
  if (!['webgl', 'webgpu'].includes(attributeTypes)) fail('FORMAT', 'Program attributes require source WebGL or WebGPU type semantics');
  const handle = createResidency(device, geometry, {...options, sourceAttributeCallbacks: attributeTypes === 'webgl'},
    describeProgram(programAttributes, attributeTypes, options?.topology, options?.privateAttribute), range, programStates);
  return handle;
}
// Source identity survives a residency release. Looking it up must not read
// live draw ranges or require an uploaded snapshot during preparation.
export function programGeometrySource(handle, device) {
  const state = programStates.get(handle);
  return state && state.device === device ? state.geometry : null;
}
/** Program-geometry snapshot: buffers/layouts plus GL's missing constant locations. */
export function programGeometrySnapshot(handle, device) {
  const state = programStates.get(handle);
  if (!state) fail('SHAPE', 'Expected a program geometry residency');
  if (state.device !== device) fail('DEVICE', 'Geometry belongs to a different device');
  state.live();
  const snapshot = state.current();
  if (!snapshot) fail('RELEASED', 'Call geometry.update() after releasing residency');
  snapshot.assertCurrent?.();
  if (!state.settled?.()) {
    // The live program layout always includes instance capacity. Copy it
    // directly instead of enumerating this frozen record for every caster.
    // Read the revision and corner getters *now*, even on a shared buffer.
    return range(state.geometry, snapshot.indexBuffer ? snapshot.indexCount : snapshot.vertexCount, {
      assertCurrent:snapshot.assertCurrent, primaryRevision:snapshot.primaryRevision,
      positionBounds:snapshot.positionBounds, samplePositionSpan:snapshot.samplePositionSpan,
      copyPrimaryFloats:snapshot.copyPrimaryFloats, programInstances:snapshot.programInstances, shared:snapshot.shared,
      indexRevision:snapshot.indexRevision, corners:snapshot.corners, readIndex:snapshot.readIndex,
      layouts:snapshot.layouts, signature:snapshot.signature, channels:snapshot.channels,
      vertexBuffers:snapshot.vertexBuffers, vertexCount:snapshot.vertexCount, indexBuffer:snapshot.indexBuffer,
      indexFormat:snapshot.indexFormat, indexCount:snapshot.indexCount, generation:snapshot.generation,
      instanceCapacity:snapshot.instanceCapacity, instanced:snapshot.instanced,
      source:state.geometry,
    });
  }
  // A settled immutable source has one snapshot per accepted residency state.
  let settled = settledSnapshots.get(snapshot);
  if (!settled) {
    settled = Object.freeze(range(state.geometry, snapshot.indexBuffer ? snapshot.indexCount : snapshot.vertexCount,
      {...snapshot, source: state.geometry}));
    settledSnapshots.set(snapshot, settled);
  }
  return settled;
}
export function canReplaceImmutableProgramGeometry(handle, device, nextGeometry) {
  const state = programStates.get(handle);
  return Boolean(state && state.device === device && state.canReplaceImmutable?.(nextGeometry));
}
export function replaceImmutableProgramGeometry(handle, device, nextGeometry) {
  const state = programStates.get(handle);
  if (!state || state.device !== device) return false;
  return state.replaceImmutable?.(nextGeometry) === true;
}
const settledSnapshots = new WeakMap();

/** Ordinary vertex/index residency. Instance streams have a separate identity
 * and budget so many InstancedMeshes may borrow one shared geometry allocation. */
export function createGpuBufferGeometry(device, geometry, options) {
  return createResidency(device, geometry, options);
}

function describeInstances(source, device) {
  if (!source?.isInstancedMesh || source.morphTexture != null)
    fail('SHAPE', 'Expected a rigid InstancedMesh without per-instance morph textures');
  const owners = new Map(), streams = [];
  let capacity = 0xffffffff;
  for (const [name, width, location] of [['instanceMatrix',16,5], ['instanceColor',3,9]]) {
    const owner = source[name];
    if (name === 'instanceColor' && owner === null) continue;
    const shared = isComputeAttribute(owner), stride = shared ? owner.itemSize : width;
    if (!owner?.isInstancedBufferAttribute || owner.isInterleavedBufferAttribute ||
        owner.meshPerAttribute !== 1 || (owner.itemSize !== width && !(shared && width === 3 && stride === 4)) || owner.normalized)
      fail('SHAPE', `Expected an ordinary ${name} InstancedBufferAttribute`);
    const storageSource = sourceArray(owner), array = storageSource.array;
    if (!(storageSource.kind instanceof Float32Array) || owner.isFloat16BufferAttribute)
      fail('FORMAT', 'Instance streams require non-normalized Float32 attributes');
    const borrowed = shared && device ? computeAttributeSnapshot(device, owner) : null;
    const count = integer(owner.count, 0, 0xffffffff, 'instance attribute count');
    if (count * stride !== storageSource.length) fail('SHAPE', 'Instance count does not match storage');
    capacity = Math.min(capacity, count);
    const attributes = width === 16
      ? [0,1,2,3].map(i => ({shaderLocation: location+i, offset: i*16, format: 'float32x4'}))
      : [{shaderLocation: location, offset: 0, format: 'float32x3'}];
    const entry = {owner, array, source: storageSource,
      stride, requiredBytes: storageSource.byteLength, attributes, borrowed};
    owners.set(owner, entry); streams.push(entry);
  }
  integer(source.count, 0, capacity, 'active instance count');
  const layouts = Object.freeze(streams.map(e => Object.freeze({arrayStride: e.stride*4,
    stepMode: 'instance', attributes: Object.freeze(e.attributes.map(Object.freeze))})));
  return {owners, streams, layouts, signature: JSON.stringify(layouts),
    channels: Object.freeze({instanced: true, instanceColor: source.instanceColor !== null}),
    vertexCount: capacity, indexOwner: null, indexFormat: null, indexCount: 0};
}
/** Read source layout/count metadata without allocation, uploads or callbacks.
 * Scene admission uses the same description as native residency, before writes.
 * This is not a GPU handle and cannot be passed to the renderer as one. */
export function inspectInstanceAttributes(source) {
  const shape = describeInstances(source);
  return Object.freeze({signature: shape.signature, capacity: shape.vertexCount,
    instanceCount: source.count, channels: shape.channels});
}
function instanceRange(source, capacity) {
  return {first: 0, count: integer(source.count, 0, capacity, 'active instance count')};
}
/** Own source matrix/RGB buffers, not the mesh, geometry, arrays or device.
 * The exact geometry uploader also governs first-use, version/range, callback,
 * failure, disposal and peak-allocation semantics here. No matrix repacking or
 * per-instance frame traversal is introduced. count is live and independent of
 * upload versions; changing stream layout requires material re-registration. */
export function createGpuInstanceAttributes(device, source, options) {
  return createResidency(device, source, options, describeInstances, instanceRange, instanceStates);
}
export function instanceAttributesSnapshot(handle, device) {
  const state = instanceStates.get(handle);
  if (!state) fail('SHAPE', 'Expected an instance residency handle');
  if (state.device !== device) fail('DEVICE', 'Instances belong to a different device');
  state.live();
  const snapshot = state.current();
  if (!snapshot) fail('RELEASED', 'Call instances.update() after releasing residency');
  snapshot.assertCurrent?.();
  const instanceCount = instanceRange(state.geometry, snapshot.vertexCount).count;
  const previous = drawSnapshots.get(snapshot);
  if (previous && Object.is(previous.instanceCount, instanceCount)) return previous;
  const draw = Object.freeze({...snapshot, instanceCount});
  drawSnapshots.set(snapshot, draw);
  return draw;
}
