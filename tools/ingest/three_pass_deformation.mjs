/** Ordinary source deformation inputs for queued WebGL scene passes. Like the
 * PMREM scene capture, private skeletons retain bone worlds and inverse binds
 * and use the pinned Skeleton methods; no alternative skinning math is used. */
const accessor = Symbol('accessor');
const data = (object, key) => {
  for (let owner = object; owner; owner = Object.getPrototypeOf(owner)) {
    const descriptor = Object.getOwnPropertyDescriptor(owner, key);
    if (descriptor) return Object.hasOwn(descriptor, 'value') ? descriptor.value : accessor;
  }
};
const dataOnly = object => {
  if (object === null || typeof object !== 'object') return false;
  const getDescriptor = Object.getOwnPropertyDescriptor, keys = Reflect.ownKeys(object);
  let valid = true;
  // Preserve every proxy probe, even after refusal. Object.values on the
  // descriptor map included hidden string keys but skipped symbols.
  for (let i = 0; i < keys.length; i++) {
    const key = keys[i], descriptor = getDescriptor(object, key);
    if (descriptor && typeof key === 'string' && !Object.hasOwn(descriptor, 'value')) valid = false;
  }
  return valid;
};
const ordinaryArray = (array, maximum) => {
  if (!Array.isArray(array) || Object.getPrototypeOf(array) !== Array.prototype || array.length > maximum) return false;
  const getDescriptor = Object.getOwnPropertyDescriptor, keys = Reflect.ownKeys(array);
  let dense = 0, descriptors;
  // Finish every proxy probe before the per-index length reads. A dense data
  // prefix must sort first in the descriptor map, even for reordered proxy keys.
  for (let i = 0; i < keys.length; i++) {
    const key = keys[i], descriptor = getDescriptor(array, key);
    if (!descriptor) continue;
    if (!descriptors && key === `${dense}` && Object.hasOwn(descriptor, 'value')) dense++;
    else if (key !== 'length' || !Object.hasOwn(descriptor, 'value')) (descriptors ??= Object.create(null))[key] = descriptor;
  }
  for (let i = 0; i < dense; i++) if (!(i < array.length)) return false;
  return !descriptors || Reflect.ownKeys(descriptors).every(key => typeof key === 'string' &&
    (key === 'length' || /^(0|[1-9][0-9]*)$/.test(key) && Number(key) < array.length) && Object.hasOwn(descriptors[key], 'value'));
};
const typed = new Set([Float32Array, Float64Array, Int8Array, Uint8Array, Uint8ClampedArray, Int16Array, Uint16Array,
  Int32Array, Uint32Array, ...(typeof Float16Array === 'function' ? [Float16Array] : [])].map(Type => Type.prototype));
const fixedArray = array => typed.has(Object.getPrototypeOf(array ?? {})) &&
  !['buffer', 'byteOffset', 'byteLength', 'length', 'constructor', 'slice', 'subarray'].some(key => Object.hasOwn(array, key)) &&
  array.buffer instanceof ArrayBuffer && !array.buffer.resizable;
const ordinaryMatrix = (T, value) => value instanceof T.Matrix4 && dataOnly(value) &&
  ordinaryArray(data(value, 'elements'), 16) && data(value, 'elements').length === 16 &&
  data(value, 'elements').every(component => typeof component === 'number');
const componentPrototype = (T, attribute) => attribute instanceof T.InterleavedBufferAttribute ? T.InterleavedBufferAttribute.prototype :
  attribute instanceof T.Float16BufferAttribute ? T.Float16BufferAttribute.prototype : T.BufferAttribute.prototype;
const ordinaryComponents = (T, attribute) => ['getX', 'getY', 'getZ', 'getW'].every(key =>
  data(attribute, key) === componentPrototype(T, attribute)[key]);
function ordinaryAttribute(T, attribute, widths, vertexCount) {
  const interleaved = attribute instanceof T.InterleavedBufferAttribute;
  const owner = interleaved ? data(attribute, 'data') : attribute;
  if (!(attribute instanceof T.BufferAttribute) && !interleaved || !dataOnly(attribute) || !dataOnly(owner)) return false;
  const width = data(attribute, 'itemSize'), count = data(owner, 'count'), array = data(owner, 'array');
  const stride = interleaved ? data(owner, 'stride') : width, offset = interleaved ? data(attribute, 'offset') : 0;
  return widths.includes(width) && count === vertexCount && fixedArray(array) &&
    Number.isSafeInteger(stride) && stride >= width && Number.isSafeInteger(offset) && offset >= 0 && offset + width <= stride &&
    count * stride <= array.length && ordinaryComponents(T, attribute);
}

// setMorphAt stores one base influence followed by the target weights in each
// row. The shared sampled owner retains its versioned bytes; this guard only
// admits ordinary source descriptors and never calls texture/application code.
export function isOrdinaryPassMorphTexture(T, texture) {
  const source = data(texture, 'source'), image = data(source, 'data');
  return Object.getPrototypeOf(texture ?? {}) === T.DataTexture.prototype && dataOnly(texture) && dataOnly(source) && dataOnly(image) &&
    data(texture, 'onUpdate') === null && data(texture, 'addEventListener') === T.EventDispatcher.prototype.addEventListener &&
    data(texture, 'removeEventListener') === T.EventDispatcher.prototype.removeEventListener &&
    data(texture, 'clearUpdateRanges') === T.Texture.prototype.clearUpdateRanges && ordinaryArray(data(texture, 'updateRanges'), 1048576);
}
function ordinaryInstanceMorph(T, object, morphCount) {
  const texture = data(object, 'morphTexture'), source = data(texture, 'source'), image = data(source, 'data');
  if (!isOrdinaryPassMorphTexture(T, texture)) return false;
  const pixels = data(image, 'data'), width = data(image, 'width'), height = data(image, 'height');
  return morphCount > 0 && width === morphCount + 1 && Number.isSafeInteger(height) && height > 0 && height >= data(object, 'count') &&
    fixedArray(pixels) && Object.getPrototypeOf(pixels) === Float32Array.prototype && pixels.length === width * height &&
    data(texture, 'format') === T.RedFormat && data(texture, 'type') === T.FloatType && data(texture, 'internalFormat') === null &&
    data(texture, 'minFilter') === T.NearestFilter && data(texture, 'magFilter') === T.NearestFilter &&
    data(texture, 'wrapS') === T.ClampToEdgeWrapping && data(texture, 'wrapT') === T.ClampToEdgeWrapping && data(texture, 'anisotropy') === 1 &&
    ordinaryArray(data(texture, 'updateRanges'), 0) &&
    ordinaryArray(data(texture, 'mipmaps'), 0) && !data(texture, 'generateMipmaps') && !data(texture, 'flipY') &&
    !data(texture, 'premultiplyAlpha') && data(texture, 'unpackAlignment') === 1 && data(texture, 'colorSpace') === T.NoColorSpace &&
    data(source, 'dataReady') === true && Number.isSafeInteger(data(source, 'version')) && data(source, 'version') >= 0 &&
    Number.isSafeInteger(data(texture, 'version')) && data(texture, 'version') >= 0;
}

/** Descriptor-only admission: do not run an application getter, component
 * reader or Skeleton.update merely to decide whether capture is possible. */
export function isOrdinaryPassDeformation(T, object, {maxValues = 1048576} = {}) {
  const geometry = data(object, 'geometry'), skinned = data(object, 'isSkinnedMesh') === true;
  const instanced = data(object, 'isInstancedMesh') === true;
  if (geometry === undefined) return !skinned;
  const attributes = data(geometry, 'attributes'), morphs = data(geometry, 'morphAttributes');
  if (!dataOnly(attributes) || !dataOnly(morphs)) return false;
  const position = data(attributes, 'position'), positionOwner = data(position, 'isInterleavedBufferAttribute') === true ? data(position, 'data') : position;
  const vertexCount = data(positionOwner, 'count');
  const morphList = data(morphs, 'position') ?? data(morphs, 'normal') ?? data(morphs, 'color');
  const morphCount = morphList === undefined ? 0 : data(morphList, 'length');
  if (instanced && (morphCount || data(object, 'morphTexture') !== null) && !ordinaryInstanceMorph(T, object, morphCount)) return false;
  if (morphCount) {
    const influences = data(object, 'morphTargetInfluences');
    if (!Number.isSafeInteger(vertexCount) || vertexCount < 1 || !ordinaryArray(morphList, maxValues) ||
        !instanced && (!ordinaryArray(influences, maxValues) || influences.length !== morphCount || influences.some(value => typeof value !== 'number')) ||
        Object.keys(morphs).some(name => !['position', 'normal', 'color'].includes(name))) return false;
    // Match the PMREM capture's ordinary source position-target contract.
    if (!ordinaryArray(data(morphs, 'position'), maxValues) || data(morphs, 'position').length !== morphCount) return false;
    for (const name of Object.keys(morphs)) {
      const list = data(morphs, name);
      if (!ordinaryArray(list, maxValues) || list.length !== morphCount ||
          list.some(attribute => !ordinaryAttribute(T, attribute, name === 'color' ? [3, 4] : [3], vertexCount))) return false;
    }
  }
  if (!skinned) return true;
  const skeleton = data(object, 'skeleton');
  if (Object.getPrototypeOf(object) !== T.SkinnedMesh.prototype || Object.getPrototypeOf(skeleton ?? {}) !== T.Skeleton.prototype ||
      !dataOnly(skeleton) || data(skeleton, 'update') !== T.Skeleton.prototype.update ||
      data(skeleton, 'computeBoneTexture') !== T.Skeleton.prototype.computeBoneTexture ||
      ![T.AttachedBindMode, T.DetachedBindMode].includes(data(object, 'bindMode')) ||
      !ordinaryMatrix(T, data(object, 'bindMatrix')) || !ordinaryMatrix(T, data(object, 'bindMatrixInverse')) ||
      data(object, 'getVertexPosition') !== T.SkinnedMesh.prototype.getVertexPosition ||
      data(object, 'applyBoneTransform') !== T.SkinnedMesh.prototype.applyBoneTransform ||
      !ordinaryAttribute(T, data(attributes, 'skinIndex'), [4], vertexCount) ||
      !ordinaryAttribute(T, data(attributes, 'skinWeight'), [4], vertexCount)) return false;
  const bones = data(skeleton, 'bones'), inverses = data(skeleton, 'boneInverses');
  if (!ordinaryArray(bones, maxValues) || !bones.length || !ordinaryArray(inverses, maxValues) || inverses.length !== bones.length) return false;
  for (let index = 0; index < bones.length; index++) {
    const bone = bones[index];
    if (Object.getPrototypeOf(bone ?? {}) !== T.Bone.prototype || !dataOnly(bone) ||
        !ordinaryMatrix(T, data(bone, 'matrixWorld')) || !ordinaryMatrix(T, inverses[index])) return false;
  }
  const palette = data(skeleton, 'boneMatrices'), texture = data(skeleton, 'boneTexture');
  const size = Math.max(4, Math.ceil(Math.sqrt(bones.length * 4) / 4) * 4);
  if (!fixedArray(palette) || Object.getPrototypeOf(palette) !== Float32Array.prototype ||
      palette.length < bones.length * 16 || palette.length > size * size * 4) return false;
  if (texture !== null) {
    const source = data(texture, 'source'), image = data(source, 'data');
    if (Object.getPrototypeOf(texture ?? {}) !== T.DataTexture.prototype || !dataOnly(texture) || !dataOnly(source) || !dataOnly(image) ||
        data(image, 'data') !== palette || data(image, 'width') !== size || data(image, 'height') !== size || palette.length !== size * size * 4 ||
        data(texture, 'format') !== T.RGBAFormat || data(texture, 'type') !== T.FloatType || data(texture, 'internalFormat') !== null ||
        !ordinaryArray(data(texture, 'updateRanges'), 0) || data(texture, 'onUpdate') !== null || data(source, 'dataReady') !== true ||
        data(texture, 'flipY') || data(texture, 'premultiplyAlpha') || data(texture, 'colorSpace') !== T.NoColorSpace ||
        data(texture, 'generateMipmaps') || !ordinaryArray(data(texture, 'mipmaps'), 0) || data(texture, 'unpackAlignment') !== 1 ||
        data(texture, 'minFilter') !== T.NearestFilter || data(texture, 'magFilter') !== T.NearestFilter) return false;
  }
  return true;
}

export function createThreePassSkeletons(T, history = {}) {
  let states = new WeakMap();
  const active = new Set(); let closed = false;
  // Keep only small private palette textures between animation callbacks.
  // A new texture would invalidate every program that samples this skeleton.
  // Never retain a captured pose or lend the texture to a different skeleton.
  const idle = new Map(), maxIdle = 8, maxSide = 64;
  const fields = values => Object.fromEntries(Object.entries(values).map(([key, value]) => [key,
    {value, writable: true, configurable: true, enumerable: true}]));
  const fail = () => { throw Object.assign(new Error('F3D_RENDERER_UNSUPPORTED: A queued skeleton was released before submission'), {code: 'F3D_RENDERER_UNSUPPORTED'}); };
  const retire = state => {
    state.view.boneTexture?.dispose(); state.view.boneTexture = null;
    state.view.bones = []; state.view.boneInverses = []; state.view.boneMatrices = null;
  };
  return {
    capture(source) {
      if (closed) fail();
      // A reused Skeleton may already have a new public bone texture while
      // the last draw using its previous one is still waiting for the GPU.
      const lifetime = source.boneTexture && history.watchTexture?.(source.boneTexture);
      const owner = lifetime ?? source;
      let state = states.get(owner);
      if (!state) {
        const view = Object.create(T.Skeleton.prototype, fields({uuid: source.uuid, bones: [], boneInverses: [], boneMatrices: null, boneTexture: null,
          computeBoneTexture() {
            if (closed || !state.references) fail();
            return T.Skeleton.prototype.computeBoneTexture.call(this);
          }}));
        state = {view, references: 0}; states.set(owner, state);
        lifetime?.releases.add(() => {
          idle.get(state)?.dispose();
          idle.delete(state);
        });
      }
      const view = state.view; state.references++; active.add(state);
      const bones = source.bones.map(bone => Object.create(T.Bone.prototype, fields({matrixWorld: new T.Matrix4().copy(bone.matrixWorld)})));
      const boneInverses = source.boneInverses.map(matrix => new T.Matrix4().copy(matrix));
      const size = Math.max(4, Math.ceil(Math.sqrt(bones.length * 4) / 4) * 4);
      const palette = new Float32Array(size * size * 4); palette.set(source.boneMatrices);
      // The source already created the DataTexture and Source at projection.
      // Repeating those constructors here consumes application UUIDs. Keep a
      // private upload identity, version, listeners and pixels for this pose.
      const current = view.boneTexture ?? idle.get(state);
      let initial;
      if (source.boneTexture && current?.image.width !== size) {
        const original = source.boneTexture;
        const input = Object.create(T.TextureSource.prototype, fields({...original.source, id: original.source.id,
          data: {data: palette, width: size, height: size}}));
        initial = Object.create(T.DataTexture.prototype, fields({...original, id: original.id, source: input,
          _listeners: undefined, updateRanges: [], mipmaps: []}));
      }
      let released = false;
      return {view,
        install() {
          if (closed || released) fail();
          if (idle.has(state)) {
            view.boneTexture = idle.get(state);
            idle.delete(state);
          }
          const texture = view.boneTexture;
          if (texture && texture.image.width !== size) {
            texture.dispose(); view.boneTexture = null;
          } else if (texture && texture.image.data !== palette) {
            texture.image.data = palette; texture.needsUpdate = true;
          }
          if (!view.boneTexture && initial) {
            view.boneTexture = initial;
            // Only the public palette counts as a WebGL texture.
            if (history.watchTexture) history.watchTexture(initial).projectImage = null;
          }
          view.bones = bones; view.boneInverses = boneInverses; view.boneMatrices = palette;
        },
        safe: () => data(source, 'update') === T.Skeleton.prototype.update &&
          data(source, 'computeBoneTexture') === T.Skeleton.prototype.computeBoneTexture,
        release() {
          if (released) return;
          released = true;
          if (--state.references === 0) {
            const texture = view.boneTexture;
            if (!closed && !lifetime?.retired && texture && texture.image.width <= maxSide) {
              view.boneTexture = null;
              texture.image.data = null;
              idle.set(state, texture);
              if (idle.size > maxIdle) {
                const oldest = idle.keys().next().value;
                idle.get(oldest).dispose(); idle.delete(oldest);
              }
            }
            retire(state); active.delete(state);
          }
        },
      };
    },
    dispose() {
      if (closed) return;
      closed = true;
      for (const state of active) retire(state);
      for (const texture of idle.values()) texture.dispose();
      active.clear(); idle.clear(); states = new WeakMap();
    },
  };
}
