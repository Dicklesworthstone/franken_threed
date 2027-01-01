import {isOrdinaryPassDeformation} from './three_pass_deformation.mjs';
import {fixedTexturePixelType, isThreeTextureSource} from './three_textures.mjs';
import {hasFixedShaderValue, unrelatedThreeLitInput} from './three_node_program.mjs';

/** Per-request values for ordinary fixed-path materials.
 * Source identities remain cache/disposal keys; only callback-free value data is
 * copied. Queued UV maps keep a separate upload input under the public
 * texture identity. Native bindings continue to own their own histories.
 */
export class ThreeMaterialSnapshotError extends Error {
  constructor(code, message) {
    super(`THREE_MATERIAL_SNAPSHOT_${code}: ${message}`);
    this.name = 'ThreeMaterialSnapshotError'; this.code = `THREE_MATERIAL_SNAPSHOT_${code}`;
  }
}
const fail = (code, message) => { throw new ThreeMaterialSnapshotError(code, message); };

// Inspect eligibility without advancing an application's accessor or callback.
const accessor = Symbol('accessor');
const data = (object, key) => {
  for (let current = object; current; current = Object.getPrototypeOf(current)) {
    const descriptor = Object.getOwnPropertyDescriptor(current, key);
    if (descriptor) return Object.hasOwn(descriptor, 'value') ? descriptor.value : accessor;
  }
};
const dataOnly = object => {
  const source = object == null ? object : Object(object);
  const getDescriptor = Object.getOwnPropertyDescriptor, keys = Reflect.ownKeys(source);
  let valid = true;
  // Preserve every proxy descriptor trap, even after a refusal. Object.values
  // on the old descriptor map included hidden string keys but skipped symbols.
  for (let i = 0; i < keys.length; i++) {
    const key = keys[i], descriptor = getDescriptor(source, key);
    if (descriptor && typeof key === 'string' && !Object.hasOwn(descriptor, 'value')) valid = false;
  }
  return valid;
};

const functionSource = Function.prototype.toString, physicalSources = new WeakMap();
const compactFunctionSource = value => functionSource.call(value).replace(/\s+/g, '');
function materialSelectionDataOnly(three, material) {
  const getDescriptor = Object.getOwnPropertyDescriptor, keys = Reflect.ownKeys(material);
  let descriptor, physical, ior, valid = true;
  // Include symbols and finish all proxy traps even on refusal. Keep the
  // physical alias dependencies from this scan without probing them again.
  for (let i = 0; i < keys.length; i++) {
    const key = keys[i], own = getDescriptor(material, key);
    if (!own) continue;
    if (!Object.hasOwn(own, 'value')) {
      if (key === 'reflectivity') descriptor = own;
      else valid = false;
    } else if (key === 'isMeshPhysicalMaterial') physical = own;
    else if (key === 'ior') ior = own;
  }
  if (!valid) return false;
  if (!descriptor) return true;
  const Type = data(three, 'MeshPhysicalMaterial');
  if (typeof Type !== 'function' || Object.getPrototypeOf(material) !== data(Type, 'prototype') ||
      physical?.value !== true || typeof ior?.value !== 'number' ||
      descriptor.enumerable !== false || descriptor.configurable !== false ||
      typeof descriptor.get !== 'function' || typeof descriptor.set !== 'function') return false;
  // The pinned constructor installs fresh functions on each instance. This
  // selection-only path borrows the material identity and never reads/copies
  // reflectivity, an alias unused by projection and camera capture. Check its
  // finite source descriptor shape without invoking it or constructing a sample
  // material. Function text is a shape check, not a claim of closure provenance.
  let source = physicalSources.get(Type);
  if (source === undefined) { source = compactFunctionSource(Type); physicalSources.set(Type, source); }
  const pair = `{get:${compactFunctionSource(descriptor.get)},set:${compactFunctionSource(descriptor.set)}`;
  // Read spans from the actual constructor, so emitted identifier renaming and
  // formatting remain valid. Never consult an application's own .toString.
  return ["'reflectivity'", '"reflectivity"'].some(key => ['', ','].some(comma =>
    source.includes(`Object.defineProperty(this,${key},${pair}${comma}})`)));
}

/** Retain the finite method dependencies of the pinned LOD.update at facade
 * installation, before application prototype changes can introduce callbacks. */
export function captureThreeLodSource(three) {
  const prototype = three.LOD?.prototype, vector = three.Vector3?.prototype, host = globalThis, math = data(host, 'Math');
  const update = data(prototype, 'update'), sqrt = data(math, 'sqrt');
  const methods = ['setFromMatrixPosition', 'distanceTo', 'distanceToSquared'].map(name => [name, data(vector, name)]);
  return {update, safe: () => three.LOD?.prototype === prototype && three.Vector3?.prototype === vector && data(host, 'Math') === math &&
    typeof update === 'function' && data(prototype, 'update') === update && typeof sqrt === 'function' && data(math, 'sqrt') === sqrt &&
    methods.every(([name, method]) => typeof method === 'function' && data(vector, name) === method)};
}

const mapPrototype = Map.prototype, mapForEach = mapPrototype.forEach;
const mapSize = Object.getOwnPropertyDescriptor(mapPrototype, 'size').get;
const selectorArray = (array, limit) => {
  if (!Array.isArray(array) || Object.getPrototypeOf(array) !== Array.prototype) return null;
  const descriptors = Object.getOwnPropertyDescriptors(array);
  const length = descriptors.length;
  if (length.value > limit) fail('LIMIT', 'Material selection array capacity exceeded');
  const keys = Reflect.ownKeys(descriptors);
  // Every array has a non-configurable length. After all source traps, a
  // length-only, writable empty selector already has the shape of a fresh [].
  if (keys.length === 1 && length.value === 0 && length.writable && !('get' in length) && !('set' in length)) return [];
  // Bone chains commonly have one child. A literal keeps the captured identity
  // and both default descriptors without reading the source index again.
  if (keys.length === 2 && keys[0] === '0' && length.value === 1 && length.writable && !('get' in length) && !('set' in length)) {
    const first = descriptors[0];
    if (!('get' in first) && !('set' in first) && first.writable && first.enumerable && first.configurable) return [first.value];
  }
  if (keys.some(key => typeof key !== 'string' || key !== 'length' &&
      (!/^(0|[1-9][0-9]*)$/.test(key) || Number(key) >= 4294967295)) ||
      Object.values(descriptors).some(descriptor => !Object.hasOwn(descriptor, 'value'))) return null;
  return Object.defineProperties([], descriptors);
};

/** WebGL projects a material selector before drawing it. Retain that selector
 * across asynchronous preparation, while the selected material and its shader
 * uniforms stay live. Hooks that could change selection during projection keep
 * their existing live-source path instead of being moved ahead of source work.
 */
function makeValueCopier(three, claim) {
  const valuePrototypes = new Set(['Color', 'Vector2', 'Vector3', 'Vector4', 'Quaternion', 'Euler', 'Matrix3', 'Matrix4', 'Plane']
    .map(name => three[name]?.prototype).filter(Boolean));
  const copies = new WeakMap();
  const copyValue = value => {
    if (value === null || typeof value !== 'object') return value;
    const prototype = Object.getPrototypeOf(value), array = Array.isArray(value);
    // Textures, nodes, resources, userData and custom value classes keep identity.
    if (array ? prototype !== Array.prototype : !valuePrototypes.has(prototype)) return value;
    if (copies.has(value)) return copies.get(value);
    const descriptors = Object.getOwnPropertyDescriptors(value), fields = Object.values(descriptors);
    // Do not invoke user accessors or change their receiver. Such custom values
    // retain the existing live-value contract; ordinary numeric values copy.
    if (fields.some(d => !Object.hasOwn(d, 'value'))) return value;
    claim(fields.length);
    const result = array ? [] : Object.create(prototype);
    copies.set(value, result);
    for (const descriptor of fields) descriptor.value = copyValue(descriptor.value);
    Object.defineProperties(result, descriptors);
    return result;
  };
  return copyValue;
}

// A queued draw may never call a getter or setter on a copied receiver.
// An unrelated enumerable field on a NodeMaterial need not prevent drawing.
export function rejectQueuedMaterialAccess() {
  fail('HOOK', 'Queued fixed draws require data properties for their material inputs');
}

function copyMaterialState(material, materials, claim, copyValue, fixed = null, draw = null) {
  const descriptors = Object.getOwnPropertyDescriptors(material);
  const keys = Object.keys(descriptors);
  claim(keys.length);
  const prototype = Object.getPrototypeOf(material);
  // Preserve the fixed shader's selection in the private queued copy.
  // A later getter must neither run on that copy nor change its inputs.
  const inactiveMaps = draw?.inactiveMaps;
  if (inactiveMaps && draw.alphaTest !== undefined && descriptors.alphaTest?.get)
    descriptors.alphaTest = {value: draw.alphaTest, writable: true, enumerable: descriptors.alphaTest.enumerable, configurable: true};
  if (inactiveMaps) for (const key of ['lights', 'fog', 'alphaHash']) {
    const field = descriptors[key];
    if (field && Object.hasOwn(field, 'value') && Object.hasOwn(draw.vertexProgram, key))
      field.value = draw.vertexProgram[key];
  }
  if (inactiveMaps) for (const key of inactiveMaps) {
    const field = descriptors[key];
    if (field && field.value !== null)
      descriptors[key] = {value: null, writable: true, enumerable: field.enumerable, configurable: true};
  }
  // Install ordinary fields with stores while the snapshot has no inherited
  // setters (including __proto__). Preserve accessors and attribute flags.
  const state = Object.create(null);
  materials.set(material, state);
  // A subclass getter can install a node on its receiver when the scene
  // reads a material field. Leave those copies and all live selectors open.
  let nodeFree = fixed && (prototype === fixed.basic || prototype === fixed.standard ||
    prototype === fixed.physical || prototype === fixed.line);
  for (const key of keys) {
    const d = descriptors[key];
    // Include hidden and null slots: either could become active later.
    if (nodeFree && key.endsWith('Node')) nodeFree = false;
    if (Object.hasOwn(d, 'value')) {
      if (key !== 'userData') d.value = copyValue(d.value);
      if (d.writable && d.enumerable && d.configurable) { state[key] = d.value; continue; }
    } else if (inactiveMaps && hasFixedShaderValue(draw.vertexProgram, key)) {
      Object.defineProperty(state, key, {value: draw.vertexProgram[key], writable: true, enumerable: d.enumerable, configurable: true});
      continue;
    } else if (nodeFree && (key !== 'reflectivity' || prototype !== fixed.physical ||
        d.enumerable || d.configurable)) nodeFree = false;
    else if (fixed?.NodeMaterial && (d.enumerable || inactiveMaps) && material instanceof fixed.NodeMaterial) {
      // A private fixed draw never consumes another built-in family's
      // accessor. Its public receiver stays untouched across queued draws.
      if (unrelatedThreeLitInput(fixed.three, prototype, key)) continue;
      d.get = d.set = rejectQueuedMaterialAccess;
    }
    Object.defineProperty(state, key, d);
  }
  for (const key of Object.getOwnPropertySymbols(descriptors)) {
    if (!Object.hasOwn(descriptors[key], 'value')) nodeFree = false;
    Object.defineProperty(state, key, descriptors[key]);
  }
  // Check the copied data flag while the receiver still has no prototype.
  nodeFree &&= state.isMaterial === true;
  Object.setPrototypeOf(state, prototype);
  if (nodeFree) fixed.closeNodeFree(state);
}

function captureSelections(three, root, {camera, overrideMaterial, exclusions, allowInstances, allowDeformations, allowLod, allowEmpty, lodSource, copyMaterialValues = false, maxNodes, maxMaterials, maxValues}) {
  const materials = new Map(), objects = new Map(), seen = new Set(), instances = new Set(), lods = new Set(), stack = [root];
  let values = 0;
  const claim = count => {
    if (count > maxValues - values) fail('LIMIT', 'Pending material snapshot value capacity exceeded');
    values += count;
  };
  // Only the pinned pass's temporary hidden list/cache supplies exclusions.
  // Automatic LOD effects require the separately admitted capture below.
  let excluded = null;
  if (exclusions !== null && Object.getPrototypeOf(exclusions) === mapPrototype) {
    // OutlinePass owns an ordinary Map. Do not call application-overridable
    // keys()/iterators or Array.from() while retaining its temporary selection.
    if (Reflect.ownKeys(exclusions).length) return null;
    let size;
    try { size = mapSize.call(exclusions); } catch { return null; }
    if (size > maxNodes) fail('LIMIT', 'Pass exclusion cache capacity exceeded');
    excluded = []; mapForEach.call(exclusions, (_visible, object) => excluded.push(object));
  } else if (exclusions !== null) excluded = selectorArray(exclusions, maxNodes);
  if (exclusions !== null && (!excluded || excluded.some(object => !(object instanceof three.Object3D)))) return null;
  const excludedRoots = allowLod && excluded ? new Set(excluded) : null;
  const excludedObjects = excluded ? new Set(excluded) : null;
  if (excludedRoots) claim(excludedRoots.size);
  if (excludedObjects) claim(excludedObjects.size);
  let selection, vertexUploads;
  const ordinaryUpload = (owner, prototype, vertexSource, projecting = false) => {
    const callback = data(owner, 'onUploadCallback');
    if (callback === prototype.onUploadCallback) return true;
    // Only ordinary WebGL render captures own synchronous vertex and instance
    // uploads. Required passes, index buffers and morph textures keep their guards.
    if (!copyMaterialValues || !vertexSource || typeof callback !== 'function') return false;
    // The private stream already owns this render's image. Installing or
    // replacing a hook on its source belongs to a later upload.
    const frame = selection?.instanceFrame;
    if (frame?.geometryView(vertexSource) || frame?.objects.has(vertexSource)) return true;
    if (!selection || projecting) (vertexUploads ??= new Map()).set(owner, callback);
    return vertexUploads?.get(owner) === callback;
  };
  const ordinaryInstances = object => {
    if (!allowInstances || !(object instanceof three.InstancedMesh) || !allowDeformations && data(object, 'morphTexture') !== null ||
        data(object, 'computeBoundingSphere') !== three.InstancedMesh.prototype.computeBoundingSphere ||
        data(object, 'getMatrixAt') !== three.InstancedMesh.prototype.getMatrixAt) return false;
    const sphere = data(object, 'boundingSphere');
    if (sphere !== null && (!(sphere instanceof three.Sphere) || !dataOnly(sphere) ||
        !(data(sphere, 'center') instanceof three.Vector3) || !dataOnly(data(sphere, 'center')))) return false;
    const count = data(object, 'count');
    if (!Number.isSafeInteger(count) || count < 0) return false;
    for (const [key, width] of [['instanceMatrix', 16], ['instanceColor', 3]]) {
      const attribute = data(object, key);
      if (key === 'instanceColor' && attribute === null) continue;
      if (!(attribute instanceof three.InstancedBufferAttribute) || !dataOnly(attribute) ||
          data(attribute, 'itemSize') !== width || data(attribute, 'normalized') !== false || data(attribute, 'meshPerAttribute') !== 1 ||
          data(attribute, 'isStorageInstancedBufferAttribute') ||
          !ordinaryUpload(attribute, three.BufferAttribute.prototype, object) ||
          data(attribute, 'clearUpdateRanges') !== three.BufferAttribute.prototype.clearUpdateRanges) return false;
      const array = data(attribute, 'array'), capacity = data(attribute, 'count'), version = data(attribute, 'version');
      if (!Number.isSafeInteger(capacity) || capacity < count ||
          !Number.isSafeInteger(version) || version < 0) return false;
      const length = capacity * width;
      if (!Number.isSafeInteger(length)) return false;
      // onUpload can release CPU storage. Projection verifies its shape and
      // version against this renderer's accepted image before using it.
      if (!(copyMaterialValues && array === null) &&
          (!(array instanceof Float32Array) || Object.getPrototypeOf(array) !== Float32Array.prototype ||
          ['buffer', 'byteOffset', 'byteLength', 'length', 'constructor', 'slice', 'subarray'].some(key => Object.hasOwn(array, key)) ||
          !(array.buffer instanceof ArrayBuffer) || array.buffer.resizable || length !== array.length)) return false;
      const ranges = selectorArray(data(attribute, 'updateRanges'), maxValues);
      if (!ranges || ranges.some(range => !range || Object.getPrototypeOf(range) !== Object.prototype || !dataOnly(range) ||
          !Number.isSafeInteger(data(range, 'start')) || !Number.isSafeInteger(data(range, 'count')) ||
          data(range, 'start') < 0 || data(range, 'count') < 0 || data(range, 'start') + data(range, 'count') > length)) return false;
    }
    const morphs = data(data(object, 'geometry'), 'morphAttributes');
    return morphs && dataOnly(morphs) && (allowDeformations || Object.values(morphs).every(value => Array.isArray(value) && value.length === 0));
  };
  const ordinaryObject = (object, capturedGeometry = false) => {
    if (!(object instanceof three.Object3D) || !dataOnly(object)) return false;
    const skinned = data(object, 'isSkinnedMesh') === true;
    // The stock helper updates its line positions during the single public
    // world update, even when hidden. Capture the resulting buffer version.
    const helper = allowDeformations && copyMaterialValues && three.SkeletonHelper && object instanceof three.SkeletonHelper;
    if (helper) {
      const geometry = data(object, 'geometry'), position = data(data(geometry, 'attributes'), 'position');
      if (data(geometry, 'getAttribute') !== three.BufferGeometry.prototype.getAttribute ||
          !(position instanceof three.Float32BufferAttribute) ||
          data(position, 'setXYZ') !== three.BufferAttribute.prototype.setXYZ) return false;
    }
    const prototype = object instanceof three.Camera ? three.Camera.prototype :
      skinned && allowDeformations ? three.SkinnedMesh?.prototype : helper ? three.SkeletonHelper.prototype : three.Object3D.prototype;
    if (!prototype) return false;
    if (data(object, 'updateMatrixWorld') !== prototype.updateMatrixWorld ||
        data(object, 'updateMatrix') !== three.Object3D.prototype.updateMatrix ||
        data(object, 'onBeforeRender') !== three.Object3D.prototype.onBeforeRender ||
        data(object, 'onAfterRender') !== three.Object3D.prototype.onAfterRender ||
        skinned && !allowDeformations || data(object, 'isBatchedMesh') ||
        data(object, 'isInstancedMesh') && !ordinaryInstances(object)) return false;
    if (allowDeformations && !capturedGeometry && !isOrdinaryPassDeformation(three, object, {maxValues})) return false;
    if (data(object, 'isLOD') && data(object, 'update') !== three.LOD?.prototype.update) return false;
    const type = [three.SkinnedMesh, three.Mesh, three.Line, three.Points, three.Sprite].find(Type => Type && object instanceof Type);
    if (type && data(object, 'intersectsFrustum') !== type.prototype.intersectsFrustum) return false;
    const layers = data(object, 'layers');
    if (!(layers instanceof three.Layers) || !dataOnly(layers) || data(layers, 'test') !== three.Layers.prototype.test ||
        data(layers, 'mask') === accessor ||
        !data(object, 'isInstancedMesh') && !skinned && (data(object, 'boundingSphere') !== undefined || data(object, 'computeBoundingSphere') !== undefined)) return false;
    return true;
  };
  const ordinaryGeometry = (geometry, projecting = false) => {
    if (geometry === undefined) return true;
    if (!(geometry instanceof three.BufferGeometry) || !dataOnly(geometry) ||
        data(geometry, 'computeBoundingSphere') !== three.BufferGeometry.prototype.computeBoundingSphere) return false;
    const attributes = data(geometry, 'attributes'), morphs = data(geometry, 'morphAttributes');
    if (!attributes || !morphs || !dataOnly(attributes) || !dataOnly(morphs)) return false;
    const groups = selectorArray(data(geometry, 'groups'), maxValues);
    if (!groups || groups.some(group => !group || typeof group !== 'object' ||
        ![Object.prototype, null].includes(Object.getPrototypeOf(group)) || !dataOnly(group))) return false;
    const sources = Object.values(attributes), vertices = sources.length;
    sources.push(data(geometry, 'index'));
    for (const group of Object.values(morphs)) {
      const array = selectorArray(group, maxValues);
      if (!array) return false;
      for (const attribute of array) sources.push(attribute);
    }
    for (let i = 0; i < sources.length; i++) {
      const attribute = sources[i];
      if (attribute == null) continue;
      const interleaved = data(attribute, 'isInterleavedBufferAttribute');
      if (interleaved === accessor) return false;
      const owner = interleaved ? data(attribute, 'data') : attribute;
      const prototype = interleaved ? three.InterleavedBuffer?.prototype : three.BufferAttribute?.prototype;
      if (!owner || owner === accessor || !prototype || !ordinaryUpload(owner, prototype, i < vertices ? geometry : null, projecting)) return false;
    }
    return true;
  };
  const ordinaryMaterial = material => material instanceof three.Material && materialSelectionDataOnly(three, material) &&
    data(material, 'onBeforeRender') === three.Material.prototype.onBeforeRender &&
    data(material, 'onBeforeCompile') === three.Material.prototype.onBeforeCompile &&
    data(material, 'customProgramCacheKey') === three.Material.prototype.customProgramCacheKey;
  const copyValue = copyMaterialValues ? makeValueCopier(three, claim) : null;
  let materialValues = 0;
  const captureMaterial = material => {
    if (material == null || materials.has(material)) return true;
    if (!ordinaryMaterial(material)) return false;
    if (materials.size >= maxMaterials) fail('LIMIT', 'Material snapshot identity capacity exceeded');
    if (copyValue && data(material, 'isShaderMaterial') !== true) {
      const before = values;
      copyMaterialState(material, materials, claim, copyValue);
      materialValues += values - before;
    } else {
      claim(1); materials.set(material, material);
    }
    return true;
  };
  function selectMaterials(object) {
    const material = data(object, 'material'), previous = objects.get(object);
    if (material === previous) return true;
    if (material === accessor || material === undefined) return false;
    const selected = Array.isArray(material) ? selectorArray(material, maxMaterials) : material;
    if (Array.isArray(material) && !selected) return false;
    if (previous !== undefined) values -= 1 + (Array.isArray(previous) ? previous.length : 1);
    claim(1 + (Array.isArray(selected) ? selected.length : 1));
    objects.set(object, selected);
    for (const source of Array.isArray(selected) ? selected : [selected]) if (!captureMaterial(source)) return false;
    return true;
  }
  // ArrayCamera callbacks and custom camera children retain their established
  // per-view projection order. Callback-free ordinary cameras may be captured
  // independently of these live material objects.
  if (camera && (!ordinaryObject(camera) || data(camera, 'isArrayCamera') ||
      data(camera, 'children')?.length !== 0)) return null;
  if (!captureMaterial(overrideMaterial)) return null;
  while (stack.length) {
    const object = stack.pop();
    if (!ordinaryObject(object)) return null;
    if (seen.has(object)) fail('GRAPH', 'Expected an acyclic source hierarchy');
    seen.add(object);
    if (data(object, 'isInstancedMesh')) instances.add(object);
    if (data(object, 'isLOD') && data(object, 'autoUpdate')) lods.add(object);
    const children = selectorArray(data(object, 'children'), maxNodes);
    if (!children) return null;
    if (seen.size + stack.length + children.length > maxNodes) fail('LIMIT', 'Material snapshot node capacity exceeded');
    if (excludedObjects?.has(object)) for (const child of children) if (!excludedObjects.has(child)) {
      claim(1); excludedObjects.add(child);
    }
    for (let i = children.length - 1; i >= 0; i--) stack.push(children[i]);
    if (!ordinaryGeometry(data(object, 'geometry'))) return null;
    if (!selectMaterials(object)) return null;
  }
  if (allowDeformations) for (const [object, selected] of objects) {
    const skinned = data(object, 'isSkinnedMesh') === true;
    const morphs = data(data(object, 'geometry'), 'morphAttributes');
    const morphed = morphs && Object.values(morphs).some(group => group.length > 0);
    if (!skinned && !morphed) continue;
    const reserved = new Set([
      ...(skinned ? ['bindMatrix', 'bindMatrixInverse', 'boneTexture'] : []),
      ...(morphed ? ['morphTargetInfluences', 'morphTargetBaseInfluence', 'morphTargetsTexture', 'morphTargetsTextureSize'] : []),
      ...(morphed && data(object, 'isInstancedMesh') ? ['morphTexture'] : []),
    ]);
    for (const source of Array.isArray(selected) ? selected : [selected]) {
      const material = source && overrideMaterial && data(source, 'allowOverride') === true ? overrideMaterial : source;
      if (material && data(material, 'isShaderMaterial') === true) {
        const uniforms = data(material, 'uniforms');
        // These values are installed from the accepted object packet. Authored
        // overrides need their original per-draw upload order and stay outside
        // this callback-free deformation capture, as in PMREM scene capture.
        if (!uniforms || uniforms === accessor || !dataOnly(uniforms) || Object.keys(uniforms).some(name => reserved.has(name))) return null;
      }
    }
  }
  // LOD.update writes level visibility synchronously. Only the required pass
  // route moves that source work to acceptance; ordinary rendering keeps its
  // live projection path. Validate every level without invoking accessors.
  const lodMatrix = object => {
    const matrix = data(object, 'matrixWorld');
    if (!(matrix instanceof three.Matrix4) || !dataOnly(matrix)) return false;
    const elements = selectorArray(data(matrix, 'elements'), 16);
    return elements?.length === 16 && Array.from({length: 16}, (_, index) => data(elements, index))
      .every(value => typeof value === 'number');
  };
  const ordinaryLods = () => {
    if (lods.size && (!lodSource?.safe() || typeof data(camera, 'zoom') !== 'number' || !lodMatrix(camera))) return false;
    for (const lod of lods) {
      if (!(lod instanceof three.LOD) || data(lod, 'update') !== lodSource.update || !lodMatrix(lod)) return false;
      const levels = selectorArray(data(lod, 'levels'), maxNodes), children = selectorArray(data(lod, 'children'), maxNodes);
      const current = Object.getOwnPropertyDescriptor(lod, '_currentLevel');
      if (!levels || !children || !current || !Object.hasOwn(current, 'value') || !current.writable) return false;
      const direct = new Set(children);
      for (const level of levels) {
        if (!level || ![Object.prototype, null].includes(Object.getPrototypeOf(level)) || !dataOnly(level) ||
            typeof data(level, 'distance') !== 'number' || typeof data(level, 'hysteresis') !== 'number') return false;
        const object = data(level, 'object'), visible = object && Object.getOwnPropertyDescriptor(object, 'visible');
        if (!direct.has(object) || !seen.has(object) || !visible || !Object.hasOwn(visible, 'value') ||
            !visible.writable || typeof visible.value !== 'boolean') return false;
      }
    }
    return true;
  };
  if (allowLod && !ordinaryLods()) return null;
  const cameraSafe = () => {
    if (allowLod && lods.size && (!lodSource?.safe() || [...lods].some(lod => data(lod, 'update') !== lodSource.update))) return false;
    // Once the packet owns hierarchy/visibility, later ordinary level edits
    // belong to the next render and cannot retarget accepted passes.
    if (allowLod && !selection?.instanceFrame && !ordinaryLods()) return false;
    if (selection?.instanceFrame?.geometrySafe?.(copyMaterialValues) === false || selection?.instanceFrame?.deformationSafe?.() === false) return false;
    const perspective = data(camera, 'isPerspectiveCamera') === true;
    if (!camera || !ordinaryObject(camera) || data(camera, 'isArrayCamera') || data(camera, 'isMultiViewCamera') ||
        !perspective && data(camera, 'isOrthographicCamera') !== true || data(camera, 'children')?.length !== 0) return false;
    const prototype = perspective ? three.PerspectiveCamera.prototype : three.OrthographicCamera.prototype;
    if (data(camera, 'updateProjectionMatrix') !== prototype.updateProjectionMatrix ||
        perspective && data(camera, 'getFilmWidth') !== prototype.getFilmWidth) return false;
    for (const object of seen) {
      // A queued rigid pass owns these selectors already. New children and
      // geometry replacements belong to the next call, while callbacks on the
      // original source objects and captured resources remain guarded.
      const captured = selection?.instanceFrame;
      const capturedGeometry = captured?.geometries.has(object);
      const geometry = capturedGeometry ? captured.geometries.get(object) : data(object, 'geometry');
      if (!ordinaryObject(object, capturedGeometry) || !ordinaryGeometry(geometry)) return false;
      const children = captured?.hierarchy.get(object) ?? selectorArray(data(object, 'children'), maxNodes);
      if (!children || children.some(child => !seen.has(child))) return false;
    }
    for (const material of materials.keys()) if (!ordinaryMaterial(material)) return false;
    return true;
  };
  if (!allowLod && instances.size && lods.size) return null;
  if (allowLod) {
    claim(lods.size);
    for (const lod of lods) claim(data(lod, 'levels').length * 3);
  }
  // WebGLObjects selects the geometry on entry, before uploading its own
  // vertices. A preceding object can have installed fresh vertex callbacks.
  const projectGeometry = vertexUploads && ((object, previous) => {
    const geometry = data(object, 'geometry');
    if (geometry === previous) return previous;
    if (!geometry || !ordinaryGeometry(geometry, true) ||
        Object.values(data(geometry, 'morphAttributes')).some(targets => targets.length))
      fail('GEOMETRY', 'Vertex uploads require ordinary rigid geometry replacements');
    return geometry;
  });
  // WebGLObjects updates vertices before projectObject reads object.material.
  // A shared array can change again before the next mesh enters the list.
  const projectMaterials = vertexUploads && (object => {
    if (!selectMaterials(object)) fail('MATERIAL', 'Vertex uploads require ordinary material selections');
    return objects.get(object);
  });
  // A vertex upload can change colors and other uniforms before the first
  // draw. Recopy only after an actual callback, using a fresh alias table.
  const afterVertexUpload = vertexUploads && (liveProjection => {
    // WebGLRenderer.renderObjects reads the scene override after projection.
    // A later mesh's upload can replace or clear it for the entire list.
    if (liveProjection && data(root, 'isScene') === true) {
      const override = data(root, 'overrideMaterial');
      if (!captureMaterial(override)) fail('MATERIAL', 'Vertex uploads require an ordinary scene override');
      selection.overrideMaterial = override;
    }
    const copy = makeValueCopier(three, claim);
    values -= materialValues;
    for (const [material, snapshot] of materials) if (material !== snapshot)
      copyMaterialState(material, materials, claim, copy);
    return Math.max(0, values - selection.values);
  });
  selection = objects.size || allowEmpty ? {materials, objects, values, cameraSafe, vertexUploads, projectGeometry, projectMaterials, afterVertexUpload,
    excludedObjects, excludedRoots, instances, overrideMaterial, allowDeformations,
    lods: allowLod ? lods : null, lodUpdate: lodSource?.update} : null;
  return selection;
}

function cameraImage(three, texture, typed, channels, remaining, webgl) {
  const {version, dataReady, data: image} = texture.source;
  if (!texture.version || !dataReady || image == null)
    return {bytes: 0, input: {version, dataReady, data: null}, loading: image == null};
  if (!dataOnly(image)) return;
  let kind;
  if (!typed) {
    if (texture.type !== three.UnsignedByteType) return;
    const is = name => isThreeTextureSource(image, name);
    if (is('OffscreenCanvas') || is('HTMLCanvasElement')) kind = 'canvas';
    else if (is('HTMLImageElement')) {
      if (!image.complete) return {bytes: 0, input: {version, dataReady, data: null}, loading: true};
      kind = 'image';
    } else if (is('ImageBitmap')) kind = 'bitmap';
    else if (is('ImageData')) kind = 'pixels';
    else return;
    const copy = kind === 'bitmap' || kind === 'pixels' ? globalThis.structuredClone : globalThis.createImageBitmap;
    if (typeof copy !== 'function') return;
  }
  const width = kind === 'image' ? image.naturalWidth : image.width;
  const height = kind === 'image' ? image.naturalHeight : image.height;
  if (!Number.isInteger(width) || !Number.isInteger(height) || !(width > 0 && height > 0)) return;
  const pixels = typed || kind === 'pixels' ? image.data : null;
  let Type;
  if (typed) {
    const expected = texture.type === three.UnsignedByteType ? Uint8Array : texture.type === three.HalfFloatType
      ? Uint16Array : texture.type === three.FloatType ? Float32Array : null;
    // Only plain views. An overridden byte range could run application code
    // here, before the source renderer would select the upload.
    const prototype = expected && ArrayBuffer.isView(pixels) && Object.getPrototypeOf(pixels);
    if (!prototype || !Object.hasOwn(prototype, 'BYTES_PER_ELEMENT') ||
        Object.hasOwn(pixels, 'buffer') || Object.hasOwn(pixels, 'byteOffset') || Object.hasOwn(pixels, 'byteLength')) return;
    Type = fixedTexturePixelType(pixels, expected);
    if (!Type) return;
  }
  // UNPACK_ALIGNMENT advances to the next row. The last row needs only its
  // actual texels, even for a single R8 component on an eight-byte boundary.
  const row = width * channels * (typed ? Type.BYTES_PER_ELEMENT : 1);
  const alignment = typed && webgl ? texture.unpackAlignment : 1;
  if (![1, 2, 4, 8].includes(alignment)) return;
  const pitch = Math.ceil(row / alignment) * alignment;
  const bytes = kind === 'pixels' ? pixels.byteLength : pitch * (height - 1) + row;
  if (typed && pixels.byteLength < bytes) return;
  if (bytes > remaining) fail('LIMIT', 'Pending camera maps exceed the texture capture budget');
  const captured = typed ? {width, height,
    data: new Type(new Type(pixels.buffer, pixels.byteOffset, bytes / Type.BYTES_PER_ELEMENT))} : image;
  return {bytes, external: kind ? {width, height, kind} : null, input: {version, dataReady, data: captured}};
}

// A cubemap has one upload version and six independent byte sources.
// WebGLTextures reads the outer texture's type and unpack alignment.
function cubeImage(three, texture, channels, remaining) {
  const {source, version, type, unpackAlignment} = texture;
  if (!version || !source.dataReady || !Array.isArray(source.data) || source.data.length !== 6) return;
  const faces = selectorArray(source.data, 6);
  if (!faces) return;
  const images = [];
  let bytes = 0;
  for (const face of faces) {
    if (!face || Object.getPrototypeOf(face) !== three.DataTexture.prototype || !dataOnly(face) ||
        !face.source || !dataOnly(face.source) || !face.source.dataReady) return;
    const image = cameraImage(three, {source: face.source, version, type, unpackAlignment}, true, channels, remaining - bytes, true);
    if (!image?.bytes) return;
    bytes += image.bytes;
    images.push(Object.create(three.DataTexture.prototype, {
      isDataTexture: {value: true}, source: {value: image.input},
    }));
  }
  return {bytes, input: {version: source.version, dataReady: true, data: images}};
}

// Visit the ordinary mesh UV bindings without evaluating property getters.
// The r186 physical factors have own backing fields. A dormant extension
// must not reserve pixels or publish a Texture.matrix update.
const meshMaps = ['map', 'alphaMap', 'normalMap', 'emissiveMap', 'aoMap', 'specularMap', 'roughnessMap', 'metalnessMap'];
const physicalMaps = [
  ['_clearcoat', 'clearcoatMap', 'clearcoatNormalMap', 'clearcoatRoughnessMap'],
  ['_sheen', 'sheenColorMap', 'sheenRoughnessMap'],
  ['_iridescence', 'iridescenceMap', 'iridescenceThicknessMap'],
  ['_anisotropy', 'anisotropyMap'],
  ['_transmission', 'transmissionMap', 'thicknessMap'],
];
export function someThreeStudioMap(m, webgl, visit) {
  const field = name => Object.getOwnPropertyDescriptor(m, name)?.value;
  if (!(field('isMeshBasicMaterial') || field('isMeshStandardMaterial') || field('isMeshLambertMaterial') ||
        field('isMeshPhongMaterial') || field('isMeshToonMaterial') || field('isMeshNormalMaterial') ||
        field('isMeshMatcapMaterial') || webgl && (field('isMeshDepthMaterial') || field('isMeshDistanceMaterial')))) return false;
  const test = name => {
    const map = field(name);
    return map != null && visit(map);
  };
  if (meshMaps.some(test)) return true;
  // These features use native sampled bindings on the WebGPU entry path.
  if (webgl && (test('lightMap') || test('displacementMap') || field('wireframe') === false && test('bumpMap'))) return true;
  if (!field('isMeshPhysicalMaterial')) return false;
  if (test('specularIntensityMap') || test('specularColorMap')) return true;
  for (const group of physicalMaps) {
    if (!webgl && group[0] !== '_clearcoat') continue;
    const factor = field(group[0]);
    if (typeof factor === 'number' && factor > 0)
      for (let i = 1; i < group.length; i++) if (test(group[i])) return true;
  }
  return false;
}

// A queued camera may reach its first automatic texture upload after the
// application has already drawn another frame. Copy each pending image
// generation once, but keep the UV transform local to the accepted draw.
// This is a CPU input for the existing texture owner, never a GPU binding.
export function captureThreeDataMaps(three, frame, nodes, history, remaining, webgl, publishedMapSource, environments) {
  const instances = frame.instanceFrame;
  let inputs, sampled;
  function capture(texture, environment = false) {
    if (!texture) return;
    if (inputs?.has(texture)) { sampled = true; return; }
    const prototype = Object.getPrototypeOf(texture), typed = prototype === three.DataTexture?.prototype;
    const cube = webgl && prototype === three.CubeTexture?.prototype && (environment || instances?.directCubes?.has(texture));
    if (environment && !typed && !cube) return;
    if (!typed && !cube && prototype !== three.CanvasTexture?.prototype && prototype !== three.Texture?.prototype) return;
    // Only the WebGL projection owns a synchronous draw. A fixed node
    // selection alone cannot acknowledge the application's upload.
    if (!dataOnly(texture) || texture.isRenderTargetTexture ||
        texture.onUpdate !== null && !(webgl && instances && (typed || cube) && typeof texture.onUpdate === 'function') ||
        !Array.isArray(texture.mipmaps) || texture.mipmaps.length ||
        data(texture, 'updateMatrix') !== three.Texture.prototype.updateMatrix ||
        data(texture, 'clearUpdateRanges') !== three.Texture.prototype.clearUpdateRanges) return;
    const channels = texture.format === three.RGBAFormat ? 4 : texture.format === three.RGFormat ? 2 :
      texture.format === three.RedFormat ? 1 : 0;
    if (!channels || channels !== 4 && !(webgl && typed)) return;
    if (cube && texture.mapping !== three.CubeReflectionMapping && texture.mapping !== three.CubeRefractionMapping) return;
    if (environment && typed && texture.mapping !== three.EquirectangularReflectionMapping &&
        texture.mapping !== three.EquirectangularRefractionMapping) return;
    const source = texture.source;
    if (!source || !dataOnly(source)) return;
    if (environment && (!texture.version || !source.dataReady || source.data == null)) return;
    for (const v of [texture.offset, texture.repeat, texture.center])
      if (!v || Object.getPrototypeOf(v) !== three.Vector2.prototype || !dataOnly(v) ||
          !Number.isFinite(v.x) || !Number.isFinite(v.y)) return;
    if (!Number.isFinite(texture.rotation) || !texture.matrix || Object.getPrototypeOf(texture.matrix) !== three.Matrix3.prototype ||
        !dataOnly(texture.matrix) || data(texture.matrix, 'setUvTransform') !== three.Matrix3.prototype.setUvTransform ||
        !Array.isArray(texture.matrix.elements) || texture.matrix.elements.length !== 9 || !dataOnly(texture.matrix.elements)) return;
    let publication = history.get(texture);
    if (!publication || publication.lifetime?.retired || publication.loading ||
        publication.version !== texture.version || !publication.resident &&
        (publication.source !== source || publication.input.dataReady !== source.dataReady)) {
      // The renderer holds this lifetime until submission. A warm draw
      // only needs its UVs, even after ImageBitmap.close() or a buffer
      // transfer. New row hints belong to the next requested upload.
      const resident = !publication && publishedMapSource?.(texture);
      const ranges = webgl && !resident ? selectorArray(texture.updateRanges, 1048576) : [];
      // WebGLTextures.updateTexture addresses partial requests in RGBA units.
      if (!ranges || (cube || channels !== 4) && ranges.length || ranges.some(r => !r || !dataOnly(r))) return;
      const image = resident ? {bytes: 0, resident: true,
        input: {version: source.version, dataReady: source.dataReady, data: null}} :
        cube ? cubeImage(three, texture, channels, remaining) : cameraImage(three, texture, typed, channels, remaining, webgl);
      if (!image) return;
      remaining -= image.bytes;
      // An earlier queued upload can still own part of the public range
      // array. Only new or edited requests belong to this publication.
      const rows = new Map(), writes = [];
      if (image.bytes) for (const r of ranges) {
        const old = publication?.rows.get(r);
        rows.set(r, {start: r.start, count: r.count});
        if (!old || old.start !== r.start || old.count !== r.count) writes.push(r);
      }
      publication = {...image, source: resident || source, version: texture.version, pending: 0, rows, writes};
    }
    // No Texture.clone(), UUID allocation or listener registration. Preserve
    // the public Source as the residency key even while inspecting private data.
    const descriptors = Object.getOwnPropertyDescriptors(texture);
    const values = {source: publication.input, mipmaps: [],
      updateRanges: publication.writes.map(r => ({...publication.rows.get(r)})),
      offset: new three.Vector2().copy(texture.offset), repeat: new three.Vector2().copy(texture.repeat),
      center: new three.Vector2().copy(texture.center), matrix: new three.Matrix3().copy(texture.matrix)};
    for (const [key, value] of Object.entries(values)) descriptors[key] = {value, enumerable: true};
    // The renderer runs the source hook before returning. The private view
    // must not replay it when the WebGPU upload catches up.
    const onUpdate = texture.onUpdate;
    if (onUpdate) descriptors.onUpdate = {value: null, enumerable: true};
    const input = {view: Object.create(prototype, descriptors), publication, onUpdate, environment};
    (inputs ??= new Map()).set(texture, input);
    sampled = true;
  }
  const visited = new Set();
  for (const [object, material] of frame.objects) {
    // A culled panel still lights the room. Preserve its material program
    // lifetime without acknowledging, or even reading, its camera pixels.
    const panel = !webgl && nodes?.roomPanels?.get(object)?.material;
    if (panel?.map || panel?.emissiveMap) (frame.mapLifetimes ??= new Map()).set(material, null);
    const instance = instances?.objects.get(object);
    if (instances ? !instance || instances.roomOnly?.has(instance) : !nodes?.fixedGeometries?.get(object)) continue;
    const selected = instance ? frame.objects.get(instance) : material;
    for (const item of Array.isArray(selected) ? selected : [selected]) {
      const original = frame.materials.get(item);
      if (!original || !instances?.projectedMaterials?.has(instance) && data(original, 'visible') !== true) continue;
      // Visibility selected the original slot. Only the material used for
      // drawing can acknowledge its texture, even if the override is hidden.
      const m = webgl && frame.overrideMaterial && data(original, 'allowOverride') === true
        ? frame.materials.get(frame.overrideMaterial) : original;
      if (!m || visited.has(m)) continue;
      visited.add(m);
      sampled = false;
      someThreeStudioMap(m, webgl, capture);
      // Material.dispose() also retires the nearest-load shader. Capture
      // that boundary before queued draws reach their first preparation.
      if (!webgl && sampled) (frame.mapLifetimes ??= new Map()).set(item, null);
    }
  }
  if (webgl && instances?.directCubes) for (const cube of instances.directCubes) capture(cube);
  if (environments) for (const source of environments) capture(source, true);
  const cutouts = frame.shadowFrame?.cutoutMaps;
  if (cutouts) for (const texture of cutouts) {
    // A color sample already requires the image, even if all shadow
    // faces cull this material. Only shadow-exclusive inputs are optional.
    if (inputs?.has(texture)) cutouts.delete(texture);
    else capture(texture);
  }
  return inputs;
}

export function captureThreeMaterialState(three, root, {overrideMaterial = null, nodeFrame = null, closeNodeFree = null,
  selectionOnly = false, copyMaterialValues = false, camera = null, exclusions = null, allowInstances = false, allowDeformations = false, allowLod = false, allowEmpty = false, lodSource = null, maxNodes = 16384, maxMaterials = 16384, maxValues = 1048576} = {}) {
  if (![maxNodes, maxMaterials, maxValues].every(n => Number.isSafeInteger(n) && n >= 0) || !maxNodes || !maxMaterials)
    fail('LIMIT', 'Invalid material snapshot capacity');
  if (selectionOnly) return captureSelections(three, root, {camera, overrideMaterial, exclusions, allowInstances, allowDeformations, allowLod, allowEmpty, lodSource, copyMaterialValues, maxNodes, maxMaterials, maxValues});
  const materials = new Map(), objects = new Map(), seen = new Set(), stack = [root];
  let values = 0;
  const claim = count => {
    if (count > maxValues - values) fail('LIMIT', 'Pending material snapshot value capacity exceeded');
    values += count;
  };
  const copyValue = makeValueCopier(three, claim);
  const fixed = nodeFrame && closeNodeFree && {
    three, closeNodeFree,
    NodeMaterial: data(three, 'NodeMaterial'),
    basic: data(three, 'MeshBasicMaterial')?.prototype,
    standard: data(three, 'MeshStandardMaterial')?.prototype,
    physical: data(three, 'MeshPhysicalMaterial')?.prototype,
    line: data(three, 'LineBasicMaterial')?.prototype,
  };
  const captureMaterial = (material, draw) => {
    if (material === null || typeof material !== 'object' || materials.has(material)) return;
    if (materials.size >= maxMaterials) fail('LIMIT', 'Material snapshot identity capacity exceeded');
    copyMaterialState(material, materials, claim, copyValue, fixed, draw);
  };
  while (stack.length) {
    const object = stack.pop();
    if (!(object instanceof three.Object3D) || seen.has(object) || !Array.isArray(object.children))
      fail('GRAPH', 'Expected an acyclic source hierarchy');
    seen.add(object);
    if (seen.size + stack.length + object.children.length > maxNodes) fail('LIMIT', 'Material snapshot node capacity exceeded');
    for (let i = object.children.length - 1; i >= 0; i--) stack.push(object.children[i]);
    // Native packets already own material selection and values. Never revisit
    // their excluded objects or manufacture another native update invocation.
    if (nodeFrame?.objects?.has(object) || nodeFrame?.excludedObjects?.has(object)) continue;
    const descriptor = Object.getOwnPropertyDescriptor(object, 'material');
    if (!descriptor || !Object.hasOwn(descriptor, 'value')) continue;
    const material = descriptor.value;
    let selected = material;
    if (Array.isArray(material)) {
      if (material.length > maxMaterials) fail('LIMIT', 'Material snapshot array capacity exceeded');
      // Ordinary material arrays contain source references, not cloned values.
      const descriptors = Object.getOwnPropertyDescriptors(material);
      if (Object.getPrototypeOf(material) !== Array.prototype ||
          Reflect.ownKeys(descriptors).some(key => typeof key !== 'string' || key !== 'length' &&
            (!/^(0|[1-9][0-9]*)$/.test(key) || Number(key) >= 4294967295)) ||
          Object.values(descriptors).some(d => !Object.hasOwn(d, 'value'))) continue;
      selected = []; Object.defineProperties(selected, descriptors);
    }
    claim(1 + (Array.isArray(selected) ? selected.length : 1));
    objects.set(object, selected);
    if (Array.isArray(selected)) for (const source of selected) captureMaterial(source);
    else captureMaterial(selected, nodeFrame?.fixedGeometries?.get(object));
  }
  if (!objects.size) return null;
  captureMaterial(overrideMaterial);
  return {materials, objects, values};
}
