/** Per-call state for small, callback-free shader and basic-material Mesh passes.
 *
 * FullScreenQuad deliberately reuses one mesh and mutable uniforms. Preparation
 * may await pipeline creation, so borrowing that mesh would draw later values.
 * Captures instead install into a private, stable execution view. The application
 * objects are never temporarily rewritten across an await. Textures keep their
 * resource identity: this captures shader inputs, not copies of GPU images.
 */
import {captureThreeUniformGroup} from './three_uniform_group_state.mjs';
import {claimWebGLGeometrySnapshot} from './gpu_buffer_geometry.mjs';
import {threeProgramSources, threeProgramDFGLUT} from './three_program.mjs';
import {compileEsslProgram} from './essl_wgsl.mjs';
import {parse} from './essl_parse.mjs';
import {preprocess} from './essl_preprocess.mjs';
import {SHADER_IDS, webglLights, webglMaterialUniforms, refreshWebGLMaterialUniforms} from './three_webgl_program.mjs';

export class ThreePassSnapshotError extends Error {
  constructor(code, message) {
    super(`THREE_PASS_${code}: ${message}`);
    this.name = 'ThreePassSnapshotError'; this.code = `THREE_PASS_${code}`;
  }
}
const fail = (code, message) => { throw new ThreePassSnapshotError(code, message); };
const own = (object, key) => {
  const d = Object.getOwnPropertyDescriptor(object, key);
  if (d && !Object.hasOwn(d, 'value')) fail('ACCESSOR', `Cannot capture accessor-backed ${key}`);
  return d?.value;
};
const view = source => Object.create(Object.getPrototypeOf(source));
const put = (object, key, value, enumerable = true) => Object.defineProperty(object, key,
  {value, writable: true, configurable: true, enumerable});
const positive = n => Number.isSafeInteger(n) && n > 0;
const TYPED_ARRAYS = new Map([Int8Array, Uint8Array, Uint8ClampedArray, Int16Array, Uint16Array, Int32Array, Uint32Array, Float32Array, Float64Array].map(Type => [Type.prototype, Type]));
const MATH = ['Vector2', 'Vector3', 'Vector4', 'Matrix3', 'Matrix4', 'Color', 'Quaternion', 'Euler', 'Plane', 'Sphere', 'Box3', 'Layers', 'Uniform'];
const TEXTURE_STATE = ['version', 'format', 'type', 'colorSpace', 'mapping', 'channel', 'wrapS', 'wrapT', 'magFilter', 'minFilter',
  'anisotropy', 'compareFunction', 'flipY', 'premultiplyAlpha', 'generateMipmaps', 'rotation', 'matrixAutoUpdate'];

/** The projection portion of pinned Renderer._updateCamera. Reversal is a
 * source-visible, one-way camera transition, including ArrayCamera children.
 * Matrix-world updates stay at the caller's existing source-order boundary. */
export function updateThreeCameraProjection(T, renderer, camera) {
  let changed = false;
  if (renderer?.reversedDepthBuffer === true && camera.reversedDepth !== true) {
    camera._reversedDepth = true;
    if (camera.isArrayCamera) for (const child of camera.cameras) child._reversedDepth = true;
    changed = true;
  }
  const coordinateSystem = renderer?.coordinateSystem ?? T.WebGPUCoordinateSystem;
  if (camera.coordinateSystem !== coordinateSystem) {
    camera.coordinateSystem = coordinateSystem;
    if (camera.isArrayCamera) for (const child of camera.cameras) child.coordinateSystem = coordinateSystem;
    changed = true;
  }
  if (changed) {
    if (typeof camera.updateProjectionMatrix !== 'function') fail('CAMERA', 'The source camera cannot update its projection');
    camera.updateProjectionMatrix();
    if (camera.isArrayCamera) for (const child of camera.cameras) child.updateProjectionMatrix();
  }
}

// Private passes use the same matrix and projection methods as their source
// counterparts. They never enter the public graph, publish a DevTools event
// or reserve a source id/UUID. In particular, the cube preflight must not
// construct a second camera before PMREMGenerator makes its real face camera.
function passRoot(T, prototype) {
  return Object.assign(Object.create(prototype), {
    isObject3D: true, name: '', parent: null, children: [], layers: new T.Layers(), visible: true,
    matrixWorld: new T.Matrix4(), matrixWorldAutoUpdate: false, matrixWorldNeedsUpdate: false,
    matrixAutoUpdate: false, renderOrder: 0, userData: {},
  });
}
export function threeClearScene(T) {
  return Object.assign(passRoot(T, T.Scene.prototype), {
    isScene: true, type: 'Scene', background: null, environment: null, fog: null, overrideMaterial: null,
    backgroundIntensity: 1, environmentIntensity: 1, backgroundBlurriness: 0,
    backgroundRotation: new T.Euler(), environmentRotation: new T.Euler(),
  });
}
export function threePassPerspective(T, fov = 50, near = 0.1, far = 2000) {
  const camera = Object.assign(passRoot(T, T.PerspectiveCamera.prototype), {
    isCamera: true, isPerspectiveCamera: true, type: 'PerspectiveCamera',
    near, far, fov, zoom: 1, aspect: 1, view: null, filmGauge: 35, filmOffset: 0,
    coordinateSystem: T.WebGLCoordinateSystem, _reversedDepth: false,
    matrix: new T.Matrix4(), matrixAutoUpdate: true, matrixWorldAutoUpdate: true,
    matrixWorldInverse: new T.Matrix4(), projectionMatrix: new T.Matrix4(), projectionMatrixInverse: new T.Matrix4(),
    position: new T.Vector3(), up: new T.Vector3(0, 1, 0), scale: new T.Vector3(1, 1, 1),
    quaternion: new T.Quaternion(), pivot: null,
  });
  camera.updateProjectionMatrix();
  return camera;
}

/** Native callbacks observe the source camera before this private execution
 * view is captured. Queued fixed draws then keep that call's projection, pose,
 * layers and viewport without invoking source clone/copy hooks. */
export function captureThreeCamera(T, source, array = false) {
  if (!(source instanceof T.Camera) || (!source.isPerspectiveCamera && !source.isOrthographicCamera) ||
      (!array && source.isArrayCamera) || source.isMultiViewCamera)
    fail('CAMERA', 'Native camera views require perspective or orthographic cameras');
  const result = view(source);
  for (const key of ['id', 'uuid', 'name', 'type', 'isCamera', 'isPerspectiveCamera', 'isOrthographicCamera',
    'isArrayCamera', 'isMultiViewCamera', 'coordinateSystem', 'near', 'far', 'zoom', 'fov', 'aspect', '_reversedDepth',
    'filmGauge', 'filmOffset', 'left', 'right', 'top', 'bottom'])
    if (key in source) put(result, key, source[key]);
  // WebGL cube captures can reach their first reversed-depth draw after being
  // queued. Their projection update needs the accepted lens/frustum inputs,
  // including a private view offset, rather than later source-camera edits.
  put(result, 'view', source.view === null ? null : {...source.view});
  for (const key of ['matrixWorld', 'matrixWorldInverse', 'projectionMatrix', 'projectionMatrixInverse'])
    put(result, key, new T.Matrix4().copy(source[key]));
  const layers = new T.Layers(); layers.mask = source.layers.mask; put(result, 'layers', layers);
  if (source.viewport) put(result, 'viewport', new T.Vector4().copy(source.viewport));
  put(result, 'parent', null); put(result, 'children', []); put(result, 'matrixWorldAutoUpdate', false);
  return result;
}

/** Background selectors and numeric controls belong to the accepted render,
 * including an explicit null while retained PMREM captures a Color scene.
 * Textures/nodes retain resource identity; mutable Color/Euler values do not. */
export function captureThreeBackground(T, scene) {
  if (scene.isScene !== true) return undefined;
  const background = scene.background, rotation = scene.backgroundRotation;
  return Object.freeze({
    background: background?.isColor ? new T.Color().copy(background) : background,
    backgroundNode: scene.backgroundNode,
    backgroundBlurriness: scene.backgroundBlurriness, backgroundIntensity: scene.backgroundIntensity,
    backgroundRotation: rotation?.isEuler ? new T.Euler(rotation.x, rotation.y, rotation.z, rotation.order) : rotation,
  });
}

/** An ArrayCamera render may wait for scene preparation. Keep every view's
 * call-time matrices, layers and viewport in a private data view; later changes
 * to the cameras array or its children must not retarget an earlier render.
 * The renderer performs the source matrix updates before calling this helper.
 * No source clone/copy hook or temporary write to an application camera runs.
 */
export function captureThreeArrayCamera(T, camera, maxViews = 256) {
  if (!(camera instanceof T.Camera) || camera.isArrayCamera !== true ||
      !Array.isArray(camera.cameras) || camera.cameras.length > maxViews || camera.isMultiViewCamera)
    fail('CAMERA', 'Expected an ordinary ArrayCamera within the view capacity');
  const copied = new Map();
  function capture(source, array = false) {
    if (copied.has(source)) return copied.get(source);
    const result = captureThreeCamera(T, source, array); copied.set(source, result);
    return result;
  }
  const result = capture(camera, true);
  put(result, 'cameras', camera.cameras.map(child => capture(child)));
  return result;
}

export function createThreePassSnapshots(T, {targets = null, maxBytes = 32 * 1024 * 1024, maxCaptureBytes = 2 * 1024 * 1024,
  maxRoots = 64, maxVertices = 6, maxValues = 65536} = {}) {
  if (![maxBytes, maxCaptureBytes, maxRoots, maxVertices, maxValues].every(positive)) fail('OPTIONS', 'Expected positive snapshot limits');
  const states = new WeakMap(), retained = new Set(), records = new Set();
  const math = new Set(MATH.map(name => T[name]?.prototype).filter(Boolean));
  let disposed = false, allocatedBytes = 0, pmremScenes = null;
  function live() { if (disposed) fail('DISPOSED', 'Pass snapshot owner is disposed'); }
  const plain = object => Object.getPrototypeOf(object) === Object.prototype || Object.getPrototypeOf(object) === null;
  function eligible(root, camera, vertexLimit = maxVertices) {
    // General scenes, instancing, user hooks and large geometry keep their existing
    // explicit live-source path. No user clone()/copy()/serialization hook runs.
    if (!T.Mesh || Object.getPrototypeOf(root ?? {}) !== T.Mesh.prototype || !T.Camera || !(camera instanceof T.Camera)) return false;
    const m = own(root, 'material'), g = own(root, 'geometry');
    if (!m || ![T.ShaderMaterial?.prototype, T.RawShaderMaterial?.prototype, T.MeshBasicMaterial?.prototype].includes(Object.getPrototypeOf(m)) ||
        !T.BufferGeometry || !(g instanceof T.BufferGeometry) || root.children?.length || root.isInstancedMesh || root.isSkinnedMesh || g.isInstancedBufferGeometry) return false;
    if (camera.children?.length || camera.isArrayCamera || (!camera.isPerspectiveCamera && !camera.isOrthographicCamera)) return false;
    if (root.onBeforeRender !== T.Object3D.prototype.onBeforeRender || root.onAfterRender !== T.Object3D.prototype.onAfterRender ||
        root.updateMatrixWorld !== T.Object3D.prototype.updateMatrixWorld ||
        root.updateMatrix !== T.Object3D.prototype.updateMatrix ||
        camera.updateMatrixWorld !== T.Camera.prototype.updateMatrixWorld ||
        camera.updateMatrix !== T.Object3D.prototype.updateMatrix ||
        m.onBeforeRender !== T.Material.prototype.onBeforeRender || m.onBeforeCompile !== T.Material.prototype.onBeforeCompile ||
        m.customProgramCacheKey !== T.Material.prototype.customProgramCacheKey) return false;
    const attributes = own(g, 'attributes'), position = attributes && own(attributes, 'position');
    if (!position || !positive(position.count) || position.count > vertexLimit || Object.values(g.morphAttributes ?? {}).some(a => a.length)) return false;
    for (const a of [...Object.values(attributes), ...(g.index ? [g.index] : [])]) {
      const owner = a.isInterleavedBufferAttribute ? a.data : a;
      const expected = owner.isInterleavedBuffer ? T.InterleavedBuffer?.prototype : T.BufferAttribute?.prototype;
      if (!expected || owner.onUploadCallback !== expected.onUploadCallback) return false;
    }
    return true;
  }
  function collect(record) {
    if (record.pending || record.installed || !records.delete(record)) return;
    allocatedBytes -= record.bytes;
    for (const [texture, listener] of record.listeners) texture.removeEventListener('dispose', listener);
    record.listeners.length = 0;
    for (const release of record.targetReleases) release();
    record.targetReleases.length = 0;
    record.data = record.camera = null;
  }
  // A FullScreenQuad reuses its mesh across passes. Count the accepted
  // projection, before another pass installs its material or draw range.
  // Wireframe counts depend on the renderer's uploaded edge index.
  function projectMesh(mesh, camera, sourceGeometry, history) {
    if (!mesh) return null;
    const {geometry, material} = mesh;
    const empty = {calls: 0, triangles: 0};
    if (!mesh.visible || !(mesh.layers.mask & camera.layers.mask)) return empty;
    if (mesh.frustumCulled) {
      if (!T.Frustum || geometry.computeBoundingSphere !== T.BufferGeometry.prototype.computeBoundingSphere) return null;
      const vp = new T.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      const frustum = new T.Frustum().setFromProjectionMatrix(vp, T.WebGLCoordinateSystem, camera.reversedDepth);
      if (!frustum.intersectsObject(mesh)) return empty;
    }
    // WebGLObjects sees the public geometry before material visibility.
    // Private views may outlive a dispose(), but cannot restore residency.
    history.projectGeometry(sourceGeometry);
    if (!material.visible) return empty;
    if (material.wireframe) return null;
    const {start, count} = geometry.drawRange;
    const limit = geometry.index?.count ?? geometry.attributes.position.count;
    const vertices = Math.min(start + count, limit) - Math.max(0, start);
    if (vertices < 0 || !Number.isFinite(vertices)) return empty;
    const calls = material.transparent === true && material.side === T.DoubleSide && material.forceSinglePass === false ? 2 : 1;
    return {calls, triangles: calls * (vertices / 3)};
  }
  function capture(root, camera, overrideMaterial = null, vertexLimit = maxVertices) {
    live();
    if (overrideMaterial) {
      if (![T.ShaderMaterial?.prototype, T.RawShaderMaterial?.prototype].includes(Object.getPrototypeOf(overrideMaterial)) ||
          Object.values(Object.getOwnPropertyDescriptors(overrideMaterial)).some(d => !Object.hasOwn(d, 'value')) ||
          overrideMaterial.onBeforeRender !== T.Material.prototype.onBeforeRender ||
          overrideMaterial.onBeforeCompile !== T.Material.prototype.onBeforeCompile ||
          overrideMaterial.customProgramCacheKey !== T.Material.prototype.customProgramCacheKey) return null;
    } else if (!eligible(root, camera, vertexLimit)) return null;
    const identity = overrideMaterial ?? root;
    let state = states.get(identity);
    if (!state && retained.size >= maxRoots) fail('BUDGET', 'Too many retained pass inputs');
    let bytes = 0, values = 0;
    const charge = n => {
      bytes += n;
      if (!Number.isSafeInteger(bytes) || bytes > maxCaptureBytes || bytes > maxBytes - allocatedBytes - (pmremScenes?.bytes ?? 0)) fail('BUDGET', 'Pass snapshots exceed their byte budget');
      if (++values > maxValues) fail('BUDGET', 'Pass snapshot contains too many values');
    };
    const memo = new Map(), textures = new Map(), targetEntries = new Map();
    function textureState(t) {
      const result = TEXTURE_STATE.map(k => own(t, k));
      const target = own(t, 'renderTarget');
      result.push(t.source, t.source?.version, target);
      // The retained owner validates an exact generation across a verified
      // composer resize. Other texture/sampler edits still invalidate capture.
      if (target && !targetEntries.has(t)) result.push(target.width, target.height, target.depth, target.samples, target.texture,
        target.depthBuffer, target.stencilBuffer, target.depthTexture, target.resolveColorBuffer);
      for (const k of ['offset', 'repeat', 'center']) { const v = own(t, k); result.push(v?.x, v?.y); }
      // Auto-updated matrices are derived from the transform fields above; a
      // previous pass may legitimately update that derived matrix during prepare.
      if (t.matrixAutoUpdate === false) result.push(...(t.matrix?.elements ?? []));
      return result;
    }
    function copy(value, depth = 0) {
      if (depth > 32) fail('BUDGET', 'Pass snapshot nesting exceeds 32 levels');
      if (value === null || value === undefined || ['number', 'boolean'].includes(typeof value)) { charge(8); return value; }
      if (typeof value === 'string') { charge(8 + value.length * 2); return value; }
      if (typeof value !== 'object') fail('VALUE', 'Pass inputs must be data, not callable values');
      if (T.Texture && value instanceof T.Texture) {
        if (!textures.has(value)) { charge(256); textures.set(value, textureState(value)); }
        return value;
      }
      if (memo.has(value)) return memo.get(value);
      if (T.UniformsGroup && Object.getPrototypeOf(value) === T.UniformsGroup.prototype) {
        const clone = view(value); memo.set(value, clone); charge(128);
        for (const key of ['id', 'name', 'usage', 'isUniformsGroup']) put(clone, key, copy(own(value, key), depth + 1));
        const uniforms = own(value, 'uniforms');
        put(clone, 'uniforms', copy(uniforms, depth + 1));
        const sources = new WeakMap();
        for (const item of uniforms) for (const uniform of Array.isArray(item) ? item : [item])
          sources.set(memo.get(uniform), uniform);
        captureThreeUniformGroup(value, clone, sources);
        return clone;
      }
      if (ArrayBuffer.isView(value)) {
        if (typeof SharedArrayBuffer !== 'undefined' && value.buffer instanceof SharedArrayBuffer) fail('VALUE', 'Shared-memory pass inputs need an explicit synchronization boundary');
        charge(value.byteLength + 64);
        const buffer = value.buffer.slice(value.byteOffset, value.byteOffset + value.byteLength);
        const Type = TYPED_ARRAYS.get(Object.getPrototypeOf(value));
        if (!Type && Object.getPrototypeOf(value) !== DataView.prototype) fail('VALUE', 'Unsupported typed-array pass input');
        const clone = Type ? new Type(buffer) : new DataView(buffer);
        memo.set(value, clone); return clone;
      }
      if (!Array.isArray(value) && !plain(value) && !math.has(Object.getPrototypeOf(value)))
        fail('VALUE', 'Unsupported mutable uniform value; use plain structs, arrays or source math values');
      const clone = Array.isArray(value) ? [] : view(value); memo.set(value, clone); charge(64 + (Array.isArray(value) ? value.length * 8 : 0));
      for (const key of Reflect.ownKeys(value)) {
        if (key === 'length' && Array.isArray(value)) continue;
        // These are internal math change notifications, not shader inputs.
        if (key === '_onChangeCallback' && math.has(Object.getPrototypeOf(value))) continue;
        // The group owner retains its layout/upload history. Copying these
        // derived fields would duplicate it and retain obsolete buffer payloads.
        if (Object.getPrototypeOf(value) === T.Uniform?.prototype && ['__data', '__offset'].includes(key)) continue;
        if (typeof key !== 'string') fail('VALUE', 'Symbol-backed pass data is not admitted');
        charge(key.length * 2 + 16); put(clone, key, copy(own(value, key), depth + 1));
      }
      if (Array.isArray(value)) clone.length = value.length;
      return clone;
    }
    function fields(source, special = {}) {
      const out = view(source); charge(128);
      for (const key of Object.getOwnPropertyNames(source)) {
        if (Object.hasOwn(special, key)) continue;
        if (['_listeners', 'userData'].includes(key)) continue;
        const value = own(source, key);
        // Only the default methods admitted above may be own properties.
        if (typeof value === 'function') {
          const prototype = Object.getPrototypeOf(source);
          if (value !== prototype[key]) fail('VALUE', `Custom callable pass field: ${key}`);
          put(out, key, value); continue;
        }
        put(out, key, copy(value));
      }
      for (const [key, value] of Object.entries(special)) put(out, key, value);
      return out;
    }
    const sourceMaterial = overrideMaterial ?? root.material, sourceGeometry = root?.geometry;
    const sourceUniforms = own(sourceMaterial, 'uniforms');
    const attributes = {}, attributeSources = {}, owners = new Map(), interleavedSources = new Map();
    function attribute(a) {
      if (owners.has(a)) return owners.get(a);
      const special = {};
      if (a.isInterleavedBufferAttribute) { const data = a.data; interleavedSources.set(a, data); special.data = attribute(data); }
      const cloned = fields(a, special); owners.set(a, cloned); return cloned;
    }
    for (const [name, descriptor] of Object.entries(Object.getOwnPropertyDescriptors(sourceGeometry?.attributes ?? {}))) {
      if (!Object.hasOwn(descriptor, 'value')) fail('ACCESSOR', `Accessor-backed geometry attribute: ${name}`);
      attributes[name] = attribute(descriptor.value); attributeSources[name] = descriptor.value;
    }
    const indexSource = sourceGeometry?.index, index = indexSource ? attribute(indexSource) : null;
    const geometry = sourceGeometry ? fields(sourceGeometry, {attributes, index, morphAttributes: {}, indirect: null}) : null;
    const material = fields(sourceMaterial);
    // Updating default transforms is part of the source render boundary. Do this
    // once on the original, then freeze only the private execution matrices.
    if (root?.matrixWorldAutoUpdate === true) root.updateMatrixWorld();
    if (camera?.parent === null && camera.matrixWorldAutoUpdate === true) camera.updateMatrixWorld();
    const rootData = root ? fields(root, {geometry, material, parent: null, children: [], animations: [],
      matrixAutoUpdate: false, matrixWorldAutoUpdate: false, matrixWorldNeedsUpdate: false}) : null;
    const cameraData = camera ? fields(camera, {parent: null, children: [], animations: [],
      matrixAutoUpdate: false, matrixWorldAutoUpdate: false, matrixWorldNeedsUpdate: false}) : null;
    const targetReleases = [], heldTargets = new Set();
    try {
      for (const texture of textures.keys()) {
        const target = targets?.getTextureTarget(texture);
        if (!target) continue;
        const entry = targets.capture(target);
        if (!heldTargets.has(entry)) {
          targetReleases.push(targets.retainGeneration(entry)); heldTargets.add(entry);
        }
        targetEntries.set(texture, entry);
        textures.set(texture, textureState(texture));
      }
    } catch (error) {
      for (const release of targetReleases) release();
      throw error;
    }
    if (!state) {
      state = {root: root ? view(root) : null, record: null, material: overrideMaterial ? view(material) : null,
        materialSource: overrideMaterial, materialViews: new WeakMap(),
        geometry: null, attributeViews: new Map(), uniformViews: new WeakMap()};
      // Type flags suffice until the first serialized install; it is not an
      // independently traversed render root until that request is prepared.
      if (state.root) { put(state.root, 'isMesh', true); put(state.root, 'isObject3D', true); }
      states.set(identity, state); retained.add(state);
    }
    const record = {state, data: rootData, camera: cameraData, bytes, pending: true, installed: false, listeners: [], stale: false,
      targetReleases};
    allocatedBytes += bytes; records.add(record);
    const resources = new Set(textures.keys());
    for (const t of textures.keys()) if (t.renderTarget) resources.add(t.renderTarget);
    const retainedTargets = new Set([...heldTargets].map(entry => entry.target));
    for (const target of retainedTargets) resources.add(target);
    for (const resource of resources) {
      // Target disposal is classified by its existing owner: a trusted resize
      // preserves this generation, while explicit disposal still retires it.
      const listener = () => { if (!retainedTargets.has(resource)) record.stale = true; };
      record.listeners.push([resource, listener]); resource.addEventListener('dispose', listener);
    }
    function check() {
      live();
      if (!record.pending) fail('RELEASED', 'Pass capture was already released');
      if (record.stale) fail('STALE', 'A captured pass texture was disposed before submission');
      for (const entry of heldTargets) {
        try { targets.assertCurrent(entry); }
        catch { fail('STALE', 'A captured pass target changed or was disposed before submission'); }
      }
      for (const [t, expected] of textures) {
        const current = textureState(t);
        if (current.length !== expected.length || current.some((v, i) => !Object.is(v, expected[i])))
          fail('STALE', 'A captured pass texture changed before submission');
      }
    }
    function overwrite(target, source, listeners = true) {
      for (const key of Object.getOwnPropertyNames(target)) if ((!listeners || key !== '_listeners') && !Object.hasOwn(source, key)) delete target[key];
      for (const key of Object.getOwnPropertyNames(source)) put(target, key, source[key]);
    }
    function install() {
      check();
      if (state.record === record) return;
      const previous = state.record;
      if (previous) { previous.installed = false; collect(previous); }
      // A FullScreenQuad cycles through different shaders even when each
      // destination always sees the same material. Recover that destination's
      // prepared identity, never the previous call's values. Keep the views
      // local to this root so independently captured meshes cannot alias.
      if (state.materialSource !== sourceMaterial) {
        if (state.material) overwrite(state.material, {});
        let target = state.materialViews.get(sourceMaterial)?.deref();
        if (!target || Object.getPrototypeOf(target) !== Object.getPrototypeOf(material)) {
          target = view(material);
          state.materialViews.set(sourceMaterial, new WeakRef(target));
        }
        state.material = target;
        state.materialSource = sourceMaterial;
      }
      // WebGL programs retain their first uniforms dictionary. Keep its private
      // identity while installing each accepted value set, just as mutations
      // of the original dictionary remain visible to an already linked program.
      // Application preset lists must not pin old copied payloads: identity is
      // needed only while an execution view or linked program retains the copy.
      if (sourceUniforms && typeof sourceUniforms === 'object') {
        let uniforms = state.uniformViews.get(sourceUniforms)?.deref();
        if (!uniforms) { uniforms = view(material.uniforms); state.uniformViews.set(sourceUniforms, new WeakRef(uniforms)); }
        overwrite(uniforms, material.uniforms, false); material.uniforms = uniforms;
      }
      overwrite(state.material, material);
      if (overrideMaterial) { record.installed = true; state.record = record; return; }
      if (state.geometrySource !== sourceGeometry) {
        state.geometry = view(geometry); state.geometrySource = sourceGeometry; state.attributeViews.clear();
      }
      const installedOwners = new Map();
      function installAttribute(source, captured) {
        if (installedOwners.has(source)) return installedOwners.get(source);
        let target = state.attributeViews.get(source);
        if (!target) { target = view(captured); state.attributeViews.set(source, target); }
        overwrite(target, captured); installedOwners.set(source, target);
        if (captured.isInterleavedBufferAttribute) target.data = installAttribute(interleavedSources.get(source), captured.data);
        return target;
      }
      const current = {};
      for (const [name, captured] of Object.entries(attributes)) current[name] = installAttribute(attributeSources[name], captured);
      const installedIndex = index ? installAttribute(indexSource, index) : null;
      overwrite(state.geometry, geometry); state.geometry.attributes = current; state.geometry.index = installedIndex;
      for (const source of state.attributeViews.keys()) if (!installedOwners.has(source)) state.attributeViews.delete(source);
      overwrite(state.root, rootData); state.root.material = state.material; state.root.geometry = state.geometry;
      record.installed = true; state.record = record;
    }
    return Object.freeze({root: state.root, camera: cameraData, material: overrideMaterial ? state.material : null,
      bytes, targetEntries, check, install, projectMesh: history => projectMesh(rootData, cameraData, sourceGeometry, history),
      release() { if (!record.pending) return; record.pending = false; collect(record); }});
  }
  return Object.freeze({capture,
    bindDevice(device) { live(); pmremScenes?.bindDevice(device); },
    capturePMREMScene(root, camera, device, options) {
      live();
      pmremScenes ??= createPMREMSceneSnapshots(T, {maxBytes, maxCaptureBytes, maxRoots, maxValues,
        available: () => maxBytes - allocatedBytes});
      return pmremScenes.capture(root, camera, device, options);
    },
    // The retained r186 PMREM helper draws six faces in one 36-vertex mesh.
    // Its caller verifies the generator's private mesh/material identities;
    // keep this larger capture profile restricted to the source plane layout.
    capturePMREM(root, camera) {
      const geometry = own(root, 'geometry'), attributes = geometry && own(geometry, 'attributes');
      const position = attributes && own(attributes, 'position'), direction = attributes && own(attributes, 'outputDirection');
      if (!attributes || Object.keys(attributes).length !== 2 || geometry.index !== null ||
          ![position, direction].every(attribute => attribute?.itemSize === 3 && attribute.count === 36 &&
            Object.getPrototypeOf(attribute.array) === Float32Array.prototype)) return null;
      return capture(root, camera, null, 36);
    },
    // A verified pass's scene-wide ShaderMaterial override reuses the same
    // bounded value copies and sampled-target leases as a fullscreen pass.
    // Its stable private material is installed only during serialized work.
    captureMaterial(material) { return material ? capture(null, null, material) : null; },
    // A retained generator has a finite private mesh generation. Retire those
    // roots only after its accepted draws drain, without evicting application
    // fullscreen roots or resetting their shared uniform/upload identities.
    retire(root) {
      if (pmremScenes?.has(root)) { pmremScenes.retire(root); return; }
      const state = states.get(root);
      if (!state) return;
      const owned = [...records].filter(record => record.state === state);
      if (owned.some(record => record.pending)) fail('PENDING', 'Cannot retire a pass root with queued draws');
      for (const record of owned) { record.installed = false; collect(record); }
      for (const value of [state.root, state.material, state.geometry])
        if (value) for (const key of Object.getOwnPropertyNames(value)) delete value[key];
      state.record = state.material = state.geometry = state.materialSource = state.geometrySource = null;
      state.attributeViews.clear(); state.uniformViews = new WeakMap();
      states.delete(root); retained.delete(state);
    },
    get allocatedBytes() { return allocatedBytes + (pmremScenes?.bytes ?? 0); }, get rootCount() { return retained.size + (pmremScenes?.roots ?? 0); },
    dispose() {
      if (disposed) return; disposed = true; pmremScenes?.dispose();
      for (const record of [...records]) { record.pending = record.installed = false; collect(record); }
      // WeakMap entries and renderer lookup keys may outlive disposal. Leave no
      // copied uniform/geometry payload reachable through those private views.
      for (const state of retained) {
        const data = state.root ?? state.material;
        if (data) for (const key of Object.getOwnPropertyNames(data)) delete data[key];
        state.record = state.material = state.geometry = state.materialSource = state.geometrySource = null;
        state.attributeViews.clear(); state.uniformViews = new WeakMap();
      }
      retained.clear();
    },
  });
}

/** A declared sampler is not necessarily a GL-active uniform. Admit a small
 * output-rooted shader profile before acknowledging any source texture upload.
 * Every sampler must contribute to the single fragment output through positive
 * arithmetic. Dead declarations, helper calls and retained GL uniform state
 * need their own source-use proof; reflection alone cannot authorize a capture. */
function inspectPMREMShaderSamplers(source, reflection, material, skinned) {
  if (!material.isShaderMaterial) return;
  const refuse = () => fail('SCENE', 'PMREM shader samplers require a single directly sampled fragment output and source-updated uniforms');
  if (material.lights === true || Object.values(material.uniforms ?? {}).some(uniform => uniform?.needsUpdate === false)) refuse();
  for (const binding of reflection.textures) if (material.uniforms?.[binding.name] !== undefined &&
      (binding.name === 'dfgLUT' || skinned && binding.name === 'boneTexture')) refuse();
  if (reflection.textures.length === 0) return;
  const declarations = parse(preprocess(source.fragment).tokens);
  const calls = new Set(['texture2D', 'textureCube', 'texture', 'mix']);
  if (declarations.some(d => (d.k === 'func' || d.k === 'proto') && calls.has(d.name))) refuse();
  const mains = declarations.filter(d => d.k === 'func' && d.name === 'main');
  if (mains.length !== 1 || mains[0].params.length) refuse();
  const statements = mains[0].body.list.filter(statement => statement.k !== 'empty');
  const assignment = statements[0]?.e;
  const outputs = declarations.filter(d => d.k === 'var' && d.q.storage === 'out');
  const output = outputs.length === 0 ? 'gl_FragColor'
    : outputs.length === 1 && outputs[0].type.name === 'vec4' && !outputs[0].type.array &&
      outputs[0].list.length === 1 && !outputs[0].list[0].array ? outputs[0].list[0].name : null;
  if (statements.length !== 1 || statements[0].k !== 'expr' || assignment?.k !== 'assign' ||
      assignment.op !== '=' || assignment.target.k !== 'id' || assignment.target.name !== output) refuse();
  const inputs = new Set(['gl_FragCoord']), scalars = new Set();
  for (const d of declarations) if (d.k === 'var' && ['uniform', 'in', 'varying'].includes(d.q.storage))
    for (const v of d.list) {
      if (!d.type.name.includes('sampler')) inputs.add(v.name);
      if (d.q.storage === 'uniform' && d.type.name === 'float' && !d.type.array && !v.array && !v.init) scalars.add(v.name);
    }
  const unparen = value => { while (value?.k === 'paren') value = value.e; return value; };
  const literal = value => { const node = unparen(value); return node?.k === 'num' ? Math.fround(Number(node.v.replace(/^0x/i.test(node.v) ? /[uU]$/ : /[fFuU]$/, ''))) : NaN; };
  const normal = value => Number.isFinite(value) && value >= 2 ** -126;
  function pure(value, depth = 0) {
    if (depth > 32) refuse();
    const node = unparen(value);
    if (node?.k === 'id') return inputs.has(node.name);
    if (node?.k === 'num') return Number.isFinite(literal(node));
    if (node?.k === 'bool') return true;
    if (node?.k === 'field') return /^[xyzwrgbastpq]{1,4}$/.test(node.name) && pure(node.a, depth + 1);
    if (node?.k === 'index') return pure(node.a, depth + 1) && pure(node.index, depth + 1);
    if (node?.k === 'unary') return ['+', '-'].includes(node.op) && pure(node.a, depth + 1);
    if (node?.k === 'bin') return ['+', '-', '*', '/'].includes(node.op) && pure(node.a, depth + 1) && pure(node.b, depth + 1);
    return node?.k === 'ctor' && !node.type.array && /^(?:bool|float|int|uint|[biu]?vec[234]|mat[234](?:x[234])?)$/.test(node.type.name) &&
      node.args.every(argument => pure(argument, depth + 1));
  }
  // Module initializers must not invoke an effectful helper before main().
  for (const d of declarations) if (d.k === 'var') for (const v of d.list) if (v.init) {
    if (!pure(v.init)) refuse(); inputs.add(v.name);
  }
  const key = (name, element) => name + ':' + (element ?? '');
  const expected = new Set(reflection.textures.map(binding => key(binding.name, binding.element)));
  const scale = (weights, factor) => new Map([...weights].map(([name, weight]) => {
    const next = Math.fround(weight * factor); if (!normal(next)) refuse(); return [name, next];
  }));
  const combine = (left, right) => {
    const result = new Map(left);
    for (const [name, weight] of right) {
      const next = Math.fround((result.get(name) ?? 0) + weight); if (!normal(next)) refuse(); result.set(name, next);
    }
    return result;
  };
  function sampled(value, depth = 0) {
    if (depth > 32) refuse();
    const node = unparen(value);
    if (node?.k === 'field' && /^[xyzwrgbastpq]{1,4}$/.test(node.name)) return sampled(node.a, depth + 1);
    if (node?.k === 'bin' && node.op === '+') return combine(sampled(node.a, depth + 1), sampled(node.b, depth + 1));
    if (node?.k === 'bin' && node.op === '*') {
      for (const [factor, expression] of [[node.a, node.b], [node.b, node.a]]) {
        const scalar = unparen(factor), number = literal(scalar);
        if (scalar?.k === 'id' && scalars.has(scalar.name)) return sampled(expression, depth + 1);
        if (normal(number)) return scale(sampled(expression, depth + 1), number);
      }
      refuse();
    }
    if (node?.k === 'call' && node.name === 'mix' && node.args.length === 3) {
      const weight = literal(node.args[2]);
      if (!(weight > 0 && weight < 1)) refuse();
      return combine(scale(sampled(node.args[0], depth + 1), Math.fround(1 - weight)),
        scale(sampled(node.args[1], depth + 1), weight));
    }
    if (node?.k !== 'call' || !['texture2D', 'textureCube', 'texture'].includes(node.name) ||
        node.args.length !== 2 || !pure(node.args[1])) refuse();
    const sampler = unparen(node.args[0]);
    let name = sampler?.k === 'id' ? key(sampler.name, null) : null;
    if (sampler?.k === 'index' && sampler.a.k === 'id') {
      const index = literal(sampler.index); if (!Number.isSafeInteger(index) || index < 0) refuse();
      name = key(sampler.a.name, index);
    }
    if (!expected.has(name)) refuse();
    return new Map([[name, 1]]);
  }
  const used = sampled(assignment.value);
  if ([...expected].some(name => !used.has(name))) refuse();
}

/** Detached, callback-free WebGL PMREM scene views. These retain source upload
 * versions across captures; their attribute owner is intentionally separate
 * from ordinary WebGL scene bridges until an explicit disposal boundary. */
function createPMREMSceneSnapshots(T, {maxBytes, maxCaptureBytes, maxRoots, maxValues, available}) {
  const states = new WeakMap(), retained = new Set(), records = new Set(), histories = new Map(), resources = new Map();
  const morphHistories = new Map();
  const duplicate = value => new (TYPED_ARRAYS.get(Object.getPrototypeOf(value)))(value);
  // A captured Sky is also the visible background mesh. Its small, ordinary
  // box buffers can use the same accepted image for both draws. Each pending
  // cube already owns a deep copy, so live uploads cannot alter earlier faces.
  const token = {skyImage(owner) {
    const history = histories.get(owner);
    return history?.sky ? history : null;
  }};
  const math = new Set([...MATH, 'Fog', 'FogExp2'].map(name => T[name]?.prototype).filter(Boolean));
  let bytes = 0, historyBytes = 0, disposed = false, boundDevice = null;
  const field = (object, key) => {
    for (let value = object; value; value = Object.getPrototypeOf(value))
      if (Object.hasOwn(value, key)) return own(value, key);
  };
  const ordinaryMatrix = matrix => Object.getPrototypeOf(matrix ?? {}) === T.Matrix4.prototype &&
    Object.values(Object.getOwnPropertyDescriptors(matrix)).every(property => Object.hasOwn(property, 'value')) &&
    Array.isArray(matrix.elements) && matrix.elements.length === 16;
  const drawable = object => object.isMesh || object.isLine || object.isPoints || object.isSprite;
  const drawablePrototype = object => object.isSprite ? T.Sprite.prototype : object.isPoints ? T.Points.prototype :
    object.isLine ? T.Line.prototype : object.isSkinnedMesh ? T.SkinnedMesh.prototype : T.Mesh.prototype;
  const inspectMaterial = material => {
    if (material && (!(material instanceof T.Material) || field(material, 'onBeforeRender') !== T.Material.prototype.onBeforeRender ||
        field(material, 'onBeforeCompile') !== T.Material.prototype.onBeforeCompile ||
        field(material, 'customProgramCacheKey') !== T.Material.prototype.customProgramCacheKey || material.transmission > 0 || material.wireframe || material.envMap))
      fail('SCENE', 'PMREM scene materials require ordinary source programs without custom hooks, environments or transmission');
  };
  function inspectMorphs(object) {
    const geometry = object.geometry, attributes = geometry.morphAttributes;
    if (!attributes || ![Object.prototype, null].includes(Object.getPrototypeOf(attributes)))
      fail('SCENE', 'PMREM morph targets require ordinary source attribute lists');
    const count = attributes.position?.length ?? attributes.normal?.length ?? attributes.color?.length ?? 0;
    if (!count) return null;
    // r186 WebGLMorphtargets reads position.count while packing every target.
    // Per-instance weights have a different texture/upload lifetime.
    if (!Array.isArray(attributes.position) || attributes.position.length !== count || object.isInstancedMesh ||
        !Array.isArray(object.morphTargetInfluences) || object.morphTargetInfluences.length !== count ||
        object.morphTargetInfluences.some(value => typeof value !== 'number') || count > maxValues ||
        !positive(geometry.attributes.position?.count))
      fail('SCENE', 'PMREM morphs require source position targets and ordinary per-mesh influences');
    const signature = [], vertexCount = geometry.attributes.position.count;
    if (Object.keys(attributes).some(name => !['position', 'normal', 'color'].includes(name)))
      fail('SCENE', 'PMREM morph targets require matching position, normal and color lists');
    for (const name of ['position', 'normal', 'color']) {
      if (!Object.hasOwn(attributes, name)) continue;
      const list = attributes[name];
      if (!Array.isArray(list) || list.length !== count)
        fail('SCENE', 'PMREM morph targets require matching position, normal and color lists');
      signature.push(name, list.length);
      for (const attribute of list) {
        const interleaved = attribute instanceof T.InterleavedBufferAttribute;
        const owner = interleaved ? attribute.data : attribute, array = own(owner, 'array');
        const prototype = interleaved ? T.InterleavedBufferAttribute.prototype :
          attribute instanceof T.Float16BufferAttribute ? T.Float16BufferAttribute.prototype : T.BufferAttribute.prototype;
        if (!(attribute instanceof T.BufferAttribute) && !interleaved ||
            ![3, ...(name === 'color' ? [4] : [])].includes(attribute.itemSize) || attribute.count !== vertexCount ||
            Object.values(Object.getOwnPropertyDescriptors(attribute)).some(property => !Object.hasOwn(property, 'value')) ||
            interleaved && (Object.values(Object.getOwnPropertyDescriptors(owner)).some(property => !Object.hasOwn(property, 'value')) ||
              !Number.isSafeInteger(owner.stride) || owner.stride < attribute.itemSize || !Number.isSafeInteger(attribute.offset) ||
              attribute.offset < 0 || attribute.offset + attribute.itemSize > owner.stride) ||
            !TYPED_ARRAYS.has(Object.getPrototypeOf(array ?? {})) || !(array.buffer instanceof ArrayBuffer) || array.buffer.resizable ||
            ['getX', 'getY', 'getZ', 'getW'].some(key => field(attribute, key) !== prototype[key]))
          fail('SCENE', 'PMREM morph inputs require fixed CPU attributes and source component reads');
        signature.push(attribute.itemSize, attribute.count);
      }
    }
    return {count, signature: JSON.stringify(signature), vertexCount};
  }
  function inspectSkeleton(object) {
    const skeleton = object.skeleton, attributes = object.geometry.attributes;
    if (Object.getPrototypeOf(object) !== T.SkinnedMesh.prototype ||
        Object.getPrototypeOf(skeleton ?? {}) !== T.Skeleton.prototype ||
        Object.values(Object.getOwnPropertyDescriptors(skeleton)).some(property => !Object.hasOwn(property, 'value')) ||
        field(skeleton, 'update') !== T.Skeleton.prototype.update ||
        field(skeleton, 'computeBoneTexture') !== T.Skeleton.prototype.computeBoneTexture ||
        !Array.isArray(skeleton.bones) || !skeleton.bones.length || skeleton.bones.length > maxValues ||
        !Array.isArray(skeleton.boneInverses) || skeleton.boneInverses.length !== skeleton.bones.length ||
        ![T.AttachedBindMode, T.DetachedBindMode].includes(object.bindMode) ||
        !ordinaryMatrix(object.bindMatrix) || !ordinaryMatrix(object.bindMatrixInverse) ||
        !attributes.skinIndex || attributes.skinIndex.itemSize !== 4 ||
        !attributes.skinWeight || attributes.skinWeight.itemSize !== 4 ||
        field(object, 'getVertexPosition') !== T.SkinnedMesh.prototype.getVertexPosition ||
        field(object, 'applyBoneTransform') !== T.SkinnedMesh.prototype.applyBoneTransform)
      fail('SCENE', 'PMREM skinning requires an ordinary bound source skeleton and skin attributes');
    for (let i = 0; i < skeleton.bones.length; i++) {
      const bone = skeleton.bones[i];
      if (Object.getPrototypeOf(bone ?? {}) !== T.Bone.prototype || !ordinaryMatrix(bone.matrixWorld) ||
          !ordinaryMatrix(skeleton.boneInverses[i]) ||
          Object.values(Object.getOwnPropertyDescriptors(bone)).some(property => !Object.hasOwn(property, 'value')))
        fail('SCENE', 'PMREM skeleton bones and inverse binds require ordinary source matrix data');
    }
    const palette = skeleton.boneMatrices, texture = skeleton.boneTexture;
    const size = Math.max(4, Math.ceil(Math.sqrt(skeleton.bones.length * 4) / 4) * 4);
    if (Object.getPrototypeOf(palette ?? {}) !== Float32Array.prototype ||
        !(palette.buffer instanceof ArrayBuffer) || palette.buffer.resizable || palette.length < skeleton.bones.length * 16 ||
        texture !== null && (Object.getPrototypeOf(texture) !== T.DataTexture.prototype ||
          texture.image.data !== palette || texture.format !== T.RGBAFormat || texture.type !== T.FloatType ||
          texture.image.width !== size || texture.image.height !== size || palette.length !== size * size * 4 ||
          texture.internalFormat !== null || texture.updateRanges.length ||
          texture.onUpdate !== null || texture.source.dataReady !== true || texture.flipY || texture.premultiplyAlpha ||
          texture.colorSpace !== T.NoColorSpace || texture.generateMipmaps || texture.mipmaps.length ||
          texture.unpackAlignment !== 1 || texture.minFilter !== T.NearestFilter || texture.magFilter !== T.NearestFilter ||
          Object.values(Object.getOwnPropertyDescriptors(texture)).some(property => !Object.hasOwn(property, 'value'))))
      fail('SCENE', 'PMREM skeleton palettes require source-owned fixed floating-point bone data');
  }
  const live = () => { if (disposed) fail('DISPOSED', 'PMREM scene snapshot owner is disposed'); };
  const releaseHistory = owner => {
    const history = histories.get(owner);
    if (history) { histories.delete(owner); historyBytes -= history.array.byteLength; history.release?.(); }
  };
  const releaseMorphHistory = geometry => {
    const history = morphHistories.get(geometry);
    if (history) { morphHistories.delete(geometry); history.active = false; collectMorphHistory(history); }
  };
  const collectMorphHistory = history => { if (!history.active && !history.references) historyBytes -= history.bytes; };
  function bindDevice(device) {
    live();
    if (!device || boundDevice && boundDevice !== device) fail('SCENE', 'PMREM geometry histories require one renderer device');
    if (boundDevice === device) return;
    const claimed = [];
    try {
      for (const [owner, history] of histories) if (!history.release)
        claimed.push([history, claimWebGLGeometrySnapshot(device, owner, token)]);
    } catch (error) { for (const [, release] of claimed) release(); throw error; }
    for (const [history, release] of claimed) history.release = release;
    boundDevice = device;
  }
  function observe(resource, owners) {
    let record = resources.get(resource);
    if (!record) {
      const listener = () => {
        resource.removeEventListener('dispose', listener);
        resources.delete(resource); for (const owner of record.owners) releaseHistory(owner);
        releaseMorphHistory(resource);
      };
      resources.set(resource, record = {owners: new Set(), listener}); resource.addEventListener('dispose', listener);
    }
    for (const owner of owners) record.owners.add(owner);
  }
  function collect(record) {
    if (record.pending || record.installed || !records.delete(record)) return;
    bytes -= record.bytes;
    for (const input of record.textureInputs) input.release();
    for (const history of record.morphs.values()) { history.references--; collectMorphHistory(history); }
    record.textureInputs.length = 0; record.data = record.sources = record.morphs = null;
  }
  function capture(root, camera, device, {cube = false, position = null, sortObjects = true, captureTexture = null} = {}) {
    live();
    if (device) bindDevice(device);
    if (!(root instanceof T.Object3D) || !(camera instanceof T.Camera) || camera.isArrayCamera ||
        camera.updateMatrixWorld !== T.Camera.prototype.updateMatrixWorld)
      fail('SCENE', 'PMREM scene capture requires source objects and an ordinary camera');
    const overrideMaterial = root.isScene === true ? root.overrideMaterial : null;
    inspectMaterial(overrideMaterial);
    let state = states.get(root);
    if (!state && retained.size >= maxRoots) fail('BUDGET', 'Too many PMREM scene roots');
    const nodes = [], stack = [root], seen = new Set(), sourceResources = new Map(), morphLayouts = new Map();
    const sourceOwners = geometry => [...Object.values(geometry.attributes), ...(geometry.index ? [geometry.index] : [])]
      .map(attribute => attribute.isInterleavedBufferAttribute ? attribute.data : attribute);
    while (stack.length) {
      const object = stack.pop();
      if (!(object instanceof T.Object3D) || seen.has(object) || seen.size >= maxValues || !Array.isArray(object.children))
        fail('SCENE', 'PMREM capture requires a bounded source hierarchy');
      seen.add(object); nodes.push(object);
      if (field(object, 'onBeforeRender') !== T.Object3D.prototype.onBeforeRender || field(object, 'onAfterRender') !== T.Object3D.prototype.onAfterRender ||
          field(object, 'updateMatrixWorld') !== (object.isSkinnedMesh ? T.SkinnedMesh.prototype : T.Object3D.prototype).updateMatrixWorld ||
          field(object, 'updateMatrix') !== T.Object3D.prototype.updateMatrix)
        fail('SCENE', 'PMREM scene callbacks require their source synchronous draw owner');
      if (object.isScene && (object.background && !object.background.isColor || object.environment))
        fail('SCENE', 'PMREM scene capture currently requires a solid background without an environment');
      if (object.isLOD || object.isBatchedMesh ||
          object.isLight && object.castShadow || object.isInstancedMesh && object.morphTexture)
        fail('SCENE', 'PMREM capture requires source meshes, lines, points, sprites, CPU instances and unshadowed lights');
      if (drawable(object)) {
        const geometry = object.geometry, materials = Array.isArray(object.material) ? object.material : [object.material];
        if (!(geometry instanceof T.BufferGeometry))
          fail('SCENE', 'PMREM scene geometry requires source BufferGeometry');
        const morphs = inspectMorphs(object);
        if (morphs) morphLayouts.set(geometry, morphs);
        for (const material of materials) inspectMaterial(material);
        if (morphs) for (const material of [...materials, overrideMaterial]) if (material?.isShaderMaterial &&
            ['morphTargetsTexture', 'morphTargetsTextureSize', 'morphTargetBaseInfluence', 'morphTargetInfluences', 'morphTexture']
              .some(key => Object.hasOwn(material.uniforms, key)))
          fail('SCENE', 'PMREM shader uniforms cannot replace renderer-owned morph inputs');
        sourceResources.set(geometry, sourceOwners(geometry));
        if (object.isSkinnedMesh) inspectSkeleton(object);
        if (field(object, 'intersectsFrustum') !== drawablePrototype(object).intersectsFrustum ||
            field(geometry, 'computeBoundingSphere') !== T.BufferGeometry.prototype.computeBoundingSphere ||
            object.isInstancedMesh && field(object, 'computeBoundingSphere') !== T.InstancedMesh.prototype.computeBoundingSphere ||
            object.isSkinnedMesh && field(object, 'computeBoundingSphere') !== T.SkinnedMesh.prototype.computeBoundingSphere)
          fail('SCENE', 'PMREM bounds require ordinary source computation');
        if (object.isInstancedMesh) sourceResources.set(object, [object.instanceMatrix, ...(object.instanceColor ? [object.instanceColor] : [])]);
      }
      stack.push(...object.children);
    }
    const paletteBuffers = new Map(), paletteTextures = new Set();
    for (const object of nodes) if (object.isSkinnedMesh) {
      const skeleton = object.skeleton, buffer = skeleton.boneMatrices.buffer;
      if (paletteBuffers.has(buffer) && paletteBuffers.get(buffer) !== skeleton)
        fail('SCENE', 'PMREM skeletons require independent palette arrays or one shared Skeleton');
      paletteBuffers.set(buffer, skeleton);
      if (skeleton.boneTexture) paletteTextures.add(skeleton.boneTexture);
    }
    for (const owners of sourceResources.values()) for (const owner of owners)
      if (paletteBuffers.has(own(owner, 'array')?.buffer))
        fail('SCENE', 'PMREM skeleton palettes cannot also serve as geometry upload inputs');
    for (const geometry of morphLayouts.keys()) for (const attribute of Object.values(geometry.morphAttributes).flat())
      if (paletteBuffers.has(own(attribute.isInterleavedBufferAttribute ? attribute.data : attribute, 'array')?.buffer))
        fail('SCENE', 'PMREM skeleton palettes cannot also serve as morph target inputs');
    if (root.matrixWorldAutoUpdate === true) root.updateMatrixWorld();
    if (camera.parent === null && camera.matrixWorldAutoUpdate === true) camera.updateMatrixWorld();

    const frusta = [], project = new T.Matrix4(), forward = [1, 1, 1, -1, -1, -1], up = [1, -1, 1, 1, 1, 1];
    for (let face = 0; face < (cube ? 6 : 1); face++) {
      if (cube) {
        const axis = face % 3;
        camera.position.copy(position); camera.up.set(0, axis === 1 ? 0 : up[face], axis === 1 ? up[face] : 0);
        const look = new T.Vector3().copy(position); look.setComponent(axis, look.getComponent(axis) + forward[face]); camera.lookAt(look);
        camera.updateMatrixWorld();
      }
      frusta.push(new T.Frustum().setFromProjectionMatrix(project.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse),
        camera.coordinateSystem, camera.reversedDepth));
    }
    const selectedOwners = new Set(), selectedMaterials = new Map(), selectedMorphs = new Set(), sceneLights = [], visible = [root];
    const selectedGeometries = new Set();
    const skeletonUpdates = frusta.map(() => new Set()), skeletonTextures = frusta.map(() => new Set());
    while (visible.length) {
      const object = visible.pop(); if (object.visible === false) continue;
      if (object.isLight && object.layers.test(camera.layers)) sceneLights.push(object);
      if (drawable(object) && object.layers.test(camera.layers) &&
          (!object.frustumCulled || frusta.some(frustum => object.intersectsFrustum(frustum)))) {
        const geometry = object.geometry, materials = !object.isSprite && Array.isArray(object.material)
          ? geometry.groups.map(group => [object.material[group.materialIndex], group]) : [[object.material, null]];
        // WebGLRenderer sets the program (and its sampled uniforms) before
        // checking the draw range, including an otherwise empty draw.
        for (const [material] of materials) if (material?.visible) {
          // Source list membership and sorting use the object's original
          // material. The override is selected only for the accepted draw;
          // its own visibility does not remove a visible original material.
          const selected = material.allowOverride === true && overrideMaterial !== null ? overrideMaterial : material;
          let objects = selectedMaterials.get(selected);
          if (!objects) selectedMaterials.set(selected, objects = new Set());
          objects.add(object);
          if (morphLayouts.has(geometry)) selectedMorphs.add(geometry);
        }
        if (object.isSkinnedMesh) for (let face = 0; face < frusta.length; face++) {
          if (object.frustumCulled && !frusta[face].intersectsObject(object)) continue;
          skeletonUpdates[face].add(object.skeleton);
          if (materials.some(([material]) => material?.visible)) skeletonTextures[face].add(object.skeleton);
        }
        // WebGLObjects uploads vertex/instance data before material selection.
        selectedGeometries.add(geometry);
        for (const attribute of Object.values(geometry.attributes))
          selectedOwners.add(attribute.isInterleavedBufferAttribute ? attribute.data : attribute);
        if (object.isInstancedMesh) for (const owner of sourceResources.get(object)) selectedOwners.add(owner);
        if (sortObjects && !object.isSprite) {
          const bounds = object.boundingSphere !== undefined ? object : geometry;
          if (bounds.boundingSphere === null) bounds.computeBoundingSphere();
        }
        if (geometry.index && materials.some(([material, group]) => {
          const range = geometry.drawRange, start = Math.max(0, range.start, group?.start ?? 0),
            end = Math.min(geometry.index.count, range.start + range.count, group ? group.start + group.count : Infinity);
          return material?.visible && end - start >= 0 && end - start !== Infinity;
        })) selectedOwners.add(geometry.index);
      }
      visible.push(...object.children);
    }
    let charged = 0, values = 0, addedHistory = 0;
    const pending = new Map(), pendingMorphs = new Map(), capturedMorphs = new Map(), morphOwners = new Set();
    const sources = new Map(), memo = new Map(), materialTextures = new Map(), textureInputs = [];
    const charge = size => {
      charged += size;
      if (++values > maxValues || charged > maxCaptureBytes || charged + bytes + historyBytes + addedHistory > Math.min(maxBytes, available()))
        fail('BUDGET', 'PMREM scene snapshots exceed their byte/value budget');
    };
    const attributeOwners = new Set([...sourceResources.values()].flat());
    function morphInputs(geometry) {
      const layout = morphLayouts.get(geometry);
      if (!layout) return geometry.morphAttributes;
      // No source draw observes these targets. Do not establish history or
      // retain unused mutable arrays for hidden/layer-excluded meshes.
      if (!selectedMorphs.has(geometry)) return {};
      let history = pendingMorphs.get(geometry) ?? morphHistories.get(geometry);
      if (history && history.count === layout.count && history.signature !== layout.signature)
        fail('SCENE', 'Dispose PMREM geometry before changing a morph target layout without changing its count');
      if (!history || history.count !== layout.count) {
        // Like WebGLMorphtargets, neither attribute.version nor a replacement
        // array republishes targets at an unchanged count. Decode normalized
        // and interleaved inputs at the first selected draw's f32 boundary.
        const size = Object.values(geometry.morphAttributes).flat().reduce((sum, attribute) =>
          sum + attribute.count * attribute.itemSize * 4 + 128, 128);
        if (!Number.isSafeInteger(size) || size > maxCaptureBytes - charged ||
            charged + size * 2 + bytes + historyBytes + addedHistory > Math.min(maxBytes, available()))
          fail('BUDGET', 'PMREM morph history exceeds the remaining snapshot budget');
        const attributes = {};
        for (const [name, list] of Object.entries(geometry.morphAttributes)) attributes[name] = list.map(attribute => {
          const array = new Float32Array(attribute.count * attribute.itemSize);
          for (let index = 0; index < attribute.count; index++) for (let component = 0; component < attribute.itemSize; component++)
            array[index * attribute.itemSize + component] = attribute[['getX', 'getY', 'getZ', 'getW'][component]](index);
          // A private decoded view must not consume the public attribute-ID
          // sequence merely because a source texture is being captured.
          const decoded = Object.create(T.BufferAttribute.prototype);
          for (const [key, value] of Object.entries({isBufferAttribute: true, name: attribute.name ?? '', array,
            itemSize: attribute.itemSize, count: attribute.count, normalized: false, usage: T.StaticDrawUsage,
            updateRanges: [], gpuType: T.FloatType, version: 0})) put(decoded, key, value);
          put(decoded, 'id', own(attribute, 'id'), false); return decoded;
        });
        history = {count: layout.count, signature: layout.signature, attributes, bytes: size, generation: {}, references: 0, active: true};
        pendingMorphs.set(geometry, history); addedHistory += size;
      }
      capturedMorphs.set(geometry, history);
      for (const attribute of Object.values(history.attributes).flat()) morphOwners.add(attribute);
      return history.attributes;
    }
    function uploaded(owner) {
      if (pending.has(owner)) return pending.get(owner);
      const previous = histories.get(owner), array = own(owner, 'array'), version = own(owner, 'version');
      const prototype = owner.isInterleavedBuffer ? T.InterleavedBuffer.prototype : T.BufferAttribute.prototype;
      if (!TYPED_ARRAYS.has(Object.getPrototypeOf(array ?? {})) || !(array.buffer instanceof ArrayBuffer) || array.buffer.resizable ||
          field(owner, 'onUploadCallback') !== prototype.onUploadCallback || field(owner, 'clearUpdateRanges') !== prototype.clearUpdateRanges ||
          owner.isStorageBufferAttribute || owner.isStorageInstancedBufferAttribute || !Number.isSafeInteger(version) || version < 0)
        fail('SCENE', 'PMREM attributes require fixed CPU arrays and default upload callbacks');
      if (previous && (previous.array.constructor !== array.constructor || previous.array.length !== array.length))
        fail('SCENE', 'Replace or dispose resized PMREM attributes before another capture');
      const copies = !previous || version > previous.version ? 2 : 1;
      if (array.byteLength > maxCaptureBytes - charged ||
          charged + copies * array.byteLength + bytes + historyBytes + addedHistory > Math.min(maxBytes, available()))
        fail('BUDGET', 'PMREM attribute history exceeds the remaining snapshot budget');
      const sky = previous?.sky ?? (own(root, 'isSky') === true && root.isMesh && root.children.length === 0 &&
        root.geometry instanceof T.BoxGeometry && owner instanceof T.BufferAttribute &&
        !owner.isInstancedBufferAttribute && (array instanceof Float32Array || array instanceof Uint16Array));
      const next = {array: previous?.array ?? duplicate(array), version: previous?.version ?? version,
        clear: false, release: previous?.release, sky};
      if (!previous) {
        addedHistory += array.byteLength;
        if (boundDevice) next.release = claimWebGLGeometrySnapshot(boundDevice, owner, token);
      } else if (version > previous.version) {
        next.array = duplicate(previous.array); next.version = version;
        const ranges = owner.updateRanges.map(range => ({start: range.start, count: range.count, source: range}));
        for (const range of ranges) if (!Number.isSafeInteger(range.start) || range.start < 0 ||
            !Number.isSafeInteger(range.count) || range.count < 0 || range.start + range.count > array.length)
          fail('SCENE', 'Invalid PMREM attribute update range');
        ranges.sort((a, b) => a.start - b.start);
        const merged = [];
        for (const range of ranges) {
          const last = merged.at(-1);
          if (last && range.start <= last.start + last.count + 1) last.count = Math.max(last.count, range.start + range.count - last.start);
          else merged.push(range);
        }
        if (!merged.length) next.array.set(array);
        else for (const {start, count} of merged) next.array.set(array.subarray(start, count ? start + count : array.length), start);
        next.clear = merged.length > 0; next.ranges = merged;
      }
      pending.set(owner, next); return next;
    }
    function copy(value, depth = 0, materialOwner = null) {
      if (depth > 48) fail('BUDGET', 'PMREM scene data nesting is too deep');
      if (value == null || ['number', 'boolean', 'string'].includes(typeof value)) { charge(typeof value === 'string' ? value.length * 2 : 8); return value; }
      if (typeof value !== 'object') fail('SCENE', 'PMREM capture requires ordinary data fields');
      if (value instanceof T.Texture) {
        if (paletteTextures.has(value) || paletteBuffers.has(value.image?.data?.buffer))
          fail('SCENE', 'PMREM skeleton textures cannot also serve as material map inputs');
        if (!materialOwner)
          fail('SCENE', 'PMREM texture capture requires material maps or admitted shader sampler uniforms');
        if (field(value, 'updateMatrix') !== T.Texture.prototype.updateMatrix ||
            Object.values(Object.getOwnPropertyDescriptors(value)).some(descriptor => !Object.hasOwn(descriptor, 'value')))
          fail('SCENE', 'PMREM material maps require ordinary texture data and transform updates');
        let textures = materialTextures.get(materialOwner);
        if (!textures) materialTextures.set(materialOwner, textures = new Set());
        textures.add(value); charge(256);
        // Inactive material properties and hidden draws retain identity only.
        // Resolve actual sampled uniforms after the immutable graph is built.
        return value;
      }
      if (memo.has(value)) return memo.get(value);
      if (ArrayBuffer.isView(value)) {
        if (paletteBuffers.has(value.buffer))
          fail('SCENE', 'PMREM skeleton palette aliases require their source per-face uniform owner');
        if (!TYPED_ARRAYS.has(Object.getPrototypeOf(value)) || !(value.buffer instanceof ArrayBuffer) || value.buffer.resizable)
          fail('SCENE', 'PMREM capture requires ordinary fixed typed arrays');
        charge(value.byteLength); const result = duplicate(value); memo.set(value, result); return result;
      }
      const object = value instanceof T.Object3D, geometry = value instanceof T.BufferGeometry, material = value instanceof T.Material;
      const skeleton = value instanceof T.Skeleton;
      if (material) materialOwner = value;
      else if (object || geometry) materialOwner = null;
      const attribute = attributeOwners.has(value) || morphOwners.has(value) || value.isInterleavedBufferAttribute === true;
      const prototype = Object.getPrototypeOf(value), array = Array.isArray(value);
      if (!object && !geometry && !material && !skeleton && !attribute && !array && !math.has(prototype) &&
          prototype !== Object.prototype && prototype !== null)
        fail('SCENE', 'Unsupported mutable PMREM scene field');
      charge(128); const result = array ? [] : view(value); memo.set(value, result); sources.set(result, value);
      const upload = attributeOwners.has(value) ? selectedOwners.has(value) ? uploaded(value) : histories.get(value) : null;
      for (const key of Object.getOwnPropertyNames(value)) {
        if ((object || geometry || material || skeleton || attribute || math.has(prototype)) &&
            ['_listeners', 'userData', '_onChangeCallback'].includes(key) || array && key === 'length' ||
            object && ['parent', 'children', 'animations', 'shadow'].includes(key) ||
            skeleton && ['boneMatrices', 'boneTexture'].includes(key)) continue;
        let input = own(value, key);
        if (geometry && key === 'morphAttributes') input = morphInputs(value);
        if (upload && key === 'array') input = upload.array;
        if (upload && key === 'updateRanges') input = [];
        if (typeof input === 'function') {
          if (input !== prototype[key]) fail('SCENE', 'Custom callable PMREM fields require their source owner');
          put(result, key, input); continue;
        }
        put(result, key, copy(input, depth + 1, materialOwner));
      }
      if (array) result.length = value.length;
      if (skeleton) {
        // Skeleton.update derives each accepted palette from these frozen bone
        // worlds and inverse binds. Keep its GPU texture private: later source
        // animation/disposal must not rewrite an earlier six-face capture.
        const size = Math.max(4, Math.ceil(Math.sqrt(value.bones.length * 4) / 4) * 4);
        charge(size * size * 16);
        const palette = new Float32Array(size * size * 4);
        palette.set(value.boneMatrices.subarray(0, palette.length));
        put(result, 'boneMatrices', palette); put(result, 'boneTexture', null);
      }
      if (object) {
        put(result, 'parent', null);
        // A detached skeleton may reference bones outside the captured scene.
        // Source rendering reads their existing world matrices without walking
        // or drawing their unrelated descendants.
        put(result, 'children', value.isBone && !seen.has(value) ? [] : copy(value.children, depth + 1));
        put(result, 'animations', []); put(result, 'matrixAutoUpdate', false); put(result, 'matrixWorldAutoUpdate', false);
        put(result, 'matrixWorldNeedsUpdate', false);
        if (value.shadow) put(result, 'shadow', value.shadow); // castShadow was excluded above.
      }
      return result;
    }
    let data, usesDFG = false;
    try {
      data = copy(root);
      if (root.isScene && root.background?.isColor) data.background = null;
      // Uniform wrappers and arrays can be shared by different materials,
      // including a hidden material copied first. Attribute their validated
      // private texture identities to every selected shader material.
      for (const material of selectedMaterials.keys()) if (material.isShaderMaterial) {
        const textures = materialTextures.get(material) ?? new Set(), scanned = new Set(), pending = [memo.get(material).uniforms];
        while (pending.length) {
          const record = pending.pop();
          if (!sources.has(record) || scanned.has(record)) continue;
          scanned.add(record);
          for (const value of Object.values(record)) {
            if (value instanceof T.Texture) textures.add(value);
            else if (sources.has(value)) pending.push(value);
          }
        }
        if (textures.size) materialTextures.set(material, textures);
      }
      for (const material of selectedMaterials.keys()) {
        const captured = memo.get(material), shader = SHADER_IDS[captured.type];
        if ((shader ? T.ShaderLib[shader].uniforms : captured.uniforms)?.dfgLUT !== undefined) {
          usesDFG = true; break;
        }
      }
      const sampled = new Set(), programs = new Map();
      let lights = null;
      // One material may compile different samplers for rigid, instanced or
      // skinned draws. Inspect every selected object's assembled program.
      for (const [material, objects] of selectedMaterials) for (const object of objects) {
        if (!materialTextures.has(material)) continue;
        const capturedMaterial = memo.get(material), capturedObject = memo.get(object), fog = data.isScene ? data.fog : null;
        if (!lights) { lights = webglLights(T); lights.setup(sceneLights); }
        const source = threeProgramSources(T, capturedMaterial, capturedObject,
          {fog, lights: lights.state, toneMapping: T.NoToneMapping, outputColorSpace: T.LinearSRGBColorSpace});
        const key = source.key + (object.isPoints ? '\u0000points' : '');
        let reflection = programs.get(key);
        if (!reflection) { reflection = compileEsslProgram(source.vertex, source.fragment, {points: object.isPoints === true}).reflection; programs.set(key, reflection); }
        inspectPMREMShaderSamplers(source, reflection, capturedMaterial, object.isSkinnedMesh);
        const uniforms = webglMaterialUniforms(T, capturedMaterial);
        refreshWebGLMaterialUniforms(T, uniforms, capturedMaterial, {fog, lights: lights.state, envMap: null,
          pixelRatio: 1, height: 1, unlitColorSpace: T.LinearSRGBColorSpace});
        for (const binding of reflection.textures) {
          // Reflection includes declarations in unreachable helper functions.
          // The pinned normal chunk chooses normalMap before bumpMap; Toon
          // calls its gradient helper only from direct-light evaluation. These
          // source-inactive samplers must not establish an upload history.
          const parameters = source.parameters;
          if (!capturedMaterial.isShaderMaterial && binding.name === 'bumpMap' &&
              (parameters.normalMapObjectSpace || parameters.normalMapTangentSpace)) continue;
          if (capturedMaterial.isMeshToonMaterial && binding.name === 'gradientMap' &&
              parameters.numSunLights + parameters.numDirLights + parameters.numPointLights + parameters.numSpotLights === 0) continue;
          const uniform = uniforms[binding.name]?.value;
          const texture = binding.element === null ? uniform : uniform?.[binding.element];
          if (!(texture instanceof T.Texture) || !materialTextures.get(material).has(texture)) continue;
          sampled.add(texture);
        }
      }
      if (sampled.size && (typeof captureTexture !== 'function' || !boundDevice))
        fail('SCENE', 'Textured PMREM scenes require an initialized sampled-texture owner');
      const sourceTextures = new Map(), capturedTextures = new Map();
      for (const texture of sampled) {
        const sibling = sourceTextures.get(texture.source);
        if (sibling && sibling !== texture)
          fail('SCENE', 'PMREM scene Source aliases need per-face ordered texture captures');
        sourceTextures.set(texture.source, texture);
      }
      for (const texture of sampled) {
        const input = captureTexture(texture); textureInputs.push(input);
        const captured = input.texture;
        // The shared sampled owner freezes image and sampler history. Shader
        // UV controls are live source values, independent of needsUpdate.
        for (const key of ['offset', 'repeat', 'center', 'matrix']) put(captured, key, copy(texture[key]));
        for (const key of ['channel', 'rotation', 'matrixAutoUpdate']) put(captured, key, texture[key]);
        capturedTextures.set(texture, captured);
      }
      for (const captured of sources.keys()) for (const key of Object.getOwnPropertyNames(captured)) {
        // General scene preparation may inspect hidden materials. Their private
        // execution views must not introduce an upload that source selection
        // skipped. A later selected capture restores the actual map normally.
        if (captured[key] instanceof T.Texture) put(captured, key, capturedTextures.get(captured[key]) ?? null);
      }
      // WebGLObjects updates each selected skeleton once per render, even for
      // an invisible material. setProgram creates its bone texture only for a
      // selected draw. Preserve those public CPU effects at acceptance, after
      // resource admission succeeds, rather than replaying them asynchronously.
      for (let face = 0; face < frusta.length; face++) {
        for (const skeleton of skeletonUpdates[face]) skeleton.update();
        for (const skeleton of skeletonTextures[face]) if (skeleton.boneTexture === null) skeleton.computeBoneTexture();
      }
      for (const [owner, history] of pending) {
        if (!histories.has(owner)) historyBytes += history.array.byteLength;
        histories.set(owner, history);
        if (history.clear) { for (const range of history.ranges) range.source.count = range.count; owner.clearUpdateRanges(); }
        delete history.ranges;
      }
      for (const [geometry, history] of pendingMorphs) {
        releaseMorphHistory(geometry); historyBytes += history.bytes;
        morphHistories.set(geometry, history); observe(geometry, []);
      }
      for (const [resource, owners] of sourceResources) {
        const selected = owners.filter(owner => pending.has(owner)); if (selected.length) observe(resource, selected);
      }
    } catch (error) {
      for (const input of textureInputs) input.release();
      for (const [owner, history] of pending) if (!histories.has(owner)) history.release?.();
      throw error;
    }
    if (!state) { state = {root: view(root), views: new WeakMap(), morphs: new WeakMap(), record: null}; states.set(root, state); retained.add(state); }
    state.views.set(root, new WeakRef(state.root));
    // The renderer captures the selector before this generation is installed.
    // Give it the same stable private identity that install() fills from data,
    // never the application's still-mutable override material.
    let overrideView = overrideMaterial === null ? null : state.views.get(overrideMaterial)?.deref();
    if (overrideMaterial !== null && !overrideView) {
      overrideView = view(overrideMaterial); state.views.set(overrideMaterial, new WeakRef(overrideView));
    }
    const record = {state, data, sources, textureInputs, morphs: capturedMorphs, bytes: charged, pending: 0, installed: false}; records.add(record); bytes += charged;
    for (const history of capturedMorphs.values()) history.references++;
    function install() {
      live(); if (!record.pending) fail('RELEASED', 'PMREM scene capture was released');
      if (state.record === record) return;
      if (state.record) { state.record.installed = false; collect(state.record); }
      const installed = new Map();
      function apply(value) {
        const source = record.sources.get(value);
        if (!source) return value;
        if (installed.has(source)) return installed.get(source);
        let target = state.views.get(source)?.deref();
        if (!target) { target = Array.isArray(value) ? [] : view(value); state.views.set(source, new WeakRef(target)); }
        installed.set(source, target);
        const morph = record.morphs.get(source);
        if (morph) {
          const previous = state.morphs.get(source);
          // A public disposal can start a new atlas at the same target count.
          // Retire only the private geometry residency, preserving identities
          // and every older capture until its ordered submission completes.
          if (previous && previous !== morph.generation) target.dispose();
          state.morphs.set(source, morph.generation);
        }
        const boneTexture = source instanceof T.Skeleton ? target.boneTexture : null;
        for (const key of Object.getOwnPropertyNames(target)) if (key !== '_listeners' && !(Array.isArray(target) && key === 'length') && !Object.hasOwn(value, key)) delete target[key];
        for (const key of Object.getOwnPropertyNames(value)) if (!(Array.isArray(value) && key === 'length')) put(target, key, apply(value[key]));
        if (boneTexture && boneTexture.image.data.length === target.boneMatrices.length) {
          // Reuse one private palette residency across accepted generations.
          // The source skeleton update requests its new upload before drawing.
          boneTexture.image.data = target.boneMatrices; put(target, 'boneTexture', boneTexture);
        } else if (boneTexture) boneTexture.dispose();
        if (Array.isArray(value)) target.length = value.length;
        return target;
      }
      apply(record.data); record.installed = true; state.record = record;
    }
    function retain(camera) {
      live(); record.pending++;
      if (camera.parent === null && camera.matrixWorldAutoUpdate === true) camera.updateMatrixWorld();
      let released = false;
      return Object.freeze({root: state.root, camera: captureThreeCamera(T, camera), overrideMaterial: overrideView, bytes: charged, install, retain,
        prepareUniforms() { if (usesDFG) threeProgramDFGLUT(T); },
        projectMesh(history) {
          for (const geometry of selectedGeometries) history.projectGeometry(geometry);
        },
        preparation() {
          live(); if (!record.pending) fail('RELEASED', 'PMREM scene capture was released');
          const owners = new Map(), waiting = [];
          for (const input of record.textureInputs) if (input.owner) {
            let leases = owners.get(input.owner); if (!leases) owners.set(input.owner, leases = []);
            leases.push(input.lease);
          }
          for (const [owner, leases] of owners) { const pending = owner.preparation(leases); if (pending) waiting.push(pending); }
          if (!waiting.length) return null;
          const ready = Promise.all(waiting).then(() => {});
          // The synchronous dispatch probe may discard this token before its
          // FIFO consumer awaits it. Observe rejection without swallowing the
          // error returned to the actual preparation boundary.
          ready.catch(() => {}); return ready;
        },
        release() { if (!released) { released = true; record.pending--; collect(record); } }});
    }
    return retain(camera);
  }
  return {capture, bindDevice, has: root => states.has(root), get bytes() { return bytes + historyBytes; }, get roots() { return retained.size; },
    retire(root) {
      const state = states.get(root); if (!state) return;
      for (const record of records) if (record.state === state && record.pending) fail('PENDING', 'PMREM scene still has queued captures');
      for (const record of [...records]) if (record.state === state) { record.installed = false; collect(record); }
      for (const key of Object.getOwnPropertyNames(state.root)) delete state.root[key];
      state.views = new WeakMap(); state.morphs = new WeakMap(); state.record = null; retained.delete(state); states.delete(root);
    },
    dispose() {
      disposed = true;
      for (const record of [...records]) { record.pending = record.installed = false; collect(record); }
      for (const [resource, record] of resources) resource.removeEventListener('dispose', record.listener);
      resources.clear(); for (const owner of histories.keys()) releaseHistory(owner);
      for (const geometry of morphHistories.keys()) releaseMorphHistory(geometry);
      for (const state of retained) { for (const key of Object.getOwnPropertyNames(state.root)) delete state.root[key]; state.record = null; state.views = new WeakMap(); }
      retained.clear();
    }};
}
