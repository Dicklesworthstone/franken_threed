import {createWebGLInstanceHistory} from './webgl_instance_history.mjs';
import {liveUploadArray} from './gpu_buffer_geometry.mjs';
import {createThreePassGeometry} from './three_pass_geometry.mjs';
import {createThreePassSkeletons, isOrdinaryPassMorphTexture} from './three_pass_deformation.mjs';

const applyLodUpdate = Reflect.apply;
const forwardProperties = Object.freeze(Object.create(null));

// WebGLInfo.update accepts GLenum values even when called independently of
// the renderer. Keep the same arithmetic for the accepted public draws.
const POINTS = 0, LINES = 1, LINE_LOOP = 2, LINE_STRIP = 3, TRIANGLES = 4;
export function updateWebGLInfo(three, render, count, mode, instances) {
  render.calls++;
  switch (mode) {
    case TRIANGLES: render.triangles += instances * (count / 3); break;
    case LINES: render.lines += instances * (count / 2); break;
    case LINE_STRIP: render.lines += instances * (count - 1); break;
    case LINE_LOOP: render.lines += instances * count; break;
    case POINTS: render.points += instances * count; break;
    default: three.error('WebGLInfo: Unknown draw mode:', mode);
  }
}

// Keep light identity (including id and resource references) while freezing
// the values consumed by the fixed packet and WebGLLights for this draw.
export function captureThreePassLight(three, source) {
  const fields = {
    intensity: source.intensity, castShadow: source.castShadow,
    color: new three.Color().copy(source.color),
    matrixWorld: new three.Matrix4().copy(source.matrixWorld),
  };
  if (source.isLightProbe) fields.sh = new three.SphericalHarmonics3().copy(source.sh);
  if (source.isHemisphereLight) fields.groundColor = new three.Color().copy(source.groundColor);
  if (source.isDirectionalLight || source.isSpotLight)
    fields.target = {matrixWorld: new three.Matrix4().copy(source.target.matrixWorld)};
  if (source.isSpotLight || source.isPointLight) Object.assign(fields, {distance: source.distance, decay: source.decay});
  if (source.isSpotLight) Object.assign(fields, {angle: source.angle, penumbra: source.penumbra, map: source.map});
  if (source.isRectAreaLight) Object.assign(fields, {width: source.width, height: source.height});
  return Object.create(source, Object.getOwnPropertyDescriptors(fields));
}

/** Callback-free object packets for deferred WebGL scene passes.
 * Source objects stay untouched while preparation awaits. Stable private views
 * reuse the ordinary geometry/program owners; each packet installs only its
 * accepted geometry selector, transform and projection selection. Ordinary
 * geometry and instance streams share their source upload history with live
 * draws, preserving needsUpdate, partial ranges and disposal generations. */
export function createThreePassInstances(three, {maxBytes = 128 * 1024 * 1024, maxMeshes = 256} = {}) {
  const history = createWebGLInstanceHistory({maxBytes, maxAttributes: maxMeshes * 16, geometry: true});
  const geometry = createThreePassGeometry(three, history, {maxGeometries: maxMeshes * 4, maxBytes});
  const skeletons = createThreePassSkeletons(three, history);
  history.defaultVertexUpload = three.BufferAttribute.prototype.onUploadCallback;
  history.geometryView = geometry.live;
  history.wireframeGeometry = geometry.wireframeGeometry;
  const sources = new Map(); let rigidSources = new WeakMap();
  // Shader inspection only needs the identity. It must not install live
  // selectors over a queued packet.
  history.instanceKey = source => sources.get(source)?.view ?? source;
  // The first queued draw prepared its instance buffers against the private
  // view. Reuse that identity for live draws, with the public attribute owners
  // so upload versions and partial ranges still flow through the same history.
  // A packet passes its view directly and install() restores its own selectors.
  history.instanceView = source => {
    const state = sources.get(source);
    if (!state || state.refs || source.morphTexture != null) return source;
    const view = state.view;
    history.markPrivateGeometry(view, state.owners);
    view.count = source.count;
    view.instanceMatrix = source.instanceMatrix;
    view.instanceColor = source.instanceColor;
    view.morphTexture = null;
    return view;
  };
  let pendingBytes = 0;
  const fail = message => { throw Object.assign(new Error(`F3D_RENDERER_UNSUPPORTED: ${message}`), {code: 'F3D_RENDERER_UNSUPPORTED'}); };
  function privateAttribute(state, source) {
    // Transferring a released buffer clears its old view. Meshes which
    // share a source therefore share accepted bytes, not the mutable view.
    let attribute = state.owners.get(source);
    if (!attribute) {
      attribute = new three.InstancedBufferAttribute(new Float32Array(0), source.itemSize);
      history.markPrivate(attribute, source); state.owners.set(source, attribute);
    }
    return attribute;
  }
  function privateObject(source, instanced, skinned) {
    const owners = instanced ? sources : rigidSources;
    let state = owners.get(source);
    if (!state) {
      // Making every public Mesh a prototype gives otherwise identical
      // meshes distinct shapes in V8, even after this packet retires. Keep
      // inherited reads and writes on the private view through an empty
      // forwarding proxy. Live draws continue to use the original mesh.
      const base = !instanced && !skinned && Object.getPrototypeOf(source) === three.Mesh.prototype
        ? new Proxy(source, forwardProperties) : source;
      const view = Object.create(base, Object.fromEntries(Object.entries({matrixWorld: new three.Matrix4(),
        modelViewMatrix: new three.Matrix4(), normalMatrix: new three.Matrix3(),
        _listeners: {}, frustumCulled: false, isInstancedMesh: instanced, isSkinnedMesh: skinned, isBatchedMesh: false, morphTexture: null,
        onBeforeRender: three.Object3D.prototype.onBeforeRender, onAfterRender: three.Object3D.prototype.onAfterRender,
        ...(skinned ? {bindMatrix: new three.Matrix4(), bindMatrixInverse: new three.Matrix4()} : {}),
        ...(instanced ? {intersectsFrustum: three.Mesh.prototype.intersectsFrustum,
          computeBoundingSphere: three.InstancedMesh.prototype.computeBoundingSphere,
          getMatrixAt: three.InstancedMesh.prototype.getMatrixAt} : {}),
      }).map(([key, value]) => [key, {value, writable: true, configurable: true, enumerable: true}])));
      state = {view, owners: instanced ? new Map() : null, refs: 0, dispose: null};
      if (instanced) {
        state.dispose = () => {
          for (const attribute of state.owners.keys()) history.forget(attribute);
          for (const attribute of [source.instanceMatrix, source.instanceColor]) if (attribute) history.forget(attribute);
          view.dispatchEvent({type: 'dispose'});
          source.removeEventListener('dispose', state.dispose); sources.delete(source);
        };
        source.addEventListener('dispose', state.dispose);
      }
      // Ordinary Mesh/Line/Points have no disposal contract of their own. Weak
      // identities avoid retaining every object ever drawn by this renderer.
      owners.set(source, state);
    }
    return state;
  }
  function capture(root, camera, frame, {maxValues = 1048576, sortObjects = true, required = true, captureTexture = null,
    shadowCasters = null, selectShadowCasters = null, reserveShadowTargets = null, selectRoomProp = null, stageCasters = false, intersectsCamera = null} = {}) {
    if (!frame?.objects) return null;
    const candidates = new Map(), deformationObjects = new Set(), skeletonSources = new Set();
    for (const source of frame.objects.keys()) {
      const instanced = frame.instances.has(source);
      const morph = Object.values(source.geometry?.morphAttributes ?? {}).some(values => values.length);
      const skinned = source.isSkinnedMesh === true;
      if (instanced || (source.isMesh || source.isLine || source.isPoints || source.isSprite) && (frame.allowDeformations || !morph && !skinned)) {
        candidates.set(source, {instanced, skinned, morph, geometry: source.geometry});
        if (morph || skinned) deformationObjects.add(source);
        if (skinned) skeletonSources.add(source.skeleton);
      }
    }
    // Any admitted empty pass owns its hierarchy. A loader may add the first
    // mesh while an ordinary sky or clear frame is still preparing.
    if (!candidates.size && frame.objects.size) return null;
    const refuse = message => { if (required) fail(message); return null; };
    if (frame.lods?.size && !frame.cameraSafe()) return refuse('Automatic LOD source state changed before pass capture');
    // Attribute uploads precede Skeleton.update in WebGLObjects. Shared palette
    // storage would couple otherwise independent captured inputs to that order.
    const paletteBuffers = new Map(), paletteTextures = new Set();
    for (const skeleton of skeletonSources) {
      const buffer = skeleton.boneMatrices.buffer;
      if (paletteBuffers.has(buffer) && paletteBuffers.get(buffer) !== skeleton)
        return refuse('Queued skeletons require independent palettes or one shared Skeleton');
      paletteBuffers.set(buffer, skeleton);
      if (skeleton.boneTexture) paletteTextures.add(skeleton.boneTexture);
    }
    if (paletteBuffers.size) {
      for (const [object, candidate] of candidates) {
        const g = candidate.geometry;
        for (const attribute of [...Object.values(g.attributes), g.index, ...Object.values(g.morphAttributes).flat(),
          object.instanceMatrix, object.instanceColor]) if (attribute) {
          const owner = attribute.isInterleavedBufferAttribute ? attribute.data : attribute;
          if (paletteBuffers.has(owner.array?.buffer)) return refuse('Queued skeleton palettes cannot also serve as geometry or morph inputs');
        }
        if (candidate.instanced && candidate.morph && paletteBuffers.has(object.morphTexture.image.data.buffer))
          return refuse('Queued skeleton palettes cannot also serve as instance morph inputs');
      }
      const pending = [], seen = new Set();
      for (const material of frame.materials.keys()) for (const [key, descriptor] of Object.entries(Object.getOwnPropertyDescriptors(material)))
        if (Object.hasOwn(descriptor, 'value') && (descriptor.value instanceof three.Texture || material.isShaderMaterial && key === 'uniforms'))
          pending.push(descriptor.value);
      const typedBuffer = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Uint8Array.prototype), 'buffer').get;
      const viewBuffer = Object.getOwnPropertyDescriptor(DataView.prototype, 'buffer').get;
      while (pending.length) {
        const value = pending.pop();
        if (!value || typeof value !== 'object' || seen.has(value)) continue;
        if (paletteTextures.has(value) || ArrayBuffer.isView(value) &&
            paletteBuffers.has((value instanceof DataView ? viewBuffer : typedBuffer).call(value)))
          return refuse('Queued skeleton palettes cannot also serve as material inputs');
        if (ArrayBuffer.isView(value)) continue;
        if (seen.size >= maxValues) return refuse('Queued deformation material input capacity exceeded');
        seen.add(value);
        const prototype = Object.getPrototypeOf(value);
        if (value instanceof three.Texture) {
          const source = Object.getOwnPropertyDescriptor(value, 'source')?.value;
          if (source) pending.push(Object.getOwnPropertyDescriptor(source, 'data')?.value);
        } else if (prototype === Object.prototype || prototype === null || prototype === three.Uniform?.prototype || Array.isArray(value))
          for (const descriptor of Object.values(Object.getOwnPropertyDescriptors(value)))
            if (Object.hasOwn(descriptor, 'value')) pending.push(descriptor.value);
      }
    }
    if (sources.size + [...frame.instances].filter(object => !sources.has(object)).length > maxMeshes)
      return refuse('Pass instance identity capacity exceeded');
    const hierarchy = new Map(), visibility = new Map(), layers = new Map(), orders = new Map(), selected = new Set(), colorSelected = new Set(), geometries = new Map();
    const lodViews = new Map(), levelViews = new Map(), lights = new Map();
    const stack = [{object: root, visible: true}], objects = new Map(), packets = [], streams = new Set(), shapes = new Map(), selectedMaterials = new Map();
    const vp = new three.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    const frustum = new three.Frustum().setFromProjectionMatrix(vp, three.WebGLCoordinateSystem, camera.reversedDepth);
    let bytes = 0, instanceBytes = 0, geometryValues = 0, deformationValues = 0;
    const projectUploads = frame.vertexUploads && history.projectGeometry;
    for (const skeleton of skeletonSources) {
      const size = Math.max(4, Math.ceil(Math.sqrt(skeleton.bones.length * 4) / 4) * 4);
      bytes += size * size * 16; deformationValues += skeleton.bones.length * 32;
    }
    for (const object of deformationObjects) deformationValues +=
      (candidates.get(object).morph && !candidates.get(object).instanced ? object.morphTargetInfluences.length : 0) + (object.isSkinnedMesh ? 32 : 0);
    const selectedSkeletons = new Set(), skeletonTextures = new Set(), morphTextures = new Set();
    const wireframes = new Map([...frame.materials.keys()].map(material => [material, material.wireframe === true]));
    // Validate budgets and projection eligibility before acknowledging a source
    // upload or clearing any update range. Material eligibility was established
    // by captureThreeMaterialState without invoking application accessors.
    while (stack.length) {
      const {object, visible: parentVisible} = stack.pop();
      if (object.isLOD && object.autoUpdate && !frame.lods?.has(object)) return frame.instances.size || deformationObjects.size
        ? refuse('Instanced and deformed pass capture requires an explicit LOD selection') : null;
      const sourceVisible = (frame.excludedRoots ?? frame.excludedObjects)?.has(object) ? false : object.visible;
      const visible = parentVisible && (levelViews.get(object)?.visible ?? sourceVisible) !== false;
      // Match projectObject: hidden ancestors suppress updates; a layer-masked
      // LOD skips its own update but still traverses independently layered
      // children. Run the retained method on private levels before capturing
      // those children. A later budget/refusal must not publish source effects.
      if (visible && object.layers.test(camera.layers) && !object.isGroup && object.isLOD && object.autoUpdate) {
        const levels = object.levels.map(level => {
          let view = levelViews.get(level.object);
          if (!view) {
            view = {visible: frame.excludedRoots?.has(level.object) ? false : level.object.visible};
            levelViews.set(level.object, view);
          }
          return {distance: level.distance, hysteresis: level.hysteresis, object: view};
        });
        const view = Object.create(object, {
          levels: {value: levels}, _currentLevel: {value: object._currentLevel, writable: true},
        });
        applyLodUpdate(frame.lodUpdate, view, [camera]); lodViews.set(object, view);
      }
      hierarchy.set(object, object.children.slice()); visibility.set(object, visible);
      layers.set(object, object.layers.mask); orders.set(object, object.renderOrder);
      // Required shadow passes already own their light views. For ordinary
      // draws retain the same preorder, inherited visibility and camera mask.
      if (!selectShadowCasters && visible && object.isLight && (object.layers.mask & camera.layers.mask))
        lights.set(object, captureThreePassLight(three, object));
      for (let i = object.children.length - 1; i >= 0; i--) stack.push({object: object.children[i], visible});
      const candidate = candidates.get(object);
      if (!candidate) continue;
      geometries.set(object, candidate.geometry);
      if (candidate.instanced) for (const attribute of [object.instanceMatrix, object.instanceColor]) if (attribute) {
        const array = liveUploadArray(attribute.array) ?? (history.isCurrent(attribute) && history.capture(attribute));
        if (!array || array.length !== attribute.itemSize * attribute.count)
          return refuse('Released instance storage requires a matching upload in this renderer');
        instanceBytes += array.byteLength;
      }
    }
    bytes += instanceBytes;
    // Light selection needs the complete accepted hierarchy, including private
    // LOD results. Resolve it before a shadow-only object can acknowledge an
    // upload: a hidden or layer-excluded updating light cannot thaw a map.
    if (selectShadowCasters) shadowCasters = selectShadowCasters(visibility, layers, camera);
    let roomOnly;
    const staging = stageCasters ? {materials: new WeakMap(), offCamera: new WeakMap(),
      visibility, layers, mask: camera.layers.mask} : null;
    const materialState = material => frame.materials.get(material) ?? material;
    function selectObject(object) {
      const candidate = candidates.get(object);
      if (visibility.get(object) && (layers.get(object) & camera.layers.mask) !== 0) {
        const cull = object.frustumCulled;
        candidate.trimInstances = candidate.instanced && cull === true && !candidate.morph && !candidate.skinned;
        const colorVisible = !cull || (intersectsCamera && (camera.isPerspectiveCamera || camera.isOrthographicCamera) && !camera.isArrayCamera
          ? intersectsCamera(object, frustum, three) : object.intersectsFrustum(frustum));
        if (colorVisible) colorSelected.add(object);
        // Shadows project the whole caster set from the light. An object outside
        // this pass's jittered camera can still cast into its visible image.
        if (!colorVisible && !shadowCasters?.has(object)) {
          if (!selectRoomProp?.(object)) return;
          (roomOnly ??= new Map()).set(object, null);
        }
        selected.add(object);
        if (candidate.skinned) selectedSkeletons.add(object.skeleton);
        if (candidate.instanced)
          for (const attribute of [object.instanceMatrix, object.instanceColor]) if (attribute) streams.add(attribute);
        const bounds = candidate.instanced || candidate.skinned ? object : candidate.geometry;
        if (!projectUploads && colorVisible && sortObjects && !object.isSprite && bounds.boundingSphere === null) bounds.computeBoundingSphere();
      }
    }
    const liveProjection = projectUploads && !required && !shadowCasters && !deformationObjects.size && !frame.lods?.size;
    function pendingHook(owner) { return frame.vertexUploads.has(owner) && !history.isCurrent(owner); }
    function hasPendingHook(object) {
      const candidate = candidates.get(object);
      if (candidate.instanced && (pendingHook(object.instanceMatrix) || pendingHook(object.instanceColor))) return true;
      for (const attribute of Object.values(candidate.geometry.attributes))
        if (pendingHook(attribute?.isInterleavedBufferAttribute ? attribute.data : attribute)) return true;
      return false;
    }
    let deferCulling = false;
    for (const object of geometries.keys()) {
      // intersectsFrustum can populate a public boundingSphere. Even a
      // provisional test would expose it to an earlier upload callback.
      if (deferCulling && object.frustumCulled) continue;
      selectObject(object);
      if (liveProjection && !deferCulling && selected.has(object) && !roomOnly?.has(object))
        deferCulling = hasPendingHook(object);
    }
    let primitives = required ? null : {calls: 0, triangles: 0, lines: 0, points: 0};
    const shadowRanges = primitives && shadowCasters ? [] : null;
    const shadowPrimitives = shadowRanges && {calls: 0, triangles: 0, lines: 0, points: 0};
    let firstList = 3, firstEnvironment, convertPanorama = false, directCubes, standardLighting = false, dfgLut = false, transmission = false;
    let opaque, coldOpaque, beforeEnvironment;
    function countDraw(source, shape, material, group) {
      if (!material || !primitives) return;
      const selectedMaterial = frame.overrideMaterial && material.allowOverride === true ? frame.overrideMaterial : material;
      const effective = materialState(selectedMaterial);
      const glass = effective.transmission > 0;
      if (shape.instanced || (glass && (!opaque || camera.isArrayCamera))) { primitives = null; return; }
      if (glass && !frame.overrideMaterial) transmission = true;
      const instances = source.isInstancedMesh ? source.count : 1;
      if (!instances) return;
      const wire = source.isMesh && wireframes.get(selectedMaterial);
      const factor = wire ? 2 : 1;
      const limit = wire ? shape.edgePlan.cached?.array.length ?? shape.edgePlan.length : shape.limit;
      const start = Math.max(shape.drawRange.start, group?.start ?? 0);
      const end = Math.min(shape.drawRange.start + shape.drawRange.count, group ? group.start + group.count : Infinity);
      const count = Math.min(end * factor, limit) - start * factor;
      if (count < 0 || !Number.isFinite(count)) return;
      const mode = source.isPoints ? POINTS : wire || source.isLineSegments ? LINES :
        source.isLine ? source.isLineLoop ? LINE_LOOP : LINE_STRIP : TRIANGLES;
      if (shadowRanges && shadowCasters.has(source)) {
        shadowRanges.push({source, material, count, mode, instances});
        if (!colorSelected.has(source)) return;
      }
      // WebGLRenderLists partitions before sorting. An earlier transparent
      // grid in the scene graph cannot precede an opaque reflection, even
      // with sortObjects off. A mixed opaque list can also have ordinary
      // draws before the first material that needs a conversion.
      const listed = selectedMaterial === material ? effective : materialState(material);
      const list = listed.transmission > 0 ? 1 : listed.transparent === true ? 2 : 0;
      const lit = effective.isMeshStandardMaterial || effective.isMeshLambertMaterial || effective.isMeshPhongMaterial;
      const map = (lit || effective.isMeshBasicMaterial) && Object.getOwnPropertyDescriptor(effective, 'envMap');
      if (lit || effective.isMeshBasicMaterial) dfgLut = true;
      if (effective.isMeshStandardMaterial && (map?.value || Object.getOwnPropertyDescriptor(root, 'environment')?.value ||
          shadowRanges || lights.size)) standardLighting = true;
      if (!effective.isMeshStandardMaterial && map?.value?.isCubeTexture)
        (directCubes ??= new Set()).add(map.value);
      if (list < firstList || list === firstList && firstEnvironment !== null) {
        const direct = !effective.isMeshStandardMaterial && !!map?.value;
        const mapping = direct && Object.getOwnPropertyDescriptor(map.value, 'mapping')?.value;
        const panorama = direct && (mapping === three.EquirectangularReflectionMapping || mapping === three.EquirectangularRefractionMapping);
        const texture = panorama ? map.value : lit && map && Object.hasOwn(map, 'value') && !direct
          ? map.value ?? Object.getOwnPropertyDescriptor(root, 'environment')?.value : null;
        if (list < firstList) { firstList = list; firstEnvironment = undefined; }
        // Keep a shared warm binding even if some opaque draws are unlit.
        // No source yet is distinct from conflicting conversion requests.
        if (texture || list || camera.isArrayCamera || frame.overrideMaterial) {
          if (firstEnvironment === undefined) { firstEnvironment = texture ?? null; convertPanorama = panorama; }
          else if (firstEnvironment !== texture || convertPanorama !== panorama) firstEnvironment = null;
        }
        if (!list && coldOpaque) coldOpaque.push({source, material, texture, panorama, count, mode, instances,
          dfg: lit || effective.isMeshBasicMaterial});
      }
      updateWebGLInfo(three, primitives, count, mode, instances);
      if (effective.transparent === true && effective.side === three.DoubleSide && effective.forceSinglePass === false)
        updateWebGLInfo(three, primitives, count, mode, instances);
      // renderTransmissionPass repeats only the opaque list and the back
      // faces of double-sided glass. A transparent overlay is never repeated.
      if (opaque && (glass ? effective.side === three.DoubleSide : !effective.transparent))
        updateWebGLInfo(three, opaque, count, mode, instances);
    }
    const projectedDraws = projectUploads && new Map();
    function selectRange(source, shape, material, group) {
      // WebGLRenderer.renderObject writes the camera matrices before
      // renderBufferDirect tests the index and draw range.
      candidates.get(source).projected = true;
      const effective = frame.overrideMaterial && material.allowOverride === true ? frame.overrideMaterial : material;
      const wireframe = source.isMesh && wireframes.get(effective);
      // The shadow pass uses the original material even under an override.
      const shadow = shadowCasters?.has(source);
      const shadowWireframe = source.isMesh && shadow && wireframes.get(material);
      if (wireframe || shadowWireframe) shape.edgePlan ??= geometry.edgePlan(shape.source);
      if (shape.index && (!wireframe || shadow && !shadowWireframe)) {
        const start = Math.max(shape.drawRange.start, group?.start ?? 0);
        const end = Math.min(shape.drawRange.start + shape.drawRange.count,
          group ? group.start + group.count : Infinity, shape.index.count);
        if (end >= start && Number.isFinite(end - start)) shape.uploadIndex = true;
        else if (!wireframe) return;
      }
      if (group) {
        let activeIndices = selectedMaterials.get(source);
        if (!activeIndices) selectedMaterials.set(source, activeIndices = new Set());
        activeIndices.add(group.materialIndex);
      } else selectedMaterials.set(source, true);
    }
    function inspectDraws(source, preflight) {
      const candidate = candidates.get(source), selectedGeometry = candidate.geometry;
      if (!shapes.has(selectedGeometry)) {
        const shape = geometry.inspect(selectedGeometry, maxValues - geometryValues, frame.vertexUploads);
        shape.uploadIndex = false;
        shapes.set(selectedGeometry, shape); geometryValues += shape.values;
      }
      const shape = shapes.get(selectedGeometry), materials = frame.objects.get(source);
      const selections = Array.isArray(materials)
        ? shape.groups.map(group => ({material: materials[group.materialIndex], group})) : [{material: materials, group: null}];
      if (projectedDraws) {
        candidate.selections = selections;
        let draws = projectedDraws.get(shape);
        if (!draws) projectedDraws.set(shape, draws = []);
        draws.push({source, selections});
      }
      // Newly revealed meshes select and charge their index only after
      // projection, along with the other changed draws.
      if (!preflight) return;
      for (const draw of selections) {
        const {material, group} = draw;
        const visible = !!material?.visible;
        if (projectedDraws) draw.visible = visible;
        if (!visible) continue;
        shape.morphSelected = true;
        if (candidate.skinned || candidate.morph) shape.deformed = true;
        if (source.isSkinnedMesh) skeletonTextures.add(source.skeleton);
        if (source.isInstancedMesh && candidate.morph) morphTextures.add(source.morphTexture);
        selectRange(source, shape, material, group);
      }
    }
    try {
      for (const source of selected) inspectDraws(source, true);
      geometry.validate(shapes);
    } catch (error) {
      if (error.code !== 'GEOMETRY_GPU_HISTORY') throw error;
      if (required) return refuse(error.message);
      // An exotic geometry keeps its existing live upload path. Its ordinary
      // object's already-supported pose and membership capture still applies.
      shapes.clear(); selectedMaterials.clear(); geometryValues = 0; primitives = null;
    }
    // Collect in shape order, with each selected index after its attributes.
    // A geometry owner shared with an instance still needs its geometry charge.
    function collectGeometryStreams(result) {
      for (const shape of shapes.values()) {
        const attributes = shape.attributes;
        for (let i = 0; i < attributes.length; i++) result.add(attributes[i][1].owner);
        if (shape.uploadIndex) result.add(shape.index.owner);
      }
      return result;
    }
    let geometryStreams = collectGeometryStreams(streams.size ? new Set() : streams), geometryBytes = 0;
    for (const owner of geometryStreams) {
      geometryBytes += (liveUploadArray(owner.array) ?? history.capture(owner)).byteLength;
      if (geometryStreams !== streams) streams.add(owner);
    }
    bytes += geometryBytes;
    for (const shape of shapes.values()) bytes += (shape.edgePlan?.bytes ?? 0) + (shape.morphSelected ? shape.morphBytes : 0);
    for (const texture of morphTextures) { bytes += texture.image.data.byteLength; deformationValues += texture.image.data.length; }
    if (morphTextures.size && typeof captureTexture !== 'function') return refuse('Instance morph captures require the shared sampled-texture owner');
    const influenceSources = new Map();
    for (const texture of morphTextures) {
      if (influenceSources.has(texture.source) && influenceSources.get(texture.source) !== texture)
        return refuse('Distinct instance morph aliases require their source per-draw upload order');
      influenceSources.set(texture.source, texture);
    }
    if (influenceSources.size) {
      const pending = [...frame.materials.keys(), Object.getOwnPropertyDescriptor(root, 'background')?.value,
        Object.getOwnPropertyDescriptor(root, 'environment')?.value], seen = new Set();
      while (pending.length) {
        const value = pending.pop();
        if (!value || typeof value !== 'object' || seen.has(value) || ArrayBuffer.isView(value)) continue;
        if (seen.size >= maxValues) return refuse('Instance morph material input capacity exceeded');
        seen.add(value);
        if (value instanceof three.Texture) {
          const source = Object.getOwnPropertyDescriptor(value, 'source')?.value;
          if (influenceSources.has(source))
            return refuse('Instance morph material/background aliases require their source per-draw upload order');
          continue;
        }
        const prototype = Object.getPrototypeOf(value);
        if (value instanceof three.Material || prototype === Object.prototype || prototype === null || prototype === three.Uniform?.prototype || Array.isArray(value))
          for (const descriptor of Object.values(Object.getOwnPropertyDescriptors(value)))
            if (Object.hasOwn(descriptor, 'value')) pending.push(descriptor.value);
      }
    }
    let values = hierarchy.size * 4 + candidates.size * 40 + lights.size * 48 + geometryValues + deformationValues;
    if (values > maxValues || bytes > maxBytes - pendingBytes) return refuse('Pending instanced pass snapshot capacity exceeded');
    try { history.validate(streams); }
    catch (error) { if (error.code !== 'GEOMETRY_GPU_HISTORY') throw error; return refuse(error.message); }
    const morphInputs = new Map(), skeletonPackets = new Map(), geometryPackets = new Map();
    try {
    // Use the existing immutable sampled history, including prior ordinary
    // draws. Texture admission precedes any attribute-range acknowledgement.
    for (const texture of morphTextures) {
      if (texture.isDataTexture === true && texture.version === 0 &&
          three.RedFormat !== undefined && three.FloatType !== undefined &&
          texture.format === three.RedFormat && texture.type === three.FloatType) {
        const empty = new three.DataTexture(new Float32Array(1), 1, 1, three.RedFormat, three.FloatType);
        morphInputs.set(texture, {texture: empty, release() { empty.dispose(); }});
      } else {
        morphInputs.set(texture, captureTexture(texture));
      }
    }
    // Record source projection at acceptance. Studio can also retain private
    // off-camera room inputs that WebGLObjects never visited.
    const accepted = new Map();
    let uploaded = false, projectionChanged = false, geometryChanged = false, projectedGroups;
    // Walk the accepted preorder, including initially hidden children. Each
    // parent's visibility is fixed on entry, but its layers do not mask children.
    if (history.projectGeometry) for (const object of liveProjection ? hierarchy.keys() : selected) {
      if (liveProjection && uploaded) {
        const before = visibility.get(object) && (layers.get(object) & camera.layers.mask) !== 0;
        const visible = visibility.get(object.parent) !== false && !frame.excludedObjects?.has(object) && object.visible !== false;
        const mask = object.layers.mask, now = visible && (mask & camera.layers.mask) !== 0;
        visibility.set(object, visible); layers.set(object, mask); orders.set(object, object.renderOrder);
        if (object.isLight && before !== now) {
          if (now) lights.set(object, captureThreePassLight(three, object));
          else lights.delete(object);
          values += now ? 48 : -48;
        }
        const candidate = candidates.get(object);
        const current = candidate && now ? frame.projectGeometry(object, candidate.geometry) : candidate?.geometry;
        const replaced = current !== candidate?.geometry;
        if (replaced) {
          // Keep the chosen identity through this mesh's own uploads. Later
          // changes to object.geometry cannot redirect a projected draw.
          candidate.geometry = current;
          geometries.set(object, current);
          selectedMaterials.delete(object);
          candidate.projected = false;
          geometryChanged = true;
        }
        if (candidate && (replaced || before !== now || now && (object.frustumCulled || !selected.has(object)))) {
          const previous = selected.delete(object);
          colorSelected.delete(object); roomOnly?.delete(object);
          if (now) selectObject(object);
          if (replaced || previous !== selected.has(object)) {
            projectionChanged = true;
            if (selected.has(object)) {
              const prior = geometryValues;
              inspectDraws(object, false);
              values += geometryValues - prior;
            }
          }
        }
      }
      if (liveProjection && !selected.has(object) || roomOnly?.has(object)) continue;
      const {geometry: source, instanced, skinned} = candidates.get(object);
      history.projectGeometry(source);
      // WebGLObjects uploads a geometry's attributes before the next object
      // is projected. A callback can observe the count or release the array.
      if (!frame.vertexUploads) continue;
      const shape = shapes.get(source);
      if (shape) {
        const prior = shape.values;
        if (geometry.captureVertices(shape, accepted, liveProjection, maxValues - values)) uploaded = true;
        if (shape.verticesChanged) {
          projectionChanged = true;
          values += shape.values - prior;
          geometryValues += shape.values - prior;
        }
      }
      if (instanced) {
        // WebGLObjects installs disposal before uploading the matrix. A
        // throwing color callback can leave that matrix as the only resident.
        privateObject(object, true, false);
        if (geometry.captureVertex(object.instanceMatrix, frame.vertexUploads, accepted)) uploaded = true;
        if (object.instanceColor && geometry.captureVertex(object.instanceColor, frame.vertexUploads, accepted)) uploaded = true;
      }
      // Frustum checks precede upload, but projectObject asks for missing
      // sorting bounds afterwards, even when the callback released the CPU data.
      const bounds = instanced || skinned ? object : source;
      if (colorSelected.has(object) && sortObjects && !object.isSprite && bounds.boundingSphere === null) bounds.computeBoundingSphere();
      // projectObject selects this mesh's visible slots now. A later hook
      // can change the same material without removing earlier list entries.
      if (!shape || !uploaded && !deferCulling) continue;
      const previous = frame.objects.get(object), selections = candidates.get(object).selections;
      const materials = liveProjection && uploaded ? frame.projectMaterials(object) : previous;
      if (materials !== previous) {
        shape.selectionChanged = true;
        if (!Array.isArray(materials)) {
          selections.length = 1;
          selections[0] = {material: materials, group: null, visible: !!materials?.visible};
          continue;
        }
      }
      if (liveProjection && Array.isArray(materials)) {
        // projectObject retains the group object and selects its material
        // now. A later upload can replace the list or mutate the old range.
        const groups = geometry.groupInputs(source, maxValues);
        selections.length = groups.length;
        for (let i = 0; i < groups.length; i++) {
          const group = groups[i], materialIndex = group.materialIndex, material = materials[materialIndex];
          const visible = !!material?.visible;
          if (selections[i]?.visible !== visible) shape.selectionChanged = true;
          selections[i] = {material, visible, group, materialIndex};
        }
      } else if (uploaded) for (const draw of selections) {
        const visible = !!draw.material?.visible;
        if (visible !== draw.visible) {
          draw.visible = visible;
          shape.selectionChanged = true;
        }
      }
    }
    if (uploaded) {
      const previousOverride = frame.overrideMaterial;
      values += frame.afterVertexUpload(liveProjection);
      // renderBufferDirect reads wireframe, index version and drawRange
      // after all uploads. A later sibling can change an earlier draw.
      // Changing allowOverride can switch between edges and solid indices
      // even when neither material changed its wireframe flag.
      let topologyChanged = !!(previousOverride || frame.overrideMaterial);
      let indicesChanged = projectionChanged, edgesChanged = projectionChanged;
      for (const [material, state] of frame.materials) {
        const wire = state.wireframe === true;
        if (wireframes.get(material) === wire) continue;
        wireframes.set(material, wire);
        topologyChanged = true;
      }
      for (const shape of shapes.values()) {
        // Drop obsolete preflight slots before charging indices or edges.
        // Other meshes may still own the original geometry.
        const projected = projectedDraws.get(shape);
        const draws = geometryChanged ? projected.filter(draw => candidates.get(draw.source).geometry === shape.source) : projected;
        if (projectionChanged && !draws.some(draw => selected.has(draw.source))) {
          shapes.delete(shape.source);
          values -= shape.values;
          bytes -= shape.edgePlan?.bytes ?? 0;
          continue;
        }
        if (liveProjection) for (const {source, selections} of draws) {
          if (!selected.has(source) || roomOnly?.has(source) || !Array.isArray(frame.objects.get(source))) continue;
          let changed = selections.length !== shape.groups.length;
          for (let i = 0; i < selections.length; i++) {
            const draw = selections[i], previous = shape.groups[i];
            const group = draw.group = geometry.groupRange(draw.group, draw.materialIndex);
            if (!previous || group.start !== previous.start || group.count !== previous.count ||
                group.materialIndex !== previous.materialIndex) changed = true;
          }
          if (changed) {
            values += 3 * selections.length;
            if (values > maxValues) fail('Pending group selection capacity exceeded after vertex upload');
            candidates.get(source).groups = selections.map(draw => draw.group);
            shape.selectionChanged = true;
          }
        }
        if (liveProjection && geometry.selectIndex(shape)) {
          shape.selectionChanged = true;
          indicesChanged = true;
        }
        const range = geometry.drawRange(shape.source);
        if (!projectionChanged && !topologyChanged && !shape.selectionChanged && !shape.edgePlan &&
            range.start === shape.drawRange.start && range.count === shape.drawRange.count) continue;
        shape.drawRange = range;
        const before = shape.uploadIndex;
        shape.uploadIndex = false;
        const edges = shape.edgePlan;
        shape.edgePlan = undefined;
        for (const {source, selections} of draws) {
          selectedMaterials.delete(source);
          candidates.get(source).projected = false;
          if (!selected.has(source)) continue;
          for (const draw of selections) if (draw.visible) selectRange(source, shape, draw.material, draw.group);
        }
        if (before !== shape.uploadIndex) indicesChanged = true;
        if (edges !== shape.edgePlan) {
          edgesChanged = true;
          bytes += (shape.edgePlan?.bytes ?? 0) - (edges?.bytes ?? 0);
        }
      }
      if (values > maxValues) fail('Pending material snapshot value capacity exceeded after vertex upload');
      if (edgesChanged) geometry.validate(shapes);
      if (indicesChanged) {
        // Recompute the final streams after projection changes. Shared
        // vertices and indices retain one charge and one upload history.
        const next = collectGeometryStreams(new Set());
        const added = [...next].filter(owner => !geometryStreams.has(owner));
        history.validate(added);
        bytes -= geometryBytes;
        for (const owner of next)
          bytes += (accepted.get(owner) ?? liveUploadArray(owner.array) ?? history.capture(owner)).byteLength;
        geometryStreams = next;
      }
      if (bytes > maxBytes - pendingBytes) fail('Pending geometry capacity exceeded after vertex upload');
    }
    // A matrix callback may have replaced or removed its color stream.
    // Never upload the abandoned preflight selection on the way out.
    for (const attribute of projectUploads ? geometryStreams : streams)
      if (!accepted.has(attribute)) accepted.set(attribute, history.capture(attribute));
    // Preserve the source's public update and lazy texture creation effects at
    // acceptance. Private views recompute only from frozen bones during draws.
    for (const skeleton of selectedSkeletons) skeleton.update();
    reserveShadowTargets?.();
    for (const skeleton of skeletonTextures) if (skeleton.boneTexture === null) skeleton.computeBoneTexture();
    for (const source of skeletonSources) skeletonPackets.set(source, skeletons.capture(source));
    for (const [source, shape] of shapes) geometryPackets.set(source, geometry.capture(shape, accepted));
    const deformations = new Set(), projectedMaterials = uploaded ? new Set() : null;
    // Most scenes have no transmission pass. Check the selected materials
    // once after upload callbacks so those draws only need one tally.
    if (primitives && !frame.overrideMaterial) for (const material of frame.materials.values()) {
      if (!opaque && Object.getOwnPropertyDescriptor(material, '_transmission')?.value > 0)
        opaque = {calls: 0, triangles: 0, lines: 0, points: 0};
      if (!coldOpaque && frame.materials.size > 1 && !camera.isArrayCamera && history.pendingEnvironment) {
        const map = Object.getOwnPropertyDescriptor(material, 'envMap');
        const lit = material.isMeshStandardMaterial || material.isMeshLambertMaterial || material.isMeshPhongMaterial;
        const texture = map && (map.value ?? (lit && Object.getOwnPropertyDescriptor(root, 'environment')?.value));
        if (texture && history.pendingEnvironment(texture, !!map.value && !material.isMeshStandardMaterial)) coldOpaque = [];
      }
    }
    // Queued views skip a second whole-object frustum test. Preserve the
    // original decision separately for pass-local instance range tests.
    let trimInstances;
    if (projectUploads) bytes -= instanceBytes;
    for (const [source, candidate] of candidates) {
      const state = privateObject(source, candidate.instanced, candidate.skinned), view = state.view, active = colorSelected.has(source);
      if (candidate.trimInstances) (trimInstances ??= new WeakSet()).add(view);
      const captured = candidate.instanced ? [] : null;
      if (captured) for (const key of ['instanceMatrix', 'instanceColor']) {
        const attribute = source[key];
        if (!attribute) { captured.push([key, null, null]); continue; }
        if (!accepted.has(attribute)) accepted.set(attribute, liveUploadArray(attribute.array)?.slice() ?? history.capture(attribute));
        if (projectUploads) bytes += accepted.get(attribute).byteLength;
        captured.push([key, privateAttribute(state, attribute), accepted.get(attribute)]);
      }
      objects.set(source, view);
      hierarchy.set(view, hierarchy.get(source)); visibility.set(view, visibility.get(source));
      layers.set(view, layers.get(source)); orders.set(view, orders.get(source));
      let materials = frame.objects.get(source);
      if (staging) {
        // Private mesh views inherit the public material. Classifying that
        // live value after a queued GUI edit would change this pass's sun.
        staging.materials.set(view, Array.isArray(materials) ? materials.map(materialState) : materialState(materials));
      }
      // An ordinary camera turn can reveal other users of the exact same
      // accepted streams. Keep their original material identities separately
      // from the color list. Never make a culled object request an upload.
      const shape = shapes.get(candidate.geometry);
      if (!active && staging && shape && (!shape.index || shape.uploadIndex) &&
          visibility.get(source) && (layers.get(source) & camera.layers.mask) &&
          source.isMesh && !candidate.instanced && !candidate.skinned && !candidate.morph &&
          materials && !Array.isArray(materials)) {
        const m = frame.materials.get(materials);
        const prototype = m && Object.getPrototypeOf(m);
        if (m?.visible && !m.transparent && !m.alphaTest && !m.alphaHash && !m.alphaToCoverage &&
            !m.wireframe && m.blending === three.NormalBlending &&
            (prototype === three.MeshLambertMaterial?.prototype || prototype === three.MeshPhongMaterial?.prototype ||
              prototype === three.MeshStandardMaterial?.prototype) &&
            !Object.getOwnPropertyNames(m).some(key => (key === 'map' || key.endsWith('Map')) && m[key] != null)) {
          staging.offCamera.set(view, materials);
        }
      }
      if (shapes.has(candidate.geometry)) {
        if (active) projectedMaterials?.add(view);
        if (candidate.groups) (projectedGroups ??= new WeakMap()).set(view, candidate.groups);
        // Keep only material slots that actually entered geometry capture above
        // (visible, referenced by a group when multi-material, and in-range so
        // solid index uploads ran). Unselected slots must not prepare uncaptured indices.
        const picked = selectedMaterials.get(source);
        materials = Array.isArray(materials)
          ? materials.map((material, index) => picked?.has(index) ? material : null)
          : picked === true ? materials : null;
        // Count ordinary color packets after upload callbacks have selected
        // the final material values, before private instance trimming.
        if (primitives && (active || shadowCasters?.has(source) && selected.has(source))) {
          const shape = shapes.get(candidate.geometry);
          if (Array.isArray(materials)) {
            for (const group of candidate.groups ?? shape.groups) countDraw(source, shape, materials[group.materialIndex], group);
          } else countDraw(source, shape, materials, null);
        }
      } else if (required || deformationObjects.has(source)) {
        // WebGL projects a skinned mesh (updating its skeleton) before it
        // selects visible materials. An unselected material must not prepare
        // an index/atlas or texture that the source never consumed for this
        // required pass.
        materials = Array.isArray(materials) ? materials.map(material => material?.visible ? material : null)
          : materials?.visible ? materials : null;
      }
      // The light sees the accepted geometry, but the source camera still
      // has no material or draw (including its before/after callbacks).
      if (roomOnly?.delete(source) && materials) roomOnly.set(view, materials);
      frame.objects.set(view, active ? materials : null);
      const bounds = candidate.instanced || candidate.skinned ? source : candidate.geometry;
      if (deformationObjects.has(source)) deformations.add(view);
      packets.push({state, captured, drawSource: active && candidate.projected && !frame.shadowOnly ? source : null,
        count: source.count, geometry: geometryPackets.get(candidate.geometry)?.view ?? candidate.geometry,
        center: source.isSprite ? new three.Vector2().copy(source.center) : null,
        morphTexture: candidate.instanced ? morphInputs.get(source.morphTexture)?.texture ?? null : null,
        influences: candidate.morph && !candidate.instanced ? source.morphTargetInfluences.slice() : undefined, skin: candidate.skinned ? {
          skeleton: skeletonPackets.get(source.skeleton).view, bindMode: source.bindMode,
          bindMatrix: new three.Matrix4().copy(source.bindMatrix), bindMatrixInverse: new three.Matrix4().copy(source.bindMatrixInverse)} : null,
        matrixWorld: new three.Matrix4().copy(source.matrixWorld), boundingSphere: bounds.boundingSphere
          ? new three.Sphere(new three.Vector3().copy(bounds.boundingSphere.center), bounds.boundingSphere.radius) : null,
        castShadow: source.castShadow, receiveShadow: source.receiveShadow});
    }
    // Passes initially hide their exclusions, but a source LOD update can
    // reveal a level again. Keep only exclusions that remain effectively
    // hidden after the captured preorder, including inherited visibility.
    if (frame.lods?.size && frame.excludedObjects)
      frame.excludedObjects = new Set([...frame.excludedObjects].filter(object => visibility.get(object) !== true));
    if (bytes > maxBytes - pendingBytes) fail('Pending instance capacity exceeded after vertex upload');
    for (const {state, captured} of packets) if (captured) {
      state.refs++;
      history.markPrivateGeometry(state.view);
    }
    if (primitives && firstEnvironment && coldOpaque?.some(draw => !draw.texture)) {
      // For a shared environment only the first use can reset info. Equal
      // material IDs sample the same image, so variant/Z ties don't matter.
      const order = (a, b) => a.groupOrder - b.groupOrder || orders.get(a.source) - orders.get(b.source) ||
        a.material.id - b.material.id;
      let first;
      for (const draw of coldOpaque) {
        if (sortObjects) {
          draw.groupOrder = 0;
          for (let p = draw.source.parent; p && hierarchy.has(p); p = p.parent) {
            if (p.isGroup && (layers.get(p) & camera.layers.mask)) { draw.groupOrder = orders.get(p); break; }
            if (p === root) break;
          }
        }
        if (!draw.texture) continue;
        if (!first || sortObjects && order(draw, first) < 0) first = draw;
      }
      if (first) {
        beforeEnvironment = {calls: 0, triangles: 0, lines: 0, points: 0, dfg: false};
        for (const draw of coldOpaque) {
          if (draw === first && !sortObjects) break;
          if (sortObjects && order(draw, first) >= 0) continue;
          beforeEnvironment.dfg ||= draw.dfg;
          updateWebGLInfo(three, beforeEnvironment, draw.count, draw.mode, draw.instances);
        }
      }
    }
    if (transmission && primitives) {
      primitives.calls += opaque.calls;
      primitives.triangles += opaque.triangles;
      primitives.lines += opaque.lines;
      primitives.points += opaque.points;
    }
    pendingBytes += bytes;
    let released = false, publishedLod = false;
    return {objects, hierarchy, visibility, layers, orders, lights, geometries, values, bytes, wireframes, trimInstances, deformations, lods: frame.lods, roomOnly, staging, primitives,
      firstEnvironment: primitives && firstEnvironment, convertPanorama, beforeEnvironment, directCubes: primitives && directCubes,
      standardLighting, dfgLut, transmission, programDeformation: required || !!selectShadowCasters,
      projectDeformationTextures(textures, frame) {
        if (!deformations.size) return;
        for (const skeleton of skeletonTextures) textures.projectTexture(skeleton.boneTexture);
        for (const packet of geometryPackets.values())
          if (packet.morphAtlas) textures.projectTexture(packet.morphAtlas, frame);
      },
      shadowPrimitives,
      countShadow(frustum, selectVariant) {
        if (!primitives || !shadowRanges) return;
        for (const {source, material, count, mode, instances} of shadowRanges)
          if (!source.frustumCulled || source.intersectsFrustum(frustum)) {
            selectVariant?.(material);
            updateWebGLInfo(three, shadowPrimitives, count, mode, instances);
          }
      },
      projectedMaterials, projectedGroups, geometryView: source => geometryPackets.get(source)?.view,
      geometrySafe: capturedVertices => [...geometryPackets.values()].every(packet => packet.safe(capturedVertices)),
      deformationSafe: () => [...skeletonPackets.values()].every(packet => packet.safe()) &&
        [...morphInputs.keys()].every(texture => isOrdinaryPassMorphTexture(three, texture)),
      publishMatrices() {
        // Public r186 state is synchronous. Later preparation and submission
        // write only the private view, even if the camera or source changes.
        for (const {drawSource, matrixWorld} of packets) if (drawSource) {
          drawSource.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse, matrixWorld);
          drawSource.normalMatrix.getNormalMatrix(drawSource.modelViewMatrix);
        }
      },
      publishLod() {
        if (released || publishedLod) return;
        // The renderer calls this only once all request captures and queue
        // limits succeed. These admitted writable data properties have no
        // application callbacks, and submission never replays their effects.
        for (const [source, view] of levelViews) source.visible = view.visible;
        for (const [source, view] of lodViews) source._currentLevel = view._currentLevel;
        publishedLod = true;
      },
      install() {
        if (released) fail('An instanced pass snapshot was released before submission');
        for (const packet of geometryPackets.values()) packet.install();
        for (const packet of skeletonPackets.values()) packet.install();
        for (const packet of packets) {
          const view = packet.state.view;
          view.count = packet.count; view.geometry = packet.geometry;
          if (packet.center) view.center = packet.center;
          view.morphTargetInfluences = packet.influences; view.morphTexture = packet.morphTexture;
          if (packet.skin) {
            view.skeleton = packet.skin.skeleton; view.bindMode = packet.skin.bindMode;
            view.bindMatrix.copy(packet.skin.bindMatrix); view.bindMatrixInverse.copy(packet.skin.bindMatrixInverse);
          }
          view.matrixWorld.copy(packet.matrixWorld); view.boundingSphere = packet.boundingSphere;
          view.castShadow = packet.castShadow; view.receiveShadow = packet.receiveShadow;
          if (packet.captured) for (const [key, attribute, array] of packet.captured) {
            view[key] = attribute;
            if (attribute && attribute.array !== array) {
              attribute.array = array; attribute.count = array.length / attribute.itemSize; attribute.needsUpdate = true;
            }
          }
        }
      },
      release() { if (!released) {
        released = true; pendingBytes -= bytes;
        for (const {state, captured} of packets) if (captured) history.deferPrivateRelease(() => { state.refs--; });
        for (const packet of geometryPackets.values()) packet.release();
        for (const packet of skeletonPackets.values()) packet.release();
        for (const input of morphInputs.values()) input.release();
      } },
    };
    } catch (error) {
      for (const packet of geometryPackets.values()) packet.release();
      for (const packet of skeletonPackets.values()) packet.release();
      for (const input of morphInputs.values()) input.release();
      throw error;
    }
  }
  return {history, capture,
    dispose() { for (const [source, state] of sources) source.removeEventListener('dispose', state.dispose); sources.clear(); rigidSources = new WeakMap(); skeletons.dispose(); geometry.dispose(); history.dispose(); history.device = null; },
    get pendingBytes() { return pendingBytes; },
  };
}
