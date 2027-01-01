/** Synchronous selection and uniform capture for the native TSL graphics route.
 * Source object/material identities reach the retained builder and NodeFrame.
 * Pipeline preparation consumes these packets later and never repeats updates.
 * Geometry bytes still follow the bridge's existing upload/version contract.
 */
import {hasThreeNodeProgram, hasThreeNativeMedia, hasThreeNativeTexture, hasThreeNativeMaterialExtension,
  threeNativeMaterialExtensionKey, hasThreeCustomProgramCacheKey, hasInactiveMapGetter, hasLitShaderGetter,
  selectedThreeLightColorNode, canReuseThreeDrawContext, usesThreeSourceGeometryAndUniforms, usesClusteredLighting,
  sceneLightsNode, ThreeNodeProgramError} from './three_node_program.mjs';
import {getThreeNativeShadowPass, withThreeShadowMaterial, captureThreeShadowMaterialState,
  withThreeNativeCapture, markThreeNativeDrawCaptured, withThreeNativeObjectHooks} from './three_node_shadows.mjs';
import {inspectThreeLightingContext, inspectThreeNativeCamera, hasThreeHighPrecisionContext} from './three_node_passes.mjs';
import {captureThreeNodeClipping, liveThreeNodeClipping, snapshotThreeNodeClipping} from './three_node_clipping.mjs';
import {threeSceneRasterKey} from './three_scene_raster.mjs';
import {sameBundleBindings} from './three_node_bundle_geometry.mjs';
import {markDirectNodeDraw} from './three_node_program_gpu.mjs';
import {inspectThreeNativeBatch, captureThreeNativeBatch} from './three_node_batch.mjs';
import {updateThreeCameraProjection} from './three_pass_snapshot.mjs';
import {someThreeStudioMap} from './three_material_snapshot.mjs';
import {nativeShadowClass} from './three_shadows.mjs';
import {BufferGeometryGpuError, fixedGeometryInputs, inspectInstanceAttributes} from './gpu_buffer_geometry.mjs';
import {inspectThreeDeformation, ThreeDeformationError} from './three_deformation_binding.mjs';

const fail = (code, message) => { throw new ThreeNodeProgramError(code, message); };
// Only an empty list owns no leases and can be shared across draws and frames.
const NO_RESOURCES = Object.freeze([]);
const EMPTY_DRAW_BINDINGS = Object.freeze({textures: NO_RESOURCES, storage: NO_RESOURCES,
  vertexStorage: NO_RESOURCES, indirect: null, textureOwner: null, storageOwner: null});
const NO_CHILDREN = Object.freeze([]);
const mapResources = (list, capture) => list.length ? Object.freeze(list.map(capture)) : NO_RESOURCES;
const integer = value => Number.isSafeInteger(value) && value >= 0;
// r186 WebGPU culls against object bounds (e.g. a skinned pose) but
// projects the geometry center for sorting, even for animated meshes.
function sortDepth(object, geometry, center, projection) {
  if (object.isSprite) return center.setFromMatrixPosition(object.matrixWorld).applyMatrix4(projection).z;
  if (geometry.boundingSphere === null) geometry.computeBoundingSphere();
  return center.copy(geometry.boundingSphere.center).applyMatrix4(object.matrixWorld).applyMatrix4(projection).z;
}
const transmissive = (material, transmission) => transmission > 0 || !!(material.transmissionNode && material.transmissionNode.isNode);
const transparent = material => material.transparent === true || transmissive(material, material.transmission) || material.backdropNode?.isNode === true;
const environmentMaterialHistory = new WeakMap();
const sampledTextureMaterialHistory = new WeakMap();
const extensionMaterialHistory = new WeakMap();
const extensionMaterialTypeHistory = new WeakMap();
// Source LightsNode caches analytic nodes by light identity across renderers.
const extensionLightHistory = new WeakSet();
const sampledTextureSceneHistory = new WeakMap();
const highPrecisionSceneHistory = new WeakMap();
const fixedPrecisionContexts = new WeakMap();
const nativeSceneHistory = new WeakMap();
const hookSceneHistory = new WeakMap();
const hookAttributeHistory = new WeakMap();
const fixedAttributeHistory = new WeakMap();
const fixedMaterialHistory = new WeakMap();
const attributeOwners = object => [...Object.values(object.geometry?.attributes ?? {}), object.geometry?.index,
  object.instanceMatrix, object.instanceColor].filter(Boolean).map(attribute => attribute.isInterleavedBufferAttribute ? attribute.data : attribute);
const dataProperty = (object, key) => {
  for (let current = object; current; current = Object.getPrototypeOf(current)) {
    const descriptor = Object.getOwnPropertyDescriptor(current, key);
    if (descriptor) return descriptor.value;
  }
};
const observableBounds = range =>
  !range || dataProperty(range, 'start') === undefined || dataProperty(range, 'count') === undefined;
const observableRange = geometry => observableBounds(dataProperty(geometry, 'drawRange'));
const observableGroups = (geometry, limit) => {
  const groups = dataProperty(geometry, 'groups');
  if (!Array.isArray(groups)) return true;
  // Route accessors to ordered dispatch without invoking them during preview.
  for (let i = 0, n = Math.min(groups.length, limit); i < n; i++)
    if (observableBounds(dataProperty(groups, i))) return true;
  return false;
};

// The Studio WebGPU owner uploads the full image and leaves WebGL
// row hints alone, just like r186 WebGPUTextureUtils. Switching to
// sampled history here would also drop the room on every later draw.
function studioPixelMap(three, material, texture) {
  return Object.getPrototypeOf(texture) === three.DataTexture.prototype &&
    texture.format === three.RGBAFormat && (texture.type === three.UnsignedByteType ||
      texture.type === three.HalfFloatType || texture.type === three.FloatType) &&
    someThreeStudioMap(material, false, map => map === texture);
}

// Additional source material features use the retained native shader builder.
// Users must not add a dummy TSL slot to reach an existing implementation.
// Keep admission separate: every selected material is checked before updates.
const supportsEnvironment = material => ['MeshBasic', 'MeshLambert', 'MeshPhong', 'MeshStandard', 'MeshPhysical'].some(name =>
  material[`is${name}Material`] === true || material[`is${name}NodeMaterial`] === true);
const litFamily = material => ['MeshToon', 'MeshLambert', 'MeshPhong', 'MeshStandard', 'MeshPhysical'].some(name =>
  material[`is${name}Material`] === true || material[`is${name}NodeMaterial`] === true);
const nativeFeatures = (three, material, retained) => !retained?.inactiveMaps && (
  hasThreeNodeProgram(material, three, retained && retained.version === material.version) ||
  hasThreeNativeMedia(material, three) || material?.isMaterial === true && (
    // Leave an effectful alphaHash selection to the lit draw's source key,
    // after onBeforeRender. Projection needs only the descriptor.
    Object.getOwnPropertyDescriptor(material, 'alphaHash')?.get && material.isNodeMaterial === true && litFamily(material) ||
    material.alphaHash === true ||
    material.isNodeMaterial === true && dataProperty(material, 'lights') === false && litFamily(material))) ||
  material?.isMaterial === true && (
  material.alphaToCoverage === true ||
  material.isNodeMaterial === true && material.transparent === true && material.side === three.DoubleSide &&
    dataProperty(material, 'forceSinglePass') !== false && litFamily(material) ||
  material.isVolumeNodeMaterial === true ||
  material.isPointsNodeMaterial === true || material.isLineBasicNodeMaterial === true ||
  material.isLineDashedNodeMaterial === true || material.isLineDashedMaterial === true || material.isLine2NodeMaterial === true ||
  (material.isPointsMaterial === true || material.isLineBasicMaterial === true) && (material.map != null || material.alphaMap != null) ||
  (retained?.inactiveMaps ? dataProperty(material, 'wireframe') === true :
    material.isNodeMaterial && Object.getOwnPropertyDescriptor(material, 'wireframe')?.get && litFamily(material) ||
    material.wireframe === true) &&
    ['MeshBasic', 'MeshToon', 'MeshLambert', 'MeshPhong', 'MeshStandard', 'MeshPhysical', 'MeshNormal', 'MeshMatcap'].some(name =>
      material[`is${name}Material`] === true || material[`is${name}NodeMaterial`] === true) ||
  !retained?.inactiveMaps && (material.bumpMap != null || material.displacementMap != null || material.lightMap != null) ||
  supportsEnvironment(material) && (retained?.inactiveMaps ? dataProperty(material, 'envMap') : material.envMap) != null ||
  (material.isMeshPhysicalMaterial === true || material.isMeshPhysicalNodeMaterial === true) && (
    ['sheen', 'iridescence', 'anisotropy', 'retroreflectivity', 'transmission', 'dispersion'].some(key => material[key] > 0) ||
    !retained?.inactiveMaps && ['sheenColorMap', 'sheenRoughnessMap', 'iridescenceMap', 'iridescenceThicknessMap',
      'anisotropyMap', 'retroreflectivityMap', 'transmissionMap', 'thicknessMap'].some(key => material[key] != null)));
const litMaterial = material => material?.isMaterial === true && dataProperty(material, 'lights') !== false &&
  (material.isVolumeNodeMaterial === true || litFamily(material));

// Fixed shadow preparation has its own caster traversal and upload history.
// Admit ordinary source scenes before their first upload instead of capturing
// only the camera-visible color list or migrating already GPU-visible bytes.
function freshOrdinaryShadowScene(three, root, camera, renderer, activeObjects, maxNodes, preferFixedVisualPipeline) {
  // Inspect only source participants, never nested application annotations.
  // Accessors keep the existing route and its original observation count.
  const dataOnly = object => object !== null && typeof object === 'object' &&
    Object.values(Object.getOwnPropertyDescriptors(object)).every(property => Object.hasOwn(property, 'value'));
  const controls = dataProperty(renderer, 'shadowMap'), clipping = dataProperty(renderer, 'clippingPlanes');
  if (!dataOnly(controls) || controls.enabled !== true || ![three.BasicShadowMap, three.PCFShadowMap].includes(controls.type) ||
      !dataOnly(root) || !dataOnly(camera) || Object.getPrototypeOf(root) !== three.Scene.prototype ||
      ![three.PerspectiveCamera.prototype, three.OrthographicCamera.prototype].includes(Object.getPrototypeOf(camera)) ||
      clipping != null && (!Array.isArray(clipping) || clipping.length) || root.overrideMaterial !== null || root.environment || root.environmentNode ||
      root.backgroundNode || root.fogNode || root.background && !root.background.isColor) return false;
  const cameraMask = dataProperty(camera.layers, 'mask');
  if (!dataOnly(camera.layers) || dataProperty(camera.layers, 'test') !== three.Layers.prototype.test || typeof cameraMask !== 'number') return false;
  const materials = new Set(['MeshBasic', 'MeshNormal', 'MeshLambert', 'MeshPhong', 'MeshToon', 'MeshStandard']
    .map(name => three[`${name}Material`].prototype));
  const lights = new Set([three.AmbientLight, three.HemisphereLight, three.DirectionalLight, three.SpotLight, three.PointLight]
    .map(Source => Source.prototype));
  const containers = new Set([three.Scene, three.Group, three.Object3D, three.PerspectiveCamera, three.OrthographicCamera]
    .map(Source => Source.prototype));
  const history = fixedAttributeHistory.get(renderer), shadows = [];
  // Repeated face slots and cloned meshes often share the same materials.
  // Inspect only plain data here. Projection owns the actual group reads.
  const checked = new Set();
  function ordinaryMaterial(material) {
    if (checked.has(material)) return true;
    if (!dataOnly(material) || !materials.has(Object.getPrototypeOf(material)) ||
        Object.entries(Object.getOwnPropertyDescriptors(material)).some(([key, property]) => key.endsWith('Node') && property.value != null) ||
        ['map', 'alphaMap', 'aoMap', 'lightMap', 'bumpMap', 'normalMap', 'displacementMap', 'emissiveMap',
          'specularMap', 'gradientMap', 'envMap', 'roughnessMap', 'metalnessMap'].some(key => dataProperty(material, key) != null) ||
        material.allowOverride !== true || material.clippingPlanes !== null ||
        ['onBeforeCompile', 'onBeforeRender', 'customProgramCacheKey']
          .some(key => dataProperty(material, key) !== three.Material.prototype[key])) return false;
    checked.add(material);
    return true;
  }
  for (const object of activeObjects) {
    if (!dataOnly(object) || !dataOnly(object.layers) || dataProperty(object.layers, 'test') !== three.Layers.prototype.test) return false;
    const source = Object.getPrototypeOf(object);
    const mask = dataProperty(object.layers, 'mask');
    if (typeof mask !== 'number') return false;
    if (lights.has(source)) {
      if (Object.hasOwn(object, 'constructor') || dataProperty(object, 'map')) return false;
      if (!object.castShadow) continue;
      const Source = source === three.DirectionalLight.prototype ? three.DirectionalLight : source === three.SpotLight.prototype ? three.SpotLight : null;
      if (!Source) return false;
      const shadow = object.shadow;
      if (!dataOnly(shadow) || !dataOnly(shadow.camera) || shadow.map !== null || shadow.filterNode || shadow.shadowNode || shadow.biasNode) return false;
      shadows.push({Source, shadow});
      continue;
    }
    if (containers.has(source)) continue;
    if (source !== three.Mesh.prototype) return false;
    const geometry = object.geometry;
    if (!dataOnly(geometry) || !(geometry instanceof three.BufferGeometry) || dataProperty(geometry, 'isInstancedBufferGeometry') ||
        !dataOnly(geometry.attributes) || !dataOnly(geometry.morphAttributes) || Object.keys(geometry.morphAttributes).length ||
        object.intersectsFrustum !== three.Mesh.prototype.intersectsFrustum || object.customDepthMaterial || object.customDistanceMaterial ||
        ['onBeforeRender', 'onAfterRender', 'onBeforeShadow', 'onAfterShadow']
          .some(key => dataProperty(object, key) !== three.Object3D.prototype[key])) return false;
    for (const attribute of [...Object.values(geometry.attributes), geometry.index].filter(Boolean)) {
      if (!dataOnly(attribute)) return false;
      const owner = dataProperty(attribute, 'isInterleavedBufferAttribute') ? dataProperty(attribute, 'data') : attribute;
      if (!dataOnly(owner)) return false;
      const array = dataProperty(owner, 'array');
      if (history?.has(owner) || !ArrayBuffer.isView(array) || ![Float32Array, Uint32Array, Int32Array, Uint16Array, Int16Array, Uint8Array, Int8Array]
        .some(Type => array instanceof Type) || !(array.buffer instanceof ArrayBuffer) || array.buffer.resizable) return false;
    }
    const material = object.material;
    // Broader source families already choose their own native entrance. This
    // automatic path must not turn legacy shader/accessor cases into errors.
    if (Array.isArray(material)) {
      const groups = dataProperty(geometry, 'groups');
      if (!Array.isArray(groups) || groups.length > maxNodes || material.length > maxNodes) return false;
      // Projection snapshots the numbered slots, including unused ones.
      for (let i = 0; i < material.length; i++) {
        const slot = Object.getOwnPropertyDescriptor(material, i);
        if (!slot) {
          if (i in material) return false;
          continue;
        }
        if (!Object.hasOwn(slot, 'value') || slot.value != null && !ordinaryMaterial(slot.value)) return false;
      }
      for (let i = 0; i < groups.length; i++) {
        const group = dataProperty(groups, i), slot = dataProperty(group, 'materialIndex');
        if (observableBounds(group) || !Number.isSafeInteger(slot) || slot < 0 || slot >= material.length) return false;
      }
    } else if (!ordinaryMaterial(material)) return false;
  }
  // A source scene can enable receivers, casters or lights after its first
  // render. Keep the same captured attribute owner even while no shadow can
  // contribute: choosing a legacy upload owner from that temporary state
  // would make later hooks or node materials lose GPU-stale attribute bytes.
  if (preferFixedVisualPipeline && shadows.length <= 1) return false;
  return shadows.every(({Source, shadow}) => {
    const prototype = Object.getPrototypeOf(shadow);
    let hooks = prototype;
    if (Source === three.DirectionalLight && !three.DirectionalLightShadow) {
      // r186's private DirectionalLightShadow inherits every hook directly.
      // Constructing a probe light would consume three public IDs and UUIDs.
      hooks = three.LightShadow.prototype;
      if (!prototype || Object.getPrototypeOf(prototype) !== hooks ||
          dataProperty(shadow, 'isDirectionalLightShadow') !== true ||
          Object.getPrototypeOf(shadow.camera) !== three.OrthographicCamera.prototype) return false;
    } else {
      const exported = Source === three.DirectionalLight ? three.DirectionalLightShadow : three.SpotLightShadow;
      if (prototype !== nativeShadowClass(Source, exported).prototype) return false;
    }
    return ['updateMatrices', 'getViewportCount', 'getViewport', 'getFrameExtents']
      .every(key => dataProperty(shadow, key) === hooks[key]);
  });
}

export function captureThreeNodeScene(three, root, camera, {getPrograms, renderer,
  overrideMaterial = null, maxNodes = 16384, maxDraws = 16384, uniforms = true, compileInOrder = false,
  maxUniformBytes = 64 * 1024 * 1024, raster, getTextures, getStorage, destination = null, backgroundMesh = null,
  withFramebufferCopies = null, onBeginRender = null, onUploadError = null, info = null, shareUniformSnapshots = false,
  renderLists = null, renderId = renderer?.info?.calls,
  bundles = null, bundleDepth = 0, implicitBundles = false, sortState = null, matricesUpdated: sourceMatricesUpdated = false,
  sceneHooks = false, clippingView = null, renderRoot = root, extraLights = [], pmremBackground = false,
  renderObjectFunction: selectedRenderObject = uniforms ? renderer?.getRenderObjectFunction?.() ?? null : null,
  preferFixedVisualPipeline = false, foldFlatAmbient = false, fixedLightCapacity = 8, environmentState, webgpuMaps = false,
  selectRoomPanel = null, selectRoomSky = null} = {}) {
  if (!integer(maxNodes) || maxNodes < 1 || !integer(maxDraws) || maxDraws < 1 || !integer(maxUniformBytes))
    fail('LIMIT', 'Invalid native scene capture capacity');
  const sortObjects = sortState ? sortState.sortObjects : renderer?.sortObjects === true;
  const opaqueSort = sortState ? sortState.opaqueSort : renderer?._opaqueSort;
  const transparentSort = sortState ? sortState.transparentSort : renderer?._transparentSort;
  // User comparators observe the complete source list before any draw updates.
  // Capture ordinary companions through the same owner instead of sorting a
  // partial native list and replaying callbacks when fixed draws are merged.
  const customSort = sortObjects && !!(opaqueSort || transparentSort);
  const sampledMaterialFeatures = (material, selection) => {
    if (sampledTextureMaterialHistory.get(renderer)?.has(material)) return true;
    if (renderer?.isWebGPURenderer !== true || renderer._shaderEncodedOutput === true) return false;
    const copied = renderer?._sampledTextureInputs?.isCopyDestination;
    // ExternalTexture borrows the handle selected by initTexture, node draws
    // and compute. The fixed uploader cannot recover it from texture.image.
    const sampled2D = texture => copied?.(texture) || texture?.isTexture === true &&
      !texture.isRenderTargetTexture && !texture.isStorageTexture && !texture.isDepthTexture &&
      !texture.isFramebufferTexture && !texture.isVideoTexture &&
      !texture.isCubeTexture && !texture.isDataArrayTexture && !texture.isData3DTexture && !texture.isCompressedArrayTexture;
    // A data assignment still transfers the fixed draw's upload history.
    // A versioned getter must wait for the ordered builder's key comparison.
    if (selection?.inactiveMaps) {
      if (selection.version === material.version &&
          !selection.inactiveMaps.some(key => sampled2D(Object.getOwnPropertyDescriptor(material, key)?.value))) return false;
    } else if (!hasThreeNativeTexture(material, sampled2D, three)) return false;
    // The Studio mesh shader has no textured point or line variant. Keep
    // the existing sampled owner, including its fixed-to-native handoff.
    if (preferFixedVisualPipeline && !material.isPointsMaterial && !material.isLineBasicMaterial &&
        !hasThreeNativeTexture(material, texture =>
        sampled2D(texture) && (
          copied?.(texture) || texture.isExternalTexture === true ||
          texture.isHTMLTexture === true ||
          texture.isCompressedTexture === true ||
          texture.source?.dataReady !== true ||
          texture.image == null ||
          texture.onUpdate != null ||
          texture.mapping !== three.UVMapping ||
          texture.format === three.RGBAIntegerFormat ||
          texture.format === three.RGIntegerFormat ||
          texture.format === three.RedIntegerFormat ||
          (texture.mipmaps?.length ?? 0) > 0 ||
          (texture.updateRanges?.length ?? 0) > 0 && !(webgpuMaps && studioPixelMap(three, material, texture))
        ), three)) {
      return false;
    }
    // Keep ordinary 2D maps, including authored compressed mip chains, on the
    // native sampled owner from their first draw. Uncompressed loading is an
    // allocation state, not a different material program: the
    // source owner supplies version-zero defaults and dataReady:false storage.
    // Waiting for pixels here would send loader startup through fixed shaders
    // with different map features, callback rules and upload history.
    // A later copy must preserve already uploaded pixels even if CPU image or
    // Source identities changed without needsUpdate; a second fixed upload
    // owner could not recover that history. Removing a map retains this path.
    let retained = sampledTextureMaterialHistory.get(renderer);
    if (!retained) sampledTextureMaterialHistory.set(renderer, retained = new WeakMap());
    // A draw entering from the fixed shader already owns a source key.
    // Its other users can join that key without changing the ownership of
    // unrelated authored texture graphs (including PassNode contexts).
    retained.set(material, fixedMaterialHistory.get(renderer)?.has(material) === true);
    return true;
  };
  // Removing an admitted environment must keep the same source lighting and
  // deformation path. The fixed shader has different rounding/normal behavior.
  const nativeMaterialExtension = material => {
    const type = threeNativeMaterialExtensionKey(three, material);
    if (!extensionMaterialHistory.get(renderer)?.has(material) &&
        !extensionMaterialTypeHistory.get(renderer)?.has(type) &&
        !hasThreeNativeMaterialExtension(three, material, renderer?.library)) return false;
    if (fixedMaterialHistory.get(renderer)?.has(material))
      fail('MATERIAL_CACHE', 'Changing a fixed material to a registered native conversion requires disposing its previous material program');
    if (!renderer) return true;
    // Restoring a default mapping does not replace a source renderer's cached
    // custom graph. Keep its native owner even when the material changes scene.
    let retained = extensionMaterialHistory.get(renderer);
    if (!retained) extensionMaterialHistory.set(renderer, retained = new WeakSet());
    if (typeof type === 'string') {
      let types = extensionMaterialTypeHistory.get(renderer);
      if (!types) extensionMaterialTypeHistory.set(renderer, types = new Set());
      types.add(type);
    }
    retained.add(material); return true;
  };
  // Preview and binding selection consult the same fixed draw. A live
  // getter must choose its upload once, even if the draw moves to edges.
  let fixedEdges;
  const nativeMaterialFeatures = (material, retained, object) => {
    if (retained?.inactiveMaps && Object.getOwnPropertyDescriptor(material, 'wireframe')?.get) {
      if (!fixedEdges?.has(object)) (fixedEdges ??= new Map()).set(object, material.wireframe === true);
      if (fixedEdges.get(object)) return true;
    }
    return nativeFeatures(three, material, retained) || nativeMaterialExtension(material) ||
      environmentMaterialHistory.get(renderer)?.has(material) || !retained?.inactiveMaps && sampledMaterialFeatures(material);
  };
  // The facade supplies its source controls. Standalone capture callers retain
  // the complete-list default; each control is observed at its source phase.
  const listEnabled = key => renderLists === null || renderLists[key] === true;
  const phases = {opaque: false, transparent: false, output: false};
  // Native PBR owns node, cube, panorama and PMREM CubeUV environments. Fixed companions
  // and inactive lighting must not acquire the legacy panorama owner for them.
  // NodeManager.updateEnvironment reads the selector once. An accessor may
  // return a different texture on a subsequent selection.
  const lightManager = renderer?.lighting;
  const lightingEnabled = lightManager?.enabled !== false;
  const environment = !lightingEnabled ? null : environmentState && Object.hasOwn(environmentState, 'environment')
    ? environmentState.environment : root?.environment;
  // Match NodeManager.getEnvironmentNode's short circuit. Its presence
  // test, type check and selection are distinct observable property reads.
  const selectNode = () => root?.environmentNode && root.environmentNode.isNode ? root.environmentNode : null;
  const environmentNode = lightingEnabled ? selectNode() : null;
  const sceneEnvironmentNode = environmentNode?.isNode === true ||
    environment?.isCubeTexture === true ||
    (three.CubeUVReflectionMapping !== undefined && environment?.mapping === three.CubeUVReflectionMapping) ||
    environment?.isPMREMTexture === true ||
    (renderer?.isWebGPURenderer === true && renderer._shaderEncodedOutput !== true &&
      environment?.isTexture === true && !environment.isF3DSceneEnvironment && !environment.isF3DPMREMSource &&
      (environment.mapping === three.EquirectangularReflectionMapping ||
       environment.mapping === three.EquirectangularRefractionMapping));
  if (backgroundMesh !== null && (!(backgroundMesh instanceof three.Mesh) || backgroundMesh === root ||
      backgroundMesh.parent !== null || backgroundMesh.children.length || Array.isArray(backgroundMesh.material) ||
      !hasThreeNodeProgram(backgroundMesh.material, three)))
    fail('BACKGROUND', 'Native backgrounds require a separate childless mesh with one authored node material');
  // Compilation may carry a direct renderObject override. The renderer
  // already excluded the render-only setRenderObjectFunction callback.
  const renderObjectFunction = selectedRenderObject;
  const shadowPass = uniforms ? getThreeNativeShadowPass(renderer, overrideMaterial, renderObjectFunction) : null;
  const customRenderObject = !shadowPass && renderObjectFunction;
  // Match source RenderContexts identity for ordinary-material refresh
  // observers. Target objects with the same attachment state share a context.
  const builderRenderContext = !shadowPass ? `${destination === null ? 'default' :
    [destination.textures.length, destination.texture.format, destination.texture.type, destination.samples,
      destination.depthBuffer, destination.stencilBuffer].join(':')}-${renderer.getMRT?.()?.id ?? 'default'}-${bundleDepth}` : undefined;
  const sourceRenderContext = bundles ? builderRenderContext : undefined;
  const hierarchy = new Map(), objects = new Set(), bindings = [], pairs = new Map(), stack = [renderRoot], hookedObjects = new Set();
  let nativeOverrides = false;
  const compiledBindings = new Set();
  // The source inserts a private background object into the render list. Admit
  // and prepare it without adding it to, or updating through, the user's root.
  if (backgroundMesh) stack.push(backgroundMesh);
  // Validate the complete hierarchy without inspecting inactive renderables.
  // The source projects only objects whose complete ancestor chain is visible.
  while (stack.length) {
    const object = stack.pop();
    if (!(object instanceof three.Object3D) || hierarchy.has(object))
      fail('GRAPH', 'Expected an acyclic source Object3D hierarchy');
    const source = object.children;
    if (!Array.isArray(source)) fail('GRAPH', 'Expected an acyclic source Object3D hierarchy');
    const count = source.length;
    if (hierarchy.size + stack.length + count >= maxNodes)
      fail('LIMIT', 'Native scene traversal exceeds its node budget');
    // r186 reads indices in order. Calling children.slice() can run user
    // code through a replaced method, constructor or Symbol.species.
    const children = count ? new Array(count) : NO_CHILDREN;
    for (let i = 0; i < count; i++) children[i] = source[i];
    hierarchy.set(object, children);
    for (let i = count - 1; i >= 0; i--) stack.push(children[i]);
  }
  const visibility = new Map(), excludedObjects = new Set(), activeObjects = [], lightCandidates = [];
  const bundleMembers = new Map(), bundleObjects = new Set(), bundleSelections = [];
  let matricesUpdated = sourceMatricesUpdated, lodCaptured = false;
  const updateMatrices = () => {
    if (matricesUpdated) return;
    if (renderRoot.matrixWorldAutoUpdate === true) renderRoot.updateMatrixWorld();
    if (camera.parent === null && camera.matrixWorldAutoUpdate === true) camera.updateMatrixWorld();
    matricesUpdated = true;
  };
  // Walk the private child snapshots in preorder. Each sibling list shares
  // its inherited state, even when a bundle has thousands of direct children.
  const roots = backgroundMesh ? [backgroundMesh, renderRoot] : [renderRoot];
  const pendingVisibility = [{children: roots, index: 0, parentVisible: true}];
  while (pendingVisibility.length) {
    const siblings = pendingVisibility[pendingVisibility.length - 1];
    const object = siblings.children[siblings.index++];
    if (siblings.index === siblings.children.length) pendingVisibility.pop();
    const {parentVisible, parentBundle = null, suppressed = false} = siblings;
    let bundle = parentBundle, blocked = suppressed;
    // The fixed renderer still needs to know about hidden lights. Recorded
    // bundle subtrees, however, are never projected into either light list.
    if (!suppressed) lightCandidates.push(object);
    const isBundle = !suppressed && bundles && object.isBundleGroup === true;
    const active = !blocked && (object === backgroundMesh || parentVisible && object.visible !== false);
    if (active && isBundle) {
      if (bundle) blocked = true; // The pinned backend does not execute nested bundles.
      else {
        bundle = bundles.select(object, camera, renderer.getRenderTarget?.() ?? null,
          renderer.getMRT?.() ?? null, bundleDepth, uniforms);
        bundleSelections.push(bundle);
      }
    }
    // The fixed path excludes the entire subtree. Only active objects need
    // the selection lookup for native projection and binding admission.
    if (isBundle || bundle) bundleObjects.add(object);
    if (active && bundle) bundleMembers.set(object, bundle);
    const excluded = !active || blocked;
    if (excluded) excludedObjects.add(object);
    if (excluded || bundle) objects.add(object);
    visibility.set(object, active);
    // Same preorder as hierarchy. Warm bundle descendants are refreshed
    // from recorded draws and need no further projection feature scans.
    if (active) activeObjects.push(object);
    // LOD mutates child visibility during source projection. Run it once before
    // admitting those children, then retain that selection through preparation.
    if (active && !blocked && object.isLOD && object.autoUpdate === true && object.layers.test(camera.layers)) {
      updateMatrices(); object.update(camera); lodCaptured = true;
    }
    const children = hierarchy.get(object);
    if (children.length) pendingVisibility.push({children, index: 0, parentVisible: active, parentBundle: bundle,
      suppressed: blocked || !!bundle && (bundle.warm || !uniforms)});
  }
  const renderable = object => object.isMesh || object.isSprite || object.isPoints || object.isLine;
  // A recorded subtree has no new material selection. Only direct draws or
  // new recordings need to select the live lighting context and fog graph.
  const replayOnly = bundleSelections.length && bundleSelections.every(selection => selection.warm) &&
    !activeObjects.some(renderable);
  // A context hook can install one effect on several receivers. Its setup
  // can replace the shared material, so finish each draw before constructing
  // the next graph. Matrix-only contexts have no such hook.
  let contextHooks = false;
  const lightingContext = replayOnly ? null : inspectThreeLightingContext(three, renderer?.contextNode, 'GRAPH', true, renderer,
    (state, code) => getPrograms().inspectPipelineState(state, code), () => { contextHooks = true; });
  const retainedPrecisionScene = highPrecisionSceneHistory.get(renderer)?.has(renderRoot) === true;
  const precisionRequested = lightingContext !== null && hasThreeHighPrecisionContext(three, renderer?.contextNode);
  const nativePrecisionScene = retainedPrecisionScene || precisionRequested;
  const fixedPrecision = fixedPrecisionContexts.get(renderer)?.get(renderRoot);
  if (precisionRequested && !retainedPrecisionScene && fixedPrecision?.context === renderer?.contextNode &&
      fixedPrecision.version === renderer.contextNode.version)
    fail('CONTEXT_CACHE', 'Enabling highPrecision after fixed rendering requires contextNode.needsUpdate or a new contextNode');
  const selectedFogNode = replayOnly ? null : root?.fogNode ?? null;
  const sceneFogNode = !!selectedFogNode;
  // Native owners capture probe/area, authored and many-light selection. The fixed owner must not
  // reread or reject these lights, including inactive lights and lights ignored
  // by a material's source lighting model. Their children remain traversable.
  // These exact source spot families have attenuation beyond the fixed cone,
  // even before an IES/projected image is assigned. Keep their first graph on
  // the native owner so later FRAME updates preserve the source cache history.
  const fixedLightClasses = new Map([
    [three.AmbientLight, three.AmbientLightNode], [three.DirectionalLight, three.DirectionalLightNode],
    [three.HemisphereLight, three.HemisphereLightNode], [three.PointLight, three.PointLightNode],
    [three.SpotLight, three.SpotLightNode]
  ].map(([Source, Native]) => [Source.prototype, {Source, Native}]));
  const lightLibrary = renderer?.library, lightRegistry = dataProperty(lightLibrary, 'lightNodes');
  const pinnedLightLookup = dataProperty(lightLibrary, 'getLightNodeClass') === three.StandardNodeLibrary.prototype.getLightNodeClass;
  // Registry selection must not execute user constructors, getters or lookup
  // callbacks before the source builder reaches its actual light-node cache.
  const nativeLightRegistration = object => {
    if (extensionLightHistory.has(object)) return true;
    const classes = fixedLightClasses.get(Object.getPrototypeOf(object));
    const native = !classes || Object.hasOwn(object, 'constructor') || !pinnedLightLookup ||
      !(lightRegistry instanceof WeakMap) || Object.getPrototypeOf(lightRegistry) !== WeakMap.prototype ||
      WeakMap.prototype.get.call(lightRegistry, classes.Source) !== classes.Native;
    if (native) extensionLightHistory.add(object);
    return native;
  };
  const authoredLight = object => object.isLight === true && (nativeLightRegistration(object) ||
    selectedThreeLightColorNode(object) || object.isSpotLight === true && object.map);
  const projectedLights = new Set(activeObjects.filter(object => object.isLight === true &&
    !bundleMembers.has(object) && object.layers.test(camera.layers)));
  for (const object of extraLights) projectedLights.add(object);
  // A fixed draw has already selected the source shader without an
  // environment. A later envMap assignment alone does not rebuild it.
  const fixedLighting = lightingEnabled && !environment && !environmentNode && !shadowPass &&
    bundles && renderer?.isWebGPURenderer && !renderer._shaderEncodedOutput;
  const ordinaryLighting = fixedLighting && !overrideMaterial && !preferFixedVisualPipeline;
  // RenderObjects separates the lighting root and the attachment layout.
  // Two equal targets share a selection, while a canvas or another scene
  // must not replace it. Keep roots weak like the source Lighting owner.
  const lightingRoot = uniforms ? renderRoot : root;
  let fixedContext;
  const fixedLightingContext = () => fixedContext ??= [renderer.contextNode?.id,
    renderer.contextNode?.version, renderer.shadowMap?.enabled, renderer.shadowMap?.type, dataProperty(lightingRoot, 'fog'),
    ...Array.from(projectedLights, light => light.id)];
  const fixedSelection = (object, material) => {
    const prior = fixedMaterialHistory.get(renderer)?.get(material)?.get(lightingRoot)?.get(builderRenderContext)?.get(object);
    if (!prior || object.material !== material || prior.version !== material.version &&
        !(prior.inactiveMaps && hasInactiveMapGetter(material, prior.inactiveMaps)) ||
        prior.receiveShadow !== object.receiveShadow || prior.context.length !== fixedLightingContext().length ||
        !prior.context.every((value, i) => value === fixedContext[i])) return null;
    return prior;
  };
  const keepFixedEnvironment = (object, material) =>
    fixedSelection(object, material) && Object.getOwnPropertyDescriptor(material, 'envMap')?.value;
  // The selected shader's packet capacity is not a source-light cutoff.
  // Select one native owner for the complete material list beyond that size,
  // including unlit companions and lighting-disabled passes. The source graph
  // decides each material's contributions; no fixed frame can drop a tail or
  // reinterpret a shadow's index in a partially filtered light list.
  // The cluster grid is also sampled by the debug overlay. Its compute
  // must refresh after removing the last light, even below the fixed limit.
  const nativeManyLightScene = !shadowPass && (usesClusteredLighting(lightManager) || projectedLights.size > fixedLightCapacity ||
    projectedLights.size > 8 && (!preferFixedVisualPipeline || extraLights.length || [...projectedLights].some(authoredLight)));
  // Disabled source lighting gives the native LightsNode an empty list.
  // Exclude the same lights from fixed snapshots and later scene traversal.
  for (const light of extraLights) lightCandidates.push(light);
  // A replay-only scene has no fixed draw choosing a new lighting graph.
  // Keep the projected list for NodeFrame and the queued scene traversal.
  const replayLights = replayOnly && lightingEnabled && !shadowPass && !renderer.shadowMap?.enabled &&
    !extraLights.length && !nativeManyLightScene && [...projectedLights].every(light =>
      fixedLightClasses.has(Object.getPrototypeOf(light))) ? projectedLights : null;
  const nativeLights = replayLights ? new Set() : new Set(lightCandidates.filter(object =>
    (!lightingEnabled || nativeManyLightScene) && object.isLight === true ||
    object.isLightProbe === true || object.isLightProbeGrid === true || object.isRectAreaLight === true || authoredLight(object)));
  const selectedLight = object => !shadowPass && lightingEnabled && projectedLights.has(object);
  const nativeProbeScene = [...nativeLights].some(object => (object.isLightProbe === true || object.isLightProbeGrid === true) && selectedLight(object));
  const nativeAreaScene = [...nativeLights].some(object => object.isRectAreaLight === true && selectedLight(object));
  const nativeAuthoredScene = [...nativeLights].some(object => selectedLight(object) && authoredLight(object));
  // Non-PBR lighting models have no rectangular-light contribution, but their
  // source light node still constructs its LTC inputs and runs its lifecycle.
  const nativeLightMaterial = material => (nativeProbeScene || nativeAreaScene || nativeAuthoredScene) && litMaterial(material);
  // Basic uses a source lighting model for AO and baked light as well. Even an
  // otherwise fixed material must reach that model when the pass supplies AO.
  const nativeContextMaterial = material => lightingContext !== null && dataProperty(material, 'lights') !== false &&
    (litMaterial(material) || material?.isMeshBasicMaterial === true || material?.isMeshBasicNodeMaterial === true);
  // Direct specular compensation and indirect diffuse both need r186's
  // filtered DFG and view-space roughness before the first reflection.
  // DynamicLighting keeps its batches even when the last light disappears.
  // The selected scene node must still update its counts in that case.
  const sourceLighting = three.Lighting && lightManager instanceof three.Lighting;
  const customLighting = sourceLighting && dataProperty(lightManager, 'createNode') !== three.Lighting.prototype.createNode;
  const ordinaryLights = ordinaryLighting && sourceLighting && !nativeLights.size && (projectedLights.size || customLighting)
    ? [...projectedLights] : null;
  const indirectPBR = ordinaryLights?.every(light => light.isAmbientLight || light.isHemisphereLight);
  const directLights = ordinaryLights && !indirectPBR && !renderer.shadowMap?.enabled && ordinaryLights.every(light =>
    light.isAmbientLight || light.isHemisphereLight || light.isDirectionalLight || light.isPointLight || light.isSpotLight);
  const varyingDirection = directLights && ordinaryLights.some(light => light.isPointLight || light.isSpotLight);
  const nativeEnvironmentMaterial = material => environmentNode && material?.isNodeMaterial === true && litFamily(material) ||
    (sceneEnvironmentNode || indirectPBR ||
      directLights && !fixedMaterialHistory.get(renderer)?.has(material)) &&
    ['MeshStandard', 'MeshPhysical'].some(name =>
      material?.[`is${name}Material`] === true || material?.[`is${name}NodeMaterial`] === true) &&
    dataProperty(material, 'lights') !== false && material.fragmentNode == null && !material.envNode && !material.envMap;
  const nativeFogMaterial = material => sceneFogNode && (material?.isNodeMaterial === true &&
    Object.getOwnPropertyDescriptor(material, 'fog')?.get && litFamily(material) || material?.fog === true);
  // The source renderer reads numbered slots. Calling a material array's
  // methods (including its species constructor) can dispatch application code.
  function someMaterial(source, test) {
    if (!Array.isArray(source)) return !!test(source);
    for (let i = 0, n = source.length; i < n; i++) if (i in source && test(source[i])) return true;
    return false;
  }
  function materialSlots(source) {
    if (!Array.isArray(source)) return [source];
    const n = source.length;
    if (n > maxNodes) fail('LIMIT', 'Native scene material array exceeds its budget');
    const slots = new Array(n);
    for (let i = 0; i < n; i++) if (i in source) slots[i] = source[i];
    return slots;
  }
  const effectiveMaterial = (object, original) =>
    object !== backgroundMesh && original?.allowOverride === true && overrideMaterial !== null ? overrideMaterial : original;
  function effectiveSlots(object, originals) {
    let effective = originals;
    for (let i = 0; i < originals.length; i++) {
      const original = originals[i], material = effectiveMaterial(object, original);
      if (original !== material) {
        if (effective === originals) effective = originals.slice();
        effective[i] = material;
      }
    }
    return effective;
  }
  // A native shadow receiver must share one shadow owner with every caster and
  // ordinary material in its scene. Keep genuinely fixed-only scenes on their
  // established route; explicit node materials, ShadowMaterial, transmitted
  // shadows, authored shadow graphs and point-light cubes opt the complete scene into native compilation. Mixed material
  // classes then fail at the compiler instead of creating a second shadow map.
  const nativeShadowScene = !shadowPass && renderer?.shadowMap?.enabled === true &&
    activeObjects.some(object => object !== backgroundMesh &&
      ((object.isPointLight === true || object.isLight === true &&
        (renderer.shadowMap.type === three.VSMShadowMap || renderer.shadowMap.transmitted === true || object.shadow?.shadowNode != null)) &&
        object.castShadow === true && object.layers.test(camera.layers) ||
        object.geometry?.isInstancedBufferGeometry === true || object.isBatchedMesh === true ||
        object.geometry?.index?.isStorageBufferAttribute === true ||
        object.geometry?.index?.isStorageInstancedBufferAttribute === true ||
        object.geometry?.index?.array instanceof Uint8Array ||
        someMaterial(object.material, material =>
          nativeMaterialFeatures(material) || nativeLightMaterial(material) || nativeContextMaterial(material) || nativeEnvironmentMaterial(material) || nativeFogMaterial(material) ||
          material instanceof three.NodeMaterial || material?.isShadowMaterial === true)));
  const mrt = destination ? renderer?.getMRT?.() ?? null : null;
  const nativeMRTScene = mrt !== null || (destination?.textures?.length ?? 0) > 1;
  const nativeClippingScene = activeObjects.some(object => object.isClippingGroup && object.enabled &&
    object.layers.test(camera.layers) && (!shadowPass || object.clipShadows));
  // The source builder owns fragment depth and camera conventions. A fixed
  // color shader must never silently render a logarithmic or reversed scene.
  const nativeDepthScene = renderer?.logarithmicDepthBuffer === true || renderer?.reversedDepthBuffer === true;
  // The pinned wide-line addon updates raycast resolution in onBeforeRender.
  // Its ordinary companions need the same ordered source capture, including
  // when transparent ribbons copy their already-rendered opaque background.
  const wideLine = material => material?.visible !== false && material && Object.getPrototypeOf(material) === three.Line2NodeMaterial?.prototype;
  const nativeWideLineScene = activeObjects.some(object => object.layers.test(camera.layers) && someMaterial(object.material, wideLine));
  // Source geometry constructors can schedule compute before their draw. Keep
  // ordinary companions in the same capture so their prior resource uses are
  // known when admitting those prerequisites, including native backgrounds.
  const projectedMaps = ordinaryLighting && renderer._nodeProgramSupport?.projectedMaps?.(lightingRoot, builderRenderContext);
  const geometryMaterial = material => material?.visible !== false && material?.geometryNode != null;
  const nativeGeometryScene = activeObjects.some(object => {
    if (!object.layers.test(camera.layers)) return false;
    const material = object.material;
    // A retained plain graph has already selected its geometry setup.
    if (ordinaryLighting && material && (fixedSelection(object, material)?.inactiveMaps ||
        projectedMaps?.(object, material) === false)) return false;
    return someMaterial(material, geometryMaterial);
  });
  // Keep ordinary companions on the same captured attribute owner when 2D
  // maps select native sampling, including aliases that retain their pixels.
  // A new mesh using this material can already see a map that was absent
  // when another mesh's shader was built. Only skip the latter draw's scan.
  const visibleSampled = object => {
    const material = object.material;
    if (Array.isArray(material)) return someMaterial(material, m => m?.visible !== false && sampledMaterialFeatures(m));
    if (material?.visible === false) return false;
    if (ordinaryLighting && material) {
      const selection = fixedSelection(object, material);
      if (selection?.inactiveMaps) return sampledMaterialFeatures(material, selection);
      const active = projectedMaps?.(object, material);
      if (active !== undefined) return active;
    }
    return sampledMaterialFeatures(material);
  };
  const nativeSampledTextureScene = sampledTextureSceneHistory.get(renderer)?.has(root) === true ||
    activeObjects.some(object => object.layers.test(camera.layers) && visibleSampled(object));
  if (nativeSampledTextureScene && renderer) {
    let scenes = sampledTextureSceneHistory.get(renderer);
    if (!scenes) sampledTextureSceneHistory.set(renderer, scenes = new WeakSet());
    scenes.add(root);
  }
  // Occlusion results are read during source callbacks. Capture the complete
  // ordered scene so tested and ordinary companions share that boundary.
  let nativeOcclusionScene = false;
  for (const object of activeObjects) if (object.layers.test(camera.layers)) {
    if (object.occlusionTest === true) {
      renderer?._occlusionObjects?.add(object); nativeOcclusionScene = true;
    } else if (renderer?._occlusionObjects?.has(object)) nativeOcclusionScene = true;
  }
  const objectHooks = object => object.onBeforeRender !==
    (object.isBatchedMesh === true ? three.BatchedMesh.prototype : three.Object3D.prototype).onBeforeRender ||
    object.onAfterRender !== three.Object3D.prototype.onAfterRender;
  // Object callbacks can change ordinary companions and the live override.
  // Keep one source-ordered owner even without authored nodes or comparators;
  // source projection and phase controls still select which hooks execute.
  const hookCandidates = activeObjects.filter(object => !excludedObjects.has(object) &&
      object !== backgroundMesh && object.isLineLoop !== true &&
      (object.isMesh || object.isSprite || object.isPoints || object.isLine));
  // A renderer that has never used the other owner cannot have an alias
  // there. Recheck the registry on each use as scene callbacks can add one.
  const sharesAttributes = (object, registry) => {
    const history = registry.get(renderer);
    return history !== undefined && attributeOwners(object).some(owner => history.has(owner));
  };
  const customKey = material => hasThreeCustomProgramCacheKey(three, material);
  const nativeHookScene = sceneHooks || !!customRenderObject || hookSceneHistory.get(renderer)?.has(root) === true ||
    hookCandidates.some(object => objectHooks(object) || someMaterial(object.material, customKey) ||
      sharesAttributes(object, hookAttributeHistory)) ||
    hasThreeCustomProgramCacheKey(three, overrideMaterial);
  if (nativeHookScene && hookCandidates.some(object => sharesAttributes(object, fixedAttributeHistory)))
    fail('HOOK', 'Object callbacks require native upload history; install them before the geometry attributes reach a fixed owner');
  if (nativeHookScene && renderer) {
    let scenes = hookSceneHistory.get(renderer);
    if (!scenes) hookSceneHistory.set(renderer, scenes = new WeakSet());
    // Removing hooks must not move retained attribute upload history back to
    // the fixed owner or recapture later CPU edits without needsUpdate.
    scenes.add(root);
    let attributes = hookAttributeHistory.get(renderer);
    if (!attributes) hookAttributeHistory.set(renderer, attributes = new WeakSet());
    // Shared attributes and objects moved to another root still belong to the
    // same renderer history even when the application removes their callbacks.
    for (const object of hookCandidates) for (const owner of attributeOwners(object)) attributes.add(owner);
  }
  const inspectGeometry = object => {
    const geometry = object.geometry;
    if (!(geometry instanceof three.BufferGeometry))
      fail('GEOMETRY', 'Native node meshes require source BufferGeometry');
    if (!nativeHookScene && (!nativeCompanionScene || !fixedAttributeHistory.has(renderer))) return geometry;
    const owners = new Set(Object.values(geometry.attributes).map(attribute => attribute.isInterleavedBufferAttribute ? attribute.data : attribute));
    if (geometry.index) owners.add(geometry.index);
    if (object.isInstancedMesh) {
      if (object.instanceMatrix) owners.add(object.instanceMatrix);
      if (object.instanceColor) owners.add(object.instanceColor);
    }
    for (const owner of owners) {
      // Earlier uncaptured fixed draws have a separate GPU-visible history.
      // Selecting a shared native owner cannot seed it from newer CPU bytes.
      if (nativeCompanionScene && fixedAttributeHistory.get(renderer)?.has(owner))
        fail('CHANGED', 'A mixed native scene requires captured attribute history from its first upload');
      // r186 Attributes/WebGPUAttributeUtils never reads onUploadCallback.
      // Preserve that inert property, including accessors, on the native route.
      if (nativeHookScene) {
        if (fixedAttributeHistory.get(renderer)?.has(owner))
          fail('HOOK', 'Object callbacks require native upload history; replacement attributes already reached a fixed owner');
        // Replacement geometry keeps the same owner when hooks are removed or
        // its attributes are subsequently shared with another scene.
        hookAttributeHistory.get(renderer)?.add(owner);
      }
    }
    return geometry;
  };
  // Clearing lightsNode does not evict this RenderObject. Keep the selected
  // draw on the node path until compile checks its material and scene keys.
  const selectedLighting = renderer?._nodeProgramSupport?.projectedLighting?.(lightingRoot, builderRenderContext);
  // Once queried, an object's callbacks may keep observing its last completed
  // result after the application disables queries. Retain that capture route.
  const nativeMaterial = (material, object) => customSort || nativeManyLightScene || nativeShadowScene || nativeMRTScene || nativeClippingScene || nativeDepthScene || nativePrecisionScene || nativeWideLineScene || nativeGeometryScene || nativeSampledTextureScene || nativeOcclusionScene || nativeHookScene
    ? material != null : selectedLighting?.(object, material) ||
      projectedMaps && projectedMaps(object, material) === false || nativeEnvironmentMaterial(material) ||
      nativeMaterialFeatures(material, ordinaryLighting && fixedSelection(object, material), object) ||
      nativeLightMaterial(material) || nativeContextMaterial(material) || nativeFogMaterial(material);
  // The enhanced canvas has its own previous-position streams. Only select
  // them for ordinary draws the fixed owner can admit from their first use.
  // Node features, callbacks and existing upload owners keep their precedence.
  // The fixed physical path shades clearcoat and authored IOR and specular.
  // Every other physical feature, and any value it rejects, stays native.
  const fixedPhysical = m => m.isMeshPhysicalMaterial !== true || !nativeMaterialFeatures(m) &&
    m.ior > 0 && m.specularIntensity >= 0 && m.clearcoat >= 0 && m.clearcoat <= 1;
  const visualMotion = (object, materials) => {
    if (!preferFixedVisualPipeline || !object.isMesh || object.isBatchedMesh || object.morphTexture ||
        materials.some(m => !m?.isMeshStandardMaterial || !fixedPhysical(m) || m.wireframe ||
          m.transparent || m.isNodeMaterial) ||
        attributeOwners(object).some(owner => bundles?.hasGeometryHistory?.(owner) ||
          owner.isStorageBufferAttribute || owner.isStorageInstancedBufferAttribute)) return false;
    try {
      if (object.isInstancedMesh) {
        if (object.isSkinnedMesh || Object.values(object.geometry.morphAttributes ?? {}).some(a => a?.length)) return false;
        inspectInstanceAttributes(object);
      } else inspectThreeDeformation(object, {three, sourceAttributeCallbacks: false});
      return true;
    } catch (error) {
      if (error instanceof ThreeDeformationError || error instanceof BufferGeometryGpuError) return false;
      throw error;
    }
  };
  const nativeDeformationProfile = object =>
    (!object.isSkinnedMesh || object.skeleton?.boneMatrices instanceof Float32Array) &&
    (object.geometry?.morphAttributes?.position?.length > 0 ||
      !Object.values(object.geometry?.morphAttributes ?? {}).some(targets => targets?.length));
  const normalMaterials = [];
  function collectNormal(material) {
    if (material?.allowOverride === true && overrideMaterial !== null) material = overrideMaterial;
    if (material?.isMeshNormalMaterial === true || material?.isMeshNormalNodeMaterial === true) normalMaterials.push(material);
  }
  if (renderer?.isWebGPURenderer === true) for (const object of hookCandidates) {
    const source = object.material;
    if (!Array.isArray(source)) collectNormal(source);
    else for (let i = 0, n = source.length; i < n; i++) if (i in source) collectNormal(source[i]);
  }
  // Normal colors contain a cached source color-space conversion even in the
  // default working space. Own their first graph, while preserving legacy
  // deformation companions that cannot join the native attribute owner.
  const nativeNormalScene = normalMaterials.length > 0 &&
    !normalMaterials.some(material => fixedMaterialHistory.get(renderer)?.has(material)) &&
    hookCandidates.every(object => nativeDeformationProfile(object) &&
      (!object.isInstancedMesh || object.instanceMatrix?.count > 0 &&
        (object.instanceColor == null || object.instanceColor.count > 0)) &&
      !sharesAttributes(object, fixedAttributeHistory));
  const nativeSelection = (object, effective) => bundleMembers.has(object) ||
    object.geometry?.isInstancedBufferGeometry === true || object.isBatchedMesh === true ||
    // An ordinary Mesh can repeat its vertices without an instance matrix.
    // Capture that count with the native draw, including a suppressed zero.
    object.isMesh && !object.isInstancedMesh && object.count !== undefined && object.count !== 1 ||
    nativeNormalScene && effective.some(material => material?.isMeshNormalMaterial === true || material?.isMeshNormalNodeMaterial === true) ||
    // Ordinary native-WebGPU instances need the source uniform/attribute
    // split from their first draw. A later node or callback must reuse those
    // uploaded generations, not initialize another owner from edited CPU data.
    // Empty-capacity meshes and attributes already held by a legacy fixed
    // owner retain that route; automatic selection cannot invent their history.
    object.isInstancedMesh === true && object.instanceMatrix?.count > 0 &&
      (object.instanceColor == null || object.instanceColor.count > 0) &&
      !visualMotion(object, effective) &&
      !sharesAttributes(object, fixedAttributeHistory) ||
    // Source skinning palettes and cached morph textures must also own their
    // first draw. Later node companions reuse their uploaded base attributes
    // and source pose updates instead of migrating a generated fixed stream.
    // Nonstandard palettes and morph channels outside the source node owner
    // keep their established deformation route.
    (object.isSkinnedMesh === true || object.geometry?.morphAttributes?.position?.length > 0) &&
      nativeDeformationProfile(object) &&
      !visualMotion(object, effective) &&
      !sharesAttributes(object, fixedAttributeHistory) ||
    // Mesh billboards and point materials need the source primitive builder.
    (object.isMesh === true || object.isSprite === true) && effective.some(material =>
      object.isMesh === true && (material?.isSpriteMaterial === true || material?.isSpriteNodeMaterial === true) ||
      material?.isPointsMaterial === true || material?.isPointsNodeMaterial === true) ||
    // Storage indices must keep the shared compute allocation, including for
    // ordinary materials without authored TSL slots. Native source byte indices
    // also treat 255 as a vertex, not a restart marker.
    object.geometry?.index?.isStorageBufferAttribute === true ||
    object.geometry?.index?.isStorageInstancedBufferAttribute === true ||
    object.geometry?.index?.array instanceof Uint8Array || object.geometry?.indirect != null ||
    // Public half wrappers need the source's promoted bytes and half vertex
    // formats even with ordinary materials. Select their native owner before
    // the first upload; an older fixed history cannot be reconstructed here.
    Object.values(object.geometry?.attributes ?? {}).some(attribute =>
      attribute instanceof three.Float16BufferAttribute && attribute.constructor === three.Float16BufferAttribute &&
      attribute.isFloat16BufferAttribute === true && attribute.normalized === false && [2, 4].includes(attribute.itemSize) &&
      [Uint16Array, Uint32Array].includes(attribute.array?.constructor)) &&
      !sharesAttributes(object, fixedAttributeHistory) ||
    (effective.length === 1 ? nativeMaterial(effective[0], object) : effective.some(material => nativeMaterial(material, object)));
  // Native node updates can change ordinary companions before or after their
  // source draw. Capture the whole list through the existing ordered owner;
  // taking fixed snapshots before/after all node callbacks would move effects.
  // The retained builder prepares shaders, while the new backend submits every
  // draw. Keep this owner when nodes are later removed from the same root.
  // Fixed normal shaders decode packed sRGB without a primary conversion.
  // Other working spaces need the source graph; keep that existing captured
  // owner after a switch back, including its shader and attribute histories.
  const nativeWorkingColorSpace = renderer?.isWebGPURenderer === true && renderer._shaderEncodedOutput !== true &&
    three.ColorManagement?.workingColorSpace !== undefined &&
    three.ColorManagement.workingColorSpace !== three.LinearSRGBColorSpace;
  let nativeCompanionScene = false, roomBackground = false;
  if (bundles && renderer && !shadowPass) {
    // When perspective Z rounds to -1, small differences in the order of
    // vertex transforms can decide depth ties. Keep r186's shader (including
    // ordinary depth) unless a legacy upload lacks a transferable history.
    nativeCompanionScene = nativeSceneHistory.get(renderer)?.has(renderRoot) === true || nativeWorkingColorSpace;
    if (!nativeCompanionScene && !nativeDepthScene && renderer.isWebGPURenderer &&
        !renderer._shaderEncodedOutput && !renderer.xr?.isPresenting &&
        Object.getPrototypeOf(camera) === three.PerspectiveCamera.prototype) {
      const elements = dataProperty(dataProperty(camera, 'projectionMatrix'), 'elements');
      const z = dataProperty(elements, 10);
      nativeCompanionScene = typeof z === 'number' && Math.fround(z) === -1 &&
        !hookCandidates.some(object => sharesAttributes(object, fixedAttributeHistory));
    }
    nativeCompanionScene ||= freshOrdinaryShadowScene(three, renderRoot, camera, renderer, activeObjects, maxNodes, preferFixedVisualPipeline);
    let native = bundleSelections.some(selection => selection.warm && selection.entry.draws.length > 0), fixed = false;
    // The renderer's own sharp panorama draws before the room. It has no
    // authored node update that can change a companion. Keep this one draw
    // native without moving otherwise fixed Studio materials off their
    // lighting path. Any other native participant still owns the full list.
    const independentSky = backgroundMesh && preferFixedVisualPipeline && selectRoomSky && lightingEnabled &&
      !nativeHookScene && !renderer.shadowMap?.enabled && !overrideMaterial && !environment && !environmentNode &&
      !environmentState?.backgroundNode && environmentState?.backgroundBlurriness === 0;
    // nativeSelection consumes its input synchronously. Only the accepted
    // bindings below need an independent slot array for each object.
    const preview = [null];
    let constantNormals;
    // r186 differentiates interpolated view positions for flat normals and
    // the signed lighting angle for the Toon ramp. Keep constant directional
    // ramps grouped. Check a shared stream once before its first upload.
    const needsSourceShader = (object, material) => {
      if (!material || material.visible === false) return false;
      if (directLights && (material.isMeshToonMaterial || material.isMeshToonNodeMaterial)) {
        if (varyingDirection) return true;
        const normal = dataProperty(object.geometry?.attributes, 'normal');
        if (!constantNormals?.has(normal)) {
          if (!bundles.hasConstantNormals?.(normal)) return true;
          (constantNormals ??= new Set()).add(normal);
        }
      }
      // A getter can throw or change state. Only the source key comparison
      // may observe it, after callbacks and only when this draw rekeys.
      return !fixedSelection(object, material) && (hasLitShaderGetter(three, material) ||
        Object.getOwnPropertyDescriptor(material, 'flatShading')?.value === true && litMaterial(material));
    };
    for (const object of activeObjects) {
      if (nativeCompanionScene) break;
      if (independentSky && object === backgroundMesh) continue;
      if (excludedObjects.has(object) || object.isLineLoop || !renderable(object) || !object.material) continue;
      const source = object.material;
      let effective = preview;
      if (Array.isArray(source)) effective = effectiveSlots(object, materialSlots(source));
      else preview[0] = effectiveMaterial(object, source);
      if (nativeSelection(object, effective)) {
        native = true;
        // Retain the ordered owner on the return to fill as well. The
        // original fixed program is retired by a successful handoff.
        if (fixedEdges?.get(object)) { nativeCompanionScene = true; break; }
      }
      else {
        if (ordinaryLighting && object.isMesh && !object.isSkinnedMesh && !object.isInstancedMesh &&
            !object.morphTargetInfluences && (effective.length === 1 ? needsSourceShader(object, effective[0])
              : effective.some(material => needsSourceShader(object, material))) && !sharesAttributes(object, fixedAttributeHistory)) {
          nativeCompanionScene = true;
          break;
        }
        // A range accessor can return different bounds for two uses of one
        // upload. Only ordered draw dispatch may invoke it, including when
        // installed after a fixed draw. Ordinary data fields stay fixed.
        if (renderer.isWebGPURenderer && !renderer._shaderEncodedOutput && root.isScene &&
            (observableRange(object.geometry) || Array.isArray(source) && observableGroups(object.geometry, maxNodes)) &&
            !sharesAttributes(object, fixedAttributeHistory)) {
          nativeCompanionScene = true;
          break;
        }
        fixed = true;
      }
      nativeCompanionScene = native && fixed;
    }
    if (independentSky && fixed && !native && !nativeCompanionScene) {
      roomBackground = selectRoomSky(environmentState.background);
      nativeCompanionScene = !roomBackground;
    }
  }
  // Source node callbacks and later application code can replace geometry or
  // edit membership before deferred preparation. Never traverse that newer tree.
  const sceneHierarchy = nativeCompanionScene || (nativeHookScene || nativeGeometryScene) && root.isScene === true ? hierarchy : null;
  if (sceneHierarchy && renderRoot.isScene === true) objects.add(renderRoot);
  // Keep the accepted view selection, before frustum culling and depth
  // sorting. A pan can change both without changing authored visibility.
  // Object IDs are nonnegative. Negative entries identify hidden material
  // slots of the preceding object, including multi-material meshes.
  let materialArrays, visualSelection = preferFixedVisualPipeline && uniforms ? [] : undefined;
  const cameraMask = visualSelection && dataProperty(camera.layers, 'mask');
  if (visualSelection && typeof cameraMask !== 'number') visualSelection = null;
  if (visualSelection) for (const light of projectedLights) visualSelection.push(light.id);
  for (const object of activeObjects) {
    if (!object.material) continue;
    // Preserve the source renderer's report-and-skip branch in the fixed
    // projection owner; a native material must not turn a loop into a strip.
    if (object.isLineLoop === true) continue;
    if (shadowPass) {
      // The retained source selector, rather than the ordinary fixed route,
      // owns every renderable in a shadow pass, including excluded noncasters.
      objects.add(object);
      if (object.castShadow !== true && !(object.receiveShadow && renderer.shadowMap.type === three.VSMShadowMap)) continue;
    }
    if (excludedObjects.has(object)) continue;
    const bundle = bundleMembers.get(object);
    const batch = object.isBatchedMesh === true;
    const selected = object.material, originals = materialSlots(selected);
    // Queued preparation must use the same numbered slots as projection,
    // including fixed companions that have no native binding of their own.
    if (Array.isArray(selected)) (materialArrays ??= new WeakMap()).set(object, originals);
    const mask = visualSelection && dataProperty(object.layers, 'mask');
    if (visualSelection && typeof mask !== 'number') visualSelection = null;
    if (visualSelection && object !== backgroundMesh && (mask & cameraMask)) {
      visualSelection.push(object.id);
      for (let i = 0; i < originals.length; i++) {
        // Do not invoke application getters during history inspection.
        const visible = originals[i] && dataProperty(originals[i], 'visible');
        if (originals[i] && visible === undefined) { visualSelection = null; break; }
        if (!visible) visualSelection.push(-1 - i);
      }
      if (visualSelection && visualSelection.length > maxNodes + maxDraws) visualSelection = null;
    }
    if (shadowPass && originals.some(original => original && original.allowOverride !== true))
      fail('SHADOW', 'Native shadow casters currently require the source shadow override material');
    const effective = effectiveSlots(object, originals);
    if (!(nativeCompanionScene && renderable(object)) && !nativeSelection(object, effective)) continue;
    // ColorManagement changes do not invalidate an existing source shader.
    // A prior fixed normal program has no retained source conversion graph to
    // promote. Disposal supplies the source reconstruction boundary instead.
    if (nativeWorkingColorSpace && effective.some(material =>
      (material?.isMeshNormalMaterial === true || material?.isMeshNormalNodeMaterial === true) &&
      fixedMaterialHistory.get(renderer)?.has(material)))
      fail('COLOR_SPACE_CACHE', 'Changing a fixed normal material to another working color space requires material.dispose()');
    for (const material of effective) nativeMaterialExtension(material);
    if (!shadowPass && effective !== originals) nativeOverrides = true;
    // A mesh's material groups share one geometry owner. Admit all its groups
    // through the source library conversion when any group needs native shading;
    // unsupported classes still fail the complete preflight below.
    const sprite = object instanceof three.Sprite && object.isSprite === true;
    const points = object instanceof three.Points && object.isPoints === true;
    const line = object instanceof three.Line && object.isLine === true;
    if (!(object instanceof three.Mesh || sprite || points || line) || object.intersectsFrustum !==
        (sprite ? three.Sprite.prototype : points ? three.Points.prototype : line ? three.Line.prototype :
          object.isSkinnedMesh ? three.SkinnedMesh.prototype : three.Mesh.prototype).intersectsFrustum)
      fail('OBJECT', 'Native node scenes require source meshes, sprites, points or lines with their source frustum implementation');
    if (sprite && Array.isArray(selected))
      fail('MATERIAL', 'Source sprites require one material');
    if (batch) inspectThreeNativeBatch(three, object, fail);
    if (typeof object.onBeforeRender !== 'function' || typeof object.onAfterRender !== 'function')
      fail('HOOK', 'Native object render callbacks must be callable');
    if (objectHooks(object)) hookedObjects.add(object);
    const geometry = inspectGeometry(object);
    // Color side selection happens at projection. Two groups can observe
    // different transmission values even when they share this binding.
    const byMaterial = originals.length === 1 ? null : new Map();
    const firstBinding = bindings.length;
    let single;
    if (shadowPass) {
      for (const original of originals) if (original && !byMaterial?.has(original)) {
        const variants = [];
        withThreeShadowMaterial(three, renderer, overrideMaterial, original, material => {
          const sides = material.transparent && material.side === three.DoubleSide && !material.forceSinglePass
            ? [three.BackSide, three.FrontSide] : [material.side];
          for (const side of sides) {
            if (bindings.length >= maxDraws) fail('LIMIT', 'Native scene program binding capacity exceeded');
            const binding = {object, geometry, material, original, shadowSide: side,
              passId: sides.length > 1 && side === three.BackSide ? 'backSide' : null, nodeProgram: null, raster: null};
            variants.push(binding); bindings.push(binding);
          }
        });
        if (byMaterial) byMaterial.set(original, variants);
        else single = variants;
      }
    } else for (const material of effective) if (material && !byMaterial?.has(material)) {
        if (bindings.length >= maxDraws) fail('LIMIT', 'Native scene program binding capacity exceeded');
        const binding = {object, geometry, material, nodeProgram: null, raster: null, passId: null};
        bindings.push(binding);
        const variants = [binding];
        if (byMaterial) byMaterial.set(material, variants);
        else single = variants;
      }
    if (bundle) for (let i = firstBinding; i < bindings.length; i++) {
      const binding = bindings[i];
      binding.bundle = bundle.group;
      binding.bundleToken = bundles.token(bundle.entry, object, binding.material, binding.passId);
    }
    pairs.set(object, {originals, effective, byMaterial, single, array: Array.isArray(selected), geometry});
    objects.add(object);
  }
  for (const selection of bundleSelections) if (selection.warm && uniforms)
    for (const draw of selection.entry.draws) {
      bindings.push(draw.binding); compiledBindings.add(draw.binding);
      objects.add(draw.object); bundleObjects.add(draw.object);
    }
  const assertFixedHistory = owners => {
    if (owners.some(owner => bundles?.hasGeometryHistory?.(owner)))
      fail('CHANGED', 'Captured attribute history cannot return to a separate fixed upload owner');
  };
  const rememberFixedAttributes = (selectedPhases = null, captured = null, inspect = false) => {
    const selected = (material, object) => {
      if (!material) return false;
      // A single-material capture already contains the list decision,
      // including a null entry for an excluded draw.
      if (captured?.has(object) && object.material === material) return captured.get(object) !== null;
      const phase = transparent(material) ? 'transparent' : 'opaque';
      return (selectedPhases ? selectedPhases[phase] : listEnabled(phase)) ||
        renderer?.shadowMap?.enabled === true && object.castShadow;
    };
    if (!renderer || nativeHookScene) return;
    // Legacy preparation uploads off-layer and invisible materials too; source
    // visibility and disabled phases still exclude their complete subtrees/work.
    const fixed = activeObjects.filter(object => !excludedObjects.has(object) && !objects.has(object) &&
        object.isLineLoop !== true && (object.isMesh || object.isSprite || object.isPoints || object.isLine) &&
        someMaterial(object.material, material => selected(material, object)));
    if (inspect) { for (const object of fixed) if (!captured?.has(object)) assertFixedHistory(attributeOwners(object)); return; }
    if (!fixed.length) return;
    let attributes = fixedAttributeHistory.get(renderer);
    if (!attributes) fixedAttributeHistory.set(renderer, attributes = new WeakSet());
    let materials = fixedMaterialHistory.get(renderer);
    if (!materials) fixedMaterialHistory.set(renderer, materials = new WeakMap());
    for (const object of fixed) {
      if (!captured?.has(object)) for (const owner of attributeOwners(object)) attributes.add(owner);
      for (const original of materialSlots(object.material)) {
        const material = original?.allowOverride === true && overrideMaterial !== null ? overrideMaterial : original;
        if (!(material instanceof three.Material) || !selected(material, object)) continue;
        if (!materials.has(material)) {
          materials.set(material, null);
          const dispose = () => { materials.delete(material); material.removeEventListener('dispose', dispose); };
          material.addEventListener('dispose', dispose);
        }
        if (ordinaryLighting && captured?.get(object) && object.material === material &&
            (supportsEnvironment(material) || material.isMeshToonMaterial || material.isMeshToonNodeMaterial)) {
          let roots = materials.get(material);
          if (!roots) materials.set(material, roots = new WeakMap());
          let contexts = roots.get(lightingRoot);
          if (!contexts) roots.set(lightingRoot, contexts = new Map());
          let draws = contexts.get(builderRenderContext);
          if (!draws) contexts.set(builderRenderContext, draws = new WeakMap());
          let draw = draws.get(object);
          if (!draw) draws.set(object, draw = {});
          draw.version = material.version;
          draw.inactiveMaps = captured.get(object).inactiveMaps;
          draw.receiveShadow = object.receiveShadow;
          draw.context = fixedLightingContext();
        }
      }
    }
  };
  // Like hierarchy and visibility, bound this metadata by scene limits.
  // It must not consume the upload budget of another queued draw. Append
  // the pass flags only after the source has selected both render lists.
  const finishVisualSelection = () => {
    if (!visualSelection) return visualSelection;
    if (visualSelection.length > maxNodes + maxDraws) return null;
    visualSelection.push((phases.opaque ? 1 : 0) | (phases.transparent ? 2 : 0));
    return Object.freeze(visualSelection);
  };
  const captureFixedGeometry = () => {
    const fixedGeometries = new Map(), bundleGeometries = [], captured = new Map();
    let bytes = 0;
    // Fixed shadows project a separate caster list, including geometry outside
    // this camera. Keep that complete pass on its existing guarded owner.
    // A PMREM solid background is an isolated mesh without a shadow pass.
    // Keep its source material selection even when the main view casts shadows.
    const backgroundOnly = pmremBackground && !projectedLights.size && activeObjects.length === 1;
    if (!bundles || !renderer || renderer.shadowMap?.enabled === true && !backgroundOnly) {
      rememberFixedAttributes(phases, null, true);
      return {fixedGeometries, bundleGeometries, fixedScene: null, bytes};
    }
    const projection = new three.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    const frustum = camera.isArrayCamera ? new three.FrustumArray().setFromArrayCamera(camera) :
      new three.Frustum().setFromProjectionMatrix(projection, camera.coordinateSystem, camera.reversedDepth);
    const selected = material => material?.visible && phases[transparent(material) ? 'transparent' : 'opaque'];
    let compilationCount = 0;
    const countMaterial = original => {
      const material = original.allowOverride && overrideMaterial !== null ? overrideMaterial : original;
      compilationCount += material.transparent && material.side === three.DoubleSide && !material.forceSinglePass ? 2 : 1;
    };
    const center = new three.Vector4();
    let unsupported = fixedAttributeHistory.get(renderer);
    if (!unsupported) fixedAttributeHistory.set(renderer, unsupported = new WeakSet());
    const pending = new Set(), blockedOwner = owner => unsupported.has(owner) || pending.has(owner);
    const candidates = [];
    let roomPanels;
    for (const object of activeObjects) {
      if (objects.has(object) || excludedObjects.has(object) || object.isLineLoop ||
          !(object.isMesh || object.isSprite || object.isPoints || object.isLine)) continue;
      // Preserve source list selection without reading inactive geometry. A
      // null entry also prevents later preparation from uploading a culled mesh.
      if (!object.layers.test(camera.layers)) {
        fixedGeometries.set(object, null); continue;
      }
      const material = object.material;
      if (!Array.isArray(material) && !selected(material)) {
        fixedGeometries.set(object, null); continue;
      }
      if (object.frustumCulled && !object.intersectsFrustum(frustum)) {
        // Keep lighting-only panels separate from fixed geometry. They
        // have no camera draw, upload acknowledgement or render callbacks.
        if (selectRoomPanel?.(object)) {
          const m = object.material;
          const material = {id: m.id, version: m.version, color: m.color.clone(), emissive: m.emissive?.clone(),
            isMeshBasicMaterial: m.isMeshBasicMaterial, isMeshStandardMaterial: m.isMeshStandardMaterial,
            isMeshLambertMaterial: m.isMeshLambertMaterial, isMeshPhongMaterial: m.isMeshPhongMaterial,
            colorWrite: m.colorWrite, map: m.map, emissiveMap: m.emissiveMap, name: m.name, ior: m.ior,
            ...(m.isMeshBasicMaterial && {vertexColors: m.vertexColors, alphaHash: m.alphaHash,
              alphaMap: m.alphaMap, aoMap: m.aoMap, lightMap: m.lightMap, envMap: m.envMap}),
            emissiveIntensity: m.emissiveIntensity, side: m.side, visible: m.visible, metalness: m.metalness,
            roughness: m.roughness, transmission: m.transmission, opacity: m.opacity, transparent: m.transparent};
          (roomPanels ??= new Map()).set(object, {isMesh: true, id: object.id, name: object.name, isWater: object.isWater,
            material, geometry: object.geometry, matrixWorld: object.matrixWorld.clone()});
        }
        fixedGeometries.set(object, null); continue;
      }
      const source = object.geometry;
      // Groups belong to the projected object, even when multiple objects
      // share the same upload. A single material never consults this list.
      let groups = NO_RESOURCES, bounded = true;
      if (Array.isArray(material)) {
        const list = source.groups;
        // A group may reference a hidden or absent slot. The draw budget
        // applies to selected draws, not to the number of source slots.
        bounded = Array.isArray(list) && list.length <= maxNodes;
        if (bounded) {
          const visible = [];
          for (let i = 0, n = list.length; i < n; i++) {
            const group = list[i], materialIndex = group.materialIndex, original = material[materialIndex];
            if (!selected(original)) continue;
            if (!uniforms) countMaterial(original);
            visible.push(Object.freeze({start: group.start, count: group.count, materialIndex}));
          }
          if (!visible.length) { fixedGeometries.set(object, null); continue; }
          groups = Object.freeze(visible);
        }
      } else if (!uniforms) countMaterial(material);
      const owners = attributeOwners(object);
      const eligible = bounded && source instanceof three.BufferGeometry &&
        !object.isInstancedMesh && !object.isSkinnedMesh && !source.isInstancedBufferGeometry &&
        !Object.values(source.morphAttributes ?? {}).some(attributes => attributes.length);
      // Keep projection depth with this accepted geometry; later bounds edits
      // must not reorder a fixed draw while its pipeline is being prepared.
      const z = eligible && sortObjects ? sortDepth(object, source, center, projection) : 0;
      candidates.push({object, source, groups, owners, eligible, z: camera.reversedDepth === true ? -z : z});
      if (!eligible) for (const owner of owners) pending.add(owner);
    }
    // An unsupported fixed geometry can share owners with an otherwise rigid
    // draw. Close that set before taking any snapshots, including transitive
    // sharing, so no source history is seeded from already-stale live CPU bytes.
    const aliases = new Map(), blocked = [];
    for (const candidate of candidates) if (candidate.eligible) {
      if (candidate.owners.some(blockedOwner)) blocked.push(candidate);
      for (const owner of candidate.owners) {
        let users = aliases.get(owner);
        if (!users) aliases.set(owner, users = []);
        users.push(candidate);
      }
    }
    while (blocked.length) {
      const candidate = blocked.pop();
      if (!candidate.eligible) continue;
      candidate.eligible = false;
      for (const owner of candidate.owners) if (!blockedOwner(owner)) {
        pending.add(owner); blocked.push(...(aliases.get(owner) ?? []));
      }
    }
    for (const candidate of candidates) if (!candidate.eligible) assertFixedHistory(candidate.owners);
    for (const owner of pending) unsupported.add(owner);
    const charge = size => {
      bytes += size;
      if (bytes > maxUniformBytes) fail('LIMIT', 'Fixed scene exceeds the pending capture byte budget');
    };
    const matrix = source => {
      charge(16 * 8);
      const value = source.clone(); Object.freeze(value.elements); return Object.freeze(value);
    };
    // Keep the selected mesh vertex input with the accepted geometry, even
    // if a later draw changes the same material before submission.
    const selectInputs = fixedLighting && sourceLighting && !customLighting && !bindings.length &&
      !nativeLights.size && !sceneFogNode && typeof getPrograms === 'function';
    const effective = original => original?.allowOverride && overrideMaterial !== null ? overrideMaterial : original;
    const folded = preferFixedVisualPipeline && foldFlatAmbient && [...projectedLights].some(light => light.isAmbientLight);
    const lit = material => material.isMeshPhongMaterial || material.isMeshLambertMaterial || material.isMeshToonMaterial ||
      material.isMeshPhongNodeMaterial || material.isMeshLambertNodeMaterial || material.isMeshToonNodeMaterial;
    function inputsFor(draw, source) {
      if (!draw) return;
      const {attributes, vertexColors} = draw.program;
      // Mapped materials still need the fixed texture adapter's UV and
      // tangent selection. It must not advance an inactive color stream.
      return attributes ?? fixedGeometryInputs(source.attributes).filter(input => input.name !== 'color' || vertexColors);
    }
    let inputContext, backContext;
    function selectDraw(material, object) {
      if (!material || !(supportsEnvironment(material) || material.isMeshToonMaterial || material.isMeshToonNodeMaterial ||
          material.isMeshMatcapMaterial || material.isMeshMatcapNodeMaterial ||
          object.isLine && material.isLineBasicMaterial && !material.isLineDashedMaterial ||
          object.isPoints && material.isPointsMaterial)) return;
      if (!inputContext) {
        const lights = [...projectedLights], sourceLightsNode = sceneLightsNode(lightManager, lightingRoot);
        if (uniforms) lightManager.beginRender(lightingRoot);
        inputContext = {scene: lightingRoot, camera, lights, sourceLightsNode, sourceRenderContext,
          fixedFog: dataProperty(lightingRoot, 'fog'), compilation: !uniforms};
        sourceLightsNode.setLights(lights);
      }
      const programs = getPrograms();
      if (!material.transparent || material.side !== three.DoubleSide || material.forceSinglePass)
        return programs.fixedVertexProgram(material, object, inputContext);
      // r186 selects two builder keys with different sides and pass IDs.
      // The back draw owns first use. Both select the same vertex inputs.
      if (!Object.getOwnPropertyDescriptor(material, 'side')?.writable) return;
      try {
        material.side = three.BackSide;
        const back = programs.fixedVertexProgram(material, object,
          backContext ??= {...inputContext, passId: 'backSide', scope: null});
        material.side = three.FrontSide;
        programs.fixedVertexProgram(material, object, inputContext);
        return back;
      } finally {
        material.side = three.DoubleSide;
      }
    }
    try {
      if (roomPanels) charge(roomPanels.size * 48 * 8);
      for (const {object, source, groups, eligible, z} of candidates) {
        if (!eligible) continue;
        let fixedDraw, inputs, groupPrograms;
        const material = selectInputs && !object.isSprite && dataProperty(object, 'material');
        if (Array.isArray(material)) {
          // All groups share a geometry snapshot. Only the projected groups
          // contribute streams, and each keeps its own cached shader choice.
          const attributes = new Map();
          groupPrograms = new Map();
          for (const group of groups) {
            const original = material[group.materialIndex];
            const m = effective(original);
            if (groupPrograms.has(m)) continue;
            const draw = selectDraw(m, object);
            if (!draw) { groupPrograms = fixedDraw = undefined; break; }
            fixedDraw ??= draw;
            groupPrograms.set(m, draw.program);
            for (const input of inputsFor(draw, source)) attributes.set(input.name, input);
          }
          if (groupPrograms) inputs = [...attributes.values()];
        } else if (material) {
          fixedDraw = selectDraw(effective(material), object);
          inputs = inputsFor(fixedDraw, source);
        }
        // Studio can turn flat ambient light into a directional environment.
        // Its normal is not necessarily a source shader input.
        const ambientNormal = !!(folded && inputs && source.attributes.normal &&
          !inputs.some(input => input.name === 'normal') &&
          (groupPrograms ? [...groupPrograms.keys()].some(lit) : lit(effective(material))));
        const inactiveMaps = ordinaryLighting && !groupPrograms ? fixedDraw?.inactiveMaps : null;
        const liveRange = uniforms && inactiveMaps && object.isMesh && fixedEdges?.has(object);
        const range = liveRange && source.drawRange;
        let view = captured.get(source);
        if (!view || view.inputs !== inputs || view.ambientNormal !== ambientNormal) {
          // Start in the existing renderer-wide raw attribute owner. Native
          // callbacks added later therefore see the same uploaded generations,
          // including when this fixed draw is still waiting for its pipeline.
          // A custom attribute belongs to the shader that first requests it.
          // Capturing it here would acknowledge edits before that first use.
          const lease = bundles.captureGeometry(source, null, renderId, inputs ?? fixedGeometryInputs(source.attributes), null, null, fixedDraw, ambientNormal);
          bundleGeometries.push(lease); charge(lease.takeUploadedBytes());
          view = Object.freeze({source, geometry: lease.geometry, inputs, ambientNormal});
          captured.set(source, view);
        }
        if (uniforms && fixedDraw && !fixedDraw.program.observer.hasNode) {
          const {observer} = fixedDraw.program;
          const prior = observer.getGeometryData(source).drawRange, current = view.geometry.drawRange;
          if (inactiveMaps || prior.start !== current.start || prior.count !== current.count) {
            // An unchanged world matrix lets the source observer compare
            // public uniform properties once per render. A moving object
            // takes its earlier exit before those getters can run.
            const renderObject = fixedDraw.renderObject ?? {object, geometry: source, material: fixedDraw.material,
              scene: lightingRoot, lightsNode: inputContext.sourceLightsNode, context: sourceRenderContext, bundle: null};
            if (inactiveMaps) {
              fixedDraw.renderObject = renderObject;
              renderObject.geometry = source;
            } else observer.firstInitialization(renderObject);
            const refresh = observer.needsRefresh(renderObject, {renderer, renderId});
            if (liveRange && refresh === three.RenderObjectRefreshType.FULL && material.wireframe === true)
              fail('CHANGED', 'Fixed primitive topology changed after geometry upload');
            // An active cutoff is a MaterialReferenceNode uniform. Read it
            // on the public receiver at the same refresh as the fixed draw.
            if (inactiveMaps && fixedDraw.program.alphaTest !== 0 && refresh === three.RenderObjectRefreshType.FULL)
              fixedDraw.alphaTest = material.alphaTest;
          }
          fixedDraw.observedGeometry = source;
          if (liveRange && fixedDraw.pipelineVersion !== material.version && material.wireframe === true)
            fail('CHANGED', 'Fixed pipeline no longer matches the selected fill index');
          fixedDraw.pipelineVersion = fixedDraw.pipelineVersion === undefined ? null : material.version;
        }
        if (liveRange) {
          // A fixed draw owns a fill index. getDrawParameters selects that
          // index and then the range multiplier independently. A getter can
          // narrow one use of a shared upload without changing its bytes.
          if (material.wireframe === true)
            fail('CHANGED', 'Fixed draw switched to an edge index after geometry upload');
          if ((object.count ?? 1) > 0) {
            const factor = material.wireframe === true ? 2 : 1;
            const start = range.start * factor, count = range.count * factor;
            const geometry = view.geometry;
            if (geometry.drawRange.start !== start || geometry.drawRange.count !== count)
              view = {...view, geometry: Object.freeze({...geometry, drawRange: Object.freeze({start, count})})};
            if (start <= (geometry.index?.count ?? geometry.vertexCount) && material.wireframe === true)
              fail('CHANGED', 'Fixed index binding changed after selecting draw bounds');
          }
          // The binding can edit the range again for a following mesh.
          // Reuse the upload generation, not this draw's range snapshot.
          captured.delete(source);
        }
        // Geometry history and shader ownership stay fixed. The accepted world
        // matrix must nevertheless precede any later render or application edit.
        const state = Object.assign(Object.create(object), {matrixWorld: matrix(object.matrixWorld)});
        if (object.isSprite) {
          charge(3 * 8); state.center = object.center.clone(); state.count = object.count;
          Object.freeze(state.center);
        }
        fixedGeometries.set(object, Object.freeze({...view, groups, z, groupPrograms, inactiveMaps, alphaTest: fixedDraw?.alphaTest,
          vertexProgram: groupPrograms ? undefined : fixedDraw?.program, object: Object.freeze(state)}));
      }
      // A complete ordinary fixed scene can also retain list membership and
      // standard light values without taking over native, shadow or deformed
      // owners. Source objects remain the public and cache identities.
      let fixedScene = null;
      // Every excluded subtree is also in objects to suppress live traversal.
      // Only an additional active owner can make the fixed list incomplete.
      if ((objects.size === excludedObjects.size || roomBackground) && candidates.every(candidate => candidate.eligible)) {
        const states = new Map(), lights = new Map();
        for (const object of hierarchy.keys()) {
          if (excludedObjects.has(object)) continue;
          charge(2 * 8);
          states.set(object, Object.freeze({layers: object.layers.mask, renderOrder: object.renderOrder}));
          if (!candidates.length || !object.isLight || nativeLights.has(object) ||
              !visibility.get(object) || !object.layers.test(camera.layers)) continue;
          charge(12 * 8);
          const light = Object.assign(Object.create(object), {matrixWorld: matrix(object.matrixWorld),
            color: Object.freeze(object.color.clone()), intensity: object.intensity,
            castShadow: object.castShadow, map: object.map, distance: object.distance, decay: object.decay,
            angle: object.angle, penumbra: object.penumbra,
            ...(object.groundColor ? {groundColor: Object.freeze(object.groundColor.clone())} : {}),
            ...(object.target ? {target: Object.freeze({matrixWorld: matrix(object.target.matrixWorld)})} : {})});
          lights.set(object, Object.freeze(light));
        }
        fixedScene = Object.freeze({hierarchy, states, lights});
      }
      // Only a complete fixed list owns all counts here. Other passes have
      // native hooks, shadow projections or retained submission accounting.
      const fixedDrawsCounted = !!(uniforms && info && fixedScene && !bindings.length && !renderer._shaderEncodedOutput);
      if (fixedDrawsCounted) {
        const record = (object, geometry, original, group = null) => {
          const material = original.allowOverride && overrideMaterial !== null ? overrideMaterial : original;
          const range = geometry.drawRange, extent = geometry.index?.count ?? geometry.vertexCount;
          const first = Math.max(0, range.start, group?.start ?? 0);
          const last = Math.min(extent, range.start + range.count, group ? group.start + group.count : Infinity);
          // RenderObject.getDrawParameters skips disjoint ranges. A range
          // touching a boundary still encodes a draw with zero vertices.
          const count = (last - first) * (object.isMesh && !fixedEdges?.has(object) && material.wireframe ? 2 : 1);
          const instances = Math.max(0, object.count ?? 1);
          if (count < 0 || !Number.isFinite(count) || !instances) return;
          const sides = material.transparent && material.side === three.DoubleSide && !material.forceSinglePass ? 2 : 1;
          const views = camera.isArrayCamera && camera.cameras.length
            ? camera.cameras.reduce((n, child) => n + Number(object.layers.test(child.layers)), 0) : 1;
          for (let i = 0; i < views * sides; i++) info.update(object, count, instances);
        };
        for (const [object, view] of fixedGeometries) if (view) {
          const material = object.material;
          if (Array.isArray(material)) {
            for (const group of view.groups) record(object, view.geometry, material[group.materialIndex], group);
          } else record(object, view.geometry, material);
        }
      }
      return {fixedGeometries, roomPanels, bundleGeometries: Object.freeze(bundleGeometries), fixedScene, fixedDrawsCounted, compilationCount, bytes};
    } catch (error) {
      for (const lease of bundleGeometries) lease.release();
      throw error;
    } finally {
      if (uniforms && inputContext) lightManager.finishRender(lightingRoot);
    }
  };
  // Mixed companions and geometry compute need late per-draw construction:
  // earlier setup/dispatch can add or pad attributes used by the next source key.
  const nativeHooks = hookedObjects.size > 0,
    nativeLifecycle = nativeHooks || nativeOverrides || !!customRenderObject ||
      (nativeCompanionScene || nativeHookScene || nativeGeometryScene || contextHooks && bundles) && root.isScene === true;
  const lifecycleDraw = draw => nativeLifecycle && (!draw.background || customRenderObject);
  // Source public compilation constructs each observable graph only after the
  // preceding object's update/pipeline/after sequence has completed.
  let deferredCompilation = !uniforms && (nativeLifecycle || bindings.some(binding => binding.material.geometryNode != null ||
    nativeMaterialExtension(binding.material)));
  if (nativeLifecycle && (root.isScene !== true || !bundles))
    fail('HOOK', 'Native object callbacks and overrides require a source Scene and its immutable geometry owner');
  if (!bindings.length) {
    if (!objects.size && !nativeLights.size && !shadowPass && !lodCaptured && !sceneEnvironmentNode && !sceneFogNode && renderLists === null && (!uniforms || onBeginRender === null)) {
      rememberFixedAttributes(); return null;
    }
    phases.opaque = listEnabled('opaque'); phases.transparent = listEnabled('transparent'); phases.output = phases.opaque;
    // The facade marks every captured pass as having updated source matrices,
    // including an empty pass. Hidden skins still participate in CPU animation.
    updateMatrices();
    if (!sourceMatricesUpdated) updateThreeCameraProjection(three, renderer, camera);
    if (uniforms) onBeginRender?.();
    // An exclusion-only capture still owns its source visibility. In particular,
    // a later visible=true cannot send an accepted hidden mesh to the fixed path.
    if (uniforms) for (const selection of bundleSelections) if (!selection.warm) bundles.commit(selection, []);
    const fixed = captureFixedGeometry();
    rememberFixedAttributes(phases, fixed.fixedGeometries);
    // A first native graph cannot reconstruct a fixed draw's cached source
    // shader under an unversioned precision toggle. Require the actual source
    // reconstruction boundary before changing this owner.
    if (renderer?.contextNode && [...fixed.fixedGeometries.values()].some(value => value !== null)) {
      let scenes = fixedPrecisionContexts.get(renderer);
      if (!scenes) fixedPrecisionContexts.set(renderer, scenes = new WeakMap());
      scenes.set(renderRoot, {context: renderer.contextNode, version: renderer.contextNode.version});
    }
    return Object.freeze({objects, materialArrays, excludedObjects, visibility, nativeLights, bundleObjects, sceneHierarchy, capturedHierarchy: hierarchy, sortObjects, sceneEnvironmentNode, sceneFogNode, phases: Object.freeze(phases), bindings: Object.freeze([]), draws: Object.freeze([]),
      ...fixed, visualSelection: finishVisualSelection(), background: false, prepareAttributes() {}, installAttributes() {},
      textureOwner: null, textureUses: Object.freeze([]), storageOwner: null, storageUses: Object.freeze([])});
  }
  if (!roomBackground) rememberFixedAttributes(null, null, true);
  inspectThreeNativeCamera(three, camera);
  if (typeof getPrograms !== 'function' || typeof raster !== 'function' || !renderer?._nodes?.nodeFrame)
    fail('SOURCE', 'Native scene capture needs its source compiler, renderer NodeFrame and raster adapter');
  if (renderer.xr?.isPresenting) fail('CAMERA', 'Native node scenes do not yet capture XR camera views');
  // Source construction can render nested preparation passes (PMREM does so).
  // Preserve this logical render's clock before any builder advances info.calls.
  const frame = renderer._nodes.nodeFrame;
  const frameStamp = {frameId: frame.frameId, time: frame.time, deltaTime: frame.deltaTime,
    renderId};
  let programs = null;
  const context = {scene: root, selectedFogNode, selectedEnvironmentNode: environmentNode, camera, nativeAuthoredScene, nativeShadowScene, fixedEdges,
    lights: Object.freeze([]), colorAttachmentCount: destination?.textures.length ?? 1,
    sampledFromFixed: fixedLighting ? sampledTextureMaterialHistory.get(renderer) : undefined,
    studioMesh: fixedLighting && preferFixedVisualPipeline && nativeSampledTextureScene ? supportsEnvironment : null,
    // A null input keeps ordinary PBR construction through a later envMap
    // assignment. Authored lights, shadows and environments own their setup.
    lightingEnabled, scenePMREM: environmentNode ? undefined :
      environment ?? (ordinaryLighting && !nativeAuthoredScene && !nativeShadowScene ? null : undefined),
    compilation: !uniforms, sourceRenderContext: builderRenderContext};
  const selectBuilderEnvironment = () => {
    context.sceneEnvironment = {environment: root.environment, environmentNode: selectNode()};
  };
  const withBinding = (binding, run) => {
    const previous = context.clippingContext, previousPass = context.passId, previousSide = binding.material.side;
    const previousEnvironment = context.sceneEnvironment;
    const previousLights = context.lights, previousSidePass = context.sidePass;
    context.clippingContext = binding.clippingContext ?? null;
    context.passId = binding.passId;
    context.sidePass = binding.colorSide !== undefined;
    if (binding.lights) context.lights = binding.lights;
    try {
      // compileAsync queues material references, not side snapshots. Source
      // construction and node updates run after renderObject has restored the
      // original side; only actual draws observe its temporary side selection.
      if (uniforms && binding.colorSide !== undefined) binding.material.side = binding.colorSide;
      return shadowPass ? withThreeShadowMaterial(three, renderer, binding.material, binding.original, material => {
        material.side = binding.shadowSide; return run();
      }) : run();
    } finally {
      if (uniforms && binding.colorSide !== undefined) binding.material.side = previousSide;
      context.clippingContext = previous; context.passId = previousPass;
      context.sceneEnvironment = previousEnvironment;
      context.lights = previousLights; context.sidePass = previousSidePass;
    }
  };
  updateMatrices();
  if (backgroundMesh?.matrixWorldAutoUpdate === true) backgroundMesh.updateMatrixWorld();
  if (!sourceMatricesUpdated) updateThreeCameraProjection(three, renderer, camera);
  const clippingCamera = clippingView ? Object.assign(Object.create(camera), {matrixWorldInverse: clippingView}) : camera;
  const clippingContexts = nativeClippingScene || customRenderObject ? captureThreeNodeClipping(three, {root: renderRoot, camera: clippingCamera, hierarchy, visibility,
    shadowPass: !!shadowPass, maxPlanes: maxNodes, backgroundMesh, contextOwner: renderer,
    renderContext: builderRenderContext, fail}) : null;
  for (const binding of bindings) if (binding.nodeProgram === null)
    binding.clippingContext = clippingContexts?.get(binding.object) ?? null;
  const opaque = [], translucent = [], lights = [], preparationBindings = [];
  let backgroundDraw;
  let fixedDrawCandidates = false, expandedDraws = 0;
  {
    const projection = new three.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    const frustum = camera.isArrayCamera ? new three.FrustumArray().setFromArrayCamera(camera) :
      new three.Frustum().setFromProjectionMatrix(projection, camera.coordinateSystem, camera.reversedDepth);
    const center = new three.Vector4();
    // The background is appended separately, so projection starts at the scene root.
    const visible = [{children: roots, index: roots.length - 1, groupOrder: 0}];
    let splitColors;
    const append = (object, state, index, group, groupOrder, z, background = false) => {
      const original = state.originals[index], material = state.effective[index];
      if (!original?.visible || !material) return;
      // RenderList.push short-circuits for alpha transparency, then checks
      // needsDoublePass only for items entering the transparent list.
      const alpha = original.transparent === true, transmission = original.transmission;
      const translucentItem = alpha || transmissive(original, transmission) || !!(original.backdropNode && original.backdropNode.isNode);
      const transmissionDoublePass = translucentItem && transmissive(original, alpha ? transmission : original.transmission) &&
        original.side === three.DoubleSide && original.forceSinglePass === false;
      const selection = bundleMembers.get(object);
      let variants = state.single ?? state.byMaterial.get(shadowPass ? original : material);
      // Renderer.renderObject selects ordinary transparent sides after
      // onBeforeRender. Only transmission splits the projected list itself.
      const dispatchesSides = nativeLifecycle && (!background || customRenderObject) || object.isBatchedMesh;
      if (!shadowPass && (transmissionDoublePass || !dispatchesSides &&
          alpha && original.side === three.DoubleSide && original.forceSinglePass === false)) {
        const base = variants[0];
        variants = splitColors?.get(base);
        if (!variants) {
          if (bindings.length >= maxDraws) fail('LIMIT', 'Native scene program binding capacity exceeded');
          const back = {...base, colorSide: three.BackSide, passId: 'backSide'};
          if (selection) back.bundleToken = bundles.token(selection.entry, object, material, back.passId);
          bindings.push(back);
          variants = [back, {...base, colorSide: three.FrontSide}];
          (splitColors ??= new Map()).set(base, variants);
        }
      }
      const binding = variants[0];
      expandedDraws += variants.length;
      if (expandedDraws > maxDraws) fail('LIMIT', 'Native source draw list exceeds its capacity');
      const {geometry} = state;
      const listMaterial = Object.freeze({id: original.id, transparent: translucentItem, transmission: transmission ?? 0});
      const packet = {binding, object, geometry, material, listMaterial,
        group: null, groupOrder, z: camera.reversedDepth === true ? -z : z, renderOrder: object.renderOrder,
        first: 0, count: 0, frontFaceCW: object.isMesh === true && object.matrixWorld.determinant() < 0,
        nodeRangeCaptured: true, nodeUniforms: null, background, sourceMaterial: original, sourceGroup: group,
        transmissionDoublePass,
        ...(shadowPass ? {shadowBindings: variants} : {colorBindings: variants})};
      if (group) packet.materialIndex = index;
      if (selection) {
        packet.nodeBundle = true; packet.bundleSelection = selection; packet.bundleScene = root;
        (listMaterial.transparent ? selection.transparent : selection.opaque).push(packet);
      } else {
        packet.nodeDirect = !implicitBundles;
        if (background) backgroundDraw = packet;
        else (listMaterial.transparent ? translucent : opaque).push(packet);
      }
    };
    if (backgroundMesh) {
      const state = pairs.get(backgroundMesh);
      append(backgroundMesh, state, 0, null, 0, 0, true);
    }
    while (visible.length) {
      const siblings = visible[visible.length - 1];
      const object = siblings.children[siblings.index++];
      if (siblings.index === siblings.children.length) visible.pop();
      if (!visibility.get(object)) continue;
      let {groupOrder} = siblings;
      if (object.layers.test(camera.layers)) {
        if (object.isGroup) groupOrder = object.renderOrder;
        else if (object.isLOD) { /* Selection was captured before binding admission. */ }
        else if (replayLights ? replayLights.has(object) : object.isLight && !bundleMembers.has(object)) lights.push(object);
        // Fixed draws are selected and merged by the core after this native
        // capture. Their order can precede draws[0], including when sorting is
        // disabled, so that native prefix is not a whole-scene boundary.
        else if ((uniforms || nativeLifecycle) && !objects.has(object) && object.material &&
            someMaterial(object.material, material => material?.visible))
          fixedDrawCandidates = true;
        else if (pairs.has(object) && (!object.frustumCulled || object.intersectsFrustum(frustum))) {
          const state = pairs.get(object), {geometry} = state;
          const z = sortObjects ? sortDepth(object, geometry, center, projection) : 0;
          // r186 consults groups only for a projected material array. A
          // single-material BoxGeometry is one draw even with six groups.
          if (state.array) {
            const groups = geometry.groups;
            if (!Array.isArray(groups) || groups.length > maxDraws)
              fail('GEOMETRY', 'Native node meshes require bounded source BufferGeometry groups');
            for (let i = 0, n = groups.length; i < n; i++) {
              const group = groups[i];
              append(object, state, group.materialIndex, group, groupOrder, z);
            }
          } else append(object, state, 0, null, groupOrder, z);
        }
      }
      const children = hierarchy.get(object);
      if (children.length && !bundleMembers.get(object)?.warm)
        visible.push({children, index: 0, groupOrder});
    }
    lights.push(...extraLights);
    if (sortObjects && uniforms) {
      const order = (a, b) => a.groupOrder - b.groupOrder || a.renderOrder - b.renderOrder;
      // Source WebGPU opaque sorting deliberately has no material-id key.
      const opaqueDefault = (a, b) => order(a, b) || a.z - b.z || a.object.id - b.object.id;
      const transparentDefault = (a, b) => order(a, b) || b.z - a.z || a.object.id - b.object.id;
      const items = new Map();
      const sourceItem = draw => {
        if (!items.has(draw)) items.set(draw, {id: draw.object.id, object: draw.object, geometry: draw.geometry,
          material: draw.sourceMaterial, groupOrder: draw.groupOrder, renderOrder: draw.renderOrder, z: draw.z,
          group: draw.sourceGroup, clippingContext: draw.binding.clippingContext});
        return items.get(draw);
      };
      const compare = (custom, fallback) => custom ? (a, b) => custom(sourceItem(a), sourceItem(b)) : fallback;
      const backFaces = translucent.filter(draw => draw.transmissionDoublePass);
      if (opaque.length > 1) opaque.sort(compare(opaqueSort, opaqueDefault));
      // Source RenderList sorts this separate list before the complete
      // transparent list. Share item identities and retain both resulting orders.
      if (backFaces.length > 1) backFaces.sort(compare(transparentSort, transparentDefault));
      backFaces.forEach((draw, index) => { draw.transmissionBackOrder = index; });
      if (translucent.length > 1) translucent.sort(compare(transparentSort, transparentDefault));
    }
    // The private background precedes the sorted opaque list and never
    // participates in the application's comparator.
    if (backgroundDraw) opaque.unshift(backgroundDraw);
  }
  if (nativeLifecycle && fixedDrawCandidates)
    fail('HOOK', 'Object callbacks in mixed fixed/native lists require one shared source draw capture');
  // RenderList counts requests during projection, before object/node updates
  // and independently of the renderer's opaque/transparent phase switches.
  const requestsOcclusion = draw => draw.object.occlusionTest === true;
  const occlusionRequested = opaque.some(requestsOcclusion) || translucent.some(requestsOcclusion);
  // The source projects lights for compileAsync as well as rendering. Keep the
  // selected source objects (including LOD visibility), not packed radiance;
  // its shared LightsNode/NodeFrame own light uniforms and update frequencies.
  context.lights = Object.freeze(lights);
  // r186 keys the render list by the rendered object, but compileAsync uses sceneRef.
  const lighting = renderer.lighting, lightsNode = sceneLightsNode(lighting, lightingRoot);
  if (lightsNode instanceof three.LightsNode) {
    context.sourceLightsNode = lightsNode;
    if (customLighting && lighting === lightManager) context.sceneLighting = lighting;
  }
  if (customRenderObject && !(lightsNode instanceof three.LightsNode))
    fail('LIGHTS', 'Custom object dispatch requires the source Lighting owner');
  // A custom dispatcher can change this live list between its material passes.
  // Other captures retain the existing material-specific light admission.
  if (customRenderObject) context.lightsNode = lightsNode;
  const acceptedLights = lightingEnabled ? lights : NO_RESOURCES;
  if (customRenderObject && lightingEnabled && !customLighting) context.projectedLights = acceptedLights;
  let liveLights;
  const captureLights = () => {
    const current = lightsNode.getLights();
    // Only the ordinary array installed by this capture can reuse its frozen
    // projection. A callback can reorder it in place or supply a different list.
    if (current !== liveLights || current.length !== acceptedLights.length ||
        Object.getPrototypeOf(current) !== Array.prototype || Object.hasOwn(current, 'slice') ||
        Object.hasOwn(current, 'constructor')) return Object.freeze(current.slice());
    let changed;
    for (let i = 0; i < acceptedLights.length; i++) {
      // Read each live slot once, including when a getter changes a later slot.
      const present = i in current, light = present ? current[i] : undefined;
      if (present && light === acceptedLights[i]) continue;
      changed ??= acceptedLights.slice();
      if (present) changed[i] = light;
      else delete changed[i];
    }
    return changed ? Object.freeze(changed) : acceptedLights;
  };
  let textureOwner = null, storageOwner = null, bytes = 0;
  const textureInputs = () => bundles ? bundles.resources(getTextures()) : getTextures();
  const storageInputs = () => bundles ? bundles.resources(getStorage()) : getStorage();
  const selectTextures = binding => {
    const sampled = binding.retained ? programs.sampledBindings(binding.nodeProgram) : programs.textures(binding.nodeProgram).length;
    if (sampled) {
      if (typeof getTextures !== 'function') fail('SOURCE', 'Native sampled graphs require the renderer texture owner');
      textureOwner ??= textureInputs();
    }
    return sampled;
  };
  const compileBindings = (selectedBindings, sceneSelection, asyncBuild = false) => {
    for (const binding of selectedBindings) {
      compiledBindings.add(binding);
      if (binding.nodeProgram !== null) continue;
      // compileAsync queues object selections, then reads their geometry only
      // after all object hooks, including onAfterRender, have completed.
      if (!uniforms && nativeLifecycle) binding.geometry = inspectGeometry(binding.object);
      const program = withBinding(binding, () => {
        context.sceneEnvironment = sceneSelection;
        // The next host turn must see the caller's restored context. A cold
        // async builder keeps only its selected inputs across shader stages.
        const descriptor = programs.compile(binding.material, binding.object, asyncBuild ? {...context, asyncBuild} : context,
          sceneSelection ? selectBuilderEnvironment : undefined, ordinaryLighting ? keepFixedEnvironment : undefined);
        if (sceneSelection) binding.sceneEnvironment = context.sceneEnvironment;
        // A retained draw reuses its accepted source RenderObject (r186 RenderObjects.get).
        binding.retained = programs.retainedHit === true;
        if (asyncBuild && descriptor.then) return descriptor.then(result => withBinding(binding, () => accept(result)));
        accept(descriptor);
      });
      if (program) return program;
      function accept(descriptor) {
        binding.nodeProgram = descriptor;
        // Removing the last map leaves its cached RenderObject in charge
        // until the source checks the material key again.
        if (!binding.retained && (binding.material.envMap || binding.material.envNode) && supportsEnvironment(binding.material)) {
          let retained = environmentMaterialHistory.get(renderer);
          if (!retained) environmentMaterialHistory.set(renderer, retained = new WeakSet());
          retained.add(binding.material);
        }
        // Cold draws still resolve live material maps. On a retained layout
        // one owner check can answer all four geometry and resource queries.
        const uniformOnly = binding.retained && usesThreeSourceGeometryAndUniforms(programs, descriptor, binding.geometry);
        binding.programGeometry = uniformOnly ? binding.geometry : programs.geometry?.(descriptor) ?? binding.geometry;
        binding.raster = raster(binding.material, {mrt, textures: destination?.textures ?? null,
          topology: binding.nodeProgram.topology ?? (binding.nodeProgram.wireframe ? 'lines' : 'triangles')});
        // Bundle raster state is recorded once. A version change builds a
        // new binding, while warm geometry replacements keep this snapshot.
        if (binding.bundle) binding.bundleRasterKey = threeSceneRasterKey(binding.raster);
        if (shadowPass) binding.shadowState = Object.freeze(captureThreeShadowMaterialState(binding.material));
        // A compile-only selection needs the layout, not the live UV matrix.
        // Resolve texture references when preparing the actual binding.
        binding.sampled = uniformOnly ? 0 : !uniforms && programs.sampledBindings
          ? programs.sampledBindings(descriptor) : selectTextures(binding);
        Object.freeze(binding);
        if (!uniformOnly && (programs.storage(descriptor).length || programs.vertexStorage?.(descriptor).length) ||
            binding.geometry.indirect != null && !binding.object.isBatchedMesh) {
          if (typeof getStorage !== 'function') fail('SOURCE', 'Native storage graphs require the renderer storage owner');
          storageOwner ??= storageInputs();
        }
      }
    }
  };
  const chargeBinding = ({nodeProgram}) => {
    bytes += (programs.attributeBytes?.(nodeProgram) ?? 0) +
      (nodeProgram.uniformBytes ?? nodeProgram.groups.reduce((sum, group) => sum + group.byteLength, 0));
    if (!Number.isSafeInteger(bytes) || bytes > maxUniformBytes)
      fail('LIMIT', 'Native scene capture exceeds its pending uniform and attribute byte budget');
  };
  const chargeBindings = selectedBindings => {
    for (const binding of selectedBindings) chargeBinding(binding);
  };
  const orderedEnvironment = !fixedDrawCandidates && !shadowPass && !customRenderObject;
  const prepareEnvironment = (selectedBindings, first) => {
    // Earlier native reads are registered with the nested-target write
    // guard. Fixed companions can still have unobserved atlas reads.
    programs.preparePMREM(selectedBindings.map(binding => binding.nodeProgram),
      {...frameContext, object: first.object, material: first.material},
      (capturedDraws.length === 0 || !customRenderObject && !capturedBundleDraws.length) &&
        (first.background || !fixedDrawCandidates));
  };
  // A retained source RenderObject already passed admission. compile() still
  // checks its live token and re-admits changed inputs, including selections
  // made by an object callback immediately before this draw.
  const inspectBinding = (binding, sceneSelection) => withBinding(binding, () => {
    if (programs.retained?.(binding.material, binding.object, context) === true) return;
    context.sceneEnvironment = sceneSelection;
    programs.inspect(binding.material, binding.object, context);
  });
  // Select a phase before constructing its programs. A disabled list must not
  // compile authored graphs, acquire resources or run node lifecycle updates.
  // Transparent selection follows opaque updates, as in Renderer._renderScene.
  const preparePhase = (selected, bundled) => {
    // Every source hook chooses its own fresh bindings at dispatch. If the
    // whole phase does this, no projected binding needs a preflight pass.
    if (nativeLifecycle && selected.every(lifecycleDraw)) {
      programs ??= getPrograms();
      return;
    }
    // Only projected slots can build graphs. A hidden reflector may still
    // be rendering its own cube faces or waiting for a second CubeCamera.
    const selectedBindings = new Set(), deferred = new Set();
    for (const draw of selected)
      for (const binding of draw.shadowBindings ?? draw.colorBindings) {
        selectedBindings.add(binding);
        // A shared material can appear once per geometry group. Only shader
        // construction is deduplicated, not public updates and progress.
        if (!uniforms && !lifecycleDraw(draw)) preparationBindings.push(binding);
        if (lifecycleDraw(draw) || uniforms && draw.object.isBatchedMesh) deferred.add(binding);
      }
    if (!selectedBindings.size) return;
    programs ??= getPrograms();
    if (deferredCompilation || compileInOrder) return;
    // r186 keys the scene once per call. Preflight and retained lookups
    // use that selection. Keep live inputs across hooks and later phases.
    const sceneSelection = lightingEnabled && uniforms && !shadowPass && !bundled && !bundleSelections.length &&
      !nativeLifecycle && !customSort && !capturedDraws.length && !compiledBindings.size
      ? {environment, environmentNode} : undefined;
    for (const binding of selectedBindings)
      if (!nativeLifecycle || !deferred.has(binding)) inspectBinding(binding, sceneSelection);
    const readyBindings = [...selectedBindings].filter(binding => !deferred.has(binding));
    compileBindings(readyBindings, sceneSelection);
    if (!uniforms) return;
    const readyDraws = selected.filter(draw => !lifecycleDraw(draw) && !draw.object.isBatchedMesh);
    for (const draw of readyDraws) chargeBindings(draw.shadowBindings ?? draw.colorBindings);
    if (readyDraws.length && (!orderedEnvironment || bundled)) prepareEnvironment(readyBindings, readyDraws[0]);
  };
  // BatchedMesh.customSort runs inside the source object callback. It may
  // allocate the first colors texture or change material sides before source
  // render-object construction. Prepare fresh bindings at that exact point;
  // an earlier queued draw must keep its own immutable program and resources.
  // Each caller owns fresh per-dispatch bindings, including split sides.
  const prepareBatchBindings = (draw, prepared) => {
    if (draw.object.geometry !== draw.geometry)
      fail('CHANGED', 'An object callback replaced its selected geometry; prepare the scene again');
    for (const binding of prepared) inspectBinding(binding);
    compileBindings(prepared);
    chargeBindings(prepared);
    if (!orderedEnvironment || draw.nodeBundle) prepareEnvironment(prepared, draw);
    return prepared;
  };
  const frameContext = {...context, ...frameStamp, shareUniformSnapshots, validateAttributeOwners: owners => {
    const history = fixedAttributeHistory.get(renderer);
    if (history && owners.some(owner => history.has(owner)))
      fail('CHANGED', 'Public node attributes cannot migrate an uncaptured fixed upload history');
  }};
  const textureUses = [], storageUses = [], vertexStorageUses = [], bundleGeometries = [], deferredHookBindings = [];
  const frameGeometry = new Map();
  const vertexUploads = new Map();
  const initializeStorage = (attribute, writable) => {
    // r186 updates a new binding group at both creation and first use. A
    // dynamic partial upload can consume ranges before the second update,
    // which also reapplies the source layout to padded vec3 attributes.
    storageUses.push(storageOwner.capture(attribute, {writable}));
  };
  const captureVertexAttribute = (attribute, view, index = false) => {
    // A cold source selection runs after updateBefore, which can promote an
    // ordinary named input to storage after the initial binding inspection.
    if (typeof getStorage !== 'function') fail('SOURCE', 'Native storage vertex streams require the renderer storage owner');
    storageOwner ??= storageInputs();
    // Geometries.updateAttribute admits only the first vertex upload in this
    // source render. Later shader bindings may independently update the same
    // allocation; their ordered history is reconciled after all draw updates.
    const previous = vertexUploads.get(attribute);
    const lease = previous ? storageOwner.retain(previous) : storageOwner.capture(attribute, {index});
    if (!previous) vertexUploads.set(attribute, lease);
    // Retain first so any subsequent proof/capture failure releases the upload.
    storageUses.push(lease); vertexStorageUses.push(lease);
    return storageOwner.vertexAttribute(lease, view);
  };
  const capturedDraws = [], capturedBundleDraws = [], sharedFogResources = [], indirectUploads = new Map();
  let countedNativeDraws = 0;
  let indirectCalls = 0;
  const captureIndirectUpload = (object, geometry) => {
    const attribute = geometry.indirect;
    if (attribute == null || object.isBatchedMesh) return null;
    if (typeof getStorage !== 'function') fail('SOURCE', 'Indirect draws require the renderer storage owner');
    storageOwner ??= storageInputs();
    // Geometries updates one attribute once per source render, before ordinary
    // node callbacks. Later CPU writes wait for the next admitted upload.
    let record = indirectUploads.get(attribute);
    if (!record) {
      const lease = storageOwner.capture(attribute, {indirect: true}); storageUses.push(lease);
      record = Object.freeze({attribute, lease, owner: storageOwner, byteLength: attribute.array.byteLength});
      indirectUploads.set(attribute, record);
    }
    return record;
  };
  let recordTexture = () => {}, recordBuffer = () => {};
  let plainBundleReads;
  const recordBundleReads = (lease, uploads) => {
    // In this capture a plain read permanently rules out a shared storage
    // upload proof for every selected buffer. An immutable geometry view
    // always names those same owners, even if the public attributes change.
    if (!uploads) {
      plainBundleReads ??= new Set();
      if (plainBundleReads.has(lease.geometry)) return;
      plainBundleReads.add(lease.geometry);
    }
    lease.recordReads(recordBuffer, uploads);
  };
  const captureGeometry = bundles ? function (view, attributes, inputs, held, owner, fillIndex) {
    const draw = this?.indirectSource;
    return bundles.captureGeometry(view, attributes, renderId, inputs, captureVertexAttribute, held, owner, false,
      draw?.bundleWarm ? draw.bundleGeometry?.geometry : null, true, fillIndex);
  } : undefined;
  // captureDraw calls this on its own update context after the before hooks.
  // Keep the selected draw there, so nested updates cannot change the source.
  function captureIndirect() {
    const {object, geometry} = this.indirectSource;
    return captureIndirectUpload(object, geometry);
  }
  let idleBundleContext = null, idleDirectContext = null, directSizes;
  const retainCopy = marker => {
    if (!textureOwner) {
      if (typeof getTextures !== 'function') fail('SOURCE', 'Framebuffer copies require the renderer texture owner');
      textureOwner = textureInputs();
    }
    textureUses.push(marker.lease);
  };
  const captureDraw = (draw, copies = null) => {
    // RenderObject receives the geometry's current range before this physical
    // pass's node lifecycle. A preceding pass may replace the range object.
    const range = draw.bundleWarm ? null : draw.geometry.drawRange;
    const recordCopy = marker => {
      retainCopy(marker); (copies ??= []).push(marker);
    };
    const run = () => {
      // r186's ordinary nodes compose view and world in the shader. Only
      // requested CPU matrix nodes write the public fields, at node update.
      const direct = !draw.nodeBundle;
      const updateContext = (draw.bundleWarm ? idleBundleContext : direct ? idleDirectContext : null) ??
        {...frameContext, captureVertexAttribute, captureGeometry};
      if (draw.bundleWarm) idleBundleContext = null;
      else if (direct) idleDirectContext = null;
      updateContext.scene = draw.bundleScene ?? root;
      updateContext.object = draw.object;
      updateContext.material = draw.material;
      updateContext.sceneEnvironment = draw.binding.sceneEnvironment;
      updateContext.lights = draw.binding.lights || frameContext.lights;
      updateContext.clippingContext = draw.binding.clippingContext;
      // A replay skips compile(). A hit while recording the bundle says
      // nothing about inputs changed during this frame's FULL refresh.
      updateContext.retained = !draw.bundleWarm && draw.binding.retained === true;
      updateContext.livePrimitive = !draw.bundleWarm && !!programs.selectMeshPipeline;
      if (draw.nodeBundle) {
        updateContext.bundle = draw.binding.bundle;
        updateContext.bundleToken = draw.binding.bundleToken;
        updateContext.bundleWarm = draw.bundleWarm === true;
        updateContext.reuseBundleUniforms = true;
      } else if (sourceRenderContext !== undefined && (nativeFogMaterial(draw.material) || draw.geometry.indirect != null ||
          root.isScene && draw.binding.nodeProgram.observesObject && renderer?.isWebGPURenderer && !renderer._shaderEncodedOutput &&
            (!preferFixedVisualPipeline || !draw.binding.sampled || observableRange(draw.geometry)) ||
          (environment && !environmentNode || draw.binding.nodeProgram.usesPMREM) && nativeEnvironmentMaterial(draw.material) ||
          draw.object.isInstancedMesh === true || draw.object.isSkinnedMesh === true || draw.object.morphTargetInfluences != null)) {
        // The source observer selects FULL for animated skins and changed
        // morph weights. Unchanged ordinary object uniforms remain retained
        // on SHARED refresh, including the small instance-matrix buffer.
        // Loading or replacing an image in a scene PMREM graph runs the
        // filter but does not invalidate an ordinary material's bindings.
        // Ordinary WebGPU maps update their public texture matrix on SHARED,
        // but only FULL publishes that matrix to the object uniform group.
        // Light callbacks and ArrayCamera projections still run on SHARED.
        // Their object-group uniforms retain the last full draw.
        // Studio's live map controls use the fixed visual refresh policy.
        updateContext.fogRenderContext = sourceRenderContext;
      }
      if (draw.nodeBundle || updateContext.fogRenderContext !== undefined) {
        // Read both live dimensions before each observer. A retained render
        // object may still refer to an earlier size after a resize.
        const width = destination?.width ?? renderer.domElement?.width ?? 1;
        const height = destination?.height ?? renderer.domElement?.height ?? 1;
        // Only the private program API and built-in observer consume a
        // read-only pair. Wrappers keep their own mutable size per draw.
        const token = updateContext.bundleToken ?? (shareUniformSnapshots === true && draw.binding.nodeProgram.builtinObserver &&
          (directSizes ??= canReuseThreeDrawContext(programs, updateContext) && {dimensions: null}));
        if (token && (token.dimensions?.width !== width || token.dimensions.height !== height))
          token.dimensions = Object.freeze({width, height});
        updateContext.renderContext = token ? token.dimensions : {width, height};
      }
      // A preceding draw can change a different probe's pixels. Filter only
      // this draw's inputs, after earlier callbacks and before its own updates.
      if (orderedEnvironment && !draw.nodeBundle && draw.binding.nodeProgram.usesPMREM)
        programs.preparePMREM([draw.binding.nodeProgram], updateContext, !capturedBundleDraws.length);
      if (draw.nodeBundle || updateContext.fogRenderContext !== undefined)
        updateContext.refreshType = programs.refresh(draw.binding.nodeProgram, updateContext);
      // ShadowNode recursively renders here. Keep the complete source before
      // sequence outside this draw's resource transaction, without hoisting it
      // ahead of the preceding draw or replaying false-returning callbacks.
      // NONE has no node phases. Direct draws still capture shared uploads,
      // run object hooks and update Info. A wrapper can observe both calls.
      const unchanged = updateContext.refreshType === three.RenderObjectRefreshType.NONE &&
        (draw.bundleWarm || direct && shareUniformSnapshots === true && draw.binding.nodeProgram.builtinObserver &&
          canReuseThreeDrawContext(programs, updateContext));
      if (!unchanged) {
        updateContext.indirectSource = draw;
        updateContext.captureIndirect = captureIndirect;
      }
      const beforeDone = !unchanged && typeof programs.before === 'function';
      if (beforeDone) programs.before(draw.binding.nodeProgram, updateContext);
      const privateReplay = draw.bundleWarm && (unchanged || canReuseThreeDrawContext(programs, updateContext));
      let deferredRefresh = false;
      const capture = () => {
      markThreeNativeDrawCaptured(renderer, true);
      const vertexStart = vertexStorageUses.length;
      updateContext.beforeDone = beforeDone;
      const captured = programs.captureDraw(draw.binding.nodeProgram, updateContext);
      programs.select?.(draw.binding.nodeProgram, undefined, initializeStorage);
      draw.nodeUniforms = captured.uniforms;
      draw.nodeAttributes = captured.attributes ?? null;
      draw.nodeSharedGeometry = (draw.bundleWarm || !draw.nodeBundle && updateContext.fogRenderContext !== undefined) &&
        captured.refreshType !== undefined && captured.refreshType !== three.RenderObjectRefreshType.FULL;
      if (captured.bundleGeometry) {
        // A frame owns one hold on each immutable bundle view, independent of
        // the observers and other frames. Storage vertices refresh per draw.
        // Source uploads and the buffers named by a recorded command can
        // differ. Charge the upload, but only expose bytes of the latter.
        const keepBindings = draw.bundleWarm && draw.bundleGeometry &&
          !sameBundleBindings(draw.bundleGeometry.geometry, captured.bundleGeometry.geometry);
        const source = keepBindings ? draw.bundleGeometry : captured.bundleGeometry;
        if (keepBindings) draw.nodeSharedGeometry = true;
        // Both direct and bundled observers own their packet's lease. Only
        // those leases can share a separate frame hold on the same view.
        const shared = captured.refreshType !== undefined && vertexStorageUses.length === vertexStart &&
          !draw.nodeVertexStorage?.length && !captured.fogResources?.vertexStorage?.length;
        let lease = shared && frameGeometry.get(source.geometry);
        if (!lease) {
          lease = captured.refreshType !== undefined ? source.retain() : source;
          bundleGeometries.push(lease);
          if (shared) frameGeometry.set(source.geometry, lease);
        }
        draw.bundleGeometry = lease;
        // Resident generations are charged once, to the geometry history that
        // owns them. A capture is charged only for the bytes it uploaded, held
        // until its fence; overlapping captures never count them again.
        bytes += captured.bundleGeometry.takeUploadedBytes();
        if (bytes > maxUniformBytes) fail('LIMIT', 'Native geometry exceeds the pending capture byte budget');
      }
      const capturedGeometry = draw.bundleGeometry?.geometry ?? captured.programGeometry;
      if (capturedGeometry && draw.binding.programGeometry !== capturedGeometry) {
        // Distinct edge versions used by the same program in one render need
        // distinct GPU index residencies, not consecutive writes before submit.
        const previous = draw.binding;
        draw.binding = Object.freeze({...previous, programGeometry: capturedGeometry});
        compiledBindings.delete(previous); compiledBindings.add(draw.binding);
      }
      // A replay keeps the validated count, capacity and range. After the
      // current uploads and node updates, a plain draw can keep its empty
      // binding lists. The read barrier and after hooks still run in order.
      if (privateReplay && draw.bundleGeometry && !draw.hookCapture && !copies && !textureOwner && !storageOwner &&
          !captured.textures.length && !captured.storage.length && !captured.indirect && !captured.fogResources &&
          vertexStorageUses.length === vertexStart &&
          !draw.nodeIndirect && !draw.nodeViews && !draw.bundleRanges &&
          !draw.nodeTextures.length && !draw.nodeStorage.length && !draw.nodeVertexStorage?.length &&
          !draw.nodeFramebufferCopies.length && !draw.nodeFramebufferAfterCopies.length) {
        recordBundleReads(draw.bundleGeometry, null);
        if (capturedDraws.length >= maxDraws) fail('LIMIT', 'Native source draw list exceeds its capacity');
        if (uniforms && info && draw.instanceCount !== 0) countedNativeDraws++;
        if (!unchanged) {
          programs.after(draw.binding.nodeProgram, updateContext);
          if (copies) draw.nodeFramebufferAfterCopies = Object.freeze(copies);
        }
        Object.freeze(draw.nodeUniforms); Object.freeze(draw);
        capturedBundleDraws.push(draw);
        capturedDraws.push(draw);
        return;
      }
      if (draw.hookCapture && !draw.bundleWarm && !draw.binding.nodeProgram.wireframe && !draw.object.isBatchedMesh)
        draw.frontFaceCW = draw.object.isMesh === true && draw.object.matrixWorld.determinant() < 0;
      // Lease each post-update texture before after() or the next logical draw
      // can edit it. The shared owner snapshots CPU upload/sampler histories;
      // target leases hold generation metadata and observe contents in the FIFO.
      if (destination && captured.textures.some(binding =>
        destination.textures.includes(binding.texture) ||
        (destination.depthBuffer || destination.stencilBuffer) && destination.depthTexture === binding.texture))
        fail('FEEDBACK', 'A native draw cannot sample its own render target');
      const reuseResources = draw.bundleWarm && captured.refreshType !== three.RenderObjectRefreshType.FULL;
      if (captured.fogResources) {
        const resources = captured.fogResources;
        // No later write can reach an empty selection. Keep all real leases
        // until the last FULL upload has been observed at the end of the pass.
        if (resources !== EMPTY_DRAW_BINDINGS) {
          deferredRefresh = true;
          sharedFogResources.push({resources, descriptor: draw.binding.nodeProgram, context: updateContext});
        }
        textureOwner ??= resources.textureOwner; storageOwner ??= resources.storageOwner;
        draw.nodeTextures = resources.textures; draw.nodeStorage = resources.storage;
        draw.nodeVertexStorage = resources.vertexStorage;
        for (const binding of draw.nodeTextures) textureUses.push(resources.textureOwner.retain(binding.lease));
      } else if (reuseResources) {
        textureOwner ??= draw.bundleTextureOwner; storageOwner ??= draw.bundleStorageOwner;
        // Source GPU copies change the already-bound texture contents even
        // when a static bundle skips ordinary resource updates. Immutable
        // copied versions retain that accepted residency without rereading CPU
        // requests, replacement nodes or the bundle's frozen sampler state.
        draw.nodeTextures = mapResources(draw.nodeTextures, binding => {
          const lease = textureOwner.captureShared?.(binding.lease, {copiesOnly: true}) ??
            textureOwner.retain(binding.lease);
          textureUses.push(lease);
          return lease === binding.lease ? binding : Object.freeze({...binding, lease});
        });
      } else {
        draw.nodeVertexStorage = vertexStorageUses.length === vertexStart ? NO_RESOURCES : Object.freeze(vertexStorageUses.slice(vertexStart));
        draw.nodeTextures = mapResources(captured.textures, binding => {
          const lease = textureOwner.captureBinding(binding, {sceneRead: true, onUploadError});
          textureUses.push(lease);
          return Object.freeze({group: binding.group, binding: binding.binding, lease});
        });
        if (draw.nodeTextures.length) textureOwner.captureSamplerGroups?.(captured.textures, draw.nodeTextures);
        draw.nodeStorage = mapResources(captured.storage, binding => {
          const lease = storageOwner.capture(binding.attribute, {writable: binding.writable === true});
          storageUses.push(lease);
          return Object.freeze({group: binding.group, binding: binding.binding, lease});
        });
      }
      // Record the actual retained residency, including warm bundle bindings.
      // A public Texture flag alone cannot prove that a later geometry compute
      // shares the allocation sampled by this already captured draw.
      for (const [index, binding] of draw.nodeTextures.entries()) {
        const layout = draw.binding.nodeProgram.groups.find(group => group.index === binding.group)
          ?.entries.find(entry => entry.binding === binding.binding);
        if (layout?.sampler) continue;
        const proof = textureOwner.capturedStorageIdentity?.(binding.lease);
        if (proof) recordTexture(proof.texture, proof.identity);
        else if (captured.textures[index]) recordTexture(captured.textures[index].texture);
      }
      if (draw.nodeBundle) { draw.bundleTextureOwner = textureOwner; draw.bundleStorageOwner = storageOwner; }
      // An ordinary lit mesh already selected its upload. The backend
      // still selects topology after node and binding updates,
      // then getDrawParameters selects an index before the instance count.
      const program = draw.binding.nodeProgram;
      const liveIndex = updateContext.livePrimitive && programs.selectMeshPipeline(program, updateContext.primitiveRefresh);
      const edgeIndex = liveIndex ? draw.material.wireframe === true : program.wireframe;
      // r186 reads geometry.instanceCount before Mesh.count, after node/binding
      // updates and before after-updates. It does not infer a count from the
      // first instance attribute or clamp it to an attribute's capacity.
      // Capture it here even for zero instances: callbacks still ran, while the
      // backend will omit the empty draw. Later queued calls cannot replace it.
      if (!draw.bundleWarm) {
        const requestedInstances = draw.geometry.isInstancedBufferGeometry === true
          ? draw.geometry.instanceCount : draw.object.count;
        draw.instanceCount = draw.geometry.isInstancedBufferGeometry === true
          ? requestedInstances : requestedInstances === undefined ? 1 : Math.max(0, requestedInstances);
      }
      const hasIndirect = draw.bundleWarm ? draw.nodeIndirect != null : draw.geometry.indirect != null && !draw.object.isBatchedMesh;
      if ((!integer(draw.instanceCount) || draw.instanceCount > 0xffffffff) && !(hasIndirect && draw.instanceCount === Infinity))
        fail('OBJECT', 'Native node instance counts must fit a nonnegative 32-bit integer');
      if (!hasIndirect && draw.binding.nodeProgram.instanceCapacity !== undefined &&
          draw.instanceCount > draw.binding.nodeProgram.instanceCapacity)
        fail('OBJECT', 'Native node instance count exceeds its captured matrix or color capacity');
      const batchDraws = draw.bundleWarm ? draw.bundleRanges ?? null : captureThreeNativeBatch(draw.object, maxDraws - capturedDraws.length, fail, draw.instanceCount,
        {wireframe: draw.binding.nodeProgram.wireframe === true, indexCount: captured.wireframeIndexCount});
      if (draw.nodeBundle) draw.bundleRanges = batchDraws;
      let skipRange = false;
      if (!draw.bundleWarm && batchDraws === null && draw.instanceCount !== 0) {
        const factor = (liveIndex ? draw.material.wireframe === true : program.wireframe) ? 2 : 1;
        // RenderObject.getDrawParameters reads each start twice, then count.
        // Preserve accessor order and in-place edits made by node updates.
        const first = range?.start, start = range?.start, count = range?.count;
        if (!integer(first) || !integer(start) || !(count === Infinity || integer(count)))
          fail('GEOMETRY', 'Native node draw ranges require nonnegative integer starts and counts');
        let begin = first * factor, end = (start + count) * factor;
        const group = draw.sourceGroup;
        if (group) {
          const first = group.start, start = group.start, count = group.count;
          if (!integer(first) || !integer(start) || !(count === Infinity || integer(count)))
            fail('GEOMETRY', 'Native node groups require nonnegative integer starts and counts');
          begin = Math.max(begin, first * factor);
          end = Math.min(end, (start + count) * factor);
          draw.group = Object.freeze({start, count, materialIndex: draw.materialIndex});
        }
        const geometry = capturedGeometry ?? draw.geometry;
        const extent = edgeIndex ? captured.wireframeIndexCount :
          geometry.index?.count ?? geometry.attributes.position?.count ?? geometry.vertexCount;
        if (!integer(extent)) fail('GEOMETRY', 'Native node draws require a bounded index or vertex count');
        end = Math.min(end, extent);
        draw.first = Math.min(begin, extent);
        draw.count = Math.max(0, end - begin);
        skipRange = end < begin;
        // A disjoint interval returns null from getDrawParameters. Reuse the
        // suppressed direct packet so callbacks still run. Touching endpoints
        // instead produce a zero-vertex draw that counts in renderer.info.
        if (skipRange && !hasIndirect) draw.instanceCount = 0;
      }
      // Indirect arguments are read by the GPU at execution, while their
      // source identity and byte offsets are selected before after-updates.
      // BatchedMesh owns its own direct subdraws and takes source precedence.
      const previousIndirect = draw.nodeIndirect;
      if (previousIndirect && draw.bundleWarm && (reuseResources || captured.indirect?.attribute !== previousIndirect.attribute)) {
        storageOwner ??= draw.bundleStorageOwner;
        const lease = storageOwner.refreshIndirect(previousIndirect.lease); storageUses.push(lease);
        draw.nodeIndirect = Object.freeze({...previousIndirect, lease});
      } else {
        const record = captured.fogResources?.indirect ?? captured.indirect;
        const attribute = draw.bundleWarm ? previousIndirect?.attribute : draw.geometry.indirect;
        draw.nodeIndirect = null;
        if (attribute != null && !draw.object.isBatchedMesh) {
          if (record?.attribute !== attribute)
            fail('INDIRECT', 'A node update replaced the indirect attribute after its geometry upload boundary');
          const lease = indirectUploads.get(attribute) === record ? record.lease : storageOwner.refreshIndirect(record.lease);
          if (lease !== record.lease) storageUses.push(lease);
          const selected = draw.bundleWarm ? previousIndirect.offsets : draw.geometry.indirectOffset;
          const offsets = Array.isArray(selected) ? selected.slice() : [selected];
          const geometry = capturedGeometry ?? draw.binding.programGeometry;
          const index = geometry.index, words = index ? 5 : 4, byteLength = record.byteLength;
          if (offsets.length > maxDraws || offsets.some(offset => !integer(offset) || offset % 4 ||
              !Number.isSafeInteger(offset + words * 4) || offset + words * 4 > byteLength))
            fail('INDIRECT', 'Indirect draw offsets require aligned, in-bounds 16-byte or indexed 20-byte records');
          draw.nodeIndirect = Object.freeze({...record, lease, offsets: Object.freeze(offsets),
            skip: draw.bundleWarm ? previousIndirect.skip : skipRange});
        }
      }
      if (draw.nodeIndirect && (indirectCalls += draw.nodeIndirect.offsets.length) > maxDraws)
        fail('LIMIT', 'Native indirect calls exceed the draw budget');
      if (captured.fogResources || reuseResources) {
        const retainStorage = lease => {
          const alias = draw.nodeIndirect ? storageOwner.captureIndirectAlias(lease, draw.nodeIndirect.lease) : null;
          const retained = alias ?? storageOwner.refreshStorage(lease) ?? storageOwner.retain(lease);
          storageUses.push(retained); return retained;
        };
        draw.nodeStorage = mapResources(draw.nodeStorage, binding =>
          Object.freeze({...binding, lease: retainStorage(binding.lease)}));
        draw.nodeVertexStorage = mapResources(draw.nodeVertexStorage ?? NO_RESOURCES, lease => {
          const retained = retainStorage(lease); vertexStorageUses.push(retained); return retained;
        });
      }
      if (draw.nodeBundle) draw.bundleStorageOwner = storageOwner;
      // Record real graphics leases rather than the source's mutable version.
      // A later geometry kernel may share exactly these static upload records;
      // ordinary/index/indirect geometry keeps its conservative owner boundary.
      let vertexProofs = null;
      for (const lease of draw.nodeVertexStorage ?? []) {
        const proof = storageOwner.uploadIdentity?.(lease);
        if (proof) (vertexProofs ??= new Map()).set(proof.attribute, proof.identity);
      }
      if (draw.bundleGeometry) {
        // Direct and first-use draws own the same immutable input selection
        // as a warm bundle. Unused public attributes are not vertex reads,
        // and node updates may already have replaced a selected attribute.
        recordBundleReads(draw.bundleGeometry, vertexProofs);
        if (draw.nodeIndirect) recordBuffer(draw.nodeIndirect.attribute);
      } else {
        for (const attribute of Object.values(draw.geometry.attributes)) {
          if (!attribute) continue;
          const source = attribute.isInterleavedBufferAttribute ? attribute.data : attribute;
          recordBuffer(source, vertexProofs?.get(source) ?? null);
        }
        for (const attribute of [draw.geometry.index, draw.geometry.indirect])
          if (attribute) recordBuffer(attribute.isInterleavedBufferAttribute ? attribute.data : attribute);
      }
      if (vertexProofs) for (const [attribute, identity] of vertexProofs) recordBuffer(attribute, identity);
      for (let index = 0; index < draw.nodeStorage.length; index++) {
        const proof = storageOwner.uploadIdentity?.(draw.nodeStorage[index].lease);
        if (proof) recordBuffer(proof.attribute, proof.identity);
        else if (captured.storage[index]) recordBuffer(captured.storage[index].attribute);
      }
      if (updateContext.fogRenderContext !== undefined && !captured.fogResources) {
        const empty = !textureOwner && !storageOwner && draw.nodeTextures === NO_RESOURCES &&
          draw.nodeStorage === NO_RESOURCES && draw.nodeVertexStorage === NO_RESOURCES && !draw.nodeIndirect;
        programs.retainFogResources(draw.binding.nodeProgram, updateContext, empty ? EMPTY_DRAW_BINDINGS : Object.freeze({
          textures: draw.nodeTextures, storage: draw.nodeStorage, vertexStorage: draw.nodeVertexStorage,
          indirect: draw.nodeIndirect, textureOwner, storageOwner}));
      }
      if (batchDraws === null && capturedDraws.length >= maxDraws)
        fail('LIMIT', 'Native source draw list exceeds its capacity');
      // WebGPUBackend.draw selects views after node/binding updates, before
      // updateAfter and the object's after hook. Nodes still see the parent and
      // run once per source material side, even when no child layer matches.
      const recordedViews = draw.bundleWarm ? draw.nodeViews : null;
      const checkIndex = () => {
        if (liveIndex && draw.instanceCount !== 0 && !skipRange &&
            (draw.material.wireframe === true) !== program.wireframe)
          fail('CHANGED', 'Native draw index changed after geometry upload');
      };
      const viewPacket = (index, viewport) => {
        checkIndex();
        const uniforms = draw.nodeUniforms.slice(), location = draw.binding.nodeProgram.cameraIndex;
        if (location) {
          const packet = uniforms[location.group].slice();
          new DataView(packet.buffer, packet.byteOffset, packet.byteLength).setUint32(location.offset, index, true);
          uniforms[location.group] = packet; bytes += packet.byteLength;
          if (bytes > maxUniformBytes) fail('LIMIT', 'Native camera-index captures exceed the pending byte budget');
        }
        return Object.freeze({index, viewport: viewport ? Object.freeze(viewport) : null, uniforms: Object.freeze(uniforms)});
      };
      draw.nodeViews = null;
      if (draw.bundleWarm) {
        // The source replays its recorded camera-index bindings and layer
        // selection. Only the shared camera/object uniform data can refresh;
        // adding a view, changing layers or defining viewports cannot rerecord
        // a BundleGroup without its explicit version invalidation.
        if (recordedViews !== null) draw.nodeViews = Object.freeze(recordedViews.map(view => viewPacket(view.index, null)));
      } else if (camera.isArrayCamera && camera.cameras.length) {
        inspectThreeNativeCamera(three, camera);
        draw.nodeViews = Object.freeze(camera.cameras.flatMap((child, index) => {
          if (!draw.object.layers.test(child.layers)) return [];
          // r186's authored BundleGroup uses one GPURenderBundleEncoder for
          // ordinary targets. That encoder has no setViewport; viewport-less
          // child draws inherit the pass viewport when the bundle executes.
          if (draw.nodeBundle && child.viewport)
            fail('CAMERA', 'Pinned ArrayCamera BundleGroup recording does not support child viewports');
          const viewport = child.viewport ? ['x', 'y', 'z', 'w'].map(key => child.viewport[key]) : null;
          if (viewport?.some(value => !Number.isFinite(value) || value < 0))
            fail('CAMERA', 'Native ArrayCamera viewports require nonnegative finite components');
          return [viewPacket(index, viewport)];
        }));
      } else checkIndex();
      const beforeCopies = copies;
      copies = null;
      if (!draw.bundleWarm) draw.occlusionTest = draw.object.occlusionTest === true;
      if (draw.nodeBundle && !draw.bundleWarm && draw.occlusionTest && !(camera.isArrayCamera && camera.cameras.length))
        three.warnOnce('WebGPUBackend: Occlusion queries can not be recorded into render bundles.');
      // r186 updates Info before node after-updates and object callbacks.
      // Replaying a bundle executes GPU commands without calling backend.draw.
      if (uniforms && info) {
        const views = draw.nodeViews?.length ?? 1;
        const active = draw.instanceCount !== 0 && !draw.nodeIndirect?.skip;
        countedNativeDraws += views * (batchDraws?.length ?? Number(active));
        if (!draw.bundleWarm) {
          if (active) for (let view = 0; view < views; view++) {
            if (batchDraws === null) info.update(draw.object, draw.count, draw.instanceCount);
            else for (const part of batchDraws) info.update(draw.object, part.count, 1);
          }
        }
      }
      if (!unchanged) programs.after(draw.binding.nodeProgram, updateContext);
      draw.nodeFramebufferCopies = beforeCopies ? Object.freeze(beforeCopies) : NO_RESOURCES;
      draw.nodeFramebufferAfterCopies = copies ? Object.freeze(copies) : NO_RESOURCES;
      Object.freeze(draw.nodeUniforms); Object.freeze(draw);
      if (shareUniformSnapshots === true && !draw.nodeBundle && !draw.nodeViews)
        markDirectNodeDraw(draw.nodeUniforms, draw.binding);
      // Source renderObjects contains one entry per material-side invocation,
      // not one per generated view or BatchedMesh subdraw. Warm refresh must
      // keep that callback/resource multiplicity while retaining all commands.
      if (draw.nodeBundle) capturedBundleDraws.push(draw);
      // One source material pass owns one NodeFrame/resource capture. The
      // backend loops its immutable subdraws without repeating user updates.
      // Copy effects remain at that pass's boundaries, not at every subdraw.
      if (batchDraws === null) capturedDraws.push(draw);
      else {
        const parts = batchDraws.length && draw.nodeViews?.length !== 0
          ? batchDraws : [{first: 0, count: 0, instanceCount: 0, firstInstance: 0}];
        // WebGPUBackend.draw selects a camera, then _draw executes the whole
        // batch. Expanding ranges before views would interleave overlapping
        // translucent views. Source callbacks and resource capture still run
        // once per material side; every subdraw shares that immutable history.
        // An empty view selection retains one inert packet for copy boundaries
        // and preparation, without issuing any geometry commands.
        const views = draw.nodeViews?.length ? draw.nodeViews.map(view => Object.freeze([view])) : [draw.nodeViews];
        const expanded = parts.length * views.length;
        if (expanded > maxDraws - capturedDraws.length)
          fail('LIMIT', 'Native batch views exceed the captured scene draw budget');
        let index = 0;
        for (const nodeViews of views) for (const range of parts) {
          capturedDraws.push(Object.freeze({...draw, ...range, nodeViews,
            nodeFramebufferCopies: index === 0 ? draw.nodeFramebufferCopies : NO_RESOURCES,
            nodeFramebufferAfterCopies: index === expanded - 1 ? draw.nodeFramebufferAfterCopies : NO_RESOURCES}));
          index++;
        }
      }
      };
      const captureStorage = () => storageOwner ? storageOwner.captureDispatch(capture) : capture();
      if (textureOwner) textureOwner.captureDispatch(captureStorage);
      else captureStorage();
      // NONE ran no node hooks. Return other private contexts only after the
      // final update. A deferred texture refresh still needs its own selection.
      if (privateReplay || (direct && !deferredRefresh && canReuseThreeDrawContext(programs, updateContext))) {
        updateContext.refreshType = updateContext.beforeDone = undefined;
        if (!unchanged) updateContext.indirectSource = updateContext.captureIndirect = undefined;
        if (privateReplay) idleBundleContext = updateContext;
        else {
          // The next object may have no observer. The observer itself keeps
          // its accepted dimensions, independent of this temporary context.
          updateContext.fogRenderContext = updateContext.renderContext = updateContext.primitiveRefresh = undefined;
          idleDirectContext = updateContext;
        }
      }
    };
    if (withFramebufferCopies) withFramebufferCopies(recordCopy, run);
    else run();
  };
  const capturePhase = (selected, phase, bundled = false) => {
    if (!selected.length) return;
    // Source compileAsync selects object callbacks first; geometry-node updates
    // run later at its pipeline preparation boundary. Render capture runs them
    // in draw order below, before a DoubleSide split.
    if (!uniforms && !nativeLifecycle) for (const draw of selected) if (draw.object.isBatchedMesh)
      draw.object.onBeforeRender(renderer, root, camera, draw.geometry, draw.sourceMaterial, draw.sourceGroup);
    preparePhase(selected, bundled);
    if (!uniforms && !nativeLifecycle) return;
    const captureSource = (draw, transmissionBack = false) => {
      const previous = renderer._handleObjectFunction;
      const selectedClipping = customRenderObject ? liveThreeNodeClipping(draw.binding.clippingContext) : draw.binding.clippingContext;
      const directHook = !shadowPass && !customRenderObject && !draw.nodeBundle && hookedObjects.has(draw.object);
      let hookCopies = null;
      renderer._handleObjectFunction = (object, material, scene, selectedCamera, selectedLights, group, clippingContext, passId = null) =>
        withThreeNativeObjectHooks(renderer, () => {
          // LensflareMesh calls renderObject on detached, unlit quads with
          // its own geometry. Each call owns its mesh, material and uniforms.
          const nested = object !== draw.object;
          if (scene !== root || selectedCamera !== camera || group !== draw.sourceGroup ||
              nested && !(directHook && group === null && clippingContext === null && object instanceof three.Mesh &&
                object.parent === null && object.geometry === draw.geometry && !object.isInstancedMesh &&
                !object.isBatchedMesh && !object.isSkinnedMesh && material instanceof three.NodeMaterial &&
                material.lights === false && material.lightsNode === null && material.fog === false))
            fail('HOOK', 'An object callback changed its source draw selection');
          if (customRenderObject && (selectedLights !== lightsNode || clippingContext !== selectedClipping))
            fail('HOOK', 'Custom object dispatch must retain the selected lights and clipping contexts');
          // Hooks receive the projected geometry, but each physical source
          // draw reads object.geometry after those hooks and preceding passes.
          const geometry = uniforms ? inspectGeometry(object) : draw.geometry;
          const binding = {...draw.binding, object, geometry, material, nodeProgram: null, raster: null, passId,
            ...(nested ? {lights: NO_RESOURCES} : lightsNode ? {lights: captureLights()} : {}),
            clippingContext: nested ? null : customRenderObject && clippingContext ? snapshotThreeNodeClipping(clippingContext) :
              clippingContext ?? draw.binding.clippingContext,
            ...(shadowPass ? {original: draw.sourceMaterial, shadowSide: material.side} : {colorSide: material.side}),
            ...(draw.nodeBundle ? {bundleToken: bundles.token(draw.bundleSelection.entry, object, material, passId)} : {})};
          if (!uniforms) {
            // Source compileAsync first queues every render-object selection,
            // including before/after callbacks, then constructs the pipelines.
            // An object hook can select an extension or geometry override that
            // was absent from the initial projected material list.
            deferredCompilation ||= material.geometryNode != null || nativeMaterialExtension(material);
            deferredHookBindings.push(binding); preparationBindings.push(binding); return;
          }
          const current = {...draw, object, geometry, material, binding, hookCapture: true, transmissionBack,
            ...(nested ? {sourceMaterial: material, colorBindings: [binding]} : {})};
          prepareBatchBindings(current, [binding]);
          const before = hookCopies; hookCopies = null;
          captureDraw(current, before);
        }, false);
      const dispatch = () => withThreeNativeObjectHooks(renderer, () => {
        if (customRenderObject) customRenderObject.call(renderer, draw.object, root, camera, draw.geometry,
          draw.sourceMaterial, draw.sourceGroup, lightsNode, selectedClipping, transmissionBack ? 'backSide' : null);
        else if (shadowPass) shadowPass.renderObject(draw.object, root, camera, draw.geometry,
          draw.sourceMaterial, draw.sourceGroup, lightsNode, draw.binding.clippingContext, transmissionBack ? 'backSide' : null);
        else three.Renderer.prototype.renderObject.call(renderer, draw.object, root, camera, draw.geometry,
          draw.sourceMaterial, draw.sourceGroup, lightsNode, draw.binding.clippingContext, transmissionBack ? 'backSide' : null);
      });
      try {
        if (!directHook || !uniforms || !withFramebufferCopies) return dispatch();
        // An object hook can copy before, between or after nested draws.
        // Node updates retain their own inner recorder for each physical draw.
        const first = capturedDraws.length;
        withFramebufferCopies(marker => {
          retainCopy(marker); (hookCopies ??= []).push(marker);
        }, dispatch);
        if (hookCopies) {
          if (capturedDraws.length === first) fail('HOOK', 'A framebuffer copy needs an active source draw');
          const last = capturedDraws.at(-1);
          capturedDraws[capturedDraws.length - 1] = Object.freeze({...last,
            nodeFramebufferAfterCopies: Object.freeze([...last.nodeFramebufferAfterCopies, ...hookCopies])});
        }
      } finally { renderer._handleObjectFunction = previous; }
    };
    if (!shadowPass) {
      const captureColor = (draw, side = null, transmissionBack = false) => {
        if (lifecycleDraw(draw)) return captureSource(draw, transmissionBack);
        if (!uniforms) return;
        let selectedBindings;
        if (draw.object.isBatchedMesh) {
          draw.object.onBeforeRender(renderer, root, camera, draw.geometry, draw.sourceMaterial, draw.sourceGroup);
          const doubleSide = draw.material.transparent === true && draw.material.side === three.DoubleSide &&
            draw.material.forceSinglePass === false;
          const sides = doubleSide ? [three.BackSide, three.FrontSide] : [draw.material.side];
          selectedBindings = prepareBatchBindings(draw, sides.map(colorSide => ({...draw.binding, colorSide, nodeProgram: null, raster: null,
            passId: doubleSide && colorSide === three.BackSide || transmissionBack ? 'backSide' : null})));
        } else if (side === null && draw.colorBindings.length === 1) {
          // Projection made a private packet per group. A single physical
          // draw can finish that packet in place. Split sides and replayed
          // bundle commands still need independent per-use records.
          draw.transmissionBack = false;
          return withBinding(draw.binding, () => captureDraw(draw));
        } else {
          selectedBindings = side === null ? draw.colorBindings : draw.colorBindings.filter(binding => binding.colorSide === side);
        }
        // Renderer.renderObject executes both sides consecutively for ordinary
        // alpha transparency. Each physical draw receives source NodeFrame
        // updates; its FRAME/RENDER markers still deduplicate shared nodes.
        for (const binding of selectedBindings)
          withBinding(binding, () => captureDraw({...draw, binding, transmissionBack}));
      };
      if (phase === 'opaque') {
        for (const draw of selected) captureColor(draw);
        return;
      }
      const doublePassDraws = selected.filter(draw => draw.transmissionDoublePass);
      if (!bundled && sortObjects && uniforms) doublePassDraws.sort((a, b) => a.transmissionBackOrder - b.transmissionBackOrder);
      // r186 _renderTransparents renders all transmissive back faces before
      // the complete transparent list. Every participating material already
      // has the selected side when any of that phase's node callbacks run.
      const sides = new Map(doublePassDraws.map(draw => [draw.sourceMaterial, draw.sourceMaterial.side]));
      try {
        for (const material of sides.keys()) material.side = three.BackSide;
        for (const draw of doublePassDraws) captureColor(draw, three.BackSide, true);
        for (const material of sides.keys()) material.side = three.FrontSide;
        for (const draw of selected)
          captureColor(draw, draw.transmissionDoublePass ? three.FrontSide : null);
      } finally {
        for (const [material, side] of sides) material.side = side;
      }
      return;
    }
    for (const draw of selected) {
      if (nativeLifecycle) { captureSource(draw); continue; }
      // Execute the pinned caster selector and Renderer.renderObject lifecycle
      // once per source list item. Its temporary shared override remains live
      // through native uniform/resource capture and is restored by the source.
      const previous = renderer._handleObjectFunction;
      renderer._handleObjectFunction = (object, material, scene, selectedCamera, lightsNode, group, clippingContext, passId = null) => {
        if (object !== draw.object || material !== draw.material || scene !== root || selectedCamera !== camera || group !== draw.sourceGroup)
          fail('SHADOW', 'A shadow callback changed the source draw selection');
        const binding = object.isBatchedMesh
          ? prepareBatchBindings(draw, [{...draw.shadowBindings[0], shadowSide: material.side, passId, nodeProgram: null, raster: null}])[0]
          : draw.shadowBindings.find(candidate => candidate.shadowSide === material.side);
        if (!binding || Object.entries(binding.shadowState).some(([key, value]) => material[key] !== value))
          fail('CHANGED', 'A shadow callback changed its admitted override structure; prepare the scene again');
        captureDraw({...draw, binding});
      };
      try {
        shadowPass.renderObject(draw.object, root, camera, draw.geometry, draw.sourceMaterial,
          draw.sourceGroup, null, null, null);
      } finally { renderer._handleObjectFunction = previous; }
    }
  };
  const capturedBundles = [];
  const capture = () => {
    // The backend fixes pass attachments after sorting, before any draw updates.
    if (uniforms) onBeginRender?.();
    // Source bundles update before the ordinary lists, while the backend
    // executes their recorded GPU commands after the ordinary scene draws.
    // Warm records retain physical draw order and ignore current list flags.
    if (uniforms) for (const selection of bundleSelections) {
      const first = capturedBundleDraws.length;
      if (selection.warm) {
        programs ??= getPrograms();
        for (const recorded of selection.entry.draws) {
          textureOwner ??= recorded.bundleTextureOwner;
          storageOwner ??= recorded.bundleStorageOwner;
          chargeBinding(recorded.binding);
          captureDraw({...recorded, bundleSelection: selection, bundleWarm: true});
        }
      } else {
        if (listEnabled('opaque')) capturePhase(selection.opaque, 'opaque', true);
        if (listEnabled('transparent')) capturePhase(selection.transparent, 'transparent', true);
      }
      // A later ordinary draw may invalidate this group. Record the source
      // version at the end of this bundle, not at the end of the scene.
      capturedBundles.push({selection, draws: capturedBundleDraws.slice(first),
        version: selection.warm ? selection.entry.version : selection.group.version});
    }
    phases.opaque = listEnabled('opaque');
    if (phases.opaque) capturePhase(opaque, 'opaque');
    phases.transparent = listEnabled('transparent');
    if (phases.transparent) capturePhase(translucent, 'transparent');
    // The source output transform renders an opaque quad after scene updates.
    // Capture this later decision separately from the accepted scene list.
    phases.output = listEnabled('opaque');
    if (sharedFogResources.length) {
      const refresh = () => {
        const replacements = new Map();
        for (const {resources, descriptor, context} of sharedFogResources) {
          let textures = replacements.get(resources.textures);
          if (!resources.textures.length) textures = NO_RESOURCES;
          else if (!textures) {
            textures = Object.freeze(resources.textures.map(binding => {
              const lease = resources.textureOwner.captureShared?.(binding.lease);
              if (!lease) return binding;
              textureUses.push(lease);
              return Object.freeze({...binding, lease});
            }));
            replacements.set(resources.textures, textures);
          }
          programs.retainFogResources(descriptor, context, Object.freeze({...resources, textures}));
        }
        // Source writes from later FULL draws also reach an earlier SHARED
        // binding before submission. Freeze that final accepted image here;
        // a subsequent queued frame must not change these selected pixels.
        for (let i = 0; i < capturedDraws.length; i++) {
          const textures = replacements.get(capturedDraws[i].nodeTextures);
          if (textures) capturedDraws[i] = Object.freeze({...capturedDraws[i], nodeTextures: textures});
        }
      };
      if (textureOwner) textureOwner.captureDispatch(refresh);
      else refresh();
    }
  };
  // A deferred request starts with its accepted selector, then source callbacks
  // may change it for this and subsequent draws. Never reinstall it per object.
  const previousOverride = root.overrideMaterial;
  const installOverride = nativeLifecycle && previousOverride !== overrideMaterial;
  if (installOverride) root.overrideMaterial = overrideMaterial;
  const previousDispatcher = renderer._currentRenderObjectFunction;
  renderer._currentRenderObjectFunction = renderObjectFunction || previousDispatcher || renderer.renderObject;
  if (lightsNode) {
    if (uniforms) lighting.beginRender(renderRoot);
    liveLights = acceptedLights.slice();
    lightsNode.setLights(liveLights);
  }
  let captureCompleted = false, fixedRoom;
  try {
    withThreeNativeCapture(renderer, (record, buffer) => {
      recordTexture = record; recordBuffer = buffer;
      // Fixed companions may sort before these native draws. Their reads are
      // not captured here, so this mixed pass cannot prove a compute prefix.
      if (fixedDrawCandidates) markThreeNativeDrawCaptured(renderer);
      capture();
      if (!uniforms) {
        if (!deferredCompilation && !compileInOrder) compileBindings(deferredHookBindings);
        const captureStorage = () => storageOwner ? storageOwner.captureDispatch(() => {}) : undefined;
        if (textureOwner) textureOwner.captureDispatch(captureStorage);
        else captureStorage();
      }
    }, destination);
    // A later FULL draw can upload a shared buffer before source submission.
    // Earlier SHARED draws and recorded bundles see those bytes, but keep
    // their uniforms, ranges and winding. Check each immutable view once.
    // A replaced allocation is a distinct binding, never a retroactive upload.
    let uploadedViews;
    for (let i = 0; i < capturedDraws.length; i++) {
      const draw = capturedDraws[i];
      if (!draw.nodeSharedGeometry || !draw.bundleGeometry) continue;
      const source = draw.bundleGeometry;
      let geometry = uploadedViews?.get(source.geometry);
      if (geometry === undefined) {
        geometry = source.refreshUploaded(true);
        (uploadedViews ??= new Map()).set(source.geometry, geometry);
        // All bytes belong to generations another draw already uploaded.
        if (geometry) {
          bundleGeometries.push(geometry); bytes += geometry.takeUploadedBytes();
          if (bytes > maxUniformBytes) fail('LIMIT', 'Native geometry exceeds the pending capture byte budget');
        }
      }
      if (!geometry) continue;
      const binding = Object.freeze({...draw.binding, programGeometry: geometry.geometry});
      compiledBindings.delete(draw.binding); compiledBindings.add(binding);
      capturedDraws[i] = Object.freeze({...draw, binding, bundleGeometry: geometry});
    }
    const storageHistory = storageOwner?.validate(storageUses);
    if (storageHistory) {
      const refreshedGeometries = new Map(), refreshedBindings = new Map(), refreshedDraws = new Map();
      const refreshDraw = draw => {
        if (refreshedDraws.has(draw)) return refreshedDraws.get(draw);
        if (!draw.bundleGeometry || !draw.nodeVertexStorage?.length) return draw;
        let geometry = refreshedGeometries.get(draw.bundleGeometry);
        if (geometry === undefined) {
          geometry = draw.bundleGeometry.refreshStorage(attribute => {
            for (const lease of draw.nodeVertexStorage) {
              const view = storageHistory.refreshVertexAttribute(lease, attribute);
              if (view !== null) return view;
            }
            return null;
          });
          refreshedGeometries.set(draw.bundleGeometry, geometry);
          if (geometry) bundleGeometries.push(geometry);
        }
        if (!geometry) return draw;
        let binding = refreshedBindings.get(draw.binding);
        if (!binding) {
          binding = Object.freeze({...draw.binding, programGeometry: geometry.geometry});
          refreshedBindings.set(draw.binding, binding);
          compiledBindings.delete(draw.binding); compiledBindings.add(binding);
        }
        // Replace metadata only. Every submitted vertex/shader use continues
        // to borrow the same GPU allocation, with the source's final ordered
        // uploads. Earlier queued renders retain their own immutable proofs.
        const refreshed = Object.freeze({...draw, binding, bundleGeometry: geometry});
        refreshedDraws.set(draw, refreshed); return refreshed;
      };
      for (let i = 0; i < capturedDraws.length; i++) capturedDraws[i] = refreshDraw(capturedDraws[i]);
      for (const bundle of capturedBundles) bundle.draws = bundle.draws.map(refreshDraw);
    }
    if (roomBackground) {
      fixedRoom = captureFixedGeometry();
      for (const lease of fixedRoom.bundleGeometries) bundleGeometries.push(lease);
      bytes += fixedRoom.bytes;
      if (bytes > maxUniformBytes) fail('LIMIT', 'Room and background exceed the pending capture byte budget');
    } else rememberFixedAttributes(phases, null, true);
    for (const {selection, draws: packets, version} of capturedBundles)
      bundles.commit(selection, packets, version);
    captureCompleted = true;
  } catch (error) {
    for (const lease of textureUses) textureOwner.release(lease);
    for (const lease of storageUses) storageOwner.release(lease);
    for (const lease of bundleGeometries) lease.release();
    throw error;
  } finally {
    if (lightsNode && uniforms) {
      // A thrown source callback leaves its visible light selection in place.
      // Release our nesting slot without undoing those already-issued effects.
      const failedLights = captureCompleted ? null : lightsNode.getLights();
      lighting.finishRender(renderRoot);
      if (!captureCompleted) lightsNode.setLights(failedLights);
    }
    renderer._currentRenderObjectFunction = previousDispatcher;
    if (installOverride && root.overrideMaterial === overrideMaterial) root.overrideMaterial = previousOverride;
  }
  let preparedAttributes = null, preparedBindings = null;
  // The source fixes its projected list before compilation. Keep its visible
  // selections available even while their shader construction is deferred.
  const acceptedBindings = Object.freeze(compileInOrder ? [...new Set(preparationBindings)] : [...compiledBindings]);
  const precompile = run => {
    const previous = renderer._isPreCompiling; renderer._isPreCompiling = true;
    try { return run(); } finally { renderer._isPreCompiling = previous; }
  };
  const initializeTexture = texture => {
    // Bindings.updateForRender uploads ordinary sampled images before
    // compile progress can repaint them. Keep live sources and GPU-owned
    // allocations on their existing frame and attachment paths.
    if (!texture?.isTexture || texture.isRenderTargetTexture || texture.isDepthTexture ||
        texture.isFramebufferTexture || texture.isStorageTexture || texture.isExternalTexture ||
        texture.isVideoTexture || texture.isHTMLTexture) return;
    precompile(() => renderer.initTexture(texture));
  };
  let publishedStorage = 0;
  const publishAttributes = () => {
    for (const attributes of preparedAttributes ?? []) attributes.install();
    // Publish at preparation's FIFO boundary. Unchanged upload versions retain
    // GPU-authored bytes, including the buffers shared by geometry compute.
    if (uniforms) {
      if (vertexStorageUses.length) storageOwner.withReads(storageUses, () => {});
    } else if (storageUses.length > publishedStorage) {
      // Each public compilation item can update a previously used buffer.
      // Never replay an earlier upload over a later callback's queue effects.
      storageOwner.withReads(storageUses.slice(publishedStorage), () => {});
      publishedStorage = storageUses.length;
    }
  };
  function* preparationSteps(updates, progress, privateOutput = false, pause = null) {
    let dirty = true;
    if (!uniforms && preparedAttributes === null) {
      preparedAttributes = []; const ready = [];
      for (const [index, binding] of preparationBindings.entries()) {
        // compileAsync assigns the range before building each pipeline. It
        // never calls getDrawParameters, so leave start and count untouched.
        if (updates) void binding.object.geometry.drawRange;
        if (binding.nodeProgram === null) {
          const building = withThreeNativeCapture(renderer, (record, buffer) => {
            recordTexture = record; recordBuffer = buffer;
            return compileBindings([binding], undefined, pause != null &&
              (typeof globalThis.self?.scheduler?.yield === 'function' || typeof requestAnimationFrame === 'function'));
          }, destination);
          if (building) yield building;
        }
        const updateNodes = updates && programs.hasCompilationUpdates?.(binding.nodeProgram);
        const updateContext = {...frameContext, ...(updateNodes ? {renderId: frame.renderId, frameId: frame.frameId, time: frame.time, deltaTime: frame.deltaTime} : {}),
          object: binding.object, material: binding.material, clippingContext: binding.clippingContext, captureVertexAttribute,
          indirectSource: binding, captureIndirect,
          ...(bundles ? {captureGeometry} : {})};
        withBinding(binding, () => {
          if (programs.sampledBindings) selectTextures(binding);
          // Public source compilation executes before -> geometry -> current;
          // raw graph/pipeline preparation remains inert. Keep the immutable
          // geometry upload before current callbacks can mutate its CPU arrays.
          const captured = updateNodes ? precompile(() => programs.captureDraw(binding.nodeProgram, updateContext)) : null;
          const attributes = updateNodes ? captured.attributes : programs.captureAttributes?.(binding.nodeProgram, updateContext);
          if (attributes) { preparedAttributes.push(attributes); attributes.install(); }
          if (!updateNodes) captureIndirectUpload(binding.object, binding.geometry);
          if (bundles) {
            const lease = captured?.bundleGeometry ?? captureGeometry(attributes?.geometry ?? binding.programGeometry,
              null, binding.nodeProgram.attributes, null, privateOutput ? {privateOutput} : programs.inputOwner?.(binding.nodeProgram));
            bundleGeometries.push(lease);
            ready.push(Object.freeze({...binding, programGeometry: lease.geometry}));
          } else ready.push(binding);
          // Bindings first initializes a new group in slot order. A node
          // update may already have selected a different texture for this
          // object. Apply that selection through the same upload history.
          if (updates) programs.select?.(binding.nodeProgram, initializeTexture, initializeStorage);
          if (updates && storageOwner)
            for (const input of captured?.storage ?? programs.storage(binding.nodeProgram))
              storageUses.push(storageOwner.capture(input.attribute, {writable: input.writable === true}));
          if (textureOwner?.prepareFramebuffer && !renderer._shaderEncodedOutput) {
            for (const input of captured?.textures ?? programs.textures(binding.nodeProgram)) {
              if (!input.isSampledTexture) continue;
              if (input.texture?.isFramebufferTexture)
                textureOwner.prepareFramebuffer(input.texture, input.texture.type, {initialize: true});
              else if (updates) initializeTexture(input.texture);
            }
          }
        });
        dirty = true;
        // Shared camera uniforms update at render frequency. Keep selecting
        // each object, but avoid rebuilding every preceding pipeline for
        // each matrix update. Preserve observable per-item boundaries.
        if (updates && (deferredCompilation || progress || index + 1 === preparationBindings.length || storageUses.length > publishedStorage ||
            updateNodes && programs.hasCompilationUpdates(binding.nodeProgram, true))) {
          preparedBindings = Object.freeze(ready.slice());
          publishAttributes(); yield; dirty = false;
          // Pinned compileAsync completes this object's pipeline and after
          // callbacks before advancing to the next render object. No await may
          // leave the renderer's precompilation flag installed.
          if (updateNodes) withBinding(binding, () => precompile(() => programs.after(binding.nodeProgram, updateContext)));
          progress?.(index + 1, preparationBindings.length);
        }
        // Graphics yields even after the last item. Keep this separate from
        // physical preparation so shared camera updates can stay batched.
        const turn = pause?.();
        if (turn) yield turn;
      }
      if (dirty) preparedBindings = Object.freeze(ready);
    }
    if (dirty) { publishAttributes(); yield; }
  }
  const nodeCompilation = !uniforms && preparationBindings.length > 0;
  rememberFixedAttributes(phases, fixedRoom?.fixedGeometries);
  // A failed admission must leave the former fixed route usable. Commit this
  // ownership only once the accepted draw captures and their histories exist.
  if (nativePrecisionScene && renderer) {
    let scenes = highPrecisionSceneHistory.get(renderer);
    if (!scenes) highPrecisionSceneHistory.set(renderer, scenes = new WeakSet());
    scenes.add(renderRoot);
  }
  // A native shadow pass owns the complete caster and receiver list. Removing
  // its trigger (e.g. a spotlight map) must not reopen fixed attribute uploads.
  if (nativeCompanionScene || nativeGeometryScene || nativeShadowScene) {
    let scenes = nativeSceneHistory.get(renderer);
    if (!scenes) nativeSceneHistory.set(renderer, scenes = new WeakSet());
    scenes.add(renderRoot);
  }
  return Object.freeze({...fixedRoom, objects, materialArrays, excludedObjects, visibility, nativeLights, replayLights, bundleObjects, sceneHierarchy, capturedHierarchy: hierarchy,
    get bundleGeometries() { return Object.freeze(bundleGeometries.slice()); },
    // The projected list was sorted before hooks expanded it. A second sort
    // by the detached objects' IDs would move their copies past the parent.
    sortObjects, sortCaptured: (customSort || nativeHooks) && uniforms, sceneEnvironmentNode, sceneFogNode, occlusionRequested, phases: Object.freeze(phases),
    get bindings() { return preparedBindings ?? acceptedBindings; }, draws: Object.freeze(capturedDraws), countedNativeDraws, bytes, visualSelection: finishVisualSelection(), background: backgroundMesh !== null,
    prepareAttributes(privateOutput) { for (const step of preparationSteps(false, null, privateOutput)) { /* no node updates */ } },
    ...(nodeCompilation ? {async compileAttributes(prepare, progress, pause) {
      for (const turn of preparationSteps(true, progress, false, pause)) await (turn ?? prepare());
    }} : {}),
    installAttributes() { for (const draw of capturedDraws) draw.nodeAttributes?.install(); },
    get textureOwner() { return textureOwner; }, textureUses: Object.freeze(textureUses),
    get storageOwner() { return storageOwner; },
    get storageUses() { return Object.freeze(storageUses.slice()); }});
}
