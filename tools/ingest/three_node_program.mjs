/** Native r186 TSL graphics preparation. The source WGSLNodeBuilder and NodeFrame
 * are retained helpers; this module constructs no renderer/backend and submits
 * no GPU commands. Descriptors preserve the builder's native bind groups.
 *
 * The profile is rigid/skinned/morphed meshes, source sprites, points and lines,
 * including source Line2NodeMaterial wide-line mesh expansion and VolumeNodeMaterial
 * raymarched scattering/emission,
 * InstancedBufferGeometry and CPU/storage-backed InstancedMesh objects, unlit
 * or Toon/Lambert/Phong/Standard/Physical node materials and corresponding
 * built-in materials with authored slots, ordinary or registered direct analytic
 * lights, source float/integer attributes, scalar/vector/matrix uniforms,
 * source bone palettes, authored typed uniform arrays and multiple uniform blocks per source group,
 * sampled 2D/data-array/3D/cube textures, native cube render-target color,
 * GPU-authored 2D/array/3D storage inputs, including lossless signed/unsigned texel loads,
 * target-owned depth comparisons and read-only
 * scalar/vector/matrix or flat-struct storage buffers, including fragment
 * atomic int/uint members alongside source-writable ordinary record fields.
 * Physical direct lighting retains the source DFG texture, clearcoat, sheen,
 * iridescence, anisotropy, retroreflection and source PMREM environment lighting.
 * Source Fog/FogExp2 and directional/spot/point Basic/PCF/VSM shadows retain
 * native material composition, including source Point/Sun VSM fallbacks.
 * Registered SunLight cascades and LightProbeGrid irradiance retain source nodes
 * and their update lifecycle; ShadowMaterial retains source receivers. Single-output source
 * RenderPipeline graphs retain their PassNode lifecycle and output context.
 * Named MRT outputs share native attachments and retain source graph construction.
 * ClippingGroup planes retain source union/intersection and alpha-to-coverage
 * composition. Physical transmission and dispersion retain source framebuffer
 * nodes and require the renderer's ordered scene-color copy owner. Backdrop
 * graphs retain source diffuse/alpha composition and per-node viewport copies.
 * Fragment integer atomics share compute storage. VSM retains the source moment and blur passes.
 * capture() is a logical-draw operation, never a
 * preparation retry: it runs source before/current updates and owns the bytes.
 * after() belongs after that draw has been accepted. Callers capture before any
 * asynchronous pipeline preparation and retain the resulting byte arrays.
 */
import {createThreeNodeAttributes, inspectThreeNodeStorageAttribute, inspectThreeNodeSharedAttribute} from './three_node_attributes.mjs';
import {isThreeSampledImage, nativeShaderTextureLayout} from './three_compute_textures.mjs';
import {inspectThreeNativeShadowFilter, inspectThreeNativeShadowGraph, captureThreeNativeShadowGraphs, installThreeNativeShadowTargets,
  registerThreeNativeShadow, updateThreeNativeShadow, withThreeNativeComputePrerequisites,
  assertThreeNativeTextureWrite} from './three_node_shadows.mjs';
import {inspectThreePipelineContext, inspectThreeLightingContext, inspectThreeNativePass,
  updateThreeNativePass, inspectThreeMRT, inspectThreeNativeCamera} from './three_node_passes.mjs';
import {inspectThreeNodeClipping, updateThreeNodeClipping, threeNodeClippingCacheKey,
  threeNodeClippingSource, releaseThreeNodeClipping} from './three_node_clipping.mjs';
import {createThreeNodeEffects} from './three_node_effects.mjs';
import {inspectThreeNativeBatch} from './three_node_batch.mjs';
import {createThreeNodeWireframes} from './three_node_wireframe.mjs';
import {registerNodePipelineSource, releaseNodePipelineSource} from './three_node_program_gpu.mjs';
import {threeNodeBuilderMaterialKey, cloneThreeNodeBuilderBindings} from './three_node_builder_cache.mjs';

export class ThreeNodeProgramError extends Error {
  constructor(code, message, options) {
    super(`THREE_NODE_PROGRAM_${code}: ${message}`, options);
    this.name = 'ThreeNodeProgramError'; this.code = `THREE_NODE_PROGRAM_${code}`;
  }
}
const fail = (code, message) => { throw new ThreeNodeProgramError(code, message); };
// r186 LightsNode caches each analytic node by light identity across
// builders and renderers. A later colorNode assignment cannot replace
// the uniform that node already constructed. Spot projectors key it separately.
const uniformLightColors = new WeakSet();
// The packer calls this only from the two verified r186 addon modules.
// Save methods at module evaluation, before a caller can replace a hook.
const clusteredLighting = new WeakMap();
export function registerClusteredLighting(Manager, Grid) {
  const snapshot = (prototype, names) => names.map(name => [name, prototype[name]]);
  clusteredLighting.set(Manager.prototype, {
    manager: snapshot(Manager.prototype, ['getNode', 'createNode', 'beginRender', 'finishRender']),
    grid: Grid.prototype, methods: snapshot(Grid.prototype, ['getLights', 'setupLightsNode',
      ...Object.getOwnPropertyNames(Grid.prototype).filter(name => name !== 'constructor')])
  });
}
export function usesClusteredLighting(manager) {
  return !!manager && clusteredLighting.has(Object.getPrototypeOf(manager));
}
const replacedMethod = (owner, methods) => methods.some(([name, method]) =>
  Object.hasOwn(owner, name) || materialDataProperty(owner, name) !== method);
function inspectClusterGrid(cluster, node) {
  if (!node || Object.getPrototypeOf(node) !== cluster.grid || replacedMethod(node, cluster.methods))
    fail('LIGHTS', 'Clustered lighting requires the original scene grid');
}
// Projection calls getNode and setLights before any program is selected.
export function sceneLightsNode(manager, root) {
  const cluster = manager && clusteredLighting.get(Object.getPrototypeOf(manager));
  if (cluster && replacedMethod(manager, cluster.manager))
    fail('LIGHTS', 'Clustered lighting requires the original manager');
  const node = manager?.getNode?.(root) ?? null;
  // r186 returns its ordinary default LightsNode for non-scene render roots.
  if (cluster && (root.isScene === true || root.isGroup === true)) inspectClusterGrid(cluster, node);
  return node;
}
export function selectedThreeLightColorNode(light) {
  return uniformLightColors.has(light) ? null : light?.colorNode;
}
const functionToString = Function.prototype.toString;
// Marks the native renderer's getTextureSampleData (three_compute.mjs).
const NATIVE_SAMPLE_DATA = Symbol.for('f3d.nativeSampleData');
function cacheKeyProperty(material) {
  for (let owner = material; owner; owner = Object.getPrototypeOf(owner)) {
    const property = Object.getOwnPropertyDescriptor(owner, 'customProgramCacheKey');
    if (property) return property;
  }
  return null;
}
/** Select effectful source cache keys without executing an application getter. */
export function hasThreeCustomProgramCacheKey(three, material) {
  if (!material) return false;
  const property = cacheKeyProperty(material);
  return !property || !Object.hasOwn(property, 'value') || property.value !==
    (material.isNodeMaterial === true ? three.NodeMaterial : three.Material).prototype.customProgramCacheKey;
}
function inspectLegacyCompileHook(material) {
  const descriptor = (value, key) => {
    for (let owner = value; owner; owner = Object.getPrototypeOf(owner)) {
      const property = Object.getOwnPropertyDescriptor(owner, key);
      if (property) return property;
    }
    return null;
  };
  const hook = descriptor(material, 'onBeforeCompile');
  if (!hook || !Object.hasOwn(hook, 'value') || typeof hook.value !== 'function')
    fail('HOOK', 'Native legacy compile hooks require ordinary function properties');
  // This intrinsic does not run callable Proxy traps. Refuse opaque functions
  // before inspecting properties that such a wrapper could intercept.
  if (/\{\s*\[native code\]\s*\}$/.test(functionToString.call(hook.value)))
    fail('HOOK', 'Opaque native legacy compile hooks require the source program cache-key lifecycle');
  // Material's default key calls .toString(); RenderObject also stringifies
  // enumerable hooks. Their bodies are inert, but custom primitive conversion
  // is an observable cache-key effect and cannot be silently skipped or replayed.
  const text = descriptor(hook.value, 'toString'), primitive = descriptor(hook.value, Symbol.toPrimitive);
  if (!text || !Object.hasOwn(text, 'value') || text.value !== functionToString ||
      primitive && (!Object.hasOwn(primitive, 'value') || primitive.value != null))
    fail('HOOK', 'Custom material hook stringification requires the source program cache-key lifecycle');
}
const SLOTS = new Set(['colorNode', 'positionNode', 'vertexNode', 'fragmentNode', 'opacityNode', 'alphaTestNode', 'maskNode', 'outputNode', 'mrtNode', 'aoNode', 'depthNode', 'lightsNode', 'geometryNode',
  // NodeMaterial.setupLighting adds an authored emissive term even on Basic.
  'backdropNode', 'backdropAlphaNode', 'emissiveNode']);
const SPRITE_SLOTS = new Set(['rotationNode', 'scaleNode']);
const POINT_SLOTS = new Set(['sizeNode']);
const DASH_SLOTS = new Set(['offsetNode', 'dashScaleNode', 'dashSizeNode', 'gapSizeNode']);
const VOLUME_FUNCTION_SLOTS = new Set(['scatteringNode', 'scatteringEmissiveNode']);
const PHONG_SLOTS = new Set(['shininessNode', 'specularNode']);
const STANDARD_SLOTS = new Set(['metalnessNode', 'roughnessNode', 'envNode']);
const PHYSICAL_SLOTS = new Set(['clearcoatNode', 'clearcoatRoughnessNode', 'clearcoatNormalNode',
  'sheenNode', 'sheenRoughnessNode', 'iridescenceNode', 'iridescenceIORNode', 'iridescenceThicknessNode',
  'anisotropyNode', 'retroreflectivityNode', 'iorNode', 'specularColorNode', 'specularIntensityNode',
  'transmissionNode', 'thicknessNode', 'attenuationDistanceNode', 'attenuationColorNode', 'dispersionNode',
  // MaterialX keeps these inputs alongside the anisotropy and base-color
  // graphs that already apply them. Inspect both without applying them twice.
  'anisotropyRotationNode', 'transmissionColorNode']);
const SSS_SLOTS = new Set(['thicknessColorNode', 'thicknessDistortionNode', 'thicknessAmbientNode',
  'thicknessAttenuationNode', 'thicknessPowerNode', 'thicknessScaleNode']);
const SHADOW_SLOTS = new Set(['castShadowPositionNode', 'castShadowNode', 'maskShadowNode',
  'receivedShadowPositionNode', 'receivedShadowNode']);
const GRAPH_SLOTS = [...SLOTS, ...SPRITE_SLOTS, ...POINT_SLOTS, ...DASH_SLOTS, 'normalNode', ...PHONG_SLOTS, ...STANDARD_SLOTS, ...PHYSICAL_SLOTS, ...SSS_SLOTS, ...SHADOW_SLOTS];
// Match WebGPUUtils: primitive type belongs to the object, not its material.
const topologyOf = (object, material) => object.isPoints === true ? 'points'
  : object.isLineSegments === true || object.isMesh === true && material.wireframe === true ? 'lines'
  : object.isLine === true ? 'line-strip' : 'triangles';
const primitiveLayout = (object, material) => {
  const topology = topologyOf(object, material), index = object.geometry.index;
  // The strip pipeline is chosen before the native uploader promotes a
  // public index. Its format must describe the eventual binding.
  return {topology, stripIndexFormat: topology === 'line-strip' && index ? 'uint32' : null,
    wireframe: object.isMesh === true && material.wireframe === true};
};
// These source material accessors lower to ordinary 2D texture bindings. AO and
// light maps additionally retain their exact source material lighting nodes.
// Environment maps use their separate source PMREM identity and context below.
const MATERIAL_MAPS = new Set(['map', 'alphaMap', 'matcap', 'emissiveMap', 'normalMap', 'bumpMap', 'displacementMap',
  'specularMap', 'specularIntensityMap', 'specularColorMap', 'roughnessMap', 'metalnessMap', 'gradientMap',
  'clearcoatMap', 'clearcoatRoughnessMap', 'clearcoatNormalMap', 'sheenColorMap', 'sheenRoughnessMap',
  'iridescenceMap', 'iridescenceThicknessMap', 'anisotropyMap', 'retroreflectivityMap', 'aoMap', 'lightMap',
  'transmissionMap', 'thicknessMap']);
// A retained r186 RenderObject does not scan unrelated families' inputs.
// Even a read of an absent slot can run an accessor installed after setup.
const litMaps = ['map', 'alphaMap', 'emissiveMap', 'normalMap', 'bumpMap', 'displacementMap', 'aoMap', 'lightMap'];
const litNodes = [...SLOTS, 'normalNode', ...SHADOW_SLOTS, 'envNode'];
// These slots select a graph at construction. RenderObjects.get() retains
// that graph until the source key changes. Pass selection, scene lights, backdrop
// and geometry dispatch still inspect their own live slots.
const constructionSlots = new Set(['colorNode', 'positionNode', 'vertexNode', 'opacityNode', 'alphaTestNode',
  'maskNode', 'outputNode', 'aoNode', 'depthNode', 'lightsNode', 'backdropAlphaNode', 'emissiveNode', 'normalNode', ...SHADOW_SLOTS]);
const litShaderFlags = new Set(['vertexColors', 'flatShading', 'normalMapType', 'dithering', 'toneMapped',
  'precision', 'shadowSide', 'alphaHash', 'fog', 'lights']);
const fixedShaderFields = new Set([...litShaderFlags, 'wireframe', 'envMap',
  'clippingPlanes', 'clipIntersection', 'clipShadows']);
export function hasFixedShaderValue(program, key) {
  return key === 'alphaTest' ? program.alphaTest === 0 : fixedShaderFields.has(key) && Object.hasOwn(program, key);
}
function litFamily(maps, nodes) {
  // RenderList checks transmissionNode even on non-transmissive families.
  // Only known, unused slots can be skipped. Extension inputs stay visible.
  const unused = new Set([...MATERIAL_MAPS, ...GRAPH_SLOTS].filter(slot =>
    slot !== 'transmissionNode' && !maps.includes(slot) && !nodes.includes(slot)));
  return {maps: Object.freeze(maps), nodes, unused, retainedNodes: nodes.filter(key => !constructionSlots.has(key))};
}
const toonInputs = litFamily([...litMaps, 'gradientMap'], litNodes);
const lambertInputs = litFamily([...litMaps, 'specularMap'], litNodes);
const phongInputs = litFamily(lambertInputs.maps, [...litNodes, ...PHONG_SLOTS]);
const standardInputs = litFamily([...litMaps, 'roughnessMap', 'metalnessMap'], [...litNodes, 'metalnessNode', 'roughnessNode']);
const physicalInputs = litFamily([...MATERIAL_MAPS].filter(slot => slot !== 'matcap' && slot !== 'gradientMap' && slot !== 'specularMap'),
  [...standardInputs.nodes, ...PHYSICAL_SLOTS]);
function litInputs(three, prototype) {
  if (!three?.MeshToonNodeMaterial) return;
  if (prototype === three.MeshToonNodeMaterial.prototype) return toonInputs;
  if (prototype === three.MeshLambertNodeMaterial.prototype) return lambertInputs;
  if (prototype === three.MeshPhongNodeMaterial.prototype) return phongInputs;
  if (prototype === three.MeshStandardNodeMaterial.prototype) return standardInputs;
  if (prototype === three.MeshPhysicalNodeMaterial.prototype) return physicalInputs;
}
export function unrelatedThreeLitInput(three, prototype, key) {
  return litInputs(three, prototype)?.unused.has(key) === true;
}
function litKeyInput(three, prototype, key) {
  const inputs = litInputs(three, prototype);
  return inputs && (litShaderFlags.has(key) || inputs.maps.includes(key));
}
export function hasLitShaderGetter(three, material) {
  if (!litInputs(three, Object.getPrototypeOf(material))) return false;
  if (Object.getOwnPropertyDescriptor(material, 'wireframe')?.get) return true;
  for (const key of litShaderFlags) if (Object.getOwnPropertyDescriptor(material, key)?.get) return true;
  return false;
}
// A later accessor on an unbound slot belongs to RenderObject's key
// comparison. Projection must not evaluate it before the draw's callbacks.
export function hasInactiveMapGetter(material, slots) {
  let getter = false;
  for (const name of slots) {
    const field = Object.getOwnPropertyDescriptor(material, name);
    if (field?.value != null) return false;
    if (field?.get) getter = true;
  }
  return getter;
}
const TYPES = new Set(['float', 'int', 'uint', 'bool', 'color', 'vec2', 'vec3', 'vec4', 'ivec2', 'ivec3', 'ivec4',
  'uvec2', 'uvec3', 'uvec4', 'bvec2', 'bvec3', 'bvec4', 'mat2', 'mat3', 'mat4']);
const nodeStates = new WeakMap();
const NODE_MATERIAL_CLASSES = ['NodeMaterial', 'MeshBasicNodeMaterial', 'MeshNormalNodeMaterial', 'MeshMatcapNodeMaterial',
  'MeshToonNodeMaterial', 'MeshLambertNodeMaterial', 'MeshPhongNodeMaterial', 'MeshStandardNodeMaterial',
  'MeshPhysicalNodeMaterial', 'MeshSSSNodeMaterial', 'ShadowNodeMaterial', 'SpriteNodeMaterial', 'PointsNodeMaterial',
  'LineBasicNodeMaterial', 'LineDashedNodeMaterial', 'Line2NodeMaterial', 'VolumeNodeMaterial'];
const MATERIAL_CONVERSIONS = new Map(['MeshBasic', 'MeshNormal', 'MeshMatcap', 'MeshToon', 'MeshLambert', 'MeshPhong',
  'MeshStandard', 'MeshPhysical', 'Shadow', 'Sprite', 'Points', 'LineBasic', 'LineDashed']
  .map(name => [`${name}Material`, `${name}NodeMaterial`]));
const materialFamilies = new WeakMap();
function nodeMaterialFamilies(three) {
  let families = materialFamilies.get(three);
  if (!families) {
    families = new Map(NODE_MATERIAL_CLASSES.filter(name => three[name]).map(name => [three[name].prototype, three[name]]));
    materialFamilies.set(three, families);
  }
  return families;
}
function materialProperty(object, name) {
  for (let owner = object; owner; owner = Object.getPrototypeOf(owner)) {
    const descriptor = Object.getOwnPropertyDescriptor(owner, name);
    if (descriptor) return descriptor;
  }
}
function materialDataProperty(object, name) {
  return materialProperty(object, name)?.value;
}
/** A source type key for retained routing, without invoking application getters. */
export function threeNativeMaterialExtensionKey(three, material) {
  const descriptor = materialProperty(material, 'type');
  if (descriptor && Object.hasOwn(descriptor, 'value')) return descriptor.value;
  if (descriptor?.get !== Object.getOwnPropertyDescriptor(three.NodeMaterial.prototype, 'type')?.get) return undefined;
  const type = materialProperty(materialDataProperty(material, 'constructor'), 'type');
  if (type && Object.hasOwn(type, 'value')) return type.value;
  if (typeof type?.get !== 'function') return undefined;
  for (const Native of nodeMaterialFamilies(three).values())
    if (type?.get === Object.getOwnPropertyDescriptor(Native, 'type')?.get) return type.get.call(Native);
}
/** Select source material extensions without constructing a converter or
 * invoking application cache keys, methods or property getters. */
export function hasThreeNativeMaterialExtension(three, material, library) {
  if (!three.Material || !(material instanceof three.Material)) return false;
  if (three.NodeMaterial && material instanceof three.NodeMaterial)
    return !nodeMaterialFamilies(three).has(Object.getPrototypeOf(material));
  const type = materialDataProperty(material, 'type'), source = three[type];
  if (!MATERIAL_CONVERSIONS.has(type) || Object.getPrototypeOf(material) !== source?.prototype) return true;
  const registry = materialDataProperty(library, 'materialNodes');
  if (!(registry instanceof Map)) return true;
  return Map.prototype.get.call(registry, type) !== three[MATERIAL_CONVERSIONS.get(type)] ||
    materialDataProperty(library, 'fromMaterial') !== three.StandardNodeLibrary.prototype.fromMaterial ||
    materialDataProperty(library, 'getMaterialNodeClass') !== three.StandardNodeLibrary.prototype.getMaterialNodeClass;
}

// Capture has checked every field of these private copies. Sealing prevents
// a data field becoming an accessor as well as a new *Node being installed.
// Never infer this proof from Object.isSealed on an application object.
const nodeFreeSnapshots = new WeakSet();
export function closeThreeNodeFreeSnapshot(snapshot) {
  nodeFreeSnapshots.add(Object.seal(snapshot));
}
export function isClosedThreeMaterialSnapshot(material) {
  return nodeFreeSnapshots.has(material);
}

/** True only for materials with an authored graphics slot. Default built-ins
 * continue through the existing fixed shader path. Admission is separate. */
export function hasThreeNodeProgram(material, three, retained = false) {
  if (material?.isMaterial !== true || isClosedThreeMaterialSnapshot(material)) return false;
  const inputs = three?.MeshToonNodeMaterial && litInputs(three, Object.getPrototypeOf(material));
  return Object.keys(material).some(key => key.endsWith('Node') && !inputs?.unused.has(key) &&
    !(retained === true && inputs && constructionSlots.has(key)) && material[key] != null);
}

/** Built-in media maps need the same immutable queued frames as authored nodes. */
export function hasThreeNativeMedia(material, three) {
  return hasThreeNativeTexture(material, texture => texture?.isVideoTexture === true || texture?.isVideoFrameTexture === true, three);
}

/** Test only the source material's admitted map slots, without traversing
 * arbitrary user properties or requiring an authored NodeMaterial slot. */
export function hasThreeNativeTexture(material, matches, three) {
  if (material?.isMaterial !== true) return false;
  const inputs = three && litInputs(three, Object.getPrototypeOf(material));
  for (const slot of inputs?.maps ?? MATERIAL_MAPS)
    if (matches(material[slot])) return true;
  return false;
}

// Only the original frozen API consumes a draw context synchronously.
// A wrapper may retain it, and a rebuilt effect keys its replacement by it.
const effectRebuildsByOwner = new WeakMap();
export function canReuseThreeDrawContext(programs, context) {
  return effectRebuildsByOwner.get(programs)?.has(context) === false;
}

export function usesThreeSourceGeometryAndUniforms(programs, descriptor, geometry) {
  const state = nodeStates.get(descriptor);
  return state !== undefined && state.owner === programs && !state.retired &&
    state.geometry === geometry && state.sourceGeometryAndUniforms;
}

export function createThreeNodePrograms({three, renderer, snapshotSharedUniform, shareInstanceAttributes = false,
  maxPrograms = 4096, maxNodes: requestedMaxNodes,
  maxShaderBytes = 16 * 1024 * 1024, maxUniformBytes = 256 * 1024, maxAttributeBytes = 64 * 1024 * 1024, maxBindGroups = 4} = {}) {
  if (three?.REVISION !== '186' || typeof three.WGSLNodeBuilder !== 'function' ||
      typeof renderer?._nodes?.nodeFrame?.updateNode !== 'function')
    fail('SOURCE', 'Supply the pinned r186 namespace and the renderer NodeFrame');
  // r186 expands procedural materials, SunLight cascades and environment
  // sampling into a larger graph. The skyscraper alone reaches 8,789 nodes
  // during resource discovery. An explicit limit applies to both walks.
  const maxNodes = requestedMaxNodes === undefined ? 8192 : requestedMaxNodes;
  const maxGeneratedNodes = requestedMaxNodes === undefined ? 16384 : maxNodes;
  for (const [name, value] of Object.entries({maxPrograms, maxNodes, maxShaderBytes, maxUniformBytes, maxAttributeBytes, maxBindGroups}))
    if (!Number.isSafeInteger(value) || value < 1) fail('LIMIT', `Invalid ${name}`);
  const frame = renderer._nodes.nodeFrame, cache = new WeakMap(), entries = new Set();
  // NodeFrame owns frequency and reference selection. Even reading an update
  // method can run a getter, including on a node already updated this render.
  const updateNodes = state => {
    const checkEnvironment = state.pmremNodes.length > 0 || (!state.sharedBuilder && state.environment != null);
    for (const node of state.builder.updateNodes) {
      frame.updateNode(node);
      if (checkEnvironment) checkPMREM(state);
    }
  };
  const effects = createThreeNodeEffects(three, renderer, {fail});
  const inspectRendererContext = (code = 'GRAPH', matrixValues = true) =>
    inspectThreeLightingContext(three, renderer.contextNode, code, matrixValues, renderer, effects.inspectPipelineState);
  function rendererContextKeys(code = 'GRAPH') {
    const field = Object.getOwnPropertyDescriptor(renderer, 'contextNode');
    if (field && 'value' in field) return inspectRendererContext(code, 'both');
    // Preserve the source read order and short-circuits for an authored getter.
    return {signature: inspectRendererContext(code), get cache() { return inspectRendererContext(code, false); }};
  }
  const physicalPrototypes = [three.MeshPhysicalNodeMaterial.prototype,
    ...(three.MeshSSSNodeMaterial ? [three.MeshSSSNodeMaterial.prototype] : [])];
  const standardPrototypes = [three.MeshStandardNodeMaterial.prototype, ...physicalPrototypes];
  const basicEnvironmentPrototypes = [three.MeshBasicNodeMaterial.prototype, three.MeshLambertNodeMaterial.prototype,
    three.MeshPhongNodeMaterial.prototype];
  const normalPrototypes = [three.MeshNormalNodeMaterial.prototype, three.MeshMatcapNodeMaterial.prototype];
  const primitivePrototypes = [three.PointsNodeMaterial, three.LineBasicNodeMaterial, three.LineDashedNodeMaterial,
    three.Line2NodeMaterial]
    .filter(Boolean).map(Type => Type.prototype);
  const primitiveExtensionPrototypes = [three.SpriteNodeMaterial, three.PointsNodeMaterial,
    three.LineBasicNodeMaterial, three.LineDashedNodeMaterial].filter(Boolean).map(Type => Type.prototype);
  const plainLitPrototypes = [three.MeshToonNodeMaterial.prototype, three.MeshLambertNodeMaterial.prototype,
    three.MeshPhongNodeMaterial.prototype];
  const plainMapPrototypes = [...plainLitPrototypes, three.MeshBasicNodeMaterial.prototype, three.MeshMatcapNodeMaterial.prototype];
  const sourceMapPrototypes = new Set(plainMapPrototypes), classicReceiverPrototypes = new Set();
  for (const [source, target] of MATERIAL_CONVERSIONS) {
    if (three[source] && plainMapPrototypes.includes(three[target]?.prototype)) sourceMapPrototypes.add(three[source].prototype);
    if (three[source] && (source === 'MeshBasicMaterial' || plainLitPrototypes.includes(three[target]?.prototype)))
      classicReceiverPrototypes.add(three[source].prototype);
  }
  const litPrototypes = [...plainLitPrototypes, three.ShadowNodeMaterial.prototype, ...standardPrototypes,
    ...(three.VolumeNodeMaterial ? [three.VolumeNodeMaterial.prototype] : [])];
  const spotLightClasses = new Set([three.SpotLight, three.IESSpotLight, three.ProjectorLight].filter(Boolean));
  const sharedLightClasses = new Map([
    [three.DirectionalLight, three.DirectionalLightNode], [three.AmbientLight, three.AmbientLightNode],
    [three.HemisphereLight, three.HemisphereLightNode], [three.PointLight, three.PointLightNode],
  ]);
  function rememberUniformLightColors(nodes) {
    for (const node of nodes) {
      if (node.light && sharedLightClasses.get(Object.getPrototypeOf(node.light).constructor) === Object.getPrototypeOf(node).constructor &&
          node.colorNode instanceof three.UniformNode && materialDataProperty(node.colorNode, 'value') === node.color)
        uniformLightColors.add(node.light);
    }
  }
  const lightClassIds = new WeakMap();
  let lightClassSerial = 0;
  const environmentNodes = new WeakMap(), sceneEnvironmentNodes = new WeakMap(), environmentAtlases = new WeakMap(), uniformBuffers = new WeakMap(), fogNodes = new WeakMap();
  const generatedAttributes = createThreeNodeAttributes(three, {maxBytes: maxAttributeBytes, fail});
  const wireframes = createThreeNodeWireframes(three, {maxBytes: maxAttributeBytes, fail});
  const bundleGeometryRecords = new Set();
  const fogResourceRecords = new Set();
  const instanceArrays = new WeakMap(), sourceIds = new WeakMap(); let sourceSerial = 0;
  const materialViews = new WeakMap(), materialExtensions = new WeakSet(), extensionMaterialTypes = new Set();
  const families = nodeMaterialFamilies(three);
  const sourceMaterialPrototypes = new Set([three.Material.prototype, ...families.keys(),
    ...[...MATERIAL_CONVERSIONS.keys()].map(name => three[name]?.prototype).filter(Boolean)]);
  // r186 NodeMaterial declares `set type(_value) { /* */ }`: copying a source
  // material's type into a view calls it without any effect.
  const typeSetter = Object.getOwnPropertyDescriptor(three.NodeMaterial.prototype, 'type')?.set;
  const inertTypeSetter = typeof typeSetter === 'function' &&
    /^set type\(\s*_value\s*\)\s*\{\s*(?:\/\*\s*\*\/)?\s*\}$/.test(Function.prototype.toString.call(typeSetter)) ? typeSetter : null;
  const inertViewType = view => {
    if (inertTypeSetter === null || Object.hasOwn(view, 'type')) return false;
    for (let owner = Object.getPrototypeOf(view); owner !== null; owner = Object.getPrototypeOf(owner))
      if (Object.hasOwn(owner, 'type')) return Object.getOwnPropertyDescriptor(owner, 'type').set === inertTypeSetter;
    return false;
  };
  const sourceMaterialAccessors = new Map();
  for (const prototype of sourceMaterialPrototypes)
    for (const [name, descriptor] of Object.entries(Object.getOwnPropertyDescriptors(prototype)))
      if (!Object.hasOwn(descriptor, 'value')) {
        let accessors = sourceMaterialAccessors.get(name);
        if (!accessors) sourceMaterialAccessors.set(name, accessors = []);
        accessors.push(descriptor);
      }
  const materialPrototype = material => {
    for (let prototype = Object.getPrototypeOf(material); prototype; prototype = Object.getPrototypeOf(prototype))
      if (families.has(prototype)) return prototype;
    return null;
  };
  // Ordinary opaque Basic/Toon/Lambert/Phong/Standard/Physical materials share
  // source builder state. Other profiles retain their per-object owners.
  const sharedBuilders = new Map(), builderContexts = new Map();
  const customKeyCache = new WeakMap(), customKeyRecords = new Set();
  const builderCallKeys = new WeakMap(), defaultBuilderCallKeys = new WeakMap(), builderLightNodes = new WeakMap();
  const defaultBuilderLights = three.TSL.lights([]);
  const shaderPairs = new Map();
  let disposed = false, shaderBytes = 0, serial = 0;
  function retainShaders(pair) {
    if (pair.references++ !== 0) return;
    let fragments = shaderPairs.get(pair.vertex);
    if (!fragments) shaderPairs.set(pair.vertex, fragments = new Map());
    fragments.set(pair.fragment, pair); shaderBytes += pair.bytes;
  }
  function releaseShaders(pair) {
    if (--pair.references !== 0) return;
    const fragments = shaderPairs.get(pair.vertex);
    fragments.delete(pair.fragment);
    if (fragments.size === 0) shaderPairs.delete(pair.vertex);
    shaderBytes -= pair.bytes;
  }
  // Source Pipelines caches each stage independently. A prepared descriptor
  // (for example, a hidden object's debug shader) owns no selected bindings.
  const stages = {vertex: new Map(), fragment: new Map()}, groupUsers = new WeakMap();
  function beginSelection(descriptor) {
    const state = stateOf(descriptor);
    if (state.selection && state.selection.descriptor !== descriptor) releaseSelection(state);
    return state;
  }
  function select(descriptor, initializeTexture, initializeStorage) {
    const {info} = renderer;
    if (!info?.memoryMap || renderer._shaderEncodedOutput) return;
    const state = beginSelection(descriptor);
    if (state.selection || state.retired) return;
    const selection = state.selection = {descriptor, bindings: state.bindings, stages: [], groupCount: 0};
    try {
      for (const group of state.bindings) {
        const count = groupUsers.get(group) ?? 0;
        groupUsers.set(group, count + 1);
        selection.groupCount++;
        if (!count) for (const binding of group.bindings) {
          if (binding.isUniformBuffer) info.createUniformBuffer(binding);
          else if (binding.isSampledTexture) initializeTexture?.(binding.texture);
          else if (binding.isStorageBuffer) initializeStorage?.(binding.attribute, binding.nodeUniform.isAtomic === true);
          if (state.retired) return;
        }
      }
      for (const stage of ['vertex', 'fragment']) {
        const code = descriptor[stage];
        let program = stages[stage].get(code);
        if (!program) {
          program = {stage, code, name: state.material.name, usedTimes: 0};
          stages[stage].set(code, program);
        }
        selection.stages.push(program);
        if (!program.usedTimes++) info.createProgram(program);
        if (state.retired) return;
      }
    } catch (error) {
      releaseSelection(state);
      throw error;
    }
  }
  function releaseSelection(state) {
    const selection = state.selection;
    if (!selection) return;
    state.selection = null;
    const {info} = renderer;
    for (const program of selection.stages) if (--program.usedTimes === 0) {
      stages[program.stage].delete(program.code);
      if (info.memoryMap.has(program)) info.destroyProgram(program);
    }
    for (let i = 0; i < selection.groupCount; i++) {
      const group = selection.bindings[i];
      const count = groupUsers.get(group) - 1;
      if (count) groupUsers.set(group, count);
      else {
        groupUsers.delete(group);
        for (const binding of group.bindings)
          if (binding.isUniformBuffer && info.memoryMap.has(binding)) info.destroyUniformBuffer(binding);
      }
    }
  }
  const live = () => { if (disposed) fail('DISPOSED', 'Native node program preparation is disposed'); };
  const litMaterial = material => litPrototypes.includes(materialPrototype(material));
  // Basic uses the lighting context for AO and its PI-scaled light map.
  const lightingMaterial = material => litMaterial(material) ||
    materialPrototype(material) === three.MeshBasicNodeMaterial.prototype;
  function inspectMaterialAccessors(material) {
    for (let owner = material; owner && !sourceMaterialPrototypes.has(owner); owner = Object.getPrototypeOf(owner))
      for (const [name, property] of Object.entries(Object.getOwnPropertyDescriptors(owner))) {
        if (Object.hasOwn(property, 'value')) continue;
        // setDefaultValues copies these exact source accessors onto the
        // application's subclass prototype. They remain ordinary source data.
        if (sourceMaterialAccessors.get(name)?.some(source => source.get === property.get && source.set === property.set)) continue;
        // Physical's constructor defines this nonenumerable instance accessor.
        // Neither conversion, preflight nor the source material key reads it.
        if (owner === material && name === 'reflectivity' && !property.enumerable) continue;
        fail('HOOK', 'Native material extensions require ordinary data properties and methods, not application accessors');
      }
    const type = materialProperty(materialDataProperty(material, 'constructor'), 'type');
    if (type?.get && ![...families.values()].some(Native => Object.getOwnPropertyDescriptor(Native, 'type')?.get === type.get))
      fail('HOOK', 'Native material extensions require a data-valued or inherited source static type');
  }
  function retainedMaterialPrototype(material, object, context) {
    const passes = cache.get(object)?.get(material), chain = builderScope(context).chain;
    const entry = passes?.get(chain) ?? passes?.get(context.passId ?? null);
    return entry && nodeStates.get(entry.descriptor)?.preparedPrototype;
  }
  function materialExtension(material) {
    return materialExtensions.has(material) || !(material instanceof three.NodeMaterial) &&
      extensionMaterialTypes.has(threeNativeMaterialExtensionKey(three, material)) ||
      hasThreeNativeMaterialExtension(three, material, renderer.library);
  }
  // Admission can run during projection, on a cache hit or on a discarded
  // draw. Even a built-in NodeMaterial constructor spends a public Material.id
  // and UUID. Only the real builder may invoke NodeLibrary.fromMaterial.
  // Keep the pinned family predicates and admission defaults on a private
  // view. All authored fields come from the same enumerable copy below.
  function materialAdmissionView(prototype) {
    // These node-only families have no r186 plain counterpart to supply
    // their defaults (including SSS graph nodes). A custom registration
    // based on one still needs the original built-in family view.
    if (prototype === three.MeshSSSNodeMaterial?.prototype || prototype === three.VolumeNodeMaterial?.prototype ||
        prototype === three.Line2NodeMaterial?.prototype) return new (families.get(prototype))();
    const view = Object.create(prototype);
    for (let owner = prototype; families.has(owner); owner = Object.getPrototypeOf(owner))
      view['is' + families.get(owner).type] = true;
    const sprite = view.isSpriteNodeMaterial === true;
    Object.assign(view, {lights: lightingMaterial(view), fog: true, alphaToCoverage: false,
      side: three.FrontSide, transparent: sprite || view.isShadowNodeMaterial === true,
      depthWrite: true, depthTest: true, _alphaTest: 0, version: 0});
    if (sprite) Object.assign(view, {isSpriteMaterial: true, _useSizeAttenuation: true, rotation: 0});
    if (view.isLineDashedNodeMaterial) view.dashOffset = 0;
    if (view.isMeshPhysicalNodeMaterial) {
      // The use* getters distinguish a null override from undefined. Before
      // the first conversion setDefaultValues has yet to install the source
      // accessors on the node prototype. Read them locally, leaving it alone.
      for (const slot of PHYSICAL_SLOTS) view[slot] = null;
      for (const [key, descriptor] of Object.entries(Object.getOwnPropertyDescriptors(three.MeshPhysicalMaterial.prototype)))
        if (descriptor.get && !(key in view)) Object.defineProperty(view, key, descriptor);
    }
    return view;
  }
  function prepareMaterial(material, preparedPrototype = null) {
    if (material instanceof three.NodeMaterial) return material;
    if (!(material instanceof three.Material) ||
        renderer.library.fromMaterial !== three.StandardNodeLibrary.prototype.fromMaterial ||
        renderer.library.getMaterialNodeClass !== three.StandardNodeLibrary.prototype.getMaterialNodeClass)
      fail('MATERIAL', 'Native source materials require the pinned node-library conversion and class lookup');
    let prototype = preparedPrototype;
    if (!prototype) {
      const Native = renderer.library.getMaterialNodeClass(material.type);
      prototype = Native?.prototype;
      if (prototype) inspectMaterialAccessors(prototype);
      while (prototype && !families.has(prototype)) prototype = Object.getPrototypeOf(prototype);
    }
    if (!prototype) fail('MATERIAL', 'Native source materials require a registered NodeMaterial class');
    let views = materialViews.get(material), record = views?.get(prototype);
    if (!record) {
      const view = materialAdmissionView(prototype);
      record = {view, prototype, defaults: new Map(Object.entries(view)), keys: new Set()};
      if (!views) materialViews.set(material, views = new Map());
      views.set(prototype, record);
    }
    // Match NodeLibrary.fromMaterial's enumerable-property copy without making
    // a new material on every admission/cache lookup. Reset removed properties
    // to source defaults; otherwise deleting an authored slot would retain it.
    // When the previous copy left every key as a plain writable own field of
    // the view (or the inert source type setter), an unchanged key sequence
    // needs only the stores that differ: storing an identical value into such
    // a field, or calling that empty setter, is not observable.
    if (record.plain && (!record.inertType || inertViewType(record.view))) {
      const {list, view} = record;
      let index = 0, same = true;
      for (const key in material) {
        if (list[index] !== key) { same = false; break; }
        const value = material[key];
        if (!(key === 'type' && record.inertType) && !Object.is(view[key], value)) view[key] = value;
        index++;
      }
      if (same && index === list.length) { view.version = material.version; return view; }
    }
    const keys = new Set();
    for (const key in material) { record.view[key] = material[key]; keys.add(key); }
    for (const key of record.keys) if (!keys.has(key)) {
      if (record.defaults.has(key)) record.view[key] = record.defaults.get(key);
      else delete record.view[key];
    }
    // Native setters such as SpriteNodeMaterial.sizeAttenuation can advance
    // this private view while copying. The original material owns invalidation.
    record.view.version = material.version;
    record.keys = keys;
    record.list = [...keys];
    record.inertType = keys.has('type') && inertViewType(record.view);
    record.plain = record.list.every(key => {
      if (key === 'type' && record.inertType) return true;
      const descriptor = Object.getOwnPropertyDescriptor(record.view, key);
      return descriptor !== undefined && Object.hasOwn(descriptor, 'value') && descriptor.writable === true;
    });
    return record.view;
  }
  const rawUniformBuffer = node => node instanceof three.BufferNode && !node.isStorageBufferNode && !node.isArrayBufferNode;
  const managedUniformBuffer = node => node instanceof three.UniformArrayNode && node.isArrayBufferNode === true;
  const nativeUniformBuffer = node => rawUniformBuffer(node) || managedUniformBuffer(node);
  function sourceId(value) {
    if (value === null || (typeof value !== 'object' && typeof value !== 'function')) return value;
    let id = sourceIds.get(value); if (id === undefined) { id = ++sourceSerial; sourceIds.set(value, id); }
    return id;
  }
  function inspectAttributeInput(node, object) {
    if (node.value?.isStorageBufferAttribute || node.value?.isStorageInstancedBufferAttribute) {
      inspectThreeNodeStorageAttribute(three, node.value, fail);
      if (node.attribute !== node.value || node.bufferOffset !== 0 || node.bufferStride !== 0)
        fail('ATTRIBUTE', 'Native storage vertex inputs require the source scalar/vector attribute without interleaved conversion');
      return;
    }
    if ([Float32Array, Int32Array, Uint32Array, Int8Array, Uint8Array, Int16Array, Uint16Array].includes(node.value?.constructor)) return;
    const inputs = object?.isInstancedMesh ? [object.instanceMatrix, object.instanceColor] : [];
    const value = node.value;
    // Raw arrays receive a private owner from BufferAttributeNode. Instance.js
    // also constructs separate color/interleaved owners from admitted CPU
    // instance arrays. Public geometry owners need residency shared across all
    // geometry routes; copying them here would consume their partial ranges
    // without preserving an ordinary attribute alias's GPU-visible history.
    // r186's vec4 factory leaves node.instanced false for the matrix columns;
    // their InstancedInterleavedBuffer is the authoritative instancing marker.
    const instanced = node.instanced === true ||
      value instanceof three.InstancedInterleavedBuffer && value.isInstancedInterleavedBuffer === true;
    const derivedInstance = instanced && !inputs.includes(value) &&
      (value instanceof three.InstancedBufferAttribute || value instanceof three.InstancedInterleavedBuffer) &&
      inputs.some(input => input instanceof three.InstancedBufferAttribute && !input.isStorageInstancedBufferAttribute &&
        value.array === input.array);
    // Instance.js caches the interleaved matrix and RGB attributes by public
    // owner across shadow and camera programs. Capture each derived owner's
    // versions and ranges through the scene uploader. Two wrappers over the
    // same array still have independent histories. Standalone captures keep
    // their own packets when there is no scene uploader.
    if (derivedInstance) return shareInstanceAttributes && (value instanceof three.InstancedInterleavedBuffer
      ? node.attribute === null || node.attribute?.data === value
      : node.attribute === value && value.itemSize === 3 && value.array === inputs[1]?.array);
    // Public BufferAttributeNode inputs retain their original upload owner.
    // The scene's geometry capture already shares version/range history with
    // ordinary attributes and other render objects; a private generated copy
    // here would consume the same ranges twice or expose unrequested CPU edits.
    // The source matrix factory splits public itemSize 9/16 wrappers into
    // vector columns of one cached InterleavedBuffer. That derived owner, not
    // the original wrapper, owns upload versions and ranges. Preserve the same
    // private history as a raw-array matrix; sharing the wrapper would observe
    // needsUpdate/ranges that the source builder never consumes.
    const matrixWidth = value instanceof three.BufferAttribute && (value.itemSize === 9 ? 3 : value.itemSize === 16 ? 4 : 0);
    if (matrixWidth && node.bufferType === `vec${matrixWidth}` &&
        node.bufferStride === value.itemSize && Number.isSafeInteger(node.bufferOffset) &&
        node.bufferOffset >= 0 && node.bufferOffset < value.itemSize && node.bufferOffset % matrixWidth === 0 &&
        (node.attribute === null || node.attribute instanceof three.InterleavedBufferAttribute &&
          node.attribute.data?.array === value.array))
      return false;
    if (value instanceof three.BufferAttribute && value.itemSize <= 4 && node.attribute === value ||
        value instanceof three.InterleavedBuffer && (node.attribute === null || node.attribute?.data === value))
      return true;
    fail('ATTRIBUTE', 'Native generated streams require raw f32/integer arrays, source buffer attributes or source interleaved buffers');
  }
  function attributeSignature(nodes, object) {
    if (!nodes.length) return '[]';
    return JSON.stringify(nodes.map(node => {
      const shared = inspectAttributeInput(node, object) === true;
      const attribute = node.attribute, owner = attribute?.isInterleavedBufferAttribute ? attribute.data : attribute;
      const array = owner?.array, inputArray = ArrayBuffer.isView(node.value) ? node.value : node.value?.array;
      if (owner?.isStorageBufferAttribute || owner?.isStorageInstancedBufferAttribute) {
        const shape = inspectThreeNodeStorageAttribute(three, owner, fail);
        return [node.id, node.nodeType, node.bufferType, node.bufferStride, node.bufferOffset, node.instanced, node.usage,
          sourceId(node.value), sourceId(attribute), shape.signature];
      }
      if (!attribute || !array || inputArray !== array)
        fail('CHANGED', 'Native buffer attribute nodes must retain their source backing array; replace the node or instance attribute');
      const scalar = shared ? inspectThreeNodeSharedAttribute(three, attribute, fail).scalar : array.constructor;
      return [node.id, node.nodeType, node.bufferType, node.bufferStride, node.bufferOffset, node.instanced, node.usage,
        sourceId(node.value), sourceId(attribute), sourceId(owner), shared ? scalar.name : sourceId(array), array.length,
        shared ? array.length * scalar.BYTES_PER_ELEMENT : array.byteLength,
        attribute.count, attribute.itemSize, attribute.normalized, attribute.gpuType, attribute.isInterleavedBufferAttribute,
        attribute.offset, attribute.isInstancedBufferAttribute, owner.stride, owner.meshPerAttribute,
        owner.isInstancedInterleavedBuffer, owner.usage];
    }));
  }
  const namedAttributeId = attribute => attribute?.isInterleavedBufferAttribute ? attribute.data?.uuid : attribute?.id;
  function geometryMetadata(builder, geometry, object, pinNamed = false) {
    const generated = [], named = [];
    const attributes = builder.getAttributesArray().map((attribute, location) => {
      const vector = /^(?:(u|i)?vec([234])|(float|int|uint))$/.exec(attribute.type);
      const components = vector ? Number(vector[2] ?? 1) : 0;
      const scalar = vector?.[1] === 'u' || vector?.[3] === 'uint' ? 'uint'
        : vector?.[1] === 'i' || vector?.[3] === 'int' ? 'int' : 'float';
      const node = attribute.node, source = node?.attribute ?? geometry.attributes[attribute.name];
      const storage = source?.isStorageBufferAttribute || source?.isStorageInstancedBufferAttribute;
      const padded = storage && source.itemSize === 4 && components === 3;
      if (!components || !source || source.itemSize !== components && !padded ||
          node && !(node instanceof three.BufferAttributeNode))
        fail('ATTRIBUTE', `Native node attribute ${attribute.name} requires a matching scalar/vector geometry attribute`);
      const inputArray = ArrayBuffer.isView(node?.value) ? node.value : node?.value?.array;
      if (inputArray && !storage) {
        // Preserve the source scalar type even when the general uploader could
        // convert it to the type requested by the authored shader.
        const integer = source.normalized !== true && source.isFloat16BufferAttribute !== true;
        const expected = integer && [Uint8Array, Uint16Array, Uint32Array].includes(inputArray.constructor) ? 'uint'
          : integer && [Int8Array, Int16Array, Int32Array].includes(inputArray.constructor) ? 'int' : 'float';
        if (scalar !== expected)
          fail('ATTRIBUTE', `Native generated attribute ${attribute.name} scalar type must match its source array`);
      }
      if (!node?.attribute) {
        named.push([attribute.name, namedAttributeId(source), source]);
        if (pinNamed && inspectThreeNodeSharedAttribute(three, source, fail).instanced &&
            geometry.isInstancedBufferGeometry !== true)
          fail('ATTRIBUTE', 'Shared named instance inputs require source InstancedBufferGeometry');
      }
      if (node || storage || pinNamed) generated.push({name: attribute.name, attribute: source,
        shared: node ? inspectAttributeInput(node, object) === true : !storage});
      return Object.freeze({name: attribute.name, location, locations: 1, components, scalar});
    });
    return {attributes, generated, named};
  }
  const sharedAttributeOwners = generated => [...new Set(generated.filter(source => source.shared).map(({attribute}) =>
    attribute.isInterleavedBufferAttribute ? attribute.data : attribute))];
  function namedAttributesMatch(state) {
    return !state.namedAttributes || state.namedAttributes.every(([name, id]) => namedAttributeId(state.geometry.attributes[name]) === id);
  }
  function selectGeometryAttributes(state) {
    if (!state.namedSelectionPending) return;
    // Before the first source getAttributes, even another view of the same
    // interleaved UUID becomes the selected attribute. Warm draws retain the
    // prior view until RenderObjects detects a different owner identity.
    if (!namedAttributesMatch(state) || state.namedAttributes.some(([name, , attribute]) =>
      state.geometry.attributes[name] !== attribute)) {
      const {generated, named} = geometryMetadata(state.builder, state.geometry, state.object, true);
      const token = {};
      generatedAttributes.register(token, state.geometry, generated);
      if (state.generated) generatedAttributes.release(state.attributeOwner);
      state.attributeOwner = token; state.generated = generated.length > 0;
      state.namedAttributes = named; state.sharedAttributes = sharedAttributeOwners(generated);
    }
    // This is the source's first getAttributes after updateBefore. A warm
    // selection stays fixed until the next RenderObjects.get entrance.
    state.namedSelectionPending = false; state.namedGeometryDisposed = false;
  }
  function inspectUniformArray(node) {
    const array = node.array, type = node.elementType;
    if (!managedUniformBuffer(node) ||
        !(Array.isArray(array) || ArrayBuffer.isView(array) && !(array instanceof DataView)) ||
        !Number.isSafeInteger(array.length) || array.length < 1 || array.length > maxNodes ||
        !/^(?:float|int|uint|color|[iu]?vec[234]|mat[234])$/.test(type ?? '') ||
        node.paddedType !== three.UniformArrayNode.prototype.getPaddedType.call(node))
      fail('UNIFORM', 'Native managed uniform arrays require bounded source scalar/vector/color/matrix inputs and their pinned padded type');
    const bytes = array.length * (node.paddedType === 'mat4' ? 64 : 16);
    if (bytes > (renderer._device?.limits?.maxUniformBufferBindingSize ?? 65536) || bytes > maxUniformBytes)
      fail('LIMIT', 'Native managed uniform array exceeds its binding or draw byte budget');
  }
  function inspectUniformBuffer(node, array = node.value) {
    // BufferNode emits the caller's array layout verbatim. Unlike UniformArrayNode,
    // it inserts no per-element padding: scalar/vec2 arrays therefore do not have
    // a legal uniform-address-space stride in the pinned WGSL output.
    const managed = managedUniformBuffer(node);
    if (managed) inspectUniformArray(node);
    const type = /^(?:(i|u)?vec([34])|mat([234])|color)$/.exec((managed ? node.bufferType : node.nodeType) ?? '');
    const matrix = Number(type?.[3] ?? 0), stride = matrix === 3 ? 12 : matrix ? matrix * matrix : 4;
    const tail = matrix === 3 ? 11 : type?.[2] === '3' || node.nodeType === 'color' ? 3 : stride;
    const Scalar = type?.[1] === 'i' ? Int32Array : type?.[1] === 'u' ? Uint32Array : Float32Array;
    const required = (node.bufferCount - 1) * stride + tail;
    if (!type || !nativeUniformBuffer(node) || !(array instanceof Scalar) ||
        !(array.buffer instanceof ArrayBuffer) || array.buffer.resizable ||
        !Number.isSafeInteger(node.bufferCount) || node.bufferCount < 1 ||
        !Number.isSafeInteger(required) || array.length < required ||
        !Array.isArray(node.updateRanges) || node.updateRanges.length > maxNodes ||
        node.updateRanges.some(range => !range || !Number.isSafeInteger(range.start) || range.start < 0 ||
          !Number.isSafeInteger(range.count) || range.count < 0 || range.start + range.count > array.length))
      fail('UNIFORM', 'Native uniform arrays require fixed unshared 32-bit arrays, valid component ranges and a matching padded vec3/vec4 or matrix layout');
    // NodeUniformBuffer pads the allocation, not the uploaded array. A final
    // vec3/mat3 padding word may be absent; extra source capacity is also legal.
    const bytes = Math.ceil(array.byteLength / 16) * 16;
    if (bytes > (renderer._device?.limits?.maxUniformBufferBindingSize ?? 65536) || bytes > maxUniformBytes)
      fail('LIMIT', 'Native uniform array exceeds its binding or draw byte budget');
    return bytes;
  }
  function uniformSignature(nodes, builder, object = null, skinUniforms = null) {
    if (!nodes.length) return '[]';
    return JSON.stringify(nodes.map(node => {
      const bytes = inspectUniformBuffer(node, skinUniforms?.has(node) ? object.skeleton.boneMatrices : node.value), group = node.groupNode;
      // Source uniforms share by their node hash, never by typed-array identity.
      // Values and same-layout replacements remain live NodeUniformBuffer inputs.
      return [node.getUniformHash(builder), node.nodeType, node.bufferType, node.bufferCount, bytes,
        node.name, group?.id, group?.name, group?.order, group?.shared, group?.updateType,
        managedUniformBuffer(node) ? [node.elementType, node.paddedType] : null];
    }));
  }
  // r186 attributeArray(typedArray, type) forwards its first argument to
  // both constructors. The storage attribute owns the element count. Keep
  // the public array out of the layout signature, including after CPU edits.
  function storageCount(node) {
    const count = node.bufferCount;
    return ArrayBuffer.isView(count) && count === node.value?.array ? node.value.count : count;
  }
  function inspectStorage(node) {
    const attribute = node.value, struct = node.structTypeNode;
    const count = storageCount(node);
    const atomic = node.isAtomic === true;
    if (atomic && !struct && !['int', 'uint'].includes(node.nodeType))
      fail('STORAGE', 'Native fragment atomics require scalar signed/unsigned 32-bit storage or flat structs with atomic integer members');
    const type = /^(?:(i|u)?vec([234])|(float|int|uint|mat[234]))$/.exec(node.nodeType ?? '');
    const matrix = /^mat([234])$/.exec(node.nodeType ?? '')?.[1];
    const components = matrix ? Number(matrix) ** 2 : type?.[2] ? Number(type[2]) : 1;
    const scalar = type?.[1] === 'i' || type?.[3] === 'int' ? Int32Array
      : type?.[1] === 'u' || type?.[3] === 'uint' ? Uint32Array : Float32Array;
    // Native WebGPU promotes unnormalized 8-/16-bit integer attributes at
    // their first upload. Admit that source entrance before compute owns the
    // allocation; shader construction itself must not mutate the public array.
    const promoted = attribute?.array instanceof Int8Array || attribute?.array instanceof Int16Array ? Int32Array
      : attribute?.array instanceof Uint8Array || attribute?.array instanceof Uint16Array ? Uint32Array : attribute?.array?.constructor;
    // Storage matrices use aligned column vectors: mat2 is four words, mat3
    // is twelve (three padded vec3 columns), and mat4 is sixteen. The source
    // attribute uploader only pads itemSize=3, not a packed nine-word mat3;
    // require the authored matrix stride rather than rewriting its CPU bytes.
    let stride = matrix === '3' ? 12 : components === 3 ? 4 : components;
    if (struct) {
      // r186 only emits a direct struct binding for a single record. Marking
      // an array of records atomic instead emits atomic<Struct>, which WGSL
      // rejects; do not admit that source-invalid shader as a native feature.
      if (atomic && attribute?.count !== 1)
        fail('STORAGE', 'Native atomic structs require a single source record accessed through its members');
      if (node.nodeType !== 'struct' || struct.isStructTypeNode !== true ||
          !Array.isArray(struct.membersLayout) || !struct.membersLayout.length || struct.membersLayout.length > maxNodes ||
          struct.membersLayout.some(member => !member || typeof member.name !== 'string' ||
            member.atomic && (member.atomic !== true || !atomic || !['int', 'uint'].includes(member.type)) ||
            !/^(?:float|int|uint|[iu]?vec[234]|mat[234])$/.test(member.type)))
        fail('STORAGE', 'Native storage structs require 32-bit scalar/vector/matrix members; atomic int/uint members require source atomic storage');
      // Use the pinned source layout, including vec3 member alignment and mat3
      // column padding. Atomic scalars keep their ordinary four-byte layout.
      // The source's toAtomic() flag selects a writable fragment binding for
      // the whole struct; it does not wrap the struct itself in atomic<T>.
      // Mixed integer/float fields share the original bytes.
      stride = three.StructTypeNode.prototype.getLength.call(struct);
      if (!Number.isSafeInteger(stride) || stride < 1 || stride === 3)
        fail('STORAGE', 'Native storage structs require a complete source stride without ambiguous three-word padding');
    }
    // PBO is a WebGL-fallback hint. The pinned StorageArrayElementNode only
    // observes it when storageBuffer is unavailable; native WGSL keeps the
    // ordinary shared storage allocation, including for authored PBO nodes.
    if ((!type && !struct) || node.isAtomic && !atomic ||
        !['readOnly', 'readWrite'].includes(node.access) ||
        !(attribute?.isStorageBufferAttribute || attribute?.isStorageInstancedBufferAttribute) ||
        attribute.isInterleavedBufferAttribute || attribute.normalized ||
        !(struct ? [Float32Array, Int32Array, Uint32Array].includes(promoted) : promoted === scalar) ||
        !Number.isSafeInteger(attribute.count) || attribute.count < 1 ||
        !(struct || matrix ? attribute.itemSize === stride : [components, stride].includes(attribute.itemSize)) ||
        attribute.array.length !== attribute.count * attribute.itemSize ||
        !Number.isSafeInteger(count) || count < 0 || count > attribute.count)
      fail('STORAGE', 'Native storage requires matching scalar/vector/matrix or flat-struct 32-bit attributes; mat3 columns require padding and atomic values require scalar integers');
    // IndirectStorageBufferAttribute is still source storage. Shader reads and
    // draw arguments borrow its compute allocation; shared write conflicts are
    // checked with the other captured uses before native submission.
    const bytes = attribute.count * stride * 4;
    if (bytes > (renderer._device?.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024) ||
        bytes > (renderer._device?.limits?.maxBufferSize ?? 256 * 1024 * 1024))
      fail('LIMIT', 'Native storage input exceeds device buffer binding limits');
    return bytes;
  }
  function storageSignature(nodes) {
    const aliases = new Map();
    return JSON.stringify(nodes.map(node => {
      const bytes = inspectStorage(node), attribute = node.value;
      const unsized = node.bufferCount === 0;
      if (unsized && !aliases.has(attribute)) aliases.set(attribute, aliases.size);
      const struct = node.structTypeNode;
      // NodeStorageBuffer.attribute follows node.value on each draw. Compatible
      // replacements retain bindings; only unsized nodes share by attribute, so
      // their alias partition must remain stable. Fixed arrays bind separately.
      return [unsized ? aliases.get(attribute) : null, node.nodeType, storageCount(node), attribute.count, bytes, node.groupNode?.name,
        node.isAtomic === true, node.access,
        struct ? [struct.name, struct.membersLayout.map(({name, type, atomic}) => [name, type, !!atomic])] : null];
    }));
  }
  function inspectInstances(object) {
    if (!object.isInstancedMesh) return null;
    const isInstancedSkinned = object instanceof three.SkinnedMesh && object.isSkinnedMesh === true;
    if (!(object instanceof three.InstancedMesh || isInstancedSkinned) || object.isBatchedMesh ||
        !(object.geometry instanceof three.BufferGeometry) || object.geometry.isInstancedBufferGeometry ||
        object.morphTexture != null && !object.geometry.morphAttributes.position?.length)
      fail('OBJECT', 'Native instancing requires source InstancedMesh or instanced SkinnedMesh objects, with position targets for per-instance morph textures');
    const cpu = [];
    const shape = (attribute, type) => {
      if (attribute instanceof three.StorageInstancedBufferAttribute && attribute.isStorageInstancedBufferAttribute === true) {
        const bytes = inspectStorage({value: attribute, nodeType: type, bufferCount: attribute.count, access: 'readWrite'});
        if (attribute.isInstancedBufferAttribute !== true) fail('OBJECT', 'Native instance attributes must retain their source instancing flag');
        return [attribute.id, attribute.count, bytes, 'storage'];
      }
      const array = attribute?.array, stride = type === 'mat4' ? 16 : 3;
      if (!(attribute instanceof three.InstancedBufferAttribute) || attribute.isInstancedBufferAttribute !== true ||
          attribute.isStorageInstancedBufferAttribute || attribute.isInterleavedBufferAttribute || attribute.normalized ||
          attribute.gpuType === three.IntType || !(array instanceof Float32Array) ||
          !(array.buffer instanceof ArrayBuffer) || array.buffer.resizable || attribute.itemSize !== stride ||
          !Number.isSafeInteger(attribute.count) || attribute.count < 1 || attribute.count > 0xffffffff ||
          array.length !== attribute.count * stride || attribute.meshPerAttribute !== 1 ||
          !Number.isSafeInteger(attribute.version) || attribute.version < 0)
        fail('OBJECT', 'Native CPU instances require fixed unshared Float32 matrix/RGB attributes with divisor one');
      if (instanceArrays.has(attribute) && instanceArrays.get(attribute) !== array)
        fail('CHANGED', 'Source instance nodes retain their original CPU array; replace the instance attribute to change its backing array');
      if (array.byteLength > maxAttributeBytes || array.byteLength > (renderer._device?.limits?.maxBufferSize ?? 256 * 1024 * 1024))
        fail('LIMIT', 'Native CPU instance input exceeds its byte budget');
      cpu.push(attribute);
      return [attribute.id, attribute.count, array.byteLength, 'cpu', sourceId(array), attribute.usage];
    };
    const matrix = shape(object.instanceMatrix, 'mat4'), color = object.instanceColor == null ? null : shape(object.instanceColor, 'vec3');
    const uniformLimit = matrix[3] === 'cpu' ? renderer.backend?.capabilities?.getUniformBufferLimit?.() : null;
    if (matrix[3] === 'cpu' && (!Number.isSafeInteger(uniformLimit) || uniformLimit < 16))
      fail('SOURCE', 'Native CPU instances require the source uniform buffer size capability');
    // The source instancedMesh Fn captures these attribute objects at build.
    // Packed vec3 colors and their compute-padded form share one shader layout.
    return {signature: JSON.stringify([matrix, color, uniformLimit]), capacity: Math.min(matrix[1], color?.[1] ?? Infinity), cpu};
  }
  function assertInstances(object, signature) {
    if ((inspectInstances(object)?.signature ?? null) !== signature)
      fail('CHANGED', 'Native instance matrix/color identity or layout changed; compile the graph again');
  }
  function inspectSkinning(object) {
    if (!object.isSkinnedMesh) return null;
    const skeleton = object.skeleton, matrices = skeleton?.boneMatrices;
    const count = skeleton?.bones?.length;
    if (!(object instanceof three.SkinnedMesh) || object.isBatchedMesh ||
        !(skeleton instanceof three.Skeleton) || !Array.isArray(skeleton.bones) ||
        !Number.isSafeInteger(count) || count < 1 ||
        !(matrices instanceof Float32Array) || !(matrices.buffer instanceof ArrayBuffer) || matrices.buffer.resizable ||
        matrices.length < count * 16 || !Array.isArray(skeleton.boneInverses) || skeleton.boneInverses.length !== count ||
        !(object.bindMatrix instanceof three.Matrix4) || !(object.bindMatrixInverse instanceof three.Matrix4) ||
        object.geometry?.attributes.skinIndex?.itemSize !== 4 || object.geometry?.attributes.skinWeight?.itemSize !== 4)
      fail('OBJECT', 'Native skinning requires a source SkinnedMesh, complete skeleton palette, bind matrices and four-component skin attributes');
    const uniformLimit = renderer.backend?.capabilities?.getUniformBufferLimit?.();
    if (!Number.isSafeInteger(uniformLimit) || uniformLimit < 16)
      fail('SOURCE', 'Native skinning requires the source uniform buffer size capability');
    // Skinning.js closes over the bone count and chooses its uniform/texture
    // route at construction. Its references remain live: replacing a compatible
    // skeleton or palette must not freeze source identity or trigger CPU skinning.
    return JSON.stringify([count, uniformLimit, count * 64 <= uniformLimit ? matrices.byteLength : null]);
  }
  function assertSkinning(object, signature) {
    if (inspectSkinning(object) !== signature)
      fail('CHANGED', 'Native skeleton palette layout changed; compile the graph again');
  }
  function inspectMorphs(object) {
    const geometry = object.geometry, attributes = geometry?.morphAttributes;
    const position = attributes?.position, normal = attributes?.normal, color = attributes?.color;
    if (![position, normal, color].some(list => list?.length)) return null;
    const count = position?.length, vertices = geometry.attributes.position?.count;
    const influences = object.morphTargetInfluences;
    // Match Morph.js's construction branch. Its instance texture contains each
    // row's weights, while the source base multiplier remains an object uniform.
    // Absolute morphs therefore still require the source influence array; do
    // not invent a different base calculation from the texture's first texel.
    const texture = object.count > 1 && object.morphTexture != null ? object.morphTexture : null;
    const influenceArray = Array.isArray(influences) || ArrayBuffer.isView(influences) && !(influences instanceof DataView);
    if (object.isBatchedMesh || !Array.isArray(position) ||
        !Number.isSafeInteger(count) || count < 1 || !Number.isSafeInteger(vertices) || vertices < 1 ||
        ((!texture || !geometry.morphTargetsRelative || influences != null) && (!influenceArray || influences.length !== count)))
      fail('OBJECT', 'Native morphs require source position targets and matching influence arrays for the source uniform/base path');
    if (texture) {
      if (!(texture instanceof three.DataTexture) || texture.isDataTexture !== true)
        fail('OBJECT', 'Native per-instance morph weights require a source DataTexture');
      inspectTexture(texture);
    }
    if (count > (renderer._device?.limits?.maxTextureArrayLayers ?? 256))
      fail('LIMIT', 'Native morph targets exceed the device texture layer limit');
    for (const [name, list] of [['position', position], ['normal', normal], ['color', color]]) {
      if (list === undefined) continue;
      if (!Array.isArray(list) || list.length !== count || list.some(attribute =>
        !(attribute instanceof three.BufferAttribute || attribute instanceof three.InterleavedBufferAttribute) ||
        attribute.count !== vertices || ![3, ...(name === 'color' ? [4] : [])].includes(attribute.itemSize)))
        fail('OBJECT', 'Native morph targets require matching source attribute counts and vector layouts');
    }
    // The pinned Morph.js owns packing and caches by geometry/count. Influence
    // values and relative mode stay live node inputs. Target edits do not
    // replace a retained graph's texture; geometry disposal clears the packing
    // cache used by future graph construction.
    return JSON.stringify([count, vertices, normal !== undefined && geometry.hasAttribute('normal'), color !== undefined,
      texture ? sourceId(texture) : null]);
  }
  function assertMorphs(object, signature) {
    if (inspectMorphs(object) !== signature)
      fail('CHANGED', 'Native morph target layout changed; compile the graph again');
  }
  // r186 keeps one analytic node per light. Only a builder selects a node
  // from the registry. NodeFrame updates keep the class that actually ran.
  function sourceLightClass(light, builtClasses) {
    const Source = light?.constructor;
    if (!(light instanceof three.Light) || typeof Source !== 'function' ||
        Object.getPrototypeOf(light) !== Source.prototype || light.isLight !== true)
      fail('LIGHTS', 'Native lights require exact source Light instances');
    let Native = builtClasses?.get(light);
    if (!Native) {
      // Inspect the ordinary table without executing a lookup accessor in
      // admission. LightsNode calls the real method during graph construction.
      const library = renderer.library, lookup = materialProperty(library, 'getLightNodeClass');
      const registry = materialDataProperty(library, 'lightNodes');
      if (lookup && (lookup.get || lookup.value === three.StandardNodeLibrary.prototype.getLightNodeClass) &&
          registry instanceof WeakMap) Native = WeakMap.prototype.get.call(registry, Source);
    }
    const prototype = Native?.prototype;
    const grid = light.isLightProbeGrid === true;
    if (typeof Native !== 'function' || !prototype ||
        !(prototype instanceof three.AnalyticLightNode || prototype === three.AnalyticLightNode.prototype))
      fail('LIGHTS', 'Registered native lights require an analytic node class and the pinned source library lookup');
    if (grid && (!(light.boundingBox instanceof three.Box3) || !(light.resolution instanceof three.Vector3) ||
        light.texture !== null && (inspectTexture(light.texture).viewDimension !== '3d' || integerTextureType(light.texture))))
      fail('LIGHTS', 'Native probe grids require source bounds, resolution and a floating-point 3D SH atlas');
    return Native;
  }
  const noLighting = JSON.stringify(['[]', null]);
  let singleLight;
  function lightSignature(lights, builtClasses) {
    if (!lights.length) return '[]';
    const id = value => {
      if (!lightClassIds.has(value)) lightClassIds.set(value, ++lightClassSerial);
      return lightClassIds.get(value);
    };
    const rows = lights.map(light => {
      const Native = sourceLightClass(light, builtClasses);
      // SpotLightNode calls its authored color with projected coordinates;
      // other analytic nodes consume an authored color graph directly. Keep
      // those source entrances distinct and let the pinned builder call Fn.
      const spot = Native === three.SpotLightNode || Native.prototype instanceof three.SpotLightNode,
        color = selectedThreeLightColorNode(light) || null;
      if (light.map != null && !spot)
        fail('LIGHTS', 'Native projected maps require the source SpotLightNode');
      if (color && (spot ? typeof color !== 'function' || typeof color.getCacheKey !== 'function' : !(color instanceof three.Node)))
        fail('LIGHTS', 'Native spot color nodes require a callable projection with the source cache key; other light colors require source node graphs');
      const map = spot && !color ? light.map || null : null;
      if (map && (inspectTexture(map).viewDimension !== '2d' || integerTextureType(map)))
        fail('LIGHTS', 'Projected spot maps require floating-point source 2D textures');
      // IESSpotLightNode selects its attenuation branch during construction,
      // then updates a constructed texture at FRAME frequency. The source
      // light cache does not include iesMap: compatible replacement, removal,
      // and adding a map to an already built ordinary cone must retain that
      // lifecycle rather than forcing a new graph from the public map slot.
      const iesMap = (Native === three.IESSpotLightNode || three.IESSpotLightNode && Native.prototype instanceof three.IESSpotLightNode) &&
        light.iesMap?.isTexture === true ? light.iesMap : null;
      if (iesMap && (inspectTexture(iesMap).viewDimension !== '2d' || integerTextureType(iesMap)))
        fail('LIGHTS', 'IES attenuation maps require floating-point source 2D textures');
      // A projected map is a render-update TextureNode inside the source
      // lighting graph. Rebuild on replacement so layout and binding aliases
      // are checked before that callback selects the new resource.
      const projected = map ? [sourceId(map), textureSignature([{value: map}])] : null;
      const authored = color ? [sourceId(color), color.getCacheKey()] : null;
      const shadow = light.castShadow && renderer.shadowMap?.enabled === true ? light.shadow : null;
      const filter = shadow ? inspectThreeNativeShadowFilter(shadow) : null;
      const shadowGraph = shadow ? inspectThreeNativeShadowGraph(three, shadow.shadowNode, light) : null;
      if (shadow && (!(shadow instanceof three.LightShadow) ||
          ![three.BasicShadowMap, three.PCFShadowMap, three.VSMShadowMap].includes(renderer.shadowMap.type) ||
          ![three.DirectionalLight, three.PointLight].includes(light.constructor) && !spotLightClasses.has(light.constructor) &&
            !(light.isSunLight === true && shadow.isSunLightShadow === true)))
        fail('SHADOW', 'Native source shadows require ordinary directional, spot, point or registered SunLight Basic/PCF/VSM maps');
      // The grid's setup closes over the atlas identity and its falloff branch.
      // Bounds, resolution, positive falloff and intensity remain live uniforms.
      const grid = light.isLightProbeGrid === true ? [light.texture ?
        [sourceId(light.texture), textureSignature([{value: light.texture}])] : null, light.falloff > 0] : null;
      // The source light cache is keyed by light identity, not its current
      // registry mapping or analytic class methods. A mapping edit must not
      // rebuild a warm graph and replay setup on its cached original node.
      return [light.id, light.castShadow === true, shadow ? id(shadow) : null,
        renderer.shadowMap?.enabled === true, renderer.shadowMap?.type, renderer.shadowMap?.transmitted === true,
        filter ? [sourceId(filter), filter.isFn === true ? filter.getCacheKey() : null] : null,
        shadowGraph ? [sourceId(shadowGraph), shadowGraph.getCacheKey()] : null, projected, authored, grid];
    });
    // Recheck the selected light and shadow state on both sides of every
    // update. Only reuse the encoding of a single, identical scalar row.
    // Keep graph keys and texture descriptors out of this one-entry cache.
    const row = rows.length === 1 && rows[0];
    if (!row) return JSON.stringify(rows);
    let same = singleLight?.row.length === row.length;
    for (let i = 0; i < row.length; i++) {
      const value = row[i];
      if (value != null && typeof value !== 'boolean' && typeof value !== 'number') return JSON.stringify(rows);
      if (same && singleLight.row[i] !== value) same = false;
    }
    if (same) return singleLight.key;
    singleLight = {row, key: JSON.stringify(rows), lighting: null};
    return singleLight.key;
  }
  function checkAnalyticLight(node, lights) {
    return node instanceof three.AnalyticLightNode && node.isAnalyticLightNode && lights.includes(node.light);
  }
  function authoredLightsState(material) {
    const root = material.lightsNode;
    if (root == null || material.fragmentNode != null) return null;
    const contexts = [], seen = new Set();
    let node = root;
    while (node instanceof three.ContextNode && Object.getPrototypeOf(node) === three.ContextNode.prototype) {
      if (seen.has(node) || contexts.length >= 16)
        fail('GRAPH', 'Authored material lighting contexts require an acyclic bounded ContextNode chain');
      seen.add(node);
      const nodeDescriptors = Object.getOwnPropertyDescriptors(node);
      if (!nodeDescriptors.node || !Object.hasOwn(nodeDescriptors.node, 'value') ||
          !nodeDescriptors.value || !Object.hasOwn(nodeDescriptors.value, 'value') ||
          Object.values(nodeDescriptors).some(descriptor => !Object.hasOwn(descriptor, 'value')) ||
          ['getScope', 'getFlowContextData', 'setup', 'build']
            .some(key => node[key] !== three.ContextNode.prototype[key]))
        fail('GRAPH', 'Authored material lighting contexts require the pinned ContextNode composition');
      const value = nodeDescriptors.value.value;
      const proto = value && typeof value === 'object' ? Object.getPrototypeOf(value) : undefined;
      if (proto !== Object.prototype && proto !== null || Object.getOwnPropertySymbols(value).length > 0)
        fail('GRAPH', 'Authored material lighting context values require plain objects');
      for (const [key, descriptor] of Object.entries(Object.getOwnPropertyDescriptors(value))) {
        if (!Object.hasOwn(descriptor, 'value'))
          fail('GRAPH', 'Authored material lighting contexts require data properties');
        if (key === 'lightingModel') {
          if (descriptor.value != null && !(descriptor.value instanceof three.LightingModel))
            fail('GRAPH', 'Authored lightingModel context requires a source LightingModel instance');
        } else {
          fail('GRAPH', `Authored material lighting context field ${key} is not admitted`);
        }
      }
      contexts.push(node);
      node = nodeDescriptors.node.value;
    }
    return {root, lightsNode: inspectAuthoredLightsNode(node), contexts};
  }
  function inspectAuthoredLightsNode(node) {
    if (!(node instanceof three.LightsNode) || Object.getPrototypeOf(node) !== three.LightsNode.prototype ||
        ['getScope', 'getLights', 'getBuiltinLights', 'setup', 'setupLightsNode', 'setupDirectLight', 'setupDirectRectAreaLight']
          .some(key => node[key] !== three.LightsNode.prototype[key]))
      fail('GRAPH', 'Authored material lighting requires the pinned LightsNode composition');
    const inputs = node.getBuiltinLights();
    if (!Array.isArray(inputs) || inputs.some(input => !(input instanceof three.Light || input instanceof three.Node)))
      fail('GRAPH', 'Authored lighting lists require source lights or source node contributors');
    if (inputs.length > maxNodes) fail('LIMIT', 'Authored light inputs exceed the native node budget');
    return node;
  }
  function authoredLightsNode(material) {
    return authoredLightsState(material)?.lightsNode ?? null;
  }
  function authoredLightings(node) {
    return node ? node.getBuiltinLights().filter(input => input instanceof three.Node) : [];
  }
  function lightingSignature(material, lights, builtClasses, selected) {
    const state = selected ?? (material === null ? null : authoredLightsState(material)), node = state?.lightsNode ?? null;
    const key = lightSignature(lights, builtClasses);
    if (!state && key === '[]') return noLighting;
    if (!state && key === singleLight?.key) return singleLight.lighting ??= JSON.stringify([key, null]);
    // LightsNode keeps its list in a private field, outside Node.getChildren().
    // Capture the selected identities explicitly; contributor uniforms remain
    // live data while their source graph keys describe structural changes.
    return JSON.stringify([key, state ? [sourceId(state.root),
      state.contexts.map(context => [sourceId(context), context.version,
        context.value.lightingModel ? sourceId(context.value.lightingModel) : null]),
      sourceId(node), state.key ?? node.getCacheKey(),
      (state.inputs ?? node.getBuiltinLights()).map(input => input.isNode === true
        ? [sourceId(input), input.getCacheKey()] : input.id)] : null]);
  }
  const shareableLight = light => sharedLightClasses.has(light.constructor) &&
    !light.castShadow && selectedThreeLightColorNode(light) == null && light.map == null &&
    sharedLightClasses.get(light.constructor) === sourceLightClass(light);
  // Admit the scene inputs without evaluating a lit accessor. The source
  // builder decides whether to consume them in setupLighting.
  const mayUseLights = material => !!(Object.getOwnPropertyDescriptor(material, 'lights')?.get &&
    litInputs(three, Object.getPrototypeOf(material))) || material.lights === true;
  function sourceLights(material, {lights = [], lightsNode = null, sourceLightsNode = null, sceneLighting = null,
    lightingEnabled = renderer.lighting?.enabled !== false} = {}, forceScene = false, builtClasses) {
    const authored = authoredLightsNode(material);
    if (!forceScene && !authored) {
      if (!lightingMaterial(material) || !mayUseLights(material) || material.fragmentNode != null) return [];
      // Basic ignores analytic contributions, but r186 still builds with the
      // selected scene lights. Match this for ordinary shared builders only.
      // Don't acquire shadow, area or custom resources for an unlit draw.
      if (!litMaterial(material) && !lightsNode && !(sourceLightsNode && lights.every(shareableLight))) return [];
    }
    if (typeof lightingEnabled !== 'boolean' || !lightsNode && lightingEnabled !== (renderer.lighting?.enabled !== false))
      fail('LIGHTS', 'Captured lighting enablement must match the source renderer during construction');
    // NodeMaterial gives an explicit lightsNode precedence even when the scene
    // lighting manager or the material's ordinary light collection is disabled.
    if (authored) lights = authored.getBuiltinLights().flatMap(input => input instanceof three.Light
      ? [input] : input.isAnalyticLightNode === true ? [input.light] : []);
    else if (!lightingEnabled && !lightsNode) return [];
    else if (sourceLightsNode && (forceScene || !lightsNode && usesClusteredLighting(sceneLighting))) {
      inspectSceneLightsNode(sourceLightsNode, sceneLighting);
      // Clustered points update the grid and its count, even when the last
      // one disappears. Only the other lights shape the analytic shader.
      lights = usesClusteredLighting(sceneLighting) ? sourceLightsNode.getBuiltinLights() : sourceLightsNode.getLights();
    }
    if (!Array.isArray(lights)) fail('LIGHTS', 'Supply the selected source scene lights');
    // The source forward graph includes every selected light. Its generated
    // node, shader and device-binding budgets below bound the actual work;
    // the fixed shader's eight-light storage layout is not a native limit.
    if (lights.length > maxNodes) fail('LIMIT', 'Selected scene lights exceed the native node budget');
    lightSignature(lights, builtClasses);
    // The pinned LightsNode retains analytic nodes in its module WeakMap by the
    // real light identity. Never clone lights or instantiate per-program light
    // nodes: that would repeat FRAME updates across objects and recompiles.
    return lights.slice().sort((a, b) => a.id - b.id);
  }
  const basicEnvironmentMaterial = material => basicEnvironmentPrototypes.includes(materialPrototype(material));
  const sampledBuiltin = (material, context) => context.sampledFromFixed && (
    !material.isNodeMaterial && (material.isPointsMaterial || material.isLineBasicMaterial && !material.isLineDashedMaterial) ||
    context.studioMesh?.(material) && !hasThreeNodeProgram(material, three));
  // OIT forwards the projected light list through renderObject. A callback
  // that edits or replaces that list gets a distinct snapshot in captureLights.
  const forwardsStandardLights = (material, object, context) => context.projectedLights !== undefined &&
    context.lights === context.projectedLights && context.lightsNode === context.sourceLightsNode &&
    Object.getPrototypeOf(object) === three.Mesh.prototype &&
    Object.getPrototypeOf(material) === three.MeshStandardMaterial.prototype;
  const sharedSourceMaterial = (material, object, context) => {
    // Sampled draws sharing a material can initially select different source
    // keys. When their keys converge, both reuse the same NodeBuilderState.
    if (context.sampledFromFixed?.get(material) || sampledBuiltin(material, context)) return true;
    // Ordinary normal visualization converts once per RenderObject key.
    // Distinct meshes with matching layouts still bind their own streams.
    if (context.sourceRenderContext !== undefined && Object.getPrototypeOf(material) === three.MeshNormalMaterial.prototype &&
        Object.getPrototypeOf(object) === three.Mesh.prototype) return true;
    // Untextured LineSegments (including light helpers) also share a
    // conversion when the scene has no sampled texture history.
    if (context.sourceRenderContext !== undefined && Object.getPrototypeOf(material) === three.LineBasicMaterial.prototype &&
        material.map == null) return true;
    // An authored scene environment participates in the dynamic key even
    // for materials that do not sample it. Reuse the projection's selection.
    if (context.selectedEnvironmentNode && context.sourceRenderContext !== undefined) {
      const inputs = litInputs(three, Object.getPrototypeOf(material));
      if (inputs && material.contextNode == null && !inputs.nodes.some(slot => material[slot] != null)) return true;
    }
    // r186 chooses UV channels and deduplicates texture bindings at setup.
    // Even one map needs the source key. Scene discovery can stop at the
    // first sampled mesh, so its history cannot identify all users.
    if (context.sourceRenderContext !== undefined && sourceMapPrototypes.has(Object.getPrototypeOf(material))) {
      // Even unlit receivers share a single NodeMaterial conversion per
      // builder. Converting each backdrop mesh would consume extra UUIDs.
      // The scene fog is a dynamic key, but material.fog is selected by
      // RenderObject. Re-recording a bundle alone cannot change that switch.
      const receiver = classicReceiverPrototypes.has(Object.getPrototypeOf(material)) &&
        materialDataProperty(object, 'receiveShadow') === true;
      // DirectRenderPipeline installs its inline output on the renderer context.
      // r186 shares a conversion across matching objects in that context. Leave
      // validation of its owner, methods and hooks to inspectRendererContext.
      const node = materialDataProperty(renderer, 'contextNode');
      const data = node && Object.getOwnPropertyDescriptor(node, 'value')?.value;
      // Basic panels share construction even under area lights. They do
      // not sample the analytic lights, but their RenderObject key still
      // distinguishes changes to the scene, geometry and material.
      const basic = Object.getPrototypeOf(material) === three.MeshBasicMaterial.prototype &&
        Object.getPrototypeOf(object) === three.Mesh.prototype;
      // A lighting manager owns more than its light array. In particular the
      // clustered node issues its grid compute in updateBefore for this scene.
      const managedLights = usesClusteredLighting(context.sceneLighting) && plainLitPrototypes.includes(Object.getPrototypeOf(material));
      if ((receiver || basic || managedLights || data && Object.hasOwn(data, 'renderPipeline') ||
          selectedFogNode(context) || context.scene?.fog || hasLitShaderGetter(three, material) ||
          (materialDataProperty(material, 'wireframe') === true || materialDataProperty(material, 'lights') === false) &&
          litInputs(three, Object.getPrototypeOf(material))) &&
          material.contextNode == null &&
          !(litInputs(three, Object.getPrototypeOf(material))?.nodes ?? GRAPH_SLOTS).some(slot => material[slot] != null))
        return true;
      for (const key of MATERIAL_MAPS) {
        const field = Object.getOwnPropertyDescriptor(material, key);
        if (field?.value?.isTexture || field?.get && litInputs(three, Object.getPrototypeOf(material))?.maps.includes(key)) {
          if (material.contextNode == null && !GRAPH_SLOTS.some(slot => material[slot] != null)) return true;
          break;
        }
      }
    }
    const map = material.envMap, node = material.envNode;
    // Ordinary transmission shares one builder per side with or without a
    // shadow pass. The framebuffer copy is selected at render time. Only
    // castShadowNode belongs exclusively to the separate caster here.
    if (map == null && node == null && context.scenePMREM == null && context.sourceRenderContext !== undefined &&
        Object.getPrototypeOf(material) === three.MeshPhysicalMaterial.prototype) {
      const transmission = materialDataProperty(material, '_transmission');
      if (transmission !== 0) return typeof transmission === 'number' && transmission > 0 &&
        !Object.keys(material).some(key => key.endsWith('Node') && key !== 'castShadowNode');
    }
    if (map == null && node == null && context.scenePMREM === undefined) {
      // Unlit G-buffer draws still share the source material conversion,
      // just like non-receivers in a shadow scene. The source key separates
      // lighting, receiver state and MRT outputs.
      const prototype = Object.getPrototypeOf(material);
      return context.sourceRenderContext !== undefined &&
        (context.nativeShadowScene || context.lightingEnabled === false || materialDataProperty(object, 'receiveShadow') === true ||
          forwardsStandardLights(material, object, context)) &&
        (prototype === three.MeshStandardMaterial.prototype || prototype === three.MeshPhysicalMaterial.prototype);
    }
    if ((map != null || node != null) && (basicEnvironmentMaterial(material) ||
        [three.MeshBasicMaterial, three.MeshLambertMaterial, three.MeshPhongMaterial]
          .some(Type => Object.getPrototypeOf(material) === Type.prototype))) return true;
    if (node != null || !(material.isMeshStandardMaterial || material.isMeshStandardNodeMaterial)) return false;
    // Start with the same RenderObject even when the first input belongs to
    // the scene. Assigning material.envMap alone cannot replace that graph.
    const input = map ?? context.scenePMREM;
    // RenderObject keys the input by mapping and sampler. EnvironmentNode
    // captures the actual cube or panorama when the shared builder runs.
    if (input === null) {
      // Only ordinary Standard and Physical graphs can start without an
      // environment here. Transmission uses a pass-specific frame copy.
      const prototype = Object.getPrototypeOf(material);
      if ((prototype === three.MeshPhysicalMaterial.prototype || prototype === three.MeshPhysicalNodeMaterial.prototype) &&
          (material.transmission > 0 || material.transmissionNode != null)) return false;
      return prototype === three.MeshStandardMaterial.prototype || prototype === three.MeshPhysicalMaterial.prototype ||
        prototype === three.MeshStandardNodeMaterial.prototype || prototype === three.MeshPhysicalNodeMaterial.prototype;
    }
    // A prefiltered atlas in a render context uses the same RenderObject
    // key as other PBR inputs. Rebuilding it per mesh also repeats the
    // source material conversion, consuming public IDs and random values.
    return (input?.isCubeTexture === true ||
      context.sourceRenderContext !== undefined && input?.mapping === three.CubeUVReflectionMapping &&
        materialPrototype(material) !== three.MeshSSSNodeMaterial?.prototype ||
      input?.mapping === three.EquirectangularReflectionMapping || input?.mapping === three.EquirectangularRefractionMapping) &&
      (standardPrototypes.includes(materialPrototype(material)) || [three.MeshStandardMaterial, three.MeshPhysicalMaterial]
        .some(Type => Object.getPrototypeOf(material) === Type.prototype));
  };
  const environmentEnabled = material => (standardPrototypes.includes(materialPrototype(material)) || basicEnvironmentMaterial(material)) &&
    mayUseLights(material) && material.fragmentNode == null && renderer.lighting?.enabled !== false;
  const environmentGraph = (material, {scene, sceneEnvironment = scene} = {}) => environmentEnabled(material)
    ? material.envNode || (!basicEnvironmentMaterial(material) && !material.envMap && sceneEnvironment?.environmentNode?.isNode ? sceneEnvironment.environmentNode : null) : null;
  function basicEnvironmentSignature(material, environment) {
    // BasicLightingModel chooses combine during construction; CubeTextureNode
    // chooses reflection/refraction from its mapping. Both remain structural
    // even when source callbacks mutate the same material or texture identity.
    return basicEnvironmentMaterial(material) && environmentEnabled(material) && (material.envNode || environment)
      ? JSON.stringify([material.combine, environment?.mapping ?? null]) : null;
  }
  function pendingPanorama(texture) {
    return texture?.isTexture === true && !texture.isCubeTexture && !texture.isRenderTargetTexture &&
      !texture.isFramebufferTexture && !texture.isStorageTexture && !texture.isDepthTexture &&
      (texture.mapping === three.EquirectangularReflectionMapping || texture.mapping === three.EquirectangularRefractionMapping) &&
      (texture.image == null || texture.image.height === 0);
  }
  function sourceBasicEnvironment(texture) {
    const cube = texture?.isCubeTexture === true;
    if (!(texture instanceof three.Texture) || texture.isF3DSceneEnvironment || texture.isF3DPMREMSource ||
        texture.isStorageTexture || texture.isDepthTexture || texture.isDataArrayTexture || texture.isData3DTexture ||
        !(cube ? [three.CubeReflectionMapping, three.CubeRefractionMapping]
          : [three.EquirectangularReflectionMapping, three.EquirectangularRefractionMapping]).includes(texture.mapping))
      fail('ENVIRONMENT', 'Native Basic/Lambert/Phong environments require source cube or equirectangular reflection/refraction textures');
    if (!pendingPanorama(texture)) inspectTexture(texture);
    return texture;
  }
  function environmentGraphKey(material, context) {
    const node = environmentGraph(material, context);
    return node ? JSON.stringify([sourceId(node), node.getCacheKey()]) : null;
  }
  const materialEnvironment = (material, texture) => texture !== null && !material.envNode && material.envMap === texture;
  function sourceEnvironment(material, {scene, sceneEnvironment = scene} = {}) {
    if (!environmentEnabled(material)) return null;
    const node = environmentGraph(material, {scene: sceneEnvironment}), basic = basicEnvironmentMaterial(material);
    const inspectEnvironment = basic ? sourceBasicEnvironment : sourcePMREMTexture;
    // The source environment nodes resolve material/texture inputs while
    // constructing PMREM or cube conversion nodes. A changed source identity
    // needs fresh setup even if its authored node object remains unchanged.
    if (node?.isTextureNode) return inspectEnvironment(node.value);
    if (node?.isMaterialReferenceNode) return inspectEnvironment(material[node.property]);
    if (node) return null; // Let the source builder resolve authored graphs.
    // A material environment overrides the scene, including its custom node.
    // Keep the source material reference in the builder so the pinned accessors
    // select envMapIntensity/envMapRotation at each logical draw.
    // Basic/Lambert/Phong have material-local environments only. Unlike PBR,
    // their source setup never substitutes the scene's environment or node.
    const texture = material.envMap || (!basic && sceneEnvironment?.environment) || null;
    return texture === null ? null : inspectEnvironment(texture);
  }
  function sourcePMREMTexture(texture) {
    if (!(texture instanceof three.Texture) || texture.isF3DSceneEnvironment || texture.isF3DPMREMSource || texture.isStorageTexture ||
        ![three.EquirectangularReflectionMapping, three.EquirectangularRefractionMapping, three.CubeUVReflectionMapping,
          three.CubeReflectionMapping, three.CubeRefractionMapping].includes(texture.mapping))
      fail('ENVIRONMENT', 'Native PBR environments require a ready equirectangular image, data or decoded cube faces, or source CubeUV texture');
    inspectTexture(texture);
    return texture;
  }
  function rememberPMREM(node) {
    // A value assignment clears the node's _pmrem, but r186 still reuses
    // the atlas cached for that source. Keep the accepted version and the
    // actual destination together until the generator releases that atlas.
    const texture = node.value, atlas = node._pmrem;
    if (!atlas || texture.mapping === three.CubeUVReflectionMapping || texture.isPMREMTexture ||
        environmentAtlases.get(texture)?.atlas === atlas) return;
    const target = atlas.renderTarget;
    environmentAtlases.set(texture, {atlas, version: target.pmremVersion});
    const release = () => {
      target.removeEventListener('dispose', release);
      if (environmentAtlases.get(texture)?.atlas === atlas) environmentAtlases.delete(texture);
    };
    target.addEventListener('dispose', release);
  }
  function staleEnvironment(texture) {
    const cached = environmentAtlases.get(texture);
    return cached && cached.version !== texture.pmremVersion;
  }
  function assertEnvironmentVersion(texture) {
    if (staleEnvironment(texture))
      fail('ENVIRONMENT_REFRESH', 'In-place PMREM regeneration must precede authored updates on the consuming draw');
  }
  const nativeGenerators = new WeakSet();
  function inspectPMREMNode(node) {
    const texture = sourcePMREMTexture(node.value);
    // A value swap clears _pmrem. A cache hit can then select an atlas of
    // another size without touching the generator's last scratch target.
    // Only our deferred-disposal helper can safely resize that scratch space.
    const target = nativeGenerators.has(node._generator)
      ? environmentAtlases.get(texture)?.atlas.renderTarget : node._generator?._pingPongRenderTarget;
    if (target && texture.mapping !== three.CubeUVReflectionMapping && texture.isPMREMTexture !== true) {
      // Reusing the same input still reuses its fixed-size output atlas.
      const inputSize = texture.isCubeTexture
        ? texture.image?.[0]?.width || texture.image?.[0]?.image?.width : texture.image?.width / 4;
      const size = 2 ** Math.floor(Math.log2(inputSize));
      if (target.width !== 3 * Math.max(size, 16 * 7) || target.height !== 4 * size)
        fail('ENVIRONMENT_REFRESH', 'Changing the size of a cached PMREM atlas requires a new source texture');
    }
    return texture;
  }
  function pmremSignature(nodes) {
    return JSON.stringify(nodes.map(node => {
      const texture = inspectPMREMNode(node);
      // Generated atlases always have the same sampling orientation. r186
      // switches them in updateBefore without rebuilding the RenderObject or
      // losing its refresh history. Direct CubeUV inputs still require setup.
      if (nativeGenerators.has(node._generator) && texture.mapping !== three.CubeUVReflectionMapping &&
          !texture.isPMREMTexture) return 'generated';
      return [texture.id, texture.mapping, texture.isRenderTargetTexture === true, texture.isPMREMTexture === true];
    }));
  }
  function environmentNodeFor(texture) {
    if (!texture) return null;
    let node = environmentNodes.get(texture);
    if (!node) { node = three.TSL.texture(texture); environmentNodes.set(texture, node); }
    return node;
  }
  function sceneEnvironmentNode(scene) {
    if (renderer.lighting?.enabled === false) return null;
    // NodeManager gives an authored scene graph precedence over its texture.
    // Keep the same node identity for source construction and its call key.
    const texture = scene?.environment;
    if (scene?.environmentNode && scene.environmentNode.isNode) return scene.environmentNode;
    if (!texture) return null;
    let node = sceneEnvironmentNodes.get(texture);
    if (!node) {
      node = texture.isCubeTexture ? three.TSL.cubeTexture(texture) : three.TSL.texture(texture);
      sceneEnvironmentNodes.set(texture, node);
    }
    return node;
  }
  const integerTextureType = texture => texture?.isDepthTexture === true ? null : three.IntType !== undefined && texture?.type === three.IntType ? 'sint'
    : three.UnsignedIntType !== undefined && texture?.type === three.UnsignedIntType ? 'uint' : null;
  const normalized16Texture = texture => texture?.normalized === true &&
    [three.ShortType, three.UnsignedShortType].some(type => type !== undefined && texture.type === type);
  function inspectIntegerRead(node, texture = node.value) {
    if (!integerTextureType(texture)) return;
    // r186 lowers ordinary UVs on integer data to wrap/floor + textureLoad.
    // Its explicit filtered-level helper requires floating-point texels.
    const dataUV = node.sampler === true && !texture.isStorageTexture && !texture.isRenderTargetTexture &&
      !texture.isExternalTexture && (texture.isDataTexture || texture.isDataArrayTexture || texture.isData3DTexture) &&
      (node.levelNode == null || texture.magFilter === three.NearestFilter &&
        (texture.minFilter === three.NearestFilter || texture.minFilter === three.NearestMipmapNearestFilter));
    if (texture.isCubeTexture === true || node.sampler !== false && !dataUV || node.compareNode != null || node.isSampleCompare?.() === true ||
        node.biasNode != null || node.gradNode != null || node.gatherNode != null)
      fail('TEXTURE', 'Native integer graphics inputs require sampler-free 2D/array/3D texel loads without comparison, bias, gradients or gather');
  }
  function storageTextureLayout(node, texture = node.value, mipLevel = 0) {
    if (typeof three.StorageTextureNode !== 'function' || !(node instanceof three.StorageTextureNode) ||
        node.storeNode !== null || texture?.isStorageTexture !== true ||
        node.compareNode != null || node.isSampleCompare?.() === true || node.biasNode != null ||
        node.gradNode != null || node.gatherNode != null)
      fail('TEXTURE', 'Native graphics storage textures require source read-only texel loads without stores, comparison, bias, gradients or gather');
    // r186 getNodeAccess always selects readOnly for non-atomic graphics
    // storage. Keep its actual storage view, including the compiled mip, rather
    // than replacing it with a sampled texture or inventing a sampler.
    const layout = renderer._getSampledTextureInputs?.().layoutOf({texture, isSampledTexture: true,
      store: true, access: 'readOnly', mipLevel});
    if (layout?.storageTexture?.access !== 'read-only')
      fail('TEXTURE', 'Native storage texel loads require the shared renderer storage texture owner');
    return layout.storageTexture;
  }
  function inspectTexture(texture) {
    const storage = texture?.isStorageTexture === true;
    const framebuffer = texture?.isFramebufferTexture === true;
    const media = texture?.isVideoTexture === true;
    const external = texture?.isExternalTexture === true;
    const target = texture?.isRenderTargetTexture === true || texture?.isDepthTexture === true && texture.renderTarget != null;
    const targetLayout = target && texture instanceof three.Texture
      ? renderer._getSampledTextureInputs?.().layoutOf({texture, isSampledTexture: true, isSampler: true, store: false}) : null;
    // The shared target owner initializes attached depth dimensions before
    // WGSLNodeBuilder selects its texture type and implicit array coordinates.
    const compressed = texture?.isCompressedTexture === true ||
      texture?.isCubeTexture === true && texture.image?.[0]?.isCompressedTexture === true;
    const compressedArray = texture?.isCompressedArrayTexture === true;
    const array = texture?.isDataArrayTexture === true || compressedArray || (storage || target) && texture.isArrayTexture === true;
    const dataVolume = texture?.isData3DTexture === true && !storage && !target;
    const targetVolume = target && targetLayout?.texture?.viewDimension === '3d';
    const volume = dataVolume || targetVolume || storage && texture.is3DTexture === true;
    if (!(texture instanceof three.Texture) ||
        texture.is3DTexture && !volume || volume && (array || texture.isCubeTexture) ||
        texture.isArrayTexture && !array || texture.isData3DTexture && !dataVolume && !targetVolume ||
        (dataVolume || targetVolume) && (typeof three.Data3DTexture !== 'function' || !(texture instanceof three.Data3DTexture)) ||
        array && !storage && !target && !(compressedArray
          ? typeof three.CompressedArrayTexture === 'function' && texture instanceof three.CompressedArrayTexture
          : texture instanceof three.DataArrayTexture) ||
        texture.isVideoFrameTexture && !media || external &&
        (typeof three.ExternalTexture !== 'function' || !(texture instanceof three.ExternalTexture)))
      fail('TEXTURE', 'Native graphics nodes sample ordinary or compressed 2D/array/cube textures, data volumes, 2D/array/3D storage and target-owned color/depth textures');
    // Compute owns these images. Admission must use the same residency owner,
    // never the CPU texture pool or an independently inferred storage layout.
    // TextureNode/Texture3DNode sampling remains read-only. Volume coordinates
    // come from the pinned Texture3DNode, never an implicit array-layer adapter.
    if (storage && (texture.isDepthTexture || typeof renderer._getSampledTextureInputs !== 'function'))
      fail('TEXTURE', 'Native storage sampling requires color and the shared renderer texture owner');
    if (framebuffer && (!(texture instanceof three.FramebufferTexture) ||
        Object.getPrototypeOf(texture) !== three.FramebufferTexture.prototype || texture.isDepthTexture ||
        texture.isCubeTexture || array || volume || typeof renderer._getSampledTextureInputs !== 'function'))
      fail('TEXTURE', 'Native framebuffer sampling requires a source color FramebufferTexture and the shared renderer texture owner');
    // Source Textures.updateTexture selects this type from the public target;
    // the GPU owner separately selects the actual framebuffer format (including
    // the canvas output intermediate). Normalize before freezing the layout so
    // the first ordered copy does not appear to mutate a compiled texture type.
    if (framebuffer) {
      const inputs = renderer._getSampledTextureInputs();
      if (typeof inputs?.prepareFramebuffer !== 'function')
        fail('TEXTURE', 'Framebuffer inputs require the shared versioned renderer texture owner');
      inputs.prepareFramebuffer(texture, renderer.getRenderTarget()?.texture.type ?? three.UnsignedByteType);
    }
    const depth = texture.isDepthTexture === true;
    if (depth && (!(texture instanceof three.DepthTexture) && !external || texture.renderTarget != null &&
        (!(texture.renderTarget instanceof three.RenderTarget) || texture.renderTarget.depthTexture !== texture) ||
        texture.isCubeTexture && (!(texture instanceof three.CubeDepthTexture) || texture.isCubeDepthTexture !== true ||
          texture.renderTarget == null)))
      fail('TEXTURE', 'Native depth sampling requires a source DepthTexture, attached CubeDepthTexture or external depth import');
    const viewDimension = volume ? '3d' : texture.isCubeTexture === true ? 'cube' : array ? '2d-array' : '2d';
    // The shared owner supplies native cube defaults and no-data allocations.
    // Their source images are deliberately not ready and must not be sampled
    // from CPU bytes during shader construction or PMREM warmup.
    const loadingCube = !target && !compressed && typeof renderer._getSampledTextureInputs === 'function' &&
      (texture.version === 0 || texture.source?.dataReady === false);
    if (!depth && viewDimension === 'cube' && (!(texture instanceof three.CubeTexture) &&
        !(compressed && typeof three.CompressedCubeTexture === 'function' && texture instanceof three.CompressedCubeTexture) ||
        ![three.CubeReflectionMapping, three.CubeRefractionMapping].includes(texture.mapping) ||
        !loadingCube && (!Array.isArray(texture.image) || texture.image.length !== 6 || (target
          ? typeof renderer._getSampledTextureInputs !== 'function' : !compressed && texture.image.some(face =>
          !(face instanceof three.DataTexture && face.isDataTexture === true &&
            ArrayBuffer.isView(face.image?.data) && !(face.image.data instanceof DataView)) &&
          !(typeof renderer._getSampledTextureInputs === 'function' && isThreeSampledImage(face)))))))
      fail('TEXTURE', 'Native cube sampling requires six source data/image/compressed faces or a registered native cube target with reflection or refraction mapping');
    const integerType = integerTextureType(texture);
    const integerData = integerType && (dataVolume || texture.isDataArrayTexture === true || typeof three.DataTexture === 'function' &&
      texture instanceof three.DataTexture && texture.isDataTexture === true && !volume) &&
      !texture.isCubeTexture && !target;
    if (integerType && ((!storage && !integerData && !target && !external) || texture.normalized === true || texture.colorSpace !== three.NoColorSpace))
      fail('TEXTURE', 'Native integer graphics inputs require unnormalized storage, data, external or target-owned textures with NoColorSpace');
    const packed = three.RGBFormat !== undefined && texture.format === three.RGBFormat &&
      (three.UnsignedInt101111Type !== undefined && texture.type === three.UnsignedInt101111Type ||
        three.UnsignedInt5999Type !== undefined && texture.type === three.UnsignedInt5999Type);
    const normalized16 = normalized16Texture(texture);
    const normalized = renderer.hasFeature('texture-formats-tier1') &&
      (three.ByteType !== undefined && texture.type === three.ByteType || normalized16);
    if (!depth && !integerType && (!packed && !normalized && ![three.UnsignedByteType, three.HalfFloatType, three.FloatType].includes(texture.type) ||
        [three.RedIntegerFormat, three.RGIntegerFormat, three.RGBAIntegerFormat, three.RGBIntegerFormat].includes(texture.format)))
      fail('TEXTURE', 'Native graphics texture formats must have floating-point samples');
    if (depth && texture.compareFunction !== null && typeof renderer.hasCompatibility !== 'function')
      fail('SOURCE', 'Native depth comparison requires source renderer compatibility metadata');
    const sourceLayout = compressed || external
      ? renderer._getSampledTextureInputs?.().layoutOf({texture, isSampledTexture: true, isSampler: true, store: false}) : null;
    if ((compressed || external) && !sourceLayout?.texture)
      fail('TEXTURE', 'Missing shared GPU texture sampling layout');
    // Compressed block formats (including BC6H HDR) have filterable float
    // samples independently of the source's upload type. The shared owner
    // validates source classes, mip blocks, color space and device features.
    // ExternalTexture imports keep their actual native format. Source upload
    // metadata never allocates, converts or substitutes the caller's image.
    const sampleType = compressed || external ? sourceLayout.texture.sampleType : integerType ?? (depth ? 'depth' : normalized16 || texture.type === three.FloatType && !renderer.hasFeature('float32-filterable')
      ? 'unfilterable-float' : 'float');
    // The pinned builder lowers non-cube FloatType samples to textureLoad
    // when filtering is unavailable. Public linear controls still select its
    // explicit-level 2D filtering helper; they do not imply a GPU sampler.
    if (sampleType === 'unfilterable-float' && !normalized16 &&
        (texture.type !== three.FloatType || viewDimension === 'cube') &&
        (texture.magFilter !== three.NearestFilter ||
         ![three.NearestFilter, three.NearestMipmapNearestFilter].includes(texture.minFilter)))
      fail('TEXTURE', 'Native float32 texture filtering requires the float32-filterable feature; nearest texel reads remain available');
    if (typeof renderer.backend?.utils?.getTextureSampleData !== 'function')
      fail('SOURCE', 'The native renderer must provide source texture sample metadata');
    const queries = () => {
      const {primarySamples} = renderer.backend.utils.getTextureSampleData(texture), multisampled = primarySamples > 1;
      if (primarySamples !== 1 && !(primarySamples === 4 && depth && viewDimension === '2d'))
        fail('TEXTURE', 'Native graphics require resolved color or one/four-sample 2D depth views');
      return {multisampled, layout: targetLayout ?? sourceLayout ??
        renderer._getSampledTextureInputs?.().layoutOf({texture, isSampledTexture: true, isSampler: true, store: false})};
    };
    // The native sample query begins by acquiring the shared texture owner, and
    // nothing between the two queries mutates sources or owners: let them share
    // one description of an ordinary texture instead of describing it twice.
    const shared = !storage && renderer.backend.utils.getTextureSampleData[NATIVE_SAMPLE_DATA] === true &&
      typeof renderer._getSampledTextureInputs === 'function' ? renderer._getSampledTextureInputs() : null;
    const {multisampled, layout} = typeof shared?.withInspection === 'function' ? shared.withInspection(queries) : queries();
    if ((media || storage || dataVolume || integerData || integerType && target || framebuffer || target && ['cube', '2d-array', '3d'].includes(viewDimension)) && !layout?.texture)
      fail('TEXTURE', 'Missing shared GPU texture sampling layout');
    if (layout && (layout.texture?.sampleType !== sampleType || layout.texture.viewDimension !== viewDimension ||
        (layout.texture.multisampled === true) !== multisampled))
      fail('TEXTURE', 'Native graphics texture bindings must match the source dimension and sample count');
    return nativeShaderTextureLayout(renderer, texture, layout?.texture ?? {sampleType, viewDimension, multisampled});
  }
  function comparison(node, texture = node.value) {
    return texture.isDepthTexture === true && texture.compareFunction !== null &&
      node.isSampleCompare?.() === true && renderer.hasCompatibility(three.Compatibility.TEXTURE_COMPARE);
  }
  function textureValue(node, references = null) {
    const reference = references?.get(node.getBase());
    if (!reference || reference.observed) return node.value;
    let value = reference.material;
    for (const property of reference.properties) value = value?.[property];
    return value;
  }
  const loadingCubes = new WeakMap(), loadingAtlases = new WeakSet(), pendingEnvironments = new WeakMap();
  function trackLoadingTexture(node, texture) {
    const release = renderer._getSampledTextureInputs?.().registerEnvironmentLoadingTexture?.(texture);
    if (release) pendingEnvironments.set(node, release);
  }
  function admitLoadingPMREM(node) {
    // After setup, a pending PMREMNode owns an empty 2D texture flagged
    // as a target. It is not a public render-target attachment.
    const texture = node._texture?.value;
    if (node._pmrem !== null || !node._generator || texture?.constructor !== three.Texture ||
        !texture.isRenderTargetTexture || texture.renderTarget || texture.image !== null || texture.version !== 0) return;
    trackLoadingTexture(node, texture);
    loadingAtlases.add(texture);
  }
  function admitLoadingCube(node, material) {
    const input = node.envNode, cube = node._defaultTexture;
    const selected = input?.isTextureNode ? input.value :
      input?.isMaterialReferenceNode && input.property === 'envMap' ? material.envMap : null;
    if (!(cube instanceof three.CubeTexture) || node._cubeTexture !== cube ||
        node._cubeTextureNode.value !== cube || !pendingPanorama(selected) ||
        !cube.isRenderTargetTexture || cube.renderTarget || cube.version !== 0 || cube.image.length !== 0) return;
    // The generated CubeMapNode owns this private cube. There is no
    // render target. The ordinary loading pool provides six real faces.
    cube.isRenderTargetTexture = false;
    trackLoadingTexture(node, cube);
    loadingCubes.set(node._cubeTextureNode.getBase(), cube);
  }
  const imagePrototypes = [three.Texture, three.DataTexture, three.CanvasTexture].filter(Boolean).map(Type => Type.prototype);
  const materialImage = (texture, format) => !renderer._shaderEncodedOutput && !texture.isRenderTargetTexture &&
    (format === three.RGBAFormat || format === three.RedFormat || format === three.RGFormat) &&
    imagePrototypes.includes(Object.getPrototypeOf(texture));
  const nearestSample = texture => texture.minFilter === three.NearestFilter && texture.magFilter === three.NearestFilter;
  function textureSignature(nodes, references = null, filtering = null, mappings = null, layeredSamplers = null, bindingKeys = null, selections = null) {
    if (!nodes.length) return '[]';
    const aliases = new Map(), checked = new Map(), samples = new Map();
    // One texture can feed dozens of nodes (a PMREM atlas, a shadow depth map).
    // Its sample metadata is an idempotent owner query; ask once per texture.
    const primarySamples = texture => {
      if (!samples.has(texture)) samples.set(texture, renderer.backend.utils.getTextureSampleData(texture).primarySamples);
      return samples.get(texture);
    };
    return JSON.stringify(nodes.map((node, index) => {
      const texture = references ? textureValue(node, references) : node.value;
      const binding = bindingKeys?.[index] ?? texture.uuid;
      if (!aliases.has(binding)) aliases.set(binding, aliases.size);
      if (node.isStorageTextureNode) {
        const layout = storageTextureLayout(node, texture);
        // The source binding freezes mipLevel during shader construction.
        // A later setMipLevel alone does not rebind it; material invalidation
        // or a new graph selects a new view. Exact formats remain structural
        // because storage texture declarations include their format in WGSL.
        return [aliases.get(binding), 'storageTexture', layout.format, layout.viewDimension,
          texture.channel, node.sampler, node.updateMatrix, node.groupNode?.name];
      }
      inspectIntegerRead(node, texture);
      if (!checked.has(texture)) checked.set(texture, inspectTexture(texture));
      // The pinned builder aliases uniforms by texture UUID. Keep that alias
      // partition, not the identities themselves, in the structural signature:
      // replacing one compatible sampled image must not rebuild the shader.
      // Validated filterable colors share the source f32 sample/filter shader
      // and native binding layout, including FloatType when the device enables
      // float32-filterable. Effects choose precision in updateBefore, after
      // consumer construction. Keep unfilterable, integer and depth types
      // separate; the image owner still validates exact formats/generations.
      // FloatType compressed sources still select the pinned builder's manual
      // filtering path without float32-filterable, despite a float GPU layout.
      const type = checked.get(texture).sampleType === 'float' &&
        (texture.type !== three.FloatType || renderer.hasFeature('float32-filterable')) ? 'float-color' : texture.type;
      // CubeMapNode replaces its loading cube at updateBefore. r186 keeps
      // the built sampling code, but the new target must pass layout checks.
      const sampling = texture.isCubeTexture && texture.isRenderTargetTexture
        ? loadingCubes.get(node.getBase?.() ?? node) ?? texture : texture;
      // Only the load path embeds wrap arithmetic in WGSL. A real sampler
      // resolves its current address modes at capture, including after updates.
      const wraps = (texture.is3DTexture === true || texture.isData3DTexture === true) && !layeredSamplers?.has(node)
        ? [texture.wrapS, texture.wrapT, texture.wrapR]
        : node.sampler === true && integerTextureType(texture) ? [texture.wrapS, texture.wrapT] : null;
      // An untagged loading texel and its eventual linear atlas both use
      // the same sample instruction without any transfer conversion.
      let colorSpace = loadingAtlases.has(texture) ? three.LinearSRGBColorSpace : sampling.colorSpace;
      // The validated R, RG and RGBA float views all return a vec4f from
      // texture_2d<f32>. Keep the slot's original format in the program key.
      // The image owner still selects the live storage format and sRGB view.
      const selection = selections?.[index], format = texture.format;
      const image = selection?.format !== undefined && type === 'float-color' && materialImage(texture, format);
      if (image && (colorSpace === three.SRGBColorSpace || colorSpace === three.LinearSRGBColorSpace))
        colorSpace = three.NoColorSpace;
      return [aliases.get(binding), type, image ? selection.format : format, colorSpace, selection?.channel ?? texture.channel,
        sampling.isRenderTargetTexture === true, texture.isFramebufferTexture === true, texture.normalized === true, texture.isCubeTexture === true,
        texture.isDataArrayTexture === true, texture.isStorageTexture === true, texture.isArrayTexture === true,
        texture.isCompressedTexture === true, texture.isCompressedArrayTexture === true, texture.isCompressedCubeTexture === true,
        texture.isVideoTexture === true, texture.isVideoFrameTexture === true,
        texture.is3DTexture === true, texture.isData3DTexture === true, node.isTexture3DNode === true,
        wraps,
        texture.isCubeTexture === true ? mappings?.get(node) ?? sampling.mapping : null,
        primarySamples(texture),
        texture.isDepthTexture === true, texture.isDepthTexture === true ? texture.compareFunction : null,
        node.isSampleCompare?.() === true, texture.isDepthTexture === true && texture.compareFunction !== null
          ? renderer.hasCompatibility(three.Compatibility.TEXTURE_COMPARE) : null,
        // A map exchange can change sampler parameters, but only a new
        // builder can switch between textureLoad and textureSample.
        filtering && image ? selection.nearest :
          filtering?.has(sampling) ? filtering.get(sampling) : nearestSample(sampling),
        node.sampler, node.updateMatrix, node.groupNode?.name];
    }));
  }
  // Keep the same map-slot reads and their order across node updates, even
  // for ordinary untextured materials. Only the empty layout is constant.
  const noMaps = JSON.stringify([[], null, '[]']);
  const noTangentMaps = JSON.stringify([[], three.TangentSpaceNormalMap, '[]']);
  function selectedMapValue(material, key, channels) {
    const observed = channels?.get(key)?.observed;
    return observed ? observed.value : material[key];
  }
  function materialMapSignature(material, filtering = null, slots = null, channels = null) {
    let maps;
    for (const key of channels?.keys() ?? MATERIAL_MAPS)
      if (selectedMapValue(material, key, channels)?.isTexture) (maps ??= []).push(key);
    // MaterialNode chooses the normal space at setup. For selected built-in
    // slots the RenderObject key already owns that choice, even on uploads.
    const normal = channels ? null : material.normalMapType;
    if (!maps) return normal == null ? noMaps : normal === three.TangentSpaceNormalMap ? noTangentMaps :
      JSON.stringify([[], normal, '[]']);
    return JSON.stringify([maps, normal,
      textureSignature(maps.map(key => ({value: selectedMapValue(material, key, channels)})), null, filtering, null, null,
        slots && maps.map(key => slots.get(key)), channels && maps.map(key => channels.get(key)))]);
  }
  function retainMaterialMaps(state) {
    // r186 deduplicates texture uniforms once at construction. A retained
    // RenderObject keeps those bindings when compatible maps split or merge.
    // Compare every slot against its *old* layout before accepting the new
    // partition for this draw. Later callback edits still fail capture.
    const slots = state.mapSlots;
    if (!slots) return;
    for (const [key, uuid] of slots) if (state.material[key]?.uuid !== uuid) {
      const {material, textureFiltering} = state;
      if (materialMapSignature(material, textureFiltering, slots, state.mapChannels) === state.materialMapSignature) {
        state.materialMapSignature = materialMapSignature(material, textureFiltering, null, state.mapChannels);
        for (const key of slots.keys()) slots.set(key, material[key].uuid);
      }
      return;
    }
  }
  // Sprite shader construction branches on attenuation and the presence of
  // an anchor reference. Values of center/rotation/scale stay live uniforms.
  function spriteSignature(material, object) {
    if (materialPrototype(material) === three.PointsNodeMaterial?.prototype)
      return JSON.stringify([material.sizeAttenuation, object.isPoints === true]);
    return materialPrototype(material) === three.SpriteNodeMaterial.prototype
      ? JSON.stringify([material.sizeAttenuation, object.center?.isVector2 === true]) : null;
  }
  function wideLineSignature(material) {
    if (materialPrototype(material) !== three.Line2NodeMaterial?.prototype) return null;
    // Width, dash sizes and offset values are live uniforms. These controls
    // instead change expansion, attributes, fragment coverage or framebuffer
    // dependencies, so an already captured program cannot accept a new shape.
    return JSON.stringify([material.worldUnits, material.dashed, material.transparent, material.vertexColors,
      ...[...DASH_SLOTS].map(key => sourceId(material[key]))]);
  }
  function volumeSignature(material) {
    if (materialPrototype(material) !== three.VolumeNodeMaterial?.prototype) return null;
    // The source calls these graph constructors with positionRay while building
    // its loop. Keep their identities/graphs structural; steps and captured
    // uniforms remain live values at the source RENDER/OBJECT frequencies.
    return JSON.stringify(['offsetNode', 'depthNode', ...VOLUME_FUNCTION_SLOTS].map(key => {
      const node = material[key];
      return [sourceId(node), node?.isNode === true ? node.getCacheKey() : null];
    }));
  }
  function geometrySignature(material) {
    const node = material.geometryNode;
    return node == null ? null : JSON.stringify([sourceId(node), node.getCacheKey()]);
  }
  function backdropSignature(material) {
    if (material.backdropNode == null && material.backdropAlphaNode == null) return null;
    return JSON.stringify(['backdropNode', 'backdropAlphaNode'].map(key => {
      const node = material[key];
      return [sourceId(node), node?.isNode === true ? node.getCacheKey() : null];
    }));
  }
  function customGeometrySetup(material) {
    const node = materialDataProperty(material, 'geometryNode');
    return material instanceof three.NodeMaterial && node instanceof three.ComputeNode &&
      materialDataProperty(node, 'setup') !== three.ComputeNode.prototype.setup;
  }
  function lazyGeometrySetup(material) {
    if (!(material instanceof three.NodeMaterial)) return false;
    let node = materialDataProperty(material, 'geometryNode');
    if (node instanceof three.VarNode && Object.getPrototypeOf(node) === three.VarNode.prototype)
      node = materialDataProperty(node, 'node');
    return materialDataProperty(node, 'isShaderCallNodeInternal') === true;
  }
  function inspectCompute(node, sharedSetup = false) {
    const source = three.ComputeNode?.prototype;
    const callbacks = ['updateBefore', 'update', 'updateAfter'],
      frequencies = ['updateBeforeType', 'updateType', 'updateAfterType'],
      methods = ['setup', 'generate', 'getUpdateBeforeType', 'getUpdateType', 'getUpdateAfterType', 'updateReference'];
    if (!source || !(node instanceof three.ComputeNode))
      fail('STORAGE', 'Render-triggered compute requires a source ComputeNode');
    // Admission must not evaluate an application's lifecycle getters before
    // NodeFrame reaches its update boundary. Inherited ordinary methods retain
    // their original receiver and run through the same compute/storage owner.
    for (let owner = node; owner && owner !== source; owner = Object.getPrototypeOf(owner))
      for (const key of [...callbacks, ...frequencies, ...methods]) {
        const property = Object.getOwnPropertyDescriptor(owner, key);
        if (property && !Object.hasOwn(property, 'value'))
          fail('STORAGE', 'Render-triggered compute requires ordinary lifecycle properties');
      }
    // Custom setup runs only under source shared graphics-builder ownership.
    // Pinned generation keeps compute writes out of graphics, while the pinned
    // update selector prevents recursive self-dispatch from the compute pass.
    if ((!sharedSetup && node.setup !== source.setup) || typeof node.setup !== 'function' ||
        ['generate', 'getUpdateBeforeType'].some(key => node[key] !== source[key]) ||
        ['getUpdateType', 'getUpdateAfterType', 'updateReference'].some(key => node[key] !== three.Node.prototype[key]) ||
        frequencies.some(key => !['none', 'frame', 'render', 'object'].includes(node[key])) ||
        callbacks.some(key => typeof node[key] !== 'function'))
      fail('STORAGE', 'Render-triggered compute requires pinned construction and scheduling with ordinary update callbacks');
  }
  function sssSignature(material) {
    if (materialPrototype(material) !== three.MeshSSSNodeMaterial?.prototype) return null;
    // The retained SSS model consumes these graphs during construction. Slot
    // replacement (including disabling thicknessColorNode) needs a new graph;
    // node uniform values remain live at their source update frequencies.
    return JSON.stringify([...SSS_SLOTS].map(key => {
      const node = material[key];
      return [sourceId(node), node?.isNode === true ? node.getCacheKey() : null];
    }));
  }
  const wideLineCoverage = material => materialPrototype(material) === three.Line2NodeMaterial?.prototype &&
    material.alphaToCoverage && renderer.currentSamples > 0;
  function transmissionSignature(material, side = material.side) {
    if (!physicalPrototypes.includes(materialPrototype(material))) return null;
    return JSON.stringify([material.useTransmission, material.useDispersion, material.useTransmission ? side : null,
      ...['transmissionNode', 'thicknessNode', 'attenuationDistanceNode', 'attenuationColorNode', 'dispersionNode']
        .map(key => sourceId(material[key]))]);
  }
  // Capture selects the scene cache key once. Standalone program calls
  // without that selection still inspect their scene directly.
  const selectedFogNode = context => context.selectedFogNode === undefined ? context.scene?.fogNode : context.selectedFogNode;
  function fogGraph(material, context = {}) {
    // NodeManager.getFogNode gives a truthy authored graph precedence over the
    // ordinary fog, while NodeMaterial.setupOutput consumes it only when enabled.
    const node = material.fog === true ? selectedFogNode(context) || null : null;
    if (node && (node.isNode !== true || typeof node.getCacheKey !== 'function'))
      fail('FOG', 'Native scene fog graphs require a source TSL node');
    return node;
  }
  function sourceFog(material, context = {}) {
    if (material.fog !== true || fogGraph(material, context)) return null;
    const fog = context.scene?.fog;
    if (fog == null) return null;
    const linear = Object.getPrototypeOf(fog) === three.Fog.prototype,
      exponential = Object.getPrototypeOf(fog) === three.FogExp2.prototype;
    if (!(linear && fog.isFog === true && !fog.isFogExp2 ||
        exponential && fog.isFogExp2 === true && !fog.isFog) ||
        !(fog.color instanceof three.Color) || fog.color.isColor !== true)
      fail('FOG', 'Native scene fog requires an ordinary source Fog/FogExp2 and Color');
    return fog;
  }
  const noFog = JSON.stringify([true, null, null, null]), disabledFog = JSON.stringify([false, null, null, null]);
  function fogSignature(material, context) {
    const node = fogGraph(material, context), fog = sourceFog(material, context);
    const enabled = material.fog === true;
    if (!node && !fog) return enabled ? noFog : disabledFog;
    return JSON.stringify([enabled, sourceId(fog), fog ? fog.isFogExp2 ? 'exp2' : 'linear' : null,
      node ? [sourceId(node), node.getCacheKey()] : null]);
  }
  function fogNodeFor(fog) {
    if (!fog) return null;
    const exponential = fog.isFogExp2 === true, previous = fogNodes.get(fog);
    if (previous?.exponential === exponential) return previous.node;
    // Retain NodeManager.updateFog's exact source graph and render group. Its
    // references read live source fields through NodeFrame; only graph identity
    // and kind belong in the program key, never color/range/density values.
    const {reference, renderGroup} = three.TSL;
    const color = reference('color', 'color', fog).setGroup(renderGroup);
    const node = exponential
      ? three.TSL.fog(color, three.TSL.densityFogFactor(reference('density', 'float', fog).setGroup(renderGroup)))
      : three.TSL.fog(color, three.TSL.rangeFogFactor(reference('near', 'float', fog).setGroup(renderGroup),
        reference('far', 'float', fog).setGroup(renderGroup)));
    fogNodes.set(fog, {exponential, node});
    return node;
  }
  function sceneFogNode(context) {
    // NodeManager supplies the scene entrance to custom setup independently
    // of the ordinary material.fog output switch and renderer lighting.
    const material = {fog: true};
    return fogGraph(material, context) || fogNodeFor(sourceFog(material, context));
  }
  function inspect(material, object, context = {}, preparedPrototype = undefined) {
    live();
    const sourceMaterial = material;
    const extension = materialExtension(material);
    if (extension) inspectMaterialAccessors(material);
    if (hasThreeCustomProgramCacheKey(three, material) && typeof cacheKeyProperty(material)?.value !== 'function')
      fail('HOOK', 'Native custom program cache keys require an ordinary callable property');
    if (material instanceof three.Material) inspectLegacyCompileHook(material);
    material = prepareMaterial(material, preparedPrototype === undefined
      ? retainedMaterialPrototype(material, object, context) : preparedPrototype);
    const {scene, camera} = context;
    if (!(material instanceof three.NodeMaterial) || materialPrototype(material) === null)
      fail('MATERIAL', 'Native node graphs require Basic, Normal, Matcap, Toon, Lambert, Phong, Standard, Physical, SSS, Shadow, Sprite, Points, LineBasic, LineDashed, Line2, Volume or unlit base NodeMaterial');
    if (extension && (renderer.library.fromMaterial !== three.StandardNodeLibrary.prototype.fromMaterial ||
        renderer.library.getMaterialNodeClass !== three.StandardNodeLibrary.prototype.getMaterialNodeClass))
      fail('MATERIAL', 'Native material extensions require the pinned node-library conversion and class lookup');
    const prototype = materialPrototype(material), lit = litMaterial(material),
      phong = prototype === three.MeshPhongNodeMaterial.prototype, standard = standardPrototypes.includes(prototype),
      physical = physicalPrototypes.includes(prototype), sss = prototype === three.MeshSSSNodeMaterial?.prototype,
      points = prototype === three.PointsNodeMaterial?.prototype,
      sprite = prototype === three.SpriteNodeMaterial.prototype || points,
      dashed = prototype === three.LineDashedNodeMaterial?.prototype || prototype === three.Line2NodeMaterial?.prototype,
      volume = prototype === three.VolumeNodeMaterial?.prototype;
    if (!lit && !material.isMeshBasicNodeMaterial && material.lights !== false)
      fail('LIGHTS', 'Base NodeMaterial graphs must be unlit');
    const geometrySetup = customGeometrySetup(sourceMaterial) || lazyGeometrySetup(sourceMaterial);
    // Preflight can run before RenderObject compares its dynamic key. The
    // existing builder still owns old lights. New identities need admission.
    const prior = context.sourceRenderContext === undefined ? undefined :
      customKeyCache.get(object)?.get(sourceMaterial)?.get(builderChain(context, context.sourceRenderContext));
    const lights = sourceLights(material, context, extension || geometrySetup, prior?.entry?.sharedBuilder?.builtLightClasses);
    const lightsNode = authoredLightsNode(material);
    const authoredNodes = new Set(authoredLightings(lightsNode));
    if (physical && material.useTransmission && (typeof renderer.copyFramebufferToTexture !== 'function' ||
        typeof renderer.getCanvasTarget !== 'function' || typeof renderer._getSampledTextureInputs !== 'function'))
      fail('TRANSMISSION', 'Native physical transmission and dispersion require the captured scene-color pass');
    sourceEnvironment(material, context);
    if (!(object instanceof three.Mesh || object instanceof three.Sprite ||
        three.Points && object instanceof three.Points || three.Line && object instanceof three.Line && !object.isLineLoop) ||
        !(object.geometry instanceof three.BufferGeometry) ||
        object.geometry.isInstancedBufferGeometry && !(object.geometry instanceof three.InstancedBufferGeometry))
      fail('OBJECT', 'Native node graphs require source meshes, sprites, points or non-loop lines with BufferGeometry');
    inspectInstances(object);
    inspectThreeNativeBatch(three, object, fail);
    inspectSkinning(object);
    inspectMorphs(object);
    if (camera) inspectThreeNativeCamera(three, camera);
    // Inspect the scene input conservatively. Only the source key and
    // NodeMaterial.setupOutput may evaluate an effectful fog switch.
    const fogInput = context.sourceRenderContext !== undefined && litInputs(three, prototype) &&
      Object.getOwnPropertyDescriptor(material, 'fog')?.get ? {fog: true} : material;
    sourceFog(fogInput, context);
    inspectThreeNodeClipping(three, context, maxNodes, fail);
    if (material.clippingPlanes?.length || renderer.clippingPlanes?.length)
      fail('EFFECT', 'Native WebGPU clipping uses source ClippingGroup objects, not legacy material or renderer planes');
    if (typeof material.alphaToCoverage !== 'boolean')
      fail('RASTER', 'Native alpha-to-coverage requires the source boolean flag');
    const selectedSides = context.sourceRenderContext !== undefined && context.sidePass !== undefined;
    if (!selectedSides && material.transparent && material.side === three.DoubleSide && !material.forceSinglePass &&
        !(context.compilation === true && context.sidePass === true))
      fail('RASTER', 'Transparent DoubleSide node graphs require captured FrontSide and BackSide draw variants');
    inspectRendererContext();
    const pipelineContext = inspectThreePipelineContext(three, renderer, material, object, effects);
    // The pinned WebGPU renderer does not invoke Material's legacy
    // onBeforeCompile or onBeforeRender hooks. Preserve those source properties
    // without treating them as shader effects. RenderObject does invoke custom
    // program cache keys at its construction/invalidation boundaries. The
    // shared rigid PBR profile has that complete source cache lifecycle.
    if ((extension || hasThreeCustomProgramCacheKey(three, sourceMaterial)) && !sharedConstruction(sourceMaterial, material,
      object, context, lights, inspectRendererContext(), true))
      fail('HOOK', 'Native material extensions and custom program keys require their shared source construction profile');
    for (const key of Object.keys(material)) {
      if (selectedSides && key === 'forceSinglePass') continue;
      // Primitive selection owns this scalar. Texture discovery runs during
      // projection as well as compilation and must not invoke its getter.
      if (key === 'wireframe' && context.sourceRenderContext !== undefined && litInputs(three, prototype)) continue;
      // Scoped lit getters run in the source key, builder and NodeFrame.
      // The actual texture binding is checked after the builder selects it.
      if (context.sourceRenderContext !== undefined && (MATERIAL_MAPS.has(key) || litShaderFlags.has(key)) &&
          Object.getOwnPropertyDescriptor(material, key)?.get && litKeyInput(three, prototype, key)) continue;
      const value = material[key];
      if (value?.isTexture) {
        // sourceEnvironment validates only the selected, active input. An
        // envNode or disabled lighting leaves an unused map unobserved.
        if (key === 'envMap' && (standard || basicEnvironmentMaterial(material))) continue;
        if (!MATERIAL_MAPS.has(key)) {
          // A custom setup method decides whether an application-owned texture
          // participates. Validate consumed bindings after source construction.
          if (extension) continue;
          // An authored vertex graph can fetch a prior framebuffer copy via
          // the material (LensflareMesh uses occlusionMap). Keep the native
          // texture owner's type, layout and lifetime checks.
          if (prototype === three.NodeMaterial.prototype && value.isFramebufferTexture === true &&
              materialDataProperty(material, 'vertexNode')?.isNode) {
            inspectTexture(value);
            continue;
          }
          fail('TEXTURE', `Native node graph material texture ${key} is not admitted`);
        }
        if (integerTextureType(value))
          fail('TEXTURE', 'Native integer inputs require authored texel loads, not floating-point material map slots');
        if (value.isCubeTexture || value.is3DTexture || value.isData3DTexture || value.isStorageTexture && value.isArrayTexture)
          fail('TEXTURE', 'Native material map slots require ordinary 2D textures');
        inspectTexture(value);
      }
      if (key.endsWith('Node') && value != null && !SLOTS.has(key) && !(sprite && SPRITE_SLOTS.has(key)) &&
          !(points && POINT_SLOTS.has(key)) && !(dashed && DASH_SLOTS.has(key)) &&
          !(volume && (key === 'offsetNode' || VOLUME_FUNCTION_SLOTS.has(key))) &&
          !(key === 'normalNode' && (lit || normalPrototypes.includes(prototype))) &&
          !(phong && PHONG_SLOTS.has(key)) && !(standard && STANDARD_SLOTS.has(key)) &&
          !(key === 'envNode' && (basicEnvironmentMaterial(material) ||
            prototype === three.MeshToonNodeMaterial.prototype && value.isNode === true && !value.isLightingNode)) &&
          !(physical && PHYSICAL_SLOTS.has(key)) &&
          !(sss && SSS_SLOTS.has(key)) &&
          !SHADOW_SLOTS.has(key) &&
          !(key === 'contextNode' && pipelineContext !== null) && !(extension && value?.isNode === true))
        fail('GRAPH', `Native node graph slot ${key} is not admitted`);
    }
    const mrt = inspectThreeMRT(three, renderer, material);
    const sharedSetup = (customGeometrySetup(sourceMaterial) || lazyGeometrySetup(sourceMaterial)) && sharedConstruction(sourceMaterial, material,
      object, context, lights, inspectRendererContext(), true)?.geometrySetup === true;
    const seen = new Set(), stack = [...GRAPH_SLOTS.map(key => {
      const value = key === 'lightsNode' ? lightsNode : material[key];
      // setupDiffuseColor wraps a numeric threshold in float() itself.
      return key === 'alphaTestNode' && typeof value === 'number' ? null : value;
    }).filter(Boolean),
      ...(extension ? Object.values(material).filter(value => value?.isNode === true) : []),
      ...(volume ? [...VOLUME_FUNCTION_SLOTS].map(key => material[key]).filter(node => typeof node === 'function' && node.isNode === true) : []),
      ...authoredNodes,
      ...[environmentGraph(material, context), fogGraph(fogInput, context)].filter(Boolean), ...(mrt?.nodes ?? [])];
    while (stack.length) {
      const node = stack.pop();
      if (seen.has(node)) continue;
      seen.add(node);
      if (seen.size > maxNodes) fail('LIMIT', 'Native node graph exceeds its node budget');
      checkNode(node, lightsNode, lights, null, null, material, authoredNodes, null, sharedSetup);
      if (node instanceof three.BufferAttributeNode) inspectAttributeInput(node, object);
      // A compute body has its own writable-resource validation at dispatch.
      // Its generated graphics output is checked after source construction.
      if (!node.isComputeNode && typeof node.getChildren === 'function') for (const child of node.getChildren()) stack.push(child);
    }
    return material;
  }
  function sourceMaterialLighting(node, material) {
    if (!material || !mayUseLights(material) || material.fragmentNode != null) return false;
    const prototype = Object.getPrototypeOf(node);
    if (prototype === three.EnvironmentNode.prototype && standardPrototypes.includes(materialPrototype(material)) ||
        prototype === three.BasicEnvironmentNode?.prototype && basicEnvironmentMaterial(material)) {
      const reference = node.envNode;
      if (material.envNode) return reference === material.envNode;
      return material.envMap?.isTexture === true && reference instanceof three.MaterialReferenceNode &&
        Object.getPrototypeOf(reference) === three.MaterialReferenceNode.prototype &&
        reference.property === 'envMap' && reference.material === null &&
        reference.uniformType === (material.envMap.isCubeTexture ? 'cubeTexture' : 'texture') &&
        reference.updateReference === three.MaterialReferenceNode.prototype.updateReference;
    }
    if (prototype === three.AONode.prototype)
      return (material.aoNode != null || material.aoMap?.isTexture === true) && node.aoNode === three.TSL.ambientOcclusion;
    if (material.lightMap?.isTexture !== true) return false;
    return material.isMeshBasicNodeMaterial === true
      ? prototype === three.BasicLightMapNode.prototype && node.lightMapNode === three.TSL.materialLightMap
      : prototype === three.IrradianceNode.prototype && node.node === three.TSL.materialLightMap;
  }
  function checkNode(node, lightsNode = null, lights = [], environmentNode = null, boundTextures = null, material = null, contextLightings = null, shadowGraphs = null, sharedSetup = false, sourceBuilder = null) {
    if (!node?.isNode) fail('GRAPH', 'Expected source TSL nodes');
    if (node.isStorageArrayElementNode && node.node?.structTypeNode && node.node.isAtomic === true)
      fail('STORAGE', 'Native atomic structs use direct source member access, not array indexing');
    if (node.isComputeNode) { inspectCompute(node, sharedSetup); return; }
    if (node.isPassNode === true) inspectThreeNativePass(three, renderer, node);
    if (node.isPassTextureNode === true) {
      if (node.passNode?.isPassNode === true) inspectThreeNativePass(three, renderer, node.passNode);
      else effects.inspectTexture(node);
    }
    if (node.isRTTNode === true || typeof three.RTTNode === 'function' && node instanceof three.RTTNode)
      effects.inspectRenderToTexture(node);
    effects.inspectReflector(node);
    if (node.isTexture3DNode && (node.constructor !== three.Texture3DNode ||
        Object.getPrototypeOf(node) !== three.Texture3DNode.prototype || node.gatherNode != null))
      fail('TEXTURE', 'Native volume graphs require the pinned Texture3DNode without unsupported 3D gathers');
    if (node.isStorageTextureNode) storageTextureLayout(node);
    else if (node.isTextureNode) {
      if (node.isCubeTextureNode && (node.constructor !== three.CubeTextureNode ||
          Object.getPrototypeOf(node) !== three.CubeTextureNode.prototype || node.sampler !== true))
        fail('TEXTURE', 'Native cube graphs require the source CubeTextureNode with sampled direction coordinates');
      if ((node.isCubeTextureNode === true) !== (node.value?.isCubeTexture === true))
        fail('TEXTURE', 'Native texture nodes must match their 2D or cube source view');
      // Source shader functions introduce unbound TextureNode parameters with
      // an empty placeholder image. Only real native bindings need residency;
      // authored graph inputs were already inspected before construction.
      if (boundTextures === null && node === material?.envNode && basicEnvironmentMaterial(material) && pendingPanorama(node.value)) return;
      if (boundTextures === null || boundTextures.has(node.value)) {
        if ((node.isTexture3DNode === true) !== (node.value?.is3DTexture === true || node.value?.isData3DTexture === true))
          fail('TEXTURE', 'Native volume samples require matching Texture3DNode and source 3D texture dimensions');
        inspectIntegerRead(node);
        if (normalized16Texture(node.value) && (node.isCubeTextureNode || node.biasNode != null ||
            node.gradNode != null || node.gatherNode != null || node.isTexture3DNode && node.sampler !== false &&
            node.levelNode != null && [three.LinearFilter, three.LinearMipmapNearestFilter,
              three.NearestMipmapLinearFilter, three.LinearMipmapLinearFilter].some(filter =>
              node.value.minFilter === filter || node.value.magFilter === filter)))
          fail('TEXTURE', 'Normalized 16-bit graphics inputs require source texel loads without cube sampling, bias, gradients, gather or filtered 3D levels');
        const layout = inspectTexture(node.value);
        // Default FloatType samples use source loads. Bias/gradient/gather
        // still require a sampler, and r186's explicit filtering helper has
        // no volume overload. Do not turn these into invalid GPU bindings.
        if (layout.sampleType === 'unfilterable-float' && node.value.type === three.FloatType &&
            node.value.isDepthTexture !== true &&
            [three.LinearFilter, three.LinearMipmapNearestFilter, three.NearestMipmapLinearFilter,
              three.LinearMipmapLinearFilter].some(filter => node.value.minFilter === filter || node.value.magFilter === filter) &&
            (node.isCubeTextureNode || node.biasNode != null || node.gradNode != null || node.gatherNode != null ||
              node.isTexture3DNode && node.sampler !== false && node.levelNode != null))
          fail('TEXTURE', 'Native unfilterable float32 graphics inputs require source texel loads without cube sampling, bias, gradients, gather or filtered 3D levels');
        if (layout.multisampled && (node.isSampleCompare?.() === true || node.biasNode != null ||
            node.gradNode != null || node.gatherNode != null || node.sampler !== false && node.levelNode != null &&
            (node.value.minFilter === three.LinearFilter || node.value.magFilter === three.LinearFilter)))
          fail('TEXTURE', 'Multisampled depth supports source texel loads without comparison, gather, gradients, bias or filtered levels');
        if (node.isSampleCompare?.() === true && (!node.value.isDepthTexture || node.value.compareFunction === null || !node.sampler))
          fail('TEXTURE', 'Native comparison sampling requires an attached depth texture with a comparison function');
        // r186 suppresses nongather FloatType sampler uniforms without this
        // feature and caches availability across builders. Check both the
        // device and the actual builder before admitting a comparison.
        if (node.value.isExternalTexture === true && comparison(node) && node.value.type === three.FloatType &&
            node.gatherNode == null && (!renderer.hasFeature('float32-filterable') ||
              sourceBuilder?.isAvailable('float32Filterable') === false))
          fail('TEXTURE', 'Pinned FloatType external depth comparisons require float32-filterable; textureLoad remains available');
      }
      if (node.depthNode !== null && node.value?.isDataArrayTexture !== true && node.value?.isCompressedArrayTexture !== true &&
          !(node.value?.isArrayTexture === true && (node.value.isStorageTexture === true ||
            node.value.isRenderTargetTexture === true || node.value.isDepthTexture === true && node.value.renderTarget != null)))
        fail('TEXTURE', 'Native layer coordinates require source data, compressed, storage or target-owned array textures');
    } else if (node.constructor === three.PMREMNode) inspectPMREMNode(node);
    else if (node.value?.isTexture)
      fail('TEXTURE', 'Native graphics textures require source TextureNode or PMREMNode bindings');
    if (node.isStorageBufferNode) inspectStorage(node);
    else if (managedUniformBuffer(node)) inspectUniformArray(node);
    else if (rawUniformBuffer(node)) inspectUniformBuffer(node);
    else if (!(node instanceof three.BufferAttributeNode) &&
        (node.isBufferNode || node.isBufferAttributeNode || node.isComputeNode))
      fail('STORAGE', 'Unsupported managed buffers and compute graphs are not admitted');
    if (node.isAssignNode) {
      const seen = new Set(), targets = [node.targetNode];
      while (targets.length) {
        const target = targets.pop(); if (!target || seen.has(target)) continue;
        seen.add(target);
        if (target.isStorageBufferNode) fail('STORAGE', 'Native graphics storage bindings are read-only');
        if (nativeUniformBuffer(target)) fail('UNIFORM', 'Native graphics uniform buffers are read-only');
        if (target instanceof three.BufferAttributeNode) fail('ATTRIBUTE', 'Native graphics buffer attributes are read-only');
        // An explicit local variable owns a value copied from its initializer;
        // assigning it does not write back to the source storage address.
        if (target.isVarNode && target.intent === false) continue;
        // r186 makes a single-record atomic struct writable in the fragment
        // stage, including its ordinary scalar/vector/matrix members. Follow
        // only a selected non-atomic member: assigning the whole record or an
        // atomic member still requires rejection. Binding validation below
        // enforces the source fragment-only access before native execution.
        if (target.isMemberNode && target.structNode?.isStorageBufferNode &&
            target.structNode.isAtomic === true) {
          const storage = target.structNode;
          const member = storage.structTypeNode?.membersLayout?.find(member => member.name === target.property);
          if (member && member.atomic !== true) { inspectStorage(storage); continue; }
        }
        if (target.structNode) targets.push(target.structNode);
        // Assignment addresses follow the node/target chain; an index expression
        // may read storage without making the assigned local variable writable.
        if (target.node) targets.push(target.node);
        if (target.targetNode) targets.push(target.targetNode);
      }
    }
    if (node.isLightingNode || node.isLightsNode || node.isLightingContextNode || node.light?.isLight || node instanceof three.ShadowNode) {
      const admitted = lightsNode && (node === lightsNode || sourceMaterialLighting(node, material) ||
        contextLightings?.has(node) && !node.isAnalyticLightNode && !node.light?.isLight ||
        environmentNode && node.constructor === three.EnvironmentNode && node.envNode === environmentNode ||
        checkAnalyticLight(node, lights) || shadowGraphs?.roots.has(node) && !(node instanceof three.ShadowNode) ||
        (lights.includes(node.light) || shadowGraphs?.children.has(node)) &&
          registerThreeNativeShadow(three, renderer, node, shadowGraphs?.children.get(node)));
      if (!admitted) fail('LIGHTS', 'Only the captured source scene light and environment context is admitted');
    }
    if (node.isOutputStructNode && Object.getPrototypeOf(node) !== three.OutputStructNode.prototype &&
        Object.getPrototypeOf(node) !== three.MRTNode.prototype)
      fail('MRT', 'Native fragment output structs require the pinned output node construction');
  }
  const morphAccessorFields = new Map([
    [Object.getOwnPropertyDescriptor(three.Material.prototype, 'alphaTest').get, '_alphaTest'],
    ...['anisotropy', 'clearcoat', 'iridescence', 'dispersion', 'retroreflectivity', 'sheen', 'transmission'].map(name =>
      [Object.getOwnPropertyDescriptor(three.MeshPhysicalMaterial.prototype, name).get, `_${name}`])]);
  const keyedMorphAccessors = new Set([
    Object.getOwnPropertyDescriptor(three.NodeMaterial.prototype, 'type')?.get,
    ...['useClearcoat', 'useIridescence', 'useSheen', 'useAnisotropy', 'useTransmission', 'useDispersion', 'useRetroreflection'].map(name =>
      Object.getOwnPropertyDescriptor(three.MeshPhysicalNodeMaterial.prototype, name)?.get),
    Object.getOwnPropertyDescriptor(three.MeshSSSNodeMaterial?.prototype ?? {}, 'useSSS')?.get,
  ].filter(Boolean));
  function morphConstructionKey(material, geometry) {
    // Supplement keyOf with the pinned RenderObject's material-property and
    // morph-identity dimensions. Read descriptors, not application getters;
    // unproven values retain the existing reconstruction path.
    const unknown = Symbol(), descriptors = Object.getOwnPropertyDescriptors(material), values = [];
    const data = (object, name) => {
      for (let source = object; source; source = Object.getPrototypeOf(source)) {
        const descriptor = Object.getOwnPropertyDescriptor(source, name);
        if (descriptor) return Object.hasOwn(descriptor, 'value') ? descriptor.value : unknown;
      }
      return undefined;
    };
    const encode = (name, value) => {
      if (value === unknown) return null;
      if (typeof value === 'number') return name === 'side' ? String(value) : value !== 0 ? '1' : '0';
      if (typeof value === 'function') {
        if (data(value, 'toString') !== functionToString || data(value, Symbol.toPrimitive) != null) return null;
        const text = functionToString.call(value); return /\{\s*\[native code\]\s*\}$/.test(text) ? null : text;
      }
      if (value === null || typeof value !== 'object') return String(value);
      const texture = data(value, 'isTexture'); if (texture === unknown) return null;
      if (!texture) return '{}';
      let key = '{';
      for (const field of ['mapping', ...(renderer.backend?.isWebGPUBackend === true ? ['magFilter', 'minFilter', 'wrapS', 'wrapT', 'wrapR'] : [])]) {
        const component = data(value, field);
        if (component === unknown || component !== null && ['object', 'function', 'symbol'].includes(typeof component)) return null;
        key += component;
      }
      return key + '}';
    };
    const append = (name, value) => { const key = encode(name, value); if (key === null) return false; values.push(key); return true; };
    if (!(material instanceof three.NodeMaterial) && !append('onBeforeCompile', data(material, 'onBeforeCompile'))) return null;
    for (const [name, descriptor] of Object.entries(descriptors)) {
      if (!descriptor.enumerable || /^(is[A-Z]|_)|^(visible|version|uuid|name|opacity|userData)$/.test(name)) continue;
      if (!Object.hasOwn(descriptor, 'value') || !append(name, descriptor.value)) return null;
    }
    for (let prototype = Object.getPrototypeOf(material); prototype; prototype = Object.getPrototypeOf(prototype))
      for (const [name, descriptor] of Object.entries(Object.getOwnPropertyDescriptors(prototype))) if (descriptor.get) {
        if (/^(is[A-Z]|_)|^(visible|version|uuid|name|opacity|userData)$/.test(name)) continue;
        const field = morphAccessorFields.get(descriptor.get);
        if (field) { if (!append(name, data(material, field))) return null; }
        else if (!keyedMorphAccessors.has(descriptor.get)) return null;
      }
    const morphs = data(geometry, 'morphAttributes');
    if (morphs === unknown || !morphs || typeof morphs !== 'object') return null;
    for (const name of Object.keys(morphs).sort()) {
      const targets = data(morphs, name); if (!Array.isArray(targets)) return null;
      values.push(`morph-${name}`);
      for (let index = 0; index < targets.length; index++) {
        const attribute = data(targets, index);
        const id = data(attribute, 'id'); if (!Number.isSafeInteger(id)) return null; values.push(id);
      }
    }
    return JSON.stringify(values);
  }
  const builderChain = (context, attachment) =>
    JSON.stringify([context.passId ?? null, attachment, sourceId(context.scene ?? null)]);
  function builderScope(context) {
    const target = renderer.getRenderTarget?.() ?? null;
    // RenderContexts includes the MRT node identity even for a canvas draw.
    // Changing its outputs in place does not select a different source context.
    const attachment = context.sourceRenderContext ?? `${target === null ? 'default' :
      [target.textures.length, target.texture.format, target.texture.type, target.samples, target.depthBuffer, target.stencilBuffer].join(':')}-${renderer.getMRT?.()?.id ?? 'default'}-0`;
    return {attachment, chain: builderChain(context, attachment)};
  }
  function inspectSceneLightsNode(node, manager) {
    // A scene Lighting implementation can batch its lights in setupLightsNode
    // and key those batches in customCacheKey. Keep the source list access,
    // cache dispatch and graph setup under the same pinned owner.
    const source = three.LightsNode.prototype;
    const custom = node instanceof three.LightsNode && Object.getPrototypeOf(node) !== source;
    const cluster = custom && manager && clusteredLighting.get(Object.getPrototypeOf(manager));
    if (cluster) inspectClusterGrid(cluster, node);
    if (!(node instanceof three.LightsNode) ||
        custom && (!manager || manager !== materialDataProperty(renderer, 'lighting') || !(manager instanceof three.Lighting)) ||
        !cluster && ['getBuiltinLights', 'setupLights'].some(name => materialDataProperty(node, name) !== source[name]) ||
        ['getLights', 'getCacheKey', 'setup', 'getHash', 'getLightNodes']
          .some(name => materialDataProperty(node, name) !== source[name]) ||
        ['customCacheKey', 'setupLightsNode'].some(name => custom
          ? Object.hasOwn(node, name) || typeof materialDataProperty(node, name) !== 'function'
          : materialDataProperty(node, name) !== source[name]))
      fail('LIGHTS', 'Shared native material construction requires the selected source LightsNode');
  }
  // TSL wraps literals such as vec3(.25) in a VarNode. A literal contributes
  // no per-object setup or resources. The source key still selects the graph.
  function literalColor(node) {
    if (Object.getPrototypeOf(node) === three.VarNode.prototype)
      node = materialDataProperty(node, 'node');
    return node != null && Object.getPrototypeOf(node) === three.ConstNode.prototype;
  }
  function sharedConstruction(material, prepared, object, context, lights, rendererContextSignature, validationOnly = false, retainGeometry = false, retainMaterial = false) {
    const environmentScene = context.sceneEnvironment ?? context.scene;
    // Source sharing retains construction effects while each render object
    // captures its own uniforms and selected geometry attributes.
    // Ordinary materials with application keys use the same RenderObject and
    // NodeBuilderState ownership as registered materials. Keep that profile
    // after the key is removed, including removal inside its own callback.
    const registeredExtension = materialExtension(material);
    const lazyGeometry = !registeredExtension && lazyGeometrySetup(material);
    const geometrySetup = !registeredExtension && (retainGeometry || customGeometrySetup(material) || lazyGeometry);
    // Custom keys already compose with the separate shared geometry owner.
    // Preserve that profile and its restrictions before admitting the wider
    // ordinary-material profile; a key does not turn a geometry constructor
    // into a registered material extension.
    // Non-PBR environments select combine and reflection/refraction while
    // constructing their source graph. RenderObject's key intentionally keeps
    // some later enum/mapping changes on that existing NodeBuilderState.
    const extension = registeredExtension || !geometrySetup &&
      (retainMaterial || hasThreeCustomProgramCacheKey(three, material) || sharedSourceMaterial(material, object, context));
    // Geometry setup and material shading have one source RenderObject owner.
    // Its dynamic key and NodeManager scene entrances must survive together;
    // a texture/light/fog change must not fall back to an unshared constructor.
    const materialProfile = !!extension || geometrySetup;
    const prototype = materialPrototype(prepared);
    // r186 keys InstancedMesh builders by object UUID: their instance nodes
    // close over that object's matrix/color attributes. Reuse the existing
    // CPU histories and compute storage owner without sharing captured
    // instance bindings across mesh identities.
    // Geometry constructors use these same per-object skin/instance bindings.
    // Keeping them under the source RenderObject key prevents a generated
    // attribute or a pose/count update from replaying application setup.
    const skinExtension = (extension || geometrySetup) && Object.getPrototypeOf(object) === three.SkinnedMesh.prototype;
    const instanceExtension = (extension || geometrySetup) && Object.getPrototypeOf(object) === three.InstancedMesh.prototype;
    // Batch.js captures this object's matrix/index/color textures. The source
    // key already includes batch texture UUIDs; selection and draw ordinals
    // continue through the existing batch owner.
    const batchExtension = extension && Object.getPrototypeOf(object) === three.BatchedMesh.prototype;
    // Primitive extensions keep the source material builder and per-object
    // bindings. Sprite's built-in interleaved quad and ordinary point/line
    // streams use the same named-attribute histories as rigid meshes.
    // Helpers inherit Line and update their own world matrix and color.
    // Their ordinary LineBasicMaterial still uses the same line builder.
    const primitiveExtension = extension && primitiveExtensionPrototypes.includes(prototype) &&
      ([three.Sprite, three.Points, three.Line, three.LineSegments].some(Type =>
        Type && Object.getPrototypeOf(object) === Type.prototype) ||
        context.sourceRenderContext !== undefined && Object.getPrototypeOf(material) === three.LineBasicMaterial.prototype &&
        object instanceof three.Line && !object.isLineLoop);
    // Named instance streams share source construction by geometry layout.
    // Each render object's ordinary geometry owner still selects and captures
    // its own attributes, including interleaved version/range history.
    const instancedGeometryExtension = (extension || geometrySetup) && Object.getPrototypeOf(object) === three.Mesh.prototype &&
      object.geometry.isInstancedBufferGeometry === true;
    // Named storage vertices use the compute owner's live allocation. Public
    // interleaved/normalized inputs retain the ordinary upload owner and the
    // source RenderObject's per-object attribute selection across shader reuse.
    const ordinaryGeometryExtension = extension && Object.getPrototypeOf(object) === three.Mesh.prototype &&
      !object.geometry.isInstancedBufferGeometry;
    // Skinning reads ordinary named vertex inputs as well as its bone palette.
    // Keep interleaved positions and normalized weights with the same public
    // attribute owner rather than constructing a second deformation uploader.
    const sharedVertexExtension = ordinaryGeometryExtension || skinExtension || primitiveExtension;
    const namedGeometry = geometrySetup || sharedVertexExtension &&
      Object.values(object.geometry.attributes).some(attribute =>
        attribute.isStorageBufferAttribute || attribute.isInterleavedBufferAttribute || attribute.normalized ||
        (ordinaryGeometryExtension || primitiveExtension) && !attribute.isStorageBufferAttribute && attribute.normalized === false &&
          [Int8Array, Uint8Array, Int16Array, Uint16Array, Int32Array, Uint32Array].includes(attribute.array?.constructor) ||
        typeof Float16Array === 'function' && attribute.array?.constructor === Float16Array);
    const excludedSlots = geometrySetup ? [] : !extension ? [...GRAPH_SLOTS, 'contextNode']
      : context.sampledFromFixed?.get(material) ? ['geometryNode', 'lightsNode']
      : ['geometryNode', 'lightsNode', 'contextNode'];
    // Only ordinary scoped lit builders can reuse key reads for validation.
    // Keep the existing admission rule for hooks.
    let keyInputs;
    function supportedProperties() {
      const fields = Object.getOwnPropertyDescriptors(material);
      for (const name of Object.keys(fields)) {
        const field = fields[name];
        if (!field.enumerable || Object.hasOwn(field, 'value')) continue;
        // Wireframe is live topology, even when the builder key is unchanged.
        // It must not be replaced by the previous key's validation input.
        if ((name === 'wireframe' || name === 'forceSinglePass') && field.get && context.sourceRenderContext !== undefined &&
            !registeredExtension && !geometrySetup && litInputs(three, Object.getPrototypeOf(material))) {
          (keyInputs ??= new Map()).set(name, null);
          continue;
        }
        if (!field.get || !materialProfile || registeredExtension || geometrySetup ||
            context.sourceRenderContext === undefined || !litKeyInput(three, Object.getPrototypeOf(material), name) ||
            hasThreeCustomProgramCacheKey(three, material) || material.contextNode != null ||
            GRAPH_SLOTS.some(key => fields[key]?.value != null)) return false;
        (keyInputs ??= new Map()).set(name, null);
      }
      return true;
    }
    // Transparent side passes retain separate render-object bindings. Their
    // builders share only when the source material/dynamic keys are identical,
    // including restored DoubleSide construction during compileAsync.
    // Extension wireframes use the existing edge owner; named attribute
    // reselection and application geometry setup retain separate profiles.
    if (!(geometrySetup
      ? [three.MeshBasicNodeMaterial.prototype, three.MeshStandardNodeMaterial.prototype,
        three.MeshPhysicalNodeMaterial.prototype].includes(prototype)
      : extension
      ? [three.NodeMaterial.prototype, three.MeshBasicNodeMaterial.prototype, three.MeshNormalNodeMaterial.prototype,
        three.MeshMatcapNodeMaterial.prototype, ...litPrototypes, ...primitiveExtensionPrototypes].includes(prototype)
      : [three.MeshBasicNodeMaterial.prototype, three.MeshToonNodeMaterial.prototype,
        three.MeshLambertNodeMaterial.prototype, three.MeshPhongNodeMaterial.prototype,
        three.MeshStandardNodeMaterial.prototype, three.MeshPhysicalNodeMaterial.prototype].includes(prototype)) ||
        Object.getPrototypeOf(object) !== three.Mesh.prototype && !instanceExtension && !skinExtension && !batchExtension && !primitiveExtension ||
        object.geometry.isInstancedBufferGeometry && !instancedGeometryExtension ||
        // Morph.js owns the target atlas, influence uniforms and captured
        // per-instance weight texture. Geometry setup keeps this same source
        // morph owner; generated attributes must not replay its construction.
        // The instance UUID key keeps weights with their matrix/color owner.
        Object.keys(object.geometry.morphAttributes).length && (!materialProfile ||
          !instanceExtension && object.count > 1 && object.morphTexture != null) || !materialProfile && object.receiveShadow ||
        (!extension || namedGeometry) && prepared.wireframe || !materialProfile && prepared.useTransmission ||
        !extension && !geometrySetup && prepared.lights !== true || prepared.isShadowPassMaterial === true ||
        excludedSlots.some(name => {
          const node = prepared[name];
          return node != null && !(name === 'colorNode' && materialDataProperty(context.scene, 'overrideMaterial') === material &&
            literalColor(node));
        }) ||
        !materialProfile && [...MATERIAL_MAPS].some(name => prepared[name] != null) ||
        !supportedProperties() ||
        Object.entries(object.geometry.attributes).some(([name, attribute]) =>
          attribute.array?.constructor !== Float32Array && !(skinExtension && name === 'skinIndex' &&
            [Uint8Array, Uint16Array, Uint32Array].includes(attribute.array?.constructor)) &&
            !(sharedVertexExtension && attribute.normalized === true &&
              [Int8Array, Uint8Array, Int16Array, Uint16Array].includes(attribute.array?.constructor)) &&
            !((ordinaryGeometryExtension || primitiveExtension) && !attribute.isStorageBufferAttribute && attribute.normalized === false &&
              [Int8Array, Uint8Array, Int16Array, Uint16Array, Int32Array, Uint32Array].includes(attribute.array?.constructor)) &&
            !(sharedVertexExtension && typeof Float16Array === 'function' && attribute.array?.constructor === Float16Array) ||
          attribute.isInterleavedBufferAttribute && !instancedGeometryExtension && !sharedVertexExtension ||
          !instancedGeometryExtension && (attribute.isInstancedBufferAttribute || attribute.data?.isInstancedInterleavedBuffer) ||
          attribute.isStorageInstancedBufferAttribute ||
          attribute.isStorageBufferAttribute && !geometrySetup && !ordinaryGeometryExtension && !primitiveExtension) ||
        !materialProfile && (context.lightingEnabled === false || renderer.lighting?.enabled === false ||
          environmentScene?.environment || environmentScene?.environmentNode || context.scene?.fog || selectedFogNode(context)) ||
        !extension && context.camera?.isArrayCamera || context.lightsNode && !forwardsStandardLights(material, object, context) ||
        // The source light key below already includes these lights' identities.
        // Sharing the builder also shares its observer, so a static bundle
        // refreshes the render group once while keeping local bindings separate.
        !materialProfile && (rendererContextSignature !== null || (context.lights?.length ?? 0) !== lights.length ||
          !lights.every(shareableLight)) ||
        !materialProfile && (context.clippingContext?.unionPlanes?.length || context.clippingContext?.intersectionPlanes?.length) ||
        !extension && ((context.colorAttachmentCount ?? 1) !== 1 || renderer.getMRT?.() != null) ||
        renderer.getOutputRenderTarget?.()?.multiview) return null;
    if (sharedVertexExtension) for (const attribute of Object.values(object.geometry.attributes)) {
      if (attribute.isStorageBufferAttribute) inspectThreeNodeStorageAttribute(three, attribute, fail);
      else if (attribute.isInterleavedBufferAttribute || attribute.normalized ||
          [Int8Array, Uint8Array, Int16Array, Uint16Array, Int32Array, Uint32Array].includes(attribute.array?.constructor) ||
          typeof Float16Array === 'function' && attribute.array?.constructor === Float16Array)
        inspectThreeNodeSharedAttribute(three, attribute, fail);
    }
    const {attachment, chain} = builderScope(context);
    const clippingKey = threeNodeClippingCacheKey(context, fail);
    // Admission runs during projection, before the source light list is ready.
    // Only actual program construction may initialize NodeManager's call key.
    if (validationOnly) return {chain, geometrySetup, namedGeometry, materialProfile, clippingKey};
    const contextId = builderContextId(attachment);
    const {dynamic, lightsNode} = sharedDynamicKey(object, context, lights, materialProfile);
    return {contextId, dynamic, chain, lightsNode, geometrySetup, namedGeometry, materialProfile, clippingKey, keyInputs};
  }
  function builderContext(attachment) {
    if (!builderContexts.has(attachment))
      builderContexts.set(attachment, {id: builderContexts.size, attachment, groups: new WeakMap()});
    return builderContexts.get(attachment);
  }
  const builderContextId = attachment => builderContext(attachment).id;
  // The fixed shader replaces WGSL generation, but r186 still converts the
  // source material once per live builder key. Keep that choice per render
  // object: two objects using one material can observe different generations.
  const fixedPrograms = new Map(), fixedObjects = new WeakMap(), fixedDraws = new Set();
  // Only the source identities own the draw. Renderer disposal must be able
  // to detach live listeners without keeping abandoned scenes reachable.
  function releaseFixedDraw(record) {
    if (!fixedDraws.delete(record)) return;
    fixedFinalizer.unregister(record);
    if (--record.program.references === 0) fixedPrograms.delete(record.key);
  }
  const fixedFinalizer = new FinalizationRegistry(releaseFixedDraw);
  function retireInputs(draw, geometry, event) {
    const initial = draw?.initialInputs?.deref();
    if (!initial || event?.target === geometry) return;
    // RenderObjects checks for a replacement geometry or attribute before
    // comparing program keys. A direct dispose event skips that check.
    if (!event && (initial.geometry !== geometry || initial.named.some(([name, attribute]) =>
        namedAttributeId(geometry.attributes[name]) !== namedAttributeId(attribute)))) return;
    initial.retired = true;
  }
  function requireSelectedMap(material, slot = 'map') {
    // TextureNode.update still needs the live UV matrix when a material
    // drops its map without invalidating the shader that selected it.
    if (material[slot] == null) throw new TypeError('Cannot update the UV matrix of a missing material map');
  }
  function fixedVertexProgram(material, object, context) {
    live();
    const {chain, attachment} = context.scope ??= builderScope(context);
    let materials = fixedObjects.get(object);
    if (!materials) fixedObjects.set(object, materials = new WeakMap());
    let passes = materials.get(material);
    if (!passes) materials.set(material, passes = new Map());
    const prior = passes.get(chain);
    const slot = object.receiveShadow ? 'receiver' : 'ordinary';
    // RenderObject.getDynamicCacheKey omits scene and lighting state for
    // a shadow pass. The view, receiver and renderer context still apply.
    const dynamic = material.isShadowPassMaterial === true ? renderObjectKey(object, context.camera, 0) :
      (context[slot] ??= sharedDynamicKey(object, context, context.lights, false).dynamic);
    if (prior && prior.version === material.version && prior.dynamic === dynamic) {
      if (!context.compilation && prior.program.mapChannel !== undefined) requireSelectedMap(material);
      return prior;
    }
    // Do not introduce a new evaluation of an application getter on the
    // fixed route. Custom keys and registered materials use the full builder.
    const fields = Object.getOwnPropertyDescriptors(material);
    if (Object.values(fields).some(p => p.enumerable && !Object.hasOwn(p, 'value')) ||
        hasThreeCustomProgramCacheKey(three, material) || materialExtension(material)) return undefined;
    const key = threeNodeBuilderMaterialKey(three, renderer, object, material, builderContextId(attachment)) + dynamic;
    if (prior?.key === key) {
      prior.version = material.version; prior.dynamic = dynamic;
      return prior;
    }
    prior?.dispose();
    let program = fixedPrograms.get(key);
    if (!program) {
      const converted = renderer.library.fromMaterial(material);
      // A fixed shader skips the WGSL build. Let r186 select the real light
      // nodes on first use so a later node material finds the same objects.
      if (converted.lights && context.lights.some(light => !uniformLightColors.has(light)) &&
          context.lights.every(light => sharedLightClasses.has(Object.getPrototypeOf(light).constructor)) &&
          materialDataProperty(context.sourceLightsNode, 'setupLightsNode') === three.LightsNode.prototype.setupLightsNode) {
        const builder = new three.WGSLNodeBuilder(null, renderer);
        builder.context.materialLightings = [];
        rememberUniformLightColors(context.sourceLightsNode.setupLightsNode(builder));
      }
      // A later texture can move this draw to the node builder. Retain the
      // conversion defaults without keeping a user's material or its listeners
      // alive through the shared key.
      const defaults = Object.create(Object.getPrototypeOf(converted));
      if (converted !== material) for (const name of Object.keys(converted))
        if (!(name in material)) defaults[name] = converted[name];
      program = {references: 0, defaults, unmapped: !hasThreeNativeTexture(converted, value => value != null),
        materialSide: fields.side?.value, forceSinglePass: fields.forceSinglePass?.value,
        flatShading: converted.flatShading === true,
        vertexColors: converted.vertexColors === true && object.geometry.hasAttribute('color')};
      // A later ordered draw can materialize this shader after an application
      // installs accessors. Keep only the original scalar settings.
      if (litInputs(three, Object.getPrototypeOf(material))) for (const name of fixedShaderFields) {
        const value = fields[name]?.value;
        if (!Object.hasOwn(program, name) && (value === null || ['boolean', 'number', 'string'].includes(typeof value)))
          program[name] = value;
      }
      // A positive cutoff is a live uniform. With the test disabled there
      // is no such binding until a new shader key selects it.
      if (fields._alphaTest?.value === 0) program.alphaTest = 0;
      // TextureNode chooses its UV at construction. The sampler and matrix
      // stay live even when a later texture names a different channel.
      if (converted.map?.isTexture && ![...MATERIAL_MAPS].some(slot => slot !== 'map' && converted[slot] != null)) {
        const channel = materialDataProperty(converted.map, 'channel');
        if (Number.isInteger(channel) && channel >= 0 && channel <= 3) program.mapChannel = channel;
      }
      if (program.unmapped || program.mapChannel !== undefined) {
        // Keep the selection with the same source program as vertexColors.
        // Standard and matcap use normals without direct lighting. Even
        // Basic reads a normal for the hemisphere irradiance calculation.
        const normal = object.isMesh && !program.flatShading && (converted.isMeshStandardNodeMaterial ||
          converted.isMeshPhysicalNodeMaterial || converted.isMeshMatcapNodeMaterial ||
          context.lights.some(light => light.isHemisphereLight ||
            !converted.isMeshBasicNodeMaterial && !light.isAmbientLight));
        program.attributes = [{name: 'position'}];
        if (normal) program.attributes.push({name: 'normal'});
        if (program.mapChannel !== undefined) program.attributes.push({name: 'uv' + (program.mapChannel || '')});
        if (program.vertexColors) program.attributes.push({name: 'color'});
      }
      program.variant = (program.vertexColors ? '|vertexColors' : '') + (program.flatShading ? '|flatShading' : '') +
        (program.unmapped ? '|unmapped' : program.mapChannel !== undefined ? '|map' + program.mapChannel : '');
      fixedPrograms.set(key, program);
      // The retained observer shares geometry data across render objects.
      // Initialize that public history while a fixed draw still has its
      // original bounds, before an application installs a range accessor.
      program.observer = three.NodeMaterial.prototype.setupObserver({object, material, context: {}});
    }
    program.references++;
    const inactiveMaps = program.unmapped ? litInputs(three, Object.getPrototypeOf(material))?.maps : null;
    const draw = {key, program, material, inactiveMaps, version: material.version, dynamic, dispose(event) {
      retireInputs(draw, object.geometry, event);
      releaseFixedDraw(record);
      passes.delete(chain);
      material.removeEventListener('dispose', draw.dispose);
      object.removeEventListener('dispose', draw.dispose);
    }};
    const record = {key, program, ref: new WeakRef(draw)};
    passes.set(chain, draw); fixedDraws.add(record);
    fixedFinalizer.register(draw, record, record);
    material.addEventListener('dispose', draw.dispose);
    object.addEventListener('dispose', draw.dispose);
    return draw;
  }
  function sharedDynamicKey(object, context, lights, materialProfile) {
    const {hashArray} = three.NodeUtils;
    let lightsNode = context.sourceLightsNode;
    if (lightsNode) inspectSceneLightsNode(lightsNode, context.sceneLighting);
    else {
      lightsNode = context.scene ? builderLightNodes.get(context.scene) : defaultBuilderLights;
      if (!lightsNode) builderLightNodes.set(context.scene, lightsNode = three.TSL.lights([]));
      lightsNode.setLights(renderer.lighting?.enabled === false ? [] : (context.lights ?? lights).slice());
    }
    let callKeys = context.scene ? builderCallKeys.get(context.scene) : defaultBuilderCallKeys;
    if (!callKeys) builderCallKeys.set(context.scene, callKeys = new WeakMap());
    let callKey = callKeys.get(lightsNode);
    if (!callKey) callKeys.set(lightsNode, callKey = {});
    // NodeManager caches scene/light/shadow state once per renderer call.
    // Context-node identity/version remains a live RenderObject dimension.
    if (callKey.key === undefined || callKey.call !== renderer.info?.calls) {
      callKey.call = renderer.info?.calls;
      const enabled = renderer.lighting?.enabled !== false, values = [0, enabled ? 1 : 0];
      if (enabled) {
        values.push(lightsNode.getCacheKey(true), renderer.shadowMap?.enabled ? 1 : 0, renderer.shadowMap?.type);
        const environmentNode = materialProfile ? sceneEnvironmentNode(context.sceneEnvironment ?? context.scene) : null;
        if (environmentNode) values.push(environmentNode.getCacheKey());
      }
      const fogNode = materialProfile ? sceneFogNode(context) : fogNodeFor(context.fixedFog);
      if (fogNode) values.push(fogNode.getCacheKey());
      callKey.key = hashArray(values);
    }
    return {dynamic: renderObjectKey(object, context.camera, callKey.key), lightsNode};
  }
  function renderObjectKey(object, camera, sceneKey) {
    const {hash} = three.NodeUtils;
    const cameraKey = camera?.isArrayCamera ? hash(sceneKey, camera.cameras.length) : sceneKey;
    return hash(object.receiveShadow ? hash(cameraKey, 1) : cameraKey,
      renderer.contextNode.id, renderer.contextNode.version);
  }
  // WebGPUAttributeUtils widens separate, unnormalized joint indices at
  // first upload. A reflected view can perform that upload before the next
  // main draw. Both arrays describe the same vec4<u32> shader input.
  const vertexArrayName = (name, attribute) => {
    const type = attribute.array?.constructor;
    if (name === 'skinIndex' && (type === Uint8Array || type === Uint16Array) &&
        attribute.normalized === false && !attribute.isInterleavedBufferAttribute && !attribute.isFloat16BufferAttribute)
      return Uint32Array.name;
    return type?.name;
  };
  const geometryAttributeLayout = geometry => Object.entries(geometry.attributes).map(([name, a]) => [name,
    (a.isStorageBufferAttribute || a.isStorageInstancedBufferAttribute) && a.itemSize === 3 ? 4 : a.itemSize,
    a.normalized, a.gpuType, vertexArrayName(name, a),
    a.isInterleavedBufferAttribute, a.data?.array?.constructor.name, a.data?.stride, a.offset,
    a.isInstancedBufferAttribute === true, a.data?.isInstancedInterleavedBuffer === true]);
  function keyOf(material, object, {camera, scene, sceneEnvironment, sourceRenderContext,
    colorAttachmentCount = renderer.getRenderTarget?.()?.textures.length ?? 1,
    lightsNode = null, lightingEnabled = renderer.lighting?.enabled !== false} = {},
    lights = [], environment = null, instanceSignature = null, skinSignature = null, morphSignature = null,
    fogKey = null, clippingKey = '0/0', filtering = null, side = material.side, version = material.version,
    rendererContextSignature = inspectRendererContext(), attributeLayout = geometryAttributeLayout(object.geometry)) {
    // Match the source's graph cache key. Uniform values never participate.
    // Object/material references remain separate cache dimensions, preserving
    // builder nodes which close over a particular source object.
    // Retaining a source RenderObject can acknowledge a new material version
    // with the very same graph. Keep that counter out of the serialization.
    // TRAANode.setup refreshes the resolve quad's context and color node
    // without invalidating its material. Rebuilding that quad would rerun
    // PassNode.setup and apply pending sample changes too early. Only this
    // producer's own material in the current pipeline can retain its graph.
    const context = object instanceof three.QuadMesh && materialDataProperty(material, 'contextNode');
    const shared = context && effects.contextKey(context) ? context.value : null;
    const owner = shared?.renderPipelineState?.viewOffsetOwner;
    const resolve = owner && materialDataProperty(owner, '_resolveMaterial') === material &&
      shared.renderPipeline?._contextData?.renderPipelineState === shared.renderPipelineState;
    const program = resolve ? ['temporal-resolve', sourceId(owner)] : three.NodeMaterial.prototype.customProgramCacheKey.call(material);
    return {version, resolve, graph: JSON.stringify([program, side,
      material.vertexColors, material.flatShading, material.transparent, material.blending, material.premultipliedAlpha,
      object.isMesh === true && material.wireframe === true ? [object.geometry.index?.array.length ?? null,
        object.geometry.attributes.position?.array.length ?? null, object.geometry.attributes.position?.count >= 65535] : null,
      material.alphaTest > 0, material.alphaHash === true, material.alphaToCoverage, material.alphaToCoverage && renderer.currentSamples > 1,
      wideLineCoverage(material),
      material.depthWrite, material.depthTest, material.lights, clippingKey, colorAttachmentCount,
      spriteSignature(material, object), wideLineSignature(material), volumeSignature(material), sssSignature(material), geometrySignature(material),
      primitiveLayout(object, material),
      object.geometry.id, object.geometry.isInstancedBufferGeometry === true,
      camera?.isPerspectiveCamera === true, object.receiveShadow === true,
      camera?.isArrayCamera === true ? [camera.id, camera.cameras.length] : null,
      instanceSignature, inspectThreeNativeBatch(three, object, fail), skinSignature, morphSignature, fogKey, materialMapSignature(material, filtering),
      resolve ? sourceId(shared.renderPipeline) : inspectThreePipelineContext(three, renderer, material, object, effects),
      rendererContextSignature,
      // RenderContexts already keys the MRT node and attachment layout.
      // Output names select locations at construction. Switching to a
      // compatible unnamed readback target retains those same locations.
      sourceRenderContext ?? (inspectThreeMRT(three, renderer, material)?.key ?? null),
      environmentGraphKey(material, {scene, sceneEnvironment}),
      basicEnvironmentSignature(material, environment),
      environment ? [environment.id, environment.mapping, environment.isRenderTargetTexture === true,
        environment.isPMREMTexture === true, materialEnvironment(material, environment)] : null,
      attributeLayout,
      renderer.logarithmicDepthBuffer, renderer.reversedDepthBuffer,
      (lightingMaterial(material) || material.lightsNode != null) && material.fragmentNode == null ? [lightingEnabled, lightsNode && sourceId(lightsNode), lightingSignature(material, lights)] : null,
      physicalPrototypes.includes(materialPrototype(material)) ?
        [material.useClearcoat, material.useSheen, material.useIridescence, material.useAnisotropy, material.useRetroreflection,
          material.useTransmission, material.useDispersion] : null])};
  }
  // RenderObject.getMaterialCacheKey() for a cached per-object draw. Its render
  // context and clipping parts are constant within one cached entry (keyOf keys
  // both), so they are left out of this comparison.
  function sourceMaterialKey(material, object) {
    return threeNodeBuilderMaterialKey(three, renderer, object, material, 0, '');
  }
  // Light.dispose() resets the source ShadowNode without changing the light
  // or material key. A replacement map needs a fresh graph and bindings.
  function shadowExpired(shared) {
    return shared?.shadowTargets?.some(({node, target}) => node.shadowMap !== target);
  }
  function retire(entry, event) {
    if (!entries.delete(entry)) return;
    releaseNodePipelineSource(entry.descriptor);
    const state = nodeStates.get(entry.descriptor);
    state.retired = true;
    releaseSelection(state);
    if (entry.groupOwner && --entry.groupOwner.uses === 0 &&
        entry.groupOwner.context.groups.get(entry.material) === entry.groupOwner) entry.groupOwner.context.groups.delete(entry.material);
    retireInputs(state?.inputOwner, entry.geometry, event);
    for (const node of state?.builder.updateBeforeNodes ?? []) pendingEnvironments.get(node)?.();
    for (const record of state?.bundleLeases ?? []) releaseBundleGeometry(record);
    for (const record of state?.fogRecords?.values() ?? []) releaseFogResources(record);
    releaseShaders(entry.shaders);
    if (entry.sharedBuilder && --entry.sharedBuilder.references === 0 &&
        sharedBuilders.get(entry.sharedBuilder.key) === entry.sharedBuilder) sharedBuilders.delete(entry.sharedBuilder.key);
    entry.material.removeEventListener('dispose', entry.onDispose);
    if (entry.sourceMaterial !== entry.material) entry.sourceMaterial?.removeEventListener('dispose', entry.onDispose);
    entry.geometry.removeEventListener('dispose', entry.onDispose);
    if (entry.onGeometryDispose) entry.sourceGeometry.removeEventListener('dispose', entry.onGeometryDispose);
    entry.object.removeEventListener('dispose', entry.onDispose);
    if (state?.generated) generatedAttributes.release(state.attributeOwner);
    if (entry.descriptor.wireframe) wireframes.release(entry.descriptor);
    const materials = cache.get(entry.object), passes = materials?.get(entry.material);
    if (passes?.get(entry.passId) === entry) {
      passes.delete(entry.passId);
      if (!passes.size) materials.delete(entry.material);
    }
  }
  // Retained draws follow r186 RenderObjects.get(). A source RenderObject keeps
  // its builder, bindings and pipeline while its chain (object, material,
  // render context, lights node, pass), material.version, geometry and
  // attribute identities, dynamic cache key (lighting, lights, shadow map,
  // environment, fog, receiveShadow, context node id and version) and clipping
  // are unchanged; it re-keys only when one of them changes. A plain
  // per-object draw whose token holds all of those, plus its sampled texture
  // and PMREM identities and versions and the material's render state, reuses
  // its descriptor without recomputing signatures. Any change takes the
  // complete path, which records a fresh token.
  const retainedDraws = new WeakMap(), staleDraws = new WeakSet();
  const samplerGroups = new WeakMap();
  let retainedHit = false, lightingMaterials;
  // Numeric material fields that select code rather than feed uniforms; other
  // numbers participate only as zero/nonzero, as source version setters do.
  const RETAINED_ENUMS = new Set(['side', 'shadowSide', 'blending', 'blendSrc', 'blendDst', 'blendEquation', 'blendSrcAlpha',
    'blendDstAlpha', 'blendEquationAlpha', 'depthFunc', 'stencilFunc', 'stencilFail', 'stencilZFail', 'stencilZPass',
    'normalMapType', 'combine', 'precision', 'colorWrite', 'stencilWrite']);
  // RenderObjects.get does not re-enumerate a material on a retained draw.
  // For plain lit NodeMaterials the shared builder already proved there are
  // no authored nodes or resource aliases. A direct color map also has a
  // texture node below that checks its live image. Uniforms come from NodeFrame.
  const plainLitFields = [...litNodes, 'contextNode',
    'isShadowPassMaterial', 'toneMapped', 'dithering', 'forceSinglePass',
    'polygonOffset', 'clipIntersection', 'clipShadows', 'clippingPlanes',
    ...[...RETAINED_ENUMS].filter(field => field !== 'side' && field !== 'blending' && field !== 'combine')];
  // The recorded shader already selected these inputs. Shadow draws read
  // shadowSide separately when r186 chooses the shadow override's side.
  const retainedLitFields = plainLitFields.filter(key => !constructionSlots.has(key) && !litShaderFlags.has(key));
  // A plain RenderObject keeps the shader selected at setup. The backend
  // still selects raster state on every draw, including a new winding.
  const retainedRasterFields = retainedLitFields.filter(key =>
    RETAINED_ENUMS.has(key) || key === 'polygonOffset' || key === 'isShadowPassMaterial');
  const ordinaryPBRNode = prototype => prototype === three.MeshStandardNodeMaterial.prototype ||
    prototype === three.MeshPhysicalNodeMaterial.prototype;
  // RenderObjects.get retains the slots selected by this draw, even when
  // another mesh using the same public material already sees a new map.
  const emptyMapChannels = new Map(), noMapSlots = Object.freeze([]);
  const selectedMapKeys = (channels, fallback) =>
    channels === emptyMapChannels ? noMapSlots : channels?.keys() ?? fallback;
  const deferredMap = (entry, key, value) => entry.selectedMaps && !entry.selectedMaps.has(key) &&
    value instanceof three.Texture;
  // Writes a draw's retained token, or compares one with a recorded token in
  // place, without allocating a second token per draw.
  class RetainedToken {
    constructor(prior = null) { this.prior = prior; this.values = prior === null ? [] : null; this.at = 0; this.same = true; }
    put(value) {
      if (this.values !== null) this.values.push(value);
      else if (this.same && !(this.at < this.prior.length && Object.is(this.prior[this.at++], value))) this.same = false;
    }
    get matches() { return this.same && this.at === this.prior.length; }
  }
  // Texture fields that select code, sampling layout or sampler state.
  const putTexture = (token, texture, liveSampler = false, sampledMaps = null, mapNode = null) => {
    token.put(mapNode ?? texture ?? null);
    if (texture?.isTexture !== true) return;
    // In a sampled 2D graph an upload changes the binding, not the shader.
    // Validate changed images before callbacks without walking update nodes.
    const version = sampledMaps?.get(texture);
    const liveImage = version !== undefined || mapNode != null;
    if (liveImage) {
      // A nearest 2D load has no sampler. Its wrap arithmetic is in WGSL.
      liveSampler = texture.minFilter !== three.NearestFilter || texture.magFilter !== three.NearestFilter;
      if (token.prior && version !== texture.version) token.checkMaps = true;
    }
    for (const value of [liveImage || liveSampler ? null : texture.version, texture.mapping, texture.channel, texture.format, texture.type,
      texture.internalFormat, texture.colorSpace, texture.isRenderTargetTexture === true, texture.isPMREMTexture === true,
      liveSampler ? null : texture.wrapS, liveSampler ? null : texture.wrapT, liveSampler ? null : texture.wrapR,
      texture.magFilter, texture.minFilter, texture.anisotropy,
      texture.compareFunction, texture.flipY, texture.generateMipmaps, texture.pmremVersion]) token.put(value);
  };
  function retainedToken(material, object, context, entry, token, deferEnvironment = false, version = material.version) {
    const geometry = object.geometry, contextNode = renderer.contextNode ?? null, scene = context.scene ?? null;
    const camera = context.camera ?? null, shadowMap = renderer.shadowMap;
    const selectedLit = entry.selectedMaps && litInputs(three, Object.getPrototypeOf(material));
    const keepShader = selectedLit && entry.plainLitGraph;
    // The lighting flag already invalidates this token on reactivation.
    // NodeManager skips both environment selectors while lighting is off.
    const environmentScene = context.lightingEnabled === false || renderer.lighting?.enabled === false ? null : context.sceneEnvironment ?? scene;
    token.put(version); token.put(material.side); token.put(material.transparent);
    token.put(material.blending); token.put(material.premultipliedAlpha);
    if (!selectedLit) { token.put(material.vertexColors); token.put(material.flatShading); }
    if (!keepShader) token.put(material.wireframe);
    if (!keepShader) { token.put(material.alphaTest > 0); token.put(material.alphaHash); }
    token.put(material.alphaToCoverage); token.put(material.depthWrite); token.put(material.depthTest);
    if (!keepShader) {
      token.put(material.lights); token.put(material.fog);
      token.put(deferEnvironment ? null : material.envMap ?? null);
    }
    for (const value of [geometry, geometry.index, geometry.isInstancedBufferGeometry === true, contextNode, contextNode?.version,
      scene, environmentScene?.environmentNode ?? null, scene?.fog ?? null, selectedFogNode(context) ?? null,
      renderer.library ?? null, context.sourceRenderContext === undefined ? renderer.library?.getLightNodeClass : null,
      renderer.library?.fromMaterial,
      renderer.library?.getMaterialNodeClass, renderer._getSampledTextureInputs,
      camera?.isPerspectiveCamera === true, camera?.isArrayCamera === true ? camera.cameras.length : -1,
      context.colorAttachmentCount, context.lightingEnabled, context.lightsNode ?? null, context.sourceLightsNode ?? null,
      // An ordered companion can make the same side explicit. The actual
      // material side and pass chain already separate the two face draws.
      context.clippingContext ?? null, !entry.selectedLighting && context.sidePass === true,
      context.compilation === true, context.sourceRenderContext ?? null,
      renderer.lighting?.enabled, shadowMap?.enabled, shadowMap?.type, renderer.getMRT?.() ?? null, renderer.currentSamples,
      renderer.toneMapping, renderer.outputColorSpace, renderer.logarithmicDepthBuffer, renderer.reversedDepthBuffer,
      object.receiveShadow === true, object.instanceMatrix ?? null, object.instanceColor ?? null, object.morphTexture ?? null,
      // checkPipelineContext's MRT and pipeline inputs (both null for ordinary targets).
      inspectThreeMRT(three, renderer, keepShader ? null : material)?.key ?? null,
      keepShader ? null : inspectThreePipelineContext(three, renderer, material, object, effects)])
      token.put(value);
    putTexture(token, environmentScene?.environment);
    for (const name in geometry.attributes) {
      const attribute = geometry.attributes[name];
      token.put(name); token.put(attribute); token.put(attribute?.data ?? null);
    }
    const shared = entry.sharedBuilder;
    if (shared && !entry.sourceMaterial && Object.getPrototypeOf(material) === shared.preparedPrototype &&
        (shared.materialProfile && ordinaryPBRNode(shared.preparedPrototype) ||
          (shared.noResourceAliases || shared.materialProfile) && plainLitPrototypes.includes(shared.preparedPrototype))) {
      token.put(shared.preparedPrototype);
      const inputs = litInputs(three, shared.preparedPrototype);
      // A scoped RenderObject already selected its texture references.
      // A later assignment on the same material can belong to a different
      // draw. Even reading an unselected slot can call an application getter.
      for (const key of selectedMapKeys(entry.selectedMaps, inputs.maps)) {
        const map = selectedMapValue(material, key, entry.selectedMaps), slot = entry.sampledSlots?.get(key);
        if (slot && entry.sampledMapNodes.get(slot) !== map) token.checkSlots = true;
        token.put(slot ?? map ?? null);
      }
      const fields = keepShader ? retainedRasterFields :
        context.sourceRenderContext === undefined ? plainLitFields : retainedLitFields;
      for (const key of fields) token.put(key === 'isShadowPassMaterial' ? material[key] === true : material[key]);
      if (!keepShader && inputs === phongInputs) for (const key of PHONG_SLOTS) token.put(material[key]);
      if (!keepShader && (inputs === phongInputs || inputs === lambertInputs)) token.put(material.combine);
      if (shared.preparedPrototype === three.MeshPhysicalNodeMaterial.prototype) {
        token.put(material.useClearcoat); token.put(material.useSheen); token.put(material.useIridescence);
        token.put(material.useAnisotropy); token.put(material.useRetroreflection); token.put(material.useDispersion);
      }
    } else for (const key in material) {
      if (key === 'version') continue; // Compared exactly at the start of the token.
      const value = key === 'lightsNode' && entry.selectedLighting ? entry.selectedLighting.root :
        deferEnvironment && key === 'envMap' ? null : material[key];
      if (value !== null && typeof value === 'object') {
        token.put(key);
        if (MATERIAL_MAPS.has(key) && deferredMap(entry, key, value)) {
          token.put(null);
          continue;
        }
        const slot = entry.sampledSlots?.get(key);
        if (slot && entry.sampledMapNodes.get(slot) !== value) token.checkSlots = true;
        putTexture(token, value, false, entry.sampledMaps, slot);
      }
      else if (typeof value === 'number' && !RETAINED_ENUMS.has(key)) { token.put(key); token.put(value > 0); }
      else if (typeof value !== 'function') { token.put(key); token.put(value); }
    }
    for (const light of context.lights ?? []) {
      token.put(light); token.put(light?.castShadow === true); token.put(selectedThreeLightColorNode(light) ?? null);
      token.put(light?.shadow ?? null); token.put(light?.iesMap ?? null); putTexture(token, light?.map);
    }
    // An authored LightsNode keeps its list privately. An ordinary lit draw
    // selected the scene's lights and cannot see a later slot until it rekeys.
    const authoredLighting = entry.selectedLighting ?? (!selectedLit && authoredLightsState(material));
    if (authoredLighting) {
      token.put(authoredLighting.contexts.length);
      for (const ctx of authoredLighting.contexts) {
        token.put(ctx); token.put(ctx.version); token.put(ctx.value.lightingModel ?? null);
      }
      token.put(authoredLighting.lightsNode);
      for (const input of authoredLighting.inputs ?? authoredLighting.lightsNode.getBuiltinLights()) {
        token.put(input);
        if (input instanceof three.Light) {
          token.put(input.castShadow === true); token.put(input.colorNode ?? null);
          token.put(input.shadow ?? null); token.put(input.iesMap ?? null); putTexture(token, input.map);
        } else if (input.isNode === true) {
          token.put(input.getCacheKey());
        }
      }
    }
    // A single binding can represent multiple material slots. A change to
    // any one of them must reach retainMaterialMaps before the next draw.
    if (entry.selectedMaps?.size > 1) for (const key of entry.selectedMaps.keys()) {
      const map = selectedMapValue(material, key, entry.selectedMaps);
      token.put(map);
      token.put(map?.uuid);
    }
    for (const node of entry.textureNodes) {
      const texture = textureValue(node, entry.textureReferences);
      // A previously seen texture can now alias another slot at exactly
      // the same version. Recheck the partition before reusing the graph.
      const sampled = entry.sampledMapNodes?.has(node);
      if (sampled && entry.sampledMapNodes.get(node) !== texture) token.checkMaps = true;
      putTexture(token, texture, entry.layeredSamplers?.has(node), entry.sampledMaps, sampled ? node : null);
    }
    for (const node of entry.pmremNodes) putTexture(token, node.value);
    return token;
  }
  function retainedRecord(material, object, chain) {
    const record = retainedDraws.get(object)?.get(material)?.get(chain);
    return record && entries.has(record.entry) && !staleDraws.has(record.entry.descriptor) &&
      cache.get(object)?.get(material)?.get(record.entry.passId) === record.entry ? record : null;
  }
  function pendingMapKey(material, record) {
    if (record?.entry.selectedMaps !== emptyMapChannels || !record.entry.sharedBuilder ||
        record.token[0] === material.version) return false;
    const slots = litInputs(three, Object.getPrototypeOf(material))?.maps;
    return slots && hasInactiveMapGetter(material, slots);
  }
  function retainedEntry(material, object, context, chain) {
    const record = retainedRecord(material, object, chain);
    if (!record) return null;
    const entry = record.entry;
    if (shadowExpired(entry.sharedBuilder)) return null;
    // A Basic/Lambert/Phong graph selected before envMap was assigned has
    // no reflection sampler. Reuse its original shader until r186 re-keys
    // it, still checking the version, light list and every live binding.
    const state = nodeStates.get(entry.descriptor);
    const deferEnvironment = !entry.plainLitGraph && context.sourceRenderContext !== undefined &&
      basicEnvironmentPrototypes.includes(state.preparedPrototype) && state.environment === null &&
      state.environmentGraph === null && material.envNode == null && materialDataProperty(material, 'envMap')?.isTexture === true;
    // The renderer repeatedly writes different casters' alphaTest values to
    // the same shadow override. As in compileProgram, a version change alone
    // can retain this caster only after comparing the original source key.
    const recheckShadow = record.token[0] !== material.version && state.sourceMaterialKey != null &&
      material.isShadowPassMaterial === true && Object.getPrototypeOf(material) === three.NodeMaterial.prototype &&
      entry.sourceMaterial === (renderer._currentSourceMaterial ?? null) && !entry.sharedBuilder &&
      material.positionNode == null && material.depthNode == null;
    // LightsNode.setLights and edits to the array leave its cached node
    // key unchanged until the node itself is invalidated. Check the other
    // material and scene inputs even if that key still matches.
    const selected = entry.selectedLighting;
    const sameLights = selected && record.token[0] !== material.version &&
      materialDataProperty(material, 'lightsNode') === selected.root && selected.root.getCacheKey() === selected.key;
    const token = retainedToken(material, object, context, entry, new RetainedToken(record.token), deferEnvironment,
      recheckShadow || sameLights ? record.token[0] : material.version);
    if (!token.matches) return null;
    if (!entry.sharedBuilder && state.sceneKey !== undefined &&
        state.sceneKey !== sharedDynamicKey(object, context, state.lights, true).dynamic) return null;
    if (recheckShadow && sourceMaterialKey(material, object) !== state.sourceMaterialKey) return null;
    if (token.checkSlots && materialMapSignature(material, state.textureFiltering, null, state.mapChannels) !==
        state.materialMapSignature) return null;
    // Uploads and sampler changes can reuse the graph, but still validate the
    // current image, layout and aliases before accepting this retained draw.
    if ((entry.layeredSamplers || token.checkMaps) && textureSignature(entry.textureNodes, entry.textureReferences,
        state.textureFiltering, null, entry.layeredSamplers, null, state.nodeChannels) !== entry.textureSignature) return null;
    if (token.checkMaps) trackSampledMaps(entry, state);
    if (sameLights) state.materialVersion = material.version;
    if (recheckShadow || sameLights) record.token[0] = material.version;
    return entry;
  }
  function trackSampledMaps(entry, state) {
    // Only the current maps have passed the layout check. A texture that
    // returns after an exchange must be validated even at the same version.
    entry.sampledMaps = state.sampledMaps = new WeakMap();
    for (const node of entry.sampledMapNodes.keys()) {
      const texture = textureValue(node, entry.textureReferences);
      entry.sampledMapNodes.set(node, texture);
      entry.sampledMaps.set(texture, texture.version);
    }
  }
  // Shared source builders keep independent per-object packets. Authored
  // graphs, keys, generated streams and overrides still need full admission.
  function ordinarySharedDraw(material, object, context, record, retained = false) {
    if (!record.materialProfile || record.geometrySetup || !record.entry || !customKeyRecords.has(record) ||
        Object.getPrototypeOf(object) !== three.Mesh.prototype ||
        !context.sourceLightsNode || Object.getPrototypeOf(context.sourceLightsNode) !== three.LightsNode.prototype ||
        renderer.getOutputRenderTarget?.()?.multiview ||
        (renderer._currentSourceMaterial ?? null) !== record.entry.sourceMaterial) return false;
    const prototype = Object.getPrototypeOf(material);
    const pbr = ordinaryPBRNode(prototype), selected = record.entry.selectedMaps;
    // Only Physical uses transmission to select a shader. On other ordinary
    // materials the render list already observed it when selecting sides.
    const physical = prototype === three.MeshPhysicalNodeMaterial.prototype || prototype === three.MeshPhysicalMaterial.prototype;
    const mapped = selected?.size && (pbr || sourceMapPrototypes.has(prototype));
    if (retained && record.entry.plainLitGraph && prototype === record.entry.sharedBuilder.preparedPrototype)
      return !hasThreeCustomProgramCacheKey(three, material) && !materialExtension(material);
    if (mapped || pbr ||
        (record.entry.accessorInputs || context.sampledFromFixed?.get(material)) && plainLitPrototypes.includes(prototype)) {
      const inputs = litInputs(three, prototype);
      const nodes = retained && context.sourceRenderContext !== undefined ? inputs?.retainedNodes : inputs?.nodes;
      if (record.entry.sourceMaterial || record.entry.pmremNodes.length ||
          context.scenePMREM !== null || material.envMap != null || material.contextNode != null ||
          physical && material.transmission > 0 || (nodes ?? GRAPH_SLOTS).some(key => material[key] != null)) return false;
      for (const key of selectedMapKeys(selected, inputs?.maps ?? MATERIAL_MAPS)) {
        // A lone color sampler has no alias to track. For other direct
        // slots keep both the selected and current images in the 2D family.
        if (mapped && selected.size === 1 && key === 'map' && record.entry.sampledSlots?.has(key)) continue;
        const value = selectedMapValue(material, key, selected);
        if (mapped && selected.has(key)) {
          if (selected.get(key).format === undefined || !value?.isTexture || !materialImage(value, value.format)) return false;
          continue;
        }
        if (value != null && !deferredMap(record.entry, key, value)) return false;
      }
      return !hasThreeCustomProgramCacheKey(three, material) && !materialExtension(material);
    }
    return (prototype === three.MeshStandardMaterial.prototype || prototype === three.MeshPhysicalMaterial.prototype) &&
      !(physical && material.transmission > 0) && !hasThreeCustomProgramCacheKey(three, material) && !materialExtension(material);
  }
  function retainDraw(material, object, context, chain, descriptor, record = null) {
    const passes = cache.get(object)?.get(material), entry = passes?.get(passes.has(chain) ? chain : context.passId ?? null);
    const state = entry ? nodeStates.get(descriptor) : null;
    let materials = retainedDraws.get(object), chains = materials?.get(material);
    // Plain lit meshes still have per-object descriptors and bindings. Their
    // retained token tracks the light list and the material and geometry keys
    // even when several descriptors now use one source builder.
    if (!entry || entry.descriptor !== descriptor || descriptor.wireframe || !state || state.generated ||
        entry.sharedBuilder && (entry.sharedBuilder.materialProfile
          ? !record || entry !== record.entry || !ordinarySharedDraw(material, object, context, record) ||
            state.namedAttributes || state.rendererContextSignature !== null || state.sharedAttributes.length ||
            entry.attributeNodes.length || state.integerTextures || state.storageTextures ||
            state.lights.some(light => selectedThreeLightColorNode(light) != null || light.map != null || light.iesMap != null ||
              light.isLightProbeGrid || sharedLightClasses.get(light.constructor) !== sourceLightClass(light))
          : !state.lights.length) ||
        entry.storageNodes.length || object.isBatchedMesh || object.isSkinnedMesh || object.morphTargetInfluences != null) {
      chains?.delete(chain);
      return;
    }
    staleDraws.delete(descriptor);
    if (entry.sampledMapNodes) trackSampledMaps(entry, state);
    if (!materials) retainedDraws.set(object, materials = new WeakMap());
    if (!chains) materials.set(material, chains = new Map());
    chains.set(chain, {entry, token: retainedToken(material, object, context, entry, new RetainedToken()).values});
  }
  function compile(material, object, context = {}, selectBuilderEnvironment, keepFixedEnvironment) {
    retainedHit = false;
    const {chain, attachment} = builderScope(context);
    const priorFixed = fixedObjects.get(object)?.get(material)?.get(chain);
    // A scene key change (e.g. adding fog) compares the old fixed key
    // before constructing a new RenderObject, even at the same version.
    if (priorFixed?.inactiveMaps &&
        (hasInactiveMapGetter(material, priorFixed.inactiveMaps) || hasLitShaderGetter(three, material)) &&
        !hasThreeCustomProgramCacheKey(three, material) &&
        !materialExtension(material) && (priorFixed.version !== material.version ||
          priorFixed.dynamic !== sharedDynamicKey(object, context, context.lights, true).dynamic)) {
      const checked = threeNodeBuilderMaterialKey(three, renderer, object, material, builderContextId(attachment));
      if (priorFixed.key === checked + priorFixed.dynamic) priorFixed.version = material.version;
    }
    // A new user of a lit material can move an older fixed draw to ordered
    // submission. Adopt the older RenderObject's key even if the new user
    // caused the move by selecting a newly authored shader.
    const fixedLit = priorFixed?.program.unmapped && priorFixed.version === material.version &&
      plainLitPrototypes.includes(Object.getPrototypeOf(material));
    let materials = customKeyCache.get(object), passes = materials?.get(material), record = passes?.get(chain);
    let selectedEdges;
    if (record && record.version === material.version && retainedRecord(material, object, chain) &&
        ordinarySharedDraw(material, object, context, record, true)) {
      const retained = retainedEntry(material, object, context, chain);
      if (retained && retained === record.entry && inspectRendererContext() === null &&
          record.dynamic === sharedDynamicKey(object, context, context.lights, true).dynamic &&
          record.clippingKey === threeNodeClippingCacheKey(context, fail) &&
          (!retained.plainLitGraph || (selectedEdges = material.wireframe === true) === retained.descriptor.wireframe)) {
        const state = nodeStates.get(retained.descriptor);
        // Shadow filter graphs and clipping can change in place without
        // changing a light or ClippingContext identity.
        checkLights(state, retained.selectedMaps ? null : 'lightsNode' in material ? undefined : material);
        checkClipping(state, context);
        if (state.uniformNodes.length) checkUniformBuffers(state);
        updateThreeNodeClipping(retained.builder.clippingContext, context, retained.sharedBuilder.sourceClipping);
        retainedHit = true;
        return retained.descriptor;
      }
    }
    const recheckSampled = record && record.version !== material.version &&
      (context.sampledFromFixed?.get(material) || record.entry?.selectedMaps?.size);
    // A previously plain shared draw can acquire authored lighting either
    // through the material or when the scene projects a replacement light.
    const recheckLights = record?.entry?.selectedMaps === emptyMapChannels &&
      (materialDataProperty(material, 'lightsNode') != null || !record.materialProfile && context.nativeAuthoredScene);
    // A versioned context can move a plain lit draw to its own builder.
    // Leave accessor evaluation to admission at the new recording boundary.
    const contextSlot = record?.entry?.selectedMaps === emptyMapChannels && record.version !== material.version &&
      materialProperty(material, 'contextNode');
    // compileAsync uses default dispatch even when a custom selector is
    // installed. Recheck shared construction for the draw's explicit lights.
    if ((!record || context.lightsNode || recheckSampled || recheckLights || contextSlot?.get || contextSlot?.value != null) &&
        !hasThreeCustomProgramCacheKey(three, material) && !materialExtension(material) && !customGeometrySetup(material)) {
      if (!record && !lazyGeometrySetup(material)) {
        // The per-object reuse path's only effect is the clipping update.
        const retained = retainedEntry(material, object, context, chain);
        if (retained && (!retained.plainLitGraph || (selectedEdges = material.wireframe === true) === retained.descriptor.wireframe)) {
          updateThreeNodeClipping(retained.builder.clippingContext, context);
          retainedHit = true;
          return retained.descriptor;
        }
        if (!priorFixed && !sharedSourceMaterial(material, object, context)) {
          // A record can exist but fail its token check (e.g. lighting toggled).
          // Only then select the builder inputs, independently of the scene key.
          selectBuilderEnvironment?.();
          return compileProgram(material, object, context, null, material,
            descriptor => retainDraw(material, object, context, chain, descriptor));
        }
      }
      const prepared = inspect(material, object, context);
      // Removing the last sampled slot can leave a plain material with no
      // reason to start sharing. Keep its existing RenderObject profile so
      // an unmarked re-add still sees the shader built without the map.
      const keepSelection = record?.entry?.selectedMaps?.size > 0 && material.contextNode == null &&
        !GRAPH_SLOTS.some(key => material[key] != null);
      if (!sharedConstruction(material, prepared, object, context, sourceLights(prepared, context),
          inspectRendererContext(), true, false, keepSelection || fixedLit)) {
        // A new authored graph (e.g. a UV context) can now require its own
        // builder. Retire only this draw's previous shared reference.
        record?.dispose();
        return compileProgram(material, object, context, null, material, descriptor => {
          if (nodeStates.get(descriptor).selectedLighting) retainDraw(material, object, context, chain, descriptor);
        });
      }
    }
    const priorPasses = cache.get(object)?.get(material);
    const previous = priorPasses?.get(chain) ?? priorPasses?.get(context.passId ?? null);
    const geometryProfile = record?.geometrySetup || previous?.sharedBuilder?.geometrySetup || false;
    const materialProfile = record?.materialProfile || previous?.sharedBuilder?.materialProfile || fixedLit ||
      hasThreeCustomProgramCacheKey(three, material);
    // A per-object graph has no retained source builder key to adopt. Changing
    // its converter family must not replay setup or cache-key callbacks before
    // the application releases that previous material construction.
    if (!record && materialExtension(material) && previous && !previous.sharedBuilder)
      fail('MATERIAL_CACHE', 'Changing an existing native material to a registered extension requires material.dispose()');
    if (!record && hasThreeCustomProgramCacheKey(three, material) && previous && !previous.sharedBuilder)
      fail('MATERIAL_CACHE', 'Installing a custom key after unshared native construction requires material.dispose()');
    if (!record && (customGeometrySetup(material) || lazyGeometrySetup(material)) && previous && !previous.sharedBuilder)
      fail('MATERIAL_CACHE', 'Adding shared geometry setup to an existing native material requires material.dispose()');
    const profile = () => {
      const prepared = inspect(material, object, context);
      const construction = sharedConstruction(material, prepared, object, context, sourceLights(prepared, context,
        materialExtension(material) || geometryProfile || customGeometrySetup(material) || lazyGeometrySetup(material),
        record?.entry?.sharedBuilder?.builtLightClasses),
        inspectRendererContext(), false, geometryProfile, materialProfile);
      if (!construction || construction.chain !== chain)
        fail('HOOK', 'Custom native material construction must retain its shared source profile');
      return construction;
    };
    let construction = profile();
    // Installing a key after an ordinary first draw does not itself invalidate
    // the source RenderObject. Adopt its already accepted source key/version.
    if (!record && previous?.sharedBuilder) {
      const state = nodeStates.get(previous.descriptor);
      record = remember(previous.sharedBuilder.key, state.materialVersion, state.sharedDynamic, previous, state.sharedClippingKey);
    }
    // A new count, companion or map can move a fixed draw to the shared
    // builder. Keep uniforms, version checks and disposal on the public input.
    let setupMaterial = material, fixedKey, keyInputs = construction.keyInputs;
    // A descriptor-only rebuild can reuse a key without calling the source.
    // Keep the last observed binding for validation until NodeFrame runs.
    if (keyInputs && record?.entry) for (const name of keyInputs.keys())
      keyInputs.set(name, record.entry.selectedMaps?.get(name)?.observed?.value ?? null);
    const fixedEnvironment = !record && !previous && keepFixedEnvironment?.(object, material);
    const fixed = !record && !previous && priorFixed;
    if (fixed && fixed.program.unmapped && (object.material === material || Array.isArray(object.material)) &&
        fixed.version === material.version &&
        fixed.dynamic === construction.dynamic && !construction.clippingKey &&
        !hasThreeCustomProgramCacheKey(three, material) && !materialExtension(material)) {
      // A fixed ordinary draw had no sampled inputs. Reuse its selected
      // program until the source checks the material key, even if another
      // object with the same public material already sees the new map.
      const fields = Object.getOwnPropertyDescriptors(material);
      for (const slot of MATERIAL_MAPS) if (fields[slot]?.value?.isTexture) fields[slot].value = null;
      if (fixed.inactiveMaps) for (const slot of fixed.inactiveMaps)
        if (fields[slot]?.get) fields[slot] = {value: null, writable: true, enumerable: true, configurable: true};
      if (fixedLit) for (const slot of constructionSlots) {
        if (fields[slot]?.value != null) fields[slot].value = null;
      }
      if (fields.wireframe?.get) {
        selectedEdges = context.fixedEdges?.get(object) ?? (material.wireframe === true);
        fields.wireframe = {value: selectedEdges, writable: true, enumerable: true, configurable: true};
      }
      // The ordinary pass can reuse the front shader of a previously split
      // transparent draw. The public side still sets raster culling.
      if (fixedLit && fields.side && Object.hasOwn(fields.side, 'value')) fields.side.value = fixed.program.materialSide;
      if (fixedLit && fields.forceSinglePass?.get) {
        fields.forceSinglePass = {value: fixed.program.forceSinglePass, writable: true, enumerable: true, configurable: true};
        (keyInputs ??= new Map()).set('forceSinglePass', fixed.program.forceSinglePass);
      }
      if (fields.envMap) fields.envMap = {value: null, writable: true, enumerable: true, configurable: true};
      // Conversion must see the old shader's inputs, even after a getter
      // replaced a data field on the public material. Wireframe still
      // selects this draw's topology independently of the retained shader.
      for (const key of fixedShaderFields) if (key !== 'wireframe' && fields[key] && Object.hasOwn(fixed.program, key)) {
        fields[key] = {value: fixed.program[key], writable: true, enumerable: true, configurable: true};
        if (keyInputs?.has(key)) keyInputs.set(key, fixed.program[key]);
      }
      setupMaterial = Object.create(fixed.program.defaults, fields);
      fixedKey = fixed.key;
    } else if (fixedEnvironment &&
        !hasThreeCustomProgramCacheKey(three, material) && !materialExtension(material)) {
      const fields = Object.getOwnPropertyDescriptors(material);
      fields.envMap.value = null;
      setupMaterial = Object.create(Object.getPrototypeOf(material), fields);
    }
    const readKey = (clippingKey = construction.clippingKey) => {
      const geometry = object.geometry;
      const key = threeNodeBuilderMaterialKey(three, renderer, object, setupMaterial, construction.contextId, clippingKey, keyInputs);
      // Callback effects are real and are not rolled back on rejection. Never
      // publish a GPU descriptor for a newly unsupported graph or owner.
      construction = profile();
      if (object.geometry !== geometry)
        fail('HOOK', 'A native cache-key callback cannot replace its selected geometry');
      return key + construction.dynamic;
    };
    const clippingNeedsUpdate = () => {
      if (record.clippingKey === construction.clippingKey) return false;
      record.clippingKey = construction.clippingKey; return true;
    };
    // Source RenderObjects checks version first, then dynamic state, then the
    // effectful clippingNeedsUpdate getter. A version-only invalidation can
    // keep the old clipping builder until the following draw. Do not move
    // that getter ahead of either short-circuit or an authored key callback.
    if (record && (record.version !== material.version || record.dynamic !== construction.dynamic || clippingNeedsUpdate())) {
      const key = readKey(record.clippingKey); // A throwing comparison leaves the old owner live.
      if (record.key !== key) {
        record.dispose(); record = null;
      } else record.version = material.version;
    }
    if (record && !customKeyRecords.has(record) && record.entry) {
      // dispose() inside an unchanged comparison removes the source render
      // object from its cache, but get() still returns that local object for
      // this draw. Its already constructed nodes/bindings remain usable; never
      // republish them or let the following draw adopt an unowned descriptor.
      const state = nodeStates.get(record.entry.descriptor), prepared = prepareMaterial(material, state.preparedPrototype);
      const environment = sourceEnvironment(prepared, context);
      state.materialVersion = material.version; state.geometry = object.geometry;
      state.environment = environment;
      state.materialEnvironment = materialEnvironment(prepared, environment);
      state.environmentGraph = environmentGraphKey(prepared, context);
      state.basicEnvironmentSignature = basicEnvironmentSignature(prepared, environment);
      state.mrtSignature = inspectThreeMRT(three, renderer, prepared)?.key ?? null;
      const keys = rendererContextKeys();
      state.rendererContextSignature = keys.signature;
      state.rendererContextCache = keys.cache;
      if (state.sharedBuilder?.geometrySetup) {
        state.pipelineSignature = inspectThreePipelineContext(three, renderer, material, object, effects);
        state.lightSignature = lightingSignature(prepared, state.lights);
      }
      state.clippingSignature = inspectThreeNodeClipping(three, context, maxNodes, fail);
      state.sharedClippingKey = construction.clippingKey;
      return record.entry.descriptor;
    }
    if (!record) {
      if (customKeyRecords.size >= maxPrograms) fail('LIMIT', 'Native custom program key capacity exceeded');
      // RenderObject captures these before invoking its key. If the callback
      // changes a version, the following draw must still observe invalidation.
      const version = material.version, dynamic = construction.dynamic, clippingKey = construction.clippingKey;
      const key = fixedKey ?? readKey(); // Changed keys call again, after old-owner disposal.
      record = remember(key, version, dynamic, null, clippingKey);
    }
    // The validation inputs belong to this construction only. Holding them
    // on the RenderObject would pin a replaced texture until disposal.
    // A source key can stay fixed while a draw switches to edges. Reuse
    // the live upload choice for layout validation, never the old key.
    if (keyInputs?.has('wireframe')) keyInputs.set('wireframe', selectedEdges ?? (material.wireframe === true));
    const sourceKey = keyInputs ? {...record, keyInputs} : record;
    return compileProgram(material, object, context, sourceKey, setupMaterial, descriptor => {
      if (fixed) fixed.dispose();
      const entry = cache.get(object)?.get(material)?.get(chain) ?? null;
      if (customKeyRecords.has(record)) {
        record.entry = entry;
        if (entry?.sharedBuilder?.materialProfile) retainDraw(material, object, context, chain, descriptor, record);
      }
      else if (entry) retire(entry);
    });

    function remember(key, version, dynamic, entry, clippingKey = construction.clippingKey) {
      const sourceMaterial = renderer._currentSourceMaterial ?? null;
      const next = {key, version, dynamic, clippingKey, entry, geometrySetup: construction.geometrySetup,
        materialProfile: construction.materialProfile, dispose(event) {
        if (!customKeyRecords.delete(next)) return;
        if (passes?.get(chain) === next) passes.delete(chain);
        material.removeEventListener('dispose', next.dispose);
        object.removeEventListener('dispose', next.dispose);
        if (sourceMaterial !== material) sourceMaterial?.removeEventListener('dispose', next.dispose);
        if (next.entry) retire(next.entry, event);
      }};
      if (!materials) customKeyCache.set(object, materials = new Map());
      if (!passes) materials.set(material, passes = new Map());
      passes.set(chain, next); customKeyRecords.add(next);
      material.addEventListener('dispose', next.dispose); object.addEventListener('dispose', next.dispose);
      if (sourceMaterial !== material) sourceMaterial?.addEventListener('dispose', next.dispose);
      return next;
    }
  }
  function compileProgram(material, object, context, sourceKey = null, setupMaterial = material, accepted) {
    const stages = constructProgram(material, object, context, sourceKey, setupMaterial);
    const result = stages.next();
    if (!result.done) return buildAsync(result);
    accepted?.(result.value);
    return result.value;

    // Only a new public browser shader suspends. Draws and cache hits finish
    // on the caller's stack. Reuse the same construction and fallback logic.
    async function buildAsync(step) {
      const geometry = object.geometry, version = material.version;
      let retired = false;
      const invalidate = () => { retired = true; };
      const owners = [material, object, geometry];
      for (const owner of owners) owner.addEventListener('dispose', invalidate);
      try {
        while (!step.done) {
          try { await step.value.buildAsync(); }
          catch (error) { step = stages.throw(error); continue; }
          live();
          if (retired || renderer._disposed || renderer._isDeviceLost || object.geometry !== geometry || material.version !== version)
            fail('CHANGED', 'Native program owner changed during asynchronous shader construction');
          step = stages.next();
        }
        accepted?.(step.value);
        return step.value;
      } finally {
        for (const owner of owners) owner.removeEventListener('dispose', invalidate);
        stages.return();
      }
    }
  }
  function* constructProgram(material, object, context, sourceKey, setupMaterial) {
    const extension = materialExtension(material);
    const retainedBuilder = sourceKey && (sourceKey.entry?.sharedBuilder ?? sharedBuilders.get(sourceKey.key));
    const sourceMaterialProfile = !!extension || sourceKey?.materialProfile === true;
    const preparedMaterial = inspect(material, object, context, retainedBuilder?.preparedPrototype ?? null);
    // A shared texture key must not bring shadow or custom light resources
    // into an ordinary Basic draw. Keep the unlit selection in sourceLights.
    const forceSceneLights = sourceMaterialProfile && !(materialPrototype(preparedMaterial) === three.MeshBasicNodeMaterial.prototype &&
      context.lights?.some(light => !shareableLight(light)) && !extension && !sourceKey?.geometrySetup &&
      !hasThreeCustomProgramCacheKey(three, material) && material.contextNode == null &&
      !GRAPH_SLOTS.some(key => material[key] != null));
    let lights = sourceLights(preparedMaterial, context, forceSceneLights, retainedBuilder?.builtLightClasses);
    const environment = sourceEnvironment(preparedMaterial, context);
    let lightKey = lightingSignature(preparedMaterial, lights, retainedBuilder?.builtLightClasses);
    const instances = inspectInstances(object), instanceSignature = instances?.signature ?? null;
    const batchSignature = inspectThreeNativeBatch(three, object, fail);
    const skinSignature = inspectSkinning(object);
    const morphSignature = inspectMorphs(object);
    let pipelineSignature = inspectThreePipelineContext(three, renderer, material, object, effects);
    let {signature: rendererContextSignature, cache: rendererContextCache} = rendererContextKeys();
    const construction = sharedConstruction(material, preparedMaterial, object, context, lights, rendererContextSignature,
      false, sourceKey?.geometrySetup === true, sourceKey?.materialProfile === true);
    // Reuse the key's selections for validation. The source builder still
    // reads the original material when it constructs a replacement shader.
    const fogInput = sourceKey?.keyInputs?.has('fog') ? {fog: sourceKey.keyInputs.get('fog')} : null;
    const fogKey = fogSignature(fogInput ?? preparedMaterial, context);
    const alphaHash = sourceKey?.keyInputs?.has('alphaHash') ? null : preparedMaterial.alphaHash === true;
    const volumeKey = volumeSignature(preparedMaterial), sssKey = sssSignature(preparedMaterial), geometryKey = geometrySignature(preparedMaterial);
    const backdropKey = backdropSignature(preparedMaterial);
    const clippingKey = inspectThreeNodeClipping(three, context, maxNodes, fail);
    const mrtKey = inspectThreeMRT(three, renderer, preparedMaterial)?.key ?? null;
    let byMaterial = cache.get(object);
    // Source render objects distinguish the transparent back-side pass from
    // the ordinary front-side pass. Both may own generated attribute streams;
    // compiling one must not retire the other's accepted descriptor.
    let passes = byMaterial?.get(material);
    const fixedPasses = fixedObjects.get(object)?.get(material);
    const scoped = context.sourceRenderContext !== undefined;
    const chain = construction?.chain ?? (scoped || passes || fixedPasses ? builderScope(context).chain : null);
    // Retire the same logical render object when it enters/leaves sharing.
    // An excluded authored graph must not keep an obsolete shared reference
    // alive merely because its preparation path changed.
    const passId = scoped || construction || passes?.has(chain) ? chain : context.passId ?? null;
    const previous = passes?.get(passId) ?? (construction ? passes?.get(context.passId ?? null) : undefined);
    const previousState = previous && nodeStates.get(previous.descriptor);
    if (construction) construction.key = sourceKey ? sourceKey.key : previous?.sharedBuilder &&
      previousState.materialVersion === material.version && previousState.sharedDynamic === construction.dynamic &&
        previousState.sharedClippingKey === construction.clippingKey
      ? previous.sharedBuilder.key
      : threeNodeBuilderMaterialKey(three, renderer, object, material, construction.contextId,
        construction.clippingKey, construction.keyInputs) + construction.dynamic;
    const checkedInputs = sourceKey ? sourceKey.keyInputs : construction?.keyInputs;
    const primitiveMaterial = checkedInputs?.has('wireframe') ? {wireframe: checkedInputs.get('wireframe')} : preparedMaterial;
    // RenderObjects rechecks material keys only on needsUpdate or a dynamic
    // context change. A version-only change with the same source key retains
    // the very same builder nodes, including their captured PMREM texture.
    // Topology and edge-layout changes select a new native descriptor without
    // replaying the retained source shader's setup or cache-key callbacks.
    if (construction && previous?.sharedBuilder && !shadowExpired(previous.sharedBuilder) && previous.geometry === object.geometry &&
        // Changing the projection class refreshes the local face descriptor.
        // The source shader and its material conversion still share their key.
        (!previousState.sidePass || construction.materialProfile ||
          previousState.perspective === (context.camera?.isPerspectiveCamera === true)) &&
        Object.entries(primitiveLayout(object, primitiveMaterial)).every(([key, value]) => previous.descriptor[key] === value) &&
        (!previous.descriptor.wireframe || wireframes.matchesLayout(previous.descriptor)) &&
        !previousState.namedGeometryDisposed && namedAttributesMatch(previousState) &&
        (!construction.namedGeometry || previousState.namedAttributes !== null) &&
        (sourceKey || previousState.sharedDynamic === construction.dynamic && previousState.sharedClippingKey === construction.clippingKey) &&
        (previousState.materialVersion === material.version || previous.sharedBuilder.key === construction.key)) {
      previousState.materialVersion = material.version;
      retainMaterialMaps(previousState);
      previousState.environment = environment;
      previousState.materialEnvironment = materialEnvironment(preparedMaterial, environment);
      previousState.environmentGraph = environmentGraphKey(preparedMaterial, context);
      previousState.basicEnvironmentSignature = basicEnvironmentSignature(preparedMaterial, environment);
      // Source RenderContexts shares equal attachment layouts, and retains an
      // MRT node's constructed graph until its real material/context key changes.
      // Accept this draw's current targets/graph metadata without replaying setup;
      // capture still rejects mutations made by later node-update callbacks.
      previousState.mrtSignature = mrtKey;
      // Source RenderObject keys only the root context identity/version.
      // Unversioned hook, child-context and highPrecision changes retain the
      // constructed graph; accept their current metadata for this draw while
      // keeping capture's checks for later callback mutations.
      previousState.rendererContextSignature = rendererContextSignature;
      previousState.rendererContextCache = rendererContextCache;
      if (construction.geometrySetup || context.sampledFromFixed?.get(material)) {
        // Material contexts and explicit lights belong to the source material
        // key. A warm RenderObject keeps its constructed nodes until that key
        // is checked; acknowledge live metadata without selecting new lights
        // or replaying the retained geometry constructor.
        previousState.pipelineSignature = pipelineSignature;
        previousState.lightSignature = lightingSignature(preparedMaterial, previousState.lights, previousState.builtLightClasses);
      }
      previousState.clippingSignature = clippingKey;
      previousState.sharedClippingKey = construction.clippingKey;
      return previous.descriptor;
    }
    // Private layout checks reuse values already observed by the source key.
    // WGSL construction and NodeFrame still receive the original material.
    let inputMaterial = preparedMaterial;
    if (checkedInputs) {
      const fields = Object.getOwnPropertyDescriptors(preparedMaterial);
      for (const [name, value] of checkedInputs) fields[name] = {value, enumerable: true, writable: true};
      inputMaterial = Object.create(Object.getPrototypeOf(preparedMaterial), fields);
    }
    let key = keyOf(inputMaterial, object, context, lights, environment, instanceSignature, skinSignature, morphSignature, fogKey, clippingKey);
    // r186's highPrecision setter changes only context values. Existing render
    // objects keep their matrix graph until context identity/version or another
    // construction key changes; material.needsUpdate alone is not that change.
    const retainedPrecision = previousState && previousState.rendererContextCache === rendererContextCache &&
      previousState.rendererContextSignature !== rendererContextSignature;
    const contextKey = retainedPrecision ? previousState.rendererContextSignature : rendererContextSignature;
    if (previousState?.basicEnvironmentSignature !== null && previousState?.basicEnvironmentSignature !== undefined &&
        basicEnvironmentSignature(preparedMaterial, environment) !== null) {
      const [combine, mapping] = JSON.parse(previousState.basicEnvironmentSignature);
      const sameGraph = environmentGraphKey(preparedMaterial, context) === previousState.environmentGraph;
      // The pinned RenderObject reduces numeric material cache values to zero/
      // nonzero, so needsUpdate cannot distinguish Mix from Add. TextureNode's
      // graph key likewise excludes the input texture's mapping. Do not compile
      // a new shader where that source renderer would keep its previous shader.
      if (sameGraph && combine !== preparedMaterial.combine && combine !== 0 && preparedMaterial.combine !== 0)
        fail('ENVIRONMENT_CACHE', 'Pinned Mix/Add changes require disposing the prior material or replacing its environment graph');
      if (sameGraph && preparedMaterial.envNode?.isTextureNode && preparedMaterial.envMap !== environment && mapping !== environment?.mapping)
        fail('ENVIRONMENT_CACHE', 'Pinned texture envNode mapping changes require replacing the environment node or disposing the material');
    }
    // r186 RenderObjects only rechecks a texture's sampler-dependent shader
    // key when the material/program is invalidated. Texture uploads, disposal
    // and BundleGroup invalidation alone retain the constructed textureLoad or
    // textureSample path. Normalize that one construction choice while all
    // physical layouts, aliases, graph fields and source material versions
    // continue through their existing admission and cache checks.
    const filtering = previousState?.materialVersion === material.version ? previousState.textureFiltering : null;
    // Source RenderObjects also retain each pass's construction side until
    // invalidation. Async compilation builds after DoubleSide is restored;
    // rendering the same pass later changes culling, not its cached normals.
    // Limit this normalization to captured side passes and keep every other
    // layout/graph check, so invalidation still builds under the current side.
    const side = (context.sidePass === true || previousState?.sidePass === true) && previousState &&
      previousState.materialVersion === material.version ? previousState.materialSide : preparedMaterial.side;
    // A version-only material invalidation keeps the source RenderObject when
    // its shader key is unchanged. Rebuilding a morph graph would repack target
    // arrays after geometry disposal, even though that source graph retains its
    // previous texture. All graph, layout and sampler checks still participate.
    let morphKey = morphSignature === null ? null : previousState?.materialVersion === material.version
      ? previousState.morphConstructionKey : morphConstructionKey(material, object.geometry);
    // An override material is written by the renderer itself: r186 copies each
    // object's alphaTest, alphaMap, side and position/depth nodes onto it before
    // the draw and never restores alphaTest, so its version moves on every
    // cutout/opaque transition with no application change. For those moves
    // follow RenderObjects.get(): compare the draw's initial material cache key
    // with a fresh one and keep the program when they match. A second WebGL
    // view also increments the version twice per transparent DoubleSide draw.
    // Check the original material for each face independently. The full node
    // graph, texture, attribute and layout checks below still apply.
    const overrideDraw = material.isShadowPassMaterial === true || context.scene?.overrideMaterial === material;
    const splitDraw = context.sidePass === true && !context.compilation && material.transparent &&
      !construction && !extension && !(material instanceof three.NodeMaterial) && !hasThreeCustomProgramCacheKey(three, material);
    // A literal threshold is baked into WGSL. RenderObject still encodes
    // numeric material values other than side by zero/nonzero on invalidation.
    const numericAlphaTest = typeof materialDataProperty(preparedMaterial, 'alphaTestNode') === 'number';
    const keyedMaterial = overrideDraw || numericAlphaTest ? preparedMaterial : splitDraw ? material : null;
    const sourceKeyRetained = keyedMaterial && !retainedPrecision && morphSignature === null && !previous?.sharedBuilder &&
      previousState?.sourceMaterialKey != null && previousState.materialVersion !== preparedMaterial.version &&
      sourceMaterialKey(keyedMaterial, object) === previousState.sourceMaterialKey;
    const version = retainedPrecision || sourceKeyRetained ||
      morphSignature !== null && previousState && morphKey !== null && morphKey === previousState.morphConstructionKey
      ? previousState.materialVersion : preparedMaterial.version;
    // A later geometry constructor can add an attribute after an earlier
    // shadow override already built without it. RenderObjects keeps that
    // override's shader until invalidation; its selected attribute IDs, not
    // newly added unused names, own geometry reselection. Normalize only
    // additions with every previous layout and selected owner unchanged.
    // Other live material/context keys and binding checks still participate.
    let retainedAttributeLayout;
    if (overrideDraw && !previous?.sharedBuilder && previousState?.sourceGeometryLayout &&
        previousState.materialVersion === preparedMaterial.version && previous.geometry === object.geometry &&
        previousState.sourceNamedAttributes.every(([name, id]) => namedAttributeId(object.geometry.attributes[name]) === id)) {
      const current = new Map(geometryAttributeLayout(object.geometry).map(layout => [layout[0], JSON.stringify(layout)]));
      if (previousState.sourceGeometryLayout.every(layout => current.get(layout[0]) === JSON.stringify(layout)))
        retainedAttributeLayout = previousState.sourceGeometryLayout;
    }
    const colorNode = scoped && materialDataProperty(material, 'colorNode');
    // A private builder (e.g. an instanced color attribute) still uses the
    // scene grid. Flattening it to individual lights changes both the shader
    // and which storage allocation the draw reads after a grid resize.
    const clusteredScene = scoped && !context.lightsNode && usesClusteredLighting(context.sceneLighting) &&
      lightingMaterial(preparedMaterial) && !preparedMaterial.lightsNode && !preparedMaterial.fragmentNode;
    // The source caches scene lighting once per info.calls. compileAsync
    // does not advance that counter. A previously selected object keeps its
    // lighting until the next render, while other graph guards still apply.
    const sceneKey = construction?.dynamic ?? (scoped && context.sourceLightsNode && !context.lightsNode && (!context.sceneLighting || clusteredScene)
      ? sharedDynamicKey(object, context, lights, true).dynamic : undefined);
    const sameScene = previousState?.sceneKey === sceneKey;
    const retainLights = !construction && sceneKey !== undefined && sameScene && context.compilation &&
      previousState.materialVersion === material.version && !preparedMaterial.lightsNode &&
      (previousState.lightingEnabled !== context.lightingEnabled || previousState.lightSignature !== lightKey);
    const selectedGraph = retainLights ? keyOf(preparedMaterial, object,
      {...context, lightingEnabled: previousState.lightingEnabled}, previousState.lights, environment,
      instanceSignature, skinSignature, morphSignature, fogKey, clippingKey).graph : key.graph;
    const sameKey = previous?.key.graph === selectedGraph && (previous.key.version === key.version ||
      colorNode?.isUniformNode && !numericAlphaTest && !previousState.numericAlphaTest &&
      previousState.colorNode === colorNode && !preparedMaterial.lightsNode &&
      !previous.pmremNodes.length && !previousState.shadowGraphs.roots.size && !previousState.shadowGraphs.replacements.size);
    const normalizeGraph = filtering || side !== preparedMaterial.side || retainedPrecision || retainedAttributeLayout;
    const reusable = sameScene && !previous?.sharedBuilder && (sameKey || previous && previous.key.version === version && previous.key.graph ===
      (normalizeGraph ? keyOf(preparedMaterial, object, context, lights, environment,
        instanceSignature, skinSignature, morphSignature, fogKey, clippingKey, filtering, side, version, contextKey, retainedAttributeLayout).graph : key.graph));
    if (reusable && pmremSignature(previous.pmremNodes) === previous.pmremSignature &&
        textureSignature(previous.textureNodes, previous.textureReferences, filtering, null,
          previous.layeredSamplers, null, previousState.nodeChannels) === previous.textureSignature &&
        storageSignature(previous.storageNodes) === previous.storageSignature &&
        uniformSignature(previous.uniformNodes, previous.builder, object, previous.skinUniforms) === previous.uniformSignature &&
        attributeSignature(previous.attributeNodes, object) === previous.attributeSignature) {
      updateThreeNodeClipping(previous.builder.clippingContext, context);
      // Bind capture validation to this draw's actual attachments, including
      // their order and names, before running effectful node updates.
      previousState.mrtSignature = mrtKey;
      if (key.resolve) previousState.pipelineSignature = pipelineSignature;
      if (version !== preparedMaterial.version) {
        previous.key = normalizeGraph ? keyOf(preparedMaterial, object, context, lights, environment,
          instanceSignature, skinSignature, morphSignature, fogKey, clippingKey, filtering, side, preparedMaterial.version, contextKey) : key;
        previousState.materialVersion = material.version;
      }
      return previous.descriptor;
    }
    // A different graph/context can rebuild without a material version bump.
    // That construction acknowledges the current source properties as well.
    if (morphSignature !== null && previousState?.materialVersion === material.version)
      morphKey = morphConstructionKey(material, object.geometry);
    if (entries.size - (previous ? 1 : 0) >= maxPrograms) fail('LIMIT', 'Native node program capacity exceeded');
    // RenderObject takes its initialCacheKey before building, as here.
    const constructionMaterialKey = !construction && morphSignature === null && keyedMaterial
      ? sourceMaterialKey(keyedMaterial, object) : null;
    const constructionGeometryLayout = !construction && overrideDraw ? geometryAttributeLayout(object.geometry) : null;
    // setup() itself may filter a PMREM source. An existing stale atlas must
    // reach the first draw's ordered preparation boundary through its cached
    // graph, rather than being rewritten while another graph is constructed.
    const sharedKey = sourceKey ? sourceKey.key : construction && previous?.sharedBuilder && previousState.materialVersion === material.version &&
      previousState.sharedDynamic === construction.dynamic && previousState.sharedClippingKey === construction.clippingKey
      ? previous.sharedBuilder.key : construction?.key;
    let sharedBuilder = construction ? sharedBuilders.get(sharedKey) : null;
    if (shadowExpired(sharedBuilder)) sharedBuilder = null;
    const groupContext = context.sourceRenderContext === undefined ? null : builderContext(context.sourceRenderContext);
    const priorGroup = groupContext?.groups.get(material);
    // A new lighting or material key can replace one object while siblings
    // still hold the older generation's shared render group.
    const groupOwner = groupContext && (priorGroup && priorGroup.sceneKey === sceneKey && priorGroup.version === material.version &&
      (priorGroup !== previous?.groupOwner || priorGroup.uses > 1) ? priorGroup :
      {context: groupContext, identity: context.compilation ? renderer : groupContext, sceneKey, version: material.version, uses: 0});
    if (!sharedBuilder) assertEnvironmentVersion(environment);
    let builder = sharedBuilder?.builder ?? new three.WGSLNodeBuilder(object, renderer);
    let captureShadowGraphs = sharedBuilder ? null : captureThreeNativeShadowGraphs(three, builder);
    const authoredState = authoredLightsState(preparedMaterial);
    let authored = sharedBuilder ? sharedBuilder.authoredLights : authoredState?.lightsNode ?? null;
    if (sharedBuilder?.geometrySetup) lights = sharedBuilder.lights;
    const environmentNode = sharedBuilder ? sharedBuilder.environmentNode : sourceMaterialProfile ? sceneEnvironmentNode(context.scene)
      : environmentGraph(preparedMaterial, context) || environmentNodeFor(environment);
    let graphicsNode = sharedBuilder?.graphicsNode;
    if (!sharedBuilder) {
      const constructionGeometry = object.geometry;
      effects.installBuilder(builder);
      installThreeNativeShadowTargets(renderer, builder);
      builder.material = setupMaterial; builder.context.material = setupMaterial;
      builder.scene = context.scene ?? null; builder.camera = context.camera ?? null;
      const sourceClipping = construction ? threeNodeClippingSource(context) : null;
      builder.clippingContext = Object.fromEntries(['unionPlanes', 'intersectionPlanes'].map(key =>
        [key, (context.clippingContext?.[key] ?? []).map(plane => plane.clone())]));
      // Keep the scene entrance distinct from material.lightsNode, just as the
      // pinned NodeManager does. NodeMaterial selects the authored graph itself.
      if (forceSceneLights) builder.lightsNode = construction.lightsNode;
      else if (clusteredScene) builder.lightsNode = context.sourceLightsNode;
      else if (lightingMaterial(preparedMaterial)) builder.lightsNode = context.lightsNode ?? three.TSL.lights(authored
        ? context.lightingEnabled === false ? [] : context.lights ?? [] : lights);
      if (environmentNode) builder.environmentNode = environmentNode;
      // NodeManager asks the scene again when constructing a new builder.
      const fogContext = context.selectedFogNode === undefined ? context :
        {scene: context.scene, selectedFogNode: context.scene?.fogNode ?? null};
      builder.fogNode = sourceMaterialProfile ? sceneFogNode(fogContext)
        : fogGraph(preparedMaterial, fogContext) || fogNodeFor(sourceFog(preparedMaterial, fogContext));
      // Compute setup writes do not become graphics bindings.
      const computeChildren = new Set(), graphicsNodes = new Set(), generatedNodes = new Set(), addChain = builder.addChain;
      builder.addChain = function (node) {
        // r186 enters the chain before PMREMNode.setup can rewrite an atlas.
        // Check only sources reached by this graph, including those created
        // during TSL construction. Other scenes can have pending refreshes.
        if (this.buildStage === 'setup' && node.constructor === three.PMREMNode) {
          assertEnvironmentVersion(node.value);
          if (node._generator === null && renderer.isWebGPURenderer && !renderer._shaderEncodedOutput &&
              typeof renderer._createNodePMREMGenerator === 'function') {
            node._generator = renderer._createNodePMREMGenerator();
            nativeGenerators.add(node._generator);
          }
        }
        if (this.buildStage === 'analyze' && node.constructor === three.PMREMNode)
          admitLoadingPMREM(node);
        if (this.buildStage === 'analyze' && node.constructor === three.CubeMapNode)
          admitLoadingCube(node, preparedMaterial);
        (this.chaining.some(parent => parent.isComputeNode) ? computeChildren : graphicsNodes).add(node);
        if (this.buildStage === 'generate') generatedNodes.add(node);
        return addChain.call(this, node);
      };
      const original = builder;
      // r186 scopes shared bind groups to RenderContexts. Public compilation
      // builds after restoring the caller's context. Limit the context change
      // to the builder's group lookup, outside application setup callbacks.
      const sortGroups = builder.sortBindingGroups;
      if (groupOwner)
        builder.sortBindingGroups = function () {
          const previous = renderer._currentRenderContext;
          renderer._currentRenderContext = groupOwner.identity;
          try { return sortGroups.call(this); }
          finally { renderer._currentRenderContext = previous; }
        };
      try {
        if (context.asyncBuild) yield builder;
        else builder.build();
      }
      catch (cause) {
        if (cause instanceof ThreeNodeProgramError) throw cause;
        // r186 NodeManager builds a fresh NodeMaterial after a TSL error.
        // An output lookup or registered TSL function can throw while the
        // source ToneMappingNode is active. Cache the replacement for that
        // output graph just like the empty BasicEnvironmentNode cube case.
        const outputToneError = object.isQuadMesh === true &&
          preparedMaterial.fragmentNode instanceof three.RenderOutputNode &&
          original.chaining.some(node => node instanceof three.ToneMappingNode);
        const cube = original.chaining.at(-2), input = preparedMaterial.envNode;
        const emptyEnvironment = cause instanceof three.NodeError && basicEnvironmentMaterial(preparedMaterial) &&
          input?.isNode && !input.isTextureNode && !input.isMaterialReferenceNode &&
          cube?.constructor === three.CubeMapNode && cube.envNode === input &&
          cube._cubeTextureNode === original.chaining.at(-1) && cube._cubeTextureNode.value === null;
        if (!outputToneError && !emptyEnvironment)
          throw new ThreeNodeProgramError('BUILD', `Pinned node construction failed: ${cause?.message ?? cause}`, {cause});
        builder = new three.WGSLNodeBuilder(object, renderer);
        captureShadowGraphs = captureThreeNativeShadowGraphs(three, builder);
        effects.installBuilder(builder);
        installThreeNativeShadowTargets(renderer, builder);
        builder.material = new three.NodeMaterial();
        builder.context.material = builder.material;
        for (const key of ['scene', 'camera', 'lightsNode', 'environmentNode', 'fogNode', 'clippingContext'])
          builder[key] = original[key];
        if (context.asyncBuild) yield builder;
        else builder.build();
        three.error('TSL: ' + cause, cause.stackTrace ?? (cause.stack ? new three.StackTrace(cause.stack) : undefined));
      } finally { original.addChain = addChain; original.sortBindingGroups = sortGroups; }
      if (context.asyncBuild) {
        // A frame can draw the same object during buildAsync(). Its selected
        // callbacks and bindings remain authoritative when compilation resumes.
        byMaterial = cache.get(object);
        passes = byMaterial?.get(material);
        const current = passes?.get(passId) ?? (construction ? passes?.get(context.passId ?? null) : undefined);
        if (current !== previous) {
          if (current && current.key.version === key.version && current.key.graph === key.graph &&
              nodeStates.get(current.descriptor).sceneKey === sceneKey && current.sharedBuilder?.key === sharedKey)
            return current.descriptor;
          fail('CHANGED', 'Native program was replaced during asynchronous shader construction');
        }
      }
      if (construction?.geometrySetup && (object.geometry !== constructionGeometry ||
          !sharedConstruction(material, preparedMaterial, object, context, lights, rendererContextSignature, true, true)?.geometrySetup))
        fail('STORAGE', 'Custom geometry setup must retain its selected source geometry and deformation layout');
      graphicsNode = node => node.isComputeNode || !computeChildren.has(node) || graphicsNodes.has(node) || generatedNodes.has(node);
      if (construction?.geometrySetup) {
        // setupMaterialLightings invokes AO/GI hooks before selecting the
        // material's LightsNode. Those hooks can replace that node. Inspect
        // the lighting context actually built by the source, not the input
        // observed before construction or a later pending material graph.
        const contexts = [...builder.nodes].filter(node => Object.getPrototypeOf(node) === three.LightingContextNode.prototype &&
          node.node instanceof three.LightsNode);
        if (contexts.length === 1) {
          const selected = contexts[0].node;
          authored = selected === construction.lightsNode ? null : inspectAuthoredLightsNode(selected);
          lights = selected.getBuiltinLights().flatMap(input => input instanceof three.Light ? [input]
            : input.isAnalyticLightNode === true ? [input.light] : []).sort((a, b) => a.id - b.id);
          lightSignature(lights);
        }
      }
      if (construction) sharedBuilder = {key: sharedKey, builder, environmentNode, graphicsNode,
        authoredLights: authored, lights,
        preparedPrototype: materialPrototype(preparedMaterial), geometrySetup: construction.geometrySetup,
        materialProfile: construction.materialProfile, sourceClipping, references: 0};
      if (sharedBuilder) for (const node of builder.updateBeforeNodes)
        if (node instanceof three.ShadowNode) (sharedBuilder.shadowTargets ??= []).push({node, target: node.shadowMap});
    }
    const lightsNode = authored ?? builder.lightsNode;
    assertInstances(object, instanceSignature);
    assertBatch(object, batchSignature);
    assertSkinning(object, skinSignature);
    assertMorphs(object, morphSignature);
    if ((inspectThreeMRT(three, renderer, material)?.key ?? null) !== mrtKey)
      fail('CHANGED', 'Native MRT context changed during source graph construction');
    const currentPrepared = prepareMaterial(material, materialPrototype(preparedMaterial));
    if (fogSignature(fogInput ?? currentPrepared, context) !== fogKey) fail('CHANGED', 'Native scene fog changed during source graph construction');
    if (alphaHash !== null && (material.alphaHash === true) !== alphaHash)
      fail('CHANGED', 'Native alpha hashing changed during source graph construction');
    if (volumeSignature(currentPrepared) !== volumeKey)
      fail('CHANGED', 'Native volume graphs changed during source construction');
    if (sssSignature(currentPrepared) !== sssKey)
      fail('CHANGED', 'Native subsurface scattering graphs changed during source construction');
    if (geometrySignature(currentPrepared) !== geometryKey)
      fail('CHANGED', 'Native geometry graph changed during source construction');
    if (backdropSignature(currentPrepared) !== backdropKey)
      fail('CHANGED', 'Native backdrop graphs changed during source construction');
    if (inspectThreeNodeClipping(three, context, maxNodes, fail) !== clippingKey)
      fail('CHANGED', 'Native clipping layout changed during source graph construction');
    if (construction?.geometrySetup)
      lightKey = lightingSignature(currentPrepared, lights);
    else if (lightingSignature(currentPrepared, sourceLights(currentPrepared, context, forceSceneLights)) !== lightKey)
      fail('CHANGED', 'Native light selection or registration changed during source graph construction');
    // The shader and its internal arithmetic belong to the shared builder.
    // Only an already admitted plain uniform graph can narrow this walk.
    const inputs = !construction?.materialProfile && sharedBuilder?.noResourceAliases &&
      sharedBuilder.nodeCount === builder.nodes.size ? sharedBuilder.liveInputs : null;
    const inspectNodes = inputs ?? builder.nodes;
    const pmremNodes = inputs ? [] : [...builder.nodes].filter(node => node.constructor === three.PMREMNode);
    // A reused builder has not run setup again. Only preparePMREM may
    // acknowledge a newer version of a previously generated source.
    for (const node of pmremNodes) rememberPMREM(node);
    const pmremKey = pmremSignature(pmremNodes);
    if (builder.nodes.size > maxGeneratedNodes) fail('LIMIT', 'Generated native node graph exceeds its node budget');
    // Source builder states share their reference nodes, but each render object
    // allocates its own uniform buffers after the object references update.
    // Size a new skin palette from this object without retargeting shared nodes
    // or running callbacks early; equal bone counts may have different capacity.
    const skinUniforms = new Set();
    if (sharedBuilder && skinSignature) for (const node of builder.nodes) {
      if (Object.getPrototypeOf(node) === three.ReferenceNode.prototype &&
          node.property === 'skeleton.boneMatrices' && node.object === null &&
          node.uniformType === 'mat4' && node.count === object.skeleton.bones.length &&
          node.group === null && node.updateType === three.NodeUpdateType.OBJECT &&
          node.node?.groupNode === three.TSL.objectGroup && node.node.groupNode.shared !== true &&
          node.properties.length === 2 && node.properties[0] === 'skeleton' && node.properties[1] === 'boneMatrices' &&
          ['updateReference', 'getValueFromReference', 'updateValue', 'update'].every(name =>
            node[name] === three.ReferenceNode.prototype[name]) &&
          Object.getPrototypeOf(node.node) === three.BufferNode.prototype)
        skinUniforms.add(node.node);
    }
    const bindings = sharedBuilder ? cloneThreeNodeBuilderBindings(builder) : builder.getBindings();
    const boundTextures = new Set(bindings.flatMap(group => group.bindings)
      .filter(binding => binding.textureNode?.isTextureNode).map(binding => binding.textureNode.value));
    const analyticLightNodes = [...inspectNodes].filter(node => checkAnalyticLight(node, lights));
    // Keep authored LightsNodes local to their builder. Two graphs can supply
    // different analytic nodes for the same public light.
    const builtLightClasses = sharedBuilder?.builtLightClasses ?? (analyticLightNodes.length
      ? new Map(analyticLightNodes.map(node => [node.light, Object.getPrototypeOf(node).constructor])) : null);
    // setup() can clear an analytic light's shadowNode for a later unshadowed
    // draw while a culled receiver keeps this builder alive. Its shader still
    // uses the original graph. Revalidate those captured casters on each use.
    const shadowGraphs = sharedBuilder?.shadowGraphs ?? captureShadowGraphs(analyticLightNodes);
    if (scoped && sharedBuilder && !authored) rememberUniformLightColors(analyticLightNodes);
    // Explicit contributors and AO/GI hooks share the retained source context.
    // Their generated graphs still pass every ordinary node/resource check.
    const contextLightings = new Set(authoredLightings(authored));
    // AO/GI setup can replace the material's lights before the builder
    // selects them. Keep a context wrapper only for its own selected graph.
    const lightingRoot = authored && authored === authoredState?.lightsNode ? authoredState.root : lightsNode;
    for (const node of inspectNodes) if (Object.getPrototypeOf(node) === three.LightingContextNode.prototype && node.node === lightingRoot) {
      for (const lighting of node.materialLightings) {
        if (typeof builder.context.getAO === 'function' && Object.getPrototypeOf(lighting) === three.AONode.prototype &&
            lighting.aoNode === three.TSL.ambientOcclusion ||
            typeof builder.context.getGI === 'function' && Object.getPrototypeOf(lighting) === three.IrradianceNode.prototype)
          contextLightings.add(lighting);
      }
    }
    for (const node of inspectNodes) {
      if (!graphicsNode(node)) continue;
      checkNode(node, lightsNode, lights, environmentNode, boundTextures, preparedMaterial, contextLightings, shadowGraphs,
        sharedBuilder?.geometrySetup === true, builder);
      if (node instanceof three.BufferAttributeNode) inspectAttributeInput(node, object);
    }
    // Producer inspection above registers source-owned pipeline state created
    // during setup (including TRAA's view-offset owner).
    const acceptedRendererContext = rendererContextKeys('CHANGED');
    if (!construction?.materialProfile && acceptedRendererContext.signature !== rendererContextSignature)
      fail('CHANGED', 'Native lighting context changed during source graph construction');
    // Context construction hooks may update the root context themselves.
    // The source keeps this builder for the current draw and observes the
    // resulting identity/version on the next RenderObject comparison.
    rendererContextSignature = acceptedRendererContext.signature;
    rendererContextCache = acceptedRendererContext.cache;
    const acceptedPipelineContext = inspectThreePipelineContext(three, renderer, material, object, effects);
    if (construction?.geometrySetup) pipelineSignature = acceptedPipelineContext;
    else if (acceptedPipelineContext !== pipelineSignature)
      fail('CHANGED', 'Native material context changed during source graph construction');
    if (bindings.length > Math.min(maxBindGroups, renderer._device?.limits?.maxBindGroups ?? 4))
      fail('LIMIT', 'Native node graph exceeds its bind group budget');
    const preparedPrototype = materialPrototype(preparedMaterial);
    let uniformBytes = 0, uniformCount = 0, sampledLayers = null, sampledMapNodes = null, mapLoads = null;
    const alignment = renderer._device?.limits?.minUniformBufferOffsetAlignment ?? 256;
    if (!Number.isSafeInteger(alignment) || alignment < 1 || !Number.isInteger(Math.log2(alignment)))
      fail('LIMIT', 'Native uniform offsets require a valid device alignment');
    const sampledCounts = [0, 0], samplerCounts = [0, 0], storageCounts = [0, 0], storageTextureCounts = [0, 0], uniformCounts = [0, 0];
    let textureIndex = 0, hasStorageBuffer = false;
    // r186 binds the view at a fixed offset. A dynamic view changes blended
    // colors on Safari for authored opacity (backdrop_area) and full RGBA
    // output (tsl_vfx_tornado). Object offsets can still be dynamic.
    const fixedBlendView = materialDataProperty(preparedMaterial, 'transparent') === true &&
      (materialDataProperty(preparedMaterial, 'opacityNode') != null ||
       materialDataProperty(preparedMaterial, 'outputNode') != null);
    // Safari's temporal resolve diverges with a dynamic uniform binding even
    // at offset zero. Bind each draw's own packet range as the source does.
    const fixedReprojection = object instanceof three.QuadMesh && effects.reprojectsHistory(material);
    const groups = bindings.map((group, index) => {
      let byteLength = 0;
      const uniforms = [];
      const entries = group.bindings.map((binding, slot) => {
        const base = {binding: slot, visibility: binding.visibility};
        if (binding.isNodeUniformsGroup === true || binding.isNodeUniformBuffer === true) {
          const size = binding.isNodeUniformBuffer ? inspectUniformBuffer(binding.nodeUniform,
            skinUniforms.has(binding.nodeUniform) ? object.skeleton.boneMatrices : binding.nodeUniform.value) : binding.byteLength;
          if (binding.isNodeUniformsGroup && binding.uniforms.some(u => !TYPES.has(u.nodeUniform?.type)))
            fail('UNIFORM', 'Native node uniforms must be ordinary scalars, vectors or matrices');
          if (!Number.isSafeInteger(size) || size < 4 || size % 4 ||
              size > (renderer._device?.limits?.maxUniformBufferBindingSize ?? 65536))
            fail('LIMIT', 'Native node uniform buffer exceeds device binding limits');
          // The dynamic-offset limit is separate from the shader-stage limit.
          // Bind overflow members to the same per-draw packet at group creation.
          const hasDynamicOffset = !fixedReprojection && !(fixedBlendView && binding.groupNode === three.TSL.renderGroup) &&
            ++uniformCount <= (renderer._device?.limits?.maxDynamicUniformBuffersPerPipelineLayout ?? 8);
          for (let stage = 0; stage < 2; stage++) if (binding.visibility & (1 << stage))
            if (++uniformCounts[stage] > (renderer._device?.limits?.maxUniformBuffersPerShaderStage ?? 12))
              fail('LIMIT', 'Native node uniform bindings exceed per-stage device limits');
          const offset = Math.ceil(byteLength / alignment) * alignment;
          byteLength = offset + size;
          if (!Number.isSafeInteger(byteLength) || byteLength > maxUniformBytes - uniformBytes)
            fail('LIMIT', 'Native node draw exceeds its uniform byte budget');
          uniforms.push(Object.freeze({binding: slot, offset, byteLength: size}));
          return Object.freeze({...base, buffer: Object.freeze({type: 'uniform', hasDynamicOffset, minBindingSize: size})});
        }
        if (binding.isStorageBuffer && binding.nodeUniform?.isStorageBufferNode) {
          hasStorageBuffer = true;
          const minBindingSize = inspectStorage(binding.nodeUniform);
          const atomic = binding.nodeUniform.isAtomic === true;
          if (atomic && binding.visibility !== 2)
            fail('STORAGE', 'Source atomic storage is supported only in the fragment stage of native graphics');
          for (let stage = 0; stage < 2; stage++) if (binding.visibility & (1 << stage))
            if (++storageCounts[stage] > (renderer._device?.limits?.maxStorageBuffersPerShaderStage ?? 8))
              fail('LIMIT', 'Native node storage bindings exceed per-stage device limits');
          // Match r186 getNodeAccess and WebGPUBindingUtils: fragment atomics
          // are writable; ordinary graphics storage remains read-only.
          return Object.freeze({...base, buffer: Object.freeze({type: atomic ? 'storage' : 'read-only-storage', hasDynamicOffset: false, minBindingSize})});
        }
        if (binding.textureNode?.isStorageTextureNode && binding.isSampledTexture && binding.store) {
          const layout = storageTextureLayout(binding.textureNode, binding.textureNode.value, binding.mipLevel);
          if (binding.access !== 'readOnly' || (binding.visibility & ~3) !== 0)
            fail('TEXTURE', 'Native storage texture bindings require read-only vertex or fragment visibility');
          for (let stage = 0; stage < 2; stage++) if (binding.visibility & (1 << stage))
            if (++storageTextureCounts[stage] > (renderer._device?.limits?.maxStorageTexturesPerShaderStage ?? 4))
              fail('LIMIT', 'Native storage texture bindings exceed per-stage device limits');
          return Object.freeze({...base, storageTexture: Object.freeze({...layout})});
        }
        if (!binding.textureNode?.isTextureNode || binding.store || (!binding.isSampledTexture && !binding.isSampler))
          fail('BINDING', 'Native graphics groups require uniform blocks or ordinary sampled 2D, array, cube or 3D texture bindings');
        const textureLayout = inspectTexture(binding.textureNode.value);
        const sampled = binding.isSampledTexture === true, counts = sampled ? sampledCounts : samplerCounts;
        if (!sampled && (textureLayout.viewDimension === '3d' || textureLayout.viewDimension === '2d-array' &&
            (binding.textureNode.value.isDataArrayTexture || binding.textureNode.value.isCompressedArrayTexture)))
          (sampledLayers ??= new Set()).add(binding.textureNode.value);
        if (textureLayout.viewDimension === '2d' && textureLayout.sampleType === 'float') {
          const map = binding.textureNode.value;
          if (!map.isRenderTargetTexture && !map.isFramebufferTexture && !map.isStorageTexture && !map.isExternalTexture) {
            if (!sampled || plainMapPrototypes.includes(preparedPrototype) && map === inputMaterial.map && nearestSample(map))
              (sampledMapNodes ??= new Map()).set(binding.textureNode, map);
            else if (sharedBuilder?.materialProfile && nearestSample(map))
              (mapLoads ??= []).push(binding.textureNode);
          }
        }
        if (!sampled && integerTextureType(binding.textureNode.value))
          fail('BINDING', 'Native integer texel loads must not acquire a sampler binding');
        const limit = renderer._device?.limits?.[sampled ? 'maxSampledTexturesPerShaderStage' : 'maxSamplersPerShaderStage'] ?? 16;
        for (let stage = 0; stage < 2; stage++) if (binding.visibility & (1 << stage))
          if (++counts[stage] > limit) fail('LIMIT', 'Native node texture bindings exceed per-stage device limits');
        return Object.freeze(sampled ? {...base, texture: Object.freeze({...textureLayout})} :
          {...base, sampler: Object.freeze({type: comparison(binding.textureNode) ? 'comparison' :
            textureLayout.sampleType === 'float' ? 'filtering' : 'non-filtering'})});
      });
      // Indices address the flat readTextures packet, which omits buffers.
      // Only paired 2D samplers and views (plus uniforms) have a cache key
      // fully determined by these maps. Storage and unpaired reads do not.
      const resources = group.bindings.filter(item => item.isSampler || item.isSampledTexture);
      if (resources.length && resources.length + uniforms.length === group.bindings.length) {
        const samplers = resources.filter(item => !item.isSampledTexture);
        const views = new Set(resources.filter(item => item.isSampledTexture && !item.store).map(item => item.textureNode));
        if (samplers.length * 2 === resources.length && views.size === samplers.length &&
            samplers.every(item => sampledMapNodes?.has(item.textureNode) && views.delete(item.textureNode))) {
          const indices = Object.freeze(samplers.map(item => textureIndex + resources.indexOf(item)));
          for (const sampler of samplers) samplerGroups.set(sampler, indices);
        }
      }
      textureIndex += resources.length;
      uniformBytes += byteLength;
      const sharedUniforms = uniforms.length > 0 && uniforms.every(member =>
        group.bindings[member.binding].groupNode.shared === true);
      return Object.freeze({index, name: group.name, byteLength, sharedUniforms,
        uniforms: Object.freeze(uniforms), entries: Object.freeze(entries)});
    });
    if (uniformBytes > maxUniformBytes) fail('LIMIT', 'Native node draw exceeds its uniform byte budget');
    const {attributes, generated, named} = geometryMetadata(builder, object.geometry, object, construction?.namedGeometry === true);
    const vertex = builder.vertexShader, fragment = builder.fragmentShader;
    const shared = shaderPairs.get(vertex)?.get(fragment);
    const shaders = shared ?? {vertex, fragment, bytes: 2 * (vertex.length + fragment.length), references: 0};
    // A replacement can reclaim a pair only when no other live program uses
    // it. A failed build must leave both the prior descriptor and budget live.
    const reclaim = previous?.shaders.references === 1 && previous.shaders !== shaders ? previous.shaders.bytes : 0;
    if (!shared && shaders.bytes > maxShaderBytes - shaderBytes + reclaim)
      fail('LIMIT', 'Native node shader byte budget exceeded');
    builder.vertexShader = shaders.vertex; builder.fragmentShader = shaders.fragment;
    const outputStruct = builder.structs.fragment.find(struct => struct.output === true);
    // r186 can use the same output struct for a history pair and a single
    // resolve target. Keep the complete WGSL. Only bound locations need
    // pipeline color states, including for a public null output target.
    const colorTypes = outputStruct ? outputStruct.members.map(member => member.type)
      : [builder.getOutputType?.() ?? 'vec4'];
    if (colorTypes.length > (renderer._device?.limits?.maxColorAttachments ?? 8))
      fail('MRT', 'Native fragment outputs exceed the device color attachment limit');
    const attachments = context.colorAttachmentCount ?? renderer.getRenderTarget?.()?.textures.length ?? 1;
    if (!Number.isSafeInteger(attachments) || attachments < 1)
      fail('MRT', 'Native fragment outputs require a color attachment');
    const colorCount = Math.min(colorTypes.length, attachments);
    colorTypes.length = colorCount;
    Object.freeze(colorTypes);
    let cameraIndex = null;
    if (context.camera?.isArrayCamera && context.camera.cameras.length) {
      const index = groups.findIndex(group => group.name === 'cameraIndex');
      if (index !== -1) {
        const group = groups[index], binding = bindings[index].bindings[0], uniform = binding?.uniforms?.[0];
        // The source backend replaces this dedicated group with one uint index
        // per child. Preserve its layout without changing the public TSL node.
        if (group.entries.length !== 1 || group.uniforms.length !== 1 || binding.uniforms.length !== 1 ||
            uniform.nodeUniform.type !== 'uint' || uniform.nodeUniform.node.name !== 'u_cameraIndex')
          fail('CAMERA', 'Native ArrayCamera requires the source camera-index uniform group');
        cameraIndex = Object.freeze({group: index, offset: group.uniforms[0].offset + uniform.offset * 4});
      }
    }
    const descriptor = Object.freeze({nodeProgram: true, key: `native-node-${++serial}`,
      vertex: shaders.vertex, fragment: shaders.fragment, colorCount, colorTypes,
      // Authored node inputs always force FULL before r186 consults geometry.
      observesObject: builder.observer?.hasNode === false,
      // An application observer can retain or modify its render context.
      builtinObserver: builder.observer?.hasNode === false &&
        materialDataProperty(builder.material, 'setupObserver') === three.NodeMaterial.prototype.setupObserver &&
        Object.getPrototypeOf(builder.observer) === three.NodeMaterialObserver?.prototype &&
        !Object.hasOwn(builder.observer, 'needsRefresh'),
      ...(pmremNodes.length ? {usesPMREM: true} : {}),
      cameraIndex,
      ...primitiveLayout(object, primitiveMaterial),
      attributes: Object.freeze(attributes), attributesKey: JSON.stringify(attributes), groups: Object.freeze(groups), uniformBytes,
      ...(instances ? {instanceCapacity: instances.capacity} : {})});
    // Node.build() deduplicates unsized storage by attribute before addNode().
    // Walk the original child edges too, including graphs created inside Fn,
    // so changing one alias cannot silently keep the old shared binding.
    // A shared source builder retains its compiled binding layout. After a
    // full walk proved an ordinary builder has no resource aliases, there is
    // nothing to resolve again for another mesh with only scalar/vector/matrix
    // groups. Keep checking the actual bindings and live inputs on every use.
    const uniformGroupsOnly = sharedBuilder && !sharedBuilder.materialProfile && !construction.materialProfile &&
      !generated.length && bindings.every(group => group.bindings.every(binding =>
        binding.isNodeUniformsGroup === true && !binding.isNodeUniformBuffer));
    const graphNodes = uniformGroupsOnly && sharedBuilder.noResourceAliases
      ? new Set() : new Set([...builder.nodes].filter(graphicsNode));
    for (const node of graphNodes) {
      if (graphNodes.size > maxGeneratedNodes) fail('LIMIT', 'Generated native node graph exceeds its node budget');
      if (node.isComputeNode || typeof node.getChildren !== 'function') continue;
      for (const child of node.getChildren()) {
        if (graphNodes.has(child) || !graphicsNode(child)) continue;
        // r186 generates many temporary variables per punctual light. A plain
        // VarNode outside the builder set owns no binding. Follow its inputs
        // directly, keeping nested variables and cycles on the normal worklist.
        if (child.constructor === three.VarNode && child.getChildren === three.Node.prototype.getChildren) {
          for (const input of child.getChildren()) if (graphicsNode(input)) graphNodes.add(input);
        } else graphNodes.add(child);
      }
    }
    // Include TextureNodes omitted by source UUID binding deduplication. Source
    // MaterialNode caches its references across materials, so read their live
    // source properties for cache/preflight checks without running node updates.
    // This also detects a map that stops sharing an authored texture binding.
    const textureReferences = new Map();
    for (const node of graphNodes) if (node.constructor === three.MaterialReferenceNode && node.node?.isTextureNode &&
        node.updateReference === three.MaterialReferenceNode.prototype.updateReference)
      textureReferences.set(node.node.getBase(), {material: node.material ?? material, properties: node.properties.slice()});
    const textureNodes = [...graphNodes].filter(node => node.isTextureNode && boundTextures.has(node.value));
    // Resolve deduplicated aliases now. Compatible replacements keep the same
    // node and binding even when a later draw supplies a different texture.
    const layeredSamplers = sampledLayers && new Set(textureNodes.filter(node => sampledLayers.has(node.value)));
    // sharedConstruction already excluded authored nodes and textures for
    // the ordinary uniform-only builder. Other draws need their exact
    // setup slots, including when we converted a classic material.
    const plainBuilder = sharedBuilder && !sharedBuilder.materialProfile;
    const ordinarySelection = scoped && !extension && !renderer._currentSourceMaterial &&
      (plainMapPrototypes.includes(preparedPrototype) || ordinaryPBRNode(preparedPrototype)) &&
      (plainBuilder || !hasThreeCustomProgramCacheKey(three, material) && material.contextNode == null &&
        !GRAPH_SLOTS.some(key => material[key] != null));
    const selectedMaps = ordinarySelection || sharedBuilder?.materialProfile && !extension && sampledBuiltin(material, context);
    // Only references in the constructed graph update UVs. An unused slot
    // can even alias a sampled image, so texture identity is insufficient.
    const referencedMaps = ordinarySelection && textureReferences.size ? new Set() : null;
    if (referencedMaps) for (const ref of textureReferences.values()) {
      if (ref.material === material && ref.properties.length === 1) referencedMaps.add(ref.properties[0]);
    }
    const mapMaterial = sourceKey?.keyInputs ? inputMaterial : selectedMaps ? setupMaterial : material;
    const maps = !plainBuilder && (selectedMaps || sharedBuilder?.materialProfile) &&
      [...MATERIAL_MAPS].filter(key => (!ordinarySelection || referencedMaps?.has(key)) &&
        mapMaterial[key]?.isTexture);
    // A sampled draw can enter the native owner with a fixed program
    // that predates its map. r186 keeps that slot selection and the UVs from
    // setup until the builder key changes. Still validate live sample types,
    // formats, aliases and every separately authored node.
    const mapChannels = !selectedMaps ? null : maps?.length
      ? new Map(maps.map(key => {
        const texture = mapMaterial[key];
        const channel = texture.channel, format = texture.format;
        return [key, materialImage(texture, format) ? {channel, format, nearest: nearestSample(texture)} : {channel}];
      })) : emptyMapChannels;
    // MaterialReferenceNode is the owner of live getter reads. Validate the
    // selected image after its update, never by replaying the public getter.
    let observedMaps = false;
    if (sourceKey?.keyInputs && mapChannels?.size) for (const [node, ref] of textureReferences) {
      const [name] = ref.properties;
      if (ref.material === material && ref.properties.length === 1 && sourceKey.keyInputs.has(name) && mapChannels.has(name)) {
        ref.observed = observedMaps = true;
        mapChannels.get(name).observed = node;
      }
    }
    const nodeChannels = mapChannels?.size ? textureNodes.map(node => {
      const ref = textureReferences.get(node.getBase());
      if (ref?.material === material && ref.properties.length === 1) return mapChannels.get(ref.properties[0]);
    }) : null;
    const mapSlots = sharedBuilder?.materialProfile && maps?.length > 1
      ? new Map(maps.map(key => [key, mapMaterial[key].uuid])) : null;
    // Only direct material references inherit the builder's UUID partition.
    // Authored nodes and non-shared programs still validate their live aliases.
    const bindingKeys = mapSlots && textureNodes.map(node => {
      const ref = textureReferences.get(node.getBase());
      if (ref?.material === material && ref.properties.length === 1) return mapSlots.get(ref.properties[0]);
    });
    const signature = textureSignature(textureNodes, textureReferences, null, null, layeredSamplers, bindingKeys, nodeChannels);
    // Cube mappings only choose generated UV arithmetic. A shared source
    // builder retains that arithmetic until its actual cache key changes;
    // compatible texture bindings and uniform values continue to update.
    const textureMappings = sharedBuilder && basicEnvironmentMaterial(preparedMaterial)
      ? new Map(textureNodes.filter(node => textureValue(node, textureReferences)?.isCubeTexture === true)
        .map(node => [node, textureValue(node, textureReferences).mapping])) : null;
    const textureFiltering = new WeakMap();
    for (const texture of [...textureNodes.map(node => textureValue(node, textureReferences)),
      ...[...MATERIAL_MAPS].map(key => (sourceKey?.keyInputs ? inputMaterial : material)[key])]) if (texture?.isTexture === true)
      textureFiltering.set(texture, nearestSample(texture));
    const storageNodes = [...graphNodes].filter(node => node.isStorageBufferNode);
    const storageKey = storageSignature(storageNodes);
    const uniformNodes = [...graphNodes].filter(nativeUniformBuffer), uniformKey = uniformSignature(uniformNodes, builder, object, skinUniforms);
    const attributeNodes = [...graphNodes].filter(node => node instanceof three.BufferAttributeNode && node.attribute);
    const attributeKey = attributeSignature(attributeNodes, object);
    // Instance.js caches derived color/interleaved attributes by the original
    // attribute identity. Refuse stale cached arrays even if another renderer
    // constructed the source nodes before this preparation owner saw them.
    for (const attribute of instances?.cpu ?? []) {
      if (!uniformNodes.some(node => node.value === attribute.array) &&
          !generated.some(({attribute: value}) => (value.isInterleavedBufferAttribute ? value.data.array : value.array) === attribute.array))
        fail('CHANGED', 'Source instance construction retained a different CPU array; replace the instance attribute');
    }
    if (generated.length) generatedAttributes.register(descriptor, object.geometry, generated);
    if (descriptor.wireframe) wireframes.register(descriptor, object.geometry,
      generated.length ? generatedAttributes.geometry(descriptor) : object.geometry);
    for (const attribute of instances?.cpu ?? []) instanceArrays.set(attribute, attribute.array);
    // setupLightsNode copies the list while building. Keep the selected
    // references, not copies of the lights: FRAME updates still read each
    // original light's color, intensity and transform.
    const selectedLighting = scoped && sceneKey !== undefined && !sharedBuilder && authored &&
      authored === authoredState?.root && litInputs(three, preparedPrototype)
      ? {...authoredState, key: authored.getCacheKey(), inputs: authored.getBuiltinLights().slice()} : null;
    if (selectedLighting) (lightingMaterials ??= new WeakSet()).add(material);
    const plainLitGraph = ordinarySelection && !!sharedBuilder && mapChannels === emptyMapChannels &&
      !environment && !pmremNodes.length && !builder.observer.hasNode && !!litInputs(three, Object.getPrototypeOf(material)) &&
      (preparedPrototype !== three.MeshPhysicalNodeMaterial.prototype || materialDataProperty(material, '_transmission') === 0);
    nodeStates.set(descriptor, {owner: api, descriptor, builder, bindings, material, colorNode, object, lights, lightSignature: lightKey,
      selectedLighting,
      analyticLightNodes, builtLightClasses, shadowGraphs,
      unshadowedLights: !!sharedBuilder && !sharedBuilder.shadowTargets && !selectedLighting &&
        !shadowGraphs.roots.size && !shadowGraphs.replacements.size &&
        lights.every(light => uniformLightColors.has(light) && builtLightClasses?.has(light)),
      // A named attribute can acquire a generated stream after updateBefore.
      // Only fixed layouts can establish the absence of extra draw inputs.
      sourceGeometryAndUniforms: !construction?.namedGeometry && !generated.length && !descriptor.wireframe &&
        !textureIndex && !textureNodes.length && !hasStorageBuffer && !storageNodes.length,
      sampledBindings: textureIndex, hasStorageBuffer, sceneKey, lightingEnabled: context.lightingEnabled,
      sharedBuilder, sharedDynamic: construction?.dynamic, sharedClippingKey: construction?.clippingKey,
      plainLitGraph, preparedPrototype,
      // Only re-recording can add object inputs to a bundle's node graph.
      hasObjectInputs: instanceSignature !== null || batchSignature !== null ||
        skinSignature !== null || morphSignature !== null,
      topologyChanged: previousState?.plainLitGraph && previous.sharedBuilder === sharedBuilder &&
        previous.descriptor.wireframe !== descriptor.wireframe,
      environment, materialEnvironment: materialEnvironment(preparedMaterial, environment), environmentGraph: environmentGraphKey(preparedMaterial, context),
      basicEnvironmentSignature: basicEnvironmentSignature(preparedMaterial, environment),
      transmissionSignature: transmissionSignature(preparedMaterial),
      spriteSignature: spriteSignature(preparedMaterial, object),
      wideLineSignature: wideLineSignature(preparedMaterial),
      volumeSignature: volumeKey,
      sssSignature: sssKey, geometrySignature: geometryKey, backdropSignature: backdropKey,
      instanceSignature, batchSignature, skinSignature, morphSignature, morphConstructionKey: morphKey, pipelineSignature, rendererContextSignature, rendererContextCache,
      fogSignature: fogKey, mrtSignature: mrtKey,
      clippingSignature: clippingKey, alphaHash, alphaToCoverage: material.alphaToCoverage, wideLineCoverage: wideLineCoverage(material),
      clippingSamples: material.alphaToCoverage && renderer.currentSamples > 1, pmremNodes, pmremSignature: pmremKey,
      integerTextures: textureNodes.some(node => integerTextureType(node.value)),
      storageTextures: textureNodes.some(node => node.isStorageTextureNode),
      textureNodes, textureReferences, textureFiltering, textureMappings, layeredSamplers, materialVersion: material.version,
      sourceMaterialKey: constructionMaterialKey, numericAlphaTest,
      sourceGeometryLayout: constructionGeometryLayout, sourceNamedAttributes: constructionGeometryLayout === null ? null : named,
      materialSide: preparedMaterial.side, sidePass: context.sidePass === true,
      perspective: context.camera?.isPerspectiveCamera === true,
      textureSignature: signature, materialMapSignature: materialMapSignature(material, null, null, mapChannels),
      mapSlots, bindingKeys, mapChannels, nodeChannels, observedMaps,
      storageNodes, storageSignature: storageKey, uniformNodes, skinUniforms, uniformSignature: uniformKey,
      attributeNodes, attributeSignature: attributeKey, geometry: object.geometry, generated: generated.length > 0,
      attributeOwner: descriptor, namedAttributes: construction?.namedGeometry ? named : null,
      sourceGeometry: previousState?.sourceGeometry ?? object.geometry,
      namedSelectionPending: construction?.namedGeometry === true, namedGeometryDisposed: false,
      sharedAttributes: sharedAttributeOwners(generated)});
    // Source geometry constructors may add named storage attributes. Adopt
    // their accepted layout now, including the canonical vec3 padding above,
    // instead of rebuilding that constructor and repeating onInit next frame.
    if (geometryKey !== null) key = keyOf(preparedMaterial, object, context, lights, environment,
      instanceSignature, skinSignature, morphSignature, fogKey, clippingKey);
    // Nearest loads have no sampler and a shared builder can still hold
    // another mesh's image. Resolve only the direct slots selected above.
    if (ordinarySelection && mapLoads) for (const node of mapLoads) {
      const ref = textureReferences.get(node.getBase());
      if (ref?.material !== material || ref.properties.length !== 1) continue;
      const key = ref.properties[0];
      if (mapChannels.get(key)?.nearest) (sampledMapNodes ??= new Map()).set(node, mapMaterial[key]);
    }
    // MaterialColor and other built-in nodes read a live material property.
    // Track only direct references known to feed a sampled 2D binding.
    let sampledSlots = null;
    if (sampledMapNodes && textureReferences.size) for (const node of sampledMapNodes.keys()) {
      const reference = textureReferences.get(node.getBase());
      if (reference?.material === material && reference.properties.length === 1 && MATERIAL_MAPS.has(reference.properties[0]))
        (sampledSlots ??= new Map()).set(reference.properties[0], node);
    }
    const entry = {key, passId, descriptor, builder, sharedBuilder, material, selectedLighting, sourceMaterial: renderer._currentSourceMaterial ?? null,
      object, geometry: object.geometry, shaders, pmremNodes, pmremSignature: pmremKey,
      textureNodes, textureReferences, textureSignature: signature, layeredSamplers, sampledMapNodes, sampledSlots,
      selectedMaps: ordinarySelection ? mapChannels : null, observedMaps, accessorInputs: !!sourceKey?.keyInputs, plainLitGraph,
      storageNodes, storageSignature: storageKey, uniformNodes, skinUniforms, uniformSignature: uniformKey,
      attributeNodes, attributeSignature: attributeKey};
    entry.onDispose = event => retire(entry, event);
    if (construction?.namedGeometry) {
      const state = nodeStates.get(descriptor);
      entry.sourceGeometry = state.sourceGeometry;
      entry.onGeometryDispose = () => { state.namedSelectionPending = true; state.namedGeometryDisposed = true; };
      entry.sourceGeometry.addEventListener('dispose', entry.onGeometryDispose);
    }
    // Source shared UniformArray bindings survive graph reconstruction, notably
    // an ArrayCamera view-count change. A newly validated layout owns a fresh
    // allocation; accepted older draws already retain their immutable packets.
    for (const group of groups) for (const member of group.uniforms) {
      const binding = bindings[group.index].bindings[member.binding], history = uniformBuffers.get(binding);
      if (history && history.bytes.byteLength !== member.byteLength) uniformBuffers.delete(binding);
    }
    // Acquire before retiring to preserve an unchanged pair's cache identity.
    retainShaders(shaders);
    if (groupOwner) {
      entry.groupOwner = groupOwner;
      if (!groupOwner.uses++) groupContext.groups.set(material, groupOwner);
    }
    if (sharedBuilder) {
      sharedBuilder.builtLightClasses = builtLightClasses;
      sharedBuilder.shadowGraphs = shadowGraphs;
      sharedBuilder.noResourceAliases = uniformGroupsOnly && !textureReferences.size && !textureNodes.length &&
        !storageNodes.length && !uniformNodes.length && !attributeNodes.length;
      if (!inputs && sharedBuilder.noResourceAliases && !pmremNodes.length && plainLitPrototypes.includes(preparedPrototype)) {
        // Preserve source order for all update phases and light admission.
        // Bindings, vertex inputs and uniform packets remain per mesh.
        const updates = new Set([...builder.updateBeforeNodes, ...builder.updateNodes, ...builder.updateAfterNodes]);
        sharedBuilder.liveInputs = [...builder.nodes].filter(node => updates.has(node) ||
          node.isUniformNode || node.isReferenceNode || node.isLightingNode || node.isLightsNode ||
          node.isLightingContextNode || node.light?.isLight);
        sharedBuilder.nodeCount = builder.nodes.size;
      }
      sharedBuilder.references++;
      sharedBuilders.set(sharedBuilder.key, sharedBuilder);
    }
    // Only a successful program transition retires the initial fixed draw.
    // Reuse the admitted key without evaluating application node getters again.
    const fixed = fixedPasses?.get(chain);
    if (fixed && (construction ? construction.key !== fixed.key : fixed.version !== material.version)) fixed.dispose();
    else if (fixed && fixed.observedGeometry === object.geometry) {
      const state = nodeStates.get(descriptor);
      state.observedFixed = true;
      state.pipelineVersion = fixed.pipelineVersion;
      state.topologyChanged = descriptor.wireframe;
      // Preserve the previous world matrix and material generation across
      // the handoff. Initializing from this frame would replay getters.
      state.fixedObservation = fixed.program.observer.renderObjects.get(fixed.renderObject);
    }
    if (previous && sharedBuilder && previous.sharedBuilder === sharedBuilder && previous.geometry === object.geometry) {
      // Descriptor refresh alone keeps the original RenderObject alive.
      nodeStates.get(descriptor).inputOwner = previousState.inputOwner;
      previousState.inputOwner = null;
    }
    // Admission checks the whole scene before callbacks. Keep the public
    // resources of a replaced RenderObject until its own turn to update.
    if (previousState?.selection && groupOwner) {
      nodeStates.get(descriptor).selection = previousState.selection;
      previousState.selection = null;
    }
    if (previous) retire(previous);
    const next = byMaterial ?? new Map(), nextPasses = passes ?? new Map();
    nextPasses.set(passId, entry); next.set(material, nextPasses); cache.set(object, next);
    entries.add(entry);
    registerNodePipelineSource(descriptor);
    if (extension) {
      materialExtensions.add(material);
      // Native subclasses inherit their family's type. They must not turn an
      // ordinary same-family output material into a registered conversion.
      const type = material instanceof three.NodeMaterial ? undefined : threeNativeMaterialExtensionKey(three, material);
      if (type !== undefined) extensionMaterialTypes.add(type);
    }
    material.addEventListener('dispose', entry.onDispose);
    // RenderObject also belongs to the material replaced by an override.
    // Releasing that source must release a shadow's selected generated inputs,
    // even when the shared override's own version and shader layout did not move.
    if (entry.sourceMaterial !== material) entry.sourceMaterial?.addEventListener('dispose', entry.onDispose);
    // Active source RenderObjects retain their bindings across geometry
    // disposal. A standalone unshared preparation has only its geometry owner.
    if (morphSignature === null && !sharedBuilder && !groupOwner) object.geometry.addEventListener('dispose', entry.onDispose);
    if (sharedBuilder || groupOwner) object.addEventListener('dispose', entry.onDispose);
    return descriptor;
  }
  function stateOf(descriptor) {
    live(); const state = nodeStates.get(descriptor);
    if (state?.owner !== api) fail('SOURCE', 'Native node descriptor belongs to another preparation owner');
    return state;
  }
  // Render bundles retain source render objects independently of the next
  // projection. In particular, static is a refresh policy, not a replacement
  // for versioned bundle structure. Use the pinned builder's actual observer.
  function bundleRecord(state, context) {
    if (context.bundleToken === undefined) {
      // The source observer does not count scene.fogNode as an authored
      // material slot. Ordinary materials therefore keep their object-group
      // fog uniforms and resource bindings on SHARED refresh, even though the
      // fog callbacks still run. The same observer controls ordinary indirect
      // geometry: changing only its argument attribute does not force uploads.
      if (context.fogRenderContext === undefined || state.builder.observer.hasNode) return null;
      const records = state.fogRecords ??= new Map(), key = context.fogRenderContext;
      let record = records.get(key);
      if (!record) {
        const renderObject = {object: context.object ?? state.object, geometry: state.geometry, material: state.material,
          scene: context.scene ?? state.builder.scene, camera: context.camera ?? state.builder.camera,
          context: context.renderContext ?? {}, bundle: null,
          lightsNode: state.builder.lightsNode ?? {getBuiltinLights: () => []}};
        record = {renderObject, packet: null, refreshType: three.RenderObjectRefreshType.FULL, fog: true, resources: null};
        if (state.fixedObservation) {
          state.builder.observer.renderObjects.set(renderObject, state.fixedObservation);
          state.fixedObservation = null;
        } else if (state.observedFixed) state.builder.observer.firstInitialization(renderObject);
        records.set(key, record);
      }
      record.renderObject.camera = context.camera ?? state.builder.camera;
      record.renderObject.context = context.renderContext ?? record.renderObject.context;
      return record;
    }
    const token = context.bundleToken;
    if ((typeof token !== 'object' && typeof token !== 'function') || token === null ||
        context.bundle?.isBundleGroup !== true)
      fail('SOURCE', 'Native bundle refresh requires a stable render-object token and source BundleGroup');
    const records = state.bundleRecords ??= new WeakMap();
    let record = records.get(token);
    if (!record) {
      const renderObject = {object: context.object ?? state.object, geometry: state.geometry, material: state.material,
        scene: context.scene ?? state.builder.scene, camera: context.camera ?? state.builder.camera,
        context: context.renderContext ?? {}, bundle: context.bundle,
        lightsNode: state.builder.lightsNode ?? {getBuiltinLights: () => []}};
      record = {renderObject, packet: null, refreshType: three.RenderObjectRefreshType.FULL};
      records.set(token, record);
    }
    if (record.renderObject.bundle !== context.bundle)
      fail('SOURCE', 'A native bundle render-object token cannot change its group');
    return record;
  }
  function refresh(descriptor, context = {}) {
    const state = stateOf(descriptor), record = bundleRecord(state, context);
    if (!record) return three.RenderObjectRefreshType.FULL;
    // r186 reuses the render context but updates its dimensions. Our capture
    // instead owns a fresh view on each call. Transmission observes resizes
    // even when the bundle's attachment formats and version stay unchanged.
    if (!record.fog) record.renderObject.context = context.renderContext ?? record.renderObject.context;
    return withFrame(state, context, () => {
      const kind = state.builder.observer.needsRefresh(record.renderObject, frame);
      // A fixed-to-native handoff has source history but no native packet yet.
      if (context.livePrimitive) context.primitiveRefresh = kind;
      return record.refreshType = state.observedFixed && !record.packet ? three.RenderObjectRefreshType.FULL : kind;
    });
  }
  function bundleRefresh(record, context) {
    const kind = context.refreshType ?? record?.refreshType ?? three.RenderObjectRefreshType.FULL;
    if (kind !== three.RenderObjectRefreshType.NONE && kind !== three.RenderObjectRefreshType.SHARED &&
        kind !== three.RenderObjectRefreshType.FULL ||
        !record && kind !== three.RenderObjectRefreshType.FULL ||
        record && !record.packet && kind !== three.RenderObjectRefreshType.FULL)
      fail('SOURCE', 'Native bundle refresh requires a previous full capture');
    return kind;
  }
  function releaseBundleGeometry(record) {
    record.ownedBundleGeometry?.release?.();
    if (record.ownedIndirect) record.ownedIndirect.owner.release(record.ownedIndirect.lease);
    record.ownedIndirect = null;
    record.ownedBundleGeometry = null;
    record.leaseSet?.delete(record); bundleGeometryRecords.delete(record);
  }
  function releaseFogResources(record) {
    if (record.resources) {
      for (const binding of record.resources.textures) record.resources.textureOwner.release(binding.lease);
      for (const binding of record.resources.storage) record.resources.storageOwner.release(binding.lease);
      for (const lease of record.resources.vertexStorage ?? []) record.resources.storageOwner.release(lease);
      if (record.resources.indirect) record.resources.storageOwner.release(record.resources.indirect.lease);
    }
    record.resources = null; fogResourceRecords.delete(record);
  }
  function retainFogResources(descriptor, context, resources) {
    const record = bundleRecord(stateOf(descriptor), context);
    if (!record?.fog) return;
    const retained = [];
    try {
      for (const binding of resources.textures) {
        resources.textureOwner.retain(binding.lease);
        retained.push(() => resources.textureOwner.release(binding.lease));
      }
      for (const binding of resources.storage) {
        resources.storageOwner.retain(binding.lease);
        retained.push(() => resources.storageOwner.release(binding.lease));
      }
      for (const lease of resources.vertexStorage ?? []) {
        resources.storageOwner.retain(lease);
        retained.push(() => resources.storageOwner.release(lease));
      }
      if (resources.indirect) {
        resources.storageOwner.retain(resources.indirect.lease);
        retained.push(() => resources.storageOwner.release(resources.indirect.lease));
      }
    } catch (error) {
      for (const release of retained.reverse()) release();
      throw error;
    }
    releaseFogResources(record);
    record.resources = resources; fogResourceRecords.add(record);
  }
  function storeBundlePacket(state, record, packet, privatePacket) {
    const previous = record.ownedBundleGeometry, previousIndirect = record.ownedIndirect;
    // Source observer packets can survive a bundle re-recording. Keep their
    // geometry-time argument lease independently of each submitted draw lease.
    if (packet.indirect) packet.indirect.owner.retain(packet.indirect.lease);
    record.packet = packet; record.ownedBundleGeometry = packet.bundleGeometry ?? null;
    record.privateUniforms = privatePacket;
    record.privateGeometry = privatePacket;
    record.ownedIndirect = packet.indirect;
    if (typeof record.ownedBundleGeometry?.release === 'function' || record.ownedIndirect) {
      record.leaseSet = state.bundleLeases ??= new Set();
      record.leaseSet.add(record); bundleGeometryRecords.add(record);
    } else {
      record.leaseSet?.delete(record); bundleGeometryRecords.delete(record);
    }
    if (previous !== record.ownedBundleGeometry) previous?.release?.();
    if (previousIndirect) previousIndirect.owner.release(previousIndirect.lease);
  }
  function withFrame(state, context, run) {
    // A draw enters this scope for the observer and each node phase. Keep
    // snapshots local to the call so nested renders cannot overwrite them.
    const {renderer: previousRenderer, scene, camera, object, material, compute, frameId, renderId, time, deltaTime} = frame;
    const nextObject = context.object ?? state.object, nextMaterial = context.material ?? state.material;
    const nextCamera = context.camera ?? null, nextScene = context.scene ?? null;
    const nextRenderId = context.renderId ?? renderer.info.calls;
    try {
      frame.renderer = renderer;
      frame.object = nextObject;
      frame.material = nextMaterial;
      frame.camera = nextCamera;
      frame.scene = nextScene;
      frame.compute = null;
      frame.renderId = nextRenderId;
      if (context.frameId !== undefined) frame.frameId = context.frameId;
      if (context.time !== undefined) frame.time = context.time;
      if (context.deltaTime !== undefined) frame.deltaTime = context.deltaTime;
      return run();
    } finally {
      frame.renderer = previousRenderer;
      frame.scene = scene;
      frame.camera = camera;
      frame.object = object;
      frame.material = material;
      frame.compute = compute;
      frame.frameId = frameId;
      frame.renderId = renderId;
      frame.time = time;
      frame.deltaTime = deltaTime;
    }
  }
  // The PMREM inputs a full check accepted during this render: identity,
  // version, mapping and orientation flags, and the generator's target size.
  // Within a render, an unchanged entry needs no second source inspection.
  const pmremInputs = new WeakMap();
  const pmremInputKey = (nodes, renderId) => {
    const key = [renderId];
    for (const node of nodes) {
      const value = node.value, target = node._generator?._pingPongRenderTarget ?? null;
      key.push(value, value?.version, value?.mapping, value?.isRenderTargetTexture === true, value?.isPMREMTexture === true,
        target, target?.width, target?.height);
    }
    return key;
  };
  function checkPMREM(state, versions = true) {
    if (!state.pmremNodes.length) {
      if (versions && !state.sharedBuilder) assertEnvironmentVersion(state.environment);
      return;
    }
    const key = pmremInputKey(state.pmremNodes, frame.renderId), accepted = pmremInputs.get(state);
    if (!accepted || accepted.length !== key.length || key.some((value, i) => !Object.is(value, accepted[i]))) {
      if (pmremSignature(state.pmremNodes) !== state.pmremSignature)
        fail('CHANGED', 'Native PMREM input identity or sampling orientation changed; compile the graph again');
      pmremInputs.set(state, key);
    }
    if (versions) {
      if (!state.sharedBuilder) assertEnvironmentVersion(state.environment);
      for (const node of state.pmremNodes) assertEnvironmentVersion(node.value);
    }
  }
  function preparePMREM(descriptors, context = {}, canRefresh = false) {
    const states = descriptors.map(stateOf), stale = new Set();
    for (const state of states) {
      checkPMREM(state, false);
      for (const node of state.pmremNodes) if (staleEnvironment(node.value)) stale.add(node.value);
    }
    if (!stale.size) return;
    if (!canRefresh)
      fail('ENVIRONMENT_REFRESH', 'In-place PMREM regeneration cannot precede fixed scene draws without a native background prefix');
    const first = states[0], prefix = [];
    for (const node of first.builder.updateBeforeNodes) {
      // Moving an application callback ahead of an earlier draw would change
      // its visible source pixels and effects. Only the exact source prefix
      // can run here; all remaining before/current/after updates stay in place.
      if (node.constructor !== three.PMREMNode || Object.getPrototypeOf(node) !== three.PMREMNode.prototype ||
          node.updateBefore !== three.PMREMNode.prototype.updateBefore ||
          node.updateFromTexture !== three.PMREMNode.prototype.updateFromTexture ||
          node.getUpdateBeforeType !== three.Node.prototype.getUpdateBeforeType ||
          node.updateReference !== three.Node.prototype.updateReference || node.updateBeforeType !== 'render') break;
      prefix.push(node);
    }
    const covered = new Set(prefix.map(node => node.value));
    if ([...stale].some(texture => !covered.has(texture)))
      fail('ENVIRONMENT_REFRESH', 'In-place PMREM regeneration requires the consuming draw to begin with its source PMREM updates');
    // Reject an earlier reader before the source generator changes the
    // renderer's active target, viewport, or clear state.
    try {
      for (const texture of stale) assertThreeNativeTextureWrite(renderer, environmentAtlases.get(texture).atlas);
    } catch (cause) {
      if (cause?.code !== 'THREE_NODE_PROGRAM_SHADOW') throw cause;
      throw new ThreeNodeProgramError('ENVIRONMENT_REFRESH',
        'In-place PMREM regeneration would overwrite an atlas sampled by earlier native, background or fixed scene draws', {cause});
    }
    // These child filter renders enter the existing FIFO after earlier accepted
    // frames and before this frame. Their leases are never part of the outer
    // draw transaction, so a later authored callback refusal cannot undo them.
    withFrame(first, context, () => {
      for (const node of prefix) {
        frame.updateBeforeNode(node);
        const cached = environmentAtlases.get(node.value);
        if (cached) {
          if (node._pmrem?.renderTarget?.pmremVersion !== node.value.pmremVersion)
            fail('ENVIRONMENT_REFRESH', 'The source PMREM update did not prepare the requested environment version');
          cached.version = node.value.pmremVersion;
        }
      }
    });
    for (const state of states) checkPMREM(state);
  }
  function checkLights(state, material = prepareMaterial(state.material, state.preparedPrototype), recordedLit = false) {
    // An ordinary recorded analytic node updates its own color from the
    // light. Re-reading colorNode or castShadow would select a different graph.
    if (!(recordedLit && state.unshadowedLights) &&
        lightingSignature(material, state.lights, state.builtLightClasses, state.selectedLighting) !== state.lightSignature)
      fail('CHANGED', 'Native light selection, registrations or authored lighting graphs changed; compile the graph again');
    for (const node of state.analyticLightNodes) if (!checkAnalyticLight(node, state.lights))
      fail('LIGHTS', 'Native analytic light identity changed after source construction');
    for (const [node, light] of state.shadowGraphs.roots) inspectThreeNativeShadowGraph(three, node, light);
    for (const [node, light] of state.shadowGraphs.replacements) inspectThreeNativeShadowGraph(three, node, light);
  }
  function checkMaterialMaps(state) {
    const filtering = state.materialVersion === state.material.version ? state.textureFiltering : null;
    // The version read above is observable. The private empty selection has
    // no map slots or normal mode to inspect, even after a version change.
    if (state.mapChannels === emptyMapChannels) return;
    if (materialMapSignature(state.material, filtering, null, state.mapChannels) !== state.materialMapSignature) {
      if (state.mapChannels) for (const key of state.mapChannels.keys()) requireSelectedMap(state.material, key);
      fail('CHANGED', 'Native material map slots, layout, normal mode or aliases changed; compile the graph again');
    }
  }
  // The compiled layout fixes the kinds of bindings. Their values still
  // follow node updates, and even unbound graph nodes need alias checks.
  const emptyBindings = Object.freeze([]);
  function readTextures(state, liveReferences = false, validate = true) {
    // Preparation reads source properties without executing updates. Draw
    // capture uses the values produced by the actual NodeFrame update order;
    // a later application callback may already have edited the public map.
    const references = liveReferences ? state.textureReferences : null;
    if (validate) checkMaterialMaps(state);
    if (!state.sampledBindings && !state.textureNodes.length) return emptyBindings;
    // Resolve the sampler first, as r186 does. A removed material map
    // can leave a live sampler whose texture is now null. Alias checks
    // must not replace the source error with a UUID lookup failure.
    const textures = [];
    for (const [group, source] of state.bindings.entries()) for (const [binding, value] of source.bindings.entries())
      if (value.isSampledTexture || value.isSampler) {
        const texture = liveReferences ? textureValue(value.textureNode, references) : value.textureNode.value;
        // NodeFrame can request another upload or swap the binding after
        // preflight. Recheck the layout before publishing this draw.
        if (!validate && state.sampledMaps && value.isSampledTexture && !value.store &&
            state.sampledMaps.get(texture) !== texture?.version) {
          checkMaterialMaps(state);
          validate = true;
        }
        if (value.store) storageTextureLayout(value.textureNode, texture, value.mipLevel);
        textures.push(Object.freeze({group, binding, texture,
        isSampler: value.isSampler === true, isSampledTexture: value.isSampledTexture === true,
        samplerIdentity: value.isSampler && !value.isSampledTexture ? value : null,
        samplerGroup: samplerGroups.get(value),
        comparison: comparison(value.textureNode, texture),
        store: value.store === true, access: value.store === true ? value.access : null,
        mipLevel: value.store === true ? value.mipLevel : 0}));
      }
    if (validate) {
      const filtering = state.materialVersion === state.material.version ? state.textureFiltering : null;
      if (textureSignature(state.textureNodes, references, filtering, state.textureMappings, state.layeredSamplers,
          state.bindingKeys, state.nodeChannels) !== state.textureSignature)
        fail('CHANGED', 'Native node texture layout, UV channel or binding aliases changed; compile the graph again');
    }
    return Object.freeze(textures);
  }
  function readStorage(state) {
    if (!state.hasStorageBuffer && !state.storageNodes.length) return emptyBindings;
    if (storageSignature(state.storageNodes) !== state.storageSignature)
      fail('CHANGED', 'Native storage layout, struct schema or binding aliases changed; compile the graph again');
    const storage = [], attributes = new Map();
    for (const [group, source] of state.bindings.entries()) for (const [binding, value] of source.bindings.entries())
      if (value.isStorageBuffer) {
        const attribute = value.attribute;
        const writable = state.descriptor.groups[group].entries.find(entry => entry.binding === binding).buffer.type === 'storage';
        if (attributes.has(attribute) && (writable || attributes.get(attribute)))
          fail('STORAGE', 'A native draw cannot bind the same attribute to multiple bindings when one is writable');
        attributes.set(attribute, writable);
        storage.push(Object.freeze({group, binding, attribute, writable}));
      }
    return Object.freeze(storage);
  }
  function checkUniformBuffers(state, updated = false) {
    if (uniformSignature(state.uniformNodes, state.builder, state.object, updated ? null : state.skinUniforms) !== state.uniformSignature)
      fail('CHANGED', 'Native uniform array layout, group or binding aliases changed; compile the graph again');
  }
  function checkAttributes(state, context = null) {
    if (attributeSignature(state.attributeNodes, state.object) !== state.attributeSignature)
      fail('CHANGED', 'Native source attribute identity, backing array or layout changed; compile the graph again');
    if (state.generated) generatedAttributes.validate(state.attributeOwner);
    if (state.sharedAttributes.length) context?.validateAttributeOwners?.(state.sharedAttributes);
  }
  // Generated object groups often update adjacent matrices ending at the
  // last word. Build that packet once, retaining the accepted prefix across
  // such updates. CPU edits outside the requested ranges stay invisible.
  function packObjectSuffix(history, buffer, byteLength, ranges) {
    const first = ranges.length ? ranges[0].start : 0;
    if (!Number.isSafeInteger(first) || first < 0) return false;
    let end = first;
    for (const {start, count} of ranges) {
      if (start !== end || !Number.isSafeInteger(count) || count < 0) return false;
      end += count;
    }
    if (ranges.length && end !== byteLength / 4) return false;
    const offset = first * 4;
    if (history.prefix?.byteLength !== offset)
      history.prefix = offset ? history.bytes.subarray(0, offset) : null;
    if (history.tail?.buffer !== buffer || history.tail.byteOffset !== offset)
      history.tail = new Uint8Array(buffer, offset);
    const packet = new Uint8Array(byteLength);
    if (offset) packet.set(history.prefix);
    packet.set(history.tail, offset);
    history.bytes = packet;
    history.words = history.source = history.snapshot = null;
    return true;
  }
  function updateUniformBuffer(binding, byteLength, wholeObject) {
    let history = uniformBuffers.get(binding);
    if (!history) {
      // Source createUniformBuffer allocates zeroed storage without an initial
      // upload. Even the first update may write only selected component ranges.
      history = {bytes: new Uint8Array(byteLength), version: undefined, snapshot: null, published: false};
      uniformBuffers.set(binding, history);
    }
    if (history.bytes.byteLength !== byteLength) fail('CHANGED', 'Native uniform buffer allocation changed');
    const group = binding.groupNode;
    if (group.updateType === 'object' || history.version !== group.version) {
      const updated = binding.update();
      // A shared source builder can evaluate the group first. r186 records
      // those uniforms until clearUpdateRanges. A manual range or a new
      // group version alone cannot publish edits to the CPU buffer.
      if (!updated && !(group.shared && binding.isNodeUniformsGroup &&
          binding.updateRanges.length && binding._addedIndices?.size)) {
        history.version = group.version;
        if (binding.updateRanges.length) binding.clearUpdateRanges();
        return history;
      }
      const array = binding.buffer, buffer = array.buffer, offset = array.byteOffset, length = array.byteLength;
      const generated = binding.isNodeUniformsGroup;
      if (generated && length !== byteLength)
        fail('CHANGED', 'Native node uniform layout changed during its update');
      const fixed = generated && offset === 0 && buffer instanceof ArrayBuffer && !buffer.resizable && buffer.byteLength === length;
      if (wholeObject && fixed && group.updateType === 'object' &&
          packObjectSuffix(history, buffer, byteLength, binding.updateRanges)) {
        history.version = group.version;
        binding.clearUpdateRanges();
        return history;
      }
      if (history.tail || history.published) {
        // A queued draw owns the previous packet. Sparse writes must detach
        // both the bytes and their word view, including after the first draw.
        history.bytes = history.bytes.slice();
        history.prefix = history.tail = history.words = null;
        history.published = false;
      }
      // r186 UniformsGroup owns a fixed block of scalar, vector and matrix
      // words. Reuse the views, never the values. Copy the requested words
      // verbatim (including integer bit patterns, NaN payloads and -0).
      let words, bytes;
      if (fixed) {
        if (history.source?.buffer !== buffer) history.source = new Uint32Array(buffer);
        words = history.source;
        history.words ??= new Uint32Array(history.bytes.buffer);
      } else {
        // User buffer nodes can replace a subview or omit trailing padding.
        history.source = null;
        bytes = new Uint8Array(buffer, offset, length);
      }
      if (binding.updateRanges.length === 0) {
        if (words) history.words.set(words);
        else history.bytes.set(bytes);
      } else for (const {start, count} of binding.updateRanges) {
        if (words && Number.isInteger(start) && start >= 0 && Number.isInteger(count) && count >= 0 && start + count <= words.length) {
          for (let i = start; i < start + count; i++) history.words[i] = words[i];
        } else {
          bytes ??= new Uint8Array(buffer, offset, length);
          history.bytes.set(bytes.subarray(start * 4, (start + count) * 4), start * 4);
        }
      }
      // Another owner can update a shared binding first. Compare this
      // owner's accepted bytes once per update, including partial ranges.
      if (history.snapshot) for (let i = 0; i < byteLength; i++) {
        if (history.bytes[i] !== history.snapshot[i]) { history.snapshot = null; break; }
      }
      history.version = group.version;
      // Separate source bindings can refer to the same node. Consume its ranges
      // in binding order, just as Bindings._update does for the pinned backend.
      binding.clearUpdateRanges();
    }
    return history;
  }
  function uniformPacket(group, layout, reuse, previous, refresh = true, share = false) {
    // Private direct draws and bundles can both keep a packed object suffix.
    // Public capture callers own their arrays. Camera index patching copies.
    const sharedLayout = share && layout.sharedUniforms;
    let packet = null;
    for (const member of layout.uniforms) {
      const binding = group.bindings[member.binding];
      const shared = previous || reuse ? binding.groupNode.shared === true : sharedLayout;
      if (previous && !shared) continue;
      const whole = (reuse || share) && layout.uniforms.length === 1 && member.offset === 0 && member.byteLength === layout.byteLength;
      const history = refresh ? updateUniformBuffer(binding, member.byteLength, whole && !shared) : uniformBuffers.get(binding);
      if (!history) continue;
      if (whole && history.tail) return history.bytes;
      // A generated block already has its final layout. Keep the accepted
      // storage through unchanged refreshes and detach on the next write.
      if (whole && !shared && history.words) {
        history.published = true;
        return history.bytes;
      }
      if (whole && shared) return history.snapshot ??= snapshotSharedUniform
        ? snapshotSharedUniform(history) : history.bytes.slice();
      packet ??= previous ? previous.slice() : new Uint8Array(layout.byteLength);
      packet.set(history.bytes, member.offset);
    }
    if (packet) return packet;
    if (previous) return reuse ? previous : previous.slice();
    return new Uint8Array(layout.byteLength);
  }
  // The bundle key already matched the attachment layout and MRT owner.
  // A binding refresh runs the selected context's nodes without selecting
  // new hooks. Keep validating named attachments and independent blends.
  const recordedPipeline = (state, replay) => replay && state.mrtSignature === null;
  const rebuiltEffectContexts = new WeakMap();
  function checkPipelineContext(state, object, replay, context) {
    if (recordedPipeline(state, replay)) return;
    const changed = inspectRendererContext('CHANGED') !== state.rendererContextSignature;
    if (state.sharedBuilder?.materialProfile ? changed ||
        inspectRendererContext('CHANGED', false) !== state.rendererContextCache : changed &&
        inspectRendererContext('CHANGED', false) !== state.rendererContextCache)
      fail('CHANGED', 'Native renderer lighting context changed; compile the material graph again');
    const signature = inspectThreePipelineContext(three, renderer, state.material, object, effects);
    if (signature !== state.pipelineSignature && signature !== rebuiltEffectContexts.get(context))
      fail('CHANGED', 'Native render-pipeline context changed; compile its output graph again');
    if ((inspectThreeMRT(three, renderer, state.material)?.key ?? null) !== state.mrtSignature)
      fail('CHANGED', 'Native MRT graph or attachment layout changed; compile its output graph again');
  }
  function acceptRendererContext(state, replay) {
    if (!state.sharedBuilder?.materialProfile || recordedPipeline(state, replay)) return;
    const {signature, cache} = rendererContextKeys('CHANGED');
    // Source selects its render object before NodeFrame callbacks. Context
    // edits during a successful update affect the following draw, while this
    // draw keeps the selected graph and the remaining source update nodes.
    state.rendererContextSignature = signature; state.rendererContextCache = cache;
    if (state.sharedBuilder.geometrySetup) {
      // Material-local construction inputs follow the same selected draw
      // boundary. Source callbacks may change the next material key without
      // replacing this draw's already constructed context or analytic nodes.
      state.pipelineSignature = inspectThreePipelineContext(three, renderer, state.material, state.object, effects);
      state.lightSignature = lightingSignature(prepareMaterial(state.material, state.preparedPrototype), state.lights);
    }
  }
  function checkFog(state, context) {
    // RenderObject invalidation owns material-profile fog selection. A
    // replayed bundle also keeps the recorded builder, even on FULL. Its
    // references read the original fog's live fields until re-recording.
    if (state.sharedBuilder?.materialProfile || state.plainLitGraph) return;
    if (fogSignature(prepareMaterial(state.material, state.preparedPrototype), context.scene ? context : {scene: state.builder.scene}) !== state.fogSignature)
      fail('CHANGED', 'Native scene fog identity, graph, kind or material enable flag changed; compile the graph again');
  }
  function checkEnvironmentAndTransmission(state, context, replay) {
    let material = prepareMaterial(state.material, state.preparedPrototype);
    const prototype = materialPrototype(material);
    // Only Standard/Physical and Basic/Lambert/Phong admit environments.
    // Transmission is a Physical graph. A family change still needs both checks.
    if (prototype === state.preparedPrototype && !standardPrototypes.includes(prototype) &&
        !basicEnvironmentPrototypes.includes(prototype)) return;
    // Looking for an unselected environment would invoke fragmentNode on
    // every replay. Keep checking active inputs and the transmission pass.
    if (!replay || prototype !== state.preparedPrototype || state.environment !== null || state.environmentGraph !== null) {
      const environmentContext = {scene: context.sceneEnvironment ?? context.scene ?? state.builder.scene};
      const environment = sourceEnvironment(material, environmentContext);
      if (environment !== state.environment || materialEnvironment(material, environment) !== state.materialEnvironment ||
          environmentGraphKey(material, environmentContext) !== state.environmentGraph ||
          basicEnvironmentSignature(material, environment) !== state.basicEnvironmentSignature)
        fail('CHANGED', 'Native material or scene environment changed; compile the graph again');
      // An environment node's getCacheKey can change the source material.
      material = prepareMaterial(state.material, state.preparedPrototype);
    }
    // Source side passes retain their construction graph after compileAsync
    // restores DoubleSide. Temporary raster sides must not invalidate that
    // graph; material versions, transmission flags and node identities still do.
    const side = state.sidePass === true && state.materialVersion === material.version
      ? state.materialSide : material.side;
    if (transmissionSignature(material, side) !== state.transmissionSignature)
      fail('CHANGED', 'Native transmission or dispersion graph changed; compile the physical draw variant again');
  }
  function checkMaterialGraphs(state, object = null) {
    // These four signatures are null exactly outside their material families.
    // A matching ordinary family needs one conversion, even for plain source
    // materials whose admission view copies every enumerable field. Keep the
    // separate reads across authored graph keys, which can run application code.
    let material = prepareMaterial(state.material, state.preparedPrototype);
    if (state.spriteSignature !== null || state.wideLineSignature !== null ||
        state.volumeSignature !== null || state.sssSignature !== null ||
        materialPrototype(material) !== state.preparedPrototype) {
      if (object) {
        if (spriteSignature(material, object) !== state.spriteSignature)
          fail('CHANGED', 'Native sprite attenuation or center reference changed; compile the billboard graph again');
        if (wideLineSignature(prepareMaterial(state.material, state.preparedPrototype)) !== state.wideLineSignature)
          fail('CHANGED', 'Native wide-line expansion, dashes, colors or transparency changed; compile the line graph again');
        material = prepareMaterial(state.material, state.preparedPrototype);
      }
      if (volumeSignature(material) !== state.volumeSignature)
        fail('CHANGED', 'Native volume scattering, emission, offset or depth graphs changed; compile the volume graph again');
      if (sssSignature(prepareMaterial(state.material, state.preparedPrototype)) !== state.sssSignature)
        fail('CHANGED', 'Native subsurface thickness graphs changed; compile the SSS graph again');
      material = prepareMaterial(state.material, state.preparedPrototype);
    }
    // RenderObject invalidation owns the shared graphics graph. A kernel's
    // version alone rebuilds its compute program, not its retained graphics
    // setup; queued draws still use the graph selected by their source owner.
    if (!state.sharedBuilder?.geometrySetup) {
      if (geometrySignature(material) !== state.geometrySignature)
        fail('CHANGED', 'Native geometry graph changed; compile the source geometry constructor again');
      if (state.geometrySignature !== null) material = prepareMaterial(state.material, state.preparedPrototype);
    }
    if (backdropSignature(material) !== state.backdropSignature)
      fail('CHANGED', 'Native backdrop or alpha graph changed; compile the material graph again');
  }
  function checkClipping(state, context, replay = false) {
    // Renderer._renderBundle refreshes bindings even on FULL without
    // selecting another shader or coverage mode. Projected planes and the
    // attachment sample count must still match the recorded layout.
    if (!replay && !state.plainLitGraph && state.alphaHash !== null && (state.material.alphaHash === true) !== state.alphaHash)
      fail('CHANGED', 'Native alpha hashing changed; compile the material graph again');
    if (inspectThreeNodeClipping(three, context, maxNodes, fail) !== state.clippingSignature ||
        state.sharedBuilder && threeNodeClippingCacheKey(context, fail) !== state.sharedClippingKey ||
        !replay && (state.material.alphaToCoverage !== state.alphaToCoverage ||
          wideLineCoverage(state.material) !== state.wideLineCoverage) ||
        ((replay ? state.alphaToCoverage : state.material.alphaToCoverage) && renderer.currentSamples > 1) !== state.clippingSamples)
      fail('CHANGED', 'Native clipping layout or coverage mode changed; compile the graph again');
  }
  function assertBatch(object, signature) {
    if (inspectThreeNativeBatch(three, object, fail) !== signature)
      fail('CHANGED', 'Native batch texture identities changed; compile the source batching graph again');
  }
  function checkObjectInputs(state, object, replay) {
    // FULL replay refreshes the recorded nodes. Only re-recording can add
    // a missing input. The source observer still checks dynamic instancing.
    if (!replay || state.instanceSignature !== null) assertInstances(object, state.instanceSignature);
    if (!replay || state.batchSignature !== null) assertBatch(object, state.batchSignature);
    if (!replay || state.skinSignature !== null) assertSkinning(object, state.skinSignature);
    if (!replay || state.morphSignature !== null) assertMorphs(object, state.morphSignature);
  }
  // A source pipeline gets a cache key on first use. Subsequent draws
  // check the live topology first. The first check populates the backend's
  // material/version record, even when it can reuse the same pipeline.
  function selectMeshPipeline(descriptor, refreshType) {
    const state = stateOf(descriptor);
    if (!state.plainLitGraph || !state.object.isMesh) return false;
    const material = state.material;
    // Without a geometry refresh the live selection made on admission
    // belongs to the pipeline itself. No separate upload ran this draw.
    const edges = refreshType === undefined || refreshType === three.RenderObjectRefreshType.FULL
      ? material.wireframe === true : descriptor.wireframe;
    const version = material.version;
    if (edges !== descriptor.wireframe)
      fail('CHANGED', 'Native primitive topology changed after geometry upload');
    // getRenderCacheKey selects the topology again on invalidation. A
    // replacement pipeline also constructs a fresh primitive descriptor.
    if ((state.topologyChanged || state.pipelineVersion !== version) && (material.wireframe === true) !== edges)
      fail('CHANGED', 'Native pipeline key no longer matches the selected primitive');
    if (state.topologyChanged && (material.wireframe === true) !== edges)
      fail('CHANGED', 'Native primitive descriptor no longer matches its pipeline key');
    state.pipelineVersion = state.pipelineVersion === undefined && !state.topologyChanged ? null : version;
    state.topologyChanged = false;
    return true;
  }
  function checkWireframe(state, object = state.object) {
    const expected = state.descriptor;
    const primitive = primitiveLayout(object, state.material);
    if (expected.topology !== primitive.topology || expected.stripIndexFormat !== primitive.stripIndexFormat ||
        expected.wireframe !== primitive.wireframe)
      fail('CHANGED', 'Native primitive topology or strip index format changed; compile the graph again');
  }
  function captureGeometry(state, renderId, captureVertexAttribute, replay = false) {
    selectGeometryAttributes(state);
    const generated = state.generated ? {...generatedAttributes.capture(state.attributeOwner, renderId, captureVertexAttribute),
      geometry: generatedAttributes.geometry(state.attributeOwner)} : null;
    // Geometries.getIndex selects the live upload even when a recorded draw
    // still binds its old index. Build edges at that boundary so unmarked
    // edits before the next recording cannot enter the existing edge image.
    let edges = state.descriptor.wireframe ? state.descriptor : null;
    if (replay && state.object instanceof three.Mesh) {
      if (state.material.wireframe !== true) return generated;
      edges = state.replayEdges ?? edges;
      if (!edges || !wireframes.matchesLayout(edges)) {
        edges = {};
        wireframes.register(edges, state.geometry, generated?.geometry ?? state.geometry);
        state.replayEdges = edges;
      }
    }
    if (!edges) return generated;
    const wireframe = wireframes.capture(edges, renderId);
    return Object.freeze({bytes: wireframe.bytes + (generated?.bytes ?? 0), indexCount: wireframe.indexCount,
      geometry: wireframe.geometry,
      install() { generated?.install(); wireframe.install(); }});
  }
  const replayingBundle = (record, context) => context.bundleWarm === true && !!record?.packet && !record.fog;
  function checkBindingInputs(state, context, recordedLit, updated) {
    if (!recordedLit) checkPMREM(state);
    // Reject stale storage before observable updates. The actual readStorage
    // after updates also validates changes made by the callbacks themselves.
    if (!updated && state.storageNodes.length) readStorage(state);
    if (state.uniformNodes.length) checkUniformBuffers(state, updated);
    // Disposal or a first selection after updateBefore can change which
    // attributes are generated, independently of the compiled node list.
    if (state.generated || state.attributeNodes.length) checkAttributes(state, context);
  }
  function checkCapture(state, context, replay) {
    if (state.sharedAttributes.length && typeof context.captureGeometry !== 'function')
      fail('ATTRIBUTE', 'Native public attribute inputs require the shared source geometry capture owner');
    const object = context.object ?? state.object;
    // FULL replay updates the recorded nodes and analytic lights. Only a new
    // RenderObjects.get may select newly assigned graph inputs.
    const recordedLit = replay && state.plainLitGraph;
    // A recorded command already owns its topology and strip format.
    if (!replay && !(context.livePrimitive && state.plainLitGraph)) checkWireframe(state, object);
    if (!recordedLit) checkMaterialGraphs(state, object);
    checkPipelineContext(state, object, replay, context);
    if (!replay) checkFog(state, context);
    if (!recordedLit) checkEnvironmentAndTransmission(state, context, replay);
    checkClipping(state, context, replay);
    updateThreeNodeClipping(state.builder.clippingContext, context, state.sharedBuilder?.sourceClipping);
    checkMaterialMaps(state);
    // Catch stale signedness, aliases and newly sampled integer reads before
    // observable callbacks. Live material references are read without updates;
    // readTextures also revalidates mutations made by the actual node updates.
    if (state.integerTextures || state.storageTextures || state.textureNodes.length && state.textureNodes.some(node =>
      node.isStorageTextureNode || integerTextureType(textureValue(node, state.textureReferences))))
      readTextures(state, true);
    checkLights(state, recordedLit ? null : undefined, recordedLit);
    if (!replay || state.hasObjectInputs) checkObjectInputs(state, object, replay);
    checkBindingInputs(state, context, recordedLit, false);
    return object;
  }
  function runBefore(state, replay, context) {
    // A nested pass can run setup() again on the same effect (e.g. SSS).
    // r186 finishes the selected draw with its original builder. Accept only
    // a replacement generated during this update, local to this draw.
    const watch = !replay && state.pipelineSignature !== null && state.object instanceof three.QuadMesh &&
      effects.contextKey(state.material.contextNode) === state.pipelineSignature;
    const generation = watch && effects.contextGeneration;
    const version = watch && state.material.version;
    for (const node of state.builder.updateBeforeNodes) {
      if (node instanceof three.ShadowNode) {
        const provenance = state.shadowGraphs.children.get(node);
        if (!state.lights.includes(node.light) && !provenance) fail('SHADOW', 'A source shadow node changed its captured light identity');
        registerThreeNativeShadow(three, renderer, node, provenance);
        updateThreeNativeShadow(three, renderer, node, frame);
      } else if (state.shadowGraphs.tiled?.has(node)) {
        updateThreeNativeShadow(three, renderer, node, frame, state.shadowGraphs.tiled.get(node));
      } else if (node.isPassNode === true) updateThreeNativePass(three, renderer, node, frame);
      else if (node.isComputeNode) {
        inspectCompute(node, state.sharedBuilder?.geometrySetup === true);
        withThreeNativeComputePrerequisites(renderer, () => frame.updateBeforeNode(node), true);
      } else if (node === state.builder.lightsNode && node instanceof three.LightsNode && usesClusteredLighting(renderer.lighting)) {
        // The verified grid owns its compute call. Let NodeFrame enforce its
        // RENDER frequency and use the same resource checks as geometry compute.
        inspectSceneLightsNode(node, renderer.lighting);
        withThreeNativeComputePrerequisites(renderer, () => frame.updateBeforeNode(node), true);
      } else if (effects.ownsReflector(node)) effects.updateReflector(node, frame);
      else if (effects.owns(node)) effects.update(node, frame);
      else frame.updateBeforeNode(node);
      if (node.constructor === three.PMREMNode) rememberPMREM(node);
      const release = pendingEnvironments.get(node);
      if (release && (node.constructor === three.PMREMNode ? node._pmrem : node._cubeTexture !== node._defaultTexture)) {
        release();
        pendingEnvironments.delete(node);
      }
      // PMREM refresh keeps its separate ordered-prefix contract. Shadow
      // recursion runs outside draw-resource capture at its source boundary.
      checkPMREM(state);
    }
    if (watch && state.material.version !== version) {
      const replacement = effects.contextKey(state.material.contextNode, generation);
      if (replacement) rebuiltEffectContexts.set(context, replacement);
    }
    acceptRendererContext(state, replay);
  }
  // A draw whose compile retained its source RenderObject this render (r186
  // RenderObjects.get) keeps that object's keys: capture runs the per-draw
  // lifecycle and reads, and only the effects of checkCapture, not its checks.
  function retainedCapture(state, context) {
    if (state.sharedAttributes.length) {
      if (typeof context.captureGeometry !== 'function')
        fail('ATTRIBUTE', 'Native public attribute inputs require the shared source geometry capture owner');
      context.validateAttributeOwners?.(state.sharedAttributes);
    }
    updateThreeNodeClipping(state.builder.clippingContext, context, state.sharedBuilder?.sourceClipping);
    return context.object ?? state.object;
  }
  // Scene capture splits off updateBefore so effects can submit before the
  // draw. An empty bundle phase has no such work. Keep the shared material
  // profile on its full path: even an empty runBefore accepts context edits.
  const emptyBundleBefore = (state, record, context) => record && !record.fog &&
    Object.hasOwn(context, 'reuseBundleUniforms') && context.reuseBundleUniforms === true &&
    !state.sharedBuilder?.materialProfile && state.builder.updateBeforeNodes.length === 0;
  function before(descriptor, context = {}) {
    const state = beginSelection(descriptor), record = bundleRecord(state, context), kind = bundleRefresh(record, context);
    if (kind === three.RenderObjectRefreshType.NONE) return;
    if (kind === three.RenderObjectRefreshType.FULL && emptyBundleBefore(state, record, context)) return;
    const replay = replayingBundle(record, context);
    if (kind === three.RenderObjectRefreshType.FULL) {
      if (context.retained === true) {
        // r186 enters NodeFrame per before node. Direct retained draws also
        // have to check shared attributes and copy clipping planes, if any.
        const {clippingContext, updateBeforeNodes} = state.builder;
        if (record?.fog && state.pipelineSignature === null && !state.sharedBuilder?.materialProfile &&
            !state.sharedAttributes.length && !clippingContext.unionPlanes.length &&
            !clippingContext.intersectionPlanes.length && !updateBeforeNodes.length) return;
        retainedCapture(state, context);
      } else checkCapture(state, context, replay);
    }
    return withFrame(state, context, () => runBefore(state, replay, context));
  }
  function captureDraw(descriptor, context = {}) {
    const state = beginSelection(descriptor), record = bundleRecord(state, context), kind = bundleRefresh(record, context);
    const reuse = record && !record.fog && Object.hasOwn(context, 'reuseBundleUniforms') && context.reuseBundleUniforms === true;
    const share = !reuse && Object.hasOwn(context, 'shareUniformSnapshots') && context.shareUniformSnapshots === true;
    // Direct draws, like bundles, can borrow the immutable list only when
    // both captures own the bytes. A frozen public list still has mutable elements.
    if (kind === three.RenderObjectRefreshType.NONE && (reuse || (share && record?.privateUniforms)) &&
        Object.isFrozen(record.packet.uniforms)) {
      // No node phase runs here. A prior SHARED draw can still have published
      // a new camera packet. Copy the list only where an immutable slice
      // changed, preserving the bytes of every already queued frame.
      const previous = record.packet;
      let uniforms = previous.uniforms;
      for (let i = 0; i < state.bindings.length; i++) {
        const packet = uniformPacket(state.bindings[i], descriptor.groups[i], true, uniforms[i], false);
        if (packet === uniforms[i]) continue;
        if (uniforms === previous.uniforms) {
          // Copy the frozen list once, retaining the accepted per-object
          // packets even when another draw changed the shared camera data.
          uniforms = new Array(previous.uniforms.length);
          for (let j = 0; j < uniforms.length; j++) uniforms[j] = previous.uniforms[j];
        }
        uniforms[i] = packet;
      }
      // Another draw may have uploaded shared attributes even on NONE.
      // Direct observers must also publish any newly retained bindings.
      const geometry = record.fog ? previous.bundleGeometry?.refreshUploaded() : null;
      if (!geometry && uniforms === previous.uniforms && previous.refreshType === kind &&
          (!record.fog || previous.fogResources === record.resources)) return previous;
      const packet = {...previous, uniforms, refreshType: kind};
      if (record.fog) packet.fogResources = record.resources;
      if (geometry) {
        packet.bundleGeometry = geometry;
        storeBundlePacket(state, record, packet, share);
      } else record.packet = packet;
      return packet;
    }
    const replay = replayingBundle(record, context);
    if (kind !== three.RenderObjectRefreshType.FULL) return withFrame(state, context, () => {
      // SHARED runs the complete node lifecycle, but only shared uniform
      // bindings reach the GPU. NONE consumes any shared bytes another source
      // render object already refreshed without evaluating nodes or bindings.
      if (kind === three.RenderObjectRefreshType.SHARED) {
        if (!context.beforeDone) runBefore(state, replay, context);
        updateNodes(state);
        acceptRendererContext(state, replay);
      }
      const previous = record.packet;
      // SHARED and NONE keep the accepted object bytes. Both ends must
      // belong to the renderer before borrowing a direct draw's prior array.
      const keep = reuse || (share && record.privateUniforms);
      const uniforms = state.bindings.map((group, index) => uniformPacket(group, descriptor.groups[index],
        keep, previous.uniforms[index], kind === three.RenderObjectRefreshType.SHARED, share));
      // Ordinary draws bind the current shared attribute allocation even when
      // their object uniforms remain cached. Never upload newer CPU edits here.
      const geometry = record.fog ? previous.bundleGeometry?.refreshUploaded() : null;
      const packet = {...previous, uniforms, refreshType: kind,
        ...(geometry ? {bundleGeometry: geometry} : {}),
        ...(record.fog ? {fogResources: record.resources} : {})};
      if (geometry) storeBundlePacket(state, record, packet, share);
      else {
        record.packet = packet; record.privateUniforms = share;
        // A shared refresh can expose the old hold, but cannot reclaim it
        // merely by replacing the camera bytes.
        record.privateGeometry &&= share;
      }
      return packet;
    });
    const retained = context.retained === true;
    const recordedLit = replay && state.plainLitGraph;
    const object = retained ? retainedCapture(state, context) : checkCapture(state, context, replay);
    return withFrame(state, context, () => {
      let bundleGeometry = null, held = null;
      try {
      if (!context.beforeDone) runBefore(state, replay, context);
      // checkCapture just validated this draw. Repeat across real before
      // effects, and always recheck below after geometry uploads and updates.
      if (!retained && !(context.beforeDone && emptyBundleBefore(state, record, context))) {
        checkPipelineContext(state, object, replay, context);
        checkObjectInputs(state, object, replay);
        if (!replay) checkFog(state, context);
        if (!recordedLit) {
          checkEnvironmentAndTransmission(state, context, replay);
          checkMaterialGraphs(state);
        }
      }
      selectGeometryAttributes(state);
      if (retained) { if (state.sharedAttributes.length) context.validateAttributeOwners?.(state.sharedAttributes); }
      else {
        if (state.generated || state.attributeNodes.length) checkAttributes(state, context);
        if (!replay && !(context.livePrimitive && state.plainLitGraph)) checkWireframe(state);
      }
      // Match Renderer._renderObjectDirect: source geometry uploads occur after
      // updateBefore and before ordinary node updates and uniform uploads.
      // Geometries.getIndex reads the fill index before material.wireframe.
      // A getter on either can change which buffer the next draw will see.
      const fillIndex = replay ? state.geometry.index : undefined;
      const attributes = captureGeometry(state, frame.renderId, context.captureVertexAttribute, replay);
      // Bundle commands retain this upload generation even when updateNodes
      // subsequently mutates the source geometry. The scene owner owns the
      // geometry/lease snapshot; compilation and shared refresh never invoke it.
      // Move this observer's hold into the current capture. Nested updates
      // cannot borrow or release it. Direct draws may offer a hold only
      // between private packets. Geometry capture still checks every input
      // and accepts the hold only for the identical immutable view.
      if ((reuse || (share && record?.fog && record.privateGeometry)) && record.ownedBundleGeometry) {
        held = record.ownedBundleGeometry;
        record.ownedBundleGeometry = null;
      }
      bundleGeometry = context.captureGeometry?.(attributes?.geometry ??
        (state.generated ? generatedAttributes.geometry(state.attributeOwner) : state.geometry),
        attributes, descriptor.attributes, held, state.inputOwner ??= {}, attributes?.indexCount === undefined ? fillIndex : undefined);
      const indirect = context.captureIndirect?.() ?? null;
      updateNodes(state);
      acceptRendererContext(state, replay);
      if (!retained) {
        if (!replay || state.hasObjectInputs) checkObjectInputs(state, object, replay);
        checkLights(state, recordedLit ? null : undefined, recordedLit);
        checkBindingInputs(state, context, recordedLit, true);
        checkPipelineContext(state, object, replay, context);
        if (!replay) checkFog(state, context);
        if (!recordedLit) {
          checkEnvironmentAndTransmission(state, context, replay);
          checkMaterialGraphs(state);
        }
        checkClipping(state, context, replay);
        if (!replay && !(context.livePrimitive && state.plainLitGraph)) checkWireframe(state);
      }
      const textures = readTextures(state, false, !retained || !!state.layeredSamplers || state.observedMaps);
      const storage = readStorage(state);
      const uniforms = state.bindings.map((group, index) =>
        uniformPacket(group, descriptor.groups[index], reuse, null, true, share));
      const packet = {uniforms, textures, storage, attributes, indirect,
        ...(record ? {refreshType: kind} : {}),
        ...(context.captureGeometry ? {bundleGeometry} : {}),
        ...(state.generated ? {programGeometry: generatedAttributes.geometry(state.attributeOwner)} : {}),
        ...(attributes?.indexCount !== undefined ? {wireframeIndexCount: attributes.indexCount, programGeometry: attributes.geometry} : {})};
      if (record) storeBundlePacket(state, record, packet, share);
      return packet;
      } catch (error) {
        if (bundleGeometry !== held) bundleGeometry?.release?.();
        throw error;
      } finally {
        if (held && held !== record.ownedBundleGeometry) {
          // Restore after failure only if no nested update replaced the
          // packet and the observer has not been retired.
          if (!record.ownedBundleGeometry && record.leaseSet?.has(record)) record.ownedBundleGeometry = held;
          else held.release();
        }
      }
    });
  }
  function capture(descriptor, context = {}) { return captureDraw(descriptor, context).uniforms; }
  function after(descriptor, context = {}) {
    const state = stateOf(descriptor);
    if (bundleRefresh(bundleRecord(state, context), context) === three.RenderObjectRefreshType.NONE) return;
    if (!state.builder.updateAfterNodes.length) return;
    return withFrame(state, context, () => { for (const node of state.builder.updateAfterNodes) frame.updateAfterNode(node); });
  }
  // A capture check that rejects a draw sends it through the complete path at
  // its next compile, exactly as before retention (rebuild or reject there).
  const guarded = (descriptor, run) => {
    try { return run(); } catch (error) { staleDraws.add(descriptor); throw error; }
  };
  const api = Object.freeze({inspectPipelineState: effects.inspectPipelineState, inspect, compile, select, fixedVertexProgram, preparePMREM, refresh,
    before: (descriptor, context) => guarded(descriptor, () => before(descriptor, context)),
    selectMeshPipeline,
    capture: (descriptor, context) => guarded(descriptor, () => capture(descriptor, context)),
    captureDraw: (descriptor, context) => guarded(descriptor, () => captureDraw(descriptor, context)), after, retainFogResources,
    inputOwner: descriptor => stateOf(descriptor).inputOwner ??= {},
    hasCompilationUpdates(descriptor, perObject = false) {
      const state = stateOf(descriptor);
      // Extension setup can create any ordinary source update phase. Public
      // precompilation runs them around each pipeline, even without compute.
      return materialExtension(state.material) || state.shadowGraphs.replacements.size > 0 ||
        state.builder.updateNodes.some(node => node.isUniformNode && Object.hasOwn(node, 'update') &&
          (!perObject || node.groupNode !== three.TSL.renderGroup || node.updateType !== three.NodeUpdateType.RENDER)) ||
        state.builder.updateAfterNodes.length > 0 || state.builder.updateBeforeNodes.some(node => node.isComputeNode ||
        Object.hasOwn(node, 'updateBefore') ||
        state.shadowGraphs.roots.has(node) && !(node instanceof three.ShadowNode));
    },
    geometry(descriptor) { const state = stateOf(descriptor); return descriptor.wireframe ? wireframes.geometry(descriptor)
      : state.generated ? generatedAttributes.geometry(state.attributeOwner) : state.geometry; },
    attributeBytes(descriptor) { const state = stateOf(descriptor); return (state.generated ? generatedAttributes.byteLength(state.attributeOwner) : 0)
      + (descriptor.wireframe ? wireframes.byteLength(descriptor) : 0); },
    captureAttributes(descriptor, context = {}) {
      const state = stateOf(descriptor); assertInstances(context.object ?? state.object, state.instanceSignature); checkAttributes(state, context);
      checkWireframe(state);
      return captureGeometry(state, context.renderId ?? renderer.info.calls, context.captureVertexAttribute);
    },
    textures(descriptor) { return readTextures(stateOf(descriptor), true); },
    // Projection precedes light and binding setup. Consult the same chain
    // as compile() without enumerating a material or creating a new program.
    projectedLighting(scene, attachment) {
      if (!lightingMaterials) return;
      const chain = builderChain({scene}, attachment);
      return (object, material) => lightingMaterials.has(material) &&
        !!retainedRecord(material, object, chain)?.entry.selectedLighting;
    },
    projectedMaps(scene, attachment) {
      const chain = builderChain({scene}, attachment);
      return (object, material) => {
        const record = retainedRecord(material, object, chain);
        if (!record || record.entry.geometry !== object.geometry) return;
        if (record.entry.observedMaps) return true;
        if (record.entry.selectedMaps === emptyMapChannels &&
            (record.token[0] === material.version || pendingMapKey(material, record))) return false;
      };
    },
    /** Whether this draw has a retained source RenderObject. compile() still
     * compares its token, and admits and re-keys the draw when it changed. */
    retained(material, object, context = {}) {
      if (hasThreeCustomProgramCacheKey(three, material) || materialExtension(material) || customGeometrySetup(material) ||
          lazyGeometrySetup(material)) return false;
      const chain = builderScope(context).chain;
      const record = customKeyCache.get(object)?.get(material)?.get(chain);
      const prior = retainedRecord(material, object, chain);
      return prior !== null && (!record || pendingMapKey(material, prior) ||
        ordinarySharedDraw(material, object, context, record, record.version === material.version));
    },
    /** Whether the last compile() reused a retained draw. */
    get retainedHit() { return retainedHit; },
    /** Sampled texture and sampler bindings of a compiled draw. */
    sampledBindings(descriptor) { return stateOf(descriptor).sampledBindings; },
    storage(descriptor) { return readStorage(stateOf(descriptor)); },
    vertexStorage(descriptor) { const state = stateOf(descriptor); return state.generated ? generatedAttributes.storage(state.attributeOwner) : []; },
    release(descriptor) { for (const entry of entries) if (entry.descriptor === descriptor) { retire(entry); break; } },
    dispose() { if (disposed) return; disposed = true; for (const entry of [...entries]) retire(entry);
      releaseThreeNodeClipping(renderer);
      for (const record of fixedDraws) record.ref.deref()?.dispose();
      for (const record of [...customKeyRecords]) record.dispose();
      for (const record of bundleGeometryRecords) releaseBundleGeometry(record);
      for (const record of fogResourceRecords) releaseFogResources(record);
      generatedAttributes.dispose(); wireframes.dispose(); effects.dispose(); },
    get diagnostics() { return Object.freeze({programs: entries.size, shaderBytes, maxPrograms, maxShaderBytes}); }});
  effectRebuildsByOwner.set(api, rebuiltEffectContexts);
  return api;
}
