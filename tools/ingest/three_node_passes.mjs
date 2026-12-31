/** Pinned native scene passes, MRT outputs, color histories and the RenderPipeline graph context.
 * Source nodes retain their construction and update frequencies; recursive
 * scene draws and sampled attachments remain owned by the native renderer.
 */
import {inspectThreeNativeEffectTargets} from './three_node_effects.mjs';

const fail = (message, code = 'PASS') => {
  const error = new Error(`THREE_NODE_PROGRAM_${code}: ${message}`);
  error.name = 'ThreeNodeProgramError'; error.code = `THREE_NODE_PROGRAM_${code}`; throw error;
};
const nativePasses = new WeakMap();
const lightingHooks = new WeakMap();
let neutralLightingKey;
const directPipelineContexts = new WeakMap();
const pipelineFields = new Set(['renderPipeline', 'renderPipelineState',
  'onBeforePipelineCallbacks', 'onAfterPipelineCallbacks', 'toneMapping', 'outputColorSpace']);
let lightingHookSerial = 0;

function lightingHookId(value) {
  let id = lightingHooks.get(value);
  if (id === undefined) lightingHooks.set(value, id = ++lightingHookSerial);
  return id;
}

/** Observe one source DirectRenderPipeline generation, without rebuilding its
 * closure from live pipeline settings. Those settings can change while accepted
 * draws still reference an older context. The callable output hook has the same
 * authored-graph boundary as ordinary contexts; writable source fields do not
 * authenticate how a hook was created before its first observation. */
function inspectDirectPipelineContext(three, node, data, child, renderer, code, inspectPipelineState) {
  const pipeline = Object.getOwnPropertyDescriptor(data, 'renderPipeline')?.value;
  const source = three.DirectRenderPipeline?.prototype;
  if (!source || !pipeline || Object.getPrototypeOf(pipeline) !== source || !renderer)
    fail('Native direct contexts require their pinned DirectRenderPipeline renderer owner', code);
  const fields = Object.getOwnPropertyDescriptors(pipeline);
  if (fields.renderer?.value !== renderer ||
      ['render', '_update', '_updateContext', '_getBackgroundNode', 'dispose', 'renderAsync']
        .some(key => fields[key] && !('value' in fields[key]) || pipeline[key] !== source[key]))
    fail('Native direct contexts require the source pipeline methods and renderer identity', code);
  let record = directPipelineContexts.get(node);
  if (record && (record.renderer !== renderer || record.pipeline !== pipeline || record.child !== child || record.data !== data))
    fail('An accepted direct context must retain its renderer, pipeline and child context', code);
  const metadata = record?.metadata ?? fields._contextData?.value;
  if (!metadata || ![Object.prototype, null].includes(Object.getPrototypeOf(metadata)))
    fail('Native direct contexts require the source pipeline metadata', code);
  const values = Object.getOwnPropertyDescriptors(metadata), keys = Reflect.ownKeys(values);
  if (keys.some(key => !pipelineFields.has(key) || !('value' in values[key])) ||
      values.renderPipeline?.value !== pipeline ||
      !Array.isArray(values.onBeforePipelineCallbacks?.value) || !Array.isArray(values.onAfterPipelineCallbacks?.value) ||
      Object.hasOwn(values, 'toneMapping') !== Object.hasOwn(values, 'outputColorSpace'))
    fail('Native direct contexts require source pipeline callback and output metadata', code);
  const state = values.renderPipelineState?.value;
  const ownerField = state && Object.getOwnPropertyDescriptor(state, 'viewOffsetOwner');
  if (!ownerField || !('value' in ownerField) || Reflect.ownKeys(state).length !== 1 ||
      ![Object.prototype, null].includes(Object.getPrototypeOf(state)))
    fail('Native direct pipeline state requires its source view-offset data field', code);
  if (inspectPipelineState) inspectPipelineState(state, code);
  else if (ownerField.value !== null)
    fail('Native direct view offsets require their captured texture-producer owner', code);
  const descriptors = Object.getOwnPropertyDescriptors(data);
  if (Reflect.ownKeys(descriptors).length !== keys.length + 1 ||
      typeof descriptors.getOutput?.value !== 'function' ||
      keys.some(key => !descriptors[key] || !('value' in descriptors[key]) || descriptors[key].value !== values[key].value))
    fail('Native direct contexts must retain their source metadata references and callable output hook', code);
  if (record) {
    if (record.entries.length !== keys.length + 1 || record.entries.some(([key, value]) => descriptors[key]?.value !== value))
      fail('An accepted direct context cannot replace its output hook or metadata', code);
  } else {
    const quad = fields._quadMesh?.value, context = quad?.material?.contextNode;
    if (fields._contextNode?.value !== node || fields._rendererContextNode?.value !== child ||
        !(quad instanceof three.QuadMesh) || !context || Object.getPrototypeOf(context) !== three.ContextNode.prototype ||
        context.node !== null || context.value !== metadata || context.getFlowContextData !== three.ContextNode.prototype.getFlowContextData)
      fail('Native direct contexts require the current source pipeline generation and wrapped renderer context', code);
    record = Object.freeze({renderer, pipeline, child, data, metadata,
      entries: Object.freeze(Reflect.ownKeys(descriptors).map(key => Object.freeze([key, descriptors[key].value])))});
    directPipelineContexts.set(node, record);
  }
  return pipelineFields;
}

/** Ordinary array views share their parent's source list and node lifecycle.
 * XR/multiview need different attachment and binding ownership. */
export function inspectThreeNativeCamera(three, camera, code = 'CAMERA') {
  if (!(camera instanceof three.Camera) || camera.isMultiViewCamera)
    fail('Native camera capture requires an ordinary source camera or ArrayCamera', code);
  if (camera.isArrayCamera && (!Array.isArray(camera.cameras) || camera.cameras.length > 256 ||
      camera.cameras.some(child => !(child instanceof three.Camera) || child.isArrayCamera || child.isMultiViewCamera ||
        !child.isPerspectiveCamera && !child.isOrthographicCamera)))
    fail('Native ArrayCamera views require at most 256 ordinary perspective or orthographic children', code);
}

/** Source lighting, texture and output contexts participate in material construction,
 * before lighting and output composition. Keep the original hooks for the
 * retained builder; never evaluate them during admission.
 * Hook identity and ContextNode.version are structural, uniform values live.
 */
export function inspectThreeLightingContext(three, context, code = 'GRAPH', matrixValues = true, renderer = null,
  inspectPipelineState = null, onContextHook = null) {
  const both = matrixValues === 'both';
  if (context == null) return both ? {signature: null, cache: null} : null;
  let seen, signature;
  let hasHooks = false, hasMatrices = false;
  for (let node = context; node !== null;) {
    const source = Object.getPrototypeOf(node), overrides = source === three.OverrideContextNode?.prototype;
    if (!source || !overrides && source !== three.ContextNode?.prototype ||
        seen && (seen.has(node) || seen.size >= 64))
      fail('Native lighting contexts require a bounded chain of pinned ContextNode values', code);
    // Check all own keys (including symbols and non-enumerable fields) without
    // constructing a descriptor table for every object using this context.
    let data, child;
    for (const key of Reflect.ownKeys(node)) {
      const descriptor = Object.getOwnPropertyDescriptor(node, key);
      if (!descriptor) continue;
      if (!('value' in descriptor))
        fail('Native lighting contexts require source data properties and ContextNode children', code);
      if (key === 'value') data = descriptor.value;
      else if (key === 'node') child = descriptor.value;
    }
    const prototype = data && Object.getPrototypeOf(data);
    if (node.getFlowContextData !== source.getFlowContextData ||
        node.traverse !== three.Node.prototype.traverse || node.getChildren !== three.Node.prototype.getChildren ||
        node._getChildren !== three.Node.prototype._getChildren)
      fail('Native lighting contexts require the pinned ContextNode traversal', code);
    if (!data || prototype !== Object.prototype && prototype !== null ||
        child !== null && child?.isContextNode !== true)
      fail('Native lighting contexts require source data properties and ContextNode children', code);
    if (overrides && (node.isOverrideContextNode !== true || !Object.hasOwn(data, 'overrideNodes')))
      fail('Native node overrides require the source context and its override map', code);
    if (child !== null) (seen ??= new Set()).add(node);
    const directFields = Object.hasOwn(data, 'renderPipeline')
      ? inspectDirectPipelineContext(three, node, data, child, renderer, code, inspectPipelineState) : null;
    const fields = Reflect.ownKeys(data), hooks = fields.length ? [] : null;
    for (const key of fields) {
      const descriptor = Object.getOwnPropertyDescriptor(data, key);
      if (!('value' in descriptor))
        fail('Native context fields require ordinary data properties', code);
      if (directFields?.has(key)) continue;
      if (overrides && key === 'overrideNodes') {
        // The source merges maps in traversal order and suppresses recursive
        // overrides with null. Only the builder may call the replacements.
        const map = descriptor.value, entries = [];
        if (!map || Object.getPrototypeOf(map) !== Map.prototype || Object.hasOwn(map, 'entries'))
          fail('Native node overrides require an ordinary Map', code);
        let iterator;
        try { iterator = Map.prototype.entries.call(map); }
        catch { fail('Native node overrides require an ordinary Map', code); }
        for (const [target, hook] of iterator) {
          if (!(target instanceof three.Node) || hook !== null && typeof hook !== 'function')
            fail('Native node overrides require node targets and source callbacks or null', code);
          if (hook) onContextHook?.();
          entries.push([lightingHookId(target), hook && lightingHookId(hook)]);
        }
        hooks.push([key, entries]); hasHooks = true; continue;
      }
      if (key === 'forceUVContext' && typeof descriptor.value === 'boolean' ||
          ['getUV', 'getTextureLevel', 'getShadow', 'getOutput'].includes(key) && descriptor.value === null) {
        hooks.push([key, descriptor.value]); hasHooks = true; continue;
      }
      const matrix = key === 'modelViewMatrix' ? three.TSL?.highpModelViewMatrix :
        key === 'modelNormalViewMatrix' ? three.TSL?.highpModelNormalViewMatrix : null;
      if (matrix && descriptor.value === matrix) {
        if (matrixValues) hooks.push([key, 'source-high-precision']);
        hasMatrices = true;
        hasHooks = true; continue;
      }
      if (!['getAO', 'getGI', 'getUV', 'getTextureLevel', 'getShadow', 'getOutput'].includes(key) || typeof descriptor.value !== 'function')
        fail('Native contexts admit source high-precision matrices, lighting, texture UV/level and output hooks, with a boolean forceUVContext', code);
      onContextHook?.();
      hooks.push([key, lightingHookId(descriptor.value)]); hasHooks = true;
    }
    // The source traverses every public node field. Extra child graphs could
    // contribute a context not represented by this finite chain's cache key.
    for (const {property, index, childNode} of three.Node.prototype._getChildren.call(node))
      if (!(property === 'node' && childNode === child) &&
          !(property === 'value' && index === 'modelViewMatrix' && childNode === three.TSL?.highpModelViewMatrix) &&
          !(property === 'value' && index === 'modelNormalViewMatrix' && childNode === three.TSL?.highpModelNormalViewMatrix))
        fail('Native lighting contexts cannot carry additional context graphs', code);
    // RenderObject keys the numeric node ID. Reading the lazy UUID here would
    // advance the application's random stream even for an empty context.
    const id = node.id, version = node.version;
    // A single neutral context has no shader key. Still inspect its fields
    // and children on every draw, including edits without a version bump.
    if (!seen && !hasHooks) {
      if (matrixValues && !both) return null;
      // Only the encoding is shared across render objects. Keep neither a
      // context reference nor any authored data beyond this inspection.
      if (Number.isSafeInteger(id) && Number.isSafeInteger(version)) {
        if (neutralLightingKey?.id !== id || neutralLightingKey.version !== version)
          neutralLightingKey = {id, version, cache: JSON.stringify(['lighting-context', [[id, version, []]]])};
        const {cache} = neutralLightingKey;
        return both ? {signature: null, cache} : cache;
      }
    }
    if (!signature) signature = [];
    signature.push([id, version, hooks ?? []]);
    node = child;
  }
  // Source RenderObject keys renderer context identity/version, not these
  // matrix values. Keep empty context identities when comparing that cache
  // boundary, while still validating every live field above.
  const full = hasHooks || !matrixValues ? JSON.stringify(['lighting-context', signature]) : null;
  if (!both) return full;
  // Both keys describe the same admitted fields at this draw boundary. Only
  // matrix overrides and empty contexts need a separate serialization.
  if (hasMatrices) for (const row of signature)
    row[2] = row[2].filter(([, kind]) => kind !== 'source-high-precision');
  return {signature: full, cache: hasHooks && !hasMatrices ? full : JSON.stringify(['lighting-context', signature])};
}

/** Inspect only already admitted source ContextNode data. Matrix overrides
 * affect unlit geometry and primitive materials as well as lit meshes. */
export function hasThreeHighPrecisionContext(three, context) {
  const modelView = three.TSL?.highpModelViewMatrix, normalView = three.TSL?.highpModelNormalViewMatrix;
  for (let node = context, depth = 0; node && depth++ < 64; node = node.node) {
    const data = node.value;
    if (modelView && data.modelViewMatrix === modelView ||
        normalView && data.modelNormalViewMatrix === normalView) return true;
  }
  return false;
}

/** Capture the source's named output mapping. Uniform values and clear colors
 * stay live; changing graph, attachment order/type or blend layout is structural.
 * A renderer MRT has no effect on the canvas, matching NodeMaterial.setup().
 */
export function inspectThreeMRT(three, renderer, material = null) {
  const target = renderer.getRenderTarget?.() ?? null;
  if (target === null) return null;
  const mrt = renderer.getMRT?.() ?? null, materialMRT = material?.mrtNode ?? null;
  const outputStruct = material?.fragmentNode?.isOutputStructNode === true;
  if (mrt === null && materialMRT === null && !outputStruct && target.textures?.length === 1) return null;
  const textures = target.textures;
  if (!Array.isArray(textures) || textures.length < 1 ||
      textures.length > (renderer._device?.limits?.maxColorAttachments ?? 8))
    fail('MRT outputs require a bounded source color attachment array', 'MRT');
  const nodes = [mrt, materialMRT].filter(Boolean), source = three.MRTNode?.prototype;
  const independentBlends = renderer.backend?.compatibilityMode !== true;
  const signatures = nodes.map(node => {
    if (!source || Object.getPrototypeOf(node) !== source ||
        independentBlends && node.getBlendMode !== source.getBlendMode ||
        ['setup', 'merge', 'has', 'get', 'getClearColor'].some(key => node[key] !== source[key]))
      fail('Native MRT contexts require the pinned source MRTNode', 'MRT');
    if (!node.outputNodes || Object.values(node.outputNodes).some(value => value?.isNode !== true))
      fail('Native MRT output values must be source nodes', 'MRT');
    const blends = !independentBlends ? null : textures.map(texture => {
      const mode = node.getBlendMode(texture.name);
      if (!(mode instanceof three.BlendMode) || Object.getPrototypeOf(mode) !== three.BlendMode.prototype)
        fail('Native MRT blending requires source BlendMode values', 'MRT');
      return ['blending', 'blendSrc', 'blendDst', 'blendEquation', 'blendSrcAlpha', 'blendDstAlpha',
        'blendEquationAlpha', 'premultipliedAlpha'].map(key => mode[key]);
    });
    return [node.id, node.getCacheKey(), blends];
  });
  const pass = nativePasses.get(target);
  const attachmentIdentity = texture => {
    const name = pass && Object.keys(pass._textures).find(name => pass._textures[name] === texture);
    const previous = name !== undefined ? pass?._previousTextures[name] : null;
    // Source attachment bindings change on a history swap, but the shader's
    // named output layout does not. Rebuilding would repeat authored Fn setup.
    return previous ? [texture.uuid, previous.uuid].sort() : texture.uuid;
  };
  return {target, mrt, nodes, key: JSON.stringify([target.uuid,
    textures.map(texture => [attachmentIdentity(texture), texture.name, texture.format, texture.type]), signatures])};
}

/** A RenderPipeline supplies a material context for output transforms and
 * effect callbacks. Admit that exact source relationship, not arbitrary graph
 * contexts which can change the meaning of all implicit shader inputs.
 * The returned key is structural; ordinary uniform values remain live.
 */
export function inspectThreePipelineContext(three, renderer, material, object, effects = null) {
  const context = material.contextNode;
  if (context == null) return null;
  const sharedKey = effects?.contextKey(context);
  if (sharedKey !== undefined && sharedKey !== null) return sharedKey;
  if (context.value?.renderPipeline === undefined)
    return inspectThreeLightingContext(three, context, 'PASS') ?? 'empty-lighting-context';
  const pipeline = context.value?.renderPipeline, source = three.RenderPipeline?.prototype;
  const prototype = pipeline && Object.getPrototypeOf(pipeline);
  if (!source || !(pipeline instanceof three.RenderPipeline) ||
      prototype !== source && prototype !== three.PostProcessing?.prototype ||
      pipeline.renderer !== renderer || pipeline._quadMesh !== object || object.material !== material ||
      !(context instanceof three.ContextNode) || Object.getPrototypeOf(context) !== three.ContextNode.prototype ||
      context.node !== null || context.value !== pipeline._contextData ||
      context.getFlowContextData !== three.ContextNode.prototype.getFlowContextData ||
      ['render', '_update', '_updateContext'].some(key => pipeline[key] !== source[key]))
    fail('Native material contexts require the pinned RenderPipeline and its own output quad');
  const data = context.value, keys = new Set(['renderPipeline', 'renderPipelineState',
    'onBeforePipelineCallbacks', 'onAfterPipelineCallbacks', 'toneMapping', 'outputColorSpace']);
  if (Object.keys(data).some(key => !keys.has(key)) ||
      !Array.isArray(data.onBeforePipelineCallbacks) || !Array.isArray(data.onAfterPipelineCallbacks))
    fail('Native pipeline contexts do not admit custom context fields');
  if (effects?.inspectPipelineState) effects.inspectPipelineState(data.renderPipelineState);
  else if (data.renderPipelineState?.viewOffsetOwner !== null)
    fail('Native view offsets require the source texture-producer adapter');
  if (pipeline.outputColorTransform === true) {
    if (data.toneMapping !== undefined || data.outputColorSpace !== undefined)
      fail('The automatic source output transform must retain its source context');
  } else if (pipeline.outputColorTransform !== false || data.toneMapping !== pipeline._toneMapping ||
      data.outputColorSpace !== pipeline._outputColorSpace)
    fail('Explicit source output transforms must retain the pipeline tone mapping and color space');
  // Both pipeline and generated effect contexts already have a node ID.
  // Reading their lazy UUIDs here would advance the application's Math.random.
  return JSON.stringify([context.id, pipeline.outputColorTransform, pipeline._toneMapping, pipeline._outputColorSpace]);
}

export function inspectThreeNativePass(three, renderer, node) {
  const source = three.PassNode?.prototype, prototype = Object.getPrototypeOf(node);
  let ancestor = prototype, depth = 0;
  while (ancestor && ancestor !== source && ++depth <= 8) ancestor = Object.getPrototypeOf(ancestor);
  if (!source || !(node instanceof three.PassNode) || ancestor !== source ||
      ['setup', 'updateBefore', 'setSize'].some(key => typeof prototype[key] !== 'function' || node[key] !== prototype[key]) ||
      ['getTexture', 'getTextureNode', 'getPreviousTexture', 'getPreviousTextureNode', 'toggleTexture',
        'getLinearDepthNode', 'getViewZNode'].some(key => node[key] !== source[key]) ||
      ['getUpdateBeforeType', 'getUpdateType', 'getUpdateAfterType', 'updateReference']
        .some(key => node[key] !== three.Node.prototype[key]) ||
      node.updateBeforeType !== 'frame' || node.updateType !== 'none' || node.updateAfterType !== 'none')
    fail('Native scene passes require the source PassNode texture lifecycle and bounded prototype methods');
  // r186 PassNode forwards its root directly to renderer.render(). A mesh
  // pass keeps its existing parent transform and excludes its siblings.
  if (!(node.scene instanceof three.Scene) &&
      !(prototype === source && node.scene instanceof three.Mesh && Object.getPrototypeOf(node.scene) === three.Mesh.prototype))
    fail('Native scene passes require a source scene or a direct mesh root');
  inspectThreeNativeCamera(three, node.camera, 'PASS');
  if (node.scope !== three.PassNode.COLOR && node.scope !== three.PassNode.DEPTH)
    fail('Native scene passes require color or depth output');
  if (!node.renderTarget?.textures?.length || node.renderTarget.texture !== node._textures.output ||
      node.renderTarget.textures.some(texture => !Object.values(node._textures).includes(texture)))
    fail('Native scene passes require their own named color outputs');
  const histories = Object.entries(node._previousTextures), textures = new Set(node.renderTarget.textures);
  for (const [name, previous] of histories) {
    const current = node._textures[name], currentNode = node._textureNodes[name], previousNode = node._previousTextureNodes[name];
    // The source swaps color attachments and both PassMultipleTextureNode
    // references together. A cloned depth image is not a previous depth
    // attachment: PassNode.toggleTexture does not swap renderTarget.depthTexture.
    if (!node.renderTarget.textures.includes(current) || !(previous instanceof three.Texture) ||
        previous.isDepthTexture || previous.isRenderTargetTexture !== true ||
        previous.renderTarget !== node.renderTarget && !(node.renderTarget instanceof three.CubeRenderTarget &&
          previous instanceof three.CubeTexture && previous.renderTarget === null) ||
        textures.has(previous) || currentNode?.isPassMultipleTextureNode !== true ||
        previousNode?.isPassMultipleTextureNode !== true || currentNode.passNode !== node || previousNode.passNode !== node ||
        currentNode.textureName !== name || previousNode.textureName !== name ||
        currentNode.previousTexture !== false || previousNode.previousTexture !== true ||
        currentNode.value !== current || previousNode.value !== previous)
      fail('Native color histories require the source current and previous texture-node pair');
    textures.add(previous);
  }
  if (Object.keys(node._previousTextureNodes).some(name => node._previousTextures[name] === undefined))
    fail('Native color histories require their source previous textures');
  inspectThreeMRT(three, {getRenderTarget: () => node.renderTarget, getMRT: () => node._mrt,
    _device: renderer._device, backend: renderer.backend});
  inspectThreeLightingContext(three, node.contextNode, 'PASS');
  if (renderer.xr?.isPresenting)
    fail('Native scene passes do not yet admit XR output');
  if (histories.length) {
    if (typeof renderer._targets?.registerNativePass !== 'function')
      fail('Native color histories require the renderer target residency owner');
    nativePasses.set(node.renderTarget, node);
    renderer._targets.registerNativePass(node);
  }
  return true;
}

/** Source PassNode automatically follows the drawing buffer. Preserve earlier
 * accepted target generations across precisely that resize, and restore all
 * source temporary state when a recursive admission/callback throws.
 */
export function updateThreeNativePass(three, renderer, node, frame) {
  inspectThreeNativePass(three, renderer, node);
  const update = () => frame.updateBeforeNode(node);
  if ((frame.updateBeforeMap.get(node)?.frameId ?? 0) === frame.frameId) return update();
  const size = renderer.getDrawingBufferSize(new three.Vector2());
  const width = Math.floor(size.width * node._resolutionScale), height = Math.floor(size.height * node._resolutionScale);
  const scene = node.scene, camera = node.camera;
  const state = three.RendererUtils.saveRendererAndSceneState(renderer, scene), name = scene.name, mask = camera.layers.mask;
  const fields = Object.fromEntries(['autoClearColor', 'autoClearDepth', 'autoClearStencil',
    'transparent', 'opaque', 'lighting', 'contextNode'].map(key => [key, renderer[key]]));
  try {
    if (Object.getPrototypeOf(node) === three.PassNode.prototype)
      return renderer._targets.withNativePassResize(node.renderTarget, width, height, update);
    // Stereo/composite passes compute their own target sizes in retained source
    // code. Preserve every accepted eye/output generation across that update,
    // just as for ordinary target-producing effects. Actual explicit disposal
    // still invalidates queued uses through the existing owner.
    const targets = inspectThreeNativeEffectTargets(three, node, (code, message) => fail(message, code));
    return renderer._targets.withNativeEffectTargets(targets, update);
  }
  catch (error) {
    camera.layers.mask = mask; scene.name = name;
    Object.assign(renderer, fields);
    three.RendererUtils.restoreRendererAndSceneState(renderer, scene, state);
    throw error;
  }
}
