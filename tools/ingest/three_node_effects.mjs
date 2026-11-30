/** Native target-producing node lifecycles. The source effect owns its graph,
 * materials and passes; the renderer owns execution and target generations.
 * This protocol does not select effects by class name or replace their shaders.
 */
import {withThreeNativeComputePrerequisites} from './three_node_shadows.mjs';

/** Inspect the producer's finite private target fields without running getters.
 * Scene-pass subclasses and texture effects use the same generation owner. */
export function inspectThreeNativeEffectTargets(three, node, fail, maxTargets = 64) {
  const targets = new Set();
  const add = value => {
    if (!(value instanceof three.RenderTarget)) return;
    if (targets.size >= maxTargets && !targets.has(value)) fail('LIMIT', 'Native effect target capacity exceeded');
    targets.add(value);
  };
  for (const descriptor of Object.values(Object.getOwnPropertyDescriptors(node))) {
    const value = descriptor.value;
    if (Array.isArray(value)) {
      if (value.length > 8192) fail('LIMIT', 'Native effect resource arrays exceed their inspection capacity');
      for (const item of Object.values(Object.getOwnPropertyDescriptors(value))) add(item.value);
    } else add(value);
  }
  return [...targets];
}

export function createThreeNodeEffects(three, renderer, {fail, maxTargets = 64} = {}) {
  if (typeof fail !== 'function' || !Number.isSafeInteger(maxTargets) || maxTargets < 1)
    throw new TypeError('Expected native effect limits and an admission error factory');
  let producers = new WeakMap(), sharedContexts = new WeakMap(), pipelineStates = new WeakMap(), contextSerial = 0;
  const frameUpdates = new WeakMap();
  // PassTextureNode is intentionally not a public namespace export. Its
  // retained TSL factory supplies the exact constructor/prototype identity.
  let passTexturePrototype;

  function inspectRTT(node) {
    const source = three.RTTNode?.prototype, target = Object.getOwnPropertyDescriptor(node, 'renderTarget')?.value;
    if (!source || node.constructor !== three.RTTNode || Object.getPrototypeOf(node) !== source ||
        node.isRTTNode !== true || Object.hasOwn(node, 'value') || Object.hasOwn(node, 'autoResize') ||
        ['setup', 'clone', 'updateBefore', 'setSize', 'setResolutionScale', 'getResolutionScale', 'dispose']
          .some(key => node[key] !== source[key]) || node.update !== three.TextureNode.prototype.update ||
        !(target instanceof three.RenderTarget) || node.value !== target.texture ||
        !(target.texture instanceof three.Texture) || target.texture.isRenderTargetTexture !== true ||
        target.texture.renderTarget !== target)
      fail('PASS', 'Native render-to-texture nodes require the retained RTT lifecycle and their own output attachment');
    return target;
  }

  function inspectProducer(node) {
    const rtt = node?.isRTTNode === true || typeof three.RTTNode === 'function' && node instanceof three.RTTNode;
    const rttTarget = rtt ? inspectRTT(node) : null;
    if (!(node instanceof three.Node) || node.isPassNode === true ||
        node.updateBeforeType !== 'frame' || !(rtt ? ['none', 'object'] : ['none']).includes(node.updateType) || node.updateAfterType !== 'none' ||
        typeof node.updateBefore !== 'function' || node.updateBefore === three.Node.prototype.updateBefore ||
        ['getUpdateBeforeType', 'getUpdateType', 'getUpdateAfterType'].some(key => node[key] !== three.Node.prototype[key]) ||
        node.updateReference !== (rtt ? three.TextureNode.prototype : three.Node.prototype).updateReference)
      fail('PASS', 'Native texture-producing effects require an ordinary source NodeFrame lifecycle');
    const targets = rtt ? [rttTarget] : inspectThreeNativeEffectTargets(three, node, fail, maxTargets);
    if (!targets.length) fail('PASS', 'Native texture-producing effects must own their render targets');
    let record = producers.get(node);
    if (!record) { record = {outputs: new Set(), targets}; producers.set(node, record); }
    record.targets = targets;
    // RTT is itself the sampled TextureNode. Its retained updateReference()
    // deduplicates NodeFrame work by the output texture, not by the node.
    record.reference = rtt ? rttTarget.texture : node;
    if (rtt) record.outputs.add(rttTarget.texture);
    for (const texture of record.outputs) {
      const target = texture.renderTarget;
      if (!targets.includes(target) || !(target.textures.includes(texture) || target.depthTexture === texture))
        fail('PASS', 'An effect output must remain an attachment of its producer-owned target');
    }
    return record;
  }

  function inspectTexture(node) {
    passTexturePrototype ??= Object.getPrototypeOf(three.TSL.passTexture(null, null));
    if (Object.getPrototypeOf(node) !== passTexturePrototype ||
        node.setup !== passTexturePrototype.setup || node.clone !== passTexturePrototype.clone ||
        !(node.value instanceof three.Texture) || node.value.isRenderTargetTexture !== true)
      fail('PASS', 'Native effect outputs require the source PassTextureNode and a target-owned texture');
    const record = inspectProducer(node.passNode), target = node.value.renderTarget;
    if (!record.targets.includes(target) || !(target.textures.includes(node.value) || target.depthTexture === node.value))
      fail('PASS', 'A pass texture must belong to a target owned by its producer');
    record.outputs.add(node.value);
  }

  function installBuilder(builder) {
    const sourceSharedContext = builder.getSharedContext, sourceBuild = builder.build, states = new Set();
    let claimState = null;
    const captureState = state => {
      const owner = state.viewOffsetOwner;
      if (pipelineStates.has(state) && pipelineStates.get(state) !== owner &&
          !(pipelineStates.get(state) === null && claimState === state))
        fail('PASS', 'A source pipeline cannot replace its captured view-offset owner');
      pipelineStates.set(state, owner);
    };
    builder.getSharedContext = function (...args) {
      const value = sourceSharedContext.apply(this, args);
      // Keep the exact object returned by the retained builder. Contexts
      // invented by an application never acquire this construction provenance.
      sharedContexts.set(value, {id: ++contextSerial, entries: Object.entries(value)});
      const state = value.renderPipelineState;
      if (state) {
        states.add(state);
        if (state.viewOffsetOwner != null) captureState(state);
      }
      return value;
    };
    builder.build = function (...args) {
      // A composed effect can build its inner material later. Match the source
      // prebuild context precedence before any material/node setup executes.
      const context = {...this.context};
      for (const node of [renderer.contextNode, this.material?.contextNode])
        if (node?.isContextNode) Object.assign(context, three.ContextNode.prototype.getFlowContextData.call(node));
      const state = context.renderPipelineState;
      if (state && pipelineStates.has(state) && pipelineStates.get(state) !== state.viewOffsetOwner)
        fail('PASS', 'A source pipeline cannot replace its captured view-offset owner');
      claimState = state?.viewOffsetOwner === null ? state : null;
      try {
        const result = sourceBuild.apply(this, args);
        // Temporal reprojection claims after getSharedContext; TRAA claims
        // before it. Only a genuine build entered with empty state may make
        // that first claim, and later non-null owner identity remains sealed.
        for (const state of states) captureState(state);
        return result;
      } finally { claimState = null; }
    };
  }

  function inspectPipelineState(state, code = 'PASS') {
    const owner = state?.viewOffsetOwner, captured = state && pipelineStates.get(state);
    if (owner === null && (captured === undefined || captured === null)) return;
    // The effect claims this shared state while constructing its source graph,
    // before its PassTextureNode registers the producer. Runtime inspection
    // requires both relationships; assigning a lookalike context is insufficient.
    if (!owner || owner !== captured || !producers.has(owner))
      fail(code, 'Native view offsets require the captured texture producer and source pipeline state');
    inspectProducer(owner);
  }

  function contextKey(context) {
    const record = context && sharedContexts.get(context.value);
    if (!record) return null;
    if (!(context instanceof three.ContextNode) || Object.getPrototypeOf(context) !== three.ContextNode.prototype ||
        context.node !== null || context.getFlowContextData !== three.ContextNode.prototype.getFlowContextData ||
        Object.keys(context.value).length !== record.entries.length ||
        record.entries.some(([key, value]) => context.value[key] !== value))
      fail('PASS', 'A generated shared context must retain its source construction values');
    if (context.value.renderPipelineState) inspectPipelineState(context.value.renderPipelineState);
    return JSON.stringify(['source-shared-context', context.uuid, record.id]);
  }

  function update(node, frame) {
    const record = inspectProducer(node);
    const sourceUpdate = frameUpdates.get(frame) ?? frame.updateBeforeNode;
    const run = () => withThreeNativeComputePrerequisites(renderer, () => sourceUpdate.call(frame, node));
    if (frame.updateBeforeMap.get(record.reference)?.frameId === frame.frameId) return run();
    if (typeof renderer._targets?.withNativeEffectTargets !== 'function')
      fail('PASS', 'Native effects require the renderer target-generation owner');
    const state = three.RendererUtils.saveRendererState(renderer);
    const fields = Object.fromEntries(['autoClearColor', 'autoClearDepth', 'autoClearStencil',
      'transparent', 'opaque', 'lighting', 'contextNode'].map(key => [key, renderer[key]]));
    const textures = Object.values(Object.getOwnPropertyDescriptors(node)).map(descriptor => descriptor.value)
      .filter(value => value instanceof three.Texture && renderer._targets.isDetachedColorTexture?.(value));
    const outer = !frameUpdates.has(frame);
    if (outer) {
      // Retained composites can update another producer directly through the
      // NodeFrame. Keep its source update/deduplication while giving inspected
      // nested producers the same generation scopes as scheduled producers.
      frameUpdates.set(frame, sourceUpdate);
      frame.updateBeforeNode = function (child) {
        return producers.has(child) ? update(child, this) : sourceUpdate.call(this, child);
      };
    }
    try {
      return renderer._targets.withNativeEffectTargets(record.targets, () => textures.length
        ? renderer._getSampledTextureInputs().withNativeEffectTextures(textures, run) : run());
    }
    catch (error) {
      Object.assign(renderer, fields);
      three.RendererUtils.restoreRendererState(renderer, state);
      throw error;
    } finally { if (outer) { frame.updateBeforeNode = sourceUpdate; frameUpdates.delete(frame); } }
  }

  return {
    inspectTexture, inspectRenderToTexture: inspectProducer, installBuilder, contextKey, inspectPipelineState,
    owns: node => producers.has(node), update,
    dispose() { producers = new WeakMap(); sharedContexts = new WeakMap(); pipelineStates = new WeakMap(); },
  };
}
