/** Internal draw encoding shared by direct passes and persistent render bundles.
 * Inputs are already admitted, source-ordered commands from animation_render.
 * Never inspect scene objects, CPU array values, or source version counters here.
 *
 * A cache belongs to ONE device, attachment layout and uniform/storage arena.
 * Its key contains every recorded pipeline, binding, offset and draw parameter.
 * Buffer contents, camera/light uniforms, viewport and attachments are NOT baked.
 * The caller still validates inputs, writes current data and submits each frame.
 * WebGPU validation/loss handling belongs to that caller's error scopes.
 */
import {hasAnimationStencil} from './animation_raster.mjs';
// A late hook can retain bindings from any draw, even if it throws. The
// renderer reuses its command array, so exposure lasts for that array's life.
const exposedCommands = new WeakSet();
export function exposeAnimationCommands(commands) { exposedCommands.add(commands); return commands; }
export function canRecycleNodeBindings(commands) { return !exposedCommands.has(commands); }

const blended = record => record.alphaMode === 'BLEND' || record.blended === true;
const nodeOffsets = binding => binding.offsets ?? (binding.offset === null ? [] : [binding.offset]);
const fixedOffset = (command, index, stride) => command.uniformOffset ?? index * stride;
/** One program draw, including offscreen shadow and transmission passes.
 * The caller drops the previous command whenever the pass is interrupted. */
export function encodeAnimationProgramDraw(encoder, command, prior = null) {
  // setPipeline retains the bound resources. Compare actual GPU handles
  // and offsets even when adjacent draws use different pipelines.
  if (prior?.pipeline !== command.pipeline) encoder.setPipeline(command.pipeline);
  if (command.nodeProgram) {
    for (let group = 0; group < command.nodeProgram.groups.length; group++) {
      const binding = command.nodeProgram.groups[group], offsets = nodeOffsets(binding);
      const previous = prior?.nodeProgram.groups[group];
      if (!previous || binding.group !== previous.group || !sameSequence(offsets, nodeOffsets(previous)))
        encoder.setBindGroup(group, binding.group, offsets);
    }
  } else {
    const {group, offset} = command.program, textures = command.record.textureGroup;
    // Each packed uniform slice belongs to this use, even on a shared page.
    encoder.setBindGroup(0, group, [offset]);
    if (textures && textures !== prior?.record.textureGroup) encoder.setBindGroup(1, textures);
  }
  for (let slot = 0; slot < command.vertexBuffers.length; slot++)
    if (!prior || command.vertexBuffers[slot] !== prior.vertexBuffers[slot]) encoder.setVertexBuffer(slot, command.vertexBuffers[slot]);
  const pointRuns = command.program?.pointRuns;
  if (pointRuns != null) {
    for (let run = 0; run < pointRuns.length; run += 2) encoder.draw(6, pointRuns[run + 1], 0, pointRuns[run]);
    return pointRuns.length / 2;
  }
  const indirect = command.nodeProgram && command.nodeIndirect;
  if (command.indexBuffer) {
    if (!prior || prior.program?.pointRuns || command.indexBuffer !== prior.indexBuffer || command.indexFormat !== prior.indexFormat)
      encoder.setIndexBuffer(command.indexBuffer, command.indexFormat);
    if (indirect) for (const offset of indirect.offsets) encoder.drawIndexedIndirect(indirect.buffer, offset);
    else encoder.drawIndexed(command.count, command.instanceCount, command.first, 0, command.firstInstance ?? 0);
  } else if (indirect) {
    for (const offset of indirect.offsets) encoder.drawIndirect(indirect.buffer, offset);
  } else encoder.draw(command.count, command.instanceCount, command.first, command.firstInstance ?? 0);
  return indirect ? indirect.offsets.length : 1;
}
function compatible(a, b) {
  return !a.program && !b.program && !a.nodeProgram && !b.nodeProgram &&
    !a.cullIndirect && !b.cullIndirect &&
    a.instanceCount == null && b.instanceCount == null &&
    !blended(b.record) && a.pipeline === b.pipeline && a.lightGroup === b.lightGroup &&
    a.first === b.first && a.count === b.count &&
    a.vertexBuffers.length === b.vertexBuffers.length &&
    a.vertexBuffers.every((buffer, i) => buffer === b.vertexBuffers[i]) &&
    a.indexBuffer === b.indexBuffer && a.indexFormat === b.indexFormat &&
    a.record.surfaceBuffer === b.record.surfaceBuffer &&
    a.record.textureGroup === b.record.textureGroup;
}

/** Execute one already-selected physical command/run. Used by the backend's
 * observable draw operation and the direct path, with identical GPU bindings. */
export function encodeAnimationDrawCommand(encoder, command, {bindGroup, lightGroup, stride, instancing}, index, instances = 1, previous = null) {
  if (command.nodeProgram || command.program) {
    const sameKind = command.nodeProgram ? previous?.nodeProgram : previous?.program;
    return encodeAnimationProgramDraw(encoder, command, sameKind ? previous : null);
  }
  const {record, first, count, pipeline} = command;
  const native = command.instanceCount != null, offset = fixedOffset(command, index, stride);
  const prior = previous && !previous.nodeProgram && !previous.program && previous.pipeline === pipeline ? previous.record : null;
  if (!prior) encoder.setPipeline(pipeline);
  // Only the storage arena selects its row through firstInstance. Dynamic
  // uniform offsets and native instance bindings must follow each command.
  if (!prior || !instancing || native || previous.instanceCount != null)
    encoder.setBindGroup(0, native ? command.instanceBindGroup : bindGroup,
      instancing && !native ? [] : [offset]);
  for (let slot = 0; slot < command.vertexBuffers.length; slot++) encoder.setVertexBuffer(slot, command.vertexBuffers[slot]);
  if (record.surfaceBuffer) encoder.setVertexBuffer(1, record.surfaceBuffer);
  if (record.textureGroup && record.textureGroup !== prior?.textureGroup)
    encoder.setBindGroup(1, record.textureGroup);
  if (record.lit && (!prior?.lit || !!record.textureGroup !== !!prior.textureGroup ||
      previous.lightGroup !== command.lightGroup))
    encoder.setBindGroup(record.textureGroup ? 2 : 1, command.lightGroup ?? lightGroup);
  if (command.cullIndirect) {
    if (command.indexBuffer) {
      encoder.setIndexBuffer(command.indexBuffer, command.indexFormat);
      encoder.drawIndexedIndirect(command.cullIndirect.buffer, command.cullIndirect.offset);
    } else {
      encoder.drawIndirect(command.cullIndirect.buffer, command.cullIndirect.offset);
    }
    return 1;
  }
  const firstInstance = native ? command.firstInstance ?? 0 : instancing ? offset / stride : 0;
  if(native && command.instanceSpans){
    const spans=command.instanceSpans;
    if(command.indexBuffer)encoder.setIndexBuffer(command.indexBuffer,command.indexFormat);
    for(let i=0;i<spans.length;i+=2){
      if(command.indexBuffer)encoder.drawIndexed(count,spans[i+1],first,0,spans[i]);
      else encoder.draw(count,spans[i+1],first,spans[i]);
    }
    return spans.length/2;
  }
  if (command.indexBuffer) {
    encoder.setIndexBuffer(command.indexBuffer, command.indexFormat);
    encoder.drawIndexed(count, native ? command.instanceCount : instances, first, 0, firstInstance);
  } else encoder.draw(count, native ? command.instanceCount : instances, first, firstInstance);
  return 1;
}

/** State never crosses a span, executeBundles, or an observed draw. Only
 * adjacent commands of the same kind can share bindings. */
export function encodeAnimationDraws(encoder, commands, length, parameters) {
  const {instancing, stride, start = 0, operations = null, onlyCullIndirect = false, drawViewports} = parameters;
  let calls = 0, previous = null, viewport = null;
  const end = start + length;
  for (let i = start; i < end;) {
    const command = commands[i];
    if (onlyCullIndirect && !command.cullIndirect) { i++; continue; }
    // Empty native draws still run source updates but issue no GPU command.
    if (command.nodeProgram && ((!command.nodeIndirect && command.count === 0) ||
        command.instanceCount === 0 || command.nodeIndirect?.skip)) { i++; continue; }
    // A fully trimmed range starts at the original end. Keep authored
    // zero-count draws and observable program operations unchanged.
    if (!command.nodeProgram && !command.program?.pointRuns && command.instanceCount === 0 && command.firstInstance > 0) {
      i++; continue;
    }
    if (drawViewports && !sameSequence(viewport, drawViewports[i])) {
      viewport = drawViewports[i];
      encoder.setViewport(...viewport);
    }
    let instances = 1;
    if (!drawViewports && !command.nodeProgram && !command.program && !command.cullIndirect && instancing && command.instanceCount == null && !blended(command.record))
      while (i + instances < end && compatible(command, commands[i + instances]) &&
          fixedOffset(commands[i + instances], i + instances, stride) === fixedOffset(command, i, stride) + instances * stride) instances++;
    if (operations && command.source && !operations.canEncodeDirectly?.()) {
      exposeAnimationCommands(commands);
      calls += operations.backend.draw(operations.backend._drawObject(commands, i, instances, parameters), encoder, command, parameters, i, instances);
      previous = null;
    } else {
      calls += encodeAnimationDrawCommand(encoder, command, parameters, i, instances, previous);
      previous = command;
    }
    i += instances;
  }
  return calls;
}
function snapshot(command, lightGroup) {
  return {pipeline: command.pipeline, first: command.first, count: command.count,
    instanceCount: command.instanceCount, instanceBindGroup: command.instanceBindGroup,
    // firstInstance and count are baked into every draw. A mutable span
    // array reused for another view must not rewrite the cache key.
    instanceSpans:command.instanceSpans?.slice()??null,
    uniformOffset: command.uniformOffset ?? null,
    vertexBuffers: command.vertexBuffers.slice(), indexBuffer: command.indexBuffer,
    indexFormat: command.indexFormat, surfaceBuffer: command.record.surfaceBuffer,
    textureGroup: command.record.textureGroup, lit: command.record.lit,
    lightGroup: command.record.lit ? command.lightGroup ?? lightGroup : null,
    blend: blended(command.record),
    // Plans are immutable, owned snapshots; never retain a live index reader.
    pointRuns: command.program?.pointRuns ?? null,
    indirectBuffer: command.nodeIndirect?.buffer ?? null,
    indirectOffsets: command.nodeIndirect?.offsets ?? null,
    indirectSkip: command.nodeIndirect?.skip ?? false,
    nodeGroups: command.nodeProgram?.groups.map(binding => ({group: binding.group, offsets: [...nodeOffsets(binding)]})) ?? null,
    programGroup: command.program?.group ?? null, programOffset: command.program?.offset ?? null, firstInstance: command.firstInstance ?? 0};
}
function sameSequence(a, b) {
  if (a === b) return true;
  if (a == null || b == null || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}
function sameNodeGroups(a, b) {
  return a == null ? b == null : b != null && a.length === b.length &&
    a.every((binding, index) => binding.group === b[index].group && sameSequence(binding.offsets, nodeOffsets(b[index])));
}
function matches(recorded, commands, length, lightGroup, start) {
  if (recorded.length !== length) return false;
  for (let i = 0; i < length; i++) {
    const a = recorded[i], b = commands[start + i], r = b.record;
    if (a.pipeline !== b.pipeline || a.first !== b.first || a.count !== b.count ||
        a.instanceCount !== b.instanceCount || a.instanceBindGroup !== b.instanceBindGroup ||
        a.uniformOffset !== (b.uniformOffset ?? null) ||
        a.indexBuffer !== b.indexBuffer || a.indexFormat !== b.indexFormat ||
        a.surfaceBuffer !== r.surfaceBuffer || a.textureGroup !== r.textureGroup ||
        a.lit !== r.lit || a.lightGroup !== (r.lit ? b.lightGroup ?? lightGroup : null) ||
        a.blend !== blended(r) || a.vertexBuffers.length !== b.vertexBuffers.length ||
        a.programGroup !== (b.program?.group ?? null) || a.programOffset !== (b.program?.offset ?? null) ||
        a.firstInstance !== (b.firstInstance ?? 0) ||
        !sameSequence(a.instanceSpans,b.instanceSpans??null) ||
        a.indirectBuffer !== (b.nodeIndirect?.buffer ?? null) ||
        a.indirectSkip !== (b.nodeIndirect?.skip ?? false) ||
        !sameSequence(a.indirectOffsets, b.nodeIndirect?.offsets ?? null) ||
        !sameNodeGroups(a.nodeGroups, b.nodeProgram?.groups) ||
        !sameSequence(a.pointRuns, b.program?.pointRuns ?? null))
      return false;
    for (let slot = 0; slot < a.vertexBuffers.length; slot++)
      if (a.vertexBuffers[slot] !== b.vertexBuffers[slot]) return false;
  }
  return true;
}

const INDEX_FORMAT_CODE = {uint16: 1, uint32: 2};
function mixU32(h, v) {
  return Math.imul((h ^ (v | 0)) >>> 0, 0x01000193) >>> 0;
}
function createObjectIdTable() {
  const ids = new WeakMap();
  let nextId = 1;
  return obj => {
    if (obj == null || (typeof obj !== 'object' && typeof obj !== 'function')) return 0;
    let id = ids.get(obj);
    if (id === undefined) { id = nextId++; ids.set(obj, id); }
    return id;
  };
}
function hashBundleKey(commands, length, lightGroup, start, idOf) {
  let h = 0x811c9dc5;
  h = mixU32(h, start);
  h = mixU32(h, length);
  for (let i = 0; i < length; i++) {
    const b = commands[start + i], r = b.record;
    h = mixU32(h, idOf(b.pipeline));
    h = mixU32(h, b.first ?? 0);
    h = mixU32(h, b.count ?? 0);
    h = mixU32(h, b.instanceCount == null ? -1 : b.instanceCount);
    h = mixU32(h, idOf(b.instanceBindGroup));
    h = mixU32(h, b.uniformOffset ?? -1);
    h = mixU32(h, idOf(b.indexBuffer));
    h = mixU32(h, INDEX_FORMAT_CODE[b.indexFormat] ?? 0);
    h = mixU32(h, idOf(r.surfaceBuffer));
    h = mixU32(h, idOf(r.textureGroup));
    h = mixU32(h, (r.lit ? 1 : 0) | (blended(r) ? 2 : 0) | (b.nodeIndirect?.skip ? 4 : 0));
    h = mixU32(h, r.lit ? idOf(b.lightGroup ?? lightGroup) : 0);
    h = mixU32(h, b.vertexBuffers.length);
    for (let slot = 0; slot < b.vertexBuffers.length; slot++) h = mixU32(h, idOf(b.vertexBuffers[slot]));
    h = mixU32(h, idOf(b.program?.group));
    h = mixU32(h, b.program?.offset ?? -1);
    h = mixU32(h, b.firstInstance ?? 0);
    const pr = b.program?.pointRuns;
    if (pr != null) {
      h = mixU32(h, pr.length);
      for (let k = 0; k < pr.length; k++) h = mixU32(h, pr[k]);
    }
    const ind = b.nodeIndirect;
    if (ind != null) {
      h = mixU32(h, idOf(ind.buffer));
      const offs = ind.offsets;
      if (offs != null) {
        h = mixU32(h, offs.length);
        for (let k = 0; k < offs.length; k++) h = mixU32(h, offs[k]);
      }
    }
    const ng = b.nodeProgram?.groups;
    if (ng != null) {
      h = mixU32(h, ng.length);
      for (let g = 0; g < ng.length; g++) {
        h = mixU32(h, idOf(ng[g].group));
        const offs = nodeOffsets(ng[g]);
        h = mixU32(h, offs.length);
        for (let k = 0; k < offs.length; k++) h = mixU32(h, offs[k]);
      }
    }
  }
  return h;
}

/** Bounded MRU schedules indexed by O(1) WeakMap-ID FNV-1a hash buckets with
 * exact structural collision verification. At most maxBundles * maxDraws
 * logical draw descriptions are retained. Native command memory is
 * implementation-owned and cannot honestly be charged as an exact byte count.
 * No GPU buffer is owned.
 *
 * clear() drops references before mesh/resource retirement; dispose() also
 * prohibits further execution. A device replacement needs a NEW cache/renderer.
 * Failed recording/execution never inserts an entry or retries the draw directly.
 */
export function createAnimationRenderBundleCache(device, {
  format, colorFormats = format === null ? [] : [format], depthFormat, sampleCount, bindGroup, stride, instancing = false,
  maxBundles = 4, maxDraws = 1024, label = 'f3d-draw-bundle',
}) {
  if (typeof device?.createRenderBundleEncoder !== 'function')
    throw new TypeError('Render bundles require a WebGPU bundle encoder');
  if (!Number.isSafeInteger(maxBundles) || maxBundles < 1 || maxBundles > 64 ||
      !Number.isSafeInteger(maxDraws) || maxDraws < 1 || maxDraws > 65536)
    throw new RangeError('Invalid render bundle cache capacity');
  const descriptor = {label, colorFormats: colorFormats.slice(), sampleCount,
    ...(depthFormat === null ? {} : {depthStencilFormat: depthFormat}),
    depthReadOnly: false, stencilReadOnly: !hasAnimationStencil(depthFormat)};
  const idOf = createObjectIdTable();
  const lru = new Set();
  const buckets = new Map();
  let recent = null;
  let disposed = false, cachedDraws = 0;
  let builds = 0, reuses = 0, executions = 0, evictions = 0, encodedDrawCalls = 0;
  const parameters = {bindGroup, stride, instancing, lightGroup: null};
  function removeEntryFromBucket(entry) {
    const bucket = buckets.get(entry.hash);
    if (!bucket) return;
    const idx = bucket.indexOf(entry);
    if (idx >= 0) bucket.splice(idx, 1);
    if (bucket.length === 0) buckets.delete(entry.hash);
  }
  function clear() { recent = null; lru.clear(); buckets.clear(); cachedDraws = 0; }
  return Object.freeze({
    // Initial installation preserves program-only recordings. Growing the
    // arena replaces a binding captured by bundles, even for identical draws.
    installDrawGroup(group, previous = undefined) {
      if (disposed || !group || parameters.bindGroup !== previous) throw new Error('Invalid fixed draw group installation');
      if (previous) clear();
      parameters.bindGroup = group;
    },
    execute(pass, commands, length, lightGroup, start = 0, operations = null) {
      if (disposed) throw new Error('Render bundle cache is disposed');
      if (!Number.isSafeInteger(length) || length < 0 || length > maxDraws ||
          !Number.isSafeInteger(start) || start < 0 || start + length > maxDraws || start + length > commands.length)
        throw new RangeError('Render bundle draw list exceeds capacity');
      // Empty frames still run attachment load/store operations in the caller.
      // They do not allocate a bundle or disturb the pass's binding state.
      if (length === 0) return 0;
      // Repeated frames need one exact comparison. Only hash the schedule
      // when a different recording might be needed.
      let hit = recent?.start === start && matches(recent.commands, commands, length, lightGroup, start)
        ? recent : null;
      const hash = hit ? hit.hash : hashBundleKey(commands, length, lightGroup, start, idOf);
      const bucket = !hit && buckets.get(hash);
      if (bucket) {
        for (let i = bucket.length - 1; i >= 0; i--) {
          const cand = bucket[i];
          if (cand !== recent && cand.start === start && matches(cand.commands, commands, length, lightGroup, start)) {
            hit = cand;
            break;
          }
        }
      }
      if (hit) {
        if (operations) operations.backend.addBundle(operations.context, hit.bundle, pass);
        else pass.executeBundles([hit.bundle]);
        if (hit !== recent && lru.delete(hit)) { lru.add(hit); recent = hit; }
        reuses++; executions++;
        return hit.drawCalls;
      }
      parameters.lightGroup = lightGroup; parameters.start = start; parameters.operations = operations;
      let bundle, drawCalls;
      try {
        const encoder = operations ? operations.backend.beginBundle(operations.context, device, descriptor)
          : device.createRenderBundleEncoder(descriptor);
        drawCalls = encodeAnimationDraws(encoder, commands, length, parameters);
        bundle = operations ? operations.backend.finishBundle(operations.context, encoder, {label}) : encoder.finish({label});
      } finally { parameters.lightGroup = null; parameters.operations = null; }
      // Capture independent data, not the renderer's reused command objects.
      const recorded = [];
      for (let i = start; i < start + length; i++) recorded.push(snapshot(commands[i], lightGroup));
      if (operations) operations.backend.addBundle(operations.context, bundle, pass);
      else pass.executeBundles([bundle]);
      if (lru.size === maxBundles) {
        const oldest = lru.values().next().value;
        lru.delete(oldest);
        removeEntryFromBucket(oldest);
        cachedDraws -= oldest.commands.length;
        evictions++;
      }
      const entry = {hash, commands: recorded, bundle, drawCalls, start};
      lru.add(entry); recent = entry;
      // Eviction can remove the final member of this very bucket.
      const live = buckets.get(hash);
      if (live) live.push(entry);
      else buckets.set(hash, [entry]);
      cachedDraws += recorded.length;
      builds++; executions++; encodedDrawCalls += drawCalls;
      return drawCalls;
    },
    clear,
    dispose() { disposed = true; clear(); },
    get diagnostics() {
      return Object.freeze({builds, reuses, executions, evictions, encodedDrawCalls,
        cachedBundles: lru.size,
        cachedDraws,
        maxBundles, maxDraws});
    },
  });
}

/**
 * Tile-Based Deferred Renderer (TBDR) attachment storeOp optimizer for Apple
 * Silicon & mobile WebGPU GPUs: avoids flushing transient MSAA or depth buffers
 * out of on-chip tile memory to DRAM when resolved or not read by later passes.
 */
export function tbdrAttachmentStoreOp({hasResolveTarget = false, isTransient = false, requiresReadback = false} = {}) {
  return (hasResolveTarget || isTransient) && !requiresReadback ? 'discard' : 'store';
}

export function createTbdrColorAttachment({
  view,
  resolveTarget = null,
  loadOp = 'clear',
  clearValue = {r: 0, g: 0, b: 0, a: 1},
  isTransient = false,
  requiresReadback = false,
}) {
  const attachment = {
    view,
    loadOp,
    storeOp: tbdrAttachmentStoreOp({hasResolveTarget: resolveTarget != null, isTransient, requiresReadback}),
  };
  if (loadOp === 'clear') attachment.clearValue = clearValue;
  if (resolveTarget != null) attachment.resolveTarget = resolveTarget;
  return attachment;
}

export function createTbdrDepthAttachment({
  view,
  loadOp = 'clear',
  depthClearValue = 1.0,
  isTransient = true,
  requiresReadback = false,
  hasStencil = false,
  stencilLoadOp = 'clear',
  stencilClearValue = 0,
}) {
  const storeOp = tbdrAttachmentStoreOp({isTransient, requiresReadback});
  const attachment = {
    view,
    depthLoadOp: loadOp,
    depthStoreOp: storeOp,
  };
  if (loadOp === 'clear') attachment.depthClearValue = depthClearValue;
  if (hasStencil) {
    attachment.stencilLoadOp = stencilLoadOp;
    attachment.stencilStoreOp = storeOp;
    if (stencilLoadOp === 'clear') attachment.stencilClearValue = stencilClearValue;
  }
  return attachment;
}

/**
 * Creates a depth-only Early-Z prepass descriptor + companion main-pass depth
 * state configuration (`depthWriteEnabled: false`, `depthCompare: 'equal'` or
 * `'less-equal'` / `'greater-equal'` for reversed-Z) to eliminate fragment
 * overdraw on complex PBR scenes.
 */
export function createEarlyZDepthPrepassConfig({depthView, reversedZ = false, hasStencil = false}) {
  const clearDepth = reversedZ ? 0.0 : 1.0;
  const prepassDescriptor = {
    colorAttachments: [],
    depthStencilAttachment: createTbdrDepthAttachment({
      view: depthView,
      loadOp: 'clear',
      depthClearValue: clearDepth,
      isTransient: false, // Must survive into main opaque shading pass
      requiresReadback: true,
      hasStencil,
    }),
  };
  const mainOpaqueDepthState = Object.freeze({
    depthWriteEnabled: false,
    depthCompare: reversedZ ? 'greater-equal' : 'less-equal',
  });
  const mainPassDepthAttachment = createTbdrDepthAttachment({
    view: depthView,
    loadOp: 'load',
    isTransient: true, // Can now be discarded on TBDR after opaque shading finishes
    requiresReadback: false,
    hasStencil,
    stencilLoadOp: 'load',
  });
  return Object.freeze({prepassDescriptor, mainOpaqueDepthState, mainPassDepthAttachment});
}

function samePassState(a, b) {
  const x = a.blendConstant, y = b.blendConstant;
  return (a.stencilReference ?? null) === (b.stencilReference ?? null) &&
    (x == null ? y == null : y != null && x.every((value, index) => value === y[index]));
}
/** Pass-only state is live, never recorded into a bundle. Contiguous runs retain
 * source order and original arena indices. Changing values reuses structurally
 * identical bundles; changing run boundaries creates bounded new schedules.
 */
export function encodeAnimationRenderSpans(pass, commands, length, parameters, cache = null) {
  let calls = 0, activeQuery = null;
  const queryIndices = parameters.queryIndices;
  const first = parameters.start ?? 0, limit = first + length;
  for (let start = first; start < limit;) {
    const command = commands[start];
    const query = queryIndices?.[start] ?? null;
    if (query !== activeQuery) {
      if (activeQuery !== null) pass.endOcclusionQuery();
      if (query !== null) pass.beginOcclusionQuery(query);
      activeQuery = query;
    }
    // A native direct draw must stay outside adjacent BundleGroups. Implicit
    // recording changes both Inspector events and WebKit MSAA rasterization.
    const direct = command.source?.nodeDirect === true;
    let end = start + 1;
    while (end < limit && (!cache || (commands[end].source?.nodeDirect === true) === direct) &&
        samePassState(command, commands[end]) && (queryIndices?.[end] ?? null) === query) end++;
    if (command.blendConstant != null) pass.setBlendConstant(command.blendConstant);
    if (command.stencilReference != null) pass.setStencilReference(command.stencilReference);
    calls += cache && !direct ? cache.execute(pass, commands, end - start, parameters.lightGroup, start, parameters.operations)
      : encodeAnimationDraws(pass, commands, end - start, {...parameters, start});
    start = end;
  }
  if (activeQuery !== null) pass.endOcclusionQuery();
  return calls;
}
