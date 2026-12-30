/** F3D graphics pipelines for native WGSL node programs. Bindings follow the
 * pinned builder's groups directly, with native uniform blocks packed per
 * group plus borrowed sampler/texture/storage resources at their
 * source binding indices.
 * Each logical draw gets independent aligned slices. No ESSL reflection, shader
 * rewriting, vertex-index rotation, upstream backend or hidden submission path.
 *
 * The core calls begin -> stage -> validateCommands -> prepare -> encode ->
 * write -> submit. Uniform placement finishes during command validation.
 * prepare creates mixed bind groups inside the core's GPU error scope, after
 * all logical draws pass host validation. Existing geometry/texture owners
 * retain upload histories and lifetime; no texture is allocated or uploaded here.
 * Native uniform arena pages stay stable until this owner is disposed/lost.
 */
import {programGeometrySnapshot} from './gpu_buffer_geometry.mjs';
import {createProgramUniformArena} from './animation_program_uniforms.mjs';
import {createAnimationColorTargetProfile} from './animation_color_target.mjs';
import {hasAnimationStencil, snapshotAnimationRaster, snapshotAnimationBlendConstant} from './animation_raster.mjs';
import {inspectGpuRenderTargetColors} from './gpu_render_target.mjs';
import {gpuProgramModule, programWindingPair} from './gpu_program_modules.mjs';
import {subscribeGpuDeviceLoss, waitForGpuWork} from './gpu_device_loss.mjs';

// Only completed, explicitly laid-out pipelines can cross target owners.
// Keep pending work, cancellation, resource groups and uniform pages local.
const validatedByDevice = new WeakMap(), maxSharedPipelines = 256;
// A resize can retire the last target before its replacement is ready.
// The live source program can retain one validated pair and its layouts
// across that gap. Targets, bind groups and draw bytes stay with each owner.
const sourcePairs = new WeakMap();
export function registerNodePipelineSource(program) { sourcePairs.set(program, null); }
export function releaseNodePipelineSource(program) { sourcePairs.delete(program); }
const NO_RESOURCES = Object.freeze([]);
const EMPTY_SNAPSHOT = Object.freeze({resources: null, buffers: null});

// Only renderer-owned captures can lend bytes through validation. A caller
// can reuse the same mutable typed array even in a frozen uniform list.
const directOwners = new WeakMap();
export function markDirectNodeDraw(uniforms, binding) {
  directOwners.set(uniforms, binding);
}

export function createThreeNodeProgramMeshes({device, format, colorFormats = format === null ? [] : [format], depthFormat, sampleCount, maxDraws, initialDraws = maxDraws,
  label, fail, scoped, lost = device.lost, maxUniformBytes = 64 * 1024 * 1024, maxBindGroups = 4, createUniformPageAllocator}) {
  const limit = message => fail('ANIMATION_RENDER_LIMIT', message);
  if (!Number.isSafeInteger(maxDraws) || maxDraws < 1 || maxDraws > 65536 ||
      !Number.isSafeInteger(initialDraws) || initialDraws < 1 || initialDraws > maxDraws ||
      !Number.isSafeInteger(maxBindGroups) || maxBindGroups < 1 || maxBindGroups > (device.limits.maxBindGroups ?? 4) ||
      !Number.isSafeInteger(maxUniformBytes) || maxUniformBytes < 4 * maxBindGroups)
    limit('Invalid native node program uniform budget');
  const perGroupBytes = Math.floor(maxUniformBytes / maxBindGroups / 4) * 4;
  const arenas = new Map(), records = new Set(), resourceGroups = new Map(), resourceIds = new WeakMap();
  // Immutable GPU programs are shared; resource bindings, draw ranges and
  // uniform histories remain owned by each record and logical draw.
  const pipelineEntries = new Map();
  let lastPipelineKey = null;
  const validated = validatedByDevice.get(device) ?? new Map();
  validatedByDevice.set(device, validated);
  const bufferUsages = new Map(), geometryReads = new Map();
  let hasStorageWrites = false;
  const maxResourceGroups = maxDraws * maxBindGroups;
  const availablePrograms = [];
  const placements = [];
  let pendingGroups = [], stagedDraws = 0, nextResourceId = 0;
  if (!Array.isArray(colorFormats) || (colorFormats[0] ?? null) !== format)
    fail('ANIMATION_RENDER_OPTIONS', 'Native attachment formats must retain their primary format');
  colorFormats = Object.freeze(colorFormats.slice());
  if (colorFormats.length > 1) inspectGpuRenderTargetColors(device, colorFormats);
  const colorTargets = colorFormats.map(format => createAnimationColorTargetProfile(device, {format, sampleCount},
    message => fail('ANIMATION_RENDER_OPTIONS', message)));
  let stoppedError = null, rejectStopped, releaseDeviceLoss = null;
  const stopped = new Promise((_, reject) => { rejectStopped = reject; }); stopped.catch(() => {});
  function error(code, message) { try { fail(code, message); } catch (value) { return value; } }
  function stop(reason) {
    if (stoppedError) return;
    stoppedError = reason; rejectStopped(reason);
    releaseDeviceLoss?.(); releaseDeviceLoss = null;
    for (const record of records) record.disposed = true;
    for (const entry of pipelineEntries.values()) releaseShared(entry);
    lastPipelineKey = null;
    availablePrograms.length = placements.length = 0;
    pendingGroups = []; resourceGroups.clear(); pipelineEntries.clear(); bufferUsages.clear(); geometryReads.clear();
    records.clear(); for (const arena of arenas.values()) arena.dispose(); arenas.clear();
  }
  function live() { if (stoppedError) throw stoppedError; }
  releaseDeviceLoss = subscribeGpuDeviceLoss(lost,
    info => stop(error('ANIMATION_RENDER_LOST', info?.message || 'WebGPU device lost')), stop);
  function arenaAt(index) {
    live();
    let arena = arenas.get(index);
    if (!arena) {
      arena = createProgramUniformArena(device, {maxDraws, initialDraws, label: `${label}/node-group-${index}`,
        fail, scoped, lost, maxBytes: perGroupBytes, createUniformPageAllocator});
      arenas.set(index, arena);
    }
    return arena;
  }
  function groupDescriptor(group, index) {
    if (group.index !== index) fail('ANIMATION_RENDER_OPTIONS', 'Native node bind groups must retain their contiguous source indices');
    const byteLength = group.byteLength;
    if (!Number.isSafeInteger(byteLength) || byteLength < 0 || byteLength % 4)
      fail('ANIMATION_RENDER_OPTIONS', 'Native node group uniform byte length must be a nonnegative multiple of four');
    const sourceEntries = group.entries ?? [{binding: 0, visibility: 3,
      buffer: {type: 'uniform', hasDynamicOffset: true, minBindingSize: byteLength}}];
    const bindingLimit = device.limits.maxBindingsPerBindGroup ?? 1000;
    if (!Array.isArray(sourceEntries) || sourceEntries.length > bindingLimit)
      limit('Native node group exceeds the device binding limit');
    const seen = new Set(), uniformEntries = [];
    const entries = sourceEntries.map(entry => {
      if (!Number.isSafeInteger(entry.binding) || entry.binding < 0 || entry.binding >= bindingLimit || seen.has(entry.binding) ||
          !Number.isInteger(entry.visibility) || entry.visibility < 1 || entry.visibility > 7 ||
          ['buffer', 'sampler', 'texture', 'storageTexture'].filter(kind => entry[kind] != null).length !== 1)
        fail('ANIMATION_RENDER_OPTIONS', 'Invalid native node binding index, visibility or resource kind');
      seen.add(entry.binding);
      const base = {binding: entry.binding, visibility: entry.visibility};
      if (entry.buffer) {
        if (entry.buffer.type === 'read-only-storage' || entry.buffer.type === 'storage') {
          const minBindingSize = entry.buffer.minBindingSize ?? 0;
          if ((entry.buffer.hasDynamicOffset !== undefined && entry.buffer.hasDynamicOffset !== false) ||
              !Number.isSafeInteger(minBindingSize) || minBindingSize < 0 || minBindingSize % 4 ||
              entry.buffer.type === 'storage' && entry.visibility !== 2)
            fail('ANIMATION_RENDER_OPTIONS', 'Native node storage requires a static layout; writable buffers are fragment-only');
          if (minBindingSize > (device.limits.maxStorageBufferBindingSize ?? 128 * 1024 * 1024))
            limit('Native node storage layout exceeds the device binding size limit');
          return {...base, buffer: {type: entry.buffer.type, hasDynamicOffset: false, minBindingSize}};
        }
        const size = entry.buffer.minBindingSize;
        const {hasDynamicOffset} = entry.buffer;
        if (entry.buffer.type !== 'uniform' || typeof hasDynamicOffset !== 'boolean' ||
            !Number.isSafeInteger(size) || size < 4 || size % 4)
          fail('ANIMATION_RENDER_OPTIONS', 'Native node uniform bindings require explicit offset modes and exact buffer ranges');
        if (size > (device.limits.maxUniformBufferBindingSize ?? 65536))
          limit('Native node uniform binding exceeds the device binding size limit');
        const uniform = {...base, buffer: {type: 'uniform', hasDynamicOffset, minBindingSize: size}};
        uniformEntries.push(uniform); return uniform;
      }
      if (entry.sampler) {
        if (!['filtering', 'non-filtering', 'comparison'].includes(entry.sampler.type))
          fail('ANIMATION_RENDER_OPTIONS', 'Unsupported native node sampler layout');
        return {...base, sampler: {type: entry.sampler.type}};
      }
      if (entry.storageTexture) {
        const {access, format, viewDimension} = entry.storageTexture;
        if (access !== 'read-only' || (entry.visibility & ~3) !== 0 ||
            !/^(?:r|rg|rgba)(?:8(?:unorm|snorm)|16float|32(?:float|sint|uint))$/.test(format) ||
            !['2d', '2d-array', '3d'].includes(viewDimension))
          fail('ANIMATION_RENDER_OPTIONS', 'Native graphics storage textures require read-only source color views in vertex or fragment stages');
        if (['r8unorm', 'rg8unorm', 'r8snorm', 'rg8snorm', 'r16float', 'rg16float'].includes(format) && !device.features?.has?.('texture-formats-tier1'))
          fail('ANIMATION_RENDER_OPTIONS', 'Compact graphics storage textures require texture-formats-tier1');
        return {...base, storageTexture: {access, format, viewDimension}};
      }
      if (!['float', 'unfilterable-float', 'depth', 'sint', 'uint'].includes(entry.texture.sampleType) ||
          !['1d', '2d', '2d-array', 'cube', 'cube-array', '3d'].includes(entry.texture.viewDimension) ||
          typeof entry.texture.multisampled !== 'boolean')
        fail('ANIMATION_RENDER_OPTIONS', 'Unsupported native node sampled texture layout');
      return {...base, texture: {sampleType: entry.texture.sampleType,
        viewDimension: entry.texture.viewDimension, multisampled: entry.texture.multisampled}};
    });
    const planned = group.uniforms === undefined
      ? uniformEntries.map(entry => ({binding: entry.binding, offset: 0, byteLength})) : group.uniforms;
    if (!Array.isArray(planned) || planned.length !== uniformEntries.length ||
        (group.uniforms === undefined && uniformEntries.length > 1) ||
        Boolean(planned.length) !== (byteLength > 0))
      fail('ANIMATION_RENDER_OPTIONS', 'Native node uniform packets must describe every group binding');
    const alignment = device.limits.minUniformBufferOffsetAlignment ?? 256, uniformBindings = new Set();
    const uniforms = planned.map(member => {
      const entry = uniformEntries.find(value => value.binding === member?.binding);
      if (!entry || uniformBindings.has(member.binding) || !Number.isSafeInteger(member.offset) || member.offset < 0 ||
          member.offset % alignment || member.byteLength !== entry.buffer.minBindingSize ||
          !Number.isSafeInteger(member.offset + member.byteLength) || member.offset + member.byteLength > byteLength)
        fail('ANIMATION_RENDER_OPTIONS', 'Native node uniform members require aligned, non-overlapping packet ranges');
      uniformBindings.add(member.binding);
      return Object.freeze({binding: member.binding, offset: member.offset, byteLength: member.byteLength,
        dynamic: entry.buffer.hasDynamicOffset});
    });
    let end = 0;
    for (const member of [...uniforms].sort((a, b) => a.offset - b.offset)) {
      if (member.offset < end) fail('ANIMATION_RENDER_OPTIONS', 'Native node uniform packet members overlap');
      end = member.offset + member.byteLength;
    }
    if (end !== byteLength) fail('ANIMATION_RENDER_OPTIONS', 'Native node uniform packet length must end at its final binding');
    uniforms.sort((a, b) => a.binding - b.binding);
    entries.sort((a, b) => a.binding - b.binding);
    const arena = uniforms.length ? arenaAt(index) : null;
    arena?.checkPacketSize(byteLength);
    const dynamicCount = uniforms.filter(member => member.dynamic).length;
    const resources = entries.filter(entry => entry.buffer?.type !== 'uniform');
    const canPlace = dynamicCount > 0 && dynamicCount === uniforms.length &&
      resources.every(entry => entry.sampler || entry.texture);
    // Source bindings need not be dense or arrive in descriptor order.
    const resourceSlots = resources.length ? new Map(resources.map((entry, i) => [entry.binding, i])) : null;
    return {index, byteLength, arena, dynamicCount, offsets: NO_RESOURCES, uniformPage: null,
      sharedUniforms: group.sharedUniforms === true, uniforms: Object.freeze(uniforms), entries,
      resources, resourceSlots, canPlace,
      arenaLayout: dynamicCount === 1 && entries.length === 1 && uniforms[0].binding === 0 &&
        uniforms[0].offset === 0 && entries[0].visibility === 3};
  }
  function snapshotResources(record, input) {
    const resources = input.nodeResources ?? NO_RESOURCES;
    if (!Array.isArray(resources) || resources.length !== record.resourceCount)
      fail('ANIMATION_RENDER_VALUE', 'Native node draws need one borrowed resource per sampler/texture/storage binding');
    if (!resources.length) return EMPTY_SNAPSHOT;
    const captured = record.groups.map(group => group.resources.length ? Array(group.resources.length).fill(null) : NO_RESOURCES);
    let bufferUses = null;
    for (const binding of resources) {
      const index = binding?.group;
      const group = Number.isSafeInteger(index) && record.groups[index];
      const slot = group?.resourceSlots?.get(binding.binding);
      let resource = binding?.resource;
      if (slot === undefined || captured[index][slot] !== null || !resource || typeof resource !== 'object')
        fail('ANIMATION_RENDER_VALUE', 'Native node resource bindings must match their group layout exactly');
      const layout = group.resources[slot];
      if (layout.buffer) {
        const buffer = resource.buffer, offset = resource.offset ?? 0, size = resource.size ?? (buffer?.size - offset);
        if (!buffer || typeof buffer !== 'object' || !Number.isSafeInteger(buffer.size) || buffer.size < 4 ||
            !Number.isSafeInteger(buffer.usage) || !(buffer.usage & 128) ||
            !Number.isSafeInteger(offset) || offset < 0 || offset % (device.limits.minStorageBufferOffsetAlignment ?? 256) ||
            !Number.isSafeInteger(size) || size < 4 || size % 4 || size < layout.buffer.minBindingSize ||
            !Number.isSafeInteger(offset + size) || offset + size > buffer.size)
          fail('ANIMATION_RENDER_VALUE', 'Native node storage resources require an aligned, in-bounds STORAGE buffer range');
        if (size > (device.limits.maxStorageBufferBindingSize ?? 128 * 1024 * 1024))
          limit('Native node storage resource exceeds the device binding size limit');
        bufferUses ??= new Map();
        const uses = bufferUses.get(buffer) ?? [], writable = layout.buffer.type === 'storage';
        if (uses.some(use => use.writable !== writable))
          fail('ANIMATION_RENDER_VALUE', 'A render pass cannot mix writable storage and read-only uses of one buffer');
        if (writable && uses.some(use => offset < use.offset + use.size && use.offset < offset + size))
          fail('ANIMATION_RENDER_VALUE', 'A native draw cannot alias overlapping writable storage bindings');
        uses.push({offset, size, writable}); bufferUses.set(buffer, uses);
        // A caller can reuse or mutate its resource wrapper after stage().
        // Keep the selected allocation/range, while borrowing its GPU contents.
        resource = Object.freeze({buffer, offset, size});
      }
      captured[index][slot] = resource;
    }
    return {resources: captured, buffers: bufferUses};
  }
  function checkBufferUsage(buffer, writable, storage = null) {
    const prior = bufferUsages.get(buffer), local = storage?.get(buffer);
    if (prior !== undefined && prior !== writable || local && local[0].writable !== writable)
      fail('ANIMATION_RENDER_VALUE', 'A render pass cannot mix writable storage and read-only or vertex/index uses of one buffer');
  }
  function validateCommands(commands, count) {
    // A full arena rejects this frame, not the renderer. Finish CPU staging
    // before entering the submission scope where failures are terminal.
    for (const run of placements) if (run?.count) place(run, stagedDraws <= run.arena.drawCapacity);
    // Fixed and ESSL commands share the native draw's render pass. A buffer is
    // one usage-scope subresource even when vertex/index ranges are disjoint.
    if (!hasStorageWrites) return;
    for (let i = 0; i < count; i++) {
      for (const buffer of commands[i].vertexBuffers ?? []) checkBufferUsage(buffer, false);
      if (commands[i].indexBuffer) checkBufferUsage(commands[i].indexBuffer, false);
    }
  }
  function identity(resource) {
    let id = resourceIds.get(resource);
    if (id === undefined) { id = ++nextResourceId; resourceIds.set(resource, id); }
    return id;
  }
  // Depth sorting moves commands even when their uniform bytes are unchanged.
  // Assign addresses in the last placement order, but stage every use and
  // leave commands in source order. Only the last uninterrupted run can move:
  // we must know every draw fits even if the widest blocks are allocated last.
  function resetPlacement(run) {
    for (let i = 0; i < run.count; i++) {
      const row = run.rows[i];
      row.binding = row.groups = row.record = row.bytes = row.resources = row.packet = null;
      run.order[i] = null;
    }
    run.count = 0;
  }
  // The arena writes one dirty span per page. On a cold run of equal-sized
  // blocks, give each material contiguous slots so a shared edit doesn't
  // span unrelated objects. Preserve first-use order within each material.
  function placeByMaterial(rows, order, count) {
    const slots = new Map();
    for (let i = 0; i < count; i++) {
      if (rows[i].bytes.byteLength !== rows[0].bytes.byteLength) return;
      const {material} = rows[i].binding;
      slots.set(material, (slots.get(material) ?? 0) + 1);
    }
    if (slots.size === 1 || slots.size === count) return;
    let start = 0;
    for (const [material, length] of slots) {
      slots.set(material, start);
      start += length;
    }
    for (let i = 0; i < count; i++) {
      const row = rows[i], material = row.binding.material, slot = slots.get(material);
      order[slot] = row;
      slots.set(material, slot + 1);
    }
  }
  function place(run, reorder) {
    const {arena, index, count, order, extra, positions} = run;
    try {
      let missing = 0;
      if (reorder) for (let i = 0; i < count; i++) {
        const row = run.rows[i], slot = positions.get(row.binding.object);
        // Duplicate owners, new objects and objects outside this run take
        // distinct holes. Identity is only an address hint, never a byte key.
        if (slot < count && !order[slot]) order[slot] = row;
        else extra[missing++] = row;
      }
      if (missing === count && count > 1) placeByMaterial(run.rows, order, count);
      let next = 0;
      for (let i = 0; i < count; i++) {
        const row = reorder ? order[i] ?? extra[next++] : run.rows[i];
        row.packet = arena.stage(row.record.uniformBindings[index], row.bytes);
        if (reorder) positions.set(row.binding.object, i);
      }
      // Only the packet addresses move. Resolve each draw's captured views
      // and samplers in command order, even when an owner appears twice.
      for (let i = 0; i < count; i++) {
        const row = run.rows[i];
        bindGroup(row.record, row.groups, index, row.packet, row.resources);
      }
    } finally { resetPlacement(run); }
  }
  function releaseStaging() {
    if (pendingGroups.length) pendingGroups = [];
    for (const run of placements) if (run?.count) resetPlacement(run);
  }
  function prepare() {
    live();
    if (!pendingGroups.length) return;
    // Adjacent views often change only dynamic offsets. Compare the captured
    // resource handles, never a caller's mutable binding wrappers.
    const lastGroup = [];
    for (const pending of pendingGroups) {
      const {record, index, packet, resources, output} = pending, layout = record.bindGroupLayouts[index];
      const group = record.groups[index];
      const page = packet?.resource.buffer;
      // Static ranges embed the packet base in the bind group. Only fully
      // dynamic groups can share one group across different offsets on a page.
      const base = group.dynamicCount < group.uniforms.length ? packet.offset : 0;
      const prior = lastGroup[index];
      if (prior?.cached.group && prior.prefix === group.resourcePrefix && prior.page === page && prior.base === base &&
          (resources === prior.resources || resources.every((value, i) => value === prior.resources[i]))) {
        output.group = prior.cached.group;
        if (packet && !resources.length) group.uniformPage = prior;
        continue;
      }
      let key = group.resourcePrefix + (packet ? identity(page) : 0) + ':' + base;
      // snapshotResources returns resources in descriptor order.
      for (let i = 0; i < resources.length; i++) {
        const resource = resources[i];
        key += group.resources[i].buffer
          ? `/buffer:${identity(resource.buffer)}:${resource.offset}:${resource.size}` : '/' + identity(resource);
      }
      let cached = resourceGroups.get(key);
      if (cached) resourceGroups.delete(key);
      else {
        const entries = resources.map((resource, i) => ({binding: group.resources[i].binding, resource}));
        if (packet) for (const uniform of record.groups[index].uniforms)
          entries.push({binding: uniform.binding, resource: {buffer: packet.resource.buffer,
            offset: uniform.offset + (uniform.dynamic ? 0 : base), size: uniform.byteLength}});
        entries.sort((a, b) => a.binding - b.binding);
        cached = {pipelineEntry: record.pipelineEntry, group: device.createBindGroup({label: `${label}/node-resources`, layout, entries})};
      }
      resourceGroups.set(key, cached);
      if (resourceGroups.size > maxResourceGroups) {
        const oldest = resourceGroups.keys().next().value;
        // Staged draws own their handles. Invalidate only future lookups.
        resourceGroups.get(oldest).group = null;
        resourceGroups.delete(oldest);
      }
      output.group = cached.group;
      lastGroup[index] = {prefix: group.resourcePrefix, page, base, resources, cached};
      if (packet && !resources.length) group.uniformPage = lastGroup[index];
    }
    pendingGroups = [];
  }
  function retainShared(entry, program) {
    let shared = validated.get(entry.key);
    if (!shared && program && validated.size < maxSharedPipelines) {
      const previous = sourcePairs.get(program);
      if (previous?.device === device && previous.key === entry.key) {
        shared = previous;
        validated.set(entry.key, shared);
      }
    }
    if (!shared) return null;
    shared.owners++;
    entry.shared = shared;
    return shared.prepared;
  }
  function releaseShared(entry) {
    if (!entry.shared) return;
    if (--entry.shared.owners === 0) validated.delete(entry.key);
    entry.shared = null;
  }
  function releasePipeline(entry) {
    if (--entry.refs !== 0) return;
    if (lastPipelineKey?.key === entry.key) lastPipelineKey = null;
    releaseShared(entry);
    if (pipelineEntries.get(entry.key) === entry) pipelineEntries.delete(entry.key);
    for (const [key, value] of resourceGroups) if (value.pipelineEntry === entry) {
      value.group = null;
      resourceGroups.delete(key);
    }
  }
  async function add(gpu, {nodeProgram, raster, topology = 'triangles', stripIndexFormat}) {
    live();
    // Accessors can change between validation and registration. Build the
    // key and both winding pipelines from the exact inputs checked here.
    const {vertex, fragment, groups: sourceGroups} = nodeProgram?.nodeProgram === true ? nodeProgram : {};
    if (typeof vertex !== 'string' || typeof fragment !== 'string' ||
        !Array.isArray(sourceGroups) || sourceGroups.length > maxBindGroups)
      fail('ANIMATION_RENDER_OPTIONS', 'Expected a native node graphics program');
    const capacity = nodeProgram.instanceCapacity, instanceCapacity = capacity ?? Infinity;
    if (capacity !== undefined &&
        (!Number.isSafeInteger(instanceCapacity) || instanceCapacity < 0 || instanceCapacity > 0xffffffff))
      fail('ANIMATION_RENDER_OPTIONS', 'Native node instance capacity must be a nonnegative 32-bit integer');
    const primitiveTopology = {triangles: 'triangle-list', lines: 'line-list', 'line-strip': 'line-strip', points: 'point-list'}[topology];
    if (typeof primitiveTopology !== 'string' || stripIndexFormat !== undefined &&
        (topology !== 'line-strip' || !['uint16', 'uint32'].includes(stripIndexFormat)))
      fail('ANIMATION_RENDER_OPTIONS', 'Native node graphics require a supported primitive topology and matching strip index format');
    const groups = sourceGroups.map(groupDescriptor);
    if (groups.reduce((count, group) => count + group.dynamicCount, 0) >
        (device.limits.maxDynamicUniformBuffersPerPipelineLayout ?? 8))
      limit('Native node bindings exceed maxDynamicUniformBuffersPerPipelineLayout');
    for (const stage of [1, 2, 4]) for (const [matches, name, fallback] of [
      [entry => entry.buffer?.type === 'uniform', 'maxUniformBuffersPerShaderStage', 12],
      [entry => entry.buffer?.type === 'read-only-storage' || entry.buffer?.type === 'storage', 'maxStorageBuffersPerShaderStage', 8],
      [entry => entry.sampler, 'maxSamplersPerShaderStage', 16],
      [entry => entry.storageTexture, 'maxStorageTexturesPerShaderStage', 4],
      [entry => entry.texture, 'maxSampledTexturesPerShaderStage', 16]])
      if (groups.reduce((count, group) => count + group.entries.filter(entry => matches(entry) && (entry.visibility & stage)).length, 0) > (device.limits[name] ?? fallback))
        limit(`Native node bindings exceed ${name}`);
    const colorCount = nodeProgram.colorCount ?? 1;
    if (!Number.isSafeInteger(colorCount) || colorCount < 1 || colorCount > Math.max(1, colorFormats.length))
      fail('ANIMATION_RENDER_OPTIONS', 'Native fragment outputs exceed the active color attachment layout');
    const colorTypes = nodeProgram.colorTypes ?? Array(colorCount).fill('vec4');
    if (!Array.isArray(colorTypes) || colorTypes.length !== colorCount)
      fail('ANIMATION_RENDER_OPTIONS', 'Native fragment output types must match their attachment locations');
    for (let index = 0; index < colorCount; index++) colorTargets[index]?.assertOutput(colorTypes[index]);
    const frontFace = raster?.frontFace;
    if (!['ccw', 'cw'].includes(frontFace) || !['none', 'front', 'back'].includes(raster.cullMode) ||
        !Number.isSafeInteger(raster.writeMask) || raster.writeMask < 0 || raster.writeMask > 15 ||
        (raster.alphaToCoverageEnabled !== undefined && typeof raster.alphaToCoverageEnabled !== 'boolean') ||
        (depthFormat && (typeof raster.depthWriteEnabled !== 'boolean' ||
          !['never', 'less', 'equal', 'less-equal', 'greater', 'not-equal', 'greater-equal', 'always'].includes(raster.depthCompare))))
      fail('ANIMATION_RENDER_OPTIONS', 'Invalid native node graphics raster state');
    if (raster.colorBlends !== undefined && (!Array.isArray(raster.colorBlends) || raster.colorBlends.length !== colorFormats.length))
      fail('ANIMATION_RENDER_OPTIONS', 'Native blend states must match the color attachment layout');
    const colorStates = colorFormats.map((format, index) => {
      const blend = index >= colorCount ? null : raster.colorBlends === undefined ? raster.blend : raster.colorBlends[index];
      const state = snapshotAnimationRaster({...raster, blend, blendConstant: undefined}, {format, depthFormat});
      colorTargets[index].assertBlend(state.blend);
      return state;
    });
    const usesConstant = colorStates.some(state => state.usesConstant);
    const blendConstant = raster.colorBlends !== undefined && raster.blendConstant !== undefined
      ? raster.blendConstant === null ? null : snapshotAnimationBlendConstant(raster.blendConstant)
      : usesConstant ? snapshotAnimationBlendConstant(raster.blendConstant ?? [0, 0, 0, 0]) : null;
    const state = Object.freeze({cullMode: raster.cullMode, writeMask: raster.writeMask,
      depthWriteEnabled: raster.depthWriteEnabled, depthCompare: raster.depthCompare,
      alphaToCoverageEnabled: raster.alphaToCoverageEnabled === true && sampleCount > 1,
      ...snapshotAnimationRaster({...raster, blendConstant: undefined}, {format, depthFormat}), usesConstant,
      blendConstant});
    const geometry = programGeometrySnapshot(gpu, device);
    if (geometry.channels.missing.length)
      fail('ANIMATION_RENDER_GEOMETRY', 'Native node graphics require complete source geometry attributes');
    if (stripIndexFormat !== undefined && stripIndexFormat !== geometry.indexFormat)
      fail('ANIMATION_RENDER_GEOMETRY', 'Native line-strip index format must match the captured geometry');
    const nativeStripIndexFormat = topology === 'line-strip' ? geometry.indexFormat : undefined;
    const geometrySignature = geometry.signature, geometryInstanced = geometry.instanced, layouts = geometry.layouts;
    // Capture all source-facing values before registrations or pipeline work
    // can yield. Older program records/groups survive arena growth unchanged.
    const uniformBindings = [];
    for (const group of groups) uniformBindings.push(group.arena ? await (group.arenaLayout
      ? group.arena.register(group.byteLength) : group.arena.registerPacket(group.byteLength)) : null);
    live();
    const pipelineState = {
      targets: colorFormats.map((format, index) => ({format,
        ...(colorStates[index].blend ? {blend: colorStates[index].blend} : {}),
        writeMask: index < colorCount ? state.writeMask : 0})),
      primitive: {topology: primitiveTopology, cullMode: state.cullMode,
        ...(nativeStripIndexFormat ? {stripIndexFormat: nativeStripIndexFormat} : {})},
      ...(depthFormat ? {depthStencil: {format: depthFormat, depthWriteEnabled: state.depthWriteEnabled,
        depthCompare: state.depthCompare, ...state.bias, ...(hasAnimationStencil(depthFormat) ? state.stencil : {})}} : {}),
      multisample: {count: sampleCount, alphaToCoverageEnabled: state.alphaToCoverageEnabled},
    };
    // Include every attachment, vertex and explicit binding layout in the
    // device-local key. Dynamic values and buffer identities stay per draw.
    // Every entry owns both windings in CCW/CW order. The material side
    // selects the normal member of that pair on its own draw record.
    // Adjacent meshes often share several KiB of WGSL. Compare the actual
    // strings and the current descriptor, never mutable program identity.
    const descriptor = JSON.stringify([groups.map(group => [group.entries, group.arenaLayout]), layouts, pipelineState]);
    if (lastPipelineKey?.vertex !== vertex || lastPipelineKey.fragment !== fragment ||
        lastPipelineKey.descriptor !== descriptor) {
      lastPipelineKey = {vertex, fragment, descriptor, key: JSON.stringify([vertex, fragment, descriptor])};
    }
    const key = lastPipelineKey.key;
    let pipelineEntry = pipelineEntries.get(key);
    if (pipelineEntry) pipelineEntry.refs++;
    else {
      pipelineEntry = {key, refs: 1, ready: null, shared: null};
      pipelineEntries.set(key, pipelineEntry);
      pipelineEntry.ready = (async () => {
        const cached = retainShared(pipelineEntry, nodeProgram);
        if (cached) return cached;
        let issued;
        try {
          let bindGroupLayouts;
          issued = scoped(device, () => {
            bindGroupLayouts = groups.map((group, index) => group.arenaLayout ? uniformBindings[index].layout
              : device.createBindGroupLayout({label: `${label}/node-group-${index}`, entries: group.entries}));
            const layout = device.createPipelineLayout({label, bindGroupLayouts});
            const vertexModule = gpuProgramModule(device, {label: `${label}/node-vertex`, code: vertex});
            const fragmentModule = gpuProgramModule(device, {label: `${label}/node-fragment`, code: fragment});
            const pipeline = frontFace => device.createRenderPipelineAsync({label, layout,
              vertex: {module: vertexModule.module, entryPoint: 'main', buffers: layouts},
              fragment: {module: fragmentModule.module, entryPoint: 'main', targets: pipelineState.targets},
              primitive: {...pipelineState.primitive, frontFace},
              ...(pipelineState.depthStencil ? {depthStencil: pipelineState.depthStencil} : {}),
              multisample: pipelineState.multisample});
            const ready = Promise.all([
              Promise.all(programWindingPair(pipeline, 'ccw')),
              vertexModule.ready, fragmentModule.ready,
            ]).then(([pipelines]) => pipelines);
            ready.catch(() => {}); return ready;
          });
          const [pipelines] = await waitForGpuWork(Promise.all([issued.value, issued.errors]), stopped);
          if (issued.error) throw issued.error;
          live();
          // Another target may have published while we validated. Join it
          // only after our own scopes, modules and both windings succeeded.
          const concurrent = retainShared(pipelineEntry);
          if (concurrent) return concurrent;
          const prepared = Object.freeze({pipelines: Object.freeze(pipelines), bindGroupLayouts: Object.freeze(bindGroupLayouts)});
          if (validated.size < maxSharedPipelines) {
            pipelineEntry.shared = {device, key, prepared, owners: 1};
            validated.set(key, pipelineEntry.shared);
          }
          return prepared;
        } catch (error) {
          issued?.errors.catch(() => {});
          if (pipelineEntries.get(key) === pipelineEntry) pipelineEntries.delete(key);
          throw error;
        }
      })();
      pipelineEntry.ready.catch(() => {});
    }
    let prepared;
    // The local compilation already races shutdown. Sharing the same promise
    // avoids retaining one shutdown reaction for every mesh using this layout.
    try { prepared = await pipelineEntry.ready; live(); }
    catch (error) { releasePipeline(pipelineEntry); throw error; }
    if (pipelineEntry.shared && sourcePairs.has(nodeProgram)) sourcePairs.set(nodeProgram, pipelineEntry.shared);
    const {pipelines, bindGroupLayouts} = prepared;
    // Explicit all-dynamic uniform layouts are group-equivalent across
    // shaders when each binding, stage mask and minBindingSize matches.
    // Entries and packet members are both sorted by binding. Keep each
    // member's static range here, the page in prepare() and offsets per draw.
    for (const group of groups) if (!group.arenaLayout) {
      const shared = group.dynamicCount > 0 && group.dynamicCount === group.entries.length;
      const layout = shared ? 'u' : identity(bindGroupLayouts[group.index]);
      group.resourcePrefix = layout + '/' + group.uniforms.map((member, i) =>
        `${member.binding}:${shared ? group.entries[i].visibility : ''}:${member.offset}:${member.byteLength}`).join('/') + '/';
    }
    const record = {nodeProgram: true, gpu, groups, uniformBindings, bindGroupLayouts, pipelineEntry, geometrySignature, geometryInstanced, instanceCapacity,
      shaderSource: {vertex, fragment},
      topology, stripIndexFormat: nativeStripIndexFormat,
      resourceCount: groups.reduce((sum, group) => sum + group.resources.length, 0),
      pipelines: frontFace === 'ccw' ? {normal: pipelines[0], flipped: pipelines[1]}
        : {normal: pipelines[1], flipped: pipelines[0]},
      blended: !!state.blend, alphaMode: state.blend ? 'BLEND' : 'OPAQUE',
      blendConstant: state.blendConstant ?? null, stencilReference: state.stencilReference,
      surfaceBuffer: null, textureGroup: null, lit: false, raster: state, disposed: false};
    records.add(record); return record;
  }
  function bindGroup(record, groups, index, packet, resources) {
    const group = record.groups[index];
    if (group.arenaLayout) { groups[index] = packet; return; }
    // Only the integer offsets repeat. Every use still stages its own bytes
    // and resolves the bind group against the selected page and resources.
    if (group.dynamicCount && group.offsets[0] !== packet.offset)
      group.offsets = Object.freeze(Array(group.dynamicCount).fill(packet.offset));
    const output = groups[index] ?? (groups[index] = {group: null, offset: null, offsets: null});
    output.offset = packet?.offset ?? null;
    output.offsets = group.offsets;
    // Uniform-only layouts have fixed member ranges for this record. A
    // previous preparation is usable across frames while the arena page,
    // any baked-in base and the bounded resource-cache entry all survive.
    const prior = group.uniformPage;
    if (prior?.cached.group && prior.page === packet.resource.buffer &&
        (group.dynamicCount === group.uniforms.length || prior.base === packet.offset)) {
      output.group = prior.cached.group;
      return;
    }
    output.group = null;
    pendingGroups.push({record, index, packet, resources, output});
  }
  function stage(record, input, command, cameraViews = false) {
    live();
    if (!records.has(record) || record.disposed) fail('ANIMATION_RENDER_VALUE', 'Native node graphics record is not live');
    if (stagedDraws >= maxDraws) limit('Native node draw capacity exhausted for this frame');
    if (['first', 'count'].some(key => input[key] !== undefined && (!Number.isSafeInteger(input[key]) || input[key] < 0)) ||
        (input.instanceCount !== undefined && (!Number.isSafeInteger(input.instanceCount) || input.instanceCount < 0 || input.instanceCount > 0xffffffff) &&
          !(input.nodeIndirect && input.instanceCount === Infinity)) ||
        (input.firstInstance !== undefined && (!Number.isSafeInteger(input.firstInstance) || input.firstInstance < 0 || input.firstInstance > 0xffffffff)) ||
        (input.frontFaceCW !== undefined && typeof input.frontFaceCW !== 'boolean') ||
        (input.nodeRangeCaptured !== undefined && typeof input.nodeRangeCaptured !== 'boolean') ||
        (input.nodeRangeCaptured === true && (input.first === undefined || input.count === undefined)))
      fail('ANIMATION_RENDER_VALUE', 'Native node draws require nonnegative integer ranges and boolean winding/capture flags');
    const bytes = input.nodeUniforms;
    if (!Array.isArray(bytes) || bytes.length !== record.groups.length ||
        bytes.some((value, index) => !(value instanceof Uint8Array) || value.byteLength !== record.groups[index].byteLength ||
          !(value.buffer instanceof ArrayBuffer) || value.buffer.resizable))
      fail('ANIMATION_RENDER_VALUE', 'Native node draws need one owned uniform byte packet per native group');
    const {resources, buffers} = snapshotResources(record, input);
    const geometry = programGeometrySnapshot(record.gpu, device);
    if (geometry.signature !== record.geometrySignature || geometry.instanced !== record.geometryInstanced ||
        record.topology === 'line-strip' && geometry.indexFormat !== record.stripIndexFormat)
      fail('ANIMATION_RENDER_GEOMETRY', 'Native node geometry layout or strip index format changed; register it again');
    const instanceCount = input.instanceCount ?? 1, firstInstance = input.firstInstance ?? 0;
    if (!input.nodeIndirect && (instanceCount + firstInstance > 0x100000000 ||
        instanceCount + firstInstance > Math.min(record.instanceCapacity, geometry.instanceCapacity ?? Infinity)))
      fail('ANIMATION_RENDER_VALUE', 'Native node instance count exceeds the captured object or vertex stream capacity');
    const extent = geometry.indexBuffer ? geometry.indexCount : geometry.vertexCount;
    // A facade request already selected its source range synchronously. Later
    // drawRange edits must not replace that history during pipeline preparation.
    // Actual geometry storage/extent remains upload-version governed as before.
    const range = input.nodeRangeCaptured ? {first: 0, count: extent} : geometry.drawRange;
    const first = Math.min(extent, Math.max(input.first ?? 0, range.first));
    const end = Math.min((input.first ?? 0) + (input.count ?? extent), range.first + range.count, extent);
    let indirect = null;
    if (input.nodeIndirect != null) {
      const {buffer, offsets, skip = false} = input.nodeIndirect;
      const bytes = geometry.indexBuffer ? 20 : 16;
      if (!buffer || !Number.isSafeInteger(buffer.size) || !(buffer.usage & 256) ||
          !Array.isArray(offsets) || offsets.length > maxDraws || typeof skip !== 'boolean' ||
          offsets.some(offset => !Number.isSafeInteger(offset) || offset < 0 || offset % 4 ||
            !Number.isSafeInteger(offset + bytes) || offset + bytes > buffer.size))
        fail('ANIMATION_RENDER_VALUE', 'Native indirect draws require an INDIRECT buffer and aligned in-bounds argument records');
      checkBufferUsage(buffer, false, buffers);
      indirect = Object.freeze({buffer, offsets: Object.freeze(offsets.slice()), skip});
    }
    // A frozen vertex list and its index buffer stay read-only for this pass.
    // Once registered, any later writer (including one on this very draw)
    // must pass the storage check against those reads below.
    const newReads = geometryReads.get(geometry.vertexBuffers) !== geometry.indexBuffer;
    if (newReads && (hasStorageWrites || buffers)) {
      for (const buffer of geometry.vertexBuffers) checkBufferUsage(buffer, false, buffers);
      if (geometry.indexBuffer) checkBufferUsage(geometry.indexBuffer, false, buffers);
    }
    if (buffers) for (const [buffer, uses] of buffers) checkBufferUsage(buffer, uses[0].writable);
    const nodeProgram = availablePrograms.pop() ?? {groups: []}, {groups} = nodeProgram;
    groups.length = record.groups.length;
    const binding = !cameraViews && directOwners.get(bytes);
    for (let index = 0; index < groups.length; index++) {
      const group = record.groups[index];
      if (group.arena) {
        let run = placements[index];
        if (binding && !group.sharedUniforms && group.canPlace) {
          if (!run) placements[index] = run = {index, arena: group.arena,
            positions: new WeakMap(), rows: [], order: [], extra: [], count: 0};
          const row = run.rows[run.count] ??= {};
          row.record = record; row.groups = groups; row.binding = binding; row.bytes = bytes[index];
          row.resources = resources?.[index] ?? NO_RESOURCES;
          run.count++;
          continue;
        }
        if (run?.count) place(run, false);
      }
      // Views of one side also share object data. The arena compares the
      // actual bytes, so a changed camera index or object gets a new slice.
      const packet = group.arena ? group.arena.stage(record.uniformBindings[index], bytes[index], group.sharedUniforms || cameraViews) : null;
      bindGroup(record, groups, index, packet, resources?.[index] ?? NO_RESOURCES);
    }
    // Publish only after the entire draw has staged successfully.
    if (buffers) for (const [buffer, uses] of buffers) {
      bufferUsages.set(buffer, uses[0].writable);
      if (uses[0].writable) hasStorageWrites = true;
    }
    if (newReads) {
      for (const buffer of geometry.vertexBuffers) bufferUsages.set(buffer, false);
      if (geometry.indexBuffer) bufferUsages.set(geometry.indexBuffer, false);
      geometryReads.set(geometry.vertexBuffers, geometry.indexBuffer);
    }
    if (indirect) bufferUsages.set(indirect.buffer, false);
    stagedDraws++;
    Object.assign(command, {record, first, count: Math.max(0, end - first),
      pipeline: input.frontFaceCW ? record.pipelines.flipped : record.pipelines.normal,
      nodeProgram, nodeIndirect: indirect, vertexBuffers: geometry.vertexBuffers,
      indexBuffer: geometry.indexBuffer, indexFormat: geometry.indexFormat,
      instanceCount, firstInstance, instanceBindGroup: null, blendConstant: record.blendConstant, stencilReference: record.stencilReference});
    return geometry;
  }
  return Object.freeze({add, stage, prepare, validateCommands, releaseStaging,
    // Only after recording or discarding the entire private command list.
    // Arena slices are immutable and remain owned by their uniform page.
    releaseCommand(command) {
      const {nodeProgram, record} = command, {groups} = nodeProgram;
      command.nodeProgram = null;
      for (let i = 0; i < groups.length; i++) {
        if (record.groups[i].arenaLayout) groups[i] = null;
        else if (groups[i]) groups[i].group = groups[i].offset = groups[i].offsets = null;
      }
      if (!stoppedError && availablePrograms.length < maxDraws) availablePrograms.push(nodeProgram);
    },
    get drawCapacity() {
      let count = maxDraws;
      for (const arena of arenas.values()) count = Math.min(count, arena.drawCapacity);
      return count;
    },
    async reserveDraws(count) {
      live();
      if (!Number.isSafeInteger(count) || count < 1 || count > maxDraws) limit('Invalid native draw reservation');
      if (count <= initialDraws) return;
      for (const arena of arenas.values()) await arena.reserveDraws(count);
      live();
      initialDraws = Math.max(initialDraws, count);
    },
    begin() {
      live(); releaseStaging(); stagedDraws = 0;
      bufferUsages.clear(); geometryReads.clear(); hasStorageWrites = false;
      for (const arena of arenas.values()) arena.begin();
    },
    write() { live(); for (const arena of arenas.values()) arena.write(); },
    remove(record) {
      if (records.delete(record)) { record.disposed = true; releasePipeline(record.pipelineEntry); }
      pendingGroups = pendingGroups.filter(pending => pending.record !== record);
    },
    dispose() { stop(error('ANIMATION_RENDER_DISPOSED', 'Native node graphics owner is disposed')); },
    get uniformDiagnostics() {
      const values = [...arenas.values()].map(arena => arena.diagnostics);
      return Object.freeze({allocatedBytes: values.reduce((sum, v) => sum + v.allocatedBytes, 0),
        shadowBytes: values.reduce((sum, v) => sum + v.shadowBytes, 0), pages: values.reduce((sum, v) => sum + v.pages, 0),
        bindings: values.reduce((sum, v) => sum + v.bindings, 0), maxBytes: maxUniformBytes,
        groups: values.length, draws: Math.max(0, ...values.map(v => v.draws))});
    },
  });
}
