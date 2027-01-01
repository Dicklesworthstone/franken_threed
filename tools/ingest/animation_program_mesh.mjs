/** Compiled source programs (essl_wgsl.mjs output) as meshes of the core renderer.
 *
 * A program mesh uses two render pipelines (ccw/cw front faces, chosen per draw
 * from the object's determinant as WebGLRenderer does), its texture bind group
 * and bind groups over the renderer's bounded program-uniform pages. Each
 * logical draw gets its own device-aligned slice written before the
 * frame's single submit, so two draws of one material in one submission never
 * share uniform bytes (the queue-write snapshot rule). Registration prepares
 * pages for reflected block sizes, bounded by maxUniformBytes (default 64 MiB)
 * independently for GPU storage and CPU shadows. No guessed bytes-per-draw cap
 * or submission-time allocation is needed; earlier groups survive growth.
 *
 * Geometry comes from createGpuProgramGeometry(); locations the geometry lacks
 * read GL's constant default attribute (0, 0, 0, 1) from a stride-0 buffer.
 * Indexed points use bounded, source-ordered quad runs without vertex copying;
 * maxPointDraws bounds their aggregate native draw expansion per frame.
 * Nothing here interprets source objects or uniform values.
 *
 * Provoking vertex: GL takes a flat varying from a primitive's LAST vertex,
 * WebGPU's @interpolate(flat) from its FIRST. Programs with flat varyings draw
 * triangle lists through a rotated index buffer (v2, v0, v1: same winding, GL's
 * provoking vertex first) and line lists through swapped pairs. The rotated
 * indices are lowered from resident upload history, not live CPU index arrays.
 * Flat line strips become ordered line-list pairs with each last vertex first.
 * Restart markers and draw-range boundaries never connect separate primitives.
 * Immutable index buffers are cached within a separate bounded index budget;
 * superseded buffers survive all current-frame uses and retire after a fence.
 */
import {programGeometrySnapshot} from './gpu_buffer_geometry.mjs';
import {createAnimationColorTargetProfile} from './animation_color_target.mjs';
import {hasAnimationStencil, snapshotAnimationRaster} from './animation_raster.mjs';
import {createProgramIndexLowering} from './animation_program_indices.mjs';
import {snapshotProgramPointRuns} from './animation_program_points.mjs';
import {createProgramUniformArena} from './animation_program_uniforms.mjs';
import {gpuProgramModule, programWindingPair} from './gpu_program_modules.mjs';
import {waitForGpuWork} from './gpu_device_loss.mjs';

const VERTEX = 1, FRAGMENT = 2;

// Reserve an unused input only for the expanded variant. The ordinary indexed
// pipeline remains available for draws that cannot fit the corner cache.
function cornerIdLocation(device, layouts, reflection, vertex) {
  if (!reflection.usesVertexIndex ||
      !vertex.includes('@builtin(vertex_index) f3d_vertex_index: u32') ||
      layouts.length >= (device.limits.maxVertexBuffers ?? 8) ||
      layouts.length + 1 + (reflection.textures.length ? 2 : 1) > (device.limits.maxBindGroupsPlusVertexBuffers ?? 24)) return null;
  const used = new Set(layouts.flatMap(l => l.attributes.map(a => a.shaderLocation)));
  for (let i = 0; i < (device.limits.maxVertexAttributes ?? 16); i++) if (!used.has(i)) return i;
  return null;
}

export function createProgramMeshes({device, format, colorFormats = format === null ? [] : [format], depthFormat, sampleCount, maxDraws, initialDraws = maxDraws, label, fail, scoped, lost, preparedPrograms = [], prepareFixedLayout, createUniformPageAllocator, maxIndexBytes = 64 * 1024 * 1024, maxPointDraws = 65536, maxUniformBytes = 64 * 1024 * 1024}) {
  if (!Array.isArray(colorFormats) || (format === null ? colorFormats.length !== 0 : colorFormats[0] !== format))
    fail('ANIMATION_RENDER_OPTIONS', 'Program color attachments must match the renderer target');
  colorFormats = Object.freeze(colorFormats.slice());
  const colorTargets = (colorFormats.length ? colorFormats : [null]).map(format =>
    createAnimationColorTargetProfile(device, {format, sampleCount},
      message => fail('ANIMATION_RENDER_OPTIONS', message)));
  if (!Number.isSafeInteger(maxPointDraws) || maxPointDraws < 1 || maxPointDraws > 0xffffffff)
    fail('ANIMATION_RENDER_LIMIT', 'Invalid native point draw budget');
  let pointDraws = 0;
  const indices = createProgramIndexLowering(device, {label, fail, maxBytes: maxIndexBytes, maxEntries: maxDraws});
  const uniforms = createProgramUniformArena(device, {maxDraws, initialDraws, label, fail, scoped, lost, maxBytes: maxUniformBytes, createUniformPageAllocator});
  // Device, attachment formats and sample count are fixed for this owner.
  // Eviction drops only our reference. Existing meshes keep their pipelines.
  const variants = [], predictions = new Set();
  uniforms.stopped.catch(() => { variants.length = 0; predictions.clear(); });
  let constant = null, validation = Promise.resolve(), validationError = null;
  function add(gpu, {program, textures = [], raster, topology = 'triangles', stripIndexFormat}, immediate = false) {
    if (validationError) throw validationError;
    const source = program?.reflection, vertex = program?.vertex, fragment = program?.fragment;
    if (!source || typeof vertex !== 'string' || typeof fragment !== 'string') fail('ANIMATION_RENDER_OPTIONS', 'Expected a compiled program');
    // Uniform growth is asynchronous. Capture every subsequently consumed
    // program/binding/raster input before yielding, just as for pipeline creation.
    const reflection = {...source, textures: source.textures.map(t => ({...t})),
      outputs: source.outputs.map(o => ({...o})), varyings: source.varyings?.map(v => ({...v}))};
    textures = textures.map(t => ({...t}));
    raster = {...raster, ...(raster?.blend ? {blend: {color: {...raster.blend.color}, alpha: {...raster.blend.alpha}}} : {}),
      blendConstant: raster?.blendConstant == null ? null : (Array.isArray(raster.blendConstant) || ArrayBuffer.isView(raster.blendConstant) ? Array.from(raster.blendConstant) : {...raster.blendConstant})};
    if (textures.length !== reflection.textures.length) fail('ANIMATION_RENDER_TEXTURE', 'One texture binding per program sampler is required');
    uniforms.checkSize(reflection.uniformBufferSize);
    const outputLocations = new Set();
    for (const output of reflection.outputs) {
      if (!Number.isSafeInteger(output.location) || output.location < 0 ||
          output.location >= Math.max(1, colorFormats.length) || outputLocations.has(output.location))
        fail('ANIMATION_RENDER_OPTIONS', 'Program output locations must select distinct allocated color attachments');
      outputLocations.add(output.location);
      colorTargets[output.location]?.assertOutput(output.glslType ?? 'vec4');
    }
    for (const location of outputLocations) colorTargets[location].assertBlend(raster?.blend);
    if (format === null) colorTargets[0].assertBlend(raster?.blend);
    // GL stencil testing has no effect without a stencil attachment. Otherwise
    // capture both faces, masks and reference before geometry work or awaiting
    // pipelines; caller mutations cannot change this registration's state.
    const {stencil, stencilReference} = snapshotAnimationRaster(
      hasAnimationStencil(depthFormat) && raster?.stencil != null
        ? {stencil: raster.stencil, stencilReference: raster.stencilReference}
        : {}, {format, depthFormat});
    const geometry = programGeometrySnapshot(gpu, device);
    const points = reflection.points === true;
    if (points && topology !== 'points') fail('ANIMATION_RENDER_OPTIONS', 'Point programs draw point primitives');
    if (points && (geometry.instanced || geometry.layouts.some(l => l.stepMode === 'instance')))
      fail('ANIMATION_RENDER_GEOMETRY', 'Instanced point sprites require a separate source-instance shader path');
    const provoking = !points && reflection.varyings?.some(v => v.flat) && topology !== 'points' ? topology : null;
    if (provoking && !['triangles', 'lines', 'line-strip'].includes(provoking))
      fail('ANIMATION_RENDER_OPTIONS', 'Unsupported flat-varying topology');
    // Point sprites: one instance per source vertex (6-vertex quad each).
    const layouts = points ? geometry.layouts.map(l => ({...l, stepMode: 'instance'})) : [...geometry.layouts];
    // Keep instance runs on their indexed path. Their accepted firstInstance
    // and index range are selected together after frustum trimming.
    const normalCorners = reflection.viewPositionDerivatives === true ||
      (reflection.normalDerivatives === true || reflection.bumpDerivatives === true) &&
      !geometry.instanced && !layouts.some(l => l.stepMode === 'instance');
    for (const location of geometry.channels.missing)
      layouts.push({arrayStride: 0, stepMode: 'vertex', attributes: [{shaderLocation: location, offset: 0, format: 'float32x4'}]});
    const issue = ({vertex, fragment, reflection}, uniformLayout, textures, immediate) => scoped(device, () => {
      uniforms.live();
      if (!constant) {
        constant = device.createBuffer({label: `${label}/program-default-attribute`, size: 16, usage: 32 | 8, mappedAtCreation: true});
        try { new Float32Array(constant.getMappedRange()).set([0, 0, 0, 1]); constant.unmap(); }
        catch (error) { constant.destroy(); constant = null; throw error; }
      }
      // Float32 textures without float32-filterable bind as unfilterable (nearest only).
      const sampleTypeOf = (t, i) => t.sampleType === 'float' && textures?.[i].sampleType === 'unfilterable-float' ? 'unfilterable-float' : t.sampleType;
      const vertexModule = gpuProgramModule(device, {label: `${label}/vertex`, code: vertex});
      const fragmentModule = gpuProgramModule(device, {label: `${label}/fragment`, code: fragment});
      const idLocation = topology === 'triangles' && !provoking && geometry.corners && normalCorners
        ? cornerIdLocation(device, layouts, reflection, vertex) : null;
      const primitiveTopology = points ? 'triangle-list' : provoking === 'line-strip' ? 'line-list' : {triangles: 'triangle-list', lines: 'line-list', 'line-strip': 'line-strip', points: 'point-list'}[topology];
      if (!primitiveTopology) fail('ANIMATION_RENDER_OPTIONS', 'Invalid program topology');
      // Geometry signatures include missing attribute locations. Point programs
      // change stepMode. Neither a live stencil reference nor a blend constant
      // is baked into a pipeline.
      const key = [vertexModule, fragmentModule, uniformLayout, geometry.signature, points, idLocation,
        primitiveTopology, stripIndexFormat, raster.frontFace, raster.cullMode, raster.writeMask,
        raster.depthWriteEnabled, raster.depthCompare, raster.depthBias, raster.depthBiasSlopeScale,
        raster.alphaToCoverage, !!raster.blend, stencil?.stencilReadMask, stencil?.stencilWriteMask];
      for (const b of [raster.blend?.color, raster.blend?.alpha]) key.push(b?.operation, b?.srcFactor, b?.dstFactor);
      for (const f of [stencil?.stencilFront, stencil?.stencilBack]) key.push(f?.compare, f?.failOp, f?.depthFailOp, f?.passOp);
      for (let i = 0; i < colorFormats.length; i++) key.push(outputLocations.has(i));
      reflection.textures.forEach((t, i) => key.push(t.textureBinding, t.samplerBinding,
        sampleTypeOf(t, i), t.viewDimension ?? t.dimension, !!t.comparison));
      // Only the modules and uniform layout have identity semantics. WebIDL
      // may convert the same object to different scalar values on each call.
      const cacheable = key.every((x, i) => i < 3 || x == null || typeof x === 'number' || typeof x === 'string' || typeof x === 'boolean');
      const matchesKey = v => v.key.length === key.length && key.every((x, i) => Object.is(x, v.key[i]));
      const index = cacheable ? variants.findIndex(matchesKey) : -1;
      const hit = variants[index];
      // Re-enter registration after validation, with this draw's bindings.
      // A failed prediction leaves a miss. Synchronous draws never wait.
      if (!hit && cacheable && !immediate && textures) {
        for (const pending of predictions) if (matchesKey(pending)) return {ready: pending.done, retry: true};
      }
      const textureLayout = hit ? hit.textureLayout : reflection.textures.length ? device.createBindGroupLayout({label, entries: reflection.textures.flatMap((t, i) => [
        {binding: t.textureBinding, visibility: VERTEX | FRAGMENT, texture: {sampleType: sampleTypeOf(t, i), viewDimension: t.viewDimension ?? t.dimension}},
        {binding: t.samplerBinding, visibility: VERTEX | FRAGMENT, sampler: {type: t.comparison ? 'comparison' : sampleTypeOf(t, i) === 'float' ? 'filtering' : 'non-filtering'}}])}) : null;
      // The variant key already fixes binding order and layout. Compare the
      // actual GPU views and samplers, never a material or source texture ID.
      // Weak references keep the variant from extending a target's lifetime.
      let textureGroup = null, bindings = null;
      if (textures && textureLayout) {
        const view = (t, i) => t.viewDimension === '2d-array' && t.dimension === 'cube'
          ? textures[i].cubeArrayView ?? textures[i].view : textures[i].view;
        const last = hit?.bindings;
        if (last && reflection.textures.every((t, i) => {
          const selected = view(t, i), sampler = textures[i].sampler;
          return selected && sampler && last.resources[2 * i].deref() === selected &&
            last.resources[2 * i + 1].deref() === sampler;
        })) textureGroup = last.group.deref();
        if (!textureGroup) {
          const entries = reflection.textures.flatMap((t, i) => [
            {binding: t.textureBinding, resource: view(t, i)}, {binding: t.samplerBinding, resource: textures[i].sampler}]);
          textureGroup = device.createBindGroup({label, layout: textureLayout, entries});
          if (cacheable && entries.every(e => e.resource && typeof e.resource === 'object'))
            bindings = {group: new WeakRef(textureGroup), resources: entries.map(e => new WeakRef(e.resource))};
        }
      }
      if (hit) {
        variants.splice(index, 1);
        variants.unshift(hit);
        return {textureGroup, ready: hit.pipelines, hit, bindings};
      }
      const layout = device.createPipelineLayout({label, bindGroupLayouts: textureLayout ? [uniformLayout, textureLayout] : [uniformLayout]});
      const cornerModule = idLocation === null ? null : gpuProgramModule(device, {label: `${label}/corner-vertex`,
        code: vertex.replace('@builtin(vertex_index) f3d_vertex_index: u32', `@location(${idLocation}) f3d_vertex_index: u32`)});
      const modulesReady = Promise.all([vertexModule.ready, fragmentModule.ready, cornerModule?.ready]);
      modulesReady.catch(() => {});
      const pipeline = (frontFace, module = vertexModule.module, buffers = layouts) => device[immediate ? 'createRenderPipeline' : 'createRenderPipelineAsync']({label, layout,
        vertex: {module, entryPoint: 'f3d_vertex', buffers},
        fragment: {module: fragmentModule.module, entryPoint: 'f3d_fragment', targets: colorFormats.map((format, location) =>
          outputLocations.has(location) ? {format, ...(raster.blend ? {blend: raster.blend} : {}), writeMask: raster.writeMask}
            : {format, writeMask: 0})},
        primitive: {topology: primitiveTopology, cullMode: raster.cullMode, frontFace,
          ...(primitiveTopology === 'line-strip' && stripIndexFormat ? {stripIndexFormat} : {})},
        ...(depthFormat ? {depthStencil: {format: depthFormat, depthWriteEnabled: raster.depthWriteEnabled, depthCompare: raster.depthCompare,
          depthBias: raster.depthBias ?? 0, depthBiasSlopeScale: raster.depthBiasSlopeScale ?? 0, ...stencil}} : {}),
        multisample: {count: sampleCount, alphaToCoverageEnabled: raster.alphaToCoverage === true && sampleCount > 1 && format !== null}});
      const pair = programWindingPair(pipeline, raster.frontFace);
      if (cornerModule) {
        const buffers = [...layouts, {arrayStride: 4, attributes: [{shaderLocation: idLocation, offset: 0, format: 'uint32'}]}];
        try { pair.push(...programWindingPair(face => pipeline(face, cornerModule.module, buffers), raster.frontFace)); }
        catch (error) { if (!immediate) Promise.all(pair).catch(() => {}); throw error; }
      }
      const ready = immediate ? pair : Promise.all(pair);
      if (!immediate) ready.catch(() => {});
      return {textureGroup, ready, modulesReady, key: cacheable ? key : null, textureLayout, bindings};
    });
    // Publish only after both winding pipelines, shader modules and the
    // device scopes have succeeded. Immediate draws still return synchronously.
    const remember = (entry, pipelines) => {
      if (!entry?.key && !entry?.bindings) return;
      uniforms.live();
      if (entry.hit) { entry.hit.bindings = entry.bindings; return; }
      variants.unshift({key: entry.key, textureLayout: entry.textureLayout, pipelines, bindings: entry.bindings});
      if (variants.length > 64) variants.pop();
    };
    const validated = allocation => waitForGpuWork(Promise.all([allocation.value?.ready, allocation.errors,
      allocation.value?.modulesReady]), uniforms.stopped);
    function warm() {
      if (!preparedPrograms.length || topology !== 'triangles' || points || raster.blend || !preparedPrograms.includes(program)) return;
      // Only a real draw of a source-matched program supplies the geometry
      // and raster state. Never bind its textures or uniform data to a sibling.
      const candidates = preparedPrograms.slice(0, 16);
      preparedPrograms = [];
      if (!geometry.channels.missing.length && !geometry.instanced)
        prepareFixedLayout?.(geometry.layouts, reflection.attributes);
      const sizes = new Map();
      const matches = (a = [], b = []) => a.length === b.length && a.every((v, i) =>
        v.name === b[i].name && v.location === b[i].location && v.glslType === b[i].glslType);
      for (const other of candidates) {
        const r = other.reflection;
        if (other === program || r.points || !matches(r.attributes, reflection.attributes) || !matches(r.outputs, reflection.outputs)) continue;
        const size = r.uniformBufferSize;
        if (!sizes.has(size)) sizes.set(size, uniforms.prepareLayout(size));
        sizes.get(size).then(layout => {
          const predicted = issue(other, layout, null, false);
          const key = predicted.value?.key;
          const pending = {key, done: validated(predicted)
            .then(([pipelines]) => remember(predicted.value, pipelines))
            .catch(() => {}) // A real selection retries with its own validation.
            .finally(() => predictions.delete(pending))};
          if (key) predictions.add(pending);
        }).catch(() => { /* Leave misses to normal registration, including device validation. */ });
      }
    }
    const build = uniformBinding => {
    const allocated = issue({vertex, fragment, reflection}, uniformBinding.layout, textures, immediate);
    const publish = pipelines => {
      if (allocated.error) throw allocated.error;
      if (validationError) throw validationError;
      uniforms.live();
      return {
      program: true, gpu, reflection, uniformBinding, textureGroup: allocated.value.textureGroup,
      shaderSource: {vertex, fragment},
      pipelines: {normal: pipelines[0], flipped: pipelines[1]}, geometrySignature: geometry.signature,
      points, provoking, topology,
      // Shared indexed corners on Metal can change flat face normals,
      // bump gradients, geometry roughness and implicit cube LOD.
      cornerPipelines: pipelines[2] ? {normal: pipelines[2], flipped: pipelines[3]} : null,
      independentCorners: topology === 'triangles' && !provoking && (pipelines[2] != null ||
        !reflection.usesVertexIndex && (normalCorners ||
          reflection.implicitCubeLod === true && reflection.textures.some((t,i) =>
            t.dimension === 'cube' && textures[i].samplerDescriptor?.lodMaxClamp !== 0))),
      blended: !!raster.blend, alphaMode: raster.blend ? 'BLEND' : 'OPAQUE', blendConstant: raster.blendConstant ?? null, stencilReference,
      surfaceBuffer: null, lit: false, raster: {}, disposed: false,
      };
    };
    if (immediate) {
      validation = Promise.all([validation, allocated.errors, allocated.value?.modulesReady])
        .then(() => uniforms.whenIdle()).then(() => remember(allocated.value, allocated.value?.ready));
      validation.catch(error => { validationError ??= error; });
      return publish(allocated.value?.ready);
    }
    return validated(allocated).then(([pipelines]) => {
      if (allocated.value?.retry) return build(uniformBinding);
      const record = publish(pipelines);
      remember(allocated.value, pipelines);
      if (allocated.value.key) warm();
      return record;
    });
    };
    return immediate ? build(uniforms.registerImmediate(reflection.uniformBufferSize))
      : uniforms.register(reflection.uniformBufferSize).then(build);
  }
  /** Fill one command for a program draw; uniform bytes go to this frame's slice. */
  function stage(record, input, command) {
    const bytes = input.programUniforms;
    const size = record.reflection.uniformBufferSize;
    if (!(bytes instanceof Uint8Array) || bytes.byteLength !== size) fail('ANIMATION_RENDER_VALUE', 'Program draws need their packed uniform bytes');
    const geometry = programGeometrySnapshot(record.gpu, device);
    if (geometry.signature !== record.geometrySignature) fail('ANIMATION_RENDER_GEOMETRY', 'Program geometry layout changed; register it again');
    const extent = geometry.indexBuffer ? geometry.indexCount : geometry.vertexCount;
    let range = geometry.drawRange;
    if (input.programDrawRange !== undefined) {
      range = input.programDrawRange;
      if (input.programRangeCaptured || !range || !Number.isSafeInteger(range.first) || range.first < 0 ||
          !Number.isSafeInteger(range.count) || range.count < 0 || range.first + range.count > extent)
        fail('ANIMATION_RENDER_OPTIONS', 'Captured program draw range must fit the selected geometry');
    }
    // Point expansion uses the same captured interval as indexed draws.
    // Reject requests before consuming either the point or uniform budget.
    const pointPlan = record.points ? snapshotProgramPointRuns(range === geometry.drawRange ? geometry :
      {...geometry, drawRange: range}, input, maxPointDraws - pointDraws, fail) : null;
    if (input.programRangeCaptured !== undefined && typeof input.programRangeCaptured !== 'boolean')
      fail('ANIMATION_RENDER_OPTIONS', 'programRangeCaptured must be boolean');
    const group = input.programRangeGroup;
    if (group !== undefined && (input.programRangeCaptured !== true || !group ||
        ![group.start, group.count].every(value => Number.isSafeInteger(value) && value >= 0)))
      fail('ANIMATION_RENDER_OPTIONS', 'programRangeGroup requires captured nonnegative source start/count');
    // r186's BatchedMesh subdraws use their selected starts/counts after the
    // ordinary geometry-range admission; that range does not clip each batch.
    // Zero intersection admits batches, but a negative source draw count
    // returns before drawing. The snapshot clamps both to zero, so retain
    // the original geometry/group intersection for this admission check.
    if (input.programRangeCaptured === true) {
      const source = geometry.source.drawRange ?? {start: 0, count: Infinity};
      const start = Math.max(source.start, group?.start ?? 0);
      const end = Math.min(source.start + source.count, group ? group.start + group.count : Infinity, extent);
      range = {first: 0, count: end < start ? 0 : extent};
    }
    let first = Math.max(input.first ?? 0, range.first), end = Math.min((input.first ?? 0) + (input.count ?? extent), range.first + range.count, extent);
    const instanceCount = geometry.instanced ? Math.min(input.instanceCount ?? 1, geometry.instanceCapacity) : input.instanceCount ?? 1;
    if (record.points) {
      // firstInstance indexes the source vertex and supplies gl_VertexID in
      // the point shader. Ordered runs retain duplicates and restart breaks.
      const packet = uniforms.stage(record.uniformBinding, bytes);
      pointDraws += pointPlan.runs.length / 2;
      Object.assign(command, {record, first: 0, count: 6, firstInstance: geometry.indexBuffer ? 0 : first, pointCount: pointPlan.count,
        pipeline: input.frontFaceCW ? record.pipelines.flipped : record.pipelines.normal, program: {...packet, pointRuns: pointPlan.runs},
        vertexBuffers: [...geometry.vertexBuffers, ...geometry.channels.missing.map(() => constant)], indexBuffer: null, indexFormat: null,
        instanceCount: pointPlan.count, instanceBindGroup: null, blendConstant: record.blendConstant, stencilReference: record.stencilReference});
      return geometry;
    }
    // WebGL2 restarts every indexed topology, but native WebGPU only restarts
    // strips. Smooth lists use the original buffer unless markers need removal.
    const lowerTopology = record.provoking ?? (geometry.indexBuffer && ['triangles', 'lines', 'points'].includes(record.topology) ? record.topology : null);
    const rotated = lowerTopology ? indices.prepare(record.gpu, geometry, lowerTopology, first, Math.max(first, end),
      record.provoking !== null, record.independentCorners, !!record.cornerPipelines) : null;
    const pipelines = rotated?.sourceIds ? record.cornerPipelines : record.pipelines;
    const vertexBuffers = [...(rotated?.vertexBuffers ?? geometry.vertexBuffers), ...geometry.channels.missing.map(() => constant)];
    if (rotated?.sourceIds) vertexBuffers.push(rotated.sourceIds);
    const packet = uniforms.stage(record.uniformBinding, bytes);
    Object.assign(command, {
      record, first: rotated ? 0 : first, count: rotated ? rotated.count : Math.max(0, end - first),
      pipeline: input.frontFaceCW ? pipelines.flipped : pipelines.normal,
      program: packet,
      vertexBuffers,
      indexBuffer: rotated ? rotated.buffer : geometry.indexBuffer, indexFormat: rotated ? (rotated.buffer ? 'uint32' : null) : geometry.indexFormat,
      instanceCount, firstInstance: 0, instanceBindGroup: null,
      blendConstant: record.blendConstant, stencilReference: record.stencilReference,
    });
    return geometry;
  }
  return {
    async add(gpu, options) { return add(gpu, options); }, stage,
    addImmediate(gpu, options) { return add(gpu, options, true); },
    reserveAdditional: uniforms.reserveAdditional,
    begin(draws) { if (validationError) throw validationError; uniforms.begin(draws); pointDraws = 0; indices.begin(); },
    write() { uniforms.write(); },
    async whenIdle() {
      await waitForGpuWork(validation, uniforms.stopped);
      await uniforms.whenIdle();
      if (validationError) throw validationError;
    },
    get uniformDiagnostics() { return uniforms.diagnostics; },
    dispose() { variants.length = 0; uniforms.dispose(); constant?.destroy(); constant = null; indices.dispose(); },
  };
}
