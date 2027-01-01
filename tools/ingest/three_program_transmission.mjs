/** r186 WebGLRenderer.renderTransmissionPass on the WebGL-surface program route.
 *
 * Route: a retained-JavaScript port (MIT, three.js authors) of r186
 * `renderTransmissionPass`, drawing with the application's own ShaderLib /
 * ShaderMaterial programs (three_program.mjs, compiled with `rows: 'gl'`):
 *
 * - one `WebGLRenderTarget` per camera id, created with r186's options
 *   (HalfFloat, LinearMipmapLinear, 4 samples, working color space) and resized
 *   every frame to the active viewport times `transmissionResolutionScale`;
 * - clear to the renderer clear color (white at alpha 0.5, premultiplied, when
 *   the clear alpha is below 1; a Color background clears to itself at alpha 1),
 *   then the frame's opaque list (background mesh included) with
 *   `onBeforeRender`/`onAfterRender` called again for each object, as r186's
 *   renderObjects does, through render-target program variants (linear output,
 *   no tone mapping);
 * - MSAA resolve and box-filtered mip generation (WebGL generateMipmap);
 * - DoubleSide transmissive objects again with `side = BackSide` (and the two
 *   `needsUpdate` bumps r186 makes), sampling the resolved opaque result while
 *   drawing into the multisampled attachment, then resolve and mips again.
 *
 * GPU storage: rgba16float color (4x MSAA) resolved into a mipmapped
 * rgba16float texture, depth24plus (depth24plus-stencil8 when the WebGL renderer
 * was constructed with stencil). Receivers bind the resolved texture as
 * `transmissionSamplerMap` with r186's sampler (trilinear, clamp).
 *
 * Stated difference: r186 invalidates multisampled depth/stencil after the first
 * resolve, leaving the back-face pass's tests against undefined contents; here
 * the opaque depth/stencil is kept. Missing programs or a resized target raise a
 * THREE_PROGRAM_TRANSMISSION_PREPARE boundary before source callbacks. Captured
 * pass locks select cached raster variants synchronously without replaying those
 * callbacks. Explicit errors: scene.overrideMaterial is skipped exactly as
 * r186 skips it (no pass). No performance claim.
 */
import {createProgramMeshes} from './animation_program_mesh.mjs';
import {scopedGpuOperation} from './gpu_device_loss.mjs';
import {encodeAnimationProgramDraw} from './animation_render_bundles.mjs';
import {applyThreePassClear, applyThreePassMaterial, beginThreePassState} from './three_pass_state.mjs';

export class ThreeProgramTransmissionError extends Error {
  constructor(code, message) { super(`THREE_PROGRAM_TRANSMISSION_${code}: ${message}`); this.name = 'ThreeProgramTransmissionError'; this.code = 'THREE_PROGRAM_TRANSMISSION_' + code; }
}
const fail = (code, message) => { throw new ThreeProgramTransmissionError(code, message); };
const COLOR_FORMAT = 'rgba16float', SAMPLES = 4;
// WebGLRenderStates owns these by scene/render depth and camera id, independently
// of the current canvas or render target. Destination bridges keep their own
// programs, but borrow the same source target identity and GPU image.
const rendererTargets = new WeakMap();
function transmissionPool(renderer, scene) {
  let scenes = renderer && scene ? rendererTargets.get(renderer) : null;
  if (renderer && scene && !scenes) rendererTargets.set(renderer, scenes = new WeakMap());
  let pool = scenes?.get(scene);
  if (!pool) {
    pool = {targets: new Map(), bindings: new Map(), owners: 0};
    scenes?.set(scene, pool);
  }
  return pool;
}

function targetState(T, targets, camera, stencilBuffer) {
  let state = targets.get(camera.id);
  if (!state) {
    const target = new T.WebGLRenderTarget(1, 1, {generateMipmaps: true, type: T.HalfFloatType, minFilter: T.LinearMipmapLinearFilter,
      samples: SAMPLES, stencilBuffer, resolveDepthBuffer: false, resolveStencilBuffer: false,
      storeMultisampledDepthBuffer: false, storeMultisampledStencilBuffer: false, colorSpace: T.ColorManagement.workingColorSpace});
    targets.set(camera.id, state = {target, gpu: null});
  }
  return state;
}

// r186 constructs the public texture before the first opaque draw. The
// device owner allocates its storage later, at the actual viewport size.
export function selectTransmissionTarget(T, renderer, scene, camera) {
  const state = targetState(T, transmissionPool(renderer, scene).targets, camera, renderer._webglConstructorStencil === true);
  renderer._textureHistory?.projectTarget(state.target);
}

function scoped(device, operation) {
  const {value, checks} = scopedGpuOperation(device, operation,
    error => fail('DEVICE', error.message || 'WebGPU operation failed'), {throwOnPop: true});
  return {value, errors: Promise.all(checks)};
}

/** items given to prepare/render: {object, material, group, drawGroup(), side, gpu, compile(), refresh(), pack(bytes, camera, size)}
 * where compile() returns the render-target program variant for (material, object, side),
 * gpu is the program geometry residency it reads, and bindingOf(texture) resolves samplers. */
export function createThreeProgramTransmission({three: T, device, support, bindingOf, captureBatch = null, scene = null, label = 'f3d-program-transmission', maxDraws = 4096, createUniformPageAllocator}) {
  const records = new Map(), lost = new Promise(() => {});
  // r186 closes over the construction attribute, independently of the current
  // destination and later public renderer property changes.
  const owner = support.state?.().renderer;
  const stencilAttachment = owner?._webglConstructorStencil === true;
  const depthFormat = stencilAttachment ? 'depth24plus-stencil8' : 'depth24plus';
  const meshes = createProgramMeshes({device, format: COLOR_FORMAT, depthFormat, sampleCount: SAMPLES, maxDraws, label,
    fail: (code, message) => { throw new ThreeProgramTransmissionError(code.replace(/^ANIMATION_RENDER_/, ''), message); }, scoped, lost, createUniformPageAllocator});
  const sampler = device.createSampler({label, magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge'});
  const pool = transmissionPool(owner, scene);
  pool.owners++;
  const {targets, bindings} = pool;
  const clearColor = new T.Color();
  let disposed = false, mipper = null, pending = [];
  const clearPipelines = new Map();
  let clearValidation = Promise.resolve(), clearError = null;
  const live = () => { if (disposed) fail('DISPOSED', 'Transmission owner is disposed'); if (clearError) throw clearError; };
  const ids = new WeakMap();
  let nextId = 0;
  const idOf = o => { let id = ids.get(o); if (id === undefined) ids.set(o, id = ++nextId); return id; };

  /** currentRenderState.state.transmissionRenderTarget[camera.id], sized as r186 sizes it. */
  function targetFor(camera, width, height) {
    const state = targetState(T, targets, camera, stencilAttachment);
    state.target.setSize(width, height);
    // setSize disposes the previous residency, retaining the target identity.
    owner?._textureHistory?.projectTarget(state.target);
    return state;
  }
  /** GPU storage for a target's current size; true when it had to change. */
  function allocate(state) {
    const width = Math.max(1, Math.floor(state.target.width)), height = Math.max(1, Math.floor(state.target.height));
    if (state.gpu && state.gpu.width === width && state.gpu.height === height) return false;
    if (state.gpu) release(state);
    const mips = Math.floor(Math.log2(Math.max(width, height))) + 1;
    const msaa = device.createTexture({label: `${label}/msaa`, size: [width, height], format: COLOR_FORMAT, sampleCount: SAMPLES, usage: 16});
    const depth = device.createTexture({label: `${label}/depth`, size: [width, height], format: depthFormat, sampleCount: SAMPLES, usage: 16});
    const resolve = device.createTexture({label: `${label}/color`, size: [width, height], format: COLOR_FORMAT, mipLevelCount: mips, usage: 16 | 4});
    state.gpu = {width, height, mips, msaa, depth, resolve, msaaView: msaa.createView(), depthView: depth.createView(),
      levels: Array.from({length: mips}, (_, level) => resolve.createView({baseMipLevel: level, mipLevelCount: 1})),
      binding: {view: resolve.createView(), sampler, sampleType: 'float'}};
    bindings.set(state.target.texture, state.gpu.binding);
    return true;
  }
  function release(state) {
    state.gpu.msaa.destroy(); state.gpu.depth.destroy(); state.gpu.resolve.destroy();
    bindings.delete(state.target.texture); state.gpu = null;
  }

  function lookup(item) {
    const compiled = item.compile();
    const reflection = compiled.program.reflection;
    const values = item.refresh();
    const samplers = support.objectSamplers?.(item.material, item.sourceObject) ?? null;
    const textures = reflection.textures.map(t => {
      const value = samplers?.[t.name] ?? values?.[t.name]?.value, texture = t.element === null ? value : value?.[t.element];
      const b = texture ? (bindings.get(texture) ?? bindingOf(texture)) : bindingOf(null);
      return {view: b.view, sampler: b.sampler, sampleType: b.sampleType ?? 'float', texture: texture ?? null};
    });
    const raster = support.raster(item.material, {side: item.side, ...(item.topology ? {topology: item.topology} : {})});
    // rows:'gl' mirrors clip Y: GL's counter-clockwise front faces are clockwise here.
    const glRaster = {...raster, frontFace: raster.frontFace === 'ccw' ? 'cw' : 'ccw'};
    const geometry = support.geometrySnapshot(item.gpu, device);
    const key = [compiled.key, item.topology ?? 'triangles', idOf(item.gpu), geometry.signature, JSON.stringify(glRaster), ...textures.map(t => idOf(t.view) + ':' + idOf(t.sampler))].join('\u0001');
    return {key, compiled, textures, glRaster, entry: records.get(key)};
  }
  /** Build the records the last render() found missing (and any given now). */
  async function prepare(items = []) {
    live();
    const list = [...pending, ...items];
    pending = [];
    for (const item of list) {
      const {key, compiled, textures, glRaster, entry} = lookup(item);
      if (entry) continue;
      const options = {program: compiled.program, textures, raster: glRaster, topology: item.topology ?? 'triangles',
        ...(item.stripIndexFormat ? {stripIndexFormat: item.stripIndexFormat} : {})};
      const record = await meshes.add(item.gpu, options);
      records.set(key, {record, textures, options, variants: new Map()});
    }
  }

  /** Inspect every camera before any pass runs source callbacks. A later view
   * may need new sampler bindings even when an earlier view is already ready. */
  function preflight(opaqueItems, transmissiveItems, camera, {width, height}) {
    live();
    const state = targetFor(camera, width, height);
    allocate(state);
    // Do not speculatively compile absent back-face programs: onBeforeCompile
    // observes a different shader key for BackSide. Eligibility is checked
    // again at the actual draw, after preceding opaque callbacks.
    const back = transmissiveItems.filter(item => item.material.side === T.DoubleSide && item.object.layers.test(camera.layers));
    const found = new Map([...opaqueItems, ...back.map(item => item.backSide)].map(item => {
      const result = lookup(item);
      if (!result.entry) pending.push(item);
      return [item, result];
    }));
    return [...found.values()].some(result => !result.entry) ? null : {state, gpu: state.gpu, found};
  }

  /** renderTransmissionPass for this frame. Source-visible effects (target size,
   * callbacks, side/needsUpdate toggles) happen now; the returned function
   * submits the pass (after this frame's uploads, before the main pass). */
  function render(opaqueItems, transmissiveItems, camera, {width, height, background, renderer, sourceScene, prepared = null, passState = null, countSource}) {
    live();
    prepared ??= preflight(opaqueItems, transmissiveItems, camera, {width, height});
    if (!prepared) fail('PREPARE', 'Transmission pass programs need prepare()');
    const {state, found} = prepared;
    if (state.gpu !== prepared.gpu || state.target.width !== width || state.target.height !== height)
      fail('PREPARE', 'Transmission target changed after pass preparation');
    meshes.begin();
    let stagedDraws = 0;
    const draw = (item, r, commands) => {
      if (!r?.entry) fail('PREPARE', 'Transmission side or layers introduced an unprepared back-face program');
      const object = item.object, geometry = object.geometry;
      const hooked = object.onBeforeRender !== T.Object3D.prototype.onBeforeRender || object.onAfterRender !== T.Object3D.prototype.onAfterRender;
      if (hooked) object.onBeforeRender(renderer, sourceScene, camera, geometry, item.material, item.group);
      object.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse, object.matrixWorld);
      object.normalMatrix.getNormalMatrix(object.modelViewMatrix);
      const materialHook = item.material.onBeforeRender !== T.Material.prototype.onBeforeRender;
      if (materialHook) item.material.onBeforeRender(renderer, sourceScene, camera, geometry, object, item.group);
      const raster = applyThreePassMaterial(passState, item.material, r.entry.options.raster);
      let record = r.entry.record;
      if (raster !== r.entry.options.raster) {
        const key = JSON.stringify(raster);
        record = r.entry.variants.get(key);
        if (!record) {
          record = meshes.addImmediate(item.gpu, {...r.entry.options, raster});
          r.entry.variants.set(key, record);
        }
      }
      const reflection = record.reflection, batch = object.isBatchedMesh === true;
      const drawCount = batch ? object._multiDrawCount : 1;
      if (!Number.isSafeInteger(drawCount) || drawCount < 0 || drawCount > maxDraws - stagedDraws ||
          batch && (drawCount > object._multiDrawStarts.length || drawCount > object._multiDrawCounts.length))
        fail('LIMIT', 'Transmission batch subdraws exceed their source storage or draw budget');
      // Batch starts use the selected source index, including generated
      // wireframe edges, before any GPU residency index-format promotion.
      const shape = support.geometrySnapshot(item.gpu, device);
      const selectedIndex = shape.source.index;
      const bytesPerElement = selectedIndex ? selectedIndex.array.BYTES_PER_ELEMENT : 1;
      const group = item.drawGroup();
      const drawShape = batch ? shape : item.drawShape(shape, hooked || materialHook);
      const ranges = Array.from({length: drawCount}, (_, id) => {
        const first = batch ? object._multiDrawStarts[id] / bytesPerElement : group?.start ?? 0;
        const count = batch ? object._multiDrawCounts[id] : group?.count ?? 0xffffffff;
        if (!Number.isSafeInteger(first) || first < 0 || !Number.isSafeInteger(count) || count < 0)
          fail('RANGE', 'Transmission subdraws require nonnegative aligned source ranges');
        return {first, count};
      });
      // The source batch callback has selected IDs for this camera/pass. Keep
      // actual uploaded texels before another callback can select a new set.
      if (batch && typeof captureBatch !== 'function') fail('BATCH', 'Batch transmission requires captured texture history');
      const encodeBatch = batch ? captureBatch(object) : null;
      const instanceCount = object.isInstancedMesh ? object.count : geometry.isInstancedBufferGeometry ? geometry.instanceCount : 1;
      for (let id = 0; id < ranges.length; id++) {
        const bytes = new Uint8Array(reflection.uniformBufferSize);
        const current = item.pack(bytes, camera, [state.gpu.width, state.gpu.height, state.gpu.width, state.gpu.height], reflection, batch ? id : null);
        if (current.some((t, k) => (t ?? null) !== r.entry.textures[k].texture)) fail('PREPARE', 'Transmission pass textures changed; call prepare()');
        const command = {};
        meshes.stage(record, {programUniforms: bytes, ...ranges[id], programRangeCaptured: batch,
          ...(!batch ? {programDrawRange: drawShape.drawRange} : {}),
          ...(batch && group ? {programRangeGroup: group} : {}),
          frontFaceCW: object.isMesh === true && object.matrixWorld.determinant() < 0, instanceCount}, command);
        countSource?.(item.topology, drawShape, ranges[id].first, ranges[id].count, instanceCount, batch);
        if (id === 0 && encodeBatch) command.encodeBatch = encodeBatch;
        commands.push(command); stagedDraws++;
      }
      if (hooked) object.onAfterRender(renderer, sourceScene, camera, geometry, item.material, item.group);
    };
    // Source first clears with the renderer's temporary transmission color.
    // A Color background only replaces those pixels if its later clear writes.
    const rendererState = support.state(), acceptedClear = rendererState.transmissionClearColor;
    if (acceptedClear) clearColor.setRGB(...acceptedClear.slice(0, 3));
    else renderer.getClearColor(clearColor);
    const sourceAlpha = acceptedClear?.[3] ?? renderer.getClearAlpha();
    let alpha = sourceAlpha;
    if (alpha < 1) { clearColor.setRGB(1, 1, 1); alpha = 0.5; }
    let clear = [clearColor.r * alpha, clearColor.g * alpha, clearColor.b * alpha, alpha];
    // clear() requests both write masks even without a stencil attachment.
    // Resolve its locked-mask effects before any source draw callback runs.
    const clearPolicy = applyThreePassClear(passState, {loadOp: 'clear', depthLoadOp: 'clear',
      ...(stencilAttachment ? {stencilLoadOp: 'clear', clearStencil: renderer._clearStencil & 0xff} : {})},
    {depth: true, stencil: true});
    const backgroundFlags = rendererState.passAutoClear === undefined ? {
      color: renderer.autoClearColor, depth: renderer.autoClearDepth, stencil: renderer.autoClearStencil,
    } : rendererState.passBackgroundClear;
    if ((rendererState.passAutoClear ?? renderer.autoClear) || background?.isColor) {
      // WebGLBackground.render restores unlocked color/depth masks before its
      // optional aspect clears. No draw separates the clears, so merge only
      // the aspects actually written while retaining both logical transitions.
      const masks = beginThreePassState(passState);
      if (masks) {
        if (!masks.colorLocked) masks.colorMask = true;
        if (!masks.depthLocked) masks.depthMask = true;
      }
      const second = applyThreePassClear(passState, {
        loadOp: backgroundFlags.color ? 'clear' : 'load', depthLoadOp: backgroundFlags.depth ? 'clear' : 'load',
        ...(stencilAttachment ? {stencilLoadOp: backgroundFlags.stencil ? 'clear' : 'load', clearStencil: renderer._clearStencil & 0xff} : {}),
      }, {depth: !!backgroundFlags.depth, stencil: !!backgroundFlags.stencil});
      if (second.loadOp === 'clear') {
        clearPolicy.loadOp = 'clear';
        if (background?.isColor) clear = [background.r, background.g, background.b, 1];
      }
      if (second.depthLoadOp === 'clear') clearPolicy.depthLoadOp = 'clear';
      if (second.stencilLoadOp === 'clear') {
        clearPolicy.stencilLoadOp = 'clear'; clearPolicy.clearStencil = second.clearStencil;
        delete clearPolicy.clearStencilMask;
        if (second.clearStencilMask !== undefined) clearPolicy.clearStencilMask = second.clearStencilMask;
      }
    }
    const opaqueCommands = [], backCommands = [];
    const previousTarget = renderer._renderTarget, previousFace = renderer._activeCubeFace,
      previousMip = renderer._activeMipmapLevel, previousToneMapping = renderer.toneMapping,
      previousViewport = camera.viewport, previousClear = renderer.getClearColor(new T.Color()), previousAlpha = renderer.getClearAlpha();
    try {
      // This target is owned here, not by the facade's ordinary target pool.
      // Publish its source identity while its callbacks run, as the pinned
      // renderer does when it selects the transmission target.
      renderer._renderTarget = state.target; renderer._activeCubeFace = 0; renderer._activeMipmapLevel = 0;
      renderer.toneMapping = T.NoToneMapping;
      if (sourceAlpha < 1) renderer.setClearColor(0xffffff, 0.5);
      if (previousViewport !== undefined) camera.viewport = undefined;
      opaqueItems.forEach(item => {
        if (item.object.layers.test(camera.layers)) draw(item, found.get(item), opaqueCommands);
      });
      transmissiveItems.forEach(item => {
        const material = item.material, currentSide = material.side;
        if (currentSide !== T.DoubleSide || !item.object.layers.test(camera.layers)) return;
        try {
          material.side = T.BackSide; material.needsUpdate = true;
          item.backSide.beforeDraw?.();
          draw(item.backSide, found.get(item.backSide), backCommands);
        } finally {
          material.side = currentSide; material.needsUpdate = true;
          item.backSide.afterDraw?.();
        }
      });
    } finally {
      renderer._renderTarget = previousTarget; renderer._activeCubeFace = previousFace; renderer._activeMipmapLevel = previousMip;
      renderer.toneMapping = previousToneMapping;
      renderer.setClearColor(previousClear, previousAlpha);
      if (previousViewport !== undefined) camera.viewport = previousViewport;
    }
    const gpu = state.gpu, depthClearValue = support.state().reversedDepthBuffer === true ? 0 : 1;
    return () => submit(gpu, clear, opaqueCommands, backCommands, depthClearValue, clearPolicy);
  }
  function encodeDraws(encoder, commands, descriptor, gpu, maskedClear = null) {
    let pass = null, previous = null, started = false;
    const segmented = commands.some(command => command.encodeBatch);
    const begin = () => {
      previous = null;
      const colorAttachments = descriptor.colorAttachments.map(attachment => ({...attachment,
        ...(started ? {loadOp: 'load'} : {}), ...(segmented ? {storeOp: 'store'} : {})}));
      const depthStencilAttachment = {...descriptor.depthStencilAttachment,
        ...(started ? {depthLoadOp: 'load', ...(stencilAttachment ? {stencilLoadOp: 'load'} : {})} : {}),
        ...(segmented ? {depthStoreOp: 'store', ...(stencilAttachment ? {stencilStoreOp: 'store'} : {})} : {})};
      pass = encoder.beginRenderPass({...descriptor, colorAttachments, depthStencilAttachment});
      pass.setViewport(0, 0, gpu.width, gpu.height, 0, 1);
      if (!started && maskedClear) {
        pass.setPipeline(maskedClear.pipeline); pass.setStencilReference(maskedClear.reference); pass.draw(3);
      }
      started = true;
    };
    for (const c of commands) {
      if (c.encodeBatch) {
        if (pass) { pass.end(); pass = null; }
        c.encodeBatch(encoder);
      }
      if (!pass) begin();
      if (!c.count || !c.instanceCount) continue;
      if (c.blendConstant) pass.setBlendConstant(c.blendConstant);
      if (c.stencilReference !== null && c.stencilReference !== undefined) pass.setStencilReference(c.stencilReference);
      encodeAnimationProgramDraw(pass, c, previous);
      previous = c;
    }
    // Empty source lists still clear and resolve the transmission target.
    if (!pass) begin();
    pass.end();
  }
  function maskedStencilClear(mask, reference) {
    if (clearError) throw clearError;
    let pipeline = clearPipelines.get(mask);
    if (!pipeline) {
      const created = scoped(device, () => {
        const module = device.createShaderModule({label: `${label}/stencil-clear`, code: `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }`});
        return device.createRenderPipeline({label: `${label}/stencil-clear`, layout: 'auto',
          vertex: {module, entryPoint: 'vs'}, fragment: {module, entryPoint: 'fs', targets: [{format: COLOR_FORMAT, writeMask: 0}]},
          depthStencil: {format: depthFormat, depthWriteEnabled: false, depthCompare: 'always',
            stencilFront: {compare: 'always', passOp: 'replace'}, stencilBack: {compare: 'always', passOp: 'replace'}, stencilWriteMask: mask},
          multisample: {count: SAMPLES}});
      });
      const validation = created.errors.catch(error => {
        if (clearPipelines.get(mask) === created.value) clearPipelines.delete(mask);
        clearError ??= error;
        throw error;
      });
      clearValidation = Promise.all([clearValidation, validation]);
      clearValidation.catch(() => {});
      pipeline = created.value; clearPipelines.set(mask, pipeline);
    }
    return {pipeline, reference};
  }
  function submit(gpu, clear, opaqueCommands, backCommands, depthClearValue, clearPolicy) {
    meshes.write();
    const encoder = device.createCommandEncoder({label});
    const back = backCommands.length > 0;
    const maskedClear = clearPolicy.clearStencilMask === undefined ? null
      : maskedStencilClear(clearPolicy.clearStencilMask, clearPolicy.clearStencil);
    encodeDraws(encoder, opaqueCommands, {label,
      colorAttachments: [{view: gpu.msaaView, resolveTarget: gpu.levels[0], clearValue: clear, loadOp: clearPolicy.loadOp, storeOp: back ? 'store' : 'discard'}],
      depthStencilAttachment: {view: gpu.depthView, depthClearValue, depthLoadOp: clearPolicy.depthLoadOp, depthStoreOp: back ? 'store' : 'discard',
        ...(stencilAttachment ? {stencilLoadOp: maskedClear ? 'load' : clearPolicy.stencilLoadOp,
          stencilClearValue: clearPolicy.clearStencil, stencilStoreOp: back ? 'store' : 'discard'} : {})}}, gpu, maskedClear);
    generateMips(encoder, gpu);
    if (back) {
      // The back faces sample the resolved texture, so this pass only writes the
      // multisampled attachment; an empty pass then resolves it.
      encodeDraws(encoder, backCommands, {label, colorAttachments: [{view: gpu.msaaView, loadOp: 'load', storeOp: 'store'}],
        depthStencilAttachment: {view: gpu.depthView, depthLoadOp: 'load', depthStoreOp: 'discard',
          ...(stencilAttachment ? {stencilLoadOp: 'load', stencilStoreOp: 'discard'} : {})}}, gpu);
      encoder.beginRenderPass({label, colorAttachments: [{view: gpu.msaaView, resolveTarget: gpu.levels[0], loadOp: 'load', storeOp: 'discard'}]}).end();
      generateMips(encoder, gpu);
    }
    device.queue.submit([encoder.finish()]);
  }
  function generateMips(encoder, gpu) {
    if (!mipper) {
      const module = device.createShaderModule({label: `${label}/mips`, code: `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct V { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return V(vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0), vec2<f32>(xy.x, 1.0 - xy.y));
}
@fragment fn fs(v: V) -> @location(0) vec4<f32> { return textureSampleLevel(src, smp, v.uv, 0.0); }`});
      const pipeline = device.createRenderPipeline({label, layout: 'auto', vertex: {module, entryPoint: 'vs'}, fragment: {module, entryPoint: 'fs', targets: [{format: COLOR_FORMAT}]}});
      mipper = {pipeline, sampler: device.createSampler({label, minFilter: 'linear', magFilter: 'linear'})};
    }
    for (let level = 1; level < gpu.mips; level++) {
      const group = device.createBindGroup({layout: mipper.pipeline.getBindGroupLayout(0), entries: [{binding: 0, resource: gpu.levels[level - 1]}, {binding: 1, resource: mipper.sampler}]});
      const pass = encoder.beginRenderPass({label, colorAttachments: [{view: gpu.levels[level], loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store'}]});
      pass.setPipeline(mipper.pipeline); pass.setBindGroup(0, group); pass.draw(3); pass.end();
    }
  }
  return Object.freeze({
    prepare, preflight, render,
    async whenIdle() { await Promise.all([meshes.whenIdle(), clearValidation]); if (clearError) throw clearError; },
    /** r186's transmissionRenderTarget for a camera, created/sized as the pass does (uniform refresh reads it). */
    target(camera, width, height) { live(); const state = targetFor(camera, width, height); allocate(state); return state.target; },
    /** Receiver binding of a transmission target texture, or undefined. */
    binding: texture => bindings.get(texture),
    get pending() { return pending.length; },
    dispose() {
      if (disposed) return;
      disposed = true;
      if (--pool.owners === 0) {
        rendererTargets.get(owner)?.delete(scene);
        for (const state of targets.values()) { if (state.gpu) release(state); state.target.dispose(); }
        targets.clear();
      }
      records.clear(); clearPipelines.clear(); meshes.dispose(); pending = [];
    },
  });
}
