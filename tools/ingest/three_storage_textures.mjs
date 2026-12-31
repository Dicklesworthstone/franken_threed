/** Renderer-owned 2D/array/3D StorageTexture residency shared by TSL compute and scenes.
 * No source pixels, readbacks, upload shadows or retained renderer submissions.
 * Views keep native WebGPU orientation. Writes may refresh the mip pyramid on
 * the GPU; ordinary material bindings sample the same allocation. */
import {submitStorageArrayMips} from './gpu_storage_array_mips.mjs';
import {submitStorageVolumeMips} from './gpu_storage_volume_mips.mjs';
import {NATIVE_MIP_SHADER} from './three_textures.mjs';
import {inspectStorageTextureCopy} from './three_texture_copy_plan.mjs';
import {scopedGpuOperation, subscribeGpuDeviceLoss} from './gpu_device_loss.mjs';

export class ThreeStorageTextureError extends Error {
  constructor(code, message) {
    super(`THREE_STORAGE_TEXTURE_${code}: ${message}`);
    this.name = 'ThreeStorageTextureError'; this.code = `THREE_STORAGE_TEXTURE_${code}`;
  }
}
const fail = (code, message) => { throw new ThreeStorageTextureError(code, message); };
const positive = n => Number.isSafeInteger(n) && n > 0;
const accessNames = new Map([['readOnly', 'read-only'], ['writeOnly', 'write-only'], ['readWrite', 'read-write']]);
const tier1StorageFormats = new Set(['r8unorm', 'rg8unorm', 'r8snorm', 'rg8snorm', 'r16float', 'rg16float']);
const snormStorageFormats = new Set(['r8snorm', 'rg8snorm', 'rgba8snorm']);

export function inspectThreeStorageTexture(texture, three) {
  if (typeof three?.Texture !== 'function' || !(texture instanceof three.Texture) || !texture.isStorageTexture)
    fail('SOURCE', 'Expected a pinned Three StorageTexture');
  const array = texture.isArrayTexture === true, volume = texture.is3DTexture === true;
  const depth = array || volume ? texture.image?.depth : 1;
  if ((array && volume) || texture.isCubeTexture || texture.isRenderTargetTexture ||
      !positive(texture.image?.width) || !positive(texture.image?.height) || !positive(depth) ||
      (!array && !volume && (texture.image.depth ?? 1) !== 1))
    fail('SHAPE', 'Storage residency requires positive 2D, array or 3D dimensions');
  const viewDimension = volume ? '3d' : array ? '2d-array' : '2d';
  if (texture.image.data != null || texture.mipmaps?.length || texture.internalFormat != null ||
      ![three.NoColorSpace, three.LinearSRGBColorSpace].includes(texture.colorSpace))
    fail('FORMAT', 'Storage textures require linear GPU-authored data and no internal-format override');
  let format, texelBytes, integerType = null;
  const signedByte = three.ByteType !== undefined && texture.type === three.ByteType;
  if (texture.type === three.UnsignedByteType || signedByte || texture.type === three.HalfFloatType) {
    const channel = [[three.RedFormat, 'r', 1], [three.RGFormat, 'rg', 2], [three.RGBAFormat, 'rgba', 4]]
      .find(([source]) => texture.format === source);
    if (channel) [format, texelBytes] = texture.type === three.HalfFloatType
      ? [`${channel[1]}16float`, channel[2] * 2] : [`${channel[1]}8${signedByte ? 'snorm' : 'unorm'}`, channel[2]];
  } else if (texture.type === three.FloatType) {
    if (texture.format === three.RedFormat) [format, texelBytes] = ['r32float', 4];
    else if (texture.format === three.RGFormat) [format, texelBytes] = ['rg32float', 8];
    else if (texture.format === three.RGBAFormat) [format, texelBytes] = ['rgba32float', 16];
  }
  // r186 getFormat admits both the ordinary and explicit integer format names
  // with IntType/UnsignedIntType. Never lower IDs/bitfields through float texels.
  if ((three.IntType !== undefined && texture.type === three.IntType) ||
      (three.UnsignedIntType !== undefined && texture.type === three.UnsignedIntType)) {
    integerType = texture.type === three.IntType ? 'sint' : 'uint';
    const channels = [[three.RedFormat, three.RedIntegerFormat, 'r', 4],
      [three.RGFormat, three.RGIntegerFormat, 'rg', 8], [three.RGBAFormat, three.RGBAIntegerFormat, 'rgba', 16]]
      .find(([ordinary, explicit]) => texture.format !== undefined && (texture.format === ordinary || texture.format === explicit));
    if (channels) [format, texelBytes] = [`${channels[2]}32${integerType}`, channels[3]];
  }
  if (!format) fail('FORMAT', 'Storage color must be R/RG/RGBA8 unorm/snorm, 16F or 32-bit float, sint or uint');
  // r186 StorageArrayTexture/Storage3DTexture omit mipmapsAutoUpdate. Undefined
  // is disabled there; preserve the source object rather than inventing a flag.
  if (typeof texture.generateMipmaps !== 'boolean' ||
      (typeof texture.mipmapsAutoUpdate !== 'boolean' && !((array || volume) && texture.mipmapsAutoUpdate === undefined)))
    fail('MIPS', 'Expected boolean storage mipmap controls');
  const {width, height} = texture.image;
  const mipLevelCount = texture.generateMipmaps ? 1 + Math.floor(Math.log2(Math.max(width, height, volume ? depth : 1))) : 1;
  let bytes = 0;
  for (let level = 0; level < mipLevelCount; level++)
    bytes += Math.max(1, Math.floor(width / 2 ** level)) * Math.max(1, Math.floor(height / 2 ** level)) *
      (volume ? Math.max(1, Math.floor(depth / 2 ** level)) : depth) * texelBytes;
  if (!Number.isSafeInteger(bytes)) fail('BUDGET', 'Storage texture size exceeds safe integer precision');
  return {width, height, depth, viewDimension, format, texelBytes, mipLevelCount, bytes, integerType,
    float32: texture.type === three.FloatType, key: `${viewDimension}/${width}/${height}/${depth}/${format}/${mipLevelCount}`};
}

function samplerOf(texture, three, shape, device) {
  const filters = new Map([[three.NearestFilter, 'nearest'], [three.LinearFilter, 'linear']]);
  const minFilters = new Map([[three.NearestFilter, ['nearest', 'nearest']], [three.LinearFilter, ['linear', 'nearest']],
    [three.NearestMipmapNearestFilter, ['nearest', 'nearest']], [three.NearestMipmapLinearFilter, ['nearest', 'linear']],
    [three.LinearMipmapNearestFilter, ['linear', 'nearest']], [three.LinearMipmapLinearFilter, ['linear', 'linear']]]);
  const wraps = new Map([[three.ClampToEdgeWrapping, 'clamp-to-edge'], [three.RepeatWrapping, 'repeat'], [three.MirroredRepeatWrapping, 'mirror-repeat']]);
  const magFilter = filters.get(texture.magFilter), min = minFilters.get(texture.minFilter);
  const addressModeU = wraps.get(texture.wrapS), addressModeV = wraps.get(texture.wrapT);
  const addressModeW = shape.viewDimension === '3d' ? wraps.get(texture.wrapR) : undefined;
  if (shape.viewDimension === '3d' && !addressModeW) fail('SAMPLER', 'Expected source volume wrapR');
  if (!magFilter || !min || !addressModeU || !addressModeV || !Number.isFinite(texture.anisotropy) || texture.anisotropy < 1 || texture.compareFunction != null)
    fail('SAMPLER', 'Expected ordinary source texture filters and wrapping');
  const [minFilter, mipmapFilter] = min;
  const filtering = magFilter === 'linear' || minFilter === 'linear' || mipmapFilter === 'linear';
  if (shape.integerType && filtering) fail('SAMPLER', 'Integer texture bindings require nearest, non-filtering samplers');
  if (shape.float32 && filtering && !device?.features?.has?.('float32-filterable'))
    fail('SAMPLER', 'Linear float32 sampling requires float32-filterable; use nearest filters');
  return {magFilter, minFilter, mipmapFilter, addressModeU, addressModeV, ...(addressModeW ? {addressModeW} : {}),
    // r186 uses the nearest mip for LinearFilter and NearestFilter too.
    // The sampled texture view determines which levels actually exist.
    lodMinClamp: 0, lodMaxClamp: 32,
    maxAnisotropy: magFilter === 'linear' && minFilter === 'linear' && mipmapFilter === 'linear' ? Math.min(16, Math.floor(texture.anisotropy)) : 1};
}

// Center-sampled bilinear reduction, including NPOT extents. textureLoad keeps
// float32 mips full precision even on devices without float32-filterable.
const MIPS = `
@group(0) @binding(0) var source: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1,-1), vec2f(3,-1), vec2f(-1,3));
  return vec4f(p[i], 0, 1);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let size = vec2i(textureDimensions(source));
  let output_size = max(size / 2, vec2i(1));
  let uv = p.xy / vec2f(output_size) * vec2f(size) - 0.5;
  let base = vec2i(floor(uv)); let f = fract(uv);
  let hi = size - 1;
  let a = textureLoad(source, clamp(base, vec2i(0), hi), 0);
  let b = textureLoad(source, clamp(base + vec2i(1,0), vec2i(0), hi), 0);
  let c = textureLoad(source, clamp(base + vec2i(0,1), vec2i(0), hi), 0);
  let d = textureLoad(source, clamp(base + vec2i(1,1), vec2i(0), hi), 0);
  return mix(mix(a,b,f.x), mix(c,d,f.x), f.y);
}`;

export function createThreeStorageTextures(three, {getDevice, signal = null, info = null, maxTextures = 256, maxBytes = 256 * 1024 * 1024} = {}) {
  if (typeof getDevice !== 'function' || !positive(maxTextures) || !positive(maxBytes)) fail('OPTIONS', 'Expected storage texture owner options');
  const entries = new Map(), mipPipelines = new Map(), pending = new Set(), borrowed = new Set();
  let allocatedBytes = 0, terminal = null, watchedDevice = null, releaseDeviceLoss = null;
  const stopped = new AbortController();
  const live = () => { if (terminal) throw terminal; };
  function retire(entry) {
    if (!entry.alive) return;
    entry.alive = false; entry.texture.removeEventListener('dispose', entry.onDispose);
    info?._releaseTexture(entry.texture, entry);
    entry.native?.destroy(); allocatedBytes -= entry.charged; entry.charged = 0;
    if (entries.get(entry.texture) === entry) entries.delete(entry.texture);
  }
  function stop(error) {
    if (terminal) return;
    terminal = error instanceof Error ? error : new ThreeStorageTextureError('ABORTED', String(error ?? 'Texture execution stopped'));
    releaseDeviceLoss?.(); releaseDeviceLoss = null;
    stopped.abort(terminal);
    for (const entry of [...entries.values()]) retire(entry);
    mipPipelines.clear(); signal?.removeEventListener('abort', abort);
  }
  const abort = () => stop(signal.reason);
  if (signal?.aborted) abort(); else signal?.addEventListener('abort', abort, {once: true});
  function device() {
    live(); const value = getDevice();
    if (!value) fail('DEVICE', 'Initialize the renderer before acquiring texture residency');
    if (watchedDevice && watchedDevice !== value) fail('DEVICE', 'Storage textures cannot migrate between devices');
    if (!watchedDevice) {
      watchedDevice = value;
      if (value.lost?.then) releaseDeviceLoss = subscribeGpuDeviceLoss(value.lost,
        info => stop(new ThreeStorageTextureError('DEVICE_LOST', info?.message ?? 'Device lost')), stop);
    }
    return value;
  }
  function checked(run, validation) {
    const d = device();
    try {
      const {value, checks} = scopedGpuOperation(d, () => run(d),
        error => { throw new ThreeStorageTextureError('GPU', error.message); }, {throwOnPop: true});
      // A reported destination failure must not wait for another native scope
      // or an unfinished producer. Successful work still joins every check.
      const task = Promise.all([validation, ...checks]).then(() => {}).catch(error => { stop(error); throw error; });
      pending.add(task); task.finally(() => pending.delete(task)).catch(() => {});
      return value;
    } catch (error) {
      Promise.resolve(validation).catch(() => {});
      stop(error); throw error;
    }
  }
  function capture(texture) {
    live(); const shape = inspectThreeStorageTexture(texture, three);
    let entry = entries.get(texture);
    // r186 updateTexture calls WebGPUTextureUtils.createTexture again on a
    // new version. StorageTexture.setSize disposes first, needsUpdate does not.
    if (entry?.native && entry.version !== texture.version)
      throw new Error('THREE.WebGPUTextureUtils: Texture already initialized.');
    if (entry && entry.shape.key !== shape.key) { retire(entry); entry = null; }
    if (!entry) {
      if (entries.size >= maxTextures) fail('BUDGET', 'Storage texture count exceeds maxTextures');
      entry = {texture, shape, alive: true, native: null, view: null, charged: 0, mipsDirty: false, computeMipsDirty: false, views: new Map(), samplers: new Map(),
        source: texture.source, version: texture.version};
      entry.proof = Object.freeze({texture, identity: Object.freeze({})});
      entry.onDispose = () => retire(entry);
      texture.addEventListener('dispose', entry.onDispose); entries.set(texture, entry);
    }
    return entry;
  }
  function assertCurrent(entry) {
    live();
    if (!entry?.alive || entries.get(entry.texture) !== entry || inspectThreeStorageTexture(entry.texture, three).key !== entry.shape.key)
      fail('STALE', 'Storage texture was resized, disposed or reconfigured before its queued use');
    return entry;
  }
  // Storage textures have no CPU upload history. One live residency therefore
  // supplies an opaque identity for source compute-before-render ordering.
  // Merely recognizing isStorageTexture is insufficient: a resize or disposal
  // must never authorize a dispatch against an earlier draw's allocation.
  function identityOf(texture) {
    live();
    const entry = entries.get(texture);
    // Source storage version changes request a second native allocation. Its
    // mip generation is also binding-order-sensitive, so only unchanged,
    // single-level storage may cross this pending-parent boundary.
    return entry?.alive && entry.source === texture.source && entry.version === texture.version &&
      entry.shape.mipLevelCount === 1 && inspectThreeStorageTexture(texture, three).key === entry.shape.key
      ? entry.proof.identity : null;
  }
  function capturedIdentity(snapshot) {
    const entry = snapshot?.entry;
    return entry && entries.get(entry.texture) === entry && identityOf(entry.texture) === entry.proof.identity
      ? entry.proof : null;
  }
  function checkFormat(shape) {
    // R/RG compact storage needs tier1. Core rgba8snorm storage is sufficient
    // for array/volume compute mips, but our 2D allocation also has render
    // attachment usage, which requires tier1 for every signed normalized format.
    const renderSnorm = shape.viewDimension === '2d' && snormStorageFormats.has(shape.format);
    if ((tier1StorageFormats.has(shape.format) || renderSnorm) && !device().features?.has?.('texture-formats-tier1'))
      fail('FEATURE', 'Compact or signed normalized storage requires texture-formats-tier1 for this usage');
  }
  function checkExtent(shape) {
    const d = device(), {width, height, depth, viewDimension} = shape;
    checkFormat(shape);
    const volume = viewDimension === '3d';
    const limit = volume ? (d.limits.maxTextureDimension3D ?? 2048) : d.limits.maxTextureDimension2D;
    if (width > limit || height > limit || (volume && depth > limit)) fail('LIMIT', 'Storage texture exceeds device dimensions');
    if (!volume && depth > (d.limits.maxTextureArrayLayers ?? 256)) fail('LIMIT', 'Storage texture exceeds device array layers');
  }
  // Preflight a whole transfer before either resource owner allocates a prefix.
  function validateAllocations(candidates) {
    if (!Array.isArray(candidates)) fail('OPTIONS', 'Expected captured storage entries');
    let needed = 0;
    for (const entry of new Set(candidates)) {
      assertCurrent(entry); checkExtent(entry.shape);
      if (borrowed.has(entry)) fail('REENTRANT', 'Storage texture is already borrowed by a submission');
      if (!entry.native) needed += entry.shape.bytes;
    }
    if (!Number.isSafeInteger(needed) || needed > maxBytes - allocatedBytes)
      fail('BUDGET', 'Storage texture copy endpoints exceed maxBytes');
  }
  // The callback must submit before returning. Other renderer-owned resources
  // can participate in the same native command without bypassing this owner's
  // validation, mip policy, disposal checks or completion accounting.
  function withTexture(entry, callback, write = null, {validation} = {}) {
    if (typeof callback !== 'function') fail('CALLBACK', 'Expected a synchronous native texture callback');
    if (write !== null && (write.entry !== entry || write.kind !== 'storage' || write.access === 'read-only'))
      fail('ACCESS', 'Expected a captured storage write for the borrowed texture');
    validateAllocations([entry]); ensure(entry);
    if (write === null) refreshMips(entry);
    borrowed.add(entry);
    try {
      const result = checked(() => {
        const value = callback(entry.native);
        if (value?.then) fail('CALLBACK', 'Native texture callbacks must submit synchronously');
        assertCurrent(entry); return value;
      }, validation);
      if (write !== null) written([write]);
      return result;
    } finally { borrowed.delete(entry); }
  }
  function ensure(entry) {
    assertCurrent(entry);
    if (entry.native) return entry;
    checkExtent(entry.shape);
    const d = device(), {width, height, depth, viewDimension, mipLevelCount, format, bytes} = entry.shape;
    const volume = viewDimension === '3d';
    if (bytes > maxBytes - allocatedBytes) fail('BUDGET', 'Storage texture allocations exceed maxBytes');
    // All uses share this allocation. Only ordinary 2D mips need render attachments.
    checked(d => {
      entry.native = d.createTexture({label: entry.texture.name || 'f3d-storage-texture',
        size: [width, height, depth], dimension: volume ? '3d' : '2d', mipLevelCount, sampleCount: 1, format,
        usage: 1 | 2 | 4 | 8 | (viewDimension === '2d' ? 16 : 0)});
      allocatedBytes += bytes; entry.charged = bytes;
      entry.view = entry.native.createView(viewDimension === '2d' ? {} : {dimension: viewDimension});
    });
    info?._trackTexture(entry.texture, entry);
    return entry;
  }
  function bindingSnapshot(binding, entry) {
    const d = device();
    checkFormat(entry.shape);
    // r186 SampledTexture extends Sampler, so both flags are true.
    if (binding.isSampler && !binding.isSampledTexture) return {entry, kind: 'sampler', sampler: samplerOf(binding.texture, three, entry.shape, d)};
    if (!binding.isSampledTexture) fail('BINDING', 'Expected a sampled or storage texture binding');
    if (!binding.store) return {entry, kind: 'sampled', autoMips: binding.texture.mipmapsAutoUpdate,
      generateMips: binding.texture.generateMipmaps};
    const access = accessNames.get(binding.access), mipLevel = binding.mipLevel ?? 0;
    if (!access || !Number.isSafeInteger(mipLevel) || mipLevel < 0 || mipLevel >= entry.shape.mipLevelCount)
      fail('BINDING', 'Expected source storage access and an allocated mip level');
    // Neither tier1 nor tier2 enables read-write access for these formats.
    if (snormStorageFormats.has(entry.shape.format) && access === 'read-write')
      fail('ACCESS', 'Signed normalized storage textures require separate read-only and write-only uses');
    if (tier1StorageFormats.has(entry.shape.format) && access === 'read-write') {
      if (entry.shape.format === 'rg8unorm' || entry.shape.format === 'rg16float')
        fail('ACCESS', 'Two-channel compact storage textures require separate read-only and write-only uses');
      if (!d.features?.has?.('texture-formats-tier2'))
        fail('FEATURE', 'Read-write compact storage textures require texture-formats-tier2');
    }
    // Integer labels have no implicit interpolation/reduction policy. Admit
    // manual mips, but never feed integer storage into float-only mip shaders.
    // Check the captured write controls, not later changes during a queued use.
    if (entry.shape.integerType && entry.shape.mipLevelCount > 1 && mipLevel === 0 &&
        access !== 'read-only' && binding.texture.mipmapsAutoUpdate === true)
      fail('MIPS', 'Integer storage mipmaps require explicit compute writes; disable mipmapsAutoUpdate');
    return {entry, kind: 'storage', access, mipLevel, autoMips: binding.texture.mipmapsAutoUpdate};
  }
  function captureBinding(binding) { return bindingSnapshot(binding, capture(binding.texture)); }
  function layoutOf(binding) {
    live();
    // Graphics and compute program reflection must not replace the residency
    // of a texture an earlier pending draw already captured.
    return layout(bindingSnapshot(binding, {shape: inspectThreeStorageTexture(binding.texture, three)}));
  }
  function captureCopy(sourceTexture, destinationTexture, region = null, position = null, sourceLevel = 0, destinationLevel = 0) {
    const source = capture(sourceTexture), destination = capture(destinationTexture);
    const plan = inspectStorageTextureCopy(source.shape, destination.shape, region, position,
      sourceLevel, destinationLevel, source === destination);
    // Reuse write admission and capture the mip policy at the source call.
    const write = plan.empty ? null : captureBinding({texture: destinationTexture, isSampledTexture: true,
      store: true, access: 'writeOnly', mipLevel: destinationLevel});
    return Object.freeze({source, destination, plan, write});
  }
  function copy({source, destination, plan, write}) {
    assertCurrent(source); assertCurrent(destination);
    if (plan.empty) return false;
    validateAllocations([source, destination]);
    ensure(source); ensure(destination); refreshMips(source);
    checked(d => {
      const encoder = d.createCommandEncoder({label: 'f3d-storage-texture-copy'});
      encoder.copyTextureToTexture({texture: source.native, mipLevel: plan.sourceLevel, origin: plan.sourceOrigin},
        {texture: destination.native, mipLevel: plan.destinationLevel, origin: plan.destinationOrigin}, plan.size);
      assertCurrent(source); assertCurrent(destination);
      d.queue.submit([encoder.finish()]);
    });
    // A level-zero copy has the same mip consequences as a compute write;
    // manual higher-mip copies must not be overwritten by base regeneration.
    written([write]); return true;
  }
  function layout(snapshot) {
    const {entry, kind} = snapshot;
    // Match the sampled texture's feature-dependent layout, not merely its
    // integer flag. Nearest R/RG/RGBA32F sampling is valid without enabling
    // float32-filterable and must bind a non-filtering sampler in that case.
    if (kind === 'sampler') return {sampler: {type: entry.shape.integerType ||
      entry.shape.float32 && !device().features?.has?.('float32-filterable') ? 'non-filtering' : 'filtering'}};
    if (kind === 'storage') return {storageTexture: {access: snapshot.access, format: entry.shape.format, viewDimension: entry.shape.viewDimension}};
    return {texture: {sampleType: entry.shape.integerType ?? (entry.shape.float32 && !device().features?.has?.('float32-filterable') ? 'unfilterable-float' : 'float'), viewDimension: entry.shape.viewDimension, multisampled: false}};
  }
  function refreshMips(entry) {
    if (!entry.mipsDirty || entry.shape.mipLevelCount === 1) return;
    if (entry.shape.viewDimension !== '2d') {
      const submit = entry.shape.viewDimension === '3d' ? submitStorageVolumeMips : submitStorageArrayMips;
      checked(d => submit(d, entry.native, entry.shape, mipPipelines));
      entry.mipsDirty = false; return;
    }
    checked(d => {
      const {format, float32} = entry.shape;
      let program = mipPipelines.get(format);
      if (!program) {
        // Manual f32 interpolation changes half-float results even on a
        // power-of-two chain. Use the same sampling operation as r186.
        const filterable = !float32 || d.features?.has('float32-filterable');
        const module = d.createShaderModule({label: 'f3d-storage-mips', code: filterable ? NATIVE_MIP_SHADER : MIPS});
        const layout = filterable ? 'auto' : d.createPipelineLayout({bindGroupLayouts: [
          d.createBindGroupLayout({entries: [{binding: 0, visibility: 2, texture: {sampleType: 'unfilterable-float'}}]})]});
        const pipeline = d.createRenderPipeline({layout, vertex: {module, entryPoint: 'vs'},
          fragment: {module, entryPoint: 'fs', targets: [{format}]}});
        program = {pipeline, sampler: filterable ? d.createSampler({minFilter: 'linear'}) : null};
        mipPipelines.set(format, program);
      }
      const {pipeline, sampler} = program;
      const encoder = d.createCommandEncoder({label: 'f3d-storage-mips'});
      for (let level = 1; level < entry.shape.mipLevelCount; level++) {
        const entries = [{binding: 0, resource: entry.native.createView({baseMipLevel: level - 1, mipLevelCount: 1})}];
        if (sampler) entries.push({binding: 1, resource: sampler});
        const group = d.createBindGroup({layout: pipeline.getBindGroupLayout(0), entries});
        const pass = encoder.beginRenderPass({colorAttachments: [{view: entry.native.createView({baseMipLevel: level, mipLevelCount: 1}), loadOp: 'clear', storeOp: 'store', clearValue: [0,0,0,0]}]});
        pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.draw(3); pass.end();
      }
      d.queue.submit([encoder.finish()]);
    });
    entry.mipsDirty = false;
  }
  function resolve(snapshot) {
    const entry = ensure(snapshot.entry);
    if (snapshot.kind === 'sampler') {
      const key = JSON.stringify(snapshot.sampler);
      if (!entry.samplers.has(key)) {
        if (entry.samplers.size >= 64) entry.samplers.clear();
        entry.samplers.set(key, checked(d => d.createSampler(snapshot.sampler)));
      }
      return entry.samplers.get(key);
    }
    if (snapshot.kind === 'sampled') {
      // Bindings._update consumes this flag only for an auto-updating sampled
      // binding. A disabled consumer leaves the earlier storage intent pending.
      if (snapshot.autoMips === true && snapshot.generateMips === true && entry.computeMipsDirty) {
        entry.mipsDirty = true;
        refreshMips(entry);
        entry.computeMipsDirty = false;
      } else refreshMips(entry);
      return entry.view;
    }
    if (!entry.views.has(snapshot.mipLevel)) entry.views.set(snapshot.mipLevel,
      checked(() => entry.native.createView({baseMipLevel: snapshot.mipLevel, mipLevelCount: 1,
        ...(entry.shape.viewDimension === '2d' ? {} : {dimension: entry.shape.viewDimension})})));
    return entry.views.get(snapshot.mipLevel);
  }
  function resolveForCompute(snapshot) {
    const resource = resolve(snapshot);
    // r186 marks every storage binding, including read-only and nonzero-mip
    // views, during Bindings._update. This is an upload intent, not a completed
    // shader write: a later sampled binding may submit its mip pass while the
    // containing compute group's encoder is still unsubmitted.
    if (snapshot.kind === 'storage' && snapshot.autoMips === true)
      snapshot.entry.computeMipsDirty = true;
    return resource;
  }
  function validateDispatch(snapshots) {
    const uses = new Map();
    for (const s of snapshots) {
      assertCurrent(s.entry);
      if (s.kind === 'sampler') continue;
      const list = uses.get(s.entry) ?? []; list.push(s); uses.set(s.entry, list);
    }
    for (const list of uses.values()) for (let i = 0; i < list.length; i++) for (let j = i + 1; j < list.length; j++) {
      const a = list[i], b = list[j];
      const writes = s => s.kind === 'storage' && s.access !== 'read-only';
      const overlap = a.kind === 'sampled' || b.kind === 'sampled' || a.mipLevel === b.mipLevel;
      // Overlapping storage bindings with the same access are legal; mixing a
      // sampled read or read-only storage with a writer is not a usage scope.
      if (overlap && ((writes(a) && !writes(b)) || (!writes(a) && writes(b))))
        fail('FEEDBACK', 'A dispatch cannot sample/read a subresource also bound for storage writing; use separate textures or a read-write storage binding');
    }
  }
  function written(snapshots) {
    const dirty = new Set();
    for (const s of snapshots) if (s.kind === 'storage' && s.access !== 'read-only' && s.mipLevel === 0 && s.autoMips) {
      s.entry.mipsDirty = true; dirty.add(s.entry);
    }
    // Explicit native callbacks and texture copies publish completed writes
    // through this eager seam. Source compute bindings use the separate intent
    // in resolveForCompute before their grouped encoder is submitted.
    for (const entry of dirty) refreshMips(entry);
  }
  function bindingsFor(retained = new Map()) {
    if (!(retained instanceof Map)) fail('OPTIONS', 'Expected a Map of borrowed texture bindings');
    return new class extends Map {
      has(texture) { return texture?.isStorageTexture === true || retained.has(texture); }
      get(texture) {
        if (!texture?.isStorageTexture) return retained.get(texture);
        const sample = captureBinding({texture, isSampledTexture: true}), sampler = captureBinding({texture, isSampler: true});
        return {view: resolve(sample), sampler: resolve(sampler), sampleType: layout(sample).texture.sampleType,
          viewDimension: sample.entry.shape.viewDimension, version: texture.version, sourceVersion: texture.source.version};
      }
    }();
  }
  function validationSnapshot() {
    live();
    if (!pending.size) return Promise.resolve();
    let abort;
    const cancelled = new Promise((_, reject) => {
      abort = () => reject(terminal); stopped.signal.addEventListener('abort', abort, {once: true});
    });
    // Source disposal must not leave a dependent target waiting forever on an
    // unfinished producer. Remove completed waiters rather than retaining one
    // stopped-promise reaction for every frame for the device's whole lifetime.
    return Promise.race([Promise.all([...pending]), cancelled]).then(() => {})
      .finally(() => stopped.signal.removeEventListener('abort', abort));
  }
  async function whenIdle(fence) {
    live(); if (!watchedDevice) return;
    let abort;
    const cancelled = new Promise((_, reject) => { abort = () => reject(terminal); stopped.signal.addEventListener('abort', abort, {once: true}); });
    try {
      const done = fence?.device === watchedDevice ? fence.done : watchedDevice.queue.onSubmittedWorkDone();
      await Promise.race([Promise.all([...pending, done]), cancelled]); live();
    }
    finally { stopped.signal.removeEventListener('abort', abort); }
  }
  return {capture, assertCurrent, identityOf, capturedIdentity, ensure, validateAllocations, withTexture, captureBinding, captureCopy, copy, layoutOf, layout, resolve, resolveForCompute, validateDispatch, written, bindingsFor, whenIdle,
    captureReadback(texture) {
      const entry = assertCurrent(entries.get(texture));
      return {shape: entry.shape, validation: validationSnapshot, withTexture(run) {
        if (!entry.native) fail('STALE', 'Storage texture has no submitted allocation');
        return withTexture(entry, run);
      }};
    },
    // A queue-free snapshot for cross-owner consumers. Capture synchronously:
    // awaiting whenIdle here would insert a fence into every GPU-only copy.
    get validation() { return validationSnapshot(); },
    get allocatedBytes() { return allocatedBytes; }, get size() { return entries.size; },
    dispose: () => stop(new ThreeStorageTextureError('DISPOSED', 'Storage texture owner disposed'))};
}
