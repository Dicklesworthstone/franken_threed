/** Owned offscreen color/depth/MSAA attachments for immediate WebGPU rendering.
 * The resolved color texture supports sampling and COPY_SRC readback. All native
 * handles are borrowed only inside withFrame/withTexture, with consumers submitted
 * before returning. generateMipmaps:true allocates a full resolved color pyramid;
 * withTexture refreshes it on the GPU after the last withFrame write, before the
 * consumer runs. mipLevelCount can instead allocate an authored pyramid without
 * automatic generation. withFrame(callback, {mipLevel}) selects one color level;
 * generateMipmaps() explicitly submits a dirty allocated pyramid even when
 * automatic generation is disabled, preserving a caller's ordered write policy.
 * growMipmaps() extends selected 2D/array color pyramids by copying their existing
 * levels, retaining depth/MSAA/siblings and fencing replaced color images. It
 * does not filter: the caller still chooses the explicit generation boundary.
 * nonzero levels use private matching depth storage allocated on first use.
 * Nonzero mip rendering requires one sample and private (not sampled) depth.
 * sampleDepth:true exposes the actual depth attachment through withDepthTexture.
 * withSampledTextures borrows resolved color and sampled depth together under
 * one lifetime guard. Depth-only reads do not refresh or dirty color mipmaps.
 * depthSource reuses a sampled target's exact depth allocation on this device.
 * Matching attachments share depth storage without another byte charge. Its
 * owner must stay valid; source validation gates borrower publication, and an
 * active borrowed generation retains the native image until it unwinds.
 * A four-sample depth attachment stays multisampled: no depth resolve, averaging
 * or precision conversion is inferred. Consumers choose their shader sample index.
 * colorFormats adds ordered MRT attachments under the same owner. Optional
 * colorMipLevelCounts/colorGenerateMipmaps retain each color's pyramid policy.
 * MRT pyramids support 2D, ordinary 2D-array and authored 3D color; each rendered
 * mip must exist in every color, while sampling and transfers select one color's levels.
 * Array generation keeps each color and layer independent. MSAA resolves
 * into level zero before generation, and cannot render higher mip levels.
 * Frames expose colorViews/resolveTargets, retaining their primary aliases.
 * withAttachments borrows all resolved colors and optional sampled depth at once;
 * withTexture's colorIndex selects one color. Every attachment shares retirement.
 * transientColor permits a private 2D MSAA color on supported devices. Pass
 * discardColor to withFrame only for a pass that clears and discards color.
 * The first other use promotes it permanently without replacing the resolve.
 * reserveColorHistory adds one persistent alternate image for selected colors;
 * captured colorSlots choose their resolved and MSAA images independently.
 * Each physical color retains its own complete pyramid and generation state.
 * Cube histories retain all six faces in each image; selecting a face or mip
 * never changes which complete cube is borrowed for sampling or copies.
 * Non-history colors and depth keep one shared identity across those selections.
 * readPixels/writePixels also accept colorIndex. copyFrom selects independent
 * sourceColorIndex/colorIndex attachments; all default to zero and preserve
 * the selected format without conversion, including resolved MSAA sources.
 * Combined depth/stencil formats expose both aspects in frame.depthView. Sample
 * depth with a depth-only view; depth32float-stencil8 requires its device feature.
 * R/RG/RGBA32F storage stays full precision. Its mipmaps use textureLoad-based
 * 2D bilinear reduction without requiring optional float32 filtering. Float32
 * targets currently admit one sample only; no precision fallback is inferred.
 * R8 normalized and packed R11G11B10 unsigned-float attachments retain their
 * one/four-byte storage. The packed format requires rg11b10ufloat-renderable;
 * readback and uploads use its original Uint32 words without unpacking them.
 * readPixels() submits a bounded copy immediately and returns tightly packed
 * typed color data. mipLevel selects an allocated color level, with bounds and
 * default extents in that level. Pending reads are cancelled on disposal or failure.
 * readDepthPixels() reads sampled depth as native-space Float32 values; MSAA
 * requires an explicit sampleIndex. Depth never travels through RGBA/half floats.
 * copyDestination:true additionally admits writePixels(data, options) and
 * copyFrom(sourceTarget, options). Level-zero uploads and copies dirty
 * the mip chain; copies can read a selected source mip or resolved MSAA color.
 * destinationMipLevel selects an authored, non-generated upload or copy level;
 * its bounds and array/volume slice are independent of the source selection.
 * Upload/copy destinations must be single-sample. No implicit color conversion.
 * withColorDestination(callback, {colorIndex, validation}) admits externally
 * owned GPU producers through the same copyDestination capability. The callback
 * receives (texture, encodeMipmaps); encodeMipmaps(encoder) appends the primary
 * 2D mip pyramid to that producer's encoder inside the same submitted borrow.
 * The callback writes level zero and submits synchronously without retaining the
 * texture. Borrowing alone never samples or refreshes the previous mip contents.
 * Optional source validation is a captured promise, not a queue wait. Both it
 * and this callback's GPU error scopes gate whenIdle and readback publication.
 * The validation getter snapshots checks already issued, without waiting for
 * the queue or preventing another owner from submitting its dependent copy.
 * copyDepthFrom(sourceTarget, options) writes only depth, preserving color and
 * stencil. Equal MSAA counts preserve every sample; MSAA-to-single requires an
 * explicit sampleIndex. Different depth formats require allowFormatConversion.
 * Enable sampleDepth on the source and copyDestination on the destination.
 * Submission is synchronous; whenIdle includes validation and the copy fence.
 * No framebuffer emulation or frame loop.
 * cube:true admits six square one- or four-sample attachments. Four-sample
 * rendering keeps a persistent MSAA image per face and resolves into the
 * sampled cube. Authored rendering at nonzero mips requires one sample.
 * withFrame's face and mipLevel select one 2D attachment; cube depth defaults
 * to six independent faces. depthArray:false shares one private 2D depth
 * attachment across faces. Sampled cube depth requires one sample and six faces.
 * readPixels({face}) and readDepthPixels({face}) select one explicit cube face,
 * retaining bounded staging, call-time submission and cancellation on disposal.
 * writePixels(data, {face}) and copyFrom(source, {sourceFace, face}) transfer
 * one explicit cube color face, including cube/2D copies. copyDepthFrom uses
 * the same face selection for depth-only copies. Cube mip generation samples
 * the previous level as one cube with the pinned source face directions, then
 * renders all six faces before proceeding to the next level. Float32 cube mip
 * generation requires float32-filterable; no precision fallback is introduced.
 * arrayLayers selects an ordinary 2D array. Frame face indices select its
 * color layer; sampling borrows the complete array, and transfers/readbacks
 * require explicit layer indices. Array mipmaps reduce each layer separately.
 * For arrays/volumes, depthArray opts into independent depth layers; the default
 * shares one 2D depth attachment across color layers, matching RenderTarget.
 * Four-sample array rendering keeps separate persistent 2D MSAA images per
 * layer, including each alternate history image. History selection preserves
 * every layer and shares ordinary or per-layer depth across both color images.
 * Sampled array depth currently requires one sample. volumeDepth allocates 3D color;
 * frame.depthSlice selects a mip-local voxel slice through a 3D attachment view.
 * Authored and generated mips halve all three color dimensions. Volume mip
 * generation uses eight clamped texel loads per destination and disjoint 3D
 * mip views, with each destination slice selected through depthSlice. Depth
 * remains independently owned 2D/array storage, including private depth at
 * nonzero color mips.
 */
import {readGpuTargetPixels, readGpuTargetDepth} from './gpu_target_readback.mjs';
import {inspectGpuTargetWrite, gpuTargetWriteData, inspectGpuTargetCopy, gpuTargetCopyOverlaps} from './gpu_target_transfer.mjs';
import {inspectGpuDepthCopy, submitGpuDepthCopy} from './gpu_depth_transfer.mjs';
import {scopedGpuOperation, subscribeGpuDeviceLoss, waitForGpuWork} from './gpu_device_loss.mjs';
// Authenticate target handles and device identity without exposing GPU textures.
const transferTargets = new WeakMap();

export class GpuRenderTargetError extends Error {
  constructor(code, message) {
    super(`GPU_TARGET_${code}: ${message}`);
    this.name = 'GpuRenderTargetError';
    this.code = `GPU_TARGET_${code}`;
  }
}
const fail = (code, message) => { throw new GpuRenderTargetError(code, message); };
const COLOR_BYTES = new Map([
  ['r8unorm', 1], ['rg8unorm', 2], ['r16float', 2], ['rg16float', 4], ['rg11b10ufloat', 4],
  ['rgba8unorm', 4], ['rgba8unorm-srgb', 4],
  ['bgra8unorm', 4], ['bgra8unorm-srgb', 4], ['rgba16float', 8],
  ['r32float', 4], ['rg32float', 8], ['rgba32float', 16],
  ['r32uint', 4], ['rg32uint', 8], ['rgba32uint', 16],
  ['r32sint', 4], ['rg32sint', 8], ['rgba32sint', 16],
]);
const integerColor = format => /^(?:r|rg|rgba)32(?:u|s)int$/.test(format);

/** Render attachment limits use pixel byte cost, not texture storage bytes. */
export function inspectGpuRenderTargetColors(device, formats) {
  if (!Array.isArray(formats) || !formats.length || formats.some(format => !COLOR_BYTES.has(format)))
    fail('FORMAT', 'Expected supported color attachment formats');
  if (formats.includes('rg11b10ufloat') && device?.features?.has?.('rg11b10ufloat-renderable') !== true)
    fail('FEATURE', 'rg11b10ufloat-renderable must be enabled on the supplied device');
  if (formats.length > 1) {
    const count = device?.limits?.maxColorAttachments, limit = device?.limits?.maxColorAttachmentBytesPerSample;
    if (!Number.isSafeInteger(count) || !Number.isSafeInteger(limit))
      fail('DEVICE', 'MRT requires the device color attachment limits');
    // WebGPU assigns normalized RGBA8/BGRA8 and packed R11G11B10 an eight-byte
    // render cost despite their four-byte storage footprint. R8 costs one byte,
    // RG8 costs two bytes; packed R11G11B10 requires four-byte alignment.
    const bytes = formats.reduce((total, format) => {
      const alignment = format.includes('32float') || integerColor(format) || format === 'rg11b10ufloat' ? 4 : format.endsWith('16float') ? 2 : 1;
      const cost = format === 'rg11b10ufloat' || (format.includes('8unorm') && format !== 'r8unorm' && format !== 'rg8unorm') ? 8 : COLOR_BYTES.get(format);
      return Math.ceil(total / alignment) * alignment + cost;
    }, 0);
    if (formats.length > count || bytes > limit)
      fail('LIMIT', 'Color attachments exceed device count or bytes-per-sample limits');
  }
  return Object.freeze(formats.slice());
}

// Combined formats may use eight bytes per sample on the selected backend.
// Charge the conservative format footprint, not measured driver overhead.
const DEPTH_BYTES = new Map([[null, 0], ['depth16unorm', 2], ['depth24plus', 4], ['depth32float', 4],
  ['depth24plus-stencil8', 8], ['depth32float-stencil8', 8]]);

// One source level per pass keeps sampled/attachment subresources disjoint.
// sRGB textures decode before bilinear filtering and encode in the attachment.
// Interpolate the same UVs as r186. Reconstructing them from fragment centers
// can change stored bytes for non-power-of-two targets.
const MIP_WGSL = `
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linearSampler: sampler;
struct Vertex { @builtin(position) position: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> Vertex {
  let p = array(vec2f(-1, -1), vec2f(-1, 3), vec2f(3, -1))[i];
  return Vertex(vec4f(p, 0, 1), p * vec2f(0.5, -0.5) + vec2f(0.5));
}
@fragment fn fs(v: Vertex) -> @location(0) vec4f {
  return textureSampleLevel(source, linearSampler, v.uv, 0.0);
}`;

// Explicit non-filtering layout plus four textureLoad operations avoids silently
// depending on float32-filterable. Match the existing bilinear pixel-center
// convention, including odd extents and 1D tails, at the original f32 precision.
const FLOAT32_MIP_WGSL = `
@group(0) @binding(0) var source: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  return vec4f(p[i], 0, 1);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let size = textureDimensions(source);
  let nextSize = max(size / 2u, vec2u(1u));
  let q = p.xy * vec2f(size) / vec2f(nextSize) - vec2f(0.5);
  let lo = vec2i(floor(q));
  let hi = vec2i(size) - vec2i(1);
  let a = textureLoad(source, clamp(lo, vec2i(0), hi), 0);
  let b = textureLoad(source, clamp(lo + vec2i(1, 0), vec2i(0), hi), 0);
  let c = textureLoad(source, clamp(lo + vec2i(0, 1), vec2i(0), hi), 0);
  let d = textureLoad(source, clamp(lo + vec2i(1, 1), vec2i(0), hi), 0);
  let weight = fract(q);
  return mix(mix(a, b, weight.x), mix(c, d, weight.x), weight.y);
}`;

// Volume reductions use all eight neighbors and shrink X, Y and Z together.
// A render attachment selects its depthSlice; it is still a 3D view, never an
// illegal 2D view of volume storage. Explicit loads retain float32 support and
// allow renderable formats (including sRGB) without requiring storage usage.
const VOLUME_MIP_WGSL = `
struct Varys {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) slice: u32,
};
@group(0) @binding(0) var source: texture_3d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) slice: u32) -> Varys {
  let p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  return Varys(vec4f(p[i], 0, 1), slice);
}
@fragment fn fs(input: Varys) -> @location(0) vec4f {
  let size = textureDimensions(source);
  let nextSize = max(size / 2u, vec3u(1u));
  let q = vec3f(input.position.xy, f32(input.slice) + 0.5) * vec3f(size) / vec3f(nextSize) - vec3f(0.5);
  let lo = vec3i(floor(q)); let hi = vec3i(size) - vec3i(1);
  let a = textureLoad(source, clamp(lo, vec3i(0), hi), 0);
  let b = textureLoad(source, clamp(lo + vec3i(1, 0, 0), vec3i(0), hi), 0);
  let c = textureLoad(source, clamp(lo + vec3i(0, 1, 0), vec3i(0), hi), 0);
  let d = textureLoad(source, clamp(lo + vec3i(1, 1, 0), vec3i(0), hi), 0);
  let e = textureLoad(source, clamp(lo + vec3i(0, 0, 1), vec3i(0), hi), 0);
  let f = textureLoad(source, clamp(lo + vec3i(1, 0, 1), vec3i(0), hi), 0);
  let g = textureLoad(source, clamp(lo + vec3i(0, 1, 1), vec3i(0), hi), 0);
  let h = textureLoad(source, clamp(lo + vec3i(1, 1, 1), vec3i(0), hi), 0);
  let weight = fract(q);
  return mix(mix(mix(a, b, weight.x), mix(c, d, weight.x), weight.y),
    mix(mix(e, f, weight.x), mix(g, h, weight.x), weight.y), weight.z);
}`;

// Pinned WebGPUTexturePassUtils cube direction/orientation and implicit-LOD
// sampling, with its constant no-flip uniform folded into the vertex equation.
// A complete previous cube level is sampled, preserving cross-face filtering.
const CUBE_MIP_WGSL = `
struct Varys {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat, either) face: u32,
};
@group(0) @binding(0) var source: texture_cube<f32>;
@group(0) @binding(1) var linearSampler: sampler;
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) face: u32) -> Varys {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(-1, 3), vec2f(3, -1));
  let p = positions[i];
  return Varys(vec4f(p, 0, 1), p * vec2f(0.5, -0.5) + vec2f(0.5), face);
}
const faceMat = array(
  mat3x3f( 0, 0,-2,  0,-2, 0,  1, 1, 1),
  mat3x3f( 0, 0, 2,  0,-2, 0, -1, 1,-1),
  mat3x3f( 2, 0, 0,  0, 0, 2, -1, 1,-1),
  mat3x3f( 2, 0, 0,  0, 0,-2, -1,-1, 1),
  mat3x3f( 2, 0, 0,  0,-2, 0, -1, 1, 1),
  mat3x3f(-2, 0, 0,  0,-2, 0,  1, 1,-1),
);
@fragment fn fs(input: Varys) -> @location(0) vec4f {
  return textureSample(source, linearSampler, faceMat[input.face] * vec3f(fract(input.uv), 1));
}`;

export function createGpuRenderTarget(device, options = {}) {
  if (!options || typeof options !== 'object' || Array.isArray(options))
    fail('OPTIONS', 'Expected render target options');
  for (const key of Object.keys(options))
    if (!['width', 'height', 'format', 'colorFormats', 'colorMipLevelCounts', 'colorGenerateMipmaps', 'depthFormat', 'sampleCount', 'maxBytes', 'label', 'generateMipmaps', 'mipLevelCount', 'sampleDepth', 'copyDestination', 'cube', 'arrayLayers', 'volumeDepth', 'depthArray', 'depthSource', 'transientColor'].includes(key))
      fail('OPTIONS', `Unknown target option: ${key}`);
  const {
    width: initialWidth = 1, height: initialHeight = 1,
    format = options.colorFormats?.[0] ?? 'rgba16float', depthFormat = 'depth24plus', sampleCount = 1,
    maxBytes = 256 * 1024 * 1024, label = 'Offscreen render target', generateMipmaps = false,
    mipLevelCount: requestedMipLevels, sampleDepth = false, copyDestination = false, cube = false,
    arrayLayers, volumeDepth, depthArray = cube, depthSource = null, transientColor = false,
  } = options;
  const colorFormats = inspectGpuRenderTargetColors(device, options.colorFormats ?? [format]), multiple = colorFormats.length > 1;
  const colorOptions = (value, fallback, valid, name) => {
    if (value !== undefined && (!Array.isArray(value) || value.length !== colorFormats.length || value.some(item => !valid(item))))
      fail('OPTIONS', `${name} must contain one valid value per color attachment`);
    return Object.freeze(value === undefined ? colorFormats.map(() => fallback) : value.slice());
  };
  const colorMipLevelCounts = colorOptions(options.colorMipLevelCounts, requestedMipLevels,
    value => Number.isSafeInteger(value) && value > 0, 'colorMipLevelCounts');
  const colorGenerateMipmaps = colorOptions(options.colorGenerateMipmaps, generateMipmaps,
    value => typeof value === 'boolean', 'colorGenerateMipmaps');
  if (colorFormats[0] !== format) fail('FORMAT', 'The primary format must match colorFormats[0]');
  if (!COLOR_BYTES.has(format) || !DEPTH_BYTES.has(depthFormat))
    fail('FORMAT', 'Unsupported color or depth format');
  if (![1, 4].includes(sampleCount)) fail('SAMPLES', 'Expected one or four samples');
  if (colorFormats.some(value => value.includes('32float')) && sampleCount !== 1)
    fail('SAMPLES', 'Float32 color targets currently require one sample');
  if (colorFormats.some(integerColor) && sampleCount !== 1)
    fail('SAMPLES', 'Integer color targets require one sample');
  if (colorFormats.some((value, index) => integerColor(value) && colorGenerateMipmaps[index]))
    fail('MIP', 'Integer targets require authored mip levels');
  if (typeof copyDestination !== 'boolean') fail('OPTIONS', 'copyDestination must be boolean');
  if (typeof sampleDepth !== 'boolean') fail('OPTIONS', 'sampleDepth must be boolean');
  if (sampleDepth && depthFormat === null) fail('DEPTH', 'Sampled depth requires a depth attachment');
  const sharedDepth = depthSource === null ? null : transferTargets.get(depthSource);
  if (depthSource !== null && (!sharedDepth || sharedDepth.device !== device || !sampleDepth || depthFormat === null))
    fail('DEPTH', 'Shared depth requires a sampled target from this GPUDevice');
  if (typeof generateMipmaps !== 'boolean') fail('OPTIONS', 'generateMipmaps must be boolean');
  if (typeof cube !== 'boolean') fail('OPTIONS', 'cube must be boolean');
  const array = arrayLayers !== undefined, volume = volumeDepth !== undefined;
  if (typeof transientColor !== 'boolean') fail('OPTIONS', 'transientColor must be boolean');
  // A layered pass may resume with load after a framebuffer copy. Only the
  // private MSAA image of a single 2D color can use the clear/discard path.
  const transientBit = transientColor && sampleCount === 4 && !cube && !array && !volume && !multiple
    ? globalThis.GPUTextureUsage?.TRANSIENT_ATTACHMENT ?? 0 : 0;
  if (array && (!Number.isSafeInteger(arrayLayers) || arrayLayers < 1) ||
      volume && (!Number.isSafeInteger(volumeDepth) || volumeDepth < 1) ||
      typeof depthArray !== 'boolean' || depthArray && !(cube || array || volume))
    fail('OPTIONS', 'Layered targets require a cube, positive arrayLayers or volumeDepth and an optional depthArray flag');
  if (Number(cube) + Number(array) + Number(volume) > 1)
    fail('OPTIONS', 'Cube, 2D array and 3D volume dimensions are mutually exclusive');
  if (volume && sampleCount !== 1)
    fail('UNSUPPORTED', 'Volume targets require one sample');
  if (array && depthArray && sampleDepth && sampleCount !== 1)
    fail('UNSUPPORTED', 'Sampled array depth requires one sample');
  if (cube && sampleDepth && (sampleCount !== 1 || !depthArray))
    fail('UNSUPPORTED', 'Sampled cube depth requires one sample and independent faces');
  if (requestedMipLevels !== undefined && (!Number.isSafeInteger(requestedMipLevels) || requestedMipLevels < 1))
    fail('OPTIONS', 'mipLevelCount must be a positive integer');
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 1 || typeof label !== 'string')
    fail('OPTIONS', 'Expected a positive byte budget and string label');
  if (!device || ['createTexture', 'pushErrorScope', 'popErrorScope'].some(k => typeof device[k] !== 'function') ||
      typeof device.queue?.onSubmittedWorkDone !== 'function') fail('DEVICE', 'Expected a WebGPU device');
  if (depthFormat === 'depth32float-stencil8' && device.features?.has?.('depth32float-stencil8') !== true)
    fail('FEATURE', 'depth32float-stencil8 must be enabled on the supplied device');
  const limit = device.limits?.[volume ? 'maxTextureDimension3D' : 'maxTextureDimension2D'];
  if (!Number.isSafeInteger(limit) || limit < 1) fail('DEVICE', 'Missing texture dimension limit');
  let layers = cube ? 6 : arrayLayers ?? volumeDepth ?? 1, depthLayers = depthArray ? layers : 1;
  if ((cube || array || depthArray && depthFormat !== null) &&
      (!Number.isSafeInteger(device.limits?.maxTextureArrayLayers) || device.limits.maxTextureArrayLayers < layers))
    fail('DEVICE', 'Target layers exceed the device texture array limit');
  const dimension = value => {
    if (!Number.isSafeInteger(value) || value < 0 || value > limit)
      fail('SIZE', 'Target dimensions must fit the device limit');
    return value;
  };
  const depthExtent = (w, h) => {
    if (volume && depthFormat !== null && (!Number.isSafeInteger(device.limits?.maxTextureDimension2D) ||
        Math.max(w, h) > device.limits.maxTextureDimension2D))
      fail('SIZE', 'Volume depth attachments must also fit the device 2D texture limit');
  };
  let width = dimension(initialWidth), height = dimension(initialHeight);
  if (volume) dimension(layers);
  depthExtent(width, height);
  if (cube && width !== height) fail('SIZE', 'Cube faces must be square');
  const historyIndices = new Set(), grownMipColors = new Set(), replacedMipLevels = new Map();
  const rendererOptions = Object.freeze({format, depthFormat, sampleCount, ...(multiple ? {colorFormats} : {})});
  let current = null, disposed = false, terminal = null, busy = false, version = 0;
  let validation = Promise.resolve(), retirement = Promise.resolve();
  const dependencyValidation = () => sharedDepth ? Promise.all([validation, sharedDepth.validation()]) : validation;
  const mipPrograms = new Map();
  let mipGenerations = 0, colorUploads = 0, colorCopies = 0, depthCopies = 0;
  const levels = (w, h, d = layers, colorIndex = 0) => {
    if (!w || !h) return 1;
    const maximum = 1 + Math.floor(Math.log2(Math.max(w, h, volume ? d : 1)));
    if (grownMipColors.has(colorIndex)) return maximum;
    const requested = replacedMipLevels.get(colorIndex) ?? colorMipLevelCounts[colorIndex];
    if (requested > maximum) fail('SIZE', 'mipLevelCount exceeds the target extent');
    return requested ?? (colorGenerateMipmaps[colorIndex] ? maximum : 1);
  };
  function requireMipFeatures(colorIndices = [...colorFormats.keys()]) {
    if (colorIndices.some(index => integerColor(colorFormats[index])))
      fail('MIP', 'Integer targets require authored mip levels');
    if (cube && colorIndices.some(index => colorFormats[index].includes('32float')) &&
        device.features?.has?.('float32-filterable') !== true)
      fail('FEATURE', 'Float32 cube mip generation requires float32-filterable on the supplied device');
  }
  const generatedColors = [...colorFormats.keys()].filter(index => colorGenerateMipmaps[index] && levels(width, height, layers, index) > 1);
  if (generatedColors.length) requireMipFeatures(generatedColors);
  const transferShape = () => ({width, height, format, colorFormats, sampleCount, generateMipmaps,
    colorGenerateMipmaps, colorMipLevelCounts: colorFormats.map((_, index) => levels(width, height, layers, index)),
    mipLevelCount: levels(width, height), cube, array, volume, depth: volume ? layers : 1, layers});
  const depthShape = () => ({width, height, depthFormat, sampleCount, sampleDepth, cube, array: !cube && depthArray, layers: depthLayers, depthLayers});
  if (sharedDepth) {
    const source = sharedDepth.depthShape(), shape = depthShape();
    if (Object.keys(shape).some(key => shape[key] !== source[key]))
      fail('DEPTH', 'Shared depth attachment extent, format, dimension and samples must match');
  }
  const retired = new Set(), readbacks = new Set();
  let rejectStopped;
  const stopped = new Promise((_, reject) => { rejectStopped = reject; });
  stopped.catch(() => {});
  const colorImageCost = (w, h, d, index, mipLevels = levels(w, h, d, index)) => {
    let texels = w * h * d, mw = w, mh = h, md = d;
    for (let level = 1; level < mipLevels; level++) {
      mw = Math.max(1, Math.floor(mw / 2)); mh = Math.max(1, Math.floor(mh / 2));
      if (volume) md = Math.max(1, Math.floor(md / 2));
      texels += mw * mh * md;
    }
    return COLOR_BYTES.get(colorFormats[index]) * texels;
  };
  const colorCost = (w, h, d, index) => colorImageCost(w, h, d, index) +
    (sampleCount === 4 ? COLOR_BYTES.get(colorFormats[index]) * w * h * d * 4 : 0);
  const cost = (w, h, d = layers) => {
    // Depth24plus is charged conservatively at four bytes/texel. Driver-private
    // allocation overhead is opaque and is not presented as measured memory.
    const base = w * h;
    const colorBytes = colorFormats.reduce((sum, _, index) => sum +
      colorCost(w, h, d, index) * (historyIndices.has(index) ? 2 : 1), 0);
    const bytes = colorBytes +
      (sharedDepth ? 0 : (depthArray ? d : 1) * base * DEPTH_BYTES.get(depthFormat) * sampleCount);
    if (!Number.isSafeInteger(bytes)) fail('BUDGET', 'Target byte count exceeds safe integer precision');
    return bytes;
  };
  const allocated = () => (current?.bytes ?? 0) + [...retired].reduce((n, pair) => n + pair.bytes, 0);
  const destroy = pair => {
    for (const texture of pair?.colors ?? []) texture.destroy();
    for (const texture of pair?.multisamples ?? []) texture.destroy();
    for (const texture of pair?.historyColors?.values() ?? []) texture.destroy();
    for (const texture of pair?.historyMultisamples?.values() ?? []) texture.destroy();
    if (pair?.depthStorage) {
      if (--pair.depthStorage.references === 0) for (const depth of pair.depthStorage.textures) depth.destroy();
      pair.depthStorage = null;
    }
    for (const depth of pair?.mipDepths?.values() ?? []) depth.destroy();
  };
  let releaseDeviceLoss = null;
  function release() {
    releaseDeviceLoss?.(); releaseDeviceLoss = null;
    destroy(current); current = null;
    for (const pair of retired) destroy(pair);
    retired.clear();
    mipPrograms.clear();
  }
  function stop(error) {
    if (disposed || terminal !== null) return;
    terminal = error; rejectStopped(error);
    for (const controller of readbacks) controller.abort(error);
    if (!busy) release();
  }
  function live() {
    if (disposed) fail('DISPOSED', 'Render target is disposed');
    if (terminal !== null) throw terminal;
    current?.validateDepth?.();
  }
  function exclusive() {
    live();
    if (busy) fail('REENTRANT', 'Target operations cannot be reentered');
  }
  function checked(operation) {
    try {
      const {value, checks} = scopedGpuOperation(device, operation,
        error => fail('GPU', error.message ?? 'Target allocation failed'), {throwOnPop: true});
      validation = Promise.all([validation, ...checks]).then(() => {});
      validation.catch(stop);
      return value;
    } catch (error) { stop(error); throw error; }
  }
  function allocate(w, h, bytes, layerCount = layers) {
    if (w === 0 || h === 0) return null;
    const layers = layerCount, depthLayers = depthArray ? layers : 1;
    const pair = {bytes, used: false, colors: [], multisamples: [], historyColors: new Map(), historyMultisamples: new Map(),
      historyViews: new Map(), historyMultisampleViews: new Map(), color: null, multisample: null, depth: null, depths: [], mipDepths: new Map(), frames: new Map(),
      mipLevelCount: levels(w, h, layers), colorMipLevelCounts: colorFormats.map((_, index) => levels(w, h, layers, index)),
      mipsDirty: new Set(), mipSteps: new Map()};
    try {
      checked(() => {
        const size = {width: w, height: h, depthOrArrayLayers: layers};
        const layerView = layer => ({dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1});
        const colorView = layer => volume ? {dimension: '3d'} : cube || array ? layerView(layer) : {};
        pair.views = []; pair.multisampleViews = [];
        for (const [index, attachmentFormat] of colorFormats.entries()) {
          const color = device.createTexture({label: `${label} color ${index}`, size, format: attachmentFormat,
            ...(attachmentFormat.endsWith('-srgb') ? {viewFormats: [attachmentFormat.replace(/-srgb$/, '')]} : {}),
            dimension: volume ? '3d' : '2d', sampleCount: 1, mipLevelCount: pair.colorMipLevelCounts[index], usage: 1 | 4 | 16 | (copyDestination ? 2 : 0)});
          pair.colors.push(color);
          pair.mipsDirty.add(color);
          pair.views.push(color.createView({baseMipLevel: 0, mipLevelCount: 1, ...colorView(0)}));
          if (sampleCount === 4) for (let layer = 0; layer < layers; layer++) {
            // WebGPU multisampled textures have exactly one array layer. Keep
            // each layer's load/store history in its own persistent attachment.
            const multisample = device.createTexture({label: `${label} MSAA ${index}${layers > 1 ? `/${layer}` : ''}`,
              size: {width: w, height: h, depthOrArrayLayers: 1}, format: attachmentFormat,
              dimension: '2d', sampleCount, mipLevelCount: 1, usage: 16 | (historyIndices.size ? 0 : transientBit)});
            pair.multisamples.push(multisample);
            pair.multisampleViews.push(multisample.createView());
          }
        }
        pair.color = pair.colors[0]; pair.view = pair.views[0];
        pair.multisample = pair.multisamples[0]; pair.multisampleView = pair.multisampleViews[0];
        for (const index of historyIndices) allocateHistory(pair, index, w, h, layers);
        if (depthFormat !== null) {
          if (sharedDepth) {
            const shared = sharedDepth.shareDepth({width: w, height: h, depthFormat, sampleCount, depthLayers, cube, array: !cube && depthArray});
            pair.depthStorage = shared.storage; pair.validateDepth = shared.validate;
            pair.depths = shared.storage.textures;
          } else {
            pair.depthStorage = {references: 1, textures: pair.depths};
            const separate = sampleCount === 4 && depthLayers > 1;
            for (let layer = 0; layer < (separate ? depthLayers : 1); layer++) {
              const depth = device.createTexture({label: `${label} depth${separate ? ` ${layer}` : ''}`,
                size: {width: w, height: h, depthOrArrayLayers: separate ? 1 : depthLayers}, format: depthFormat,
                dimension: '2d', sampleCount, mipLevelCount: 1,
                usage: 16 | 1 | (sampleDepth ? 4 : 0) | (copyDestination && sampleCount === 1 ? 2 : 0)});
              pair.depths.push(depth);
            }
          }
          pair.depth = pair.depths[0];
          pair.depthView = pair.depth.createView(depthLayers > 1 && sampleCount === 1 ? layerView(0) : {});
        }
        pair.layerFrames = Array.from({length: layers}, (_, layer) => {
          const resolved = pair.colors.map((color, index) => layer === 0 || volume ? pair.views[index]
            : color.createView({baseMipLevel: 0, mipLevelCount: 1, ...colorView(layer)}));
          const views = sampleCount === 4 ? pair.colors.map((_, index) => pair.multisampleViews[index * layers + layer]) : resolved;
          const depthView = !pair.depth ? null : depthLayers === 1 ? pair.depthView
            : sampleCount === 4 ? pair.depths[layer].createView()
              : layer === 0 ? pair.depthView : pair.depth.createView(layerView(layer));
          return Object.freeze({colorView: views[0], ...(volume ? {depthSlice: layer} : {}),
            ...(multiple ? {colorViews: Object.freeze(views), ...(sampleCount === 4 ? {resolveTargets: Object.freeze(resolved)} : {})} : {}),
            ...(depthView ? {depthView} : {}), ...(sampleCount === 4 ? {resolveTarget: resolved[0]} : {})});
        });
      });
      pair.frame = pair.layerFrames[0];
      pair.frames.set(0, cube || array || volume ? pair.layerFrames : pair.frame);
      return pair;
    } catch (error) { destroy(pair); throw error; }
  }
  function allocateHistory(pair, index, w, h, layerCount = layers) {
    const size = {width: w, height: h, depthOrArrayLayers: layerCount}, attachmentFormat = colorFormats[index];
    const color = device.createTexture({label: `${label} history color ${index}`, size, format: attachmentFormat,
      ...(attachmentFormat.endsWith('-srgb') ? {viewFormats: [attachmentFormat.replace(/-srgb$/, '')]} : {}),
      dimension: volume ? '3d' : '2d', sampleCount: 1, mipLevelCount: pair.colorMipLevelCounts[index], usage: 1 | 4 | 16 | (copyDestination ? 2 : 0)});
    pair.historyColors.set(index, color); pair.mipsDirty.add(color);
    // A volume attachment selects its Z slice on the pass descriptor. Both
    // history images keep one complete 3D view at each mip, never 2D slices.
    const volumeView = volume ? color.createView({dimension: '3d', baseMipLevel: 0, mipLevelCount: 1}) : null;
    pair.historyViews.set(index, Array.from({length: layerCount}, (_, layer) => volumeView ?? color.createView({baseMipLevel: 0, mipLevelCount: 1,
      ...(cube || array ? {dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1} : {})})));
    if (sampleCount === 4) for (let layer = 0; layer < layerCount; layer++) {
      const key = index * layerCount + layer;
      const multisample = device.createTexture({label: `${label} history MSAA ${index}/${layer}`,
        size: {width: w, height: h, depthOrArrayLayers: 1}, format: attachmentFormat,
        dimension: '2d', sampleCount, mipLevelCount: 1, usage: 16});
      pair.historyMultisamples.set(key, multisample); pair.historyMultisampleViews.set(key, multisample.createView());
    }
  }
  function keepMultisampleColor() {
    if (!transientBit || !(current?.multisample?.usage & transientBit)) return;
    // The earlier clear/discard passes have already submitted. No samples
    // survive to copy. Keep the resolved image and depth, and replace only
    // this private attachment before the first load, store or manual clear.
    checked(() => {
      current.multisamples.pop().destroy();
      const texture = device.createTexture({label: label + ' MSAA 0', size: {width, height, depthOrArrayLayers: 1},
        format: colorFormats[0], dimension: '2d', sampleCount, mipLevelCount: 1, usage: 16});
      current.multisample = current.multisamples[0] = texture;
      current.multisampleView = current.multisampleViews[0] = texture.createView();
      current.frame = current.layerFrames[0] = Object.freeze({...current.frame, colorView: current.multisampleView});
      current.frames.set(0, current.frame);
    });
  }
  function reserveColorHistory(indices) {
    exclusive();
    if (!Array.isArray(indices) || indices.some(index => !Number.isSafeInteger(index) || index < 0 || index >= colorFormats.length))
      fail('ATTACHMENT', 'History requires allocated color attachment indices');
    const additions = [...new Set(indices)].filter(index => !historyIndices.has(index));
    if (!additions.length) return api;
    const bytes = additions.reduce((sum, index) => sum + colorCost(width, height, layers, index), 0);
    if (bytes > maxBytes - allocated()) fail('BUDGET', 'History colors exceed maxBytes');
    busy = true;
    try {
      keepMultisampleColor();
      if (current) checked(() => { for (const index of additions) allocateHistory(current, index, width, height); });
      for (const index of additions) historyIndices.add(index);
      if (current) current.bytes += bytes;
      return api;
    } finally { busy = false; if (disposed || terminal !== null) release(); }
  }
  const colorTexture = (pair, index, slots) => slots?.[index] ? pair.historyColors.get(index) : pair.colors[index];
  function refreshMips(pair, suppliedEncoder = null, explicit = false, colorIndices = [...colorFormats.keys()], colorSlots = null) {
    const selected = colorIndices.filter(index => (colorGenerateMipmaps[index] || suppliedEncoder !== null || explicit) &&
      pair.mipsDirty.has(colorTexture(pair, index, colorSlots)) && pair.colorMipLevelCounts[index] > 1);
    if (!selected.length) return false;
    requireMipFeatures(selected);
    checked(() => {
      if (typeof device.createCommandEncoder !== 'function') fail('DEVICE', 'Mip generation requires a command encoder');
      const encoder = suppliedEncoder ?? device.createCommandEncoder({label: label + ' mip chain'});
      for (const index of selected) {
        const texture = colorTexture(pair, index, colorSlots);
        const attachmentFormat = colorFormats[index], unfilterable = volume || attachmentFormat.includes('32float') && !cube;
        const methods = ['createShaderModule', 'createRenderPipeline', 'createBindGroup', 'createCommandEncoder',
          ...(unfilterable ? ['createBindGroupLayout', 'createPipelineLayout'] : ['createSampler'])];
        if (methods.some(key => typeof device[key] !== 'function') || typeof device.queue.submit !== 'function')
          fail('DEVICE', 'Mip generation requires WebGPU render pipelines and queue submission');
        let program = mipPrograms.get(attachmentFormat);
        if (!program) {
          const module = device.createShaderModule({label: label + ' mipmap', code: volume ? VOLUME_MIP_WGSL : cube ? CUBE_MIP_WGSL : unfilterable ? FLOAT32_MIP_WGSL : MIP_WGSL});
          const layout = unfilterable ? device.createPipelineLayout({bindGroupLayouts: [device.createBindGroupLayout({entries: [
            {binding: 0, visibility: 2, texture: {sampleType: 'unfilterable-float', viewDimension: volume ? '3d' : '2d', multisampled: false}},
          ]})]}) : 'auto';
          const pipeline = device.createRenderPipeline({label: label + ' mipmap', layout,
            vertex: {module, entryPoint: 'vs'}, fragment: {module, entryPoint: 'fs', targets: [{format: attachmentFormat}]},
            primitive: {topology: 'triangle-list'}});
          const sampler = unfilterable ? null : device.createSampler(cube ? {minFilter: 'linear'}
            : {minFilter: 'linear', magFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge'});
          program = {pipeline, sampler}; mipPrograms.set(attachmentFormat, program);
        }
        if (!pair.mipSteps.has(texture)) {
          const steps = [];
          for (let level = 1; level < pair.colorMipLevelCounts[index]; level++) {
            let layeredGroup;
            const sourceGroup = view => device.createBindGroup({layout: program.pipeline.getBindGroupLayout(0), entries: [
              {binding: 0, resource: view}, ...(unfilterable ? [] : [{binding: 1, resource: program.sampler}]),
            ]});
            if (cube) layeredGroup = sourceGroup(texture.createView({baseMipLevel: level - 1, mipLevelCount: 1,
              dimension: 'cube', baseArrayLayer: 0, arrayLayerCount: 6}));
            if (volume) layeredGroup = sourceGroup(texture.createView({baseMipLevel: level - 1, mipLevelCount: 1, dimension: '3d'}));
            const slices = volume ? Math.max(1, Math.floor(layers / 2 ** level)) : layers;
            for (let face = 0; face < slices; face++) {
              const slice = volume ? {dimension: '3d'} : cube || array ? {dimension: '2d', baseArrayLayer: face, arrayLayerCount: 1} : {};
              const group = layeredGroup ?? sourceGroup(texture.createView({baseMipLevel: level - 1, mipLevelCount: 1, ...slice}));
              const view = texture.createView({baseMipLevel: level, mipLevelCount: 1, ...slice});
              steps.push({view, group, face});
            }
          }
          pair.mipSteps.set(texture, steps);
        }
        for (const {view, group, face} of pair.mipSteps.get(texture)) {
          const pass = encoder.beginRenderPass({colorAttachments: [{view, ...(volume ? {depthSlice: face} : {}),
            loadOp: 'clear', storeOp: 'store', clearValue: {r: 0, g: 0, b: 0, a: 0}}]});
          pass.setPipeline(program.pipeline); pass.setBindGroup(0, group);
          if (cube || volume) pass.draw(3, 1, 0, face); else pass.draw(3);
          pass.end();
        }
      }
      if (suppliedEncoder === null) device.queue.submit([encoder.finish()]);
    });
    for (const index of selected) pair.mipsDirty.delete(colorTexture(pair, index, colorSlots));
    mipGenerations++;
    return true;
  }
  function retire(pair) {
    if (!pair) return;
    if (!pair.used) { destroy(pair); return; }
    retired.add(pair);
    let pending;
    try { pending = device.queue.onSubmittedWorkDone(); }
    catch (error) { stop(error); throw error; }
    const fence = Promise.resolve(pending).then(() => {
      if (retired.delete(pair)) destroy(pair);
    });
    retirement = Promise.all([retirement, fence]);
    retirement.catch(stop);
  }
  function mipmapGrowthPlan(colorIndices) {
    live();
    const requested = selectedMipColors(colorIndices);
    const maximum = 1 + Math.floor(Math.log2(Math.max(width, height, volume ? layers : 1)));
    const colors = current ? requested.filter(index => current.colorMipLevelCounts[index] < maximum) : [];
    if (colors.length && (cube || historyIndices.size))
      fail('MIP', 'Growing mipmaps requires 2D, array or volume colors without history alternatives');
    if (colors.length) requireMipFeatures(colors);
    const bytes = colors.reduce((sum, index) => sum + colorImageCost(width, height, layers, index, maximum), 0);
    const previousBytes = colors.reduce((sum, index) => sum +
      colorImageCost(width, height, layers, index, current.colorMipLevelCounts[index]), 0);
    if (!Number.isSafeInteger(bytes)) fail('BUDGET', 'Mip growth byte count exceeds safe integer precision');
    return {colors, maximum, bytes, previousBytes};
  }
  function mipmapGrowthBytes(colorIndices) {
    // Includes complete replacement images, while the old images remain live.
    // This query is also legal inside a caller's synchronous budget preflight.
    return mipmapGrowthPlan(colorIndices).bytes;
  }
  function growMipmaps(colorIndices) {
    exclusive();
    const plan = mipmapGrowthPlan(colorIndices);
    plan.mipLevels = colorFormats.map((_, index) => plan.colors.includes(index) ? plan.maximum : current?.colorMipLevelCounts[index]);
    return replaceColors(plan, true);
  }
  function reinitializeColors(colorIndices, mipLevels) {
    exclusive();
    const colors = selectedMipColors(colorIndices), maximum = 1 + Math.floor(Math.log2(Math.max(width, height)));
    if (array || volume || historyIndices.size) fail('MIP', 'Color reinitialization requires 2D or cube storage without history alternatives');
    if (!Array.isArray(mipLevels) || mipLevels.length !== colorFormats.length || mipLevels.some((count, index) =>
      !Number.isSafeInteger(count) || count < 1 || count > maximum || !colors.includes(index) && count !== current?.colorMipLevelCounts[index]))
      fail('MIP', 'Replacement mip counts must preserve all unselected attachments');
    const multisampleBytes = sampleCount === 4 ? colors.reduce((sum, index) => sum +
      COLOR_BYTES.get(colorFormats[index]) * width * height * layers * sampleCount, 0) : 0;
    const bytes = multisampleBytes + colors.reduce((sum, index) => sum + colorImageCost(width, height, layers, index, mipLevels[index]), 0);
    const previousBytes = multisampleBytes + colors.reduce((sum, index) => sum + colorImageCost(width, height, layers, index, current.colorMipLevelCounts[index]), 0);
    return replaceColors({colors, bytes, previousBytes, mipLevels}, false);
  }
  function replaceColors(plan, preserve) {
    if (!plan.colors.length) return false;
    if (plan.bytes > maxBytes - allocated()) fail('BUDGET', 'Peak color replacement allocation exceeds maxBytes');
    if (preserve && (typeof device.createCommandEncoder !== 'function' || typeof device.queue.submit !== 'function'))
      fail('DEVICE', 'Mip growth requires a command encoder and queue submission');
    const replacements = new Map(), multisamples = new Map();
    let frames;
    busy = true;
    try {
      checked(() => {
        const encoder = preserve ? device.createCommandEncoder({label: label + ' mip growth'}) : null;
        for (const index of plan.colors) {
          const attachmentFormat = colorFormats[index];
          const texture = device.createTexture({label: `${label} color ${index} replacement`,
            size: {width, height, depthOrArrayLayers: layers}, format: attachmentFormat,
            ...(attachmentFormat.endsWith('-srgb') ? {viewFormats: [attachmentFormat.replace(/-srgb$/, '')]} : {}),
            dimension: volume ? '3d' : '2d', sampleCount: 1, mipLevelCount: plan.mipLevels[index], usage: 1 | 2 | 4 | 16});
          replacements.set(index, texture);
          // A source texture version resets its complete color allocation,
          // including persistent MSAA samples. Mip growth preserves samples.
          if (!preserve && sampleCount === 4) for (let layer = 0; layer < layers; layer++) {
            const multisample = device.createTexture({label: `${label} MSAA ${index}/${layer} replacement`,
              size: {width, height, depthOrArrayLayers: 1}, format: attachmentFormat,
              dimension: '2d', sampleCount, mipLevelCount: 1, usage: 16});
            const replacement = {texture: multisample}; multisamples.set(index * layers + layer, replacement);
            replacement.view = multisample.createView();
          }
          if (preserve) for (let level = 0; level < current.colorMipLevelCounts[index]; level++)
            encoder.copyTextureToTexture({texture: current.colors[index], mipLevel: level}, {texture, mipLevel: level},
              {width: Math.max(1, Math.floor(width / 2 ** level)), height: Math.max(1, Math.floor(height / 2 ** level)),
                depthOrArrayLayers: volume ? Math.max(1, Math.floor(layers / 2 ** level)) : layers});
        }
        // Retain every depth and sibling color view. Rebind selected resolved
        // images and, for source reinitialization, their MSAA attachments.
        frames = new Map([...current.frames].filter(([level]) => plan.mipLevels.every(count => level < count)).map(([level, cached]) => {
          const rebind = (frame, layer) => {
            const original = frame.resolveTargets ?? (frame.resolveTarget ? [frame.resolveTarget] : frame.colorViews ?? [frame.colorView]);
            const resolved = original.map((view, index) => replacements.has(index)
              ? replacements.get(index).createView({baseMipLevel: level, mipLevelCount: 1,
                ...(volume ? {dimension: '3d'} : cube || array ? {dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1} : {})}) : view);
            const views = sampleCount === 4 ? (frame.colorViews ?? [frame.colorView]).map((view, index) =>
              multisamples.get(index * layers + layer)?.view ?? view) : resolved;
            return Object.freeze({...frame, ...(sampleCount === 4
              ? {...(multisamples.size ? {colorView: views[0], ...(multiple ? {colorViews: Object.freeze(views)} : {})} : {}),
                resolveTarget: resolved[0], ...(multiple ? {resolveTargets: Object.freeze(resolved)} : {})}
              : {colorView: resolved[0], ...(multiple ? {colorViews: Object.freeze(resolved)} : {})})});
          };
          return [level, cube || array || volume ? Object.freeze(cached.map(rebind)) : rebind(cached, 0)];
        }));
        // Copies follow all prior draw/resolve commands and precede any caller's
        // subsequent generation. Growth itself never synthesizes mip pixels.
        if (encoder) device.queue.submit([encoder.finish()]);
      });
      const previous = {colors: plan.colors.map(index => current.colors[index]),
        multisamples: [...multisamples.keys()].map(index => current.multisamples[index]), bytes: plan.previousBytes, used: true};
      for (const [index, texture] of replacements) {
        current.mipsDirty.delete(current.colors[index]); current.mipSteps.delete(current.colors[index]);
        current.colors[index] = texture; current.colorMipLevelCounts[index] = plan.mipLevels[index];
        current.mipsDirty.add(texture);
        if (preserve) grownMipColors.add(index); else replacedMipLevels.set(index, plan.mipLevels[index]);
      }
      current.color = current.colors[0]; current.mipLevelCount = current.colorMipLevelCounts[0];
      for (const [index, replacement] of multisamples) {
        current.multisamples[index] = replacement.texture; current.multisampleViews[index] = replacement.view;
      }
      current.multisample = current.multisamples[0]; current.multisampleView = current.multisampleViews[0];
      current.frames = frames; current.layerFrames = cube || array || volume ? frames.get(0) : [frames.get(0)];
      current.frame = current.layerFrames[0];
      current.views = current.frame.resolveTargets ?? (current.frame.resolveTarget ? [current.frame.resolveTarget]
        : current.frame.colorViews ?? [current.frame.colorView]);
      current.view = current.views[0]; current.bytes += plan.bytes - plan.previousBytes; current.used = true;
      replacements.clear(); multisamples.clear();
      // The logical extent/content and shared depth epoch did not change.
      // Callers refresh physical bindings; this is not a resize version.
      retire(previous); live();
      return true;
    } catch (error) {
      for (const texture of replacements.values()) texture.destroy();
      for (const replacement of multisamples.values()) replacement.texture.destroy();
      stop(error); throw error;
    } finally { busy = false; if (disposed || terminal !== null) release(); }
  }
  function frameAllocationBytes(mipLevel = 0, face = 0) {
    // A source owner can check its shared budget while holding a previous-frame
    // input borrow. This query allocates nothing and exposes no native handle.
    live();
    return mipFrameBytes(mipLevel, face);
  }
  function mipFrameBytes(mipLevel, face) {
    if (!Number.isSafeInteger(mipLevel) || mipLevel < 0 ||
        (current?.colorMipLevelCounts ?? [1]).some(count => mipLevel >= count))
      fail('MIP', 'Render mip level is not allocated');
    const slices = volume ? Math.max(1, Math.floor(layers / 2 ** mipLevel)) : layers;
    if (!Number.isSafeInteger(face) || face < 0 || face >= slices)
      fail('FACE', cube ? 'Cube face must be an integer from zero to five' : volume ? 'Volume slice is out of range for this mip'
        : array ? 'Array layer is out of range' : '2D targets require face zero');
    if (mipLevel > 0 && (sampleCount !== 1 || sampleDepth))
      fail('MIP', 'Nonzero mip rendering requires single-sample color and private depth');
    if (!current || current.frames.has(mipLevel) || current.mipDepths.has(mipLevel) || depthFormat === null) return 0;
    return Math.max(1, Math.floor(width / 2 ** mipLevel)) * Math.max(1, Math.floor(height / 2 ** mipLevel)) * DEPTH_BYTES.get(depthFormat) * depthLayers;
  }
  function frameAt(mipLevel, bytes, face) {
    if (current.frames.has(mipLevel)) {
      const frame = current.frames.get(mipLevel);
      return cube || array || volume ? frame[face] : frame;
    }
    if (bytes > maxBytes - allocated()) fail('BUDGET', 'Mip depth allocation exceeds maxBytes');
    const existingDepth = current.mipDepths.get(mipLevel);
    let depth = null;
    try {
      const frame = checked(() => {
        const slices = volume ? Math.max(1, Math.floor(layers / 2 ** mipLevel)) : layers;
        const faces = Array.from({length: slices}, (_, index) => cube || array || depthArray
          ? {dimension: '2d', baseArrayLayer: index, arrayLayerCount: 1} : {});
        const volumeViews = volume ? current.colors.map(color => color.createView({dimension: '3d', baseMipLevel: mipLevel, mipLevelCount: 1})) : null;
        const colorViews = faces.map(view => volumeViews ?? current.colors.map(color => color.createView({baseMipLevel: mipLevel, mipLevelCount: 1, ...view})));
        if (depthFormat !== null) {
          depth = existingDepth ?? device.createTexture({label: `${label} mip ${mipLevel} depth`,
            size: {width: Math.max(1, Math.floor(width / 2 ** mipLevel)), height: Math.max(1, Math.floor(height / 2 ** mipLevel)), depthOrArrayLayers: depthLayers},
            format: depthFormat, dimension: '2d', sampleCount: 1, mipLevelCount: 1, usage: 1 | 16});
        }
        const frames = faces.map((view, index) => Object.freeze({colorView: colorViews[index][0],
          ...(multiple ? {colorViews: Object.freeze(colorViews[index])} : {}), ...(volume ? {depthSlice: index} : {}),
          ...(depth ? {depthView: depth.createView(depthLayers > 1 ? view : {})} : {})}));
        return cube || array || volume ? Object.freeze(frames) : frames[0];
      });
      if (depth) current.mipDepths.set(mipLevel, depth);
      current.frames.set(mipLevel, frame); current.bytes += bytes;
      return cube || array || volume ? frame[face] : frame;
    } catch (error) { if (depth !== existingDepth) depth?.destroy(); throw error; }
  }
  function selectedSlots(colorSlots) {
    const slots = colorSlots ?? colorFormats.map(() => 0);
    if (!Array.isArray(slots) || slots.length !== colorFormats.length || slots.some((slot, index) =>
      slot !== 0 && (slot !== 1 || !historyIndices.has(index)))) fail('ATTACHMENT', 'Invalid captured color history selection');
    return slots.slice();
  }
  function selectedMipColors(colorIndices = [...colorFormats.keys()]) {
    if (!Array.isArray(colorIndices) || colorIndices.some(index => !Number.isSafeInteger(index) || index < 0 || index >= colorFormats.length) ||
        new Set(colorIndices).size !== colorIndices.length)
      fail('ATTACHMENT', 'Mip generation requires distinct allocated color indices');
    return colorIndices.slice();
  }
  function selectedFrame(frame, slots, mipLevel = 0, face = 0) {
    if (!slots.some(Boolean)) return frame;
    const key = `history/${mipLevel}/${face}/${slots.join(',')}`;
    if (!current.frames.has(key)) {
      current.frames.set(key, checked(() => {
        const base = frame.resolveTargets ?? (frame.resolveTarget ? [frame.resolveTarget] : frame.colorViews ?? [frame.colorView]);
        const resolved = base.map((view, index) => !slots[index] ? view : mipLevel === 0 ? current.historyViews.get(index)[face]
          : current.historyColors.get(index).createView({baseMipLevel: mipLevel, mipLevelCount: 1,
            ...(volume ? {dimension: '3d'} : cube || array ? {dimension: '2d', baseArrayLayer: face, arrayLayerCount: 1} : {})}));
        const views = sampleCount === 4 ? (frame.colorViews ?? [frame.colorView]).map((view, index) =>
          slots[index] ? current.historyMultisampleViews.get(index * layers + face) : view) : resolved;
        return Object.freeze({...frame, colorView: views[0],
          ...(multiple ? {colorViews: Object.freeze(views), ...(sampleCount === 4 ? {resolveTargets: Object.freeze(resolved)} : {})} : {}),
          ...(sampleCount === 4 ? {resolveTarget: resolved[0]} : {})});
      }));
    }
    return current.frames.get(key);
  }
  function borrow(callback, kind, mipLevel = 0, face = 0, colorIndex = 0, colorSlots = null, dependency, discardColor = false) {
    exclusive();
    if (!Number.isSafeInteger(colorIndex) || colorIndex < 0 || colorIndex >= colorFormats.length)
      fail('ATTACHMENT', 'Color attachment index is out of range');
    const slots = selectedSlots(colorSlots);
    if (kind === 'destination') {
      if (!copyDestination) fail('USAGE', 'Enable copyDestination before borrowing a color destination');
      if (sampleCount !== 1) fail('SAMPLES', 'Color destinations require one sample');
    }
    if ((kind === 'depth' || kind === 'sampled') && !sampleDepth) fail('DEPTH', 'Enable sampleDepth before borrowing the depth texture');
    if (kind === 'framebuffer-depth' && depthFormat === null) fail('DEPTH', 'A framebuffer depth copy requires a depth attachment');
    if (typeof callback !== 'function') fail('CALLBACK', 'Expected a synchronous submitted-use callback');
    const frameDepth = kind === 'frame' || kind === 'framebuffer-depth';
    const extraBytes = frameDepth ? frameAllocationBytes(mipLevel, face) : 0;
    if (!current) return false;
    // Budget rejection is retryable and happens before marking this owner busy.
    if (extraBytes > maxBytes - allocated()) fail('BUDGET', 'Mip depth allocation exceeds maxBytes');
    busy = true; let active = true;
    try {
      if (kind === 'frame' && discardColor !== true) keepMultisampleColor();
      const selected = frameDepth ? frameAt(mipLevel, extraBytes, face) : null;
      const frame = kind === 'frame' ? selectedFrame(selected, slots, mipLevel, face) : null;
      // Each nonzero color mip has its own one-level depth image. Copies use
      // mip zero of that image, not mip zero of the target's base depth image.
      const frameDepthTexture = (level, layer) => level > 0 ? current.mipDepths.get(level) ?? null
        : current.depths[sampleCount === 4 && depthLayers > 1 ? layer : 0] ?? null;
      const depth = frameDepth ? frameDepthTexture(mipLevel, face) : current.depth;
      const colors = current.colors.map((_, index) => colorTexture(current, index, slots));
      // ArrayCamera can use several layers of this same frame. The allocation,
      // mip and history selection must stay inside the original target borrow.
      const layerFrame = (level, choice) => index => {
        if (!active) fail('BORROW', 'The attachment borrow has ended');
        if (!Number.isSafeInteger(index) || index < 0 || index >= layers) fail('FACE', 'Camera layer is out of range');
        return selectedFrame(current.frames.get(level)[index], choice, level, index);
      };
      const handles = Object.freeze({colors: Object.freeze(current.colors.slice()),
        ...(kind === 'frame' && array && depthArray ? {layerFrame: layerFrame(mipLevel, slots)} : {}),
        historyColors: Object.freeze(colorFormats.map((_, index) => current.historyColors.get(index) ?? null)), depth});
      // A renderer may acquire sampled inputs before its destination frame.
      // This capability stays inside the same synchronous native borrow. The
      // source owner verifies disjoint read/write selections before using it.
      const nestedFrame = (run, {colorSlots: selected = null, mipLevel = 0, face = 0, generateColorMipmaps = null} = {}) => {
        if (!active) fail('BORROW', 'The attachment borrow has ended');
        if (!historyIndices.size || typeof run !== 'function') fail('CALLBACK', 'Expected a synchronous history frame callback');
        const choice = selectedSlots(selected);
        const generate = generateColorMipmaps === null ? null : selectedMipColors(generateColorMipmaps);
        const bytes = mipFrameBytes(mipLevel, face);
        if (bytes > maxBytes - allocated()) fail('BUDGET', 'Mip depth allocation exceeds maxBytes');
        const frame = selectedFrame(frameAt(mipLevel, bytes, face), choice, mipLevel, face);
        for (const index of colorFormats.keys()) current.mipsDirty.add(colorTexture(current, index, choice));
        const frameHandles = Object.freeze({...handles, depth: frameDepthTexture(mipLevel, face),
          ...(array && depthArray ? {layerFrame: layerFrame(mipLevel, choice)} : {})});
        const result = run(frame, colorTexture(current, 0, choice), frameHandles);
        if (result?.then) { Promise.resolve(result).catch(() => {}); fail('ASYNC_USE', 'A history frame cannot cross an await'); }
        live();
        // Submit filtering after the nested render, while the same physical
        // images remain borrowed. Reentering the exclusive public API here
        // would be invalid, and filtering the reader's slots would lose history.
        if (generate !== null) refreshMips(current, null, true, generate, choice);
        live(); return true;
      };
      current.used = true; // Even a throwing callback may have submitted work.
      if (kind === 'frame') for (const texture of colors) current.mipsDirty.add(texture);
      else if (kind === 'destination') current.mipsDirty.add(colors[colorIndex]);
      else if (kind === 'color' || kind === 'sampled') refreshMips(current, null, false, [colorIndex], slots);
      else if (kind === 'attachments') refreshMips(current, null, false, undefined, slots);
      if (kind === 'destination' && dependency !== undefined) {
        validation = Promise.all([validation, dependency]).then(() => {});
        validation.catch(stop);
      }
      // A framebuffer copy and its mip pyramid must use one command encoder:
      // submitting mips before the caller's copy encoder would sample old data.
      const encodeMipmaps = encoder => {
        if (!active) fail('BORROW', 'The color destination borrow has ended');
        if (cube || array || volume || !encoder || typeof encoder.beginRenderPass !== 'function')
          fail('MIP', 'Expected a 2D destination and a command encoder');
        current.mipsDirty.add(colors[colorIndex]);
        refreshMips(current, encoder, false, [colorIndex], slots);
      };
      const result = kind === 'destination' ? checked(() => callback(colors[colorIndex], encodeMipmaps))
        : kind === 'frame' ? callback(frame, colors[0], handles)
        : kind === 'sampled' ? callback(colors[0], current.depth)
        : kind === 'attachments' ? callback(Object.freeze(colors), sampleDepth ? current.depth : null,
          handles.historyColors, nestedFrame)
        : callback(kind === 'depth' || kind === 'framebuffer-depth' ? depth : colors[colorIndex]);
      if (result && typeof result.then === 'function') {
        Promise.resolve(result).catch(() => {});
        fail('ASYNC_USE', 'Submit all work before returning; borrowed textures cannot cross an await');
      }
      live();
      return true;
    } finally { active = false; busy = false; if (disposed || terminal !== null) release(); }
  }
  async function read(operation, options = {}, colorSlots = null) {
    exclusive();
    if (!options || typeof options !== 'object' || Array.isArray(options)) fail('OPTIONS', 'Expected readback options');
    const caller = options.signal;
    if (caller !== undefined && (!caller || typeof caller.addEventListener !== 'function' || typeof caller.removeEventListener !== 'function'))
      fail('OPTIONS', 'Expected AbortSignal');
    const controller = new AbortController(), abort = () => controller.abort(caller.reason);
    readbacks.add(controller);
    try {
      caller?.addEventListener('abort', abort, {once: true});
      if (caller?.aborted) abort();
      // Capture the extent and submit before any await: resize and subsequent
      // draws cannot change which version of the texture this call observes.
      return await operation({device, width, height, diagnostics: {target: {...transferShape(), depthFormat, sampleDepth, depthLayers, depthArray}},
        get disposed() { return disposed; }, get failed() { return terminal !== null; },
        get validation() { return dependencyValidation(); },
        withTexture: (callback, settings = {}) => api.withTexture(callback, {...settings, colorSlots}),
        withDepthTexture: api.withDepthTexture}, {...options, signal: controller.signal});
    } finally {
      readbacks.delete(controller);
      caller?.removeEventListener('abort', abort);
    }
  }
  const api = Object.freeze({
    rendererOptions,
    get validation() { live(); return dependencyValidation(); },
    get width() { return width; }, get height() { return height; }, get depth() { return volume ? layers : 1; },
    get mipLevelCount() { return current?.mipLevelCount ?? 0; },
    get suspended() { return width === 0 || height === 0; },
    get version() { return version; }, get disposed() { return disposed; },
    get failed() { return terminal !== null; }, get allocatedBytes() { return allocated(); },
    get diagnostics() { return Object.freeze({width, height, depth: volume ? layers : 1, version, format, ...(multiple ? {colorFormats} : {}), depthFormat, sampleCount, sampleDepth, copyDestination, cube, array, volume, layers, depthLayers, depthArray, colorUploads, colorCopies, depthCopies,
      allocatedBytes: allocated(), retiredTargets: retired.size, mipLevelCount: current?.mipLevelCount ?? 0,
      colorMipLevelCounts: current?.colorMipLevelCounts.slice() ?? colorFormats.map(() => 0), colorGenerateMipmaps,
      mipGenerations, pendingReadbacks: readbacks.size}); },
    resize(w, h, d = volume ? layers : 1) {
      exclusive(); dimension(w); dimension(h);
      depthExtent(w, h);
      if (!Number.isSafeInteger(d) || d < 1 || (volume ? d > limit : d !== 1))
        fail('SIZE', 'Resize depth must fit the volume dimension; non-volume targets retain their layer count');
      const nextLayers = volume ? d : layers;
      if (depthArray && depthFormat !== null &&
          (!Number.isSafeInteger(device.limits?.maxTextureArrayLayers) || nextLayers > device.limits.maxTextureArrayLayers))
        fail('SIZE', 'Resized depth layers exceed the device texture array limit');
      if (cube && w !== h) fail('SIZE', 'Cube faces must be square');
      if (w === width && h === height && nextLayers === layers) return api;
      if (version === Number.MAX_SAFE_INTEGER) fail('VERSION', 'Target version exhausted');
      const generatedColors = colorFormats.map((_, index) => index)
        .filter(index => colorGenerateMipmaps[index] && levels(w, h, nextLayers, index) > 1);
      if (generatedColors.length) requireMipFeatures(generatedColors);
      const bytes = cost(w, h, nextLayers);
      // Budget failures are retryable after existing retirement fences drain.
      if (bytes > maxBytes - allocated()) fail('BUDGET', 'Peak target allocation exceeds maxBytes');
      let replacement = null;
      busy = true;
      try {
        replacement = allocate(w, h, bytes, nextLayers);
        const previous = current;
        current = replacement; replacement = null;
        width = w; height = h; layers = nextLayers; depthLayers = depthArray ? layers : 1; version++;
        retire(previous); live();
        return api;
      } catch (error) { destroy(replacement); stop(error); throw error; }
      finally { busy = false; if (terminal !== null) release(); }
    },
    frameAllocationBytes,
    mipmapGrowthBytes,
    growMipmaps,
    reinitializeColors,
    reserveColorHistory,
    generateMipmaps(colorIndices, colorSlots = null) {
      exclusive();
      const requested = selectedMipColors(colorIndices), slots = selectedSlots(colorSlots);
      const selected = current ? requested.filter(index => current.mipsDirty.has(colorTexture(current, index, slots)) && current.colorMipLevelCounts[index] > 1) : [];
      if (!selected.length) return false;
      // Missing optional filtering is a retryable admission error, not a failed
      // allocation or submission, and is checked before taking the owner lock.
      requireMipFeatures(selected);
      busy = true;
      try {
        current.used = true;
        const generated = refreshMips(current, null, true, selected, slots);
        live(); return generated;
      } finally { busy = false; if (disposed || terminal !== null) release(); }
    },
    selectColorSlots(colorSlots) {
      live();
      const selected = Object.freeze(selectedSlots(colorSlots));
      const view = Object.create(api, {
        generateMipmaps: {value: colorIndices => api.generateMipmaps(colorIndices, selected)},
        withFrame: {value: (callback, options = {}) => api.withFrame(callback, {...options, colorSlots: selected})},
        withTexture: {value: (callback, options = {}) => api.withTexture(callback, {...options, colorSlots: selected})},
        withColorDestination: {value: (callback, options = {}) => api.withColorDestination(callback, {...options, colorSlots: selected})},
        withAttachments: {value: callback => api.withAttachments(callback, {colorSlots: selected})},
        withSampledTextures: {value: callback => api.withSampledTextures(callback, {colorSlots: selected})},
        writePixels: {value: (data, options = {}) => api.writePixels(data, options, selected)},
        readPixels: {value: (options = {}) => api.readPixels(options, selected)},
        copyFrom: {value: (source, options = {}) => api.copyFrom(source, options, selected)},
      });
      transferTargets.set(view, {...transferTargets.get(api), colorSlots: selected,
        borrow: (callback, colorIndex = 0) => borrow(callback, 'color', 0, 0, colorIndex, selected)});
      return view;
    },
    withFrame(callback, {mipLevel = 0, face = 0, colorSlots = null, discardColor = false} = {}) {
      return borrow(callback, 'frame', mipLevel, face, 0, colorSlots, undefined, discardColor);
    },
    withTexture(callback, {colorIndex = 0, colorSlots = null} = {}) { return borrow(callback, 'color', 0, 0, colorIndex, colorSlots); },
    withColorDestination(callback, {colorIndex = 0, colorSlots = null, validation} = {}) {
      return borrow(callback, 'destination', 0, 0, colorIndex, colorSlots, validation);
    },
    withAttachments(callback, {colorSlots = null} = {}) { return borrow(callback, 'attachments', 0, 0, 0, colorSlots); },
    withDepthTexture(callback) { return borrow(callback, 'depth'); },
    withFramebufferDepthTexture(callback, {mipLevel = 0} = {}) { return borrow(callback, 'framebuffer-depth', mipLevel); },
    withSampledTextures(callback, {colorSlots = null} = {}) { return borrow(callback, 'sampled', 0, 0, 0, colorSlots); },
    writePixels(data, options = {}, colorSlots = null) {
      exclusive();
      const slots = selectedSlots(colorSlots);
      if (!copyDestination) fail('USAGE', 'Enable copyDestination before uploading target color');
      const plan = inspectGpuTargetWrite(transferShape(), data, options);
      if (plan.empty) return false;
      if (typeof device.queue.writeTexture !== 'function') fail('DEVICE', 'Color uploads require GPUQueue.writeTexture');
      const upload = gpuTargetWriteData(plan);
      busy = true;
      try {
        const texture = colorTexture(current, plan.colorIndex, slots);
        current.used = true; current.mipsDirty.add(texture);
        checked(() => device.queue.writeTexture({texture, mipLevel: plan.destinationMipLevel, origin: plan.origin},
          upload.data, upload.layout, plan.size));
        live(); colorUploads++; return true;
      } finally { busy = false; if (disposed || terminal !== null) release(); }
    },
    copyFrom(source, options = {}, colorSlots = null) {
      exclusive();
      const slots = selectedSlots(colorSlots);
      if (!copyDestination) fail('USAGE', 'Enable copyDestination before copying target color');
      const other = transferTargets.get(source);
      if (!other) fail('SOURCE', 'Expected a native render target handle');
      if (other.device !== device) fail('DEVICE', 'Target copies require the same GPUDevice');
      other.exclusive();
      const plan = inspectGpuTargetCopy(other.shape(), transferShape(), options);
      const sameOwner = other.owner === api;
      if (sameOwner && plan.sourceColorIndex === plan.colorIndex &&
          (other.colorSlots?.[plan.sourceColorIndex] ?? 0) === slots[plan.colorIndex] &&
          gpuTargetCopyOverlaps(other.shape(), plan))
        fail('FEEDBACK', 'Copies cannot read and write overlapping color subresources');
      if (plan.empty) return false;
      busy = true;
      try {
        const texture = colorTexture(current, plan.colorIndex, slots);
        current.used = true;
        const copy = sourceTexture => {
          if (sourceTexture === texture && gpuTargetCopyOverlaps(other.shape(), plan))
            fail('FEEDBACK', 'Copies cannot read and write overlapping color subresources');
          current.mipsDirty.add(texture);
          checked(() => {
            const encoder = device.createCommandEncoder({label: label + ' color copy'});
            encoder.copyTextureToTexture({texture: sourceTexture, mipLevel: plan.sourceMipLevel, origin: plan.sourceOrigin},
              {texture, mipLevel: plan.destinationMipLevel, origin: plan.destinationOrigin}, plan.size);
            device.queue.submit([encoder.finish()]);
          });
        };
        if (sameOwner) {
          // Shared allocation views retain independent physical history slots.
          // Refresh the selected source under this one lock, before dirtying
          // the destination; borrowing the same owner again would reenter it.
          refreshMips(current, null, false, [plan.sourceColorIndex], other.colorSlots);
          copy(colorTexture(current, plan.sourceColorIndex, other.colorSlots));
        } else other.borrow(copy, plan.sourceColorIndex);
        // A source mip-generation/upload error must also fail the dependent
        // copy, even if its own copy error scope happened to validate first.
        validation = Promise.all([validation, other.validation()]).then(() => {});
        validation.catch(stop);
        live(); colorCopies++; return true;
      } finally { busy = false; if (disposed || terminal !== null) release(); }
    },
    copyDepthFrom(source, options = {}, submission) {
      exclusive();
      if (!copyDestination) fail('USAGE', 'Enable copyDestination before copying target depth');
      const other = transferTargets.get(source);
      if (!other) fail('SOURCE', 'Expected a native render target handle');
      if (other.device !== device) fail('DEVICE', 'Depth copies require the same GPUDevice');
      other.exclusive();
      const plan = inspectGpuDepthCopy(other.depthShape(), depthShape(), options);
      const sameOwner = other.owner === api;
      // Depth views select one mip-zero 2D array layer. Different layers are
      // separate WebGPU usage subresources, even within one shared allocation.
      // Rectangles within a layer cannot legalize sampled/attachment feedback.
      if ((sameOwner || current?.depth && current.depth === other.depthIdentity()) && plan.sourceFace === plan.face)
        fail('FEEDBACK', 'Depth copies cannot read and write the same depth subresource');
      if (plan.empty) return false;
      busy = true;
      try {
        current.used = true;
        let completion;
        const copy = texture => {
          if (texture === current.depth && plan.sourceFace === plan.face)
            fail('FEEDBACK', 'Depth copies cannot read and write the same depth subresource');
          const view = cube || depthArray ? current.layerFrames[plan.face].depthView : current.depthView;
          completion = submitGpuDepthCopy(device, texture, view, plan, submission);
        };
        // The same owner is already locked and its generation is captured.
        // Reborrowing it would reject legal layer copies as reentrant work.
        if (sameOwner) copy(current.depth);
        else other.borrowDepth(copy);
        // Depth-only writes must not regenerate color mips. Source validation
        // remains a dependency even if this pass itself validates successfully.
        validation = Promise.all([validation, other.validation(), completion]).then(() => {});
        validation.catch(stop);
        live(); depthCopies++; return true;
      } finally { busy = false; if (disposed || terminal !== null) release(); }
    },
    readPixels(options = {}, colorSlots = null) { return read(readGpuTargetPixels, options, colorSlots); },
    readDepthPixels(options = {}) { return read(readGpuTargetDepth, options); },
    async whenIdle(fence, {submitted = false} = {}) {
      exclusive();
      try {
        const done = fence?.device === device ? fence.done : device.queue.onSubmittedWorkDone();
        const work = Promise.all([dependencyValidation(), retirement, done]);
        // A renderer that already submitted a read owns its own loss and
        // shutdown signal. Disposing the source cannot cancel queued work,
        // or turn a real validation error into a disposal error.
        if (submitted) { await work; return; }
        await waitForGpuWork(work, stopped);
        live(); return api;
      } catch (error) { stop(error); throw error; }
    },
    dispose() {
      if (busy) fail('REENTRANT', 'Cannot dispose during a borrowed target use');
      if (disposed) return;
      disposed = true;
      const error = new GpuRenderTargetError('DISPOSED', 'Render target disposed');
      rejectStopped(error);
      for (const controller of readbacks) controller.abort(error);
      release();
    },
  });
  try {
    const bytes = cost(width, height);
    if (bytes > maxBytes) fail('BUDGET', 'Initial target exceeds maxBytes');
    current = allocate(width, height, bytes);
    if (device.lost && typeof device.lost.then === 'function')
      releaseDeviceLoss = subscribeGpuDeviceLoss(device.lost,
        info => stop(new GpuRenderTargetError('DEVICE_LOST', info?.message ?? 'Device lost')), stop);
    transferTargets.set(api, {owner: api, device, exclusive, shape: transferShape, depthShape,
      depthIdentity: () => current?.depth,
      shareDepth(shape) {
        live();
        const actual = depthShape(), storage = current?.depthStorage;
        if (!sampleDepth || !storage || Object.keys(shape).some(key => shape[key] !== actual[key]))
          fail('DEPTH', 'Shared depth attachment extent, format, dimension and samples must match');
        storage.references++;
        return {storage, validate() {
          live();
          if (current?.depthStorage !== storage) fail('STALE', 'Shared depth source was resized or replaced');
        }};
      },
      borrowDepth: callback => borrow(callback, 'depth'),
      borrow: (callback, colorIndex = 0) => borrow(callback, 'color', 0, 0, colorIndex), validation: dependencyValidation});
    return api;
  } catch (error) { disposed = true; release(); throw error; }
}
