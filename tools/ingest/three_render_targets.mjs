/** Source RenderTarget residency shared by all scenes of one renderer.
 * A lazily allocated sampling image preserves the source surface's texture
 * UVs. WebGL targets rasterized top-down need a vertical flip. Targets already
 * rasterized in GL rows and native WebGPU targets keep their original order.
 * Refresh once per written version, without a download or re-upload.
 * generateMipmaps:true keeps a full native color pyramid and copies each level
 * with the selected orientation into the sampling pyramid. Both chains are
 * charged, including NPOT tails.
 * The WebGL surface samples ordinary DepthTexture attachments through a separate
 * UV-oriented r32float image: no color conversion or half-float quantization.
 * Comparison inputs use an independent depth32float image and preserve the
 * source fixed/float comparison domain plus its initialized sampler lifetime.
 * Native node/compute inputs borrow the depth attachment directly, with distinct
 * ordinary and comparison samplers captured for each accepted use.
 * Native MRT inputs retain each ordered source color attachment, format and
 * sampler. All colors share the depth, budget and generation lifetime; the
 * WebGL UV replica continues to cover the primary color only.
 * Registered native PassNode histories bind persistent current/previous color
 * identities to frozen per-use attachment selections. Resolved and MSAA colors
 * alternate independently while depth and non-history colors remain shared.
 * Queued selections survive recognized source resize; every detached image is
 * charged and retained until its readers and submitted work have finished.
 * Native point shadows use six square cube faces. Rendering selects one face,
 * while native depth sampling borrows all six layers without a UV replica.
 * Cube targets admit one sample, authored levels and source-ordered generation.
 * Their allocation mip count stays fixed until the source texture version
 * changes; CubeCamera's temporary generation flag cannot replace prior faces.
 * Explicit face-aware transfers, readbacks and six-layer sampling share this
 * owner. Cube allocation extents follow the source face descriptors even when
 * setSize() changes only the logical target and viewport dimensions.
 * Layered RenderTarget and WebGLArrayRenderTarget colors retain native 2D-array
 * storage; the selected face integer addresses one array layer. Native array
 * MRT colors keep independent mip counts and generation choices, with every
 * allocated level retaining all array layers. Shared ordinary
 * depth is the source default, while useArrayDepthTexture or authored array
 * depth preserves independent layers. Native sampling borrows whole arrays;
 * WebGL array sampling retains every layer/mip in an oriented GPU replica.
 * Explicit transfers/readbacks select one color or depth layer at a time.
 * RenderTarget3D and WebGL3DRenderTarget retain 3D color storage. Their selected
 * face is a mip-local depth slice; native sampling borrows the entire volume.
 * WebGL base-level colors sample through a 3D replica, preserving interpolation
 * between oriented slices without CPU transfers or 2D-array substitution.
 * Color mip extents shrink in XYZ while attached depth remains 2D or an
 * independently selected array. Every volume MRT color retains its own authored
 * mip chain and precision; rendering selects a mip shared by all attachments.
 * Volume mip levels are authored, not generated.
 * Private stencil buffers and UnsignedInt248 DepthStencilFormat attachments
 * retain both aspects for rendering; depth sampling selects only the depth aspect.
 * Source FloatType R/RG/RGBA attachments retain full precision through storage,
 * UV replicas and readback. Nearest sampling needs no optional device feature;
 * linear filtering requires float32-filterable. This owner does not extend the
 * separate draw renderer's admitted attachment/pipeline formats.
 * writePixels(entry, data, options) and copyColor(source, destination, options)
 * update a colorIndex-selected native level-zero attachment. Only primary color
 * writes invalidate its WebGL UV replica; native MRT reads borrow actual images.
 * copyDepth(source, destination, options) instead invalidates only the depth
 * replica, preserving color mipmaps and stencil. All copies share admission,
 * allocation budgets, generation checks and nonreentrant native submission.
 * These explicit owner operations do not enqueue the public renderer's FIFO.
 * This is general WebGPU execution, not Rust specialization or a speedup claim.
 */
import * as gpuTargets from './gpu_render_target.mjs';
import {DISPLAY_CANVAS_PIXELS} from './gpu_canvas.mjs';
import {scopedGpuOperation, subscribeGpuDeviceLoss, waitForGpuWork} from './gpu_device_loss.mjs';
import {inspectGpuTargetWrite, inspectGpuTargetCopy, gpuTargetCopyOverlaps} from './gpu_target_transfer.mjs';
import {inspectGpuDepthCopy} from './gpu_depth_transfer.mjs';
import {threeDepthTextureFormat} from './three_depth_textures.mjs';

export class ThreeRenderTargetError extends Error {
  constructor(code, message) {
    super(`THREE_TARGET_${code}: ${message}`);
    this.name = 'ThreeRenderTargetError'; this.code = `THREE_TARGET_${code}`;
  }
}
const fail = (code, message) => { throw new ThreeRenderTargetError(code, message); };
const positive = n => Number.isSafeInteger(n) && n > 0;
const extent = n => Number.isSafeInteger(n) && n >= 0;
// Source RenderTarget / WebGLRenderTarget (e.g. EffectComposer with fractional
// DPR or `width / 2` / `height / 2` on odd viewports) accepts finite >= 1
// dimensions that WebGL GLsizei / WebGPU GPUIntegerCoordinate truncate via
// Math.floor, while keeping sub-1 fractions (e.g. 0.5), negatives, NaN and
// Infinity rejected so one-texel zero backing never masks invalid extents.
const targetExtent = n => typeof n === 'number' && Number.isFinite(n) && (n === 0 || (n >= 1 && Math.floor(n) <= Number.MAX_SAFE_INTEGER));

function inspectCubeFaces(texture, kind) {
  const faces = texture.image;
  if (!Array.isArray(faces) || faces.length !== 6)
    fail('SOURCE', `Expected six source cube ${kind} face descriptors`);
  const width = faces[0]?.width, height = faces[0]?.height;
  if (!extent(width) || !extent(height) || (width || 1) !== (height || 1) ||
      faces.some(face => face?.width !== width || face?.height !== height || (face?.depth ?? 1) !== 1))
    fail('SIZE', 'Cube target face descriptors must have consistent square extents');
  // RenderTarget.setSize writes width/height onto the image array itself, not
  // its six elements. Pinned Textures.getSize reads images[0], so a resized
  // target keeps that face's storage extent and mip count. Its viewport stays
  // source-owned and can be smaller or larger than the attachment.
  return {width: width || 1, height: height || 1};
}

function depthComparison(texture, three) {
  if (texture.compareFunction == null) return null;
  const compares = new Map([[three.NeverCompare, 'never'], [three.LessCompare, 'less'],
    [three.EqualCompare, 'equal'], [three.LessEqualCompare, 'less-equal'],
    [three.GreaterCompare, 'greater'], [three.GreaterEqualCompare, 'greater-equal'],
    [three.AlwaysCompare, 'always'], [three.NotEqualCompare, 'not-equal']]);
  const compare = compares.get(texture.compareFunction);
  if (!compare) fail('SAMPLER', 'Expected a source depth comparison function');
  return compare;
}

function captureWebGLTargetSampler(texture, volume = false) {
  return Object.freeze({minFilter: texture.minFilter, magFilter: texture.magFilter,
    wrapS: texture.wrapS, wrapT: texture.wrapT, anisotropy: texture.anisotropy,
    ...(volume ? {isData3DTexture: true, wrapR: texture.wrapR} : {})});
}

// r186 WebGPUUtils.getSampleCount. Textures.updateRenderTarget and the pass
// store controls still use the source count (zero normalized to one).
export const webGPUSampleCount = samples => samples >= 4 ? 4 : 1;

function inspectThreeRenderTargetColor(target, three, texture, cubeMipLevelCount = null, mipProfile = null, prior = null) {
  if (!three?.RenderTarget || !(target instanceof three.RenderTarget)) fail('SOURCE', 'Expected a source RenderTarget');
  const webglCube = target.isWebGLCubeRenderTarget === true;
  const webglArray = target.isWebGLArrayRenderTarget === true && texture?.isDataArrayTexture === true;
  const webglVolume = target.isWebGL3DRenderTarget === true && texture?.isData3DTexture === true;
  const cube = target.isCubeRenderTarget === true || webglCube;
  const volume = target.isRenderTarget3D === true || target.isWebGL3DRenderTarget === true;
  const array = !cube && !volume && (target.depth > 1 || target.isWebGLArrayRenderTarget === true || texture?.isDataArrayTexture === true || texture?.isArrayTexture === true);
  if (!targetExtent(target.width) || !targetExtent(target.height))
    fail('SIZE', 'Target dimensions must be non-negative integers');
  // Source Textures.getSize allocates one texel for a zero image dimension.
  // Keep the logical target/viewport unchanged: Bloom's final small-image mip
  // can have a zero viewport, while its cleared backing texture is still sampled.
  let width = Math.floor(target.width) || 1, height = Math.floor(target.height) || 1;
  if (!positive(target.depth)) fail('SIZE', 'Target depth must be a positive integer');
  if (target.multiview || cube && volume)
    fail('UNSUPPORTED', 'Expected ordinary 2D, array, volume or cube rendering');
  if (volume ? typeof three.Data3DTexture !== 'function' || !(texture instanceof three.Data3DTexture) || texture.isData3DTexture !== true
      : texture?.isData3DTexture)
    fail('SOURCE', 'Volume targets require source Data3DTexture color attachments');
  if (!extent(target.samples)) fail('UNSUPPORTED', 'Target samples must be a non-negative integer');
  const sourceSamples = target.samples || 1, sampleCount = webGPUSampleCount(sourceSamples);
  if (volume && (sampleCount !== 1 || !webglVolume && texture.generateMipmaps))
    fail('UNSUPPORTED', 'Volume targets require one sample; native WebGPU volumes require authored mip levels');
  if (cube && target.depth !== 1) fail('UNSUPPORTED', 'Cube targets use six faces, not an array depth');
  if (cube && (typeof three[webglCube ? 'WebGLCubeRenderTarget' : 'CubeRenderTarget'] !== 'function' ||
      !(target instanceof three[webglCube ? 'WebGLCubeRenderTarget' : 'CubeRenderTarget'])))
    fail('SOURCE', 'Expected a source cube render target');
  if (!(texture instanceof three.Texture) || texture.isRenderTargetTexture !== true)
    fail('SOURCE', 'Expected the target-owned color texture');
  if (cube) {
    // The pinned CubeRenderTarget replaces RenderTarget's color texture without
    // assigning its renderTarget pointer. The target itself owns that exact
    // CubeTexture; preserve the source's null pointer rather than rewriting it.
    if (typeof three.CubeTexture !== 'function' || !(texture instanceof three.CubeTexture) || texture.isCubeTexture !== true ||
        texture.renderTarget != null && texture.renderTarget !== target)
      fail('SOURCE', 'Expected the source cube target color texture');
    if (target.stencilBuffer || webglCube && (target.samples > 1 || target.useArrayDepthTexture))
      fail('UNSUPPORTED', 'Cube stencil and multisampled or array-depth WebGL cubes are not admitted');
    // WebGPUUtils.getTextureSampleData reads the texture's owner, not the
    // current render target. A null pointer produces a single-sample color
    // even when the source target requests four samples. Do not repair it.
    if (sampleCount === 4 && texture.renderTarget !== target)
      fail('UNSUPPORTED', 'Multisampled native cube colors require their explicit source renderTarget owner');
    // WebGLTextures.setupFrameBufferTexture uses the target's extent. Native
    // Textures.getSize instead reads image[0], even after RenderTarget.setSize.
    if (!webglCube) ({width, height} = inspectCubeFaces(texture, 'color'));
    else if (width !== height) fail('SIZE', 'Cube target faces must be square');
  } else {
    if (texture.isCubeTexture || texture.renderTarget !== target && !((array && target.isWebGLArrayRenderTarget === true ||
        volume && target.isWebGL3DRenderTarget === true) && texture.renderTarget == null))
      fail('SOURCE', 'Expected the target-owned color texture');
    if ((array || volume) && (texture.image?.depth !== target.depth || texture.image?.width !== target.width || texture.image?.height !== target.height))
      fail('SIZE', 'Layered color image and target extents must match');
  }
  if (target.stencilBuffer && !target.depthBuffer)
    fail('UNSUPPORTED', 'Source stencil targets require depthBuffer');
  const float32 = three.FloatType !== undefined && texture.type === three.FloatType;
  const halfFloat = three.HalfFloatType !== undefined && texture.type === three.HalfFloatType;
  const floatChannels = texture.format === three.RGBAFormat ? 'rgba'
    : three.RedFormat !== undefined && texture.format === three.RedFormat ? 'r'
    : three.RGFormat !== undefined && texture.format === three.RGFormat ? 'rg' : null;
  const floatFormat = floatChannels && (float32 || halfFloat) ? `${floatChannels}${float32 ? 32 : 16}float` : null;
  const integerType = three.IntType !== undefined && texture.type === three.IntType ? 'sint'
    : three.UnsignedIntType !== undefined && texture.type === three.UnsignedIntType ? 'uint' : null;
  const integerChannels = floatChannels ?? (three.RedIntegerFormat !== undefined && texture.format === three.RedIntegerFormat ? 'r'
    : three.RGIntegerFormat !== undefined && texture.format === three.RGIntegerFormat ? 'rg'
    : three.RGBAIntegerFormat !== undefined && texture.format === three.RGBAIntegerFormat ? 'rgba' : null);
  const integerFormat = integerType && integerChannels ? `${integerChannels}32${integerType}` : null;
  const red8 = three.RedFormat !== undefined && texture.format === three.RedFormat && texture.type === three.UnsignedByteType;
  const packedHDR = three.UnsignedInt101111Type !== undefined && texture.type === three.UnsignedInt101111Type &&
    texture.format === three.RGBFormat;
  if (texture.internalFormat != null || (texture.format !== three.RGBAFormat && !floatFormat && !integerFormat && !red8 && !packedHDR))
    fail('UNSUPPORTED', 'Targets require supported R/RG/RGBA or packed RGB11F storage, with no internal format override');
  if (typeof texture.generateMipmaps !== 'boolean') fail('UNSUPPORTED', 'generateMipmaps must be boolean');
  // The source framebuffer carries the application's working-space tag.
  // WebGPUTextureUtils.getFormat uses the transfer to choose an RGBA8
  // view. The floating-point postprocessing target always uses float storage.
  const linear = texture.colorSpace === three.NoColorSpace || texture.colorSpace === three.LinearSRGBColorSpace ||
    three.LinearTransfer !== undefined && three.ColorManagement?.spaces?.[texture.colorSpace] !== undefined &&
      three.ColorManagement.getTransfer(texture.colorSpace) === three.LinearTransfer;
  let format;
  if (red8 && linear) format = 'r8unorm';
  else if (packedHDR && linear) format = 'rg11b10ufloat';
  else if (texture.format === three.RGBAFormat && texture.type === three.UnsignedByteType &&
      (linear || texture.colorSpace === three.SRGBColorSpace))
    format = linear ? 'rgba8unorm' : 'rgba8unorm-srgb';
  else if (floatFormat && (linear || target.isPostProcessingRenderTarget === true &&
      texture.format === three.RGBAFormat && texture.colorSpace === three.SRGBColorSpace)) format = floatFormat;
  else if (integerFormat && texture.colorSpace === three.NoColorSpace && texture.normalized !== true) format = integerFormat;
  else fail('UNSUPPORTED', 'Target color must be RGBA8, linear R8/RGB11F, linear R/RG/RGBA16F/32F or unnormalized R/RG/RGBA32 integer storage with NoColorSpace');
  if (float32 && sampleCount === 4) fail('UNSUPPORTED', 'Float32 targets currently require single-sample storage');
  if (integerType && (sampleCount === 4 || texture.generateMipmaps))
    fail('UNSUPPORTED', 'Integer targets require one sample and authored mip levels');
  const depthTexture = target.depthTexture ?? null;
  const layers = cube ? 6 : array || volume ? target.depth : 1;
  const depthArray = cube ? webglCube || target.useArrayDepthTexture === true || depthTexture?.isCubeTexture === true
    : (array || volume) && layers > 1 && (target.useArrayDepthTexture === true || (depthTexture?.image?.depth ?? 1) > 1);
  const depthLayers = depthArray ? layers : 1;
  if (cube && sampleCount !== 1 && depthTexture !== null)
    fail('UNSUPPORTED', 'Sampled cube depth requires one sample');
  if (depthArray && sampleCount !== 1 && depthTexture !== null)
    fail('UNSUPPORTED', 'Sampled array depth requires one sample');
  const depthAttachment = target.depthBuffer === true || target.stencilBuffer === true;
  let depthFormat = target.depthBuffer ? (target.stencilBuffer ? 'depth24plus-stencil8' : 'depth24plus') : null;
  if (depthTexture !== null) {
    if (typeof three.DepthTexture !== 'function' || !(depthTexture instanceof three.DepthTexture) ||
        depthTexture.isDepthTexture !== true || !(depthTexture.renderTarget instanceof three.RenderTarget) ||
        depthTexture.renderTarget.depthTexture !== depthTexture)
      fail('SOURCE', 'Expected a source DepthTexture with its original render target owner');
    if (depthTexture.renderTarget !== target && (cube || array || volume ||
        depthTexture.renderTarget.isCubeRenderTarget || depthTexture.renderTarget.isWebGLCubeRenderTarget ||
        depthTexture.renderTarget.depth !== 1 || depthTexture.renderTarget.texture?.isData3DTexture))
      fail('UNSUPPORTED', 'Shared depth attachments currently require ordinary 2D targets');
    // Source updateRenderTarget initializes owned depth dimensions lazily, so
    // setSize() may leave the previous image depth visible until preparation.
    // The selected target extent determines the new native depth allocation.
    // A one-layer target always selects ordinary depth, including after an
    // array shrinks while its public depth flag/image still describe old storage.
    if ((!cube && depthTexture.isCubeTexture) || (!cube && !positive(depthTexture.image?.depth ?? 1)))
      fail('UNSUPPORTED', 'Source depth sampling requires a depth attachment of the target dimension');
    if (cube) {
      if (typeof three.CubeDepthTexture !== 'function' || !(depthTexture instanceof three.CubeDepthTexture) ||
          depthTexture.isCubeDepthTexture !== true || depthTexture.isCubeTexture !== true || depthTexture.mapping !== three.CubeReflectionMapping)
        fail('SOURCE', 'Cube targets require an attached source CubeDepthTexture');
      const depthSize = inspectCubeFaces(depthTexture, 'depth');
      if (depthSize.width !== width || depthSize.height !== height)
        fail('SIZE', 'Cube depth and color face extents must match');
    }
    const combined = three.DepthStencilFormat !== undefined && depthTexture.format === three.DepthStencilFormat;
    if (cube && combined) fail('UNSUPPORTED', 'Cube depth/stencil sampling is not admitted');
    if ((!combined && depthTexture.format !== three.DepthFormat) || depthTexture.internalFormat != null ||
        depthTexture.colorSpace !== three.NoColorSpace || depthTexture.generateMipmaps !== false ||
        depthTexture.mipmaps?.length || depthTexture.flipY !== false)
      fail('UNSUPPORTED', 'Depth textures require no mipmaps, UV flipping or color conversion');
    depthComparison(depthTexture, three);
    // WebGLTextures.setupDepthTexture selects the attachment from the texture's
    // format, not stencilBuffer: a depth-only texture has no stencil aspect,
    // while DepthStencilFormat attaches both even with stencilBuffer:false.
    depthFormat = threeDepthTextureFormat(depthTexture, three);
    if (!depthFormat) fail('UNSUPPORTED', 'Unsupported source depth format/type combination');
    // Match the ordinary sampler2D depth-read profile. Do not pretend a missing
    // float32-filterable device feature can be replaced by lower precision.
    if (![three.NearestFilter, three.LinearFilter].includes(depthTexture.minFilter) ||
        ![three.NearestFilter, three.LinearFilter].includes(depthTexture.magFilter) || depthTexture.anisotropy !== 1)
      fail('SAMPLER', 'Depth textures require nearest/linear filtering and anisotropy one');
    samplerDescriptor(depthTexture, three, 1, true);
  }
  const generateMipmaps = mipProfile?.generateMipmaps ?? texture.generateMipmaps;
  if (integerType && generateMipmaps) fail('UNSUPPORTED', 'Integer targets require authored mip levels');
  const maximumMipLevels = 1 + Math.floor(Math.log2(Math.max(width, height, volume ? layers : 1)));
  if (texture.mipmaps !== undefined && !Array.isArray(texture.mipmaps)) fail('UNSUPPORTED', 'Expected source mipmap descriptors');
  const authoredMipLevelCount = mipProfile?.authoredMipLevelCount ?? texture.mipmaps?.length ?? 0;
  // WebGLTextures.setupRenderTarget counts the base image in an authored cube
  // chain. A partial chain with mip filtering is incomplete in GL, unlike a
  // WebGPU sampler clamped to the available levels. Admit complete chains only.
  if (webglCube && authoredMipLevelCount && authoredMipLevelCount !== maximumMipLevels)
    fail('UNSUPPORTED', 'Authored WebGL cube targets require a complete mip chain including the base level');
  // Source Textures.getMipLevels uses authored descriptors before automatic
  // generation. Uncompressed CubeTexture descriptors omit the base level:
  // Textures.updateTexture adds it separately. Render-target descriptors
  // allocate levels, not uploaded pixels.
  // GL can allocate the pyramid later with generateMipmap. Reserve it now in
  // immutable WebGPU storage, but filter only at the captured source render
  // boundary (CubeCamera restores generation immediately before face 5).
  const mipLevelCount = mipProfile?.mipLevelCount ?? (webglCube ? maximumMipLevels
    : cube && cubeMipLevelCount !== null ? cubeMipLevelCount
    : texture.mipmaps?.length ? texture.mipmaps.length + (cube ? 1 : 0)
      : generateMipmaps ? maximumMipLevels : 1);
  if (!positive(mipLevelCount) || mipLevelCount > maximumMipLevels)
    fail('SIZE', 'Invalid target mip count for its extent');
  const texelBytes = format === 'r8unorm' ? 1 : format === 'r16float' ? 2 : format.startsWith('rgba32') ? 16
    : format === 'rgba16float' || format.startsWith('rg32') ? 8 : 4;
  const baseColorBytes = width * height * texelBytes * layers;
  let colorBytes = baseColorBytes, w = width, h = height, d = layers;
  for (let level = 1; level < mipLevelCount; level++) {
    w = Math.max(1, Math.floor(w / 2)); h = Math.max(1, Math.floor(h / 2));
    if (volume) d = Math.max(1, Math.floor(d / 2));
    colorBytes += w * h * texelBytes * d;
  }
  const depthOwner = depthTexture?.renderTarget ?? null, sharedDepth = depthOwner !== null && depthOwner !== target;
  const bytes = colorBytes + (sampleCount === 4 ? baseColorBytes * 4 : 0) +
    (depthFormat && !sharedDepth ? width * height * (depthFormat.endsWith('-stencil8') ? 8 : depthFormat === 'depth16unorm' ? 2 : 4) * sampleCount * depthLayers : 0);
  if (!Number.isSafeInteger(bytes)) fail('BUDGET', 'Target byte size exceeds safe integer precision');
  const layoutKey = `${cube ? `cube/${webglCube}/${width}/${height}/${depthArray}/` : volume ? `volume/${webglVolume}/${layers}/${depthArray}/` : array ? `array/${webglArray}/${layers}/${depthArray}/` : ''}${target.width}/${target.height}/${format}/${depthFormat}/${depthAttachment}/${sourceSamples}`;
  const mipKey = `${mipLevelCount}${webglCube ? `/authored/${authoredMipLevelCount}` : ''}`;
  // CubeTexture.clone() advances its own version. History layout equality must
  // not equate those independent counters; mipProfiles tracks each one instead.
  const historyKey = cube ? `${layoutKey}/${mipKey}` : `${layoutKey}/${generateMipmaps}/${mipKey}`;
  const key = cube ? `${historyKey}/${texture.version}` : historyKey;
  const webglSampler = webglArray || webglVolume ? captureWebGLTargetSampler(texture, webglVolume) : null;
  const sourceVersion = texture.version;
  // A shared shadow attachment is checked again at each read. Reuse only
  // the description, after all source reads, owner and sampler validation.
  // The key includes the unrounded extent, depth format and sample count.
  if (prior && !cube && !array && !volume && !webglSampler && prior.texture === texture &&
      prior.key === key && prior.width === width && prior.height === height &&
      prior.depthTexture === depthTexture && prior.depthOwner === depthOwner &&
      prior.sourceVersion === sourceVersion && prior.authoredMipLevelCount === authoredMipLevelCount)
    return prior;
  return {width, height, format, depthFormat, depthAttachment, sourceSamples, sampleCount, bytes, colorBytes, baseColorBytes, texture, generateMipmaps,
    mipLevelCount, authoredMipLevelCount, maximumMipLevels, float32, integerType,
    ...(webglSampler ? {webglSampler} : {}),
    cube, webglCube, webglArray, webglVolume, array, volume, depth: volume ? layers : 1, layers, depthArray, depthLayers, viewDimension: cube ? 'cube' : volume ? '3d' : array ? '2d-array' : '2d',
    depthViewDimension: cube && depthTexture !== null ? 'cube' : depthArray ? '2d-array' : '2d',
    sourceVersion,
    depthTexture, depthOwner, sharedDepth, depthSampleBytes: depthTexture ? width * height * 4 * depthLayers : 0,
    key, historyKey};
}

export function inspectThreeRenderTarget(target, three, {cubeMipLevelCount = null, colorMipProfiles = null} = {}) {
  return inspectTarget(target, three, cubeMipLevelCount, colorMipProfiles, null);
}

function inspectTarget(target, three, cubeMipLevelCount, colorMipProfiles, prior) {
  if (!three?.RenderTarget || !(target instanceof three.RenderTarget)) fail('SOURCE', 'Expected a source RenderTarget');
  if (!Array.isArray(target.textures) || !target.textures.length || target.textures.length > 8 ||
      target.textures.length > 1 && new Set(target.textures).size !== target.textures.length || target.texture !== target.textures[0])
    fail('SOURCE', 'Expected one to eight distinct target-owned color attachments');
  const colors = target.textures.map((texture, index) => inspectThreeRenderTargetColor(target, three, texture,
    cubeMipLevelCount, colorMipProfiles?.[index], prior?.colors[index])), primary = colors[0];
  if (prior && colors.length === 1 && primary === prior.colors[0]) return prior;
  if (colors.length === 1) return {...primary, colors, textures: [primary.texture], colorFormats: [primary.format],
    colorMipLevelCounts: [primary.mipLevelCount], colorGenerateMipmaps: [primary.generateMipmaps]};
  if (colors.length > 1 && primary.webglCube)
    fail('UNSUPPORTED', 'WebGL cube targets require a single color attachment');
  if (colors.some(color => color.width !== primary.width || color.height !== primary.height))
    fail('SIZE', 'All target color attachments must have matching image extents');
  const bytes = primary.bytes + colors.slice(1).reduce((sum, color) => sum + color.colorBytes +
    (color.sampleCount === 4 ? color.baseColorBytes * 4 : 0), 0);
  if (!Number.isSafeInteger(bytes)) fail('BUDGET', 'Target byte size exceeds safe integer precision');
  return {...primary, colors, textures: colors.map(color => color.texture), colorFormats: colors.map(color => color.format), bytes,
    colorMipLevelCounts: colors.map(color => color.mipLevelCount), colorGenerateMipmaps: colors.map(color => color.generateMipmaps),
    key: colors.map(color => color.key).join('|')};
}

/** Validate a destination before any GPU allocation or queued submission. */
export function inspectThreeRenderTargetMip(shape, mipLevel = 0, face = 0, {
  webgl = false, generateMipmaps = shape.generateMipmaps, selectionOnly = false,
} = {}) {
  if (!Number.isSafeInteger(mipLevel) || mipLevel < 0 ||
      (shape.colorMipLevelCounts ?? [shape.mipLevelCount]).some(count => mipLevel >= count))
    fail('MIP', 'Render mip level is not allocated');
  if ((webgl || shape.webglCube) && mipLevel > 0) {
    // r186 WebGL uses a depthless scratch framebuffer for higher levels. The
    // current dispatcher retains one attachment profile per target, so admit
    // color-only targets. Source WebGL array storage needs both the target and
    // DataArrayTexture flags; native RenderTarget depth alone is insufficient.
    // Array layers remain unchanged at every mip. Keep
    // volumes excluded: source setupFrameBufferTexture does not shrink their
    // authored Z extents, making a multi-slice volume chain incomplete in GL.
    if (shape.volume || shape.array && !shape.webglArray || shape.cube && !shape.webglCube ||
        shape.authoredMipLevelCount !== shape.maximumMipLevels ||
        shape.depthAttachment || shape.depthTexture !== null || shape.sampleCount !== 1)
      fail('MIP', 'WebGL mip rendering requires a complete authored 2D, array or cube chain, single-sample color and no depth/stencil attachment');
    // The facade supplies this flag at capture time. Owner submission must not
    // reread a later source flag: CubeCamera and subsequent base draws can
    // change it while an already accepted higher-mip request is queued.
    if (webgl && generateMipmaps !== false)
      fail('MIP', 'WebGL mip rendering requires automatic mip generation disabled at capture');
  }
  const slices = shape.volume ? Math.max(1, Math.floor(shape.layers / 2 ** mipLevel)) : shape.layers ?? (shape.cube ? 6 : 1);
  if (!Number.isSafeInteger(face) || face < 0 || face >= slices)
    fail('FACE', shape.cube ? 'Cube face must be an integer from zero to five' : shape.volume ? 'Volume slice is out of range for this mip'
      : shape.array ? 'Array layer is out of range' : '2D targets require face zero');
  if (mipLevel > 0 && (shape.sampleCount !== 1 || shape.depthTexture !== null))
    fail('MIP', 'Nonzero target mips require single-sample color and private depth');
  // Native setRenderTarget records a selector. It does not allocate the
  // private depth mip whose layout can change on a subsequent source visit.
  if (!selectionOnly && mipLevel > 0 && shape.cube && !shape.webglCube && shape.depthAttachment && !shape.depthArray)
    fail('MIP', 'Native cube mip rendering with private depth requires explicit array depth');
  return {width: Math.max(1, Math.floor(shape.width / 2 ** mipLevel)),
    height: Math.max(1, Math.floor(shape.height / 2 ** mipLevel))};
}

// These enums belong to the pinned module. Texture parameters remain live
// even when hundreds of draws share a single shadow target.
const samplerTables = new WeakMap();
function samplerTable(three) {
  const filters = new Map([[three.NearestFilter, 'nearest'], [three.LinearFilter, 'linear']]);
  const minification = new Map([
    [three.NearestFilter, ['nearest', 'linear', false]],
    [three.LinearFilter, ['linear', 'linear', false]],
    [three.NearestMipmapNearestFilter, ['nearest', 'nearest', true]],
    [three.NearestMipmapLinearFilter, ['nearest', 'linear', true]],
    [three.LinearMipmapNearestFilter, ['linear', 'nearest', true]],
    [three.LinearMipmapLinearFilter, ['linear', 'linear', true]],
  ]);
  const modes = new Map([[three.ClampToEdgeWrapping, 'clamp-to-edge'], [three.RepeatWrapping, 'repeat'], [three.MirroredRepeatWrapping, 'mirror-repeat']]);
  const table = {filters, minification, modes};
  samplerTables.set(three, table);
  return table;
}
function samplerDescriptor(texture, three, mipLevelCount, validateOnly = false) {
  const {filters, minification, modes} = samplerTables.get(three) ?? samplerTable(three);
  const magFilter = filters.get(texture.magFilter), min = minification.get(texture.minFilter);
  const addressModeU = modes.get(texture.wrapS), addressModeV = modes.get(texture.wrapT);
  const volume = texture.isData3DTexture === true || texture.is3DTexture === true, addressModeW = volume ? modes.get(texture.wrapR) : undefined;
  if (!magFilter || !min || !addressModeU || !addressModeV || volume && !addressModeW || !Number.isFinite(texture.anisotropy) || texture.anisotropy < 1)
    fail('SAMPLER', 'Expected source target filters, wrap modes and positive anisotropy');
  const [minFilter, mipmapFilter, mips] = min;
  const maxAnisotropy = magFilter === 'linear' && minFilter === 'linear' && mipmapFilter === 'linear'
    ? Math.min(16, Math.floor(texture.anisotropy)) : 1;
  if (!validateOnly) return {magFilter, minFilter, mipmapFilter, addressModeU, addressModeV, ...(volume ? {addressModeW} : {}),
    lodMaxClamp: mips ? mipLevelCount - 1 : 0, maxAnisotropy};
}

const FLIP_WGSL = flipY => `
@group(0) @binding(0) var source: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  return vec4f(p[i], 0, 1);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let size = textureDimensions(source);
  return textureLoad(source, vec2i(i32(p.x), ${flipY ? 'i32(size.y) - 1 - i32(p.y)' : 'i32(p.y)'}), 0);
}`;

const VOLUME_FLIP_WGSL = flipY => `
@group(0) @binding(0) var source: texture_3d<f32>;
struct SliceVertex {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) slice: u32,
};
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) slice: u32) -> SliceVertex {
  let p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  return SliceVertex(vec4f(p[i], 0, 1), slice);
}
@fragment fn fs(v: SliceVertex) -> @location(0) vec4f {
  let size = textureDimensions(source);
  return textureLoad(source, vec3i(i32(v.position.x), ${flipY ? 'i32(size.y) - 1 - i32(v.position.y)' : 'i32(v.position.y)'}, i32(v.slice)), 0);
}`;

// A scalar R32F output preserves textureLoad's f32 depth value. Sampling the
// replica uses the program renderer's existing sampler2D float binding route.
// Its red channel is depth; G/B are zero and A is one. Never use RGBA8 or half
// floats here: small depth errors become large reconstructed-distance errors.
const DEPTH_FLIP_WGSL = (flipY, comparison = false) => `
@group(0) @binding(0) var source: texture_depth_2d;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  return vec4f(p[i], 0, 1);
}
@fragment fn fs(@builtin(position) p: vec4f) -> ${comparison ? '@builtin(frag_depth)' : '@location(0)'} f32 {
  let size = textureDimensions(source);
  return textureLoad(source, vec2i(i32(p.x), ${flipY ? 'i32(size.y) - 1 - i32(p.y)' : 'i32(p.y)'}), 0);
}`;

/** getDevice is lazy so selecting a target before renderer.init() performs no GPU work. */
export function createThreeRenderTargets(three, {getDevice, maxTargets = 256, maxBytes: requestedBytes, flipY = true, glRows = false, info = null} = {}) {
  const maxBytes = requestedBytes === undefined ? 512 * 1024 * 1024 : requestedBytes;
  if (typeof getDevice !== 'function' || !positive(maxTargets) || !positive(maxBytes) || typeof flipY !== 'boolean' ||
      typeof glRows !== 'boolean' || glRows && !flipY)
    fail('OPTIONS', 'Invalid target owner options');
  const flipSampleRows = flipY && !glRows;
  const entries = new Map(), pipelines = new Map(), preserved = new Set(), retiring = new Set(), nativeResizes = new WeakMap();
  const historyGroups = new Map(), historyEntries = new Set(), nativePasses = new WeakMap();
  const preloads = new Map();
  const depthInitialized = new WeakSet();
  // r186 cube and WebGL array target constructors replace their color texture
  // without assigning its renderTarget pointer. Register the exact identities
  // privately; native sampling must not patch that public ownership pointer or
  // mistake uninitialized attachment descriptors for CPU upload sources.
  const ownedColorTargets = new WeakMap(), ownedColorSources = new WeakSet(), detachedColorTextures = new WeakSet();
  const knownColorAttachments = new WeakSet();
  const allEntries = () => new Set([...entries.values(), ...historyEntries, ...preserved]);
  let disposed = false, allocatedBytes = 0, terminal = null;
  // The native canvas resolves its scene into a linear intermediate. Allow
  // one display plus resize overlap, separately from application images.
  // Charge the physical storage through generation transfers and fences.
  const canvasTargets = new WeakSet(), displayStorage = new WeakMap();
  let displayBytes = 0, displayPixels = 0;
  function disposeStorage(storage) {
    const shape = displayStorage.get(storage);
    if (shape) {
      displayBytes -= shape.bytes; displayPixels -= shape.width * shape.height;
      displayStorage.delete(storage);
    }
    storage?.dispose();
  }
  const live = () => { if (disposed) fail('DISPOSED', 'Render target owner is disposed'); if (terminal) throw terminal; };
  // Storage may already be idle while a sampler scope or replica retirement
  // is still pending. These belong to the target owner, not to its storage.
  let releaseLoss, stopWaits, lostTargets;
  const stopped = new Promise(resolve => { stopWaits = resolve; });
  function stopOwner(error) {
    terminal ??= error;
    stopWaits(terminal);
    releaseLoss?.(); releaseLoss = null;
    if (!disposed && !flipY) lostTargets = new Set();
    try { finishAll(allEntries(), retire); }
    finally {
      if (disposed || flipY) {
        if (lostTargets) finishAll(lostTargets, detachSource);
        for (const release of preloads.values()) release();
      }
      pipelines.clear();
    }
  }
  // Transfers stop immediately on disposal. A scene dispatcher already
  // reporting submitted work still owns its validation and queue wait.
  async function waitDispatcher(entry, fence) {
    entry.dispatchWaits = (entry.dispatchWaits ?? 0) + 1;
    try { await waitForGpuWork(entry._dispatcher.whenIdle(fence), stopped); }
    finally {
      if (--entry.dispatchWaits === 0 && !entry.alive) {
        entry.dispatchLifetime?.abort(entry.lifetime.signal.reason);
        if (entry.released) entry._dispatcher.dispose();
      }
    }
  }
  function release(entry) {
    if (entry.busy || entry.programReferences || entry.depthReferences || entry.historyGroup?.busy || entry.historyGroup?.frame || entry.released) return;
    entry.released = true;
    try {
      try { if (!entry.dispatchWaits) entry._dispatcher?.dispose(); }
      finally { const program = entry._programSupport; entry._programSupport = null; program?.dispose(); }
    }
    finally {
      const group = entry.historyGroup;
      if (group) {
        group.entries.delete(entry);
        if (!group.entries.size) {
          disposeStorage(group.storage); allocatedBytes -= group.charged; group.charged = 0;
          for (const texture of group.watched) texture.removeEventListener('dispose', group.onDispose);
          if (historyGroups.get(group.target) === group) historyGroups.delete(group.target);
        }
      } else disposeStorage(entry.storage);
      entry.sample?.destroy(); entry.depthSample?.destroy(); entry.depthComparison?.sample?.destroy();
      for (const sample of entry.colorSamples.values()) sample.sample?.destroy();
      entry.colorSamples.clear();
      for (const sample of entry.retiredSamples) sample.texture.destroy();
      entry.retiredSamples.clear();
      allocatedBytes -= entry.charged; entry.charged = 0;
      entry.storage = entry.sample = entry.view = entry.group = entry.flipSteps = null;
      entry.depthSample = entry.depthView = entry.depthGroup = entry.depthSampler = entry.depthComparison = null;
      entry._wanted.clear();
      entry.releaseDepthOwner?.(); entry.releaseDepthOwner = null;
    }
  }
  // Retired generations may already be absent from allEntries(). A throwing
  // dispatcher must not strand the other owners of a completed operation.
  function finishAll(members, finish) {
    let failed = false, first;
    for (const member of members) {
      try { finish(member); }
      catch (error) { if (!failed) { failed = true; first = error; } }
    }
    if (failed) throw first;
  }
  function endBorrow(entry) {
    if (entry.alive) collect(entry); else release(entry);
  }
  function detachSource(entry) {
    lostTargets?.delete(entry);
    forgetSourceTextures(entry);
    entry.target.removeEventListener('dispose', entry.onDispose);
    for (const texture of entry.shape.textures) texture.removeEventListener('dispose', entry.onDispose);
    entry.shape.depthTexture?.removeEventListener('dispose', entry.onDispose);
  }
  function retire(entry) {
    if (!entry.alive) return;
    if (lostTargets && !disposed && entry.sourceTextures) {
      // r186 device loss leaves Info and the source listeners intact. Keep
      // their registration order without retaining the retired GPU generation.
      const {target, shape: {textures, depthTexture}, sourceTextures, onDispose} = entry;
      entry.sourceTextures = null;
      entry.listener.entry = {target, shape: {textures, depthTexture}, sourceTextures, onDispose};
      lostTargets.add(entry.listener.entry);
    } else detachSource(entry);
    entry.alive = false;
    entry.lifetime.abort(terminal ?? new ThreeRenderTargetError('STALE', 'Source render target disposed or replaced'));
    if (!entry.dispatchWaits) entry.dispatchLifetime?.abort(entry.lifetime.signal.reason);
    entry.shape.depthOwner?.removeEventListener('dispose', entry.onDepthOwnerDispose);
    if (entries.get(entry.target) === entry) entries.delete(entry.target);
    preserved.delete(entry); historyEntries.delete(entry);
    // Color disposal and direct owner configuration changes also invalidate
    // its depth, even when no public RenderTarget dispose event was emitted.
    try {
      if (entry.depthReferences) finishAll([...allEntries()].filter(other => other.depthEntry === entry), retire);
    } finally { release(entry); }
  }
  function collect(entry) {
    if (!entry.alive || !preserved.has(entry) || entry.references || entry.busy || entry.historyGroup?.busy || entry.historyGroup?.frame || entry.retirement) return;
    if (!entry.storage && !entry._dispatcher) { retire(entry); return; }
    // A sampled generation can have validation/fence observers after its last
    // submitted reader releases its lease. Let those observers finish before
    // destroying storage or aborting the generation's scene dispatcher.
    const task = Promise.all([entry.validation, entry.storage?.whenIdle(), entry._dispatcher?.whenIdle()]).then(() => {
      if (!entry.references) retire(entry);
    }, error => {
      if (entry.alive) { terminal ??= error; entry.error = error; retire(entry); }
    }).finally(() => { retiring.delete(task); entry.retirement = null; });
    entry.retirement = task; retiring.add(task);
  }
  const sameColors = (a, b) => a.textures.length === b.textures.length && a.textures.every((texture, index) =>
    texture === b.textures[index] && a.colorFormats[index] === b.colorFormats[index]);
  const sameShape = (a, b) => a.key === b.key && sameColors(a, b) && a.depthTexture === b.depthTexture && a.depthOwner === b.depthOwner;
  function historyShape(group, shape, base = group.shape) {
    return shape.key === base.key && shape.depthTexture === base.depthTexture && shape.depthOwner === base.depthOwner &&
      shape.textures.length === group.pairs.length && shape.textures.every((texture, index) => group.pairs[index].includes(texture)) &&
      (!group.mipInitialized || [...group.mipProfiles].every(([texture, profile]) => texture.version === profile.sourceVersion));
  }
  function initializeHistory(group) {
    if (group.mipInitialized) return;
    for (const [texture, profile] of group.mipProfiles)
      group.mipProfiles.set(texture, {...profile, sourceVersion: texture.version});
    group.mipInitialized = true;
  }
  function retireHistory(group) { finishAll([...group.entries], retire); }
  function sourceDisposed({entry}, event) {
    if (!entry.alive) {
      if (!entry.sourceTextures) return;
      if (event.target === entry.target) detachSource(entry);
      else if (entry.sourceTextures.memoryMap === info.memoryMap) info.destroyTexture(event.target);
      return;
    }
    // WebGLTextures.setupRenderTarget owns the color handles through the
    // framebuffer. It listens to target disposal, not color Texture.dispose().
    if (entry.webglImages && entry.shape.textures.includes(event?.target)) return;
    // Textures._destroyTexture releases only this image. Invalidate captured
    // uses now, but leave the sibling colors and private depth resident. No
    // GPU allocation belongs in a source dispose listener.
    if (entry.alive && entry.sourceTextures && !entry.busy && !entry.depthReferences && !entry.depthEntry &&
        entry.shape.textures.includes(event?.target)) {
      const index = entry.shape.textures.indexOf(event.target);
      if (entry.sourceTextures.memoryMap === info.memoryMap) info.destroyTexture(event.target);
      entry.sourceTextures.missing = true;
      const keep = entry.storage && (entry.shape.colors.length > 1 || entry.shape.depthAttachment);
      const next = nextGeneration(entry, entry.shape, keep);
      if (keep) (next.resetColors ??= new Set()).add(index);
      return;
    }
    if (event?.target === entry.target) depthInitialized.delete(entry.target);
    // LightProbeGrid replaces its private images on a resolution change.
    // Drop the public residency immediately, retaining the old generation
    // only for accepted draws and their sampled-input leases.
    if (entry.probeTarget && entry.references && event?.target === entry.target && entries.get(entry.target) === entry) {
      detachSource(entry);
      entries.delete(entry.target);
      entry.sourceShape = entry.shape;
      preserved.add(entry);
      return;
    }
    const resize = nativeResizes.get(entry.target);
    const volumeResize = resize?.dynamic && entry.shape.volume && positive(entry.target.depth);
    const matchesSize = resize && (resize.dynamic
      ? targetExtent(entry.target.width) && targetExtent(entry.target.height) &&
        (entry.target.width !== resize.width || entry.target.height !== resize.height || volumeResize && entry.target.depth !== resize.depth)
      : entry.target.width === resize.width && entry.target.height === resize.height);
    if (resize && event?.target === entry.target && (!resize.event || resize.event === event) &&
        matchesSize && (entry.target.depth === resize.depth || volumeResize)) {
      const shape = resize.shape ??= sourceShape(entry.target, entry);
      if ((entry.historyGroup ? shape.textures.every((texture, index) => entry.historyGroup.pairs[index]?.includes(texture)) : sameColors(shape, entry.shape)) && shape.depthTexture === entry.shape.depthTexture &&
          shape.depthFormat === entry.shape.depthFormat &&
          shape.sourceSamples === entry.shape.sourceSamples && (entry.historyGroup || shape.generateMipmaps === entry.shape.generateMipmaps)) {
        resize.event = event;
        forgetSourceTextures(entry);
        // Capture leases can end before submitted GPU validation/fence
        // observers. Keep their generation alive until collect() has awaited
        // both owners, even when no queued consumer still retains a lease.
        // Source texture identities stay unchanged across setSize(). Only
        // this recognized automatic resize can detach a usable generation.
        const group = entry.historyGroup;
        if (group) {
          group.sourceShape = shape;
          if (historyGroups.get(entry.target) === group) historyGroups.delete(entry.target);
          for (const member of group.entries) {
            member.sourceShape = shape; preserved.add(member); historyEntries.delete(member);
            if (entries.get(entry.target) === member) entries.delete(entry.target);
          }
          finishAll(group.entries, collect);
        } else {
          entry.sourceShape = shape; preserved.add(entry);
          if (entries.get(entry.target) === entry) entries.delete(entry.target);
          collect(entry);
        }
        return;
      }
    }
    if (entry.historyGroup) retireHistory(entry.historyGroup); else retire(entry);
  }
  function retainGeneration(entry) {
    assertCurrent(entry); entry.references++;
    if (entry.shape.cube) entry.cubeInitialized = true;
    if (!flipY || entry.shape.textures.length > 1 || entry.shape.webglVolume) entry.mrtInitialized = true;
    if (entry.historyGroup) initializeHistory(entry.historyGroup);
    let held = true;
    return () => {
      if (!held) return;
      held = false; entry.references--; collect(entry);
    };
  }
  function sourceShape(target, entry = entries.get(target)) {
    const sourceSamples = target.samples || 1;
    // CubeCamera disables generation for faces 0-4, then restores it for face 5.
    // Pinned Textures.updateTexture preserves the allocation until a version
    // update. Selection/layout queries alone have not initialized that image.
    const frozenCube = entry?.alive && entry.shape.cube && !entry.shape.webglCube &&
      entry.shape.sourceSamples === sourceSamples && (entry.cubeInitialized || entry.storage);
    // Each cube attachment has its own source version and allocated pyramid.
    // A primary flag change (including CubeCamera's temporary suppression) must
    // not impose the primary mip count on another color or reallocate its chain.
    const cubeMipProfiles = frozenCube ? target.textures.map((texture, index) => {
      const color = entry.shape.colors[index];
      return color?.texture === texture && color.sourceVersion === texture.version
        ? {mipLevelCount: color.mipLevelCount} : null;
    }) : null;
    const group = entry?.historyGroup ?? historyGroups.get(target);
    const capturedMips = !nativePasses.has(target) && (target.textures?.length > 1 || flipY && target.isWebGL3DRenderTarget === true || !flipY &&
      !target.isCubeRenderTarget && !target.isWebGLCubeRenderTarget && !target.isRenderTarget3D &&
      !target.isWebGL3DRenderTarget && target.depth === 1 && !target.texture?.isDataArrayTexture && !target.texture?.isArrayTexture);
    const targetWidth = Math.floor(target.width) || 1, targetHeight = Math.floor(target.height) || 1;
    const frozenMrt = capturedMips && entry?.alive && (entry.mrtInitialized || entry.storage) &&
      entry.shape.width === targetWidth && entry.shape.height === targetHeight &&
      (!entry.shape.volume || entry.shape.layers === target.depth) &&
      entry.shape.sourceSamples === sourceSamples && entry.shape.textures.length === target.textures.length &&
      entry.shape.colors.every((color, index) => color.texture === target.textures[index] &&
        (flipY || color.sourceVersion === color.texture.version));
    const base = group?.sourceShape ?? group?.shape;
    const frozenHistory = group?.mipInitialized && base.width === targetWidth && base.height === targetHeight &&
      (!base.volume || base.layers === target.depth) &&
      base.sourceSamples === sourceSamples && base.textures.length === target.textures.length &&
      target.textures.every(texture => group.mipProfiles.get(texture)?.sourceVersion === texture.version);
    const prior = !flipY && frozenMrt && !group && entry.shape.viewDimension === '2d' &&
      entry.shape.colors.length === 1 && entry.shape.mipLevelCount === 1 ? entry.shape : null;
    const shape = inspectTarget(target, three, null,
      frozenHistory ? base.colors : cubeMipProfiles ?? (frozenMrt ? entry.shape.colors : null), prior);
    // WebGLTextures clamps against its own context's MAX_SAMPLES.
    if (flipY && shape.sourceSamples !== shape.sampleCount)
      fail('UNSUPPORTED', 'WebGL target samples must be zero, one or four');
    if (shape === prior) return shape;
    if (flipY && (shape.textures.length > 1 || shape.webglVolume)) for (const color of shape.colors)
      color.webglSampler ??= captureWebGLTargetSampler(color.texture, color.webglVolume);
    // Native allocation follows the texture version; WebGL MRT allocation
    // follows framebuffer setup. The facade captures per-render generation
    // flags separately so editing a flag cannot replace rendered contents.
    if (capturedMips && !flipY && shape.colors.some(color => color.mipLevelCount > 1))
      includeMipVersions(shape);
    if (nativePasses.has(target)) shape.key = shape.colors.map(color => color.historyKey).join('|');
    return shape;
  }
  function capture(target, {initialize = false, readColorIndex} = {}) {
    live();
    if (readColorIndex !== undefined) {
      const current = entries.get(target);
      if ((!current && knownColorAttachments.has(target.textures[readColorIndex])) ||
          current?.resetColors?.has(readColorIndex))
        fail('STALE', 'Cannot read an attachment whose GPU image was disposed');
    }
    const shape = sourceShape(target);
    // r186's native WebGPU mip utility has no 3D entry point, including when
    // given a legacy target class. WebGL's generateMipmap(TEXTURE_3D) does.
    if (!flipY && shape.volume && shape.colorGenerateMipmaps.some(Boolean))
      fail('UNSUPPORTED', 'Native WebGPU volume targets require authored mip levels');
    if (flipY && shape.colors.some(color => color.integerType !== null))
      fail('UNSUPPORTED', 'Integer targets currently require the native WebGPU renderer surface');
    if (flipY && shape.textures.length > 1) {
      // Pinned WebGL setup allocates MRT framebuffer attachments at level zero;
      // authored framebuffer arrays do not use that path. Generated pyramids
      // are per-color and run at the captured render/copy boundary instead.
      if (shape.colors.some(color => color.authoredMipLevelCount > 0))
        fail('UNSUPPORTED', 'WebGL MRT requires generated mip pyramids, not authored framebuffer arrays');
    }
    if (shape.cube || shape.array || shape.volume) for (const texture of shape.textures) {
      const owner = ownedColorTargets.get(texture);
      if (owner && owner !== target && (owner.textures.includes(texture) ||
          Object.values(nativePasses.get(owner)?._previousTextures ?? {}).includes(texture)))
        fail('SOURCE', 'A color texture cannot belong to two registered render targets');
      ownedColorTargets.set(texture, target);
      ownedColorSources.add(texture.source);
    }
    const device = getDevice();
    if (device && (shape.textures.length > 1 || shape.colorFormats.includes('rg11b10ufloat')))
      gpuTargets.inspectGpuRenderTargetColors(device, shape.colorFormats);
    // Source registration outlives an allocation group: PassNode.setSize()
    // disposes its old attachments before swapping and rendering the next pair.
    if (!historyGroups.has(target) && nativePasses.has(target)) registerNativePass(nativePasses.get(target));
    let group = historyGroups.get(target);
    if (group && !historyShape(group, shape)) {
      // PassNode.setup inherits renderer samples during shader construction,
      // after layout queries may have created allocation-free metadata. Such
      // observations have no queued owner or image to preserve. Accepted uses
      // and allocated histories still invalidate on unrecognized shape changes.
      const cold = !group.storage && !group.busy && !group.frame && [...group.entries].every(entry =>
        !entry.references && !entry._dispatcher && !entry.busy);
      const node = group.node;
      retireHistory(group);
      if (!cold) fail('STALE', 'Pass history attachments changed outside their registered source lifecycle');
      registerNativePass(node); group = historyGroups.get(target);
    }
    if (group) {
      const entry = historyEntry(group, shape); entries.set(target, entry);
      if (initialize) initializeHistory(group);
      return entry;
    }
    let entry = entries.get(target);
    if (entry && !sameShape(entry.shape, shape)) entry = refreshGeneration(entry, shape);
    if (entry && entry.depthEntry && !entry.depthEntry.alive) { retire(entry); entry = null; }
    if (entry) {
      if (initialize && shape.cube) entry.cubeInitialized = true;
      if (initialize && (!flipY || shape.textures.length > 1 || shape.webglVolume)) entry.mrtInitialized = true;
      return entry;
    }
    entry = createEntry(target, shape);
    entry.cubeInitialized = initialize && shape.cube;
    entry.mrtInitialized = initialize && (!flipY || shape.textures.length > 1 || shape.webglVolume);
    entries.set(target, entry);
    return entry;
  }
  function nextGeneration(previous, shape, keepStorage) {
    const {sourceTextures, storage, charged} = previous;
    previous.sourceTextures = null;
    if (keepStorage) { previous.storage = null; previous.charged = 0; }
    try {
      retire(previous);
      const entry = createEntry(previous.target, shape);
      entry.sourceTextures = sourceTextures;
      if (keepStorage) {
        entry.storage = storage; entry.charged = charged;
        entry.validation = previous.validation;
        entry.cubeInitialized = shape.cube; entry.mrtInitialized = true;
        entry.resetColors = previous.resetColors;
      }
      entries.set(entry.target, entry);
      return entry;
    } catch (error) {
      previous.sourceTextures = sourceTextures;
      forgetSourceTextures(previous);
      if (keepStorage) { allocatedBytes -= charged; disposeStorage(storage); }
      throw error;
    }
  }
  function refreshGeneration(previous, shape) {
    const before = previous.shape, storage = previous.storage;
    // A sample edit replaces GPU storage, but does not dispose the source
    // images. Scene hooks must still see the last published versions and Info
    // until Textures.updateRenderTarget would run for the new selection.
    if (previous.sourceTextures && before.sourceSamples !== shape.sourceSamples && sameColors(before, shape) &&
        tracksSourceImages(shape) && ['width', 'height', 'depthFormat', 'depthAttachment', 'depthTexture', 'depthOwner']
          .every(key => before[key] === shape[key])) {
      return nextGeneration(previous, shape, false);
    }
    // Source private depth retains its allocated array extent. Flipping the
    // public flag alone neither recreates it nor reliably clears array mode.
    if (before.cube && !before.webglCube && storage && before.depthArray !== shape.depthArray)
      fail('UNSUPPORTED', 'Changing initialized cube depth layout requires disposing the source target');
    const compatible = !flipY && shape.cube && !shape.webglCube && storage && sameColors(before, shape) &&
      ['width', 'height', 'sourceSamples', 'depthFormat', 'depthAttachment', 'depthTexture', 'depthOwner', 'depthArray', 'depthLayers']
        .every(key => before[key] === shape[key]);
    const changed = compatible ? shape.colors.flatMap((color, index) =>
      color.sourceVersion !== before.colors[index].sourceVersion ? [index] : []) : [];
    if (!flipY && before.cube && !before.webglCube && before.textures.length > 1 && storage &&
        (!compatible || !changed.length))
      fail('UNSUPPORTED', 'Changing initialized cube MRT storage layout requires disposing the source target');
    if (!changed.length) { retire(previous); return null; }
    if (previous.busy) fail('REENTRANT', 'Cannot reinitialize cube colors during a target submission');
    replaceColors(previous, shape, changed);
    return nextGeneration(previous, shape, true);
  }
  function replaceColors(entry, shape, changed) {
    const {shape: before, storage} = entry;
    const physicalColorBytes = color => color.colorBytes + (color.sampleCount === 4 ? color.baseColorBytes * 4 : 0);
    const added = changed.reduce((sum, index) => sum + physicalColorBytes(shape.colors[index]), 0);
    const retiredBytes = changed.reduce((sum, index) => sum + physicalColorBytes(before.colors[index]), 0);
    budget(added);
    // Source updateTexture destroys only the color whose version changed.
    // Replace that resolved color and its per-face MSAA surfaces under the
    // same fence; sibling colors, base depth and initialized mip depth stay live.
    storage.reinitializeColors(changed, shape.colorMipLevelCounts);
    entry.charged += added; allocatedBytes += added;
    // A later update can hand this storage to another generation before the
    // fence resolves. Debit its current holder exactly once, or do nothing if
    // disposal already released the complete charge.
    const holder = () => [...allEntries()].find(candidate => candidate.storage === storage);
    const task = storage.whenIdle(undefined, {submitted: true}).then(() => {
      const current = holder();
      if (current && !current.released) { current.charged -= retiredBytes; allocatedBytes -= retiredBytes; }
    }, error => {
      terminal ??= error;
      const current = holder();
      if (current) { current.error = error; retire(current); }
    }).finally(() => retiring.delete(task));
    retiring.add(task);
  }
  function createEntry(target, shape) {
    const depthEntry = shape.sharedDepth ? capture(shape.depthOwner) : null;
    if (allEntries().size >= maxTargets) fail('BUDGET', 'Render target count exceeds maxTargets');
    const entry = {target, shape, alive: true, released: false, busy: false, charged: 0, storage: null, sample: null,
      references: 0, programLeaseEpoch: 0, sourceShape: null, retirement: null, cubeInitialized: false, resolvePolicies: new Map(),
      cubeMipReady: !shape.webglCube || shape.mipLevelCount === 1 || shape.generateMipmaps || shape.authoredMipLevelCount === shape.mipLevelCount,
      dirty: true, copies: 0, colorSamples: new Map(), retiredSamples: new Set(), depthDirty: true, depthCopies: 0, depthSample: null, error: null, lifetime: new AbortController(), validation: Promise.resolve(), _wanted: new Map(), _dispatcher: null};
    entry.listener = {entry};
    entry.onDispose = sourceDisposed.bind(null, entry.listener);
    target.addEventListener('dispose', entry.onDispose);
    for (const texture of shape.textures) {
      knownColorAttachments.add(texture); texture.addEventListener('dispose', entry.onDispose);
    }
    shape.depthTexture?.addEventListener('dispose', entry.onDispose);
    if (shape.sharedDepth) {
      entry.depthEntry = depthEntry;
      const finish = retainGeneration(depthEntry);
      depthEntry.depthReferences = (depthEntry.depthReferences ?? 0) + 1;
      entry.releaseDepthOwner = () => {
        depthEntry.depthReferences--; finish();
        if (!depthEntry.alive) release(depthEntry);
      };
      entry.onDepthOwnerDispose = () => {
        // Automatic effect/pass resizes preserve accepted older generations.
        // The borrowing color keeps the corresponding older depth generation.
        if (preserved.has(entry.depthEntry)) {
          entry.sourceShape = sourceShape(target, entry); preserved.add(entry);
          if (entries.get(target) === entry) entries.delete(target);
          collect(entry);
        } else retire(entry);
      };
      shape.depthOwner.addEventListener('dispose', entry.onDepthOwnerDispose);
    }
    return entry;
  }
  function historyEntry(group, shape) {
    const slots = Object.freeze(shape.textures.map((texture, index) => group.pairs[index].indexOf(texture)));
    const key = slots.join(',');
    let entry = group.variants.get(key);
    if (entry?.alive) return entry;
    entry = createEntry(group.target, shape);
    entry.historyGroup = group; entry.colorSlots = slots;
    group.variants.set(key, entry); group.entries.add(entry); historyEntries.add(entry);
    return entry;
  }
  function registerNativePass(node) {
    live();
    const target = node.renderTarget, existing = entries.get(target);
    // An already rendered image keeps its initialized mip allocation when a
    // previous-frame image is added later. History versions are tracked by
    // physical source texture, independently of the current attachment order.
    const inspected = sourceShape(target, existing);
    const shape = {...inspected, key: inspected.colors.map(color => color.historyKey).join('|')};
    const names = Object.keys(node._previousTextures ?? {});
    if (!names.length) return;
    if (shape.webglCube || shape.volume && (shape.webglVolume || flipY))
      fail('UNSUPPORTED', 'Native pass histories require ordinary 2D, 2D-array, native cube or native 3D color attachments');
    nativePasses.set(target, node);
    let group = historyGroups.get(target);
    if (group && (!historyShape(group, shape) || group.node !== node)) {
      retireHistory(group); group = null;
    }
    if (!group) {
      if (existing && !(sameColors(existing.shape, shape) && existing.shape.depthTexture === shape.depthTexture &&
          existing.shape.depthOwner === shape.depthOwner && existing.shape.colors.every((color, index) => color.key === shape.colors[index].key))) retire(existing);
      group = {node, target, shape, pairs: shape.textures.map(texture => [texture]), variants: new Map(),
        entries: new Set(), watched: new Set(), storage: null, charged: 0, mipDepthBytes: 0, sourceShape: null, busy: false, frame: null,
        mipProfiles: new Map(shape.colors.map(color => [color.texture, color])),
        mipInitialized: existing?.alive === true && !!(existing.storage || existing.mrtInitialized)};
      group.onDispose = () => retireHistory(group);
      historyGroups.set(target, group);
      if (existing?.alive) {
        if (existing.sample || existing.colorSamples.size || existing.depthSample || existing.depthComparison) fail('UNSUPPORTED', 'Pass histories require native attachment sampling');
        existing.historyGroup = group; existing.colorSlots = Object.freeze(shape.textures.map(() => 0));
        group.entries.add(existing); historyEntries.add(existing); group.variants.set(existing.colorSlots.join(','), existing);
        group.storage = existing.storage; group.charged = existing.charged; existing.charged = 0; existing.storage = null;
        group.mipDepthBytes = Math.max(0, (group.storage?.allocatedBytes ?? 0) - existing.shape.bytes);
      }
    }
    for (const name of names) {
      const current = node._textures[name], previous = node._previousTextures[name], index = shape.textures.indexOf(current);
      if (index < 0 || previous === current || previous?.isDepthTexture)
        fail('SOURCE', 'Pass histories require distinct current and previous color textures');
      const profile = group.mipInitialized && group.mipProfiles.get(previous)?.sourceVersion === previous.version
        ? shape.colors[index] : null;
      const color = inspectThreeRenderTargetColor(target, three, previous, null, profile);
      if (color.historyKey !== shape.colors[index].historyKey)
        fail('SOURCE', 'Current and previous pass color formats must match');
      const pair = group.pairs[index];
      if (pair.length === 1) pair.push(previous);
      else if (!pair.includes(previous) || !pair.includes(current))
        fail('STALE', 'Pass history texture identity changed outside its source swap');
      if (!group.mipInitialized || !group.mipProfiles.has(previous)) group.mipProfiles.set(previous, color);
      for (const texture of pair) {
        if (shape.cube) {
          const owner = ownedColorTargets.get(texture);
          if (owner && owner !== target && (owner.textures.includes(texture) ||
              Object.values(nativePasses.get(owner)?._previousTextures ?? {}).includes(texture)))
            fail('SOURCE', 'A history color texture cannot belong to two registered render targets');
          ownedColorTargets.set(texture, target);
          ownedColorSources.add(texture.source);
        }
        if (!group.watched.has(texture)) {
          knownColorAttachments.add(texture); group.watched.add(texture); texture.addEventListener('dispose', group.onDispose);
        }
      }
    }
    capture(target);
  }
  function assertCurrent(entry) {
    live();
    if (!entry?.alive || entries.get(entry.target) !== entry && !preserved.has(entry) && !historyEntries.has(entry))
      fail('STALE', 'Target was disposed or replaced before its queued use');
    const shape = sourceShape(entry.target, entry);
    if (entry.historyGroup ? !historyShape(entry.historyGroup, shape, entry.historyGroup.sourceShape ?? entry.historyGroup.shape)
      : !sameShape(shape, preserved.has(entry) ? entry.sourceShape : entry.shape))
      fail('STALE', 'Target configuration changed before its queued use');
    if (entry.error) throw entry.error;
    if (entry.storage?.failed) fail('GPU', 'Native target storage failed');
    if (entry.depthEntry) assertCurrent(entry.depthEntry);
    return entry;
  }
  // Native WebGPU caches a render-pass descriptor per target color selection,
  // face/layer and mip. Its resolve flag is read at first beginRender/clear,
  // after scene sorting and before object/node hooks. Allocation or compilation
  // does not initialize that decision. Each history entry already identifies
  // one ordered physical color selection; residency replacement resets its map.
  // The classic WebGL renderer instead always resolves its render() colors.
  function captureResolvePolicy(entry, {mipLevel = 0, face = 0} = {}) {
    assertCurrent(entry); inspectThreeRenderTargetMip(entry.shape, mipLevel, face);
    updateSourceTextures(entry, mipLevel);
    if (flipY || entry.shape.sampleCount === 1) return true;
    const key = `${face}/${mipLevel}`;
    if (!entry.resolvePolicies.has(key)) entry.resolvePolicies.set(key, entry.target.resolveColorBuffer === true);
    return entry.resolvePolicies.get(key);
  }
  // r186 Textures.updateRenderTarget runs after scene hooks and sorting, before
  // object callbacks. The source descriptors belong to this dispose epoch even
  // when the underlying WebGPU allocation outlives it for queued readers.
  function tracksSourceImages(shape) {
    if (shape.cube) return !shape.webglCube && shape.colors.length === 1 &&
      (!shape.depthArray || shape.depthTexture?.isCubeDepthTexture === true) &&
      shape.mipLevelCount === 1 && !shape.authoredMipLevelCount;
    return !shape.volume && !shape.array && shape.colors.every(color => !color.authoredMipLevelCount);
  }
  function includeMipVersions(shape) {
    shape.key = shape.colors.map(color => color.key).join('|') +
      `/mipVersions/${shape.colors.map(color => color.sourceVersion).join(',')}`;
  }
  // r186 Info estimates the public cube or generated mip chain independently
  // of the physical WebGPU layers, level sizes and sample count.
  function sourceColorBytes(shape, color) {
    return shape.cube || color.generateMipmaps ? undefined : color.baseColorBytes;
  }
  // Before the first render each preloaded attachment has an independent
  // source lifetime. Replacing the MRT allocation must not release siblings.
  function preloadImage(texture) {
    if (info.memoryMap.has(texture)) return;
    const release = () => {
      texture.removeEventListener('dispose', release);
      preloads.delete(texture);
      info._releaseTexture(texture, release);
    };
    info._trackTexture(texture, release);
    preloads.set(texture, release);
    texture.addEventListener('dispose', release);
  }
  function updateSourceTextures(entry, mipLevel = 0) {
    if (!info) return;
    const {shape, target, sourceTextures} = entry;
    if (flipY) {
      // WebGLTextures.setupRenderTarget creates one image per color and
      // no texture for an implicit depth renderbuffer. A preload and the
      // first public bind share the target's dispose epoch.
      if (preserved.has(entry) || entry.webglImages?.memoryMap === info.memoryMap) return;
      const depth = shape.depthAttachment && !shape.sharedDepth && shape.depthTexture;
      const count = shape.textures.length + (depth && !shape.cube ? 1 : 0);
      entry.webglImages = {memoryMap: info.memoryMap, count};
      info.memory.textures += count;
      if (depth) {
        depth.image.width = shape.width;
        depth.image.height = shape.height;
        depth.needsUpdate = true;
      }
      return;
    }
    if (sourceTextures?.missing && sourceTextures.memoryMap === info.memoryMap) {
      for (const color of shape.colors)
        if (!info.memoryMap.has(color.texture)) info.createTexture(color.texture, sourceColorBytes(shape, color));
      sourceTextures.missing = false;
    }
    const sameSamples = sourceTextures?.samples === shape.sourceSamples;
    let depthMips = sourceTextures?.depthMips;
    if (sameSamples && !depthMips) return;
    if (preserved.has(entry) || entry.historyGroup || nativePasses.has(target) ||
        !tracksSourceImages(shape)) return;
    const {width, height, colors} = shape;
    // The original owner alone initializes and charges a shared depth image.
    let depth = shape.sharedDepth ? null : depthMips ? depthMips.get(mipLevel) : sourceTextures?.depth ?? shape.depthTexture;
    if (!depth && !shape.sharedDepth && shape.depthAttachment) {
      depth = new three.DepthTexture();
      depth.format = target.stencilBuffer ? three.DepthStencilFormat : three.DepthFormat;
      depth.type = target.stencilBuffer ? three.UnsignedInt248Type : three.UnsignedIntType;
      depth.renderTarget = target;
      if (shape.mipLevelCount > 1) {
        // Textures.updateRenderTarget owns an implicit depth image per level,
        // charges each to Info, and disposes only the active one.
        depthMips ??= new Map();
        depthMips.set(mipLevel, depth);
        Object.assign(depth.image, {width: width >> mipLevel, height: height >> mipLevel, depth: 1});
        if (sourceTextures) info.createTexture(depth);
      }
    }
    if (sourceTextures && depthMips) sourceTextures.depth = depth;
    if (sameSamples) return;
    if (depth) {
      // A CubeDepthTexture uses six GPU layers, but r186 initializes the
      // public image array's own size independently of its six face records.
      depth.isArrayTexture = shape.cube && (target.useArrayDepthTexture === true ||
        target.multiview === true || depth.image.depth > 1);
      if (!sourceTextures) {
        depth.needsUpdate = true;
        if (!depthMips) Object.assign(depth.image, {width, height, depth: depth.isArrayTexture ? shape.layers : 1});
      }
      // The first sample count and every subsequent change invalidate depth.
      depth.needsUpdate = true;
    }
    for (const color of colors) {
      color.texture.needsUpdate = true;
      color.sourceVersion = color.texture.version;
    }
    shape.sourceVersion = colors[0].sourceVersion;
    // Further faces and mip levels use the same image. Accept the version
    // published above without replacing it on the next bind.
    if (shape.cube || colors.some(color => color.mipLevelCount > 1)) {
      const previousKey = shape.key;
      if (shape.cube) shape.key = colors[0].key = `${shape.historyKey}/${shape.sourceVersion}`;
      else includeMipVersions(shape);
      // setSize() may have left earlier renders queued against private storage.
      // Advance only their expected public descriptor for this owned bump.
      for (const prior of preserved) if (prior.target === target && prior.sourceShape.key === previousKey &&
          sameColors(prior.sourceShape, shape) && prior.sourceShape.depthTexture === shape.depthTexture)
        prior.sourceShape = shape;
    }
    if (sourceTextures) { sourceTextures.samples = shape.sourceSamples; return; }
    // Info counts the source images once, independently of MSAA storage.
    const {memoryMap} = info;
    function adopt(texture, size) {
      const release = preloads.get(texture);
      if (release) {
        texture.removeEventListener('dispose', release);
        preloads.delete(texture);
        if (release.memoryMap === memoryMap) return;
      }
      info.createTexture(texture, size);
    }
    if (depth) adopt(depth, depth.isCubeTexture || depthMips ? undefined : width * height * (depth.type === three.UnsignedShortType ? 2 : 4));
    for (const color of colors) adopt(color.texture, sourceColorBytes(shape, color));
    info.memory.renderTargets++;
    entry.sourceTextures = {memoryMap, depth, depthMips, samples: shape.sourceSamples};
  }
  function forgetSourceTextures(entry) {
    if (entry.webglImages) {
      if (entry.webglImages.memoryMap === info.memoryMap) info.memory.textures -= entry.webglImages.count;
      entry.webglImages = null;
    }
    const images = entry.sourceTextures;
    if (!images) return;
    entry.sourceTextures = null;
    const {memory, memoryMap} = info;
    if (images.memoryMap !== memoryMap) return; // Info.dispose already reset it.
    for (const texture of entry.shape.textures) info.destroyTexture(texture);
    if (images.depth) info.destroyTexture(images.depth);
    memory.renderTargets--;
  }
  function budget(bytes, pixels = 0, canvasBytes = 0) {
    // Several inexpensive single-sample canvases can already fit in the
    // original budget. Only apply the pixel bound to additional capacity.
    if (bytes <= maxBytes - allocatedBytes) return;
    if (bytes - canvasBytes > maxBytes - (allocatedBytes - displayBytes) || pixels > 2 * DISPLAY_CANVAS_PIXELS - displayPixels)
      fail('BUDGET', 'Render targets exceed their shared byte budget');
  }
  function retireSamples(entry) {
    // A prepared source program may submit a retained old view after the
    // growth operation. Fence only after those borrowers release it, so that
    // their eventual submissions also precede destruction.
    if (entry.released || entry.programReferences) return;
    for (const sample of entry.retiredSamples) {
      if (sample.retirement) continue;
      let epoch;
      const task = Promise.resolve().then(() => {
        live();
        epoch = entry.programLeaseEpoch;
        return waitForGpuWork(getDevice().queue.onSubmittedWorkDone(), stopped);
      }).then(() => {
        if (entry.programReferences || entry.programLeaseEpoch !== epoch) {
          sample.retirement = null; retireSamples(entry); return;
        }
        if (entry.retiredSamples.delete(sample)) {
          sample.texture.destroy(); entry.charged -= sample.bytes; allocatedBytes -= sample.bytes;
        }
      }, error => { terminal ??= error; entry.error = error; retire(entry); })
        .finally(() => retiring.delete(task));
      sample.retirement = task; retiring.add(task);
    }
  }
  function growColorMipmaps(entry, indices) {
    // WebGL's mutable framebuffer images grow on generateMipmap(), after the
    // accepted render/copy. Native targets retain their source allocation
    // contract. Never allocate from a later live flag during capture().
    if (!flipY || entry.shape.textures.length < 2 && !entry.shape.webglVolume || entry.shape.cube || entry.historyGroup) return;
    const selected = indices.filter(index => entry.shape.colors[index].mipLevelCount < entry.shape.colors[index].maximumMipLevels);
    if (!selected.length) return;
    budget(entry.storage.mipmapGrowthBytes(selected));
    const previous = entry.shape;
    entry.storage.growMipmaps(selected);
    const colors = previous.colors.map((color, index) => {
      if (!selected.includes(index)) return color;
      const mipLevelCount = color.maximumMipLevels;
      let width = color.width, height = color.height, depth = color.layers, colorBytes = color.baseColorBytes;
      const texelBytes = color.baseColorBytes / (width * height * color.layers);
      for (let level = 1; level < mipLevelCount; level++) {
        width = Math.max(1, Math.floor(width / 2)); height = Math.max(1, Math.floor(height / 2));
        if (color.volume) depth = Math.max(1, Math.floor(depth / 2));
        colorBytes += width * height * depth * texelBytes;
      }
      // Ordinary 2D/array/volume color keys end in their allocated level count.
      // Preserve the frozen setup policy, sampler, and source texture identity.
      return {...color, mipLevelCount, colorBytes, bytes: color.bytes + colorBytes - color.colorBytes,
        key: color.key.slice(0, color.key.lastIndexOf('/') + 1) + mipLevelCount};
    });
    const added = colors.reduce((sum, color, index) => sum + color.colorBytes - previous.colors[index].colorBytes, 0);
    entry.shape = {...previous, ...colors[0], colors, bytes: previous.bytes + added,
      colorMipLevelCounts: colors.map(color => color.mipLevelCount), key: colors.map(color => color.key).join('|')};
    for (const index of selected) {
      const sample = index === 0 ? entry : entry.colorSamples.get(index);
      if (!sample?.sample) continue;
      entry.retiredSamples.add({texture: sample.sample, bytes: previous.colors[index].colorBytes, retirement: null});
      sample.sample = sample.view = sample.group = sample.flipSteps = null;
      sample.samplerKey = null; sample.dirty = true;
    }
    retireSamples(entry);
    // The surrounding submitted operation charges the peak storage delta in
    // its finally block. Remove the old color charge when its own fence drains.
    // Other attachments, including MSAA and depth/stencil, never move.
    const retiredBytes = selected.reduce((sum, index) => sum + previous.colors[index].colorBytes, 0);
    const task = entry.storage.whenIdle().then(() => {
      if (!entry.released) { entry.charged -= retiredBytes; allocatedBytes -= retiredBytes; }
    }, error => { terminal ??= error; entry.error = error; retire(entry); })
      .finally(() => retiring.delete(task));
    retiring.add(task);
  }
  function allocationPixels(entry) {
    if (entry.storage || entry.historyGroup || !canvasTargets.has(entry.target)) return 0;
    const shape = entry.shape, pixels = shape.width * shape.height;
    return pixels <= DISPLAY_CANVAS_PIXELS && shape.colors.length === 1 && shape.mipLevelCount === 1 &&
      !shape.cube && !shape.array && !shape.volume && !shape.depthTexture ? pixels : 0;
  }
  function allocationBytes(entry) {
    const group = entry.historyGroup;
    return group ? entry.shape.bytes + group.pairs.reduce((sum, pair, index) => sum +
      (pair.length > 1 ? entry.shape.colors[index].colorBytes +
        (entry.shape.sampleCount === 4 ? entry.shape.colors[index].baseColorBytes * 4 : 0) : 0), 0) + group.mipDepthBytes - group.charged
      : entry.storage ? 0 : entry.shape.bytes;
  }
  function prepareDepthTexture(entry) {
    const {depthTexture, cube, width, height, depthLayers, depthViewDimension} = entry.shape;
    // The pinned Textures owner initializes an attached depth image lazily.
    // Public resize preserves this source identity, but its old layer count
    // must not select array depth again after a shrink to ordinary 2D. Earlier
    // retained effect/shadow generations cannot rewrite the current image.
    if (!depthTexture || cube || entry.shape.sharedDepth || preserved.has(entry)) return;
    depthTexture.isArrayTexture = depthViewDimension === '2d-array';
    Object.assign(depthTexture.image, {width, height, depth: depthLayers});
  }
  function captureDepthSampler(texture) {
    const parameters = Object.freeze({...captureWebGLTargetSampler(texture), compareFunction: texture.compareFunction});
    // Exact WebGLTextures.getTextureCacheKey fields. Even unpack controls with
    // no depth texel payload can select a new GL image after needsUpdate.
    const key = JSON.stringify([texture.wrapS, texture.wrapT, texture.wrapR || 0,
      texture.magFilter, texture.minFilter, texture.anisotropy, texture.internalFormat,
      texture.format, texture.type, texture.generateMipmaps, texture.premultiplyAlpha,
      texture.flipY, texture.unpackAlignment, texture.colorSpace]);
    return {parameters, key, source: texture.source,
      version: texture.version, sourceVersion: texture.source.version};
  }
  function depthSamplerState(entry, texture) {
    const previous = entry.depthSetupSampler;
    if (!previous) return captureDepthSampler(texture).parameters;
    // r186 setTexture2D uploads depth parameters only after needsUpdate. A
    // compare-only update reuses the GL image; clearing compareFunction never
    // issues TEXTURE_COMPARE_MODE=NONE, so the previously installed mode stays.
    if (texture.version === previous.version || texture.version === 0) return previous.parameters;
    const next = captureDepthSampler(texture);
    if (next.key !== previous.key || next.source !== previous.source)
      fail('SAMPLER', 'Changing initialized depth storage parameters requires recreating the source target');
    next.parameters = next.sourceVersion !== previous.sourceVersion
      ? Object.freeze({...previous.parameters, compareFunction: next.parameters.compareFunction ?? previous.parameters.compareFunction})
      : previous.parameters;
    entry.depthSetupSampler = next;
    return next.parameters;
  }
  function ensure(entry, discardColor = false) {
    assertCurrent(entry);
    if (entry.resetColors) {
      replaceColors(entry, entry.shape, [...entry.resetColors]);
      entry.resetColors = null;
    }
    const depthEntry = entry.depthEntry;
    if (depthEntry) {
      // The source does not initialize an owning target through its borrower.
      // Keep this boundary explicit instead of silently changing its image
      // dimensions or allocating a private replacement for the shared depth.
      if (!depthEntry.storage) fail('UNINITIALIZED', 'Initialize the owning target before rendering with its shared depth');
      if (entry.shape.depthAttachment && ['width', 'height', 'sampleCount', 'depthFormat', 'depthLayers'].some(key =>
        entry.shape[key] !== depthEntry.shape[key]))
        fail('DEPTH', 'Shared depth attachment extent, format and samples must match its color target');
    }
    const group = entry.historyGroup;
    const additional = allocationBytes(entry), needed = group ? group.charged + additional : entry.shape.bytes;
    if (entry.storage && entry.session && (!group || group.charged === needed)) return entry;
    const pixels = allocationPixels(entry);
    budget(additional, pixels, pixels ? additional : 0);
    const device = getDevice();
    if (!device) fail('DEVICE', 'Initialize the renderer before acquiring target storage');
    prepareDepthTexture(entry);
    if (flipY && entry.shape.depthTexture && !depthEntry)
      entry.depthSetupSampler ??= captureDepthSampler(entry.shape.depthTexture);
    const {width, height, format, colorFormats, colorMipLevelCounts, depthFormat, sampleCount, generateMipmaps, mipLevelCount, cube, array, volume, layers, depthArray, depthLayers} = entry.shape;
    const capturedMips = colorFormats.length > 1 || flipY && entry.shape.webglVolume || !flipY && !cube && !array && !volume || !!group;
    const mipOptions = capturedMips ? {colorMipLevelCounts, colorGenerateMipmaps: colorFormats.map(() => false)} : {};
    const depthOptions = depthEntry ? entry.shape.depthAttachment
      ? {depthSource: depthEntry.storage} : {depthFormat: null, sampleDepth: false} : {};
    if (group) {
      group.storage ??= gpuTargets.createGpuRenderTarget(device, {width, height, format, colorFormats, depthFormat, sampleCount, maxBytes, generateMipmaps: false, mipLevelCount, ...mipOptions,
        sampleDepth: entry.shape.depthTexture !== null, copyDestination: true, cube, depthArray, ...depthOptions, ...(array ? {arrayLayers: layers} : volume ? {volumeDepth: layers} : {})});
      if (group.charged !== needed)
        group.storage.reserveColorHistory(group.pairs.flatMap((pair, index) => pair.length > 1 ? [index] : []));
      allocatedBytes += needed - group.charged; group.charged = needed;
      entry.storage = group.storage.selectColorSlots(entry.colorSlots);
      initializeHistory(group);
    } else if (!entry.storage) {
      entry.storage = gpuTargets.createGpuRenderTarget(device, {width, height, format, colorFormats, depthFormat, sampleCount,
        transientColor: !flipY && discardColor,
        maxBytes: pixels ? maxBytes + needed : maxBytes, generateMipmaps: cube || capturedMips ? false : generateMipmaps, mipLevelCount, ...mipOptions,
        sampleDepth: entry.shape.depthTexture !== null, copyDestination: true, cube, depthArray, ...depthOptions, ...(array ? {arrayLayers: layers} : volume ? {volumeDepth: layers} : {})});
      if (pixels) {
        displayStorage.set(entry.storage, entry.shape);
        displayBytes += needed; displayPixels += pixels;
      }
      entry.charged += entry.shape.bytes; allocatedBytes += entry.shape.bytes;
    }
    if (!releaseLoss && device.lost?.then)
      releaseLoss = subscribeGpuDeviceLoss(device.lost,
        info => stopOwner(new ThreeRenderTargetError('GPU', info?.message || 'Device lost')), stopOwner);
    // The readback helper consumes this session-shaped object. It copies the
    // original attachment, not the UV-oriented sampling replica.
    entry.session = {device, get width() { return width; }, get height() { return height; },
      get disposed() { return !entry.alive; }, get failed() { return !!entry.error || !!entry.storage?.failed; },
      get diagnostics() { return {target: {format, colorFormats, mipLevelCount: entry.shape.mipLevelCount,
        colorMipLevelCounts: entry.shape.colorMipLevelCounts, cube, array, volume, depth: volume ? layers : 1, layers, depthArray, depthLayers}}; },
      get validation() { assertCurrent(entry); return Promise.all([entry.validation, entry.storage.validation]); },
      withTexture(callback, options) {
        assertCurrent(entry);
        if (cube) fail('UNSUPPORTED', 'Cube target readbacks require an explicit face-aware transfer API');
        return entry.storage.withTexture(callback, options);
      }};
    return entry;
  }
  function checked(entry, operation) {
    const device = getDevice();
    const stop = error => { terminal ??= error; entry.error ??= error; retire(entry); };
    try {
      const {value, checks} = scopedGpuOperation(device, () => operation(device),
        error => fail('GPU', error.message ?? 'Target sampling failed'), {throwOnPop: true});
      entry.validation = waitForGpuWork(Promise.all([entry.validation, ...checks]), stopped).then(() => {});
      entry.validation.catch(stop);
      return value;
    } catch (error) { stop(error); throw error; }
  }
  function colorSampler(entry, texture, samplerState = texture, {native = true} = {}) {
    const device = getDevice();
    const shape = entry.shape.colors[entry.shape.textures.indexOf(texture)];
    if (!shape) fail('STALE', 'Texture no longer belongs to its source target');
    const filterable = !shape.float32 || device.features?.has?.('float32-filterable') === true;
    const descriptor = samplerDescriptor(samplerState, three, shape.mipLevelCount);
    if (shape.integerType !== null) {
      // Pinned integer TextureNodes use textureLoad and have no sampler binding.
      // Preserve authored filter properties; the unused descriptor stays valid
      // for a non-filtering binding without inventing float sampling semantics.
      Object.assign(descriptor, {minFilter: 'nearest', magFilter: 'nearest', mipmapFilter: 'nearest',
        maxAnisotropy: 1, lodMaxClamp: shape.mipLevelCount - 1});
      return {descriptor, sampleType: shape.integerType};
    }
    // Pinned WebGL setup only applies anisotropy with mip-linear minification.
    // Layered targets retain that initialized sampler until recreation, even
    // when their source texture later changes its filtering or needsUpdate.
    if (!native && shape.webglSampler &&
        ![three.NearestMipmapLinearFilter, three.LinearMipmapLinearFilter].includes(samplerState.minFilter))
      descriptor.maxAnisotropy = 1;
    if (native || !flipY) {
      // Native samples see every resident level, including array layers.
      // For a single level, keep the WebGPU default so LOD can still select
      // the min filter. Only the WebGL replica clamps non-mip filters to zero.
      descriptor.lodMaxClamp = shape.mipLevelCount === 1 ? 32 : shape.mipLevelCount - 1;
      if ([three.NearestFilter, three.LinearFilter].includes(samplerState.minFilter)) {
        descriptor.mipmapFilter = 'nearest'; descriptor.maxAnisotropy = 1;
      }
    }
    if (!filterable) {
      if (samplerState.magFilter !== three.NearestFilter ||
          (samplerState.minFilter !== three.NearestFilter && samplerState.minFilter !== three.NearestMipmapNearestFilter))
        fail('SAMPLER', 'Linear float32 color sampling requires the device float32-filterable feature');
      // A non-filtering sampler must use nearest for all three filters, even
      // when the mip filter is inactive because lodMaxClamp is zero.
      descriptor.mipmapFilter = 'nearest'; descriptor.maxAnisotropy = 1;
    }
    return {descriptor, sampleType: filterable ? 'float' : 'unfilterable-float'};
  }
  function sampling(entry, texture) {
    assertCurrent(entry);
    const colorIndex = entry.shape.textures.indexOf(texture), shape = entry.shape.colors[colorIndex];
    if (!shape) fail('STALE', 'Texture no longer belongs to its source target');
    if (shape.integerType !== null)
      fail('UNSUPPORTED', 'Integer target sampling requires native typed texel-load bindings');
    if (shape.cube && !shape.webglCube || shape.array && !shape.webglArray || shape.volume && !shape.webglVolume)
      fail('UNSUPPORTED', 'Native layered target color sampling requires native texture bindings');
    if (shape.webglVolume && shape.authoredMipLevelCount > 0 && shape.mipLevelCount !== 1)
      fail('UNSUPPORTED', 'WebGL volume mip sampling requires source-generated levels, not authored framebuffer arrays');
    if (entry.busy) fail('REENTRANT', 'Cannot sample color during a target submission');
    const device = getDevice();
    if (!device) fail('DEVICE', 'Initialize the renderer before sampling target color');
    // Source setTexture2D/2DArray/3D skip uploads for render-target textures, even
    // after needsUpdate. Their setup sampler survives until target recreation.
    const samplerState = shape.webglSampler ?? texture;
    const {descriptor, sampleType} = colorSampler(entry, texture, samplerState, {native: false});
    if ((shape.webglArray || shape.webglVolume || flipY && entry.shape.textures.length > 1) && shape.mipLevelCount !== shape.maximumMipLevels &&
        ![three.NearestFilter, three.LinearFilter].includes(samplerState.minFilter))
      fail('UNSUPPORTED', 'Mip-filtered WebGL layered or MRT targets require a complete source mip chain');
    if (shape.webglCube && descriptor.lodMaxClamp > 0 && !entry.cubeMipReady)
      fail('UNSUPPORTED', 'Mip-filtered WebGL cubes require a completed source mip generation');
    const samplerKey = JSON.stringify(descriptor);
    ensure(entry);
    // Each attachment owns its orientation replica and dirty bit. A selected
    // transfer refreshes only that image; untouched G-buffer channels stay warm.
    let sample = colorIndex === 0 ? entry : entry.colorSamples.get(colorIndex);
    if (!sample) { sample = {sample: null, dirty: true, copies: 0}; entry.colorSamples.set(colorIndex, sample); }
    entry.busy = true;
    try {
      if (!sample.sample) {
        budget(shape.colorBytes);
        checked(entry, device => {
          const {width, height, format, mipLevelCount, layers, cube, array, volume} = shape;
          const dimension = volume ? '3d' : '2d';
          sample.sample = device.createTexture({label: 'Source target UV sampling image',
            size: {width, height, depthOrArrayLayers: layers}, format, dimension, sampleCount: 1, mipLevelCount,
            usage: 4 | (glRows ? 2 : 16)});
          entry.charged += shape.colorBytes; allocatedBytes += shape.colorBytes;
          sample.view = sample.sample.createView(cube ? {dimension: 'cube'} : array ? {dimension: '2d-array'} : volume ? {dimension} : {});
          if (glRows) return;
          const pipelineKey = `${format}/${dimension}`;
          let pipeline = pipelines.get(pipelineKey);
          if (!pipeline) {
            const module = device.createShaderModule({label: 'Source target UV orientation',
              code: (volume ? VOLUME_FLIP_WGSL : FLIP_WGSL)(flipSampleRows)});
            // textureLoad does not need filtering, but an automatic layout would
            // still infer sampleType:float and reject a feature-free float32 view.
            const layout = shape.float32 ? device.createPipelineLayout({bindGroupLayouts: [device.createBindGroupLayout({entries: [
              {binding: 0, visibility: 2, texture: {sampleType: 'unfilterable-float', viewDimension: dimension, multisampled: false}},
            ]})]}) : 'auto';
            pipeline = device.createRenderPipeline({label: 'Source target UV orientation', layout,
              vertex: {module, entryPoint: 'vs'}, fragment: {module, entryPoint: 'fs', targets: [{format}]},
              primitive: {topology: 'triangle-list'}});
            pipelines.set(pipelineKey, pipeline);
          }
          sample.pipeline = pipeline;
          entry.storage.withTexture(source => {
            sample.flipSteps = [];
            for (let level = 0; level < mipLevelCount; level++) for (let face = 0;
              face < (volume ? Math.max(1, Math.floor(layers / 2 ** level)) : layers); face++) {
              const settings = {baseMipLevel: level, mipLevelCount: 1,
                ...(cube || array ? {dimension: '2d', baseArrayLayer: face, arrayLayerCount: 1} : volume ? {dimension} : {})};
              const view = sample.sample.createView(settings);
              const group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0),
                entries: [{binding: 0, resource: source.createView(settings)}]});
              sample.flipSteps.push({view, group, ...(volume ? {depthSlice: face} : {})});
            }
            sample.group = sample.flipSteps[0].group;
          }, {colorIndex});
        });
      }
      if (sample.samplerKey !== samplerKey) {
        sample.sampler = checked(entry, device => device.createSampler(descriptor));
        sample.samplerKey = samplerKey;
      }
      if (sample.dirty) {
        checked(entry, device => entry.storage.withTexture(source => {
          assertCurrent(entry);
          const encoder = device.createCommandEncoder({label: 'Source target UV orientation'});
          if (glRows) {
            // Resolved texels already have the source orientation. Preserve
            // their bits in the owned snapshot before the attachment loan ends.
            let {width, height, layers} = shape;
            for (let mipLevel = 0; mipLevel < shape.mipLevelCount; mipLevel++) {
              encoder.copyTextureToTexture({texture: source, mipLevel}, {texture: sample.sample, mipLevel}, [width, height, layers]);
              width = Math.max(1, width >> 1); height = Math.max(1, height >> 1);
              if (shape.volume) layers = Math.max(1, layers >> 1);
            }
          } else for (const {view, group, depthSlice} of sample.flipSteps) {
            const pass = encoder.beginRenderPass({colorAttachments: [{view, ...(depthSlice !== undefined ? {depthSlice} : {}),
              loadOp: 'clear', storeOp: 'store', clearValue: {r: 0, g: 0, b: 0, a: 0}}]});
            pass.setPipeline(sample.pipeline); pass.setBindGroup(0, group);
            if (depthSlice === undefined) pass.draw(3); else pass.draw(3, 1, 0, depthSlice);
            pass.end();
          }
          assertCurrent(entry);
          device.queue.submit([encoder.finish()]);
        }, {colorIndex}));
        sample.dirty = false; sample.copies++;
      }
      assertCurrent(entry);
      return {view: sample.view, sampler: sample.sampler, sampleType, viewDimension: shape.viewDimension,
        version: texture.version, sourceVersion: texture.source.version};
    } finally { entry.busy = false; if (!entry.alive) release(entry); }
  }
  function depthSampling(entry, texture) {
    assertCurrent(entry);
    if (entry.shape.cube || entry.shape.depthArray) fail('UNSUPPORTED', 'Cube and array depth sampling requires native texture bindings');
    if (entry.shape.sampleCount !== 1)
      fail('UNSUPPORTED', 'Multisampled depth requires a native per-sample binding, not the WebGL float replica');
    const samplerState = depthSamplerState(entry, texture);
    if (samplerState.compareFunction != null) return comparisonDepthSampling(entry, texture, samplerState);
    if (entry.busy) fail('REENTRANT', 'Cannot sample depth during a target submission');
    const device = getDevice();
    if (!device) fail('DEVICE', 'Initialize the renderer before sampling target depth');
    const filterable = device.features?.has?.('float32-filterable') === true;
    if (!filterable && (samplerState.minFilter !== three.NearestFilter || samplerState.magFilter !== three.NearestFilter))
      fail('SAMPLER', 'Linear depth sampling requires the device float32-filterable feature');
    const descriptor = {...samplerDescriptor(samplerState, three, 1), mipmapFilter: 'nearest', maxAnisotropy: 1};
    const samplerKey = JSON.stringify(descriptor);
    ensure(entry);
    // Retirement may be requested by a throwing/reentrant host boundary. Do not
    // release storage until the native withDepthTexture borrow has unwound.
    entry.busy = true;
    try {
      if (!entry.depthSample) {
        budget(entry.shape.depthSampleBytes);
        checked(entry, device => {
          const {width, height} = entry.shape;
          entry.depthSample = device.createTexture({label: 'Source target depth UV sampling image',
            size: {width, height, depthOrArrayLayers: 1}, format: 'r32float', dimension: '2d',
            sampleCount: 1, mipLevelCount: 1, usage: 4 | 16});
          entry.charged += entry.shape.depthSampleBytes; allocatedBytes += entry.shape.depthSampleBytes;
          entry.depthView = entry.depthSample.createView();
          let pipeline = pipelines.get('depth-to-r32float');
          if (!pipeline) {
            const module = device.createShaderModule({label: 'Source target depth UV orientation', code: DEPTH_FLIP_WGSL(flipSampleRows)});
            pipeline = device.createRenderPipeline({label: 'Source target depth UV orientation', layout: 'auto',
              vertex: {module, entryPoint: 'vs'}, fragment: {module, entryPoint: 'fs', targets: [{format: 'r32float'}]},
              primitive: {topology: 'triangle-list'}});
            pipelines.set('depth-to-r32float', pipeline);
          }
          entry.depthPipeline = pipeline;
          entry.storage.withDepthTexture(source => {
            entry.depthGroup = device.createBindGroup({layout: pipeline.getBindGroupLayout(0),
              entries: [{binding: 0, resource: source.createView({aspect: 'depth-only'})}]});
          });
        });
      }
      if (entry.depthSamplerKey !== samplerKey) {
        entry.depthSampler = checked(entry, device => device.createSampler(descriptor));
        entry.depthSamplerKey = samplerKey;
      }
      if (entry.depthDirty) {
        checked(entry, device => entry.storage.withDepthTexture(() => {
          assertCurrent(entry);
          const encoder = device.createCommandEncoder({label: 'Source target depth UV orientation'});
          const pass = encoder.beginRenderPass({colorAttachments: [{view: entry.depthView,
            loadOp: 'clear', storeOp: 'store', clearValue: {r: 0, g: 0, b: 0, a: 0}}]});
          pass.setPipeline(entry.depthPipeline); pass.setBindGroup(0, entry.depthGroup); pass.draw(3); pass.end();
          assertCurrent(entry);
          device.queue.submit([encoder.finish()]);
        }));
        entry.depthDirty = false; entry.depthCopies++;
      }
      assertCurrent(entry);
      return {view: entry.depthView, sampler: entry.depthSampler,
        sampleType: filterable ? 'float' : 'unfilterable-float', viewDimension: '2d',
        version: texture.version, sourceVersion: texture.source.version};
    } finally { entry.busy = false; if (!entry.alive) release(entry); }
  }
  // Public target attachments keep top-down rows. Comparison shaders need the
  // same source UV orientation as ordinary sampler2D reads, but an R32F color
  // replica cannot be bound as texture_depth_2d. Preserve the loaded depth in
  // depth32float instead; comparison filtering needs no float32-filterable
  // feature. Each replica has independent dirtiness and survives sampler edits.
  function comparisonDepthSampling(entry, texture, samplerState) {
    if (entry.busy) fail('REENTRANT', 'Cannot sample depth during a target submission');
    const descriptor = {...samplerDescriptor(samplerState, three, 1), mipmapFilter: 'nearest', maxAnisotropy: 1,
      compare: depthComparison(samplerState, three)};
    const samplerKey = JSON.stringify(descriptor);
    ensure(entry);
    entry.busy = true;
    try {
      let sample = entry.depthComparison;
      if (!sample) {
        budget(entry.shape.depthSampleBytes);
        sample = entry.depthComparison = {sample: null, dirty: true, copies: 0};
        checked(entry, device => {
          sample.sample = device.createTexture({label: 'Source target comparison depth UV sampling image',
            size: {width: entry.shape.width, height: entry.shape.height, depthOrArrayLayers: 1},
            format: 'depth32float', dimension: '2d', sampleCount: 1, mipLevelCount: 1, usage: 4 | 16});
          entry.charged += entry.shape.depthSampleBytes; allocatedBytes += entry.shape.depthSampleBytes;
          sample.view = sample.sample.createView({aspect: 'depth-only'});
          let pipeline = pipelines.get('depth-to-comparison');
          if (!pipeline) {
            const module = device.createShaderModule({label: 'Source target comparison depth UV orientation',
              code: DEPTH_FLIP_WGSL(flipSampleRows, true)});
            pipeline = device.createRenderPipeline({label: 'Source target comparison depth UV orientation', layout: 'auto',
              vertex: {module, entryPoint: 'vs'}, fragment: {module, entryPoint: 'fs', targets: []},
              primitive: {topology: 'triangle-list'},
              depthStencil: {format: 'depth32float', depthCompare: 'always', depthWriteEnabled: true}});
            pipelines.set('depth-to-comparison', pipeline);
          }
          sample.pipeline = pipeline;
          entry.storage.withDepthTexture(source => {
            sample.group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0),
              entries: [{binding: 0, resource: source.createView({aspect: 'depth-only'})}]});
          });
        });
      }
      if (sample.samplerKey !== samplerKey) {
        sample.sampler = checked(entry, device => device.createSampler(descriptor));
        sample.samplerKey = samplerKey;
      }
      if (sample.dirty) {
        checked(entry, device => entry.storage.withDepthTexture(() => {
          assertCurrent(entry);
          const encoder = device.createCommandEncoder({label: 'Source target comparison depth UV orientation'});
          const pass = encoder.beginRenderPass({colorAttachments: [], depthStencilAttachment: {
            view: sample.view, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store'}});
          pass.setPipeline(sample.pipeline); pass.setBindGroup(0, sample.group); pass.draw(3); pass.end();
          assertCurrent(entry); device.queue.submit([encoder.finish()]);
        }));
        sample.dirty = false; sample.copies++;
      }
      assertCurrent(entry);
      return {view: sample.view, sampler: sample.sampler, samplerDescriptor: Object.freeze(descriptor),
        depthReferenceClamp: !entry.shape.depthFormat.startsWith('depth32float'),
        sampleType: 'depth', viewDimension: '2d', version: texture.version, sourceVersion: texture.source.version};
    } finally { entry.busy = false; if (!entry.alive) release(entry); }
  }
  // r186 assigns renderTarget on DepthTexture without setting the color-only
  // isRenderTargetTexture flag. Never mutate source texture flags to route it.
  const textureTarget = texture => (texture?.isRenderTargetTexture === true || texture?.isDepthTexture === true)
    ? texture.renderTarget ?? ownedColorTargets.get(texture) ?? null : null;
  const targetTexture = texture => textureTarget(texture) !== null;
  // The existing scene bridge accepts a Map of externally owned bindings. Its
  // Ordinary has/get calls resolve current generations. Captured fullscreen
  // passes may instead select their retained generation across a trusted resize;
  // changed physical views use the bridge's existing preparation boundary.
  function bindingsFor(destination = null, retained = new Map(), capturedEntry = null) {
    if (!(retained instanceof Map)) fail('OPTIONS', 'Expected a Map of borrowed texture bindings');
    if (capturedEntry !== null && typeof capturedEntry !== 'function') fail('OPTIONS', 'Expected a captured target selector');
    return new class extends Map {
      has(texture) { return targetTexture(texture) || retained.has(texture); }
      get(texture) {
        if (!targetTexture(texture)) return retained.get(texture);
        const target = textureTarget(texture);
        if (destination && (destination.textures.includes(texture) ||
            (destination.depthBuffer || destination.stencilBuffer) && destination.depthTexture === texture))
          fail('FEEDBACK', 'A render pass cannot sample an attached color or depth image');
        const entry = capturedEntry?.(texture) ?? capture(target);
        if (entry.target !== target) fail('SOURCE', 'Captured texture generation belongs to another target');
        const depth = entry.shape.depthTexture === texture;
        if (!depth && !entry.shape.textures.includes(texture)) fail('STALE', 'Texture no longer belongs to its source target');
        const binding = depth ? depthSampling(entry, texture) : sampling(entry, texture);
        const image = depth ? null : (entry.shape.texture === texture ? entry :
          entry.colorSamples.get(entry.shape.textures.indexOf(texture)))?.sample;
        // Asynchronous source program preparation (PMREM) may hold this view
        // across pipeline compilation. The ordinary draw path stays synchronous;
        // the generator explicitly acquires/releases this existing generation.
        return {...binding, retain: () => {
          if (image && image !== (entry.shape.texture === texture ? entry :
              entry.colorSamples.get(entry.shape.textures.indexOf(texture)))?.sample &&
              ![...entry.retiredSamples].some(sample => sample.texture === image))
            fail('STALE', 'The sampled color image was retired before its program retained it');
          const finish = retainGeneration(entry);
          entry.programLeaseEpoch++;
          entry.programReferences = (entry.programReferences ?? 0) + 1;
          let held = true;
          return () => {
            if (!held) return;
            held = false; entry.programReferences--; finish();
            if (!entry.alive) release(entry);
            else retireSamples(entry);
          };
        }, validate: () => assertCurrent(entry)};
      }
    }();
  }
  function dirtyColor(entry, colorIndex) {
    if (colorIndex === 0) entry.dirty = true;
    else { const sample = entry.colorSamples.get(colorIndex); if (sample) sample.dirty = true; }
  }
  function dirtyDepth(entry) {
    entry.depthDirty = true;
    if (entry.depthComparison) entry.depthComparison.dirty = true;
  }
  function copyTarget(source, destination, options, {depth = false, generateMipmaps = null, submission}) {
    assertCurrent(source); assertCurrent(destination);
    if (generateMipmaps !== null && typeof generateMipmaps !== 'boolean')
      fail('MIP', 'Color copy generation must be a captured boolean');
    if (depth) { source = source.depthEntry ?? source; destination = destination.depthEntry ?? destination; }
    const group = source.historyGroup && source.historyGroup === destination.historyGroup ? source.historyGroup : null;
    const sameOwner = source === destination || group !== null;
    if (source.busy || destination.busy || group?.busy || group?.frame)
      fail('REENTRANT', 'Cannot copy during a target submission');
    // Source-shaped copies capture the live generation flag independently of
    // the initialized allocation. Raw transfer calls keep its authored policy.
    const destinationShape = generateMipmaps === null ? destination.shape : {...destination.shape,
      colorGenerateMipmaps: destination.shape.colorGenerateMipmaps.map((value, index) =>
        index === (options.colorIndex ?? 0) ? generateMipmaps : value)};
    const plan = depth
      ? inspectGpuDepthCopy({...source.shape, sampleDepth: source.shape.depthTexture !== null}, destinationShape, options)
      : inspectGpuTargetCopy(source.shape, destinationShape, options);
    if (depth && sameOwner && plan.sourceFace === plan.face)
      fail('FEEDBACK', 'Depth copies cannot read and write the same depth subresource');
    if (!depth && sameOwner && source.shape.textures[plan.sourceColorIndex] === destination.shape.textures[plan.colorIndex] &&
        gpuTargetCopyOverlaps(source.shape, plan))
      fail('FEEDBACK', 'Copies cannot read and write overlapping color subresources');
    if (plan.empty) return false;
    const sourcePixels = allocationPixels(source), destinationPixels = sameOwner ? 0 : allocationPixels(destination);
    const sourceBytes = allocationBytes(source), destinationBytes = sameOwner ? 0 : allocationBytes(destination);
    budget(sourceBytes + destinationBytes, sourcePixels + destinationPixels,
      (sourcePixels ? sourceBytes : 0) + (destinationPixels ? destinationBytes : 0));
    ensure(source); ensure(destination);
    source.busy = destination.busy = true;
    if (group) group.busy = true;
    if (depth) { dirtyDepth(destination); if (destination.depthEntry) dirtyDepth(destination.depthEntry); }
    else dirtyColor(destination, plan.colorIndex);
    const allocatedBefore = destination.storage.allocatedBytes;
    try {
      const result = depth ? destination.storage.copyDepthFrom(source.storage, options, submission)
        : destination.storage.copyFrom(source.storage, options);
      if (!depth && generateMipmaps && plan.destinationMipLevel === 0) {
        growColorMipmaps(destination, [plan.colorIndex]);
        destination.storage.generateMipmaps([plan.colorIndex]);
      }
      assertCurrent(source); assertCurrent(destination); return result;
    } finally {
      const delta = destination.storage.allocatedBytes - allocatedBefore;
      if (destination.historyGroup) destination.historyGroup.charged += delta; else destination.charged += delta;
      allocatedBytes += delta;
      source.busy = destination.busy = false;
      if (group) group.busy = false;
      finishAll(group?.entries ?? new Set([source, destination]), endBorrow);
    }
  }
  function withNativeResize(target, width, height, run) {
    live();
    if (typeof run !== 'function' || ![width, height].every(value => Number.isSafeInteger(value) && value >= 0))
      fail('OPTIONS', 'Expected a nonnegative source target resize and synchronous callback');
    if (!target || target.width === width && target.height === height) return run();
    if (nativeResizes.has(target)) fail('REENTRANT', 'Cannot reenter a source target resize');
    inspectThreeRenderTarget(target, three);
    nativeResizes.set(target, {width, height, depth: target.depth, event: null, shape: null});
    try { return run(); } finally { nativeResizes.delete(target); }
  }
  function withNativeEffectTargets(targets, run) {
    live();
    if (!Array.isArray(targets) || !targets.length || targets.length > 64 || typeof run !== 'function')
      fail('OPTIONS', 'Expected a finite native effect target set and synchronous callback');
    // This scope observes source resizing; it is not an allocation or a use of
    // every declared target. SSR, for example, constructs a 1x1 placeholder with
    // five authored mips, then sets the actual extent in updateBefore(). Cold
    // targets must reach the normal capture/admission boundary at their first
    // real use. Existing generations still require complete admission before
    // an actual size change can preserve their attachments and formats.
    const scopes = [...new Set(targets)].map(target => {
      if (!(target instanceof three.RenderTarget)) fail('SOURCE', 'Expected a source RenderTarget');
      if (target.isWebGLCubeRenderTarget || target.isWebGL3DRenderTarget ||
          flipY && (target.isRenderTarget3D || target.texture?.isData3DTexture))
        fail('UNSUPPORTED', 'Native effect resize scopes require ordinary 2D, 2D-array, native cube or native 3D targets');
      if (entries.has(target)) inspectThreeRenderTarget(target, three);
      if (nativeResizes.has(target)) fail('REENTRANT', 'Cannot reenter a source target resize');
      const scope = {width: target.width, height: target.height, depth: target.depth,
        dynamic: true, event: null, shape: null};
      // A cold target can resize before its first owner entry exists. Observe
      // that event too, so a later explicit disposal cannot impersonate it.
      scope.onDispose = event => { scope.event ??= event; };
      return [target, scope];
    });
    const installed = [];
    try {
      for (const [target, scope] of scopes) {
        nativeResizes.set(target, scope); installed.push([target, scope]);
        target.addEventListener('dispose', scope.onDispose);
      }
      const result = run();
      if (result && typeof result.then === 'function') fail('ASYNC_USE', 'Native effect target scopes require a synchronous update');
      return result;
    } finally {
      for (const [target, scope] of installed) {
        target.removeEventListener('dispose', scope.onDispose); nativeResizes.delete(target);
      }
    }
  }
  return {
    capture, ensure, assertCurrent, bindingsFor, retainGeneration, registerNativePass, captureResolvePolicy, updateSourceTextures,
    replacesPreservedTarget(entry) {
      for (const previous of preserved) if (previous.target === entry.target && previous !== entry) return true;
      return false;
    },
    registerCanvasTarget(target) {
      if (!flipY && requestedBytes === undefined) canvasTargets.add(target);
    },
    markDepthInitialized(entry) {
      assertCurrent(entry);
      // Source depth initialization belongs to the target's dispose epoch,
      // independent of attachment replacements, queued draws and array layers.
      const first = !depthInitialized.has(entry.target);
      depthInitialized.add(entry.target);
      return first;
    },
    // Raw transfers need ownership without admitting a sampled/filtering use.
    // This also resolves constructors that leave the public owner pointer null.
    getTextureTarget(texture) { live(); return textureTarget(texture); },
    // Texture.copy retains renderTarget even when the copy is an independent
    // GPU image. Actual attachments and registered pass histories keep their
    // target generations; a detached copy must own separate sampled storage.
    // Cube constructors leave renderTarget null, including on their clones.
    // Only a registered attachment's Source proves such an alias is detached;
    // a cold, unregistered cube still requires its target to be selected first.
    // Once recognized, its private allocation survives an unrequested Source
    // replacement. Exact registered attachments always keep target ownership.
    isDetachedColorTexture(texture) {
      live();
      if (texture?.isRenderTargetTexture !== true || texture.isDepthTexture || texture.isStorageTexture) return false;
      // A replaced attachment retains its target's lifetime. A clone with the same
      // public renderTarget pointer owns an independent image.
      if (knownColorAttachments.has(texture)) return false;
      const target = textureTarget(texture);
      if (target && (target.textures?.includes(texture) || Object.values(nativePasses.get(target)?._previousTextures ?? {}).includes(texture))) {
        knownColorAttachments.add(texture); return false;
      }
      const detached = target !== null || detachedColorTextures.has(texture) || ownedColorSources.has(texture.source);
      if (detached) detachedColorTextures.add(texture);
      return detached;
    },
    // Retained shadow/pass updates and declared private effect targets enter
    // these scopes.
    // Public setSize()/dispose() outside the synchronous operation still
    // invalidate pending requests and readers, including older generations.
    withNativeShadowResize: withNativeResize,
    withNativePassResize: withNativeResize,
    withNativeEffectTargets,
    // Building a shader requires a binding layout, not a usable allocation.
    // Source effects can describe an authored mip chain on a 1x1 placeholder
    // and select its actual size only in updateBefore(). For cold ordinary 2D
    // colors, inspect the base layout without capturing a generation or freezing
    // that placeholder's mip count. Actual capture below validates every level.
    // Keep established depth/layer/history initialization on its existing path.
    describeNativeTexture(texture, {comparison = false} = {}) {
      live();
      const target = textureTarget(texture);
      if (!target || flipY || entries.has(target) || nativePasses.has(target) || texture.isDepthTexture ||
          target.isCubeRenderTarget || target.isWebGLCubeRenderTarget || target.isRenderTarget3D ||
          target.isWebGL3DRenderTarget || target.isWebGLArrayRenderTarget || target.depth !== 1 ||
          texture.isDataArrayTexture || texture.isArrayTexture || texture.isData3DTexture)
        return this.captureNativeTexture(texture, {comparison});
      const shape = inspectThreeRenderTarget(target, three, {colorMipProfiles:
        Array.isArray(target.textures) ? target.textures.map(() => ({mipLevelCount: 1})) : null});
      const device = getDevice();
      if (!device) fail('DEVICE', 'Initialize the renderer before describing native target inputs');
      if (shape.textures.length > 1 || shape.colorFormats.includes('rg11b10ufloat'))
        gpuTargets.inspectGpuRenderTargetColors(device, shape.colorFormats);
      if (comparison) fail('SAMPLER', 'Comparison sampling requires a source depth texture with compareFunction');
      const {descriptor, sampleType} = colorSampler({shape}, texture), samples = shape.sampleCount;
      return Object.freeze({device, sampler: Object.freeze(descriptor), sampleType, viewDimension: shape.viewDimension,
        sampleData: Object.freeze({samples, primarySamples: 1, isMSAA: samples > 1})});
    },
    // Native WGSL uses the attachment's top-left coordinates, not the WebGL
    // bridge's UV-flipped sampling replica. Capture only generation and sampler
    // metadata; GPU contents are observed at the consumer's FIFO submission.
    captureNativeTexture(texture, {comparison = false, sampled = true} = {}) {
      live();
      if (!targetTexture(texture)) {
        if (texture?.isCubeTexture === true && texture.isRenderTargetTexture === true)
          fail('SOURCE', 'Select or render the CubeRenderTarget before sampling its color texture');
        fail('SOURCE', 'Expected a target-owned color or depth texture for native sampling');
      }
      let entry = capture(textureTarget(texture));
      const group = entry.historyGroup, device = getDevice();
      if (group && !texture.isDepthTexture && !entry.shape.textures.includes(texture)) {
        const index = group.pairs.findIndex(pair => pair.includes(texture));
        if (index < 0) fail('STALE', 'Texture is not a registered previous pass color');
        const colors = entry.shape.colors.slice(), textures = entry.shape.textures.slice();
        colors[index] = inspectThreeRenderTargetColor(entry.target, three, texture, null,
          group.mipInitialized ? entry.shape.colors[index] : null); textures[index] = texture;
        entry = historyEntry(group, {...entry.shape, ...colors[0], colors, textures,
          colorFormats: colors.map(color => color.format), bytes: entry.shape.bytes, key: entry.shape.key});
      }
      const depth = texture.isDepthTexture === true, colorIndex = depth ? -1 : entry.shape.textures.indexOf(texture);
      if (depth ? entry.shape.depthTexture !== texture : colorIndex < 0)
        fail('STALE', 'Texture no longer belongs to its source target');
      if (!device) fail('DEVICE', 'Initialize the renderer before capturing native target inputs');
      if (comparison && (!depth || texture.compareFunction == null))
        fail('SAMPLER', 'Comparison sampling requires a source depth texture with compareFunction');
      if (comparison && entry.shape.sampleCount !== 1)
        fail('SAMPLER', 'Multisampled depth supports native texel loads, not comparison sampling');
      // Native depth formats are depth bindings, not the WebGL bridge's R32F
      // replica. r186 forces ordinary depth samplers to nearest even when the
      // texture requests linear filtering. Comparison uses the source filters
      // and compare function; one depth view may have both kinds of consumers.
      // Raw copies use the same history-slot resolution without imposing a
      // sampler or optional float32-filterable requirement on copied pixels.
      const {descriptor, sampleType} = !sampled ? {descriptor: null, sampleType: null} : depth
        ? {descriptor: {...samplerDescriptor(texture, three, 1), mipmapFilter: 'nearest', maxAnisotropy: 1,
          ...(comparison ? {compare: depthComparison(texture, three)} : {magFilter: 'nearest', minFilter: 'nearest'})}, sampleType: 'depth'}
        : colorSampler(entry, texture);
      const samples = entry.shape.sampleCount;
      if (depth) prepareDepthTexture(entry);
      return Object.freeze({entry, texture, device, depth, colorIndex, sampler: descriptor === null ? null : Object.freeze(descriptor), sampleType, viewDimension: depth ? entry.shape.depthViewDimension : entry.shape.viewDimension,
        // r186 resolves color into its primary image. Depth retains every
        // sample and the source builder selects its own textureLoad index.
        sampleData: Object.freeze({samples, primarySamples: depth ? samples : 1, isMSAA: !depth && samples > 1})});
    },
    validateNativeTextures(sources) {
      live();
      let bytes = 0, pixels = 0, canvasBytes = 0; const seen = new Set();
      for (const source of sources) {
        const {entry, texture, device} = source;
        assertCurrent(entry);
        if ((source.depth ? entry.shape.depthTexture : entry.shape.textures[source.colorIndex]) !== texture)
          fail('STALE', 'Native texture no longer belongs to its captured target');
        if (device !== getDevice() || entry.session && entry.session.device !== device)
          fail('DEVICE', 'Captured native target belongs to another GPUDevice');
        if ((entry.shape.cube || entry.shape.array || entry.shape.depthArray && entry.shape.depthFormat !== null) &&
            (!Number.isSafeInteger(device.limits?.maxTextureArrayLayers) || device.limits.maxTextureArrayLayers < entry.shape.layers))
          fail('DEVICE', 'Target layers exceed the device texture array limit');
        if (entry.shape.volume && (!Number.isSafeInteger(device.limits?.maxTextureDimension3D) ||
            Math.max(entry.shape.width, entry.shape.height, entry.shape.layers) > device.limits.maxTextureDimension3D))
          fail('DEVICE', 'Volume dimensions exceed the device 3D texture limit');
        if (entry.shape.volume && entry.shape.depthFormat !== null &&
            (!Number.isSafeInteger(device.limits?.maxTextureDimension2D) ||
              Math.max(entry.shape.width, entry.shape.height) > device.limits.maxTextureDimension2D))
          fail('DEVICE', 'Volume depth attachments exceed the device 2D texture limit');
        const group = entry.historyGroup;
        // Distinct preserved generations may read the same public depth texture concurrently.
        if (source.depth && [...allEntries()].some(active => (active.busy && !active.nativeReads || active.historyGroup?.frame) &&
            active.shape.depthAttachment && active.shape.depthTexture === texture))
          fail('FEEDBACK', 'A pass cannot sample a shared depth image attached for writing');
        if (group?.frame) {
          if (source.depth && group.frame.depthAttachment || group.frame.writes.has(texture)) fail('FEEDBACK', 'A pass cannot sample its active color or depth attachments');
        } else if (entry.busy || group?.busy) fail('REENTRANT', 'Cannot sample a target during its submission');
        const owner = group ?? entry;
        if (!seen.has(owner)) {
          const pending = allocationPixels(entry), additional = allocationBytes(entry);
          pixels += pending; bytes += additional;
          if (pending) canvasBytes += additional;
        }
        seen.add(owner);
      }
      budget(bytes, pixels, canvasBytes);
    },
    withFramebufferTexture(entry, callback, {depth = false, mipLevel = 0} = {}) {
      assertCurrent(entry);
      if (depth) {
        if (typeof callback !== 'function') fail('CALLBACK', 'Expected a synchronous depth-copy callback');
        if (!entry.shape.depthAttachment || entry.shape.cube || entry.shape.array || entry.shape.volume)
          fail('DEPTH', 'Framebuffer depth copies require an ordinary 2D depth attachment');
        ensure(entry);
        const group = entry.historyGroup;
        if (entry.busy || group?.busy || group?.frame) fail('REENTRANT', 'Cannot reenter a framebuffer depth borrow');
        budget(entry.storage.frameAllocationBytes(mipLevel, 0));
        const allocatedBefore = entry.storage.allocatedBytes;
        entry.busy = true; if (group) group.busy = true;
        try {
          return entry.storage.withFramebufferDepthTexture(native => {
            const result = callback(native); assertCurrent(entry); return result;
          }, {mipLevel});
        } finally {
          const delta = entry.storage.allocatedBytes - allocatedBefore;
          if (group) { group.charged += delta; group.mipDepthBytes += delta; } else entry.charged += delta;
          allocatedBytes += delta;
          entry.busy = false; if (group) group.busy = false;
          if (group) finishAll(group.entries, endBorrow); else endBorrow(entry);
        }
      }
      const texture = entry.shape.textures[0];
      const source = {entry, texture, device: getDevice(), depth: false, colorIndex: 0};
      return this.withNativeTextures([source], textures => callback(textures.get(texture)));
    },
    withNativeTexture(source, callback) {
      if (typeof callback !== 'function') fail('CALLBACK', 'Expected a synchronous submitted-use callback');
      return this.withNativeTextures([source], textures => callback(textures.get(source.texture)));
    },
    withNativeTextures(sources, callback, targetRead) {
      if (!Array.isArray(sources) || !sources.length || typeof callback !== 'function')
        fail('CALLBACK', 'Expected captured native inputs and a synchronous submitted-use callback');
      const {entry, device} = sources[0];
      this.validateNativeTextures(sources);
      const group = entry.historyGroup;
      if (sources.some(source => group ? source.entry.historyGroup !== group : source.entry !== entry))
        fail('SOURCE', 'A native borrow group must belong to one target allocation');
      const color = sources.some(source => !source.depth), depth = sources.some(source => source.depth);
      // initTexture updates one public image. Plain readback and copy borrows
      // still see the previous content after needsUpdate until that boundary.
      const preload = targetRead?.preload && color && !flipY && !group && tracksSourceImages(entry.shape)
        ? entry.shape.colors[sources[0].colorIndex] : null;
      if (preload && entry.storage && preload.sourceVersion !== preload.texture.version)
        (entry.resetColors ??= new Set()).add(sources[0].colorIndex);
      ensure(entry);
      if (preload) {
        preload.sourceVersion = preload.texture.version;
        if (sources[0].colorIndex === 0) entry.shape.sourceVersion = preload.sourceVersion;
      }
      if (entry.session.device !== device) fail('DEVICE', 'Native target storage belongs to another GPUDevice');
      const invoke = (nativeColors, nativeDepth) => {
        const textures = new Map(sources.map(source => [source.texture, source.depth ? nativeDepth : nativeColors[source.colorIndex]]));
        if (entry.sourceTextures?.missing && entry.sourceTextures.memoryMap === info.memoryMap) {
          for (const source of sources) if (!source.depth && !info.memoryMap.has(source.texture))
            info.createTexture(source.texture, sourceColorBytes(entry.shape, entry.shape.colors[source.colorIndex]));
        } else if (!flipY && info?._trackTexture && !entry.sourceTextures && !preserved.has(entry) && !nativePasses.has(entry.target))
          for (const texture of textures.keys()) preloadImage(texture);
        const result = callback(textures); assertCurrent(entry); return result;
      };
      if (group) {
        const historyInvoke = handles => {
          const textures = new Map(sources.map(source => [source.texture, source.depth ? handles.depth
            : source.entry.colorSlots[source.colorIndex] ? handles.historyColors[source.colorIndex] : handles.colors[source.colorIndex]]));
          const result = callback(textures);
          for (const source of sources) assertCurrent(source.entry);
          if (result?.then) { Promise.resolve(result).catch(() => {}); fail('ASYNC_USE', 'History texture borrows cannot cross an await'); }
          return result;
        };
        if (group.frame) return historyInvoke(group.frame.handles);
        group.busy = true;
        try { return group.storage.withAttachments((colors, depth, historyColors, withFrame) => {
          group.readBorrow = {withFrame, reads: new Set(sources.map(source => source.texture))};
          return historyInvoke({colors, depth, historyColors});
        }); }
        finally {
          group.readBorrow = null; group.busy = false;
          finishAll(group.entries, endBorrow);
        }
      }
      entry.busy = true; entry.nativeReads = new Set(sources.map(source => source.texture));
      try {
        if (entry.shape.textures.length > 1) return entry.storage.withAttachments(invoke);
        if (color && depth) return entry.storage.withSampledTextures((native, nativeDepth) => invoke([native], nativeDepth));
        if (depth) return entry.storage.withDepthTexture(native => invoke(null, native));
        return entry.storage.withTexture(native => invoke([native], null));
      } finally { entry.nativeReads = null; entry.busy = false; if (!entry.alive) release(entry); else collect(entry); }
    },
    // A raw transfer destination must not sample old mips or allocate a UV
    // replica. Keep identity, lifetime, allocation and validation with this owner.
    // Cube colors are the same six-layer native allocation: the caller's checked
    // copy origin/range selects faces, never the renderer's active face or a view.
    // As with face-aware copyColor, cube mip generation stays source-ordered.
    withNativeColorDestination(source, callback, {validation, generateMipmaps = false} = {}) {
      if (typeof callback !== 'function') fail('CALLBACK', 'Expected a synchronous submitted-use callback');
      if (typeof generateMipmaps !== 'boolean') fail('MIP', 'Native copy generation must be a captured boolean');
      this.validateNativeTextures([source]);
      const {entry, colorIndex} = source;
      if (source.depth || entry.shape.sampleCount !== 1)
        fail('UNSUPPORTED', 'Native color destinations require single-sample color attachments');
      ensure(entry);
      entry.busy = true;
      dirtyColor(entry, colorIndex);
      const allocatedBefore = entry.storage.allocatedBytes;
      try {
        const result = entry.storage.withColorDestination(native => {
          const result = callback(native); assertCurrent(entry); return result;
        }, {colorIndex, validation});
        // Pinned copyTextureToTexture filters a generated level-zero destination
        // after the raw copy. Only that selected color becomes a new pyramid.
        if (generateMipmaps) {
          // CubeCamera can toggle generation after allocation. Pinned cube
          // copies filter only the allocated levels, including authored partial
          // chains; immutable cube storage must not grow after the copy.
          if (!entry.shape.cube) growColorMipmaps(entry, [colorIndex]);
          entry.storage.generateMipmaps([colorIndex]);
        }
        return result;
      } finally {
        const delta = entry.storage.allocatedBytes - allocatedBefore;
        if (entry.historyGroup) entry.historyGroup.charged += delta; else entry.charged += delta;
        allocatedBytes += delta;
        entry.busy = false; if (!entry.alive) release(entry); else collect(entry);
      }
    },
    writePixels(entry, data, options = {}) {
      assertCurrent(entry);
      if (entry.busy) fail('REENTRANT', 'Cannot upload during a target submission');
      const plan = inspectGpuTargetWrite(entry.shape, data, options);
      if (plan.empty) return false;
      ensure(entry);
      entry.busy = true;
      dirtyColor(entry, plan.colorIndex);
      try { const result = entry.storage.writePixels(data, options); assertCurrent(entry); return result; }
      finally { entry.busy = false; if (!entry.alive) release(entry); }
    },
    copyColor(source, destination, options = {}, {generateMipmaps = null} = {}) {
      return copyTarget(source, destination, options, {generateMipmaps});
    },
    copyDepth(source, destination, options = {}, submission) {
      return copyTarget(source, destination, options, {depth: true, submission});
    },
    get allocatedBytes() { return allocatedBytes; }, get size() { return allEntries().size; },
    // A selection alone and older, still-queued resize generations are not
    // separate live targets in the source Inspector.
    get initializedCount() {
      let count = 0;
      for (const entry of entries.values()) if (entry.sourceTextures || entry.storage) count++;
      return count;
    },
    render(entry, callback, {mipLevel = 0, face = 0, generateMipmaps = false, generateColorMipmaps = null,
      discardColor = false, resolveColor = captureResolvePolicy(entry, {mipLevel, face})} = {}) {
      assertCurrent(entry); inspectThreeRenderTargetMip(entry.shape, mipLevel, face);
      if (typeof resolveColor !== 'boolean') fail('OPTIONS', 'Color resolution requires a captured boolean');
      if (generateColorMipmaps !== null && (!Array.isArray(generateColorMipmaps) ||
          generateColorMipmaps.some(index => !Number.isSafeInteger(index) || index < 0 || index >= entry.shape.textures.length) ||
          new Set(generateColorMipmaps).size !== generateColorMipmaps.length))
        fail('MIP', 'MRT generation requires distinct captured color attachment indices');
      ensure(entry, discardColor);
      const group = entry.historyGroup;
      const borrowed = group?.readBorrow;
      if (entry.busy || group?.busy && !borrowed || group?.frame) fail('REENTRANT', 'Cannot reenter a target submission');
      if (borrowed && [...entry.shape.textures, ...(entry.shape.depthAttachment ? [entry.shape.depthTexture] : [])].some(texture => borrowed.reads.has(texture)))
        fail('FEEDBACK', 'A pass cannot write an attachment held by its sampled inputs');
      const depthReads = entry.depthEntry?.nativeReads ?? entry.depthEntry?.historyGroup?.readBorrow?.reads;
      if (entry.shape.depthAttachment && depthReads?.has(entry.shape.depthTexture))
        fail('FEEDBACK', 'A pass cannot write shared depth held by its sampled inputs');
      budget(entry.storage.frameAllocationBytes(mipLevel, face));
      const allocatedBefore = entry.storage.allocatedBytes;
      entry.busy = true;
      if (resolveColor || entry.shape.sampleCount === 1) {
        entry.dirty = true;
        for (const sample of entry.colorSamples.values()) sample.dirty = true;
      }
      // Higher private depth levels never modify the source's level-zero depth.
      if (mipLevel === 0 && entry.shape.depthAttachment) {
        dirtyDepth(entry);
        if (entry.depthEntry) dirtyDepth(entry.depthEntry);
      }
      const withFrame = borrowed ? (run, options) => borrowed.withFrame(run, {...options, colorSlots: entry.colorSlots,
        generateColorMipmaps}) : entry.storage.withFrame;
      try {
        const result = withFrame((frame, texture, handles) => {
          if (group) group.frame = {handles, writes: new Set(entry.shape.textures), depthAttachment: entry.shape.depthAttachment};
          try {
            // Native source descriptors can retain unresolved MSAA colors;
            // WebGL clear() also leaves the last resolved colors intact.
            const attachments = views => {
              if (resolveColor) return views;
              const {resolveTarget, resolveTargets, ...unresolved} = views;
              return unresolved;
            };
            frame = attachments(frame);
            // Source targets can own a depth texture solely for history copies.
            // Allocate and sample it normally, but a color render must neither
            // attach nor clear/write it when depthBuffer is disabled.
            const {depthView, ...colorFrame} = frame;
            const result = callback(entry.shape.depthAttachment ? frame : colorFrame, texture,
              entry.shape.depthAttachment ? handles.depth : null,
              entry.shape.depthAttachment && handles.layerFrame ? index => attachments(handles.layerFrame(index)) : null);
            assertCurrent(entry); return result;
          }
          finally { if (group) group.frame = null; }
        }, {mipLevel, face, discardColor});
        // Finish the source render before filtering. Sampling and manual clear
        // do not infer generation from a later mutable public texture flag.
        if (entry.shape.cube && generateMipmaps && generateColorMipmaps === null) {
          entry.storage.generateMipmaps(); entry.cubeMipReady = true;
        }
        if (!borrowed && generateColorMipmaps !== null) {
          growColorMipmaps(entry, generateColorMipmaps);
          entry.storage.generateMipmaps(generateColorMipmaps);
        }
        return result;
      }
      finally {
        const delta = entry.storage.allocatedBytes - allocatedBefore;
        if (group) { group.charged += delta; group.mipDepthBytes += delta; } else entry.charged += delta;
        allocatedBytes += delta;
        entry.busy = false;
        if (group) finishAll(group.entries, endBorrow); else endBorrow(entry);
      }
    },
    async whenIdle(fence) {
      live();
      try { await waitForGpuWork(Promise.all([...allEntries()].flatMap(entry =>
        entry.retirement ? [entry.retirement] : [entry.validation, entry.storage?.whenIdle(fence, {submitted: true}),
          entry._dispatcher && waitDispatcher(entry, fence)]).concat([...retiring])), stopped); }
      catch (error) { throw terminal ?? error; }
      live();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      stopOwner(new ThreeRenderTargetError('DISPOSED', 'Render target owner is disposed'));
    },
  };
}
