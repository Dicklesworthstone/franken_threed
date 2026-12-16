/** Source-owned HDR/LDR panoramas and data/image cubemaps for the native GGX environment renderer.
 * The source Texture and pixels are borrowed. Preparation copies current ready
 * pixels and filters once; needsUpdate/identity changes require a new owner.
 * This is the core's explicit GGX/DFG profile, not Three PMREM pixel parity.
 */
import {createGpuAnimationEnvironment, planAnimationEnvironment} from './animation_environment.mjs';
import {subscribeGpuDeviceLoss} from './gpu_device_loss.mjs';

export class ThreeEnvironmentError extends Error {
  constructor(code, message) {
    super(`THREE_ENVIRONMENT_${code}: ${message}`);
    this.name = 'ThreeEnvironmentError'; this.code = `THREE_ENVIRONMENT_${code}`;
  }
}
const fail = (code, message) => { throw new ThreeEnvironmentError(code, message); };
const integer = (n, min, max, label) => {
  if (!Number.isSafeInteger(n) || n < min || n > max) fail('LIMIT', `Invalid ${label}`);
  return n;
};
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

/** Metadata-only check: never scan or copy panorama pixels in a render loop. */
export function inspectThreeEnvironment(texture, three, {maxPixels = 16 * 1024 * 1024} = {}) {
  if (texture?.isF3DSceneEnvironment === true) return inspectSceneCapture(texture, three, maxPixels);
  if (texture?.isCubeTexture === true) return inspectCubeEnvironment(texture, three, maxPixels);
  if (texture?.type === three?.UnsignedByteType && texture?.isDataTexture !== true)
    return inspectImagePanorama(texture, three, maxPixels);
  if (three?.REVISION !== '186' || typeof three.DataTexture !== 'function' ||
      !(texture instanceof three.DataTexture) || texture.isCubeTexture || texture.isRenderTargetTexture)
    fail('SOURCE', 'Supply a ready r186 DataTexture panorama');
  integer(maxPixels, 1, Number.MAX_SAFE_INTEGER, 'pixel budget');
  const half = texture.type === three.HalfFloatType, byte = texture.type === three.UnsignedByteType;
  const srgb = texture.colorSpace === three.SRGBColorSpace;
  if ((!half && !byte && texture.type !== three.FloatType) || texture.format !== three.RGBAFormat ||
      texture.internalFormat !== null || texture.compareFunction != null)
    fail('FORMAT', 'Expected RGBA half-float, float or unsigned-byte storage without internal overrides');
  if (texture.mapping !== three.EquirectangularReflectionMapping ||
      ![three.LinearSRGBColorSpace, three.NoColorSpace, three.SRGBColorSpace].includes(texture.colorSpace) ||
      (srgb && !byte))
    fail('PROFILE', 'Expected a linear HDR or sRGB/linear byte equirectangular reflection panorama');
  if (typeof texture.flipY !== 'boolean' || texture.premultiplyAlpha !== false ||
      ![1, 2, 4, 8].includes(texture.unpackAlignment))
    fail('FORMAT', 'Expected explicit row orientation and unpremultiplied HDR pixels');
  if (texture.onUpdate != null || !Array.isArray(texture.updateRanges) || texture.updateRanges.length ||
      !Array.isArray(texture.mipmaps) || texture.mipmaps.length)
    fail('PROFILE', 'Upload hooks, partial updates and authored source mipmaps need another profile');
  const image = texture.image, data = image?.data, source = texture.source;
  if (!source || source.dataReady !== true || source.data !== image)
    fail('NOT_READY', 'Provide ready source pixels before preparation');
  integer(texture.version, 1, Number.MAX_SAFE_INTEGER, 'texture version');
  integer(source.version, 0, Number.MAX_SAFE_INTEGER, 'source version');
  const width = integer(image?.width, 2, 32768, 'panorama width');
  const height = integer(image?.height, 1, 16384, 'panorama height');
  if (width !== 2 * height || width * height > maxPixels)
    fail('LIMIT', 'Expected a 2:1 panorama within the pixel budget');
  const typed = half ? data instanceof Uint16Array : byte
    ? data instanceof Uint8Array || data instanceof Uint8ClampedArray : data instanceof Float32Array;
  if (!typed || !(data.buffer instanceof ArrayBuffer) ||
      data.buffer.resizable || data.length !== width * height * 4)
    fail('STORAGE', 'Expected complete, fixed, unshared RGBA source storage');
  try { new Uint8Array(data.buffer, 0, 0); } catch { fail('STORAGE', 'Source pixels are detached'); }
  return Object.freeze({texture, source, image, data, half, byte, srgb, width, height, sourceBytes: width * height * 8,
    signature: Object.freeze([texture, source, image, data, data.buffer, texture.version, source.version,
      texture.type, texture.mapping, texture.colorSpace, texture.flipY, width, height])});
}

/** Six complete data-backed or decoded image faces, in source +X,-X,+Y,-Y,+Z,-Z order.
 * Face wrappers and pixels stay borrowed. Do not read pixels while matching a
 * prepared owner: only explicit versions and storage/layout identities matter.
 */
function inspectCubeEnvironment(texture, three, maxPixels) {
  if (three?.REVISION !== '186' || typeof three.CubeTexture !== 'function' ||
      !(texture instanceof three.CubeTexture) || texture.isRenderTargetTexture || texture.isCompressedTexture)
    fail('SOURCE', 'Supply a ready r186 CubeTexture');
  integer(maxPixels, 1, Number.MAX_SAFE_INTEGER, 'pixel budget');
  const half = texture.type === three.HalfFloatType, byte = texture.type === three.UnsignedByteType;
  if ((!half && !byte && texture.type !== three.FloatType) || texture.format !== three.RGBAFormat ||
      texture.internalFormat !== null || texture.compareFunction != null)
    fail('FORMAT', 'Expected RGBA half-float, float or unsigned-byte cube faces');
  const srgb = texture.colorSpace === three.SRGBColorSpace;
  if (texture.mapping !== three.CubeReflectionMapping ||
      ![three.LinearSRGBColorSpace, three.NoColorSpace, three.SRGBColorSpace].includes(texture.colorSpace) ||
      (srgb && !byte)) fail('PROFILE', 'Expected a linear HDR or sRGB/linear byte reflection cube');
  if (typeof texture.flipY !== 'boolean' || texture.premultiplyAlpha !== false ||
      ![1, 2, 4, 8].includes(texture.unpackAlignment))
    fail('FORMAT', 'Expected explicit row orientation and unpremultiplied cube pixels');
  if (texture.onUpdate != null || !Array.isArray(texture.updateRanges) || texture.updateRanges.length ||
      !Array.isArray(texture.mipmaps) || texture.mipmaps.length)
    fail('PROFILE', 'Upload hooks, partial updates and authored cube mipmaps need another profile');
  const images = texture.image, source = texture.source;
  if (!source || source.dataReady !== true || source.data !== images)
    fail('NOT_READY', 'Provide all six ready source faces before preparation');
  integer(texture.version, 1, Number.MAX_SAFE_INTEGER, 'texture version');
  integer(source.version, 0, Number.MAX_SAFE_INTEGER, 'source version');
  if (!Array.isArray(images) || images.length !== 6) fail('PROFILE', 'A cubemap requires exactly six faces');
  const signature = [texture, source, images, texture.version, source.version, texture.type,
    texture.format, texture.mapping, texture.colorSpace, texture.flipY], faces = [];
  if (images[0]?.isDataTexture !== true)
    return inspectImageCube(texture, three, maxPixels, signature);
  let size;
  for (const face of images) {
    const wrapped = typeof three.DataTexture === 'function' && face instanceof three.DataTexture;
    if (!wrapped || face.isDataTexture !== true) fail('SOURCE', 'Cube faces must be ready DataTextures');
    const image = face.image, data = image?.data;
    {
      if (face.type !== texture.type || face.format !== texture.format || face.internalFormat !== null ||
          face.onUpdate != null || !Array.isArray(face.mipmaps) || face.mipmaps.length ||
          !Array.isArray(face.updateRanges) || face.updateRanges.length)
        fail('PROFILE', 'Cube DataTexture faces must agree with the parent storage profile');
      if (!face.source || face.source.dataReady !== true || face.source.data !== image)
        fail('NOT_READY', 'Cube DataTexture face is not ready');
      integer(face.version, 0, Number.MAX_SAFE_INTEGER, 'face version');
      integer(face.source.version, 0, Number.MAX_SAFE_INTEGER, 'face source version');
      signature.push(face.source, face.version, face.source.version);
    }
    const width = integer(image?.width, 1, 32768, 'cube face width');
    const height = integer(image?.height, 1, 32768, 'cube face height');
    if (width !== height || (size !== undefined && width !== size))
      fail('LIMIT', 'Cube faces must be square and equally sized');
    size = width;
    if (6 * size * size > maxPixels) fail('LIMIT', 'All six cube faces exceed the pixel budget');
    const typed = half ? data instanceof Uint16Array : byte
      ? data instanceof Uint8Array || data instanceof Uint8ClampedArray : data instanceof Float32Array;
    if (!typed || !(data.buffer instanceof ArrayBuffer) || data.buffer.resizable || data.length !== size * size * 4)
      fail('STORAGE', 'Expected complete, fixed, unshared RGBA cube face storage');
    try { new Uint8Array(data.buffer, 0, 0); } catch { fail('STORAGE', 'Cube face storage is detached'); }
    signature.push(face, image, data, data.buffer, width, height);
    faces.push(Object.freeze({data}));
  }
  return Object.freeze({texture, source, cube: true, half, byte, srgb, width: size, height: size,
    faces: Object.freeze(faces), sourceBytes: 6 * size * size * 8, signature: Object.freeze(signature)});
}

/** Image metadata only; the shared texture inspector performs the complete
 * upload/sampler admission before allocation. Keep every storage/sampler field
 * in the signature so asynchronous preparation cannot publish another profile.
 */
function inspectImageCube(texture, three, maxPixels, signature) {
  if (texture.type !== three.UnsignedByteType || typeof texture.generateMipmaps !== 'boolean')
    fail('FORMAT', 'Decoded cube images require unsigned-byte storage and explicit mip generation');
  const instance = (value, name) => typeof globalThis[name] === 'function' && value instanceof globalThis[name];
  signature.push(texture.generateMipmaps, texture.minFilter, texture.magFilter,
    texture.wrapS, texture.wrapT, texture.anisotropy, texture.unpackAlignment);
  let size;
  for (const face of texture.image) {
    if (!['HTMLImageElement', 'HTMLCanvasElement', 'OffscreenCanvas', 'ImageBitmap', 'ImageData'].some(name => instance(face, name)))
      fail('SOURCE', 'Cube faces must all be decoded browser images, canvases, ImageBitmaps or ImageData');
    if (face.complete === false) fail('NOT_READY', 'Cube image has not loaded');
    if (instance(face, 'ImageBitmap') && texture.flipY)
      fail('PROFILE', 'ImageBitmap cube orientation must be chosen during decoding (flipY=false)');
    if (instance(face, 'ImageData') && face.colorSpace && face.colorSpace !== 'srgb')
      fail('PROFILE', 'ImageData cube faces require the sRGB browser-copy profile');
    const width = integer(face.naturalWidth ?? face.width, 1, 32768, 'cube image width');
    const height = integer(face.naturalHeight ?? face.height, 1, 32768, 'cube image height');
    if (width !== height || (size !== undefined && size !== width))
      fail('LIMIT', 'Cube images must be square and equally sized');
    size = width;
    if (6 * size * size > maxPixels) fail('LIMIT', 'All six cube images exceed the pixel budget');
    signature.push(face, width, height);
  }
  const levels = texture.generateMipmaps ? 1 + Math.floor(Math.log2(size)) : 1;
  let uploadBytes = 0;
  for (let level = 0; level < levels; level++) uploadBytes += 6 * Math.max(1, size >> level) ** 2 * 4;
  return Object.freeze({texture, source: texture.source, cube: true, imageCube: true,
    width: size, height: size, uploadBytes, sourceBytes: uploadBytes + 6 * size * size * 8,
    signature: Object.freeze(signature)});
}

/** Ready TextureLoader/canvas panoramas use the same source pool as image
 * cubes. Inspect only metadata here; complete sampler admission happens before
 * the first allocation in uploadImageEnvironment(). No browser pixels are read.
 */
function inspectImagePanorama(texture, three, maxPixels) {
  if (three?.REVISION !== '186' || typeof three.Texture !== 'function' ||
      !(texture instanceof three.Texture) || ['isDataTexture', 'isCubeTexture', 'isDataArrayTexture',
        'isData3DTexture', 'isVideoTexture', 'isDepthTexture', 'isCompressedTexture',
        'isRenderTargetTexture', 'isFramebufferTexture', 'isExternalTexture'].some(key => texture[key]))
    fail('SOURCE', 'Supply a ready r186 image Texture panorama');
  integer(maxPixels, 1, Number.MAX_SAFE_INTEGER, 'pixel budget');
  if (texture.type !== three.UnsignedByteType || texture.format !== three.RGBAFormat ||
      texture.internalFormat !== null || texture.compareFunction != null)
    fail('FORMAT', 'Decoded panoramas require RGBA unsigned-byte storage without internal overrides');
  if (texture.mapping !== three.EquirectangularReflectionMapping ||
      ![three.LinearSRGBColorSpace, three.NoColorSpace, three.SRGBColorSpace].includes(texture.colorSpace))
    fail('PROFILE', 'Expected an sRGB/linear equirectangular reflection panorama');
  if (typeof texture.flipY !== 'boolean' || texture.premultiplyAlpha !== false ||
      typeof texture.generateMipmaps !== 'boolean' || ![1, 2, 4, 8].includes(texture.unpackAlignment))
    fail('FORMAT', 'Expected explicit orientation, mip generation and unpremultiplied pixels');
  if (texture.onUpdate != null || !Array.isArray(texture.updateRanges) || texture.updateRanges.length ||
      !Array.isArray(texture.mipmaps) || texture.mipmaps.length)
    fail('PROFILE', 'Upload hooks, partial updates and authored panorama mips need another profile');
  const image = texture.image, source = texture.source;
  if (!source || source.dataReady !== true || source.data !== image || image?.complete === false)
    fail('NOT_READY', 'Provide a decoded panorama before preparation');
  integer(texture.version, 1, Number.MAX_SAFE_INTEGER, 'texture version');
  integer(source.version, 0, Number.MAX_SAFE_INTEGER, 'source version');
  const instance = name => typeof globalThis[name] === 'function' && image instanceof globalThis[name];
  if (!['HTMLImageElement', 'HTMLCanvasElement', 'OffscreenCanvas', 'ImageBitmap', 'ImageData'].some(instance))
    fail('SOURCE', 'Use a decoded image, canvas, ImageBitmap or ImageData panorama');
  if (instance('ImageBitmap') && texture.flipY)
    fail('PROFILE', 'ImageBitmap panorama orientation must be chosen during decoding (flipY=false)');
  if (instance('ImageData') && image.colorSpace && image.colorSpace !== 'srgb')
    fail('PROFILE', 'ImageData panoramas require the sRGB browser-copy profile');
  const width = integer(image.naturalWidth ?? image.width, 2, 32768, 'panorama image width');
  const height = integer(image.naturalHeight ?? image.height, 1, 16384, 'panorama image height');
  if (width !== 2 * height || width * height > maxPixels)
    fail('LIMIT', 'Expected a 2:1 panorama within the pixel budget');
  const levels = texture.generateMipmaps ? 1 + Math.floor(Math.log2(width)) : 1;
  let uploadBytes = 0;
  for (let level = 0; level < levels; level++)
    uploadBytes += Math.max(1, width >> level) * Math.max(1, height >> level) * 4;
  return Object.freeze({texture, source, imagePanorama: true, width, height, uploadBytes,
    sourceBytes: uploadBytes + width * height * 8,
    signature: Object.freeze([texture, source, image, texture.version, source.version, texture.type,
      texture.format, texture.mapping, texture.colorSpace, texture.flipY, width, height,
      texture.generateMipmaps, texture.minFilter, texture.magFilter, texture.wrapS, texture.wrapT,
      texture.anisotropy, texture.unpackAlignment, ...(instance('ImageData') ? [image.colorSpace, image.data] : [])])});
}

/** A PMREMGenerator.fromScene() request from three_renderer.mjs: the capture
 * runs at this owner's preparation boundary (not at the source call). */
function inspectSceneCapture(texture, three, maxPixels) {
  const c = texture.f3dCapture;
  if (three?.REVISION !== '186' || !c || !(c.scene instanceof three.Scene) || !(c.position instanceof three.Vector3))
    fail('SOURCE', 'Expected a captured r186 source scene environment');
  integer(c.size, 1, 4096, 'capture size');
  if (![c.near, c.far, c.sigma].every(v => typeof v === 'number' && Number.isFinite(v)) || c.near <= 0 || c.far <= c.near || c.sigma < 0)
    fail('VALUE', 'Invalid environment capture near/far/sigma');
  if (c.size * c.size * 6 > maxPixels) fail('LIMIT', 'Environment capture exceeds the pixel budget');
  return Object.freeze({texture, capture: c, width: c.size, height: c.size, sourceBytes: c.size * c.size * 6 * 8 + c.size * c.size * 4,
    signature: Object.freeze([texture, c, texture.version])});
}

// Cube faces as WebGPU samples them: forward and up per layer +X,-X,+Y,-Y,+Z,-Z.
// A camera with this forward/up sees the face mirrored horizontally (cube maps
// are left-handed), so each face is blitted with u -> 1 - u into its layer.
const CUBE_FACES = [[[1, 0, 0], [0, 1, 0]], [[-1, 0, 0], [0, 1, 0]], [[0, 1, 0], [0, 0, -1]],
  [[0, -1, 0], [0, 0, 1]], [[0, 0, 1], [0, 1, 0]], [[0, 0, -1], [0, 1, 0]]];
const FLIP_BLIT_WGSL = `
@group(0) @binding(0) var face_texture: texture_2d<f32>;
struct Out { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn vertex_main(@builtin(vertex_index) i: u32) -> Out {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  var out: Out; out.position = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0); out.uv = vec2<f32>(p.x, 1.0 - p.y); return out;
}
@fragment fn fragment_main(input: Out) -> @location(0) vec4<f32> {
  let size = vec2<f32>(textureDimensions(face_texture));
  let texel = vec2<i32>(i32(size.x - 1.0 - floor(input.uv.x * size.x)), i32(floor(input.uv.y * size.y)));
  return textureLoad(face_texture, clamp(texel, vec2<i32>(0), vec2<i32>(size) - 1), 0);
}`;

// The shared uploader has already applied source flipY. Reverse V once more
// to map r186's asin(y)/PI+.5 to the filter's north-first acos(y)/PI. Integer
// fragment coordinates keep every NPOT source texel and alpha unchanged; the
// source view alone decides sRGB decoding. No sampler or interpolation is used.
const PANORAMA_BLIT_WGSL = `
@group(0) @binding(0) var image: texture_2d<f32>;
@vertex fn vertex_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fragment_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  let size = vec2<i32>(textureDimensions(image));
  return textureLoad(image, vec2<i32>(i32(p.x), size.y - 1 - i32(p.y)), 0);
}`;

/** Reuse material/background residency for image panoramas and cubes, then
 * normalize to the linear half-float filter input. The source owner handles
 * browser copies, row flips, mipmaps and declared sRGB views. Cube blits retain
 * the X-face exchange/U mirror and native flipY Y-face exchange. Panoramas use
 * one V-flip pass. No CPU readback, source mutation or per-frame conversion.
 */
async function uploadImageEnvironment(device, shape, three, maxPixels, signal, check) {
  const {inspectThreeTexture, createGpuThreeTextures} = await import('./three_textures.mjs');
  check();
  const upload = inspectThreeTexture(shape.texture, three, {maxPixels, maxTextureBytes: shape.uploadBytes,
    maxDimension: device.limits.maxTextureDimension2D, maxLayers: device.limits.maxTextureArrayLayers});
  if ((upload.cube === true) !== (shape.cube === true) || upload.data || upload.bytes !== shape.uploadBytes)
    fail('PREPARE', 'Environment image upload layout changed during preparation');
  let textures = null, normalized = null, rejectStop;
  const stopped = new Promise((_, reject) => { rejectStop = reject; }); stopped.catch(() => {});
  function release() { textures?.dispose(); textures = null; normalized?.destroy(); normalized = null; }
  function onAbort() {
    release(); rejectStop(new ThreeEnvironmentError('ABORTED', 'Environment image preparation was aborted'));
  }
  async function wait(work) { const result = await Promise.race([work, stopped]); check(); return result; }
  async function checked(operation) {
    check(); device.pushErrorScope('out-of-memory'); device.pushErrorScope('validation');
    let value, thrown;
    try { value = operation(); } catch (error) { thrown = error; }
    // Pop both scopes before any await: the device's scope stack is shared.
    const validation = device.popErrorScope(), memory = device.popErrorScope();
    const [result, invalid, oom] = await wait(Promise.all([value, validation, memory]));
    if (thrown) throw thrown;
    if (invalid || oom) fail('DEVICE', (invalid || oom).message ?? 'Environment image conversion failed');
    return result;
  }
  signal.addEventListener('abort', onAbort, {once: true});
  try {
    if (signal.aborted) onAbort(); check();
    textures = createGpuThreeTextures(device, {three, maxPixels, maxTextures: 1,
      maxTextureBytes: shape.uploadBytes, label: 'f3d-environment-images'});
    textures.prepare([shape.texture]);
    await wait(textures.whenIdle());
    const input = textures.nativeTexture(shape.texture);
    const pipeline = await checked(() => {
      const module = device.createShaderModule({label: 'f3d-environment-image-flip', code: shape.imagePanorama ? PANORAMA_BLIT_WGSL : FLIP_BLIT_WGSL});
      return device.createRenderPipelineAsync({label: 'f3d-environment-image-flip', layout: 'auto',
        vertex: {module, entryPoint: 'vertex_main'},
        fragment: {module, entryPoint: 'fragment_main', targets: [{format: 'rgba16float'}]},
        primitive: {topology: 'triangle-list'}});
    });
    await checked(() => {
      normalized = device.createTexture({label: shape.imagePanorama ? 'f3d-environment-image-panorama' : 'f3d-environment-image-cube',
        size: [shape.width, shape.height, shape.imagePanorama ? 1 : 6],
        dimension: '2d', format: 'rgba16float', mipLevelCount: 1, sampleCount: 1, usage: 4 | 16});
      const encoder = device.createCommandEncoder({label: 'f3d-environment-image-flip'});
      // The shared uploader flips rows but preserves source layer identities.
      // Native r186 additionally exchanges Y faces for flipY uploads.
      const order = shape.imagePanorama ? [0] : shape.texture.flipY ? [1, 0, 3, 2, 4, 5] : [1, 0, 2, 3, 4, 5];
      for (let layer = 0; layer < order.length; layer++) {
        const view = input.createView({format: upload.viewFormat, dimension: '2d', baseMipLevel: 0,
          mipLevelCount: 1, baseArrayLayer: order[layer], arrayLayerCount: 1});
        const group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0), entries: [{binding: 0, resource: view}]});
        const pass = encoder.beginRenderPass({colorAttachments: [{view: normalized.createView({dimension: '2d',
          baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1}),
          loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0]}]});
        pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.draw(3); pass.end();
      }
      device.queue.submit([encoder.finish()]);
    });
    await wait(device.queue.onSubmittedWorkDone());
    const result = normalized; normalized = null; return result;
  } finally { signal.removeEventListener('abort', onAbort); release(); }
}

/** Render the captured source scene into an rgba16float cube texture with the
 * same native scene bridge (a 90-degree camera per face at the capture
 * position, black clear unless the scene has a color background), then flip
 * each face into its cube layer. Upstream's optional sigma pre-blur is not
 * reproduced; the GGX filter below replaces PMREM's own filtering. */
async function renderSceneCapture(device, shape, three, signal) {
  const {scene, near, far, size, position} = shape.capture;
  const {createGpuThreeScene} = await import('./three_scene.mjs');
  // The bridge owns its own validation scopes across its asynchronous preparation.
  const bridge = await createGpuThreeScene(device, scene, {three, signal, maxBindings: 4096,
    renderer: {format: 'rgba16float', depthFormat: 'depth24plus', sampleCount: 1, maxDraws: 4096},
    ...(scene.fog ? {fog: {}} : {})});
  let cube = null, face = null, depth = null, thrown = null;
  // All capture work below is synchronous: push, issue, pop with no await between.
  device.pushErrorScope('out-of-memory'); device.pushErrorScope('validation');
  try {
    cube = device.createTexture({label: 'f3d-environment-capture', size: [size, size, 6], dimension: '2d',
      format: 'rgba16float', mipLevelCount: 1, sampleCount: 1, usage: 4 | 16});
    face = device.createTexture({label: 'f3d-environment-face', size: [size, size, 1], dimension: '2d',
      format: 'rgba16float', mipLevelCount: 1, sampleCount: 1, usage: 4 | 16});
    depth = device.createTexture({label: 'f3d-environment-depth', size: [size, size, 1], dimension: '2d',
      format: 'depth24plus', mipLevelCount: 1, sampleCount: 1, usage: 16});
    const module = device.createShaderModule({label: 'f3d-environment-flip', code: FLIP_BLIT_WGSL});
    const pipeline = device.createRenderPipeline({label: 'f3d-environment-flip', layout: 'auto',
      vertex: {module, entryPoint: 'vertex_main'},
      fragment: {module, entryPoint: 'fragment_main', targets: [{format: 'rgba16float'}]}, primitive: {topology: 'triangle-list'}});
    const group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0), entries: [{binding: 0, resource: face.createView()}]});
    const camera = new three.PerspectiveCamera(90, 1, near, far);
    const clear = scene.background?.isColor ? [scene.background.r, scene.background.g, scene.background.b, 1] : [0, 0, 0, 1];
    for (let layer = 0; layer < 6; layer++) {
      const [forward, up] = CUBE_FACES[layer];
      camera.position.copy(position); camera.up.set(...up);
      camera.lookAt(position.x + forward[0], position.y + forward[1], position.z + forward[2]);
      camera.updateMatrixWorld(true);
      bridge.render(camera, {colorView: face.createView(), depthView: depth.createView(), loadOp: 'clear', clearColor: clear});
      const encoder = device.createCommandEncoder({label: 'f3d-environment-flip'});
      const pass = encoder.beginRenderPass({colorAttachments: [{view: cube.createView({dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1}),
        loadOp: 'clear', storeOp: 'store', clearValue: {r: 0, g: 0, b: 0, a: 0}}]});
      pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.draw(3); pass.end();
      device.queue.submit([encoder.finish()]);
    }
  } catch (error) { thrown = error; }
  const validation = device.popErrorScope(), oom = device.popErrorScope();
  try {
    const errors = await Promise.all([validation, oom]);
    if (thrown) throw thrown;
    if (errors.some(Boolean)) fail('DEVICE', errors.find(Boolean).message ?? 'Environment capture failed');
    await bridge.whenIdle();
    return cube;
  } catch (error) { cube?.destroy(); throw error; }
  finally { bridge.dispose(); face?.destroy(); depth?.destroy(); }
}

// Binary32 -> binary16, round-to-nearest/ties-to-even. Overflow rejects rather
// than clipping HDR energy. Binary16 inputs preserve every finite source bit.
function halfBits(value, scratch) {
  if (!Number.isFinite(value) || Math.abs(value) > 65504) fail('VALUE', 'HDR component exceeds finite half-float');
  scratch.f[0] = value;
  const bits = scratch.u[0], sign = (bits >>> 16) & 0x8000, exponent = ((bits >>> 23) & 255) - 127;
  let mantissa = bits & 0x7fffff;
  if (exponent < -25) return sign;
  let shift, result;
  if (exponent < -14) { mantissa |= 0x800000; shift = -exponent - 1; result = 0; }
  else { shift = 13; result = (exponent + 15) << 10; }
  let rounded = mantissa >>> shift;
  const remainder = mantissa & ((1 << shift) - 1), halfway = 1 << (shift - 1);
  if (remainder > halfway || (remainder === halfway && (rounded & 1))) rounded++;
  return sign | (result + rounded);
}
function captureCube(shape) {
  const {width: size, faces, half, byte, srgb, texture} = shape;
  const pixels = new Uint16Array(size * size * 4 * 6);
  const f = new Float32Array(1), scratch = {f, u: new Uint32Array(f.buffer)};
  // Pinned r186 CubeTextureNode samples (-direction.x, direction.yz) for
  // source cubes. Bake that reflection: exchange +/-X, mirror every face's U.
  // No additional handedness correction is needed in the filtered receiver.
  // WebGPUTextureUtils._copyCubeMapToTexture also exchanges +/-Y when
  // flipY is enabled, in addition to reversing each uploaded row order.
  const order = texture.flipY ? [1, 0, 3, 2, 4, 5] : [1, 0, 2, 3, 4, 5];
  for (let layer = 0; layer < 6; layer++) {
    const data = faces[order[layer]].data;
    for (let y = 0; y < size; y++) {
      const row = texture.flipY ? size - 1 - y : y;
      for (let x = 0; x < size; x++) for (let c = 0; c < 4; c++) {
        let v = data[(row * size + size - 1 - x) * 4 + c];
        if (half && (v & 0x7c00) === 0x7c00) fail('VALUE', 'Cube pixels contain infinity or NaN');
        if (byte) {
          v /= 255;
          // Alpha is linear coverage, never sRGB-decoded or premultiplied.
          if (srgb && c < 3) v = v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
        }
        pixels[((layer * size + y) * size + x) * 4 + c] = half ? v : halfBits(v, scratch);
      }
    }
  }
  return pixels;
}

function capture(shape) {
  const {data, half, byte, srgb, width, height, texture} = shape, pixels = new Uint16Array(width * height * 4);
  const f = new Float32Array(1), scratch = {f, u: new Uint32Array(f.buffer)};
  for (let y = 0; y < height; y++) {
    // r186 equirectUv uses asin(y)/PI+.5, while the core uses acos(y)/PI.
    // The core's north-first upload therefore reverses UNFLIPPED source rows.
    const row = texture.flipY ? y : height - 1 - y;
    for (let x = 0; x < width * 4; x++) {
      let v = data[row * width * 4 + x];
      if (half && (v & 0x7c00) === 0x7c00) fail('VALUE', 'HDR pixels contain infinity or NaN');
      if (byte) {
        v /= 255;
        if (srgb && x % 4 < 3) v = v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
      }
      pixels[y * width * 4 + x] = half ? v : halfBits(v, scratch);
    }
  }
  return pixels;
}

/** Copy the same bounded, oriented binary16 panorama for raw backgrounds.
 * No GPU allocation, filtering, source mutation or upload acknowledgement.
 * Consumers must preflight their own aggregate byte budget before this copy.
 */
export function captureThreeEnvironmentPixels(texture, three, options) {
  const shape = inspectThreeEnvironment(texture, three, options);
  if (shape.cube || shape.capture || shape.imagePanorama) fail('PROFILE', 'Panorama backgrounds require a data panorama');
  return capture(shape);
}

/**
 * Pure metadata inspection of `scene.background` as a candidate IBL source when
 * `scene.environment == null` (F3D-VQ2.9 Blind Spot #3).
 * Never mutates `scene.background` or scans pixel buffers.
 */
export function inspectBackgroundIblCandidate(background, three, {maxPixels = 16 * 1024 * 1024} = {}) {
  if (!background) {
    return Object.freeze({kind: 'none', bgTint: Object.freeze([0, 0, 0, 0]), signature: Object.freeze(['none'])});
  }
  if (background.isColor === true) {
    const r = Number.isFinite(background.r) ? Math.max(0, background.r) : 0;
    const g = Number.isFinite(background.g) ? Math.max(0, background.g) : 0;
    const b = Number.isFinite(background.b) ? Math.max(0, background.b) : 0;
    return Object.freeze({kind: 'color', bgTint: Object.freeze([r, g, b, 0.35]), signature: Object.freeze(['color'])});
  }
  if (background.isCubeTexture === true || background.mapping === three?.EquirectangularReflectionMapping) {
    try {
      const shape = inspectThreeEnvironment(background, three, {maxPixels});
      if (!shape.capture) {
        return Object.freeze({
          kind: shape.cube ? 'cube' : 'equirect',
          shape,
          bgTint: Object.freeze([0, 0, 0, 0]),
          signature: shape.signature,
        });
      }
    } catch {
      return Object.freeze({
        kind: 'fallback',
        bgTint: Object.freeze([0, 0, 0, 0]),
        signature: Object.freeze(['fallback', background, background.version ?? 0, background.source?.dataReady === true]),
      });
    }
  }
  return Object.freeze({kind: 'none', bgTint: Object.freeze([0, 0, 0, 0]), signature: Object.freeze(['none'])});
}

/**
 * Upload a validated Three.js r186 cubemap or equirectangular background texture
 * into a temporary linear `rgba16float` WebGPU texture matching r186 orientation
 * and sRGB decode rules (never fabricating HDR peaks from LDR sRGB).
 * Caller owns and must destroy the returned `texture` once filtering completes.
 */
export async function uploadThreeEnvironmentSourceTexture(device, texture, {
  three,
  maxPixels = 16 * 1024 * 1024,
  signal,
} = {}) {
  const shape = inspectThreeEnvironment(texture, three, {maxPixels});
  if (shape.capture) fail('SOURCE', 'Scene capture environments cannot be uploaded as background IBL sources');
  if (typeof device?.createTexture !== 'function' || typeof device.queue?.writeTexture !== 'function') {
    fail('DEVICE', 'Expected a WebGPU device');
  }
  const limit = integer(device.limits?.maxTextureDimension2D, 1, 32768, 'device texture limit');
  if (shape.width > limit || shape.height > limit) fail('LIMIT', 'Background IBL texture exceeds device texture size');
  if (shape.cube && integer(device.limits.maxTextureArrayLayers, 1, 65536, 'device array layers') < 6) {
    fail('LIMIT', 'Cube background IBL requires six array layers');
  }
  if (signal?.aborted) fail('ABORTED', 'Background IBL upload was aborted');
  const lifetime = new AbortController();
  const onAbort = () => lifetime.abort();
  signal?.addEventListener('abort', onAbort, {once: true});
  const check = () => {
    if (signal?.aborted) fail('ABORTED', 'Background IBL upload was aborted');
    if (!same(shape.signature, inspectThreeEnvironment(texture, three, {maxPixels}).signature)) {
      fail('PREPARE', 'Background texture changed during upload');
    }
  };
  try {
    let gpuTex = null;
    if (shape.imageCube || shape.imagePanorama) {
      gpuTex = await uploadImageEnvironment(device, shape, three, maxPixels, lifetime.signal, check);
    } else {
      const pixels = shape.cube ? captureCube(shape) : capture(shape);
      let thrown = null;
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');
      try {
        gpuTex = device.createTexture({
          label: 'f3d-bg-ibl-source',
          size: [shape.width, shape.height, shape.cube ? 6 : 1],
          dimension: '2d',
          format: 'rgba16float',
          mipLevelCount: 1,
          sampleCount: 1,
          usage: 2 | 4,
        });
        device.queue.writeTexture(
          {texture: gpuTex},
          pixels,
          {bytesPerRow: shape.width * 8, ...(shape.cube ? {rowsPerImage: shape.height} : {})},
          [shape.width, shape.height, shape.cube ? 6 : 1],
        );
      } catch (err) {
        thrown = err;
      }
      const validation = device.popErrorScope();
      const oom = device.popErrorScope();
      const [vErr, mErr] = await Promise.all([validation, oom]);
      if (thrown) { gpuTex?.destroy?.(); throw thrown; }
      if (vErr || mErr) { gpuTex?.destroy?.(); fail('DEVICE', (vErr || mErr).message ?? 'Background IBL upload failed'); }
    }
    return Object.freeze({
      texture: gpuTex,
      kind: shape.cube ? 'cube' : 'equirect',
      width: shape.width,
      height: shape.height,
      signature: shape.signature,
      sourceBytes: shape.sourceBytes,
    });
  } finally {
    signal?.removeEventListener('abort', onAbort);
    lifetime.abort();
  }
}

function environmentPlan(device, shape, {
  maxBytes = 128 * 1024 * 1024, size = 128, diffuseSize = 32, lutSize = 128,
  samples = 1024, maxSampleWork = 256 * 1024 * 1024,
}) {
  const limit = integer(device.limits?.maxTextureDimension2D, 1, 32768, 'device texture limit');
  if (shape.width > limit || shape.height > limit) fail('LIMIT', 'Environment exceeds device texture size');
  if (shape.cube && integer(device.limits.maxTextureArrayLayers, 1, 65536, 'device array layers') < 6)
    fail('LIMIT', 'Environment requires six cube array layers');
  const plan = planAnimationEnvironment({size, diffuseSize, lutSize, samples, maxSampleWork,
    panoramaHeight: shape.cube || shape.capture ? 0 : shape.height,
    maxTextureBytes: maxBytes, alignment: device.limits.minUniformBufferOffsetAlignment, maxDimension: limit});
  if (shape.sourceBytes + plan.textureBytes + plan.uniformBytes > maxBytes)
    fail('LIMIT', 'Panorama, filter uniforms and output maps exceed the old-plus-new budget');
  return plan;
}

// A usable backdrop need not fit a second upload plus the filtered maps.
// Decline optional lighting before allocating. Explicit maps keep strict errors.
export function canFilterBackground(device, shape, options) {
  try { environmentPlan(device, shape, options); return true; }
  catch (error) {
    if (error.code === 'THREE_ENVIRONMENT_LIMIT' || error.code === 'ANIMATION_ENVIRONMENT_LIMIT') return false;
    throw error;
  }
}

/** Own a filtered map, not a source Texture. maxBytes bounds transient panorama,
 * filter uniforms and output maps together; callers charge retained OLD maps
 * separately when replacing an owner. No sampling quality is silently reduced.
 */
export async function createGpuThreeEnvironment(device, texture, {
  three, maxBytes = 128 * 1024 * 1024, maxPixels = 16 * 1024 * 1024,
  size = 128, diffuseSize = 32, lutSize = 128, samples = 1024,
  maxSampleWork = 256 * 1024 * 1024, signal,
} = {}) {
  const shape = inspectThreeEnvironment(texture, three, {maxPixels});
  integer(maxBytes, 1, Number.MAX_SAFE_INTEGER, 'environment budget');
  if (signal !== undefined && (!signal || typeof signal.aborted !== 'boolean' ||
      typeof signal.addEventListener !== 'function' || typeof signal.removeEventListener !== 'function'))
    fail('OPTIONS', 'Expected AbortSignal');
  if (typeof device?.createTexture !== 'function' || typeof device.queue?.writeTexture !== 'function' ||
      typeof device.lost?.then !== 'function') fail('DEVICE', 'Expected a WebGPU device');
  const plan = environmentPlan(device, shape, {size, diffuseSize, lutSize, samples, maxSampleWork, maxBytes});
  if (signal?.aborted) fail('ABORTED', 'Environment preparation was aborted');
  const pixels = shape.capture || shape.imageCube || shape.imagePanorama ? null : shape.cube ? captureCube(shape) : capture(shape), lifetime = new AbortController();
  let input = null, map = null, terminal = null, disposed = false, rejectStop, releaseDeviceLoss = null;
  const stopped = new Promise((_, reject) => { rejectStop = reject; }); stopped.catch(() => {});
  function release() {
    releaseDeviceLoss?.(); releaseDeviceLoss = null;
    texture.removeEventListener('dispose', onSourceDispose);
    signal?.removeEventListener('abort', onAbort);
    lifetime.abort(); map?.dispose(); map = null; input?.destroy(); input = null;
  }
  function stop(error) { if (!terminal && !disposed) { terminal = error; rejectStop(error); release(); } }
  function onAbort() { stop(new ThreeEnvironmentError('ABORTED', 'Source environment lifetime was aborted')); }
  function onSourceDispose() { stop(new ThreeEnvironmentError('SOURCE_DISPOSED', 'Source panorama was disposed')); }
  function live() {
    if (disposed) fail('DISPOSED', 'Source environment is disposed');
    if (terminal) throw terminal;
    if (map?.failed || map?.disposed) { stop(new ThreeEnvironmentError('DEVICE', 'Filtered environment failed')); throw terminal; }
  }
  function check() {
    live();
    if (!same(shape.signature, inspectThreeEnvironment(texture, three, {maxPixels}).signature))
      fail('PREPARE', 'Source panorama changed; call prepare() to filter its current version');
  }
  texture.addEventListener('dispose', onSourceDispose);
  signal?.addEventListener('abort', onAbort, {once: true});
  releaseDeviceLoss = subscribeGpuDeviceLoss(device.lost,
    info => stop(new ThreeEnvironmentError('DEVICE', info?.message ?? 'GPU device lost')), stop);
  try {
    if (signal?.aborted) onAbort(); check();
    let error, errors = [];
    if (shape.capture || shape.imageCube || shape.imagePanorama) {
      const work = shape.imageCube || shape.imagePanorama ? uploadImageEnvironment(device, shape, three, maxPixels, lifetime.signal, check)
        : renderSceneCapture(device, shape, three, lifetime.signal);
      const capturing = work.then(value => {
        if (disposed || terminal) { value.destroy(); throw terminal ?? new ThreeEnvironmentError('DISPOSED', 'Environment is disposed'); }
        input = value; return value;
      });
      await Promise.race([capturing, stopped]);
    } else {
      device.pushErrorScope('out-of-memory'); device.pushErrorScope('validation');
      try {
        input = device.createTexture({label: 'f3d-source-environment', size: [shape.width, shape.height, shape.cube ? 6 : 1],
          dimension: '2d', format: 'rgba16float', mipLevelCount: 1, sampleCount: 1, usage: 2 | 4});
        device.queue.writeTexture({texture: input}, pixels,
          {bytesPerRow: shape.width * 8, ...(shape.cube ? {rowsPerImage: shape.height} : {})},
          [shape.width, shape.height, shape.cube ? 6 : 1]);
      } catch (cause) { error = cause; }
      const validation = device.popErrorScope(), oom = device.popErrorScope();
      errors = await Promise.race([Promise.all([validation, oom]), stopped]);
    }
    if (error) throw error;
    if (errors.some(Boolean)) fail('DEVICE', errors.find(Boolean).message ?? 'HDR upload failed');
    check();
    const constructing = createGpuAnimationEnvironment(device, input, {size, diffuseSize, lutSize, samples,
      maxTextureBytes: plan.textureBytes, maxSampleWork, signal: lifetime.signal}).then(value => {
      if (disposed || terminal) { value.dispose(); throw terminal ?? new ThreeEnvironmentError('DISPOSED', 'Environment is disposed'); }
      map = value; return value;
    });
    await Promise.race([constructing, stopped]); check();
    input.destroy(); input = null;
  } catch (error) { stop(error); throw error; }
  const owner = Object.freeze({source: texture, signature: shape.signature, plan,
    get allocatedBytes() { return (map?.textureBytes ?? 0) + (input ? shape.sourceBytes : 0); },
    get failed() { return terminal !== null || !!map?.failed; }, get disposed() { return disposed; },
    matches() { live(); return same(shape.signature, inspectThreeEnvironment(texture, three, {maxPixels}).signature); },
    check,
    sample(borrowedDevice) { live(); return map.sample(borrowedDevice); },
    async whenIdle() { live(); await Promise.race([map.whenIdle(), stopped]); live(); return owner; },
    dispose() { if (!disposed) { disposed = true; rejectStop(new ThreeEnvironmentError('DISPOSED', 'Source environment is disposed')); release(); } },
  });
  return owner;
}

/** Live source uniform values; no panorama filtering or pixel reads. */
export function threeEnvironmentDescriptor(owner, scene, three) {
  if (owner === null) return null;
  const intensity = scene.environmentIntensity, rotation = scene.environmentRotation;
  if (typeof intensity !== 'number' || intensity < 0 || !Number.isFinite(Math.fround(intensity)))
    fail('VALUE', 'Environment intensity must be finite, nonnegative f32');
  if (!rotation?.isEuler || !['XYZ', 'YXZ', 'ZXY', 'ZYX', 'YZX', 'XZY'].includes(rotation.order) ||
      [rotation.x, rotation.y, rotation.z].some(v => typeof v !== 'number' || !Number.isFinite(v)))
    fail('VALUE', 'Expected a finite source environment Euler rotation');
  const e = new three.Matrix4().makeRotationFromEuler(rotation).elements;
  // Transpose the orthonormal source rotation: world direction -> panorama.
  return {map: owner, intensity, rotation: [e[0], e[4], e[8], e[1], e[5], e[9], e[2], e[6], e[10]]};
}

/** Scene.environment applies to Standard materials, not Lambert/Phong/Toon.
 * Preserve global ordering by splitting only adjacent receiveEnvironment spans.
 * This composes with the shadow receiver wrapper; no additional scene traversal.
 */
export function withThreeEnvironmentReceivers(renderer, maxDraws = 1024) {
  integer(maxDraws, 1, Number.MAX_SAFE_INTEGER, 'draw capacity');
  let busy = false, terminal = null, drawCount = 0, drawCallCount = 0, colorPassCount = 0;
  function live() { if (terminal) throw terminal; if (renderer.disposed) fail('DISPOSED', 'Source color renderer is disposed'); }
  const owner = Object.freeze({
    addMesh(gpu, options) { live(); return renderer.addMesh(gpu, options); },
    addProgramMeshImmediate(gpu, options) { live(); return renderer.addProgramMeshImmediate(gpu, options); },
    get disposed() { return renderer.disposed; }, get failed() { return terminal !== null || renderer.failed; },
    get allocatedBytes() { return renderer.allocatedBytes; }, get bundleDiagnostics() { return renderer.bundleDiagnostics; },
    get drawCount() { return drawCount; }, get drawCallCount() { return drawCallCount; }, get colorPassCount() { return colorPassCount; },
    render(frame, continueScene = undefined) {
      live(); if (busy) fail('REENTRANT', 'Environment color submission cannot be reentered');
      if (!frame || !Array.isArray(frame.draws) || frame.draws.length > maxDraws) fail('LIMIT', 'Source color draw list exceeds capacity');
      const spans = [];
      for (const input of frame.draws) {
        if (!input || typeof input !== 'object' || typeof input.receiveEnvironment !== 'boolean')
          fail('FRAME', 'Expected an explicit environment receiver flag');
        const {receiveEnvironment, ...draw} = input;
        // Source programs (including the sky) bind their own lighting. A
        // leading run can share the first fixed draw's pass, and intervening
        // programs can stay in the preceding pass without moving any draws.
        let span = spans.at(-1);
        const enabled = draw.programUniforms !== undefined ? span?.enabled : receiveEnvironment && frame.environment != null;
        if (!span || (span.enabled !== undefined && span.enabled !== enabled)) {
          span = {enabled, draws: []};
          spans.push(span);
        } else if (span.enabled === undefined) span.enabled = enabled;
        span.draws.push(draw);
      }
      if (!spans.length) spans.push({enabled: false, draws: []});
      busy = true; let submitted = 0, calls = 0, passes = 0;
      try {
        for (const span of spans) {
          renderer.render({...frame, draws: span.draws, environment: span.enabled ? frame.environment : null,
            ...(submitted ? {loadOp: 'load', loadOps: undefined, depthLoadOp: 'load',
              ...(frame.stencilLoadOp !== undefined ? {stencilLoadOp: 'load'} : {})} : {})},
            spans.length === 1 ? continueScene : undefined);
          submitted++; calls += renderer.drawCallCount; passes += renderer.colorPassCount ?? 1;
        }
        drawCount = frame.draws.length; drawCallCount = calls; colorPassCount = passes; return owner;
      } catch (error) { if (submitted || renderer.failed) { terminal = error; renderer.dispose(); } throw error; }
      finally { busy = false; }
    },
    async whenIdle() { live(); await renderer.whenIdle(); live(); return owner; },
    dispose() { if (busy) fail('REENTRANT', 'Cannot dispose during color submission'); renderer.dispose(); },
  });
  return owner;
}
