/** GPU-resident, bounded HDR bloom for the explicit animation rendering route.
 * Linear scene -> bright extraction -> multiscale separable blur -> linear HDR.
 * No scene traversal, frame clock, CPU pixel readback, tone mapping or transfer.
 * Device/source/target remain borrowed. This is not UnrealBloomPass parity.
 */
import {dualKawaseF16Wgsl, resolveShaderF16Enabled} from "./gpu_vq_f16_governor.mjs";
import {scopedGpuOperation, subscribeGpuDeviceLoss, waitForGpuWork} from "./gpu_device_loss.mjs";

export class AnimationBloomError extends Error {
  constructor(code, message) {
    super(`${code}: ${message}`);
    this.name = "AnimationBloomError";
    this.code = code;
  }
}
const fail = (code, message) => {
  throw new AnimationBloomError(`ANIMATION_BLOOM_${code}`, message);
};
const object = (value, label) => {
  if (!value || typeof value !== "object" || Array.isArray(value))
    fail("OPTIONS", `Expected ${label}`);
  return value;
};
const integer = (value, min, max, label) => {
  if (!Number.isSafeInteger(value) || value < min || value > max) fail("LIMIT", `Invalid ${label}`);
  return value;
};
const scalar = (value, max, label) => {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > max)
    fail("VALUE", `Invalid ${label}`);
  return value;
};
const keys = (value, allowed) => {
  for (const key of Object.keys(value))
    if (!allowed.includes(key)) fail("OPTIONS", `Unknown option: ${key}`);
};
const SETTINGS = ["threshold", "softKnee", "strength"];
const DEFAULTS = Object.freeze({ threshold: 1, softKnee: 0.5, strength: 1 });
export function animationBloomSettings(input = {}, defaults = DEFAULTS) {
  object(input, "bloom settings");
  return Object.freeze({
    threshold: scalar(input.threshold ?? defaults.threshold, 65504, "threshold"),
    softKnee: scalar(input.softKnee ?? defaults.softKnee, 1, "softKnee"),
    strength: scalar(input.strength ?? defaults.strength, 64, "strength"),
  });
}

/** Exact owned texture payload accounting (two rgba16float images per level).
 * Ceil-halving includes odd border pixels; stop after reaching 1x1.
 * Does not include driver overhead, borrowed textures or JS/descriptor storage.
 */
export function animationBloomPlan(
  width,
  height,
  { levels = 5, maxBytes = 128 * 1024 * 1024, mode = "separable-box" } = {},
) {
  integer(width, 1, 32768, "width");
  integer(height, 1, 32768, "height");
  integer(levels, 1, 6, "levels");
  integer(maxBytes, 16, Number.MAX_SAFE_INTEGER, "maxBytes");
  if (!ANIMATION_BLOOM_MODES.includes(mode)) fail("OPTIONS", `Unknown bloom mode: ${mode}`);
  const bytesPerPixel = mode === "dual-kawase-karis" ? 8 : 16;
  const sizes = [];
  let textureBytes = 0;
  for (let level = 0; level < levels; level++) {
    width = Math.ceil(width / 2);
    height = Math.ceil(height / 2);
    textureBytes += width * height * bytesPerPixel;
    if (textureBytes + 16 > maxBytes) fail("LIMIT", "Bloom texture payload exceeds maxBytes");
    sizes.push(Object.freeze({ width, height }));
    if (width === 1 && height === 1) break;
  }
  return Object.freeze({
    sizes: Object.freeze(sizes),
    textureBytes,
    allocatedBytes: textureBytes + 16,
  });
}

const VERTEX = /* wgsl */ `
@vertex fn vertex_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
`;
const INFO = "struct BloomInfo { threshold: f32, knee: f32, strength: f32, levels: u32 }";

// Each mip doubles the radius. Geometric decay across levels gives an
// inverse-power tail in screen space. Only the warm halation has a threshold.
export const CINEMATIC_HALO_WGSL = /* wgsl */ `
${INFO}
@group(0) @binding(0) var<uniform> info: BloomInfo;
@group(0) @binding(1) var radiance: texture_2d<f32>;
@group(0) @binding(2) var bilinear: sampler;
@group(0) @binding(3) var glow: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(glow);
  if (any(id.xy >= size)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
  var sum = vec4f(0);
  var weight = 1.0;
  for (var i = 0u; i < info.levels; i++) {
    let c = textureSampleLevel(radiance, bilinear, uv, f32(i)).rgb;
    let hot = max(dot(c, vec3f(0.2126, 0.7152, 0.0722)) - 6.0, 0.0);
    sum += weight * vec4f(c + hot * vec3f(0.16, 0.018, 0.006), 1);
    weight *= 0.70710678;
  }
  textureStore(glow, id.xy, vec4f(0.12 * sum.rgb / sum.w, 1));
}
`;
const LOAD = /* wgsl */ `
fn pixel(image: texture_2d<f32>, p: vec2<i32>) -> vec4<f32> {
  return textureLoad(image, clamp(p, vec2<i32>(0), vec2<i32>(textureDimensions(image)) - vec2<i32>(1)), 0);
}
`;
export const ANIMATION_BLOOM_FILTER_WGSL = /* wgsl */ `
${INFO}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> info: BloomInfo;
${VERTEX}
${LOAD}
fn bright(color: vec3<f32>) -> vec3<f32> {
  let c = max(color, vec3<f32>(0.0));
  let luminance = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  var soft = 0.0;
  if (info.knee > 0.0) {
    let x = clamp(luminance - info.threshold + info.knee, 0.0, 2.0 * info.knee);
    soft = x * x / (4.0 * info.knee);
  }
  return c * (max(luminance - info.threshold, soft) / max(luminance, 1e-5));
}
@fragment fn extract_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  let q = vec2<i32>(p.xy) * 2;
  // Extract before downsampling so a bright subpixel is not thresholded away.
  let c = bright(pixel(source, q).rgb) + bright(pixel(source, q + vec2<i32>(1,0)).rgb)
        + bright(pixel(source, q + vec2<i32>(0,1)).rgb) + bright(pixel(source, q + vec2<i32>(1,1)).rgb);
  return vec4<f32>(c * 0.25, 1.0);
}
@fragment fn downsample_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  let q = vec2<i32>(p.xy) * 2;
  let c = pixel(source, q).rgb + pixel(source, q + vec2<i32>(1,0)).rgb
        + pixel(source, q + vec2<i32>(0,1)).rgb + pixel(source, q + vec2<i32>(1,1)).rgb;
  return vec4<f32>(c * 0.25, 1.0);
}
fn blurred(p: vec2<i32>, axis: vec2<i32>) -> vec4<f32> {
  let c = pixel(source, p - 2 * axis).rgb + 4.0 * pixel(source, p - axis).rgb
        + 6.0 * pixel(source, p).rgb + 4.0 * pixel(source, p + axis).rgb + pixel(source, p + 2 * axis).rgb;
  return vec4<f32>(c * 0.0625, 1.0);
}
@fragment fn horizontal_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  return blurred(vec2<i32>(p.xy), vec2<i32>(1,0));
}
@fragment fn vertical_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  return blurred(vec2<i32>(p.xy), vec2<i32>(0,1));
}
`;
export const ANIMATION_BLOOM_MODES = Object.freeze(["separable-box", "dual-kawase-karis"]);

/**
 * Jimenez (CoD:AW 2014) 13-tap Karis-weighted bright-extract downsample +
 * 13-tap overlapping downsample + 9-tap tent upsample for Dual-Kawase HDR bloom.
 * Eliminates 1-pixel specular fireflies and cuts render-pass count by ~37.5%
 * compared to 2x2 box + 2-pass separable blur.
 */
export const ANIMATION_BLOOM_DUAL_KAWASE_WGSL = /* wgsl */ `
${INFO}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> info: BloomInfo;
${VERTEX}
${LOAD}
fn f3d_luma(c: vec3<f32>) -> f32 {
  return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}
fn karis_weight(c: vec3<f32>) -> f32 {
  return 1.0 / (1.0 + f3d_luma(c));
}
fn karis_avg4(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
  let wa = karis_weight(a);
  let wb = karis_weight(b);
  let wc = karis_weight(c);
  let wd = karis_weight(d);
  return (a * wa + b * wb + c * wc + d * wd) / max(wa + wb + wc + wd, 1e-5);
}
fn bright(color: vec3<f32>) -> vec3<f32> {
  let c = max(color, vec3<f32>(0.0));
  let luminance = f3d_luma(c);
  var soft = 0.0;
  if (info.knee > 0.0) {
    let x = clamp(luminance - info.threshold + info.knee, 0.0, 2.0 * info.knee);
    soft = x * x / (4.0 * info.knee);
  }
  return c * (max(luminance - info.threshold, soft) / max(luminance, 1e-5));
}
fn sample_bilinear(img: texture_2d<f32>, uv: vec2<f32>) -> vec3<f32> {
  let dims = vec2<f32>(textureDimensions(img));
  let q = uv * dims - vec2<f32>(0.5);
  let lo = vec2<i32>(floor(q));
  let f = fract(q);
  return mix(
    mix(pixel(img, lo).rgb, pixel(img, lo + vec2<i32>(1, 0)).rgb, f.x),
    mix(pixel(img, lo + vec2<i32>(0, 1)).rgb, pixel(img, lo + vec2<i32>(1, 1)).rgb, f.x),
    f.y
  );
}
@fragment fn karis_extract_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  let dst_dims = max(vec2<f32>(textureDimensions(source)) * 0.5, vec2<f32>(1.0));
  let uv = p.xy / dst_dims;
  let t = 1.0 / vec2<f32>(textureDimensions(source));
  // 13-tap Jimenez filter pattern (a..m)
  let a = bright(sample_bilinear(source, uv + vec2<f32>(-2.0, -2.0) * t));
  let b = bright(sample_bilinear(source, uv + vec2<f32>( 0.0, -2.0) * t));
  let c = bright(sample_bilinear(source, uv + vec2<f32>( 2.0, -2.0) * t));
  let d = bright(sample_bilinear(source, uv + vec2<f32>(-1.0, -1.0) * t));
  let e = bright(sample_bilinear(source, uv + vec2<f32>( 1.0, -1.0) * t));
  let f = bright(sample_bilinear(source, uv + vec2<f32>(-2.0,  0.0) * t));
  let g = bright(sample_bilinear(source, uv));
  let h = bright(sample_bilinear(source, uv + vec2<f32>( 2.0,  0.0) * t));
  let i = bright(sample_bilinear(source, uv + vec2<f32>(-1.0,  1.0) * t));
  let j = bright(sample_bilinear(source, uv + vec2<f32>( 1.0,  1.0) * t));
  let k = bright(sample_bilinear(source, uv + vec2<f32>(-2.0,  2.0) * t));
  let l = bright(sample_bilinear(source, uv + vec2<f32>( 0.0,  2.0) * t));
  let m = bright(sample_bilinear(source, uv + vec2<f32>( 2.0,  2.0) * t));

  // 5 overlapping 2x2 sub-quads using true per-sample Karis luma average
  // (suppresses isolated 1-pixel HDR fireflies while preserving uniform bright regions).
  let g0 = karis_avg4(d, e, i, j);
  let g1 = karis_avg4(a, b, f, g);
  let g2 = karis_avg4(b, c, g, h);
  let g3 = karis_avg4(f, g, k, l);
  let g4 = karis_avg4(g, h, l, m);

  let color = g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
  // Alpha is unused by the filters and preserved by additive upsampling.
  // 1 + 3/4 half ULP distinguishes a truncating attachment from nearest.
  return vec4<f32>(min(color, vec3<f32>(65504.0)), 1.000732421875);
}
@fragment fn kawase_downsample_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  let dst_dims = max(vec2<f32>(textureDimensions(source)) * 0.5, vec2<f32>(1.0));
  let uv = p.xy / dst_dims;
  let t = 1.0 / vec2<f32>(textureDimensions(source));
  let a = sample_bilinear(source, uv + vec2<f32>(-2.0, -2.0) * t);
  let b = sample_bilinear(source, uv + vec2<f32>( 0.0, -2.0) * t);
  let c = sample_bilinear(source, uv + vec2<f32>( 2.0, -2.0) * t);
  let d = sample_bilinear(source, uv + vec2<f32>(-1.0, -1.0) * t);
  let e = sample_bilinear(source, uv + vec2<f32>( 1.0, -1.0) * t);
  let f = sample_bilinear(source, uv + vec2<f32>(-2.0,  0.0) * t);
  let g = sample_bilinear(source, uv);
  let h = sample_bilinear(source, uv + vec2<f32>( 2.0,  0.0) * t);
  let i = sample_bilinear(source, uv + vec2<f32>(-1.0,  1.0) * t);
  let j = sample_bilinear(source, uv + vec2<f32>( 1.0,  1.0) * t);
  let k = sample_bilinear(source, uv + vec2<f32>(-2.0,  2.0) * t);
  let l = sample_bilinear(source, uv + vec2<f32>( 0.0,  2.0) * t);
  let m = sample_bilinear(source, uv + vec2<f32>( 2.0,  2.0) * t);
  var color = g * 0.125;
  color += (a + c + k + m) * 0.03125;
  color += (b + f + h + l) * 0.0625;
  color += (d + e + i + j) * 0.125;
  return vec4<f32>(min(max(color, vec3<f32>(0.0)), vec3<f32>(65504.0)), 1.0);
}
@fragment fn kawase_upsample_tent_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  let src_dims = vec2<f32>(textureDimensions(source));
  let dst_dims = max(src_dims * 2.0, vec2<f32>(1.0));
  let uv = p.xy / dst_dims;
  let t = 1.0 / src_dims;
  // 9-tap tent filter: [1 2 1; 2 4 2; 1 2 1] / 16
  var color = sample_bilinear(source, uv + vec2<f32>(-1.0, -1.0) * t);
  color += sample_bilinear(source, uv + vec2<f32>( 0.0, -1.0) * t) * 2.0;
  color += sample_bilinear(source, uv + vec2<f32>( 1.0, -1.0) * t);
  color += sample_bilinear(source, uv + vec2<f32>(-1.0,  0.0) * t) * 2.0;
  color += sample_bilinear(source, uv) * 4.0;
  color += sample_bilinear(source, uv + vec2<f32>( 1.0,  0.0) * t) * 2.0;
  color += sample_bilinear(source, uv + vec2<f32>(-1.0,  1.0) * t);
  color += sample_bilinear(source, uv + vec2<f32>( 0.0,  1.0) * t) * 2.0;
  color += sample_bilinear(source, uv + vec2<f32>( 1.0,  1.0) * t);
  return vec4<f32>(min(color * (1.0 / 16.0), vec3<f32>(65504.0)), 1.0);
}
`;

const BILINEAR_WGSL = /* wgsl */ `
${LOAD}
fn bilinear(image: texture_2d<f32>, uv: vec2<f32>) -> vec3<f32> {
  let q = uv * vec2<f32>(textureDimensions(image)) - vec2<f32>(0.5);
  let lo = vec2<i32>(floor(q)); let f = fract(q);
  return mix(mix(pixel(image, lo).rgb, pixel(image, lo + vec2<i32>(1,0)).rgb, f.x),
             mix(pixel(image, lo + vec2<i32>(0,1)).rgb, pixel(image, lo + vec2<i32>(1,1)).rgb, f.x), f.y);
}
`;

// Both exposure and output must see the same post-bloom radiance. Preserve
// the old rgba16float boundary without storing a full-resolution intermediate.
export const BLOOM_RECOMBINE_WGSL = /* wgsl */ `
${BILINEAR_WGSL}
${INFO}
@group(0) @binding(3) var bloom_mip: texture_2d<f32>;
@group(0) @binding(4) var<uniform> bloom_info: BloomInfo;
fn bloom_store(color: vec3<f32>) -> vec3<f32> {
  let c = min(color, vec3<f32>(65504.0));
  if (textureLoad(bloom_mip, vec2<i32>(0), 0).a > 1.0) { return quantizeToF16(c); }
  // Nonnegative binary16 normal values keep 10 fraction bits. Below
  // 2^-14 the spacing is fixed at 2^-24.
  let normal = bitcast<vec3<f32>>(bitcast<vec3<u32>>(c) & vec3<u32>(0xffffe000u));
  return select(normal, floor(c * 16777216.0) / 16777216.0, c < vec3<f32>(0.00006103515625));
}
fn f3d_bloom_pixel(image: texture_2d<f32>, coord: vec2<i32>) -> vec4<f32> {
  let scene = textureLoad(image, coord, 0);
  let uv = (vec2<f32>(coord) + 0.5) / vec2<f32>(textureDimensions(image));
  let color = max(scene.rgb, vec3<f32>(0.0)) + bilinear(bloom_mip, uv) * bloom_info.strength;
  return vec4<f32>(bloom_store(color), scene.a);
}
`;

export function animationBloomCompositeWgsl(levels) {
  integer(levels, 1, 6, "levels");
  const bindings = Array.from(
    { length: levels },
    (_, i) => `@group(0) @binding(${i + 2}) var bloom${i}: texture_2d<f32>;`,
  ).join("\n");
  const samples = Array.from(
    { length: levels },
    (_, i) => `if (info.levels > ${i}u) { glow += bilinear(bloom${i}, uv); }`,
  ).join("\n  ");
  return /* wgsl */ `
${INFO}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> info: BloomInfo;
${bindings}
${VERTEX}
${BILINEAR_WGSL}
@fragment fn composite_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  let scene = textureLoad(source, vec2<i32>(p.xy), 0);
  if (info.strength == 0.0) { return scene; }
  let uv = p.xy / vec2<f32>(textureDimensions(source));
  var glow = vec3<f32>(0.0);
  ${samples}
  let color = max(scene.rgb, vec3<f32>(0.0)) + glow * (info.strength / f32(info.levels));
  // Explicit half-float storage boundary, not a display tone operator.
  return vec4<f32>(min(color, vec3<f32>(65504.0)), scene.a);
}
`;
}

/** Reusable bloom stages with one queue submission per render().
 * Source: single-sample linear rgba16float/rgba8unorm/bgra8unorm with TEXTURE_BINDING.
 * Target: distinct, equally sized rgba16float with RENDER_ATTACHMENT.
 * Input radiance must be finite. Alpha is preserved, not spread with the glow;
 * opaque scenes are the supported presentation profile. No implicit sRGB decode.
 * maxBytes bounds texture payload + uniform, including old/new overlap on resize.
 * whenIdle() observes both scoped validation and completion of submitted work.
 */
export async function createGpuAnimationBloom(device, options = {}) {
  object(options, "bloom options");
  keys(options, [...SETTINGS, "levels", "maxBytes", "mode", "shaderF16", "nativeFiltering", "signal"]);
  const mode = options.mode ?? "separable-box";
  if (!ANIMATION_BLOOM_MODES.includes(mode)) fail("OPTIONS", `Unknown bloom mode: ${mode}`);
  const dualKawase = mode === "dual-kawase-karis";
  const usingShaderF16 = dualKawase && resolveShaderF16Enabled(device, options.shaderF16 ?? "auto");
  // Only opt in for nonnegative HDR. General inputs need a per-texel clamp.
  if (options.nativeFiltering !== undefined && typeof options.nativeFiltering !== "boolean")
    fail("OPTIONS", "Expected boolean nativeFiltering");
  const nativeFiltering = usingShaderF16 && options.nativeFiltering === true;
  const levels = integer(options.levels ?? 5, 1, 6, "levels");
  // Leave room for both a four-tap half-float sum and additive upsampling
  // through every level. Undo the power-of-two scaling once at recombination.
  const headroom = usingShaderF16 ? (levels > 4 ? 8 : 4) : 1;
  const maxBytes = integer(
    options.maxBytes ?? 128 * 1024 * 1024,
    16,
    Number.MAX_SAFE_INTEGER,
    "maxBytes",
  );
  const defaults = animationBloomSettings(options),
    signal = options.signal;
  if (
    signal !== undefined &&
    (!signal ||
      typeof signal.addEventListener !== "function" ||
      typeof signal.removeEventListener !== "function")
  )
    fail("OPTIONS", "Expected an AbortSignal");
  const aborted = () => {
    if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");
  };
  aborted();
  for (const name of [
    ...(nativeFiltering ? ["createSampler"] : []),
    "createTexture",
    "createBuffer",
    "createShaderModule",
    "createBindGroupLayout",
    "createPipelineLayout",
    "createRenderPipelineAsync",
    "createBindGroup",
    "createCommandEncoder",
    "pushErrorScope",
    "popErrorScope",
  ]) {
    if (typeof device?.[name] !== "function") fail("DEVICE", `Missing WebGPU ${name}`);
  }
  for (const name of ["writeBuffer", "submit", "onSubmittedWorkDone"])
    if (typeof device.queue?.[name] !== "function") fail("DEVICE", `Missing WebGPU queue.${name}`);
  if (device.limits?.maxSampledTexturesPerShaderStage < levels + 1)
    fail("DEVICE", "Insufficient sampled texture bindings");
  let uniform,
    pack,
    filterLayout,
    bloomSampler,
    compositeLayout,
    pipelines,
    disposed = false,
    terminal = null,
    busy = false;
  let validation = Promise.resolve(),
    version = 0,
    lastRender = null;
  let rejectStop, releaseDeviceLoss;
  const stopped = new Promise((_, reject) => {
    rejectStop = reject;
  });
  stopped.catch(() => {});
  const destroyPack = (value) => {
    for (const texture of value?.textures ?? []) texture.destroy();
  };
  function release() {
    releaseDeviceLoss?.();
    releaseDeviceLoss = undefined;
    destroyPack(pack);
    pack = undefined;
    uniform?.destroy();
    uniform = undefined;
    pipelines = undefined;
  }
  function stop(error) {
    if (!disposed && !terminal) {
      terminal = error;
      release();
      rejectStop(error);
    }
  }
  function live() {
    if (terminal) throw terminal;
    if (disposed) fail("DISPOSED", "Bloom is disposed");
  }
  function checked(operation) {
    live();
    try {
      const {value, checks} = scopedGpuOperation(device, operation, (error) =>
        fail("GPU", error.message ?? "GPU bloom failure"));
      validation = Promise.all([validation, ...checks]).then(() => {});
      validation.catch(stop);
      return value;
    } catch (error) {
      stop(error);
      throw error;
    }
  }
  if (device.lost && typeof device.lost.then === "function")
    releaseDeviceLoss = subscribeGpuDeviceLoss(device.lost,
      (info) =>
        stop(
          new AnimationBloomError("ANIMATION_BLOOM_DEVICE_LOST", info?.message ?? "Device lost"),
        ),
      stop,
    );
  const onAbort = () => stop(signal.reason ?? new DOMException("Aborted", "AbortError"));
  signal?.addEventListener("abort", onAbort, { once: true });
  try {
    const compiled = checked(() => {
      const textureEntry = (binding) => ({
        binding,
        visibility: 2,
        texture: { sampleType: "unfilterable-float", viewDimension: "2d" },
      });
      const base = [
        textureEntry(0),
        { binding: 1, visibility: 2, buffer: { type: "uniform", minBindingSize: 16 } },
      ];
      const compositeLevels = dualKawase ? 1 : levels;
      if (nativeFiltering) {
        bloomSampler = device.createSampler({ minFilter: "linear", magFilter: "linear" });
      }
      filterLayout = device.createBindGroupLayout({
        entries: nativeFiltering ? [
          { binding: 0, visibility: 2, texture: { sampleType: "float" } },
          base[1],
          { binding: 2, visibility: 2, sampler: { type: "filtering" } },
        ] : base,
      });
      compositeLayout = device.createBindGroupLayout({
        entries: [...base, ...Array.from({ length: compositeLevels }, (_, i) => textureEntry(i + 2))],
      });
      const module = device.createShaderModule({
        label: dualKawase
          ? (usingShaderF16 ? "Animation bloom dual-kawase-karis (f16)" : "Animation bloom dual-kawase-karis")
          : "Animation bloom filters",
        code: dualKawase
          ? (usingShaderF16 ? dualKawaseF16Wgsl(nativeFiltering) : ANIMATION_BLOOM_DUAL_KAWASE_WGSL)
          : ANIMATION_BLOOM_FILTER_WGSL,
      });
      const composite = device.createShaderModule({
        label: "Animation bloom composite",
        code: animationBloomCompositeWgsl(compositeLevels),
      });
      const make = (module, entryPoint, layout, additive = false) =>
        device.createRenderPipelineAsync({
          label: `Animation bloom ${entryPoint}`,
          layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
          vertex: { module, entryPoint: "vertex_main" },
          fragment: {
            module,
            entryPoint,
            ...(usingShaderF16 && entryPoint === "karis_extract_main"
              ? { constants: { extract_scale: 1 / headroom } } : {}),
            targets: [
              additive
                ? {
                    format: "rgba16float",
                    blend: {
                      color: { operation: "add", srcFactor: "one", dstFactor: "one" },
                      alpha: { operation: "add", srcFactor: "zero", dstFactor: "one" },
                    },
                  }
                : { format: "rgba16float" },
            ],
          },
          primitive: { topology: "triangle-list" },
        });
      const filterEntries = dualKawase
        ? [
            ["karis_extract_main", false],
            ["kawase_downsample_main", false],
            ["kawase_upsample_tent_main", true],
            ["kawase_upsample_tent_main", false],
          ]
        : [
            ["extract_main", false],
            ["downsample_main", false],
            ["horizontal_main", false],
            ["vertical_main", false],
          ];
      return Promise.all(
        filterEntries
          .map(([entry, additive]) => make(module, entry, filterLayout, additive))
          .concat(make(composite, "composite_main", compositeLayout)),
      );
    });
    pipelines = await waitForGpuWork(compiled, stopped);
    await waitForGpuWork(validation, stopped);
    live();
    aborted();
    checked(() => {
      uniform = device.createBuffer({
        label: "Animation bloom parameters",
        size: 16,
        usage: 8 | 64,
      });
    });
    await waitForGpuWork(validation, stopped);
    live();
    aborted();
  } catch (error) {
    stop(error);
    release();
    throw error;
  } finally {
    signal?.removeEventListener("abort", onAbort);
  }

  const view = (texture) =>
    texture.createView({
      dimension: "2d",
      baseMipLevel: 0,
      mipLevelCount: 1,
      baseArrayLayer: 0,
      arrayLayerCount: 1,
    });
  const group = (layout, views) =>
    device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: views[0] },
        { binding: 1, resource: { buffer: uniform, size: 16 } },
        ...(nativeFiltering && layout === filterLayout ? [{ binding: 2, resource: bloomSampler }] : []),
        ...views.slice(1).map((resource, i) => ({ binding: i + 2, resource })),
      ],
    });
  function allocate(width, height, plan) {
    const next = {
      width,
      height,
      bytes: plan.textureBytes,
      textures: [],
      stages: [],
      source: null,
      extract: null,
      composite: null,
    };
    try {
      for (const size of plan.sizes) {
        const texturesPerStage = dualKawase ? 1 : 2;
        const pair = [];
        for (let i = 0; i < texturesPerStage; i++) {
          const texture = device.createTexture({
            label: `Animation bloom ${size.width}x${size.height}`,
            size,
            format: "rgba16float",
            usage: 4 | 16,
          });
          next.textures.push(texture);
          pair.push(view(texture));
        }
        const previous = next.stages.at(-1);
        next.stages.push({
          a: pair[0],
          b: pair[1] ?? null,
          horizontal: group(filterLayout, [pair[0]]),
          vertical: pair[1] ? group(filterLayout, [pair[1]]) : null,
          downsample: previous ? group(filterLayout, [previous.a]) : null,
        });
      }
      next.recombine = {view: next.stages[0].a, uniform};
      return next;
    } catch (error) {
      destroyPack(next);
      throw error;
    }
  }
  function texture(value, label, usage) {
    object(value, label);
    const limit = Math.min(device.limits?.maxTextureDimension2D ?? 8192, 32768);
    const width = integer(value.width, 1, limit, `${label} width`),
      height = integer(value.height, 1, limit, `${label} height`);
    if (
      value.dimension !== "2d" ||
      value.depthOrArrayLayers !== 1 ||
      value.sampleCount !== 1 ||
      !Number.isInteger(value.usage) ||
      (value.usage & usage) !== usage ||
      typeof value.createView !== "function"
    )
      fail("TEXTURE", `Invalid ${label} storage, usage or samples`);
    return { value, width, height, format: value.format };
  }
  function pass(encoder, target, pipeline, bindings, loadOp = "clear") {
    const p = encoder.beginRenderPass({
      label: pipeline.label ?? "Animation bloom",
      colorAttachments: [
        { view: target, loadOp, storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } },
      ],
    });
    p.setPipeline(pipeline);
    p.setBindGroup(0, bindings);
    p.draw(3);
    p.end();
  }
  const result = Object.freeze({
    defaults,
    levels,
    mode,
    usingShaderF16,
    nativeFiltering,
    get version() {
      return version;
    },
    get lastRender() {
      return lastRender;
    },
    get allocatedBytes() {
      return uniform ? 16 + (pack?.bytes ?? 0) : 0;
    },
    get disposed() {
      return disposed;
    },
    get failed() {
      return terminal !== null;
    },
    // The HDR owner appends one fixed-preset pyramid before its final output
    // submission. Standalone renders still submit immediately.
    encode(encoder, source) {
      if (!encoder || !dualKawase || !defaults.strength) fail("OPTIONS", "Expected an encoder and active Dual-Kawase bloom");
      return render({ source }, encoder);
    },
    render(frame) {
      return render(frame);
    },
    async whenIdle(fence) {
      live();
      if (busy) fail("REENTRANT", "Cannot await during a bloom operation");
      try {
        await waitForGpuWork(Promise.all([
          validation,
          fence?.device === device ? fence.done : device.queue.onSubmittedWorkDone(),
        ]), stopped);
        live();
        return result;
      } catch (error) {
        stop(error);
        throw error;
      }
    },
    dispose() {
      if (busy) fail("REENTRANT", "Cannot dispose during a bloom operation");
      if (!disposed) {
        disposed = true;
        release();
        rejectStop(new AnimationBloomError("ANIMATION_BLOOM_DISPOSED", "Bloom is disposed"));
      }
    },
  });
  function render(frame, pendingEncoder) {
      live();
      if (busy) fail("REENTRANT", "Bloom operation cannot be reentered");
      busy = true;
      try {
        object(frame, "bloom frame");
        keys(frame, ["source", "target", ...SETTINGS]);
        const source = texture(frame.source, "source", 4),
          target = pendingEncoder ? null : texture(frame.target, "target", 16);
        const settings = animationBloomSettings(frame, defaults);
        if (
          !["rgba16float", "rgba8unorm", "bgra8unorm"].includes(source.format) ||
          (target && target.format !== "rgba16float")
        )
          fail("FORMAT", "Bloom requires linear source and rgba16float target");
        if (target && (
          source.value === target.value ||
          source.width !== target.width ||
          source.height !== target.height
        ))
          fail("TEXTURE", "Source/target must be distinct and equally sized");
        const enabled = settings.strength > 0;
        const resize =
          enabled && (!pack || pack.width !== source.width || pack.height !== source.height);
        const plan = resize
          ? animationBloomPlan(source.width, source.height, { levels, maxBytes, mode })
          : null;
        if (resize && plan.allocatedBytes + (pack?.bytes ?? 0) > maxBytes)
          fail("LIMIT", "Bloom resize old/new overlap exceeds maxBytes");
        checked(() => {
          if (resize) {
            const next = allocate(source.width, source.height, plan);
            destroyPack(pack);
            pack = next;
          }
          const compositeLevels = dualKawase ? 1 : levels;
          let composite;
          if (enabled) {
            if (pack.source !== source.value) {
              const sourceView = view(source.value);
              const extract = group(filterLayout, [sourceView]);
              if (target) composite = group(
                compositeLayout,
                dualKawase
                  ? [sourceView, pack.stages[0].a]
                  : [
                      sourceView,
                      ...Array.from(
                        { length: levels },
                        (_, i) => pack.stages[Math.min(i, pack.stages.length - 1)].a,
                      ),
                    ],
              );
              pack.source = source.value;
              pack.extract = extract;
              pack.composite = composite;
            } else {
              composite = pack.composite;
              if (target && !composite)
                composite = pack.composite = group(compositeLayout, [view(source.value), pack.stages[0].a]);
            }
          } else {
            const sourceView = view(source.value);
            composite = group(compositeLayout, Array(compositeLevels + 1).fill(sourceView));
          }
          const bytes = new ArrayBuffer(16),
            data = new DataView(bytes);
          data.setFloat32(0, settings.threshold, true);
          data.setFloat32(4, settings.threshold * settings.softKnee, true);
          // Dual-Kawase upsample already accumulates all N pyramid levels into stage[0].a;
          // divide strength by N and sample only bloom0 once so energy matches without multi-counting.
          data.setFloat32(
            8,
            dualKawase && enabled ? settings.strength * headroom / pack.stages.length : settings.strength,
            true,
          );
          data.setUint32(12, enabled ? (dualKawase ? 1 : pack.stages.length) : 0, true);
          device.queue.writeBuffer(uniform, 0, bytes);
          const encoder = pendingEncoder ?? device.createCommandEncoder({ label: "Animation bloom frame" });
          if (enabled) {
            if (dualKawase) {
              // Downsample chain: level 0 uses Karis-weighted 13-tap extract;
              // levels 1..N-1 use 13-tap overlapping downsample.
              for (let i = 0; i < pack.stages.length; i++) {
                const stage = pack.stages[i];
                pass(
                  encoder,
                  stage.a,
                  pipelines[i === 0 ? 0 : 1],
                  i === 0 ? pack.extract : stage.downsample,
                  "clear",
                );
              }
              // Additive 9-tap tent upsample back up the pyramid.
              for (let i = pack.stages.length - 1; i > 0; i--) {
                pass(encoder, pack.stages[i - 1].a, pipelines[2], pack.stages[i].horizontal, "load");
              }
            } else {
              for (let i = 0; i < pack.stages.length; i++) {
                const stage = pack.stages[i];
                pass(
                  encoder,
                  stage.a,
                  pipelines[i === 0 ? 0 : 1],
                  i === 0 ? pack.extract : stage.downsample,
                );
                pass(encoder, stage.b, pipelines[2], stage.horizontal);
                pass(encoder, stage.a, pipelines[3], stage.vertical);
              }
            }
          }
          if (target) {
            pass(encoder, view(target.value), pipelines[4], composite);
            device.queue.submit([encoder.finish()]);
          }
        });
        version++;
        const stagePasses = enabled
          ? dualKawase
            ? pack.stages.length + Math.max(0, pack.stages.length - 1) + 1
            : 3 * pack.stages.length + 1
          : 1;
        lastRender = Object.freeze({
          version,
          width: source.width,
          height: source.height,
          levels: enabled ? pack.stages.length : 0,
          passes: stagePasses - (pendingEncoder ? 1 : 0),
          mode,
          settings,
        });
        return pendingEncoder ? pack.recombine : result;
      } finally {
        busy = false;
      }
  }
  return result;
}
