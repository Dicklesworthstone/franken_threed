/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) Thin MRT
 * G-Buffer Packing, Per-Object Motion Vectors, Jimenez Multi-Bounce Colored AO,
 * Fresnel SSR Helpers, and Optional Cinematic Motion Blur.
 *
 * Baseline-compatible WebGPU MRT budget (28 bytes/sample <= 32 byte baseline):
 *   @location(0) rgba16float (8 B): Lit HDR scene radiance (RGB, alpha)
 *   @location(1) rgba16float (8 B): (octNormalView.xy, perceptualRoughness, metallic)
 *   @location(2) rgba16float (8 B): (linearAlbedo.rgb, packed5x5(indirectFrac, emissiveFrac))
 *   @location(3) rg16float   (4 B): Per-object screen-space velocity (curUV - prevUV)
 *                                    (cleared to sentinel (100.0, 100.0) for sky/unwritten pixels)
 *
 * Honesty note: strictly opt-in under non-parity visual presets; never active
 * under `--visual-preset parity`.
 */

export const GBUFFER_VISUAL_PRESET_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  presets: Object.freeze(['studio', 'cinematic']),
});

export const GBUFFER_MRT_FORMATS = Object.freeze([
  'rgba16float', // @location(0) Lit HDR radiance
  'rgba16float', // @location(1) Octahedral view normal + roughness + metalness
  'rgba16float', // @location(2) Diffuse albedo + exact f16-integer packed (indirectFrac, emissiveFrac)
  'rg16float',   // @location(3) Per-object screen-space motion vectors (cur_uv - prev_uv)
]);

/** Sentinel written by clear value into @location(3) motion attachment for background/sky pixels. */
export const GBUFFER_MOTION_SENTINEL = 100.0;

/**
 * Shared WGSL packing/unpacking & physical lighting composite primitives:
 * - Cigolle et al. (JCGT 2014) octahedral unit-vector encode/decode
 * - Exact IEEE-754 f16 lossless 5+5 bit packing of (indirectFrac, emissiveFrac) in [0..1023]
 * - Jimenez et al. (SIGGRAPH 2016) colored multi-bounce ambient occlusion
 * - Roughness-attenuated Schlick Fresnel for glossy SSR weighting
 */
export const GBUFFER_PACKING_WGSL = /* wgsl */ `
fn f3d_oct_wrap(v: vec2<f32>) -> vec2<f32> {
  let sx = select(-1.0, 1.0, v.x >= 0.0);
  let sy = select(-1.0, 1.0, v.y >= 0.0);
  return (vec2<f32>(1.0) - abs(v.yx)) * vec2<f32>(sx, sy);
}

fn f3d_oct_encode(n_in: vec3<f32>) -> vec2<f32> {
  let len = length(n_in);
  let n = select(vec3<f32>(0.0, 0.0, 1.0), n_in / len, len > 1e-6);
  let l1 = abs(n.x) + abs(n.y) + abs(n.z);
  var p = n.xy / max(l1, 1e-6);
  if (n.z < 0.0) {
    p = f3d_oct_wrap(p);
  }
  return p;
}

fn f3d_oct_decode(e: vec2<f32>) -> vec3<f32> {
  var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) {
    let w = f3d_oct_wrap(n.xy);
    n.x = w.x;
    n.y = w.y;
  }
  let len = length(n);
  return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len > 1e-6);
}

// Encodes two [0, 1] fractions into an exact integer in [0, 1023] (lossless in IEEE-754 f16!).
fn f3d_pack_light_split(indirect_frac: f32, emissive_frac: f32) -> f32 {
  let i5 = floor(clamp(indirect_frac, 0.0, 1.0) * 31.0 + 0.5);
  let e5 = floor(clamp(emissive_frac, 0.0, 1.0) * 31.0 + 0.5);
  return i5 * 32.0 + e5;
}

// Unpacks into vec3(indirect_frac, emissive_frac, direct_frac).
fn f3d_unpack_light_split(packed_f: f32) -> vec3<f32> {
  let packed = u32(round(clamp(packed_f, 0.0, 1023.0)));
  let ind = f32((packed >> 5u) & 31u) / 31.0;
  let emi = f32(packed & 31u) / 31.0;
  let dir = max(0.0, 1.0 - ind - emi);
  return vec3<f32>(ind, emi, dir);
}

// Jimenez et al. (SIGGRAPH 2016) Practical Realtime Strategies for Accurate Indirect Occlusion:
// recovers colored multi-bounce ambient light in crevices so white/colored surfaces do not turn muddy black.
fn f3d_jimenez_multibounce_ao(vis_in: f32, albedo_in: vec3<f32>) -> vec3<f32> {
  let vis = clamp(vis_in, 0.0, 1.0);
  let albedo = clamp(albedo_in, vec3<f32>(0.0), vec3<f32>(1.0));
  let a =  2.0404 * albedo - vec3<f32>(0.3324);
  let b = -4.7951 * albedo + vec3<f32>(0.6417);
  let c =  2.7552 * albedo + vec3<f32>(0.6903);
  let x = vec3<f32>(vis);
  return max(x, ((x * a + b) * x + c) * x);
}

// Roughness-attenuated Schlick Fresnel for specular IBL / Hi-Z SSR blending.
fn f3d_schlick_fresnel_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
  let ct = clamp(cos_theta, 0.0, 1.0);
  let max_f = max(vec3<f32>(1.0 - clamp(roughness, 0.0, 1.0)), f0);
  return f0 + (max_f - f0) * pow(1.0 - ct, 5.0);
}

// Computes exact unjittered screen-space motion vector (cur_uv - prev_uv) from clip positions.
fn f3d_clip_to_motion_uv(curr_clip: vec4<f32>, prev_clip: vec4<f32>) -> vec2<f32> {
  if (curr_clip.w <= 1e-5 || prev_clip.w <= 1e-5) {
    return vec2<f32>(2.0, 2.0);
  }
  let cur_ndc = curr_clip.xy / curr_clip.w;
  let prv_ndc = prev_clip.xy / prev_clip.w;
  let cur_uv = vec2<f32>(cur_ndc.x * 0.5 + 0.5, 0.5 - cur_ndc.y * 0.5);
  let prv_uv = vec2<f32>(prv_ndc.x * 0.5 + 0.5, 0.5 - prv_ndc.y * 0.5);
  return cur_uv - prv_uv;
}
`;

export const MOTION_MERGE_UNIFORM_BYTES = 16;

export function packMotionMergeUniforms({width = 1, height = 1, hasObjectMotion = true} = {}) {
  const buf = new ArrayBuffer(MOTION_MERGE_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  u32[0] = width >>> 0;
  u32[1] = height >>> 0;
  u32[2] = hasObjectMotion ? 1 : 0;
  u32[3] = 0;
  return buf;
}

/**
 * Merges per-object MRT motion vectors (`obj_motion`, sentinel >= 10.0 on sky/unwritten
 * pixels) with exact camera-velocity fallback (`cam_motion`) into one unified velocity field.
 * Buffer variant (for `executeFrame` compatibility).
 */
export const MOTION_MERGE_BUF_WGSL = /* wgsl */ `
struct MotionMergeParams {
  width: u32,
  height: u32,
  has_object_motion: u32,
  _pad0: u32,
}

@group(0) @binding(0) var<uniform> mp: MotionMergeParams;
@group(0) @binding(1) var<storage, read> obj_motion: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> cam_motion: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> merged_motion: array<vec2<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= mp.width || gid.y >= mp.height) { return; }
  let idx = gid.y * mp.width + gid.x;
  let cam_v = cam_motion[idx];
  if (mp.has_object_motion == 0u) {
    merged_motion[idx] = cam_v;
    return;
  }
  let obj_v = obj_motion[idx];
  let valid_obj = abs(obj_v.x) < 10.0 && abs(obj_v.y) < 10.0;
  merged_motion[idx] = select(cam_v, obj_v, valid_obj);
}
`;

/**
 * Texture-native variant merging `rg16float` MRT motion texture + camera velocity texture
 * directly into a `rg16float` / `rgba16float` storage texture.
 */
export const MOTION_MERGE_TEX_WGSL = /* wgsl */ `
struct MotionMergeParams {
  width: u32,
  height: u32,
  has_object_motion: u32,
  _pad0: u32,
}

@group(0) @binding(0) var<uniform> mp: MotionMergeParams;
@group(0) @binding(1) var obj_motion_tex: texture_2d<f32>;
@group(0) @binding(2) var cam_motion_tex: texture_2d<f32>;
@group(0) @binding(3) var merged_motion_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= mp.width || gid.y >= mp.height) { return; }
  let coord = vec2<i32>(gid.xy);
  let cam_v = textureLoad(cam_motion_tex, coord, 0).xy;
  var out_v = cam_v;
  if (mp.has_object_motion != 0u) {
    let obj_v = textureLoad(obj_motion_tex, coord, 0).xy;
    if (abs(obj_v.x) < 10.0 && abs(obj_v.y) < 10.0) {
      out_v = obj_v;
    }
  }
  textureStore(merged_motion_tex, coord, vec4<f32>(out_v, 0.0, 0.0));
}
`;

export const MOTION_BLUR_UNIFORM_BYTES = 32;

export function packMotionBlurUniforms({
  width = 1,
  height = 1,
  shutterScale = 0.35,
  maxRadiusPx = 12.0,
  minVelocityPx = 1.25,
  depthBias = 0.15,
} = {}) {
  const buf = new ArrayBuffer(MOTION_BLUR_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = width >>> 0;
  u32[1] = height >>> 0;
  f32[2] = Math.max(0.0, Math.min(2.0, shutterScale));
  f32[3] = Math.max(1.0, Math.min(32.0, maxRadiusPx));
  f32[4] = Math.max(0.1, minVelocityPx);
  f32[5] = Math.max(0.01, depthBias);
  f32[6] = 0.0;
  f32[7] = 0.0;
  return buf;
}

/**
 * Depth-aware 7-tap per-object directional motion blur (texture-native).
 * Skips stationary pixels (`vel_px < min_velocity_px`) in 1 branch for near-zero cost.
 */
export const OBJECT_MOTION_BLUR_TEX_WGSL = /* wgsl */ `
struct MotionBlurParams {
  width: u32,
  height: u32,
  shutter_scale: f32,
  max_radius_px: f32,
  min_velocity_px: f32,
  depth_bias: f32,
  _pad0: f32,
  _pad1: f32,
}

@group(0) @binding(0) var<uniform> mb: MotionBlurParams;
@group(0) @binding(1) var src_hdr: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
@group(0) @binding(3) var velocity_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var dst_hdr: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= mb.width || gid.y >= mb.height) { return; }
  let coord = vec2<i32>(gid.xy);
  let center = textureLoad(src_hdr, coord, 0);
  if (mb.shutter_scale <= 1e-4) {
    textureStore(dst_hdr, coord, center);
    return;
  }
  let dim = vec2<f32>(f32(mb.width), f32(mb.height));
  let vel_uv = textureLoad(velocity_tex, coord, 0).xy;
  let vel_px = vel_uv * dim * mb.shutter_scale;
  let speed_px = length(vel_px);
  if (!(speed_px > mb.min_velocity_px) || speed_px > max(dim.x, dim.y) * 0.5) {
    textureStore(dst_hdr, coord, center);
    return;
  }
  let clamped_px = vel_px * (min(speed_px, mb.max_radius_px) / speed_px);
  let step_uv = clamped_px / dim;
  let base_uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / dim;
  let z_c = textureLoad(linear_depth, coord, 0).x;

  var accum = center.rgb;
  var weight_sum = 1.0;
  for (var i: i32 = -3; i <= 3; i = i + 1) {
    if (i == 0) { continue; }
    let t = f32(i) / 3.0;
    let suv = clamp(base_uv + step_uv * t, vec2<f32>(0.0), vec2<f32>(1.0));
    let sc = vec2<i32>(clamp(suv * dim, vec2<f32>(0.0), dim - vec2<f32>(1.0)));
    let z_s = textureLoad(linear_depth, sc, 0).x;
    // Prevent stationary foreground silhouettes from bleeding into moving background
    let depth_w = select(0.25, 1.0, z_s <= z_c + mb.depth_bias * max(z_c, 1.0));
    let srgb = textureSampleLevel(src_hdr, linear_sampler, suv, 0.0).rgb;
    accum += max(srgb, vec3<f32>(0.0)) * depth_w;
    weight_sum += depth_w;
  }
  textureStore(dst_hdr, coord, vec4<f32>(accum / weight_sum, center.a));
}
`;

/**
 * Zero-GC per-object previous-world-matrix tracker for per-object motion vectors.
 * Newly observed objects return `curr` as `prev` on frame 0 (zero spawn jump).
 */
export class PrevTransformTracker {
  constructor() {
    this._prev = new WeakMap();
    this._currFrame = new WeakMap();
    this._frameId = 0;
  }

  /** Advance frame counter before collecting draw matrices for the new frame. */
  beginFrame() {
    this._frameId += 1;
  }

  /**
   * Returns a 16-element Float32Array previous world matrix for `object`,
   * updating the cached matrix with `currentMatrix16` for the NEXT frame.
   */
  getPreviousAndUpdate(object, currentMatrix16) {
    if (!object || !currentMatrix16 || currentMatrix16.length < 16) {
      return currentMatrix16;
    }
    let entry = this._prev.get(object);
    if (!entry) {
      const prev = new Float32Array(16);
      const curr = new Float32Array(16);
      prev.set(currentMatrix16.subarray ? currentMatrix16.subarray(0, 16) : currentMatrix16.slice(0, 16));
      curr.set(prev);
      entry = {prev, curr, lastFrame: this._frameId};
      this._prev.set(object, entry);
      return entry.prev;
    }
    if (entry.lastFrame !== this._frameId) {
      // Shift previous frame's `curr` into `prev`
      entry.prev.set(entry.curr);
      for (let i = 0; i < 16; i++) entry.curr[i] = currentMatrix16[i];
      entry.lastFrame = this._frameId;
    }
    return entry.prev;
  }
}

/** CPU reference helper matching `f3d_pack_light_split` / `f3d_unpack_light_split`. */
export function packLightSplitCpu(indirectFrac, emissiveFrac) {
  const i5 = Math.floor(Math.max(0, Math.min(1, indirectFrac)) * 31 + 0.5);
  const e5 = Math.floor(Math.max(0, Math.min(1, emissiveFrac)) * 31 + 0.5);
  return i5 * 32 + e5;
}

export function unpackLightSplitCpu(packedF) {
  const p = Math.round(Math.max(0, Math.min(1023, packedF)));
  const indirect = ((p >>> 5) & 31) / 31;
  const emissive = (p & 31) / 31;
  const direct = Math.max(0, 1 - indirect - emissive);
  return {indirect, emissive, direct};
}

/** CPU reference helper matching `f3d_jimenez_multibounce_ao`. */
export function jimenezMultiBounceAoCpu(vis, albedoRgb) {
  const x = Math.max(0, Math.min(1, vis));
  return albedoRgb.map(albedo => {
    const al = Math.max(0, Math.min(1, albedo));
    const a = 2.0404 * al - 0.3324;
    const b = -4.7951 * al + 0.6417;
    const c = 2.7552 * al + 0.6903;
    return Math.max(x, ((x * a + b) * x + c) * x);
  });
}
