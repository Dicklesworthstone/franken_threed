/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) Zero-Ingress
 * 2D Texture-Native Fused Compute Visual Quality Pipeline + TSR Render Scaling.
 *
 * Eliminates the flat storage-buffer round-trip (`TEXTURE_INGRESS_WGSL` +
 * `BUFFER_TO_TEXTURE_BLIT_WGSL`) by operating natively on 2D `GPUTexture`s
 * (`texture_2d<f32>`, `texture_storage_2d<rgba16float|r32float, write>`) with
 * hardware bilinear `GPUSampler` filtering, 2D texture cache locality, and AFBC:
 *   1. Hardware depth linearization (inline for 1x canvas, explicit resolve for MSAA)
 *   2. Single-Pass Downsample (SPD) 4-mip conservative min-depth Hi-Z pyramid (`var<workgroup>`)
 *   3. Half-resolution Visibility-Bitmask SSGI / XeGTAO + bilateral upsample
 *   4. Texture-native screen-space contact shadows
 *   5. Half-resolution multi-mip Hi-Z Glossy SSR + depth/normal bilateral upsample
 *   6. Texture-native physically-accurate MRT compositor (indirect-only Jimenez AO,
 *      direct-only contact shadows, 100% emissive immunity, Fresnel-accurate SSR, SSGI bounce)
 *   7. Texture-native TSR / TAA Resolve with Catmull-Rom 5-tap bicubic history,
 *      3x3 YCoCg variance clipping, per-object/camera velocity, and arbitrary internal
 *      `renderScale` (e.g. 0.75 -> 1.0 full-res temporal upscaling!)
 *   8. Fused Final Output pass: GPU Auto-Exposure + Bloom combine + AgX / PBR Neutral
 *      tone mapping + Display-P3 gamut + FidelityFX RCAS sharpening + blue-noise triangular dither
 *      in ONE single pass!
 *
 * Honesty note: strictly opt-in under non-parity visual presets; never active
 * under `--visual-preset parity` (`isParity: false, allowParityBenchmarkClaim: false`).
 */

import {resolveVisualPreset, resolveAgxLook, AGX_LOOK_PARAMS, AGX_PUNCHY_SHADOW_WGSL, visualPresetProvenance} from './visual_preset.mjs';
import {
  SPD_HIZ_DEPTH_PYRAMID_WGSL,
  SPD_HDR_KARIS_PYRAMID_WGSL,
  HIZ_SSR_HALF_RES_TEX_WGSL,
  HIZ_SSR_HALF_RES_V15_WGSL,
  BILATERAL_HALF_TO_FULL_UPSAMPLE_WGSL,
  bilateralUpsampleWgsl,
} from './gpu_hiz_ssr.mjs';
import {
  GBUFFER_PACKING_WGSL,
  OBJECT_MOTION_BLUR_TEX_WGSL,
  packMotionBlurUniforms,
} from './gpu_gbuffer.mjs';
import {haltonJitterPx, packCameraVelocityUniforms} from './gpu_taa_rcas.mjs';
import {createGpuAutoExposure, BILATERAL_LOCAL_EXPOSURE_WGSL} from './gpu_auto_exposure.mjs';
import {CINEMATIC_HALO_WGSL} from './animation_bloom.mjs';
import {createGpuSsgiBitmaskPass, BOUNCE_DIELECTRIC_ALBEDO_SHOULDER_WGSL, SSGI_TEMPORAL_ACCUM_WGSL} from './gpu_xegtao.mjs';
import {
  BILATERAL_HALF_TO_FULL_UPSAMPLE_F16_WGSL,
  bilateralUpsampleF16Wgsl,
  SSGI_TEMPORAL_ACCUM_F16_WGSL,
  tsrResolveF16,
  tsrDepthShader,
  resolveShaderF16Enabled,
} from './gpu_vq_f16_governor.mjs';
import {
  MOTION_BLUR_TILE_GATHER_WGSL,
  MOTION_NEIGHBOR_MAX_WGSL,
  MOTION_TILE_MAX_WGSL,
  SVGF_MOTION_BLUR_POLICY,
} from './gpu_svgf_motion_blur.mjs';
import {allocateVisualResources, createVisualBindings, createVisualUniformSlots, VisualDepth} from './gpu_visual_bindings.mjs';
import {subscribeGpuDeviceLoss} from './gpu_device_loss.mjs';
import {
  createGpuProbeGiEngine,
  PROBE_GI_COMPOSITE_SAMPLE_WGSL,
  PROBE_GI_SAMPLE_UNIFORM_BYTES,
  packProbeGiSampleUniforms,
} from './gpu_probe_gi.mjs';
import {
  createGpuReflectionProbeSystem,
} from './gpu_reflection_probes.mjs';

export const TEXTURE_VISUAL_PIPELINE_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  zeroStorageIngress: true,
  zeroBufferBlit: true,
  presets: Object.freeze(['studio', 'cinematic']),
});

const ceilDiv = (n, d) => Math.max(1, Math.ceil(n / d));
const TEX_BINDING = globalThis.GPUTextureUsage?.TEXTURE_BINDING ?? 0x04;
const STORAGE_BINDING = globalThis.GPUTextureUsage?.STORAGE_BINDING ?? 0x08;
const RENDER_ATTACHMENT = globalThis.GPUTextureUsage?.RENDER_ATTACHMENT ?? 0x10;
const COPY_SRC = globalThis.GPUTextureUsage?.COPY_SRC ?? 0x01;
const COPY_DST = globalThis.GPUTextureUsage?.COPY_DST ?? 0x02;
const BUF_UNIFORM = globalThis.GPUBufferUsage?.UNIFORM ?? 0x40;
const BUF_COPY_DST = globalThis.GPUBufferUsage?.COPY_DST ?? 0x08;

const DEPTH_PROJECTION_WGSL = /* wgsl */ `
struct DepthLinParams {
  width: u32,
  height: u32,
  flags: u32,    // bit0=reversedZ, bit1=orthographic, bit2=hasDepth, bit3=logDepthWebGPU(Ulrich), bit4=logDepthWebGL(Outerra)
  sample_count: u32,
  near_plane: f32,
  far_plane: f32,
  _pad0: f32,
  _pad1: f32,
}

fn f3d_project_depth(raw: f32) -> f32 {
  let d = select(raw, 1.0 - raw, (dp.flags & 1u) != 0u);
  var z_lin: f32;
  if ((dp.flags & 2u) != 0u) {
    z_lin = mix(dp.near_plane, dp.far_plane, clamp(d, 0.0, 1.0));
  } else if ((dp.flags & 16u) != 0u) {
    // Inverse of r186 WebGLRenderer logarithmic depth (Outerra C=1): d = log2(1 + z) / log2(far + 1)
    let log_far = log2(max(dp.far_plane + 1.0, 2.0));
    z_lin = clamp(exp2(clamp(d, 0.0, 1.0) * log_far) - 1.0, dp.near_plane, dp.far_plane);
  } else if ((dp.flags & 8u) != 0u) {
    // Inverse of r186 WebGPURenderer logarithmic depth (ViewportDepthNode Ulrich): d = log2(z / near) / log2(far / near)
    let safe_near = max(dp.near_plane, 1e-6);
    let log_ratio = log2(max(dp.far_plane / safe_near, 2.0));
    z_lin = clamp(safe_near * exp2(clamp(d, 0.0, 1.0) * log_ratio), safe_near, dp.far_plane);
  } else {
    let denom = max(dp.far_plane - d * (dp.far_plane - dp.near_plane), 1e-6);
    z_lin = (dp.near_plane * dp.far_plane) / denom;
  }
  return z_lin;
}
`;

// Specialize only the full-resolution depth input of the built-in passes.
// Hi-Z mips stay linear. SPD still has exactly four storage outputs.
function inlineDepthShader(code) {
  const name = ['linear_depth', 'src_depth', 'full_depth'].find(n => code.includes(`var ${n}: texture_2d<f32>;`));
  if (!name) return code;
  return code.replace(`var ${name}: texture_2d<f32>;`, `var ${name}: texture_depth_2d;`)
    .replaceAll(`textureLoad(${name},`, 'f3d_depth_load(')
    .replaceAll('load_depth_uv(linear_depth,', 'f3d_depth_uv(') + DEPTH_PROJECTION_WGSL + /* wgsl */ `
@group(0) @binding(10) var<uniform> dp: DepthLinParams;

fn f3d_depth_load(c: vec2<i32>, level: i32) -> vec4<f32> {
  if ((dp.flags & 4u) == 0u) { return vec4<f32>(dp.far_plane); }
  return vec4<f32>(f3d_project_depth(textureLoad(${name}, c, level)));
}

fn f3d_depth_uv(uv: vec2<f32>) -> f32 {
  let dims = max(vec2<i32>(i32(dp.width), i32(dp.height)), vec2<i32>(1));
  let c = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
  return f3d_depth_load(c, 0).x;
}
`;
}

/** Materialized 1x depth for custom passes and pipelines accepting mixed sample counts. */
export const TEX_DEPTH_LINEARIZE_WGSL = DEPTH_PROJECTION_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> dp: DepthLinParams;
@group(0) @binding(1) var raw_depth: texture_depth_2d;
@group(0) @binding(2) var linear_depth_out: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= dp.width || gid.y >= dp.height) { return; }
  let coord = vec2<i32>(gid.xy);
  var z = dp.far_plane;
  if ((dp.flags & 4u) != 0u) { z = f3d_project_depth(textureLoad(raw_depth, coord, 0)); }
  textureStore(linear_depth_out, coord, vec4<f32>(z, 0.0, 0.0, 1.0));
}
`;

/**
 * Pass 1B: Direct 4x MSAA hardware depth -> linear view-space depth (`r32float` 2D storage texture).
 */
export const TEX_DEPTH_LINEARIZE_MSAA_WGSL = /* wgsl */ `
struct DepthLinParams {
  width: u32,
  height: u32,
  flags: u32,
  sample_count: u32,
  near_plane: f32,
  far_plane: f32,
  _pad0: f32,
  _pad1: f32,
}

@group(0) @binding(0) var<uniform> dp: DepthLinParams;
@group(0) @binding(1) var raw_depth: texture_depth_multisampled_2d;
@group(0) @binding(2) var linear_depth_out: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= dp.width || gid.y >= dp.height) { return; }
  let coord = vec2<i32>(gid.xy);
  let rev = (dp.flags & 1u) != 0u;
  var raw = select(1.0, 0.0, rev);
  let n = max(dp.sample_count, 1u);
  for (var s: u32 = 0u; s < n; s = s + 1u) {
    let v = textureLoad(raw_depth, coord, i32(s));
    raw = select(min(raw, v), max(raw, v), rev);
  }
  let d = select(raw, 1.0 - raw, rev);
  var z_lin: f32;
  if ((dp.flags & 2u) != 0u) {
    z_lin = mix(dp.near_plane, dp.far_plane, clamp(d, 0.0, 1.0));
  } else if ((dp.flags & 16u) != 0u) {
    let log_far = log2(max(dp.far_plane + 1.0, 2.0));
    z_lin = clamp(exp2(clamp(d, 0.0, 1.0) * log_far) - 1.0, dp.near_plane, dp.far_plane);
  } else if ((dp.flags & 8u) != 0u) {
    let safe_near = max(dp.near_plane, 1e-6);
    let log_ratio = log2(max(dp.far_plane / safe_near, 2.0));
    z_lin = clamp(safe_near * exp2(clamp(d, 0.0, 1.0) * log_ratio), safe_near, dp.far_plane);
  } else {
    let denom = max(dp.far_plane - d * (dp.far_plane - dp.near_plane), 1e-6);
    z_lin = (dp.near_plane * dp.far_plane) / denom;
  }
  textureStore(linear_depth_out, coord, vec4<f32>(z_lin, 0.0, 0.0, 1.0));
}
`;

/**
 * Texture-native depth-to-normal synthesis when no MRT G-buffer normal texture is supplied.
 */
export const TEX_DEPTH_NORMALS_WGSL = /* wgsl */ `
struct DepthNormParams {
  width: u32,
  height: u32,
  tan_half_fov_x: f32,
  tan_half_fov_y: f32,
  default_roughness: f32,
  far_plane: f32,
  orthographic: u32,
  _pad0: u32,
  proj_offset_x: f32,
  proj_offset_y: f32,
  _pad1: f32,
  _pad2: f32,
}

@group(0) @binding(0) var<uniform> p: DepthNormParams;
@group(0) @binding(1) var linear_depth: texture_2d<f32>;
@group(0) @binding(2) var normal_rough_out: texture_storage_2d<rgba16float, write>;

fn load_vpos(ix: i32, iy: i32) -> vec3<f32> {
  let c = clamp(vec2<i32>(ix, iy), vec2<i32>(0), vec2<i32>(i32(p.width) - 1, i32(p.height) - 1));
  let z = textureLoad(linear_depth, c, 0).x;
  let u = (f32(c.x) + 0.5) / f32(p.width);
  let v = (f32(c.y) + 0.5) / f32(p.height);
  let scale = select(z, 1.0, p.orthographic != 0u);
  return vec3<f32>(
    ((u * 2.0 - 1.0) * p.tan_half_fov_x + p.proj_offset_x) * scale,
    ((1.0 - v * 2.0) * p.tan_half_fov_y + p.proj_offset_y) * scale,
    -z,
  );
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.width || gid.y >= p.height) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let pc = load_vpos(x, y);
  if (-pc.z >= p.far_plane * 0.995) {
    textureStore(normal_rough_out, vec2<i32>(x, y), vec4<f32>(0.0, 0.0, 1.0, 1.0));
    return;
  }
  let pl = load_vpos(x - 1, y);
  let pr = load_vpos(x + 1, y);
  let pu = load_vpos(x, y - 1);
  let pd = load_vpos(x, y + 1);
  let dx = select(pc - pl, pr - pc, abs(pr.z - pc.z) < abs(pc.z - pl.z));
  let dy = select(pc - pd, pu - pc, abs(pu.z - pc.z) < abs(pc.z - pd.z));
  let n_raw = cross(dx, dy);
  let n_len = length(n_raw);
  var n = select(vec3<f32>(0.0, 0.0, 1.0), n_raw / n_len, n_len > 1e-6);
  if (n.z < 0.0) { n = -n; }
  textureStore(normal_rough_out, vec2<i32>(x, y), vec4<f32>(n, clamp(p.default_roughness, 0.02, 1.0)));
}
`;

/**
 * Texture-native 16-step contact shadows with conservative Hi-Z rejection.
 */
export const TEX_CONTACT_SHADOWS_WGSL = /* wgsl */ `
struct ContactParams {
  viewport: vec4<f32>,
  proj: vec4<f32>,      // (tanHalfFovX, tanHalfFovY, near, far)
  light: vec4<f32>,     // (view-space direction or lamp position, contactLength)
  config: vec4<u32>,    // (flags: 1 reversed, 2 ortho, 4 punctual, 8 indexed, frameIndex, sourceCount, primarySlots)
  thickness: vec4<f32>, // (contactThickness, projectionOffset.xy, 0)
  sources: array<vec4f, 64>, // view-space direction (w=0) or position (w=1), in light packet order
}

@group(0) @binding(0) var<uniform> cp: ContactParams;
@group(0) @binding(1) var linear_depth: texture_2d<f32>;
@group(0) @binding(2) var contact_out: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var contact_z1: texture_2d<f32>;
@group(0) @binding(4) var contact_z2: texture_2d<f32>;
@group(0) @binding(5) var contact_z3: texture_2d<f32>;
@group(0) @binding(6) var contact_z4: texture_2d<f32>;
@group(0) @binding(7) var contact_flags: texture_2d<f32>;

// One depth per receiver, shared by all rays crossing the same 8x8 tile.
var<workgroup> contact_depths: array<f32, 64>;

fn contact_axis(source: vec4f, xy: vec2f, ortho: bool) -> vec2f {
  // xy is the view-plane position at unit depth. In perspective the
  // receiver terms cancel when projecting (lamp - receiver) onto the plane.
  let v = select(source.xy + xy * source.z, source.xy - xy * source.w, ortho);
  return v * vec2f(0.5, -0.5) * cp.viewport.xy / cp.proj.xy;
}

fn contact_strip_pixel(tile: vec2i, lane: vec2i, ortho: bool) -> vec2i {
  // Assign each row of lanes to a parallel strip. Wrapping the minor
  // offset is a permutation of the eight rows at every major coordinate.
  // Only scheduling depends on the primary. Each ray uses its own lamp.
  var lamp = vec4f(cp.light.xyz, select(0.0, 1.0, (cp.config.x & 4u) != 0u));
  if ((cp.config.x & 8u) != 0u) { lamp = cp.sources[cp.config.w & 63u]; }
  let uv = (vec2f(tile) + 4.0) * cp.viewport.zw;
  let xy = (uv * vec2f(2,-2) + vec2f(-1,1)) * cp.proj.xy + cp.thickness.yz;
  let axis = contact_axis(lamp, xy, ortho);
  let vertical = abs(axis.y) > abs(axis.x);
  let dir = select(axis, axis.yx, vertical);
  let major = select(lane.x, 7 - lane.x, dir.x < 0.0);
  let shift = i32(round(f32(lane.x) * dir.y / max(abs(dir.x), 1e-7)));
  let local = vec2i(major, (lane.y + shift) & 7);
  return tile + select(local, local.yx, vertical);
}

fn contact_local_index(p: vec2i) -> u32 {
  return u32((p.y & 7) * 8 + (p.x & 7));
}

fn contact_pixel(p: vec3f, ortho: bool) -> vec2i {
  let s = select(-p.z, 1.0, ortho);
  let ndc = (p.xy / max(s, 1e-5) - cp.thickness.yz) / cp.proj.xy;
  let uv = ndc * vec2f(0.5, -0.5) + 0.5;
  return vec2i(floor(uv * cp.viewport.xy));
}

// Positive-depth projection keeps the whole segment between its endpoints.
// Only reject a group when one complete mip cell encloses both and its
// nearest surface lies behind the ray. Odd uncovered borders & sub-native padding use full depth.
fn clear_segment(mip: texture_2d<f32>, a: vec2i, b: vec2i, size: i32, z: f32, active_dims: vec2i) -> bool {
  let cell = a / size;
  return all(cell == b / size) && all((cell + vec2i(1)) * size <= active_dims) &&
    all(cell < vec2i(textureDimensions(mip))) &&
    textureLoad(mip, cell, 0).x >= z;
}

fn ign_cs(p: vec2<f32>, frame: u32) -> f32 {
  let j = f32(frame & 63u) * 5.588238;
  return fract(52.9829189 * fract(dot(p + vec2<f32>(j, j * 0.713), vec2<f32>(0.06711056, 0.00583715))));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) lane: vec3u) {
  let dims = vec2<i32>(i32(cp.viewport.x), i32(cp.viewport.y));
  let ortho = (cp.config.x & 2u) != 0u;
  let coord = contact_strip_pixel(vec2i(group.xy) * 8, vec2i(lane.xy), ortho);
  let z0 = textureLoad(linear_depth, min(coord, dims - 1), 0).x;
  contact_depths[contact_local_index(coord)] = z0;
  workgroupBarrier();
  if (any(coord >= dims)) { return; }
  if (z0 >= cp.proj.w * 0.995) {
    textureStore(contact_out, coord, vec4<f32>(1.0, 0.0, 0.0, 1.0));
    return;
  }
  let uv0 = (vec2<f32>(coord) + vec2<f32>(0.5)) * cp.viewport.zw;
  let scale0 = select(z0, 1.0, ortho);
  let p_off_x = cp.thickness.y;
  let p_off_y = cp.thickness.z;
  let pos0 = vec3<f32>(
    ((uv0.x * 2.0 - 1.0) * cp.proj.x + p_off_x) * scale0,
    ((1.0 - uv0.y * 2.0) * cp.proj.y + p_off_y) * scale0,
    -z0,
  );
  var source = vec4f(cp.light.xyz, select(0.0, 1.0, (cp.config.x & 4u) != 0u));
  var second = 0u;
  var third = 0u;
  var residual = false;
  if ((cp.config.x & 8u) != 0u) {
    let flags = textureLoad(contact_flags, coord, 0).rg;
    var owner = 0u;
    if (flags.g < 0.0) {
      let slots = pack2x16float(vec2f(abs(flags.r), 0.0)) - 0x3c00u;
      let triple = (slots & 0x1000u) != 0u;
      let indices = select(slots, cp.config.w, triple);
      owner = (indices & 63u) + 1u;
      second = ((indices >> 6u) & 63u) + 1u;
      if (triple) { third = (indices >> 12u) + 1u; }
      residual = owner == second;
    } else {
      owner = u32(round(flags.r * 255.0)) & 127u;
    }
    // Inseparable mixtures keep their projected visibility.
    if (owner == 0u || owner > cp.config.z || second > cp.config.z || third > cp.config.z) {
      textureStore(contact_out, coord, vec4f(1.0, 0.0, 0.0, 1.0));
      return;
    }
    source = cp.sources[owner - 1u];
  }
  let a = contact_visibility(coord, dims, pos0, source, ortho);
  var value = a;
  if (second != 0u) {
    var b = 1.0;
    if (!residual) { b = contact_visibility(coord, dims, pos0, cp.sources[second - 1u], ortho); }
    // Each 16-step visibility fits in five bits. Keep equal results
    // scalar, otherwise store all step counts losslessly in one R32F.
    var c = 0.0;
    if (third != 0u) { c = contact_visibility(coord, dims, pos0, cp.sources[third - 1u], ortho); }
    if (a != b || (third != 0u && a != c)) {
      value = -(1.0 + a * 16.0 + b * 512.0 + c * 16384.0);
    }
  }
  textureStore(contact_out, coord, vec4f(value, 0.0, 0.0, 1.0));
}

fn contact_hit(coord: vec2i, sc: vec2i, z: f32, bias: f32, thickness: f32) -> bool {
  var sz: f32;
  if (all(sc / 8 == coord / 8)) { sz = contact_depths[contact_local_index(sc)]; }
  else { sz = textureLoad(linear_depth, sc, 0).x; }
  let delta = z - sz;
  return delta > bias && delta < thickness;
}

fn contact_visibility(coord: vec2i, dims: vec2i, pos0: vec3f, source: vec4f, ortho: bool) -> f32 {
  let z0 = -pos0.z;
  let punctual = source.w != 0.0;
  let to_light = select(source.xyz, source.xyz - pos0, punctual);
  let dist = length(to_light);
  let ldir = to_light / max(dist, 1e-7);
  let limit = max(cp.light.w, 0.05);
  let ray_len = select(limit, min(dist, limit), punctual);
  let thick = max(cp.thickness.x, 0.02) * max(z0 * 0.25, 0.5);
  let jitter = ign_cs(vec2<f32>(coord), cp.config.y);

  let step = ldir * (ray_len / 16.0);
  let bias = max(0.0005, 0.00075 * z0);
  // A long projection can jump over a one-texel blocker. Invert
  // d = rate*t / (scale - step_z*t) to recover the ray depth at each
  // projected pixel center, in units of one of the 16 world steps.
  let scale = select(z0, 1.0, ortho);
  let step_z = select(step.z, 0.0, ortho);
  let axis = contact_axis(vec4f(step, 0.0), pos0.xy / scale, ortho);
  let rate = max(abs(axis.x), abs(axis.y));
  let end_scale = max(scale - 16.0 * step_z, 1e-7);
  var covered = 0.0;
  if (rate > end_scale) {
    let origin = vec2f(coord) + 0.5;
    let dir = axis / rate;
    let inv = 1.0 / max(abs(dir), vec2f(1e-7));
    let reach = 16.0 * rate / end_scale;
    var d = 1.0;
    // Bound work even when every coarse cell contains unrelated foreground.
    // An empty cell can cover up to 16 pixels in a single visit.
    for (var visit = 0u; visit < 32u && d <= reach; visit++) {
      let t = d * scale / (rate + d * step_z);
      let pz = z0 - step.z * t;
      let xy = origin + dir * d;
      let sc = vec2i(floor(xy));
      if (pz <= cp.proj.z || pz >= cp.proj.w || any(sc < vec2i(0)) || any(sc >= dims)) { break; }
      // Ray depth is monotone. A minimum behind the deeper endpoint
      // proves the whole remaining part of this cell is clear.
      let farthest = max(pz, z0 - step.z * 16.0);
      var size = 0;
      if (clear_segment(contact_z4, sc, sc, 16, farthest, dims)) { size = 16; }
      else if (clear_segment(contact_z3, sc, sc, 8, farthest, dims)) { size = 8; }
      else if (clear_segment(contact_z2, sc, sc, 4, farthest, dims)) { size = 4; }
      else if (clear_segment(contact_z1, sc, sc, 2, farthest, dims)) { size = 2; }
      if (size == 0) {
        if (contact_hit(coord, sc, pz, bias, thick)) { return min(floor(t), 15.0) / 16.0; }
        d += 1.0;
      } else {
        // Stop at the first crossed x OR y edge. Entering a diagonal
        // neighbor never licenses skipping the intermediate cell.
        let edge = vec2f((sc / size + select(vec2i(0), vec2i(1), dir >= vec2f(0))) * size);
        let until_edge = abs(edge - xy) * inv;
        // The major axis lands on half-integers. On a fractional minor
        // axis, round down so float error at an edge cannot skip a texel.
        let advance = select(floor(until_edge), ceil(until_edge), abs(dir) == vec2f(1.0));
        d += max(1.0, min(advance.x, advance.y));
      }
    }
    let last = min(reach, d - 1.0);
    covered = last * scale / (rate + last * step_z);
  }
  // Preserve short projections and any unvisited tail of a long ray.
  for (var i = u32(covered); i < 16u; i++) {
    let t = f32(i) + 0.35 + 0.65 * jitter;
    if (t <= covered) { continue; }
    let p = pos0 + step * t;
    let pz = -p.z;
    if (pz <= cp.proj.z || pz >= cp.proj.w) { break; }
    let sc = contact_pixel(p, ortho);
    if (any(sc < vec2i(0)) || any(sc >= dims)) { break; }
    if ((i & 3u) == 0u) {
      let last = p + step * 3.0;
      if (-last.z > cp.proj.z && -last.z < cp.proj.w) {
        let end = contact_pixel(last, ortho);
        let farthest = max(pz, -last.z);
        if (all(end >= vec2i(0)) && all(end < dims) &&
            (clear_segment(contact_z1, sc, end, 2, farthest, dims) ||
             clear_segment(contact_z2, sc, end, 4, farthest, dims) ||
             clear_segment(contact_z3, sc, end, 8, farthest, dims) ||
             clear_segment(contact_z4, sc, end, 16, farthest, dims))) {
          i += 3u;
          continue;
        }
      }
    }
    if (all(sc == coord)) { continue; }
    if (contact_hit(coord, sc, pz, bias, thick)) { return f32(i) / 16.0; }
  }
  return 1.0;
}
`;

/**
 * Texture-native Camera-Motion Velocity Pass -> `rgba16float` 2D storage texture (`xy = vel_uv`).
 */
export const TEX_CAMERA_VELOCITY_WGSL = /* wgsl */ `
struct CameraVelocityParams {
  prev_clip_from_cur_view: mat4x4<f32>,
  width: u32,
  height: u32,
  projection: u32, // 0 perspective, 1 orthographic, 2 stationary
  proj_offset_x: f32,
  tan_half_fov_x: f32,
  tan_half_fov_y: f32,
  far_plane: f32,
  proj_offset_y: f32,
}

@group(0) @binding(0) var<uniform> vp: CameraVelocityParams;
@group(0) @binding(1) var linear_depth: texture_2d<f32>;
@group(0) @binding(2) var velocity_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var object_motion: texture_2d<f32>;

fn camera_velocity(gid: vec3<u32>) {
  let coord = vec2<i32>(gid.xy);
  if (vp.projection == 2u) {
    textureStore(velocity_out, coord, vec4<f32>(0.0));
    return;
  }
  let u = (f32(gid.x) + 0.5) / f32(vp.width);
  let v = (f32(gid.y) + 0.5) / f32(vp.height);
  let ndc_x = u * 2.0 - 1.0;
  let ndc_y = 1.0 - v * 2.0;
  let z_lin = textureLoad(linear_depth, coord, 0).x;
  let ortho = vp.projection == 1u;
  let is_far = z_lin >= vp.far_plane * 0.995;

  var prev_clip: vec4<f32>;
  if (is_far) {
    if (ortho) {
      textureStore(velocity_out, coord, vec4<f32>(0.0));
      return;
    }
    let dir_v = vec4<f32>(ndc_x * vp.tan_half_fov_x + vp.proj_offset_x, ndc_y * vp.tan_half_fov_y + vp.proj_offset_y, -1.0, 0.0);
    prev_clip = vp.prev_clip_from_cur_view * dir_v;
  } else {
    let scale = select(z_lin, 1.0, ortho);
    let pos_v = vec4<f32>((ndc_x * vp.tan_half_fov_x + vp.proj_offset_x) * scale, (ndc_y * vp.tan_half_fov_y + vp.proj_offset_y) * scale, -z_lin, 1.0);
    prev_clip = vp.prev_clip_from_cur_view * pos_v;
  }
  if (prev_clip.w <= 1e-5) {
    textureStore(velocity_out, coord, vec4<f32>(2.0, 2.0, 0.0, 0.0));
    return;
  }
  let prev_ndc = prev_clip.xy / prev_clip.w;
  let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
  textureStore(velocity_out, coord, vec4<f32>(vec2<f32>(u, v) - prev_uv, 0.0, 0.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= vp.width || gid.y >= vp.height) { return; }
  camera_velocity(gid);
}

// Same sentinel and previous clip W as MOTION_MERGE_TEX_WGSL. Camera
// fallback wrote rgba16float with zero ZW, then copied XY unchanged.
@compute @workgroup_size(8, 8, 1)
fn merge(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= vp.width || gid.y >= vp.height) { return; }
  let coord = vec2<i32>(gid.xy);
  let motion = textureLoad(object_motion, coord, 0).xyz;
  if (abs(motion.x) < 10.0 && abs(motion.y) < 10.0) {
    textureStore(velocity_out, coord, vec4<f32>(motion, 0.0));
    return;
  }
  camera_velocity(gid);
}
`;

/**
 * Texture-native Physically-Accurate MRT/Forward Lighting Compositor.
 * Respects all WebGPU baseline limits (7 sampled textures <= 16, 1 storage texture <= 4, 0 storage buffers!).
 */
export const TEX_MRT_COMPOSITE_WGSL = /* wgsl */ `
${GBUFFER_PACKING_WGSL}
${BOUNCE_DIELECTRIC_ALBEDO_SHOULDER_WGSL}

struct TexCompositeParams {
  width: u32,
  height: u32,
  flags: u32, // bit0=AO, bit1=contactShadow, bit2=SSR, bit3=mrtMaterial, bit4=ssgiBounce, bit5=octahedralNormal
  orthographic: u32,
  ao_strength: f32,
  contact_strength: f32,
  ssr_strength: f32,
  ssgi_strength: f32,
  tan_half_fov_x: f32,
  tan_half_fov_y: f32,
  far_plane: f32,
  _pad0: f32,
  proj_offset_x: f32,
  proj_offset_y: f32,
  _pad1: f32,
  _pad2: f32,
}

@group(0) @binding(0) var<uniform> cp: TexCompositeParams;
@group(0) @binding(1) var scene_color: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
@group(0) @binding(3) var ao_ssgi_tex: texture_2d<f32>;
@group(0) @binding(4) var contact_tex: texture_2d<f32>;
@group(0) @binding(5) var ssr_tex: texture_2d<f32>;
@group(0) @binding(6) var gbuf_albedo_flags: texture_2d<f32>;
@group(0) @binding(7) var gbuf_normal_material: texture_2d<f32>;
@group(0) @binding(8) var composited_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= cp.width || gid.y >= cp.height) { return; }
  let coord = vec2<i32>(gid.xy);
  let base = textureLoad(scene_color, coord, 0);
  var rgb = max(base.rgb, vec3<f32>(0.0));
  let z_lin = textureLoad(linear_depth, coord, 0).x;
  if (z_lin >= cp.far_plane * 0.995) {
    textureStore(composited_out, coord, vec4<f32>(rgb, base.a));
    return;
  }

  let has_mrt = (cp.flags & 8u) != 0u;
  let ao_sample = textureLoad(ao_ssgi_tex, coord, 0);
  if (has_mrt) {
    let g_albedo = textureLoad(gbuf_albedo_flags, coord, 0);
    let albedo = clamp(g_albedo.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let split = f3d_unpack_light_split(g_albedo.a);
    let indirect_frac = split.x;
    let emissive_frac = split.y;
    let direct_frac = split.z;

    let is_oct = (cp.flags & 32u) != 0u;
    let g_nm = textureLoad(gbuf_normal_material, coord, 0);
    let n_v = select(
      normalize(select(vec3<f32>(0.0, 0.0, 1.0), g_nm.xyz, dot(g_nm.xyz, g_nm.xyz) > 1e-6)),
      f3d_oct_decode(g_nm.xy),
      is_oct,
    );
    let roughness = clamp(select(g_nm.w, g_nm.z, is_oct), 0.02, 1.0);
    let metalness = clamp(select(0.0, g_nm.w, is_oct), 0.0, 1.0);

    let emissive_part = rgb * emissive_frac;
    var indirect_part = rgb * indirect_frac;
    var direct_part = rgb * direct_frac;

    let bounce_albedo = f3d_bounce_dielectric_albedo(albedo, metalness);
    if ((cp.flags & 1u) != 0u) {
      let mb_ao = f3d_jimenez_multibounce_ao(clamp(ao_sample.a, 0.0, 1.0), bounce_albedo);
      indirect_part *= mix(vec3<f32>(1.0), mb_ao, cp.ao_strength);
    }
    if ((cp.flags & 2u) != 0u) {
      let cs = clamp(textureLoad(contact_tex, coord, 0).x, 0.0, 1.0);
      direct_part *= mix(1.0, cs, cp.contact_strength);
    }
    if ((cp.flags & 16u) != 0u) {
      let gi_irrad = max(ao_sample.rgb, vec3<f32>(0.0)) * cp.ssgi_strength;
      indirect_part += gi_irrad * bounce_albedo * ((1.0 - metalness) * (1.0 - emissive_frac));
    }
    rgb = emissive_part + direct_part + indirect_part;

    if ((cp.flags & 4u) != 0u) {
      let refl = textureLoad(ssr_tex, coord, 0);
      let hit_conf = clamp(refl.a * cp.ssr_strength, 0.0, 1.0) * (1.0 - emissive_frac);
      if (hit_conf > 1e-4) {
        let u = (f32(gid.x) + 0.5) / f32(cp.width);
        let v = (f32(gid.y) + 0.5) / f32(cp.height);
        let scale = select(z_lin, 1.0, cp.orthographic != 0u);
        let pos_v = vec3<f32>(
          ((u * 2.0 - 1.0) * cp.tan_half_fov_x + cp.proj_offset_x) * scale,
          ((1.0 - v * 2.0) * cp.tan_half_fov_y + cp.proj_offset_y) * scale,
          -z_lin,
        );
        let view_v = select(normalize(-pos_v), vec3<f32>(0.0, 0.0, 1.0), cp.orthographic != 0u);
        let f0 = mix(vec3<f32>(0.04), albedo, metalness);
        let fresnel = f3d_schlick_fresnel_roughness(max(dot(n_v, view_v), 0.0), f0, roughness);
        rgb = mix(rgb, max(refl.rgb, vec3<f32>(0.0)), clamp(fresnel * hit_conf, vec3<f32>(0.0), vec3<f32>(1.0)));
      }
    }
  } else {
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let emissive_guard = smoothstep(1.2, 3.0, luma);
    if ((cp.flags & 1u) != 0u) {
      let vis = clamp(ao_sample.a, 0.0, 1.0);
      rgb *= mix(mix(1.0, vis, cp.ao_strength), 1.0, emissive_guard);
    }
    // No light split here. Darkening the mixed color would shadow emission.
    if ((cp.flags & 16u) != 0u) {
      rgb += max(ao_sample.rgb, vec3<f32>(0.0)) * (cp.ssgi_strength * (1.0 - emissive_guard));
    }
    if ((cp.flags & 4u) != 0u) {
      let refl = textureLoad(ssr_tex, coord, 0);
      let hit_conf = clamp(refl.a * cp.ssr_strength, 0.0, 1.0) * (1.0 - emissive_guard);
      if (hit_conf > 1e-4) {
        let is_oct = (cp.flags & 32u) != 0u;
        let g_nm = textureLoad(gbuf_normal_material, coord, 0);
        let n_v = select(
          normalize(select(vec3<f32>(0.0, 0.0, 1.0), g_nm.xyz, dot(g_nm.xyz, g_nm.xyz) > 1e-6)),
          f3d_oct_decode(g_nm.xy),
          is_oct,
        );
        let roughness = clamp(select(g_nm.w, g_nm.z, is_oct), 0.02, 1.0);
        let u = (f32(gid.x) + 0.5) / f32(cp.width);
        let v = (f32(gid.y) + 0.5) / f32(cp.height);
        let scale = select(z_lin, 1.0, cp.orthographic != 0u);
        let pos_v = vec3<f32>(
          ((u * 2.0 - 1.0) * cp.tan_half_fov_x + cp.proj_offset_x) * scale,
          ((1.0 - v * 2.0) * cp.tan_half_fov_y + cp.proj_offset_y) * scale,
          -z_lin,
        );
        let view_v = select(normalize(-pos_v), vec3<f32>(0.0, 0.0, 1.0), cp.orthographic != 0u);
        let fresnel = f3d_schlick_fresnel_roughness(max(dot(n_v, view_v), 0.0), vec3<f32>(0.04), roughness);
        rgb = mix(rgb, max(refl.rgb, vec3<f32>(0.0)), clamp(fresnel * hit_conf, vec3<f32>(0.0), vec3<f32>(1.0)));
      }
    }
  }
  textureStore(composited_out, coord, vec4<f32>(rgb, base.a));
}
`;

export const DEFERRED_INDIRECT_UNIFORM_BYTES = 336;

/**
 * Packs the 336-byte std140/WGSL uniform block for TEX_MRT_V15_COMPOSITE_WGSL
 * (camera world-from-view 3x3, env from-world 3x3, ambient + up to 4 exact hemisphere lights
 * with energy-preserving ambient fold for >4, r186 fog parameters, and deferred-indirect flags).
 */
export function packDeferredIndirectUniforms({
  cameraMatrixWorld = null,
  envRotation = null,
  envIntensity = 1.0,
  envMaxMip = 1.0,
  hasEnv = false,
  envMultipleScattering = true,
  hasSeparateEmissive = false,
  hasBentNormal = false,
  hasFallbackNormals = false,
  ambientRgb = [0, 0, 0],
  hemiLights = [],
  fog = null,
} = {}) {
  const buf = new ArrayBuffer(DEFERRED_INDIRECT_UNIFORM_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);

  // Extract orthonormal upper-left 3x3 of column-major 4x4 camera.matrixWorld -> world_from_view
  let w0 = [1, 0, 0], w1 = [0, 1, 0], w2 = [0, 0, 1];
  if (cameraMatrixWorld && cameraMatrixWorld.length >= 16) {
    const norm3 = (x, y, z, fallback) => {
      const len = Math.hypot(x, y, z);
      return len > 1e-6 && Number.isFinite(len) ? [x / len, y / len, z / len] : fallback;
    };
    w0 = norm3(cameraMatrixWorld[0], cameraMatrixWorld[1], cameraMatrixWorld[2], w0);
    w1 = norm3(cameraMatrixWorld[4], cameraMatrixWorld[5], cameraMatrixWorld[6], w1);
    w2 = norm3(cameraMatrixWorld[8], cameraMatrixWorld[9], cameraMatrixWorld[10], w2);
  }
  const er = envRotation && envRotation.length === 9 ? envRotation : [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const fogMode = fog?.type === 'linear' ? 1 : fog?.type === 'exp2' ? 2 : 0;
  const fogNear = fogMode === 1 && Number.isFinite(fog.near) ? fog.near : 0.0;
  const fogFar = fogMode === 1 && Number.isFinite(fog.far) ? fog.far : 1.0;
  const fogDensity = fogMode === 2 && Number.isFinite(fog.density) ? fog.density : 0.0;
  const fogColor = fogMode !== 0 && Array.isArray(fog.color) ? fog.color : [0, 0, 0];

  // 0..3: world_from_view_0 + env_intensity
  f32[0] = w0[0]; f32[1] = w0[1]; f32[2] = w0[2]; f32[3] = hasEnv ? Math.max(0, envIntensity) : 0.0;
  // 4..7: world_from_view_1 + env_max_mip
  f32[4] = w1[0]; f32[5] = w1[1]; f32[6] = w1[2]; f32[7] = Math.max(0, envMaxMip);
  // 8..11: world_from_view_2 + fog_near
  f32[8] = w2[0]; f32[9] = w2[1]; f32[10] = w2[2]; f32[11] = fogNear;
  // 12..15: env_from_world_0 + fog_far
  f32[12] = er[0]; f32[13] = er[1]; f32[14] = er[2]; f32[15] = fogFar;
  // 16..19: env_from_world_1 + fog_density
  f32[16] = er[3]; f32[17] = er[4]; f32[18] = er[5]; f32[19] = fogDensity;
  // 20..23: env_from_world_2 + pad
  f32[20] = er[6]; f32[21] = er[7]; f32[22] = er[8]; f32[23] = 0.0;

  // 24..27: ambient_rgb + hemi_count (supports up to 4 exact hemisphere lights; fold >=4 into ambient mean)
  const allHemis = Array.isArray(hemiLights) ? hemiLights : [];
  const activeHemis = allHemis.slice(0, 4);
  let ambR = ambientRgb[0] ?? 0, ambG = ambientRgb[1] ?? 0, ambB = ambientRgb[2] ?? 0;
  for (let h = 4; h < allHemis.length; h++) {
    const item = allHemis[h];
    if (!item) continue;
    ambR += 0.5 * ((item.sky?.[0] ?? 0) + (item.ground?.[0] ?? 0));
    ambG += 0.5 * ((item.sky?.[1] ?? 0) + (item.ground?.[1] ?? 0));
    ambB += 0.5 * ((item.sky?.[2] ?? 0) + (item.ground?.[2] ?? 0));
  }
  f32[24] = ambR; f32[25] = ambG; f32[26] = ambB;
  f32[27] = activeHemis.length;
  for (let h = 0; h < 4; h++) {
    const base = 28 + h * 12;
    const item = activeHemis[h];
    if (item) {
      f32[base + 0] = item.sky[0] ?? 0; f32[base + 1] = item.sky[1] ?? 0; f32[base + 2] = item.sky[2] ?? 0; f32[base + 3] = 0;
      f32[base + 4] = item.ground[0] ?? 0; f32[base + 5] = item.ground[1] ?? 0; f32[base + 6] = item.ground[2] ?? 0; f32[base + 7] = 0;
      const dx = item.direction[0] ?? 0, dy = item.direction[1] ?? 1, dz = item.direction[2] ?? 0;
      const dLen = Math.hypot(dx, dy, dz) || 1;
      f32[base + 8] = dx / dLen; f32[base + 9] = dy / dLen; f32[base + 10] = dz / dLen; f32[base + 11] = 0;
    } else {
      f32[base + 9] = 1.0;
    }
  }
  // 76..79: fog_color + fog_mode
  f32[76] = fogColor[0] ?? 0; f32[77] = fogColor[1] ?? 0; f32[78] = fogColor[2] ?? 0; f32[79] = fogMode;
  // 80..83: di_flags
  u32[80] =
    (hasEnv ? 1 : 0) |
    (hasSeparateEmissive ? 2 : 0) |
    (hasBentNormal ? 4 : 0) |
    (hasFallbackNormals ? 8 : 0) |
    (envMultipleScattering ? 16 : 0);
  u32[81] = 0; u32[82] = 0; u32[83] = 0;
  return buf;
}

/**
 * Thin-MRT v1.5 Deferred-Indirect + Bent-Normal GTSO + Energy-Conserving Multi-Scatter IBL +
 * Exact SSR Specular Replacement + r186 Fog + True Alpha Compositor.
 *
 * WebGPU Core-Legal Resource Budget:
 *   Group 0: 1 uniform + 7 sampled textures + 1 storage texture (+ inlineDepth uniform)
 *   Group 1: 1 uniform + 7 sampled textures + 1 sampler
 *   Group 2: 1 uniform + 2 sampled textures + 1 storage buffer + 1 sampler (F3D-VQ2.17 Probe GI)
 *   Totals : 3-4 uniforms (<= 12), 16 sampled textures (<= 16), 1 storage texture (<= 4), 2 samplers (<= 16).
 */
export const TEX_MRT_V15_COMPOSITE_WGSL = /* wgsl */ `
${GBUFFER_PACKING_WGSL}
${BOUNCE_DIELECTRIC_ALBEDO_SHOULDER_WGSL}
${PROBE_GI_COMPOSITE_SAMPLE_WGSL}

struct TexCompositeParams {
  width: u32,
  height: u32,
  flags: u32, // bit0=AO, bit1=contactShadow, bit2=SSR, bit3=mrtMaterial, bit4=ssgiBounce, bit5=octahedralNormal
  orthographic: u32,
  ao_strength: f32,
  contact_strength: f32,
  ssr_strength: f32,
  ssgi_strength: f32,
  tan_half_fov_x: f32,
  tan_half_fov_y: f32,
  far_plane: f32,
  _pad0: f32,
  proj_offset_x: f32,
  proj_offset_y: f32,
  _pad1: f32,
  _pad2: f32,
}

struct DeferredIndirectParams {
  world_from_view_0: vec4<f32>, // xyz=col0, w=env_intensity
  world_from_view_1: vec4<f32>, // xyz=col1, w=env_max_mip
  world_from_view_2: vec4<f32>, // xyz=col2, w=fog_near
  env_from_world_0: vec4<f32>,  // xyz=col0, w=fog_far
  env_from_world_1: vec4<f32>,  // xyz=col1, w=fog_density
  env_from_world_2: vec4<f32>,  // xyz=col2, w=0
  ambient_rgb: vec4<f32>,       // xyz=summed ambient, w=hemi_count
  hemi0_sky: vec4<f32>,
  hemi0_ground: vec4<f32>,
  hemi0_dir: vec4<f32>,
  hemi1_sky: vec4<f32>,
  hemi1_ground: vec4<f32>,
  hemi1_dir: vec4<f32>,
  hemi2_sky: vec4<f32>,
  hemi2_ground: vec4<f32>,
  hemi2_dir: vec4<f32>,
  hemi3_sky: vec4<f32>,
  hemi3_ground: vec4<f32>,
  hemi3_dir: vec4<f32>,
  fog_color_mode: vec4<f32>,    // xyz=fog_color, w=fog_mode (0=none, 1=linear, 2=exp2)
  di_flags: vec4<u32>,          // x: bit0=hasEnv, bit1=hasSeparateEmissive, bit2=hasBentNormal, bit3=hasFallbackNormals, bit4=envMultiScatter
}

@group(0) @binding(0) var<uniform> cp: TexCompositeParams;
@group(0) @binding(1) var scene_color: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
@group(0) @binding(3) var ao_ssgi_tex: texture_2d<f32>;
@group(0) @binding(4) var contact_tex: texture_2d<f32>;
@group(0) @binding(5) var ssr_tex: texture_2d<f32>;
@group(0) @binding(6) var gbuf_albedo_ao: texture_2d<f32>;
@group(0) @binding(7) var gbuf_normal_material: texture_2d<f32>;
@group(0) @binding(8) var composited_out: texture_storage_2d<rgba16float, write>;

@group(1) @binding(0) var<uniform> di: DeferredIndirectParams;
@group(1) @binding(1) var gbuf_reactive_flags: texture_2d<f32>;
@group(1) @binding(2) var gbuf_emissive: texture_2d<f32>;
@group(1) @binding(3) var bent_normal_tex: texture_2d<f32>;
@group(1) @binding(4) var fallback_normals: texture_2d<f32>;
@group(1) @binding(5) var env_sampler: sampler;
@group(1) @binding(6) var env_diffuse: texture_cube<f32>;
@group(1) @binding(7) var env_specular: texture_cube<f32>;
@group(1) @binding(8) var env_brdf: texture_2d<f32>;

fn v15_view_pos(gid_xy: vec2<u32>, z_lin: f32) -> vec3<f32> {
  let u = (f32(gid_xy.x) + 0.5) / f32(max(cp.width, 1u));
  let v = (f32(gid_xy.y) + 0.5) / f32(max(cp.height, 1u));
  let ndc_x = u * 2.0 - 1.0;
  let ndc_y = 1.0 - v * 2.0;
  if (cp.orthographic != 0u) {
    return vec3<f32>(ndc_x * cp.tan_half_fov_x + cp.proj_offset_x, ndc_y * cp.tan_half_fov_y + cp.proj_offset_y, -z_lin);
  }
  return vec3<f32>((ndc_x * cp.tan_half_fov_x + cp.proj_offset_x) * z_lin, (ndc_y * cp.tan_half_fov_y + cp.proj_offset_y) * z_lin, -z_lin);
}

// A zero-density atmosphere without a backdrop still clamps negative RGB.
// When it is folded into this pass, keep that clamp before blending glass.
fn v15_store(coord: vec2i, rgb: vec3f, alpha: f32) {
  let color = select(rgb, max(rgb, vec3f(0)), (cp.flags & 128u) != 0u);
  textureStore(composited_out, coord, vec4f(color, alpha));
}

fn v15_view_dir(gid_xy: vec2<u32>, z_lin: f32) -> vec3<f32> {
  if (cp.orthographic != 0u) { return vec3<f32>(0.0, 0.0, 1.0); }
  let u = (f32(gid_xy.x) + 0.5) / f32(cp.width);
  let v = (f32(gid_xy.y) + 0.5) / f32(cp.height);
  let pos_v = vec3<f32>(
    ((u * 2.0 - 1.0) * cp.tan_half_fov_x + cp.proj_offset_x) * z_lin,
    ((1.0 - v * 2.0) * cp.tan_half_fov_y + cp.proj_offset_y) * z_lin,
    -z_lin,
  );
  return normalize(-pos_v);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= cp.width || gid.y >= cp.height) { return; }
  let coord = vec2<i32>(gid.xy);
  let base = textureLoad(scene_color, coord, 0);
  var rgb = max(base.rgb, vec3<f32>(0.0));
  let z_lin = textureLoad(linear_depth, coord, 0).x;

  // Class 0: Sky / empty background — pass through verbatim, preserving true canvas alpha!
  if (z_lin >= cp.far_plane * 0.995) {
    v15_store(coord, rgb, base.a);
    return;
  }

  let ao_sample = textureLoad(ao_ssgi_tex, coord, 0);
  let contact_flags = textureLoad(gbuf_reactive_flags, coord, 0).rg;
  let flag_word = contact_flags.g;
  let mrt_flags = f3d_unpack_mrt_flags(flag_word);
  let has_gbuf = (mrt_flags & 8u) != 0u;
  let forward_indirect = (mrt_flags & 1u) != 0u;
  let emissive_dom = (mrt_flags & 2u) != 0u;
  let no_fog = (mrt_flags & 16u) != 0u;

  let di_f = di.di_flags.x;
  let has_env = (di_f & 1u) != 0u;
  let has_sep_emissive = (di_f & 2u) != 0u;
  let has_bent_normal = (di_f & 4u) != 0u;
  let has_fallback_normals = (di_f & 8u) != 0u;
  let env_multi_scatter = (di_f & 16u) != 0u;

  // Class 1: Non-GBuffer pixel (e.g. TSL NodeMaterial / ShaderMaterial with writeMask=0 on attachments 1..N)
  if (!has_gbuf) {
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let emissive_guard = smoothstep(1.2, 3.0, luma);
    if ((cp.flags & 1u) != 0u) {
      let vis = clamp(ao_sample.a, 0.0, 1.0);
      rgb *= mix(mix(1.0, vis, cp.ao_strength), 1.0, emissive_guard);
    }
    // Custom programs own their final color. Only separated direct light
    // can receive a contact shadow.
    if ((cp.flags & 16u) != 0u) {
      rgb += max(ao_sample.rgb, vec3<f32>(0.0)) * (cp.ssgi_strength * (1.0 - emissive_guard));
    }
    if ((cp.flags & 4u) != 0u && has_fallback_normals) {
      let refl = textureLoad(ssr_tex, coord, 0);
      let hit_conf = clamp(refl.a * cp.ssr_strength, 0.0, 1.0) * (1.0 - emissive_guard);
      if (hit_conf > 1e-4) {
        let fnm = textureLoad(fallback_normals, coord, 0);
        let n_v = normalize(select(vec3<f32>(0.0, 0.0, 1.0), fnm.xyz, dot(fnm.xyz, fnm.xyz) > 1e-6));
        let roughness = clamp(fnm.w, 0.02, 1.0);
        let view_v = v15_view_dir(gid.xy, z_lin);
        let fresnel = f3d_schlick_fresnel_roughness(max(dot(n_v, view_v), 0.0), vec3<f32>(0.04), roughness);
        rgb = mix(rgb, max(refl.rgb, vec3<f32>(0.0)), clamp(fresnel * hit_conf, vec3<f32>(0.0), vec3<f32>(1.0)));
      }
    }
    v15_store(coord, rgb, base.a);
    return;
  }

  let g_nm = textureLoad(gbuf_normal_material, coord, 0);
  let g_albedo = textureLoad(gbuf_albedo_ao, coord, 0);
  let n_v = f3d_oct_decode(g_nm.xy);
  let roughness = clamp(g_nm.z, 0.045, 1.0);
  let metalness = clamp(g_nm.w, 0.0, 1.0);
  let albedo = clamp(g_albedo.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  let mat_ao = clamp(g_albedo.a, 0.0, 1.0);
  let view_v = v15_view_dir(gid.xy, z_lin);
  let nv = clamp(dot(n_v, view_v), 0.0, 1.0);

  // Class 2: Forward-indirect opaque MRT pixel (clearcoat, custom-IOR physical, phong, lambert, toon, matcap, unlit, normal)
  let bounce_albedo = f3d_bounce_dielectric_albedo(albedo, metalness);
  if (forward_indirect) {
    if (!emissive_dom) {
      if ((cp.flags & 1u) != 0u) {
        let mb_ao = f3d_jimenez_multibounce_ao(clamp(ao_sample.a, 0.0, 1.0), bounce_albedo);
        rgb *= mix(vec3<f32>(1.0), mb_ao, cp.ao_strength * 0.5);
      }
      if ((cp.flags & 16u) != 0u) {
        rgb += max(ao_sample.rgb, vec3<f32>(0.0)) * cp.ssgi_strength * bounce_albedo * (1.0 - metalness);
      }
      if ((cp.flags & 4u) != 0u) {
        let refl = textureLoad(ssr_tex, coord, 0);
        let pre_scaled = (cp.flags & 64u) != 0u;
        let hit_conf = select(clamp(refl.a * cp.ssr_strength, 0.0, 1.0), clamp(refl.a, 0.0, 1.0), pre_scaled);
        if (hit_conf > 1e-4) {
          let f0 = mix(vec3<f32>(0.04), albedo, metalness);
          let fresnel = f3d_schlick_fresnel_roughness(nv, f0, roughness);
          rgb = mix(rgb, max(refl.rgb, vec3<f32>(0.0)), clamp(fresnel * hit_conf, vec3<f32>(0.0), vec3<f32>(1.0)));
        }
      }
    }
    v15_store(coord, rgb, base.a);
    return;
  }

  // Class 3: Deferred-Indirect Standard PBR opaque pixel
  let emissive = select(vec3<f32>(0.0), max(textureLoad(gbuf_emissive, coord, 0).rgb, vec3<f32>(0.0)), has_sep_emissive);
  var direct = rgb;
  let mixed_emission = (mrt_flags & 32u) != 0u;
  if ((cp.flags & 2u) != 0u && (has_sep_emissive || !(mixed_emission || emissive_dom))) {
    let cs = textureLoad(contact_tex, coord, 0).x;
    var visibility = vec3f(clamp(cs, 0.0, 1.0));
    if (cs < 0.0 && flag_word < 0.0) {
      let steps = u32(-cs - 1.0);
      let a = f32(steps & 31u) / 16.0;
      let b = f32((steps >> 5u) & 31u) / 16.0;
      let words = pack2x16float(abs(contact_flags)) - 0x3c003c00u;
      let shift = vec3u(0u, 4u, 8u);
      let first = vec3f((vec3u(words >> 16u) >> shift) & vec3u(15u)) / 15.0;
      if ((words & 0x1000u) != 0u) {
        let c = f32(steps >> 10u) / 16.0;
        let both = vec3f((vec3u(words) >> shift) & vec3u(15u)) / 15.0;
        visibility = first * a + (both - first) * b + (vec3f(1.0) - both) * c;
      } else {
        visibility = mix(vec3f(b), vec3f(a), first);
      }
    }
    direct *= mix(vec3f(1.0), visibility, cp.contact_strength);
  }

  let refl_v = reflect(-view_v, n_v);
  var bn_v = n_v;
  if (has_bent_normal) {
    let bn_raw = textureLoad(bent_normal_tex, coord, 0).xyz;
    let bn_len2 = dot(bn_raw, bn_raw);
    if (bn_len2 > 1e-4) {
      let bn_cand = bn_raw * inverseSqrt(bn_len2);
      if (dot(bn_cand, n_v) > 0.0) { bn_v = bn_cand; }
    }
  }

  let vis_ao = select(1.0, clamp(ao_sample.a, 0.0, 1.0), (cp.flags & 1u) != 0u);
  let mb_ao = mix(vec3<f32>(1.0), f3d_jimenez_multibounce_ao(vis_ao, bounce_albedo), cp.ao_strength) * mat_ao;

  let world_from_view = mat3x3<f32>(
    di.world_from_view_0.xyz,
    di.world_from_view_1.xyz,
    di.world_from_view_2.xyz,
  );
  let env_from_world = mat3x3<f32>(
    di.env_from_world_0.xyz,
    di.env_from_world_1.xyz,
    di.env_from_world_2.xyz,
  );
  let bn_w = normalize(world_from_view * bn_v);
  let refl_w = normalize(world_from_view * refl_v);

  let dfg_raw = select(
    f3d_env_dfg_approx(roughness, nv),
    textureSampleLevel(env_brdf, env_sampler, vec2<f32>(roughness, nv), 0.0).rg,
    has_env,
  );

  var single = vec3<f32>(0.0);
  var multiple = vec3<f32>(0.0);
  var diff_energy = vec3<f32>(1.0);
  if (env_multi_scatter) {
    let pos_dfg = max(dfg_raw, vec2<f32>(0.0));
    let bounded_dfg = pos_dfg / max(1.0, pos_dfg.x + pos_dfg.y);
    let dielectric = vec3<f32>(0.04);
    let single_diel = dielectric * bounded_dfg.x + vec3<f32>(bounded_dfg.y);
    let single_metal = albedo * bounded_dfg.x + vec3<f32>(bounded_dfg.y);
    let mult_diel = f3d_env_multiscatter(dielectric, 1.0, bounded_dfg);
    let mult_metal = f3d_env_multiscatter(albedo, 1.0, bounded_dfg);
    single = mix(single_diel, single_metal, metalness);
    multiple = mix(mult_diel, mult_metal, metalness);
    diff_energy = max(vec3<f32>(0.0), vec3<f32>(1.0) - single_diel - mult_diel);
  } else {
    let f0 = mix(vec3<f32>(0.04), albedo, metalness);
    single = f0 * dfg_raw.x + vec3<f32>(dfg_raw.y);
    diff_energy = max(vec3<f32>(0.0), vec3<f32>(1.0) - single);
  }

  let env_intensity = di.world_from_view_0.w;
  let env_max_mip = di.world_from_view_1.w;
  let env_irrad = select(
    vec3<f32>(0.0),
    max(textureSampleLevel(env_diffuse, env_sampler, env_from_world * bn_w, 0.0).rgb, vec3<f32>(0.0)) * env_intensity,
    has_env,
  );

  var light_irrad = di.ambient_rgb.rgb;
  let hemi_count = u32(di.ambient_rgb.w + 0.5);
  if (hemi_count >= 1u) {
    let w0 = dot(bn_w, di.hemi0_dir.xyz) * 0.5 + 0.5;
    light_irrad += mix(di.hemi0_ground.rgb, di.hemi0_sky.rgb, w0);
  }
  if (hemi_count >= 2u) {
    let w1 = dot(bn_w, di.hemi1_dir.xyz) * 0.5 + 0.5;
    light_irrad += mix(di.hemi1_ground.rgb, di.hemi1_sky.rgb, w1);
  }
  if (hemi_count >= 3u) {
    let w2 = dot(bn_w, di.hemi2_dir.xyz) * 0.5 + 0.5;
    light_irrad += mix(di.hemi2_ground.rgb, di.hemi2_sky.rgb, w2);
  }
  if (hemi_count >= 4u) {
    let w3 = dot(bn_w, di.hemi3_dir.xyz) * 0.5 + 0.5;
    light_irrad += mix(di.hemi3_ground.rgb, di.hemi3_sky.rgb, w3);
  }

  let view_pos = v15_view_pos(gid.xy, z_lin);
  let world_pos = gi_u.cam_pos.xyz + world_from_view * view_pos;
  let view_w = normalize(world_from_view * view_v);
  let probe_gi = f3d_sample_probe_gi(world_pos, bn_w, view_w);
  let probe_irrad_div_pi = probe_gi.rgb / 3.141592653589793;
  let probe_w = clamp(probe_gi.a, 0.0, 1.0);

  let base_diff_irrad = env_irrad + light_irrad / 3.141592653589793;
  // Exact bitmask occluded-sector complementarity (F3D-VQ2.17):
  // unoccluded far-field E_far weighted by vis_ao/mb_ao + near-field occluded SSGI bounce (zero double-counting!)
  let total_diff_irrad = mix(base_diff_irrad, probe_irrad_div_pi + light_irrad / 3.141592653589793, probe_w);
  var indirect_diff = total_diff_irrad * diff_energy * (1.0 - metalness) * albedo * mb_ao;
  if ((cp.flags & 16u) != 0u) {
    let gi_irrad = max(ao_sample.rgb, vec3<f32>(0.0)) * cp.ssgi_strength;
    indirect_diff += gi_irrad * bounce_albedo * (1.0 - metalness) * mat_ao;
  }

  let effective_ao = mix(1.0, vis_ao, cp.ao_strength) * mat_ao;
  let gtso_ao = f3d_gtso_specular_occlusion(nv, effective_ao, roughness, bn_v, refl_v);
  var spec_rad = select(
    vec3<f32>(0.0),
    max(textureSampleLevel(env_specular, env_sampler, env_from_world * refl_w, roughness * env_max_mip).rgb, vec3<f32>(0.0)) * env_intensity,
    has_env,
  );
  // Probe-normalized rough specular (F3D-VQ2.17): suppresses glowing outdoor sky on shadowed indoor rough floors!
  if (probe_w > 1e-4) {
    let env_sh_luma = max(dot(env_irrad, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.04);
    let probe_luma = dot(probe_irrad_div_pi, vec3<f32>(0.2126, 0.7152, 0.0722));
    let rough_ratio = clamp(probe_luma / env_sh_luma, 0.01, 1.25);
    let rough_mask = smoothstep(0.35, 0.70, roughness) * probe_w;
    spec_rad *= mix(1.0, rough_ratio, rough_mask);
  }
  var indirect_spec = (spec_rad * single + mix(env_irrad, probe_irrad_div_pi, probe_w) * multiple) * gtso_ao;
  if ((cp.flags & 4u) != 0u) {
    let refl = textureLoad(ssr_tex, coord, 0);
    let pre_scaled = (cp.flags & 64u) != 0u;
    let hit_conf = select(clamp(refl.a * cp.ssr_strength, 0.0, 1.0), clamp(refl.a, 0.0, 1.0), pre_scaled);
    if (hit_conf > 1e-4) {
      let ssr_spec = max(refl.rgb, vec3<f32>(0.0)) * (single + multiple) * gtso_ao;
      indirect_spec = mix(indirect_spec, ssr_spec, hit_conf);
    }
  }

  rgb = emissive + direct + indirect_diff + indirect_spec;
  if (!no_fog && di.fog_color_mode.w > 0.5) {
    rgb = f3d_apply_fog_factor(
      rgb,
      di.fog_color_mode.rgb,
      z_lin,
      u32(di.fog_color_mode.w + 0.5),
      di.world_from_view_2.w,
      di.env_from_world_0.w,
      di.env_from_world_1.w,
    );
  }
  v15_store(coord, rgb, base.a);
}
`;

/**
 * Lightweight 1-workgroup Async Interior-Occlusion Guard Probe (`F3D-VQ2.7`).
 * Samples a strided 32x32 grid (1,024 pixels across 64 threads) of opaque
 * deferred-indirect surface pixels whose world normal faces the synthesized
 * directional sun (`dot(N_w, sun_dir) > 0.25`) and counts how many received
 * near-zero direct radiance (shadowed by an overhead ceiling slab).
 * Workgroup-reduced into 2 x u32 (`[shadowed_px, total_lit_px]`, 8 bytes).
 */
export const INTERIOR_OCCLUSION_PROBE_WGSL = /* wgsl */ `
${GBUFFER_PACKING_WGSL}

struct InteriorProbeParams {
  viewport: vec4<f32>,          // (w, h, 0, sun_x)
  world_from_view_0: vec4<f32>, // (col0.xyz, sun_y)
  world_from_view_1: vec4<f32>, // (col1.xyz, sun_z)
  world_from_view_2: vec4<f32>, // (col2.xyz, 0)
}

@group(0) @binding(0) var<uniform> ip: InteriorProbeParams;
@group(0) @binding(1) var scene_color: texture_2d<f32>;
@group(0) @binding(2) var gbuf_normal_material: texture_2d<f32>;
@group(0) @binding(3) var gbuf_reactive_flags: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> probe_out: array<u32, 2>;

var<workgroup> wg_counts: array<vec2<u32>, 64>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.y * 8u + lid.x;
  let w = i32(max(ip.viewport.x, 1.0));
  let h = i32(max(ip.viewport.y, 1.0));
  let wfv = mat3x3<f32>(
    ip.world_from_view_0.xyz,
    ip.world_from_view_1.xyz,
    ip.world_from_view_2.xyz,
  );
  let sun_raw = vec3<f32>(ip.viewport.w, ip.world_from_view_0.w, ip.world_from_view_1.w);
  let sun_len = length(sun_raw);
  let sun_dir = select(vec3<f32>(0.0, 1.0, 0.0), sun_raw / sun_len, sun_len > 1e-4);

  var shadowed: u32 = 0u;
  var total_lit: u32 = 0u;
  for (var sy: u32 = 0u; sy < 4u; sy = sy + 1u) {
    let gy = lid.y * 4u + sy;
    let py = clamp(i32(((f32(gy) + 0.5) / 32.0) * f32(h)), 0, h - 1);
    for (var sx: u32 = 0u; sx < 4u; sx = sx + 1u) {
      let gx = lid.x * 4u + sx;
      let px = clamp(i32(((f32(gx) + 0.5) / 32.0) * f32(w)), 0, w - 1);
      let coord = vec2<i32>(px, py);
      let flags = f3d_unpack_mrt_flags(textureLoad(gbuf_reactive_flags, coord, 0).g);
      // Sample strictly opaque deferred-indirect non-emissive surface pixels
      if ((flags & 8u) == 0u || (flags & 3u) != 0u) { continue; }
      let g_nm = textureLoad(gbuf_normal_material, coord, 0);
      let n_w = normalize(wfv * f3d_oct_decode(g_nm.xy));
      if (dot(n_w, sun_dir) > 0.25) {
        total_lit += 1u;
        let direct = max(textureLoad(scene_color, coord, 0).rgb, vec3<f32>(0.0));
        let luma = dot(direct, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (luma < 0.02) { shadowed += 1u; }
      }
    }
  }
  wg_counts[tid] = vec2<u32>(shadowed, total_lit);
  workgroupBarrier();
  for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      wg_counts[tid] = wg_counts[tid] + wg_counts[tid + stride];
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    probe_out[0] = wg_counts[0].x;
    probe_out[1] = wg_counts[0].y;
  }
}
`;

/**
 * Texture-native TSR / TAA Resolve supporting arbitrary internal render scale (`in_w x in_h` -> `out_w x out_h`).
 * Uses depth-validated 5-tap Catmull-Rom history with a bilinear fallback,
 * 3x3 YCoCg variance clipping anti-ghosting, and Reinhard-luma HDR weighting.
 */
export const tsrResolveF32 = age => /* wgsl */ `
${tsrDepthShader(age)}

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
    0.5 * c.r - 0.5 * c.b,
    -0.25 * c.r + 0.5 * c.g - 0.25 * c.b,
  );
}

fn ycocg_to_rgb(y: vec3<f32>) -> vec3<f32> {
  let tmp = y.x - y.z;
  return max(vec3<f32>(tmp + y.y, y.x + y.z, tmp - y.y), vec3<f32>(0.0));
}

fn luma_hdr(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn tonemap_weight(c: vec3<f32>) -> vec3<f32> {
  return c / (1.0 + luma_hdr(c));
}

fn untonemap_weight(c: vec3<f32>) -> vec3<f32> {
  return c / max(1.0 - luma_hdr(c), 1e-4);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= tp.out_width || gid.y >= tp.out_height) { return; }
  let out_coord = vec2<i32>(gid.xy);
  let out_dim = vec2<f32>(f32(tp.out_width), f32(tp.out_height));
  let in_dim = vec2<f32>(f32(tp.in_width), f32(tp.in_height));
  let tex_w = select(tp.in_width, tp.tex_width, tp.tex_width > 0u);
  let tex_h = select(tp.in_height, tp.tex_height, tp.tex_height > 0u);
  let tex_dim = vec2<f32>(f32(tex_w), f32(tex_h));
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / out_dim;

  // Clamped active sub-rect sampling in pre-allocated max-extent backing texture:
  // bilinear taps stay strictly within [0.5/tex, (in - 0.5)/tex], preventing any stale border bleed.
  let active_min = vec2<f32>(0.5) / tex_dim;
  let active_max = max(in_dim - vec2<f32>(0.5), vec2<f32>(0.5)) / tex_dim;
  let unjitter_px = uv * in_dim + vec2<f32>(tp.jitter_x, tp.jitter_y);
  let unjitter_uv = clamp(unjitter_px / tex_dim, active_min, active_max);
  let cur_rgba = textureSampleLevel(current_hdr, linear_sampler, unjitter_uv, 0.0);
  let cur = clean_hdr(cur_rgba.rgb);

  let in_max = vec2<i32>(i32(tp.in_width) - 1, i32(tp.in_height) - 1);
  let in_coord = clamp(vec2<i32>(unjitter_px), vec2<i32>(0), in_max);
  let surface_z = current_depth(in_coord);
  if (resolve_immediate(in_coord,out_coord,surface_z,cur_rgba,cur)) { return; }

  let projected = reproject_uv(uv, in_coord, in_max, surface_z);
  let prev_uv = projected.xy;
  let vel = uv - prev_uv;
  var partial = vec4f(0,0,0,1);
  let support = history_support(uv, projected, surface_z, &partial);
  if (support == 0u) {
    publish_history(out_coord,surface_z,vec4f(cur,cur_rgba.a));
    return;
  }

  let sample = sample_history(support, partial, uv, prev_uv, out_coord);
  if (!all(finite_hdr(sample))) {
    publish_history(out_coord,surface_z,vec4f(cur,cur_rgba.a));
    return;
  }
  let hist_raw = clamp(sample,vec3f(0),vec3f(65504));
  // Identical samples need neither neighbourhood clipping nor a lossy
  // round trip through the HDR weighting function.
  if (all(hist_raw == cur)) {
    _ = temporal_weight(length(vel*out_dim),0.0,1.0-partial.a);
    publish_history(out_coord,surface_z,vec4f(cur,cur_rgba.a));
    return;
  }
  // 3x3 YCoCg neighborhood variance bounding box (in active internal resolution)
  let exposure = history_exposure(cur);
  var m1 = vec3<f32>(0.0);
  var m2 = vec3<f32>(0.0);
  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let sc = clamp(in_coord + vec2<i32>(dx, dy), vec2<i32>(0), in_max);
      let c_s = clean_hdr(textureLoad(current_hdr, sc, 0).rgb);
      let s = rgb_to_ycocg(tonemap_weight(c_s * exposure));
      m1 += s;
      m2 += s * s;
    }
  }
  let mean = m1 / 9.0;
  let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));
  let box_min = mean - sigma * tp.variance_gamma;
  let box_max = mean + sigma * tp.variance_gamma;

  let previous = rgb_to_ycocg(tonemap_weight(hist_raw * exposure));
  let hist_y = clamp(previous, box_min, box_max);
  let hist_clamped = ycocg_to_rgb(hist_y);

  let cur_tm = tonemap_weight(cur * exposure);
  let speed = length(vel * out_dim);
  let alpha = clamp(mix(tp.blend_min, tp.blend_max, clamp(speed * 0.125, 0.0, 1.0)), 0.02, 0.95);
  // A moving glint can stay inside the neighborhood box after it leaves
  // this pixel. Fade history out on strong local disagreement. Compare
  // channels so a saturated highlight cannot hide behind low luminance.
  let peak = max(hist_clamped, cur_tm);
  let scale = max(0.002, max(peak.r, max(peak.g, peak.b)));
  let delta = abs(hist_clamped - cur_tm);
  var reject = smoothstep(0.4 * scale, 0.8 * scale, max(delta.r, max(delta.g, delta.b)));
  if (TRACK_AGE && (tp.flags & 1u)!=0u) {
    reject=max(reject,history_change(previous,mean,sigma));
  }
  if (support == 3u) { reject = mix(1.0, reject, partial.a); }
  let weight=temporal_weight(speed,alpha,reject);
  let blended = untonemap_weight(mix(hist_clamped, cur_tm, mix(weight, 1.0, reject))) / exposure;
  publish_history(out_coord,surface_z,vec4f(clean_hdr(blended),cur_rgba.a));
}
`;

export const TEX_TSR_TAA_RESOLVE_WGSL = tsrResolveF32(false);
export const FUSED_OUTPUT_UNIFORM_BYTES = 96;

export function packFusedOutputUniforms({
  width = 1,
  height = 1,
  exposure = 1.0,
  toneMappingMode = 5, // 5 = AgX, 6 = PBR Neutral, 4 = ACES, 0 = none
  rcasSharpness = 0.25,
  bloomStrength = 0.0,
  useAutoExposure = false,
  useDisplayP3 = true,
  applySrgb = true,
  applyDither = true,
  agxLook = 'none',
  useLocalExposure = false,
  localExposureStrength = 0.0,
  applyMicroGrain = false,
  colorMatrix = null,
} = {}) {
  const buf = new ArrayBuffer(FUSED_OUTPUT_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  const lookCode = (AGX_LOOK_PARAMS[agxLook]?.code ?? 0) & 3;
  const flags =
    (useAutoExposure ? 1 : 0) |
    (useDisplayP3 && colorMatrix ? 2 : 0) |
    (applySrgb ? 4 : 0) |
    (applyDither ? 8 : 0) |
    (bloomStrength > 0 ? 16 : 0) |
    (lookCode << 5) |
    (useLocalExposure && localExposureStrength > 0 ? 128 : 0) |
    (applyMicroGrain ? 256 : 0);
  u32[0] = width >>> 0;
  u32[1] = height >>> 0;
  u32[2] = toneMappingMode >>> 0;
  u32[3] = flags >>> 0;
  f32[4] = exposure;
  f32[5] = Math.max(0.0, Math.min(2.0, rcasSharpness));
  f32[6] = Math.max(0.0, bloomStrength);
  f32[7] = useLocalExposure ? Math.max(0.0, Math.min(1.0, localExposureStrength)) : 0.0;
  // mat3x3<f32> column-major padded to 3 x vec4<f32> at byte offset 32..80 (words 8..20)
  const m = colorMatrix && colorMatrix.length === 9 ? colorMatrix : [1, 0, 0, 0, 1, 0, 0, 0, 1];
  for (let col = 0; col < 3; col++) {
    f32[8 + col * 4 + 0] = m[col * 3 + 0];
    f32[8 + col * 4 + 1] = m[col * 3 + 1];
    f32[8 + col * 4 + 2] = m[col * 3 + 2];
    f32[8 + col * 4 + 3] = 0.0;
  }
  return buf;
}

/**
 * Fused Final Presentation Pass:
 *   FidelityFX RCAS Sharpening + Bloom Combine + GPU Auto-Exposure +
 *   Quarter-Res Bilateral Local Exposure + Troy Sobotka AgX (with Blender 4.x AscCDL Looks) /
 *   Khronos PBR Neutral / ACES Tone Mapping + Display-P3 Gamut Matrix +
 *   sRGB Transfer + Blue-Noise Triangular Dither in ONE single fullscreen fragment pass.
 */
export const FUSED_FINAL_OUTPUT_WGSL = /* wgsl */ `
${BILATERAL_LOCAL_EXPOSURE_WGSL}
${AGX_PUNCHY_SHADOW_WGSL}

struct FusedOutputParams {
  width: u32,
  height: u32,
  tone_mode: u32,
  flags: u32,        // bit0=autoExposure, bit1=colorMatrix, bit2=srgbOetf, bit3=dither, bit4=bloom, bits5..6=agxLook, bit7=localExposure
  exposure: f32,
  rcas_sharpness: f32,
  bloom_strength: f32,
  local_exp_strength: f32,
  col0: vec4<f32>,
  col1: vec4<f32>,
  col2: vec4<f32>,
}

@group(0) @binding(0) var<uniform> fo: FusedOutputParams;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var<storage, read> auto_exp: vec4<f32>;
@group(0) @binding(5) var local_exp_grid: texture_3d<f32>;

fn fo_luma(c: vec3<f32>) -> f32 {
  return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn fo_ign(p: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn fo_linear_to_srgb(v: vec3<f32>) -> vec3<f32> {
  return select(12.92 * v, 1.055 * pow(max(v, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055, v > vec3<f32>(0.0031308));
}

fn fo_dither(color: vec3<f32>, xy: vec2<f32>) -> vec3<f32> {
  let n0 = fo_ign(xy);
  let n1 = fo_ign(xy + vec2<f32>(1.0, 0.0));
  let tr = (n0 - n1) * (0.5 / 255.0);
  let tg = (fo_ign(xy + vec2<f32>(0.0, 1.0)) - n0) * (0.5 / 255.0);
  let tb = (n1 - fo_ign(xy + vec2<f32>(1.0, 1.0))) * (0.5 / 255.0);
  return clamp(color + vec3<f32>(tr, tg, tb), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fo_rcas_compress(c: vec3<f32>) -> vec3<f32> {
  return c / (1.0 + fo_luma(c));
}

fn fo_rcas_decompress(c: vec3<f32>) -> vec3<f32> {
  return c / max(1.0 - fo_luma(c), 1e-4);
}

fn fo_rcas(coord: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
  let c_rgba = textureLoad(hdr_tex, coord, 0);
  if (fo.rcas_sharpness >= 1.99) { return c_rgba; }
  // Run FidelityFX RCAS inside reversible Reinhard-luma space so LDR pixels sharpen cleanly
  // (no dead zero-weight clamp) and unclamped HDR highlights sharpen without overshoot halos.
  let c = fo_rcas_compress(max(c_rgba.rgb, vec3<f32>(0.0)));
  let n = fo_rcas_compress(max(textureLoad(hdr_tex, clamp(coord + vec2<i32>(0, -1), vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb, vec3<f32>(0.0)));
  let s = fo_rcas_compress(max(textureLoad(hdr_tex, clamp(coord + vec2<i32>(0,  1), vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb, vec3<f32>(0.0)));
  let w = fo_rcas_compress(max(textureLoad(hdr_tex, clamp(coord + vec2<i32>(-1, 0), vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb, vec3<f32>(0.0)));
  let e = fo_rcas_compress(max(textureLoad(hdr_tex, clamp(coord + vec2<i32>( 1, 0), vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb, vec3<f32>(0.0)));
  let lc = fo_luma(c);
  let ln = fo_luma(n);
  let ls = fo_luma(s);
  let lw = fo_luma(w);
  let le = fo_luma(e);
  let mn4 = min(min(n, s), min(w, e));
  let mx4 = max(max(n, s), max(w, e));
  let mn4_l = min(min(ln, ls), min(lw, le));
  let mx4_l = max(max(ln, ls), max(lw, le));
  let min_l = min(lc, mn4_l);
  let max_l = max(lc, mx4_l);
  let peak_limit = 0.25 - (1.0 / 16.0);
  let peak_l = max(1.0, max_l * 1.25);
  let hit_min = min_l / max(4.0 * mx4_l, 1e-5);
  let hit_max = (peak_l - max_l) / min(4.0 * mn4_l - 4.0 * peak_l, -1e-5);
  let lobe = max(-hit_min, hit_max);
  let sharp_scale = exp2(-fo.rcas_sharpness);
  let weight = clamp(max(-peak_limit, min(lobe, 0.0)) * sharp_scale, -peak_limit, 0.0);
  let sharpened_c = clamp((c + (n + s + w + e) * weight) / max(1.0 + 4.0 * weight, 1e-4), min(mn4, c), max(mx4, c));
  return vec4<f32>(max(fo_rcas_decompress(sharpened_c), vec3<f32>(0.0)), c_rgba.a);
}

fn fo_tonemap(input_color: vec3<f32>, exposure: f32, uv: vec2<f32>) -> vec3<f32> {
  if (fo.tone_mode == 0u) { return input_color; }
  var color = max(input_color, vec3<f32>(0.0)) * exposure;
  if ((fo.flags & 128u) != 0u && fo.local_exp_strength > 1e-4) {
    color = f3d_apply_local_exposure(color, uv, local_exp_grid, linear_sampler, fo.local_exp_strength);
  }
  if (fo.tone_mode == 5u) {
    // Troy Sobotka AgX (Three.js r186 matrices) + optional F3D creative look
    let to_rec2020 = mat3x3<f32>(vec3<f32>(0.6274, 0.0691, 0.0164), vec3<f32>(0.3293, 0.9195, 0.0880), vec3<f32>(0.0433, 0.0113, 0.8956));
    let from_rec2020 = mat3x3<f32>(vec3<f32>(1.6605, -0.1246, -0.0182), vec3<f32>(-0.5876, 1.1329, -0.1006), vec3<f32>(-0.0728, -0.0083, 1.1187));
    let inset = mat3x3<f32>(vec3<f32>(0.856627153315983, 0.137318972929847, 0.11189821299995), vec3<f32>(0.0951212405381588, 0.761241990602591, 0.0767994186031903), vec3<f32>(0.0482516061458583, 0.101439036467562, 0.811302368396859));
    let outset = mat3x3<f32>(vec3<f32>(1.1271005818144368, -0.1413297634984383, -0.14132976349843826), vec3<f32>(-0.11060664309660323, 1.157823702216272, -0.11060664309660294), vec3<f32>(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
    color = inset * (to_rec2020 * color);
    color = clamp((log2(max(color, vec3<f32>(1e-10))) + 12.47393) / (4.026069 + 12.47393), vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = color * color;
    let x4 = x2 * x2;
    color = 15.5 * x4 * x2 - 40.14 * x4 * color + 31.96 * x4 - 6.868 * x2 * color + 0.4298 * x2 + 0.1191 * color - 0.00232;
    let look_code = (fo.flags >> 5u) & 3u;
    var agx_out = clamp(outset * color, vec3<f32>(0.0), vec3<f32>(1.0));
    if (look_code != 0u) {
      let cdl_pow = select(1.28, 1.10, look_code == 1u);
      let cdl_sat = select(1.25, 1.10, look_code == 1u);
      var p = pow(agx_out, vec3<f32>(cdl_pow));
      if (look_code == 2u) { p = f3d_punchy_shadow(agx_out, p); }
      let l = dot(p, vec3<f32>(0.2126, 0.7152, 0.0722));
      agx_out = clamp(mix(vec3<f32>(l), p, cdl_sat), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    color = pow(agx_out, vec3<f32>(2.2));
    return clamp(from_rec2020 * color, vec3<f32>(0.0), vec3<f32>(1.0));
  }
  if (fo.tone_mode == 4u) {
    let im = mat3x3<f32>(vec3<f32>(0.59719, 0.07600, 0.02840), vec3<f32>(0.35458, 0.90834, 0.13383), vec3<f32>(0.04823, 0.01566, 0.83777));
    let om = mat3x3<f32>(vec3<f32>(1.60475, -0.10208, -0.00327), vec3<f32>(-0.53108, 1.10813, -0.07276), vec3<f32>(-0.07367, -0.00605, 1.07602));
    color = im * (color / 0.6);
    color = (color * (color + 0.0245786) - 0.000090537) / (color * (0.983729 * color + 0.4329510) + 0.238081);
    return clamp(om * color, vec3<f32>(0.0), vec3<f32>(1.0));
  }
  // Khronos PBR Neutral fallback
  let x = min(color.r, min(color.g, color.b));
  let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
  color -= offset;
  let peak = max(color.r, max(color.g, color.b));
  if (peak < 0.76) { return color; }
  let d = 0.24;
  let new_peak = 1.0 - d * d / (peak + d - 0.76);
  color *= new_peak / peak;
  let g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0);
  return mix(color, vec3<f32>(new_peak), g);
}

@vertex fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((idx << 1u) & 2u), f32(idx & 2u));
  return vec4<f32>(p * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

@fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(i32(fo.width), i32(fo.height));
  let coord = clamp(vec2<i32>(pos.xy), vec2<i32>(0), dims - vec2<i32>(1));
  let sharpened = fo_rcas(coord, dims);
  var color = sharpened.rgb;
  let uv = pos.xy / vec2<f32>(f32(fo.width), f32(fo.height));
  if ((fo.flags & 16u) != 0u) {
    color += max(textureSampleLevel(bloom_tex, linear_sampler, uv, 0.0).rgb, vec3<f32>(0.0)) * fo.bloom_strength;
  }
  let ae_mult = select(1.0, clamp(auto_exp.x, 0.0625, 16.0), (fo.flags & 1u) != 0u);
  color = fo_tonemap(color, fo.exposure * ae_mult, uv);
  if ((fo.flags & 2u) != 0u) {
    let cm = mat3x3<f32>(fo.col0.xyz, fo.col1.xyz, fo.col2.xyz);
    color = clamp(cm * color, vec3<f32>(0.0), vec3<f32>(1.0));
  }
  if ((fo.flags & 4u) != 0u) {
    color = fo_linear_to_srgb(color);
  }
  if ((fo.flags & 256u) != 0u) {
    // F3D-VQ2.22: Deterministic luminance-adaptive deep-shadow micro-grain (cinematic only, 0 in midtones/highlights)
    let lum_s = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    let shadow_w = smoothstep(0.14, 0.01, lum_s);
    let ign_g = fract(52.9829189 * fract(dot(pos.xy, vec2<f32>(0.06711056, 0.00583715))));
    let grain = (ign_g * 2.0 - 1.0) * 0.0025 * shadow_w;
    color = clamp(color + vec3<f32>(grain), vec3<f32>(0.0), vec3<f32>(1.0));
  }
  if ((fo.flags & 8u) != 0u) {
    color = fo_dither(color, pos.xy);
  }
  return vec4<f32>(color, clamp(sharpened.a, 0.0, 1.0));
}
`;

/**
 * Creates a zero-ingress, zero-blit 2D Texture-Native Visual Quality Pipeline owner.
 */
export async function createGpuTextureVisualPipeline(device, options = {}) {
  const {signal} = options;
  if (signal?.aborted) throw signal.reason ?? new DOMException('Aborted', 'AbortError');
  // Promise.all can fail before a sibling even finishes acquiring its resources.
  // Take each effect as soon as it settles, including after its owner has stopped.
  const acquired = new Set();
  let active, closed = false, terminal, rejectSetup, unsubscribe;
  const stopped = new Promise((_, reject) => { rejectSetup = reject; });
  function drop(value) {
    if (value.dispose) value.dispose();
    else value.destroy?.();
  }
  function live() { if (closed) throw terminal; }
  function own(value) {
    if (value && closed) drop(value);
    else if (value) acquired.add(value);
    live();
    return value;
  }
  function release() {
    closed = true;
    active = null;
    unsubscribe?.();
    let failure;
    for (const value of acquired) {
      try { drop(value); } catch (error) { failure ??= error; }
    }
    acquired.clear();
    if (failure && !terminal) throw failure;
  }
  function stop(error) {
    if (closed) return;
    terminal = error;
    rejectSetup(error);
    if (active) active.dispose();
    else release();
  }
  const abort = () => stop(signal.reason ?? new DOMException('Aborted', 'AbortError'));
  if (device?.lost?.then) unsubscribe = subscribeGpuDeviceLoss(device.lost,
    info => stop(new Error(`F3D_TEX_VISUAL_DEVICE_LOST: ${info?.message ?? 'Device lost'}`)), stop);
  try {
    signal?.addEventListener('abort', abort, {once: true});
    const preparing = prepareTexturePipeline(device, options, {
      live, release,
      buffer: descriptor => own(device.createBuffer(descriptor)),
      effect: async create => { live(); return own(await create()); },
    });
    const result = await Promise.race([preparing, stopped]);
    live();
    active = result;
    return active;
  } catch (error) {
    stop(error);
    throw error;
  } finally {
    // Once published, the renderer owns teardown at a safe frame boundary.
    signal?.removeEventListener('abort', abort);
  }
}

async function prepareTexturePipeline(device, {
  visualPreset = 'studio',
  temporalAge = true,
  outputFormat = 'rgba8unorm',
  enableAutoExposure = true,
  enableAtmosphere = false,
  agxLook,
  ssgiPassBuilder = null,
  wasm = null,
  sampleCount = null,
  shaderF16 = 'auto',
}, {live, release, buffer, effect}) {
  const preset = resolveVisualPreset(visualPreset);
  const resolvedAgxLook = resolveAgxLook(agxLook, preset);
  const provenance = visualPresetProvenance(preset);
  if (preset.isParity) {
    throw new RangeError('F3D_TEX_VISUAL_PARITY: texture-native visual pipeline is strictly opt-in for studio/cinematic presets');
  }

  const usingShaderF16 = resolveShaderF16Enabled(device, shaderF16, {isParity: preset.isParity});
  const activeBilateralWgsl = usingShaderF16 ? BILATERAL_HALF_TO_FULL_UPSAMPLE_F16_WGSL : BILATERAL_HALF_TO_FULL_UPSAMPLE_WGSL;
  // Keep full precision depth and sample age in one read. An explicit
  // memory cap retains the existing depth-only attachment and resolve.
  const trackAge = temporalAge && preset.taa.enabled;
  const depthHistoryFormat = trackAge ? 'rg32float' : 'r32float';
  const activeTsrWgsl = (usingShaderF16 ? tsrResolveF16 : tsrResolveF32)(trackAge);
  const activeSsgiTemporalWgsl = usingShaderF16 ? SSGI_TEMPORAL_ACCUM_F16_WGSL : SSGI_TEMPORAL_ACCUM_WGSL;

  const inlineDepth = sampleCount === 1 && !ssgiPassBuilder;
  const depthShader = inlineDepth ? inlineDepthShader : code => code;
  const wantAtmosphere = Boolean(enableAtmosphere || preset.atmosphere?.enabled);
  const computeModule = (label, code) => device.createShaderModule({label: `f3d-texvis-${label}`, code: depthShader(code)});
  const velocityModule = computeModule('cam-vel', TEX_CAMERA_VELOCITY_WGSL);
  const compileCompute = async (label, source, entryPoint = 'main') => {
    const module = typeof source === 'string' ? computeModule(label, source) : source;
    return device.createComputePipelineAsync({label: `f3d-texvis-${label}`, layout: 'auto', compute: {module, entryPoint}});
  };
  // SSR and standalone GI use the same single-output pipeline. Use the
  // second pipeline slot for MRT radiance and bent normals together.
  const singleUpsample = compileCompute('bilateral-up', activeBilateralWgsl);

  const [
    depthLinPipe,
    depthLinMsaaPipe,
    spdHizPipe,
    depthNormalsPipe,
    contactPipe,
    hdrHeadPipe,
    hdrTailPipe,
    haloPipe,
    ssrHalfPipe,
    ssrHalfV15Pipe,
    bilateralUpsamplePipe,
    mrtCompositePipe,
    mrtV15CompositePipe,
    interiorProbePipe,
    camVelPipe,
    motionMergePipe,
    tsrTaaPipe,
    motionTileMaxPipe,
    motionNeighborMaxPipe,
    motionBlurPipe,
    autoExposure,
    ssgiPass,
    hillaireAtmo,
    probeGi,
    reflectionProbes,
  ] = await Promise.all([
    inlineDepth ? null : compileCompute('depth-lin', TEX_DEPTH_LINEARIZE_WGSL),
    inlineDepth ? null : compileCompute('depth-lin-msaa', TEX_DEPTH_LINEARIZE_MSAA_WGSL),
    compileCompute('spd-hiz', SPD_HIZ_DEPTH_PYRAMID_WGSL),
    compileCompute('depth-normals', TEX_DEPTH_NORMALS_WGSL),
    compileCompute('contact-shadows', TEX_CONTACT_SHADOWS_WGSL),
    compileCompute('hdr-mips-1-4', SPD_HDR_KARIS_PYRAMID_WGSL),
    compileCompute('hdr-mips-5-6', SPD_HDR_KARIS_PYRAMID_WGSL, 'tail'),
    preset.bloom.canvasMode ? compileCompute('halo', CINEMATIC_HALO_WGSL) : null,
    compileCompute('ssr-half', HIZ_SSR_HALF_RES_TEX_WGSL),
    compileCompute('ssr-half-v15', HIZ_SSR_HALF_RES_V15_WGSL),
    singleUpsample,
    compileCompute('mrt-composite', TEX_MRT_COMPOSITE_WGSL),
    compileCompute('mrt-v15-composite', TEX_MRT_V15_COMPOSITE_WGSL),
    compileCompute('interior-probe', INTERIOR_OCCLUSION_PROBE_WGSL),
    compileCompute('cam-vel', velocityModule),
    compileCompute('motion-merge', velocityModule, 'merge'),
    compileCompute('tsr-taa', activeTsrWgsl),
    compileCompute('motion-tile-max', MOTION_TILE_MAX_WGSL),
    compileCompute('motion-neighbor-max', MOTION_NEIGHBOR_MAX_WGSL),
    compileCompute('motion-blur-tile', MOTION_BLUR_TILE_GATHER_WGSL),
    enableAutoExposure && preset.exposure?.auto ? effect(() => createGpuAutoExposure(device, {...preset.exposure, checkLive: live})) : null,
    typeof ssgiPassBuilder === 'function'
      ? effect(() => ssgiPassBuilder(device, preset))
      : preset.ao?.ssgi
        ? effect(() => createGpuSsgiBitmaskPass(device, preset, null, depthShader, {
            temporalAccumWgsl: activeSsgiTemporalWgsl, singleUpsample, checkLive: live,
            pairedUpsample: compileCompute('ssgi-upsample-paired',
              usingShaderF16 ? bilateralUpsampleF16Wgsl(true) : bilateralUpsampleWgsl(true)),
          }))
        : null,
    // Studio packages omit this module. Resolve it only for an atmosphere owner.
    wantAtmosphere
      ? import('./gpu_atmosphere_froxel.mjs').then(({createGpuHillaireAtmosphere}) => effect(() => createGpuHillaireAtmosphere(device, {
          label: 'f3d-texvis-hillaire',
          checkLive: live,
          enableFroxelFog: preset.atmosphere?.froxelFog === true && preset.name === 'cinematic',
          transformApplyWgsl: inlineDepth ? (code => inlineDepthShader(code, 'linear_depth')) : null,
        })))
      : null,
    preset.gi?.enabled === true
      ? effect(() => createGpuProbeGiEngine(device, {
          checkLive: live,
          grid: preset.gi.probeGrid ?? [8, 4, 8],
          label: 'f3d-texvis-probe-gi',
        }))
      : null,
    typeof device.createRenderPipelineAsync === 'function'
      ? effect(() => createGpuReflectionProbeSystem(device, {
          checkLive: live,
          depthShaderTransform: inlineDepth ? inlineDepthShader : null,
          // The probe path requires MRT, depth and normals. With SSR enabled
          // these are exactly the prerequisites for producing ssrHalf below.
          ssrUpsample: preset.ssr.enabled ? (usingShaderF16 ? bilateralUpsampleF16Wgsl : bilateralUpsampleWgsl) : null,
          label: 'f3d-texvis-refl-probes',
        }))
      : null,
  ]);
  live();

  const linearSampler = device.createSampler({
    label: 'f3d-texvis-linear-sampler',
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'nearest',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  });
  const envTrilinearSampler = device.createSampler({
    label: 'f3d-texvis-env-sampler',
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  });

  const probeUniformBuf = buffer({label: 'f3d-tv-interior-probe-u', size: 64, usage: 64 | 8});
  const probeOutBuf = buffer({label: 'f3d-tv-interior-probe-out', size: 8, usage: 128 | 4}); // STORAGE | COPY_SRC
  const probeReadBuf = buffer({label: 'f3d-tv-interior-probe-read', size: 8, usage: 8 | 1}); // COPY_DST | MAP_READ
  let probeReadbackInFlight = false;
  let probePendingCallback = null;

  const fusedMod = device.createShaderModule({label: 'f3d-texvis-fused-out', code: FUSED_FINAL_OUTPUT_WGSL});
  const fusedPipelines = new Map();
  async function ensureFusedPipeline(fmt) {
    if (fusedPipelines.has(fmt)) return fusedPipelines.get(fmt);
    const p = await device.createRenderPipelineAsync({
      label: `f3d-texvis-fused-${fmt}`,
      layout: 'auto',
      vertex: {module: fusedMod, entryPoint: 'vs_main'},
      fragment: {module: fusedMod, entryPoint: 'fs_main', targets: [{format: fmt}]},
      primitive: {topology: 'triangle-list'},
    });
    fusedPipelines.set(fmt, p);
    return p;
  }
  await ensureFusedPipeline(outputFormat);
  live();

  let disposed = false;
  let res = null;
  let historyFlip = 0;
  let framesExecuted = 0;
  let previousSky = false, previousFog = false, previousTransparent = false, previousHasDepth = false;
  let usingProbes = false;
  let usingReflectionProbes = false;
  let totalPasses = 0;
  let allocationCount = 0;
  let fallbackTex1x1 = null;
  let fallbackBlack1x1 = null;
  let fallbackCube1x1 = null;
  let fallbackCubeView = null;
  let fallbackDepth1x1 = null;
  let fallback3d1x1 = null;
  let fallback3dView = null;
  const bindings = createVisualBindings(device);
  const retiredSets = new Set();

  function allocateExtent(fixed, inW, inH, outW, outH) {
    const trackT = (label, w, h, format, extraUsage = 0) => fixed.texture({
      label,
      size: [Math.max(1, w), Math.max(1, h), 1],
      format,
      usage: TEX_BINDING | STORAGE_BINDING | COPY_SRC | extraUsage,
    });
    const trackU = (label, size) => fixed.buffer({label, size: Math.max(16, size), usage: BUF_UNIFORM | BUF_COPY_DST});

    const m1W = Math.max(inW >> 1, 1), m1H = Math.max(inH >> 1, 1);
    const m2W = Math.max(m1W >> 1, 1), m2H = Math.max(m1H >> 1, 1);
    const m3W = Math.max(m1W >> 2, 1), m3H = Math.max(m1H >> 2, 1);
    const m4W = Math.max(m1W >> 3, 1), m4H = Math.max(m1H >> 3, 1);

    // Query only the application's existing Wasm instance, once per extent.
    // Legacy modules and custom SSGI passes retain their own scratch storage.
    const reuse = wasm?.f3d_visual_scratch_reuse?.(inW, inH) ?? 0;
    const shareRaw = Boolean((reuse & 1) && ssgiPass && !ssgiPassBuilder);
    const ssrHalf = trackT('f3d-tv-ssr-half', m1W, m1H, 'rgba16float');
    const ssrFull = trackT('f3d-tv-ssr-full', inW, inH, 'rgba16float');
    // Only levels 1..6 need storage. All uniform slots reuse the same chain
    // in command order. Retire it with the other extent-dependent textures.
    let radiance;
    const hdrPyramid = () => radiance ??= fixed.group(() => {
      const width = Math.max(1, outW >> 1), height = Math.max(1, outH >> 1);
      const levels = Math.min(6, 1 + Math.floor(Math.log2(Math.max(width, height))));
      const texture = fixed.texture({label: 'f3d-tv-hdr-mips', size: [width, height],
        mipLevelCount: levels, format: 'rgba16float', usage: TEX_BINDING | STORAGE_BINDING | COPY_SRC});
      // Incomplete tails still bind distinct writable views on tiny canvases.
      const views = Array.from({length: levels <= 4 ? 4 : 6}, (_, i) => i < levels
        ? texture.createView({baseMipLevel: i, mipLevelCount: 1})
        : trackT('f3d-tv-hdr-unused', 1, 1, 'rgba16float').createView());
      return {levels, views, texture};
    });
    const blurSlot = (reuse & 2) ? ssrFull : (reuse & 4) ? ssrHalf : null;
    const shareBlur = blurSlot?.width === outW && blurSlot?.height === outH;
    const compositedHdr = trackT('f3d-tv-comp-hdr', inW, inH, 'rgba16float', RENDER_ATTACHMENT);
    // Uniform slots share one set of scratch textures per extent. Only create
    // optional surfaces if a pass will actually write them.
    const scratch = (label, initial = null) => {
      let texture = initial;
      return () => texture ??= trackT(label, inW, inH, 'rgba16float');
    };
    const linearDepthTex = inlineDepth ? null : trackT('f3d-tv-lin-depth', inW, inH, 'r32float');
    const camVel = trackT('f3d-tv-cam-vel', inW, inH, 'rgba16float', RENDER_ATTACHMENT);
    let atmosphereView;
    const hizMip4Tex = trackT('f3d-tv-hiz4', m4W, m4H, 'r32float');
    const textures = {
      inW, inH, outW, outH, m1W, m1H, m2W, m2H, m3W, m3H, m4W, m4H,
      shareRaw, shareBlur,
      linearDepth: linearDepthTex,
      linearDepthView: linearDepthTex ? linearDepthTex.createView() : null,
      hizMip1: trackT('f3d-tv-hiz1', m1W, m1H, 'r32float'),
      hizMip2: trackT('f3d-tv-hiz2', m2W, m2H, 'r32float'),
      hizMip3: trackT('f3d-tv-hiz3', m3W, m3H, 'r32float'),
      hizMip4: hizMip4Tex,
      hizMip4View: hizMip4Tex.createView(),
      atmoScratchView: () => atmosphereView ??= trackT('f3d-tv-atmo-scratch', inW, inH, 'rgba16float').createView(),
      synthNormals: scratch('f3d-tv-synth-norm'),
      contactShadow: trackT('f3d-tv-contact', inW, inH, 'r32float'),
      aoSsgiFull: trackT('f3d-tv-ao-ssgi', inW, inH, 'rgba16float'),
      bentNormalFull: trackT('f3d-tv-bent-norm', inW, inH, 'rgba16float'),
      ssrHalf, ssrFull, hdrPyramid,
      compositedHdr, compositedHdrView: compositedHdr.createView(),
      camVel,
      clearCameraMotion: {
        label: 'f3d-texvis-zero-camera-motion',
        colorAttachments: [{view: camVel.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0]}],
      },
      tsrHistory: [
        trackT('f3d-tv-tsr-hist0', outW, outH, 'rgba16float', COPY_DST),
        trackT('f3d-tv-tsr-hist1', outW, outH, 'rgba16float', COPY_DST),
      ],
      tsrDepth: [
        trackT('f3d-tv-tsr-z0', outW, outH, depthHistoryFormat),
        trackT('f3d-tv-tsr-z1', outW, outH, depthHistoryFormat),
      ],
      motionBlurOut: (() => {
        let texture = shareBlur ? blurSlot : null;
        return () => texture ??= trackT('f3d-tv-mb-out', outW, outH, 'rgba16float');
      })(),
      motionTileMax: (() => {
        let texture = null;
        return () => texture ??= trackT('f3d-tv-mb-tmax', ceilDiv(outW, 16), ceilDiv(outH, 16), 'rgba16float');
      })(),
      motionNeighborMax: (() => {
        let texture = null;
        return () => texture ??= trackT('f3d-tv-mb-nmax', ceilDiv(outW, 16), ceilDiv(outH, 16), 'rgba16float');
      })(),
    };
    const slots = createVisualUniformSlots(() => fixed.group(() => ({
      ...textures,
      uDepthLin: trackU('f3d-tv-u-dlin', 32),
      uSpd: trackU('f3d-tv-u-spd', 16),
      uDepthNorm: trackU('f3d-tv-u-dnorm', 48),
      uContact: trackU('f3d-tv-u-contact', 80 + 64 * 16),
      uSsr: trackU('f3d-tv-u-ssr', 80),
      uUpsample: trackU('f3d-tv-u-up', 32),
      uComp: trackU('f3d-tv-u-comp', 64),
      uDeferredIndirect: trackU('f3d-tv-u-def-ind', DEFERRED_INDIRECT_UNIFORM_BYTES),
      uCamVel: trackU('f3d-tv-u-cvel', 96),
      uTsr: trackU('f3d-tv-u-tsr', 80),
      uMotionTile: trackU('f3d-tv-u-mtile', 32),
      uMotionNeighbor: trackU('f3d-tv-u-mneigh', 16),
      uMotionBlur: trackU('f3d-tv-u-mblur', 48),
      uFusedOut: trackU('f3d-tv-u-fout', FUSED_OUTPUT_UNIFORM_BYTES),
    })));
    return {inW, inH, outW, outH, fixed, slots, hdrPyramid, ssrHalf};
  }

  function ensureResources(inW, inH, outW, outH, encoder) {
    if (res && res.inW === inW && res.inH === inH && res.outW === outW && res.outH === outH) {
      return {r: res.slots.next(encoder), didResize: false};
    }
    const old = res;
    const {next, r, fence} = allocateVisualResources(device, fixed => {
      const next = allocateExtent(fixed, inW, inH, outW, outH);
      const r = next.slots.next(encoder);
      return {next, r, fence: old && device.queue.onSubmittedWorkDone?.()};
    });
    bindings.clear();
    allocationCount += 1;
    res = next;
    if (old) {
      retiredSets.add(old);
      const cleanup = () => {
        if (retiredSets.delete(old)) old.fixed.destroy();
      };
      if (fence) fence.then(cleanup, cleanup);
      else cleanup();
    }
    historyFlip = 0;
    return {r, didResize: true};
  }

  function ensureFallbacks() {
    if (!fallbackTex1x1) {
      fallbackTex1x1 = device.createTexture({
        label: 'f3d-tv-fallback-1x1',
        size: [1, 1, 1],
        format: 'rgba16float',
        usage: TEX_BINDING | COPY_DST,
      });
      // Default white (1,1,1,1)
      device.queue.writeTexture({texture: fallbackTex1x1}, new Uint16Array([0x3c00, 0x3c00, 0x3c00, 0x3c00]), {bytesPerRow: 8}, [1, 1, 1]);
    }
    if (!fallbackBlack1x1) {
      fallbackBlack1x1 = device.createTexture({
        label: 'f3d-tv-fallback-black-1x1',
        size: [1, 1, 1],
        format: 'rgba16float',
        usage: TEX_BINDING | COPY_DST,
      });
      device.queue.writeTexture({texture: fallbackBlack1x1}, new Uint16Array([0, 0, 0, 0]), {bytesPerRow: 8}, [1, 1, 1]);
    }
    if (!fallbackCube1x1) {
      fallbackCube1x1 = device.createTexture({
        label: 'f3d-tv-fallback-cube-1x1',
        size: [1, 1, 6],
        format: 'rgba16float',
        usage: TEX_BINDING | COPY_DST,
      });
      const zeros = new Uint16Array(6 * 4);
      device.queue.writeTexture({texture: fallbackCube1x1}, zeros, {bytesPerRow: 8, rowsPerImage: 1}, [1, 1, 6]);
      fallbackCubeView = fallbackCube1x1.createView({dimension: 'cube'});
    }
    if (!fallbackDepth1x1) {
      fallbackDepth1x1 = device.createTexture({
        label: 'f3d-tv-fallback-depth-1x1',
        size: [1, 1, 1],
        format: 'depth32float',
        usage: TEX_BINDING | RENDER_ATTACHMENT,
      });
    }
    if (!fallback3d1x1) {
      fallback3d1x1 = device.createTexture({
        label: 'f3d-tv-fallback-3d-1x1',
        dimension: '3d',
        size: [1, 1, 1],
        format: 'rgba16float',
        usage: TEX_BINDING | COPY_DST,
      });
      device.queue.writeTexture({texture: fallback3d1x1}, new Uint16Array([0, 0, 0, 0]), {bytesPerRow: 8, rowsPerImage: 1}, [1, 1, 1]);
      fallback3dView = fallback3d1x1.createView({dimension: '3d'});
    }
  }

  function dispatch(enc, pipe, entries, wx, wy = 1, wz = 1, group1Entries = null, group2Entries = null) {
    const bg0 = bindings.group(pipe, entries);
    const bg1 = group1Entries ? bindings.group(pipe, group1Entries, 1) : null;
    const bg2 = group2Entries ? bindings.group(pipe, group2Entries, 2) : null;
    const pass = enc.beginComputePass({label: pipe.label});
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg0);
    if (bg1) pass.setBindGroup(1, bg1);
    if (bg2) pass.setBindGroup(2, bg2);
    pass.dispatchWorkgroups(wx, wy, wz);
    pass.end();
  }

  const dummyProbeGiBuf = buffer({
    label: 'f3d-tv-dummy-probe-gi-u',
    size: PROBE_GI_SAMPLE_UNIFORM_BYTES,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  device.queue.writeBuffer(dummyProbeGiBuf, 0, packProbeGiSampleUniforms({active: false}));
  const dummyProbeOffsetsBuf = buffer({
    label: 'f3d-tv-dummy-probe-offsets',
    size: 16,
    usage: (globalThis.GPUBufferUsage?.STORAGE ?? 0x80) | BUF_COPY_DST,
  });
  const dummyProbeOffsetsBinding = {buffer: dummyProbeOffsetsBuf};

  const dummyAutoExpBuf = buffer({
    label: 'f3d-tv-dummy-ae',
    size: 16,
    usage: (globalThis.GPUBufferUsage?.STORAGE ?? 0x80) | BUF_COPY_DST,
  });
  device.queue.writeBuffer(dummyAutoExpBuf, 0, new Float32Array([1.0, 0.18, 0.0, 0.0]));
  function encodePyramid(encoder, pyramid, uniform, source, emission, w, h) {
    const {levels, views} = pyramid;
    dispatch(encoder, hdrHeadPipe, [
      uniform, source, views[0], views[1], views[2], views[3], emission, linearSampler,
    ], Math.max(1, w >> 4), Math.max(1, h >> 4));
    if (levels <= 4) return 1;
    dispatch(encoder, hdrTailPipe, [uniform, views[3], views[4], views[5]],
      Math.max(1, w >> 6), Math.max(1, h >> 6));
    return 2;
  }

  // The canvas calls this after transparency, temporal resolve, sharpening
  // and any depth of field. Both SSR's pyramid and its raw output are dead.
  function encodeCurrentBloom(encoder, source) {
    if (!res || disposed || source.width !== res.outW || source.height !== res.outH) {
      throw new Error('Cinematic bloom requires the current HDR output extent');
    }
    const {outW, outH, ssrHalf} = res;
    const pyramid = res.hdrPyramid();
    if (!res.bloom) {
      // Immutable per extent. The first 16 bytes also feed the presentation
      // and exposure shaders. Never rewrite the already encoded SSR uniform.
      const data = new Uint32Array(20), floats = new Float32Array(data.buffer);
      floats[2] = preset.bloom.strength;
      data[3] = pyramid.levels;
      data.set([outW, outH, pyramid.levels], 13);
      floats.set([outW, outH], 18);
      res.bloom = res.fixed.group(fixed => {
        const uniform = fixed.buffer({label: 'f3d-tv-u-halo', size: 80, usage: BUF_UNIFORM | BUF_COPY_DST});
        device.queue.writeBuffer(uniform, 0, data);
        return {uniform, view: ssrHalf.createView(), passes: pyramid.levels > 4 ? 3 : 2};
      });
    }
    const {uniform} = res.bloom;
    totalPasses += encodePyramid(encoder, pyramid, uniform, source, fallbackBlack1x1, outW, outH);
    dispatch(encoder, haloPipe, [uniform, pyramid.texture, linearSampler, ssrHalf],
      ceilDiv(ssrHalf.width, 8), ceilDiv(ssrHalf.height, 8));
    totalPasses++;
    return res.bloom;
  }

  const dummyExposure = {buffer: dummyAutoExpBuf};
  const adaptedExposure = autoExposure && {buffer: autoExposure.stateBuffer};

  return Object.freeze({
    preset,
    provenance,
    isParity: false,
    allowParityBenchmarkClaim: false,
    zeroStorageIngress: true,
    zeroBufferBlit: true,
    nonnegativeHdrOutput: outputFormat === 'rgba16float',
    // An HDR canvas may explicitly request same-size, frame-local output by
    // passing a null target. Explicit targets (including TSR) stay independent.
    canReuseHdrComposite: outputFormat === 'rgba16float',
    encodeCurrentBloom: haloPipe ? encodeCurrentBloom : null,
    get disposed() { return disposed; },
    jitterForFrame(frameIndex) {
      if (disposed || !preset.taa.enabled) return [0, 0];
      return haltonJitterPx(frameIndex >>> 0, 16);
    },
    getStats() {
      return Object.freeze({
        isParity: false,
        zeroStorageIngress: true,
        zeroBufferBlit: true,
        framesExecuted,
        passesDispatched: totalPasses,
      });
    },

    /**
     * Stage A (Pre-Transparent): Runs Depth Linearize, SPD Hi-Z, optional Depth-Normals
     * (skipped when Thin-MRT v1.5 covers all draws), Velocity, Contact Shadows, SSGI + Bent-Normal,
     * Hi-Z SSR, and MRT v1.5 / Legacy Composite into `compositedHdr` (which supports `RENDER_ATTACHMENT`
     * so post-composite transparent draws can blend directly on top before TSR/Bloom/Output!).
     */
    executePreTransparentComposite(commandEncoder, inputs) {
      if (disposed) throw new Error('F3D_TEX_VISUAL_DISPOSED');
      const {
        colorTexture,
        depthTexture = null,
        gbufNormalMaterialTexture = null,
        gbufAlbedoFlagsTexture = null,
        gbufReactiveFlagsTexture = null,
        gbufEmissiveTexture = null,
        objectMotionTexture = null,
        hasNonGbufferDraws = false,
        deferredIndirect = null,
        bloomTexture = null,
        targetTexture,
        octahedralNormals = false,
        fovYRadians = Math.PI / 3,
        near = 0.1,
        far = 100.0,
        orthographic = false,
        orthoHalfWidth = null,
        orthoHalfHeight = null,
        projScaleX = null,
        projScaleY = null,
        projOffsetX = 0.0,
        projOffsetY = 0.0,
        reversedZ = false,
        logarithmicDepthBuffer = false,
        logarithmicDepthMode = 'webgpu',
        taaJitterApplied = true,
        lightViewDir = [0.4, 0.8, 0.45],
        prevClipFromCurView = null,
        frameIndex = framesExecuted,
        resetHistory = framesExecuted === 0,
        aoStrength = 0.65,
        contactStrength = 0.55,
        ssrStrength = 0.6,
        ssgiStrength = preset.ao.ssgiStrength ?? 1.0,
        bloomStrength = 0.0,
        exposure = 1.0,
        toneMappingMode = 5, // AgX
        rcasSharpness = preset.taa.rcasSharpness ?? 0.25,
        applySrgb = true,
        applyDither = true,
        hdrPassThrough = false,
        enableMotionBlur = false,
        motionBlurShutter = 0.35,
        timestamp,
        deltaTime,
        activeWidth = null,
        activeHeight = null,
        progressiveN = 0,
        governorKnobs = null,
      } = inputs;

      if (inlineDepth && depthTexture?.sampleCount > 1) throw new RangeError('F3D_TEX_VISUAL_EXPECTED_1X_DEPTH');
      ensureFallbacks();
      const texW = colorTexture.width;
      const texH = colorTexture.height;
      const inW = Math.max(1, Math.min(texW, Math.floor(activeWidth ?? texW)));
      const inH = Math.max(1, Math.min(texH, Math.floor(activeHeight ?? texH)));
      const activeM1W = Math.max(inW >> 1, 1), activeM1H = Math.max(inH >> 1, 1);
      const activeM4W = Math.max(activeM1W >> 3, 1), activeM4H = Math.max(activeM1H >> 3, 1);
      const reuseComposite = hdrPassThrough && outputFormat === 'rgba16float' &&
        targetTexture === null && !inputs.targetView && !bloomTexture;
      const outW = reuseComposite ? texW : targetTexture.width;
      const outH = reuseComposite ? texH : targetTexture.height;
      const {r, didResize} = ensureResources(texW, texH, outW, outH, commandEncoder);
      const hasDepth = Boolean(depthTexture);
      const law = inputs.continuousLaw ?? deferredIndirect?.continuousLaw ?? null;
      const runHillaireAtmo = Boolean(
        hillaireAtmo && !hillaireAtmo.disposed && hasDepth &&
        (preset.atmosphere?.enabled || inputs.enableSkyBackdrop || law?.paintSkyBackdrop),
      );
      const paintSkyBackdrop = Boolean(
        runHillaireAtmo && inputs.isCompositedAlpha !== true && inputs.hasUserBackground !== true &&
        (!law || law.paintSkyBackdrop),
      );
      const hasUserFog = inputs.hasUserFog === true || Boolean(deferredIndirect?.fogFrame);
      const transparentEmbedBg = inputs.isCompositedAlpha === true && inputs.hasUserBackground !== true;
      // Depth-free frames cannot validate history from a depth-backed frame.
      // Reset in both directions, including progressive accumulation.
      const effectiveReset = Boolean(resetHistory) || didResize || framesExecuted === 0 ||
        hasDepth !== previousHasDepth || paintSkyBackdrop !== previousSky ||
        hasUserFog !== previousFog || transparentEmbedBg !== previousTransparent;
      const wgInX = ceilDiv(inW, 8), wgInY = ceilDiv(inH, 8);
      const wgOutX = ceilDiv(outW, 8), wgOutY = ceilDiv(outH, 8);
      const fallbackTanY = Math.tan(fovYRadians * 0.5);
      const fallbackTanX = fallbackTanY * (inW / Math.max(inH, 1));
      const tanX = Number.isFinite(projScaleX) && Math.abs(projScaleX) > 1e-5
        ? projScaleX
        : (orthographic && Number.isFinite(orthoHalfWidth) ? orthoHalfWidth : fallbackTanX);
      const tanY = Number.isFinite(projScaleY) && Math.abs(projScaleY) > 1e-5
        ? projScaleY
        : (orthographic && Number.isFinite(orthoHalfHeight) ? orthoHalfHeight : fallbackTanY);
      const pOffX = Number.isFinite(projOffsetX) ? projOffsetX : 0.0;
      const pOffY = Number.isFinite(projOffsetY) ? projOffsetY : 0.0;
      const useMrtV15 = Boolean(gbufNormalMaterialTexture && gbufAlbedoFlagsTexture && gbufReactiveFlagsTexture);
      // The private HDR canvas consumes these three images only at the
      // matching MRT pixel. The compositor returns the base color at sky
      // depth. Standalone callers can inspect the full intermediate images.
      const compositeSkyFar = useMrtV15 && inputs.compositeOnly === true ? far : 0;
      // A previous scene can leave a populated probe cache. Only bind it if
      // this draw list actually supplied an eligible probe scene.
      usingProbes = false;
      usingReflectionProbes = false;
      let passes = 0;

      // 1. A fixed 1x canvas can reconstruct depth directly at each load.
      const isMsaa = hasDepth && Number.isInteger(depthTexture.sampleCount) && depthTexture.sampleCount > 1;
      const dlinBuf = new ArrayBuffer(32);
      const dlinU = new Uint32Array(dlinBuf), dlinF = new Float32Array(dlinBuf);
      dlinU[0] = inW; dlinU[1] = inH;
      const logDepthBit = logarithmicDepthBuffer ? (logarithmicDepthMode === 'webgl' ? 16 : 8) : 0;
      dlinU[2] = (reversedZ ? 1 : 0) | (orthographic ? 2 : 0) | (hasDepth ? 4 : 0) | logDepthBit;
      dlinU[3] = isMsaa ? depthTexture.sampleCount : 1;
      dlinF[4] = near; dlinF[5] = far;
      device.queue.writeBuffer(r.uDepthLin, 0, dlinBuf);
      const depthInput = depthTexture ?? fallbackDepth1x1;
      if (r.depthInput !== depthInput) {
        r.depthView = depthInput.createView({aspect: 'depth-only'});
        r.depthInput = depthInput;
        if (inlineDepth) r.linearDepth = new VisualDepth(r.depthView, r.uDepthLin);
      }
      if (!inlineDepth) {
        dispatch(commandEncoder, isMsaa ? depthLinMsaaPipe : depthLinPipe, [
          r.uDepthLin, r.depthView, r.linearDepth,
        ], wgInX, wgInY);
        passes += 1;
      }

      // 2. Single-Pass Downsample (SPD) 4-mip conservative min-depth Hi-Z pyramid
      if (hasDepth) {
        device.queue.writeBuffer(r.uSpd, 0, new Uint32Array([inW, inH, 0, 0]));
        dispatch(commandEncoder, spdHizPipe, [
          r.uSpd, r.linearDepth, r.hizMip1, r.hizMip2, r.hizMip3, r.hizMip4,
        ], ceilDiv(activeM1W, 8), ceilDiv(activeM1H, 8));
        passes += 1;
      }

      // 3. Normal-material texture (real MRT G-buffer, or synthesized fallback when no G-buffer or mixed TSL draws)
      let activeNormals = gbufNormalMaterialTexture;
      let activeOct = Boolean((octahedralNormals || useMrtV15) && gbufNormalMaterialTexture);
      const needFallbackNormals = hasDepth && (!activeNormals || (useMrtV15 && Boolean(hasNonGbufferDraws)));
      const depthNormalsSkipped = Boolean(hasDepth && activeNormals && !needFallbackNormals);
      if (needFallbackNormals) {
        const dnBuf = new ArrayBuffer(48);
        const dnU = new Uint32Array(dnBuf), dnF = new Float32Array(dnBuf);
        dnU[0] = inW; dnU[1] = inH;
        dnF[2] = tanX; dnF[3] = tanY; dnF[4] = 0.42; dnF[5] = far;
        dnU[6] = orthographic ? 1 : 0; dnU[7] = 0;
        dnF[8] = pOffX; dnF[9] = pOffY; dnF[10] = 0; dnF[11] = 0;
        device.queue.writeBuffer(r.uDepthNorm, 0, dnBuf);
        dispatch(commandEncoder, depthNormalsPipe, [
          r.uDepthNorm, r.linearDepth, r.synthNormals(),
        ], wgInX, wgInY);
        if (!activeNormals) {
          activeNormals = r.synthNormals();
          activeOct = false;
        }
        passes += 1;
      }

      // 4. Resolve one current velocity image before SSGI/SSR. A caller
      // feeding our own camera output back previously saw just the camera
      // value after the first pass. Never sample the active storage target.
      const activeVelTex = r.camVel;
      const hasObjectMotion = !effectiveReset && Boolean(objectMotionTexture);
      const merge = hasObjectMotion && objectMotionTexture !== activeVelTex;
      const moving = !effectiveReset && prevClipFromCurView?.length >= 16;
      if (moving || merge) {
        const velocity = packCameraVelocityUniforms({
          width: inW, height: inH, tanHalfFovX: tanX, tanHalfFovY: tanY,
          projOffsetX: pOffX, projOffsetY: pOffY, farPlane: far, orthographic,
          prevClipFromCurView,
        });
        if (!moving) new Uint32Array(velocity)[18] = 2;
        device.queue.writeBuffer(r.uCamVel, 0, velocity);
        const entries = [r.uCamVel, r.linearDepth, activeVelTex];
        if (merge) entries.push(objectMotionTexture);
        dispatch(commandEncoder, merge ? motionMergePipe : camVelPipe, entries, wgInX, wgInY);
      } else {
        // The extractor omits reprojection on a stationary view. Identity
        // would mistake view-space positions for clip coordinates. Clear in
        // command order so a stopped camera cannot inherit the previous pan.
        commandEncoder.beginRenderPass(r.clearCameraMotion).end();
      }
      passes += 1;

      // 5. Screen-space contact shadows (texture-native)
      if (hasDepth && preset.shadows.contactShadows) {
        const sources = useMrtV15 && deferredIndirect?.contactSources;
        const indexed = sources?.length > 4;
        const csBuf = new ArrayBuffer(80 + (indexed ? sources.byteLength : 0));
        const csF = new Float32Array(csBuf), csU = new Uint32Array(csBuf);
        csF[0] = inW; csF[1] = inH; csF[2] = 1 / inW; csF[3] = 1 / inH;
        csF[4] = tanX; csF[5] = tanY; csF[6] = near; csF[7] = far;
        if (indexed) {
          csF.set(sources, 20);
          csU[14] = sources.length / 4;
          csU[15] = deferredIndirect.contactSlots ?? 0;
        } else if (sources) csF.set(sources, 8);
        else {
          const lLen = Math.hypot(lightViewDir[0], lightViewDir[1], lightViewDir[2]) || 1;
          csF[8] = lightViewDir[0] / lLen; csF[9] = lightViewDir[1] / lLen; csF[10] = lightViewDir[2] / lLen;
        }
        csF[11] = 0.35;
        csU[12] = (reversedZ ? 1 : 0) | (orthographic ? 2 : 0) | (indexed ? 8 : sources?.[3] ? 4 : 0);
        csU[13] = frameIndex >>> 0;
        csF[16] = 0.08; csF[17] = pOffX; csF[18] = pOffY; csF[19] = 0.0;
        device.queue.writeBuffer(r.uContact, 0, csBuf);
        dispatch(commandEncoder, contactPipe, [
          r.uContact, r.linearDepth, r.contactShadow, r.hizMip1, r.hizMip2, r.hizMip3, r.hizMip4,
          gbufReactiveFlagsTexture ?? fallbackBlack1x1,
        ], wgInX, wgInY);
        passes += 1;
      }

      // 6. Half-Res Visibility-Bitmask SSGI / XeGTAO + Zero-Fetch Bitmask Bent-Normal pass
      let hasSsgiBounce = false;
      let hasAo = false;
      let hasBentNormal = false;
      const prevHistoryTex = r.tsrHistory[historyFlip & 1];
      if (hasDepth && ssgiPass) {
        const ssgiRes = ssgiPass.execute(commandEncoder, {
          inW, inH, halfW: activeM1W, halfH: activeM1H,
          maxHalfW: r.m1W, maxHalfH: r.m1H,
          prevHdrTexture: effectiveReset ? colorTexture : prevHistoryTex,
          reprojectPrevHdr: !effectiveReset,
          rawScratch: r.shareRaw ? r.ssrHalf : null,
          linearDepthTexture: r.linearDepth,
          halfDepthTexture: r.hizMip1,
          normalMaterialTexture: activeNormals ?? fallbackTex1x1,
          velocityTexture: activeVelTex,
          linearSampler,
          octahedralNormals: activeOct,
          tanHalfFovX: tanX,
          tanHalfFovY: tanY,
          projOffsetX: pOffX,
          projOffsetY: pOffY,
          near, far, orthographic, frameIndex,
          resetHistory: effectiveReset,
          renderScale: inW / Math.max(outW, 1),
          ...(governorKnobs?.ssgiSlices ? {slicesOverride: governorKnobs.ssgiSlices} : {}),
          ...(governorKnobs?.ssgiSteps ? {stepsOverride: governorKnobs.ssgiSteps} : {}),
          outFullTexture: r.aoSsgiFull,
          outBentNormalFullTexture: useMrtV15 ? r.bentNormalFull : null,
          compositeSkyFar,
        });
        hasAo = true;
        hasSsgiBounce = Boolean(ssgiRes?.hasSsgiBounce);
        hasBentNormal = Boolean(ssgiRes?.hasBentNormals && useMrtV15);
        passes += ssgiRes?.passesDispatched ?? 0;
      }

      // 7. Half-Res Multi-Mip Hi-Z Glossy SSR + Roughness-Aware Bilateral Edge-Preserving Upsample
      let hasSsr = false;
      if (hasDepth && preset.ssr.enabled && activeNormals) {
        const reprojectSsrPrev = useMrtV15 && !effectiveReset;
        const addSsrEmissive = useMrtV15 && effectiveReset && Boolean(gbufEmissiveTexture);
        const ssrBuf = new ArrayBuffer(80);
        const ssrU = new Uint32Array(ssrBuf), ssrF = new Float32Array(ssrBuf);
        ssrU[0] = activeM1W; ssrU[1] = activeM1H; ssrU[2] = 36; ssrU[3] = frameIndex >>> 0;
        ssrF[4] = tanX; ssrF[5] = tanY; ssrF[6] = near; ssrF[7] = far;
        const effSsrMaxRough = (preset.ssr.maxRoughness ?? 0.65) * (governorKnobs?.ssrRoughnessScale ?? 1.0);
        ssrF[8] = 0.35; ssrF[9] = effSsrMaxRough; ssrF[10] = 2.0; ssrF[11] = 0.12;
        ssrU[12] = (orthographic ? 1 : 0) | (activeOct ? 2 : 0) | (reprojectSsrPrev ? 4 : 0) | (addSsrEmissive ? 8 : 0);
        const pyramid = r.hdrPyramid();
        const {levels, texture} = pyramid;
        const source = reprojectSsrPrev ? prevHistoryTex : colorTexture;
        const emission = addSsrEmissive ? gbufEmissiveTexture : fallbackBlack1x1;
        ssrU[13] = inW; ssrU[14] = inH; ssrU[15] = levels;
        ssrF[16] = pOffX; ssrF[17] = pOffY; ssrF[18] = outW; ssrF[19] = outH;
        device.queue.writeBuffer(r.uSsr, 0, ssrBuf);
        passes += encodePyramid(commandEncoder, pyramid, r.uSsr, source, emission, outW, outH);
        if (useMrtV15) {
          dispatch(commandEncoder, ssrHalfV15Pipe, [
            r.uSsr, source, r.linearDepth, r.hizMip1, r.hizMip2, activeNormals, envTrilinearSampler,
            r.ssrHalf, reprojectSsrPrev ? activeVelTex : emission, texture,
          ], ceilDiv(activeM1W, 8), ceilDiv(activeM1H, 8));
        } else {
          dispatch(commandEncoder, ssrHalfPipe, [
            r.uSsr, source, r.linearDepth, r.hizMip1, r.hizMip2, activeNormals, envTrilinearSampler, r.ssrHalf, texture,
          ], ceilDiv(activeM1W, 8), ceilDiv(activeM1H, 8));
        }

        const upBuf = new ArrayBuffer(32);
        const upU = new Uint32Array(upBuf), upF = new Float32Array(upBuf);
        upU[0] = inW; upU[1] = inH; upU[2] = activeM1W; upU[3] = activeM1H;
        upF[4] = 0.05; upF[5] = 8.0; upU[6] = (activeOct ? 1 : 0) | 2; upF[7] = compositeSkyFar;
        device.queue.writeBuffer(r.uUpsample, 0, upBuf);
        hasSsr = true;
        passes += 1;
      }

      // 7B. F3D-VQ2.28: Auto-Placed Parallax-Corrected Local Reflection Probes
      // Merges off-screen interior reflections cleanly under SSR so composite stays <=16 sampled textures.
      let ssrPreScaled = false;
      let reflectionGeometry = null;
      if (useMrtV15 && hasDepth && activeNormals && reflectionProbes && !reflectionProbes.disposed && deferredIndirect?.probeGiScene) {
        const reflCap = reflectionProbes.encodeCaptureIfNeeded(commandEncoder, {
          probeGiScene: deferredIndirect.probeGiScene,
          submission: inputs.probeSubmission,
          ambientRgb: deferredIndirect.reflectionProbeAmbientRgb ?? deferredIndirect.ambientRgb ?? [0, 0, 0],
          hemiLights: deferredIndirect.reflectionProbeHemiLights ?? deferredIndirect.hemiLights ?? [],
        });
        passes += reflCap.passesDispatched;
        if (reflCap.active) {
          reflectionGeometry = (...args) => reflectionProbes.borrowGeometry(...args, inputs.probeSubmission);
          const reflRes = reflectionProbes.encodeResolve(commandEncoder, {
            width: inW,
            height: inH,
            ssrInTexture: hasSsr ? r.ssrHalf : fallbackBlack1x1,
            ssrUpsampleBuffer: r.uUpsample,
            halfDepthTexture: r.hizMip1,
            hdrMip: hasSsr ? r.hdrPyramid().views[0] : null,
            linearDepthTexture: r.linearDepth,
            normalMaterialTexture: activeNormals,
            reactiveFlagsTexture: gbufReactiveFlagsTexture,
            outReflTexture: r.ssrFull,
            hasSsr,
            ssrStrength,
            orthographic,
            octahedralNormals: activeOct,
            tanHalfFovX: tanX,
            tanHalfFovY: tanY,
            projOffsetX: pOffX,
            projOffsetY: pOffY,
            farPlane: far,
            cameraMatrixWorld: deferredIndirect?.cameraMatrixWorld ?? null,
          });
          passes += reflRes.passesDispatched;
          if (reflRes.active) {
            hasSsr = true;
            ssrPreScaled = true;
            usingReflectionProbes = true;
          }
        }
      }
      // The reflection resolve already applied the four bilateral taps when
      // probes were active. Missing or inactive probes keep the plain path.
      if (hasSsr && !ssrPreScaled) {
        dispatch(commandEncoder, bilateralUpsamplePipe, [
          r.uUpsample, r.ssrHalf, r.linearDepth, r.hizMip1, activeNormals, r.ssrFull,
        ], wgInX, wgInY);
        passes += 1;
      }

      // 8. Texture-Native Physically-Accurate MRT v1.5 Deferred-Indirect (or Legacy) Composite
      const hasMrt = Boolean(gbufAlbedoFlagsTexture);
      const applyFroxelFog = preset.atmosphere?.froxelFog === true && preset.name === 'cinematic' && !hasUserFog;
      // Valid depth samples are strictly below .995 * far. The automatic
      // density gate starts at 4.5, so even the deepest sample gives zero.
      // A painted sky or independently observed intermediate still needs
      // the ordinary atmosphere owner.
      const foldAtmosphere = runHillaireAtmo && useMrtV15 && inputs.compositeOnly === true &&
        !paintSkyBackdrop && (!applyFroxelFog || (far > 0 && far <= 4.5));
      const compOutView = runHillaireAtmo && !foldAtmosphere ? r.atmoScratchView() : r.compositedHdrView;
      const compBuf = new ArrayBuffer(64);
      const compU = new Uint32Array(compBuf), compF = new Float32Array(compBuf);
      compU[0] = inW; compU[1] = inH;
      compU[2] =
        (hasAo ? 1 : 0) |
        (hasDepth && preset.shadows.contactShadows ? 2 : 0) |
        (hasSsr ? 4 : 0) |
        (hasMrt ? 8 : 0) |
        (hasSsgiBounce ? 16 : 0) |
        (activeOct ? 32 : 0) |
        (ssrPreScaled ? 64 : 0) |
        (foldAtmosphere ? 128 : 0);
      compU[3] = orthographic ? 1 : 0;
      compF[4] = aoStrength; compF[5] = contactStrength; compF[6] = ssrStrength; compF[7] = ssgiStrength;
      compF[8] = tanX; compF[9] = tanY; compF[10] = far; compF[11] = 0;
      compF[12] = pOffX; compF[13] = pOffY; compF[14] = 0; compF[15] = 0;
      device.queue.writeBuffer(r.uComp, 0, compBuf);
      const compGroup0 = [
        r.uComp, colorTexture, r.linearDepth, hasAo ? r.aoSsgiFull : fallbackTex1x1,
        r.contactShadow, r.ssrFull, gbufAlbedoFlagsTexture ?? fallbackTex1x1,
        activeNormals ?? fallbackTex1x1, compOutView,
      ];
      if (useMrtV15) {
        let envSnap = null;
        if (deferredIndirect?.environmentFrame?.map && typeof deferredIndirect.environmentFrame.map.sample === 'function') {
          try { envSnap = deferredIndirect.environmentFrame.map.sample(device); } catch { envSnap = null; }
        }
        const hasEnv = Boolean(envSnap?.diffuseView && envSnap?.specularView && envSnap?.brdfView);
        const envMaxMip = hasEnv ? Math.max(0, (envSnap.mipLevelCount ?? 2) - 1) : 0;
        device.queue.writeBuffer(r.uDeferredIndirect, 0, packDeferredIndirectUniforms({
          cameraMatrixWorld: deferredIndirect?.cameraMatrixWorld ?? null,
          envRotation: deferredIndirect?.environmentFrame?.rotation ?? null,
          envIntensity: deferredIndirect?.environmentFrame?.intensity ?? 1.0,
          envMaxMip,
          hasEnv,
          envMultipleScattering: (deferredIndirect?.environmentFrame?.scattering ?? 'multiple') === 'multiple',
          hasSeparateEmissive: Boolean(gbufEmissiveTexture),
          hasBentNormal,
          hasFallbackNormals: needFallbackNormals,
          ambientRgb: deferredIndirect?.ambientRgb ?? [0, 0, 0],
          hemiLights: deferredIndirect?.hemiLights ?? [],
          fog: deferredIndirect?.fogFrame ?? null,
        }));
        const compGroup1 = [
          r.uDeferredIndirect, gbufReactiveFlagsTexture, gbufEmissiveTexture ?? fallbackBlack1x1,
          hasBentNormal ? r.bentNormalFull : fallbackBlack1x1,
          needFallbackNormals ? r.synthNormals() : fallbackBlack1x1,
          hasEnv && envSnap.sampler ? envSnap.sampler : envTrilinearSampler,
          hasEnv ? envSnap.diffuseView : fallbackCubeView,
          hasEnv ? envSnap.specularView : fallbackCubeView,
          hasEnv ? envSnap.brdfView : fallbackBlack1x1,
        ];
        if (probeGi && !probeGi.disposed && deferredIndirect?.probeGiScene) {
          const giRes = probeGi.encodeFrame(commandEncoder, {
            ...deferredIndirect.probeGiScene,
            submission: inputs.probeSubmission,
            reflectionGeometry,
            probeBudgetScale: governorKnobs?.probeBudgetScale ?? 1,
            envDiffuseView: hasEnv ? envSnap.diffuseView : null,
            envIntensity: deferredIndirect?.environmentFrame?.intensity ?? 1.0,
          });
          passes += giRes.passesDispatched;
          usingProbes = giRes.active;
        }
        const giBind = usingProbes ? probeGi.compositeBinding : null;
        const compGroup2 = giBind
          ? [giBind.uniformBuffer, giBind.irrView, giBind.visView, giBind.offsetsBufBinding, giBind.sampler]
          : [dummyProbeGiBuf, fallbackBlack1x1, fallbackTex1x1, dummyProbeOffsetsBinding, linearSampler];
        dispatch(commandEncoder, mrtV15CompositePipe, compGroup0, wgInX, wgInY, 1, compGroup1, compGroup2);
        const probeReq = deferredIndirect?.synthesizedShadowProbe;
        if (
          probeReq?.active === true &&
          !probeReq.alreadyTriggered &&
          !probeReadbackInFlight &&
          !probePendingCallback &&
          gbufNormalMaterialTexture &&
          gbufReactiveFlagsTexture
        ) {
          const pb = new ArrayBuffer(64);
          const pf = new Float32Array(pb);
          const cmw = deferredIndirect?.cameraMatrixWorld;
          const norm3 = (x, y, z, fb) => {
            const len = Math.hypot(x, y, z);
            return len > 1e-6 && Number.isFinite(len) ? [x / len, y / len, z / len] : fb;
          };
          const w0 = cmw?.length >= 16 ? norm3(cmw[0], cmw[1], cmw[2], [1, 0, 0]) : [1, 0, 0];
          const w1 = cmw?.length >= 16 ? norm3(cmw[4], cmw[5], cmw[6], [0, 1, 0]) : [0, 1, 0];
          const w2 = cmw?.length >= 16 ? norm3(cmw[8], cmw[9], cmw[10], [0, 0, 1]) : [0, 0, 1];
          const sd = probeReq.sunDirection ?? [0, 1, 0];
          pf[0] = inW; pf[1] = inH; pf[2] = 0; pf[3] = sd[0] ?? 0;
          pf[4] = w0[0]; pf[5] = w0[1]; pf[6] = w0[2]; pf[7] = sd[1] ?? 1;
          pf[8] = w1[0]; pf[9] = w1[1]; pf[10] = w1[2]; pf[11] = sd[2] ?? 0;
          pf[12] = w2[0]; pf[13] = w2[1]; pf[14] = w2[2]; pf[15] = 0;
          device.queue.writeBuffer(probeUniformBuf, 0, pb);
          const pBg = bindings.group(interiorProbePipe, [
            probeUniformBuf, colorTexture, gbufNormalMaterialTexture, gbufReactiveFlagsTexture, probeOutBuf,
          ]);
          const pp = commandEncoder.beginComputePass({label: 'f3d-tv-interior-occlusion-probe'});
          pp.setPipeline(interiorProbePipe);
          pp.setBindGroup(0, pBg);
          pp.dispatchWorkgroups(1, 1, 1);
          pp.end();
          commandEncoder.copyBufferToBuffer(probeOutBuf, 0, probeReadBuf, 0, 8);
          passes += 1;
          probePendingCallback = probeReq.onMeasured;
        }
      } else {
        dispatch(commandEncoder, mrtCompositePipe, compGroup0, wgInX, wgInY);
      }
      passes += 1;

      let aerialPerspective = null;
      if (runHillaireAtmo) {
        // The generated sky supplies the scattering color and distance scale.
        // An authored backdrop or transparent embed can use arbitrary scene
        // units, so applying that sky's haze can wash out the entire subject.
        const applyAerial = paintSkyBackdrop && preset.atmosphere?.enabled === true &&
          preset.name !== 'studio' && !hasUserFog;
        const atmoRes = hillaireAtmo.encodePreComposite(commandEncoder, {
          foldedClamp: foldAtmosphere,
          inHdrView: compOutView,
          outHdrView: r.compositedHdrView,
          depthView: inlineDepth ? r.depthView : (r.linearDepthView ?? (r.linearDepthView = r.linearDepth.createView())),
          depthUniformBuffer: inlineDepth ? r.uDepthLin : null,
          hizDepthView: r.hizMip4View ?? (r.hizMip4View = r.hizMip4.createView()),
          hizDepthWidth: activeM4W,
          hizDepthHeight: activeM4H,
          depthWidth: inW,
          depthHeight: inH,
          width: inW,
          height: inH,
          sunDirection: deferredIndirect?.sunDirection ?? inputs.sunDirection ?? [0.35, 0.42, -0.84],
          nocturnalFactor: law?.nocturnalFactor ?? 0.0,
          twilightFactor: law?.twilightFactor ?? 0.0,
          paintSkyBackdrop,
          skyBackdropGain: law ? law.skyBackdropGain : (paintSkyBackdrop ? 1.0 : 0.0),
          applyAerial,
          applyFroxelFog,
          isCompositedAlpha: transparentEmbedBg,
          csm3Shadow: deferredIndirect?.csm3Shadow ?? null,
          prevClipFromCurView,
          resetHistory: effectiveReset,
          frameIndex,
          tanHalfFovX: tanX,
          tanHalfFovY: tanY,
          projOffsetX: pOffX,
          projOffsetY: pOffY,
          orthographic,
          near,
          far,
          cameraMatrixWorld: deferredIndirect?.cameraMatrixWorld ?? null,
        });
        passes += atmoRes.passesDispatched;
        if (atmoRes.clampOnly) {
          aerialPerspective = {clampOnly: true};
        } else if (applyAerial || atmoRes.froxelActive) {
          aerialPerspective = {
            view: atmoRes.aerialView,
            scaleView: atmoRes.aerialScaleView,
            sampler: atmoRes.aerialSampler,
            froxelView: atmoRes.froxelView ?? null,
            froxelActive: Boolean(atmoRes.froxelActive),
            froxelNear: atmoRes.froxelNear ?? Math.max(near, 0.25),
            froxelFar: atmoRes.froxelFar ?? Math.max(Math.max(near, 0.25) + 4.0, Math.min(far, 120.0)),
            froxelGridD: atmoRes.froxelGridD ?? 48,
            applyAerial,
            width: inW,
            height: inH,
            near,
            far,
            orthographic,
            reversedZ,
          };
        }
      }

      return {
        compositedHdrTexture: r.compositedHdr,
        compositedHdrView: r.compositedHdrView,
        aerialPerspective,
        passesDispatched: passes,
        depthNormalsSkipped,
        deferredIndirectActive: useMrtV15,
        hasBentNormal,
        _state: {
          paintSkyBackdrop, hasUserFog, transparentEmbedBg, compositeSkyFar,
          r, texW, texH, inW, inH, outW, outH, wgOutX, wgOutY, effectiveReset,
          frameIndex, taaJitterApplied, activeVelTex, hasObjectMotion, passes, gbufReactiveFlagsTexture,
          hasDepth, orthographic, tanX, tanY, pOffX, pOffY, prevClipFromCurView,
          previousViewDepth: inputs.previousViewDepth,
          progressiveN: Math.max(0, Math.floor(progressiveN || 0)),
          // TSR is the last reader of the blended composite. The later RCAS
          // pass reads history (or motion blur) and can overwrite the composite
          // before Karis extraction and the exposure histogram consume it.
          targetTexture: reuseComposite ? r.compositedHdr : targetTexture,
          targetView: reuseComposite ? r.compositedHdrView : inputs.targetView,
          bloomTexture, bloomStrength, exposure,
          toneMappingMode, rcasSharpness, applySrgb, applyDither,
          hdrPassThrough, enableMotionBlur, motionBlurShutter,
          timestamp, deltaTime, depthNormalsSkipped, deferredIndirectActive: useMrtV15,
          hasBentNormal, hasAo, maxExposure: law?.maxExposure,
        },
      };
    },

    /**
     * Stage B (Post-Transparent): Consumes `compositedHdr` (after optional post-composite
     * transparent draws have blended into it) and executes TSR/TAA Resolve, optional
     * Motion Blur, optional Auto-Exposure, and the Fused Final Presentation Pass.
     */
    executePostTransparentFinish(commandEncoder, preResult) {
      if (disposed) throw new Error('F3D_TEX_VISUAL_DISPOSED');
      const s = preResult._state;
      const {
        r, texW, texH, inW, inH, outW, outH, wgOutX, wgOutY, effectiveReset,
        frameIndex, taaJitterApplied, activeVelTex, progressiveN,
        bloomTexture, targetTexture, bloomStrength, exposure,
        toneMappingMode, rcasSharpness, applySrgb, applyDither,
        hdrPassThrough, enableMotionBlur, motionBlurShutter,
        timestamp, deltaTime, depthNormalsSkipped, deferredIndirectActive,
        hasBentNormal, hasAo,
      } = s;
      let passes = s.passes;

      // 9. TSR/TAA Resolve (supports pre-allocated sub-native renderScale + 3x3 closest-depth velocity dilation + 1/N idle settling!)
      const [jx, jy] = preset.taa.enabled && taaJitterApplied ? haltonJitterPx(frameIndex >>> 0, 16) : [0, 0];
      const readHist = r.tsrHistory[historyFlip & 1];
      const writeHist = r.tsrHistory[(historyFlip + 1) & 1];
      const tsrBuf = new ArrayBuffer(80);
      const tsrU = new Uint32Array(tsrBuf), tsrF = new Float32Array(tsrBuf);
      tsrU[0] = inW; tsrU[1] = inH; tsrU[2] = outW; tsrU[3] = outH;
      tsrU[4] = frameIndex >>> 0; tsrU[5] = effectiveReset ? 1 : 0;
      tsrF[6] = 0.06; tsrF[7] = 0.22; tsrF[8] = 1.25; tsrF[9] = jx; tsrF[10] = jy;
      tsrU[11] = s.gbufReactiveFlagsTexture ? 1 : 0;
      tsrU[12] = texW; tsrU[13] = texH;
      tsrU[14] = progressiveN >>> 0;
      const stationary = !s.hasObjectMotion && !(s.prevClipFromCurView?.length >= 16);
      tsrU[15] = Number(s.hasDepth) | (s.orthographic ? 2 : 0) | (stationary ? 4 : 0);
      // Previous view depth is a linear form in the current view position.
      // Fold the projection into that row once per camera. Perspective clip W
      // also carries this value for callers supplying just a clip transform.
      const m = s.prevClipFromCurView;
      const row = s.previousViewDepth ?? (m?.length >= 16 && !s.orthographic
        ? [m[3], m[7], m[11], m[15]] : null);
      if (row) {
        tsrF[16] = row[0] * s.tanX;
        tsrF[17] = -row[1] * s.tanY;
        tsrF[18] = -row[2];
        tsrF[19] = row[3];
        tsrF[s.orthographic ? 19 : 18] += row[0] * s.pOffX + row[1] * s.pOffY;
      } else tsrF[18] = 1;
      device.queue.writeBuffer(r.uTsr, 0, tsrBuf);
      dispatch(commandEncoder, tsrTaaPipe, [
        r.uTsr, r.compositedHdrView, readHist, activeVelTex, linearSampler, writeHist,
        s.gbufReactiveFlagsTexture ?? fallbackBlack1x1, r.linearDepth,
        r.tsrDepth[historyFlip], r.tsrDepth[historyFlip ^ 1],
      ], wgOutX, wgOutY);
      historyFlip ^= 1;
      passes += 1;

      let presentHdrTex = writeHist;
      if (enableMotionBlur && !effectiveReset && progressiveN === 0) {
        const mbTileW = ceilDiv(outW, 16);
        const mbTileH = ceilDiv(outH, 16);
        const tileMaxTex = r.motionTileMax();
        const neighborMaxTex = r.motionNeighborMax();

        // F3D-VQ2.22 Pass 1: 16x16 TileMax velocity reduction
        const mtBuf = new ArrayBuffer(32);
        const mtU = new Uint32Array(mtBuf), mtF = new Float32Array(mtBuf);
        mtU[0] = outW; mtU[1] = outH; mtU[2] = inW; mtU[3] = inH;
        mtU[4] = mbTileW; mtU[5] = mbTileH;
        mtF[6] = motionBlurShutter; mtF[7] = 24.0;
        device.queue.writeBuffer(r.uMotionTile, 0, mtBuf);
        dispatch(commandEncoder, motionTileMaxPipe, [
          r.uMotionTile, activeVelTex, r.linearDepth, tileMaxTex,
        ], mbTileW, mbTileH);

        // F3D-VQ2.22 Pass 2: 3x3 NeighborMax silhouette dilation
        device.queue.writeBuffer(r.uMotionNeighbor, 0, new Uint32Array([mbTileW, mbTileH, 0, 0]));
        dispatch(commandEncoder, motionNeighborMaxPipe, [
          r.uMotionNeighbor, tileMaxTex, neighborMaxTex,
        ], ceilDiv(mbTileW, 8), ceilDiv(mbTileH, 8));

        // F3D-VQ2.22 Pass 3: Tile-Culled Depth-Classified 9-Tap Bidirectional Gather
        const mgBuf = new ArrayBuffer(48);
        const mgU = new Uint32Array(mgBuf), mgF = new Float32Array(mgBuf);
        mgU[0] = outW; mgU[1] = outH; mgU[2] = inW; mgU[3] = inH;
        mgU[4] = mbTileW; mgU[5] = mbTileH;
        mgF[6] = motionBlurShutter; mgF[7] = 24.0;
        mgF[8] = SVGF_MOTION_BLUR_POLICY.motionEarlyOutThresholdPx; mgF[9] = 0.08;
        mgU[10] = frameIndex >>> 0; mgU[11] = 0;
        device.queue.writeBuffer(r.uMotionBlur, 0, mgBuf);
        dispatch(commandEncoder, motionBlurPipe, [
          r.uMotionBlur, writeHist, r.linearDepth, activeVelTex, neighborMaxTex, linearSampler, r.motionBlurOut(),
        ], wgOutX, wgOutY);
        presentHdrTex = r.motionBlurOut();
        passes += 3;
      }

      // 10. Optional GPU Compute Auto-Exposure + Bilateral-Grid Local Exposure (zero readback!)
      let expStateBuf = dummyAutoExpBuf;
      let localExpView = fallback3dView;
      let useLocalExp = false;
      if (!hdrPassThrough && autoExposure && !autoExposure.disposed) {
        const aeRes = autoExposure.dispatchTexture(commandEncoder, presentHdrTex, {
          width: outW,
          height: outH,
          timestamp,
          deltaTime,
          reset: effectiveReset,
          ...(s.maxExposure !== undefined ? {maxExposure: s.maxExposure} : {}),
        });
        expStateBuf = autoExposure.stateBuffer;
        if (autoExposure.localExposureEnabled && autoExposure.localExposureView) {
          localExpView = autoExposure.localExposureView;
          useLocalExp = true;
        }
        passes += aeRes.passesDispatched;
      }

      // 11. Fused Final Presentation Pass (RCAS + Bloom + Auto-Exposure + Local Exposure + AgX CDL Look + Display-P3 + sRGB + Blue-Noise Dither)
      const fmt = targetTexture.format || outputFormat;
      const fusedPipe = fusedPipelines.get(fmt);
      if (!fusedPipe) {
        throw new Error(`F3D_TEX_VISUAL_FORMAT: outputFormat "${fmt}" was not precompiled`);
      }
      device.queue.writeBuffer(r.uFusedOut, 0, packFusedOutputUniforms({
        width: outW,
        height: outH,
        exposure: hdrPassThrough ? 1.0 : exposure,
        toneMappingMode: hdrPassThrough ? 0 : toneMappingMode,
        rcasSharpness,
        bloomStrength: !hdrPassThrough && bloomTexture ? bloomStrength : 0.0,
        useAutoExposure: !hdrPassThrough && Boolean(autoExposure && !autoExposure.disposed),
        useDisplayP3: !hdrPassThrough && Boolean(preset.output.outputColorMatrix),
        applySrgb: !hdrPassThrough && applySrgb && !fmt.endsWith('float'),
        applyDither: !hdrPassThrough && applyDither && !fmt.endsWith('float'),
        agxLook: hdrPassThrough ? 'none' : resolvedAgxLook,
        useLocalExposure: !hdrPassThrough && useLocalExp,
        localExposureStrength: !hdrPassThrough && useLocalExp ? autoExposure.localExposureStrength : 0.0,
        applyMicroGrain: !hdrPassThrough && preset.name === 'cinematic' && !fmt.endsWith('float'),
        colorMatrix: hdrPassThrough ? null : preset.output.outputColorMatrix,
      }));
      const fusedBg = bindings.group(fusedPipe, [
        r.uFusedOut, presentHdrTex, bloomTexture ?? fallbackTex1x1, linearSampler,
        expStateBuf === dummyAutoExpBuf ? dummyExposure : adaptedExposure,
        localExpView,
      ]);
      const rp = commandEncoder.beginRenderPass({
        label: 'f3d-texvis-fused-output',
        colorAttachments: [{
          view: s.targetView ?? targetTexture.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: {r: 0, g: 0, b: 0, a: 1},
        }],
      });
      rp.setPipeline(fusedPipe);
      rp.setBindGroup(0, fusedBg);
      rp.draw(3);
      rp.end();
      passes += 1;

      previousSky = s.paintSkyBackdrop;
      previousFog = s.hasUserFog;
      previousTransparent = s.transparentEmbedBg;
      previousHasDepth = s.hasDepth;
      framesExecuted += 1;
      totalPasses += passes;
      return {
        outputTexture: targetTexture,
        hdrTexture: presentHdrTex,
        hizMip1: r.hizMip1,
        hizMip4: r.hizMip4,
        aoSsgiTexture: s.compositeSkyFar > 0 ? null : r.aoSsgiFull,
        bentNormalTexture: hasBentNormal && !(s.compositeSkyFar > 0) ? r.bentNormalFull : null,
        velocityTexture: activeVelTex,
        autoExposureStateBuffer: expStateBuf,
        jitterPx: [jx, jy],
        passesDispatched: passes,
        depthNormalsSkipped,
        deferredIndirectActive,
        hasBentNormal,
        relitProbes: usingProbes ? probeGi.relitProbes : 0,
        effectiveReset,
        zeroStorageIngress: true,
        zeroBufferBlit: true,
        sharedSsgiReflection: hasAo && r.shareRaw,
        sharedReflectionBlur: r.shareBlur,
        inlineDepth,
        depthView: inlineDepth ? r.depthView : (r.linearDepthView ?? (r.linearDepthView = r.linearDepth.createView())),
        depthIsLinear: !inlineDepth,
        allocationCount: allocationCount + (ssgiPass?.allocationCount ?? 0),
        activeWidth: inW,
        activeHeight: inH,
        renderScale: inW / outW,
      };
    },

    /**
     * Executes the complete 2D texture-native visual quality pipeline with ZERO
     * storage-buffer ingress and ZERO buffer-to-texture blit.
     * Supports arbitrary internal render scale (`colorTexture` may be smaller than `targetTexture`,
     * e.g. 75% TSR reconstructed cleanly to 100% `targetTexture`!).
     */
    executeTextureFrame(commandEncoder, inputs) {
      const pre = this.executePreTransparentComposite(commandEncoder, inputs);
      return this.executePostTransparentFinish(commandEncoder, pre);
    },

    /**
     * Fire-and-forget asynchronous readback for the 8-byte Interior-Occlusion Guard
     * probe (`F3D-VQ2.7`). Must be invoked right after the post encoder is submitted.
     */
    pollInteriorOcclusionProbe() {
      probeGi?.pollConvergenceReadback?.();
      if (disposed || probeReadbackInFlight || !probePendingCallback) return;
      const cb = probePendingCallback;
      probePendingCallback = null;
      probeReadbackInFlight = true;
      probeReadBuf.mapAsync(1).then(() => {
        if (disposed) {
          try { probeReadBuf.unmap(); } catch {}
          probeReadbackInFlight = false;
          return;
        }
        const u32 = new Uint32Array(probeReadBuf.getMappedRange());
        const shadowedPx = u32[0];
        const totalLitPx = u32[1];
        probeReadBuf.unmap();
        probeReadbackInFlight = false;
        const ratio = totalLitPx >= 24 ? shadowedPx / totalLitPx : 0;
        cb?.({ shadowedPx, totalLitPx, ratio, triggered: totalLitPx >= 24 && ratio > 0.85 });
      }).catch(() => {
        probeReadbackInFlight = false;
      });
    },

    // Start idle averaging only after a whole frame used settled lighting.
    // A readback can freeze the grid after the last relight was submitted.
    get probeGiUpdating() { return usingProbes && probeGi.relitProbes > 0; },
    get probeGiProvenance() {
      if (!probeGi || probeGi.disposed) return null;
      const info = probeGi.provenance;
      return usingProbes ? info : Object.freeze({...info, state: 'inactive', relitProbes: 0, updateMs: 0});
    },
    get reflectionProbesProvenance() {
      if (!reflectionProbes || reflectionProbes.disposed) return null;
      const info = reflectionProbes.provenance;
      return usingReflectionProbes ? info : Object.freeze({...info, activeProbes: 0, lastCaptureMs: 0});
    },
    get usingShaderF16() { return usingShaderF16; },
    get atmosphereDiagnostics() { return hillaireAtmo && !hillaireAtmo.disposed ? hillaireAtmo.diagnostics : null; },
    get hillaireSkyView() {
      return hillaireAtmo && !hillaireAtmo.disposed
        ? {
            view: hillaireAtmo.skyViewView,
            get version() { return hillaireAtmo.skyViewVersion; },
            peekVersion: (params) => hillaireAtmo.peekSkyViewVersion(params),
            encodeIfDirty: (enc, params) => hillaireAtmo.encodeSkyViewIfDirty(enc, params),
          }
        : null;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      probePendingCallback = null;
      for (const old of retiredSets) old.fixed.destroy();
      retiredSets.clear();
      res?.fixed.destroy();
      res = null;
      fallbackTex1x1?.destroy?.(); fallbackTex1x1 = null;
      fallbackBlack1x1?.destroy?.(); fallbackBlack1x1 = null;
      bindings.clear();
      fallbackCube1x1?.destroy?.(); fallbackCube1x1 = fallbackCubeView = null;
      fallbackDepth1x1?.destroy?.(); fallbackDepth1x1 = null;
      fallback3d1x1?.destroy?.(); fallback3d1x1 = fallback3dView = null;
      release();
    },
  });
}
