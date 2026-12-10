/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) Zero-Ingress
 * 2D Texture-Native Fused Compute Visual Quality Pipeline + TSR Render Scaling.
 *
 * Eliminates the flat storage-buffer round-trip (`TEXTURE_INGRESS_WGSL` +
 * `BUFFER_TO_TEXTURE_BLIT_WGSL`) by operating natively on 2D `GPUTexture`s
 * (`texture_2d<f32>`, `texture_storage_2d<rgba16float|r32float, write>`) with
 * hardware bilinear `GPUSampler` filtering, 2D texture cache locality, and AFBC:
 *   1. Direct hardware depth linearization (`1x` or `4x` MSAA -> `r32float` 2D texture)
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

import {resolveVisualPreset, visualPresetProvenance} from './visual_preset.mjs';
import {
  SPD_HIZ_DEPTH_PYRAMID_WGSL,
  HIZ_SSR_HALF_RES_TEX_WGSL,
  BILATERAL_HALF_TO_FULL_UPSAMPLE_WGSL,
} from './gpu_hiz_ssr.mjs';
import {
  GBUFFER_PACKING_WGSL,
  MOTION_MERGE_TEX_WGSL,
  OBJECT_MOTION_BLUR_TEX_WGSL,
  packMotionMergeUniforms,
  packMotionBlurUniforms,
} from './gpu_gbuffer.mjs';
import {haltonJitterPx, packCameraVelocityUniforms} from './gpu_taa_rcas.mjs';
import {createGpuAutoExposure} from './gpu_auto_exposure.mjs';
import {createGpuSsgiBitmaskPass} from './gpu_xegtao.mjs';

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

/**
 * Pass 1A: Direct 1x hardware depth -> linear view-space depth (`r32float` 2D storage texture).
 */
export const TEX_DEPTH_LINEARIZE_WGSL = /* wgsl */ `
struct DepthLinParams {
  width: u32,
  height: u32,
  flags: u32,    // bit0=reversedZ, bit1=orthographic, bit2=hasDepth
  sample_count: u32,
  near_plane: f32,
  far_plane: f32,
  _pad0: f32,
  _pad1: f32,
}

@group(0) @binding(0) var<uniform> dp: DepthLinParams;
@group(0) @binding(1) var raw_depth: texture_depth_2d;
@group(0) @binding(2) var linear_depth_out: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= dp.width || gid.y >= dp.height) { return; }
  let coord = vec2<i32>(gid.xy);
  if ((dp.flags & 4u) == 0u) {
    textureStore(linear_depth_out, coord, vec4<f32>(dp.far_plane, 0.0, 0.0, 1.0));
    return;
  }
  let raw = textureLoad(raw_depth, coord, 0);
  let d = select(raw, 1.0 - raw, (dp.flags & 1u) != 0u);
  var z_lin: f32;
  if ((dp.flags & 2u) != 0u) {
    z_lin = mix(dp.near_plane, dp.far_plane, clamp(d, 0.0, 1.0));
  } else {
    let denom = max(dp.far_plane - d * (dp.far_plane - dp.near_plane), 1e-6);
    z_lin = (dp.near_plane * dp.far_plane) / denom;
  }
  textureStore(linear_depth_out, coord, vec4<f32>(z_lin, 0.0, 0.0, 1.0));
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
  return vec3<f32>((u * 2.0 - 1.0) * p.tan_half_fov_x * scale, (1.0 - v * 2.0) * p.tan_half_fov_y * scale, -z);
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
 * Texture-native 6-tap screen-space contact shadows -> `r32float` 2D storage texture.
 */
export const TEX_CONTACT_SHADOWS_WGSL = /* wgsl */ `
struct ContactParams {
  viewport: vec4<f32>,
  proj: vec4<f32>,      // (tanHalfFovX, tanHalfFovY, near, far)
  light_dir: vec4<f32>, // (viewLightDir.xyz, contactLength)
  config: vec4<u32>,    // (flags, frameIndex, 0, 0)
  thickness: vec4<f32>, // (contactThickness, 0, 0, 0)
}

@group(0) @binding(0) var<uniform> cp: ContactParams;
@group(0) @binding(1) var linear_depth: texture_2d<f32>;
@group(0) @binding(2) var contact_out: texture_storage_2d<r32float, write>;

fn ign_cs(p: vec2<f32>, frame: u32) -> f32 {
  let j = f32(frame & 63u) * 5.588238;
  return fract(52.9829189 * fract(dot(p + vec2<f32>(j, j * 0.713), vec2<f32>(0.06711056, 0.00583715))));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = vec2<i32>(i32(cp.viewport.x), i32(cp.viewport.y));
  if (i32(gid.x) >= dims.x || i32(gid.y) >= dims.y) { return; }
  let coord = vec2<i32>(gid.xy);
  let z0 = textureLoad(linear_depth, coord, 0).x;
  if (z0 >= cp.proj.w * 0.995) {
    textureStore(contact_out, coord, vec4<f32>(1.0, 0.0, 0.0, 1.0));
    return;
  }
  let ortho = (cp.config.x & 2u) != 0u;
  let uv0 = (vec2<f32>(coord) + vec2<f32>(0.5)) * cp.viewport.zw;
  let scale0 = select(z0, 1.0, ortho);
  let pos0 = vec3<f32>((uv0.x * 2.0 - 1.0) * cp.proj.x * scale0, (1.0 - uv0.y * 2.0) * cp.proj.y * scale0, -z0);
  let ldir = normalize(cp.light_dir.xyz);
  let ray_len = max(cp.light_dir.w, 0.05);
  let thick = max(cp.thickness.x, 0.02);
  let jitter = ign_cs(vec2<f32>(coord), cp.config.y);

  var occluded = 0.0;
  for (var i: u32 = 0u; i < 6u; i = i + 1u) {
    let t = ((f32(i) + 0.35 + 0.65 * jitter) / 6.0) * ray_len;
    let p = pos0 + ldir * t;
    let pz = -p.z;
    if (pz <= cp.proj.z || pz >= cp.proj.w) { break; }
    let s = select(pz, 1.0, ortho);
    let u = (p.x / max(s * cp.proj.x, 1e-5)) * 0.5 + 0.5;
    let v = 0.5 - (p.y / max(s * cp.proj.y, 1e-5)) * 0.5;
    if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) { break; }
    let sc = clamp(vec2<i32>(vec2<f32>(u, v) * cp.viewport.xy), vec2<i32>(0), dims - vec2<i32>(1));
    let sz = textureLoad(linear_depth, sc, 0).x;
    let delta = pz - sz;
    if (delta > 0.008 * max(z0, 0.5) && delta < thick * max(z0 * 0.25, 0.5)) {
      occluded = max(occluded, 1.0 - f32(i) / 6.5);
    }
  }
  textureStore(contact_out, coord, vec4<f32>(1.0 - occluded, 0.0, 0.0, 1.0));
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
  orthographic: u32,
  proj_offset_x: f32,
  tan_half_fov_x: f32,
  tan_half_fov_y: f32,
  far_plane: f32,
  proj_offset_y: f32,
}

@group(0) @binding(0) var<uniform> vp: CameraVelocityParams;
@group(0) @binding(1) var linear_depth: texture_2d<f32>;
@group(0) @binding(2) var velocity_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= vp.width || gid.y >= vp.height) { return; }
  let coord = vec2<i32>(gid.xy);
  let u = (f32(gid.x) + 0.5) / f32(vp.width);
  let v = (f32(gid.y) + 0.5) / f32(vp.height);
  let ndc_x = u * 2.0 - 1.0;
  let ndc_y = 1.0 - v * 2.0;
  let z_lin = textureLoad(linear_depth, coord, 0).x;
  let ortho = vp.orthographic != 0u;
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
`;

/**
 * Texture-native Physically-Accurate MRT/Forward Lighting Compositor.
 * Respects all WebGPU baseline limits (7 sampled textures <= 16, 1 storage texture <= 4, 0 storage buffers!).
 */
export const TEX_MRT_COMPOSITE_WGSL = /* wgsl */ `
${GBUFFER_PACKING_WGSL}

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

    if ((cp.flags & 1u) != 0u) {
      let mb_ao = f3d_jimenez_multibounce_ao(clamp(ao_sample.a, 0.0, 1.0), albedo);
      indirect_part *= mix(vec3<f32>(1.0), mb_ao, cp.ao_strength);
    }
    if ((cp.flags & 2u) != 0u) {
      let cs = clamp(textureLoad(contact_tex, coord, 0).x, 0.0, 1.0);
      direct_part *= mix(1.0, cs, cp.contact_strength);
    }
    if ((cp.flags & 16u) != 0u) {
      let gi_irrad = max(ao_sample.rgb, vec3<f32>(0.0)) * cp.ssgi_strength;
      indirect_part += gi_irrad * albedo * ((1.0 - metalness) * (1.0 - emissive_frac));
    }
    rgb = emissive_part + direct_part + indirect_part;

    if ((cp.flags & 4u) != 0u) {
      let refl = textureLoad(ssr_tex, coord, 0);
      let hit_conf = clamp(refl.a * cp.ssr_strength, 0.0, 1.0) * (1.0 - emissive_frac);
      if (hit_conf > 1e-4) {
        let u = (f32(gid.x) + 0.5) / f32(cp.width);
        let v = (f32(gid.y) + 0.5) / f32(cp.height);
        let scale = select(z_lin, 1.0, cp.orthographic != 0u);
        let pos_v = vec3<f32>((u * 2.0 - 1.0) * cp.tan_half_fov_x * scale, (1.0 - v * 2.0) * cp.tan_half_fov_y * scale, -z_lin);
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
    if ((cp.flags & 2u) != 0u) {
      let cs = clamp(textureLoad(contact_tex, coord, 0).x, 0.0, 1.0);
      rgb *= mix(mix(1.0, cs, cp.contact_strength), 1.0, emissive_guard);
    }
    if ((cp.flags & 16u) != 0u) {
      rgb += max(ao_sample.rgb, vec3<f32>(0.0)) * (cp.ssgi_strength * (1.0 - emissive_guard));
    }
    if ((cp.flags & 4u) != 0u) {
      let refl = textureLoad(ssr_tex, coord, 0);
      let w = clamp(refl.a * cp.ssr_strength, 0.0, 1.0) * (1.0 - emissive_guard);
      rgb = mix(rgb, max(refl.rgb, vec3<f32>(0.0)), w);
    }
  }
  textureStore(composited_out, coord, vec4<f32>(rgb, base.a));
}
`;

/**
 * Texture-native TSR / TAA Resolve supporting arbitrary internal render scale (`in_w x in_h` -> `out_w x out_h`).
 * Uses hardware bilinear `linear_sampler` for 5-tap Catmull-Rom bicubic history resampling (4x faster than manual storage loads!),
 * 3x3 YCoCg variance clipping anti-ghosting, and Reinhard-luma HDR weighting.
 */
export const TEX_TSR_TAA_RESOLVE_WGSL = /* wgsl */ `
struct TsrParams {
  in_width: u32,
  in_height: u32,
  out_width: u32,
  out_height: u32,
  frame_index: u32,
  reset_history: u32,
  blend_min: f32,
  blend_max: f32,
  variance_gamma: f32,
  jitter_x: f32,
  jitter_y: f32,
  _pad0: f32,
}

@group(0) @binding(0) var<uniform> tp: TsrParams;
@group(0) @binding(1) var current_hdr: texture_2d<f32>;
@group(0) @binding(2) var history_hdr: texture_2d<f32>;
@group(0) @binding(3) var velocity_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var resolved_out: texture_storage_2d<rgba16float, write>;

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

// Hardware-bilinear 5-tap Catmull-Rom bicubic filter (Jimenez / UE4 TSR)
fn sample_history_catmull_rom(uv: vec2<f32>) -> vec3<f32> {
  let dim = vec2<f32>(f32(tp.out_width), f32(tp.out_height));
  let inv_dim = vec2<f32>(1.0) / dim;
  let pos = uv * dim;
  let tex_pos1 = floor(pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
  let f = pos - tex_pos1;
  let f2 = f * f;
  let f3 = f2 * f;

  let w0 = f2 - 0.5 * (f3 + f);
  let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
  let w3 = 0.5 * (f3 - f2);
  let w2 = 1.0 - w0 - w1 - w3;

  let w12 = w1 + w2;
  let offset12 = w2 / max(w12, vec2<f32>(1e-5));

  let uv0 = clamp((tex_pos1 - vec2<f32>(1.0)) * inv_dim, vec2<f32>(0.0), vec2<f32>(1.0));
  let uv3 = clamp((tex_pos1 + vec2<f32>(2.0)) * inv_dim, vec2<f32>(0.0), vec2<f32>(1.0));
  let uv12 = clamp((tex_pos1 + offset12) * inv_dim, vec2<f32>(0.0), vec2<f32>(1.0));

  var res = vec3<f32>(0.0);
  res += textureSampleLevel(history_hdr, linear_sampler, vec2<f32>(uv12.x, uv0.y), 0.0).rgb * (w12.x * w0.y);
  res += textureSampleLevel(history_hdr, linear_sampler, vec2<f32>(uv0.x, uv12.y), 0.0).rgb * (w0.x * w12.y);
  res += textureSampleLevel(history_hdr, linear_sampler, vec2<f32>(uv12.x, uv12.y), 0.0).rgb * (w12.x * w12.y);
  res += textureSampleLevel(history_hdr, linear_sampler, vec2<f32>(uv3.x, uv12.y), 0.0).rgb * (w3.x * w12.y);
  res += textureSampleLevel(history_hdr, linear_sampler, vec2<f32>(uv12.x, uv3.y), 0.0).rgb * (w12.x * w3.y);
  return clamp(res, vec3<f32>(0.0), vec3<f32>(65504.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= tp.out_width || gid.y >= tp.out_height) { return; }
  let out_coord = vec2<i32>(gid.xy);
  let out_dim = vec2<f32>(f32(tp.out_width), f32(tp.out_height));
  let in_dim = vec2<f32>(f32(tp.in_width), f32(tp.in_height));
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / out_dim;

  // Unjittered current sample in internal render-scale coordinates
  let unjitter_uv = clamp(uv - vec2<f32>(tp.jitter_x, tp.jitter_y) / in_dim, vec2<f32>(0.0), vec2<f32>(1.0));
  let cur_rgba = textureSampleLevel(current_hdr, linear_sampler, unjitter_uv, 0.0);
  let cur = clamp(cur_rgba.rgb, vec3<f32>(0.0), vec3<f32>(65504.0));

  if (tp.reset_history != 0u) {
    textureStore(resolved_out, out_coord, vec4<f32>(cur, cur_rgba.a));
    return;
  }

  let in_coord = clamp(vec2<i32>(uv * in_dim), vec2<i32>(0), vec2<i32>(i32(tp.in_width) - 1, i32(tp.in_height) - 1));
  let vel = textureLoad(velocity_tex, in_coord, 0).xy;
  let prev_uv = uv - vel;
  if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
    textureStore(resolved_out, out_coord, vec4<f32>(cur, cur_rgba.a));
    return;
  }

  // 3x3 YCoCg neighborhood variance bounding box (in internal input resolution)
  var m1 = vec3<f32>(0.0);
  var m2 = vec3<f32>(0.0);
  let in_max = vec2<i32>(i32(tp.in_width) - 1, i32(tp.in_height) - 1);
  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let sc = clamp(in_coord + vec2<i32>(dx, dy), vec2<i32>(0), in_max);
      let s = rgb_to_ycocg(tonemap_weight(clamp(textureLoad(current_hdr, sc, 0).rgb, vec3<f32>(0.0), vec3<f32>(65504.0))));
      m1 += s;
      m2 += s * s;
    }
  }
  let mean = m1 / 9.0;
  let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));
  let box_min = mean - sigma * tp.variance_gamma;
  let box_max = mean + sigma * tp.variance_gamma;

  let hist_raw = sample_history_catmull_rom(prev_uv);
  let hist_y = clamp(rgb_to_ycocg(tonemap_weight(hist_raw)), box_min, box_max);
  let hist_clamped = ycocg_to_rgb(hist_y);

  let cur_tm = tonemap_weight(cur);
  let speed = length(vel * out_dim);
  let alpha = clamp(mix(tp.blend_min, tp.blend_max, clamp(speed * 0.125, 0.0, 1.0)), 0.02, 0.95);
  let blended = untonemap_weight(mix(hist_clamped, cur_tm, alpha));
  textureStore(resolved_out, out_coord, vec4<f32>(clamp(blended, vec3<f32>(0.0), vec3<f32>(65504.0)), cur_rgba.a));
}
`;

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
  colorMatrix = null,
} = {}) {
  const buf = new ArrayBuffer(FUSED_OUTPUT_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  const flags =
    (useAutoExposure ? 1 : 0) |
    (useDisplayP3 && colorMatrix ? 2 : 0) |
    (applySrgb ? 4 : 0) |
    (applyDither ? 8 : 0) |
    (bloomStrength > 0 ? 16 : 0);
  u32[0] = width >>> 0;
  u32[1] = height >>> 0;
  u32[2] = toneMappingMode >>> 0;
  u32[3] = flags >>> 0;
  f32[4] = exposure;
  f32[5] = Math.max(0.0, Math.min(2.0, rcasSharpness));
  f32[6] = Math.max(0.0, bloomStrength);
  f32[7] = 0.0;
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
 *   Troy Sobotka AgX / Khronos PBR Neutral / ACES Tone Mapping +
 *   Display-P3 Gamut Matrix + sRGB Transfer + Blue-Noise Triangular Dither
 * in ONE single fullscreen fragment pass (zero intermediate render targets!).
 */
export const FUSED_FINAL_OUTPUT_WGSL = /* wgsl */ `
struct FusedOutputParams {
  width: u32,
  height: u32,
  tone_mode: u32,
  flags: u32,        // bit0=autoExposure, bit1=colorMatrix, bit2=srgbOetf, bit3=dither, bit4=bloom
  exposure: f32,
  rcas_sharpness: f32,
  bloom_strength: f32,
  _pad0: f32,
  col0: vec4<f32>,
  col1: vec4<f32>,
  col2: vec4<f32>,
}

@group(0) @binding(0) var<uniform> fo: FusedOutputParams;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var<storage, read> auto_exp: vec4<f32>;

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

fn fo_rcas(coord: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
  let c_rgba = textureLoad(hdr_tex, coord, 0);
  if (fo.rcas_sharpness >= 1.99) { return c_rgba; }
  let c = max(c_rgba.rgb, vec3<f32>(0.0));
  let n = max(textureLoad(hdr_tex, clamp(coord + vec2<i32>(0, -1), vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb, vec3<f32>(0.0));
  let s = max(textureLoad(hdr_tex, clamp(coord + vec2<i32>(0,  1), vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb, vec3<f32>(0.0));
  let w = max(textureLoad(hdr_tex, clamp(coord + vec2<i32>(-1, 0), vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb, vec3<f32>(0.0));
  let e = max(textureLoad(hdr_tex, clamp(coord + vec2<i32>( 1, 0), vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb, vec3<f32>(0.0));
  let lc = fo_luma(c);
  let ln = fo_luma(n);
  let ls = fo_luma(s);
  let lw = fo_luma(w);
  let le = fo_luma(e);
  let mn = min(lc, min(min(ln, ls), min(lw, le)));
  let mx = max(lc, max(max(ln, ls), max(lw, le)));
  let peak = exp2(-fo.rcas_sharpness) * 0.25;
  let lobe_lo = -mn / max(4.0 * mx, 1e-5);
  let lobe_hi = (mx - 1.0) / max(4.0 * mn - 4.0, -1e-5);
  let weight = clamp(max(lobe_lo, lobe_hi), -peak, 0.0);
  let sharpened = (c + (n + s + w + e) * weight) / max(1.0 + 4.0 * weight, 1e-4);
  return vec4<f32>(max(sharpened, vec3<f32>(0.0)), c_rgba.a);
}

fn fo_tonemap(input_color: vec3<f32>, exposure: f32) -> vec3<f32> {
  if (fo.tone_mode == 0u) { return input_color; }
  var color = max(input_color, vec3<f32>(0.0)) * exposure;
  if (fo.tone_mode == 5u) {
    // Troy Sobotka AgX (exact Three.js r186 matrices)
    let to_rec2020 = mat3x3<f32>(vec3<f32>(0.6274, 0.0691, 0.0164), vec3<f32>(0.3293, 0.9195, 0.0880), vec3<f32>(0.0433, 0.0113, 0.8956));
    let from_rec2020 = mat3x3<f32>(vec3<f32>(1.6605, -0.1246, -0.0182), vec3<f32>(-0.5876, 1.1329, -0.1006), vec3<f32>(-0.0728, -0.0083, 1.1187));
    let inset = mat3x3<f32>(vec3<f32>(0.856627153315983, 0.137318972929847, 0.11189821299995), vec3<f32>(0.0951212405381588, 0.761241990602591, 0.0767994186031903), vec3<f32>(0.0482516061458583, 0.101439036467562, 0.811302368396859));
    let outset = mat3x3<f32>(vec3<f32>(1.1271005818144368, -0.1413297634984383, -0.14132976349843826), vec3<f32>(-0.11060664309660323, 1.157823702216272, -0.11060664309660294), vec3<f32>(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
    color = inset * (to_rec2020 * color);
    color = clamp((log2(max(color, vec3<f32>(1e-10))) + 12.47393) / (4.026069 + 12.47393), vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = color * color;
    let x4 = x2 * x2;
    color = 15.5 * x4 * x2 - 40.14 * x4 * color + 31.96 * x4 - 6.868 * x2 * color + 0.4298 * x2 + 0.1191 * color - 0.00232;
    color = pow(max(outset * color, vec3<f32>(0.0)), vec3<f32>(2.2));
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
  if ((fo.flags & 16u) != 0u) {
    let uv = pos.xy / vec2<f32>(f32(fo.width), f32(fo.height));
    color += max(textureSampleLevel(bloom_tex, linear_sampler, uv, 0.0).rgb, vec3<f32>(0.0)) * fo.bloom_strength;
  }
  let ae_mult = select(1.0, clamp(auto_exp.x, 0.0625, 16.0), (fo.flags & 1u) != 0u);
  color = fo_tonemap(color, fo.exposure * ae_mult);
  if ((fo.flags & 2u) != 0u) {
    let cm = mat3x3<f32>(fo.col0.xyz, fo.col1.xyz, fo.col2.xyz);
    color = clamp(cm * color, vec3<f32>(0.0), vec3<f32>(1.0));
  }
  if ((fo.flags & 4u) != 0u) {
    color = fo_linear_to_srgb(color);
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
export async function createGpuTextureVisualPipeline(device, {
  visualPreset = 'studio',
  outputFormat = 'rgba8unorm',
  enableAutoExposure = true,
  ssgiPassBuilder = null,
} = {}) {
  const preset = resolveVisualPreset(visualPreset);
  const provenance = visualPresetProvenance(preset);
  if (preset.isParity) {
    throw new RangeError('F3D_TEX_VISUAL_PARITY: texture-native visual pipeline is strictly opt-in for studio/cinematic presets');
  }

  const compileCompute = async (label, code) => {
    const module = device.createShaderModule({label: `f3d-texvis-${label}`, code});
    return device.createComputePipelineAsync({label: `f3d-texvis-${label}`, layout: 'auto', compute: {module, entryPoint: 'main'}});
  };

  const [
    depthLinPipe,
    depthLinMsaaPipe,
    spdHizPipe,
    depthNormalsPipe,
    contactPipe,
    ssrHalfPipe,
    bilateralUpsamplePipe,
    mrtCompositePipe,
    camVelPipe,
    motionMergePipe,
    tsrTaaPipe,
    motionBlurPipe,
    autoExposure,
    ssgiPass,
  ] = await Promise.all([
    compileCompute('depth-lin', TEX_DEPTH_LINEARIZE_WGSL),
    compileCompute('depth-lin-msaa', TEX_DEPTH_LINEARIZE_MSAA_WGSL),
    compileCompute('spd-hiz', SPD_HIZ_DEPTH_PYRAMID_WGSL),
    compileCompute('depth-normals', TEX_DEPTH_NORMALS_WGSL),
    compileCompute('contact-shadows', TEX_CONTACT_SHADOWS_WGSL),
    compileCompute('ssr-half', HIZ_SSR_HALF_RES_TEX_WGSL),
    compileCompute('bilateral-up', BILATERAL_HALF_TO_FULL_UPSAMPLE_WGSL),
    compileCompute('mrt-composite', TEX_MRT_COMPOSITE_WGSL),
    compileCompute('cam-vel', TEX_CAMERA_VELOCITY_WGSL),
    compileCompute('motion-merge', MOTION_MERGE_TEX_WGSL),
    compileCompute('tsr-taa', TEX_TSR_TAA_RESOLVE_WGSL),
    compileCompute('motion-blur', OBJECT_MOTION_BLUR_TEX_WGSL),
    enableAutoExposure && preset.exposure?.auto ? createGpuAutoExposure(device, preset.exposure) : Promise.resolve(null),
    typeof ssgiPassBuilder === 'function'
      ? ssgiPassBuilder(device, preset)
      : preset.ao?.ssgi
        ? createGpuSsgiBitmaskPass(device, preset, BILATERAL_HALF_TO_FULL_UPSAMPLE_WGSL)
        : Promise.resolve(null),
  ]);

  const linearSampler = device.createSampler({
    label: 'f3d-texvis-linear-sampler',
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'nearest',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  });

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

  let disposed = false;
  let res = null;
  let historyFlip = 0;
  let framesExecuted = 0;
  let totalPasses = 0;
  let fallbackTex1x1 = null;
  let fallbackDepth1x1 = null;
  const retiredSets = new Set();

  function mkTex(label, w, h, format, extraUsage = 0) {
    return device.createTexture({
      label,
      size: [Math.max(1, w), Math.max(1, h), 1],
      format,
      usage: TEX_BINDING | STORAGE_BINDING | COPY_SRC | extraUsage,
    });
  }

  function ensureResources(inW, inH, outW, outH) {
    if (res && res.inW === inW && res.inH === inH && res.outW === outW && res.outH === outH) {
      return {r: res, didResize: false};
    }
    const ownedTextures = [];
    const ownedBuffers = [];
    const trackT = (label, w, h, fmt, extra = 0) => {
      const t = mkTex(label, w, h, fmt, extra);
      ownedTextures.push(t);
      return t;
    };
    const trackU = (label, size) => {
      const b = device.createBuffer({label, size: Math.max(16, size), usage: BUF_UNIFORM | BUF_COPY_DST});
      ownedBuffers.push(b);
      return b;
    };

    const m1W = Math.max(inW >> 1, 1), m1H = Math.max(inH >> 1, 1);
    const m2W = Math.max(m1W >> 1, 1), m2H = Math.max(m1H >> 1, 1);
    const m3W = Math.max(m1W >> 2, 1), m3H = Math.max(m1H >> 2, 1);
    const m4W = Math.max(m1W >> 3, 1), m4H = Math.max(m1H >> 3, 1);

    const next = {
      inW, inH, outW, outH, m1W, m1H, m2W, m2H, m3W, m3H, m4W, m4H,
      ownedTextures,
      ownedBuffers,
      linearDepth: trackT('f3d-tv-lin-depth', inW, inH, 'r32float'),
      hizMip1: trackT('f3d-tv-hiz1', m1W, m1H, 'r32float'),
      hizMip2: trackT('f3d-tv-hiz2', m2W, m2H, 'r32float'),
      hizMip3: trackT('f3d-tv-hiz3', m3W, m3H, 'r32float'),
      hizMip4: trackT('f3d-tv-hiz4', m4W, m4H, 'r32float'),
      synthNormals: trackT('f3d-tv-synth-norm', inW, inH, 'rgba16float'),
      contactShadow: trackT('f3d-tv-contact', inW, inH, 'r32float'),
      aoSsgiFull: trackT('f3d-tv-ao-ssgi', inW, inH, 'rgba16float'),
      ssrHalf: trackT('f3d-tv-ssr-half', m1W, m1H, 'rgba16float'),
      ssrFull: trackT('f3d-tv-ssr-full', inW, inH, 'rgba16float'),
      compositedHdr: trackT('f3d-tv-comp-hdr', inW, inH, 'rgba16float'),
      camVel: trackT('f3d-tv-cam-vel', inW, inH, 'rgba16float'),
      mergedVel: trackT('f3d-tv-merged-vel', inW, inH, 'rgba16float'),
      tsrHistory: [
        trackT('f3d-tv-tsr-hist0', outW, outH, 'rgba16float', COPY_DST),
        trackT('f3d-tv-tsr-hist1', outW, outH, 'rgba16float', COPY_DST),
      ],
      motionBlurOut: trackT('f3d-tv-mb-out', outW, outH, 'rgba16float'),
      uDepthLin: trackU('f3d-tv-u-dlin', 32),
      uSpd: trackU('f3d-tv-u-spd', 16),
      uDepthNorm: trackU('f3d-tv-u-dnorm', 32),
      uContact: trackU('f3d-tv-u-contact', 80),
      uSsr: trackU('f3d-tv-u-ssr', 64),
      uUpsample: trackU('f3d-tv-u-up', 32),
      uComp: trackU('f3d-tv-u-comp', 48),
      uCamVel: trackU('f3d-tv-u-cvel', 96),
      uMotionMerge: trackU('f3d-tv-u-mmerge', 16),
      uTsr: trackU('f3d-tv-u-tsr', 48),
      uMotionBlur: trackU('f3d-tv-u-mblur', 32),
      uFusedOut: trackU('f3d-tv-u-fout', FUSED_OUTPUT_UNIFORM_BYTES),
    };
    const old = res;
    res = next;
    if (old) {
      retiredSets.add(old);
      const cleanup = () => {
        if (!retiredSets.delete(old)) return;
        for (const t of old.ownedTextures) t.destroy?.();
        for (const b of old.ownedBuffers) b.destroy?.();
      };
      if (typeof device.queue.onSubmittedWorkDone === 'function') {
        device.queue.onSubmittedWorkDone().finally(cleanup).catch(() => {});
      } else {
        cleanup();
      }
    }
    historyFlip = 0;
    return {r: res, didResize: true};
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
    if (!fallbackDepth1x1) {
      fallbackDepth1x1 = device.createTexture({
        label: 'f3d-tv-fallback-depth-1x1',
        size: [1, 1, 1],
        format: 'depth32float',
        usage: TEX_BINDING | RENDER_ATTACHMENT,
      });
    }
  }

  function dispatch(enc, pipe, entries, wx, wy = 1, wz = 1) {
    const bg = device.createBindGroup({layout: pipe.getBindGroupLayout(0), entries});
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(wx, wy, wz);
    pass.end();
  }

  const dummyAutoExpBuf = device.createBuffer({
    label: 'f3d-tv-dummy-ae',
    size: 16,
    usage: (globalThis.GPUBufferUsage?.STORAGE ?? 0x80) | BUF_COPY_DST,
  });
  device.queue.writeBuffer(dummyAutoExpBuf, 0, new Float32Array([1.0, 0.18, 0.0, 0.0]));

  return Object.freeze({
    preset,
    provenance,
    isParity: false,
    allowParityBenchmarkClaim: false,
    zeroStorageIngress: true,
    zeroBufferBlit: true,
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
     * Executes the complete 2D texture-native visual quality pipeline with ZERO
     * storage-buffer ingress and ZERO buffer-to-texture blit.
     * Supports arbitrary internal render scale (`colorTexture` may be smaller than `targetTexture`,
     * e.g. 75% TSR reconstructed cleanly to 100% `targetTexture`!).
     */
    executeTextureFrame(commandEncoder, inputs) {
      if (disposed) throw new Error('F3D_TEX_VISUAL_DISPOSED');
      const {
        colorTexture,
        depthTexture = null,
        gbufNormalMaterialTexture = null,
        gbufAlbedoFlagsTexture = null,
        objectMotionTexture = null,
        bloomTexture = null,
        targetTexture,
        octahedralNormals = false,
        fovYRadians = Math.PI / 3,
        near = 0.1,
        far = 100.0,
        orthographic = false,
        reversedZ = false,
        lightViewDir = [0.4, 0.8, 0.45],
        prevClipFromCurView = null,
        frameIndex = framesExecuted,
        resetHistory = framesExecuted === 0,
        aoStrength = 0.65,
        contactStrength = 0.55,
        ssrStrength = 0.6,
        ssgiStrength = 1.0,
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
      } = inputs;

      ensureFallbacks();
      const inW = colorTexture.width;
      const inH = colorTexture.height;
      const outW = targetTexture.width;
      const outH = targetTexture.height;
      const {r, didResize} = ensureResources(inW, inH, outW, outH);
      const wgInX = ceilDiv(inW, 8), wgInY = ceilDiv(inH, 8);
      const wgOutX = ceilDiv(outW, 8), wgOutY = ceilDiv(outH, 8);
      const tanY = Math.tan(fovYRadians * 0.5);
      const tanX = tanY * (inW / inH);
      let passes = 0;

      // 1. Direct hardware depth linearization -> r32float 2D texture
      const hasDepth = Boolean(depthTexture);
      const isMsaa = hasDepth && Number.isInteger(depthTexture.sampleCount) && depthTexture.sampleCount > 1;
      const dlinBuf = new ArrayBuffer(32);
      const dlinU = new Uint32Array(dlinBuf), dlinF = new Float32Array(dlinBuf);
      dlinU[0] = inW; dlinU[1] = inH;
      dlinU[2] = (reversedZ ? 1 : 0) | (orthographic ? 2 : 0) | (hasDepth ? 4 : 0);
      dlinU[3] = isMsaa ? depthTexture.sampleCount : 1;
      dlinF[4] = near; dlinF[5] = far;
      device.queue.writeBuffer(r.uDepthLin, 0, dlinBuf);
      dispatch(commandEncoder, isMsaa ? depthLinMsaaPipe : depthLinPipe, [
        {binding: 0, resource: {buffer: r.uDepthLin}},
        {binding: 1, resource: (depthTexture ?? fallbackDepth1x1).createView({aspect: 'depth-only'})},
        {binding: 2, resource: r.linearDepth.createView()},
      ], wgInX, wgInY);
      passes += 1;

      // 2. Single-Pass Downsample (SPD) 4-mip conservative min-depth Hi-Z pyramid
      if (hasDepth) {
        device.queue.writeBuffer(r.uSpd, 0, new Uint32Array([inW, inH, 0, 0]));
        dispatch(commandEncoder, spdHizPipe, [
          {binding: 0, resource: {buffer: r.uSpd}},
          {binding: 1, resource: r.linearDepth.createView()},
          {binding: 2, resource: r.hizMip1.createView()},
          {binding: 3, resource: r.hizMip2.createView()},
          {binding: 4, resource: r.hizMip3.createView()},
          {binding: 5, resource: r.hizMip4.createView()},
        ], ceilDiv(r.m1W, 8), ceilDiv(r.m1H, 8));
        passes += 1;
      }

      // 3. Normal-material texture (real MRT G-buffer or synthesized from linear depth)
      let activeNormals = gbufNormalMaterialTexture;
      let activeOct = Boolean(octahedralNormals && gbufNormalMaterialTexture);
      if (!activeNormals && hasDepth) {
        const dnBuf = new ArrayBuffer(32);
        const dnU = new Uint32Array(dnBuf), dnF = new Float32Array(dnBuf);
        dnU[0] = inW; dnU[1] = inH;
        dnF[2] = tanX; dnF[3] = tanY; dnF[4] = 0.25; dnF[5] = far;
        dnU[6] = orthographic ? 1 : 0;
        device.queue.writeBuffer(r.uDepthNorm, 0, dnBuf);
        dispatch(commandEncoder, depthNormalsPipe, [
          {binding: 0, resource: {buffer: r.uDepthNorm}},
          {binding: 1, resource: r.linearDepth.createView()},
          {binding: 2, resource: r.synthNormals.createView()},
        ], wgInX, wgInY);
        activeNormals = r.synthNormals;
        activeOct = false;
        passes += 1;
      }

      // 4. Screen-space contact shadows (texture-native)
      if (hasDepth && preset.shadows.contactShadows) {
        const csBuf = new ArrayBuffer(80);
        const csF = new Float32Array(csBuf), csU = new Uint32Array(csBuf);
        csF[0] = inW; csF[1] = inH; csF[2] = 1 / inW; csF[3] = 1 / inH;
        csF[4] = tanX; csF[5] = tanY; csF[6] = near; csF[7] = far;
        const lLen = Math.hypot(lightViewDir[0], lightViewDir[1], lightViewDir[2]) || 1;
        csF[8] = lightViewDir[0] / lLen; csF[9] = lightViewDir[1] / lLen; csF[10] = lightViewDir[2] / lLen; csF[11] = 0.35;
        csU[12] = (reversedZ ? 1 : 0) | (orthographic ? 2 : 0); csU[13] = frameIndex >>> 0;
        csF[16] = 0.08;
        device.queue.writeBuffer(r.uContact, 0, csBuf);
        dispatch(commandEncoder, contactPipe, [
          {binding: 0, resource: {buffer: r.uContact}},
          {binding: 1, resource: r.linearDepth.createView()},
          {binding: 2, resource: r.contactShadow.createView()},
        ], wgInX, wgInY);
        passes += 1;
      }

      // 5. Optional Half-Res Visibility-Bitmask SSGI / XeGTAO pass hook
      let aoSsgiView = fallbackTex1x1.createView();
      let hasSsgiBounce = false;
      let hasAo = false;
      if (hasDepth && ssgiPass) {
        const prevHistoryTex = r.tsrHistory[historyFlip & 1];
        const ssgiRes = ssgiPass.execute(commandEncoder, {
          inW, inH, halfW: r.m1W, halfH: r.m1H,
          prevHdrTexture: framesExecuted === 0 ? colorTexture : prevHistoryTex,
          linearDepthTexture: r.linearDepth,
          halfDepthTexture: r.hizMip1,
          normalMaterialTexture: activeNormals ?? fallbackTex1x1,
          velocityTexture: objectMotionTexture ?? r.camVel,
          linearSampler,
          octahedralNormals: activeOct,
          tanHalfFovX: tanX,
          tanHalfFovY: tanY,
          near, far, orthographic, frameIndex,
          resetHistory: Boolean(resetHistory) || didResize,
          outFullTexture: r.aoSsgiFull,
        });
        aoSsgiView = r.aoSsgiFull.createView();
        hasAo = true;
        hasSsgiBounce = Boolean(ssgiRes?.hasSsgiBounce);
        passes += ssgiRes?.passesDispatched ?? 0;
      }

      // 6. Half-Res Multi-Mip Hi-Z Glossy SSR + Bilateral Edge-Preserving Upsample
      let hasSsr = false;
      if (hasDepth && preset.ssr.enabled && activeNormals) {
        const ssrBuf = new ArrayBuffer(64);
        const ssrU = new Uint32Array(ssrBuf), ssrF = new Float32Array(ssrBuf);
        ssrU[0] = r.m1W; ssrU[1] = r.m1H; ssrU[2] = 36; ssrU[3] = frameIndex >>> 0;
        ssrF[4] = tanX; ssrF[5] = tanY; ssrF[6] = near; ssrF[7] = far;
        ssrF[8] = 0.35; ssrF[9] = preset.ssr.maxRoughness ?? 0.65; ssrF[10] = 2.0; ssrF[11] = 0.12;
        ssrU[12] = (orthographic ? 1 : 0) | (activeOct ? 2 : 0);
        ssrU[13] = inW; ssrU[14] = inH; ssrU[15] = 0;
        device.queue.writeBuffer(r.uSsr, 0, ssrBuf);
        dispatch(commandEncoder, ssrHalfPipe, [
          {binding: 0, resource: {buffer: r.uSsr}},
          {binding: 1, resource: colorTexture.createView()},
          {binding: 2, resource: r.linearDepth.createView()},
          {binding: 3, resource: r.hizMip1.createView()},
          {binding: 4, resource: r.hizMip2.createView()},
          {binding: 5, resource: activeNormals.createView()},
          {binding: 6, resource: linearSampler},
          {binding: 7, resource: r.ssrHalf.createView()},
        ], ceilDiv(r.m1W, 8), ceilDiv(r.m1H, 8));

        const upBuf = new ArrayBuffer(32);
        const upU = new Uint32Array(upBuf), upF = new Float32Array(upBuf);
        upU[0] = inW; upU[1] = inH; upU[2] = r.m1W; upU[3] = r.m1H;
        upF[4] = 0.05; upF[5] = 8.0; upU[6] = activeOct ? 1 : 0; upU[7] = 0;
        device.queue.writeBuffer(r.uUpsample, 0, upBuf);
        dispatch(commandEncoder, bilateralUpsamplePipe, [
          {binding: 0, resource: {buffer: r.uUpsample}},
          {binding: 1, resource: r.ssrHalf.createView()},
          {binding: 2, resource: r.linearDepth.createView()},
          {binding: 3, resource: r.hizMip1.createView()},
          {binding: 4, resource: activeNormals.createView()},
          {binding: 5, resource: r.ssrFull.createView()},
        ], wgInX, wgInY);
        hasSsr = true;
        passes += 2;
      }

      // 7. Texture-Native Physically-Accurate MRT Composite
      const hasMrt = Boolean(gbufAlbedoFlagsTexture);
      const compBuf = new ArrayBuffer(48);
      const compU = new Uint32Array(compBuf), compF = new Float32Array(compBuf);
      compU[0] = inW; compU[1] = inH;
      compU[2] =
        (hasAo ? 1 : 0) |
        (hasDepth && preset.shadows.contactShadows ? 2 : 0) |
        (hasSsr ? 4 : 0) |
        (hasMrt ? 8 : 0) |
        (hasSsgiBounce ? 16 : 0) |
        (activeOct ? 32 : 0);
      compU[3] = orthographic ? 1 : 0;
      compF[4] = aoStrength; compF[5] = contactStrength; compF[6] = ssrStrength; compF[7] = ssgiStrength;
      compF[8] = tanX; compF[9] = tanY; compF[10] = far; compF[11] = 0;
      device.queue.writeBuffer(r.uComp, 0, compBuf);
      dispatch(commandEncoder, mrtCompositePipe, [
        {binding: 0, resource: {buffer: r.uComp}},
        {binding: 1, resource: colorTexture.createView()},
        {binding: 2, resource: r.linearDepth.createView()},
        {binding: 3, resource: aoSsgiView},
        {binding: 4, resource: r.contactShadow.createView()},
        {binding: 5, resource: r.ssrFull.createView()},
        {binding: 6, resource: (gbufAlbedoFlagsTexture ?? fallbackTex1x1).createView()},
        {binding: 7, resource: (activeNormals ?? fallbackTex1x1).createView()},
        {binding: 8, resource: r.compositedHdr.createView()},
      ], wgInX, wgInY);
      passes += 1;

      // 8. Camera Velocity + Per-Object Motion Merge + TSR/TAA Resolve (supports internal renderScale -> outW x outH!)
      const effectiveReset = Boolean(resetHistory) || didResize;
      device.queue.writeBuffer(r.uCamVel, 0, packCameraVelocityUniforms({
        width: inW, height: inH, tanHalfFovX: tanX, tanHalfFovY: tanY, farPlane: far, orthographic,
        prevClipFromCurView: prevClipFromCurView ?? undefined,
      }));
      dispatch(commandEncoder, camVelPipe, [
        {binding: 0, resource: {buffer: r.uCamVel}},
        {binding: 1, resource: r.linearDepth.createView()},
        {binding: 2, resource: r.camVel.createView()},
      ], wgInX, wgInY);
      passes += 1;

      let activeVelTex = r.camVel;
      if (objectMotionTexture) {
        device.queue.writeBuffer(r.uMotionMerge, 0, packMotionMergeUniforms({width: inW, height: inH, hasObjectMotion: true}));
        dispatch(commandEncoder, motionMergePipe, [
          {binding: 0, resource: {buffer: r.uMotionMerge}},
          {binding: 1, resource: objectMotionTexture.createView()},
          {binding: 2, resource: r.camVel.createView()},
          {binding: 3, resource: r.mergedVel.createView()},
        ], wgInX, wgInY);
        activeVelTex = r.mergedVel;
        passes += 1;
      }

      const [jx, jy] = preset.taa.enabled ? haltonJitterPx(frameIndex >>> 0, 16) : [0, 0];
      const readHist = r.tsrHistory[historyFlip & 1];
      const writeHist = r.tsrHistory[(historyFlip + 1) & 1];
      const tsrBuf = new ArrayBuffer(48);
      const tsrU = new Uint32Array(tsrBuf), tsrF = new Float32Array(tsrBuf);
      tsrU[0] = inW; tsrU[1] = inH; tsrU[2] = outW; tsrU[3] = outH;
      tsrU[4] = frameIndex >>> 0; tsrU[5] = effectiveReset ? 1 : 0;
      tsrF[6] = 0.06; tsrF[7] = 0.22; tsrF[8] = 1.25; tsrF[9] = jx; tsrF[10] = jy; tsrF[11] = 0;
      device.queue.writeBuffer(r.uTsr, 0, tsrBuf);
      dispatch(commandEncoder, tsrTaaPipe, [
        {binding: 0, resource: {buffer: r.uTsr}},
        {binding: 1, resource: r.compositedHdr.createView()},
        {binding: 2, resource: readHist.createView()},
        {binding: 3, resource: activeVelTex.createView()},
        {binding: 4, resource: linearSampler},
        {binding: 5, resource: writeHist.createView()},
      ], wgOutX, wgOutY);
      historyFlip ^= 1;
      passes += 1;

      let presentHdrTex = writeHist;
      if (enableMotionBlur && inW === outW && inH === outH) {
        device.queue.writeBuffer(r.uMotionBlur, 0, packMotionBlurUniforms({width: outW, height: outH, shutterScale: motionBlurShutter}));
        dispatch(commandEncoder, motionBlurPipe, [
          {binding: 0, resource: {buffer: r.uMotionBlur}},
          {binding: 1, resource: writeHist.createView()},
          {binding: 2, resource: r.linearDepth.createView()},
          {binding: 3, resource: activeVelTex.createView()},
          {binding: 4, resource: linearSampler},
          {binding: 5, resource: r.motionBlurOut.createView()},
        ], wgOutX, wgOutY);
        presentHdrTex = r.motionBlurOut;
        passes += 1;
      }

      // 9. Optional GPU Compute Auto-Exposure (reads presentHdrTex directly with zero readback!)
      let expStateBuf = dummyAutoExpBuf;
      if (!hdrPassThrough && autoExposure && !autoExposure.disposed) {
        autoExposure.dispatchTexture(commandEncoder, presentHdrTex, {
          width: outW,
          height: outH,
          timestamp,
          deltaTime,
          reset: effectiveReset,
        });
        expStateBuf = autoExposure.stateBuffer;
        passes += 2;
      }

      // 10. Fused Final Presentation Pass (RCAS + Bloom + Auto-Exposure + AgX + Display-P3 + sRGB + Blue-Noise Dither)
      // When hdrPassThrough=true (feeding downstream Dual-Kawase Bloom & animation_output.mjs in gpu_hdr_canvas.mjs),
      // emit unclamped RCAS-sharpened linear HDR with toneMappingMode=0, exposure=1.0, no sRGB/P3/dither.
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
        colorMatrix: hdrPassThrough ? null : preset.output.outputColorMatrix,
      }));
      const fusedBg = device.createBindGroup({
        layout: fusedPipe.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: r.uFusedOut}},
          {binding: 1, resource: presentHdrTex.createView()},
          {binding: 2, resource: (bloomTexture ?? fallbackTex1x1).createView()},
          {binding: 3, resource: linearSampler},
          {binding: 4, resource: {buffer: expStateBuf}},
        ],
      });
      const rp = commandEncoder.beginRenderPass({
        colorAttachments: [{
          view: targetTexture.createView(),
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

      framesExecuted += 1;
      totalPasses += passes;
      return {
        outputTexture: targetTexture,
        hdrTexture: presentHdrTex,
        hizMip1: r.hizMip1,
        hizMip4: r.hizMip4,
        aoSsgiTexture: r.aoSsgiFull,
        velocityTexture: activeVelTex,
        autoExposureStateBuffer: expStateBuf,
        jitterPx: [jx, jy],
        passesDispatched: passes,
        zeroStorageIngress: true,
        zeroBufferBlit: true,
        renderScale: inW / outW,
      };
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      for (const old of retiredSets) {
        for (const t of old.ownedTextures) t.destroy?.();
        for (const b of old.ownedBuffers) b.destroy?.();
      }
      retiredSets.clear();
      if (res) {
        for (const t of res.ownedTextures) t.destroy?.();
        for (const b of res.ownedBuffers) b.destroy?.();
        res = null;
      }
      fallbackTex1x1?.destroy?.(); fallbackTex1x1 = null;
      fallbackDepth1x1?.destroy?.(); fallbackDepth1x1 = null;
      dummyAutoExpBuf.destroy?.();
      autoExposure?.dispose?.();
      ssgiPass?.dispose?.();
    },
  });
}
