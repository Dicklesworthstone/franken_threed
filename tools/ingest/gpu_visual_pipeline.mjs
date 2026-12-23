/**
 * Unified Opt-In WebGPU Visual Quality Pipeline Orchestrator
 * (`tools/ingest/gpu_visual_pipeline.mjs`).
 *
 * Connects the hardware-verified opt-in compute modules
 * (`gpu_xegtao.mjs`, `gpu_taa_rcas.mjs`, `gpu_hiz_ssr.mjs`,
 * `gpu_atmosphere_froxel.mjs`) to `--visual-preset studio|cinematic` in ONE
 * cohesive lifecycle owner with:
 * - Direct `GPUBuffer` execution (`executeFrame`), AND
 * - Direct `GPUTexture`-to-`GPUTexture` execution (`executeTextureFrame`) reading
 *   scene HDR color (`texture_2d<f32>`) + hardware depth (`texture_depth_2d`),
 *   synthesizing view-space surface normals from linear depth when no G-buffer
 *   is provided, running the full Studio (9 compute) / Cinematic (12 compute)
 *   chain, and blitting straight into any `rgba16float`/`rgba8unorm`/`bgra8unorm`
 *   target texture with ZERO CPU readback.
 * - Atomic resize allocation (never destroys existing buffers if reallocation fails),
 *   automatic TAA history reset on resize, and `device.lost` buffer cleanup.
 * - Zero overhead under default `--visual-preset parity` (0 pipelines, 0 buffers, 0 passes).
 *
 * Honesty contract: every non-parity pipeline exposes
 * `isParity: false, allowParityBenchmarkClaim: false` and can never be
 * confused with Three.js r186 parity runs.
 */

import {resolveVisualPreset, visualPresetProvenance} from './visual_preset.mjs';
import {
  XEGTAO_UNIFORM_BYTES,
  XEGTAO_DEPTH_PREFILTER_WGSL,
  XEGTAO_MAIN_WGSL,
  XEGTAO_DENOISE_WGSL,
  SCREEN_SPACE_CONTACT_SHADOWS_WGSL,
  packXeGtaoUniforms,
} from './gpu_xegtao.mjs';
import {
  TAA_UNIFORM_BYTES,
  RCAS_UNIFORM_BYTES,
  CAMERA_VELOCITY_UNIFORM_BYTES,
  TAA_RESOLVE_WGSL,
  RCAS_SHARPEN_WGSL,
  CAMERA_VELOCITY_WGSL,
  haltonJitterPx,
  packTaaUniforms,
  packRcasUniforms,
  packCameraVelocityUniforms,
} from './gpu_taa_rcas.mjs';
import {
  SSR_UNIFORM_BYTES,
  HIZ_SSR_COMPUTE_WGSL,
  packSsrUniforms,
} from './gpu_hiz_ssr.mjs';
import {
  ATMOSPHERE_UNIFORM_BYTES,
  FROXEL_UNIFORM_BYTES,
  ATMOSPHERE_TRANSMITTANCE_LUT_WGSL,
  ATMOSPHERE_SKY_VIEW_LUT_WGSL,
  FROXEL_SCATTER_MARCH_WGSL,
  packAtmosphereUniforms,
  packFroxelUniforms,
} from './gpu_atmosphere_froxel.mjs';
import {
  GBUFFER_PACKING_WGSL,
  MOTION_MERGE_UNIFORM_BYTES,
  MOTION_MERGE_BUF_WGSL,
  packMotionMergeUniforms,
} from './gpu_gbuffer.mjs';

export const VISUAL_COMPOSITE_UNIFORM_BYTES = 128;

/**
 * GPUTexture -> Storage Buffer ingress compute shader.
 * Reads scene HDR color (`texture_2d<f32>`) and hardware depth (`texture_depth_2d`)
 * via core WebGPU `textureLoad` (works on `rgba16float`/`rgba8unorm`/`bgra8unorm`
 * and `depth32float`/`depth24plus` with zero optional extensions).
 */
export const TEXTURE_INGRESS_WGSL = /* wgsl */ `
struct IngressParams {
  width: u32,
  height: u32,
  has_depth: u32,
  reversed_z: u32,
}

@group(0) @binding(0) var<uniform> params: IngressParams;
@group(0) @binding(1) var color_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_depth_2d;
@group(0) @binding(3) var<storage, read_write> color_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> raw_depth_buf: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let idx = gid.y * params.width + gid.x;
  let coord = vec2<i32>(i32(gid.x), i32(gid.y));
  color_buf[idx] = textureLoad(color_tex, coord, 0);
  if (params.has_depth != 0u) {
    raw_depth_buf[idx] = textureLoad(depth_tex, coord, 0);
  } else {
    raw_depth_buf[idx] = select(1.0, 0.0, params.reversed_z != 0u);
  }
}
`;

/**
 * 4x MSAA depth variant of GPUTexture -> Storage Buffer ingress.
 * Reads hardware-resolved single-sample color (`texture_2d<f32>`) alongside
 * multisampled scene depth (`texture_depth_multisampled_2d`) via core WebGPU
 * `textureLoad(depth_tex, coord, sample_index)`, resolving the nearest foreground
 * sample (`min` for standard-Z, `max` for reversed-Z) so `antialias: true`
 * retains full XeGTAO, Contact Shadows, Hi-Z SSR, Froxel Fog, and TAA velocity.
 */
export const TEXTURE_INGRESS_MSAA_DEPTH_WGSL = /* wgsl */ `
struct IngressMsaaParams {
  width: u32,
  height: u32,
  sample_count: u32,
  reversed_z: u32,
}

@group(0) @binding(0) var<uniform> params: IngressMsaaParams;
@group(0) @binding(1) var color_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_depth_multisampled_2d;
@group(0) @binding(3) var<storage, read_write> color_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> raw_depth_buf: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let idx = gid.y * params.width + gid.x;
  let coord = vec2<i32>(i32(gid.x), i32(gid.y));
  color_buf[idx] = textureLoad(color_tex, coord, 0);
  let samples = max(params.sample_count, 1u);
  let rev = params.reversed_z != 0u;
  var best = select(1.0, 0.0, rev);
  for (var s: u32 = 0u; s < samples; s = s + 1u) {
    let d = textureLoad(depth_tex, coord, i32(s));
    best = select(min(best, d), max(best, d), rev);
  }
  raw_depth_buf[idx] = best;
}
`;

/**
 * Reconstructs smooth view-space surface normals + default roughness from
 * linear view-space depth via 4-neighbor minimum-discontinuity finite differences
 * when an application renders forward Color+Depth without a separate G-buffer.
 */
export const DEPTH_TO_NORMAL_ROUGHNESS_WGSL = /* wgsl */ `
struct DepthNormalParams {
  width: u32,
  height: u32,
  tan_half_fov_x: f32,
  tan_half_fov_y: f32,
  default_roughness: f32,
  far_plane: f32,
  orthographic: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: DepthNormalParams;
@group(0) @binding(1) var<storage, read> linear_depth: array<f32>;
@group(0) @binding(2) var<storage, read_write> normal_roughness: array<vec4<f32>>;

fn load_pos(ix: i32, iy: i32) -> vec3<f32> {
  let cx = clamp(ix, 0, i32(params.width) - 1);
  let cy = clamp(iy, 0, i32(params.height) - 1);
  let z = linear_depth[u32(cy) * params.width + u32(cx)];
  let u = (f32(cx) + 0.5) / f32(params.width);
  let v = (f32(cy) + 0.5) / f32(params.height);
  let ndc_x = u * 2.0 - 1.0;
  let ndc_y = 1.0 - v * 2.0;
  let scale = select(z, 1.0, params.orthographic != 0u);
  return vec3<f32>(ndc_x * params.tan_half_fov_x * scale, ndc_y * params.tan_half_fov_y * scale, -z);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let idx = gid.y * params.width + gid.x;
  let p_c = load_pos(x, y);
  if (-p_c.z >= params.far_plane * 0.995) {
    normal_roughness[idx] = vec4<f32>(0.0, 0.0, 1.0, 1.0);
    return;
  }
  let p_l = load_pos(x - 1, y);
  let p_r = load_pos(x + 1, y);
  let p_u = load_pos(x, y - 1);
  let p_d = load_pos(x, y + 1);
  let dx = select(p_c - p_l, p_r - p_c, abs(p_r.z - p_c.z) < abs(p_c.z - p_l.z));
  let dy = select(p_c - p_d, p_u - p_c, abs(p_u.z - p_c.z) < abs(p_c.z - p_d.z));
  let n_raw = cross(dx, dy);
  let n_len = length(n_raw);
  var n = select(vec3<f32>(0.0, 0.0, 1.0), n_raw / n_len, n_len > 1e-6);
  if (n.z < 0.0) { n = -n; }
  normal_roughness[idx] = vec4<f32>(n, clamp(params.default_roughness, 0.02, 1.0));
}
`;

/**
 * Fullscreen triangle egress shader writing the final linear HDR storage buffer
 * directly into a `GPUTexture` render attachment (`rgba16float`/`rgba8unorm`/`bgra8unorm`).
 */
export const BUFFER_TO_TEXTURE_BLIT_WGSL = /* wgsl */ `
struct BlitParams {
  width: u32,
  height: u32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> bp: BlitParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  return vec4<f32>(pos[vid], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
  let x = min(u32(max(frag_pos.x, 0.0)), bp.width - 1u);
  let y = min(u32(max(frag_pos.y, 0.0)), bp.height - 1u);
  return src_rgba[y * bp.width + x];
}
`;

/**
 * Conservative NPOT-safe 2x2 min linear-depth downsample used by Hi-Z SSR
 * when the caller does not provide an external Hi-Z pyramid.
 */
export const HIZ_LINEAR_DEPTH_DOWNSAMPLE_WGSL = /* wgsl */ `
struct DownsampleParams {
  src_width: u32,
  src_height: u32,
  dst_width: u32,
  dst_height: u32,
}

@group(0) @binding(0) var<uniform> params: DownsampleParams;
@group(0) @binding(1) var<storage, read> linear_depth: array<f32>;
@group(0) @binding(2) var<storage, read_write> hiz_min_depth: array<f32>;

fn load_d(x: u32, y: u32) -> f32 {
  let cx = min(x, params.src_width - 1u);
  let cy = min(y, params.src_height - 1u);
  return linear_depth[cy * params.src_width + cx];
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.dst_width || gid.y >= params.dst_height) { return; }
  let bx = gid.x * 2u;
  let by = gid.y * 2u;
  var d = min(
    min(load_d(bx, by), load_d(bx + 1u, by)),
    min(load_d(bx, by + 1u), load_d(bx + 1u, by + 1u)),
  );
  // Conservative NPOT border inclusion for odd source extents
  let odd_x = (params.src_width & 1u) != 0u && gid.x + 1u == params.dst_width;
  let odd_y = (params.src_height & 1u) != 0u && gid.y + 1u == params.dst_height;
  if (odd_x) {
    d = min(d, min(load_d(bx + 2u, by), load_d(bx + 2u, by + 1u)));
  }
  if (odd_y) {
    d = min(d, min(load_d(bx, by + 2u), load_d(bx + 1u, by + 2u)));
  }
  if (odd_x && odd_y) {
    d = min(d, load_d(bx + 2u, by + 2u));
  }
  hiz_min_depth[gid.y * params.dst_width + gid.x] = d;
}
`;

/**
 * Unified HDR visual-quality compositor blending denoised XeGTAO, screen-space
 * contact shadows, Hi-Z SSR reflections, 3D froxel volumetric fog, and optional
 * physically-based Hillaire sky-view LUT backdrop prior to Compute TAA + RCAS.
 */
export const VISUAL_QUALITY_COMPOSITE_WGSL = /* wgsl */ `
struct VisualCompositeParams {
  width: u32,
  height: u32,
  flags: u32,        // bit0=AO, bit1=contactShadow, bit2=SSR, bit3=froxelFog, bit4=skyBackdrop, bit5=mrtMaterial, bit6=ssgiBounce, bit7=octahedralNormal
  froxel_x: u32,
  froxel_y: u32,
  froxel_z: u32,
  sky_w: u32,
  sky_h: u32,
  ao_strength: f32,
  contact_strength: f32,
  ssr_strength: f32,
  fog_strength: f32,
  fog_near: f32,
  fog_far: f32,
  far_plane: f32,
  sky_intensity: f32,
  tan_half_fov_x: f32,
  tan_half_fov_y: f32,
  orthographic: u32,
  _pad0: u32,
  cam_right: vec4<f32>,
  cam_up: vec4<f32>,
  cam_fwd: vec4<f32>,
}

const COMP_PI: f32 = 3.141592653589793;
const COMP_TWO_PI: f32 = 6.283185307179586;

@group(0) @binding(0) var<uniform> cp: VisualCompositeParams;
@group(0) @binding(1) var<storage, read> scene_color: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> linear_depth: array<f32>;
@group(0) @binding(3) var<storage, read> ao_denoised: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> contact_shadow: array<f32>;
@group(0) @binding(5) var<storage, read> ssr_buf: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> froxel_vol: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> composited_hdr: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> sky_lut: array<vec4<f32>>;

fn sample_sky_lut(rd: vec3<f32>) -> vec3<f32> {
  let sw = cp.sky_w;
  let sh = cp.sky_h;
  if (sw == 0u || sh == 0u) { return vec3<f32>(0.0); }
  let elevation = asin(clamp(rd.y, -1.0, 1.0));
  let azimuth = atan2(rd.x, -rd.z);
  let u = fract(azimuth / COMP_TWO_PI + 1.0);
  let v = clamp(0.5 - elevation / COMP_PI, 0.0, 1.0);
  let fx = u * f32(sw) - 0.5;
  let fy = clamp(v * f32(sh) - 0.5, 0.0, max(f32(sh) - 1.0, 0.0));
  let x0 = u32((i32(floor(fx)) % i32(sw) + i32(sw)) % i32(sw));
  let x1 = (x0 + 1u) % sw;
  let y0 = u32(floor(fy));
  let y1 = min(y0 + 1u, sh - 1u);
  let tx = fract(fx - floor(fx));
  let ty = fract(fy);
  let c00 = sky_lut[y0 * sw + x0].rgb;
  let c10 = sky_lut[y0 * sw + x1].rgb;
  let c01 = sky_lut[y1 * sw + x0].rgb;
  let c11 = sky_lut[y1 * sw + x1].rgb;
  return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= cp.width || gid.y >= cp.height) { return; }
  let idx = gid.y * cp.width + gid.x;
  let base = scene_color[idx];
  var rgb = max(base.rgb, vec3<f32>(0.0));
  let z_lin = linear_depth[idx];
  let is_far_sky = z_lin >= cp.far_plane * 0.995;
  let sky_backdrop = (cp.flags & 16u) != 0u && is_far_sky && cp.sky_w > 0u && cp.sky_h > 0u;

  if (sky_backdrop) {
    let u = (f32(gid.x) + 0.5) / f32(cp.width);
    let v = (f32(gid.y) + 0.5) / f32(cp.height);
    let ndc_x = u * 2.0 - 1.0;
    let ndc_y = 1.0 - v * 2.0;
    let raw_rd = select(
      cp.cam_right.xyz * (ndc_x * cp.tan_half_fov_x) +
      cp.cam_up.xyz * (ndc_y * cp.tan_half_fov_y) +
      cp.cam_fwd.xyz,
      cp.cam_fwd.xyz,
      cp.orthographic != 0u,
    );
    let rd_len = length(raw_rd);
    let rd = select(vec3<f32>(0.0, 0.0, -1.0), raw_rd / rd_len, rd_len > 1e-5);
    rgb = max(sample_sky_lut(rd), vec3<f32>(0.0)) * cp.sky_intensity;
    composited_hdr[idx] = vec4<f32>(rgb, base.a);
    return;
  }

  // Forward path without MRT G-buffer: protect HDR emissive peaks (> 1.2) from AO/contact darkening
  let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
  let emissive_guard = smoothstep(1.2, 3.0, luma);
  if ((cp.flags & 1u) != 0u) {
    let vis = clamp(ao_denoised[idx].w, 0.0, 1.0);
    rgb *= mix(mix(1.0, vis, cp.ao_strength), 1.0, emissive_guard);
  }
  if ((cp.flags & 2u) != 0u) {
    let cs = clamp(contact_shadow[idx], 0.0, 1.0);
    rgb *= mix(mix(1.0, cs, cp.contact_strength), 1.0, emissive_guard);
  }
  if ((cp.flags & 64u) != 0u) {
    rgb += max(ao_denoised[idx].rgb, vec3<f32>(0.0)) * (1.0 - emissive_guard);
  }
  if ((cp.flags & 4u) != 0u) {
    let refl = ssr_buf[idx];
    let w = clamp(refl.a * cp.ssr_strength, 0.0, 1.0) * (1.0 - emissive_guard);
    rgb = mix(rgb, max(refl.rgb, vec3<f32>(0.0)), w);
  }
  if ((cp.flags & 8u) != 0u && cp.froxel_x > 0u && cp.froxel_y > 0u && cp.froxel_z > 0u) {
    let u = (f32(gid.x) + 0.5) / f32(cp.width);
    let v = (f32(gid.y) + 0.5) / f32(cp.height);
    let z = clamp(z_lin, cp.fog_near, cp.fog_far);
    let ratio = max(cp.fog_far / max(cp.fog_near, 1e-4), 1.001);
    let z_norm = clamp(log(z / max(cp.fog_near, 1e-4)) / log(ratio), 0.0, 0.9999);
    let fx = min(u32(u * f32(cp.froxel_x)), cp.froxel_x - 1u);
    let fy = min(u32(v * f32(cp.froxel_y)), cp.froxel_y - 1u);
    let fz = min(u32(z_norm * f32(cp.froxel_z)), cp.froxel_z - 1u);
    let f_idx = (fz * cp.froxel_y + fy) * cp.froxel_x + fx;
    let fog = froxel_vol[f_idx];
    let fogged = rgb * clamp(fog.a, 0.0, 1.0) + max(fog.rgb, vec3<f32>(0.0));
    rgb = mix(rgb, fogged, cp.fog_strength);
  }

  composited_hdr[idx] = vec4<f32>(rgb, base.a);
}
`;

/**
 * Physically-accurate Thin-MRT Lighting Compositor (exactly 8 storage buffers <= baseline limit).
 * - XeGTAO + Jimenez multi-bounce colored AO modulates ONLY indirect/IBL lighting
 * - Contact shadows modulate ONLY primary direct lighting
 * - Emissive surfaces are 100% immune to AO and contact shadows
 * - Visibility-Bitmask SSGI bounce irradiance (`ao_ssgi.rgb` when flag bit 6 set) tints diffuse albedo
 * - Hi-Z SSR blends via roughness-attenuated Schlick Fresnel `F0(albedo, metalness)`
 */
export const VISUAL_QUALITY_MRT_COMPOSITE_WGSL = /* wgsl */ `
${GBUFFER_PACKING_WGSL}

struct VisualCompositeParams {
  width: u32,
  height: u32,
  flags: u32,
  froxel_x: u32,
  froxel_y: u32,
  froxel_z: u32,
  sky_w: u32,
  sky_h: u32,
  ao_strength: f32,
  contact_strength: f32,
  ssr_strength: f32,
  fog_strength: f32,
  fog_near: f32,
  fog_far: f32,
  far_plane: f32,
  sky_intensity: f32,
  tan_half_fov_x: f32,
  tan_half_fov_y: f32,
  orthographic: u32,
  _pad0: u32,
  cam_right: vec4<f32>,
  cam_up: vec4<f32>,
  cam_fwd: vec4<f32>,
}

@group(0) @binding(0) var<uniform> cp: VisualCompositeParams;
@group(0) @binding(1) var<storage, read> scene_color: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> linear_depth: array<f32>;
@group(0) @binding(3) var<storage, read> ao_ssgi: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> contact_shadow: array<f32>;
@group(0) @binding(5) var<storage, read> ssr_buf: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> gbuf_albedo_flags: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> gbuf_normal_material: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> composited_hdr: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= cp.width || gid.y >= cp.height) { return; }
  let idx = gid.y * cp.width + gid.x;
  let base = scene_color[idx];
  var rgb = max(base.rgb, vec3<f32>(0.0));
  let z_lin = linear_depth[idx];
  let is_far_sky = z_lin >= cp.far_plane * 0.995;
  if (is_far_sky) {
    composited_hdr[idx] = vec4<f32>(rgb, base.a);
    return;
  }

  let g_albedo_flags = gbuf_albedo_flags[idx];
  let albedo = clamp(g_albedo_flags.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  let split = f3d_unpack_light_split(g_albedo_flags.a);
  let indirect_frac = split.x;
  let emissive_frac = split.y;
  let direct_frac = split.z;

  let g_nm = gbuf_normal_material[idx];
  let n_v = select(
    normalize(select(vec3<f32>(0.0, 0.0, 1.0), g_nm.xyz, dot(g_nm.xyz, g_nm.xyz) > 1e-6)),
    f3d_oct_decode(g_nm.xy),
    (cp.flags & 128u) != 0u,
  );
  let roughness = clamp(select(g_nm.w, g_nm.z, (cp.flags & 128u) != 0u), 0.02, 1.0);
  let metalness = clamp(select(0.0, g_nm.w, (cp.flags & 128u) != 0u), 0.0, 1.0);

  let emissive_part = rgb * emissive_frac;
  var indirect_part = rgb * indirect_frac;
  var direct_part = rgb * direct_frac;

  let ao_sample = ao_ssgi[idx];
  if ((cp.flags & 1u) != 0u) {
    let vis = clamp(ao_sample.w, 0.0, 1.0);
    let mb_ao = f3d_jimenez_multibounce_ao(vis, albedo);
    indirect_part *= mix(vec3<f32>(1.0), mb_ao, cp.ao_strength);
  }
  if ((cp.flags & 2u) != 0u) {
    let cs = clamp(contact_shadow[idx], 0.0, 1.0);
    direct_part *= mix(1.0, cs, cp.contact_strength);
  }
  if ((cp.flags & 64u) != 0u) {
    let gi_irrad = max(ao_sample.rgb, vec3<f32>(0.0));
    indirect_part += gi_irrad * albedo * ((1.0 - metalness) * (1.0 - emissive_frac));
  }
  rgb = emissive_part + direct_part + indirect_part;

  if ((cp.flags & 4u) != 0u) {
    let refl = ssr_buf[idx];
    let hit_conf = clamp(refl.a * cp.ssr_strength, 0.0, 1.0) * (1.0 - emissive_frac);
    if (hit_conf > 1e-4) {
      let u = (f32(gid.x) + 0.5) / f32(cp.width);
      let v = (f32(gid.y) + 0.5) / f32(cp.height);
      let ndc_x = u * 2.0 - 1.0;
      let ndc_y = 1.0 - v * 2.0;
      let scale = select(z_lin, 1.0, cp.orthographic != 0u);
      let pos_v = vec3<f32>(ndc_x * cp.tan_half_fov_x * scale, ndc_y * cp.tan_half_fov_y * scale, -z_lin);
      let view_v = select(normalize(-pos_v), vec3<f32>(0.0, 0.0, 1.0), cp.orthographic != 0u);
      let f0 = mix(vec3<f32>(0.04), albedo, metalness);
      let fresnel = f3d_schlick_fresnel_roughness(max(dot(n_v, view_v), 0.0), f0, roughness);
      let refl_w = clamp(fresnel * hit_conf, vec3<f32>(0.0), vec3<f32>(1.0));
      rgb = mix(rgb, max(refl.rgb, vec3<f32>(0.0)), refl_w);
    }
  }

  composited_hdr[idx] = vec4<f32>(rgb, base.a);
}
`;

export function packVisualCompositeUniforms({
  width = 1,
  height = 1,
  enableAo = true,
  enableContactShadows = true,
  enableSsr = false,
  enableFroxelFog = false,
  enableSkyBackdrop = false,
  enableMrtMaterial = false,
  enableSsgiBounce = false,
  octahedralNormals = false,
  froxelX = 16,
  froxelY = 9,
  froxelZ = 32,
  skyWidth = 64,
  skyHeight = 32,
  aoStrength = 0.65,
  contactStrength = 0.55,
  ssrStrength = 0.5,
  fogStrength = 0.75,
  fogNear = 0.5,
  fogFar = 120.0,
  farPlane = 100.0,
  skyIntensity = 1.0,
  tanHalfFovX = 1.0,
  tanHalfFovY = 1.0,
  orthographic = false,
  camRight = [1, 0, 0],
  camUp = [0, 1, 0],
  camFwd = [0, 0, -1],
} = {}) {
  const buf = new ArrayBuffer(VISUAL_COMPOSITE_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  const flags =
    (enableAo ? 1 : 0) |
    (enableContactShadows ? 2 : 0) |
    (enableSsr ? 4 : 0) |
    (enableFroxelFog ? 8 : 0) |
    (enableSkyBackdrop ? 16 : 0) |
    (enableMrtMaterial ? 32 : 0) |
    (enableSsgiBounce ? 64 : 0) |
    (octahedralNormals ? 128 : 0);
  u32[0] = width >>> 0;
  u32[1] = height >>> 0;
  u32[2] = flags >>> 0;
  u32[3] = froxelX >>> 0;
  u32[4] = froxelY >>> 0;
  u32[5] = froxelZ >>> 0;
  u32[6] = skyWidth >>> 0;
  u32[7] = skyHeight >>> 0;
  f32[8] = aoStrength;
  f32[9] = contactStrength;
  f32[10] = ssrStrength;
  f32[11] = fogStrength;
  f32[12] = fogNear;
  f32[13] = fogFar;
  f32[14] = farPlane;
  f32[15] = skyIntensity;
  f32[16] = tanHalfFovX;
  f32[17] = tanHalfFovY;
  u32[18] = orthographic ? 1 : 0;
  u32[19] = 0;
  f32[20] = camRight[0] ?? 1; f32[21] = camRight[1] ?? 0; f32[22] = camRight[2] ?? 0; f32[23] = 0;
  f32[24] = camUp[0] ?? 0;    f32[25] = camUp[1] ?? 1;    f32[26] = camUp[2] ?? 0;    f32[27] = 0;
  f32[28] = camFwd[0] ?? 0;   f32[29] = camFwd[1] ?? 0;   f32[30] = camFwd[2] ?? -1;  f32[31] = 0;
  return buf;
}

// ArrayCamera uses the parent for culling. A single screen-space depth
// decoder can follow the drawing views when they agree on clip Z and W.
// Read the captured matrices since a near/far edit may still be pending.
function sharedPerspectiveDepth(camera) {
  const views = camera.cameras, first = views?.[0]?.projectionMatrix?.elements;
  if (!Array.isArray(views) || !first) return null;
  const reversed = camera.reversedDepth === true;
  const c = first[10], d = first[14];
  for (const view of views) {
    const m = view?.projectionMatrix?.elements;
    // r186 WebGPUCoordinateSystem uses NDC depth in [0, 1].
    if (!view?.isPerspectiveCamera || view.coordinateSystem !== 2001 || (view.reversedDepth === true) !== reversed ||
        !m || m[2] !== 0 || m[6] !== 0 || m[10] !== c || m[14] !== d ||
        m[3] !== 0 || m[7] !== 0 || m[11] !== -1 || m[15] !== 0) return null;
  }
  // With positive view distance z, depth = d / z - c.
  const near = d / (reversed ? c + 1 : c), far = d / (reversed ? c : c + 1);
  return near > 0 && far > near && Number.isFinite(far) ? {near, far} : null;
}

// Forward exposure only needs the lens and pose, without traversing the
// scene for lights or constructing the matrices used for TAA reprojection.
// Read pose from the captured camera and identity from its live source.
export function captureVisualCameraHistory(camera, identity, pm, mw, previous, next, forwardMeter = false) {
  const orthographic = Boolean(camera?.isOrthographicCamera ||
    (!camera?.isPerspectiveCamera && pm && pm.length >= 16 && pm[15] === 1 && pm[11] === 0));
  const depth = camera?.isArrayCamera && !orthographic ? sharedPerspectiveDepth(camera) : null;
  const rawNear = Number(depth?.near ?? camera?.near);
  const near = Number.isFinite(rawNear) && rawNear > 0 ? Math.max(rawNear, 1e-4) : 0.1;
  const rawFar = Number(depth?.far ?? camera?.far);
  const far = Number.isFinite(rawFar) && rawFar > near ? rawFar : Math.max(100.0, near + 1.0);
  const hasMw = Boolean(mw && mw.length >= 16 && Number.isFinite(mw[12]));
  const px = hasMw ? mw[12] : 0;
  const py = hasMw ? mw[13] : 0;
  const pz = hasMw ? mw[14] : 0;
  const len = hasMw ? Math.hypot(mw[8], mw[9], mw[10]) : 0;
  const valid = Number.isFinite(len) && len > 1e-6;
  const fx = valid ? -mw[8] / len : 0;
  const fy = valid ? -mw[9] / len : 0;
  const fz = valid ? -mw[10] / len : -1;
  // A roll leaves the forward vector unchanged. Use the same normalized
  // up axis for cut detection and the shading basis.
  const upLen = hasMw ? Math.hypot(mw[4], mw[5], mw[6]) : 0;
  const validUp = Number.isFinite(upLen) && upLen > 1e-6;
  const ux = validUp ? mw[4] / upLen : 0;
  const uy = validUp ? mw[5] / upLen : 1;
  const uz = validUp ? mw[6] / upLen : 0;
  // setViewOffset can change the actual frustum without changing the
  // nominal FOV. One NDC unit shifts the picture by half a frame.
  const scaleX = Number.isFinite(pm?.[0]) ? pm[0] : 0;
  const scaleY = Number.isFinite(pm?.[5]) ? pm[5] : 0;
  const centerX = pm?.[orthographic ? 12 : 8] ?? 0;
  const centerY = pm?.[orthographic ? 13 : 9] ?? 0;
  const lens = Math.abs(scaleY);
  let fovYRadians = Math.PI / 3;
  if (!orthographic && camera) {
    const hasLens = lens > 1e-5;
    if (!forwardMeter && typeof camera.getEffectiveFOV === 'function') {
      const eff = Number(camera.getEffectiveFOV());
      if (Number.isFinite(eff) && eff > 0 && eff < 180) fovYRadians = (eff * Math.PI) / 180;
    } else if ((!forwardMeter || !hasLens) && Number.isFinite(Number(camera.fov)) && camera.fov > 0 && camera.fov < 180) {
      const zoom = Number.isFinite(Number(camera.zoom)) && camera.zoom > 0 ? camera.zoom : 1.0;
      fovYRadians = 2.0 * Math.atan(Math.tan((camera.fov * Math.PI) / 360) / zoom);
    } else if (hasLens) {
      fovYRadians = 2.0 * Math.atan(1.0 / lens);
    }
  }
  fovYRadians = Math.max(0.05, Math.min(Math.PI - 0.05, fovYRadians));
  // Five world units can be a single orbit step in a large scene. Estimate
  // half a frame of travel at the logarithmic midpoint of the clip range.
  // Orthographic view height is independent of depth. Partial cameras
  // without a usable projection retain the five-unit fallback.
  const useLens = lens > 0 &&
    (orthographic || (rawNear > 0 && rawFar > rawNear && Number.isFinite(rawFar)));
  const jumpSquared = useLens ? (orthographic ? 1 : rawNear * rawFar) : 25;
  const cut = !previous?.initialized || previous.camera !== identity ||
    previous.orthographic !== orthographic ||
    Math.abs(previous.near - near) / Math.max(near, 1e-4) > 0.05 ||
    Math.abs(previous.far - far) / Math.max(far, 1e-4) > 0.05 ||
    Math.abs(previous.fovYRadians - fovYRadians) > 0.05 ||
    Math.abs(previous.scaleX - scaleX) > 0.05 * Math.abs(scaleX) ||
    Math.abs(previous.scaleY - scaleY) > 0.05 * lens ||
    Math.abs(previous.centerX - centerX) >= 1 || Math.abs(previous.centerY - centerY) >= 1 ||
    (hasMw && previous.hasMw && (
      ((px - previous.px) ** 2 + (py - previous.py) ** 2 + (pz - previous.pz) ** 2) *
        (useLens ? lens * lens : 1) > jumpSquared ||
      fx * previous.fx + fy * previous.fy + fz * previous.fz < 0.7 ||
      ux * previous.ux + uy * previous.uy + uz * previous.uz < 0.7));
  next.initialized = true;
  next.camera = identity;
  next.orthographic = orthographic;
  next.scaleX = scaleX; next.scaleY = scaleY;
  next.centerX = centerX; next.centerY = centerY;
  next.near = near;
  next.far = far;
  next.fovYRadians = fovYRadians;
  next.hasMw = hasMw;
  next.px = px; next.py = py; next.pz = pz;
  next.fx = fx; next.fy = fy; next.fz = fz;
  next.ux = ux; next.uy = uy; next.uz = uz;
  return cut;
}

// Undefined means this route has no selection capture. Null means the
// selection was indeterminate, so neither side can supply reusable history.
function sameVisualSelection(previous, current) {
  if (previous === null || current === null) return false;
  if (previous === current) return true;
  if (previous?.length !== current?.length) return false;
  for (let i = 0; i < current.length; i++) if (previous[i] !== current[i]) return false;
  return true;
}

function captureMatrix(elements, destination) {
  if (!destination || !(elements?.length >= 16)) return elements;
  for (let i = 0; i < 16; i++) destination[i] = elements[i];
  return destination;
}

// During a draw use the captured projection instead of entering a user
// camera method. A later callback may mutate the public matrices in place.
export function captureVisualView(input, prevState, matrices = null) {
  const camera = input && typeof input === 'object' ? (input.camera ?? null) : null;
  const scene = input && typeof input === 'object' ? (input.scene ?? null) : null;

  const pm = captureMatrix(camera?.projectionMatrix?.elements, matrices?.projection);
  const mw = captureMatrix(camera?.matrixWorld?.elements, matrices?.world);
  const inverse = captureMatrix(camera?.matrixWorldInverse?.elements, matrices?.inverse);
  const tracked = Boolean(prevState && typeof prevState === 'object');
  // Commit the pose with its view-projection only after scene extraction
  // succeeds. An exception from a scene getter must leave both unchanged.
  const selection = input?.nodeFrame?.visualSelection;
  const pose = {scene: input?.visualScene ?? scene, layers: camera?.layers?.mask, selection};
  const cameraCut = captureVisualCameraHistory(camera, input?.visualCamera ?? camera, pm, mw, prevState, pose, matrices !== null);
  const resetHistory = tracked && (cameraCut || prevState.scene !== pose.scene ||
    prevState.layers !== pose.layers || !sameVisualSelection(prevState.selection, selection));
  return {camera, scene, pm, mw, inverse, pose, resetHistory, tracked, prevState};
}

/**
 * Extract the projection, primary light, fog range and camera reprojection.
 * Standalone callers advance prevState only on success.
 */
export function extractVisualCameraAndLightParams(input, prevState = null) {
  const view = captureVisualView(input, prevState);
  const result = resolveVisualView(view);
  if (view.tracked) Object.assign(prevState, view.pose);
  return result;
}

// A canvas keeps the next pose private until it has presented the view.
export function resolveVisualView(view) {
  const {camera, scene, pm, mw, inverse: mwiCam, pose, resetHistory, tracked, prevState} = view;
  const {orthographic, near, far, fovYRadians, hasMw, fx, fy, fz, ux, uy, uz} = pose;

  let orthoHalfWidth = 1.0;
  let orthoHalfHeight = 1.0;
  if (orthographic && camera) {
    const zoom = Number.isFinite(Number(camera.zoom)) && camera.zoom > 0 ? camera.zoom : 1.0;
    const wSpan = Number(camera.right) - Number(camera.left);
    const hSpan = Number(camera.top) - Number(camera.bottom);
    if (Number.isFinite(wSpan) && Math.abs(wSpan) > 1e-5) orthoHalfWidth = Math.abs(wSpan) / (2.0 * zoom);
    else if (pm && pm.length >= 16 && Number.isFinite(pm[0]) && Math.abs(pm[0]) > 1e-5) orthoHalfWidth = 1.0 / Math.abs(pm[0]);
    if (Number.isFinite(hSpan) && Math.abs(hSpan) > 1e-5) orthoHalfHeight = Math.abs(hSpan) / (2.0 * zoom);
    else if (pm && pm.length >= 16 && Number.isFinite(pm[5]) && Math.abs(pm[5]) > 1e-5) orthoHalfHeight = 1.0 / Math.abs(pm[5]);
  }

  // Exact projection inverse scale & offset from projectionMatrix (handles setViewOffset & asymmetric ortho)
  let projScaleX = null;
  let projScaleY = null;
  let projOffsetX = 0.0;
  let projOffsetY = 0.0;
  if (pm && pm.length >= 16 && Number.isFinite(pm[0]) && Math.abs(pm[0]) > 1e-5 && Number.isFinite(pm[5]) && Math.abs(pm[5]) > 1e-5) {
    projScaleX = 1.0 / pm[0];
    projScaleY = 1.0 / pm[5];
    if (orthographic) {
      if (Number.isFinite(pm[12])) projOffsetX = -pm[12] / pm[0];
      if (Number.isFinite(pm[13])) projOffsetY = -pm[13] / pm[5];
    } else {
      if (Number.isFinite(pm[8])) projOffsetX = pm[8] / pm[0];
      if (Number.isFinite(pm[9])) projOffsetY = pm[9] / pm[5];
    }
  }

  // Bounded iterative scan of scene for primary visible DirectionalLight
  let sunDirection = [0.0, 0.55, -0.835];
  let lightViewDir = [0.0, 0.55, -0.835];
  const worldToViewDir = (sx, sy, sz) => {
    const mwi = mwiCam;
    if (mwi && mwi.length >= 16) {
      // Column-major upper-3x3 rotation into right-handed view space
      const vx = mwi[0] * sx + mwi[4] * sy + mwi[8] * sz;
      const vy = mwi[1] * sx + mwi[5] * sy + mwi[9] * sz;
      const vz = mwi[2] * sx + mwi[6] * sy + mwi[10] * sz;
      const vLen = Math.hypot(vx, vy, vz);
      if (Number.isFinite(vLen) && vLen > 1e-5) return [vx / vLen, vy / vLen, vz / vLen];
    }
    return [sx, sy, sz];
  };
  let foundDirectional = false;
  if (scene && typeof scene === 'object') {
    let bestLight = null;
    let bestIntensity = -1;
    const stack = [scene];
    let visited = 0;
    while (stack.length > 0 && visited < 256) {
      const node = stack.pop();
      visited += 1;
      if (!node || typeof node !== 'object' || node.visible === false) continue;
      // Layers select the light itself. Its children keep their own masks.
      if (node.isDirectionalLight && ((node.layers?.mask ?? -1) & (pose.layers ?? -1))) {
        const inten = Number.isFinite(Number(node.intensity)) ? Number(node.intensity) : 1.0;
        if (inten > bestIntensity) {
          bestIntensity = inten;
          bestLight = node;
        }
      }
      const children = node.children;
      if (Array.isArray(children)) {
        for (let i = children.length - 1; i >= 0; i--) stack.push(children[i]);
      }
    }
    if (bestLight) {
      const finiteOr = (val, fallback) => {
        const n = Number(val);
        return Number.isFinite(n) ? n : fallback;
      };
      const lm = bestLight.matrixWorld?.elements;
      const lx = lm && lm.length >= 16 && Number.isFinite(lm[12]) ? lm[12] : finiteOr(bestLight.position?.x, 0);
      const ly = lm && lm.length >= 16 && Number.isFinite(lm[13]) ? lm[13] : finiteOr(bestLight.position?.y, 1);
      const lz = lm && lm.length >= 16 && Number.isFinite(lm[14]) ? lm[14] : finiteOr(bestLight.position?.z, 0);
      const tm = bestLight.target?.matrixWorld?.elements;
      const tx = tm && tm.length >= 16 && Number.isFinite(tm[12]) ? tm[12] : finiteOr(bestLight.target?.position?.x, 0);
      const ty = tm && tm.length >= 16 && Number.isFinite(tm[13]) ? tm[13] : finiteOr(bestLight.target?.position?.y, 0);
      const tz = tm && tm.length >= 16 && Number.isFinite(tm[14]) ? tm[14] : finiteOr(bestLight.target?.position?.z, 0);
      const wx = lx - tx;
      const wy = ly - ty;
      const wz = lz - tz;
      const wLen = Math.hypot(wx, wy, wz);
      if (wLen > 1e-5) {
        const sx = wx / wLen;
        const sy = wy / wLen;
        const sz = wz / wLen;
        sunDirection = [sx, sy, sz];
        lightViewDir = worldToViewDir(sx, sy, sz);
        foundDirectional = true;
      }
    }
  }
  if (!foundDirectional) {
    lightViewDir = worldToViewDir(sunDirection[0], sunDirection[1], sunDirection[2]);
  }

  const rawRightLen = hasMw ? Math.hypot(mw[0], mw[1], mw[2]) : 0;
  const validRight = Number.isFinite(rawRightLen) && rawRightLen > 1e-6;
  const rx = validRight ? mw[0] / rawRightLen : 1;
  const ry = validRight ? mw[1] / rawRightLen : 0;
  const rz = validRight ? mw[2] / rawRightLen : 0;

  let prevClipFromCurView = null;
  let previousViewDepth = null;
  let curViewProj = null;
  if (pm && pm.length >= 16 && mwiCam && mwiCam.length >= 16 && hasMw) {
    const vp = new Float32Array(16);
    let allFinite = true;
    for (let col = 0; col < 4; col++) {
      const b0 = mwiCam[col * 4];
      const b1 = mwiCam[col * 4 + 1];
      const b2 = mwiCam[col * 4 + 2];
      const b3 = mwiCam[col * 4 + 3];
      const c0 = pm[0] * b0 + pm[4] * b1 + pm[8] * b2 + pm[12] * b3;
      const c1 = pm[1] * b0 + pm[5] * b1 + pm[9] * b2 + pm[13] * b3;
      const c2 = pm[2] * b0 + pm[6] * b1 + pm[10] * b2 + pm[14] * b3;
      const c3 = pm[3] * b0 + pm[7] * b1 + pm[11] * b2 + pm[15] * b3;
      vp[col * 4] = c0;
      vp[col * 4 + 1] = c1;
      vp[col * 4 + 2] = c2;
      vp[col * 4 + 3] = c3;
      if (!Number.isFinite(c0) || !Number.isFinite(c1) || !Number.isFinite(c2) || !Number.isFinite(c3)) {
        allFinite = false;
        break;
      }
    }
    if (allFinite) curViewProj = vp;
  }

  if (tracked) {
    if (!resetHistory && curViewProj && prevState.prevViewProj) {
      let moved = false;
      for (let i = 0; i < 16; i++) {
        if (Math.abs(curViewProj[i] - prevState.prevViewProj[i]) > 1e-6) {
          moved = true;
          break;
        }
      }
      if (moved) {
        const prevVp = prevState.prevViewProj;
        const reproj = new Float32Array(16);
        let finiteReproj = true;
        for (let col = 0; col < 4; col++) {
          const b0 = mw[col * 4];
          const b1 = mw[col * 4 + 1];
          const b2 = mw[col * 4 + 2];
          const b3 = mw[col * 4 + 3];
          const c0 = prevVp[0] * b0 + prevVp[4] * b1 + prevVp[8] * b2 + prevVp[12] * b3;
          const c1 = prevVp[1] * b0 + prevVp[5] * b1 + prevVp[9] * b2 + prevVp[13] * b3;
          const c2 = prevVp[2] * b0 + prevVp[6] * b1 + prevVp[10] * b2 + prevVp[14] * b3;
          const c3 = prevVp[3] * b0 + prevVp[7] * b1 + prevVp[11] * b2 + prevVp[15] * b3;
          reproj[col * 4] = c0;
          reproj[col * 4 + 1] = c1;
          reproj[col * 4 + 2] = c2;
          reproj[col * 4 + 3] = c3;
          if (!Number.isFinite(c0) || !Number.isFinite(c1) || !Number.isFinite(c2) || !Number.isFinite(c3)) {
            finiteReproj = false;
            break;
          }
        }
        if (finiteReproj) {
          prevClipFromCurView = reproj;
          // Orthographic clip W is constant. Carry the previous view-space
          // depth plane independently of the backend's NDC convention.
          const z = prevState.depthPlane;
          if (z) previousViewDepth = [0, 4, 8, 12].map(i =>
            z[0]*mw[i] + z[1]*mw[i+1] + z[2]*mw[i+2] + z[3]*mw[i+3]);
        }
      }
    }
    pose.prevViewProj = curViewProj;
    pose.depthPlane = curViewProj ? [-mwiCam[2], -mwiCam[6], -mwiCam[10], -mwiCam[14]] : null;
  }

  const fogNear = Math.max(near, Math.min(0.5, far * 0.25));
  const fogFar = Math.max(fogNear * 1.1, Math.min(far, 120.0));
  return {
    fovYRadians,
    near,
    far,
    orthographic,
    orthoHalfWidth,
    orthoHalfHeight,
    projScaleX,
    projScaleY,
    projOffsetX,
    projOffsetY,
    sunDirection,
    lightViewDir,
    camRight: [rx, ry, rz],
    camUp: [ux, uy, uz],
    camFwd: [fx, fy, fz],
    prevClipFromCurView,
    previousViewDepth,
    fogNear,
    fogFar,
    resetHistory,
  };
}

const ceilDiv = (n, d) => Math.max(1, Math.ceil(n / d));
const align16 = size => Math.max(16, Math.ceil(size / 16) * 16);
const GPU_BUF_STORAGE = globalThis.GPUBufferUsage?.STORAGE ?? 0x80;
const GPU_BUF_UNIFORM = globalThis.GPUBufferUsage?.UNIFORM ?? 0x40;
const GPU_BUF_COPY_SRC = globalThis.GPUBufferUsage?.COPY_SRC ?? 0x04;
const GPU_BUF_COPY_DST = globalThis.GPUBufferUsage?.COPY_DST ?? 0x08;
const GPU_TEX_TEXTURE_BINDING = globalThis.GPUTextureUsage?.TEXTURE_BINDING ?? 0x04;
const GPU_TEX_RENDER_ATTACHMENT = globalThis.GPUTextureUsage?.RENDER_ATTACHMENT ?? 0x10;

/**
 * Compiles the exact set of opt-in compute (and optional texture-blit) pipelines
 * enabled by `visualPreset` on a caller-owned `GPUDevice`.
 * Under `"parity"` (default), zero opt-in pipelines and zero GPU buffers are allocated.
 */
export async function createGpuVisualQualityPipeline(
  device,
  {visualPreset = 'parity', outputFormat = 'rgba16float'} = {},
) {
  const preset = resolveVisualPreset(visualPreset);
  const provenance = visualPresetProvenance(preset);

  if (preset.isParity) {
    let disposed = false;
    return Object.freeze({
      preset,
      provenance,
      isParity: true,
      allowParityBenchmarkClaim: true,
      activePasses: Object.freeze([]),
      pipelines: Object.freeze({}),
      jitterForFrame() {
        return [0, 0];
      },
      executeFrame(_encoder, frameInputs = {}) {
        return {
          outputBuffer: frameInputs.colorBuffer ?? null,
          aoBuffer: null,
          contactShadowBuffer: null,
          ssrBuffer: null,
          skyViewBuffer: null,
          froxelBuffer: null,
          jitterPx: [0, 0],
          passesDispatched: 0,
        };
      },
      executeTextureFrame(_encoder, frameInputs = {}) {
        return {
          outputTexture: frameInputs.colorTexture ?? null,
          jitterPx: [0, 0],
          passesDispatched: 0,
        };
      },
      estimateBufferBytes() {
        return 0;
      },

      getStats() {
        return Object.freeze({
          isParity: true,
          framesExecuted: 0,
          passesDispatched: 0,
          bufferBytesAllocated: 0,
        });
      },
      get disposed() {
        return disposed;
      },
      dispose() {
        disposed = true;
      },
    });
  }

  if (
    !device ||
    typeof device.createShaderModule !== 'function' ||
    typeof device.createComputePipelineAsync !== 'function'
  ) {
    throw new TypeError('F3D_VISUAL_PIPELINE_DEVICE: valid WebGPU GPUDevice is required');
  }

  const specs = [];
  const activePasses = [];

  const needsLinearDepth =
    preset.ao.mode === 'xegtao' ||
    preset.shadows.contactShadows ||
    preset.ssr.enabled ||
    preset.atmosphere.froxelFog ||
    preset.taa.enabled;

  if (needsLinearDepth) {
    activePasses.push('xegtao-depth');
    specs.push(['xegtaoDepth', XEGTAO_DEPTH_PREFILTER_WGSL]);
  }
  if (preset.ao.mode === 'xegtao') {
    activePasses.push('xegtao-main', 'xegtao-denoise');
    specs.push(['xegtaoMain', XEGTAO_MAIN_WGSL], ['xegtaoDenoise', XEGTAO_DENOISE_WGSL]);
  }
  if (preset.shadows.contactShadows) {
    activePasses.push('contact-shadows');
    specs.push(['contactShadows', SCREEN_SPACE_CONTACT_SHADOWS_WGSL]);
  }
  if (preset.ssr.enabled) {
    activePasses.push('hiz-depth-downsample', 'hiz-ssr');
    specs.push(
      ['hizDepthDownsample', HIZ_LINEAR_DEPTH_DOWNSAMPLE_WGSL],
      ['hizSsr', HIZ_SSR_COMPUTE_WGSL],
    );
  }
  if (preset.atmosphere.enabled) {
    activePasses.push('atmosphere-transmittance', 'atmosphere-sky-view');
    specs.push(
      ['atmosphereTransmittance', ATMOSPHERE_TRANSMITTANCE_LUT_WGSL],
      ['atmosphereSkyView', ATMOSPHERE_SKY_VIEW_LUT_WGSL],
    );
  }
  if (preset.atmosphere.froxelFog) {
    activePasses.push('froxel-volumetric-fog');
    specs.push(['froxelFog', FROXEL_SCATTER_MARCH_WGSL]);
  }
  activePasses.push('visual-composite');
  specs.push(['visualComposite', VISUAL_QUALITY_COMPOSITE_WGSL]);
  if (preset.taa.enabled) {
    activePasses.push('taa-resolve', 'rcas-sharpen');
    specs.push(['taaResolve', TAA_RESOLVE_WGSL], ['rcasSharpen', RCAS_SHARPEN_WGSL]);
  }

  // Texture ingress (1x & 4x MSAA depth), camera-motion velocity, and depth-derived normal helpers
  const internalSpecs = [
    ['textureIngress', TEXTURE_INGRESS_WGSL],
    ['textureIngressMsaaDepth', TEXTURE_INGRESS_MSAA_DEPTH_WGSL],
    ['mrtComposite', VISUAL_QUALITY_MRT_COMPOSITE_WGSL],
    ...(preset.ssr.enabled ? [['depthNormals', DEPTH_TO_NORMAL_ROUGHNESS_WGSL]] : []),
    ...(preset.taa.enabled ? [['cameraVelocity', CAMERA_VELOCITY_WGSL], ['motionMergeBuf', MOTION_MERGE_BUF_WGSL]] : []),
  ];

  const [compiled, internalCompiled] = await Promise.all([
    Promise.all(
      specs.map(async ([key, code]) => {
        const module = device.createShaderModule({label: `f3d-visual-${key}`, code});
        const pipeline = await device.createComputePipelineAsync({
          label: `f3d-visual-${key}`,
          layout: 'auto',
          compute: {module, entryPoint: 'main'},
        });
        return [key, pipeline];
      }),
    ),
    Promise.all(
      internalSpecs.map(async ([key, code]) => {
        const module = device.createShaderModule({label: `f3d-visual-${key}`, code});
        const pipeline = await device.createComputePipelineAsync({
          label: `f3d-visual-${key}`,
          layout: 'auto',
          compute: {module, entryPoint: 'main'},
        });
        return [key, pipeline];
      }),
    ),
  ]);

  const pipelines = Object.freeze(Object.fromEntries(compiled));
  const internalPipelines = Object.fromEntries(internalCompiled);
  const blitPipelinesByFormat = new Map();
  let blitModule = null;

  async function ensureBlitPipelineAsync(format) {
    if (blitPipelinesByFormat.has(format)) return blitPipelinesByFormat.get(format);
    if (!blitModule) {
      blitModule = device.createShaderModule({
        label: 'f3d-visual-buffer-to-texture',
        code: BUFFER_TO_TEXTURE_BLIT_WGSL,
      });
    }
    const rp = await device.createRenderPipelineAsync({
      label: `f3d-visual-blit-${format}`,
      layout: 'auto',
      vertex: {module: blitModule, entryPoint: 'vs_main'},
      fragment: {module: blitModule, entryPoint: 'fs_main', targets: [{format}]},
      primitive: {topology: 'triangle-list'},
    });
    blitPipelinesByFormat.set(format, rp);
    return rp;
  }

  function getOrCreateBlitPipelineSync(format) {
    if (blitPipelinesByFormat.has(format)) return blitPipelinesByFormat.get(format);
    if (typeof device.createRenderPipeline !== 'function') {
      throw new Error(
        `F3D_VISUAL_PIPELINE_FORMAT: blit pipeline for format "${format}" was not precompiled; pass outputFormat="${format}" to createGpuVisualQualityPipeline`,
      );
    }
    if (!blitModule) {
      blitModule = device.createShaderModule({
        label: 'f3d-visual-buffer-to-texture',
        code: BUFFER_TO_TEXTURE_BLIT_WGSL,
      });
    }
    const rp = device.createRenderPipeline({
      label: `f3d-visual-blit-${format}`,
      layout: 'auto',
      vertex: {module: blitModule, entryPoint: 'vs_main'},
      fragment: {module: blitModule, entryPoint: 'fs_main', targets: [{format}]},
      primitive: {topology: 'triangle-list'},
    });
    blitPipelinesByFormat.set(format, rp);
    return rp;
  }

  if (typeof device.createRenderPipelineAsync === 'function' && outputFormat) {
    await ensureBlitPipelineAsync(outputFormat);
  }

  let disposed = false;
  let framesExecuted = 0;
  let totalPassesDispatched = 0;
  let historyFlip = 0;
  let res = null; // lazily allocated GPU buffers sized to (width, height)
  let fallbackDepthTex = null;
  const retiredBuffers = new Set();

  function releaseBuffers() {
    if (res) {
      for (const b of res.ownedBuffers) {
        b.destroy?.();
      }
      res = null;
    }
    for (const b of retiredBuffers) {
      retiredBuffers.delete(b);
      try {
        b.destroy?.();
      } catch {}
    }
    if (fallbackDepthTex) {
      fallbackDepthTex.destroy?.();
      fallbackDepthTex = null;
    }
  }

  device.lost?.then?.(
    () => {
      if (!disposed) {
        disposed = true;
        releaseBuffers();
      }
    },
    () => {},
  );

  function ensureResources(width, height, needTextureIngress = false) {
    if (
      res &&
      res.width === width &&
      res.height === height &&
      (!needTextureIngress || res.hasTextureIngress)
    ) {
      return {r: res, didResize: false};
    }

    const pixels = width * height;
    const maxBinding = Math.min(
      device.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024,
      device.limits?.maxBufferSize ?? 256 * 1024 * 1024,
    );
    const maxPixelBufBytes = align16(pixels * 16);
    if (maxPixelBufBytes > maxBinding) {
      throw new RangeError(
        `F3D_VISUAL_PIPELINE_LIMIT: ${width}x${height} requires ${maxPixelBufBytes}B per RGBA buffer (device limit ${maxBinding}B)`,
      );
    }

    const STORAGE_RW = GPU_BUF_STORAGE | GPU_BUF_COPY_SRC | GPU_BUF_COPY_DST;
    const UNIFORM = GPU_BUF_UNIFORM | GPU_BUF_COPY_DST;
    const ownedBuffers = [];
    let bufferBytesAllocated = 0;
    const mk = (label, size, usage) => {
      const aligned = align16(size);
      const buf = device.createBuffer({label, size: aligned, usage});
      ownedBuffers.push(buf);
      bufferBytesAllocated += aligned;
      return buf;
    };

    const hw = Math.max(width >> 1, 1);
    const hh = Math.max(height >> 1, 1);
    const froxelX = 16;
    const froxelY = 9;
    const froxelZ = 32;
    const transW = 64;
    const transH = 32;
    const skyW = 64;
    const skyH = 32;

    const hasAo = Boolean(pipelines.xegtaoMain);
    const hasContact = Boolean(pipelines.contactShadows);
    const hasSsr = Boolean(pipelines.hizSsr);
    const hasAtmo = Boolean(pipelines.atmosphereTransmittance);
    const hasFog = Boolean(pipelines.froxelFog);
    const hasTaa = Boolean(pipelines.taaResolve);
    const allocIngress = needTextureIngress || Boolean(res?.hasTextureIngress);

    let nextRes;
    try {
      const uIngress = mk('f3d-vis-u-ingress', 16, UNIFORM);
      const uDepthNormals = mk('f3d-vis-u-depth-normals', 32, UNIFORM);
      const uBlit = mk('f3d-vis-u-blit', 16, UNIFORM);
      const uXegtao = mk('f3d-vis-u-xegtao', XEGTAO_UNIFORM_BYTES, UNIFORM);
      const uDownsample = mk('f3d-vis-u-hiz-down', 16, UNIFORM);
      const uSsr = mk('f3d-vis-u-ssr', SSR_UNIFORM_BYTES, UNIFORM);
      const uAtmo = mk('f3d-vis-u-atmo', ATMOSPHERE_UNIFORM_BYTES, UNIFORM);
      const uFroxel = mk('f3d-vis-u-froxel', FROXEL_UNIFORM_BYTES, UNIFORM);
      const uComposite = mk('f3d-vis-u-composite', VISUAL_COMPOSITE_UNIFORM_BYTES, UNIFORM);
      const uCamVel = mk('f3d-vis-u-cam-vel', CAMERA_VELOCITY_UNIFORM_BYTES, UNIFORM);
      const uMotionMerge = mk('f3d-vis-u-motion-merge', MOTION_MERGE_UNIFORM_BYTES, UNIFORM);
      const uTaa = mk('f3d-vis-u-taa', TAA_UNIFORM_BYTES, UNIFORM);
      const uRcas = mk('f3d-vis-u-rcas', RCAS_UNIFORM_BYTES, UNIFORM);
      const dummyVec4 = mk('f3d-vis-dummy-vec4', 16, STORAGE_RW);

      const ingressColor = mk('f3d-vis-ingress-color', allocIngress ? pixels * 16 : 16, STORAGE_RW);
      const ingressDepth = mk('f3d-vis-ingress-depth', allocIngress ? pixels * 4 : 16, STORAGE_RW);
      const linearDepth = mk('f3d-vis-linear-depth', needsLinearDepth ? pixels * 4 : 16, STORAGE_RW);
      const aoRaw = mk('f3d-vis-ao-raw', hasAo ? pixels * 16 : 16, STORAGE_RW);
      const aoDenoised = mk('f3d-vis-ao-denoised', hasAo ? pixels * 16 : 16, STORAGE_RW);
      const contactShadow = mk('f3d-vis-contact-shadow', hasContact ? pixels * 4 : 16, STORAGE_RW);
      const hizMinDepth = mk('f3d-vis-hiz-min-depth', hasSsr ? hw * hh * 4 : 16, STORAGE_RW);
      const ssrOut = mk('f3d-vis-ssr-out', hasSsr ? pixels * 16 : 16, STORAGE_RW);
      const transLut = mk('f3d-vis-trans-lut', hasAtmo ? transW * transH * 16 : 16, STORAGE_RW);
      const skyLut = mk('f3d-vis-sky-lut', hasAtmo ? skyW * skyH * 16 : 16, STORAGE_RW);
      const froxelVol = mk(
        'f3d-vis-froxel-vol',
        hasFog ? froxelX * froxelY * froxelZ * 16 : 16,
        STORAGE_RW,
      );
      const compositedHdr = mk('f3d-vis-composited-hdr', pixels * 16, STORAGE_RW);
      const taaHistory = [
        mk('f3d-vis-taa-hist-0', hasTaa ? pixels * 16 : 16, STORAGE_RW),
        mk('f3d-vis-taa-hist-1', hasTaa ? pixels * 16 : 16, STORAGE_RW),
      ];
      const rcasOut = mk('f3d-vis-rcas-out', hasTaa ? pixels * 16 : 16, STORAGE_RW);
      const zeroVelocity = mk('f3d-vis-zero-vel', hasTaa ? pixels * 8 : 16, STORAGE_RW);
      const cameraVelocity = mk('f3d-vis-cam-vel', hasTaa ? pixels * 8 : 16, STORAGE_RW);
      const mergedVelocity = mk('f3d-vis-merged-vel', hasTaa ? pixels * 8 : 16, STORAGE_RW);
      const defaultNormalRough = mk('f3d-vis-def-nr', hasSsr ? pixels * 16 : 16, STORAGE_RW);

      nextRes = {
        width,
        height,
        hw,
        hh,
        froxelX,
        froxelY,
        froxelZ,
        transW,
        transH,
        skyW,
        skyH,
        hasTextureIngress: allocIngress,
        ownedBuffers,
        bufferBytesAllocated,
        uIngress,
        uDepthNormals,
        uBlit,
        uXegtao,
        uDownsample,
        uSsr,
        uAtmo,
        uFroxel,
        uComposite,
        uCamVel,
        uMotionMerge,
        uTaa,
        uRcas,
        dummyVec4,
        ingressColor,
        ingressDepth,
        linearDepth,
        aoRaw,
        aoDenoised,
        contactShadow,
        hizMinDepth,
        ssrOut,
        transLut,
        skyLut,
        froxelVol,
        compositedHdr,
        taaHistory,
        rcasOut,
        zeroVelocity,
        cameraVelocity,
        mergedVelocity,
        defaultNormalRough,
        transLutReady: false,
        lastSkySunDir: null,
      };
    } catch (err) {
      // Atomic resize guarantee: destroy partial candidate buffers, leaving prior `res` intact!
      for (const b of ownedBuffers) b.destroy?.();
      throw err;
    }

    const prevBuffers = res?.ownedBuffers ?? [];
    res = nextRes;
    if (prevBuffers.length) {
      if (typeof device.queue?.onSubmittedWorkDone === 'function') {
        for (const b of prevBuffers) retiredBuffers.add(b);
        device.queue
          .onSubmittedWorkDone()
          .finally(() => {
            for (const b of prevBuffers) {
              if (retiredBuffers.delete(b)) {
                try {
                  b.destroy?.();
                } catch {}
              }
            }
          })
          .catch(() => {});
      } else {
        for (const b of prevBuffers) b.destroy?.();
      }
    }
    // Any reallocation creates fresh zeroed TAA history buffers -> always reset history.
    historyFlip = 0;
    return {r: res, didResize: true};
  }

  function estimateBufferBytes(width, height, needTextureIngress = true) {
    if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1) {
      return 0;
    }
    const pixels = width * height;
    const hw = Math.max(width >> 1, 1);
    const hh = Math.max(height >> 1, 1);
    const hasAo = Boolean(pipelines.xegtaoMain);
    const hasContact = Boolean(pipelines.contactShadows);
    const hasSsr = Boolean(pipelines.hizSsr);
    const hasAtmo = Boolean(pipelines.atmosphereTransmittance);
    const hasFog = Boolean(pipelines.froxelFog);
    const hasTaa = Boolean(pipelines.taaResolve);
    const allocIngress = needTextureIngress || Boolean(res?.hasTextureIngress);
    return (
      align16(16) +
      align16(32) +
      align16(16) +
      align16(XEGTAO_UNIFORM_BYTES) +
      align16(16) +
      align16(SSR_UNIFORM_BYTES) +
      align16(ATMOSPHERE_UNIFORM_BYTES) +
      align16(FROXEL_UNIFORM_BYTES) +
      align16(VISUAL_COMPOSITE_UNIFORM_BYTES) +
      align16(CAMERA_VELOCITY_UNIFORM_BYTES) +
      align16(MOTION_MERGE_UNIFORM_BYTES) +
      align16(TAA_UNIFORM_BYTES) +
      align16(RCAS_UNIFORM_BYTES) +
      align16(16) +
      align16(allocIngress ? pixels * 16 : 16) +
      align16(allocIngress ? pixels * 4 : 16) +
      align16(needsLinearDepth ? pixels * 4 : 16) +
      align16(hasAo ? pixels * 16 : 16) +
      align16(hasAo ? pixels * 16 : 16) +
      align16(hasContact ? pixels * 4 : 16) +
      align16(hasSsr ? hw * hh * 4 : 16) +
      align16(hasSsr ? pixels * 16 : 16) +
      align16(hasAtmo ? 64 * 32 * 16 : 16) +
      align16(hasAtmo ? 64 * 32 * 16 : 16) +
      align16(hasFog ? 16 * 9 * 32 * 16 : 16) +
      align16(pixels * 16) +
      align16(hasTaa ? pixels * 16 : 16) * 3 +
      align16(hasTaa ? pixels * 8 : 16) * 3 +
      align16(hasSsr ? pixels * 16 : 16)
    );
  }

  function dispatchPass(encoder, pipeline, entries, wgX, wgY = 1, wgZ = 1) {
    const bg = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries,
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(wgX, wgY, wgZ);
    pass.end();
  }

  function executeCore(commandEncoder, r, didResize, inputs) {
    const {
      width,
      height,
      colorBuffer,
      rawDepthBuffer,
      hasDepth = true,
      normalRoughnessBuffer = null,
      gbufAlbedoFlagsBuffer = null,
      gbufNormalMaterialBuffer = null,
      gbufOctahedralNormals = false,
      ssgiBounceBuffer = null,
      synthesizeDepthNormals = false,
      defaultRoughness = 0.25,
      velocityBuffer = null,
      objectVelocityBuffer = null,
      prevClipFromCurView = null,
      hizMinDepthBuffer = null,
      frameIndex = framesExecuted,
      resetHistory = framesExecuted === 0,
      fovYRadians = Math.PI / 3,
      near = 0.1,
      far = 100.0,
      orthographic = false,
      orthoHalfWidth = 1.0,
      orthoHalfHeight = 1.0,
      projScaleX = null,
      projScaleY = null,
      projOffsetX = 0.0,
      projOffsetY = 0.0,
      reversedZ = false,
      sunDirection = [0.0, 0.55, -0.835],
      lightViewDir = [0.4, 0.8, 0.45],
      camRight = [1, 0, 0],
      camUp = [0, 1, 0],
      camFwd = [0, 0, -1],
      enableSkyBackdrop = false,
      skyIntensity = 1.0,
      aoStrength = 0.65,
      contactStrength = 0.55,
      ssrStrength = 0.55,
      fogStrength = 0.7,
      fogNear = 0.5,
      fogFar = 120.0,
      fogDensity = 0.025,
      sharpness = preset.taa.rcasSharpness ?? 0.25,
    } = inputs;

    const wgX = ceilDiv(width, 8);
    const wgY = ceilDiv(height, 8);
    const compTanY = orthographic
      ? orthoHalfHeight
      : Number.isFinite(projScaleY) && projScaleY > 0
        ? projScaleY
        : Math.tan(fovYRadians * 0.5);
    const compTanX = orthographic
      ? orthoHalfWidth
      : Number.isFinite(projScaleX) && projScaleX > 0
        ? projScaleX
        : compTanY * (width / height);
    let passesThisFrame = 0;

    // 1. Linear depth prefilter + XeGTAO + Contact Shadows (requires valid scene depth)
    if (hasDepth && pipelines.xegtaoDepth) {
      device.queue.writeBuffer(
        r.uXegtao,
        0,
        packXeGtaoUniforms({
          width,
          height,
          fovYRadians,
          near,
          far,
          reversedZ,
          orthographic,
          orthoHalfWidth,
          orthoHalfHeight,
          tanHalfFovX: orthographic ? null : compTanX,
          tanHalfFovY: orthographic ? null : compTanY,
          frameIndex,
          lightViewDir,
        }),
      );
      dispatchPass(
        commandEncoder,
        pipelines.xegtaoDepth,
        [
          {binding: 0, resource: {buffer: r.uXegtao}},
          {binding: 1, resource: {buffer: rawDepthBuffer}},
          {binding: 2, resource: {buffer: r.linearDepth}},
        ],
        wgX,
        wgY,
      );
      passesThisFrame += 1;
    }
    if (hasDepth && pipelines.xegtaoMain && pipelines.xegtaoDenoise) {
      dispatchPass(
        commandEncoder,
        pipelines.xegtaoMain,
        [
          {binding: 0, resource: {buffer: r.uXegtao}},
          {binding: 1, resource: {buffer: r.linearDepth}},
          {binding: 2, resource: {buffer: r.aoRaw}},
        ],
        wgX,
        wgY,
      );
      dispatchPass(
        commandEncoder,
        pipelines.xegtaoDenoise,
        [
          {binding: 0, resource: {buffer: r.uXegtao}},
          {binding: 1, resource: {buffer: r.linearDepth}},
          {binding: 2, resource: {buffer: r.aoRaw}},
          {binding: 3, resource: {buffer: r.aoDenoised}},
        ],
        wgX,
        wgY,
      );
      passesThisFrame += 2;
    }
    if (hasDepth && pipelines.contactShadows) {
      dispatchPass(
        commandEncoder,
        pipelines.contactShadows,
        [
          {binding: 0, resource: {buffer: r.uXegtao}},
          {binding: 1, resource: {buffer: r.linearDepth}},
          {binding: 2, resource: {buffer: r.contactShadow}},
        ],
        wgX,
        wgY,
      );
      passesThisFrame += 1;
    }

    // 2. Studio / Cinematic Hi-Z SSR (with automatic depth-normal synthesis when no G-buffer supplied)
    if (hasDepth && pipelines.hizSsr) {
      const tanHalfFovY = compTanY;
      const tanHalfFovX = compTanX;
      let activeNormals = normalRoughnessBuffer ?? r.defaultNormalRough;
      if (!normalRoughnessBuffer && synthesizeDepthNormals && internalPipelines.depthNormals) {
        const dnBuf = new ArrayBuffer(32);
        const u32 = new Uint32Array(dnBuf);
        const f32 = new Float32Array(dnBuf);
        u32[0] = width >>> 0;
        u32[1] = height >>> 0;
        f32[2] = tanHalfFovX;
        f32[3] = tanHalfFovY;
        f32[4] = defaultRoughness;
        f32[5] = far;
        u32[6] = orthographic ? 1 : 0;
        u32[7] = 0;
        device.queue.writeBuffer(r.uDepthNormals, 0, dnBuf);
        dispatchPass(
          commandEncoder,
          internalPipelines.depthNormals,
          [
            {binding: 0, resource: {buffer: r.uDepthNormals}},
            {binding: 1, resource: {buffer: r.linearDepth}},
            {binding: 2, resource: {buffer: r.defaultNormalRough}},
          ],
          wgX,
          wgY,
        );
        passesThisFrame += 1;
      }

      const activeHiz = hizMinDepthBuffer ?? r.hizMinDepth;
      if (!hizMinDepthBuffer && pipelines.hizDepthDownsample) {
        device.queue.writeBuffer(
          r.uDownsample,
          0,
          new Uint32Array([width, height, r.hw, r.hh]),
        );
        dispatchPass(
          commandEncoder,
          pipelines.hizDepthDownsample,
          [
            {binding: 0, resource: {buffer: r.uDownsample}},
            {binding: 1, resource: {buffer: r.linearDepth}},
            {binding: 2, resource: {buffer: r.hizMinDepth}},
          ],
          ceilDiv(r.hw, 8),
          ceilDiv(r.hh, 8),
        );
        passesThisFrame += 1;
      }
      device.queue.writeBuffer(
        r.uSsr,
        0,
        packSsrUniforms({
          width,
          height,
          tanHalfFovX,
          tanHalfFovY,
          near,
          far,
          frameIndex,
          orthographic,
          maxSteps: preset.ssr.maxSteps ?? 48,
          maxRoughness: preset.ssr.maxRoughness ?? 0.65,
        }),
      );
      dispatchPass(
        commandEncoder,
        pipelines.hizSsr,
        [
          {binding: 0, resource: {buffer: r.uSsr}},
          {binding: 1, resource: {buffer: colorBuffer}},
          {binding: 2, resource: {buffer: r.linearDepth}},
          {binding: 3, resource: {buffer: activeHiz}},
          {binding: 4, resource: {buffer: activeNormals}},
          {binding: 5, resource: {buffer: r.ssrOut}},
        ],
        wgX,
        wgY,
      );
      passesThisFrame += 1;
    }

    // 3. Cinematic Hillaire Sky Atmosphere LUTs (dirty-cached: Transmittance runs 1x, Sky-View only when sun moves) + 3D Froxel Fog
    if (pipelines.atmosphereTransmittance && pipelines.atmosphereSkyView) {
      const sLen = Math.hypot(sunDirection[0], sunDirection[1], sunDirection[2]) || 1.0;
      const sx = sunDirection[0] / sLen;
      const sy = sunDirection[1] / sLen;
      const sz = sunDirection[2] / sLen;
      const needTrans = !r.transLutReady;
      const prevSun = r.lastSkySunDir;
      const needSky =
        needTrans ||
        !prevSun ||
        Math.abs(prevSun[0] - sx) > 1e-5 ||
        Math.abs(prevSun[1] - sy) > 1e-5 ||
        Math.abs(prevSun[2] - sz) > 1e-5;
      if (needTrans || needSky) {
        device.queue.writeBuffer(
          r.uAtmo,
          0,
          packAtmosphereUniforms({
            transWidth: r.transW,
            transHeight: r.transH,
            skyWidth: r.skyW,
            skyHeight: r.skyH,
            sunDirection: [sx, sy, sz],
          }),
        );
      }
      if (needTrans) {
        dispatchPass(
          commandEncoder,
          pipelines.atmosphereTransmittance,
          [
            {binding: 0, resource: {buffer: r.uAtmo}},
            {binding: 1, resource: {buffer: r.transLut}},
          ],
          ceilDiv(r.transW, 8),
          ceilDiv(r.transH, 8),
        );
        r.transLutReady = true;
        passesThisFrame += 1;
      }
      if (needSky) {
        dispatchPass(
          commandEncoder,
          pipelines.atmosphereSkyView,
          [
            {binding: 0, resource: {buffer: r.uAtmo}},
            {binding: 1, resource: {buffer: r.transLut}},
            {binding: 2, resource: {buffer: r.skyLut}},
          ],
          ceilDiv(r.skyW, 8),
          ceilDiv(r.skyH, 8),
        );
        r.lastSkySunDir = [sx, sy, sz];
        passesThisFrame += 1;
      }
    }
    if (hasDepth && pipelines.froxelFog) {
      device.queue.writeBuffer(
        r.uFroxel,
        0,
        packFroxelUniforms({
          gridX: r.froxelX,
          gridY: r.froxelY,
          gridZ: r.froxelZ,
          near: fogNear,
          far: fogFar,
          baseDensity: fogDensity,
          // FROXEL_SCATTER_MARCH_WGSL evaluates Henyey-Greenstein phase in view space
          sunDirection: lightViewDir,
        }),
      );
      dispatchPass(
        commandEncoder,
        pipelines.froxelFog,
        [
          {binding: 0, resource: {buffer: r.uFroxel}},
          {binding: 1, resource: {buffer: r.froxelVol}},
        ],
        ceilDiv(r.froxelX, 8),
        ceilDiv(r.froxelY, 8),
      );
      passesThisFrame += 1;
    }

    // 4. Unified HDR Visual Composite (MRT-aware 8-buffer path when G-buffer supplied, else standard 8-buffer forward path)
    const hasMrtMaterial = Boolean(gbufAlbedoFlagsBuffer);
    const hasSsgiBounce = Boolean(ssgiBounceBuffer);
    const compNormalMaterial = gbufNormalMaterialBuffer ?? normalRoughnessBuffer ?? r.defaultNormalRough;
    device.queue.writeBuffer(
      r.uComposite,
      0,
      packVisualCompositeUniforms({
        width,
        height,
        enableAo: hasDepth && Boolean(pipelines.xegtaoDenoise),
        enableContactShadows: hasDepth && Boolean(pipelines.contactShadows),
        enableSsr: hasDepth && Boolean(pipelines.hizSsr),
        enableFroxelFog: hasDepth && Boolean(pipelines.froxelFog),
        enableSkyBackdrop: Boolean(enableSkyBackdrop) && hasDepth && Boolean(pipelines.atmosphereSkyView),
        enableMrtMaterial: hasMrtMaterial,
        enableSsgiBounce: hasSsgiBounce,
        octahedralNormals: Boolean(gbufOctahedralNormals),
        froxelX: r.froxelX,
        froxelY: r.froxelY,
        froxelZ: r.froxelZ,
        skyWidth: r.skyW,
        skyHeight: r.skyH,
        aoStrength,
        contactStrength,
        ssrStrength,
        fogStrength,
        fogNear,
        fogFar,
        farPlane: far,
        skyIntensity,
        tanHalfFovX: compTanX,
        tanHalfFovY: compTanY,
        orthographic,
        camRight,
        camUp,
        camFwd,
      }),
    );
    if (hasMrtMaterial && internalPipelines.mrtComposite) {
      dispatchPass(
        commandEncoder,
        internalPipelines.mrtComposite,
        [
          {binding: 0, resource: {buffer: r.uComposite}},
          {binding: 1, resource: {buffer: colorBuffer}},
          {binding: 2, resource: {buffer: r.linearDepth}},
          {binding: 3, resource: {buffer: ssgiBounceBuffer ?? r.aoDenoised}},
          {binding: 4, resource: {buffer: r.contactShadow}},
          {binding: 5, resource: {buffer: r.ssrOut}},
          {binding: 6, resource: {buffer: gbufAlbedoFlagsBuffer}},
          {binding: 7, resource: {buffer: compNormalMaterial}},
          {binding: 8, resource: {buffer: r.compositedHdr}},
        ],
        wgX,
        wgY,
      );
    } else {
      dispatchPass(
        commandEncoder,
        pipelines.visualComposite,
        [
          {binding: 0, resource: {buffer: r.uComposite}},
          {binding: 1, resource: {buffer: colorBuffer}},
          {binding: 2, resource: {buffer: r.linearDepth}},
          {binding: 3, resource: {buffer: ssgiBounceBuffer ?? r.aoDenoised}},
          {binding: 4, resource: {buffer: r.contactShadow}},
          {binding: 5, resource: {buffer: r.ssrOut}},
          {binding: 6, resource: {buffer: r.froxelVol}},
          {binding: 7, resource: {buffer: r.compositedHdr}},
          {binding: 8, resource: {buffer: r.skyLut}},
        ],
        wgX,
        wgY,
      );
    }
    passesThisFrame += 1;

    // 5. Optional Camera-Motion + Per-Object Motion Merge + Compute TAA + FidelityFX RCAS Sharpening
    let outputBuffer = r.compositedHdr;
    let activeVelocityBuffer = velocityBuffer ?? null;
    if (pipelines.taaResolve && pipelines.rcasSharpen) {
      const effectiveReset = Boolean(resetHistory) || didResize;
      let velBuf = velocityBuffer ?? r.zeroVelocity;
      if (
        !velocityBuffer &&
        !effectiveReset &&
        hasDepth &&
        prevClipFromCurView &&
        prevClipFromCurView.length >= 16 &&
        internalPipelines.cameraVelocity
      ) {
        device.queue.writeBuffer(
          r.uCamVel,
          0,
          packCameraVelocityUniforms({
            width,
            height,
            tanHalfFovX: Number.isFinite(projScaleX) ? projScaleX : compTanX,
            tanHalfFovY: Number.isFinite(projScaleY) ? projScaleY : compTanY,
            projOffsetX,
            projOffsetY,
            farPlane: far,
            orthographic,
            prevClipFromCurView,
          }),
        );
        dispatchPass(
          commandEncoder,
          internalPipelines.cameraVelocity,
          [
            {binding: 0, resource: {buffer: r.uCamVel}},
            {binding: 1, resource: {buffer: r.linearDepth}},
            {binding: 2, resource: {buffer: r.cameraVelocity}},
          ],
          wgX,
          wgY,
        );
        velBuf = r.cameraVelocity;
        activeVelocityBuffer = r.cameraVelocity;
        passesThisFrame += 1;
      }
      if (!velocityBuffer && !effectiveReset && objectVelocityBuffer && internalPipelines.motionMergeBuf) {
        device.queue.writeBuffer(
          r.uMotionMerge,
          0,
          packMotionMergeUniforms({width, height, hasObjectMotion: true}),
        );
        dispatchPass(
          commandEncoder,
          internalPipelines.motionMergeBuf,
          [
            {binding: 0, resource: {buffer: r.uMotionMerge}},
            {binding: 1, resource: {buffer: objectVelocityBuffer}},
            {binding: 2, resource: {buffer: velBuf}},
            {binding: 3, resource: {buffer: r.mergedVelocity}},
          ],
          wgX,
          wgY,
        );
        velBuf = r.mergedVelocity;
        activeVelocityBuffer = r.mergedVelocity;
        passesThisFrame += 1;
      }
      const readHist = r.taaHistory[historyFlip & 1];
      const writeHist = r.taaHistory[(historyFlip + 1) & 1];
      device.queue.writeBuffer(
        r.uTaa,
        0,
        packTaaUniforms({
          width,
          height,
          frameIndex,
          resetHistory: effectiveReset,
        }),
      );
      dispatchPass(
        commandEncoder,
        pipelines.taaResolve,
        [
          {binding: 0, resource: {buffer: r.uTaa}},
          {binding: 1, resource: {buffer: r.compositedHdr}},
          {binding: 2, resource: {buffer: readHist}},
          {binding: 3, resource: {buffer: velBuf}},
          {binding: 4, resource: {buffer: writeHist}},
        ],
        wgX,
        wgY,
      );
      device.queue.writeBuffer(
        r.uRcas,
        0,
        packRcasUniforms({width, height, sharpness}),
      );
      dispatchPass(
        commandEncoder,
        pipelines.rcasSharpen,
        [
          {binding: 0, resource: {buffer: r.uRcas}},
          {binding: 1, resource: {buffer: writeHist}},
          {binding: 2, resource: {buffer: r.rcasOut}},
        ],
        wgX,
        wgY,
      );
      historyFlip ^= 1;
      outputBuffer = r.rcasOut;
      passesThisFrame += 2;
    }

    framesExecuted += 1;
    totalPassesDispatched += passesThisFrame;
    return {
      outputBuffer,
      aoBuffer: pipelines.xegtaoDenoise ? r.aoDenoised : null,
      contactShadowBuffer: pipelines.contactShadows ? r.contactShadow : null,
      ssrBuffer: pipelines.hizSsr ? r.ssrOut : null,
      skyViewBuffer: pipelines.atmosphereSkyView ? r.skyLut : null,
      froxelBuffer: pipelines.froxelFog ? r.froxelVol : null,
      velocityBuffer: activeVelocityBuffer,
      jitterPx: preset.taa.enabled ? haltonJitterPx(frameIndex >>> 0, 16) : [0, 0],
      passesDispatched: passesThisFrame,
    };
  }

  return Object.freeze({
    preset,
    provenance,
    isParity: false,
    allowParityBenchmarkClaim: false,
    activePasses: Object.freeze(activePasses),
    pipelines,
    jitterForFrame(frameIndex) {
      if (disposed || !preset.taa.enabled) return [0, 0];
      return haltonJitterPx(frameIndex >>> 0, 16);
    },

    /**
     * Direct `GPUBuffer` compute execution path.
     * Assumes one `device.queue.submit()` per call.
     */
    executeFrame(commandEncoder, frameInputs) {
      if (disposed) {
        throw new Error('F3D_VISUAL_PIPELINE_DISPOSED: cannot execute on disposed visual pipeline');
      }
      const inputs = frameInputs ?? {};
      const {width, height, colorBuffer, rawDepthBuffer} = inputs;
      if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1) {
        throw new RangeError('F3D_VISUAL_PIPELINE_EXTENT: width and height must be positive integers');
      }
      if (!colorBuffer || !rawDepthBuffer) {
        throw new TypeError('F3D_VISUAL_PIPELINE_INPUTS: colorBuffer and rawDepthBuffer GPUBuffers are required');
      }
      const {r, didResize} = ensureResources(width, height, false);
      return executeCore(commandEncoder, r, didResize, inputs);
    },

    /**
     * Zero-CPU-readback `GPUTexture`-to-`GPUTexture` execution path connecting
     * WebGPU scene attachments (`colorTexture` + optional `depthTexture`) straight
     * through the Studio/Cinematic compute chain and blitting into `targetTexture`
     * (ready for `animation_bloom` -> `animation_output` AgX + blue-noise dither).
     */
    executeTextureFrame(commandEncoder, frameInputs) {
      if (disposed) {
        throw new Error('F3D_VISUAL_PIPELINE_DISPOSED: cannot execute on disposed visual pipeline');
      }
      const inputs = frameInputs ?? {};
      const {colorTexture, depthTexture = null, targetTexture} = inputs;
      if (!colorTexture || !targetTexture) {
        throw new TypeError('F3D_VISUAL_PIPELINE_TEXTURES: colorTexture and targetTexture GPUTextures are required');
      }
      const width = colorTexture.width;
      const height = colorTexture.height;
      if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1) {
        throw new RangeError('F3D_VISUAL_PIPELINE_EXTENT: texture dimensions must be positive integers');
      }
      if (targetTexture.width !== width || targetTexture.height !== height) {
        throw new RangeError('F3D_VISUAL_PIPELINE_EXTENT: targetTexture extent must match colorTexture');
      }
      if (depthTexture && (depthTexture.width !== width || depthTexture.height !== height)) {
        throw new RangeError('F3D_VISUAL_PIPELINE_EXTENT: depthTexture extent must match colorTexture');
      }
      if (
        Number.isInteger(colorTexture.usage) &&
        (colorTexture.usage & GPU_TEX_TEXTURE_BINDING) !== GPU_TEX_TEXTURE_BINDING
      ) {
        throw new TypeError('F3D_VISUAL_PIPELINE_TEXTURES: colorTexture must include TEXTURE_BINDING usage');
      }
      if (
        Number.isInteger(targetTexture.usage) &&
        (targetTexture.usage & GPU_TEX_RENDER_ATTACHMENT) !== GPU_TEX_RENDER_ATTACHMENT
      ) {
        throw new TypeError('F3D_VISUAL_PIPELINE_TEXTURES: targetTexture must include RENDER_ATTACHMENT usage');
      }
      if (
        depthTexture &&
        Number.isInteger(depthTexture.usage) &&
        (depthTexture.usage & GPU_TEX_TEXTURE_BINDING) !== GPU_TEX_TEXTURE_BINDING
      ) {
        throw new TypeError('F3D_VISUAL_PIPELINE_TEXTURES: depthTexture must include TEXTURE_BINDING usage');
      }

      if (Number.isInteger(colorTexture.sampleCount) && colorTexture.sampleCount > 1) {
        throw new TypeError('F3D_VISUAL_PIPELINE_TEXTURES: colorTexture must be single-sample (resolved)');
      }

      const {r, didResize} = ensureResources(width, height, true);
      const isMsaaDepth = Boolean(depthTexture && Number.isInteger(depthTexture.sampleCount) && depthTexture.sampleCount > 1);
      if (!depthTexture && !fallbackDepthTex) {
        fallbackDepthTex = device.createTexture({
          label: 'f3d-vis-fallback-depth-1x1',
          size: [1, 1, 1],
          format: 'depth32float',
          usage: GPU_TEX_TEXTURE_BINDING | GPU_TEX_RENDER_ATTACHMENT,
        });
      }
      const depthTex = depthTexture ?? fallbackDepthTex;
      const depthView = depthTex.createView({aspect: 'depth-only'});
      const colorView = colorTexture.createView();

      // Step 0: GPUTexture -> Storage Buffer ingress (supports both 1x and 4x MSAA depth)
      device.queue.writeBuffer(
        r.uIngress,
        0,
        new Uint32Array([
          width,
          height,
          isMsaaDepth ? depthTexture.sampleCount >>> 0 : depthTexture ? 1 : 0,
          inputs.reversedZ ? 1 : 0,
        ]),
      );
      dispatchPass(
        commandEncoder,
        isMsaaDepth ? internalPipelines.textureIngressMsaaDepth : internalPipelines.textureIngress,
        [
          {binding: 0, resource: {buffer: r.uIngress}},
          {binding: 1, resource: colorView},
          {binding: 2, resource: depthView},
          {binding: 3, resource: {buffer: r.ingressColor}},
          {binding: 4, resource: {buffer: r.ingressDepth}},
        ],
        ceilDiv(width, 8),
        ceilDiv(height, 8),
      );

      // Steps 1-5: Full Studio / Cinematic compute pipeline
      const coreOut = executeCore(commandEncoder, r, didResize, {
        ...inputs,
        width,
        height,
        colorBuffer: r.ingressColor,
        rawDepthBuffer: r.ingressDepth,
        hasDepth: Boolean(depthTexture),
        synthesizeDepthNormals: Boolean(depthTexture) && !inputs.normalRoughnessBuffer,
      });

      // Step 6: Fullscreen render-pass blit back into targetTexture
      const blitPipe = getOrCreateBlitPipelineSync(targetTexture.format || outputFormat);
      device.queue.writeBuffer(r.uBlit, 0, new Uint32Array([width, height, 0, 0]));
      const blitBg = device.createBindGroup({
        layout: blitPipe.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: r.uBlit}},
          {binding: 1, resource: {buffer: coreOut.outputBuffer}},
        ],
      });
      const rp = commandEncoder.beginRenderPass({
        colorAttachments: [
          {
            view: targetTexture.createView(),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: {r: 0, g: 0, b: 0, a: 1},
          },
        ],
      });
      rp.setPipeline(blitPipe);
      rp.setBindGroup(0, blitBg);
      rp.draw(3);
      rp.end();

      totalPassesDispatched += 2; // ingress + blit
      return {
        ...coreOut,
        outputTexture: targetTexture,
        passesDispatched: coreOut.passesDispatched + 2,
      };
    },

    estimateBufferBytes,

    getStats() {
      return Object.freeze({
        isParity: false,
        framesExecuted,
        passesDispatched: totalPassesDispatched,
        bufferBytesAllocated: res ? res.bufferBytesAllocated : 0,
      });
    },

    get disposed() {
      return disposed;
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      releaseBuffers();
    },
  });
}
