/**
 * Opt-in Compute XeGTAO (Ground-Truth Ambient Occlusion + Bent Normals) and
 * Screen-Space Contact Shadows for FrankenThreeD (`--visual-preset studio|cinematic`).
 *
 * Architecture:
 * 1. View-space linear depth reconstruction (supports perspective/ortho and standard/reversed-Z).
 * 2. Compute XeGTAO (`@workgroup_size(8, 8, 1)`): Jimenez / Intel GTAO horizon-angle
 *    cosine-weighted visibility integral + bent normal accumulation, outputting
 *    `vec4<f32>(bentNormal.xyz, visibility)`.
 * 3. Edge-preserving depth-aware bilateral spatial denoise (eliminates IGN noise
 *    while preserving silhouette boundaries).
 * 4. 6-tap screen-space contact shadow raymarch in view-space depth to eliminate
 *    shadow-map Peter-Panning on fine crevices and contact points.
 *
 * Honesty note: strictly opt-in under non-parity visual presets; never alters
 * `--visual-preset parity` or r186 parity benchmarks.
 */

import {createVisualBindings, createVisualUniformSlots} from './gpu_visual_bindings.mjs';
import {SVGF_ATROUS_WAVELET_WGSL, SVGF_TEMPORAL_MOMENTS_WGSL} from './gpu_svgf_motion_blur.mjs';

export const XEGTAO_VISUAL_PRESET_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  presets: Object.freeze(["studio", "cinematic"]),
});

export const XEGTAO_UNIFORM_BYTES = 80;
export const INDIRECT_ALBEDO_SHOULDER_KNEE = 0.80;
export const INDIRECT_ALBEDO_SHOULDER_CAP = 0.85;

/**
 * Pure bounce-only dielectric albedo shoulder (`F3D-VQ2.11`).
 *
 * Smooth C¹ luminance shoulder compressing dielectric (`metallic < 0.5`) diffuse
 * albedo strictly above `knee` (0.80) asymptotically toward `cap` (0.85) SOLELY
 * inside indirect bounce producers (SSGI radiance injection, Jimenez multi-bounce
 * AO, and Wave 5 probe capture albedo compaction).
 * Directly viewed surfaces, metals (`metallic >= 0.5`), brand colors,
 * `MeshBasicMaterial`, and emissives remain 100% untouched.
 */
export function applyBounceDielectricAlbedoShoulder(
  rgb,
  metallic = 0.0,
  knee = INDIRECT_ALBEDO_SHOULDER_KNEE,
  cap = INDIRECT_ALBEDO_SHOULDER_CAP,
) {
  const r = Math.max(0, Number.isFinite(rgb?.[0]) ? rgb[0] : 0);
  const g = Math.max(0, Number.isFinite(rgb?.[1]) ? rgb[1] : 0);
  const b = Math.max(0, Number.isFinite(rgb?.[2]) ? rgb[2] : 0);
  if (metallic >= 0.5 || !(cap > knee)) return [r, g, b];
  const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  if (y <= knee) return [r, g, b];
  const headroom = cap - knee;
  const excess = y - knee;
  const yOut = knee + headroom * (excess / (excess + headroom));
  const scale = yOut / Math.max(y, 1e-6);
  return [r * scale, g * scale, b * scale];
}

/**
 * WGSL helper implementing the exact C¹ bounce-only dielectric albedo shoulder
 * (`0.80` knee -> `0.85` asymptote) for SSGI bounce injection, Jimenez multi-bounce
 * AO, and future reflection/GI probe compaction.
 */
export const BOUNCE_DIELECTRIC_ALBEDO_SHOULDER_WGSL = /* wgsl */ `
fn f3d_bounce_dielectric_albedo(albedo: vec3<f32>, metalness: f32) -> vec3<f32> {
  if (metalness >= 0.5) { return albedo; }
  let c = max(albedo, vec3<f32>(0.0));
  let y = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  if (y <= 0.80) { return c; }
  let excess = y - 0.80;
  let y_out = 0.80 + 0.05 * (excess / (excess + 0.05));
  return c * (y_out / max(y, 1e-6));
}
`;

/**
 * Packs XeGTAO compute uniforms into an 80-byte (5 x vec4) Float32/Uint32 buffer.
 * Layout matches `struct XeGtaoParams` in `XEGTAO_MAIN_WGSL`.
 */
export function packXeGtaoUniforms({
  width,
  height,
  fovYRadians = Math.PI / 3,
  near = 0.1,
  far = 100.0,
  radius = 0.5,
  falloffRange = 0.615,
  slices = 3,
  stepsPerSlice = 3,
  finalValuePower = 1.5,
  reversedZ = false,
  orthographic = false,
  orthoHalfWidth = null,
  orthoHalfHeight = null,
  tanHalfFovX: explicitTanHalfFovX = null,
  tanHalfFovY: explicitTanHalfFovY = null,
  frameIndex = 0,
  lightViewDir = [0.4, 0.8, 0.45],
  contactShadowLength = 0.35,
  contactShadowThickness = 0.08,
} = {}) {
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1) {
    throw new RangeError("XeGTAO width and height must be positive integers");
  }
  const buf = new ArrayBuffer(XEGTAO_UNIFORM_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);

  const aspect = width / height;
  const tanHalfFovY = orthographic && Number.isFinite(orthoHalfHeight) && orthoHalfHeight > 0
    ? orthoHalfHeight
    : Number.isFinite(explicitTanHalfFovY) && explicitTanHalfFovY > 0
      ? explicitTanHalfFovY
      : Math.tan(fovYRadians * 0.5);
  const tanHalfFovX = orthographic && Number.isFinite(orthoHalfWidth) && orthoHalfWidth > 0
    ? orthoHalfWidth
    : Number.isFinite(explicitTanHalfFovX) && explicitTanHalfFovX > 0
      ? explicitTanHalfFovX
      : tanHalfFovY * aspect;
  const lx = lightViewDir[0] ?? 0.4;
  const ly = lightViewDir[1] ?? 0.8;
  const lz = lightViewDir[2] ?? 0.45;
  const lLen = Math.hypot(lx, ly, lz) || 1.0;

  // vec4 0: viewport / invViewport
  f32[0] = width;
  f32[1] = height;
  f32[2] = 1.0 / width;
  f32[3] = 1.0 / height;

  // vec4 1: projection reconstruction (tanHalfFovX, tanHalfFovY, near, far)
  f32[4] = tanHalfFovX;
  f32[5] = tanHalfFovY;
  f32[6] = near;
  f32[7] = far;

  // vec4 2: GTAO tuning (radius, falloffRange, finalValuePower, contactShadowLength)
  f32[8] = radius;
  f32[9] = falloffRange;
  f32[10] = finalValuePower;
  f32[11] = contactShadowLength;

  // vec4 3: integer config (slices, stepsPerSlice, flags, frameIndex)
  const flags = (reversedZ ? 1 : 0) | (orthographic ? 2 : 0);
  u32[12] = Math.max(1, Math.min(8, Math.trunc(slices)));
  u32[13] = Math.max(1, Math.min(8, Math.trunc(stepsPerSlice)));
  u32[14] = flags >>> 0;
  u32[15] = frameIndex >>> 0;

  // vec4 4: normalized light view direction + contactShadowThickness
  f32[16] = lx / lLen;
  f32[17] = ly / lLen;
  f32[18] = lz / lLen;
  f32[19] = contactShadowThickness;

  return buf;
}

const XEGTAO_SHARED_WGSL = /* wgsl */ `
struct XeGtaoParams {
  viewport: vec4<f32>,      // (w, h, 1/w, 1/h)
  proj: vec4<f32>,          // (tanHalfFovX, tanHalfFovY, near, far)
  tuning: vec4<f32>,        // (radius, falloffRange, finalPower, contactLength)
  config: vec4<u32>,        // (slices, stepsPerSlice, flags, frameIndex)
  light_dir: vec4<f32>,     // (viewSpaceLightDir.xyz, contactThickness)
}

const F3D_PI: f32 = 3.141592653589793;
const F3D_HALF_PI: f32 = 1.5707963267948966;

fn f3d_ign(p: vec2<f32>, frame: u32) -> f32 {
  let jitter = f32(frame & 63u) * 5.588238;
  return fract(52.9829189 * fract(dot(p + vec2<f32>(jitter, jitter * 0.713), vec2<f32>(0.06711056, 0.00583715))));
}

// Converts hardware clip depth d in [0, 1] into positive linear view-space depth (> 0).
fn f3d_linearize_depth(raw_depth: f32, params: XeGtaoParams) -> f32 {
  let reversed_z = (params.config.z & 1u) != 0u;
  let ortho = (params.config.z & 2u) != 0u;
  let near = params.proj.z;
  let far = params.proj.w;
  let d = select(raw_depth, 1.0 - raw_depth, reversed_z);
  if (ortho) {
    return mix(near, far, clamp(d, 0.0, 1.0));
  }
  // WebGPU [0, 1] perspective Z: d = (far / (far - near)) * (1 - near / z)
  let denom = max(far - d * (far - near), 1e-6);
  return (near * far) / denom;
}

// Reconstructs right-handed view-space position (camera looks down -Z).
fn f3d_view_pos_from_linear_z(pixel_xy: vec2<f32>, linear_z: f32, params: XeGtaoParams) -> vec3<f32> {
  let uv = (pixel_xy + vec2<f32>(0.5)) * params.viewport.zw;
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let ortho = (params.config.z & 2u) != 0u;
  let scale = select(linear_z, 1.0, ortho);
  return vec3<f32>(ndc.x * params.proj.x * scale, ndc.y * params.proj.y * scale, -linear_z);
}
`;

/**
 * Pass 1: Linearize depth buffer into positive view-space depth `array<f32>`
 * (or read directly from an already-linear depth buffer).
 */
export const XEGTAO_DEPTH_PREFILTER_WGSL = /* wgsl */ `
${XEGTAO_SHARED_WGSL}

@group(0) @binding(0) var<uniform> params: XeGtaoParams;
@group(0) @binding(1) var<storage, read> raw_depth_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> linear_depth_buf: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = u32(params.viewport.x);
  let h = u32(params.viewport.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let idx = gid.y * w + gid.x;
  linear_depth_buf[idx] = f3d_linearize_depth(raw_depth_buf[idx], params);
}
`;

/**
 * Pass 2: Compute XeGTAO — multi-slice cosine-weighted horizon integration
 * outputting `vec4<f32>(bentNormal.xyz, visibility)` per pixel.
 */
export const XEGTAO_MAIN_WGSL = /* wgsl */ `
${XEGTAO_SHARED_WGSL}

@group(0) @binding(0) var<uniform> params: XeGtaoParams;
@group(0) @binding(1) var<storage, read> linear_depth: array<f32>;
@group(0) @binding(2) var<storage, read_write> ao_bent_out: array<vec4<f32>>;

fn load_depth_clamped(coord: vec2<i32>, dims: vec2<i32>) -> f32 {
  let c = clamp(coord, vec2<i32>(0), dims - vec2<i32>(1));
  return linear_depth[u32(c.y) * u32(dims.x) + u32(c.x)];
}

fn reconstruct_normal(coord: vec2<i32>, dims: vec2<i32>, center_pos: vec3<f32>) -> vec3<f32> {
  let p_l = f3d_view_pos_from_linear_z(vec2<f32>(coord + vec2<i32>(-1, 0)), load_depth_clamped(coord + vec2<i32>(-1, 0), dims), params);
  let p_r = f3d_view_pos_from_linear_z(vec2<f32>(coord + vec2<i32>( 1, 0)), load_depth_clamped(coord + vec2<i32>( 1, 0), dims), params);
  let p_u = f3d_view_pos_from_linear_z(vec2<f32>(coord + vec2<i32>( 0,-1)), load_depth_clamped(coord + vec2<i32>( 0,-1), dims), params);
  let p_d = f3d_view_pos_from_linear_z(vec2<f32>(coord + vec2<i32>( 0, 1)), load_depth_clamped(coord + vec2<i32>( 0, 1), dims), params);

  let dx_l = center_pos - p_l;
  let dx_r = p_r - center_pos;
  let best_dx = select(dx_r, dx_l, abs(dx_l.z) < abs(dx_r.z));

  let dy_u = center_pos - p_u;
  let dy_d = p_d - center_pos;
  let best_dy = select(dy_d, dy_u, abs(dy_u.z) < abs(dy_d.z));

  let n = cross(best_dy, best_dx);
  let len2 = dot(n, n);
  if (len2 < 1e-12) {
    return vec3<f32>(0.0, 0.0, 1.0);
  }
  let unit_n = n * inverseSqrt(len2);
  // Ensure normal faces the camera (+Z in right-handed view space).
  return select(-unit_n, unit_n, unit_n.z >= 0.0);
}

fn gtao_integrate_arc(h1: f32, h2: f32, n: f32) -> f32 {
  let cos_n = cos(n);
  let sin_n = sin(n);
  let a = -cos(2.0 * h1 - n) + cos_n + 2.0 * h1 * sin_n;
  let b = -cos(2.0 * h2 - n) + cos_n + 2.0 * h2 * sin_n;
  return 0.25 * (a + b);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = vec2<i32>(i32(params.viewport.x), i32(params.viewport.y));
  if (i32(gid.x) >= dims.x || i32(gid.y) >= dims.y) { return; }

  let coord = vec2<i32>(gid.xy);
  let idx = gid.y * u32(dims.x) + gid.x;
  let center_z = linear_depth[idx];
  if (center_z >= params.proj.w * 0.999) {
    ao_bent_out[idx] = vec4<f32>(0.0, 0.0, 1.0, 1.0);
    return;
  }

  let ortho = (params.config.z & 2u) != 0u;
  let center_pos = f3d_view_pos_from_linear_z(vec2<f32>(coord), center_z, params);
  let view_vec = select(normalize(-center_pos), vec3<f32>(0.0, 0.0, 1.0), ortho);
  let normal = reconstruct_normal(coord, dims, center_pos);

  let slices = params.config.x;
  let steps = params.config.y;
  let world_radius = max(params.tuning.x, 1e-3);
  let falloff_mul = -1.0 / max(world_radius * world_radius * params.tuning.y * params.tuning.y, 1e-5);
  let falloff_add = 1.0 / max(params.tuning.y * params.tuning.y, 1e-5);

  // Project world radius to screen pixels (perspective divides by linear depth; ortho is depth-invariant).
  let proj_scale = 0.5 * params.viewport.y / max(params.proj.y, 1e-4);
  let depth_div = select(max(center_z, 1e-3), 1.0, ortho);
  let screen_radius = clamp((world_radius * proj_scale) / depth_div, 2.0, 96.0);

  let noise_slice = f3d_ign(vec2<f32>(coord), params.config.w);
  let noise_step = f3d_ign(vec2<f32>(coord) + vec2<f32>(17.0, 31.0), params.config.w);

  var visibility_sum = 0.0;
  var bent_normal = vec3<f32>(0.0);

  for (var s: u32 = 0u; s < slices; s = s + 1u) {
    let slice_angle = ((f32(s) + noise_slice) / f32(slices)) * F3D_PI;
    let omega = vec2<f32>(cos(slice_angle), sin(slice_angle));
    let dir_vec = vec3<f32>(omega.x, -omega.y, 0.0);

    // Project normal onto the slice plane defined by (dir_vec, view_vec).
    let ortho_dir = dir_vec - dot(dir_vec, view_vec) * view_vec;
    let axis_vec = normalize(cross(ortho_dir, view_vec));
    let proj_normal = normal - axis_vec * dot(normal, axis_vec);
    let proj_normal_len = length(proj_normal);
    let cos_n = clamp(dot(proj_normal, view_vec) / max(proj_normal_len, 1e-5), -1.0, 1.0);
    let sign_n = select(-1.0, 1.0, dot(ortho_dir, proj_normal) >= 0.0);
    let n_angle = sign_n * acos(cos_n);

    var max_cos1 = cos(n_angle + F3D_HALF_PI);
    var max_cos2 = cos(n_angle - F3D_HALF_PI);

    for (var step: u32 = 0u; step < steps; step = step + 1u) {
      let step_t = (f32(step) + 0.25 + 0.75 * noise_step) / f32(steps);
      let sample_offset = omega * max(step_t * step_t * screen_radius, 1.0);

      // +omega direction
      let c1 = vec2<i32>(round(vec2<f32>(coord) + sample_offset));
      let p1 = f3d_view_pos_from_linear_z(vec2<f32>(c1), load_depth_clamped(c1, dims), params);
      let h_vec1 = p1 - center_pos;
      let dist1 = length(h_vec1);
      if (dist1 > 1e-4) {
        let weight1 = clamp(dist1 * dist1 * falloff_mul + falloff_add, 0.0, 1.0);
        let shc1 = dot(h_vec1 / dist1, view_vec);
        max_cos1 = max(max_cos1, mix(max_cos1, shc1, weight1));
      }

      // -omega direction
      let c2 = vec2<i32>(round(vec2<f32>(coord) - sample_offset));
      let p2 = f3d_view_pos_from_linear_z(vec2<f32>(c2), load_depth_clamped(c2, dims), params);
      let h_vec2 = p2 - center_pos;
      let dist2 = length(h_vec2);
      if (dist2 > 1e-4) {
        let weight2 = clamp(dist2 * dist2 * falloff_mul + falloff_add, 0.0, 1.0);
        let shc2 = dot(h_vec2 / dist2, view_vec);
        max_cos2 = max(max_cos2, mix(max_cos2, shc2, weight2));
      }
    }

    let h1 = n_angle + clamp(acos(clamp(max_cos1, -1.0, 1.0)) - n_angle, -F3D_HALF_PI, F3D_HALF_PI);
    let h2 = n_angle + clamp(-acos(clamp(max_cos2, -1.0, 1.0)) - n_angle, -F3D_HALF_PI, F3D_HALF_PI);

    visibility_sum += proj_normal_len * gtao_integrate_arc(h1, h2, n_angle);
    let bent_angle = 0.5 * (h1 + h2);
    let slice_bent = view_vec * cos(bent_angle) + normalize(ortho_dir) * sin(bent_angle);
    bent_normal += slice_bent * proj_normal_len;
  }

  let raw_vis = clamp(visibility_sum / f32(slices), 0.0, 1.0);
  let visibility = pow(raw_vis, max(params.tuning.z, 0.1));
  let bent_len = length(bent_normal);
  let out_bent = select(normal, bent_normal / bent_len, bent_len > 1e-5);
  ao_bent_out[idx] = vec4<f32>(out_bent, visibility);
}
`;

/**
 * Pass 3: Edge-preserving depth-aware bilateral spatial denoise for XeGTAO
 * visibility + bent normals (3x3 kernel preserving geometric discontinuities).
 */
export const XEGTAO_DENOISE_WGSL = /* wgsl */ `
${XEGTAO_SHARED_WGSL}

@group(0) @binding(0) var<uniform> params: XeGtaoParams;
@group(0) @binding(1) var<storage, read> linear_depth: array<f32>;
@group(0) @binding(2) var<storage, read> ao_bent_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> ao_bent_denoised: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = vec2<i32>(i32(params.viewport.x), i32(params.viewport.y));
  if (i32(gid.x) >= dims.x || i32(gid.y) >= dims.y) { return; }
  let center = vec2<i32>(gid.xy);
  let idx = gid.y * u32(dims.x) + gid.x;
  let center_z = linear_depth[idx];
  let center_val = ao_bent_in[idx];

  var sum_bent = vec3<f32>(0.0);
  var sum_ao = 0.0;
  var sum_w = 0.0;
  let depth_sigma = max(center_z * 0.04, 0.02);

  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      let c = clamp(center + vec2<i32>(dx, dy), vec2<i32>(0), dims - vec2<i32>(1));
      let s_idx = u32(c.y) * u32(dims.x) + u32(c.x);
      let sz = linear_depth[s_idx];
      let dz = abs(sz - center_z) / depth_sigma;
      let spatial = select(select(1.0, 2.0, dx == 0 || dy == 0), 4.0, dx == 0 && dy == 0);
      let w = spatial * exp(-dz * dz);
      let sample_val = ao_bent_in[s_idx];
      sum_bent += sample_val.xyz * w;
      sum_ao += sample_val.w * w;
      sum_w += w;
    }
  }
  let inv_w = 1.0 / max(sum_w, 1e-5);
  let bent = sum_bent * inv_w;
  let bent_len = length(bent);
  ao_bent_denoised[idx] = vec4<f32>(
    select(center_val.xyz, bent / bent_len, bent_len > 1e-5),
    clamp(sum_ao * inv_w, 0.0, 1.0)
  );
}
`;

/**
 * Pass 4: 6-tap view-space Screen-Space Contact Shadows raymarcher.
 * Outputs contact-shadow visibility in `[0.0, 1.0]` (`0` = occluded contact, `1` = lit).
 */
export const SCREEN_SPACE_CONTACT_SHADOWS_WGSL = /* wgsl */ `
${XEGTAO_SHARED_WGSL}

@group(0) @binding(0) var<uniform> params: XeGtaoParams;
@group(0) @binding(1) var<storage, read> linear_depth: array<f32>;
@group(0) @binding(2) var<storage, read_write> contact_shadow_out: array<f32>;

fn project_to_pixel(view_pos: vec3<f32>, params: XeGtaoParams) -> vec2<f32> {
  let z = max(-view_pos.z, 1e-4);
  let ortho = (params.config.z & 2u) != 0u;
  let scale = select(z, 1.0, ortho);
  let ndc_x = view_pos.x / max(params.proj.x * scale, 1e-5);
  let ndc_y = view_pos.y / max(params.proj.y * scale, 1e-5);
  let uv = vec2<f32>(ndc_x * 0.5 + 0.5, 0.5 - ndc_y * 0.5);
  return uv * params.viewport.xy;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = vec2<i32>(i32(params.viewport.x), i32(params.viewport.y));
  if (i32(gid.x) >= dims.x || i32(gid.y) >= dims.y) { return; }
  let coord = vec2<i32>(gid.xy);
  let idx = gid.y * u32(dims.x) + gid.x;
  let center_z = linear_depth[idx];
  if (center_z >= params.proj.w * 0.999) {
    contact_shadow_out[idx] = 1.0;
    return;
  }

  let origin = f3d_view_pos_from_linear_z(vec2<f32>(coord), center_z, params);
  let light_dir = normalize(params.light_dir.xyz);
  let max_dist = max(params.tuning.w, 1e-3);
  let thickness = max(params.light_dir.w, 1e-3);
  let jitter = f3d_ign(vec2<f32>(coord) + vec2<f32>(7.0, 13.0), params.config.w);

  var occluded = 0.0;
  for (var tap: u32 = 0u; tap < 6u; tap = tap + 1u) {
    let t = ((f32(tap) + 0.5 + 0.4 * (jitter - 0.5)) / 6.0) * max_dist;
    let sample_pos = origin + light_dir * t;
    let sample_z = -sample_pos.z;
    if (sample_z <= params.proj.z) { break; }
    let px = project_to_pixel(sample_pos, params);
    if (px.x < 0.0 || px.y < 0.0 || px.x >= params.viewport.x || px.y >= params.viewport.y) {
      break;
    }
    let sc = clamp(vec2<i32>(px), vec2<i32>(0), dims - vec2<i32>(1));
    let scene_z = linear_depth[u32(sc.y) * u32(dims.x) + u32(sc.x)];
    let delta = sample_z - scene_z;
    if (delta > 0.002 && delta < thickness) {
      // Soft screen-edge fade so contact shadows never pop at viewport borders.
      let uv = px * params.viewport.zw;
      let edge_dist = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
      let edge_fade = smoothstep(0.0, 0.05, edge_dist);
      occluded = max(occluded, edge_fade);
    }
  }
  contact_shadow_out[idx] = 1.0 - occluded;
}
`;

/**
 * Creates reusable WebGPU compute pipelines for XeGTAO + bilateral denoise +
 * screen-space contact shadows on a caller-owned `GPUDevice`.
 */
export async function createGpuXeGtao(device) {
  const prefilterMod = device.createShaderModule({ label: "f3d-xegtao-depth", code: XEGTAO_DEPTH_PREFILTER_WGSL });
  const mainMod = device.createShaderModule({ label: "f3d-xegtao-main", code: XEGTAO_MAIN_WGSL });
  const denoiseMod = device.createShaderModule({ label: "f3d-xegtao-denoise", code: XEGTAO_DENOISE_WGSL });
  const contactMod = device.createShaderModule({ label: "f3d-contact-shadows", code: SCREEN_SPACE_CONTACT_SHADOWS_WGSL });

  const [prefilterPipeline, gtaoPipeline, denoisePipeline, contactShadowPipeline] = await Promise.all([
    device.createComputePipelineAsync({ label: "f3d-xegtao-depth", layout: "auto", compute: { module: prefilterMod, entryPoint: "main" } }),
    device.createComputePipelineAsync({ label: "f3d-xegtao-main", layout: "auto", compute: { module: mainMod, entryPoint: "main" } }),
    device.createComputePipelineAsync({ label: "f3d-xegtao-denoise", layout: "auto", compute: { module: denoiseMod, entryPoint: "main" } }),
    device.createComputePipelineAsync({ label: "f3d-contact-shadows", layout: "auto", compute: { module: contactMod, entryPoint: "main" } }),
  ]);

  return Object.freeze({
    prefilterPipeline,
    gtaoPipeline,
    denoisePipeline,
    contactShadowPipeline,
    workgroups(width, height) {
      return [Math.ceil(width / 8), Math.ceil(height / 8), 1];
    },
  });
}

export const SSGI_BITMASK_UNIFORM_BYTES = 80;

export function packSsgiBitmaskUniforms({
  halfWidth = 1,
  halfHeight = 1,
  fullWidth = 2,
  fullHeight = 2,
  tanHalfFovX = 1.0,
  tanHalfFovY = 1.0,
  projOffsetX = 0.0,
  projOffsetY = 0.0,
  near = 0.1,
  far = 100.0,
  radius = 1.8,
  thickness = 0.35,
  slices = 2,
  stepsPerSlice = 4,
  frameIndex = 0,
  orthographic = false,
  octahedralNormals = false,
  reprojectPrevHdr = false,
  giBoost = 1.6,
} = {}) {
  const buf = new ArrayBuffer(SSGI_BITMASK_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = halfWidth >>> 0;
  u32[1] = halfHeight >>> 0;
  u32[2] = fullWidth >>> 0;
  u32[3] = fullHeight >>> 0;
  f32[4] = tanHalfFovX;
  f32[5] = tanHalfFovY;
  f32[6] = near;
  f32[7] = far;
  f32[8] = Math.max(0.1, radius);
  f32[9] = Math.max(0.05, thickness);
  f32[10] = Math.max(0.0, giBoost);
  f32[11] = 0.0;
  u32[12] = Math.max(1, Math.min(6, slices >>> 0));
  u32[13] = Math.max(2, Math.min(8, stepsPerSlice >>> 0));
  u32[14] = ((orthographic ? 1 : 0) | (octahedralNormals ? 2 : 0) | (reprojectPrevHdr ? 4 : 0)) >>> 0;
  u32[15] = frameIndex >>> 0;
  f32[16] = Number.isFinite(projOffsetX) ? projOffsetX : 0.0;
  f32[17] = Number.isFinite(projOffsetY) ? projOffsetY : 0.0;
  f32[18] = 0.0;
  f32[19] = 0.0;
  return buf;
}

/**
 * Half-Resolution Visibility-Bitmask SSGI + AO (Therrien & Legrain, 2023).
 * Uses a 32-bit angular horizon bitmask per slice to simultaneously compute:
 *  - Accurate thin-geometry-safe hemisphere visibility (no black halo on thin objects)
 *  - Real 1-bounce diffuse color bleeding & emissive area lighting from previous-frame HDR radiance
 * Outputs `vec4<f32>(indirect_irradiance.rgb, ao_visibility)` into a half-res `rgba16float` texture.
 */
function buildSsgiBitmaskWgsl(emitBentNormals) {
  return /* wgsl */ `
struct SsgiParams {
  half_width: u32,
  half_height: u32,
  full_width: u32,
  full_height: u32,
  tan_half_fov_x: f32,
  tan_half_fov_y: f32,
  near_plane: f32,
  far_plane: f32,
  world_radius: f32,
  thickness: f32,
  gi_boost: f32,
  _pad0: f32,
  slices: u32,
  steps: u32,
  flags: u32,       // bit0=orthographic, bit1=octahedralNormal, bit2=reprojectPrevHdr
  frame_index: u32,
  proj_offset_x: f32,
  proj_offset_y: f32,
  _pad1: f32,
  _pad2: f32,
}

@group(0) @binding(0) var<uniform> sp: SsgiParams;
@group(0) @binding(1) var prev_hdr: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
@group(0) @binding(3) var normal_material: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var ssgi_raw_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var velocity_tex: texture_2d<f32>;${emitBentNormals ? `
@group(0) @binding(7) var bent_normal_out: texture_storage_2d<rgba16float, write>;` : ''}

const SSGI_PI: f32 = 3.141592653589793;
const SSGI_HALF_PI: f32 = 1.5707963267948966;

fn ssgi_oct_wrap(v: vec2<f32>) -> vec2<f32> {
  return (vec2<f32>(1.0) - abs(v.yx)) * vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

fn ssgi_decode_normal(nm: vec4<f32>, is_oct: bool) -> vec3<f32> {
  if (is_oct) {
    var n = vec3<f32>(nm.x, nm.y, 1.0 - abs(nm.x) - abs(nm.y));
    if (n.z < 0.0) {
      let w = ssgi_oct_wrap(n.xy);
      n.x = w.x; n.y = w.y;
    }
    let len = length(n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len > 1e-6);
  }
  let len = length(nm.xyz);
  return select(vec3<f32>(0.0, 0.0, 1.0), nm.xyz / len, len > 1e-6);
}

fn ssgi_ign(p: vec2<f32>, frame: u32) -> f32 {
  let j = f32(frame & 63u) * 5.588238;
  return fract(52.9829189 * fract(dot(p + vec2<f32>(j, j * 0.713), vec2<f32>(0.06711056, 0.00583715))));
}

fn ssgi_view_pos(uv: vec2<f32>, z_lin: f32) -> vec3<f32> {
  let ndc_x = uv.x * 2.0 - 1.0;
  let ndc_y = 1.0 - uv.y * 2.0;
  let scale = select(z_lin, 1.0, (sp.flags & 1u) != 0u);
  return vec3<f32>(
    (ndc_x * sp.tan_half_fov_x + sp.proj_offset_x) * scale,
    (ndc_y * sp.tan_half_fov_y + sp.proj_offset_y) * scale,
    -z_lin,
  );
}

fn ssgi_sector_mask(a_lo: f32, a_hi: f32) -> u32 {
  let t0 = clamp((a_lo + SSGI_HALF_PI) / SSGI_PI, 0.0, 1.0);
  let t1 = clamp((a_hi + SSGI_HALF_PI) / SSGI_PI, 0.0, 1.0);
  let lo_f = min(t0, t1);
  let hi_f = max(t0, t1);
  if (hi_f - lo_f <= 1e-4) { return 0u; }
  let start_bit = min(u32(floor(lo_f * 32.0)), 31u);
  let end_bit = min(u32(ceil(hi_f * 32.0)), 32u);
  if (end_bit <= start_bit) { return 0u; }
  let count = end_bit - start_bit;
  if (count >= 32u) { return 0xffffffffu; }
  return ((1u << count) - 1u) << start_bit;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= sp.half_width || gid.y >= sp.half_height) { return; }
  let out_coord = vec2<i32>(gid.xy);
  let full_dims = vec2<i32>(i32(sp.full_width), i32(sp.full_height));
  let full_dim_f = vec2<f32>(full_dims);
  let jitter_sub = vec2<i32>(i32(sp.frame_index & 1u), i32((sp.frame_index >> 1u) & 1u));
  let center_fc = clamp(out_coord * 2 + jitter_sub, vec2<i32>(0), full_dims - vec2<i32>(1));

  let z0 = textureLoad(linear_depth, center_fc, 0).x;
  if (z0 >= sp.far_plane * 0.995) {
    textureStore(ssgi_raw_out, out_coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));${emitBentNormals ? `
    textureStore(bent_normal_out, out_coord, vec4<f32>(0.0, 0.0, 1.0, 1.0));` : ''}
    return;
  }

  let ortho = (sp.flags & 1u) != 0u;
  let is_oct = (sp.flags & 2u) != 0u;
  let uv0 = (vec2<f32>(center_fc) + vec2<f32>(0.5)) / full_dim_f;
  let p0 = ssgi_view_pos(uv0, z0);
  let v0 = select(normalize(-p0), vec3<f32>(0.0, 0.0, 1.0), ortho);
  let n0 = ssgi_decode_normal(textureLoad(normal_material, center_fc, 0), is_oct);

  // Project world radius to screen pixels
  let proj_scale = 0.5 * full_dim_f.y / max(sp.tan_half_fov_y, 1e-4);
  let depth_div = select(max(z0, 0.25), 1.0, ortho);
  let screen_radius = clamp((sp.world_radius * proj_scale) / depth_div, 4.0, 128.0);
  let adaptive_thick = clamp(sp.thickness * (0.4 + 0.15 * z0), 0.12, 2.5);

  let noise_slice = ssgi_ign(vec2<f32>(gid.xy), sp.frame_index);
  let noise_step = ssgi_ign(vec2<f32>(gid.xy) + vec2<f32>(13.0, 29.0), sp.frame_index);

  var vis_sum = 0.0;
  var gi_sum = vec3<f32>(0.0);${emitBentNormals ? `
  var bn_sum = vec3<f32>(0.0);` : ''}

  for (var s: u32 = 0u; s < sp.slices; s = s + 1u) {
    let phi = ((f32(s) + noise_slice) / f32(sp.slices)) * SSGI_PI;
    let omega = vec2<f32>(cos(phi), sin(phi));
    let dir_v = vec3<f32>(omega.x, -omega.y, 0.0);

    // Slice plane tangent & projected normal angle (Therrien/Legrain 2023)
    let ortho_dir = dir_v - v0 * dot(dir_v, v0);
    let ortho_len = length(ortho_dir);
    let slice_t = select(vec3<f32>(1.0, 0.0, 0.0), ortho_dir / ortho_len, ortho_len > 1e-5);
    let slice_n = cross(slice_t, v0);
    let proj_n = n0 - slice_n * dot(n0, slice_n);
    let proj_n_len = max(length(proj_n), 1e-5);
    let cos_n = clamp(dot(proj_n / proj_n_len, v0), -1.0, 1.0);
    let sign_n = select(-1.0, 1.0, dot(proj_n, slice_t) >= 0.0);
    let n_angle = sign_n * acos(cos_n);

    var bitmask: u32 = 0u;

    for (var side: i32 = -1; side <= 1; side = side + 2) {
      let side_f = f32(side);
      for (var step: u32 = 0u; step < sp.steps; step = step + 1u) {
        let t = (f32(step) + 0.25 + 0.75 * noise_step) / f32(sp.steps);
        let r_px = max(1.5, t * t * screen_radius);
        let sample_px = vec2<f32>(center_fc) + vec2<f32>(0.5) + omega * (side_f * r_px);
        let sample_uv = sample_px / full_dim_f;
        if (sample_uv.x < 0.0 || sample_uv.x > 1.0 || sample_uv.y < 0.0 || sample_uv.y > 1.0) { break; }
        let sc = clamp(vec2<i32>(sample_px), vec2<i32>(0), full_dims - vec2<i32>(1));
        let sz = textureLoad(linear_depth, sc, 0).x;
        if (sz >= sp.far_plane * 0.995) { continue; }

        let ps = ssgi_view_pos(sample_uv, sz);
        let delta = ps - p0;
        let dist2 = dot(delta, delta);
        if (dist2 < 1e-5) { continue; }

        // Front & back-thickness horizon angles along slice
        let delta_back = delta - v0 * adaptive_thick;
        let h_front_proj = dot(delta, slice_t) * side_f;
        let h_front_v = dot(delta, v0);
        let h_back_proj = dot(delta_back, slice_t) * side_f;
        let h_back_v = dot(delta_back, v0);

        let a_front = atan2(h_front_proj, h_front_v) * side_f - n_angle;
        let a_back = atan2(h_back_proj, h_back_v) * side_f - n_angle;
        let sector = ssgi_sector_mask(a_back, a_front);
        let new_bits = sector & (~bitmask);
        if (new_bits != 0u) {
          let sector_frac = f32(countOneBits(new_bits)) / 32.0;
          let dir_to_s = delta * inverseSqrt(dist2);
          let cos_recv = max(dot(n0, dir_to_s), 0.0);
          if (cos_recv > 0.01) {
            let n_s = ssgi_decode_normal(textureLoad(normal_material, sc, 0), is_oct);
            let facing_s = clamp(dot(n_s, -dir_to_s) * 0.6 + 0.4, 0.2, 1.0);
            let dist_atten = 1.0 / (1.0 + dist2 / max(sp.world_radius * sp.world_radius, 0.1));
            let use_reproj = (sp.flags & 4u) != 0u;
            let vc = clamp(vec2<i32>(sample_uv * full_dim_f), vec2<i32>(0), full_dims - vec2<i32>(1));
            let prev_sample_uv = select(sample_uv, sample_uv - textureLoad(velocity_tex, vc, 0).xy, use_reproj);
            let in_prev = prev_sample_uv.x >= 0.0 && prev_sample_uv.x <= 1.0 && prev_sample_uv.y >= 0.0 && prev_sample_uv.y <= 1.0;
            let hdr_dim = vec2<f32>(textureDimensions(prev_hdr));
            let clamped_sub_uv = clamp(
              (prev_sample_uv * full_dim_f) / hdr_dim,
              vec2<f32>(0.5) / hdr_dim,
              max(full_dim_f - vec2<f32>(0.5), vec2<f32>(0.5)) / hdr_dim,
            );
            let fetch_uv = select(clamped_sub_uv, clamp(prev_sample_uv, vec2<f32>(0.0), vec2<f32>(1.0)), use_reproj);
            let hdr_s = select(
              vec3<f32>(0.0),
              clamp(textureSampleLevel(prev_hdr, linear_sampler, fetch_uv, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(12.0)),
              in_prev,
            );
            gi_sum += hdr_s * (sector_frac * cos_recv * facing_s * dist_atten * sp.gi_boost);
          }
          bitmask = bitmask | sector;
        }
      }
    }

    let slice_vis = 1.0 - f32(countOneBits(bitmask)) / 32.0;
    vis_sum += clamp(slice_vis * proj_n_len, 0.0, 1.0);${emitBentNormals ? `
    // Zero-fetch cosine-weighted unoccluded bent normal from ~bitmask (8 x 4-bit nibbles)
    let unocc = ~bitmask;
    var slice_bn = vec3<f32>(0.0);
    for (var nb: u32 = 0u; nb < 8u; nb = nb + 1u) {
      let cnt = f32(countOneBits((unocc >> (nb * 4u)) & 0xfu));
      if (cnt > 0.0) {
        let rel_a = ((f32(nb) + 0.5) / 8.0 - 0.5) * SSGI_PI;
        let abs_a = rel_a + n_angle;
        let cos_w = max(cos(rel_a), 0.0);
        slice_bn += (slice_t * sin(abs_a) + v0 * cos(abs_a)) * (cnt * cos_w);
      }
    }
    bn_sum += slice_bn * proj_n_len;` : ''}
  }

  let inv_slices = 1.0 / max(f32(sp.slices), 1.0);
  let final_ao = clamp(vis_sum * inv_slices, 0.0, 1.0);
  let final_gi = gi_sum * inv_slices;
  textureStore(ssgi_raw_out, out_coord, vec4<f32>(final_gi, final_ao));${emitBentNormals ? `
  let bn_len = length(bn_sum);
  let bent_n = select(n0, normalize(bn_sum / max(bn_len, 1e-6)), bn_len > 1e-5);
  textureStore(bent_normal_out, out_coord, vec4<f32>(bent_n, final_ao));` : ''}
}
`;
}

export const SSGI_BITMASK_HALF_RES_WGSL = buildSsgiBitmaskWgsl(false);
export const SSGI_BITMASK_BENT_NORMAL_WGSL = buildSsgiBitmaskWgsl(true);

/**
 * Half-Resolution Temporal Accumulation for Visibility-Bitmask SSGI + AO.
 * Reprojects previous half-res SSGI using velocity texture + 3x3 neighborhood clamp
 * so stochastic multi-frame indirect lighting converges cleanly with zero trailing.
 */
export const SSGI_TEMPORAL_ACCUM_WGSL = /* wgsl */ `
struct SsgiTempParams {
  half_width: u32,
  half_height: u32,
  reset_history: u32,
  signed_vec: u32, // 0u = unsigned (gi.rgb, ao), 1u = signed unit vector (bent_normal.xyz, ao)
  blend_alpha: f32,
  clamp_gamma: f32,
  _pad1: f32,
  _pad2: f32,
  full_width: u32,
  full_height: u32,
  prev_half_width: u32,
  prev_half_height: u32,
}

@group(0) @binding(0) var<uniform> tp: SsgiTempParams;
@group(0) @binding(1) var ssgi_curr: texture_2d<f32>;
@group(0) @binding(2) var ssgi_hist: texture_2d<f32>;
@group(0) @binding(3) var velocity_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var ssgi_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= tp.half_width || gid.y >= tp.half_height) { return; }
  let c = vec2<i32>(gid.xy);
  let cur = textureLoad(ssgi_curr, c, 0);
  if (tp.reset_history != 0u) {
    textureStore(ssgi_out, c, cur);
    return;
  }
  let hdim = vec2<f32>(f32(tp.half_width), f32(tp.half_height));
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / hdim;
  let tex_vdims = vec2<i32>(textureDimensions(velocity_tex));
  let vdims = vec2<i32>(
    select(tex_vdims.x, i32(tp.full_width), tp.full_width > 0u),
    select(tex_vdims.y, i32(tp.full_height), tp.full_height > 0u),
  );
  let vc = clamp(vec2<i32>(uv * vec2<f32>(vdims)), vec2<i32>(0), max(vdims - vec2<i32>(1), vec2<i32>(0)));
  let vel = textureLoad(velocity_tex, vc, 0).xy;
  let prev_uv = uv - vel;
  if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
    textureStore(ssgi_out, c, cur);
    return;
  }

  // 3x3 neighborhood variance clamp on (gi.rgb, ao)
  var m1 = vec4<f32>(0.0);
  var m2 = vec4<f32>(0.0);
  let max_c = vec2<i32>(i32(tp.half_width) - 1, i32(tp.half_height) - 1);
  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let s = textureLoad(ssgi_curr, clamp(c + vec2<i32>(dx, dy), vec2<i32>(0), max_c), 0);
      m1 += s;
      m2 += s * s;
    }
  }
  let mean = m1 / 9.0;
  let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec4<f32>(0.0)));
  let box_min = select(max(mean - sigma * tp.clamp_gamma, vec4<f32>(0.0)), mean - sigma * tp.clamp_gamma, tp.signed_vec != 0u);
  let hist_tex_dim = vec2<f32>(textureDimensions(ssgi_hist));
  let prev_hdim = vec2<f32>(
    f32(select(tp.half_width, tp.prev_half_width, tp.prev_half_width > 0u)),
    f32(select(tp.half_height, tp.prev_half_height, tp.prev_half_height > 0u)),
  );
  let hist_min = vec2<f32>(0.5) / hist_tex_dim;
  let hist_max = max(prev_hdim - vec2<f32>(0.5), vec2<f32>(0.5)) / hist_tex_dim;
  let hist_uv = clamp((prev_uv * prev_hdim) / hist_tex_dim, hist_min, hist_max);
  let hist = clamp(
    textureSampleLevel(ssgi_hist, linear_sampler, hist_uv, 0.0),
    box_min,
    mean + sigma * tp.clamp_gamma,
  );
  let blended = mix(hist, cur, clamp(tp.blend_alpha, 0.05, 1.0));
  if (tp.signed_vec != 0u) {
    let n_len = length(blended.xyz);
    let out_n = select(cur.xyz, blended.xyz / max(n_len, 1e-6), n_len > 1e-5);
    textureStore(ssgi_out, c, vec4<f32>(out_n, clamp(blended.a, 0.0, 1.0)));
  } else {
    textureStore(ssgi_out, c, vec4<f32>(max(blended.rgb, vec3<f32>(0.0)), clamp(blended.a, 0.0, 1.0)));
  }
}
`;

/**
 * Creates a reusable half-res Visibility-Bitmask SSGI + Temporal Accumulation +
 * Bilateral Upsample owner compatible with `createGpuTextureVisualPipeline`.
 */
export async function createGpuSsgiBitmaskPass(
  device,
  preset,
  bilateralUpsampleWgsl,
  depthShader = code => code,
  { temporalAccumWgsl = SSGI_TEMPORAL_ACCUM_WGSL, singleUpsample, pairedUpsample } = {},
) {
  const TEX_USE = (globalThis.GPUTextureUsage?.TEXTURE_BINDING ?? 0x04) |
    (globalThis.GPUTextureUsage?.STORAGE_BINDING ?? 0x08) |
    (globalThis.GPUTextureUsage?.COPY_SRC ?? 0x01);
  const BUF_U = (globalThis.GPUBufferUsage?.UNIFORM ?? 0x40) | (globalThis.GPUBufferUsage?.COPY_DST ?? 0x08);

  const [bitmaskPipe, temporalPipe, momentsPipe, atrousPipe, upsamplePipe, pairedPipe] = await Promise.all([
    device.createComputePipelineAsync({
      label: 'f3d-ssgi-bitmask-bent-normal',
      layout: 'auto',
      compute: {module: device.createShaderModule({label: 'f3d-ssgi-bitmask-bent-normal', code: depthShader(SSGI_BITMASK_BENT_NORMAL_WGSL)}), entryPoint: 'main'},
    }),
    device.createComputePipelineAsync({
      label: 'f3d-ssgi-temporal',
      layout: 'auto',
      compute: {module: device.createShaderModule({label: 'f3d-ssgi-temporal', code: temporalAccumWgsl}), entryPoint: 'main'},
    }),
    device.createComputePipelineAsync({
      label: 'f3d-svgf-moments',
      layout: 'auto',
      compute: {module: device.createShaderModule({label: 'f3d-svgf-moments', code: SVGF_TEMPORAL_MOMENTS_WGSL}), entryPoint: 'main'},
    }),
    device.createComputePipelineAsync({
      label: 'f3d-svgf-atrous',
      layout: 'auto',
      compute: {module: device.createShaderModule({label: 'f3d-svgf-atrous', code: SVGF_ATROUS_WAVELET_WGSL}), entryPoint: 'main'},
    }),
    singleUpsample ?? device.createComputePipelineAsync({
      label: 'f3d-ssgi-upsample',
      layout: 'auto',
      compute: {module: device.createShaderModule({label: 'f3d-ssgi-upsample', code: bilateralUpsampleWgsl}), entryPoint: 'main'},
    }),
    pairedUpsample,
  ]);

  const bindings = createVisualBindings(device);
  // Radiance and bent normals retain independent temporal histories.
  const bentHistoryBindings = createVisualBindings(device);
  const uniforms = createVisualUniformSlots(() => ({
    uBitmask: device.createBuffer({label: 'f3d-ssgi-u-bm', size: SSGI_BITMASK_UNIFORM_BYTES, usage: BUF_U}),
    uTemp: device.createBuffer({label: 'f3d-ssgi-u-temp', size: 48, usage: BUF_U}),
    uTempBn: device.createBuffer({label: 'f3d-ssgi-u-temp-bn', size: 48, usage: BUF_U}),
    uMoments: device.createBuffer({label: 'f3d-svgf-u-mom', size: 32, usage: BUF_U}),
    uAtrous1: device.createBuffer({label: 'f3d-svgf-u-at1', size: 32, usage: BUF_U}),
    uAtrous2: device.createBuffer({label: 'f3d-svgf-u-at2', size: 32, usage: BUF_U}),
    uUp: device.createBuffer({label: 'f3d-ssgi-u-up', size: 32, usage: BUF_U}),
  }));
  let halfW = 0, halfH = 0, prevActiveHW = 0, prevActiveHH = 0, allocationCount = 0;
  let ownedRaw = null, bnRawTex = null, hist = [null, null], bnHist = [null, null], momentsHist = [null, null], atrousPing = null, atrousPong = null, flip = 0, disposed = false;
  const retiredTextures = new Set();

  function retireTextures(textures) {
    const liveList = textures.filter(Boolean);
    if (!liveList.length) return;
    for (const t of liveList) retiredTextures.add(t);
    const cleanup = () => {
      for (const t of liveList) {
        if (retiredTextures.delete(t)) t.destroy?.();
      }
    };
    if (typeof device.queue.onSubmittedWorkDone === 'function') {
      device.queue.onSubmittedWorkDone().finally(cleanup).catch(() => {});
    } else {
      cleanup();
    }
  }

  function ensureHalf(hw, hh, rawScratch) {
    if (halfW === hw && halfH === hh && (rawScratch || ownedRaw) && bnRawTex && atrousPing) return false;
    bindings.clear();
    bentHistoryBindings.clear();
    retireTextures([ownedRaw, bnRawTex, hist[0], hist[1], bnHist[0], bnHist[1], momentsHist[0], momentsHist[1], atrousPing, atrousPong]);
    ownedRaw = rawScratch ? null : device.createTexture({label: 'f3d-ssgi-raw', size: [hw, hh, 1], format: 'rgba16float', usage: TEX_USE});
    bnRawTex = device.createTexture({label: 'f3d-ssgi-bn-raw', size: [hw, hh, 1], format: 'rgba16float', usage: TEX_USE});
    hist = [
      device.createTexture({label: 'f3d-ssgi-hist0', size: [hw, hh, 1], format: 'rgba16float', usage: TEX_USE}),
      device.createTexture({label: 'f3d-ssgi-hist1', size: [hw, hh, 1], format: 'rgba16float', usage: TEX_USE}),
    ];
    bnHist = [
      device.createTexture({label: 'f3d-ssgi-bnhist0', size: [hw, hh, 1], format: 'rgba16float', usage: TEX_USE}),
      device.createTexture({label: 'f3d-ssgi-bnhist1', size: [hw, hh, 1], format: 'rgba16float', usage: TEX_USE}),
    ];
    momentsHist = [
      device.createTexture({label: 'f3d-svgf-mom0', size: [hw, hh, 1], format: 'rgba16float', usage: TEX_USE}),
      device.createTexture({label: 'f3d-svgf-mom1', size: [hw, hh, 1], format: 'rgba16float', usage: TEX_USE}),
    ];
    atrousPing = device.createTexture({label: 'f3d-svgf-atrous0', size: [hw, hh, 1], format: 'rgba16float', usage: TEX_USE});
    atrousPong = device.createTexture({label: 'f3d-svgf-atrous1', size: [hw, hh, 1], format: 'rgba16float', usage: TEX_USE});
    halfW = hw; halfH = hh; flip = 0;
    allocationCount += 1;
    return true;
  }

  return Object.freeze({
    get allocationCount() { return allocationCount; },
    execute(commandEncoder, args) {
      if (disposed) throw new Error('F3D_SSGI_DISPOSED');
      const {
        inW, inH, halfW: hw, halfH: hh,
        maxHalfW = hw, maxHalfH = hh,
        prevHdrTexture, linearDepthTexture, halfDepthTexture, normalMaterialTexture,
        velocityTexture, linearSampler, octahedralNormals,
        tanHalfFovX, tanHalfFovY, projOffsetX = 0.0, projOffsetY = 0.0,
        near, far, orthographic, frameIndex, resetHistory,
        reprojectPrevHdr = !resetHistory,
        renderScale = 1.0,
        outFullTexture,
        outBentNormalFullTexture = null,
      } = args;
      const allocW = Math.max(hw, maxHalfW);
      const allocH = Math.max(hh, maxHalfH);
      const didResize = ensureHalf(allocW, allocH, args.rawScratch);
      const prevHW = didResize || prevActiveHW === 0 ? hw : prevActiveHW;
      const prevHH = didResize || prevActiveHH === 0 ? hh : prevActiveHH;
      const rawTex = args.rawScratch ?? ownedRaw;
      const {uBitmask, uTemp, uTempBn, uMoments, uAtrous1, uAtrous2, uUp} = uniforms.next(commandEncoder);
      const wgHX = Math.max(1, Math.ceil(hw / 8));
      const wgHY = Math.max(1, Math.ceil(hh / 8));
      const wgFX = Math.max(1, Math.ceil(inW / 8));
      const wgFY = Math.max(1, Math.ceil(inH / 8));

      device.queue.writeBuffer(uBitmask, 0, packSsgiBitmaskUniforms({
        halfWidth: hw, halfHeight: hh, fullWidth: inW, fullHeight: inH,
        tanHalfFovX, tanHalfFovY, projOffsetX, projOffsetY,
        near, far, orthographic, octahedralNormals,
        reprojectPrevHdr: Boolean(reprojectPrevHdr && !didResize),
        slices: args.slicesOverride ?? preset?.ao?.ssgiSlices ?? 2,
        stepsPerSlice: args.stepsOverride ?? preset?.ao?.ssgiSteps ?? 4,
        frameIndex,
      }));
      const bg1 = bindings.group(bitmaskPipe, [
        uBitmask, prevHdrTexture, linearDepthTexture, normalMaterialTexture,
        linearSampler, rawTex, velocityTexture, bnRawTex,
      ]);
      const p1 = commandEncoder.beginComputePass({label: 'ssgi-bitmask'});
      p1.setPipeline(bitmaskPipe); p1.setBindGroup(0, bg1); p1.dispatchWorkgroups(wgHX, wgHY, 1); p1.end();

      const readH = hist[flip & 1];
      const writeH = hist[(flip + 1) & 1];
      const readBnH = bnHist[flip & 1];
      const writeBnH = bnHist[(flip + 1) & 1];
      const readMom = momentsHist[flip & 1];
      const writeMom = momentsHist[(flip + 1) & 1];
      const tBuf = new ArrayBuffer(48);
      const tU = new Uint32Array(tBuf), tF = new Float32Array(tBuf);
      tU[0] = hw; tU[1] = hh; tU[2] = (resetHistory || didResize) ? 1 : 0; tU[3] = 0;
      tF[4] = 0.14; tF[5] = 1.5;
      tU[8] = inW; tU[9] = inH; tU[10] = prevHW; tU[11] = prevHH;
      device.queue.writeBuffer(uTemp, 0, tBuf);
      const bg2 = bindings.group(temporalPipe, [uTemp, rawTex, readH, velocityTexture, linearSampler, writeH]);
      const p2 = commandEncoder.beginComputePass({label: 'ssgi-temporal'});
      p2.setPipeline(temporalPipe); p2.setBindGroup(0, bg2); p2.dispatchWorkgroups(wgHX, wgHY, 1); p2.end();
      flip ^= 1;

      // F3D-VQ2.22 SVGF-Lite: Temporal moments + edge-stopped variance-guided À-Trous wavelet
      // (2 iterations at native/high scale, auto-stepping to 1 iteration when renderScale <= 0.70!)
      const mBuf = new Uint32Array([hw, hh, inW, inH, prevHW, prevHH, (resetHistory || didResize) ? 1 : 0, 0]);
      device.queue.writeBuffer(uMoments, 0, mBuf);
      const bgMom = bindings.group(momentsPipe, [uMoments, writeH, readMom, velocityTexture, linearSampler, writeMom]);
      const pMom = commandEncoder.beginComputePass({label: 'svgf-moments'});
      pMom.setPipeline(momentsPipe); pMom.setBindGroup(0, bgMom); pMom.dispatchWorkgroups(wgHX, wgHY, 1); pMom.end();

      const at1Buf = new ArrayBuffer(32);
      const at1U = new Uint32Array(at1Buf), at1F = new Float32Array(at1Buf);
      at1U[0] = hw; at1U[1] = hh; at1U[2] = inW; at1U[3] = inH;
      at1U[4] = 1; at1U[5] = octahedralNormals ? 1 : 0;
      at1F[6] = 0.06; at1F[7] = 4.0;
      device.queue.writeBuffer(uAtrous1, 0, at1Buf);
      const bgAt1 = bindings.group(atrousPipe, [uAtrous1, writeH, writeMom, halfDepthTexture, normalMaterialTexture, atrousPing]);
      const pAt1 = commandEncoder.beginComputePass({label: 'svgf-atrous-1'});
      pAt1.setPipeline(atrousPipe); pAt1.setBindGroup(0, bgAt1); pAt1.dispatchWorkgroups(wgHX, wgHY, 1); pAt1.end();

      let denoisedHalf = atrousPing;
      let svgfPasses = 2;
      if (renderScale > 0.70) {
        const at2Buf = new ArrayBuffer(32);
        const at2U = new Uint32Array(at2Buf), at2F = new Float32Array(at2Buf);
        at2U[0] = hw; at2U[1] = hh; at2U[2] = inW; at2U[3] = inH;
        at2U[4] = 2; at2U[5] = octahedralNormals ? 1 : 0;
        at2F[6] = 0.06; at2F[7] = 4.0;
        device.queue.writeBuffer(uAtrous2, 0, at2Buf);
        const bgAt2 = bindings.group(atrousPipe, [uAtrous2, atrousPing, writeMom, halfDepthTexture, normalMaterialTexture, atrousPong]);
        const pAt2 = commandEncoder.beginComputePass({label: 'svgf-atrous-2'});
        pAt2.setPipeline(atrousPipe); pAt2.setBindGroup(0, bgAt2); pAt2.dispatchWorkgroups(wgHX, wgHY, 1); pAt2.end();
        denoisedHalf = atrousPong;
        svgfPasses = 3;
      }

      const uBuf = new ArrayBuffer(32);
      const uU = new Uint32Array(uBuf), uF = new Float32Array(uBuf);
      uU[0] = inW; uU[1] = inH; uU[2] = hw; uU[3] = hh;
      uF[4] = 0.06; uF[5] = 6.0; uU[6] = octahedralNormals ? 1 : 0; uF[7] = args.compositeSkyFar ?? 0;
      device.queue.writeBuffer(uUp, 0, uBuf);
      const paired = outBentNormalFullTexture && pairedPipe;
      function upsample(pipe, label, source, output) {
        const entries = [uUp, source, linearDepthTexture, halfDepthTexture, normalMaterialTexture, output];
        if (paired) entries.push(writeBnH, outBentNormalFullTexture);
        const group = bindings.group(pipe, entries);
        const pass = commandEncoder.beginComputePass({label});
        pass.setPipeline(pipe); pass.setBindGroup(0, group); pass.dispatchWorkgroups(wgFX, wgFY, 1); pass.end();
      }
      if (!paired) upsample(upsamplePipe, 'ssgi-upsample', denoisedHalf, outFullTexture);
      let passesDispatched = 3 + svgfPasses;
      if (outBentNormalFullTexture) {
        const bnTBuf = new ArrayBuffer(48);
        const bnTU = new Uint32Array(bnTBuf), bnTF = new Float32Array(bnTBuf);
        bnTU[0] = hw; bnTU[1] = hh; bnTU[2] = (resetHistory || didResize) ? 1 : 0; bnTU[3] = 1; // signed unit vector
        bnTF[4] = 0.14; bnTF[5] = 1.5;
        bnTU[8] = inW; bnTU[9] = inH; bnTU[10] = prevHW; bnTU[11] = prevHH;
        device.queue.writeBuffer(uTempBn, 0, bnTBuf);
        const bgBnT = bentHistoryBindings.group(temporalPipe, [
          uTempBn, bnRawTex, readBnH, velocityTexture, linearSampler, writeBnH,
        ]);
        const pBnT = commandEncoder.beginComputePass({label: 'bent-normal-temporal'});
        pBnT.setPipeline(temporalPipe); pBnT.setBindGroup(0, bgBnT); pBnT.dispatchWorkgroups(wgHX, wgHY, 1); pBnT.end();

        // Both fields use the same four taps, edge weights and denominator.
        // The custom single-output shader path keeps separate dispatches.
        if (paired) upsample(pairedPipe, 'ssgi-upsample-paired', denoisedHalf, outFullTexture);
        else upsample(upsamplePipe, 'bent-normal-upsample', writeBnH, outBentNormalFullTexture);
        passesDispatched += paired ? 1 : 2;
      }

      prevActiveHW = hw;
      prevActiveHH = hh;
      return {hasSsgiBounce: true, hasBentNormals: Boolean(outBentNormalFullTexture), svgfAtrousPasses: svgfPasses - 1, passesDispatched};
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const t of retiredTextures) t.destroy?.();
      retiredTextures.clear();
      ownedRaw?.destroy?.();
      bnRawTex?.destroy?.();
      hist[0]?.destroy?.();
      hist[1]?.destroy?.();
      bnHist[0]?.destroy?.();
      bnHist[1]?.destroy?.();
      momentsHist[0]?.destroy?.();
      momentsHist[1]?.destroy?.();
      atrousPing?.destroy?.();
      atrousPong?.destroy?.();
      bindings.clear();
      bentHistoryBindings.clear();
      for (const slot of uniforms.slots) for (const buffer of Object.values(slot)) buffer.destroy?.();
    },
  });
}
