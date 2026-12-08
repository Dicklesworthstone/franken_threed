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

export const XEGTAO_VISUAL_PRESET_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  presets: Object.freeze(["studio", "cinematic"]),
});

export const XEGTAO_UNIFORM_BYTES = 80;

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
    : Math.tan(fovYRadians * 0.5);
  const tanHalfFovX = orthographic && Number.isFinite(orthoHalfWidth) && orthoHalfWidth > 0
    ? orthoHalfWidth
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
