/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) Compute Hi-Z
 * Screen-Space Reflections (SSR) with Stochastic GGX VNDF Importance Sampling
 * and Interleaved Gradient Noise (IGN) rotation.
 *
 * Strictly gated behind opt-in visual presets; NEVER active in default `parity`
 * mode (AGENTS.md Four Promises & Honesty Rules).
 */

export const SSR_VISUAL_PRESET_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  presets: Object.freeze(['studio', 'cinematic']),
});

export const SSR_UNIFORM_BYTES = 64;

export function packSsrUniforms({
  width = 1,
  height = 1,
  tanHalfFovX = 1.0,
  tanHalfFovY = 1.0,
  near = 0.1,
  far = 100.0,
  maxSteps = 48,
  thickness = 0.35,
  maxRoughness = 0.65,
  stridePx = 2.0,
  frameIndex = 0,
  edgeFade = 0.12,
  orthographic = false,
} = {}) {
  const buf = new ArrayBuffer(SSR_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = width >>> 0;
  u32[1] = height >>> 0;
  u32[2] = Math.max(4, Math.min(128, maxSteps >>> 0));
  u32[3] = frameIndex >>> 0;
  f32[4] = tanHalfFovX;
  f32[5] = tanHalfFovY;
  f32[6] = near;
  f32[7] = far;
  f32[8] = thickness;
  f32[9] = maxRoughness;
  f32[10] = stridePx;
  f32[11] = edgeFade;
  u32[12] = orthographic ? 1 : 0;
  u32[13] = 0;
  u32[14] = 0;
  u32[15] = 0;
  return buf;
}

/**
 * Compute Hi-Z Screen-Space Reflections shader.
 * Inputs:
 *   - scene_color: HDR color buffer `array<vec4<f32>>`
 *   - linear_depth: view-space positive depth `array<f32>` (far plane >= params.far)
 *   - hiz_min_depth: 2x2 downsampled conservative min linear depth `array<f32>`
 *   - normal_roughness: `vec4(view_normal.xyz, roughness)` (right-handed view space, -Z forward)
 * Output:
 *   - ssr_out: `vec4(reflected_rgb, confidence)` where confidence incorporates hit validity,
 *     thickness acceptance, screen-edge vignette fade, and roughness attenuation.
 */
export const HIZ_SSR_COMPUTE_WGSL = /* wgsl */ `
struct SsrParams {
  width: u32,
  height: u32,
  max_steps: u32,
  frame_index: u32,
  tan_half_fov_x: f32,
  tan_half_fov_y: f32,
  near_plane: f32,
  far_plane: f32,
  thickness: f32,
  max_roughness: f32,
  stride_px: f32,
  edge_fade: f32,
  orthographic: u32,
  _pad1: u32,
  _pad2: u32,
  _pad3: u32,
}

@group(0) @binding(0) var<uniform> params: SsrParams;
@group(0) @binding(1) var<storage, read> scene_color: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> linear_depth: array<f32>;
@group(0) @binding(3) var<storage, read> hiz_min_depth: array<f32>;
@group(0) @binding(4) var<storage, read> normal_roughness: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> ssr_out: array<vec4<f32>>;

const PI: f32 = 3.141592653589793;

fn ign_noise(p: vec2<f32>, frame: u32) -> f32 {
  let pf = p + vec2<f32>(f32(frame & 63u) * 5.588238);
  return fract(52.9829189 * fract(dot(pf, vec2<f32>(0.06711056, 0.00583715))));
}

fn view_pos_from_uv_depth(uv: vec2<f32>, z_lin: f32) -> vec3<f32> {
  let ndc_x = uv.x * 2.0 - 1.0;
  let ndc_y = 1.0 - uv.y * 2.0;
  let scale = select(z_lin, 1.0, params.orthographic != 0u);
  return vec3<f32>(
    ndc_x * params.tan_half_fov_x * scale,
    ndc_y * params.tan_half_fov_y * scale,
    -z_lin,
  );
}

fn project_view_to_uv_z(vp: vec3<f32>) -> vec3<f32> {
  let z_lin = max(-vp.z, 1e-4);
  let scale = select(z_lin, 1.0, params.orthographic != 0u);
  let ndc_x = vp.x / max(scale * params.tan_half_fov_x, 1e-5);
  let ndc_y = vp.y / max(scale * params.tan_half_fov_y, 1e-5);
  let u = ndc_x * 0.5 + 0.5;
  let v = 0.5 - ndc_y * 0.5;
  return vec3<f32>(u, v, z_lin);
}

// Heitz (2018) GGX Visible Normal Distribution Function (VNDF) importance sample
fn sample_ggx_vndf(ve: vec3<f32>, alpha: f32, u1: f32, u2: f32) -> vec3<f32> {
  let vh = normalize(vec3<f32>(alpha * ve.x, alpha * ve.y, ve.z));
  let lensq = vh.x * vh.x + vh.y * vh.y;
  let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(lensq), lensq > 1e-6);
  let t2 = cross(vh, t1);
  let r = sqrt(max(u1, 0.0));
  let phi = 2.0 * PI * u2;
  let p1 = r * cos(phi);
  var p2 = r * sin(phi);
  let s = 0.5 * (1.0 + vh.z);
  p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * p2;
  let nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
  return normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
}

fn sample_color_bilinear(uv: vec2<f32>) -> vec3<f32> {
  let fx = clamp(uv.x * f32(params.width) - 0.5, 0.0, f32(params.width - 1u));
  let fy = clamp(uv.y * f32(params.height) - 0.5, 0.0, f32(params.height - 1u));
  let x0 = u32(floor(fx));
  let y0 = u32(floor(fy));
  let x1 = min(x0 + 1u, params.width - 1u);
  let y1 = min(y0 + 1u, params.height - 1u);
  let tx = fract(fx);
  let ty = fract(fy);
  let c00 = scene_color[y0 * params.width + x0].rgb;
  let c10 = scene_color[y0 * params.width + x1].rgb;
  let c01 = scene_color[y1 * params.width + x0].rgb;
  let c11 = scene_color[y1 * params.width + x1].rgb;
  return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn load_depth(uv: vec2<f32>) -> f32 {
  let x = u32(clamp(i32(uv.x * f32(params.width)), 0, i32(params.width) - 1));
  let y = u32(clamp(i32(uv.y * f32(params.height)), 0, i32(params.height) - 1));
  return linear_depth[y * params.width + x];
}

fn load_hiz_min(uv: vec2<f32>) -> f32 {
  let hw = max(params.width >> 1u, 1u);
  let hh = max(params.height >> 1u, 1u);
  let x = u32(clamp(i32(uv.x * f32(hw)), 0, i32(hw) - 1));
  let y = u32(clamp(i32(uv.y * f32(hh)), 0, i32(hh) - 1));
  return hiz_min_depth[y * hw + x];
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let idx = gid.y * params.width + gid.x;
  let z0 = linear_depth[idx];
  let nr = normal_roughness[idx];
  let roughness = nr.w;

  if (z0 >= params.far_plane * 0.999 || roughness > params.max_roughness || dot(nr.xyz, nr.xyz) < 1e-4) {
    ssr_out[idx] = vec4<f32>(0.0);
    return;
  }

  let ortho = params.orthographic != 0u;
  let dim = vec2<f32>(f32(params.width), f32(params.height));
  let uv0 = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / dim;
  let pos_v = view_pos_from_uv_depth(uv0, z0);
  let v_dir = select(normalize(-pos_v), vec3<f32>(0.0, 0.0, 1.0), ortho);
  let n_v = normalize(nr.xyz);

  // Build tangent basis around view-space normal for VNDF microfacet sampling
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n_v.z) < 0.999);
  let t_v = normalize(cross(up, n_v));
  let b_v = cross(n_v, t_v);

  var refl_v: vec3<f32>;
  if (roughness < 0.02) {
    refl_v = reflect(-v_dir, n_v);
  } else {
    let ve_local = vec3<f32>(dot(v_dir, t_v), dot(v_dir, b_v), max(dot(v_dir, n_v), 1e-3));
    let u1 = ign_noise(vec2<f32>(gid.xy), params.frame_index);
    let u2 = ign_noise(vec2<f32>(gid.xy) + vec2<f32>(17.0, 31.0), params.frame_index);
    let h_local = sample_ggx_vndf(ve_local, roughness * roughness, u1, u2);
    let h_v = normalize(t_v * h_local.x + b_v * h_local.y + n_v * h_local.z);
    refl_v = reflect(-v_dir, h_v);
  }

  if (dot(refl_v, n_v) <= 0.0) {
    ssr_out[idx] = vec4<f32>(0.0);
    return;
  }

  // Compute screen-space ray end clipped cleanly to near plane
  let ray_len = min(params.far_plane - z0, 40.0);
  var end_v = pos_v + refl_v * ray_len;
  if (-end_v.z < params.near_plane) {
    let t_clip = (-pos_v.z - params.near_plane) / max(refl_v.z, 1e-4);
    if (t_clip <= 1e-4) {
      ssr_out[idx] = vec4<f32>(0.0);
      return;
    }
    end_v = pos_v + refl_v * t_clip;
  }

  // Perspective-correct McGuire & Mara (2014) screen-space raymarch in (u, v, 1/z):
  // every step advances uniformly by ~stride_px across screen space while keeping depth exact.
  let start_proj = project_view_to_uv_z(pos_v);
  let end_proj = project_view_to_uv_z(end_v);
  let start_inv_z = 1.0 / max(start_proj.z, 1e-4);
  let end_inv_z = 1.0 / max(end_proj.z, 1e-4);
  let px_delta = length((end_proj.xy - start_proj.xy) * dim);
  let step_count = clamp(px_delta / max(params.stride_px, 0.5), 4.0, f32(params.max_steps));
  let base_dt = 1.0 / step_count;

  let jitter = ign_noise(vec2<f32>(gid.xy) + vec2<f32>(5.0, 11.0), params.frame_index);
  var t = base_dt * (1.0 + 0.5 * jitter);
  var prev_t = 0.0;
  var hit = false;
  var hit_uv = vec2<f32>(0.0);

  for (var step: u32 = 0u; step < params.max_steps; step = step + 1u) {
    if (t > 1.0) { break; }
    let uv = mix(start_proj.xy, end_proj.xy, t);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { break; }
    let ray_z = select(
      1.0 / max(mix(start_inv_z, end_inv_z, t), 1e-6),
      mix(start_proj.z, end_proj.z, t),
      ortho,
    );

    // Hi-Z coarse empty-space acceleration: if ray is strictly in front of 2x2 cell min depth, advance 2x
    let hiz_z = load_hiz_min(uv);
    if (ray_z < hiz_z - 0.01) {
      prev_t = t;
      t += base_dt * 2.0;
      continue;
    }

    let scene_z = load_depth(uv);
    let diff = ray_z - scene_z;
    if (diff > 0.0 && diff < params.thickness && scene_z < params.far_plane * 0.999) {
      // 4-step binary refinement between [prev_t, t] (1/z for perspective, linear z for ortho)
      var lo = prev_t;
      var hi = t;
      for (var b: u32 = 0u; b < 4u; b = b + 1u) {
        let mid = 0.5 * (lo + hi);
        let muv = mix(start_proj.xy, end_proj.xy, mid);
        let mz = select(
          1.0 / max(mix(start_inv_z, end_inv_z, mid), 1e-6),
          mix(start_proj.z, end_proj.z, mid),
          ortho,
        );
        let sz = load_depth(muv);
        if (mz > sz) { hi = mid; } else { lo = mid; }
      }
      let fuv = mix(start_proj.xy, end_proj.xy, hi);
      let fz = select(
        1.0 / max(mix(start_inv_z, end_inv_z, hi), 1e-6),
        mix(start_proj.z, end_proj.z, hi),
        ortho,
      );
      let final_z = load_depth(fuv);
      let final_diff = fz - final_z;
      if (final_diff >= -0.02 && final_diff < params.thickness && final_z < params.far_plane * 0.999) {
        hit = true;
        hit_uv = fuv;
        break;
      }
    }
    prev_t = t;
    t += base_dt;
  }

  if (!hit) {
    ssr_out[idx] = vec4<f32>(0.0);
    return;
  }

  // Smooth screen-edge fade + roughness attenuation
  let edge_dist = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
  let edge_weight = smoothstep(0.0, max(params.edge_fade, 1e-4), edge_dist);
  let rough_weight = 1.0 - smoothstep(params.max_roughness * 0.6, params.max_roughness, roughness);
  let confidence = clamp(edge_weight * rough_weight, 0.0, 1.0);
  let refl_rgb = sample_color_bilinear(hit_uv);
  ssr_out[idx] = vec4<f32>(refl_rgb, confidence);
}
`;
