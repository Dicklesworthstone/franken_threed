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

/**
 * Single-Pass Downsample (SPD) 4-Mip Conservative Min-Depth Hi-Z Pyramid (`mip1..mip4`).
 * Generates 4 conservative min-depth mips from full-res linear depth `texture_2d<f32>`
 * in ONE compute dispatch using workgroup shared memory (`var<workgroup>`) and
 * 4 `texture_storage_2d<r32float, write>` bindings (within WebGPU's 4-storage-texture baseline!).
 */
export const SPD_HIZ_DEPTH_PYRAMID_WGSL = /* wgsl */ `
struct SpdHizParams {
  src_width: u32,
  src_height: u32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> spd: SpdHizParams;
@group(0) @binding(1) var src_depth: texture_2d<f32>;
@group(0) @binding(2) var hiz_mip1: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var hiz_mip2: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var hiz_mip3: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var hiz_mip4: texture_storage_2d<r32float, write>;

var<workgroup> tile1: array<f32, 64>;
var<workgroup> tile2: array<f32, 16>;
var<workgroup> tile3: array<f32, 4>;

fn load_src(x: u32, y: u32) -> f32 {
  let cx = min(x, spd.src_width - 1u);
  let cy = min(y, spd.src_height - 1u);
  return textureLoad(src_depth, vec2<i32>(i32(cx), i32(cy)), 0).x;
}

@compute @workgroup_size(8, 8, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  if (spd.src_width == 0u || spd.src_height == 0u) { return; }
  let m1_w = max(spd.src_width >> 1u, 1u);
  let m1_h = max(spd.src_height >> 1u, 1u);
  let gx1 = wid.x * 8u + lid.x;
  let gy1 = wid.y * 8u + lid.y;
  let bx = gx1 * 2u;
  let by = gy1 * 2u;
  var d1 = min(
    min(load_src(bx, by), load_src(bx + 1u, by)),
    min(load_src(bx, by + 1u), load_src(bx + 1u, by + 1u)),
  );
  // Conservative NPOT border inclusion for odd source extents
  let odd_x = (spd.src_width & 1u) != 0u && gx1 + 1u == m1_w;
  let odd_y = (spd.src_height & 1u) != 0u && gy1 + 1u == m1_h;
  if (odd_x) {
    d1 = min(d1, min(load_src(bx + 2u, by), load_src(bx + 2u, by + 1u)));
  }
  if (odd_y) {
    d1 = min(d1, min(load_src(bx, by + 2u), load_src(bx + 1u, by + 2u)));
  }
  if (odd_x && odd_y) {
    d1 = min(d1, load_src(bx + 2u, by + 2u));
  }
  tile1[lid.y * 8u + lid.x] = d1;
  if (gx1 < m1_w && gy1 < m1_h) {
    textureStore(hiz_mip1, vec2<i32>(i32(gx1), i32(gy1)), vec4<f32>(d1, 0.0, 0.0, 1.0));
  }
  workgroupBarrier();

  if (lid.x < 4u && lid.y < 4u) {
    let lx = lid.x * 2u;
    let ly = lid.y * 2u;
    let d2 = min(
      min(tile1[ly * 8u + lx], tile1[ly * 8u + lx + 1u]),
      min(tile1[(ly + 1u) * 8u + lx], tile1[(ly + 1u) * 8u + lx + 1u]),
    );
    tile2[lid.y * 4u + lid.x] = d2;
    let m2_w = max(m1_w >> 1u, 1u);
    let m2_h = max(m1_h >> 1u, 1u);
    let gx2 = wid.x * 4u + lid.x;
    let gy2 = wid.y * 4u + lid.y;
    if (gx2 < m2_w && gy2 < m2_h) {
      textureStore(hiz_mip2, vec2<i32>(i32(gx2), i32(gy2)), vec4<f32>(d2, 0.0, 0.0, 1.0));
    }
  }
  workgroupBarrier();

  if (lid.x < 2u && lid.y < 2u) {
    let lx = lid.x * 2u;
    let ly = lid.y * 2u;
    let d3 = min(
      min(tile2[ly * 4u + lx], tile2[ly * 4u + lx + 1u]),
      min(tile2[(ly + 1u) * 4u + lx], tile2[(ly + 1u) * 4u + lx + 1u]),
    );
    tile3[lid.y * 2u + lid.x] = d3;
    let m3_w = max(m1_w >> 2u, 1u);
    let m3_h = max(m1_h >> 2u, 1u);
    let gx3 = wid.x * 2u + lid.x;
    let gy3 = wid.y * 2u + lid.y;
    if (gx3 < m3_w && gy3 < m3_h) {
      textureStore(hiz_mip3, vec2<i32>(i32(gx3), i32(gy3)), vec4<f32>(d3, 0.0, 0.0, 1.0));
    }
  }
  workgroupBarrier();

  if (lid.x == 0u && lid.y == 0u) {
    let d4 = min(min(tile3[0], tile3[1]), min(tile3[2], tile3[3]));
    let m4_w = max(m1_w >> 3u, 1u);
    let m4_h = max(m1_h >> 3u, 1u);
    if (wid.x < m4_w && wid.y < m4_h) {
      textureStore(hiz_mip4, vec2<i32>(i32(wid.x), i32(wid.y)), vec4<f32>(d4, 0.0, 0.0, 1.0));
    }
  }
}
`;

const HDR_KNEE_WGSL = /* wgsl */ `
fn limited_hdr(rgb: vec3f) -> vec3f {
  let l = dot(rgb, vec3f(0.2126, 0.7152, 0.0722));
  if (l <= 16.0) { return rgb; }
  return rgb * ((32.0 - 256.0 / l) / l);
}
`;

// One workgroup owns a complete mip-4 footprint. The last group may own
// up to 15 x 15 mip-1 texels when every intermediate extent is odd.
// Fold the extra child into the final parent at each reduction, including
// the transition to a single row or column. No cross-group reads.
export const SPD_HDR_KARIS_PYRAMID_WGSL = /* wgsl */ `
${HDR_KNEE_WGSL}
struct HdrParams { reserved: array<vec4u, 3>, config: vec4u, projection: vec4f }
@group(0) @binding(0) var<uniform> hdr: HdrParams;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst1: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var dst2: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var dst3: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var dst4: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var emission: texture_2d<f32>;
@group(0) @binding(7) var bilinear: sampler;
var<workgroup> tile: array<vec3f, 256>;

fn half_size(size: vec2u) -> vec2u { return max(size / 2u, vec2u(1)); }
fn block_end(p: vec2u, size: vec2u) -> vec2u {
  return select(2u * (p + 1u), size, p + 1u == half_size(size));
}
fn tile_id(p: vec2u) -> u32 { return p.y * 16u + p.x; }
fn reduce_tile(origin: vec2u, span: vec2u, stride: u32) -> vec3f {
  var sum = vec3f(0);
  for (var y = 0u; y < span.y; y++) {
    for (var x = 0u; x < span.x; x++) {
      sum += tile[tile_id(origin + vec2u(x,y) * stride)];
    }
  }
  return sum / f32(span.x * span.y);
}
fn first_level(p: vec2u, size: vec2u) -> vec3f {
  let end = block_end(p, size);
  var sum = vec4f(0);
  let extent = select(hdr.config.yz, size, (hdr.config.x & 4u) != 0u);
  for (var y = p.y * 2u; y < end.y; y++) {
    for (var x = p.x * 2u; x < end.x; x++) {
      let pixel = clamp((vec2f(f32(x), f32(y)) + 0.5) * vec2f(extent) / vec2f(size),
                        vec2f(0.5), vec2f(extent) - 0.5);
      var c = textureSampleLevel(src, bilinear, pixel / vec2f(textureDimensions(src)), 0.0).rgb;
      if ((hdr.config.x & 8u) != 0u) {
        c += textureSampleLevel(emission, bilinear, pixel / vec2f(textureDimensions(emission)), 0.0).rgb;
      }
      c = max(c, vec3f(0));
      sum += vec4f(c, 1.0) / (1.0 + dot(c, vec3f(0.2126, 0.7152, 0.0722)));
    }
  }
  return limited_hdr(sum.rgb / sum.w);
}

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let size = vec2u(hdr.projection.zw);
  let d1 = half_size(size);
  let d2 = half_size(d1);
  let d3 = half_size(d2);
  let d4 = half_size(d3);
  let base = group.xy * 8u;
  let last = group.xy + 1u == d4;
  let span = select(vec2u(8), d1 - base, last);
  for (var y = local.y; y < span.y; y += 8u) {
    for (var x = local.x; x < span.x; x += 8u) {
      let q = vec2u(x,y);
      let color = first_level(base + q, size);
      tile[tile_id(q)] = color;
      // Consumers sample only RGB. Store 1 + 3/4 of a binary16 ULP in
      // alpha to distinguish nearest rounding from truncation on writes.
      textureStore(dst1, base + q, vec4f(color, 1.000732421875));
    }
  }
  workgroupBarrier();
  // Each parent overwrites its own first child after reading the block.
  // Siblings read disjoint blocks, so a single barrier per level suffices.
  let p2 = group.xy * 4u + local.xy;
  if (hdr.config.w >= 2u && all(local.xy < select(vec2u(4), d2 - group.xy * 4u, last))) {
    let q = local.xy * 2u;
    let color = reduce_tile(q, block_end(p2, d1) - p2 * 2u, 1u);
    tile[tile_id(q)] = color;
    textureStore(dst2, p2, vec4f(color, 1));
  }
  workgroupBarrier();
  let p3 = group.xy * 2u + local.xy;
  if (hdr.config.w >= 3u && all(local.xy < select(vec2u(2), d3 - group.xy * 2u, last))) {
    let q = local.xy * 4u;
    let color = reduce_tile(q, block_end(p3, d2) - p3 * 2u, 2u);
    tile[tile_id(q)] = color;
    textureStore(dst3, p3, vec4f(color, 1));
  }
  workgroupBarrier();
  if (hdr.config.w >= 4u && all(local.xy == vec2u(0))) {
    let color = reduce_tile(vec2u(0), block_end(group.xy, d3) - group.xy * 2u, 4u);
    textureStore(dst4, group.xy, vec4f(color, 1));
  }
}

// The second dispatch reads only the published mip-4 view.
@compute @workgroup_size(3,3)
fn tail(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let size = textureDimensions(src);
  let span = block_end(group.xy, half_size(size)) - group.xy * 2u;
  if (all(local.xy < span)) {
    let p = group.xy * 2u + local.xy;
    let end = block_end(p, size);
    var sum = vec3f(0);
    for (var y = p.y * 2u; y < end.y; y++) {
      for (var x = p.x * 2u; x < end.x; x++) {
        sum += textureLoad(src, vec2u(x,y), 0).rgb;
      }
    }
    let count = end - p * 2u;
    let color = sum / f32(count.x * count.y);
    tile[tile_id(local.xy)] = color;
    textureStore(dst1, p, vec4f(color, 1));
  }
  workgroupBarrier();
  if (hdr.config.w >= 6u && all(local.xy == vec2u(0))) {
    textureStore(dst2, group.xy, vec4f(reduce_tile(vec2u(0), span, 1u), 1));
  }
}
`;

/**
 * Half-Resolution Texture-Native Multi-Mip Hi-Z Glossy SSR (4x fewer rays + hardware bilinear sampler!).
 * Reads `scene_color` via hardware `linear_sampler`, multi-mip SPD Hi-Z (`hiz_mip1` & `hiz_mip2`),
 * and `normal_material` (`octNormal.xy` when `orthographic` bit 1 is set, else `xyz` normal + `w` roughness).
 */
function buildHizSsrHalfResTexWgsl(v15 = false) {
  return /* wgsl */ `
${HDR_KNEE_WGSL}
struct SsrParams {
  width: u32,          // half-res width
  height: u32,         // half-res height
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
  flags: u32,          // bit0=orthographic, bit1=octahedralNormal, bit2=reprojectPrevHdr, bit3=addEmissive
  full_width: u32,
  full_height: u32,
  levels: u32,
  proj_offset_x: f32,
  proj_offset_y: f32,
  radiance_size: vec2f,
}

@group(0) @binding(0) var<uniform> params: SsrParams;
@group(0) @binding(1) var scene_color: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
@group(0) @binding(3) var hiz_mip1: texture_2d<f32>;
@group(0) @binding(4) var hiz_mip2: texture_2d<f32>;
@group(0) @binding(5) var normal_material: texture_2d<f32>;
@group(0) @binding(6) var linear_sampler: sampler;
@group(0) @binding(7) var ssr_half_out: texture_storage_2d<rgba16float, write>;${v15 ? `
// A reset needs current emission, a valid history needs motion instead.
@group(0) @binding(8) var motion_or_emission: texture_2d<f32>;` : ''}
@group(0) @binding(${v15 ? 9 : 8}) var radiance_mips: texture_2d<f32>;

// Compare in the G-buffer's precision. An authored 0.35 rounds up in rgba16float.
const GLOSSY_LIMIT: f32 = 0.35009765625;

fn reflection_lod(roughness: f32, distance_to_hit: f32, hit_depth: f32) -> f32 {
  if (roughness < 0.03 || roughness > GLOSSY_LIMIT) { return 0.0; }
  // The median GGX microfacet slope is alpha. Reflection doubles its
  // angle. Project that cone's diameter at the hit, in radiance pixels.
  let alpha = roughness * roughness;
  let slope = 2.0 * alpha / (1.0 - alpha * alpha);
  let scale = select(max(hit_depth, 1e-4), 1.0, (params.flags & 1u) != 0u);
  let px = params.radiance_size / max(abs(vec2f(params.tan_half_fov_x, params.tan_half_fov_y)), vec2f(1e-5));
  return clamp(log2(max(1.0, slope * distance_to_hit * max(px.x, px.y) / scale)), 0.0, f32(params.levels));
}

const PI: f32 = 3.141592653589793;

fn oct_wrap_ssr(v: vec2<f32>) -> vec2<f32> {
  return (vec2<f32>(1.0) - abs(v.yx)) * vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

fn oct_decode_ssr(e: vec2<f32>) -> vec3<f32> {
  var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) {
    let w = oct_wrap_ssr(n.xy);
    n.x = w.x; n.y = w.y;
  }
  let len = length(n);
  return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len > 1e-6);
}

fn ign_noise(p: vec2<f32>, frame: u32) -> f32 {
  let pf = p + vec2<f32>(f32(frame & 63u) * 5.588238);
  return fract(52.9829189 * fract(dot(pf, vec2<f32>(0.06711056, 0.00583715))));
}

fn view_pos_from_uv_depth(uv: vec2<f32>, z_lin: f32) -> vec3<f32> {
  let ndc_x = uv.x * 2.0 - 1.0;
  let ndc_y = 1.0 - uv.y * 2.0;
  let scale = select(z_lin, 1.0, (params.flags & 1u) != 0u);
  return vec3<f32>(
    (ndc_x * params.tan_half_fov_x + params.proj_offset_x) * scale,
    (ndc_y * params.tan_half_fov_y + params.proj_offset_y) * scale,
    -z_lin,
  );
}

fn project_view_to_uv_z(vp: vec3<f32>) -> vec3<f32> {
  let z_lin = max(-vp.z, 1e-4);
  let scale = select(z_lin, 1.0, (params.flags & 1u) != 0u);
  let ndc_x = (vp.x / max(scale, 1e-5) - params.proj_offset_x) / max(params.tan_half_fov_x, 1e-5);
  let ndc_y = (vp.y / max(scale, 1e-5) - params.proj_offset_y) / max(params.tan_half_fov_y, 1e-5);
  return vec3<f32>(ndc_x * 0.5 + 0.5, 0.5 - ndc_y * 0.5, z_lin);
}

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

fn load_depth_uv(tex: texture_2d<f32>, uv: vec2<f32>) -> f32 {
  let tex_dims = vec2<i32>(textureDimensions(tex));
  let dims = vec2<i32>(
    select(tex_dims.x, i32(params.full_width), params.full_width > 0u),
    select(tex_dims.y, i32(params.full_height), params.full_height > 0u),
  );
  let c = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), max(dims - vec2<i32>(1), vec2<i32>(0)));
  return textureLoad(tex, c, 0).x;
}

fn load_hiz_uv(tex: texture_2d<f32>, uv: vec2<f32>, active_dims: vec2<i32>) -> f32 {
  let max_c = max(min(active_dims, vec2<i32>(textureDimensions(tex))) - vec2<i32>(1), vec2<i32>(0));
  let c = clamp(vec2<i32>(uv * vec2<f32>(active_dims)), vec2<i32>(0), max_c);
  return textureLoad(tex, c, 0).x;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let out_coord = vec2<i32>(gid.xy);
  let raw_dims = vec2<i32>(textureDimensions(linear_depth));
  let full_dims = vec2<i32>(
    select(raw_dims.x, i32(params.full_width), params.full_width > 0u),
    select(raw_dims.y, i32(params.full_height), params.full_height > 0u),
  );
  let hiz1_dims = max(vec2<i32>(i32(u32(full_dims.x) >> 1u), i32(u32(full_dims.y) >> 1u)), vec2<i32>(1));
  let hiz2_dims = max(vec2<i32>(i32(u32(hiz1_dims.x) >> 1u), i32(u32(hiz1_dims.y) >> 1u)), vec2<i32>(1));
  let full_coord = clamp(out_coord * 2 + vec2<i32>(i32(params.frame_index & 1u), i32((params.frame_index >> 1u) & 1u)), vec2<i32>(0), full_dims - vec2<i32>(1));
  let z0 = textureLoad(linear_depth, full_coord, 0).x;
  let nm = textureLoad(normal_material, full_coord, 0);
  let is_oct = (params.flags & 2u) != 0u;
  let roughness = select(nm.w, nm.z, is_oct);
  let n_v = select(
    normalize(select(vec3<f32>(0.0, 0.0, 1.0), nm.xyz, dot(nm.xyz, nm.xyz) > 1e-6)),
    oct_decode_ssr(nm.xy),
    is_oct,
  );

  if (z0 >= params.far_plane * 0.999 || roughness > params.max_roughness) {
    textureStore(ssr_half_out, out_coord, vec4<f32>(0.0));
    return;
  }

  let ortho = (params.flags & 1u) != 0u;
  let dim_f = vec2<f32>(full_dims);
  let uv0 = (vec2<f32>(full_coord) + vec2<f32>(0.5)) / dim_f;
  let pos_v = view_pos_from_uv_depth(uv0, z0);
  let v_dir = select(normalize(-pos_v), vec3<f32>(0.0, 0.0, 1.0), ortho);

  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n_v.z) < 0.999);
  let t_v = normalize(cross(up, n_v));
  let b_v = cross(n_v, t_v);
  var refl_v: vec3<f32>;
  if (roughness <= GLOSSY_LIMIT) {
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
    textureStore(ssr_half_out, out_coord, vec4<f32>(0.0));
    return;
  }

  let ray_len = min(params.far_plane - z0, 40.0);
  var end_v = pos_v + refl_v * ray_len;
  if (-end_v.z < params.near_plane) {
    let t_clip = (-pos_v.z - params.near_plane) / max(refl_v.z, 1e-4);
    if (t_clip <= 1e-4) {
      textureStore(ssr_half_out, out_coord, vec4<f32>(0.0));
      return;
    }
    end_v = pos_v + refl_v * t_clip;
  }

  let start_proj = project_view_to_uv_z(pos_v);
  let end_proj = project_view_to_uv_z(end_v);
  let start_inv_z = 1.0 / max(start_proj.z, 1e-4);
  let end_inv_z = 1.0 / max(end_proj.z, 1e-4);
  // Spend the ray budget on its visible segment. In a narrow frustum even
  // the first untrimmed step can overshoot the entire reflecting surface.
  let delta = end_proj.xy - start_proj.xy;
  let edge = select(start_proj.xy, 1.0 - start_proj.xy, delta > vec2f(0));
  let exit_t = edge / max(abs(delta), vec2f(1e-8));
  let last_t = min(1.0, min(exit_t.x, exit_t.y));
  let px_delta = length(delta * dim_f);
  let step_count = clamp(last_t * px_delta / max(params.stride_px, 0.5), 4.0, f32(params.max_steps));
  let base_dt = last_t / step_count;
  // Cap coarse Hi-Z empty-space skips to each mip level's actual screen-space cell width
  // so steep rays cannot tunnel straight through thin columns, mullions, or railings.
  let safe_px_delta = max(px_delta, 1e-4);
  let mip2_dt = min(base_dt * 4.0, max(base_dt, 4.0 / safe_px_delta));
  let mip1_dt = min(base_dt * 2.0, max(base_dt, 2.0 / safe_px_delta));

  let jitter = select(0.0, ign_noise(vec2<f32>(gid.xy) + vec2<f32>(5.0, 11.0), params.frame_index), roughness > GLOSSY_LIMIT);
  var t = base_dt * (1.0 + 0.5 * jitter);
  var prev_t = 0.0;
  var hit = false;
  var hit_uv = vec2<f32>(0.0);

  for (var step: u32 = 0u; step < params.max_steps; step = step + 1u) {
    if (t > 1.0) { break; }
    let uv = mix(start_proj.xy, end_proj.xy, t);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { break; }
    let ray_z = select(1.0 / max(mix(start_inv_z, end_inv_z, t), 1e-6), mix(start_proj.z, end_proj.z, t), ortho);

    // Multi-level SPD Hi-Z empty-space skipping bounded to cell widths & active sub-rect
    let z_mip2 = load_hiz_uv(hiz_mip2, uv, hiz2_dims);
    if (ray_z < z_mip2 - 0.02) {
      prev_t = t;
      t += mip2_dt;
      continue;
    }
    let z_mip1 = load_hiz_uv(hiz_mip1, uv, hiz1_dims);
    if (ray_z < z_mip1 - 0.01) {
      prev_t = t;
      t += mip1_dt;
      continue;
    }

    let scene_z = load_depth_uv(linear_depth, uv);
    let diff = ray_z - scene_z;
    if (diff > 0.0 && diff < params.thickness && scene_z < params.far_plane * 0.999) {
      var lo = prev_t;
      var hi = t;
      // Retain the four depth refinements and resolve long steps to half
      // a pixel so sharp emitters survive a high-resolution mirror hit.
      for (var b: u32 = 0u; b < 12u; b = b + 1u) {
        if (b >= 4u && (hi - lo) * px_delta <= 0.5) { break; }
        let mid = 0.5 * (lo + hi);
        let muv = mix(start_proj.xy, end_proj.xy, mid);
        let mz = select(1.0 / max(mix(start_inv_z, end_inv_z, mid), 1e-6), mix(start_proj.z, end_proj.z, mid), ortho);
        if (mz > load_depth_uv(linear_depth, muv)) { hi = mid; } else { lo = mid; }
      }
      let fuv = mix(start_proj.xy, end_proj.xy, hi);
      let fz = select(1.0 / max(mix(start_inv_z, end_inv_z, hi), 1e-6), mix(start_proj.z, end_proj.z, hi), ortho);
      let final_z = load_depth_uv(linear_depth, fuv);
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
    textureStore(ssr_half_out, out_coord, vec4<f32>(0.0));
    return;
  }
  let edge_dist = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
  let edge_weight = smoothstep(0.0, max(params.edge_fade, 1e-4), edge_dist);
  let rough_weight = 1.0 - smoothstep(params.max_roughness * 0.6, params.max_roughness, roughness);
  // Backface-hit fade: attenuate rays striking the hidden reverse face of thin walls
  let hit_coord = clamp(vec2<i32>(hit_uv * dim_f), vec2<i32>(0), full_dims - vec2<i32>(1));
  let hit_nm = textureLoad(normal_material, hit_coord, 0);
  let hit_n = select(
    normalize(select(vec3<f32>(0.0, 0.0, 1.0), hit_nm.xyz, dot(hit_nm.xyz, hit_nm.xyz) > 1e-6)),
    oct_decode_ssr(hit_nm.xy),
    is_oct,
  );
  let backface_weight = 1.0 - smoothstep(-0.1, 0.35, dot(hit_n, refl_v));
  var confidence = clamp(edge_weight * rough_weight * backface_weight, 0.0, 1.0);
  // Hardware bilinear texture fetch (zero manual 4-tap software interpolation!)
${v15 ? `  var sample_uv = hit_uv;
  let use_reproj_color = (params.flags & 4u) != 0u;
  if (use_reproj_color) {
    let hit_vel = textureLoad(motion_or_emission, hit_coord, 0).xy;
    sample_uv = hit_uv - hit_vel;
    if (sample_uv.x < 0.0 || sample_uv.x > 1.0 || sample_uv.y < 0.0 || sample_uv.y > 1.0) {
      confidence = 0.0;
    }
  }
  let color_tex_dim = vec2<f32>(textureDimensions(scene_color));
  let clamped_color_sub_uv = clamp(
    (sample_uv * dim_f) / color_tex_dim,
    vec2<f32>(0.5) / color_tex_dim,
    max(dim_f - vec2<f32>(0.5), vec2<f32>(0.5)) / color_tex_dim,
  );
  let color_fetch_uv = select(clamped_color_sub_uv, clamp(sample_uv, vec2<f32>(0.0), vec2<f32>(1.0)), use_reproj_color);
  var refl_rgb = max(textureSampleLevel(scene_color, linear_sampler, color_fetch_uv, 0.0).rgb, vec3<f32>(0.0));
  if ((params.flags & 8u) != 0u) {
    let em_dim = vec2<f32>(textureDimensions(motion_or_emission));
    let em_uv = clamp(
      (hit_uv * dim_f) / em_dim,
      vec2<f32>(0.5) / em_dim,
      max(dim_f - vec2<f32>(0.5), vec2<f32>(0.5)) / em_dim,
    );
    refl_rgb += max(textureSampleLevel(motion_or_emission, linear_sampler, em_uv, 0.0).rgb, vec3<f32>(0.0));
  }
` : `  let color_tex_dim = vec2<f32>(textureDimensions(scene_color));
  let color_fetch_uv = clamp(
    (hit_uv * dim_f) / color_tex_dim,
    vec2<f32>(0.5) / color_tex_dim,
    max(dim_f - vec2<f32>(0.5), vec2<f32>(0.5)) / color_tex_dim,
  );
  let sample_uv = hit_uv;
  var refl_rgb = max(textureSampleLevel(scene_color, linear_sampler, color_fetch_uv, 0.0).rgb, vec3<f32>(0.0));
`}  let hit_depth = textureLoad(linear_depth, hit_coord, 0).x;
  let lod = reflection_lod(roughness, distance(pos_v, view_pos_from_uv_depth(hit_uv, hit_depth)), hit_depth);
  refl_rgb = limited_hdr(refl_rgb);
  if (lod > 0.0) {
    // Level zero is borrowed from the source. The texture starts at level
    // one, so only the first interval needs an explicit interpolation.
    let filtered = textureSampleLevel(radiance_mips, linear_sampler, sample_uv, max(lod - 1.0, 0.0));
    refl_rgb = mix(refl_rgb, filtered.rgb, min(lod, 1.0));
  }
  textureStore(ssr_half_out, out_coord, vec4<f32>(refl_rgb, confidence));
}
`;
}

export const HIZ_SSR_HALF_RES_TEX_WGSL = buildHizSsrHalfResTexWgsl(false);
export const HIZ_SSR_HALF_RES_V15_WGSL = buildHizSsrHalfResTexWgsl(true);

/**
 * Depth + Normal Edge-Preserving Bilateral Upsample from half-resolution SSR/SSGI
 * texture (`rgba16float`) to full resolution (`rgba16float`) without silhouette bleed.
 */
export const BILATERAL_HALF_TO_FULL_UPSAMPLE_WGSL = bilateralUpsampleWgsl(false);
export function bilateralUpsampleWgsl(paired, resolveProbes = false) {
  return /* wgsl */ `
struct UpsampleParams {
  full_width: u32,
  full_height: u32,
  half_width: u32,
  half_height: u32,
  depth_sigma: f32,
  normal_power: f32,
  flags: u32,       // bit0=octahedralNormal, bit1=roughnessAware
  sky_far: f32,
}

@group(0) @binding(0) var<uniform> up: UpsampleParams;
@group(0) @binding(1) var half_src: texture_2d<f32>;
@group(0) @binding(2) var full_depth: texture_2d<f32>;
@group(0) @binding(3) var half_depth: texture_2d<f32>;
@group(0) @binding(4) var full_normal: texture_2d<f32>;
@group(0) @binding(5) var full_out: texture_storage_2d<rgba16float, write>;${paired ? `
@group(0) @binding(6) var bent_src: texture_2d<f32>;
@group(0) @binding(7) var bent_out: texture_storage_2d<rgba16float, write>;` : ''}

fn oct_wrap_up(v: vec2<f32>) -> vec2<f32> {
  return (vec2<f32>(1.0) - abs(v.yx)) * vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

fn decode_n_up(nm: vec4<f32>, is_oct: bool) -> vec3<f32> {
  if (is_oct) {
    var n = vec3<f32>(nm.x, nm.y, 1.0 - abs(nm.x) - abs(nm.y));
    if (n.z < 0.0) {
      let w = oct_wrap_up(n.xy);
      n.x = w.x; n.y = w.y;
    }
    let len = length(n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len > 1e-6);
  }
  let len = length(nm.xyz);
  return select(vec3<f32>(0.0, 0.0, 1.0), nm.xyz / len, len > 1e-6);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= up.full_width || gid.y >= up.full_height) { return; }
  let fc = vec2<i32>(gid.xy);
  let z_c = textureLoad(full_depth, fc, 0).x;
  if (up.sky_far > 0.0 && z_c >= up.sky_far * 0.995) { return; }
  let is_oct = (up.flags & 1u) != 0u;
  let rough_aware = (up.flags & 2u) != 0u;
  let nm_c = textureLoad(full_normal, fc, 0);
  let n_c = decode_n_up(nm_c, is_oct);
  let r_c = select(nm_c.w, nm_c.z, is_oct);

  let half_pos = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * 0.5 - vec2<f32>(0.5);
  let base_h = vec2<i32>(floor(half_pos));
  let frac = clamp(half_pos - vec2<f32>(base_h), vec2<f32>(0.0), vec2<f32>(1.0));
  let h_max = vec2<i32>(i32(up.half_width) - 1, i32(up.half_height) - 1);
  let f_max = vec2<i32>(i32(up.full_width) - 1, i32(up.full_height) - 1);

  let offsets = array<vec2<i32>, 4>(
    vec2<i32>(0, 0), vec2<i32>(1, 0),
    vec2<i32>(0, 1), vec2<i32>(1, 1),
  );
  let bweights = array<f32, 4>(
    (1.0 - frac.x) * (1.0 - frac.y),
    frac.x * (1.0 - frac.y),
    (1.0 - frac.x) * frac.y,
    frac.x * frac.y,
  );

  var accum = vec4<f32>(0.0);${paired ? '\n  var bent = vec4<f32>(0.0);' : ''}
  var wsum = 0.0;
  let inv_sigma = 1.0 / max(up.depth_sigma * max(z_c, 0.25), 1e-4);
  for (var i: u32 = 0u; i < 4u; i = i + 1u) {
    let hc = clamp(base_h + offsets[i], vec2<i32>(0), h_max);
    let z_s = textureLoad(half_depth, hc, 0).x;
    let dz = abs(z_c - z_s) * inv_sigma;
    let wz = exp(-min(dz * dz, 20.0));
    let nm_s = textureLoad(full_normal, clamp(hc * 2, vec2<i32>(0), f_max), 0);
    let n_s = decode_n_up(nm_s, is_oct);
    let wn = pow(max(dot(n_c, n_s), 0.0), max(up.normal_power, 1.0));
    let r_s = select(nm_s.w, nm_s.z, is_oct);
    let wr = select(1.0, exp(-abs(r_c - r_s) * 10.0), rough_aware);
    let w = max(bweights[i] * wz * wn * wr, 1e-5);
    accum += textureLoad(half_src, hc, 0) * w;${paired ? '\n    bent += textureLoad(bent_src, hc, 0) * w;' : ''}
    wsum += w;
  }
  let result = accum / max(wsum, 1e-5);
  textureStore(full_out, fc, ${resolveProbes ? 'rp_mix(gid, z_c, nm_c, rp_store(result))' : 'result'});${paired ? '\n  textureStore(bent_out, fc, bent / max(wsum, 1e-5));' : ''}
}
`;
}
