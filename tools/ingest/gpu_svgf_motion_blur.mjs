/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) SVGF-Lite Spatiotemporal
 * Denoiser (Temporal Moments + Variance-Guided 2-Pass À-Trous Wavelet), McGuire
 * `TileMax` / `NeighborMax` Silhouette-Safe Motion Blur, and Luminance-Adaptive
 * Deep-Shadow Micro-Grain (`F3D-VQ2.22`).
 *
 * Strictly inactive under `--visual-preset parity` (`isParity: false, allowParityBenchmarkClaim: false`).
 * Core WebGPU 1.0 legal (`rgba16float` storage textures everywhere — universally supported on
 * Chrome Dawn Metal-3 and Safari WebKit Metal without optional storage-format extensions).
 */

export const SVGF_MOTION_BLUR_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  motionTileSize: 16,
  motionEarlyOutThresholdPx: 1.25,
  defaultAtrousPasses: 2,
  mobileScaleAtrousThreshold: 0.70,
  presets: Object.freeze(['studio', 'cinematic']),
});

/**
 * Pure reference SVGF-lite À-Trous edge-stopping weight matching `SVGF_ATROUS_WAVELET_WGSL`.
 * Preserves sharp depth silhouettes, 90-degree normal corners, roughness boundaries, and
 * high-confidence luminance detail while smoothing noisy high-variance regions.
 */
export function computeAtrousEdgeWeight({
  zCenter,
  zSample,
  nCenter,
  nSample,
  rCenter = 0.5,
  rSample = 0.5,
  lumaCenter = 0.0,
  lumaSample = 0.0,
  varianceCenter = 0.0,
  phiZ = 0.06,
  normalPower = 32.0,
  phiL = 4.0,
}) {
  const dz = Math.abs(zCenter - zSample) / Math.max(phiZ * Math.max(zCenter, 0.25), 1e-4);
  const wz = Math.exp(-Math.min(dz * dz, 20.0));
  const ndot = Math.max(0.0, nCenter[0] * nSample[0] + nCenter[1] * nSample[1] + nCenter[2] * nSample[2]);
  const wn = Math.pow(ndot, Math.max(normalPower, 1.0));
  const wr = Math.exp(-Math.abs(rCenter - rSample) * 10.0);
  const sigmaL = Math.sqrt(Math.max(varianceCenter, 1e-5));
  const dl = Math.abs(lumaCenter - lumaSample) / Math.max(phiL * sigmaL + 1e-3, 1e-3);
  const wl = Math.exp(-Math.min(dl, 20.0));
  return wz * wn * wr * wl;
}

/**
 * Pure reference McGuire `TileMax` / `NeighborMax` tile classification.
 * Static tiles (`maxSpeedPx < thresholdPx`) early-exit uniformly with zero gather taps!
 */
export function classifyMotionTileEarlyOut(
  velocitiesPx,
  thresholdPx = SVGF_MOTION_BLUR_POLICY.motionEarlyOutThresholdPx,
) {
  let maxSpeed = 0;
  let domVx = 0, domVy = 0;
  for (let i = 0; i < velocitiesPx.length; i++) {
    const [vx, vy] = velocitiesPx[i];
    const spd = Math.hypot(vx, vy);
    if (spd > maxSpeed) {
      maxSpeed = spd;
      domVx = vx;
      domVy = vy;
    }
  }
  return {
    dominantVelocityPx: [domVx, domVy],
    maxSpeedPx: maxSpeed,
    earlyOut: maxSpeed < thresholdPx,
  };
}

/**
 * Pure reference luminance-adaptive deep-shadow micro-grain mask (`F3D-VQ2.22`).
 * Strictly restricted to deep shadows (`luma < 0.14`); zero in midtones & highlights!
 */
export function computeShadowMicroGrainWeight(luma) {
  if (!Number.isFinite(luma) || luma >= 0.14) return 0.0;
  const t = Math.max(0.0, Math.min(1.0, (0.14 - Math.max(luma, 0.0)) / (0.14 - 0.01)));
  return t * t * (3.0 - 2.0 * t);
}

/**
 * SVGF-Lite Pass 1: Temporal Moments Update (`rgba16float` = `(mean_luma, mean_luma^2, history_len, variance)`).
 * Tracks per-pixel temporal moments across frames, resetting cleanly on disocclusion / `effectiveReset`
 * and boosting spatial 3x3 variance when `history_len < 4` so disoccluded areas denoise smoothly.
 */
export const SVGF_TEMPORAL_MOMENTS_WGSL = /* wgsl */ `
struct SvgfMomentParams {
  half_width: u32,
  half_height: u32,
  full_width: u32,
  full_height: u32,
  prev_half_width: u32,
  prev_half_height: u32,
  reset_history: u32,
  _pad0: u32,
}

@group(0) @binding(0) var<uniform> mp: SvgfMomentParams;
@group(0) @binding(1) var signal_tex: texture_2d<f32>;
@group(0) @binding(2) var moments_prev: texture_2d<f32>;
@group(0) @binding(3) var velocity_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var moments_out: texture_storage_2d<rgba16float, write>;

fn svgf_luma(c: vec3<f32>) -> f32 {
  // Clamp luminance to <= 200.0 so l^2 <= 40000 stays strictly finite inside rgba16float moments (max 65504)!
  return min(dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722)), 200.0);
}

// A valid history of four or more samples uses temporal variance alone.
fn spatial_variance(c: vec2<i32>) -> f32 {
  let max_c = vec2<i32>(i32(mp.half_width) - 1, i32(mp.half_height) - 1);
  var sp_m1 = 0.0;
  var sp_m2 = 0.0;
  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let l = svgf_luma(textureLoad(signal_tex, clamp(c + vec2<i32>(dx, dy), vec2<i32>(0), max_c), 0).rgb);
      sp_m1 += l;
      sp_m2 += l * l;
    }
  }
  sp_m1 /= 9.0;
  sp_m2 /= 9.0;
  return max(sp_m2 - sp_m1 * sp_m1, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= mp.half_width || gid.y >= mp.half_height) { return; }
  let c = vec2<i32>(gid.xy);
  let cur_l = svgf_luma(textureLoad(signal_tex, c, 0).rgb);
  if (mp.reset_history != 0u) {
    textureStore(moments_out, c, vec4<f32>(cur_l, cur_l * cur_l, 1.0, max(spatial_variance(c), 0.002)));
    return;
  }

  let hdim = vec2<f32>(f32(mp.half_width), f32(mp.half_height));
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / hdim;
  let full_dim = vec2<i32>(
    select(i32(textureDimensions(velocity_tex).x), i32(mp.full_width), mp.full_width > 0u),
    select(i32(textureDimensions(velocity_tex).y), i32(mp.full_height), mp.full_height > 0u),
  );
  let vc = clamp(vec2<i32>(uv * vec2<f32>(full_dim)), vec2<i32>(0), max(full_dim - vec2<i32>(1), vec2<i32>(0)));
  let vel = textureLoad(velocity_tex, vc, 0).xy;
  let prev_uv = uv - vel;
  if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
    textureStore(moments_out, c, vec4<f32>(cur_l, cur_l * cur_l, 1.0, max(spatial_variance(c), 0.002)));
    return;
  }

  let hist_tex_dim = vec2<f32>(textureDimensions(moments_prev));
  let prev_hdim = vec2<f32>(
    f32(select(mp.half_width, mp.prev_half_width, mp.prev_half_width > 0u)),
    f32(select(mp.half_height, mp.prev_half_height, mp.prev_half_height > 0u)),
  );
  let hmin = vec2<f32>(0.5) / hist_tex_dim;
  let hmax = max(prev_hdim - vec2<f32>(0.5), vec2<f32>(0.5)) / hist_tex_dim;
  let hist_uv = clamp((prev_uv * prev_hdim) / hist_tex_dim, hmin, hmax);
  let prev = textureSampleLevel(moments_prev, linear_sampler, hist_uv, 0.0);

  let hist_len = min(prev.z + 1.0, 32.0);
  let alpha = max(1.0 / max(hist_len, 1.0), 0.14);
  let m1 = mix(prev.x, cur_l, alpha);
  let m2 = mix(prev.y, cur_l * cur_l, alpha);
  var eff_var = max(m2 - m1 * m1, 0.0);
  if (hist_len < 4.0) { eff_var = max(eff_var, spatial_variance(c)); }
  textureStore(moments_out, c, vec4<f32>(m1, m2, hist_len, eff_var));
}
`;

/**
 * SVGF-Lite Pass 2: Edge-Stopped Variance-Guided 3x3 À-Trous Wavelet Iteration (`step_size = 1, 2`).
 * Edge-stopped by half-res linear depth, full-res octahedral/cartesian normal dot-power,
 * material roughness similarity, and temporal luminance variance.
 */
export const SVGF_ATROUS_WAVELET_WGSL = /* wgsl */ `
struct SvgfAtrousParams {
  half_width: u32,
  half_height: u32,
  full_width: u32,
  full_height: u32,
  step_size: u32,
  flags: u32,       // bit0=octahedralNormal
  phi_z: f32,
  phi_l: f32,
}

@group(0) @binding(0) var<uniform> ap: SvgfAtrousParams;
@group(0) @binding(1) var signal_in: texture_2d<f32>;
@group(0) @binding(2) var moments_in: texture_2d<f32>;
@group(0) @binding(3) var half_depth: texture_2d<f32>;
@group(0) @binding(4) var full_normal: texture_2d<f32>;
@group(0) @binding(5) var signal_out: texture_storage_2d<rgba16float, write>;

fn oct_wrap_sv(v: vec2<f32>) -> vec2<f32> {
  return (vec2<f32>(1.0) - abs(v.yx)) * vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

fn decode_n_sv(nm: vec4<f32>, is_oct: bool) -> vec3<f32> {
  if (is_oct) {
    var n = vec3<f32>(nm.x, nm.y, 1.0 - abs(nm.x) - abs(nm.y));
    if (n.z < 0.0) {
      let w = oct_wrap_sv(n.xy);
      n.x = w.x; n.y = w.y;
    }
    let len = length(n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len > 1e-6);
  }
  let len = length(nm.xyz);
  return select(vec3<f32>(0.0, 0.0, 1.0), nm.xyz / len, len > 1e-6);
}

fn sv_luma(c: vec3<f32>) -> f32 {
  return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= ap.half_width || gid.y >= ap.half_height) { return; }
  let c = vec2<i32>(gid.xy);
  let h_max = vec2<i32>(i32(ap.half_width) - 1, i32(ap.half_height) - 1);
  let f_max = vec2<i32>(i32(max(ap.full_width, 1u)) - 1, i32(max(ap.full_height, 1u)) - 1);
  let is_oct = (ap.flags & 1u) != 0u;

  let center_val = textureLoad(signal_in, c, 0);
  let step = i32(max(ap.step_size, 1u));
  // For the neutral GI signal the alpha accumulator equals the weight
  // sum exactly, and RGB stays zero. Check every tap including diagonals
  // at this iteration's stride. A single different tap needs the full filter.
  if (all(center_val == vec4f(0, 0, 0, 1))) {
    var neutral = true;
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        if (dx == 0 && dy == 0) { continue; }
        let sc = clamp(c + vec2i(dx, dy) * step, vec2i(0), h_max);
        if (any(textureLoad(signal_in, sc, 0) != center_val)) { neutral = false; }
      }
    }
    if (neutral) { textureStore(signal_out, c, center_val); return; }
  }
  let z_c = textureLoad(half_depth, c, 0).x;
  let nm_c = textureLoad(full_normal, clamp(c * 2, vec2<i32>(0), f_max), 0);
  let n_c = decode_n_sv(nm_c, is_oct);
  let r_c = select(nm_c.w, nm_c.z, is_oct);
  let l_c = sv_luma(center_val.rgb);

  // Filter variance slightly over 3x3 cross so isolated spikes don't break edge stopping
  let m_c = textureLoad(moments_in, c, 0);
  let var_c = max(m_c.w, 0.0);
  let sigma_l = sqrt(max(var_c, 1e-5));
  let inv_phi_z = 1.0 / max(ap.phi_z * max(z_c, 0.25), 1e-4);
  let inv_phi_l = 1.0 / max(ap.phi_l * sigma_l + 0.008, 1e-3);

  let k1d = array<f32, 3>(0.25, 0.5, 0.25);

  var acc = center_val * 0.25;
  var wsum = 0.25;
  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      if (dx == 0 && dy == 0) { continue; }
      let sc = clamp(c + vec2<i32>(dx * step, dy * step), vec2<i32>(0), h_max);
      let kw = k1d[u32(dx + 1)] * k1d[u32(dy + 1)];
      let z_s = textureLoad(half_depth, sc, 0).x;
      let dz = abs(z_c - z_s) * inv_phi_z;
      let wz = exp(-min(dz * dz, 20.0));
      let nm_s = textureLoad(full_normal, clamp(sc * 2, vec2<i32>(0), f_max), 0);
      let n_s = decode_n_sv(nm_s, is_oct);
      let wn = pow(max(dot(n_c, n_s), 0.0), 32.0);
      let r_s = select(nm_s.w, nm_s.z, is_oct);
      let wr = exp(-abs(r_c - r_s) * 10.0);
      let val_s = textureLoad(signal_in, sc, 0);
      let dl = abs(l_c - sv_luma(val_s.rgb)) * inv_phi_l;
      let wl = exp(-min(dl, 20.0));
      let w = kw * wz * wn * wr * wl;
      acc += val_s * w;
      wsum += w;
    }
  }
  textureStore(signal_out, c, acc / max(wsum, 1e-5));
}
`;

/**
 * McGuire Motion Blur Pass 1: 16x16 `TileMax` velocity reduction (`rgba16float` = `(dom_vx_uv, dom_vy_uv, max_speed_px, min_depth)`).
 * Maps full output tiles cleanly to active internal `(in_width, in_height)` velocity & depth buffers at any `renderScale`.
 */
export const MOTION_TILE_MAX_WGSL = /* wgsl */ `
struct MotionTileParams {
  out_width: u32,
  out_height: u32,
  in_width: u32,
  in_height: u32,
  tile_width: u32,
  tile_height: u32,
  shutter_scale: f32,
  max_radius_px: f32,
}

@group(0) @binding(0) var<uniform> tp: MotionTileParams;
@group(0) @binding(1) var velocity_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
@group(0) @binding(3) var tile_max_out: texture_storage_2d<rgba16float, write>;

var<workgroup> wg_v: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let idx = lid.y * 16u + lid.x;
  let out_dim = vec2<f32>(f32(max(tp.out_width, 1u)), f32(max(tp.out_height, 1u)));
  let in_dim = vec2<f32>(f32(max(tp.in_width, 1u)), f32(max(tp.in_height, 1u)));
  let in_max = vec2<i32>(i32(max(tp.in_width, 1u)) - 1, i32(max(tp.in_height, 1u)) - 1);

  var entry = vec4<f32>(0.0, 0.0, 0.0, 65000.0);
  if (gid.x < tp.out_width && gid.y < tp.out_height) {
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / out_dim;
    let ic = clamp(vec2<i32>(uv * in_dim), vec2<i32>(0), in_max);
    let vel = textureLoad(velocity_tex, ic, 0).xy;
    let spd = length(vel * out_dim * tp.shutter_scale);
    let z = min(textureLoad(linear_depth, ic, 0).x, 65000.0);
    if (spd < max(out_dim.x, out_dim.y) * 0.5) {
      entry = vec4<f32>(vel.x, vel.y, min(spd, tp.max_radius_px), z);
    }
  }
  wg_v[idx] = entry;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (idx < stride) {
      let a = wg_v[idx];
      let b = wg_v[idx + stride];
      let pick_b = b.z > a.z;
      wg_v[idx] = vec4<f32>(
        select(a.x, b.x, pick_b),
        select(a.y, b.y, pick_b),
        max(a.z, b.z),
        min(a.w, b.w),
      );
    }
    workgroupBarrier();
  }

  if (idx == 0u && wid.x < tp.tile_width && wid.y < tp.tile_height) {
    textureStore(tile_max_out, vec2<i32>(i32(wid.x), i32(wid.y)), wg_v[0]);
  }
}
`;

/**
 * McGuire Motion Blur Pass 2: 3x3 `NeighborMax` tile velocity dilation.
 * Spreads fast foreground velocities across adjacent background tiles so moving silhouettes
 * streak naturally over static backgrounds without razor-clipped borders!
 */
export const MOTION_NEIGHBOR_MAX_WGSL = /* wgsl */ `
struct NeighborMaxParams {
  tile_width: u32,
  tile_height: u32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> np: NeighborMaxParams;
@group(0) @binding(1) var tile_max_in: texture_2d<f32>;
@group(0) @binding(2) var neighbor_max_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= np.tile_width || gid.y >= np.tile_height) { return; }
  let tc = vec2<i32>(gid.xy);
  let tmax = vec2<i32>(i32(np.tile_width) - 1, i32(np.tile_height) - 1);
  var best = textureLoad(tile_max_in, tc, 0);
  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      if (dx == 0 && dy == 0) { continue; }
      let nc = clamp(tc + vec2<i32>(dx, dy), vec2<i32>(0), tmax);
      let cand = textureLoad(tile_max_in, nc, 0);
      if (cand.z > best.z) {
        best = vec4<f32>(cand.x, cand.y, cand.z, min(best.w, cand.w));
      }
    }
  }
  textureStore(neighbor_max_out, tc, best);
}
`;

/**
 * McGuire Motion Blur Pass 3: Tile-Culled Depth-Classified 9-Tap Bidirectional Gather.
 * - Stationary tiles (`neighborMax.z < 1.25 px`) early-exit uniformly across entire 8x8 workgroups!
 * - Active tiles gather symmetrically along the dilated `NeighborMax` vector using McGuire
 *   soft foreground/background depth classification, letting moving silhouettes blur seamlessly
 *   across static backgrounds at any `renderScale` (`1.0x`, `0.75x`, `0.67x`)!
 */
export const MOTION_BLUR_TILE_GATHER_WGSL = /* wgsl */ `
struct MotionGatherParams {
  width: u32,
  height: u32,
  in_width: u32,
  in_height: u32,
  tile_width: u32,
  tile_height: u32,
  shutter_scale: f32,
  max_radius_px: f32,
  early_out_px: f32,
  soft_z_extent: f32,
  frame_index: u32,
  _pad0: u32,
}

@group(0) @binding(0) var<uniform> mg: MotionGatherParams;
@group(0) @binding(1) var src_hdr: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
@group(0) @binding(3) var velocity_tex: texture_2d<f32>;
@group(0) @binding(4) var neighbor_max: texture_2d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var dst_hdr: texture_storage_2d<rgba16float, write>;

fn soft_depth_compare(z_a: f32, z_b: f32, extent: f32) -> f32 {
  return clamp(1.0 - (z_a - z_b) / max(extent, 1e-3), 0.0, 1.0);
}

fn cone_weight(dist_px: f32, speed_px: f32) -> f32 {
  return clamp(1.0 - dist_px / max(speed_px, 1e-3), 0.0, 1.0);
}

fn cylinder_weight(dist_px: f32, speed_px: f32) -> f32 {
  return 1.0 - smoothstep(0.95 * speed_px, 1.05 * speed_px + 0.25, dist_px);
}

fn mb_ign(p: vec2<f32>, frame: u32) -> f32 {
  let j = f32(frame & 63u) * 5.588238;
  return fract(52.9829189 * fract(dot(p + vec2<f32>(j, j * 0.713), vec2<f32>(0.06711056, 0.00583715))));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= mg.width || gid.y >= mg.height) { return; }
  let coord = vec2<i32>(gid.xy);
  let center = textureLoad(src_hdr, coord, 0);
  if (mg.shutter_scale <= 1e-4) {
    textureStore(dst_hdr, coord, center);
    return;
  }

  let tmax = vec2<i32>(i32(max(mg.tile_width, 1u)) - 1, i32(max(mg.tile_height, 1u)) - 1);
  let tc = clamp(vec2<i32>(i32(gid.x / 16u), i32(gid.y / 16u)), vec2<i32>(0), tmax);
  let vn_tile = textureLoad(neighbor_max, tc, 0);

  // Uniform early-out for stationary 16x16 tiles (0 gather taps!)
  if (vn_tile.z < mg.early_out_px) {
    textureStore(dst_hdr, coord, center);
    return;
  }

  let out_dim = vec2<f32>(f32(mg.width), f32(mg.height));
  let in_dim = vec2<f32>(f32(max(mg.in_width, 1u)), f32(max(mg.in_height, 1u)));
  let in_max = vec2<i32>(i32(max(mg.in_width, 1u)) - 1, i32(max(mg.in_height, 1u)) - 1);
  let base_uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / out_dim;
  let in_c = clamp(vec2<i32>(base_uv * in_dim), vec2<i32>(0), in_max);

  let z_x = textureLoad(linear_depth, in_c, 0).x;
  let v_x_uv = textureLoad(velocity_tex, in_c, 0).xy;
  let v_x_px = v_x_uv * out_dim * mg.shutter_scale;
  let spd_x = min(length(v_x_px), mg.max_radius_px);

  let vn_px_raw = vn_tile.xy * out_dim * mg.shutter_scale;
  let vn_len = length(vn_px_raw);
  if (vn_len < mg.early_out_px) {
    textureStore(dst_hdr, coord, center);
    return;
  }
  let vn_px = vn_px_raw * (min(vn_len, mg.max_radius_px) / vn_len);
  let vn_spd = length(vn_px);
  let step_uv = vn_px / out_dim;

  let jitter = (mb_ign(vec2<f32>(gid.xy), mg.frame_index) - 0.5) * 0.25;
  let soft_ext = max(mg.soft_z_extent * max(z_x, 0.5), 0.05);

  let base_w = 1.0 / max(spd_x, 0.5);
  var accum = max(center.rgb, vec3<f32>(0.0)) * base_w;
  var weight_sum = base_w;

  // 8 symmetric bidirectional taps + center = 9-tap McGuire reconstruction
  for (var i: i32 = -4; i <= 4; i = i + 1) {
    if (i == 0) { continue; }
    let t = (f32(i) + jitter) / 4.0;
    let suv = clamp(base_uv + step_uv * t, vec2<f32>(0.0), vec2<f32>(1.0));
    let sc = clamp(vec2<i32>(suv * in_dim), vec2<i32>(0), in_max);
    let z_y = textureLoad(linear_depth, sc, 0).x;
    let v_y_uv = textureLoad(velocity_tex, sc, 0).xy;
    let spd_y = min(length(v_y_uv * out_dim * mg.shutter_scale), mg.max_radius_px);
    let dist_px = abs(t) * vn_spd;

    // Foreground-in-front-of-X streaks across background X; background-behind-X contributes when X is moving
    let f_fg = soft_depth_compare(z_y, z_x, soft_ext);
    let f_bg = soft_depth_compare(z_x, z_y, soft_ext);
    let alpha_y = f_fg * cone_weight(dist_px, spd_y)
      + f_bg * cone_weight(dist_px, spd_x)
      + cylinder_weight(dist_px, spd_y) * cylinder_weight(dist_px, spd_x) * 2.0;

    if (alpha_y > 1e-4) {
      let srgb = max(textureSampleLevel(src_hdr, linear_sampler, suv, 0.0).rgb, vec3<f32>(0.0));
      accum += srgb * alpha_y;
      weight_sum += alpha_y;
    }
  }

  textureStore(dst_hdr, coord, vec4<f32>(accum / max(weight_sum, 1e-4), center.a));
}
`;
