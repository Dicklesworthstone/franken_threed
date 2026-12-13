/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) Compute TAA
 * (Temporal Anti-Aliasing) + Halton(2, 3) Projection Jitter + FidelityFX RCAS
 * (Robust Contrast-Adaptive Sharpening).
 *
 * Strictly gated behind opt-in visual presets; NEVER active in default `parity`
 * mode (AGENTS.md Four Promises & Honesty Rules).
 */

export const TAA_VISUAL_PRESET_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  presets: Object.freeze(['studio', 'cinematic']),
});

export const TAA_UNIFORM_BYTES = 32;
export const RCAS_UNIFORM_BYTES = 16;
export const CAMERA_VELOCITY_UNIFORM_BYTES = 96;

/** Radical inverse in arbitrary prime base (2 or 3 for Halton subpixel jitter). */
export function halton(index, base) {
  let f = 1.0;
  let r = 0.0;
  let i = index >>> 0;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}

/**
 * Returns deterministic subpixel jitter `[dx, dy]` in `[-0.5, +0.5]` pixels
 * using a 1-based Halton(2, 3) sequence cycling cleanly over `cycle` frames.
 */
export function haltonJitterPx(frameIndex, cycle = 16) {
  const safeCycle = Math.max(1, cycle | 0);
  const sample = ((((frameIndex | 0) % safeCycle) + safeCycle) % safeCycle) + 1;
  return [halton(sample, 2) - 0.5, halton(sample, 3) - 0.5];
}

/**
 * @deprecated Legacy helper using NDC-Y-up (`+2 * jitterPxY / height`) with zero live
 * callers. The live WebGPU framebuffer-Y-down path is `three_scene.mjs:cameraFrame`
 * (`dx = +2 * jx / W`, `dy = -2 * jy / H`), paired with `uv + j / in_dim` unjittering
 * in `TEX_TSR_TAA_RESOLVE_WGSL`. Retained strictly for backwards test compatibility.
 *
 * Applies subpixel jitter `(jitterPxX, jitterPxY)` to a column-major 4x4
 * projection matrix without mutating the source array.
 * Handles both Perspective (`out[8]`, `out[9]`) and Orthographic (`out[12]`, `out[13]`).
 */
export function applyProjectionJitter(projMatrix16, jitterPxX, jitterPxY, width, height) {
  const out = new Float32Array(projMatrix16);
  const dx = (2.0 * jitterPxX) / Math.max(width, 1);
  const dy = (2.0 * jitterPxY) / Math.max(height, 1);
  const isOrtho = Math.abs(out[11]) < 1e-6 && Math.abs(out[15] - 1.0) < 1e-4;
  if (isOrtho) {
    out[12] += dx;
    out[13] += dy;
  } else {
    out[8] += dx;
    out[9] += dy;
  }
  return out;
}

export function packCameraVelocityUniforms({
  width = 1,
  height = 1,
  tanHalfFovX = 1.0,
  tanHalfFovY = 1.0,
  projOffsetX = 0.0,
  projOffsetY = 0.0,
  farPlane = 100.0,
  orthographic = false,
  prevClipFromCurView,
} = {}) {
  const buf = new ArrayBuffer(CAMERA_VELOCITY_UNIFORM_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  if (prevClipFromCurView && prevClipFromCurView.length >= 16) {
    for (let i = 0; i < 16; i++) f32[i] = prevClipFromCurView[i];
  } else {
    f32[0] = 1; f32[5] = 1; f32[10] = 1; f32[15] = 1;
  }
  u32[16] = width >>> 0;
  u32[17] = height >>> 0;
  u32[18] = orthographic ? 1 : 0;
  f32[19] = projOffsetX;
  f32[20] = tanHalfFovX;
  f32[21] = tanHalfFovY;
  f32[22] = farPlane;
  f32[23] = projOffsetY;
  return buf;
}

/**
 * Exact per-pixel camera-motion velocity pass (`velocity_uv = cur_uv - prev_uv`)
 * reconstructed from linearized view-space depth and `prevViewProj * curMatrixWorld`.
 * Handles Perspective, Orthographic, asymmetric frustums / `setViewOffset`,
 * and infinite-distance sky rotation cleanly.
 */
export const CAMERA_VELOCITY_WGSL = /* wgsl */ `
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
@group(0) @binding(1) var<storage, read> linear_depth: array<f32>;
@group(0) @binding(2) var<storage, read_write> velocity_uv: array<vec2<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= vp.width || gid.y >= vp.height) { return; }
  let idx = gid.y * vp.width + gid.x;
  let u = (f32(gid.x) + 0.5) / f32(vp.width);
  let v = (f32(gid.y) + 0.5) / f32(vp.height);
  let ndc_x = u * 2.0 - 1.0;
  let ndc_y = 1.0 - v * 2.0;
  let z_lin = linear_depth[idx];
  let ortho = vp.orthographic != 0u;
  let is_far = z_lin >= vp.far_plane * 0.995;

  var prev_clip: vec4<f32>;
  if (is_far) {
    if (ortho) {
      velocity_uv[idx] = vec2<f32>(0.0);
      return;
    }
    // Infinite-distance sky reprojection: direction vector (w=0) applies pure rotation only.
    let dir_v = vec4<f32>(
      ndc_x * vp.tan_half_fov_x + vp.proj_offset_x,
      ndc_y * vp.tan_half_fov_y + vp.proj_offset_y,
      -1.0,
      0.0,
    );
    prev_clip = vp.prev_clip_from_cur_view * dir_v;
  } else {
    let scale = select(z_lin, 1.0, ortho);
    let pos_v = vec4<f32>(
      (ndc_x * vp.tan_half_fov_x + vp.proj_offset_x) * scale,
      (ndc_y * vp.tan_half_fov_y + vp.proj_offset_y) * scale,
      -z_lin,
      1.0,
    );
    prev_clip = vp.prev_clip_from_cur_view * pos_v;
  }

  if (prev_clip.w <= 1e-5) {
    // Disoccluded point behind previous camera: force out-of-bounds UV so TAA rejects stale history.
    velocity_uv[idx] = vec2<f32>(2.0, 2.0);
    return;
  }
  let prev_ndc = prev_clip.xy / prev_clip.w;
  let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
  velocity_uv[idx] = vec2<f32>(u, v) - prev_uv;
}
`;

export function packTaaUniforms({
  width = 1,
  height = 1,
  frameIndex = 0,
  blendMin = 0.05,
  blendMax = 0.2,
  varianceGamma = 1.25,
  resetHistory = false,
} = {}) {
  const buf = new ArrayBuffer(TAA_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = width >>> 0;
  u32[1] = height >>> 0;
  u32[2] = frameIndex >>> 0;
  u32[3] = resetHistory ? 1 : 0;
  f32[4] = blendMin;
  f32[5] = blendMax;
  f32[6] = varianceGamma;
  f32[7] = 0.0;
  return buf;
}

export function packRcasUniforms({width = 1, height = 1, sharpness = 0.25} = {}) {
  const buf = new ArrayBuffer(RCAS_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = width >>> 0;
  u32[1] = height >>> 0;
  // RCAS attenuation: 0.0 = max sharpness (0.25), 2.0 = no sharpening
  f32[2] = Math.max(0.0, Math.min(2.0, sharpness));
  f32[3] = 0.0;
  return buf;
}

/**
 * Compute TAA Resolve with 5-tap Catmull-Rom bicubic history resampling,
 * 3x3 YCoCg variance clipping anti-ghosting, and Reinhard-luma HDR weighting.
 */
export const TAA_RESOLVE_WGSL = /* wgsl */ `
struct TaaParams {
  width: u32,
  height: u32,
  frame_index: u32,
  reset_history: u32,
  blend_min: f32,
  blend_max: f32,
  variance_gamma: f32,
  _pad0: f32,
}

@group(0) @binding(0) var<uniform> params: TaaParams;
@group(0) @binding(1) var<storage, read> current_hdr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> history_hdr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> velocity_uv: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> resolved_hdr: array<vec4<f32>>;

fn clamp_coord(p: vec2<i32>) -> vec2<u32> {
  return vec2<u32>(
    u32(clamp(p.x, 0, i32(params.width) - 1)),
    u32(clamp(p.y, 0, i32(params.height) - 1)),
  );
}

fn sanitize_hdr(rgb: vec3<f32>) -> vec3<f32> {
  return clamp(rgb, vec3<f32>(0.0), vec3<f32>(65504.0));
}

fn load_curr(p: vec2<i32>) -> vec3<f32> {
  let c = clamp_coord(p);
  return sanitize_hdr(current_hdr[c.y * params.width + c.x].rgb);
}

fn load_hist(p: vec2<i32>) -> vec3<f32> {
  let c = clamp_coord(p);
  return sanitize_hdr(history_hdr[c.y * params.width + c.x].rgb);
}

fn sample_hist_bilinear(uv: vec2<f32>) -> vec3<f32> {
  let pos = uv * vec2<f32>(f32(params.width), f32(params.height)) - vec2<f32>(0.5);
  let p0 = vec2<i32>(floor(pos));
  let f = fract(pos);
  let c00 = load_hist(p0);
  let c10 = load_hist(p0 + vec2<i32>(1, 0));
  let c01 = load_hist(p0 + vec2<i32>(0, 1));
  let c11 = load_hist(p0 + vec2<i32>(1, 1));
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

// 5-tap Catmull-Rom bicubic filter (Jimenez / UE4) for crisp history reprojection
fn sample_hist_catmull_rom(uv: vec2<f32>) -> vec3<f32> {
  let dim = vec2<f32>(f32(params.width), f32(params.height));
  let inv_dim = vec2<f32>(1.0) / dim;
  let sample_pos = uv * dim;
  let tex_pos1 = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
  let f = sample_pos - tex_pos1;
  let f2 = f * f;

  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = vec2<f32>(1.0) + f2 * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f2 * (-0.5 + 0.5 * f);

  let w12 = w1 + w2;
  let offset12 = w2 / max(w12, vec2<f32>(1e-5));

  let tp0 = (tex_pos1 - vec2<f32>(1.0)) * inv_dim;
  let tp3 = (tex_pos1 + vec2<f32>(2.0)) * inv_dim;
  let tp12 = (tex_pos1 + offset12) * inv_dim;

  var result = vec3<f32>(0.0);
  result += sample_hist_bilinear(vec2<f32>(tp12.x, tp0.y)) * (w12.x * w0.y);
  result += sample_hist_bilinear(vec2<f32>(tp0.x, tp12.y)) * (w0.x * w12.y);
  result += sample_hist_bilinear(vec2<f32>(tp12.x, tp12.y)) * (w12.x * w12.y);
  result += sample_hist_bilinear(vec2<f32>(tp3.x, tp12.y)) * (w3.x * w12.y);
  result += sample_hist_bilinear(vec2<f32>(tp12.x, tp3.y)) * (w12.x * w3.y);
  let weight_sum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return max(result / max(weight_sum, 1e-5), vec3<f32>(0.0));
}

fn luma(rgb: vec3<f32>) -> f32 {
  return dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn tonemap_hdr(rgb: vec3<f32>) -> vec3<f32> {
  return rgb / (1.0 + luma(rgb));
}

fn untonemap_hdr(rgb: vec3<f32>) -> vec3<f32> {
  return rgb / max(1.0 - luma(rgb), 1e-4);
}

fn rgb_to_ycocg(rgb: vec3<f32>) -> vec3<f32> {
  let y  = 0.25 * rgb.r + 0.5 * rgb.g + 0.25 * rgb.b;
  let co = 0.5 * rgb.r - 0.5 * rgb.b;
  let cg = -0.25 * rgb.r + 0.5 * rgb.g - 0.25 * rgb.b;
  return vec3<f32>(y, co, cg);
}

fn ycocg_to_rgb(ycocg: vec3<f32>) -> vec3<f32> {
  let r = ycocg.x + ycocg.y - ycocg.z;
  let g = ycocg.x + ycocg.z;
  let b = ycocg.x - ycocg.y - ycocg.z;
  return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let idx = gid.y * params.width + gid.x;
  let ip = vec2<i32>(i32(gid.x), i32(gid.y));
  let curr_raw = current_hdr[idx];
  let curr_rgb = sanitize_hdr(curr_raw.rgb);

  if (params.reset_history != 0u || params.frame_index == 0u) {
    resolved_hdr[idx] = vec4<f32>(curr_rgb, curr_raw.a);
    return;
  }

  let dim = vec2<f32>(f32(params.width), f32(params.height));
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / dim;
  let vel = velocity_uv[idx];
  let prev_uv = uv - vel;

  if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
    resolved_hdr[idx] = vec4<f32>(curr_rgb, curr_raw.a);
    return;
  }

  // 3x3 YCoCg variance neighborhood in tonemapped HDR space
  var m1 = vec3<f32>(0.0);
  var m2 = vec3<f32>(0.0);
  var nb_min = vec3<f32>(1e9);
  var nb_max = vec3<f32>(-1e9);
  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let s_tm = tonemap_hdr(load_curr(ip + vec2<i32>(dx, dy)));
      let s_yc = rgb_to_ycocg(s_tm);
      m1 += s_yc;
      m2 += s_yc * s_yc;
      nb_min = min(nb_min, s_yc);
      nb_max = max(nb_max, s_yc);
    }
  }
  let mean = m1 / 9.0;
  let variance = max(m2 / 9.0 - mean * mean, vec3<f32>(0.0));
  let stddev = sqrt(variance);
  let clip_min = max(nb_min, mean - params.variance_gamma * stddev);
  let clip_max = min(nb_max, mean + params.variance_gamma * stddev);

  let hist_rgb = sample_hist_catmull_rom(prev_uv);
  let hist_yc = rgb_to_ycocg(tonemap_hdr(hist_rgb));
  let clipped_hist_yc = clamp(hist_yc, clip_min, clip_max);
  let clipped_hist_tm = ycocg_to_rgb(clipped_hist_yc);
  let curr_tm = tonemap_hdr(curr_rgb);

  // Adaptive blend: increase current weight under rapid motion
  let motion_mag = clamp(length(vel * dim) * 0.125, 0.0, 1.0);
  let alpha = mix(params.blend_min, params.blend_max, motion_mag);
  let blended_tm = mix(clipped_hist_tm, curr_tm, alpha);
  let out_hdr = untonemap_hdr(blended_tm);
  resolved_hdr[idx] = vec4<f32>(out_hdr, curr_raw.a);
}
`;

/**
 * FidelityFX-style Robust Contrast-Adaptive Sharpening (RCAS) compute pass.
 * Sharpens soft anti-aliased detail while clamping the negative lobe strictly
 * inside the local 5-tap min/max contrast envelope (zero ringing/haloing).
 */
export const RCAS_SHARPEN_WGSL = /* wgsl */ `
struct RcasParams {
  width: u32,
  height: u32,
  sharpness: f32,
  _pad0: f32,
}

@group(0) @binding(0) var<uniform> params: RcasParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;

fn load_px(x: i32, y: i32) -> vec4<f32> {
  let cx = u32(clamp(x, 0, i32(params.width) - 1));
  let cy = u32(clamp(y, 0, i32(params.height) - 1));
  return src_rgba[cy * params.width + cx];
}

fn rcas_luma(rgb: vec3<f32>) -> f32 {
  return 0.5 * rgb.g + 0.25 * (rgb.r + rgb.b);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let e_raw = load_px(x, y);
  let b = load_px(x, y - 1).rgb;
  let d = load_px(x - 1, y).rgb;
  let e = e_raw.rgb;
  let f = load_px(x + 1, y).rgb;
  let h = load_px(x, y + 1).rgb;

  let b_l = rcas_luma(b);
  let d_l = rcas_luma(d);
  let e_l = rcas_luma(e);
  let f_l = rcas_luma(f);
  let h_l = rcas_luma(h);

  let mn4 = min(min(b, d), min(f, h));
  let mx4 = max(max(b, d), max(f, h));
  let mn4_l = min(min(b_l, d_l), min(f_l, h_l));
  let mx4_l = max(max(b_l, d_l), max(f_l, h_l));

  // Limit negative lobe so no channel rings outside local contrast range.
  // For LDR (<= 0.8), peak = 1.0 matches FidelityFX RCAS; for HDR (> 0.8),
  // peak scales above max(mx4_l, e_l) so bright highlights sharpen without
  // flipping hit_max positive or ringing outside [min(mn4, e), max(mx4, e)].
  let peak_limit = 0.25 - (1.0 / 16.0);
  let max_l = max(mx4_l, e_l);
  let peak = max(1.0, max_l * 1.25);
  let hit_min = min(mn4_l, e_l) / max(4.0 * mx4_l, 1e-5);
  let hit_max = (peak - max_l) / min(4.0 * mn4_l - 4.0 * peak, -1e-5);
  let lobe_rgb = max(-hit_min, hit_max);
  let sharp_scale = exp2(-params.sharpness);
  let w = clamp(max(-peak_limit, min(lobe_rgb, 0.0)) * sharp_scale, -peak_limit, 0.0);

  let rcp_weight = 1.0 / (4.0 * w + 1.0);
  let sharpened = clamp((w * (b + d + f + h) + e) * rcp_weight, min(mn4, e), max(mx4, e));
  dst_rgba[gid.y * params.width + gid.x] = vec4<f32>(sharpened, e_raw.a);
}
`;
