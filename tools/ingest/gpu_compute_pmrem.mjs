/**
 * PARITY-SAFE Compute PMREM IBL Prefiltering + Single-Pass Downsampler (SPD)
 * Mipmap Generator (`tools/ingest/gpu_compute_pmrem.mjs`).
 *
 * Replaces 55 sequential fragment render passes in `animation_environment.mjs`
 * with GPU compute dispatches:
 * 1. `COMPUTE_PMREM_PREFILTER_WGSL`: GGX Hammersley importance-sampled
 *    prefiltered radiance convolution across all 6 cubemap faces in one 3D
 *    dispatch (`workgroups = [ceil(size/8), ceil(size/8), 6]`), conserving energy
 *    exactly (constant white environment -> exact white output at every roughness).
 * 2. `COMPUTE_SPD_RGBA_MIPMAP_WGSL`: Single-Pass Downsampler generating 3 mip
 *    levels (`mip0 -> mip1 -> mip2 -> mip3`) in one workgroup-shared compute
 *    dispatch for 2D/cubemap textures with minimal DRAM traffic.
 */

import {createGpuAnimationEnvironment} from './animation_environment.mjs';
import {animationDfgHalves} from './animation_dfg.mjs';
import {subscribeGpuDeviceLoss} from './gpu_device_loss.mjs';

export const COMPUTE_PMREM_UNIFORM_BYTES = 32;
export const SOURCE_CUBE_UNIFORM_BYTES = 112;
export const PROCEDURAL_IBL_MODES = Object.freeze(['auto', 'studio-softbox', 'sky-dome', 'twilight', 'nocturnal']);
export const PROCEDURAL_IBL_UNIFORM_BYTES = 32;

export function packPmremUniforms({
  srcSize,
  dstSize,
  roughness = 0.5,
  sampleCount = 64,
  mipLevel = 0,
}) {
  const buf = new ArrayBuffer(COMPUTE_PMREM_UNIFORM_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  u32[0] = srcSize >>> 0;
  u32[1] = dstSize >>> 0;
  f32[2] = Math.max(0.0, Math.min(1.0, roughness));
  u32[3] = Math.max(1, Math.min(1024, sampleCount >>> 0));
  u32[4] = mipLevel >>> 0;
  u32[5] = 0;
  u32[6] = 0;
  u32[7] = 0;
  return buf;
}

/**
 * GGX Hammersley importance-sampled cubemap PMREM prefilter compute shader.
 * Input & output are 6-face flat `array<vec4<f32>>` cubemap storage buffers
 * (`face * size * size + y * size + x`) for universal WebGPU compatibility
 * without requiring float32-filterable cubemap sampling extensions.
 */
export const COMPUTE_PMREM_PREFILTER_WGSL = /* wgsl */ `
struct PmremParams {
  src_size: u32,
  dst_size: u32,
  roughness: f32,
  sample_count: u32,
  mip_level: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: PmremParams;
@group(0) @binding(1) var<storage, read> src_cube: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_cube: array<vec4<f32>>;

const PI: f32 = 3.141592653589793;

fn face_uv_to_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
  let u = uv.x * 2.0 - 1.0;
  let v = 1.0 - uv.y * 2.0;
  switch (face) {
    case 0u: { return normalize(vec3<f32>( 1.0,    v,   -u)); } // +X
    case 1u: { return normalize(vec3<f32>(-1.0,    v,    u)); } // -X
    case 2u: { return normalize(vec3<f32>(   u,  1.0,   -v)); } // +Y
    case 3u: { return normalize(vec3<f32>(   u, -1.0,    v)); } // -Y
    case 4u: { return normalize(vec3<f32>(   u,    v,  1.0)); } // +Z
    default: { return normalize(vec3<f32>(  -u,    v, -1.0)); } // -Z
  }
}

fn sample_cubemap_nearest_bilinear(dir: vec3<f32>, size: u32) -> vec3<f32> {
  let ad = abs(dir);
  var face: u32 = 0u;
  var sc: f32 = 0.0;
  var tc: f32 = 0.0;
  var ma: f32 = 1.0;
  if (ad.x >= ad.y && ad.x >= ad.z) {
    ma = max(ad.x, 1e-6);
    if (dir.x >= 0.0) { face = 0u; sc = -dir.z; tc = -dir.y; }
    else              { face = 1u; sc =  dir.z; tc = -dir.y; }
  } else if (ad.y >= ad.x && ad.y >= ad.z) {
    ma = max(ad.y, 1e-6);
    if (dir.y >= 0.0) { face = 2u; sc =  dir.x; tc =  dir.z; }
    else              { face = 3u; sc =  dir.x; tc = -dir.z; }
  } else {
    ma = max(ad.z, 1e-6);
    if (dir.z >= 0.0) { face = 4u; sc =  dir.x; tc = -dir.y; }
    else              { face = 5u; sc = -dir.x; tc = -dir.y; }
  }
  let u = clamp(0.5 * (sc / ma + 1.0), 0.0, 1.0);
  let v = clamp(0.5 * (tc / ma + 1.0), 0.0, 1.0);
  let fsize = f32(size);
  let fx = clamp(u * fsize - 0.5, 0.0, max(fsize - 1.0, 0.0));
  let fy = clamp(v * fsize - 0.5, 0.0, max(fsize - 1.0, 0.0));
  let x0 = u32(floor(fx));
  let y0 = u32(floor(fy));
  let x1 = min(x0 + 1u, size - 1u);
  let y1 = min(y0 + 1u, size - 1u);
  let tx = fract(fx);
  let ty = fract(fy);
  let face_off = face * size * size;
  let c00 = src_cube[face_off + y0 * size + x0].rgb;
  let c10 = src_cube[face_off + y0 * size + x1].rgb;
  let c01 = src_cube[face_off + y1 * size + x0].rgb;
  let c11 = src_cube[face_off + y1 * size + x1].rgb;
  return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn radical_inverse_vdc(bits_in: u32) -> f32 {
  var bits = bits_in;
  bits = (bits << 16u) | (bits >> 16u);
  bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
  bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
  bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
  bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
  return f32(bits) * 2.3283064365386963e-10;
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
  let a = max(roughness * roughness, 1e-4);
  let phi = 2.0 * PI * xi.x;
  let cos_theta = sqrt((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6));
  let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
  let h = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
  let tangent = normalize(cross(up, n));
  let bitangent = cross(n, tangent);
  return normalize(tangent * h.x + bitangent * h.y + n * h.z);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let size = params.dst_size;
  let face = gid.z;
  if (gid.x >= size || gid.y >= size || face >= 6u) { return; }

  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / f32(size);
  let n = face_uv_to_dir(face, uv);
  let r = n;
  let v = r;

  var prefiltered = vec3<f32>(0.0);
  var total_weight = 0.0;
  let count = params.sample_count;
  for (var i: u32 = 0u; i < count; i = i + 1u) {
    let xi = vec2<f32>(f32(i) / f32(count), radical_inverse_vdc(i));
    let h = importance_sample_ggx(xi, n, params.roughness);
    let l = normalize(2.0 * dot(v, h) * h - v);
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl > 0.0) {
      prefiltered += sample_cubemap_nearest_bilinear(l, params.src_size) * ndotl;
      total_weight += ndotl;
    }
  }
  let out_rgb = prefiltered / max(total_weight, 1e-5);
  dst_cube[face * size * size + gid.y * size + gid.x] = vec4<f32>(out_rgb, 1.0);
}
`;

/**
 * Single-Pass Downsampler (SPD) for RGBA linear textures: generates mip1, mip2,
 * and mip3 in a single compute pass via workgroup shared memory (`var<workgroup>`).
 */
export const COMPUTE_SPD_RGBA_MIPMAP_WGSL = /* wgsl */ `
struct SpdRgbaParams {
  src_width: u32,
  src_height: u32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> spd: SpdRgbaParams;
@group(0) @binding(1) var<storage, read> mip0: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> mip1: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> mip2: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> mip3: array<vec4<f32>>;

var<workgroup> tile1: array<vec4<f32>, 64>;
var<workgroup> tile2: array<vec4<f32>, 16>;

fn load0(x: u32, y: u32) -> vec4<f32> {
  return mip0[min(y, spd.src_height - 1u) * spd.src_width + min(x, spd.src_width - 1u)];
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
  let v1 = 0.25 * (load0(bx, by) + load0(bx + 1u, by) + load0(bx, by + 1u) + load0(bx + 1u, by + 1u));
  tile1[lid.y * 8u + lid.x] = v1;
  if (gx1 < m1_w && gy1 < m1_h) {
    mip1[gy1 * m1_w + gx1] = v1;
  }
  workgroupBarrier();

  if (lid.x < 4u && lid.y < 4u) {
    let lx = lid.x * 2u;
    let ly = lid.y * 2u;
    let v2 = 0.25 * (
      tile1[ly * 8u + lx] + tile1[ly * 8u + lx + 1u] +
      tile1[(ly + 1u) * 8u + lx] + tile1[(ly + 1u) * 8u + lx + 1u]
    );
    tile2[lid.y * 4u + lid.x] = v2;
    let m2_w = max(m1_w >> 1u, 1u);
    let m2_h = max(m1_h >> 1u, 1u);
    let gx2 = wid.x * 4u + lid.x;
    let gy2 = wid.y * 4u + lid.y;
    if (gx2 < m2_w && gy2 < m2_h) {
      mip2[gy2 * m2_w + gx2] = v2;
    }
  }
  workgroupBarrier();

  if (lid.x < 2u && lid.y < 2u) {
    let lx = lid.x * 2u;
    let ly = lid.y * 2u;
    let v3 = 0.25 * (
      tile2[ly * 4u + lx] + tile2[ly * 4u + lx + 1u] +
      tile2[(ly + 1u) * 4u + lx] + tile2[(ly + 1u) * 4u + lx + 1u]
    );
    let m3_w = max(m1_w >> 2u, 1u);
    let m3_h = max(m1_h >> 2u, 1u);
    let gx3 = wid.x * 2u + lid.x;
    let gy3 = wid.y * 2u + lid.y;
    if (gx3 < m3_w && gy3 < m3_h) {
      mip3[gy3 * m3_w + gx3] = v3;
    }
  }
}
`;

export function packProceduralIblUniforms({
  mode = 'studio-softbox',
  width = 256,
  height = 128,
  sunDirection = [0.42, 0.58, 0.70],
  exposure = 1.0,
} = {}) {
  const modeId = mode === 'sky-dome' ? 1 : mode === 'studio-softbox' ? 0 : -1;
  if (modeId < 0) {
    throw new RangeError(`Unknown procedural IBL mode "${mode}". Expected one of: ${PROCEDURAL_IBL_MODES.join(', ')}`);
  }
  const buf = new ArrayBuffer(PROCEDURAL_IBL_UNIFORM_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  const sx = Number.isFinite(sunDirection[0]) ? sunDirection[0] : 0.42;
  const sy = Number.isFinite(sunDirection[1]) ? sunDirection[1] : 0.58;
  const sz = Number.isFinite(sunDirection[2]) ? sunDirection[2] : 0.70;
  const sLen = Math.hypot(sx, sy, sz) || 1.0;
  u32[0] = modeId >>> 0;
  u32[1] = Math.max(2, width >>> 0);
  u32[2] = Math.max(1, height >>> 0);
  f32[3] = Math.max(0.0, Number.isFinite(exposure) ? exposure : 1.0);
  f32[4] = sx / sLen;
  f32[5] = sy / sLen;
  f32[6] = sz / sLen;
  f32[7] = 0.0;
  return buf;
}

/**
 * Procedural HDR Studio Softbox Room (mode=0) & Physically-Inspired Rayleigh/Mie
 * Sky Dome (mode=1) equirectangular panorama synthesizer.
 * Matches `animation_environment.mjs` panorama convention:
 *   phi = (u - 0.5) * 2*PI, theta = v * PI, d = (sin(theta)*cos(phi), cos(theta), sin(theta)*sin(phi)).
 */
export const PROCEDURAL_IBL_PANORAMA_WGSL = /* wgsl */ `
struct ProceduralIblParams {
  mode: u32,
  width: u32,
  height: u32,
  exposure: f32,
  sun_dir: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: ProceduralIblParams;

const IBL_PI: f32 = 3.141592653589793;

fn softbox_panel(dir: vec3<f32>, center: vec3<f32>, right: vec3<f32>, up: vec3<f32>, half_ext: vec2<f32>, softness: f32) -> f32 {
  let d = dot(dir, center);
  if (d <= 0.05) { return 0.0; }
  let proj = dir / d - center;
  let px = abs(dot(proj, right)) / max(half_ext.x, 1e-4);
  let py = abs(dot(proj, up)) / max(half_ext.y, 1e-4);
  let edge = max(px, py);
  return 1.0 - smoothstep(1.0 - softness, 1.0 + softness, edge);
}

fn eval_studio_softbox(dir: vec3<f32>) -> vec3<f32> {
  // Subtle charcoal studio cyclorama with smooth horizon gradient for crisp metallic contrast
  let up_t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  let wall_base = mix(vec3<f32>(0.09, 0.095, 0.11), vec3<f32>(0.18, 0.19, 0.22), smoothstep(0.35, 0.72, up_t));
  let floor_bounce = mix(vec3<f32>(0.16, 0.15, 0.14), vec3<f32>(0.08, 0.08, 0.085), clamp(-dir.y * 1.4, 0.0, 1.0));
  var radiance = select(floor_bounce, wall_base, dir.y >= 0.0);

  // 1. Primary warm overhead softbox key light (slightly forward-right)
  let key_n = normalize(vec3<f32>(0.22, 0.92, 0.32));
  let key_r = normalize(cross(vec3<f32>(0.0, 0.0, 1.0), key_n));
  let key_u = cross(key_n, key_r);
  let key_mask = softbox_panel(dir, key_n, key_r, key_u, vec2<f32>(0.62, 0.42), 0.22);
  radiance += vec3<f32>(1.0, 0.96, 0.90) * (5.8 * key_mask);

  // 2. Cool cyan-white rim/fill vertical strip on -X/+Z
  let rim_n = normalize(vec3<f32>(-0.82, 0.34, 0.46));
  let rim_r = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), rim_n));
  let rim_u = cross(rim_n, rim_r);
  let rim_mask = softbox_panel(dir, rim_n, rim_r, rim_u, vec2<f32>(0.28, 0.65), 0.24);
  radiance += vec3<f32>(0.76, 0.88, 1.0) * (3.6 * rim_mask);

  // 3. Warm amber accent kicker on +X/-Z
  let kick_n = normalize(vec3<f32>(0.78, 0.28, -0.56));
  let kick_r = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), kick_n));
  let kick_u = cross(kick_n, kick_r);
  let kick_mask = softbox_panel(dir, kick_n, kick_r, kick_u, vec2<f32>(0.34, 0.48), 0.28);
  radiance += vec3<f32>(1.0, 0.84, 0.66) * (2.5 * kick_mask);

  // 4. Broad soft rear bounce strip so grazing reflections stay continuous
  let back_n = normalize(vec3<f32>(-0.15, 0.25, -0.95));
  let back_r = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), back_n));
  let back_u = cross(back_n, back_r);
  let back_mask = softbox_panel(dir, back_n, back_r, back_u, vec2<f32>(0.85, 0.22), 0.35);
  radiance += vec3<f32>(0.85, 0.89, 0.95) * (1.15 * back_mask);

  return radiance;
}

fn eval_sky_dome(dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
  let y = dir.y;
  let horizon_t = pow(1.0 - clamp(max(y, 0.0), 0.0, 1.0), 3.4);
  let zenith_col = vec3<f32>(0.15, 0.40, 0.90);
  let horizon_col = vec3<f32>(0.84, 0.90, 0.98);
  let sun_elev = clamp(sun_dir.y, -0.2, 1.0);
  let warm_horizon = mix(vec3<f32>(1.0, 0.62, 0.36), horizon_col, smoothstep(0.05, 0.45, sun_elev));
  var sky = mix(zenith_col, warm_horizon, horizon_t) * 1.15;

  // Mie forward scattering aureole + HDR solar disk
  let cos_sun = dot(dir, sun_dir);
  let mie_halo = pow(max(cos_sun, 0.0), 12.0) * 0.65 + pow(max(cos_sun, 0.0), 96.0) * 2.4;
  let sun_disk = smoothstep(0.9972, 0.9994, cos_sun) * 16.0;
  let sun_tint = mix(vec3<f32>(1.0, 0.72, 0.42), vec3<f32>(1.0, 0.95, 0.86), smoothstep(0.05, 0.45, sun_elev));
  sky += sun_tint * (mie_halo + sun_disk);

  // Physically plausible ground bounce hemisphere for metallic reflections
  let ground = mix(vec3<f32>(0.24, 0.22, 0.19), vec3<f32>(0.09, 0.085, 0.08), clamp(-y * 1.6, 0.0, 1.0));
  return mix(ground, sky, smoothstep(-0.04, 0.04, y));
}

@vertex fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((idx << 1u) & 2u), f32(idx & 2u));
  return vec4<f32>(p * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

@fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let u = pos.x / max(f32(params.width), 1.0);
  let v = pos.y / max(f32(params.height), 1.0);
  let phi = (u - 0.5) * (2.0 * IBL_PI);
  let theta = clamp(v, 0.0, 1.0) * IBL_PI;
  let sin_t = sin(theta);
  let dir = normalize(vec3<f32>(sin_t * cos(phi), cos(theta), sin_t * sin(phi)));
  let rgb = select(eval_studio_softbox(dir), eval_sky_dome(dir, normalize(params.sun_dir.xyz)), params.mode != 0u);
  return vec4<f32>(max(rgb * params.exposure, vec3<f32>(0.0)), 1.0);
}
`;

/**
 * Texture-native Stage 1: Synthesizes all 6 faces of a `rgba16float` cubemap
 * (`texture_storage_2d_array<rgba16float, write>`) in 1 compute dispatch.
 *
 * Modes:
 *  0 = Procedural Studio Softbox Room (azimuth-aligned to world sun_dir)
 *  1 = Procedural Rayleigh/Mie Sky Dome (suppresses 16-nit solar disk when has_analytic_sun != 0)
 *  2 = User `scene.background` Equirectangular 2D Texture (no fabricated HDR peaks)
 *  3 = User `scene.background` CubeTexture (no fabricated HDR peaks)
 */
export const COMPUTE_IBL_SOURCE_CUBE_WGSL = /* wgsl */ `
struct SourceCubeParams {
  mode: u32,
  size: u32,
  has_analytic_sun: u32,
  flags: u32,             // bit 0: flipY for equirect, bit 1: decode sRGB
  sun_dir: vec4<f32>,     // xyz: normalized toward-sun direction, w: exposure
  light_color: vec4<f32>, // rgb: normalized primary light tint, w: fold_mode (0=none, 1=absorb-key, 2=zero-key)
  bg_tint: vec4<f32>,     // rgb: solid scene.background color, w: tint strength [0..1]
  folded_sky: vec4<f32>,  // rgb: (ambient + hemiSky) / PI, w: has_hemi_polarity (0 or 1)
  folded_ground: vec4<f32>, // rgb: (ambient + hemiGround) / PI, w: unused
  folded_up: vec4<f32>,   // xyz: normalized hemisphere up vector, w: unused
}

@group(0) @binding(0) var<uniform> u_src: SourceCubeParams;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var src_pano: texture_2d<f32>;
@group(0) @binding(3) var src_cube_in: texture_cube<f32>;
@group(0) @binding(4) var dst_cube: texture_storage_2d_array<rgba16float, write>;

const PI: f32 = 3.141592653589793;

fn cube_direction(face: u32, uv: vec2<f32>) -> vec3<f32> {
  let p = uv * 2.0 - vec2<f32>(1.0);
  var d = vec3<f32>(1.0, -p.y, -p.x);
  switch (face) {
    case 1u: { d = vec3<f32>(-1.0, -p.y, p.x); }
    case 2u: { d = vec3<f32>(p.x, 1.0, p.y); }
    case 3u: { d = vec3<f32>(p.x, -1.0, -p.y); }
    case 4u: { d = vec3<f32>(p.x, -p.y, 1.0); }
    case 5u: { d = vec3<f32>(-p.x, -p.y, -1.0); }
    default: {}
  }
  return normalize(d);
}

fn softbox_panel(dir: vec3<f32>, center: vec3<f32>, right: vec3<f32>, up: vec3<f32>, half_ext: vec2<f32>, softness: f32) -> f32 {
  let d = dot(dir, center);
  if (d <= 0.05) { return 0.0; }
  let proj = dir / d - center;
  let px = abs(dot(proj, right)) / max(half_ext.x, 1e-4);
  let py = abs(dot(proj, up)) / max(half_ext.y, 1e-4);
  let edge = max(px, py);
  return 1.0 - smoothstep(1.0 - softness, 1.0 + softness, edge);
}

fn srgb_to_linear_vec3(c: vec3<f32>) -> vec3<f32> {
  let lo = c / 12.92;
  let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
  return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn eval_zero_key_sculpted(dir: vec3<f32>, sky_e: vec3<f32>, ground_e: vec3<f32>, up_dir: vec3<f32>, has_hemi: bool) -> vec3<f32> {
  // Zero-key safety rule (F3D-VQ2.11): preserve total spherical mean verbatim
  // while adding a gentle zenith-to-ground gradient (~1.25x top / ~0.75x bottom diffuse)
  // so CAD/clay previews gain soft sculpted grounding without ever going dark.
  let mean_e = 0.5 * (sky_e + ground_e);
  let y_u = clamp(dot(dir, up_dir), -1.0, 1.0);
  if (!has_hemi) {
    return max(mean_e * (1.0 + 0.48 * y_u), vec3<f32>(0.0));
  }
  let dipole = 0.5 * (sky_e - ground_e);
  let hemi_rad = max(mean_e + dipole * y_u, vec3<f32>(0.0));
  // If hemisphere sky and ground have nearly identical luminance, blend gentle zenith sculpting
  let sky_l = dot(sky_e, vec3<f32>(0.2126, 0.7152, 0.0722));
  let gnd_l = dot(ground_e, vec3<f32>(0.2126, 0.7152, 0.0722));
  let contrast = abs(sky_l - gnd_l) / max(sky_l + gnd_l, 1e-4);
  let clay = max(mean_e * (1.0 + 0.30 * y_u), vec3<f32>(0.0));
  return mix(clay, hemi_rad, clamp(contrast * 3.0, 0.0, 1.0));
}

fn eval_studio_softbox_aligned(
  dir_world: vec3<f32>,
  sun_dir: vec3<f32>,
  light_tint: vec3<f32>,
  bg_tint: vec4<f32>,
  has_sun: bool,
  fold_active: bool,
  folded_sky: vec3<f32>,
  folded_ground: vec3<f32>,
  folded_up: vec3<f32>,
  has_hemi: bool,
) -> vec3<f32> {
  // Align studio rig azimuth around Y so key softbox faces the primary light azimuth
  var dir = dir_world;
  let hlen = length(sun_dir.xz);
  if (hlen > 1e-3) {
    let sx = sun_dir.x / hlen;
    let sz = sun_dir.z / hlen;
    // Default key azimuth unit vector normalize(0.22, 0.32) = (0.5665288, 0.8240419)
    let kx = 0.5665288;
    let kz = 0.8240419;
    let cos_a = sx * kx + sz * kz;
    let sin_a = sx * kz - sz * kx;
    dir = vec3<f32>(dir_world.x * cos_a - dir_world.z * sin_a, dir_world.y, dir_world.x * sin_a + dir_world.z * cos_a);
  }

  let up_t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  var wall_base = mix(vec3<f32>(0.09, 0.095, 0.11), vec3<f32>(0.18, 0.19, 0.22), smoothstep(0.35, 0.72, up_t));
  var floor_bounce = mix(vec3<f32>(0.16, 0.15, 0.14), vec3<f32>(0.08, 0.08, 0.085), clamp(-dir.y * 1.4, 0.0, 1.0));
  if (bg_tint.w > 0.0) {
    let bt = max(bg_tint.rgb, vec3<f32>(0.0));
    let bt_luma = max(dot(bt, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
    let norm_bt = bt * min(0.35 / bt_luma, 1.5);
    wall_base = mix(wall_base, norm_bt, clamp(bg_tint.w, 0.0, 0.5));
    floor_bounce = mix(floor_bounce, norm_bt * 0.45, clamp(bg_tint.w, 0.0, 0.45));
  }
  var radiance = select(floor_bounce, wall_base, dir.y >= 0.0);

  // Energy-conserving flat-ambient folding (mode 1): absorb author's Ambient/Hemisphere
  // chromaticity and calibrate fill to Cycles' sculpted 1:6-1:12 key-to-fill contrast
  // instead of stacking flat AmbientLight on top of full-strength studio softboxes!
  var softbox_scale = 1.0;
  if (fold_active) {
    let f_mean = 0.5 * (folded_sky + folded_ground);
    let f_luma = dot(f_mean, vec3<f32>(0.2126, 0.7152, 0.0722));
    let up_w = clamp(dot(dir_world, folded_up) * 0.5 + 0.5, 0.0, 1.0);
    let f_dir = select(f_mean, mix(folded_ground, folded_sky, up_w), has_hemi);
    let f_dir_luma = max(dot(f_dir, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
    let norm_f = f_dir * (min(f_dir_luma, 0.16) / f_dir_luma);
    radiance = mix(radiance * 0.45, norm_f, 0.35);
    softbox_scale = clamp(0.28 + 0.16 * (f_luma / 0.28), 0.28, 0.48);
  }

  // 1. Primary warm overhead softbox key light (crisp 256^2 panel edges;
  // narrower strip when an analytic sun is already present so chrome keeps crisp
  // HDR strips while matte shadows retain dramatic key-to-fill contrast!)
  let strip_scale = select(1.0, 0.74, has_sun);
  let key_n = normalize(vec3<f32>(0.22, 0.92, 0.32));
  let key_r = normalize(cross(vec3<f32>(0.0, 0.0, 1.0), key_n));
  let key_u = cross(key_n, key_r);
  let key_mask = softbox_panel(dir, key_n, key_r, key_u, vec2<f32>(0.58, 0.38) * strip_scale, 0.14);
  let key_gain = select(5.8, 4.2, has_sun) * softbox_scale;
  radiance += vec3<f32>(1.0, 0.96, 0.90) * light_tint * (key_gain * key_mask);

  // 2. Cool cyan-white rim/fill vertical strip on -X/+Z
  let rim_n = normalize(vec3<f32>(-0.82, 0.34, 0.46));
  let rim_r = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), rim_n));
  let rim_u = cross(rim_n, rim_r);
  let rim_mask = softbox_panel(dir, rim_n, rim_r, rim_u, vec2<f32>(0.26, 0.62) * strip_scale, 0.16);
  radiance += vec3<f32>(0.76, 0.88, 1.0) * (select(3.5, 2.8, has_sun) * softbox_scale * rim_mask);

  // 3. Warm amber accent kicker on +X/-Z
  let kick_n = normalize(vec3<f32>(0.78, 0.28, -0.56));
  let kick_r = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), kick_n));
  let kick_u = cross(kick_n, kick_r);
  let kick_mask = softbox_panel(dir, kick_n, kick_r, kick_u, vec2<f32>(0.32, 0.46) * strip_scale, 0.18);
  radiance += vec3<f32>(1.0, 0.84, 0.66) * (select(2.4, 1.9, has_sun) * softbox_scale * kick_mask);

  // 4. Broad soft rear bounce strip
  let back_n = normalize(vec3<f32>(-0.15, 0.25, -0.95));
  let back_r = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), back_n));
  let back_u = cross(back_n, back_r);
  let back_mask = softbox_panel(dir, back_n, back_r, back_u, vec2<f32>(0.85, 0.22) * strip_scale, 0.28);
  radiance += vec3<f32>(0.85, 0.89, 0.95) * (select(1.15, 0.85, has_sun) * softbox_scale * back_mask);

  return radiance;
}

fn eval_sky_dome_aligned(
  dir: vec3<f32>,
  sun_dir: vec3<f32>,
  has_sun: bool,
  light_tint: vec3<f32>,
  bg_tint: vec4<f32>,
  fold_active: bool,
  folded_sky: vec3<f32>,
  folded_ground: vec3<f32>,
  folded_up: vec3<f32>,
  has_hemi: bool,
) -> vec3<f32> {
  let y = dir.y;
  let horizon_t = pow(1.0 - clamp(max(y, 0.0), 0.0, 1.0), 3.4);
  let zenith_col = vec3<f32>(0.15, 0.40, 0.90);
  let horizon_col = vec3<f32>(0.84, 0.90, 0.98);
  let sun_elev = clamp(sun_dir.y, -0.2, 1.0);
  var warm_horizon = mix(vec3<f32>(1.0, 0.62, 0.36), horizon_col, smoothstep(0.05, 0.45, sun_elev));
  var ground = mix(vec3<f32>(0.24, 0.22, 0.19), vec3<f32>(0.09, 0.085, 0.08), clamp(-y * 1.6, 0.0, 1.0));
  if (bg_tint.w > 0.0) {
    let bt = max(bg_tint.rgb, vec3<f32>(0.0));
    warm_horizon = mix(warm_horizon, bt * 1.15, clamp(bg_tint.w, 0.0, 0.4));
    ground = mix(ground, bt * 0.28, clamp(bg_tint.w, 0.0, 0.45));
  }
  var sky = mix(zenith_col, warm_horizon, horizon_t) * 1.15;

  // Mie forward scattering aureole; exclude crisp 16-nit solar disk when an analytic
  // DirectionalLight is already present so direct + IBL never double-sun chrome!
  let cos_sun = dot(dir, sun_dir);
  let mie_halo = select(
    pow(max(cos_sun, 0.0), 12.0) * 0.65 + pow(max(cos_sun, 0.0), 96.0) * 2.4,
    pow(max(cos_sun, 0.0), 10.0) * 0.55 + pow(max(cos_sun, 0.0), 40.0) * 1.15,
    has_sun,
  );
  let sun_disk = select(smoothstep(0.9972, 0.9994, cos_sun) * 12.0, 0.0, has_sun);
  let sun_tint = mix(vec3<f32>(1.0, 0.72, 0.42), vec3<f32>(1.0, 0.95, 0.86), smoothstep(0.05, 0.45, sun_elev)) * light_tint;
  sky += sun_tint * (mie_halo + sun_disk);

  var out_rgb = mix(ground, sky, smoothstep(-0.04, 0.04, y));
  if (fold_active) {
    let f_mean = 0.5 * (folded_sky + folded_ground);
    let f_luma = dot(f_mean, vec3<f32>(0.2126, 0.7152, 0.0722));
    let up_w = clamp(dot(dir, folded_up) * 0.5 + 0.5, 0.0, 1.0);
    let f_dir = select(f_mean, mix(folded_ground, folded_sky, up_w), has_hemi);
    let f_dir_luma = max(dot(f_dir, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
    let norm_f = f_dir * (min(f_dir_luma, 0.24) / f_dir_luma);
    let fill_scale = clamp(0.45 + 0.18 * (f_luma / 0.28), 0.45, 0.68);
    out_rgb = mix(out_rgb * fill_scale, norm_f, 0.22);
  }
  return out_rgb;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let size = u_src.size;
  let face = gid.z;
  if (gid.x >= size || gid.y >= size || face >= 6u) { return; }
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / f32(size);
  let dir = cube_direction(face, uv);
  let sun_len = length(u_src.sun_dir.xyz);
  let sun_n = select(normalize(vec3<f32>(0.42, 0.58, 0.70)), u_src.sun_dir.xyz / sun_len, sun_len > 1e-4);
  let has_sun = u_src.has_analytic_sun != 0u;
  let light_tint = max(u_src.light_color.rgb, vec3<f32>(0.0));
  let fold_mode = u32(u_src.light_color.w + 0.5);
  let has_hemi = u_src.folded_sky.w > 0.5;
  let up_len = length(u_src.folded_up.xyz);
  let f_up = select(vec3<f32>(0.0, 1.0, 0.0), u_src.folded_up.xyz / up_len, up_len > 1e-4);
  var rgb = vec3<f32>(0.0);
  if (u_src.mode == 0u || u_src.mode == 1u) {
    if (fold_mode == 2u) {
      rgb = eval_zero_key_sculpted(dir, max(u_src.folded_sky.rgb, vec3<f32>(0.0)), max(u_src.folded_ground.rgb, vec3<f32>(0.0)), f_up, has_hemi);
    } else if (u_src.mode == 0u) {
      rgb = eval_studio_softbox_aligned(dir, sun_n, light_tint, u_src.bg_tint, has_sun, fold_mode == 1u, max(u_src.folded_sky.rgb, vec3<f32>(0.0)), max(u_src.folded_ground.rgb, vec3<f32>(0.0)), f_up, has_hemi);
    } else {
      rgb = eval_sky_dome_aligned(dir, sun_n, has_sun, light_tint, u_src.bg_tint, fold_mode == 1u, max(u_src.folded_sky.rgb, vec3<f32>(0.0)), max(u_src.folded_ground.rgb, vec3<f32>(0.0)), f_up, has_hemi);
    }
  } else if (u_src.mode == 2u) {
    // Equirectangular scene.background: exact animation_environment.mjs mapping
    let u_eq = fract(atan2(dir.z, dir.x) / (2.0 * PI) + 0.5);
    let v_raw = acos(clamp(dir.y, -1.0, 1.0)) / PI;
    let v_eq = select(v_raw, 1.0 - v_raw, (u_src.flags & 1u) != 0u);
    rgb = textureSampleLevel(src_pano, linear_sampler, vec2<f32>(u_eq, v_eq), 0.0).rgb;
    if ((u_src.flags & 2u) != 0u) { rgb = srgb_to_linear_vec3(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0))); }
  } else if (u_src.mode == 4u) {
    // Hillaire (EGSR 2020) non-linear horizon-clustered 192x108 Sky-View LUT:
    // solar disk is strictly excluded from LUT (painted only in visible backdrop)
    // so analytic sun + IBL never double-sun chrome.
    let el = asin(clamp(dir.y, -1.0, 1.0));
    let az = atan2(dir.x, -dir.z);
    let u_sky = fract(az / (2.0 * PI));
    let v_sky = clamp(0.5 - 0.5 * sign(el) * sqrt(abs(el) / (0.5 * PI)), 0.0, 1.0);
    rgb = textureSampleLevel(src_pano, linear_sampler, vec2<f32>(u_sky, v_sky), 0.0).rgb;
  } else {
    rgb = textureSampleLevel(src_cube_in, linear_sampler, dir, 0.0).rgb;
    if ((u_src.flags & 2u) != 0u) { rgb = srgb_to_linear_vec3(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0))); }
  }
  rgb = max(rgb * u_src.sun_dir.w, vec3<f32>(0.0));
  textureStore(dst_cube, vec2<i32>(gid.xy), i32(face), vec4<f32>(rgb, 1.0));
}
`;

/**
 * Texture-native Stage 2: 3-level Single-Pass Downsampler (SPD) for cubemap
 * `texture_2d_array<rgba16float>` mip generation (3 storage textures <= WebGPU min limit 4).
 */
export const COMPUTE_CUBE_SPD_MIP_WGSL = /* wgsl */ `
struct SpdCubeParams {
  src_size: u32,
  write_m2: u32,
  write_m3: u32,
  _pad0: u32,
}

@group(0) @binding(0) var<uniform> u_spd: SpdCubeParams;
@group(0) @binding(1) var src_mip: texture_2d_array<f32>;
@group(0) @binding(2) var dst_m1: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var dst_m2: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(4) var dst_m3: texture_storage_2d_array<rgba16float, write>;

var<workgroup> tile1: array<vec4<f32>, 64>;
var<workgroup> tile2: array<vec4<f32>, 16>;

fn load_src(x: u32, y: u32, face: i32) -> vec4<f32> {
  let lim = u_spd.src_size - 1u;
  return textureLoad(src_mip, vec2<i32>(i32(min(x, lim)), i32(min(y, lim))), face, 0);
}

@compute @workgroup_size(8, 8, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let face = i32(wid.z);
  if (u_spd.src_size == 0u || wid.z >= 6u) { return; }
  let m1_size = max(u_spd.src_size >> 1u, 1u);
  let gx1 = wid.x * 8u + lid.x;
  let gy1 = wid.y * 8u + lid.y;
  let bx = gx1 * 2u;
  let by = gy1 * 2u;
  let v1 = 0.25 * (
    load_src(bx, by, face) +
    load_src(bx + 1u, by, face) +
    load_src(bx, by + 1u, face) +
    load_src(bx + 1u, by + 1u, face)
  );
  tile1[lid.y * 8u + lid.x] = v1;
  if (gx1 < m1_size && gy1 < m1_size) {
    textureStore(dst_m1, vec2<i32>(i32(gx1), i32(gy1)), face, v1);
  }
  workgroupBarrier();

  if (lid.x < 4u && lid.y < 4u) {
    let lx = lid.x * 2u;
    let ly = lid.y * 2u;
    let v2 = 0.25 * (
      tile1[ly * 8u + lx] + tile1[ly * 8u + lx + 1u] +
      tile1[(ly + 1u) * 8u + lx] + tile1[(ly + 1u) * 8u + lx + 1u]
    );
    tile2[lid.y * 4u + lid.x] = v2;
    if (u_spd.write_m2 != 0u) {
      let m2_size = max(m1_size >> 1u, 1u);
      let gx2 = wid.x * 4u + lid.x;
      let gy2 = wid.y * 4u + lid.y;
      if (gx2 < m2_size && gy2 < m2_size) {
        textureStore(dst_m2, vec2<i32>(i32(gx2), i32(gy2)), face, v2);
      }
    }
  }
  workgroupBarrier();

  if (u_spd.write_m3 != 0u && lid.x < 2u && lid.y < 2u) {
    let lx = lid.x * 2u;
    let ly = lid.y * 2u;
    let v3 = 0.25 * (
      tile2[ly * 4u + lx] + tile2[ly * 4u + lx + 1u] +
      tile2[(ly + 1u) * 4u + lx] + tile2[(ly + 1u) * 4u + lx + 1u]
    );
    let m3_size = max(m1_size >> 2u, 1u);
    let gx3 = wid.x * 2u + lid.x;
    let gy3 = wid.y * 2u + lid.y;
    if (gx3 < m3_size && gy3 < m3_size) {
      textureStore(dst_m3, vec2<i32>(i32(gx3), i32(gy3)), face, v3);
    }
  }
}
`;

/**
 * Texture-native Stage 3A: Colbert-Krivanek Filtered Importance Sampling (FIS)
 * GGX specular cubemap prefilter. Reads `src_cube: texture_cube<f32>` with
 * hardware seamless cross-face filtering and solid-angle mip selection, writing
 * directly to `dst_mip: texture_storage_2d_array<rgba16float, write>`.
 * Supports both full 6-face cold bake (`face_start = 0`) and 1-face/frame
 * amortized sun/light tracking (`face_start = 0..5`, `dispatch Z = 1`).
 */
export const COMPUTE_PMREM_FIS_CUBE_WGSL = /* wgsl */ `
struct FisPmremParams {
  src_size: u32,
  dst_size: u32,
  sample_count: u32,
  face_start: u32,
  roughness: f32,
  max_src_mip: f32,
  _pad0: f32,
  _pad1: f32,
}

@group(0) @binding(0) var<uniform> u_fis: FisPmremParams;
@group(0) @binding(1) var src_cube: texture_cube<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var dst_mip: texture_storage_2d_array<rgba16float, write>;

const PI: f32 = 3.141592653589793;

fn cube_direction(face: u32, uv: vec2<f32>) -> vec3<f32> {
  let p = uv * 2.0 - vec2<f32>(1.0);
  var d = vec3<f32>(1.0, -p.y, -p.x);
  switch (face) {
    case 1u: { d = vec3<f32>(-1.0, -p.y, p.x); }
    case 2u: { d = vec3<f32>(p.x, 1.0, p.y); }
    case 3u: { d = vec3<f32>(p.x, -1.0, -p.y); }
    case 4u: { d = vec3<f32>(p.x, -p.y, 1.0); }
    case 5u: { d = vec3<f32>(-p.x, -p.y, -1.0); }
    default: {}
  }
  return normalize(d);
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, a: f32) -> vec3<f32> {
  let phi = 2.0 * PI * xi.x;
  let cos_theta = sqrt((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6));
  let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
  let h = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
  let tangent = normalize(cross(up, n));
  let bitangent = cross(n, tangent);
  return normalize(tangent * h.x + bitangent * h.y + n * h.z);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let size = u_fis.dst_size;
  let face = u_fis.face_start + gid.z;
  if (gid.x >= size || gid.y >= size || face >= 6u) { return; }

  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / f32(size);
  let n = cube_direction(face, uv);

  // Mip 0 (roughness ~ 0): exact mirror sample directly from mip 0
  if (u_fis.roughness <= 1e-4) {
    let mirror = textureSampleLevel(src_cube, linear_sampler, n, 0.0).rgb;
    textureStore(dst_mip, vec2<i32>(gid.xy), i32(face), vec4<f32>(mirror, 1.0));
    return;
  }

  let v = n;
  let a = max(u_fis.roughness * u_fis.roughness, 1e-4);
  let a2 = a * a;
  let fsrc = f32(u_fis.src_size);
  let sa_texel = (4.0 * PI) / (6.0 * fsrc * fsrc);
  let count = max(u_fis.sample_count, 1u);
  let fcount = f32(count);

  var prefiltered = vec3<f32>(0.0);
  var total_weight = 0.0;
  for (var i: u32 = 0u; i < count; i = i + 1u) {
    let xi = vec2<f32>(f32(i) / fcount, f32(reverseBits(i)) * 2.3283064365386963e-10);
    let h = importance_sample_ggx(xi, n, a);
    let l = normalize(2.0 * dot(v, h) * h - v);
    let ndotl = dot(n, l);
    if (ndotl > 0.0) {
      let ndoth = max(dot(n, h), 0.0);
      let vdoth = max(dot(v, h), 0.0);
      let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
      let d_ggx = a2 / max(PI * denom * denom, 1e-6);
      let pdf = max((d_ggx * ndoth) / max(4.0 * vdoth, 1e-6), 1e-6);
      let sa_sample = 1.0 / max(fcount * pdf, 1e-6);
      let mip_s = clamp(0.5 * log2(sa_sample / sa_texel) + 1.0, 0.0, u_fis.max_src_mip);
      let c = textureSampleLevel(src_cube, linear_sampler, l, mip_s).rgb;
      prefiltered += c * ndotl;
      total_weight += ndotl;
    }
  }
  let out_rgb = prefiltered / max(total_weight, 1e-5);
  textureStore(dst_mip, vec2<i32>(gid.xy), i32(face), vec4<f32>(out_rgb, 1.0));
}
`;

/**
 * Texture-native Stage 3B-1: 1-workgroup L2 Spherical Harmonics diffuse irradiance
 * projector (computes exact solid-angle-weighted 9-band SH E/pi coefficients).
 * Workgroup shared memory: 64 * 9 * 16 = 9,216 B (< 16 KB WebGPU core limit).
 */
export const COMPUTE_IBL_SH_PROJECT_WGSL = /* wgsl */ `
struct ShProjectParams {
  sample_size: u32,
  mip_level: u32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> u_sh: ShProjectParams;
@group(0) @binding(1) var src_cube: texture_cube<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var<storage, read_write> sh_out: array<vec4<f32>, 9>;

const PI: f32 = 3.141592653589793;

var<workgroup> sh_work: array<array<vec4<f32>, 9>, 64>;

fn cube_direction(face: u32, uv: vec2<f32>) -> vec3<f32> {
  let p = uv * 2.0 - vec2<f32>(1.0);
  var d = vec3<f32>(1.0, -p.y, -p.x);
  switch (face) {
    case 1u: { d = vec3<f32>(-1.0, -p.y, p.x); }
    case 2u: { d = vec3<f32>(p.x, 1.0, p.y); }
    case 3u: { d = vec3<f32>(p.x, -1.0, -p.y); }
    case 4u: { d = vec3<f32>(p.x, -p.y, 1.0); }
    case 5u: { d = vec3<f32>(-p.x, -p.y, -1.0); }
    default: {}
  }
  return normalize(d);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.y * 8u + lid.x;
  let n = max(u_sh.sample_size, 4u);
  let face_texels = n * n;
  let total_texels = 6u * face_texels;
  let mip_f = f32(u_sh.mip_level);
  let fn_f = f32(n);

  var acc: array<vec3<f32>, 9>;
  for (var k = 0u; k < 9u; k = k + 1u) { acc[k] = vec3<f32>(0.0); }
  var omega_sum = 0.0;

  for (var idx = tid; idx < total_texels; idx = idx + 64u) {
    let face = idx / face_texels;
    let rem = idx - face * face_texels;
    let y = rem / n;
    let x = rem - y * n;
    let uv = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) / fn_f;
    let p = uv * 2.0 - vec2<f32>(1.0);
    let r2 = 1.0 + p.x * p.x + p.y * p.y;
    let d_omega = 4.0 / (fn_f * fn_f * r2 * sqrt(r2));
    let d = cube_direction(face, uv);
    let c = textureSampleLevel(src_cube, linear_sampler, d, mip_f).rgb * d_omega;
    omega_sum += d_omega;

    acc[0] += c * 0.28209479;
    acc[1] += c * (0.48860251 * d.y);
    acc[2] += c * (0.48860251 * d.z);
    acc[3] += c * (0.48860251 * d.x);
    acc[4] += c * (1.09254843 * d.x * d.y);
    acc[5] += c * (1.09254843 * d.y * d.z);
    acc[6] += c * (0.31539157 * (3.0 * d.z * d.z - 1.0));
    acc[7] += c * (1.09254843 * d.x * d.z);
    acc[8] += c * (0.54627422 * (d.x * d.x - d.y * d.y));
  }

  for (var k = 0u; k < 9u; k = k + 1u) {
    sh_work[tid][k] = vec4<f32>(acc[k], select(0.0, omega_sum, k == 0u));
  }
  workgroupBarrier();

  for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      for (var k = 0u; k < 9u; k = k + 1u) {
        sh_work[tid][k] = sh_work[tid][k] + sh_work[tid + stride][k];
      }
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    let norm = (4.0 * PI) / max(sh_work[0][0].w, 1e-5);
    // Ramamoorthi-Hanrahan irradiance convolution factors divided by PI (E / pi)
    sh_out[0] = vec4<f32>(sh_work[0][0].rgb * (norm * 1.0), 0.0);
    sh_out[1] = vec4<f32>(sh_work[0][1].rgb * (norm * 0.66666667), 0.0);
    sh_out[2] = vec4<f32>(sh_work[0][2].rgb * (norm * 0.66666667), 0.0);
    sh_out[3] = vec4<f32>(sh_work[0][3].rgb * (norm * 0.66666667), 0.0);
    sh_out[4] = vec4<f32>(sh_work[0][4].rgb * (norm * 0.25), 0.0);
    sh_out[5] = vec4<f32>(sh_work[0][5].rgb * (norm * 0.25), 0.0);
    sh_out[6] = vec4<f32>(sh_work[0][6].rgb * (norm * 0.25), 0.0);
    sh_out[7] = vec4<f32>(sh_work[0][7].rgb * (norm * 0.25), 0.0);
    sh_out[8] = vec4<f32>(sh_work[0][8].rgb * (norm * 0.25), 0.0);
  }
}
`;

/**
 * Texture-native Stage 3B-2: Evaluates 9-band L2 SH diffuse irradiance (E/pi)
 * into a 16x16x6 `rgba16float` cubemap matching the existing receiver interface.
 */
export const COMPUTE_IBL_SH_EVAL_CUBE_WGSL = /* wgsl */ `
struct ShEvalParams {
  size: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<uniform> u_eval: ShEvalParams;
@group(0) @binding(1) var<storage, read> sh_in: array<vec4<f32>, 9>;
@group(0) @binding(2) var dst_diff: texture_storage_2d_array<rgba16float, write>;

fn cube_direction(face: u32, uv: vec2<f32>) -> vec3<f32> {
  let p = uv * 2.0 - vec2<f32>(1.0);
  var d = vec3<f32>(1.0, -p.y, -p.x);
  switch (face) {
    case 1u: { d = vec3<f32>(-1.0, -p.y, p.x); }
    case 2u: { d = vec3<f32>(p.x, 1.0, p.y); }
    case 3u: { d = vec3<f32>(p.x, -1.0, -p.y); }
    case 4u: { d = vec3<f32>(p.x, -p.y, 1.0); }
    case 5u: { d = vec3<f32>(-p.x, -p.y, -1.0); }
    default: {}
  }
  return normalize(d);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let size = u_eval.size;
  let face = gid.z;
  if (gid.x >= size || gid.y >= size || face >= 6u) { return; }
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / f32(size);
  let d = cube_direction(face, uv);
  var e = sh_in[0].rgb * 0.28209479;
  e += sh_in[1].rgb * (0.48860251 * d.y);
  e += sh_in[2].rgb * (0.48860251 * d.z);
  e += sh_in[3].rgb * (0.48860251 * d.x);
  e += sh_in[4].rgb * (1.09254843 * d.x * d.y);
  e += sh_in[5].rgb * (1.09254843 * d.y * d.z);
  e += sh_in[6].rgb * (0.31539157 * (3.0 * d.z * d.z - 1.0));
  e += sh_in[7].rgb * (1.09254843 * d.x * d.z);
  e += sh_in[8].rgb * (0.54627422 * (d.x * d.x - d.y * d.y));
  textureStore(dst_diff, vec2<i32>(gid.xy), i32(face), vec4<f32>(max(e, vec3<f32>(0.0)), 1.0));
}
`;

const DEFAULT_SUN_DIR = Object.freeze([0.42, 0.58, 0.70]);
const SUN_ANGLE_THRESHOLD_COS = Math.cos((0.5 * Math.PI) / 180); // 0.5 degrees

/**
 * Pure helper: normalize a world-space sun direction with degenerate zero-length guard.
 */
export function normalizeSunDirection(dir, fallback = DEFAULT_SUN_DIR) {
  if (!dir || dir.length < 3) {
    const fl = Math.hypot(fallback[0], fallback[1], fallback[2]) || 1;
    return [fallback[0] / fl, fallback[1] / fl, fallback[2] / fl];
  }
  const [x, y, z] = dir;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    const fl = Math.hypot(fallback[0], fallback[1], fallback[2]) || 1;
    return [fallback[0] / fl, fallback[1] / fl, fallback[2] / fl];
  }
  const len = Math.hypot(x, y, z);
  if (len <= 1e-6) {
    const fl = Math.hypot(fallback[0], fallback[1], fallback[2]) || 1;
    return [fallback[0] / fl, fallback[1] / fl, fallback[2] / fl];
  }
  return [x / len, y / len, z / len];
}

/**
 * Pure helper: extract the dominant DirectionalLight/SunLight world direction
 * (vector pointing TOWARD the sun) and normalized color tint from a Three.js node list.
 */
export function extractDominantSunLight(nodes, {excludedNodeObject = null, layerFilter = null} = {}) {
  let best = null;
  let bestScore = -1;
  if (Array.isArray(nodes)) {
    lights: for (const obj of nodes) {
      if (!obj || !obj.isLight || (!obj.isDirectionalLight && !obj.isSunLight)) continue;
      if (layerFilter && !layerFilter(obj)) continue;
      for (let cur = obj; cur; cur = cur.parent) {
        if (cur.visible === false || excludedNodeObject?.(cur)) continue lights;
      }
      const intensity = Number.isFinite(obj.intensity) ? Math.max(0, obj.intensity) : 0;
      const c = obj.color;
      const r = Number.isFinite(c?.r) ? Math.max(0, c.r) : 1;
      const g = Number.isFinite(c?.g) ? Math.max(0, c.g) : 1;
      const b = Number.isFinite(c?.b) ? Math.max(0, c.b) : 1;
      const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const score = intensity * luma;
      if (score > bestScore && score > 1e-6) {
        bestScore = score;
        best = { obj, r, g, b };
      }
    }
  }
  if (!best) {
    return {
      hasAnalyticSun: false,
      sunDirection: normalizeSunDirection(DEFAULT_SUN_DIR),
      lightColor: [1, 1, 1],
    };
  }
  const { obj, r, g, b } = best;
  const readPos = (o) => {
    if (!o) return [0, 0, 0];
    const mw = o.matrixWorld?.elements;
    const isIdentity = mw && mw.length >= 16 &&
      mw[0] === 1 && mw[1] === 0 && mw[2] === 0 && mw[3] === 0 &&
      mw[4] === 0 && mw[5] === 1 && mw[6] === 0 && mw[7] === 0 &&
      mw[8] === 0 && mw[9] === 0 && mw[10] === 1 && mw[11] === 0 &&
      mw[12] === 0 && mw[13] === 0 && mw[14] === 0 && mw[15] === 1;
    if (mw && mw.length >= 16 && !isIdentity) {
      return [mw[12], mw[13], mw[14]];
    }
    // Pure read-only ancestor composition when matrixWorld has not yet been updated
    // (e.g. during prepare() before the first render(), or an unparented light.target).
    let x = 0, y = 0, z = 0;
    for (let cur = o; cur; cur = cur.parent) {
      const sx = cur.scale?.x ?? 1, sy = cur.scale?.y ?? 1, sz = cur.scale?.z ?? 1;
      x *= sx; y *= sy; z *= sz;
      const q = cur.quaternion;
      if (q && (q.x !== 0 || q.y !== 0 || q.z !== 0 || q.w !== 1)) {
        const qx = q.x, qy = q.y, qz = q.z, qw = q.w;
        const ix = qw * x + qy * z - qz * y;
        const iy = qw * y + qz * x - qx * z;
        const iz = qw * z + qx * y - qy * x;
        const iw = -qx * x - qy * y - qz * z;
        x = ix * qw + iw * -qx + iy * -qz - iz * -qy;
        y = iy * qw + iw * -qy + iz * -qx - ix * -qz;
        z = iz * qw + iw * -qz + ix * -qy - iy * -qx;
      }
      x += cur.position?.x ?? 0;
      y += cur.position?.y ?? 0;
      z += cur.position?.z ?? 0;
    }
    return [x, y, z];
  };
  const lp = readPos(obj);
  const lt = obj.isSunLight ? [0, 0, 0] : readPos(obj.target);
  const maxC = Math.max(r, g, b, 1e-4);
  return {
    hasAnalyticSun: true,
    sunDirection: normalizeSunDirection([lp[0] - lt[0], lp[1] - lt[1], lp[2] - lt[2]]),
    lightColor: [r / maxC, g / maxC, b / maxC],
  };
}

function readObjectWorldPosReadOnly(o) {
  if (!o) return [0, 0, 0];
  const mw = o.matrixWorld?.elements;
  const isIdentity = mw && mw.length >= 16 &&
    mw[0] === 1 && mw[1] === 0 && mw[2] === 0 && mw[3] === 0 &&
    mw[4] === 0 && mw[5] === 1 && mw[6] === 0 && mw[7] === 0 &&
    mw[8] === 0 && mw[9] === 0 && mw[10] === 1 && mw[11] === 0 &&
    mw[12] === 0 && mw[13] === 0 && mw[14] === 0 && mw[15] === 1;
  if (mw && mw.length >= 16 && !isIdentity) {
    return [mw[12], mw[13], mw[14]];
  }
  let x = 0, y = 0, z = 0;
  for (let cur = o; cur; cur = cur.parent) {
    const sx = cur.scale?.x ?? 1, sy = cur.scale?.y ?? 1, sz = cur.scale?.z ?? 1;
    x *= sx; y *= sy; z *= sz;
    const q = cur.quaternion;
    if (q && (q.x !== 0 || q.y !== 0 || q.z !== 0 || q.w !== 1)) {
      const qx = q.x, qy = q.y, qz = q.z, qw = q.w;
      const ix = qw * x + qy * z - qz * y;
      const iy = qw * y + qz * x - qx * z;
      const iz = qw * z + qx * y - qy * x;
      const iw = -qx * x - qy * y - qz * z;
      x = ix * qw + iw * -qx + iy * -qz - iz * -qy;
      y = iy * qw + iw * -qy + iz * -qx - ix * -qz;
      z = iz * qw + iw * -qz + ix * -qy - iy * -qx;
    }
    x += cur.position?.x ?? 0;
    y += cur.position?.y ?? 0;
    z += cur.position?.z ?? 0;
  }
  return [x, y, z];
}

/**
 * Pure helper (`F3D-VQ2.11`): extract foldable `AmbientLight` and `HemisphereLight`
 * energy for absorption into occluded auto-IBL SH without mutating ANY JS light
 * or material property. Detects zero-key ambient-only scenes for exact spherical
 * luminance preservation with soft zenith-to-ground clay sculpting.
 */
export function extractFoldableAmbientLights(nodes, {
  hasUserEnvironment = false,
  foldFlatAmbient = true,
  indirectAlbedoCap = 0.85,
  excludedNodeObject = null,
  layerFilter = null,
} = {}) {
  const zero = Object.freeze([0, 0, 0]);
  const defaultUp = Object.freeze([0, 1, 0]);
  if (!foldFlatAmbient || hasUserEnvironment || !Array.isArray(nodes)) {
    return Object.freeze({
      active: false,
      foldMode: 0,
      foldedLightCount: 0,
      directKeyCount: 0,
      isZeroKeyScene: false,
      hasHemiPolarity: false,
      foldedAmbientRgb: zero,
      foldedHemisphereSkyRgb: zero,
      foldedHemisphereGroundRgb: zero,
      foldedSkyIrrad: zero,
      foldedGroundIrrad: zero,
      hemiUp: defaultUp,
      indirectAlbedoCap,
    });
  }
  const amb = [0, 0, 0];
  const hSky = [0, 0, 0];
  const hGnd = [0, 0, 0];
  let upX = 0, upY = 0, upZ = 0, upW = 0;
  let foldedLightCount = 0;
  let directKeyCount = 0;

  const isVisibleChain = (obj) => {
    for (let cur = obj; cur; cur = cur.parent) {
      if (cur.visible === false) return false;
      if (excludedNodeObject?.(cur)) return false;
    }
    return true;
  };

  for (const obj of nodes) {
    if (!obj || !isVisibleChain(obj)) continue;
    if (layerFilter && !layerFilter(obj)) continue;
    if (obj.isLight) {
      const intensity = Number.isFinite(obj.intensity) ? Math.max(0, obj.intensity) : 0;
      const c = obj.color;
      const r = Number.isFinite(c?.r) ? Math.max(0, c.r) : 1;
      const g = Number.isFinite(c?.g) ? Math.max(0, c.g) : 1;
      const b = Number.isFinite(c?.b) ? Math.max(0, c.b) : 1;
      if (obj.isAmbientLight) {
        if (intensity * (r + g + b) > 1e-6) {
          amb[0] += r * intensity;
          amb[1] += g * intensity;
          amb[2] += b * intensity;
          foldedLightCount++;
        }
      } else if (obj.isHemisphereLight) {
        const gc = obj.groundColor;
        const gr = Number.isFinite(gc?.r) ? Math.max(0, gc.r) : 0;
        const gg = Number.isFinite(gc?.g) ? Math.max(0, gc.g) : 0;
        const gb = Number.isFinite(gc?.b) ? Math.max(0, gc.b) : 0;
        if (intensity * (r + g + b + gr + gg + gb) > 1e-6) {
          hSky[0] += r * intensity;
          hSky[1] += g * intensity;
          hSky[2] += b * intensity;
          hGnd[0] += gr * intensity;
          hGnd[1] += gg * intensity;
          hGnd[2] += gb * intensity;
          const pos = readObjectWorldPosReadOnly(obj);
          const dir = normalizeSunDirection(pos, [0, 1, 0]);
          const w = intensity * (0.2126 * (r + gr) + 0.7152 * (g + gg) + 0.0722 * (b + gb) + 0.01);
          upX += dir[0] * w; upY += dir[1] * w; upZ += dir[2] * w; upW += w;
          foldedLightCount++;
        }
      } else if (obj.isDirectionalLight || obj.isSunLight || obj.isPointLight || obj.isSpotLight || obj.isRectAreaLight) {
        const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if (intensity * luma > 1e-4) directKeyCount++;
      }
    } else if (obj.isMesh && obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of mats) {
        if (!m || !m.emissive) continue;
        const ei = Number.isFinite(m.emissiveIntensity) ? Math.max(0, m.emissiveIntensity) : 1;
        const el = (0.2126 * Math.max(0, m.emissive.r || 0) + 0.7152 * Math.max(0, m.emissive.g || 0) + 0.0722 * Math.max(0, m.emissive.b || 0)) * ei;
        if (el > 0.08) { directKeyCount++; break; }
      }
    }
  }

  const invPi = 1 / Math.PI;
  const foldedSkyIrrad = [(amb[0] + hSky[0]) * invPi, (amb[1] + hSky[1]) * invPi, (amb[2] + hSky[2]) * invPi];
  const foldedGroundIrrad = [(amb[0] + hGnd[0]) * invPi, (amb[1] + hGnd[1]) * invPi, (amb[2] + hGnd[2]) * invPi];
  const hasHemiPolarity = Math.hypot(hSky[0] - hGnd[0], hSky[1] - hGnd[1], hSky[2] - hGnd[2]) > 1e-4;
  const hasFoldedLights = foldedLightCount > 0;
  const isZeroKeyScene = hasFoldedLights && directKeyCount === 0;
  const foldMode = !hasFoldedLights ? 0 : isZeroKeyScene ? 2 : 1;
  const hemiUp = upW > 1e-6 ? normalizeSunDirection([upX, upY, upZ], [0, 1, 0]) : [0, 1, 0];

  return Object.freeze({
    active: hasFoldedLights,
    foldMode,
    foldedLightCount,
    directKeyCount,
    isZeroKeyScene,
    hasHemiPolarity,
    foldedAmbientRgb: Object.freeze(amb),
    foldedHemisphereSkyRgb: Object.freeze(hSky),
    foldedHemisphereGroundRgb: Object.freeze(hGnd),
    foldedSkyIrrad: Object.freeze(foldedSkyIrrad),
    foldedGroundIrrad: Object.freeze(foldedGroundIrrad),
    hemiUp: Object.freeze(hemiUp),
    indirectAlbedoCap,
  });
}

/**
 * Pure read-only scene lighting summary (`F3D-VQ2.10`) driving the Continuous
 * Energy & Nocturnal Low-Key Law without mutating any scene/light/material state.
 */
export function extractSceneLightingSummary(nodes, scene = null, {
  excludedNodeObject = null,
  layerFilter = null,
} = {}) {
  let sunIrradiance = 0;
  let sunElevation = 0.5;
  let hasDirectionalLight = false;
  let punctualEmissiveEnergy = 0;

  const bg = scene?.background ?? null;
  let backgroundLuma = 0;
  let hasUserBackground = false;
  if (bg) {
    hasUserBackground = true;
    if (bg.isColor) {
      backgroundLuma = Math.max(0, 0.2126 * (bg.r || 0) + 0.7152 * (bg.g || 0) + 0.0722 * (bg.b || 0));
    } else {
      // Textured background (equirect/cube) counts as user-authored sky
      backgroundLuma = 0.5;
    }
  }

  const isVisibleChain = (obj) => {
    for (let cur = obj; cur; cur = cur.parent) {
      if (cur.visible === false) return false;
      if (excludedNodeObject?.(cur)) return false;
    }
    return true;
  };

  if (Array.isArray(nodes)) {
    const sun = extractDominantSunLight(nodes, {excludedNodeObject, layerFilter});
    if (sun.hasAnalyticSun) {
      sunElevation = sun.sunDirection[1];
    }
    for (const obj of nodes) {
      if (!obj || !isVisibleChain(obj)) continue;
      if (layerFilter && !layerFilter(obj)) continue;
      if (obj.isLight) {
        const intensity = Number.isFinite(obj.intensity) ? Math.max(0, obj.intensity) : 0;
        const c = obj.color;
        const luma = 0.2126 * Math.max(0, c?.r ?? 1) + 0.7152 * Math.max(0, c?.g ?? 1) + 0.0722 * Math.max(0, c?.b ?? 1);
        const energy = intensity * luma;
        if (obj.isDirectionalLight || obj.isSunLight) {
          if (energy > 1e-4) {
            hasDirectionalLight = true;
            sunIrradiance += energy;
          }
        } else if (obj.isPointLight || obj.isSpotLight || obj.isRectAreaLight) {
          punctualEmissiveEnergy += energy;
        }
      } else if (obj.isMesh && obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) {
          if (!m || !m.emissive) continue;
          const ei = Number.isFinite(m.emissiveIntensity) ? Math.max(0, m.emissiveIntensity) : 1;
          const el = (0.2126 * Math.max(0, m.emissive.r || 0) + 0.7152 * Math.max(0, m.emissive.g || 0) + 0.0722 * Math.max(0, m.emissive.b || 0)) * ei;
          if (el > 0.04) punctualEmissiveEnergy += el;
        }
      }
    }
  }

  return Object.freeze({
    sunIrradiance,
    sunElevation,
    backgroundLuma,
    punctualEmissiveEnergy,
    hasDirectionalLight,
    hasUserBackground,
  });
}

/**
 * Pure 6-frame face-amortization & device-generation cancellation state machine
 * (also independently unit-tested without GPU).
 */
export function createPmremAmortizationPlanner(initialState = {}) {
  const normState = (s, fallbackSun = DEFAULT_SUN_DIR) => ({
    sunDirection: normalizeSunDirection(s.sunDirection ?? fallbackSun),
    lightColor: s.lightColor ? [...s.lightColor] : [1, 1, 1],
    hasAnalyticSun: Boolean(s.hasAnalyticSun),
    bgTint: s.bgTint ? [...s.bgTint] : [0, 0, 0, 0],
    foldMode: Number(s.foldMode ?? 0) | 0,
    hasHemiPolarity: Boolean(s.hasHemiPolarity),
    foldedSkyIrrad: s.foldedSkyIrrad ? [...s.foldedSkyIrrad] : [0, 0, 0],
    foldedGroundIrrad: s.foldedGroundIrrad ? [...s.foldedGroundIrrad] : [0, 0, 0],
    hemiUp: normalizeSunDirection(s.hemiUp ?? [0, 1, 0], [0, 1, 0]),
    foldedAmbientRgb: s.foldedAmbientRgb ? [...s.foldedAmbientRgb] : [0, 0, 0],
    foldedHemisphereSkyRgb: s.foldedHemisphereSkyRgb ? [...s.foldedHemisphereSkyRgb] : [0, 0, 0],
    foldedHemisphereGroundRgb: s.foldedHemisphereGroundRgb ? [...s.foldedHemisphereGroundRgb] : [0, 0, 0],
    foldedLightCount: Number(s.foldedLightCount ?? 0) | 0,
    isZeroKeyScene: Boolean(s.isZeroKeyScene),
    skyViewView: s.skyViewView ?? null,
    skyViewVersion: Number(s.skyViewVersion ?? 0) | 0,
    intensityScale: Number.isFinite(s.intensityScale) ? Math.max(0, s.intensityScale) : 1.0,
  });
  let committed = normState(initialState, DEFAULT_SUN_DIR);
  let activeBuffer = 0;
  let job = null; // { target, nextFace, generation, backBuffer }
  let completedSwaps = 0;

  function needsRebake(next, ref) {
    const dot =
      next.sunDirection[0] * ref.sunDirection[0] +
      next.sunDirection[1] * ref.sunDirection[1] +
      next.sunDirection[2] * ref.sunDirection[2];
    if (dot < SUN_ANGLE_THRESHOLD_COS) return true;
    if (next.hasAnalyticSun !== ref.hasAnalyticSun) return true;
    if (next.foldMode !== ref.foldMode || next.hasHemiPolarity !== ref.hasHemiPolarity) return true;
    if (Boolean(next.skyViewView) !== Boolean(ref.skyViewView) || (next.skyViewView && next.skyViewVersion !== ref.skyViewVersion)) return true;
    if (Math.abs(next.intensityScale - ref.intensityScale) > 0.04) return true;
    for (let i = 0; i < 3; i++) {
      if (Math.abs(next.lightColor[i] - ref.lightColor[i]) > 0.03) return true;
      if (Math.abs(next.foldedSkyIrrad[i] - ref.foldedSkyIrrad[i]) > 0.02) return true;
      if (Math.abs(next.foldedGroundIrrad[i] - ref.foldedGroundIrrad[i]) > 0.02) return true;
    }
    if (next.hasHemiPolarity) {
      const uDot = next.hemiUp[0] * ref.hemiUp[0] + next.hemiUp[1] * ref.hemiUp[1] + next.hemiUp[2] * ref.hemiUp[2];
      if (uDot < SUN_ANGLE_THRESHOLD_COS) return true;
    }
    for (let i = 0; i < 4; i++) {
      if (Math.abs(next.bgTint[i] - ref.bgTint[i]) > 0.02) return true;
    }
    return false;
  }

  return {
    get activeBuffer() { return activeBuffer; },
    get inFlight() { return job !== null; },
    get completedSwaps() { return completedSwaps; },
    get committed() { return committed; },
    step(input, deviceGeneration = 0) {
      const target = normState(input, committed.sunDirection);
      if (job && job.generation !== deviceGeneration) {
        job = null;
      }
      if (!job) {
        if (!needsRebake(target, committed)) {
          return { action: 'idle', activeBuffer };
        }
        job = { target, nextFace: 0, generation: deviceGeneration, backBuffer: activeBuffer ^ 1 };
      } else if (needsRebake(target, job.target)) {
        // Newer target arrived mid-flight: restart cleanly on back-buffer from face 0
        job = { target, nextFace: 0, generation: deviceGeneration, backBuffer: activeBuffer ^ 1 };
      }
      const face = job.nextFace;
      const synthSource = face === 0;
      const finishShAndSwap = face === 5;
      const backBuffer = job.backBuffer;
      const jobTarget = job.target;
      job.nextFace = face + 1;
      if (finishShAndSwap) {
        committed = jobTarget;
        activeBuffer = backBuffer;
        completedSwaps++;
        job = null;
      }
      return {
        action: 'face',
        face,
        synthSource,
        finishShAndSwap,
        backBuffer,
        activeBuffer,
        target: jobTarget,
      };
    },
    cancel() { job = null; },
  };
}

function buildDfgRgba16fData() {
  const rg = animationDfgHalves(); // 16 * 16 * 2 u16
  const rgba = new Uint16Array(16 * 16 * 4);
  for (let i = 0; i < 256; i++) {
    rgba[i * 4] = rg[i * 2];
    rgba[i * 4 + 1] = rg[i * 2 + 1];
    rgba[i * 4 + 2] = 0;
    rgba[i * 4 + 3] = 0x3c00; // 1.0 in IEEE f16
  }
  return rgba;
}

function packSourceCubeUniforms({
  modeId,
  size,
  hasAnalyticSun,
  flipY = false,
  decodeSrgb = false,
  sunDirection = DEFAULT_SUN_DIR,
  exposure = 1.0,
  lightColor = [1, 1, 1],
  bgTint = [0, 0, 0, 0],
  foldMode = 0,
  hasHemiPolarity = false,
  foldedSkyIrrad = [0, 0, 0],
  foldedGroundIrrad = [0, 0, 0],
  hemiUp = [0, 1, 0],
}) {
  const buf = new ArrayBuffer(SOURCE_CUBE_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  const sun = normalizeSunDirection(sunDirection);
  const up = normalizeSunDirection(hemiUp, [0, 1, 0]);
  u32[0] = modeId >>> 0;
  u32[1] = size >>> 0;
  u32[2] = hasAnalyticSun ? 1 : 0;
  u32[3] = (flipY ? 1 : 0) | (decodeSrgb ? 2 : 0);
  f32[4] = sun[0];
  f32[5] = sun[1];
  f32[6] = sun[2];
  f32[7] = Math.max(0, Number.isFinite(exposure) ? exposure : 1.0);
  f32[8] = lightColor[0] ?? 1;
  f32[9] = lightColor[1] ?? 1;
  f32[10] = lightColor[2] ?? 1;
  f32[11] = foldMode;
  f32[12] = bgTint[0] ?? 0;
  f32[13] = bgTint[1] ?? 0;
  f32[14] = bgTint[2] ?? 0;
  f32[15] = bgTint[3] ?? 0;
  f32[16] = foldedSkyIrrad[0] ?? 0;
  f32[17] = foldedSkyIrrad[1] ?? 0;
  f32[18] = foldedSkyIrrad[2] ?? 0;
  f32[19] = hasHemiPolarity ? 1.0 : 0.0;
  f32[20] = foldedGroundIrrad[0] ?? 0;
  f32[21] = foldedGroundIrrad[1] ?? 0;
  f32[22] = foldedGroundIrrad[2] ?? 0;
  f32[23] = 0;
  f32[24] = up[0];
  f32[25] = up[1];
  f32[26] = up[2];
  f32[27] = 0;
  return buf;
}

const pmremPipelineCache = new WeakMap();
async function getComputePmremPipelines(device) {
  let cached = pmremPipelineCache.get(device);
  if (cached) return cached;
  const promise = (async () => {
    const srcMod = device.createShaderModule({ label: 'f3d-ibl-source-cube', code: COMPUTE_IBL_SOURCE_CUBE_WGSL });
    const spdMod = device.createShaderModule({ label: 'f3d-ibl-spd-cube', code: COMPUTE_CUBE_SPD_MIP_WGSL });
    const fisMod = device.createShaderModule({ label: 'f3d-ibl-fis-pmrem', code: COMPUTE_PMREM_FIS_CUBE_WGSL });
    const shProjMod = device.createShaderModule({ label: 'f3d-ibl-sh-project', code: COMPUTE_IBL_SH_PROJECT_WGSL });
    const shEvalMod = device.createShaderModule({ label: 'f3d-ibl-sh-eval', code: COMPUTE_IBL_SH_EVAL_CUBE_WGSL });

    const [srcPipe, spdPipe, fisPipe, shProjPipe, shEvalPipe] = await Promise.all([
      device.createComputePipelineAsync({ layout: 'auto', compute: { module: srcMod, entryPoint: 'main' } }),
      device.createComputePipelineAsync({ layout: 'auto', compute: { module: spdMod, entryPoint: 'main' } }),
      device.createComputePipelineAsync({ layout: 'auto', compute: { module: fisMod, entryPoint: 'main' } }),
      device.createComputePipelineAsync({ layout: 'auto', compute: { module: shProjMod, entryPoint: 'main' } }),
      device.createComputePipelineAsync({ layout: 'auto', compute: { module: shEvalMod, entryPoint: 'main' } }),
    ]);
    return { srcPipe, spdPipe, fisPipe, shProjPipe, shEvalPipe };
  })();
  pmremPipelineCache.set(device, promise);
  promise.catch(() => { if (pmremPipelineCache.get(device) === promise) pmremPipelineCache.delete(device); });
  return promise;
}

function cubeMipChainBytes(size, mipLevels) {
  let total = 0;
  for (let m = 0; m < mipLevels; m++) {
    const d = Math.max(1, size >> m);
    total += d * d * 6 * 8;
  }
  return total;
}

export function selectAutoIblPmremSize(device, requestedSize = null) {
  if (requestedSize !== null && requestedSize !== undefined) return requestedSize;
  const maxDim = device?.limits?.maxTextureDimension2D ?? 8192;
  const ua = typeof globalThis?.navigator?.userAgent === 'string' ? globalThis.navigator.userAgent : '';
  const touch = Number(globalThis?.navigator?.maxTouchPoints ?? 0);
  const isMobile = maxDim < 8192 || (touch > 0 && /Mobi|Android|iPhone|iPad|iPod/i.test(ua));
  return isMobile ? 128 : 256;
}

/**
 * Texture-Native 256²/128² Compute FIS PMREM IBL Environment (`F3D-VQ2.9`).
 *
 * Replaces 49-55 sequential fragment passes with a 1-encoder, 3-stage core-WebGPU
 * compute pipeline on `rgba16float` cubemap arrays + Colbert-Krivanek FIS +
 * 1-workgroup L2 SH diffuse + verbatim r186 DFG LUT (zero fragment passes!).
 *
 * Supports:
 * - Procedural `'studio-softbox'` and `'sky-dome'` aligned to world `sunDirection`
 *   (excluding the crisp 16-nit solar disk when an analytic DirectionalLight exists).
 * - Background-derived IBL from user `scene.background` (equirectangular 2D texture
 *   or 6-face CubeTexture, never fabricating fake HDR peaks from LDR sRGB).
 * - Balanced 1-face/frame amortized tracking into a lazily-allocated back-buffer
 *   when the sun rotates > 0.5° or light color shifts > 3%.
 */
export async function createGpuProceduralIblEnvironment(device, {
  mode = 'studio-softbox',
  size: requestedSize = null,
  diffuseSize = 16,
  samples = 48,
  sunDirection = DEFAULT_SUN_DIR,
  lightColor = [1, 1, 1],
  hasAnalyticSun = false,
  bgTint = [0, 0, 0, 0],
  foldedAmbient = null,
  indirectAlbedoCap = 0.85,
  exposure = 1.0,
  backgroundTexture = null, // optional GPUTexture (2d equirect or 2d-array 6-face cube)
  backgroundKind = null,    // 'equirect' | 'cube' | null
  backgroundFlipY = false,
  backgroundDecodeSrgb = false,
  autoIblSource = null,
  signal,
} = {}) {
  const size = selectAutoIblPmremSize(device, requestedSize);
  const isBgDerived = backgroundTexture !== null && (backgroundKind === 'equirect' || backgroundKind === 'cube');
  if (!isBgDerived && !PROCEDURAL_IBL_MODES.includes(mode)) {
    throw new RangeError(`Unknown procedural IBL mode "${mode}"`);
  }
  if (!Number.isSafeInteger(size) || size < 16 || size > 512 || (size & (size - 1)) !== 0) {
    throw new RangeError(`PMREM cube size must be power-of-two in [16, 512], got ${size}`);
  }
  if (!Number.isSafeInteger(diffuseSize) || diffuseSize < 4 || diffuseSize > 64) {
    throw new RangeError(`Diffuse irradiance size must be in [4, 64], got ${diffuseSize}`);
  }

  // Fallback to legacy fragment path only if a mock device lacks compute pipelines
  if (typeof device.createComputePipelineAsync !== 'function') {
    const uniformBytes = packProceduralIblUniforms({mode, width: 256, height: 128, sunDirection, exposure});
    const uniformBuffer = device.createBuffer({ label: `f3d-proc-ibl-u-${mode}`, size: PROCEDURAL_IBL_UNIFORM_BYTES, usage: 64 | 8 });
    const panoTex = device.createTexture({ label: `f3d-proc-ibl-pano-${mode}`, size: [256, 128, 1], dimension: '2d', mipLevelCount: 1, sampleCount: 1, format: 'rgba16float', usage: 16 | 4 });
    let envMap = null, disposed = false;
    try {
      device.queue.writeBuffer(uniformBuffer, 0, uniformBytes);
      const shaderModule = device.createShaderModule({ label: `f3d-proc-ibl-shader-${mode}`, code: PROCEDURAL_IBL_PANORAMA_WGSL });
      const bgl = device.createBindGroupLayout({ entries: [{binding: 0, visibility: 2, buffer: {type: 'uniform'}}] });
      const pipeline = await device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({bindGroupLayouts: [bgl]}),
        vertex: {module: shaderModule, entryPoint: 'vs_main'},
        fragment: {module: shaderModule, entryPoint: 'fs_main', targets: [{format: 'rgba16float'}]},
        primitive: {topology: 'triangle-list'},
      });
      const bg = device.createBindGroup({ layout: bgl, entries: [{binding: 0, resource: {buffer: uniformBuffer}}] });
      const enc = device.createCommandEncoder({label: `f3d-proc-ibl-enc-${mode}`});
      const pass = enc.beginRenderPass({ colorAttachments: [{ view: panoTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: {r: 0, g: 0, b: 0, a: 1} }] });
      pass.setPipeline(pipeline); pass.setBindGroup(0, bg); pass.draw(3); pass.end();
      device.queue.submit([enc.finish()]);
      envMap = await createGpuAnimationEnvironment(device, panoTex, { size: 64, diffuseSize, lutSize: 64, samples: 128, signal });
    } finally {
      uniformBuffer.destroy?.(); panoTex.destroy?.();
    }
    const owner = Object.freeze({
      isProceduralIbl: true, mode,
      autoIblSource: autoIblSource ?? `procedural-${mode}`,
      get allocatedBytes() { return envMap?.textureBytes ?? 0; },
      get failed() { return !!envMap?.failed; },
      get disposed() { return disposed || !!envMap?.disposed; },
      get provenance() { return Object.freeze({ autoIblSource: `procedural-${mode}`, pmremSize: 64, sunDirection: normalizeSunDirection(sunDirection), hasAnalyticSun, pmremBackend: 'fragment-fallback', calibration: 'heuristic-non-photometric' }); },
      updateDynamic() { return false; },
      sample(borrowedDevice) { return envMap.sample(borrowedDevice); },
      async whenIdle() { await envMap.whenIdle(); return owner; },
      dispose() { if (!disposed) { disposed = true; envMap?.dispose?.(); } },
    });
    return owner;
  }

  const mipLevels = Math.log2(size) + 1;
  const specBytes = cubeMipChainBytes(size, mipLevels);
  const diffBytes = diffuseSize * diffuseSize * 6 * 8;
  const brdfBytes = 16 * 16 * 8;
  const resolvedSource = autoIblSource ?? (isBgDerived ? 'scene.background' : `procedural-${mode}`);
  const modeId = isBgDerived
    ? (backgroundKind === 'cube' ? 3 : 2)
    : (mode === 'sky-dome' || mode === 'twilight' ? 1 : 0);

  let disposed = false;
  let failed = false;
  let deviceGeneration = 0;
  let releaseDeviceLoss = null;
  const ownedTextures = [];
  const ownedBuffers = [];

  const trackTex = (t) => { ownedTextures.push(t); return t; };
  const trackBuf = (b) => { ownedBuffers.push(b); return b; };

  const pipelines = await getComputePmremPipelines(device);
  if (signal?.aborted) throw new Error('PROCEDURAL_IBL_ABORTED');

  const linearSampler = device.createSampler({
    label: 'f3d-ibl-linear-sampler',
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
  });
  const panoSampler = device.createSampler({
    label: 'f3d-ibl-pano-sampler',
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'clamp-to-edge',
  });

  // Upload verbatim r186 16x16 DFG LUT directly (0 shader passes, 2 KB!)
  const brdfTex = trackTex(device.createTexture({
    label: 'f3d-ibl-dfg-lut',
    size: [16, 16, 1],
    dimension: '2d',
    format: 'rgba16float',
    usage: 4 | 2, // TEXTURE_BINDING | COPY_DST
  }));
  device.queue.writeTexture({ texture: brdfTex }, buildDfgRgba16fData(), { bytesPerRow: 16 * 8 }, [16, 16, 1]);
  const brdfView = brdfTex.createView({ dimension: '2d' });

  // Tiny 1x1 dummy inputs for unused Stage 1 source slots and unused Stage 2 SPD write slots
  // (prevents WebGPU validation error from binding the same subresource to two write storage bindings!)
  const dummyPano = trackTex(device.createTexture({ label: 'f3d-ibl-dummy-pano', size: [1, 1, 1], format: 'rgba16float', usage: 4 }));
  const dummyCube = trackTex(device.createTexture({ label: 'f3d-ibl-dummy-cube', size: [1, 1, 6], format: 'rgba16float', usage: 4 }));
  const dummySpdM2 = trackTex(device.createTexture({ label: 'f3d-ibl-dummy-spd-m2', size: [1, 1, 6], format: 'rgba16float', usage: 8 }));
  const dummySpdM3 = trackTex(device.createTexture({ label: 'f3d-ibl-dummy-spd-m3', size: [1, 1, 6], format: 'rgba16float', usage: 8 }));
  const dummyPanoView = dummyPano.createView({ dimension: '2d' });
  const dummyCubeView = dummyCube.createView({ dimension: 'cube', baseArrayLayer: 0, arrayLayerCount: 6 });
  const dummySpdM2View = dummySpdM2.createView({ dimension: '2d-array', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 6 });
  const dummySpdM3View = dummySpdM3.createView({ dimension: '2d-array', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 6 });

  const shBuffer = trackBuf(device.createBuffer({ label: 'f3d-ibl-sh-coeffs', size: 9 * 16, usage: 128 })); // STORAGE
  const uSrcBuf = trackBuf(device.createBuffer({ label: 'f3d-ibl-u-src', size: SOURCE_CUBE_UNIFORM_BYTES, usage: 64 | 8 }));
  const uShProjBuf = trackBuf(device.createBuffer({ label: 'f3d-ibl-u-sh-proj', size: 16, usage: 64 | 8 }));
  const uShEvalBuf = trackBuf(device.createBuffer({ label: 'f3d-ibl-u-sh-eval', size: 16, usage: 64 | 8 }));

  // Per-dispatch uniform buffers so a single command encoder never clobbers uniforms (Core Invariant #1!)
  const spdPassCount = Math.ceil((mipLevels - 1) / 3);
  const uSpdBufs = Array.from({ length: spdPassCount }, (_, idx) =>
    trackBuf(device.createBuffer({ label: `f3d-ibl-u-spd-${idx}`, size: 16, usage: 64 | 8 })),
  );
  const uFisBufs = Array.from({ length: mipLevels }, (_, m) =>
    trackBuf(device.createBuffer({ label: `f3d-ibl-u-fis-${m}`, size: 32, usage: 64 | 8 })),
  );

  function createCubePair(slotIdx) {
    const specTex = trackTex(device.createTexture({
      label: `f3d-ibl-spec-${slotIdx}`,
      size: [size, size, 6],
      dimension: '2d',
      mipLevelCount: mipLevels,
      format: 'rgba16float',
      usage: 1 | 4 | 8, // COPY_SRC | TEXTURE_BINDING | STORAGE_BINDING
    }));
    const diffTex = trackTex(device.createTexture({
      label: `f3d-ibl-diff-${slotIdx}`,
      size: [diffuseSize, diffuseSize, 6],
      dimension: '2d',
      mipLevelCount: 1,
      format: 'rgba16float',
      usage: 1 | 4 | 8, // COPY_SRC | TEXTURE_BINDING | STORAGE_BINDING
    }));
    const specCubeView = specTex.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount: mipLevels, baseArrayLayer: 0, arrayLayerCount: 6 });
    const specMipStorageViews = Array.from({ length: mipLevels }, (_, m) =>
      specTex.createView({ dimension: '2d-array', baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 6 }),
    );
    const diffCubeView = diffTex.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 6 });
    const diffStorageView = diffTex.createView({ dimension: '2d-array', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 6 });
    return { specTex, diffTex, specCubeView, specMipStorageViews, diffCubeView, diffStorageView };
  }

  let srcCubeObj = null;
  const pendingRetireTextures = new Set();
  function ensureSrcCube() {
    if (srcCubeObj) return srcCubeObj;
    const tex = device.createTexture({
      label: 'f3d-ibl-src-cube',
      size: [size, size, 6],
      dimension: '2d',
      mipLevelCount: mipLevels,
      format: 'rgba16float',
      usage: 4 | 8, // TEXTURE_BINDING | STORAGE_BINDING
    });
    const cubeView = tex.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount: mipLevels, baseArrayLayer: 0, arrayLayerCount: 6 });
    const mipArrayReadViews = Array.from({ length: mipLevels }, (_, m) =>
      tex.createView({ dimension: '2d-array', baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 6 }),
    );
    const mipArrayWriteViews = Array.from({ length: mipLevels }, (_, m) =>
      tex.createView({ dimension: '2d-array', baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 6 }),
    );
    srcCubeObj = { tex, cubeView, mipArrayReadViews, mipArrayWriteViews };
    return srcCubeObj;
  }
  function scheduleRetireSrcCube() {
    if (!srcCubeObj) return;
    const tex = srcCubeObj.tex;
    srcCubeObj = null;
    pendingRetireTextures.add(tex);
    const done = device.queue.onSubmittedWorkDone?.();
    if (done && typeof done.finally === 'function') {
      done.finally(() => {
        if (pendingRetireTextures.delete(tex)) tex.destroy?.();
      }).catch(() => {});
    } else {
      if (pendingRetireTextures.delete(tex)) tex.destroy?.();
    }
  }
  function releaseSrcCube() {
    if (srcCubeObj) {
      srcCubeObj.tex.destroy?.();
      srcCubeObj = null;
    }
    for (const t of pendingRetireTextures) t?.destroy?.();
    pendingRetireTextures.clear();
  }

  const slots = [createCubePair(0), null];
  const bgPanoView = isBgDerived && backgroundKind === 'equirect' ? backgroundTexture.createView({ dimension: '2d' }) : dummyPanoView;
  const bgCubeView = isBgDerived && backgroundKind === 'cube'
    ? backgroundTexture.createView({ dimension: 'cube', baseArrayLayer: 0, arrayLayerCount: 6 })
    : dummyCubeView;

  function encodeSynthesizeSrcAndMips(encoder, targetState) {
    const src = ensureSrcCube();
    const useHillaireSkyLut = !isBgDerived && targetState.skyViewView !== null && targetState.foldMode !== 2;
    const effectiveModeId = useHillaireSkyLut ? 4 : modeId;
    device.queue.writeBuffer(uSrcBuf, 0, packSourceCubeUniforms({
      modeId: effectiveModeId,
      size,
      hasAnalyticSun: targetState.hasAnalyticSun,
      flipY: backgroundFlipY,
      decodeSrgb: backgroundDecodeSrgb,
      sunDirection: targetState.sunDirection,
      exposure: exposure * (targetState.intensityScale ?? 1.0),
      lightColor: targetState.lightColor,
      bgTint: targetState.bgTint,
      foldMode: targetState.foldMode,
      hasHemiPolarity: targetState.hasHemiPolarity,
      foldedSkyIrrad: targetState.foldedSkyIrrad,
      foldedGroundIrrad: targetState.foldedGroundIrrad,
      hemiUp: targetState.hemiUp,
    }));

    // Stage 1: Synthesize all 6 faces of srcCube mip 0 (1 dispatch)
    const srcBg = device.createBindGroup({
      layout: pipelines.srcPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uSrcBuf } },
        { binding: 1, resource: effectiveModeId === 2 || effectiveModeId === 4 ? panoSampler : linearSampler },
        { binding: 2, resource: useHillaireSkyLut ? targetState.skyViewView : bgPanoView },
        { binding: 3, resource: bgCubeView },
        { binding: 4, resource: src.mipArrayWriteViews[0] },
      ],
    });
    const p1 = encoder.beginComputePass({ label: 'f3d-ibl-stage1-src' });
    p1.setPipeline(pipelines.srcPipe);
    p1.setBindGroup(0, srcBg);
    p1.dispatchWorkgroups(Math.ceil(size / 8), Math.ceil(size / 8), 6);
    p1.end();

    // Stage 2: 3-level SPD cubemap mip pyramid (2-3 dispatches)
    let passIdx = 0;
    for (let base = 0; base < mipLevels - 1; base += 3, passIdx++) {
      const srcDim = Math.max(1, size >> base);
      const m1Idx = base + 1;
      const hasM2 = base + 2 < mipLevels;
      const hasM3 = base + 3 < mipLevels;
      device.queue.writeBuffer(uSpdBufs[passIdx], 0, new Uint32Array([srcDim, hasM2 ? 1 : 0, hasM3 ? 1 : 0, 0]));
      const spdBg = device.createBindGroup({
        layout: pipelines.spdPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uSpdBufs[passIdx] } },
          { binding: 1, resource: src.mipArrayReadViews[base] },
          { binding: 2, resource: src.mipArrayWriteViews[m1Idx] },
          { binding: 3, resource: hasM2 ? src.mipArrayWriteViews[base + 2] : dummySpdM2View },
          { binding: 4, resource: hasM3 ? src.mipArrayWriteViews[base + 3] : dummySpdM3View },
        ],
      });
      const m1Dim = Math.max(1, srcDim >> 1);
      const p2 = encoder.beginComputePass({ label: `f3d-ibl-stage2-spd-${base}` });
      p2.setPipeline(pipelines.spdPipe);
      p2.setBindGroup(0, spdBg);
      p2.dispatchWorkgroups(Math.ceil(m1Dim / 8), Math.ceil(m1Dim / 8), 6);
      p2.end();
    }
  }

  function encodeFisSpecular(encoder, slotIdx, faceStart, faceCount) {
    const src = ensureSrcCube();
    const dst = slots[slotIdx];
    const p3 = encoder.beginComputePass({ label: `f3d-ibl-stage3-fis-f${faceStart}x${faceCount}` });
    p3.setPipeline(pipelines.fisPipe);
    for (let m = 0; m < mipLevels; m++) {
      const dstDim = Math.max(1, size >> m);
      const roughness = m / (mipLevels - 1);
      const uBuf = new ArrayBuffer(32);
      const u32 = new Uint32Array(uBuf);
      const f32 = new Float32Array(uBuf);
      u32[0] = size;
      u32[1] = dstDim;
      u32[2] = m === 0 ? 1 : samples;
      u32[3] = faceStart;
      f32[4] = roughness;
      f32[5] = mipLevels - 1;
      device.queue.writeBuffer(uFisBufs[m], 0, uBuf);
      const bg = device.createBindGroup({
        layout: pipelines.fisPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uFisBufs[m] } },
          { binding: 1, resource: src.cubeView },
          { binding: 2, resource: linearSampler },
          { binding: 3, resource: dst.specMipStorageViews[m] },
        ],
      });
      p3.setBindGroup(0, bg);
      p3.dispatchWorkgroups(Math.ceil(dstDim / 8), Math.ceil(dstDim / 8), faceCount);
    }
    p3.end();
  }

  function encodeShDiffuse(encoder, slotIdx) {
    const src = ensureSrcCube();
    const dst = slots[slotIdx];
    const sampleSize = Math.min(size, 16);
    const shMip = Math.max(0, Math.round(Math.log2(size / sampleSize)));
    device.queue.writeBuffer(uShProjBuf, 0, new Uint32Array([sampleSize, shMip, 0, 0]));
    device.queue.writeBuffer(uShEvalBuf, 0, new Uint32Array([diffuseSize, 0, 0, 0]));

    const projBg = device.createBindGroup({
      layout: pipelines.shProjPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uShProjBuf } },
        { binding: 1, resource: src.cubeView },
        { binding: 2, resource: linearSampler },
        { binding: 3, resource: { buffer: shBuffer } },
      ],
    });
    const evalBg = device.createBindGroup({
      layout: pipelines.shEvalPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uShEvalBuf } },
        { binding: 1, resource: { buffer: shBuffer } },
        { binding: 2, resource: dst.diffStorageView },
      ],
    });
    const pProj = encoder.beginComputePass({ label: 'f3d-ibl-stage3b-sh-project' });
    pProj.setPipeline(pipelines.shProjPipe);
    pProj.setBindGroup(0, projBg);
    pProj.dispatchWorkgroups(1, 1, 1);
    pProj.end();

    const pEval = encoder.beginComputePass({ label: 'f3d-ibl-stage3b-sh-eval' });
    pEval.setPipeline(pipelines.shEvalPipe);
    pEval.setBindGroup(0, evalBg);
    pEval.dispatchWorkgroups(Math.ceil(diffuseSize / 8), Math.ceil(diffuseSize / 8), 6);
    pEval.end();
  }

  const planner = createPmremAmortizationPlanner({
    sunDirection,
    lightColor,
    hasAnalyticSun,
    bgTint,
    ...(foldedAmbient ?? {}),
  });

  function release() {
    releaseDeviceLoss?.();
    releaseDeviceLoss = null;
    releaseSrcCube();
    for (const t of ownedTextures) t?.destroy?.();
    ownedTextures.length = 0;
    for (const b of ownedBuffers) b?.destroy?.();
    ownedBuffers.length = 0;
  }

  // Initial synchronous 1-encoder full bake (all 6 faces + SPD + FIS + L2 SH) so frame 0 is accurate!
  try {
    const initEnc = device.createCommandEncoder({ label: `f3d-ibl-cold-bake-${resolvedSource}` });
    encodeSynthesizeSrcAndMips(initEnc, planner.committed);
    encodeFisSpecular(initEnc, 0, 0, 6);
    encodeShDiffuse(initEnc, 0);
    device.queue.submit([initEnc.finish()]);
    // Free temporary srcCube immediately after cold bake unless dynamic tracking activates later!
    scheduleRetireSrcCube();
  } catch (err) {
    release();
    throw err;
  }

  let activeSnapshot = Object.freeze({
    profile: 'f3d-animation-environment-v1',
    version: 1,
    diffuseView: slots[0].diffCubeView,
    specularView: slots[0].specCubeView,
    brdfView,
    sampler: linearSampler,
    mipLevelCount: mipLevels,
  });

  function publishSlot(slotIdx) {
    activeSnapshot = Object.freeze({
      profile: 'f3d-animation-environment-v1',
      version: 1,
      diffuseView: slots[slotIdx].diffCubeView,
      specularView: slots[slotIdx].specCubeView,
      brdfView,
      sampler: linearSampler,
      mipLevelCount: mipLevels,
    });
  }

  if (device.lost && typeof device.lost.then === 'function') {
    releaseDeviceLoss = subscribeGpuDeviceLoss(
      device.lost,
      () => { failed = true; deviceGeneration++; planner.cancel(); release(); },
      () => { failed = true; deviceGeneration++; planner.cancel(); release(); },
    );
  }

  const owner = Object.freeze({
    isProceduralIbl: true,
    mode,
    autoIblSource: resolvedSource,
    get allocatedBytes() {
      if (disposed || failed) return 0;
      const slotCount = slots[1] ? 2 : 1;
      return slotCount * (specBytes + diffBytes) + brdfBytes + (srcCubeObj ? specBytes : 0);
    },
    get failed() { return failed; },
    get disposed() { return disposed; },
    get provenance() {
      const c = planner.committed;
      return Object.freeze({
        autoIblSource: resolvedSource,
        pmremSize: size,
        mipLevels,
        sunDirection: Object.freeze([...c.sunDirection]),
        hasAnalyticSun: c.hasAnalyticSun,
        pmremBackend: 'compute-fis-cube',
        calibration: 'heuristic-non-photometric',
        faceAmortizationInFlight: planner.inFlight,
        completedSwaps: planner.completedSwaps,
        lastBakeEncoderCount: 1,
        foldFlatAmbient: c.foldMode !== 0,
        foldedLightCount: c.foldedLightCount,
        isZeroKeyScene: c.isZeroKeyScene,
        foldedAmbientRgb: Object.freeze([...c.foldedAmbientRgb]),
        foldedHemisphereSkyRgb: Object.freeze([...c.foldedHemisphereSkyRgb]),
        foldedHemisphereGroundRgb: Object.freeze([...c.foldedHemisphereGroundRgb]),
        indirectAlbedoCap,
      });
    },
    debugTextures() {
      if (disposed || failed) return null;
      const s = slots[planner.activeBuffer];
      return { specTex: s.specTex, diffTex: s.diffTex, brdfTex, size, diffuseSize, mipLevels };
    },
    /**
     * Advance balanced 1-face/frame amortized sun/color tracking for procedural IBL.
     * Static frames do ZERO GPU work (0.00 ms). Returns true if any GPU work ran.
     */
    updateDynamic(input) {
      if (disposed || failed || isBgDerived) return false;
      const step = planner.step(input, deviceGeneration);
      if (step.action === 'idle') return false;
      if (!slots[step.backBuffer]) {
        slots[step.backBuffer] = createCubePair(step.backBuffer);
      }
      const enc = device.createCommandEncoder({ label: `f3d-ibl-track-face-${step.face}` });
      if (step.synthSource) {
        if (typeof input?.encodeSkyViewIfDirty === 'function') {
          input.encodeSkyViewIfDirty(enc);
        }
        encodeSynthesizeSrcAndMips(enc, step.target);
      }
      encodeFisSpecular(enc, step.backBuffer, step.face, 1);
      if (step.finishShAndSwap) {
        encodeShDiffuse(enc, step.backBuffer);
      }
      device.queue.submit([enc.finish()]);
      if (step.finishShAndSwap && !disposed && !failed) {
        publishSlot(step.activeBuffer);
        scheduleRetireSrcCube();
      }
      return true;
    },
    sample(borrowedDevice) {
      if (disposed || failed) throw new Error('PROCEDURAL_IBL_DISPOSED');
      if (borrowedDevice !== device) throw new Error('PROCEDURAL_IBL_DEVICE_MISMATCH');
      return activeSnapshot;
    },
    async whenIdle() {
      if (disposed || failed) return owner;
      await device.queue.onSubmittedWorkDone?.();
      return owner;
    },
    dispose() {
      if (!disposed) {
        disposed = true;
        deviceGeneration++;
        planner.cancel();
        release();
      }
    },
  });
  return owner;
}
