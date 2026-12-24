/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) Compute
 * Hillaire (EGSR 2020) Physically-Based Sky Atmosphere LUTs (Rayleigh + Mie +
 * Ozone Transmittance LUT & Sky-View LUT) + 3D Froxel Volumetric Fog.
 *
 * Strictly gated behind opt-in visual presets; NEVER active in default `parity`
 * mode (AGENTS.md Four Promises & Honesty Rules).
 */

import {AUTO_IBL_MODES, evaluateContinuousLightingLaw} from './visual_preset.mjs';
import {createVisualBindings, createVisualUniformSlots, VisualDepth} from './gpu_visual_bindings.mjs';
export {AUTO_IBL_MODES, evaluateContinuousLightingLaw};

export const ATMOSPHERE_VISUAL_PRESET_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  presets: Object.freeze(['studio', 'cinematic']),
});

export const ATMOSPHERE_UNIFORM_BYTES = 64;
export const FROXEL_UNIFORM_BYTES = 96;

export const HILLAIRE_TRANS_WIDTH = 256;
export const HILLAIRE_TRANS_HEIGHT = 64;
export const HILLAIRE_MS_SIZE = 32;
export const HILLAIRE_SKY_WIDTH = 192;
export const HILLAIRE_SKY_HEIGHT = 108;
export const HILLAIRE_AERIAL_SIZE = 32;

export const FROXEL_DESKTOP_DIMS = Object.freeze([96, 54, 48]);
export const FROXEL_MOBILE_DIMS = Object.freeze([64, 36, 32]);
export const FROXEL_INJECT_UNIFORM_BYTES = 416;
export const FROXEL_INTEGRATE_UNIFORM_BYTES = 48;

function smoothstep(edge0, edge1, x) {
  if (edge1 === edge0) return x < edge0 ? 0 : 1;
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Pure JS reference for logarithmic froxel depth slicing (`F3D-VQ2.23`),
 * matching `TEX_FROXEL_INJECT_REPROJECT_WGSL` and `TEX_FROXEL_INTEGRATE_WGSL`.
 */
export function froxelSliceToDepth(sliceNorm, near = 0.25, far = 96.0) {
  const n = Math.max(near, 1e-3);
  const f = Math.max(far, n + 1.0);
  const s = Math.max(0.0, Math.min(1.0, sliceNorm));
  return n * Math.pow(f / n, s);
}

/**
 * Exact inverse of `froxelSliceToDepth`: maps linear view-space depth into `[0, 1]`.
 */
export function froxelDepthToSlice(depth, near = 0.25, far = 96.0) {
  const n = Math.max(near, 1e-3);
  const f = Math.max(far, n + 1.0);
  const d = Math.max(n, Math.min(f, depth));
  return Math.max(0.0, Math.min(1.0, Math.log2(d / n) / Math.log2(f / n)));
}

/**
 * Energy-normalized dual-lobe Henyey-Greenstein phase function (`F3D-VQ2.23`):
 * sharp forward Mie halo (`gForward ~ 0.72`) + gentle backward/isotropic fill
 * (`gBack ~ -0.25`). Integrates to exact `1.0` over the unit sphere.
 */
export function evaluateDualLobeHgPhase(
  cosTheta,
  gForward = 0.72,
  gBack = -0.25,
  forwardWeight = 0.80,
) {
  const c = Math.max(-1.0, Math.min(1.0, cosTheta));
  const w = Math.max(0.0, Math.min(1.0, forwardWeight));
  const hg = (g) => {
    const gc = Math.max(-0.95, Math.min(0.95, g));
    const g2 = gc * gc;
    return (1.0 - g2) / (4.0 * Math.PI * Math.pow(Math.max(1.0 + g2 - 2.0 * gc * c, 1e-4), 1.5));
  };
  return w * hg(gForward) + (1.0 - w) * hg(gBack);
}

/**
 * Automatic scene-scale volumetric fog density normalization & void-hero auto-bypass
 * (`F3D-VQ2.23`). Reuses Hi-Z 75th-percentile non-sky depth `zP75` and non-sky coverage
 * `validRatio` so small tabletop/void hero scenes bypass fog cleanly, `studio`/`parity`
 * stay strictly off, and architectural/outdoor `cinematic` scenes scale density inversely
 * with depth so shafts stay crisp and never wash into thick soup.
 */
export function computeFroxelSceneDensityAndGate({
  zP75 = 0.0,
  validRatio = 0.0,
  sunIntensity = 1.0,
  hasShadowMap = true,
  presetName = 'cinematic',
  hasUserFog = false,
  isCompositedAlpha = false,
  forceDensity = null,
} = {}) {
  if (
    presetName !== 'cinematic' ||
    hasUserFog ||
    isCompositedAlpha ||
    !hasShadowMap ||
    !(sunIntensity > 0.05)
  ) {
    return Object.freeze({ active: false, gate: 0.0, baseDensity: 0.0, froxelFar: 80.0 });
  }
  const depthGate = smoothstep(4.5, 9.0, zP75);
  const coverageGate = zP75 >= 12.0 ? 1.0 : smoothstep(0.22, 0.45, validRatio);
  const gate = forceDensity !== null ? 1.0 : depthGate * coverageGate;
  const autoDensity = Math.max(0.0008, Math.min(0.016, 0.10 / Math.max(zP75, 8.0)));
  const baseDensity = (forceDensity !== null ? Math.max(0, forceDensity) : autoDensity) * gate;
  const froxelFar = Math.max(32.0, Math.min(120.0, Math.max(zP75 * 1.8, 32.0)));
  return Object.freeze({
    active: gate > 1e-3 && baseDensity > 1e-5,
    gate: +gate.toFixed(6),
    baseDensity: +baseDensity.toFixed(6),
    froxelFar: +froxelFar.toFixed(2),
  });
}

/**
 * Exact view-space -> world-space ray reconstruction from projection scales & offsets
 * (eliminates the legacy hardcoded 90-degree square FOV assumption).
 */
export function reconstructAtmosphereViewRay(
  u,
  v,
  {
    tanHalfFovX = 1.0,
    tanHalfFovY = 1.0,
    projOffsetX = 0.0,
    projOffsetY = 0.0,
    orthographic = false,
    worldFromView = null,
  } = {},
) {
  const ndcX = u * 2.0 - 1.0;
  const ndcY = 1.0 - v * 2.0;
  let vx, vy, vz;
  if (orthographic) {
    vx = 0.0;
    vy = 0.0;
    vz = -1.0;
  } else {
    vx = ndcX * tanHalfFovX + projOffsetX;
    vy = ndcY * tanHalfFovY + projOffsetY;
    vz = -1.0;
    const inv = 1.0 / (Math.hypot(vx, vy, vz) || 1.0);
    vx *= inv;
    vy *= inv;
    vz *= inv;
  }
  if (!worldFromView || worldFromView.length < 12) return [vx, vy, vz];
  // Column-major 4x4 camera.matrixWorld rotation columns 0, 1, 2
  const wx = worldFromView[0] * vx + worldFromView[4] * vy + worldFromView[8] * vz;
  const wy = worldFromView[1] * vx + worldFromView[5] * vy + worldFromView[9] * vz;
  const wz = worldFromView[2] * vx + worldFromView[6] * vy + worldFromView[10] * vz;
  const wInv = 1.0 / (Math.hypot(wx, wy, wz) || 1.0);
  return [wx * wInv, wy * wInv, wz * wInv];
}

/**
 * Hillaire (EGSR 2020) non-linear horizon-clustered Sky-View LUT UV mapping:
 * packs half the vertical resolution densely near the horizon (`el == 0`).
 */
export function hillaireSkyViewUvFromDir(dir) {
  const len = Math.hypot(dir[0], dir[1], dir[2]) || 1.0;
  const x = dir[0] / len;
  const y = Math.max(-1.0, Math.min(1.0, dir[1] / len));
  const z = dir[2] / len;
  const el = Math.asin(y);
  const az = Math.atan2(x, -z);
  let u = az / (2.0 * Math.PI);
  u = u - Math.floor(u);
  const s = el >= 0 ? 1.0 : -1.0;
  const v = Math.max(0.0, Math.min(1.0, 0.5 - 0.5 * s * Math.sqrt(Math.abs(el) / (0.5 * Math.PI))));
  return [u, v];
}

export function hillaireDirFromSkyViewUv(u, v) {
  const az = u * 2.0 * Math.PI;
  const d = 0.5 - v; // +0.5 at zenith (v=0), 0 at horizon (v=0.5), -0.5 at nadir (v=1)
  const s = d >= 0 ? 1.0 : -1.0;
  const t = Math.min(1.0, Math.abs(d) * 2.0);
  const el = s * t * t * (0.5 * Math.PI);
  const cosEl = Math.cos(el);
  return [cosEl * Math.sin(az), Math.sin(el), -cosEl * Math.cos(az)];
}

/**
 * Pure JS twin of GPU Hi-Z 75th-percentile aerial-perspective distance scale:
 * derives haze scale from camera-relative non-sky depth percentiles (immune to
 * a giant ground plane underneath a tight hero prop) and disables aerial haze
 * cleanly in `studio` or tight hero framing (`z_p75 < 12 m`).
 */
export function computeAerialPerspectiveScaleFromDepths(
  depths,
  { far = 200.0, enabled = true, presetName = 'cinematic', forceStrength = null } = {},
) {
  if (!enabled || presetName === 'studio') {
    return Object.freeze({ aerialMaxDist: Math.max(40.0, far), aerialStrength: 0.0, zP75: 0.0, validRatio: 0.0 });
  }
  const skyCut = far * 0.995;
  const valid = [];
  let total = 0;
  if (depths && typeof depths.length === 'number') {
    for (let i = 0; i < depths.length; i++) {
      const z = depths[i];
      if (!Number.isFinite(z)) continue;
      total++;
      if (z > 1e-4 && z < skyCut) valid.push(z);
    }
  }
  if (valid.length === 0) {
    return Object.freeze({ aerialMaxDist: Math.max(40.0, Math.min(far, 250.0)), aerialStrength: 0.0, zP75: 0.0, validRatio: 0.0 });
  }
  valid.sort((a, b) => a - b);
  const idx = Math.min(valid.length - 1, Math.floor(valid.length * 0.75));
  const zP75 = valid[idx];
  const validRatio = total > 0 ? valid.length / total : 0;
  const strength = forceStrength !== null
    ? Math.max(0, Math.min(1, forceStrength))
    : smoothstep(12.0, 28.0, zP75);
  const aerialMaxDist = Math.max(40.0, Math.min(far, Math.max(zP75 * 1.6, 40.0)));
  return Object.freeze({ aerialMaxDist, aerialStrength: strength, zP75, validRatio });
}

export function packAtmosphereUniforms({
  transWidth = 64,
  transHeight = 32,
  skyWidth = 64,
  skyHeight = 32,
  sunDirection = [0.0, 0.6, -0.8],
  sunIntensity = 20.0,
  cameraAltitudeKm = 0.5,
  mieAnisotropy = 0.8,
} = {}) {
  const buf = new ArrayBuffer(ATMOSPHERE_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  const len = Math.hypot(sunDirection[0], sunDirection[1], sunDirection[2]) || 1.0;
  u32[0] = transWidth >>> 0;
  u32[1] = transHeight >>> 0;
  u32[2] = skyWidth >>> 0;
  u32[3] = skyHeight >>> 0;
  f32[4] = sunDirection[0] / len;
  f32[5] = sunDirection[1] / len;
  f32[6] = sunDirection[2] / len;
  f32[7] = sunIntensity;
  f32[8] = Math.max(0.01, cameraAltitudeKm);
  f32[9] = Math.max(-0.95, Math.min(0.95, mieAnisotropy));
  f32[10] = 6360.0; // planet_radius_km
  f32[11] = 6460.0; // atmosphere_radius_km
  f32[12] = 0; f32[13] = 0; f32[14] = 0; f32[15] = 0;
  return buf;
}

export function packFroxelUniforms({
  gridX = 16,
  gridY = 9,
  gridZ = 32,
  near = 0.5,
  far = 120.0,
  baseDensity = 0.025,
  heightFalloff = 0.08,
  anisotropy = 0.65,
  sunDirection = [0.0, 0.5, -0.866],
  sunColor = [1.0, 0.92, 0.8],
  ambientColor = [0.15, 0.22, 0.35],
  tanHalfFovX = 1.0,
  tanHalfFovY = 1.0,
  projOffsetX = 0.0,
  projOffsetY = 0.0,
} = {}) {
  const buf = new ArrayBuffer(FROXEL_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  const sl = Math.hypot(sunDirection[0], sunDirection[1], sunDirection[2]) || 1.0;
  u32[0] = gridX >>> 0;
  u32[1] = gridY >>> 0;
  u32[2] = gridZ >>> 0;
  u32[3] = 0;
  f32[4] = near;
  f32[5] = far;
  f32[6] = baseDensity;
  f32[7] = heightFalloff;
  f32[8] = sunDirection[0] / sl;
  f32[9] = sunDirection[1] / sl;
  f32[10] = sunDirection[2] / sl;
  f32[11] = Math.max(-0.95, Math.min(0.95, anisotropy));
  f32[12] = sunColor[0];
  f32[13] = sunColor[1];
  f32[14] = sunColor[2];
  f32[15] = 1.0;
  f32[16] = ambientColor[0];
  f32[17] = ambientColor[1];
  f32[18] = ambientColor[2];
  f32[19] = 0.0;
  f32[20] = Number.isFinite(tanHalfFovX) && Math.abs(tanHalfFovX) > 1e-5 ? tanHalfFovX : 1.0;
  f32[21] = Number.isFinite(tanHalfFovY) && Math.abs(tanHalfFovY) > 1e-5 ? tanHalfFovY : 1.0;
  f32[22] = Number.isFinite(projOffsetX) ? projOffsetX : 0.0;
  f32[23] = Number.isFinite(projOffsetY) ? projOffsetY : 0.0;
  return buf;
}

const ATMOSPHERE_COMMON_WGSL = /* wgsl */ `
struct AtmosphereParams {
  trans_width: u32,
  trans_height: u32,
  sky_width: u32,
  sky_height: u32,
  sun_dir: vec3<f32>,
  sun_intensity: f32,
  camera_alt_km: f32,
  mie_g: f32,
  planet_radius_km: f32,
  atmo_radius_km: f32,
  _pad: vec4<f32>,
}

const PI: f32 = 3.141592653589793;
// Earth physical scattering & absorption coefficients (per km)
const RAYLEIGH_SCATTER: vec3<f32> = vec3<f32>(5.802e-3, 13.558e-3, 33.100e-3);
const MIE_SCATTER: f32 = 3.996e-3;
const MIE_EXTINCTION: f32 = 4.400e-3;
const OZONE_ABSORB: vec3<f32> = vec3<f32>(0.650e-3, 1.881e-3, 0.085e-3);

fn ray_sphere_intersect(ro: vec3<f32>, rd: vec3<f32>, radius: f32) -> vec2<f32> {
  let b = dot(ro, rd);
  let c = dot(ro, ro) - radius * radius;
  let disc = b * b - c;
  if (disc < 0.0) { return vec2<f32>(-1.0, -1.0); }
  let s = sqrt(disc);
  return vec2<f32>(-b - s, -b + s);
}

fn atmo_extinction(alt_km: f32) -> vec3<f32> {
  let h = max(alt_km, 0.0);
  let d_rayleigh = exp(-h / 8.0);
  let d_mie = exp(-h / 1.2);
  let d_ozone = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  return RAYLEIGH_SCATTER * d_rayleigh + vec3<f32>(MIE_EXTINCTION * d_mie) + OZONE_ABSORB * d_ozone;
}

fn rayleigh_phase(cos_theta: f32) -> f32 {
  return (3.0 / (16.0 * PI)) * (1.0 + cos_theta * cos_theta);
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4);
  return (1.0 - g2) / (4.0 * PI * pow(denom, 1.5));
}
`;

/**
 * Pass 1: Precompute 2D Optical Transmittance LUT `(cos_zenith in [-0.2, 1], altitude in [0, H])`.
 */
export const ATMOSPHERE_TRANSMITTANCE_LUT_WGSL = /* wgsl */ `
${ATMOSPHERE_COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: AtmosphereParams;
@group(0) @binding(1) var<storage, read_write> trans_lut: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.trans_width || gid.y >= params.trans_height) { return; }
  let u = (f32(gid.x) + 0.5) / f32(params.trans_width);
  let v = (f32(gid.y) + 0.5) / f32(params.trans_height);
  let cos_zenith = mix(-0.2, 1.0, u);
  let sin_zenith = sqrt(max(1.0 - cos_zenith * cos_zenith, 0.0));
  let h_max = params.atmo_radius_km - params.planet_radius_km;
  let r = params.planet_radius_km + v * h_max;

  let ro = vec3<f32>(0.0, r, 0.0);
  let rd = vec3<f32>(sin_zenith, cos_zenith, 0.0);
  let hit_atmo = ray_sphere_intersect(ro, rd, params.atmo_radius_km);
  let hit_planet = ray_sphere_intersect(ro, rd, params.planet_radius_km);
  if (hit_planet.x > 0.0) {
    trans_lut[gid.y * params.trans_width + gid.x] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    return;
  }
  let t_max = max(hit_atmo.y, 0.0);
  const STEPS: u32 = 32u;
  let dt = t_max / f32(STEPS);
  var optical_depth = vec3<f32>(0.0);
  for (var i: u32 = 0u; i < STEPS; i = i + 1u) {
    let t = (f32(i) + 0.5) * dt;
    let p = ro + rd * t;
    let alt = length(p) - params.planet_radius_km;
    optical_depth += atmo_extinction(alt) * dt;
  }
  let transmittance = exp(-optical_depth);
  trans_lut[gid.y * params.trans_width + gid.x] = vec4<f32>(transmittance, 1.0);
}
`;

/**
 * Pass 2: Precompute 2D Sky-View LUT `(azimuth u in [0, 2*pi], elevation v in [-pi/2, pi/2])`
 * using single-scattering Rayleigh + Mie phase integration + Transmittance LUT lookup.
 */
export const ATMOSPHERE_SKY_VIEW_LUT_WGSL = /* wgsl */ `
${ATMOSPHERE_COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: AtmosphereParams;
@group(0) @binding(1) var<storage, read> trans_lut: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> sky_lut: array<vec4<f32>>;

fn sample_transmittance(alt_km: f32, cos_zenith: f32) -> vec3<f32> {
  let h_max = max(params.atmo_radius_km - params.planet_radius_km, 1.0);
  let u = clamp((cos_zenith + 0.2) / 1.2, 0.0, 1.0);
  let v = clamp(alt_km / h_max, 0.0, 1.0);
  let fx = u * f32(params.trans_width - 1u);
  let fy = v * f32(params.trans_height - 1u);
  let x0 = u32(floor(fx));
  let y0 = u32(floor(fy));
  let x1 = min(x0 + 1u, params.trans_width - 1u);
  let y1 = min(y0 + 1u, params.trans_height - 1u);
  let tx = fract(fx);
  let ty = fract(fy);
  let c00 = trans_lut[y0 * params.trans_width + x0].rgb;
  let c10 = trans_lut[y0 * params.trans_width + x1].rgb;
  let c01 = trans_lut[y1 * params.trans_width + x0].rgb;
  let c11 = trans_lut[y1 * params.trans_width + x1].rgb;
  return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.sky_width || gid.y >= params.sky_height) { return; }
  let u = (f32(gid.x) + 0.5) / f32(params.sky_width);
  let v = (f32(gid.y) + 0.5) / f32(params.sky_height);
  // Map v=0 -> zenith (+pi/2), v=0.5 -> horizon (0), v=1 -> nadir (-pi/2)
  let elevation = (0.5 - v) * PI;
  let azimuth = u * 2.0 * PI;
  let cos_el = cos(elevation);
  let rd = normalize(vec3<f32>(cos_el * sin(azimuth), sin(elevation), -cos_el * cos(azimuth)));

  let ro = vec3<f32>(0.0, params.planet_radius_km + params.camera_alt_km, 0.0);
  let hit_atmo = ray_sphere_intersect(ro, rd, params.atmo_radius_km);
  let hit_planet = ray_sphere_intersect(ro, rd, params.planet_radius_km);
  var t_max = hit_atmo.y;
  if (hit_planet.x > 0.0) { t_max = min(t_max, hit_planet.x); }
  if (t_max <= 0.0) {
    sky_lut[gid.y * params.sky_width + gid.x] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    return;
  }

  let cos_theta = dot(rd, params.sun_dir);
  let p_rayleigh = rayleigh_phase(cos_theta);
  let p_mie = hg_phase(cos_theta, params.mie_g);

  const STEPS: u32 = 24u;
  let dt = t_max / f32(STEPS);
  var throughput = vec3<f32>(1.0);
  var radiance = vec3<f32>(0.0);

  for (var i: u32 = 0u; i < STEPS; i = i + 1u) {
    let t = (f32(i) + 0.5) * dt;
    let p = ro + rd * t;
    let r = length(p);
    let alt = max(r - params.planet_radius_km, 0.0);
    let up = p / max(r, 1e-4);
    let sun_cos = dot(up, params.sun_dir);

    let d_rayleigh = exp(-alt / 8.0);
    let d_mie = exp(-alt / 1.2);
    let sigma_s = RAYLEIGH_SCATTER * d_rayleigh * p_rayleigh + vec3<f32>(MIE_SCATTER * d_mie * p_mie);
    let sigma_t = atmo_extinction(alt);

    let sun_trans = sample_transmittance(alt, sun_cos);
    let step_trans = exp(-sigma_t * dt);
    let scatter_step = sigma_s * sun_trans * params.sun_intensity;
    let scatter_int = (scatter_step - scatter_step * step_trans) / max(sigma_t, vec3<f32>(1e-5));
    radiance += throughput * scatter_int;
    throughput *= step_trans;
  }

  sky_lut[gid.y * params.sky_width + gid.x] = vec4<f32>(radiance, 1.0);
}
`;

/**
 * 3D Froxel Volumetric Fog compute pass: marches front-to-back along depth
 * slices `z = 0..grid_z-1` evaluating height-exponential density + Henyey-Greenstein
 * anisotropic sun scattering + Beer-Lambert transmittance integration.
 */
export const FROXEL_SCATTER_MARCH_WGSL = /* wgsl */ `
struct FroxelParams {
  grid_x: u32,
  grid_y: u32,
  grid_z: u32,
  _pad0: u32,
  near_plane: f32,
  far_plane: f32,
  base_density: f32,
  height_falloff: f32,
  sun_dir: vec3<f32>,
  anisotropy: f32,
  sun_color: vec4<f32>,
  ambient_color: vec4<f32>,
  proj_fov: vec4<f32>, // (tan_half_fov_x, tan_half_fov_y, proj_offset_x, proj_offset_y)
}

@group(0) @binding(0) var<uniform> fp: FroxelParams;
@group(0) @binding(1) var<storage, read_write> froxel_volume: array<vec4<f32>>;

const PI: f32 = 3.141592653589793;

fn slice_depth(z_norm: f32) -> f32 {
  return fp.near_plane * pow(fp.far_plane / max(fp.near_plane, 1e-3), z_norm);
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= fp.grid_x || gid.y >= fp.grid_y) { return; }
  let u = (f32(gid.x) + 0.5) / f32(fp.grid_x);
  let v = (f32(gid.y) + 0.5) / f32(fp.grid_y);
  let ndc_x = u * 2.0 - 1.0;
  let ndc_y = 1.0 - v * 2.0;
  let fov_x = select(1.0, fp.proj_fov.x, abs(fp.proj_fov.x) > 1e-5);
  let fov_y = select(1.0, fp.proj_fov.y, abs(fp.proj_fov.y) > 1e-5);
  let ray_dir = normalize(vec3<f32>(ndc_x * fov_x + fp.proj_fov.z, ndc_y * fov_y + fp.proj_fov.w, -1.0));
  let phase = hg_phase(dot(ray_dir, fp.sun_dir), fp.anisotropy);

  var accum_scatter = vec3<f32>(0.0);
  var transmittance = 1.0;
  let slice_stride = fp.grid_x * fp.grid_y;
  let xy_idx = gid.y * fp.grid_x + gid.x;

  let inv_cos_z = 1.0 / max(-ray_dir.z, 1e-3);
  for (var z: u32 = 0u; z < fp.grid_z; z = z + 1u) {
    let z0 = slice_depth(f32(z) / f32(fp.grid_z));
    let z1 = slice_depth(f32(z + 1u) / f32(fp.grid_z));
    let ds = max(z1 - z0, 1e-4) * inv_cos_z;
    let dist_mid = 0.5 * (z0 + z1) * inv_cos_z;
    let world_y = max(ray_dir.y * dist_mid + 2.0, 0.0);
    let density = fp.base_density * exp(-fp.height_falloff * world_y);

    let sigma_t = max(density, 0.0);
    let step_trans = exp(-sigma_t * ds);
    let in_scatter = density * (fp.sun_color.rgb * phase + fp.ambient_color.rgb);
    let step_scatter = (in_scatter - in_scatter * step_trans) / max(sigma_t, 1e-5);

    accum_scatter += transmittance * step_scatter;
    transmittance *= step_trans;
    froxel_volume[z * slice_stride + xy_idx] = vec4<f32>(accum_scatter, transmittance);
  }
}
`;

// ============================================================================
// Texture-Native Hillaire (EGSR 2020) Multi-Scatter Sky & 32^3 Aerial Volume
// ============================================================================

const HILLAIRE_TEX_COMMON_WGSL = /* wgsl */ `
const PI: f32 = 3.141592653589793;
const PLANET_R: f32 = 6360.0;
const ATMO_R: f32 = 6460.0;
const RAYLEIGH_SCATTER: vec3<f32> = vec3<f32>(5.802e-3, 13.558e-3, 33.100e-3);
const MIE_SCATTER: f32 = 3.996e-3;
const MIE_EXTINCTION: f32 = 4.400e-3;
const OZONE_ABSORB: vec3<f32> = vec3<f32>(0.650e-3, 1.881e-3, 0.085e-3);
const GROUND_ALBEDO: vec3<f32> = vec3<f32>(0.24, 0.22, 0.20);

fn ray_sphere_hit(ro: vec3<f32>, rd: vec3<f32>, radius: f32) -> vec2<f32> {
  let b = dot(ro, rd);
  let c = dot(ro, ro) - radius * radius;
  let disc = b * b - c;
  if (disc < 0.0) { return vec2<f32>(-1.0, -1.0); }
  let s = sqrt(disc);
  return vec2<f32>(-b - s, -b + s);
}

fn hillaire_extinction(alt_km: f32) -> vec3<f32> {
  let h = max(alt_km, 0.0);
  let d_r = exp(-h / 8.0);
  let d_m = exp(-h / 1.2);
  let d_o = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  return RAYLEIGH_SCATTER * d_r + vec3<f32>(MIE_EXTINCTION * d_m) + OZONE_ABSORB * d_o;
}

fn hillaire_scatter_iso(alt_km: f32) -> vec3<f32> {
  let h = max(alt_km, 0.0);
  return RAYLEIGH_SCATTER * exp(-h / 8.0) + vec3<f32>(MIE_SCATTER * exp(-h / 1.2));
}

fn hillaire_rayleigh_phase(cos_t: f32) -> f32 {
  return (3.0 / (16.0 * PI)) * (1.0 + cos_t * cos_t);
}

fn hillaire_hg_phase(cos_t: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-4), 1.5));
}

fn hillaire_trans_uv(alt_km: f32, cos_zenith: f32) -> vec2<f32> {
  let u = clamp((cos_zenith + 0.25) / 1.25, 0.0, 1.0);
  let v = clamp(alt_km / (ATMO_R - PLANET_R), 0.0, 1.0);
  return vec2<f32>(u, v);
}

fn hillaire_ms_uv(alt_km: f32, sun_cos: f32) -> vec2<f32> {
  let u = clamp(sun_cos * 0.5 + 0.5, 0.0, 1.0);
  let v = clamp(alt_km / (ATMO_R - PLANET_R), 0.0, 1.0);
  return vec2<f32>(u, v);
}

fn hillaire_sky_uv_from_dir(dir: vec3<f32>) -> vec2<f32> {
  let el = asin(clamp(dir.y, -1.0, 1.0));
  let az = atan2(dir.x, -dir.z);
  let u = fract(az / (2.0 * PI));
  let v = clamp(0.5 - 0.5 * sign(el) * sqrt(abs(el) / (0.5 * PI)), 0.0, 1.0);
  return vec2<f32>(u, v);
}

fn hillaire_dir_from_sky_uv(uv: vec2<f32>) -> vec3<f32> {
  let az = uv.x * 2.0 * PI;
  let d = 0.5 - uv.y;
  let t = min(abs(d) * 2.0, 1.0);
  let el = select(-1.0, 1.0, d >= 0.0) * t * t * (0.5 * PI);
  let cos_el = cos(el);
  return normalize(vec3<f32>(cos_el * sin(az), sin(el), -cos_el * cos(az)));
}
`;

/**
 * Texture-Native Pass 1: 256x64 rgba16float Transmittance LUT (baked ONCE on init).
 */
export const TEX_HILLAIRE_TRANSMITTANCE_WGSL = /* wgsl */ `
${HILLAIRE_TEX_COMMON_WGSL}

@group(0) @binding(0) var dst_trans: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(dst_trans);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let u = (f32(gid.x) + 0.5) / f32(dims.x);
  let v = (f32(gid.y) + 0.5) / f32(dims.y);
  let cos_z = mix(-0.25, 1.0, u);
  let sin_z = sqrt(max(1.0 - cos_z * cos_z, 0.0));
  let alt = v * (ATMO_R - PLANET_R);
  let ro = vec3<f32>(0.0, PLANET_R + alt, 0.0);
  let rd = vec3<f32>(sin_z, cos_z, 0.0);

  let hit_planet = ray_sphere_hit(ro, rd, PLANET_R);
  if (hit_planet.x > 0.0) {
    textureStore(dst_trans, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }
  let hit_atmo = ray_sphere_hit(ro, rd, ATMO_R);
  let t_max = max(hit_atmo.y, 0.0);
  const STEPS: u32 = 40u;
  let dt = t_max / f32(STEPS);
  var opt = vec3<f32>(0.0);
  for (var i: u32 = 0u; i < STEPS; i = i + 1u) {
    let p = ro + rd * ((f32(i) + 0.5) * dt);
    opt += hillaire_extinction(length(p) - PLANET_R) * dt;
  }
  textureStore(dst_trans, vec2<i32>(gid.xy), vec4<f32>(exp(-opt), 1.0));
}
`;

/**
 * Texture-Native Pass 2: 32x32 rgba16float Isotropic Multi-Scattering LUT
 * (Hillaire EGSR 2020 Section 5.5.2 — 64 Fibonacci-sphere directions, baked ONCE).
 */
export const TEX_HILLAIRE_MULTISCATTER_WGSL = /* wgsl */ `
${HILLAIRE_TEX_COMMON_WGSL}

@group(0) @binding(0) var trans_lut: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var dst_ms: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(dst_ms);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let u = (f32(gid.x) + 0.5) / f32(dims.x);
  let v = (f32(gid.y) + 0.5) / f32(dims.y);
  let sun_cos = u * 2.0 - 1.0;
  let sun_sin = sqrt(max(1.0 - sun_cos * sun_cos, 0.0));
  let sun_dir = vec3<f32>(sun_sin, sun_cos, 0.0);
  let alt = v * (ATMO_R - PLANET_R);
  let ro = vec3<f32>(0.0, PLANET_R + max(alt, 0.01), 0.0);

  const DIRS: u32 = 64u;
  const STEPS: u32 = 16u;
  const GOLDEN_ANGLE: f32 = 2.39996323;
  var lum_total = vec3<f32>(0.0);
  var fms_total = vec3<f32>(0.0);
  let iso_phase = 1.0 / (4.0 * PI);

  for (var d: u32 = 0u; d < DIRS; d = d + 1u) {
    let y = 1.0 - (2.0 * (f32(d) + 0.5)) / f32(DIRS);
    let r_xy = sqrt(max(1.0 - y * y, 0.0));
    let phi = f32(d) * GOLDEN_ANGLE;
    let rd = vec3<f32>(cos(phi) * r_xy, y, sin(phi) * r_xy);

    let hit_a = ray_sphere_hit(ro, rd, ATMO_R);
    let hit_p = ray_sphere_hit(ro, rd, PLANET_R);
    let hits_ground = hit_p.x > 0.0;
    let t_max = select(max(hit_a.y, 0.0), hit_p.x, hits_ground);
    if (t_max <= 0.0) { continue; }
    let dt = t_max / f32(STEPS);
    var thru = vec3<f32>(1.0);
    var lum = vec3<f32>(0.0);
    var fms = vec3<f32>(0.0);
    for (var s: u32 = 0u; s < STEPS; s = s + 1u) {
      let p = ro + rd * ((f32(s) + 0.5) * dt);
      let r = length(p);
      let h = max(r - PLANET_R, 0.0);
      let up = p / max(r, 1e-4);
      let sc = dot(up, sun_dir);
      let sun_t = textureSampleLevel(trans_lut, linear_sampler, hillaire_trans_uv(h, sc), 0.0).rgb;
      let sigma_s = hillaire_scatter_iso(h);
      let sigma_t = hillaire_extinction(h);
      let step_t = exp(-sigma_t * dt);
      let inv_t = (vec3<f32>(1.0) - step_t) / max(sigma_t, vec3<f32>(1e-5));
      let earth_shadow = select(1.0, 0.0, ray_sphere_hit(p, sun_dir, PLANET_R).x > 0.0);
      lum += thru * sigma_s * iso_phase * sun_t * earth_shadow * inv_t;
      fms += thru * sigma_s * inv_t;
      thru *= step_t;
    }
    if (hits_ground) {
      let gp = ro + rd * t_max;
      let gup = normalize(gp);
      let gsc = max(dot(gup, sun_dir), 0.0);
      let g_sun_t = textureSampleLevel(trans_lut, linear_sampler, hillaire_trans_uv(0.0, gsc), 0.0).rgb;
      lum += thru * (GROUND_ALBEDO / PI) * gsc * g_sun_t;
    }
    lum_total += lum;
    fms_total += fms;
  }

  let inv_dirs = 1.0 / f32(DIRS);
  let l_2nd = lum_total * inv_dirs;
  let f_ms = min(fms_total * inv_dirs, vec3<f32>(0.92));
  let psi_ms = l_2nd / max(vec3<f32>(1.0) - f_ms, vec3<f32>(0.08));
  textureStore(dst_ms, vec2<i32>(gid.xy), vec4<f32>(max(psi_ms, vec3<f32>(0.0)), 1.0));
}
`;

/**
 * Texture-Native Pass 3: 192x108 rgba16float Non-Linear Horizon-Clustered
 * Multi-Scatter Sky-View LUT (dirty-tracked: 0.00 ms on static-sun frames!).
 * Strictly omits the crisp solar disk so feeding it into VQ2.9 PMREM never
 * doubles the sun on reflective chrome.
 */
export const TEX_HILLAIRE_SKY_VIEW_WGSL = /* wgsl */ `
${HILLAIRE_TEX_COMMON_WGSL}

struct SkyViewParams {
  sun_dir: vec4<f32>,    // xyz=unit sun dir, w=sun_intensity
  atmo_cfg: vec4<f32>,   // x=camera_alt_km, y=mie_g, z=nocturnal_factor, w=twilight_boost
}

@group(0) @binding(0) var<uniform> sp: SkyViewParams;
@group(0) @binding(1) var trans_lut: texture_2d<f32>;
@group(0) @binding(2) var ms_lut: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var dst_sky: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(dst_sky);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dims);
  let rd = hillaire_dir_from_sky_uv(uv);
  let sun_dir = normalize(sp.sun_dir.xyz);
  let sun_int = sp.sun_dir.w;
  let cam_alt = max(sp.atmo_cfg.x, 0.05);
  let mie_g = clamp(sp.atmo_cfg.y, -0.9, 0.9);
  let nocturnal = clamp(sp.atmo_cfg.z, 0.0, 1.0);

  let ro = vec3<f32>(0.0, PLANET_R + cam_alt, 0.0);
  let hit_a = ray_sphere_hit(ro, rd, ATMO_R);
  let hit_p = ray_sphere_hit(ro, rd, PLANET_R);
  let hits_ground = hit_p.x > 0.0;
  let t_max = select(max(hit_a.y, 0.0), hit_p.x, hits_ground);

  var rad = vec3<f32>(0.0);
  var thru = vec3<f32>(1.0);
  if (t_max > 0.0) {
    let cos_t = dot(rd, sun_dir);
    let p_r = hillaire_rayleigh_phase(cos_t);
    let p_m = hillaire_hg_phase(cos_t, mie_g);
    const STEPS: u32 = 24u;
    let dt = t_max / f32(STEPS);
    for (var i: u32 = 0u; i < STEPS; i = i + 1u) {
      let p = ro + rd * ((f32(i) + 0.5) * dt);
      let r = length(p);
      let h = max(r - PLANET_R, 0.0);
      let up = p / max(r, 1e-4);
      let sc = dot(up, sun_dir);
      let sun_t = textureSampleLevel(trans_lut, linear_sampler, hillaire_trans_uv(h, sc), 0.0).rgb;
      let psi_ms = textureSampleLevel(ms_lut, linear_sampler, hillaire_ms_uv(h, sc), 0.0).rgb;
      let d_r = exp(-h / 8.0);
      let d_m = exp(-h / 1.2);
      let sigma_s_phase = RAYLEIGH_SCATTER * d_r * p_r + vec3<f32>(MIE_SCATTER * d_m * p_m);
      let sigma_s_iso = RAYLEIGH_SCATTER * d_r + vec3<f32>(MIE_SCATTER * d_m);
      let sigma_t = hillaire_extinction(h);
      let step_t = exp(-sigma_t * dt);
      let inv_t = (vec3<f32>(1.0) - step_t) / max(sigma_t, vec3<f32>(1e-5));
      let earth_shadow = select(1.0, 0.0, ray_sphere_hit(p, sun_dir, PLANET_R).x > 0.0);
      let in_scat = (sigma_s_phase * sun_t * earth_shadow + sigma_s_iso * psi_ms) * sun_int;
      rad += thru * in_scat * inv_t;
      thru *= step_t;
    }
    if (hits_ground) {
      // Soft ground bounce fill so lower hemisphere of IBL stays realistic (never pitch black!)
      let sun_up = max(sun_dir.y, 0.0);
      let g_sun_t = textureSampleLevel(trans_lut, linear_sampler, hillaire_trans_uv(0.0, sun_up), 0.0).rgb;
      let g_ms = textureSampleLevel(ms_lut, linear_sampler, hillaire_ms_uv(0.0, sun_up), 0.0).rgb;
      let ground_lit = GROUND_ALBEDO * ((g_sun_t * sun_up / PI + g_ms * 0.65) * sun_int);
      rad += thru * ground_lit;
    }
  }

  // Deep starless nocturnal sky floor (subtle cool zenith-to-horizon night airglow)
  let night_sky = mix(vec3<f32>(0.014, 0.020, 0.036), vec3<f32>(0.005, 0.008, 0.018), clamp(max(rd.y, 0.0), 0.0, 1.0));
  let final_sky = mix(rad + night_sky * 0.25, night_sky, nocturnal);
  textureStore(dst_sky, vec2<i32>(gid.xy), vec4<f32>(clamp(final_sky, vec3<f32>(0.0), vec3<f32>(64.0)), 1.0));
}
`;

/**
 * Texture-Native Pass 4: 1-Workgroup (8x8) Hi-Z Depth-Percentile Aerial Scale
 * Computes 75th-percentile non-sky depth `z_p75` directly on GPU into a 1x1
 * rgba16float texture (`aerial_max_dist, aerial_strength, z_p75, valid_ratio`)
 * — zero CPU readbacks and zero storage buffers required in fragment shaders!
 */
export const TEX_HILLAIRE_AERIAL_DEPTH_SCALE_WGSL = /* wgsl */ `
struct AerialScaleParams {
  depth_width: u32,
  depth_height: u32,
  enabled: u32,
  _pad0: u32,
  far_plane: f32,
  force_strength: f32, // < 0 means automatic Hi-Z p75 ramp; >= 0 overrides
  _pad1: f32,
  _pad2: f32,
}

@group(0) @binding(0) var<uniform> asp: AerialScaleParams;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var dst_scale: texture_storage_2d<rgba16float, write>;

var<workgroup> samples_z: array<f32, 64>;

@compute @workgroup_size(8, 8, 1)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32,
) {
  let sx = i32(clamp(floor((f32(lid.x) + 0.5) / 8.0 * f32(asp.depth_width)), 0.0, f32(max(asp.depth_width, 1u) - 1u)));
  let sy = i32(clamp(floor((f32(lid.y) + 0.5) / 8.0 * f32(asp.depth_height)), 0.0, f32(max(asp.depth_height, 1u) - 1u)));
  let z = textureLoad(depth_tex, vec2<i32>(sx, sy), 0).x;
  let sky_cut = asp.far_plane * 0.995;
  samples_z[lidx] = select(-1.0, z, z > 1e-4 && z < sky_cut);
  workgroupBarrier();

  if (lidx != 0u) { return; }
  if (asp.enabled == 0u) {
    textureStore(dst_scale, vec2<i32>(0, 0), vec4<f32>(max(asp.far_plane, 40.0), 0.0, 0.0, 0.0));
    return;
  }
  var valid: array<f32, 64>;
  var n: u32 = 0u;
  for (var i: u32 = 0u; i < 64u; i = i + 1u) {
    let v = samples_z[i];
    if (v > 0.0) {
      // Insertion sort keeps the tiny 64-element buffer exact in ~1 microsecond
      var j = n;
      while (j > 0u && valid[j - 1u] > v) {
        valid[j] = valid[j - 1u];
        j -= 1u;
      }
      valid[j] = v;
      n += 1u;
    }
  }
  if (n == 0u) {
    textureStore(dst_scale, vec2<i32>(0, 0), vec4<f32>(clamp(asp.far_plane, 40.0, 250.0), 0.0, 0.0, 0.0));
    return;
  }
  let p75_idx = min(n - 1u, (n * 3u) / 4u);
  let z_p75 = valid[p75_idx];
  let auto_str = smoothstep(12.0, 28.0, z_p75);
  let strength = select(clamp(asp.force_strength, 0.0, 1.0), auto_str, asp.force_strength < 0.0);
  let max_dist = clamp(max(z_p75 * 1.6, 40.0), 40.0, max(asp.far_plane, 40.0));
  textureStore(dst_scale, vec2<i32>(0, 0), vec4<f32>(max_dist, strength, z_p75, f32(n) / 64.0));
}
`;

/**
 * Texture-Native Pass 5: 32x32x32 texture_3d<rgba16float> Aerial Perspective
 * Volume (Hillaire EGSR 2020 Section 5.6) using exact FOV/ortho camera ray
 * reconstruction + worldFromView rotation + single + multi-scatter integration.
 */
export const TEX_HILLAIRE_AERIAL_3D_WGSL = /* wgsl */ `
${HILLAIRE_TEX_COMMON_WGSL}

struct Aerial3DParams {
  world_from_view_0: vec4<f32>, // xyz=col0, w=tan_half_fov_x
  world_from_view_1: vec4<f32>, // xyz=col1, w=tan_half_fov_y
  world_from_view_2: vec4<f32>, // xyz=col2, w=proj_offset_x
  sun_dir: vec4<f32>,           // xyz=unit sun dir, w=sun_intensity
  atmo_cfg: vec4<f32>,          // x=camera_alt_km, y=mie_g, z=nocturnal, w=proj_offset_y
  cam_cfg: vec4<f32>,           // x=orthographic, y=meters_per_km_scale, z=near_plane, w=far_plane
}

@group(0) @binding(0) var<uniform> ap: Aerial3DParams;
@group(0) @binding(1) var trans_lut: texture_2d<f32>;
@group(0) @binding(2) var ms_lut: texture_2d<f32>;
@group(0) @binding(3) var scale_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var dst_aerial: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(dst_aerial);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let scale_data = textureLoad(scale_tex, vec2<i32>(0, 0), 0);
  let aerial_max_dist = max(scale_data.x, 40.0);
  let u = (f32(gid.x) + 0.5) / f32(dims.x);
  let v = (f32(gid.y) + 0.5) / f32(dims.y);
  let ndc_x = u * 2.0 - 1.0;
  let ndc_y = 1.0 - v * 2.0;

  var ray_v = vec3<f32>(0.0, 0.0, -1.0);
  if (ap.cam_cfg.x < 0.5) {
    ray_v = normalize(vec3<f32>(
      ndc_x * ap.world_from_view_0.w + ap.world_from_view_2.w,
      ndc_y * ap.world_from_view_1.w + ap.atmo_cfg.w,
      -1.0,
    ));
  }
  let rd = normalize(
    ap.world_from_view_0.xyz * ray_v.x +
    ap.world_from_view_1.xyz * ray_v.y +
    ap.world_from_view_2.xyz * ray_v.z
  );

  let sun_dir = normalize(ap.sun_dir.xyz);
  let sun_int = ap.sun_dir.w;
  let cam_alt = max(ap.atmo_cfg.x, 0.05);
  let mie_g = clamp(ap.atmo_cfg.y, -0.9, 0.9);
  let nocturnal = clamp(ap.atmo_cfg.z, 0.0, 1.0);
  let ro = vec3<f32>(0.0, PLANET_R + cam_alt, 0.0);

  let cos_t = dot(rd, sun_dir);
  let p_r = hillaire_rayleigh_phase(cos_t);
  let p_m = hillaire_hg_phase(cos_t, mie_g);
  // Aerial perspective distance-to-km conversion (gently exaggerated for typical 50-500m 3D vistas)
  let km_per_meter = max(ap.cam_cfg.y, 1e-4);

  var rad = vec3<f32>(0.0);
  var thru = vec3<f32>(1.0);
  var prev_dist = 0.0;
  for (var z: u32 = 0u; z < dims.z; z = z + 1u) {
    let z_frac = (f32(z) + 1.0) / f32(dims.z);
    // Quadratic slice distribution gives dense precision near camera & smooth reach to far horizon
    let dist_m = aerial_max_dist * (z_frac * z_frac);
    let ds_km = max(dist_m - prev_dist, 1e-4) * km_per_meter;
    let mid_km = 0.5 * (prev_dist + dist_m) * km_per_meter;
    prev_dist = dist_m;

    let p = ro + rd * mid_km;
    let r = length(p);
    let h = max(r - PLANET_R, 0.0);
    let up = p / max(r, 1e-4);
    let sc = dot(up, sun_dir);
    let sun_t = textureSampleLevel(trans_lut, linear_sampler, hillaire_trans_uv(h, sc), 0.0).rgb;
    let psi_ms = textureSampleLevel(ms_lut, linear_sampler, hillaire_ms_uv(h, sc), 0.0).rgb;
    let d_r = exp(-h / 8.0);
    let d_m = exp(-h / 1.2);
    let sigma_s_phase = RAYLEIGH_SCATTER * d_r * p_r + vec3<f32>(MIE_SCATTER * d_m * p_m);
    let sigma_s_iso = RAYLEIGH_SCATTER * d_r + vec3<f32>(MIE_SCATTER * d_m);
    let sigma_t = hillaire_extinction(h);
    let step_t = exp(-sigma_t * ds_km);
    let inv_t = (vec3<f32>(1.0) - step_t) / max(sigma_t, vec3<f32>(1e-5));
    let earth_shadow = select(1.0, 0.0, ray_sphere_hit(p, sun_dir, PLANET_R).x > 0.0);
    let in_scat = (sigma_s_phase * sun_t * earth_shadow + sigma_s_iso * psi_ms) * sun_int * mix(1.0, 0.06, nocturnal);
    rad += thru * in_scat * inv_t;
    thru *= step_t;
    let avg_t = clamp((thru.r + thru.g + thru.b) * 0.3333333, 0.0, 1.0);
    textureStore(dst_aerial, vec3<i32>(i32(gid.x), i32(gid.y), i32(z)), vec4<f32>(clamp(rad, vec3<f32>(0.0), vec3<f32>(32.0)), avg_t));
  }
}
`;

/**
 * F3D-VQ2.23 Pass 1: Shadow-Coupled Halton-Z-Jittered Temporally-Reprojected
 * `texture_3d<rgba16float>` Froxel Scatter Injection (`96x54x48` desktop / `64x36x32` mobile).
 * Reuses live VQ2.6 CSM3 `texture_depth_2d_array` (0 extra shadow maps!),
 * evaluates dual-lobe Henyey-Greenstein scattering, normalizes density inversely
 * against GPU Hi-Z `z_p75` (auto-bypassing tight void/tabletop heroes), and
 * exponentially reprojects against previous-frame camera matrix to kill slice banding.
 */
export const TEX_FROXEL_INJECT_REPROJECT_WGSL = /* wgsl */ `
const PI: f32 = 3.141592653589793;

struct FroxelInjectParams {
  dims: vec4<u32>,             // gridW, gridH, gridD, flags (bit0=ortho, bit1=reset, bit2=hasPrev, bit3=hasCsm3, bit4=forceActive, bit5=zeroHistory)
  cam_pos_near: vec4<f32>,     // camPos.xyz, froxelNear
  proj_cfg: vec4<f32>,         // tanHalfFovX, tanHalfFovY, projOffsetX, projOffsetY
  froxel_cfg: vec4<f32>,       // froxelFar, densityOverride (<0 auto), heightFalloff, frameIndex
  sun_dir_g: vec4<f32>,        // sunDir.xyz (toward sun), gForward
  sun_col_blend: vec4<f32>,    // sunColor.rgb (linear radiance), temporalAlpha
  splits_bias: vec4<f32>,      // split0, split1, split2, shadowBias
  world_from_view_0: vec4<f32>,// col0.xyz, gBack
  world_from_view_1: vec4<f32>,// col1.xyz, forwardWeight
  world_from_view_2: vec4<f32>,// col2.xyz, nocturnalFactor
  csm0: mat4x4<f32>,
  csm1: mat4x4<f32>,
  csm2: mat4x4<f32>,
  prev_clip_from_cur_view: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> fp: FroxelInjectParams;
@group(0) @binding(1) var csm_shadow: texture_depth_2d_array;
@group(0) @binding(2) var shadow_cmp: sampler_comparison;
@group(0) @binding(3) var prev_scatter: texture_3d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var scale_tex: texture_2d<f32>;
@group(0) @binding(6) var dst_scatter: texture_storage_3d<rgba16float, write>;

fn froxel_slice_depth(s: f32, near_d: f32, far_d: f32) -> f32 {
  return near_d * pow(far_d / near_d, clamp(s, 0.0, 1.0));
}

fn froxel_depth_slice(d: f32, near_d: f32, far_d: f32) -> f32 {
  return clamp(log2(max(d, near_d) / near_d) / max(log2(far_d / near_d), 1e-4), 0.0, 1.0);
}

fn froxel_halton2(index: u32) -> f32 {
  var f = 1.0;
  var r = 0.0;
  var i = index;
  for (var b: u32 = 0u; b < 8u; b = b + 1u) {
    if (i == 0u) { break; }
    f *= 0.5;
    r += f * f32(i & 1u);
    i >>= 1u;
  }
  return r;
}

fn froxel_ign3(gid: vec3<u32>, frame_i: u32) -> f32 {
  let p = vec2<f32>(f32(gid.x) + f32(gid.z) * 13.0, f32(gid.y) + f32(gid.z) * 7.0);
  let j = f32(frame_i & 63u) * 5.588238;
  return fract(52.9829189 * fract(dot(p + vec2<f32>(j, j * 0.713), vec2<f32>(0.06711056, 0.00583715))));
}

fn froxel_hg(cos_t: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-4), 1.5));
}

fn froxel_dual_hg(cos_t: f32, g_fwd: f32, g_back: f32, w_fwd: f32) -> f32 {
  return w_fwd * froxel_hg(cos_t, g_fwd) + (1.0 - w_fwd) * froxel_hg(cos_t, g_back);
}

fn froxel_sample_csm(world_pos: vec3<f32>, bias: f32) -> f32 {
  if ((fp.dims.w & 8u) == 0u) { return 0.0; }
  // Cascade 0 (tightest near-camera cascade -> razor-sharp architectural god rays!)
  let c0 = fp.csm0 * vec4<f32>(world_pos, 1.0);
  let ndc0 = c0.xyz / max(abs(c0.w), 1e-5);
  let uv0 = vec2<f32>(ndc0.x * 0.5 + 0.5, 0.5 - ndc0.y * 0.5);
  let in0 = c0.w > 1e-5 && uv0.x >= 0.01 && uv0.x <= 0.99 && uv0.y >= 0.01 && uv0.y <= 0.99 && ndc0.z >= 0.0 && ndc0.z <= 1.0;

  let c1 = fp.csm1 * vec4<f32>(world_pos, 1.0);
  let ndc1 = c1.xyz / max(abs(c1.w), 1e-5);
  let uv1 = vec2<f32>(ndc1.x * 0.5 + 0.5, 0.5 - ndc1.y * 0.5);
  let in1 = !in0 && c1.w > 1e-5 && uv1.x >= 0.01 && uv1.x <= 0.99 && uv1.y >= 0.01 && uv1.y <= 0.99 && ndc1.z >= 0.0 && ndc1.z <= 1.0;

  let c2 = fp.csm2 * vec4<f32>(world_pos, 1.0);
  let ndc2 = c2.xyz / max(abs(c2.w), 1e-5);
  let uv2 = vec2<f32>(ndc2.x * 0.5 + 0.5, 0.5 - ndc2.y * 0.5);
  let in2 = !in0 && !in1 && c2.w > 1e-5 && uv2.x >= 0.01 && uv2.x <= 0.99 && uv2.y >= 0.01 && uv2.y <= 0.99 && ndc2.z >= 0.0 && ndc2.z <= 1.0;

  let sel_uv = select(select(uv2, uv1, in1), uv0, in0);
  let sel_z = select(select(ndc2.z, ndc1.z, in1), ndc0.z, in0);
  let sel_layer = select(select(2i, 1i, in1), 0i, in0);
  let any_in = in0 || in1 || in2;
  let cmp = textureSampleCompareLevel(
    csm_shadow,
    shadow_cmp,
    clamp(sel_uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)),
    sel_layer,
    clamp(sel_z - bias, 0.0, 1.0),
  );
  return select(0.0, cmp, any_in);
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= fp.dims.x || gid.y >= fp.dims.y || gid.z >= fp.dims.z) { return; }
  let coord = vec3<i32>(i32(gid.x), i32(gid.y), i32(gid.z));

  let sc = textureLoad(scale_tex, vec2<i32>(0, 0), 0);
  let z_p75 = sc.z;
  let valid_ratio = sc.w;
  let depth_gate = smoothstep(4.5, 9.0, z_p75);
  let cov_gate = select(smoothstep(0.22, 0.45, valid_ratio), 1.0, z_p75 >= 12.0);
  let auto_gate = select(depth_gate * cov_gate, 1.0, (fp.dims.w & 16u) != 0u);
  let auto_density = clamp(0.10 / max(z_p75, 8.0), 0.0008, 0.016);
  let base_density = select(auto_density, fp.froxel_cfg.y, fp.froxel_cfg.y >= 0.0) * auto_gate;

  if (base_density <= 1e-5) {
    textureStore(dst_scatter, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let u = (f32(gid.x) + 0.5) / f32(fp.dims.x);
  let v = (f32(gid.y) + 0.5) / f32(fp.dims.y);
  let ndc_x = u * 2.0 - 1.0;
  let ndc_y = 1.0 - v * 2.0;
  let near_d = max(fp.cam_pos_near.w, 0.05);
  let far_d = max(fp.froxel_cfg.x, near_d + 1.0);
  let frame_i = u32(max(fp.froxel_cfg.w, 0.0));
  let is_ortho = (fp.dims.w & 1u) != 0u;

  // Unjittered voxel center for stable temporal reprojection
  let slice_center = (f32(gid.z) + 0.5) / f32(fp.dims.z);
  let z_center = froxel_slice_depth(slice_center, near_d, far_d);

  // Halton-Z + IGN sub-voxel jitter eliminates depth-slice staircase banding!
  let jitter = fract(froxel_halton2((frame_i & 15u) + 1u) + froxel_ign3(gid, frame_i)) - 0.5;
  let slice_j = clamp((f32(gid.z) + 0.5 + jitter * 0.85) / f32(fp.dims.z), 0.0, 1.0);
  let z_j = froxel_slice_depth(slice_j, near_d, far_d);

  let vx_j = select(
    (ndc_x * fp.proj_cfg.x + fp.proj_cfg.z) * z_j,
    ndc_x * fp.proj_cfg.x + fp.proj_cfg.z,
    is_ortho,
  );
  let vy_j = select(
    (ndc_y * fp.proj_cfg.y + fp.proj_cfg.w) * z_j,
    ndc_y * fp.proj_cfg.y + fp.proj_cfg.w,
    is_ortho,
  );
  let view_pos_j = vec3<f32>(vx_j, vy_j, -z_j);
  let world_offset_j =
    fp.world_from_view_0.xyz * view_pos_j.x +
    fp.world_from_view_1.xyz * view_pos_j.y +
    fp.world_from_view_2.xyz * view_pos_j.z;
  let world_pos = fp.cam_pos_near.xyz + world_offset_j;

  let ray_len = max(length(world_offset_j), 1e-4);
  let rd = select(world_offset_j / ray_len, -fp.world_from_view_2.xyz, is_ortho);
  let sun_dir = normalize(fp.sun_dir_g.xyz);
  let cos_t = dot(rd, sun_dir);
  let phase = froxel_dual_hg(cos_t, fp.sun_dir_g.w, fp.world_from_view_0.w, fp.world_from_view_1.w);

  let vis = froxel_sample_csm(world_pos, max(fp.splits_bias.w, 0.0015));
  let h_atten = exp(-max(world_pos.y, 0.0) * max(fp.froxel_cfg.z, 0.0));
  let scene_reach = max(z_p75, 16.0);
  let dist_fade = select(1.0 - smoothstep(scene_reach * 1.15, scene_reach * 1.65, z_j), 1.0, (fp.dims.w & 16u) != 0u);
  let density = base_density * h_atten * dist_fade;
  let nocturnal = clamp(fp.world_from_view_2.w, 0.0, 1.0);
  let in_scatter = fp.sun_col_blend.rgb * (vis * phase * density * 1.85 * (1.0 - nocturnal));
  var cur = vec4<f32>(clamp(in_scatter, vec3<f32>(0.0), vec3<f32>(32.0)), density);

  // Exponential temporal reprojection against previous-frame frustum
  let reset = (fp.dims.w & 2u) != 0u;
  if (!reset) {
    var prev_uvw = vec3<f32>(u, v, slice_center);
    var valid_prev = true;
    if ((fp.dims.w & 4u) != 0u) {
      let vx_c = select(
        (ndc_x * fp.proj_cfg.x + fp.proj_cfg.z) * z_center,
        ndc_x * fp.proj_cfg.x + fp.proj_cfg.z,
        is_ortho,
      );
      let vy_c = select(
        (ndc_y * fp.proj_cfg.y + fp.proj_cfg.w) * z_center,
        ndc_y * fp.proj_cfg.y + fp.proj_cfg.w,
        is_ortho,
      );
      let p_clip = fp.prev_clip_from_cur_view * vec4<f32>(vx_c, vy_c, -z_center, 1.0);
      if (p_clip.w <= 1e-4) {
        valid_prev = false;
      } else {
        let p_inv_w = select(1.0 / p_clip.w, 1.0, is_ortho);
        let p_u = p_clip.x * p_inv_w * 0.5 + 0.5;
        let p_v = 0.5 - p_clip.y * p_inv_w * 0.5;
        let p_z = p_clip.w;
        let p_s = froxel_depth_slice(p_z, near_d, far_d);
        if (p_u <= 0.005 || p_u >= 0.995 || p_v <= 0.005 || p_v >= 0.995 || p_z < near_d || p_z > far_d) {
          valid_prev = false;
        } else {
          prev_uvw = vec3<f32>(p_u, p_v, p_s);
        }
      }
    }
    if (valid_prev) {
      var hist = vec4f(0);
      if ((fp.dims.w & 32u) == 0u) { hist = textureSampleLevel(prev_scatter, linear_sampler, prev_uvw, 0.0); }
      let alpha = clamp(fp.sun_col_blend.w, 0.05, 1.0);
      cur = mix(hist, cur, alpha);
    }
  }
  textureStore(dst_scatter, coord, cur);
}
`;

/**
 * F3D-VQ2.23 Pass 2: Front-to-back Beer-Lambert integration along Z slices
 * (`96x54` threads x `48` slices -> 84 workgroups) into hardware-filterable
 * `texture_3d<rgba16float>` `(accumulated_in_scatter.rgb, transmittance)`.
 */
export const TEX_FROXEL_INTEGRATE_WGSL = /* wgsl */ `
struct FroxelIntegrateParams {
  grid_w: u32,
  grid_h: u32,
  grid_d: u32,
  flags: u32, // bit0=orthographic
  near_d: f32,
  far_d: f32,
  tan_half_fov_x: f32,
  tan_half_fov_y: f32,
  proj_offset_x: f32,
  proj_offset_y: f32,
  _pad0: f32,
  _pad1: f32,
}

@group(0) @binding(0) var<uniform> ip: FroxelIntegrateParams;
@group(0) @binding(1) var src_scatter: texture_3d<f32>;
@group(0) @binding(2) var dst_integrated: texture_storage_3d<rgba16float, write>;

fn froxel_slice_depth_i(s: f32, near_d: f32, far_d: f32) -> f32 {
  return near_d * pow(far_d / near_d, clamp(s, 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= ip.grid_w || gid.y >= ip.grid_h) { return; }
  let u = (f32(gid.x) + 0.5) / f32(ip.grid_w);
  let v = (f32(gid.y) + 0.5) / f32(ip.grid_h);
  let ndc_x = u * 2.0 - 1.0;
  let ndc_y = 1.0 - v * 2.0;
  let is_ortho = (ip.flags & 1u) != 0u;
  let ray_secant = select(
    length(vec3<f32>(ndc_x * ip.tan_half_fov_x + ip.proj_offset_x, ndc_y * ip.tan_half_fov_y + ip.proj_offset_y, 1.0)),
    1.0,
    is_ortho,
  );
  let near_d = max(ip.near_d, 0.05);
  let far_d = max(ip.far_d, near_d + 1.0);
  let inv_d = 1.0 / f32(max(ip.grid_d, 1u));

  var accum_rad = vec3<f32>(0.0, 0.0, 0.0);
  var thru = 1.0;
  var prev_z = near_d;
  for (var z: u32 = 0u; z < ip.grid_d; z = z + 1u) {
    let next_z = froxel_slice_depth_i(f32(z + 1u) * inv_d, near_d, far_d);
    let ds = max(next_z - prev_z, 1e-4) * ray_secant;
    prev_z = next_z;

    let vox = textureLoad(src_scatter, vec3<i32>(i32(gid.x), i32(gid.y), i32(z)), 0);
    let scatter = max(vox.rgb, vec3<f32>(0.0, 0.0, 0.0));
    let sigma_t = max(vox.a, 0.0);
    let step_t = exp(-sigma_t * ds);
    let step_rad = select(
      scatter * ds,
      scatter * ((1.0 - step_t) / sigma_t),
      sigma_t > 1e-5,
    );
    accum_rad += thru * step_rad;
    thru *= step_t;
    textureStore(
      dst_integrated,
      vec3<i32>(i32(gid.x), i32(gid.y), i32(z)),
      vec4<f32>(clamp(accum_rad, vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(32.0, 32.0, 32.0)), clamp(thru, 0.0, 1.0)),
    );
  }
}
`;

/**
 * Texture-Native Pass 6: Apply Hillaire Sky Backdrop (+ crisp analytical solar
 * disk, strictly gated on `paint_sky != 0u`), 32^3 Aerial Perspective Haze, and
 * F3D-VQ2.23 Shadow-Coupled Volumetric Froxel Fog onto the pre-transparent HDR texture.
 */
export const TEX_HILLAIRE_APPLY_WGSL = /* wgsl */ `
${HILLAIRE_TEX_COMMON_WGSL}

struct AtmoApplyParams {
  width: u32,
  height: u32,
  flags: u32, // bit0=paint_sky_backdrop, bit1=orthographic, bit2=apply_aerial, bit3=apply_froxel, bit4=is_composited_alpha
  _pad0: u32,
  world_from_view_0: vec4<f32>, // xyz=col0, w=tan_half_fov_x
  world_from_view_1: vec4<f32>, // xyz=col1, w=tan_half_fov_y
  world_from_view_2: vec4<f32>, // xyz=col2, w=proj_offset_x
  sun_dir: vec4<f32>,           // xyz=unit sun dir, w=sky_backdrop_gain
  cam_cfg: vec4<f32>,           // x=far_plane, y=proj_offset_y, z=camera_alt_km, w=nocturnal_factor
  froxel_cfg: vec4<f32>,        // x=froxel_near, y=froxel_far, z=froxel_grid_d, w=0
}

@group(0) @binding(0) var<uniform> ap: AtmoApplyParams;
@group(0) @binding(1) var in_hdr: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
@group(0) @binding(3) var sky_view_lut: texture_2d<f32>;
@group(0) @binding(4) var trans_lut: texture_2d<f32>;
@group(0) @binding(5) var aerial_3d: texture_3d<f32>;
@group(0) @binding(6) var scale_tex: texture_2d<f32>;
@group(0) @binding(7) var linear_sampler: sampler;
@group(0) @binding(8) var out_hdr: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var sky_sampler: sampler;
@group(1) @binding(0) var froxel_3d: texture_3d<f32>;

fn apply_froxel_scatter(rgb_in: vec3<f32>, uv: vec2<f32>, z_lin: f32) -> vec3<f32> {
  if ((ap.flags & 8u) == 0u) { return rgb_in; }
  let f_near = max(ap.froxel_cfg.x, 0.05);
  let f_far = max(ap.froxel_cfg.y, f_near + 1.0);
  let grid_d = max(ap.froxel_cfg.z, 1.0);
  let f_slice = clamp(log2(max(z_lin, f_near) / f_near) / max(log2(f_far / f_near), 1e-4), 0.0, 1.0);
  let near_fade = smoothstep(0.0, 1.0 / grid_d, f_slice);
  let w_coord = clamp((f_slice * grid_d - 0.5) / grid_d, 0.5 / grid_d, (grid_d - 0.5) / grid_d);
  let fr = textureSampleLevel(froxel_3d, linear_sampler, vec3<f32>(uv, w_coord), 0.0);
  let trans = mix(1.0, clamp(fr.a, 0.0, 1.0), near_fade);
  return max(rgb_in, vec3<f32>(0.0, 0.0, 0.0)) * trans + max(fr.rgb, vec3<f32>(0.0, 0.0, 0.0)) * near_fade;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= ap.width || gid.y >= ap.height) { return; }
  let coord = vec2<i32>(gid.xy);
  let base = textureLoad(in_hdr, coord, 0);
  let z_lin = textureLoad(linear_depth, coord, 0).x;
  let u = (f32(gid.x) + 0.5) / f32(ap.width);
  let v = (f32(gid.y) + 0.5) / f32(ap.height);

  // Sky / background pixel
  if (z_lin >= ap.cam_cfg.x * 0.995) {
    if ((ap.flags & 1u) == 0u) {
      // Alpha-canvas embed preserves verbatim; opaque explicit scene.background still receives sunlit god rays!
      if ((ap.flags & 16u) != 0u || (ap.flags & 8u) == 0u) {
        textureStore(out_hdr, coord, base);
        return;
      }
      let bg_rgb = apply_froxel_scatter(base.rgb, vec2<f32>(u, v), ap.froxel_cfg.y);
      textureStore(out_hdr, coord, vec4<f32>(bg_rgb, base.a));
      return;
    }
    var ray_v = vec3<f32>(0.0, 0.0, -1.0);
    if ((ap.flags & 2u) == 0u) {
      let ndc_x = u * 2.0 - 1.0;
      let ndc_y = 1.0 - v * 2.0;
      ray_v = normalize(vec3<f32>(
        ndc_x * ap.world_from_view_0.w + ap.world_from_view_2.w,
        ndc_y * ap.world_from_view_1.w + ap.cam_cfg.y,
        -1.0,
      ));
    }
    let rd = normalize(
      ap.world_from_view_0.xyz * ray_v.x +
      ap.world_from_view_1.xyz * ray_v.y +
      ap.world_from_view_2.xyz * ray_v.z
    );
    let sky_uv = hillaire_sky_uv_from_dir(rd);
    var sky_rgb = textureSampleLevel(sky_view_lut, sky_sampler, sky_uv, 0.0).rgb;

    // Crisp analytical limb-darkened solar disk strictly in visible backdrop pass
    // (never doubled in IBL!).
    let sun_dir = normalize(ap.sun_dir.xyz);
    let cos_sun = dot(rd, sun_dir);
    let sun_above = smoothstep(-0.02, 0.04, sun_dir.y);
    let disk_mask = smoothstep(0.99945, 0.99985, cos_sun) * sun_above * (1.0 - clamp(ap.cam_cfg.w, 0.0, 1.0));
    if (disk_mask > 1e-4) {
      let sun_t = textureSampleLevel(trans_lut, linear_sampler, hillaire_trans_uv(max(ap.cam_cfg.z, 0.05), sun_dir.y), 0.0).rgb;
      sky_rgb += sun_t * (18.0 * disk_mask);
    }
    sky_rgb *= max(ap.sun_dir.w, 0.0);
    sky_rgb = apply_froxel_scatter(sky_rgb, vec2<f32>(u, v), ap.froxel_cfg.y);
    textureStore(out_hdr, coord, vec4<f32>(max(sky_rgb, vec3<f32>(0.0)), 1.0));
    return;
  }

  // Opaque geometry pixel: apply 32^3 trilinear aerial perspective + shadow-coupled froxel volumetric fog
  var rgb = max(base.rgb, vec3<f32>(0.0));
  if ((ap.flags & 4u) != 0u) {
    let sc = textureLoad(scale_tex, vec2<i32>(0, 0), 0);
    let max_dist = max(sc.x, 40.0);
    let strength = clamp(sc.y, 0.0, 1.0);
    if (strength > 1e-4) {
      let slice_t = clamp(sqrt(clamp(z_lin / max_dist, 0.0, 1.0)), 0.0, 1.0);
      let aerial = textureSampleLevel(aerial_3d, linear_sampler, vec3<f32>(u, v, slice_t), 0.0);
      rgb = rgb * mix(1.0, clamp(aerial.a, 0.0, 1.0), strength) + max(aerial.rgb, vec3<f32>(0.0)) * strength;
    }
  }
  rgb = apply_froxel_scatter(rgb, vec2<f32>(u, v), z_lin);
  textureStore(out_hdr, coord, vec4<f32>(rgb, base.a));
}
`;

/**
 * Reusable WebGPU owner for Texture-Native Hillaire (EGSR 2020) Multi-Scatter
 * Sky, 256x64 Transmittance LUT, 32x32 Multi-Scatter LUT, 192x108 Sky-View LUT,
 * GPU Hi-Z Depth-Percentile Scale, 32x32x32 Aerial Perspective Volume, and
 * optional (`cinematic` only!) F3D-VQ2.23 Shadow-Coupled Temporally-Reprojected
 * `texture_3d<rgba16float>` Volumetric Froxel Fog ("Auto God Rays").
 */
export async function createGpuHillaireAtmosphere(device, {
  label = 'f3d-hillaire-atmo',
  transformApplyWgsl = null,
  enableFroxelFog = false,
  mobileTier = false,
} = {}) {
  const USAGE_TEX = 4 | 8; // TEXTURE_BINDING | STORAGE_BINDING
  const USAGE_UNI = 64 | 8; // UNIFORM | COPY_DST
  const wantFroxel = enableFroxelFog === true;
  const [froxelW, froxelH, froxelD] = mobileTier ? FROXEL_MOBILE_DIMS : FROXEL_DESKTOP_DIMS;

  const makeCompute = async (name, code) => {
    const module = device.createShaderModule({ label: `${label}/${name}`, code });
    return device.createComputePipelineAsync({
      label: `${label}/${name}`,
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
  };

  const applyCode = typeof transformApplyWgsl === 'function'
    ? transformApplyWgsl(TEX_HILLAIRE_APPLY_WGSL)
    : TEX_HILLAIRE_APPLY_WGSL;
  const usesInlineDepth = applyCode !== TEX_HILLAIRE_APPLY_WGSL;

  const [transPipe, msPipe, skyPipe, depthScalePipe, aerial3dPipe, applyPipe, froxelInjectPipe, froxelIntegratePipe] = await Promise.all([
    makeCompute('transmittance', TEX_HILLAIRE_TRANSMITTANCE_WGSL),
    makeCompute('multiscatter', TEX_HILLAIRE_MULTISCATTER_WGSL),
    makeCompute('sky-view', TEX_HILLAIRE_SKY_VIEW_WGSL),
    makeCompute('aerial-depth-scale', TEX_HILLAIRE_AERIAL_DEPTH_SCALE_WGSL),
    makeCompute('aerial-3d', TEX_HILLAIRE_AERIAL_3D_WGSL),
    makeCompute('atmo-apply', applyCode),
    ...(wantFroxel ? [
      makeCompute('froxel-inject', TEX_FROXEL_INJECT_REPROJECT_WGSL),
      makeCompute('froxel-integrate', TEX_FROXEL_INTEGRATE_WGSL),
    ] : [Promise.resolve(null), Promise.resolve(null)]),
  ]);

  const linearSampler = device.createSampler({
    label: `${label}/linear`,
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
  });
  const skyWrapSampler = device.createSampler({
    label: `${label}/sky-wrap`,
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'clamp-to-edge',
  });
  const shadowCmpSampler = wantFroxel ? device.createSampler({
    label: `${label}/froxel-shadow-cmp`,
    compare: 'less',
    magFilter: 'linear',
    minFilter: 'linear',
  }) : null;

  const transTex = device.createTexture({
    label: `${label}/transmittance-256x64`,
    size: [HILLAIRE_TRANS_WIDTH, HILLAIRE_TRANS_HEIGHT, 1],
    format: 'rgba16float',
    usage: USAGE_TEX,
  });
  const msTex = device.createTexture({
    label: `${label}/multiscatter-32x32`,
    size: [HILLAIRE_MS_SIZE, HILLAIRE_MS_SIZE, 1],
    format: 'rgba16float',
    usage: USAGE_TEX,
  });
  const skyViewTex = device.createTexture({
    label: `${label}/sky-view-192x108`,
    size: [HILLAIRE_SKY_WIDTH, HILLAIRE_SKY_HEIGHT, 1],
    format: 'rgba16float',
    usage: USAGE_TEX,
  });
  const scaleTex = device.createTexture({
    label: `${label}/aerial-scale-1x1`,
    size: [1, 1, 1],
    format: 'rgba16float',
    usage: USAGE_TEX,
  });
  const aerial3dTex = device.createTexture({
    label: `${label}/aerial-32x32x32`,
    dimension: '3d',
    size: [HILLAIRE_AERIAL_SIZE, HILLAIRE_AERIAL_SIZE, HILLAIRE_AERIAL_SIZE],
    format: 'rgba16float',
    usage: USAGE_TEX,
  });

  // Strictly allocate 96x54x48 (or 64x36x32) froxel 3D volumes ONLY when enableFroxelFog===true (cinematic only!).
  // Non-froxel callers (studio/skyBackdrop) allocate a single 8-byte 1x1x1 dummy 3D fallback.
  let froxelScatterA = null, froxelScatterB = null, froxelIntegratedTex = null, froxelDummyDepth = null;
  let froxelScatterViewA = null, froxelScatterViewB = null, froxelIntegratedView = null, froxelDummyDepthView = null;
  let froxelFallback1x1x1 = null, froxelFallbackView = null;
  if (wantFroxel) {
    froxelScatterA = device.createTexture({
      label: `${label}/froxel-scatter-a-${froxelW}x${froxelH}x${froxelD}`,
      dimension: '3d',
      size: [froxelW, froxelH, froxelD],
      format: 'rgba16float',
      usage: USAGE_TEX,
    });
    froxelScatterB = device.createTexture({
      label: `${label}/froxel-scatter-b-${froxelW}x${froxelH}x${froxelD}`,
      dimension: '3d',
      size: [froxelW, froxelH, froxelD],
      format: 'rgba16float',
      usage: USAGE_TEX,
    });
    froxelIntegratedTex = device.createTexture({
      label: `${label}/froxel-integrated-${froxelW}x${froxelH}x${froxelD}`,
      dimension: '3d',
      size: [froxelW, froxelH, froxelD],
      format: 'rgba16float',
      usage: USAGE_TEX,
    });
    froxelDummyDepth = device.createTexture({
      label: `${label}/froxel-dummy-csm3`,
      size: [1, 1, 3],
      format: 'depth32float',
      usage: 4 | 16, // TEXTURE_BINDING | RENDER_ATTACHMENT
    });
    froxelScatterViewA = froxelScatterA.createView({ dimension: '3d' });
    froxelScatterViewB = froxelScatterB.createView({ dimension: '3d' });
    froxelIntegratedView = froxelIntegratedTex.createView({ dimension: '3d' });
    froxelDummyDepthView = froxelDummyDepth.createView({ dimension: '2d-array', arrayLayerCount: 3 });
  } else {
    froxelFallback1x1x1 = device.createTexture({
      label: `${label}/froxel-fallback-1x1x1`,
      dimension: '3d',
      size: [1, 1, 1],
      format: 'rgba16float',
      usage: 4 | 2, // TEXTURE_BINDING | COPY_DST
    });
    device.queue.writeTexture(
      { texture: froxelFallback1x1x1 },
      new Uint16Array([0, 0, 0, 0x3c00]), // (0, 0, 0, 1.0) in float16
      { bytesPerRow: 8, rowsPerImage: 1 },
      [1, 1, 1],
    );
    froxelFallbackView = froxelFallback1x1x1.createView({ dimension: '3d' });
  }

  const transView = transTex.createView();
  const msView = msTex.createView();
  const skyViewView = skyViewTex.createView();
  const scaleView = scaleTex.createView();
  const aerial3dView = aerial3dTex.createView({ dimension: '3d' });
  const activeFroxelApplyView = wantFroxel ? froxelIntegratedView : froxelFallbackView;
  const froxelApplyBg = device.createBindGroup({
    label: `${label}/froxel-apply-bg`,
    layout: applyPipe.getBindGroupLayout(1),
    entries: [{ binding: 0, resource: activeFroxelApplyView }],
  });

  // Queue writes precede all draws in a batch. Each encoded sky and camera
  // therefore needs its own parameters even when the LUT textures are reused.
  const uniforms = createVisualUniformSlots(() => ({
    uSky: device.createBuffer({ label: `${label}/u-sky`, size: 32, usage: USAGE_UNI }),
    uScale: device.createBuffer({ label: `${label}/u-scale`, size: 32, usage: USAGE_UNI }),
    uAerial: device.createBuffer({ label: `${label}/u-aerial`, size: 96, usage: USAGE_UNI }),
    uApply: device.createBuffer({ label: `${label}/u-apply`, size: 112, usage: USAGE_UNI }),
    ...(wantFroxel ? {
      uFroxelInject: device.createBuffer({ label: `${label}/u-froxel-inject`, size: FROXEL_INJECT_UNIFORM_BYTES, usage: USAGE_UNI }),
      uFroxelIntegrate: device.createBuffer({ label: `${label}/u-froxel-integrate`, size: FROXEL_INTEGRATE_UNIFORM_BYTES, usage: USAGE_UNI }),
    } : {}),
  }));

  const transBg = device.createBindGroup({
    layout: transPipe.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: transView }],
  });
  const msBg = device.createBindGroup({
    layout: msPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: transView },
      { binding: 1, resource: linearSampler },
      { binding: 2, resource: msView },
    ],
  });

  // Bake Transmittance (256x64) + Multi-Scattering (32x32) ONCE on init!
  {
    const enc = device.createCommandEncoder({ label: `${label}/init-luts` });
    const p1 = enc.beginComputePass({ label: `${label}/bake-trans` });
    p1.setPipeline(transPipe);
    p1.setBindGroup(0, transBg);
    p1.dispatchWorkgroups(Math.ceil(HILLAIRE_TRANS_WIDTH / 8), Math.ceil(HILLAIRE_TRANS_HEIGHT / 8), 1);
    p1.end();
    const p2 = enc.beginComputePass({ label: `${label}/bake-ms` });
    p2.setPipeline(msPipe);
    p2.setBindGroup(0, msBg);
    p2.dispatchWorkgroups(Math.ceil(HILLAIRE_MS_SIZE / 8), Math.ceil(HILLAIRE_MS_SIZE / 8), 1);
    p2.end();
    if (froxelDummyDepth) {
      for (let layer = 0; layer < 3; layer++) {
        const dp = enc.beginRenderPass({
          label: `${label}/clear-dummy-csm3-${layer}`,
          colorAttachments: [],
          depthStencilAttachment: {
            view: froxelDummyDepth.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1 }),
            depthLoadOp: 'clear',
            depthStoreOp: 'store',
            depthClearValue: 1.0,
          },
        });
        dp.end();
      }
    }
    device.queue.submit([enc.finish()]);
  }

  let disposed = false;
  let lastSkyKey = null;
  let skyViewUpdates = 0;
  let skyViewVersion = 0;
  let aerialDispatches = 0;
  let froxelDispatches = 0;
  let froxelActiveLastFrame = false;
  let froxelFlip = 0;
  let froxelHistoryValid = false;
  let zeroScatterHistory = false;
  let prevFroxelNear = -1;
  let prevFroxelFar = -1;
  let prevFroxelOrtho = null;
  let prevFroxelCamPose = null;
  let lastNocturnalFactor = 0;
  let lastPaintSkyBackdrop = false;
  const froxelVramMb = wantFroxel ? +((froxelW * froxelH * froxelD * 8 * 3) / (1024 * 1024)).toFixed(3) : 0;

  // Persistent multi-slot bind group cache (zero per-frame bind group allocations across ring slots!)
  const atmoBindings = createVisualBindings(device);

  const extractWorldBasis = (cmw) => {
    const norm3 = (x, y, z, fb) => {
      const l = Math.hypot(x, y, z);
      return l > 1e-6 && Number.isFinite(l) ? [x / l, y / l, z / l] : fb;
    };
    if (!cmw || cmw.length < 16) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    return [
      norm3(cmw[0], cmw[1], cmw[2], [1, 0, 0]),
      norm3(cmw[4], cmw[5], cmw[6], [0, 1, 0]),
      norm3(cmw[8], cmw[9], cmw[10], [0, 0, 1]),
    ];
  };

  const computeSkyKey = ({
    sunDirection = [0.35, 0.42, -0.84],
    sunIntensity = 18.0,
    cameraAltitudeKm = 0.2,
    mieAnisotropy = 0.78,
    nocturnalFactor = 0.0,
    twilightFactor = 0.0,
  } = {}) => {
    const sl = Math.hypot(sunDirection[0], sunDirection[1], sunDirection[2]) || 1.0;
    const sx = sunDirection[0] / sl, sy = sunDirection[1] / sl, sz = sunDirection[2] / sl;
    const key = `${Math.round(sx * 1e4)}:${Math.round(sy * 1e4)}:${Math.round(sz * 1e4)}:${Math.round(sunIntensity * 1e2)}:${Math.round(cameraAltitudeKm * 1e3)}:${Math.round(mieAnisotropy * 1e3)}:${Math.round(nocturnalFactor * 1e3)}:${Math.round(twilightFactor * 1e3)}`;
    return { key, sx, sy, sz, sunIntensity, cameraAltitudeKm, mieAnisotropy, nocturnalFactor, twilightFactor };
  };

  function encodeSkyViewIfDirty(commandEncoder, params = {}, existingSlot = null) {
    if (disposed) throw new Error('F3D_HILLAIRE_ATMO_DISPOSED');
    const info = computeSkyKey(params);
    if (info.key === lastSkyKey) return 0;
    const { uSky } = existingSlot ?? uniforms.next(commandEncoder);
    device.queue.writeBuffer(uSky, 0, new Float32Array([
      info.sx, info.sy, info.sz, info.sunIntensity,
      info.cameraAltitudeKm, info.mieAnisotropy, info.nocturnalFactor, info.twilightFactor,
    ]));
    const p = commandEncoder.beginComputePass({ label: `${label}/sky-view` });
    p.setPipeline(skyPipe);
    p.setBindGroup(0, atmoBindings.group(skyPipe, [uSky, transView, msView, linearSampler, skyViewView]));
    p.dispatchWorkgroups(Math.ceil(HILLAIRE_SKY_WIDTH / 8), Math.ceil(HILLAIRE_SKY_HEIGHT / 8), 1);
    p.end();
    lastSkyKey = info.key;
    skyViewUpdates++;
    skyViewVersion++;
    return 1;
  }

  return Object.freeze({
    get disposed() { return disposed; },
    get skyViewTexture() { return skyViewTex; },
    get skyViewView() { return skyViewView; },
    get skyViewVersion() { return skyViewVersion; },
    get aerialTexture() { return aerial3dTex; },
    get aerialView() { return aerial3dView; },
    get aerialScaleView() { return scaleView; },
    get aerialSampler() { return linearSampler; },
    get froxelAllocated() { return wantFroxel; },
    get froxelView() { return activeFroxelApplyView; },
    peekSkyViewVersion(params = {}) {
      if (disposed) return skyViewVersion;
      return computeSkyKey(params).key === lastSkyKey ? skyViewVersion : skyViewVersion + 1;
    },
    encodeSkyViewIfDirty(commandEncoder, params = {}) {
      return encodeSkyViewIfDirty(commandEncoder, params, null);
    },
    get diagnostics() {
      return Object.freeze({
        transBaked: true,
        msBaked: true,
        skyViewUpdates,
        skyViewVersion,
        aerialDispatches,
        froxelAllocated: wantFroxel,
        froxelDims: wantFroxel ? [froxelW, froxelH, froxelD] : [0, 0, 0],
        froxelVramMb,
        froxelDispatches,
        froxelActiveLastFrame,
        lastNocturnalFactor,
        lastPaintSkyBackdrop,
        calibration: 'heuristic-non-photometric',
      });
    },
    /**
     * Records Hillaire sky-view (dirty-only!), Hi-Z depth-percentile aerial scale,
     * 32^3 aerial perspective volume, optional F3D-VQ2.23 shadow-coupled volumetric
     * froxel fog (`cinematic` only!), and pre-transparent sky/aerial/froxel apply into
     * `commandEncoder` (zero extra queue submits!).
     */
    encodePreComposite(commandEncoder, {
      inHdrView,
      outHdrView,
      foldedClamp = false,
      depthView,
      depthUniformBuffer = null,
      hizDepthView = null,
      hizDepthWidth = null,
      hizDepthHeight = null,
      depthWidth,
      depthHeight,
      width,
      height,
      sunDirection = [0.35, 0.42, -0.84],
      sunIntensity = 18.0,
      cameraAltitudeKm = 0.2,
      mieAnisotropy = 0.78,
      nocturnalFactor = 0.0,
      twilightFactor = 0.0,
      paintSkyBackdrop = false,
      skyBackdropGain = 1.0,
      applyAerial = true,
      applyFroxelFog = false,
      isCompositedAlpha = false,
      forceAerialStrength = -1.0,
      forceFroxelDensity = -1.0,
      froxelHeightFalloff = 0.14,
      csm3Shadow = null,
      prevClipFromCurView = null,
      resetHistory = false,
      frameIndex = 0,
      kmPerMeter = 0.08,
      tanHalfFovX = 1.0,
      tanHalfFovY = 1.0,
      projOffsetX = 0.0,
      projOffsetY = 0.0,
      orthographic = false,
      near = 0.1,
      far = 200.0,
      cameraMatrixWorld = null,
    }) {
      if (disposed) throw new Error('F3D_HILLAIRE_ATMO_DISPOSED');
      const slot = uniforms.next(commandEncoder);
      const {uScale, uAerial, uApply, uFroxelInject, uFroxelIntegrate} = slot;
      const sl = Math.hypot(sunDirection[0], sunDirection[1], sunDirection[2]) || 1.0;
      const sx = sunDirection[0] / sl, sy = sunDirection[1] / sl, sz = sunDirection[2] / sl;
      const [w0, w1, w2] = extractWorldBasis(cameraMatrixWorld);
      const camX = cameraMatrixWorld && cameraMatrixWorld.length >= 16 && Number.isFinite(cameraMatrixWorld[12]) ? cameraMatrixWorld[12] : 0;
      const camY = cameraMatrixWorld && cameraMatrixWorld.length >= 16 && Number.isFinite(cameraMatrixWorld[13]) ? cameraMatrixWorld[13] : 0;
      const camZ = cameraMatrixWorld && cameraMatrixWorld.length >= 16 && Number.isFinite(cameraMatrixWorld[14]) ? cameraMatrixWorld[14] : 0;
      let passes = 0;

      // 1. Update 192x108 Sky-View LUT ONLY when sun/altitude/mie/nocturnal/intensity changed!
      passes += encodeSkyViewIfDirty(commandEncoder, {
        sunDirection, sunIntensity, cameraAltitudeKm, mieAnisotropy, nocturnalFactor, twilightFactor,
      }, slot);

      const hasCsm3 = Boolean(
        wantFroxel &&
        applyFroxelFog &&
        csm3Shadow?.view &&
        csm3Shadow?.cascades?.length >= 3,
      );
      const froxelNear = Math.max(near, 0.25);
      const froxelFar = Math.max(froxelNear + 4.0, Math.min(far, 120.0));

      // Only the private MRT compositor can absorb the clamp. The scatter
      // shader returns exact zero before its history read for every voxel.
      // That is a valid black history for the next reprojection, not a cut.
      if (foldedClamp && !paintSkyBackdrop && !applyAerial &&
          (!hasCsm3 || (forceFroxelDensity < 0 && far > 0 && far <= 4.5))) {
        zeroScatterHistory = froxelHistoryValid = hasCsm3;
        prevFroxelNear = froxelNear;
        prevFroxelFar = froxelFar;
        prevFroxelOrtho = hasCsm3 ? orthographic : null;
        prevFroxelCamPose = hasCsm3 ? {camX, camY, camZ, fwd: [-w2[0], -w2[1], -w2[2]]} : null;
        lastNocturnalFactor = nocturnalFactor;
        lastPaintSkyBackdrop = false;
        froxelActiveLastFrame = false;
        return {passesDispatched: passes, clampOnly: hasCsm3};
      }

      // 2. GPU Hi-Z depth-percentile aerial & froxel scale (1 workgroup!)
      const scaleDepthView = hizDepthView ?? depthView;
      const scaleDepthW = hizDepthWidth ?? depthWidth;
      const scaleDepthH = hizDepthHeight ?? depthHeight;
      const scaleBuf = new ArrayBuffer(32);
      const scaleU = new Uint32Array(scaleBuf), scaleF = new Float32Array(scaleBuf);
      scaleU[0] = scaleDepthW >>> 0;
      scaleU[1] = scaleDepthH >>> 0;
      scaleU[2] = (applyAerial || hasCsm3) ? 1 : 0;
      scaleU[3] = 0;
      scaleF[4] = far;
      scaleF[5] = forceAerialStrength;
      scaleF[6] = 0; scaleF[7] = 0;
      device.queue.writeBuffer(uScale, 0, scaleBuf);
      const depthBg = atmoBindings.group(depthScalePipe, [uScale, scaleDepthView, scaleView]);
      {
        const p = commandEncoder.beginComputePass({ label: `${label}/aerial-scale` });
        p.setPipeline(depthScalePipe);
        p.setBindGroup(0, depthBg);
        p.dispatchWorkgroups(1, 1, 1);
        p.end();
        passes += 1;
      }

      // 3. 32x32x32 Aerial Perspective Volume (exact FOV/ortho rays!)
      if (applyAerial) {
        device.queue.writeBuffer(uAerial, 0, new Float32Array([
          w0[0], w0[1], w0[2], tanHalfFovX,
          w1[0], w1[1], w1[2], tanHalfFovY,
          w2[0], w2[1], w2[2], projOffsetX,
          sx, sy, sz, sunIntensity,
          cameraAltitudeKm, mieAnisotropy, nocturnalFactor, projOffsetY,
          orthographic ? 1.0 : 0.0, kmPerMeter, near, far,
        ]));
        const p = commandEncoder.beginComputePass({ label: `${label}/aerial-3d` });
        p.setPipeline(aerial3dPipe);
        p.setBindGroup(0, atmoBindings.group(aerial3dPipe, [uAerial, transView, msView, scaleView, linearSampler, aerial3dView]));
        p.dispatchWorkgroups(Math.ceil(HILLAIRE_AERIAL_SIZE / 8), Math.ceil(HILLAIRE_AERIAL_SIZE / 8), 1);
        p.end();
        aerialDispatches++;
        passes += 1;
      }

      // 3B. F3D-VQ2.23 Shadow-Coupled Temporally-Reprojected texture_3d Volumetric Froxel Fog (cinematic only!)
      let froxelActive = false;
      if (hasCsm3 && froxelInjectPipe && froxelIntegratePipe) {
        const froxelReset = Boolean(
          resetHistory ||
          !froxelHistoryValid ||
          prevFroxelOrtho !== orthographic ||
          Math.abs(prevFroxelNear - froxelNear) > 1e-4 ||
          Math.abs(prevFroxelFar - froxelFar) > 1e-3,
        );
        const readScatterView = froxelFlip === 0 ? froxelScatterViewA : froxelScatterViewB;
        const writeScatterView = froxelFlip === 0 ? froxelScatterViewB : froxelScatterViewA;
        const hasPrevMat = Boolean(prevClipFromCurView && prevClipFromCurView.length >= 16);
        const fSunDir = csm3Shadow.sunDirection ?? [sx, sy, sz];
        const fsl = Math.hypot(fSunDir[0], fSunDir[1], fSunDir[2]) || 1.0;
        const fSunCol = csm3Shadow.sunColor ?? [1.0, 0.94, 0.84];
        const injAb = new ArrayBuffer(FROXEL_INJECT_UNIFORM_BYTES);
        const injU = new Uint32Array(injAb);
        const injF = new Float32Array(injAb);
        injU[0] = froxelW >>> 0;
        injU[1] = froxelH >>> 0;
        injU[2] = froxelD >>> 0;
        injU[3] =
          (orthographic ? 1 : 0) |
          (froxelReset ? 2 : 0) |
          (hasPrevMat ? 4 : 0) |
          8 | // hasCsm3
          (forceFroxelDensity >= 0 ? 16 : 0) |
          (zeroScatterHistory && !froxelReset ? 32 : 0);
        injF.set([
          camX, camY, camZ, froxelNear,
          tanHalfFovX, tanHalfFovY, projOffsetX, projOffsetY,
          froxelFar, forceFroxelDensity, froxelHeightFalloff, frameIndex >>> 0,
          fSunDir[0] / fsl, fSunDir[1] / fsl, fSunDir[2] / fsl, 0.72, // gForward
          fSunCol[0], fSunCol[1], fSunCol[2], 0.14, // temporalAlpha (86% retention)
          csm3Shadow.splits?.[0] ?? 16, csm3Shadow.splits?.[1] ?? 48, csm3Shadow.splits?.[2] ?? 120, csm3Shadow.bias ?? 0.002,
          w0[0], w0[1], w0[2], -0.25, // gBack
          w1[0], w1[1], w1[2], 0.80,  // forwardWeight
          w2[0], w2[1], w2[2], nocturnalFactor,
        ], 4);
        injF.set(csm3Shadow.cascades[0], 40);
        injF.set(csm3Shadow.cascades[1], 56);
        injF.set(csm3Shadow.cascades[2], 72);
        if (hasPrevMat) {
          injF.set(prevClipFromCurView, 88);
          if (orthographic && prevFroxelCamPose) {
            // Patch row 3 so p_clip.w carries exact linear prev_z = dot(world - prevCamPos, prevFwd),
            // independent of ortho WebGL/WebGPU NDC range or camera.far vs froxelFar!
            const pf = prevFroxelCamPose.fwd;
            const dx = camX - prevFroxelCamPose.camX;
            const dy = camY - prevFroxelCamPose.camY;
            const dz = camZ - prevFroxelCamPose.camZ;
            injF[88 + 3] = w0[0] * pf[0] + w0[1] * pf[1] + w0[2] * pf[2];
            injF[88 + 7] = w1[0] * pf[0] + w1[1] * pf[1] + w1[2] * pf[2];
            injF[88 + 11] = w2[0] * pf[0] + w2[1] * pf[1] + w2[2] * pf[2];
            injF[88 + 15] = dx * pf[0] + dy * pf[1] + dz * pf[2];
          }
        } else {
          injF.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 88);
        }
        device.queue.writeBuffer(uFroxelInject, 0, injAb);

        const pInj = commandEncoder.beginComputePass({ label: `${label}/froxel-inject` });
        pInj.setPipeline(froxelInjectPipe);
        pInj.setBindGroup(0, atmoBindings.group(froxelInjectPipe, [
          uFroxelInject,
          csm3Shadow.view ?? froxelDummyDepthView,
          shadowCmpSampler,
          readScatterView,
          linearSampler,
          scaleView,
          writeScatterView,
        ]));
        pInj.dispatchWorkgroups(Math.ceil(froxelW / 8), Math.ceil(froxelH / 4), Math.ceil(froxelD / 4));
        pInj.end();

        const intAb = new ArrayBuffer(FROXEL_INTEGRATE_UNIFORM_BYTES);
        const intU = new Uint32Array(intAb);
        const intF = new Float32Array(intAb);
        intU[0] = froxelW >>> 0;
        intU[1] = froxelH >>> 0;
        intU[2] = froxelD >>> 0;
        intU[3] = orthographic ? 1 : 0;
        intF[4] = froxelNear;
        intF[5] = froxelFar;
        intF[6] = tanHalfFovX;
        intF[7] = tanHalfFovY;
        intF[8] = projOffsetX;
        intF[9] = projOffsetY;
        intF[10] = 0;
        intF[11] = 0;
        device.queue.writeBuffer(uFroxelIntegrate, 0, intAb);

        const pInt = commandEncoder.beginComputePass({ label: `${label}/froxel-integrate` });
        pInt.setPipeline(froxelIntegratePipe);
        pInt.setBindGroup(0, atmoBindings.group(froxelIntegratePipe, [
          uFroxelIntegrate,
          writeScatterView,
          froxelIntegratedView,
        ]));
        pInt.dispatchWorkgroups(Math.ceil(froxelW / 8), Math.ceil(froxelH / 8), 1);
        pInt.end();

        froxelFlip ^= 1;
        froxelHistoryValid = true;
        prevFroxelNear = froxelNear;
        prevFroxelFar = froxelFar;
        prevFroxelOrtho = orthographic;
        prevFroxelCamPose = { camX, camY, camZ, fwd: [-w2[0], -w2[1], -w2[2]] };
        froxelDispatches++;
        froxelActive = true;
        passes += 2;
      } else {
        froxelHistoryValid = false;
        prevFroxelOrtho = null;
        prevFroxelCamPose = null;
      }
      zeroScatterHistory = false;
      froxelActiveLastFrame = froxelActive;

      // 4. Apply sky backdrop (+ analytical solar disk), 32^3 aerial perspective & froxel god rays
      const applyBuf = new ArrayBuffer(112);
      const applyU = new Uint32Array(applyBuf), applyF = new Float32Array(applyBuf);
      applyU[0] = width >>> 0;
      applyU[1] = height >>> 0;
      applyU[2] =
        (paintSkyBackdrop ? 1 : 0) |
        (orthographic ? 2 : 0) |
        (applyAerial ? 4 : 0) |
        (froxelActive ? 8 : 0) |
        (isCompositedAlpha ? 16 : 0);
      applyU[3] = 0;
      applyF.set([
        w0[0], w0[1], w0[2], tanHalfFovX,
        w1[0], w1[1], w1[2], tanHalfFovY,
        w2[0], w2[1], w2[2], projOffsetX,
        sx, sy, sz, skyBackdropGain,
        far, projOffsetY, cameraAltitudeKm, nocturnalFactor,
        froxelNear, froxelFar, froxelD, 0.0,
      ], 4);
      device.queue.writeBuffer(uApply, 0, applyBuf);

      if (usesInlineDepth && (slot.depth?.view !== depthView || slot.depth?.params !== depthUniformBuffer))
        slot.depth = new VisualDepth(depthView, depthUniformBuffer);
      const applyEntries = [
        uApply, inHdrView, usesInlineDepth ? slot.depth : depthView, skyViewView, transView,
        aerial3dView, scaleView, linearSampler, outHdrView, skyWrapSampler,
      ];
      const applyBg = atmoBindings.group(applyPipe, applyEntries);
      {
        const p = commandEncoder.beginComputePass({ label: `${label}/atmo-apply` });
        p.setPipeline(applyPipe);
        p.setBindGroup(0, applyBg);
        p.setBindGroup(1, froxelApplyBg);
        p.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
        p.end();
        passes += 1;
      }

      lastNocturnalFactor = nocturnalFactor;
      lastPaintSkyBackdrop = Boolean(paintSkyBackdrop);
      return {
        passesDispatched: passes,
        skyViewVersion,
        aerialView: aerial3dView,
        aerialScaleView: scaleView,
        aerialSampler: linearSampler,
        froxelView: activeFroxelApplyView,
        froxelActive,
        froxelNear,
        froxelFar,
        froxelGridD: froxelD,
      };
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      atmoBindings.clear();
      transTex.destroy();
      msTex.destroy();
      skyViewTex.destroy();
      scaleTex.destroy();
      aerial3dTex.destroy();
      froxelScatterA?.destroy();
      froxelScatterB?.destroy();
      froxelIntegratedTex?.destroy();
      froxelDummyDepth?.destroy();
      froxelFallback1x1x1?.destroy();
      for (const s of uniforms.slots) {
        s.uSky.destroy();
        s.uScale.destroy();
        s.uAerial.destroy();
        s.uApply.destroy();
        s.uFroxelInject?.destroy();
        s.uFroxelIntegrate?.destroy();
      }
    },
  });
}
