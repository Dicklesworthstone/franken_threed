/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) Compute
 * Hillaire (EGSR 2020) Physically-Based Sky Atmosphere LUTs (Rayleigh + Mie +
 * Ozone Transmittance LUT & Sky-View LUT) + 3D Froxel Volumetric Fog.
 *
 * Strictly gated behind opt-in visual presets; NEVER active in default `parity`
 * mode (AGENTS.md Four Promises & Honesty Rules).
 */

export const ATMOSPHERE_VISUAL_PRESET_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  presets: Object.freeze(['studio', 'cinematic']),
});

export const ATMOSPHERE_UNIFORM_BYTES = 64;
export const FROXEL_UNIFORM_BYTES = 80;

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
  let ray_dir = normalize(vec3<f32>(ndc_x, ndc_y, -1.0));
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
