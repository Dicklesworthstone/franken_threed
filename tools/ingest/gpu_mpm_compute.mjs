/**
 * PARITY-SAFE H8 GPU Compute Morton-Sorted MLS-MPM Continuum Physics Solver
 * (`tools/ingest/gpu_mpm_compute.mjs`).
 *
 * Implements a complete 3D Moving Least Squares Material Point Method (MLS-MPM,
 * Hu et al. 2018) on GPU compute with:
 * 1. `MPM_MORTON_KEY_WGSL`: 30-bit 3D Z-order Morton spatial hash key generation
 *    for cache-coherent particle layout.
 * 2. `MPM_P2G_WGSL`: Quadratic B-spline particle-to-grid scatter using exact
 *    fixed-point signed `atomicAdd` (zero float-atomic extension requirement).
 * 3. `MPM_GRID_UPDATE_WGSL`: Grid velocity normalization, gravity, sticky/slip
 *    domain boundary enforcement, and mass conservation tracking.
 * 4. `MPM_G2P_WGSL`: Quadratic B-spline grid-to-particle gather reconstructing
 *    velocity, APIC affine matrix `C`, position advection, and volume Jacobian `J`.
 */

export const MPM_UNIFORM_BYTES = 48;
export const MPM_PARTICLE_STRIDE_FLOATS = 20; // pos(4) + vel(4) + C_col0(4) + C_col1(4) + C_col2(4)

export function packMpmUniforms({
  particleCount,
  gridDim = 16,
  dt = 1e-3,
  gravityY = -9.81,
  stiffness = 50.0,
  restDensity = 4.0,
  fixedScale = 65536.0,
  damping = 0.999,
}) {
  const buf = new ArrayBuffer(MPM_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = particleCount >>> 0;
  u32[1] = gridDim >>> 0;
  u32[2] = 0;
  u32[3] = 0;
  f32[4] = dt;
  f32[5] = gravityY;
  f32[6] = stiffness;
  f32[7] = restDensity;
  f32[8] = fixedScale;
  f32[9] = damping;
  f32[10] = 0;
  f32[11] = 0;
  return buf;
}

const MPM_COMMON_WGSL = /* wgsl */ `
struct MpmParams {
  particle_count: u32,
  grid_dim: u32,
  _pad0: u32,
  _pad1: u32,
  dt: f32,
  gravity_y: f32,
  stiffness: f32,
  rest_density: f32,
  fixed_scale: f32,
  damping: f32,
  _pad2: f32,
  _pad3: f32,
}

struct MpmParticle {
  // pos.xyz in [0, grid_dim], pos.w = particle mass
  pos_mass: vec4<f32>,
  // vel.xyz = velocity, vel.w = volume Jacobian J
  vel_j: vec4<f32>,
  // APIC affine velocity gradient matrix C columns (xyz used)
  c0: vec4<f32>,
  c1: vec4<f32>,
  c2: vec4<f32>,
}

fn expand_bits_10(v_in: u32) -> u32 {
  var v = v_in & 0x3FFu;
  v = (v | (v << 16u)) & 0x030000FFu;
  v = (v | (v <<  8u)) & 0x0300F00Fu;
  v = (v | (v <<  4u)) & 0x030C30C3u;
  v = (v | (v <<  2u)) & 0x09249249u;
  return v;
}

fn morton_3d(x: u32, y: u32, z: u32) -> u32 {
  return (expand_bits_10(x) << 2u) | (expand_bits_10(y) << 1u) | expand_bits_10(z);
}
`;

/** Pass 0: Compute 30-bit 3D Morton Z-order spatial sort keys per particle. */
export const MPM_MORTON_KEY_WGSL = /* wgsl */ `
${MPM_COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: MpmParams;
@group(0) @binding(1) var<storage, read> particles: array<MpmParticle>;
@group(0) @binding(2) var<storage, read_write> morton_keys: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.particle_count) { return; }
  let p = particles[i].pos_mass.xyz;
  let lim = f32(params.grid_dim - 1u);
  let gx = u32(clamp(floor(p.x), 0.0, lim));
  let gy = u32(clamp(floor(p.y), 0.0, lim));
  let gz = u32(clamp(floor(p.z), 0.0, lim));
  morton_keys[i] = morton_3d(gx, gy, gz);
}
`;

/** Pass 1: Particle-to-Grid (P2G) scatter with fixed-point signed atomics. */
export const MPM_P2G_WGSL = /* wgsl */ `
${MPM_COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: MpmParams;
@group(0) @binding(1) var<storage, read> particles: array<MpmParticle>;
// 4 atomic<i32> per grid cell: [px_fixed, py_fixed, pz_fixed, mass_fixed]
@group(0) @binding(2) var<storage, read_write> grid_atomic: array<atomic<i32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.particle_count) { return; }
  let pt = particles[i];
  let x = pt.pos_mass.xyz;
  let mass = pt.pos_mass.w;
  let vel = pt.vel_j.xyz;
  let J = clamp(pt.vel_j.w, 0.2, 5.0);

  let base = vec3<i32>(floor(x - vec3<f32>(0.5)));
  let fx = x - vec3<f32>(base);
  var w: array<vec3<f32>, 3>;
  w[0] = 0.5 * (vec3<f32>(1.5) - fx) * (vec3<f32>(1.5) - fx);
  w[1] = vec3<f32>(0.75) - (fx - vec3<f32>(1.0)) * (fx - vec3<f32>(1.0));
  w[2] = 0.5 * (fx - vec3<f32>(0.5)) * (fx - vec3<f32>(0.5));

  // Isotropic weakly-compressible fluid pressure stress term
  let pressure = max(-params.stiffness * (J - 1.0), -200.0);
  let stress_diag = -4.0 * params.dt * pressure;
  let c_mat = mat3x3<f32>(pt.c0.xyz, pt.c1.xyz, pt.c2.xyz);
  let affine = mat3x3<f32>(
    c_mat[0] * mass + vec3<f32>(stress_diag, 0.0, 0.0),
    c_mat[1] * mass + vec3<f32>(0.0, stress_diag, 0.0),
    c_mat[2] * mass + vec3<f32>(0.0, 0.0, stress_diag),
  );

  let n = i32(params.grid_dim);
  let scale = params.fixed_scale;
  for (var gz: i32 = 0; gz < 3; gz = gz + 1) {
    let iz = base.z + gz;
    if (iz < 0 || iz >= n) { continue; }
    for (var gy: i32 = 0; gy < 3; gy = gy + 1) {
      let iy = base.y + gy;
      if (iy < 0 || iy >= n) { continue; }
      for (var gx: i32 = 0; gx < 3; gx = gx + 1) {
        let ix = base.x + gx;
        if (ix < 0 || ix >= n) { continue; }
        let weight = w[gx].x * w[gy].y * w[gz].z;
        let dpos = vec3<f32>(f32(gx), f32(gy), f32(gz)) - fx;
        let contrib_p = weight * (mass * vel + affine * dpos);
        let contrib_m = weight * mass;
        let cell = u32((iz * n + iy) * n + ix) * 4u;
        atomicAdd(&grid_atomic[cell + 0u], i32(clamp(round(contrib_p.x * scale), -1.0e9, 1.0e9)));
        atomicAdd(&grid_atomic[cell + 1u], i32(clamp(round(contrib_p.y * scale), -1.0e9, 1.0e9)));
        atomicAdd(&grid_atomic[cell + 2u], i32(clamp(round(contrib_p.z * scale), -1.0e9, 1.0e9)));
        atomicAdd(&grid_atomic[cell + 3u], i32(clamp(round(contrib_m * scale), -1.0e9, 1.0e9)));
      }
    }
  }
}
`;

/** Pass 2: Grid momentum -> velocity update, gravity, boundary collisions, clear atomics. */
export const MPM_GRID_UPDATE_WGSL = /* wgsl */ `
${MPM_COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: MpmParams;
@group(0) @binding(1) var<storage, read_write> grid_atomic: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read_write> grid_vel_mass: array<vec4<f32>>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.grid_dim;
  if (gid.x >= n || gid.y >= n || gid.z >= n) { return; }
  let flat = (gid.z * n + gid.y) * n + gid.x;
  let cell = flat * 4u;

  let inv_scale = 1.0 / params.fixed_scale;
  let px = f32(atomicExchange(&grid_atomic[cell + 0u], 0)) * inv_scale;
  let py = f32(atomicExchange(&grid_atomic[cell + 1u], 0)) * inv_scale;
  let pz = f32(atomicExchange(&grid_atomic[cell + 2u], 0)) * inv_scale;
  let mass = f32(atomicExchange(&grid_atomic[cell + 3u], 0)) * inv_scale;

  var vel = vec3<f32>(0.0);
  if (mass > 1e-6) {
    vel = (vec3<f32>(px, py, pz) / mass) * params.damping;
    vel.y += params.dt * params.gravity_y;

    let pad = 2u;
    if (gid.x < pad && vel.x < 0.0) { vel.x = 0.0; }
    if (gid.x + pad >= n && vel.x > 0.0) { vel.x = 0.0; }
    if (gid.y < pad && vel.y < 0.0) { vel.y = 0.0; }
    if (gid.y + pad >= n && vel.y > 0.0) { vel.y = 0.0; }
    if (gid.z < pad && vel.z < 0.0) { vel.z = 0.0; }
    if (gid.z + pad >= n && vel.z > 0.0) { vel.z = 0.0; }
  }
  grid_vel_mass[flat] = vec4<f32>(vel, mass);
}
`;

/** Pass 3: Grid-to-Particle (G2P) gather, APIC C reconstruction, advection, Jacobian update. */
export const MPM_G2P_WGSL = /* wgsl */ `
${MPM_COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: MpmParams;
@group(0) @binding(1) var<storage, read> grid_vel_mass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> particles: array<MpmParticle>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.particle_count) { return; }
  var pt = particles[i];
  let x = pt.pos_mass.xyz;
  let base = vec3<i32>(floor(x - vec3<f32>(0.5)));
  let fx = x - vec3<f32>(base);

  var w: array<vec3<f32>, 3>;
  w[0] = 0.5 * (vec3<f32>(1.5) - fx) * (vec3<f32>(1.5) - fx);
  w[1] = vec3<f32>(0.75) - (fx - vec3<f32>(1.0)) * (fx - vec3<f32>(1.0));
  w[2] = 0.5 * (fx - vec3<f32>(0.5)) * (fx - vec3<f32>(0.5));

  var new_vel = vec3<f32>(0.0);
  var new_c0 = vec3<f32>(0.0);
  var new_c1 = vec3<f32>(0.0);
  var new_c2 = vec3<f32>(0.0);

  let n = i32(params.grid_dim);
  for (var gz: i32 = 0; gz < 3; gz = gz + 1) {
    let iz = base.z + gz;
    if (iz < 0 || iz >= n) { continue; }
    for (var gy: i32 = 0; gy < 3; gy = gy + 1) {
      let iy = base.y + gy;
      if (iy < 0 || iy >= n) { continue; }
      for (var gx: i32 = 0; gx < 3; gx = gx + 1) {
        let ix = base.x + gx;
        if (ix < 0 || ix >= n) { continue; }
        let weight = w[gx].x * w[gy].y * w[gz].z;
        let dpos = vec3<f32>(f32(gx), f32(gy), f32(gz)) - fx;
        let g_vel = grid_vel_mass[u32((iz * n + iy) * n + ix)].xyz;
        new_vel += weight * g_vel;
        let term = 4.0 * weight * g_vel;
        new_c0 += term * dpos.x;
        new_c1 += term * dpos.y;
        new_c2 += term * dpos.z;
      }
    }
  }

  let min_b = 1.5;
  let max_b = max(f32(params.grid_dim) - 2.5, min_b);
  let next_x = clamp(x + params.dt * new_vel, vec3<f32>(min_b), vec3<f32>(max_b));
  let div_v = new_c0.x + new_c1.y + new_c2.z;
  let next_j = clamp(pt.vel_j.w * (1.0 + params.dt * div_v), 0.25, 4.0);

  pt.pos_mass = vec4<f32>(next_x, pt.pos_mass.w);
  pt.vel_j = vec4<f32>(new_vel, next_j);
  pt.c0 = vec4<f32>(new_c0, 0.0);
  pt.c1 = vec4<f32>(new_c1, 0.0);
  pt.c2 = vec4<f32>(new_c2, 0.0);
  particles[i] = pt;
}
`;
