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

export const COMPUTE_PMREM_UNIFORM_BYTES = 32;
export const PROCEDURAL_IBL_MODES = Object.freeze(['studio-softbox', 'sky-dome']);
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
 * Synthesizes and caches a GPU-resident `f3d-animation-environment-v1` PMREM IBL
 * environment (diffuse irradiance cube + GGX prefiltered specular cube + DFG LUT)
 * from a procedural studio softbox room or Rayleigh/Mie sky dome.
 * Strictly opt-in under `studio`/`cinematic` when `scene.environment == null`.
 */
export async function createGpuProceduralIblEnvironment(device, {
  mode = 'studio-softbox',
  width = 256,
  height = 128,
  size = 64,
  diffuseSize = 16,
  lutSize = 64,
  samples = 128,
  sunDirection = [0.42, 0.58, 0.70],
  exposure = 1.0,
  signal,
} = {}) {
  if (!PROCEDURAL_IBL_MODES.includes(mode)) {
    throw new RangeError(`Unknown procedural IBL mode "${mode}"`);
  }
  const uniformBytes = packProceduralIblUniforms({mode, width, height, sunDirection, exposure});
  const uniformBuffer = device.createBuffer({
    label: `f3d-proc-ibl-u-${mode}`,
    size: PROCEDURAL_IBL_UNIFORM_BYTES,
    usage: 64 | 8, // UNIFORM | COPY_DST
  });
  const panoTex = device.createTexture({
    label: `f3d-proc-ibl-pano-${mode}`,
    size: [width, height, 1],
    dimension: '2d',
    mipLevelCount: 1,
    sampleCount: 1,
    format: 'rgba16float',
    usage: 16 | 4, // RENDER_ATTACHMENT | TEXTURE_BINDING
  });
  let envMap = null;
  let disposed = false;
  try {
    device.queue.writeBuffer(uniformBuffer, 0, uniformBytes);
    const shaderModule = device.createShaderModule({
      label: `f3d-proc-ibl-shader-${mode}`,
      code: PROCEDURAL_IBL_PANORAMA_WGSL,
    });
    const bgl = device.createBindGroupLayout({
      entries: [{binding: 0, visibility: 2, buffer: {type: 'uniform'}}],
    });
    const pipeline = await device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({bindGroupLayouts: [bgl]}),
      vertex: {module: shaderModule, entryPoint: 'vs_main'},
      fragment: {module: shaderModule, entryPoint: 'fs_main', targets: [{format: 'rgba16float'}]},
      primitive: {topology: 'triangle-list'},
    });
    const bg = device.createBindGroup({
      layout: bgl,
      entries: [{binding: 0, resource: {buffer: uniformBuffer}}],
    });
    const enc = device.createCommandEncoder({label: `f3d-proc-ibl-enc-${mode}`});
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: panoTex.createView(),
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: {r: 0, g: 0, b: 0, a: 1},
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
    device.queue.submit([enc.finish()]);
    envMap = await createGpuAnimationEnvironment(device, panoTex, {
      size,
      diffuseSize,
      lutSize,
      samples,
      signal,
    });
  } finally {
    uniformBuffer.destroy?.();
    panoTex.destroy?.();
  }
  const owner = Object.freeze({
    isProceduralIbl: true,
    mode,
    get allocatedBytes() { return envMap?.textureBytes ?? 0; },
    get failed() { return !!envMap?.failed; },
    get disposed() { return disposed || !!envMap?.disposed; },
    sample(borrowedDevice) { return envMap.sample(borrowedDevice); },
    async whenIdle() { await envMap.whenIdle(); return owner; },
    dispose() {
      if (!disposed) {
        disposed = true;
        envMap?.dispose?.();
      }
    },
  });
  return owner;
}
