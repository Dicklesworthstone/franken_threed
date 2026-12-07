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

export const COMPUTE_PMREM_UNIFORM_BYTES = 32;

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
  let fx = u * fsize - 0.5;
  let fy = v * fsize - 0.5;
  let x0 = clamp(i32(floor(fx)), 0, i32(size) - 1);
  let y0 = clamp(i32(floor(fy)), 0, i32(size) - 1);
  let x1 = min(x0 + 1, i32(size) - 1);
  let y1 = min(y0 + 1, i32(size) - 1);
  let tx = fract(max(fx, 0.0));
  let ty = fract(max(fy, 0.0));
  let face_off = face * size * size;
  let c00 = src_cube[face_off + u32(y0) * size + u32(x0)].rgb;
  let c10 = src_cube[face_off + u32(y0) * size + u32(x1)].rgb;
  let c01 = src_cube[face_off + u32(y1) * size + u32(x0)].rgb;
  let c11 = src_cube[face_off + u32(y1) * size + u32(x1)].rgb;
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
