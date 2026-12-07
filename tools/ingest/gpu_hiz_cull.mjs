/**
 * PARITY-SAFE GPU-Driven Compute Pipeline:
 * 1. Single-Pass Downsampler (SPD-style) Conservative Hi-Z Depth Pyramid (`SPD_HIZ_PYRAMID_WGSL`)
 * 2. 2-Pass Compute Frustum & Conservative Hi-Z Occlusion Culling (`GPU_INDIRECT_CULL_WGSL`)
 *
 * Wire ABI matches Rust `f3d-gpu::indirect_cull` byte-for-byte:
 * - `GpuCullObject`: 64 bytes (4 x vec4 stride, 16-byte aligned)
 * - `DrawIndexedIndirectArgs`: 20 bytes (5 x u32/i32, 4-byte aligned, matches WebGPU `drawIndexedIndirect`)
 *
 * Parity guarantee: Frustum and Hi-Z tests are strictly conservative (bounding
 * sphere + worst-case depth across 4 conservative mip texels + Pass-2
 * disocclusion re-test), so visible geometry is never erroneously culled.
 */

export const GPU_CULL_OBJECT_BYTES = 64;
export const DRAW_INDEXED_INDIRECT_BYTES = 20;
export const CULL_UNIFORMS_BYTES = 192;

export const CULL_FLAG_VISIBLE = 1 << 0;
export const CULL_FLAG_OCCLUSION_TEST = 1 << 1;
export const CULL_FLAG_CAST_SHADOW = 1 << 2;
export const CULL_FLAG_NEGATIVE_SCALE = 1 << 3;

/**
 * Packs an array of cull object descriptors into the exact 64-byte `GpuCullObject`
 * ABI matching `crates/f3d-gpu/src/indirect_cull.rs`.
 */
export function packGpuCullObjects(objects) {
  const buf = new ArrayBuffer(objects.length * GPU_CULL_OBJECT_BYTES);
  const view = new DataView(buf);
  for (let i = 0; i < objects.length; i++) {
    const o = objects[i];
    const base = i * GPU_CULL_OBJECT_BYTES;
    view.setFloat32(base + 0, o.boundSphere[0], true);
    view.setFloat32(base + 4, o.boundSphere[1], true);
    view.setFloat32(base + 8, o.boundSphere[2], true);
    view.setFloat32(base + 12, o.boundSphere[3], true);
    view.setUint32(base + 16, o.indexCount >>> 0, true);
    view.setUint32(base + 20, (o.firstIndex ?? 0) >>> 0, true);
    view.setInt32(base + 24, (o.baseVertex ?? 0) | 0, true);
    view.setUint32(base + 28, (o.bucketId ?? 0) >>> 0, true);
    view.setUint32(base + 32, (o.objectSlot ?? i) >>> 0, true);
    view.setUint32(base + 36, (o.materialId ?? 0) >>> 0, true);
    view.setUint32(base + 40, (o.flags ?? (CULL_FLAG_VISIBLE | CULL_FLAG_OCCLUSION_TEST)) >>> 0, true);
    view.setFloat32(base + 44, o.lodThreshold ?? 0.0, true);
    const ext = o.aabbHalfExtents ?? [o.boundSphere[3], o.boundSphere[3], o.boundSphere[3]];
    view.setFloat32(base + 48, ext[0], true);
    view.setFloat32(base + 52, ext[1], true);
    view.setFloat32(base + 56, ext[2], true);
    view.setFloat32(base + 60, Math.max(0, o.instanceCount ?? 1), true);
  }
  return buf;
}

/**
 * Extracts 6 inward-pointing normalized frustum planes (Gribb-Hartmann) from a
 * column-major WebGPU `[0, 1]` view-projection matrix.
 */
export function extractWebGpuFrustumPlanes(viewProj) {
  // Column-major m[col*4 + row]: row r = [m[r], m[4+r], m[8+r], m[12+r]]
  const row = (r) => [viewProj[r], viewProj[4 + r], viewProj[8 + r], viewProj[12 + r]];
  const r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
  const raw = [
    [r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]], // Left:   x + w >= 0
    [r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]], // Right:  w - x >= 0
    [r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]], // Bottom: y + w >= 0
    [r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]], // Top:    w - y >= 0
    [r2[0],         r2[1],         r2[2],         r2[3]],          // Near:   z >= 0 (WebGPU [0,1])
    [r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]], // Far:    w - z >= 0
  ];
  return raw.map(([a, b, c, d]) => {
    const len = Math.hypot(a, b, c) || 1.0;
    return [a / len, b / len, c / len, d / len];
  });
}

/**
 * Packs 192-byte compute culling uniform buffer matching `struct CullUniforms`.
 */
export function packCullUniforms({
  viewProj,
  frustumPlanes = null,
  hizWidth,
  hizHeight,
  hizMipCount = 1,
  objectCount,
  passIndex = 0,
  reversedZ = false,
  enableOcclusion = true,
  depthBias = 0.0005,
}) {
  const buf = new ArrayBuffer(CULL_UNIFORMS_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  // mat4x4<f32> view_proj (bytes 0..64)
  f32.set(viewProj, 0);
  // array<vec4<f32>, 6> planes (bytes 64..160)
  const planes = frustumPlanes ?? extractWebGpuFrustumPlanes(viewProj);
  for (let i = 0; i < 6; i++) {
    f32.set(planes[i], 16 + i * 4);
  }
  // vec4<f32> hiz_info (bytes 160..176): (hizWidth, hizHeight, depthBias, mipCount)
  f32[40] = hizWidth;
  f32[41] = hizHeight;
  f32[42] = depthBias;
  f32[43] = hizMipCount;
  // vec4<u32> counts (bytes 176..192): (objectCount, passIndex, flags, reserved)
  const flags = (reversedZ ? 1 : 0) | (enableOcclusion ? 2 : 0);
  u32[44] = objectCount >>> 0;
  u32[45] = passIndex >>> 0;
  u32[46] = flags >>> 0;
  u32[47] = 0;
  return buf;
}

/**
 * Single-Pass Downsampler (SPD-style) conservative Hi-Z pyramid builder.
 * Reduces a 16x16 input depth tile down to 8x8 (mip1), 4x4 (mip2), and 2x2 (mip3)
 * inside a single compute dispatch using workgroup shared memory (`var<workgroup>`).
 * Uses `max` for standard-Z `[0, 1]` and `min` for reversed-Z `[1, 0]` so occlusion
 * depth is strictly conservative (farthest occluder depth in each footprint).
 */
export const SPD_HIZ_PYRAMID_WGSL = /* wgsl */ `
struct SpdParams {
  src_width: u32,
  src_height: u32,
  reversed_z: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> spd: SpdParams;
@group(0) @binding(1) var<storage, read> mip0: array<f32>;
@group(0) @binding(2) var<storage, read_write> mip1: array<f32>;
@group(0) @binding(3) var<storage, read_write> mip2: array<f32>;
@group(0) @binding(4) var<storage, read_write> mip3: array<f32>;

var<workgroup> tile_m1: array<f32, 64>; // 8x8 reduced values
var<workgroup> tile_m2: array<f32, 16>; // 4x4 reduced values

fn reduce2(a: f32, b: f32, reversed_z: bool) -> f32 {
  return select(max(a, b), min(a, b), reversed_z);
}

fn reduce4(a: f32, b: f32, c: f32, d: f32, reversed_z: bool) -> f32 {
  return reduce2(reduce2(a, b, reversed_z), reduce2(c, d, reversed_z), reversed_z);
}

fn load_mip0(x: u32, y: u32) -> f32 {
  let cx = min(x, spd.src_width - 1u);
  let cy = min(y, spd.src_height - 1u);
  return mip0[cy * spd.src_width + cx];
}

@compute @workgroup_size(8, 8, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let rev = spd.reversed_z != 0u;
  let m1_w = max(spd.src_width >> 1u, 1u);
  let m1_h = max(spd.src_height >> 1u, 1u);
  let gx1 = wid.x * 8u + lid.x;
  let gy1 = wid.y * 8u + lid.y;

  // Mip 0 (16x16 footprint) -> Mip 1 (8x8), with conservative NPOT odd-border inclusion
  let bx = gx1 * 2u;
  let by = gy1 * 2u;
  var v1 = reduce4(
    load_mip0(bx, by),
    load_mip0(bx + 1u, by),
    load_mip0(bx, by + 1u),
    load_mip0(bx + 1u, by + 1u),
    rev
  );
  let odd_x = (spd.src_width & 1u) != 0u && gx1 + 1u == m1_w;
  let odd_y = (spd.src_height & 1u) != 0u && gy1 + 1u == m1_h;
  if (odd_x) {
    v1 = reduce2(v1, reduce2(load_mip0(bx + 2u, by), load_mip0(bx + 2u, by + 1u), rev), rev);
  }
  if (odd_y) {
    v1 = reduce2(v1, reduce2(load_mip0(bx, by + 2u), load_mip0(bx + 1u, by + 2u), rev), rev);
  }
  if (odd_x && odd_y) {
    v1 = reduce2(v1, load_mip0(bx + 2u, by + 2u), rev);
  }
  tile_m1[lid.y * 8u + lid.x] = v1;
  if (gx1 < m1_w && gy1 < m1_h) {
    mip1[gy1 * m1_w + gx1] = v1;
  }
  workgroupBarrier();

  // Mip 1 (8x8) -> Mip 2 (4x4)
  if (lid.x < 4u && lid.y < 4u) {
    let lx = lid.x * 2u;
    let ly = lid.y * 2u;
    let v2 = reduce4(
      tile_m1[ly * 8u + lx],
      tile_m1[ly * 8u + lx + 1u],
      tile_m1[(ly + 1u) * 8u + lx],
      tile_m1[(ly + 1u) * 8u + lx + 1u],
      rev
    );
    tile_m2[lid.y * 4u + lid.x] = v2;
    let m2_w = max(m1_w >> 1u, 1u);
    let m2_h = max(m1_h >> 1u, 1u);
    let gx2 = wid.x * 4u + lid.x;
    let gy2 = wid.y * 4u + lid.y;
    if (gx2 < m2_w && gy2 < m2_h) {
      mip2[gy2 * m2_w + gx2] = v2;
    }
  }
  workgroupBarrier();

  // Mip 2 (4x4) -> Mip 3 (2x2)
  if (lid.x < 2u && lid.y < 2u) {
    let lx = lid.x * 2u;
    let ly = lid.y * 2u;
    let v3 = reduce4(
      tile_m2[ly * 4u + lx],
      tile_m2[ly * 4u + lx + 1u],
      tile_m2[(ly + 1u) * 4u + lx],
      tile_m2[(ly + 1u) * 4u + lx + 1u],
      rev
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

/**
 * 2-Pass Compute Frustum + Conservative Hi-Z Occlusion Culler emitting
 * 20-byte `DrawIndexedIndirectArgs` and updating `occluded_flags` for
 * Pass-2 disocclusion recovery (zero popping when occluders move).
 */
export const GPU_INDIRECT_CULL_WGSL = /* wgsl */ `
struct CullUniforms {
  view_proj: mat4x4<f32>,
  planes: array<vec4<f32>, 6>,
  hiz_info: vec4<f32>, // (width, height, depthBias, mipCount)
  counts: vec4<u32>,   // (objectCount, passIndex, flags, reserved)
}

// Byte-for-byte match with crates/f3d-gpu/src/indirect_cull.rs::GpuCullObject (64 bytes)
struct GpuCullObject {
  bound_sphere: vec4<f32>,
  index_count: u32,
  first_index: u32,
  base_vertex: i32,
  bucket_id: u32,
  object_slot: u32,
  material_id: u32,
  flags: u32,
  lod_threshold: f32,
  aabb_extent: vec4<f32>, // xyz = half-extents, w = instance_count
}

// Byte-for-byte match with crates/f3d-core/src/layout.rs::DrawIndexedIndirectArgs (20 bytes)
struct DrawIndexedIndirectArgs {
  index_count: u32,
  instance_count: u32,
  first_index: u32,
  base_vertex: i32,
  first_instance: u32,
}

struct CullStats {
  visible_count: atomic<u32>,
  frustum_culled: atomic<u32>,
  hiz_culled: atomic<u32>,
  disoccluded_recovered: atomic<u32>,
}

@group(0) @binding(0) var<uniform> cull: CullUniforms;
@group(0) @binding(1) var<storage, read> objects: array<GpuCullObject>;
@group(0) @binding(2) var<storage, read> hiz_depth: array<f32>;
@group(0) @binding(3) var<storage, read_write> indirect_args: array<DrawIndexedIndirectArgs>;
@group(0) @binding(4) var<storage, read_write> occluded_flags: array<u32>;
@group(0) @binding(5) var<storage, read_write> stats: CullStats;

fn sample_hiz_clamped(x: i32, y: i32, w: i32, h: i32) -> f32 {
  let cx = clamp(x, 0, w - 1);
  let cy = clamp(y, 0, h - 1);
  return hiz_depth[u32(cy) * u32(w) + u32(cx)];
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= cull.counts.x) { return; }

  let obj = objects[idx];
  let pass_index = cull.counts.y; // 0 = Pass 1 (previous-frame Hi-Z), 1 = Pass 2 (current-frame disocclusion recovery)
  let reversed_z = (cull.counts.z & 1u) != 0u;
  let occlusion_enabled = (cull.counts.z & 2u) != 0u;

  // In Pass 2, only re-test objects that were Hi-Z culled during Pass 1.
  if (pass_index == 1u && occluded_flags[idx] == 0u) {
    return;
  }

  let base_instances = u32(max(round(obj.aabb_extent.w), 0.0));
  let is_visible_flag = (obj.flags & 1u) != 0u;
  if (!is_visible_flag || base_instances == 0u) {
    indirect_args[idx] = DrawIndexedIndirectArgs(obj.index_count, 0u, obj.first_index, obj.base_vertex, obj.object_slot);
    occluded_flags[idx] = 0u;
    return;
  }

  // 1. Exact 6-plane conservative frustum sphere test.
  let center = obj.bound_sphere.xyz;
  let radius = obj.bound_sphere.w;
  for (var p: u32 = 0u; p < 6u; p = p + 1u) {
    let plane = cull.planes[p];
    if (dot(plane.xyz, center) + plane.w < -radius) {
      indirect_args[idx] = DrawIndexedIndirectArgs(obj.index_count, 0u, obj.first_index, obj.base_vertex, obj.object_slot);
      occluded_flags[idx] = 0u;
      atomicAdd(&stats.frustum_culled, 1u);
      return;
    }
  }

  // 2. Conservative AABB projection + Hi-Z occlusion test (only if enabled on object & pass).
  let can_occlude = occlusion_enabled && ((obj.flags & 2u) != 0u);
  var hiz_occluded = false;
  if (can_occlude) {
    let ext = obj.aabb_extent.xyz;
    var min_uv = vec2<f32>(1.0, 1.0);
    var max_uv = vec2<f32>(0.0, 0.0);
    var nearest_z = select(1.0, 0.0, reversed_z);
    var crosses_near = false;

    for (var c: u32 = 0u; c < 8u; c = c + 1u) {
      let sx = select(-1.0, 1.0, (c & 1u) != 0u);
      let sy = select(-1.0, 1.0, (c & 2u) != 0u);
      let sz = select(-1.0, 1.0, (c & 4u) != 0u);
      let corner = center + vec3<f32>(sx * ext.x, sy * ext.y, sz * ext.z);
      let clip = cull.view_proj * vec4<f32>(corner, 1.0);
      if (clip.w <= 1e-4 || (!reversed_z && clip.z < 0.0) || (reversed_z && clip.z > clip.w)) {
        crosses_near = true;
        break;
      }
      let ndc = clip.xyz / clip.w;
      let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
      min_uv = min(min_uv, uv);
      max_uv = max(max_uv, uv);
      if (reversed_z) {
        nearest_z = max(nearest_z, ndc.z);
      } else {
        nearest_z = min(nearest_z, ndc.z);
      }
    }

    if (!crosses_near) {
      let w = i32(cull.hiz_info.x);
      let h = i32(cull.hiz_info.y);
      let x0 = clamp(i32(floor(min_uv.x * cull.hiz_info.x)), 0, w - 1);
      let y0 = clamp(i32(floor(min_uv.y * cull.hiz_info.y)), 0, h - 1);
      let x1 = clamp(i32(floor(max_uv.x * cull.hiz_info.x)), 0, w - 1);
      let y1 = clamp(i32(floor(max_uv.y * cull.hiz_info.y)), 0, h - 1);
      let span_x = x1 - x0;
      let span_y = y1 - y0;
      // Strictly conservative: scan EVERY covered Hi-Z texel up to 8x8 footprint;
      // huge screen-filling footprints stay conservatively visible (zero false culls).
      if (span_x <= 7 && span_y <= 7) {
        var extreme_occ = select(0.0, 1.0, reversed_z);
        for (var hy: i32 = y0; hy <= y1; hy = hy + 1) {
          for (var hx: i32 = x0; hx <= x1; hx = hx + 1) {
            let d = sample_hiz_clamped(hx, hy, w, h);
            if (reversed_z) {
              extreme_occ = min(extreme_occ, d);
            } else {
              extreme_occ = max(extreme_occ, d);
            }
          }
        }
        let bias = cull.hiz_info.z;
        if (reversed_z) {
          hiz_occluded = (nearest_z + bias) < extreme_occ;
        } else {
          hiz_occluded = (nearest_z - bias) > extreme_occ;
        }
      }
    }
  }

  if (hiz_occluded) {
    indirect_args[idx] = DrawIndexedIndirectArgs(obj.index_count, 0u, obj.first_index, obj.base_vertex, obj.object_slot);
    if (pass_index == 0u) {
      occluded_flags[idx] = 1u;
      atomicAdd(&stats.hiz_culled, 1u);
    }
  } else {
    indirect_args[idx] = DrawIndexedIndirectArgs(obj.index_count, base_instances, obj.first_index, obj.base_vertex, obj.object_slot);
    if (pass_index == 1u) {
      occluded_flags[idx] = 0u;
      atomicAdd(&stats.disoccluded_recovered, 1u);
    }
    atomicAdd(&stats.visible_count, 1u);
  }
}
`;
