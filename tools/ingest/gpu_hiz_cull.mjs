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
export const HIZ_TEX_CULL_UNIFORMS_BYTES = 320;

export const CULL_FLAG_VISIBLE = 1 << 0;
export const CULL_FLAG_OCCLUSION_TEST = 1 << 1;
export const CULL_FLAG_CAST_SHADOW = 1 << 2;
export const CULL_FLAG_NEGATIVE_SCALE = 1 << 3;
export const CULL_FLAG_NON_INDEXED = 1 << 4;

export const HIZ_CULL_POLICY = Object.freeze({
  coreWebGpu100Percent: true,
  twoPhaseDisocclusionRecovery: true,
  conservativelyExactPixels: true,
  canEvaluateIndependentlyForParity: true,
  minObjectsToActivate: 2,
  maxScanTexelsPerAxis: 4,
});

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

// ---------------------------------------------------------------------------
// F3D-VQ2.28: Pure CPU Reference Helpers & 2-Phase Texture-Native Hi-Z Culling
// ---------------------------------------------------------------------------

/**
 * Extracts the positive linear view-space depth row `(-V[2], -V[6], -V[10], -V[14])`
 * from a column-major Three.js / WebGPU camera `matrixWorldInverse` (`viewMatrix`).
 * For any world point P: `dot(row, [P.x, P.y, P.z, 1]) === -P_view.z` (positive forward).
 */
export function extractViewLinearDepthRow(viewMatrix) {
  if (!viewMatrix || viewMatrix.length < 16) return [0, 0, -1, 0];
  return [-viewMatrix[2], -viewMatrix[6], -viewMatrix[10], -viewMatrix[14]];
}

/**
 * Pure reference helper: selects the finest Hi-Z mip level (`0..mipCount-1`,
 * corresponding to `hizMax1..hizMax4`) whose projected AABB footprint fits within
 * `maxScanTexels x maxScanTexels`. Returns `tooLarge: true` when even the coarsest
 * mip exceeds `maxScanTexels`, keeping large objects conservatively visible.
 */
export function selectConservativeHiZMip({
  minUv,
  maxUv,
  hizWidth,
  hizHeight,
  mipCount = 4,
  maxScanTexels = HIZ_CULL_POLICY.maxScanTexelsPerAxis,
}) {
  let w = Math.max(1, hizWidth | 0);
  let h = Math.max(1, hizHeight | 0);
  const maxSpan = Math.max(1, maxScanTexels | 0) - 1;
  let last = { mipIndex: 0, x0: 0, y0: 0, x1: 0, y1: 0, w, h, tooLarge: false };
  for (let m = 0; m < mipCount; m++) {
    const x0 = Math.max(0, Math.min(w - 1, Math.floor(minUv[0] * w)));
    const y0 = Math.max(0, Math.min(h - 1, Math.floor(minUv[1] * h)));
    const x1 = Math.max(0, Math.min(w - 1, Math.floor(maxUv[0] * w)));
    const y1 = Math.max(0, Math.min(h - 1, Math.floor(maxUv[1] * h)));
    const spanX = x1 - x0;
    const spanY = y1 - y0;
    last = { mipIndex: m, x0, y0, x1, y1, w, h, tooLarge: spanX > maxSpan || spanY > maxSpan };
    if (!last.tooLarge) return last;
    w = Math.max(1, w >> 1);
    h = Math.max(1, h >> 1);
  }
  return last;
}

/**
 * Pure CPU reference implementation of `GPU_HIZ_TEX_CULL_WGSL` conservative
 * frustum + near-plane safety margin + multi-mip MAX-linear-depth Hi-Z occlusion test.
 */
export function evaluateConservativeHiZOcclusion({
  boundSphere,
  aabbHalfExtents,
  curViewProj,
  occViewProj = curViewProj,
  occViewZRow = [0, 0, -1, 0],
  frustumPlanes = null,
  hizMips = [],
  hizWidth = 8,
  hizHeight = 8,
  nearMargin = 0.05,
  depthBias = 0.02,
  enableOcclusion = true,
  maxScanTexels = HIZ_CULL_POLICY.maxScanTexelsPerAxis,
}) {
  const planes = frustumPlanes ?? extractWebGpuFrustumPlanes(curViewProj);
  const [cx, cy, cz, radius] = boundSphere;
  for (let p = 0; p < 6; p++) {
    const pl = planes[p];
    if (pl[0] * cx + pl[1] * cy + pl[2] * cz + pl[3] < -radius) {
      return { visible: false, reason: 'frustum-culled', mipIndex: -1 };
    }
  }
  if (!enableOcclusion || !hizMips.length) {
    return { visible: true, reason: 'visible-no-hiz', mipIndex: -1 };
  }

  const ext = aabbHalfExtents ?? [radius, radius, radius];
  let minU = 1.0, minV = 1.0, maxU = 0.0, maxV = 0.0;
  let nearestZ = Infinity;
  for (let c = 0; c < 8; c++) {
    const sx = (c & 1) ? 1 : -1;
    const sy = (c & 2) ? 1 : -1;
    const sz = (c & 4) ? 1 : -1;
    const wx = cx + sx * ext[0];
    const wy = cy + sy * ext[1];
    const wz = cz + sz * ext[2];
    const zLin = occViewZRow[0] * wx + occViewZRow[1] * wy + occViewZRow[2] * wz + occViewZRow[3];
    const clipX = occViewProj[0] * wx + occViewProj[4] * wy + occViewProj[8] * wz + occViewProj[12];
    const clipY = occViewProj[1] * wx + occViewProj[5] * wy + occViewProj[9] * wz + occViewProj[13];
    const clipW = occViewProj[3] * wx + occViewProj[7] * wy + occViewProj[11] * wz + occViewProj[15];
    if (clipW <= 1e-4 || zLin <= nearMargin) {
      return { visible: true, reason: 'near-plane-safety', mipIndex: -1 };
    }
    const u = (clipX / clipW) * 0.5 + 0.5;
    const v = 0.5 - (clipY / clipW) * 0.5;
    if (u < minU) minU = u;
    if (v < minV) minV = v;
    if (u > maxU) maxU = u;
    if (v > maxV) maxV = v;
    if (zLin < nearestZ) nearestZ = zLin;
  }
  // Conservatively keep any AABB extending outside previous-frame viewport bounds
  if (minU < 0.0 || maxU > 1.0 || minV < 0.0 || maxV > 1.0) {
    return { visible: true, reason: 'viewport-edge-safety', mipIndex: -1 };
  }

  const sel = selectConservativeHiZMip({
    minUv: [minU, minV],
    maxUv: [maxU, maxV],
    hizWidth,
    hizHeight,
    mipCount: hizMips.length,
    maxScanTexels,
  });
  if (sel.tooLarge) {
    return { visible: true, reason: 'footprint-too-large', mipIndex: sel.mipIndex };
  }
  const mipData = hizMips[sel.mipIndex];
  let maxOccZ = -1e30;
  for (let hy = sel.y0; hy <= sel.y1; hy++) {
    for (let hx = sel.x0; hx <= sel.x1; hx++) {
      const d = mipData[hy * sel.w + hx];
      if (d > maxOccZ) maxOccZ = d;
    }
  }
  if (nearestZ > maxOccZ + depthBias) {
    return { visible: false, reason: 'hiz-occluded', mipIndex: sel.mipIndex, nearestZ, maxOccZ };
  }
  return { visible: true, reason: 'visible', mipIndex: sel.mipIndex, nearestZ, maxOccZ };
}

/**
 * Packs 320-byte uniform block matching `struct HiZTexCullUniforms`.
 */
export function packHiZTexCullUniforms({
  curViewProj,
  occViewProj = curViewProj,
  occViewZRow = [0, 0, -1, 0],
  frustumPlanes = null,
  hizDims = [1, 1, 1, 1],
  hizDimsHi = [1, 1, 1, 1],
  nearMargin = 0.05,
  depthBias = 0.02,
  farPlane = 1000.0,
  maxScanTexels = HIZ_CULL_POLICY.maxScanTexelsPerAxis,
  objectCount = 0,
  passIndex = 0,
  reversedZ = false,
  enableOcclusion = true,
  hasPrevHiZ = false,
}) {
  const buf = new ArrayBuffer(HIZ_TEX_CULL_UNIFORMS_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  f32.set(curViewProj, 0);
  f32.set(occViewProj, 16);
  const planes = frustumPlanes ?? extractWebGpuFrustumPlanes(curViewProj);
  for (let i = 0; i < 6; i++) {
    f32.set(planes[i], 32 + i * 4);
  }
  f32.set(occViewZRow, 56);
  f32.set(hizDims, 60);
  f32.set(hizDimsHi, 64);
  f32[68] = nearMargin;
  f32[69] = depthBias;
  f32[70] = farPlane;
  f32[71] = maxScanTexels;
  u32[72] = objectCount >>> 0;
  u32[73] = passIndex >>> 0;
  u32[74] = ((reversedZ ? 1 : 0) | (enableOcclusion ? 2 : 0)) >>> 0;
  u32[75] = hasPrevHiZ ? 1 : 0;
  u32[76] = 0; u32[77] = 0; u32[78] = 0; u32[79] = 0;
  return buf;
}

/**
 * Texture-Native Single-Pass Downsampler (SPD) building 4 conservative MAX linear
 * view-space depth mips (`hiz_max1..hiz_max4`, `r32float`) directly from hardware
 * `texture_depth_2d` (100% Core WebGPU 1.0, supports standard-Z, Reversed-Z,
 * orthographic, WebGPU log-depth, and WebGL log-depth, with strictly conservative
 * NPOT odd-border handling at every mip level so visible gaps are never dropped).
 */
export const SPD_HIZ_MAX_DEPTH_TEX_WGSL = /* wgsl */ `
struct SpdMaxDepthParams {
  width: u32,
  height: u32,
  flags: u32,    // bit0=reversedZ, bit1=ortho, bit2=hasDepth, bit3=logWebGPU, bit4=logWebGL
  _pad0: u32,
  near_plane: f32,
  far_plane: f32,
  _pad1: f32,
  _pad2: f32,
}

@group(0) @binding(0) var<uniform> dp: SpdMaxDepthParams;
@group(0) @binding(1) var raw_depth: texture_depth_2d;
@group(0) @binding(2) var hiz_max1: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var hiz_max2: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var hiz_max3: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var hiz_max4: texture_storage_2d<r32float, write>;

var<workgroup> tile1: array<f32, 64>;
var<workgroup> tile2: array<f32, 16>;
var<workgroup> tile3: array<f32, 4>;

fn project_depth_lin(raw: f32) -> f32 {
  let d = select(raw, 1.0 - raw, (dp.flags & 1u) != 0u);
  if ((dp.flags & 2u) != 0u) {
    return mix(dp.near_plane, dp.far_plane, clamp(d, 0.0, 1.0));
  }
  if ((dp.flags & 16u) != 0u) {
    let log_far = log2(max(dp.far_plane + 1.0, 2.0));
    return clamp(exp2(clamp(d, 0.0, 1.0) * log_far) - 1.0, dp.near_plane, dp.far_plane);
  }
  if ((dp.flags & 8u) != 0u) {
    let safe_near = max(dp.near_plane, 1e-6);
    let log_ratio = log2(max(dp.far_plane / safe_near, 2.0));
    return clamp(safe_near * exp2(clamp(d, 0.0, 1.0) * log_ratio), safe_near, dp.far_plane);
  }
  let denom = max(dp.far_plane - d * (dp.far_plane - dp.near_plane), 1e-6);
  return (dp.near_plane * dp.far_plane) / denom;
}

fn load_lin(x: u32, y: u32) -> f32 {
  if ((dp.flags & 4u) == 0u || x >= dp.width || y >= dp.height) {
    return dp.far_plane;
  }
  return project_depth_lin(textureLoad(raw_depth, vec2<i32>(i32(x), i32(y)), 0));
}

@compute @workgroup_size(8, 8, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  if (dp.width == 0u || dp.height == 0u) { return; }
  let m1_w = max(dp.width >> 1u, 1u);
  let m1_h = max(dp.height >> 1u, 1u);
  let gx1 = wid.x * 8u + lid.x;
  let gy1 = wid.y * 8u + lid.y;
  let bx = gx1 * 2u;
  let by = gy1 * 2u;
  var d1 = max(
    max(load_lin(bx, by), load_lin(bx + 1u, by)),
    max(load_lin(bx, by + 1u), load_lin(bx + 1u, by + 1u)),
  );
  let odd_x = (dp.width & 1u) != 0u && gx1 + 1u == m1_w;
  let odd_y = (dp.height & 1u) != 0u && gy1 + 1u == m1_h;
  if (odd_x) {
    d1 = max(d1, max(load_lin(bx + 2u, by), load_lin(bx + 2u, by + 1u)));
  }
  if (odd_y) {
    d1 = max(d1, max(load_lin(bx, by + 2u), load_lin(bx + 1u, by + 2u)));
  }
  if (odd_x && odd_y) {
    d1 = max(d1, load_lin(bx + 2u, by + 2u));
  }
  tile1[lid.y * 8u + lid.x] = d1;
  if (gx1 < m1_w && gy1 < m1_h) {
    textureStore(hiz_max1, vec2<i32>(i32(gx1), i32(gy1)), vec4<f32>(d1, 0.0, 0.0, 1.0));
  }
  workgroupBarrier();

  let m2_w = max(m1_w >> 1u, 1u);
  let m2_h = max(m1_h >> 1u, 1u);
  if (lid.x < 4u && lid.y < 4u) {
    let lx = lid.x * 2u;
    let ly = lid.y * 2u;
    var d2 = max(
      max(tile1[ly * 8u + lx], tile1[ly * 8u + lx + 1u]),
      max(tile1[(ly + 1u) * 8u + lx], tile1[(ly + 1u) * 8u + lx + 1u]),
    );
    let gx2 = wid.x * 4u + lid.x;
    let gy2 = wid.y * 4u + lid.y;
    if (((m1_w & 1u) != 0u && gx2 + 1u == m2_w) || ((m1_h & 1u) != 0u && gy2 + 1u == m2_h)) {
      d2 = dp.far_plane;
    }
    tile2[lid.y * 4u + lid.x] = d2;
    if (gx2 < m2_w && gy2 < m2_h) {
      textureStore(hiz_max2, vec2<i32>(i32(gx2), i32(gy2)), vec4<f32>(d2, 0.0, 0.0, 1.0));
    }
  }
  workgroupBarrier();

  let m3_w = max(m1_w >> 2u, 1u);
  let m3_h = max(m1_h >> 2u, 1u);
  if (lid.x < 2u && lid.y < 2u) {
    let lx = lid.x * 2u;
    let ly = lid.y * 2u;
    var d3 = max(
      max(tile2[ly * 4u + lx], tile2[ly * 4u + lx + 1u]),
      max(tile2[(ly + 1u) * 4u + lx], tile2[(ly + 1u) * 4u + lx + 1u]),
    );
    let gx3 = wid.x * 2u + lid.x;
    let gy3 = wid.y * 2u + lid.y;
    if (((m2_w & 1u) != 0u && gx3 + 1u == m3_w) || ((m2_h & 1u) != 0u && gy3 + 1u == m3_h)) {
      d3 = dp.far_plane;
    }
    tile3[lid.y * 2u + lid.x] = d3;
    if (gx3 < m3_w && gy3 < m3_h) {
      textureStore(hiz_max3, vec2<i32>(i32(gx3), i32(gy3)), vec4<f32>(d3, 0.0, 0.0, 1.0));
    }
  }
  workgroupBarrier();

  if (lid.x == 0u && lid.y == 0u) {
    var d4 = max(max(tile3[0], tile3[1]), max(tile3[2], tile3[3]));
    let m4_w = max(m1_w >> 3u, 1u);
    let m4_h = max(m1_h >> 3u, 1u);
    if (((m3_w & 1u) != 0u && wid.x + 1u == m4_w) || ((m3_h & 1u) != 0u && wid.y + 1u == m4_h)) {
      d4 = dp.far_plane;
    }
    if (wid.x < m4_w && wid.y < m4_h) {
      textureStore(hiz_max4, vec2<i32>(i32(wid.x), i32(wid.y)), vec4<f32>(d4, 0.0, 0.0, 1.0));
    }
  }
}
`;

/**
 * Texture-Native 2-Phase GPU Frustum + Conservative Multi-Mip Hi-Z Occlusion Culler
 * emitting 20-byte indirect slots supporting BOTH `drawIndexedIndirect` and `drawIndirect`
 * (via `CULL_FLAG_NON_INDEXED`). Pass 2 zeroes already-drawn objects and recovers any
 * newly disoccluded object in the SAME frame (zero popping on camera turns!).
 */
export const GPU_HIZ_TEX_CULL_WGSL = /* wgsl */ `
struct HiZTexCullUniforms {
  cur_view_proj: mat4x4<f32>,
  occ_view_proj: mat4x4<f32>,
  planes: array<vec4<f32>, 6>,
  occ_view_z_row: vec4<f32>,
  hiz_dims: vec4<f32>,    // (m1W, m1H, m2W, m2H)
  hiz_dims_hi: vec4<f32>, // (m3W, m3H, m4W, m4H)
  params: vec4<f32>,      // (nearMargin, depthBias, farPlane, maxScanTexels)
  counts: vec4<u32>,      // (objectCount, passIndex, flags, hasPrevHiZ)
  _pad: vec4<u32>,
}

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

struct CullStats {
  visible_count: atomic<u32>,
  frustum_culled: atomic<u32>,
  hiz_culled: atomic<u32>,
  disoccluded_recovered: atomic<u32>,
}

@group(0) @binding(0) var<uniform> cull: HiZTexCullUniforms;
@group(0) @binding(1) var<storage, read> objects: array<GpuCullObject>;
@group(0) @binding(2) var hiz_m1: texture_2d<f32>;
@group(0) @binding(3) var hiz_m2: texture_2d<f32>;
@group(0) @binding(4) var hiz_m3: texture_2d<f32>;
@group(0) @binding(5) var hiz_m4: texture_2d<f32>;
@group(0) @binding(6) var<storage, read_write> indirect_out: array<u32>;
@group(0) @binding(7) var<storage, read_write> occluded_flags: array<u32>;
@group(0) @binding(8) var<storage, read_write> stats: CullStats;

fn write_indirect(idx: u32, obj: GpuCullObject, instances: u32) {
  let b = idx * 5u;
  if ((obj.flags & 16u) != 0u) {
    // Non-indexed DrawIndirectArgs (16 bytes inside 20-byte slot)
    indirect_out[b + 0u] = obj.index_count;
    indirect_out[b + 1u] = instances;
    indirect_out[b + 2u] = obj.first_index;
    indirect_out[b + 3u] = obj.object_slot;
    indirect_out[b + 4u] = 0u;
  } else {
    // Indexed DrawIndexedIndirectArgs (20 bytes)
    indirect_out[b + 0u] = obj.index_count;
    indirect_out[b + 1u] = instances;
    indirect_out[b + 2u] = obj.first_index;
    indirect_out[b + 3u] = bitcast<u32>(obj.base_vertex);
    indirect_out[b + 4u] = obj.object_slot;
  }
}

fn load_hiz_level(mip: u32, x: i32, y: i32, w: i32, h: i32) -> f32 {
  let c = vec2<i32>(clamp(x, 0, max(w - 1, 0)), clamp(y, 0, max(h - 1, 0)));
  switch (mip) {
    case 0u: { return textureLoad(hiz_m1, c, 0).x; }
    case 1u: { return textureLoad(hiz_m2, c, 0).x; }
    case 2u: { return textureLoad(hiz_m3, c, 0).x; }
    default: { return textureLoad(hiz_m4, c, 0).x; }
  }
}

fn mip_size(mip: u32) -> vec2<f32> {
  switch (mip) {
    case 0u: { return cull.hiz_dims.xy; }
    case 1u: { return cull.hiz_dims.zw; }
    case 2u: { return cull.hiz_dims_hi.xy; }
    default: { return cull.hiz_dims_hi.zw; }
  }
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= cull.counts.x) { return; }

  let obj = objects[idx];
  let pass_index = cull.counts.y;
  let occlusion_enabled = (cull.counts.z & 2u) != 0u;
  let has_hiz = cull.counts.w != 0u;
  let base_instances = u32(max(round(obj.aabb_extent.w), 0.0));

  // Pass 2: ZERO already-drawn or frustum-culled objects so nothing ever double-draws!
  if (pass_index == 1u) {
    if (occluded_flags[idx] == 0u) {
      write_indirect(idx, obj, 0u);
      return;
    }
  }

  let is_visible_flag = (obj.flags & 1u) != 0u;
  if (!is_visible_flag || base_instances == 0u) {
    write_indirect(idx, obj, 0u);
    if (pass_index == 0u) { occluded_flags[idx] = 0u; }
    return;
  }

  // 1. Exact current-frame 6-plane conservative frustum sphere test
  let center = obj.bound_sphere.xyz;
  let radius = obj.bound_sphere.w;
  if (pass_index == 0u) {
    for (var p: u32 = 0u; p < 6u; p = p + 1u) {
      let plane = cull.planes[p];
      if (dot(plane.xyz, center) + plane.w < -radius) {
        write_indirect(idx, obj, 0u);
        occluded_flags[idx] = 0u;
        atomicAdd(&stats.frustum_culled, 1u);
        return;
      }
    }
  }

  // 2. Conservative AABB projection + Multi-Mip MAX Linear-Depth Hi-Z Occlusion Test
  var hiz_occluded = false;
  let can_occlude = occlusion_enabled && has_hiz && ((obj.flags & 2u) != 0u);
  if (can_occlude) {
    let ext = obj.aabb_extent.xyz;
    let near_margin = cull.params.x;
    var min_uv = vec2<f32>(1.0, 1.0);
    var max_uv = vec2<f32>(0.0, 0.0);
    var nearest_z = 1e30;
    var crosses_near = false;

    for (var c: u32 = 0u; c < 8u; c = c + 1u) {
      let sx = select(-1.0, 1.0, (c & 1u) != 0u);
      let sy = select(-1.0, 1.0, (c & 2u) != 0u);
      let sz = select(-1.0, 1.0, (c & 4u) != 0u);
      let corner = center + vec3<f32>(sx * ext.x, sy * ext.y, sz * ext.z);
      let z_lin = dot(cull.occ_view_z_row, vec4<f32>(corner, 1.0));
      let clip = cull.occ_view_proj * vec4<f32>(corner, 1.0);
      if (clip.w <= 1e-4 || z_lin <= near_margin) {
        crosses_near = true;
        break;
      }
      let inv_w = 1.0 / clip.w;
      let uv = vec2<f32>(clip.x * inv_w * 0.5 + 0.5, 0.5 - clip.y * inv_w * 0.5);
      min_uv = min(min_uv, uv);
      max_uv = max(max_uv, uv);
      nearest_z = min(nearest_z, z_lin);
    }

    let inside_viewport = min_uv.x >= 0.0 && max_uv.x <= 1.0 && min_uv.y >= 0.0 && max_uv.y <= 1.0;
    if (!crosses_near && inside_viewport) {
      let max_span = max(i32(cull.params.w) - 1, 1);
      var chosen_mip: u32 = 4u;
      var rx0: i32 = 0; var ry0: i32 = 0; var rx1: i32 = 0; var ry1: i32 = 0;
      var rw: i32 = 1; var rh: i32 = 1;
      for (var m: u32 = 0u; m < 4u; m = m + 1u) {
        let dims = mip_size(m);
        let w = max(i32(dims.x), 1);
        let h = max(i32(dims.y), 1);
        let x0 = clamp(i32(floor(min_uv.x * dims.x)), 0, w - 1);
        let y0 = clamp(i32(floor(min_uv.y * dims.y)), 0, h - 1);
        let x1 = clamp(i32(floor(max_uv.x * dims.x)), 0, w - 1);
        let y1 = clamp(i32(floor(max_uv.y * dims.y)), 0, h - 1);
        if ((x1 - x0) <= max_span && (y1 - y0) <= max_span) {
          chosen_mip = m;
          rx0 = x0; ry0 = y0; rx1 = x1; ry1 = y1; rw = w; rh = h;
          break;
        }
      }
      if (chosen_mip < 4u) {
        var max_occ_z = -1e30;
        for (var hy: i32 = ry0; hy <= ry1; hy = hy + 1) {
          for (var hx: i32 = rx0; hx <= rx1; hx = hx + 1) {
            max_occ_z = max(max_occ_z, load_hiz_level(chosen_mip, hx, hy, rw, rh));
          }
        }
        let bias = max(cull.params.y, 0.005 * abs(nearest_z));
        hiz_occluded = nearest_z > (max_occ_z + bias);
      }
    }
  }

  if (hiz_occluded) {
    write_indirect(idx, obj, 0u);
    if (pass_index == 0u) {
      occluded_flags[idx] = 1u;
      atomicAdd(&stats.hiz_culled, 1u);
    }
  } else {
    write_indirect(idx, obj, base_instances);
    if (pass_index == 0u) {
      occluded_flags[idx] = 0u;
    } else {
      occluded_flags[idx] = 0u;
      atomicAdd(&stats.disoccluded_recovered, 1u);
    }
    atomicAdd(&stats.visible_count, 1u);
  }
}
`;

const TEX_BINDING = globalThis.GPUTextureUsage?.TEXTURE_BINDING ?? 0x04;
const STORAGE_BINDING = globalThis.GPUTextureUsage?.STORAGE_BINDING ?? 0x08;
const BUF_MAP_READ = globalThis.GPUBufferUsage?.MAP_READ ?? 0x01;
const BUF_COPY_SRC = globalThis.GPUBufferUsage?.COPY_SRC ?? 0x04;
const BUF_COPY_DST = globalThis.GPUBufferUsage?.COPY_DST ?? 0x08;
const BUF_UNIFORM = globalThis.GPUBufferUsage?.UNIFORM ?? 0x40;
const BUF_STORAGE = globalThis.GPUBufferUsage?.STORAGE ?? 0x80;
const BUF_INDIRECT = globalThis.GPUBufferUsage?.INDIRECT ?? 0x100;

/**
 * Cleanly factored standalone GPU 2-Phase Hi-Z Occlusion Culler (`F3D-VQ2.28`).
 * Reuses hardware depth to build a conservative 4-mip MAX linear-depth SPD Hi-Z
 * pyramid and emits 20-byte `drawIndexedIndirect` / `drawIndirect` arguments with
 * same-frame Pass-2 disocclusion recovery (zero popping on camera turns!).
 *
 * Designed so it can also be evaluated independently for `parity` on its own
 * matched benchmark (never conflated with enhanced visual-preset timings!).
 */
export async function createGpuHiZOcclusionCuller(device, {
  maxObjects = 2048,
  label = 'f3d-hiz-cull',
} = {}) {
  const hasIndirectFirstInstance = Boolean(device?.features?.has?.('indirect-first-instance'));
  const [spdPipe, cullPipe] = await Promise.all([
    device.createComputePipelineAsync({
      label: `${label}/spd-max`,
      layout: 'auto',
      compute: { module: device.createShaderModule({ label: `${label}/spd-max`, code: SPD_HIZ_MAX_DEPTH_TEX_WGSL }), entryPoint: 'main' },
    }),
    device.createComputePipelineAsync({
      label: `${label}/tex-cull`,
      layout: 'auto',
      compute: { module: device.createShaderModule({ label: `${label}/tex-cull`, code: GPU_HIZ_TEX_CULL_WGSL }), entryPoint: 'main' },
    }),
  ]);

  let capacity = Math.max(64, maxObjects | 0);
  const allocObjectBuffers = (cap) => {
    const objectsBuf = device.createBuffer({ label: `${label}/objects`, size: cap * GPU_CULL_OBJECT_BYTES, usage: BUF_STORAGE | BUF_COPY_DST });
    const indirectPass1Buf = device.createBuffer({ label: `${label}/ind-p1`, size: cap * DRAW_INDEXED_INDIRECT_BYTES, usage: BUF_STORAGE | BUF_INDIRECT | BUF_COPY_SRC });
    const indirectPass2Buf = device.createBuffer({ label: `${label}/ind-p2`, size: cap * DRAW_INDEXED_INDIRECT_BYTES, usage: BUF_STORAGE | BUF_INDIRECT | BUF_COPY_SRC });
    const occludedFlagsBuf = device.createBuffer({ label: `${label}/occ-flags`, size: cap * 4, usage: BUF_STORAGE | BUF_COPY_DST });
    return { objectsBuf, indirectPass1Buf, indirectPass2Buf, occludedFlagsBuf };
  };
  let objRes = allocObjectBuffers(capacity);
  const retiredResources = new Set();
  function deferDestroy(items) {
    if (!items.length) return;
    for (const x of items) retiredResources.add(x);
    const done = device.queue.onSubmittedWorkDone?.();
    if (done && typeof done.finally === 'function') {
      done.finally(() => {
        for (const x of items) {
          if (retiredResources.delete(x)) try { x.destroy?.(); } catch {}
        }
      }).catch(() => {});
    } else {
      for (const x of items) {
        if (retiredResources.delete(x)) try { x.destroy?.(); } catch {}
      }
    }
  }

  // Separate uniform buffers per phase inside one command encoder (Core Invariant #1: never overwrite an in-flight uniform!)
  const uSpdPhase2 = device.createBuffer({ label: `${label}/u-spd-p2`, size: 32, usage: BUF_UNIFORM | BUF_COPY_DST });
  const uSpdEnd = device.createBuffer({ label: `${label}/u-spd-end`, size: 32, usage: BUF_UNIFORM | BUF_COPY_DST });
  const uCull1 = device.createBuffer({ label: `${label}/u-cull-1`, size: HIZ_TEX_CULL_UNIFORMS_BYTES, usage: BUF_UNIFORM | BUF_COPY_DST });
  const uCull2 = device.createBuffer({ label: `${label}/u-cull-2`, size: HIZ_TEX_CULL_UNIFORMS_BYTES, usage: BUF_UNIFORM | BUF_COPY_DST });
  const statsBuf = device.createBuffer({ label: `${label}/stats`, size: 16, usage: BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST });
  const statsReadBuf = device.createBuffer({ label: `${label}/stats-read`, size: 16, usage: BUF_COPY_DST | BUF_MAP_READ });
  const zeroStats = new Uint32Array(4);

  let hiz = null;
  let cachedDepthTex = null;
  let cachedDepthView = null;
  let cachedSpdBgP2 = null;
  let cachedSpdBgEnd = null;
  let cachedCullBg1 = null;
  let cachedCullBg2 = null;

  function ensureHiZ(maxW, maxH) {
    if (hiz && hiz.maxW >= maxW && hiz.maxH >= maxH) return hiz;
    const old = hiz;
    const nw = Math.max(maxW, hiz?.maxW ?? 0, 2);
    const nh = Math.max(maxH, hiz?.maxH ?? 0, 2);
    const m1W = Math.max(nw >> 1, 1), m1H = Math.max(nh >> 1, 1);
    const m2W = Math.max(m1W >> 1, 1), m2H = Math.max(m1H >> 1, 1);
    const m3W = Math.max(m1W >> 2, 1), m3H = Math.max(m1H >> 2, 1);
    const m4W = Math.max(m1W >> 3, 1), m4H = Math.max(m1H >> 3, 1);
    const mk = (tag, w, h) => device.createTexture({
      label: `${label}/${tag}`, size: [w, h, 1], format: 'r32float', usage: TEX_BINDING | STORAGE_BINDING,
    });
    const m1 = mk('m1', m1W, m1H);
    const m2 = mk('m2', m2W, m2H);
    const m3 = mk('m3', m3W, m3H);
    const m4 = mk('m4', m4W, m4H);
    hiz = {
      maxW: nw, maxH: nh,
      m1, m2, m3, m4,
      v1: m1.createView(), v2: m2.createView(), v3: m3.createView(), v4: m4.createView(),
    };
    cachedSpdBgP2 = null;
    cachedSpdBgEnd = null;
    cachedCullBg1 = null;
    cachedCullBg2 = null;
    if (old) deferDestroy([old.m1, old.m2, old.m3, old.m4]);
    return hiz;
  }

  function ensureCapacity(count) {
    if (count <= capacity) return;
    const old = objRes;
    capacity = Math.max(count, capacity * 2);
    objRes = allocObjectBuffers(capacity);
    cachedCullBg1 = null;
    cachedCullBg2 = null;
    deferDestroy([old.objectsBuf, old.indirectPass1Buf, old.indirectPass2Buf, old.occludedFlagsBuf]);
  }

  function getCullBgs() {
    if (!cachedCullBg1 || !cachedCullBg2) {
      const makeBg = (uBuf, indBuf) => device.createBindGroup({
        layout: cullPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: objRes.objectsBuf } },
          { binding: 2, resource: hiz.v1 },
          { binding: 3, resource: hiz.v2 },
          { binding: 4, resource: hiz.v3 },
          { binding: 5, resource: hiz.v4 },
          { binding: 6, resource: { buffer: indBuf } },
          { binding: 7, resource: { buffer: objRes.occludedFlagsBuf } },
          { binding: 8, resource: { buffer: statsBuf } },
        ],
      });
      cachedCullBg1 = makeBg(uCull1, objRes.indirectPass1Buf);
      cachedCullBg2 = makeBg(uCull2, objRes.indirectPass2Buf);
    }
    return { bg1: cachedCullBg1, bg2: cachedCullBg2 };
  }

  function encodeSpd(commandEncoder, depthTexture, uBuf, isEnd, {
    width, height, near = 0.1, far = 1000.0,
    reversedZ = false, orthographic = false, logarithmicDepthBuffer = false, logarithmicDepthMode = 'webgpu',
  }) {
    ensureHiZ(depthTexture.width, depthTexture.height);
    if (cachedDepthTex !== depthTexture) {
      cachedDepthTex = depthTexture;
      cachedDepthView = depthTexture.createView({ aspect: 'depth-only' });
      cachedSpdBgP2 = null;
      cachedSpdBgEnd = null;
    }
    const ab = new ArrayBuffer(32);
    const u = new Uint32Array(ab), f = new Float32Array(ab);
    const logBit = logarithmicDepthBuffer ? (logarithmicDepthMode === 'webgl' ? 16 : 8) : 0;
    u[0] = width >>> 0;
    u[1] = height >>> 0;
    u[2] = ((reversedZ ? 1 : 0) | (orthographic ? 2 : 0) | 4 | logBit) >>> 0;
    u[3] = 0;
    f[4] = near;
    f[5] = far;
    device.queue.writeBuffer(uBuf, 0, ab);

    let bg = isEnd ? cachedSpdBgEnd : cachedSpdBgP2;
    if (!bg) {
      bg = device.createBindGroup({
        layout: spdPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: cachedDepthView },
          { binding: 2, resource: hiz.v1 },
          { binding: 3, resource: hiz.v2 },
          { binding: 4, resource: hiz.v3 },
          { binding: 5, resource: hiz.v4 },
        ],
      });
      if (isEnd) cachedSpdBgEnd = bg;
      else cachedSpdBgP2 = bg;
    }
    const m1W = Math.max(width >> 1, 1);
    const m1H = Math.max(height >> 1, 1);
    const pass = commandEncoder.beginComputePass({ label: `${label}/spd-${isEnd ? 'end' : 'p2'}` });
    pass.setPipeline(spdPipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(m1W / 8), Math.ceil(m1H / 8), 1);
    pass.end();
  }

  let disposed = false;
  let prevViewProj = null;
  let prevViewZRow = null;
  let prevW = 0;
  let prevH = 0;
  let hasValidPrevHiZ = false;
  let framesExecuted = 0;
  let lastVisible = 0;
  let lastFrustumCulled = 0;
  let lastHiZCulled = 0;
  let lastDisoccludedRecovered = 0;
  let totalHiZCulled = 0;
  let statsReadInFlight = false;
  let statsCopyPending = false;

  function activeMipDims(w, h) {
    const m1W = Math.max(w >> 1, 1), m1H = Math.max(h >> 1, 1);
    const m2W = Math.max(m1W >> 1, 1), m2H = Math.max(m1H >> 1, 1);
    const m3W = Math.max(m1W >> 2, 1), m3H = Math.max(m1H >> 2, 1);
    const m4W = Math.max(m1W >> 3, 1), m4H = Math.max(m1H >> 3, 1);
    return { lo: [m1W, m1H, m2W, m2H], hi: [m3W, m3H, m4W, m4H] };
  }

  return Object.freeze({
    get disposed() { return disposed; },
    get hasIndirectFirstInstance() { return hasIndirectFirstInstance; },
    get hasValidPrevHiZ() { return hasValidPrevHiZ; },
    get diagnostics() {
      return Object.freeze({
        active: framesExecuted > 0,
        framesExecuted,
        lastVisible,
        lastFrustumCulled,
        lastHiZCulled,
        lastDisoccludedRecovered,
        totalHiZCulled,
        indirectFirstInstance: hasIndirectFirstInstance,
        twoPhaseDisocclusionRecovery: true,
        conservativelyExactPixels: true,
      });
    },

    resetHistory() {
      hasValidPrevHiZ = false;
      prevViewProj = null;
      prevViewZRow = null;
      prevW = 0;
      prevH = 0;
    },

    /**
     * Phase 1: Upload cull object descriptors and dispatch frustum + previous-frame
     * Hi-Z occlusion culling into `indirectPass1Buf`.
     */
    encodePass1(commandEncoder, {
      objects,
      curViewProj,
      curViewZRow,
      depthWidth,
      depthHeight,
      texWidth = depthWidth,
      texHeight = depthHeight,
      near = 0.1,
      far = 1000.0,
      reversedZ = false,
      orthographic = false,
      depthBias = 0.02,
    }) {
      if (disposed) throw new Error('F3D_HIZ_CULL_DISPOSED');
      const count = objects.length;
      ensureCapacity(count);
      ensureHiZ(texWidth, texHeight);
      const canUsePrev = Boolean(hasValidPrevHiZ && prevViewProj && prevViewZRow && prevW === depthWidth && prevH === depthHeight);

      device.queue.writeBuffer(objRes.objectsBuf, 0, packGpuCullObjects(objects));
      device.queue.writeBuffer(statsBuf, 0, zeroStats);

      const dims = activeMipDims(depthWidth, depthHeight);
      const nearMargin = orthographic ? (near + 0.01) : Math.max(near * 0.5, 0.01);
      device.queue.writeBuffer(uCull1, 0, packHiZTexCullUniforms({
        curViewProj,
        occViewProj: canUsePrev ? prevViewProj : curViewProj,
        occViewZRow: canUsePrev ? prevViewZRow : curViewZRow,
        hizDims: dims.lo,
        hizDimsHi: dims.hi,
        nearMargin,
        depthBias,
        farPlane: far,
        objectCount: count,
        passIndex: 0,
        reversedZ,
        enableOcclusion: canUsePrev,
        hasPrevHiZ: canUsePrev,
      }));

      const { bg1 } = getCullBgs();
      const pass = commandEncoder.beginComputePass({ label: `${label}/cull-p1` });
      pass.setPipeline(cullPipe);
      pass.setBindGroup(0, bg1);
      pass.dispatchWorkgroups(Math.ceil(count / 64), 1, 1);
      pass.end();

      return {
        indirectBuffer: objRes.indirectPass1Buf,
        stride: DRAW_INDEXED_INDIRECT_BYTES,
        needsPass2: canUsePrev,
      };
    },

    /**
     * Phase 2 (Disocclusion Recovery): Rebuilds Hi-Z from Phase-1 depth and re-tests
     * ONLY Phase-1 Hi-Z-culled objects against current-frame `curViewProj`, emitting
     * `indirectPass2Buf` (with `instanceCount = 0` for all already-drawn objects!).
     */
    encodePass2Disocclusion(commandEncoder, {
      depthTexture,
      objectCount,
      curViewProj,
      curViewZRow,
      depthWidth,
      depthHeight,
      near = 0.1,
      far = 1000.0,
      reversedZ = false,
      orthographic = false,
      logarithmicDepthBuffer = false,
      logarithmicDepthMode = 'webgpu',
      depthBias = 0.02,
    }) {
      if (disposed) throw new Error('F3D_HIZ_CULL_DISPOSED');
      encodeSpd(commandEncoder, depthTexture, uSpdPhase2, false, {
        width: depthWidth, height: depthHeight, near, far, reversedZ, orthographic, logarithmicDepthBuffer, logarithmicDepthMode,
      });
      const dims = activeMipDims(depthWidth, depthHeight);
      const nearMargin = orthographic ? (near + 0.01) : Math.max(near * 0.5, 0.01);
      device.queue.writeBuffer(uCull2, 0, packHiZTexCullUniforms({
        curViewProj,
        occViewProj: curViewProj,
        occViewZRow: curViewZRow,
        hizDims: dims.lo,
        hizDimsHi: dims.hi,
        nearMargin,
        depthBias,
        farPlane: far,
        objectCount,
        passIndex: 1,
        reversedZ,
        enableOcclusion: true,
        hasPrevHiZ: true,
      }));
      const { bg2 } = getCullBgs();
      const pass = commandEncoder.beginComputePass({ label: `${label}/cull-p2` });
      pass.setPipeline(cullPipe);
      pass.setBindGroup(0, bg2);
      pass.dispatchWorkgroups(Math.ceil(objectCount / 64), 1, 1);
      pass.end();

      return {
        indirectBuffer: objRes.indirectPass2Buf,
        stride: DRAW_INDEXED_INDIRECT_BYTES,
      };
    },

    /**
     * End of opaque frame: updates persistent MAX linear-depth Hi-Z pyramid from the
     * complete opaque depth buffer for next frame's Phase-1 test and schedules a
     * non-blocking 16-byte stats readback.
     */
    encodeFinishOpaque(commandEncoder, {
      depthTexture,
      curViewProj,
      curViewZRow,
      depthWidth,
      depthHeight,
      near = 0.1,
      far = 1000.0,
      reversedZ = false,
      orthographic = false,
      logarithmicDepthBuffer = false,
      logarithmicDepthMode = 'webgpu',
    }) {
      if (disposed) throw new Error('F3D_HIZ_CULL_DISPOSED');
      encodeSpd(commandEncoder, depthTexture, uSpdEnd, true, {
        width: depthWidth, height: depthHeight, near, far, reversedZ, orthographic, logarithmicDepthBuffer, logarithmicDepthMode,
      });
      prevViewProj = Float32Array.from(curViewProj);
      prevViewZRow = Float32Array.from(curViewZRow);
      prevW = depthWidth;
      prevH = depthHeight;
      hasValidPrevHiZ = true;
      framesExecuted += 1;
      if (!statsReadInFlight && !statsCopyPending) {
        commandEncoder.copyBufferToBuffer(statsBuf, 0, statsReadBuf, 0, 16);
        statsCopyPending = true;
      }
    },

    pollStats() {
      if (disposed || statsReadInFlight || !statsCopyPending) return;
      statsCopyPending = false;
      statsReadInFlight = true;
      statsReadBuf.mapAsync(BUF_MAP_READ).then(() => {
        if (disposed) {
          try { statsReadBuf.unmap(); } catch {}
          statsReadInFlight = false;
          return;
        }
        const u = new Uint32Array(statsReadBuf.getMappedRange());
        lastVisible = u[0];
        lastFrustumCulled = u[1];
        lastHiZCulled = u[2];
        lastDisoccludedRecovered = u[3];
        totalHiZCulled += u[2];
        statsReadBuf.unmap();
        statsReadInFlight = false;
      }).catch(() => {
        statsReadInFlight = false;
      });
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      objRes.objectsBuf.destroy();
      objRes.indirectPass1Buf.destroy();
      objRes.indirectPass2Buf.destroy();
      objRes.occludedFlagsBuf.destroy();
      uSpdPhase2.destroy();
      uSpdEnd.destroy();
      uCull1.destroy();
      uCull2.destroy();
      statsBuf.destroy();
      statsReadBuf.destroy();
      if (hiz) {
        hiz.m1.destroy();
        hiz.m2.destroy();
        hiz.m3.destroy();
        hiz.m4.destroy();
        hiz = null;
      }
      for (const x of retiredResources) {
        retiredResources.delete(x);
        try { x.destroy?.(); } catch {}
      }
    },
  });
}

