/**
 * PARITY-SAFE H7 Fused GPU Compute Skinning + Morph Targets + Atomic World-Bounds
 * Refit (`tools/ingest/gpu_skin_morph_compute.mjs`).
 *
 * Replaces CPU per-vertex morph + LBS skinning + full-vertex-buffer upload with
 * one GPU compute pass reading static base geometry + compact per-frame morph
 * weights & joint matrices, writing deformed `(position, normal)` directly into
 * the render vertex buffer AND refitting the exact IEEE-754 world AABB via
 * workgroup reduction + sortable-u32 atomic min/max.
 */

export const SKIN_MORPH_FLAG_MORPH = 1;
export const SKIN_MORPH_FLAG_SKIN = 2;
export const SKIN_MORPH_FLAG_BOUNDS = 4;

export const SKIN_MORPH_UNIFORM_BYTES = 16;

export function packSkinMorphUniforms({vertexCount, morphTargetCount = 0, boneCount = 0, flags = 7}) {
  const buf = new ArrayBuffer(SKIN_MORPH_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  u32[0] = vertexCount >>> 0;
  u32[1] = morphTargetCount >>> 0;
  u32[2] = boneCount >>> 0;
  u32[3] = flags >>> 0;
  return buf;
}

/** Order-preserving bijection f32 <-> u32 so unsigned atomicMin/atomicMax gives exact IEEE-754 f32 min/max! */
const _f32Scratch = new Float32Array(1);
const _u32Scratch = new Uint32Array(_f32Scratch.buffer);

export function floatToSortableU32(f) {
  _f32Scratch[0] = f;
  const u = _u32Scratch[0];
  return ((u & 0x80000000) !== 0 ? (~u) : (u ^ 0x80000000)) >>> 0;
}

export function sortableU32ToFloat(s) {
  const u = ((s & 0x80000000) !== 0 ? (s ^ 0x80000000) : (~s)) >>> 0;
  _u32Scratch[0] = u;
  return _f32Scratch[0];
}

/** Initial 6-u32 atomic AABB state: `[+inf, +inf, +inf, -inf, -inf, -inf]` in sortable-u32 form. */
export function makeInitialAtomicBounds() {
  return new Uint32Array([
    floatToSortableU32(Infinity),
    floatToSortableU32(Infinity),
    floatToSortableU32(Infinity),
    floatToSortableU32(-Infinity),
    floatToSortableU32(-Infinity),
    floatToSortableU32(-Infinity),
  ]);
}

/**
 * Pure JS reference oracle for fused morph + 4-bone linear-blend skinning + world AABB
 * so GPU compute output is verified against exact floating-point reference.
 */
export function cpuSkinMorphOracle({
  vertexCount,
  morphTargetCount,
  basePosNorm,
  morphDeltas,
  morphWeights,
  skinJoints,
  skinWeights,
  boneMatrices,
  flags = 7,
}) {
  const out = new Float32Array(vertexCount * 8);
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let v = 0; v < vertexCount; v++) {
    let px = basePosNorm[v * 8 + 0];
    let py = basePosNorm[v * 8 + 1];
    let pz = basePosNorm[v * 8 + 2];
    let nx = basePosNorm[v * 8 + 4];
    let ny = basePosNorm[v * 8 + 5];
    let nz = basePosNorm[v * 8 + 6];

    if (flags & SKIN_MORPH_FLAG_MORPH) {
      for (let t = 0; t < morphTargetCount; t++) {
        const w = morphWeights[t];
        if (w === 0) continue;
        const off = (t * vertexCount + v) * 8;
        px += morphDeltas[off + 0] * w;
        py += morphDeltas[off + 1] * w;
        pz += morphDeltas[off + 2] * w;
        nx += morphDeltas[off + 4] * w;
        ny += morphDeltas[off + 5] * w;
        nz += morphDeltas[off + 6] * w;
      }
    }

    if (flags & SKIN_MORPH_FLAG_SKIN) {
      const wSum =
        Math.abs(skinWeights[v * 4 + 0]) +
        Math.abs(skinWeights[v * 4 + 1]) +
        Math.abs(skinWeights[v * 4 + 2]) +
        Math.abs(skinWeights[v * 4 + 3]);
      if (wSum > 0) {
        let sx = 0, sy = 0, sz = 0;
        let snx = 0, sny = 0, snz = 0;
        for (let k = 0; k < 4; k++) {
          const w = skinWeights[v * 4 + k];
          if (w === 0) continue;
          const b = skinJoints[v * 4 + k] * 16;
          const m0 = boneMatrices[b + 0], m1 = boneMatrices[b + 1], m2 = boneMatrices[b + 2];
          const m4 = boneMatrices[b + 4], m5 = boneMatrices[b + 5], m6 = boneMatrices[b + 6];
          const m8 = boneMatrices[b + 8], m9 = boneMatrices[b + 9], m10 = boneMatrices[b + 10];
          const m12 = boneMatrices[b + 12], m13 = boneMatrices[b + 13], m14 = boneMatrices[b + 14];
          sx += (m0 * px + m4 * py + m8 * pz + m12) * w;
          sy += (m1 * px + m5 * py + m9 * pz + m13) * w;
          sz += (m2 * px + m6 * py + m10 * pz + m14) * w;
          snx += (m0 * nx + m4 * ny + m8 * nz) * w;
          sny += (m1 * nx + m5 * ny + m9 * nz) * w;
          snz += (m2 * nx + m6 * ny + m10 * nz) * w;
        }
        px = sx; py = sy; pz = sz;
        nx = snx; ny = sny; nz = snz;
      }
    }

    const nLen = Math.hypot(nx, ny, nz) || 1.0;
    out[v * 8 + 0] = px; out[v * 8 + 1] = py; out[v * 8 + 2] = pz; out[v * 8 + 3] = 1.0;
    out[v * 8 + 4] = nx / nLen; out[v * 8 + 5] = ny / nLen; out[v * 8 + 6] = nz / nLen; out[v * 8 + 7] = 0.0;

    if (px < minX) minX = px; if (py < minY) minY = py; if (pz < minZ) minZ = pz;
    if (px > maxX) maxX = px; if (py > maxY) maxY = py; if (pz > maxZ) maxZ = pz;
  }
  return {out, bounds: [minX, minY, minZ, maxX, maxY, maxZ]};
}

export const GPU_FUSED_SKIN_MORPH_WGSL = /* wgsl */ `
struct SkinMorphParams {
  vertex_count: u32,
  morph_target_count: u32,
  bone_count: u32,
  flags: u32,
}

@group(0) @binding(0) var<uniform> params: SkinMorphParams;
@group(0) @binding(1) var<storage, read> base_pos_norm: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> morph_deltas: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> morph_weights: array<f32>;
@group(0) @binding(4) var<storage, read> skin_joints: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> skin_weights: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> bone_matrices: array<mat4x4<f32>>;
@group(0) @binding(7) var<storage, read_write> out_pos_norm: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> world_bounds_atomic: array<atomic<u32>, 6>;

var<workgroup> wg_min: array<vec3<f32>, 64>;
var<workgroup> wg_max: array<vec3<f32>, 64>;

fn float_to_sortable_u32(f: f32) -> u32 {
  let u = bitcast<u32>(f);
  let mask = select(0x80000000u, 0xFFFFFFFFu, (u & 0x80000000u) != 0u);
  return u ^ mask;
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let v = gid.x;
  let is_active = v < params.vertex_count;
  var pos = vec3<f32>(0.0);
  var norm = vec3<f32>(0.0, 1.0, 0.0);

  if (is_active) {
    pos = base_pos_norm[v * 2u].xyz;
    norm = base_pos_norm[v * 2u + 1u].xyz;

    if ((params.flags & 1u) != 0u) {
      for (var t: u32 = 0u; t < params.morph_target_count; t = t + 1u) {
        let w = morph_weights[t];
        if (w != 0.0) {
          let base = (t * params.vertex_count + v) * 2u;
          pos += morph_deltas[base].xyz * w;
          norm += morph_deltas[base + 1u].xyz * w;
        }
      }
    }

    if ((params.flags & 2u) != 0u && params.bone_count > 0u) {
      let joints = skin_joints[v];
      let weights = skin_weights[v];
      let w_abs_sum = abs(weights.x) + abs(weights.y) + abs(weights.z) + abs(weights.w);
      if (w_abs_sum > 0.0) {
        let p4 = vec4<f32>(pos, 1.0);
        let n4 = vec4<f32>(norm, 0.0);
        var sp = vec3<f32>(0.0);
        var sn = vec3<f32>(0.0);
        if (weights.x != 0.0) {
          let m = bone_matrices[min(joints.x, params.bone_count - 1u)];
          sp += (m * p4).xyz * weights.x;
          sn += (m * n4).xyz * weights.x;
        }
        if (weights.y != 0.0) {
          let m = bone_matrices[min(joints.y, params.bone_count - 1u)];
          sp += (m * p4).xyz * weights.y;
          sn += (m * n4).xyz * weights.y;
        }
        if (weights.z != 0.0) {
          let m = bone_matrices[min(joints.z, params.bone_count - 1u)];
          sp += (m * p4).xyz * weights.z;
          sn += (m * n4).xyz * weights.z;
        }
        if (weights.w != 0.0) {
          let m = bone_matrices[min(joints.w, params.bone_count - 1u)];
          sp += (m * p4).xyz * weights.w;
          sn += (m * n4).xyz * weights.w;
        }
        pos = sp;
        norm = sn;
      }
    }

    let n_len = length(norm);
    if (n_len > 1e-6) { norm = norm / n_len; }
    out_pos_norm[v * 2u] = vec4<f32>(pos, 1.0);
    out_pos_norm[v * 2u + 1u] = vec4<f32>(norm, 0.0);
  }

  // Workgroup tree reduction -> 6 global atomics per 64 vertices (zero contention!)
  if ((params.flags & 4u) != 0u) {
    wg_min[lid.x] = select(vec3<f32>(1e30), pos, is_active);
    wg_max[lid.x] = select(vec3<f32>(-1e30), pos, is_active);
    workgroupBarrier();

    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
      if (lid.x < stride) {
        wg_min[lid.x] = min(wg_min[lid.x], wg_min[lid.x + stride]);
        wg_max[lid.x] = max(wg_max[lid.x], wg_max[lid.x + stride]);
      }
      workgroupBarrier();
    }

    if (lid.x == 0u && wg_min[0].x <= wg_max[0].x) {
      atomicMin(&world_bounds_atomic[0], float_to_sortable_u32(wg_min[0].x));
      atomicMin(&world_bounds_atomic[1], float_to_sortable_u32(wg_min[0].y));
      atomicMin(&world_bounds_atomic[2], float_to_sortable_u32(wg_min[0].z));
      atomicMax(&world_bounds_atomic[3], float_to_sortable_u32(wg_max[0].x));
      atomicMax(&world_bounds_atomic[4], float_to_sortable_u32(wg_max[0].y));
      atomicMax(&world_bounds_atomic[5], float_to_sortable_u32(wg_max[0].z));
    }
  }
}
`;
