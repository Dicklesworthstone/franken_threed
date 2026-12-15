/**
 * PARITY-SAFE H2 Zero-Upload GPU Compute Marching Cubes / Tetrahedra +
 * Workgroup Prefix-Sum Compaction -> `DrawIndirect` (`tools/ingest/gpu_marching_cubes_compute.mjs`).
 *
 * Evaluates animated metaball scalar density & gradient normals on GPU,
 * polygonizes active cells via watertight 6-tetrahedra cube decomposition,
 * compacts vertices using workgroup-shared prefix sum + 1 atomic per workgroup
 * directly into `DrawIndirectArgs` (`[vertexCount, 1, 0, 0]`), with ZERO
 * per-frame CPU-to-GPU geometry uploads or CPU readbacks.
 */

export const MC_GRID_UNIFORM_BYTES = 32;
export const MC_DRAW_INDIRECT_BYTES = 16;

export function packMcGridUniforms({
  gridDim = 16,
  isoLevel = 1.0,
  ballCount = 4,
  maxVertices = 65536,
  domainMin = -1.0,
  domainMax = 1.0,
}) {
  const buf = new ArrayBuffer(MC_GRID_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = gridDim >>> 0;
  u32[1] = ballCount >>> 0;
  u32[2] = maxVertices >>> 0;
  u32[3] = 0;
  f32[4] = isoLevel;
  f32[5] = domainMin;
  f32[6] = domainMax;
  f32[7] = (domainMax - domainMin) / Math.max(gridDim - 1, 1);
  return buf;
}

/**
 * Pass 1: Evaluate 3D metaball scalar field + analytical gradient normals on GPU.
 * Each ball is `vec4<f32>(cx, cy, cz, strength)`.
 * Output `field_grad[idx] = vec4<f32>(grad_x, grad_y, grad_z, density)`.
 */
export const MC_SCALAR_FIELD_WGSL = /* wgsl */ `
struct McParams {
  grid_dim: u32,
  ball_count: u32,
  max_vertices: u32,
  _pad0: u32,
  iso_level: f32,
  domain_min: f32,
  domain_max: f32,
  cell_size: f32,
}

@group(0) @binding(0) var<uniform> params: McParams;
@group(0) @binding(1) var<storage, read> balls: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> field_grad: array<vec4<f32>>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.grid_dim;
  if (gid.x >= n || gid.y >= n || gid.z >= n) { return; }
  let p = vec3<f32>(params.domain_min) + vec3<f32>(gid) * params.cell_size;

  var density = 0.0;
  var grad = vec3<f32>(0.0);
  for (var b: u32 = 0u; b < params.ball_count; b = b + 1u) {
    let ball = balls[b];
    let d = p - ball.xyz;
    let r2 = dot(d, d) + 1e-4;
    let inv_r2 = 1.0 / r2;
    density += ball.w * inv_r2;
    // Analytical outward normal points opposite density gradient (-df/dp = +2 * w * d / r^4)
    grad += d * (2.0 * ball.w * inv_r2 * inv_r2);
  }
  let idx = (gid.z * n + gid.y) * n + gid.x;
  field_grad[idx] = vec4<f32>(grad, density);
}
`;

/**
 * Pass 2: Watertight Marching Tetrahedra + Workgroup Prefix-Sum Compaction ->
 * `DrawIndirectArgs` (`[vertexCount, instanceCount=1, firstVertex=0, firstInstance=0]`).
 *
 * Each cube `(x, y, z)` decomposes into 6 conforming tetrahedra sharing the
 * main body diagonal `(0,0,0) -> (1,1,1)`. Each tetrahedron emits 0, 1, or 2
 * triangles (0, 3, or 6 vertices). Workgroup shared memory computes an exact
 * prefix sum across all 64 cubes in the workgroup, then performs a SINGLE
 * global `atomicAdd(&draw_indirect[0], wg_total_verts)` before writing packed
 * `(position, unit_normal)` vertices into `out_vertices`.
 */
export const MC_TETRA_EMIT_INDIRECT_WGSL = /* wgsl */ `
struct McParams {
  grid_dim: u32,
  ball_count: u32,
  max_vertices: u32,
  _pad0: u32,
  iso_level: f32,
  domain_min: f32,
  domain_max: f32,
  cell_size: f32,
}

@group(0) @binding(0) var<uniform> params: McParams;
@group(0) @binding(1) var<storage, read> field_grad: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> draw_indirect: array<atomic<u32>, 4>;
@group(0) @binding(3) var<storage, read_write> out_vertices: array<vec4<f32>>;

var<workgroup> wg_counts: array<u32, 64>;
var<workgroup> wg_offsets: array<u32, 64>;
var<workgroup> wg_base_vertex: u32;

// 8 cube corner offsets: bit0=x, bit1=y, bit2=z
fn corner_offset(c: u32) -> vec3<u32> {
  return vec3<u32>(c & 1u, (c >> 1u) & 1u, (c >> 2u) & 1u);
}

// 6 conforming Kuhn tetrahedra partitioning a unit cube along diagonal 0 -> 7
fn tet_corners(t: u32) -> vec4<u32> {
  switch (t) {
    case 0u: { return vec4<u32>(0u, 5u, 1u, 7u); }
    case 1u: { return vec4<u32>(0u, 1u, 3u, 7u); }
    case 2u: { return vec4<u32>(0u, 3u, 2u, 7u); }
    case 3u: { return vec4<u32>(0u, 2u, 6u, 7u); }
    case 4u: { return vec4<u32>(0u, 6u, 4u, 7u); }
    default: { return vec4<u32>(0u, 4u, 5u, 7u); }
  }
}

fn tet_vertex_count(m: u32) -> u32 {
  let bits = countOneBits(m);
  if (bits == 0u || bits == 4u) { return 0u; }
  if (bits == 1u || bits == 3u) { return 3u; }
  return 6u;
}

struct InterpVert {
  pos: vec3<f32>,
  norm: vec3<f32>,
}

fn interp_edge(p0: vec3<f32>, fg0: vec4<f32>, p1: vec3<f32>, fg1: vec4<f32>) -> InterpVert {
  let denom = fg1.w - fg0.w;
  let t = clamp(select(0.5, (params.iso_level - fg0.w) / denom, abs(denom) > 1e-6), 0.0, 1.0);
  let pos = mix(p0, p1, t);
  let g = mix(fg0.xyz, fg1.xyz, t);
  let glen = length(g);
  let norm = select(vec3<f32>(0.0, 1.0, 0.0), g / glen, glen > 1e-6);
  return InterpVert(pos, norm);
}

fn write_vert(slot: u32, v: InterpVert) {
  let safe_max = (params.max_vertices / 3u) * 3u;
  if (slot < safe_max) {
    out_vertices[slot * 2u] = vec4<f32>(v.pos, 1.0);
    out_vertices[slot * 2u + 1u] = vec4<f32>(v.norm, 0.0);
  }
}

// Guarantees consistent outward CCW triangle winding matching analytical outward normals.
fn write_tri(slot: u32, a: InterpVert, b: InterpVert, c: InterpVert) {
  let face_n = cross(b.pos - a.pos, c.pos - a.pos);
  let avg_n = a.norm + b.norm + c.norm;
  if (dot(face_n, avg_n) < 0.0) {
    write_vert(slot, a);
    write_vert(slot + 1u, c);
    write_vert(slot + 2u, b);
  } else {
    write_vert(slot, a);
    write_vert(slot + 1u, b);
    write_vert(slot + 2u, c);
  }
}

@compute @workgroup_size(4, 4, 4)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32,
) {
  let n = params.grid_dim;
  let cells = select(0u, n - 1u, n >= 2u);
  let is_active = gid.x < cells && gid.y < cells && gid.z < cells;

  var c_pos: array<vec3<f32>, 8>;
  var c_fg: array<vec4<f32>, 8>;
  var local_verts = 0u;

  if (is_active) {
    for (var c: u32 = 0u; c < 8u; c = c + 1u) {
      let cc = gid + corner_offset(c);
      c_pos[c] = vec3<f32>(params.domain_min) + vec3<f32>(cc) * params.cell_size;
      c_fg[c] = field_grad[(cc.z * n + cc.y) * n + cc.x];
    }
    for (var t: u32 = 0u; t < 6u; t = t + 1u) {
      let tc = tet_corners(t);
      let m = (select(0u, 1u, c_fg[tc.x].w >= params.iso_level))
            | (select(0u, 2u, c_fg[tc.y].w >= params.iso_level))
            | (select(0u, 4u, c_fg[tc.z].w >= params.iso_level))
            | (select(0u, 8u, c_fg[tc.w].w >= params.iso_level));
      local_verts += tet_vertex_count(m);
    }
  }

  // Workgroup exclusive prefix sum + single global atomic reservation
  wg_counts[lidx] = local_verts;
  workgroupBarrier();
  if (lidx == 0u) {
    var sum = 0u;
    for (var i: u32 = 0u; i < 64u; i = i + 1u) {
      wg_offsets[i] = sum;
      sum += wg_counts[i];
    }
    let safe_max = (params.max_vertices / 3u) * 3u;
    if (sum > 0u) {
      wg_base_vertex = atomicAdd(&draw_indirect[0], sum);
      atomicMin(&draw_indirect[0], safe_max);
    } else {
      wg_base_vertex = 0u;
    }
    atomicStore(&draw_indirect[1], 1u); // instanceCount = 1
  }
  workgroupBarrier();

  if (!is_active || local_verts == 0u) { return; }

  var cursor = wg_base_vertex + wg_offsets[lidx];
  for (var t: u32 = 0u; t < 6u; t = t + 1u) {
    let tc = tet_corners(t);
    var idx_arr = array<u32, 4>(tc.x, tc.y, tc.z, tc.w);
    var inside_idx = array<u32, 4>(0u, 0u, 0u, 0u);
    var outside_idx = array<u32, 4>(0u, 0u, 0u, 0u);
    var nin = 0u;
    var nout = 0u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
      let ci = idx_arr[k];
      if (c_fg[ci].w >= params.iso_level) {
        inside_idx[nin] = ci;
        nin += 1u;
      } else {
        outside_idx[nout] = ci;
        nout += 1u;
      }
    }

    if (nin == 1u) {
      let i0 = inside_idx[0];
      let v0 = interp_edge(c_pos[i0], c_fg[i0], c_pos[outside_idx[0]], c_fg[outside_idx[0]]);
      let v1 = interp_edge(c_pos[i0], c_fg[i0], c_pos[outside_idx[1]], c_fg[outside_idx[1]]);
      let v2 = interp_edge(c_pos[i0], c_fg[i0], c_pos[outside_idx[2]], c_fg[outside_idx[2]]);
      write_tri(cursor, v0, v1, v2);
      cursor += 3u;
    } else if (nin == 3u) {
      let o0 = outside_idx[0];
      // Every tetrahedron must evaluate a shared edge inside-to-outside.
      // Reversing the operands can round the same intersection differently.
      let v0 = interp_edge(c_pos[inside_idx[0]], c_fg[inside_idx[0]], c_pos[o0], c_fg[o0]);
      let v1 = interp_edge(c_pos[inside_idx[2]], c_fg[inside_idx[2]], c_pos[o0], c_fg[o0]);
      let v2 = interp_edge(c_pos[inside_idx[1]], c_fg[inside_idx[1]], c_pos[o0], c_fg[o0]);
      write_tri(cursor, v0, v1, v2);
      cursor += 3u;
    } else if (nin == 2u) {
      let i0 = inside_idx[0]; let i1 = inside_idx[1];
      let o0 = outside_idx[0]; let o1 = outside_idx[1];
      let v00 = interp_edge(c_pos[i0], c_fg[i0], c_pos[o0], c_fg[o0]);
      let v01 = interp_edge(c_pos[i0], c_fg[i0], c_pos[o1], c_fg[o1]);
      let v10 = interp_edge(c_pos[i1], c_fg[i1], c_pos[o0], c_fg[o0]);
      let v11 = interp_edge(c_pos[i1], c_fg[i1], c_pos[o1], c_fg[o1]);
      write_tri(cursor, v00, v01, v11);
      write_tri(cursor + 3u, v00, v11, v10);
      cursor += 6u;
    }
  }
}
`;
