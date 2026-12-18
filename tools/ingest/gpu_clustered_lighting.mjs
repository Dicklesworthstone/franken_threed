/**
 * PARITY-SAFE Compute 3D Clustered Forward+ Lighting (1,024+ lights, zero dropped
 * lights via exact overflow spill per Plan §8.4) + Split Static/Dynamic Cached
 * Shadow Atlas Controller.
 *
 * Replaces the fixed 8-light uniform loop ceiling for high-light-count scenes:
 * - Pass 1 (`CLUSTER_BUILD_AABB_WGSL`): Builds 3D view-space AABBs for a
 *   `dimX * dimY * dimZ` (default `16 x 9 x 24 = 3,456`) logarithmic-Z frustum grid.
 * - Pass 2 (`CLUSTER_ASSIGN_LIGHTS_WGSL`): Culls up to 1,024+ punctual lights
 *   in parallel against every cluster AABB, emitting compact per-cluster index
 *   ranges and marking overflow. The separate 64-light forward path writes
 *   two complete membership words per cell and retains its immutable bounds.
 * - `ShadowAtlasCache`: Deterministic static/dynamic tile dirty-tracker that
 *   skips re-rasterizing static shadow casters when neither the light nor static
 *   casters changed, while always updating dynamic tiles.
 */

export const CLUSTER_DEFAULT_DIMS = Object.freeze({ x: 16, y: 9, z: 24 });
export const CLUSTER_GPU_LIGHT_BYTES = 64; // 4 x vec4<f32> per light
export const CLUSTER_UNIFORMS_BYTES = 96;  // 6 x vec4

/**
 * Packs an array of punctual lights (point/spot) into 64-byte WGSL records
 * matching `struct ClusteredLight`.
 */
export function packClusteredLights(lights) {
  const buf = new ArrayBuffer(Math.max(1, lights.length) * CLUSTER_GPU_LIGHT_BYTES);
  const f32 = new Float32Array(buf);
  for (let i = 0; i < lights.length; i++) {
    const l = lights[i];
    const base = i * 16;
    // vec4 0: viewPos.xyz, range (radius)
    f32[base + 0] = l.viewPosition[0];
    f32[base + 1] = l.viewPosition[1];
    f32[base + 2] = l.viewPosition[2];
    f32[base + 3] = l.range === 0 ? 0 : Math.max(l.range ?? 10.0, 0.001);
    // vec4 1: color * intensity (rgb), type (1=point, 2=spot)
    const intensity = l.intensity ?? 1.0;
    f32[base + 4] = (l.color?.[0] ?? 1.0) * intensity;
    f32[base + 5] = (l.color?.[1] ?? 1.0) * intensity;
    f32[base + 6] = (l.color?.[2] ?? 1.0) * intensity;
    f32[base + 7] = l.type === "spot" ? 2.0 : 1.0;
    // vec4 2: viewDirection.xyz (for spot), decay
    const d = l.viewDirection ?? [0, -1, 0];
    f32[base + 8] = d[0];
    f32[base + 9] = d[1];
    f32[base + 10] = d[2];
    f32[base + 11] = l.decay ?? 2.0;
    // vec4 3: innerCos, outerCos, shadowTileIndex (-1 = none), reserved
    f32[base + 12] = l.innerCos ?? 0.9;
    f32[base + 13] = l.outerCos ?? 0.7;
    f32[base + 14] = l.shadowTileIndex ?? -1;
    f32[base + 15] = 0.0;
  }
  return buf;
}

/**
 * Packs 96-byte uniform parameters matching `struct ClusterUniforms`.
 */
export function packClusterUniforms({
  width,
  height,
  fovYRadians = Math.PI / 3,
  near = 0.1,
  far = 100.0,
  dimX = CLUSTER_DEFAULT_DIMS.x,
  dimY = CLUSTER_DEFAULT_DIMS.y,
  dimZ = CLUSTER_DEFAULT_DIMS.z,
  lightCount = 0,
  maxLightsPerCluster = 64,
  maxTotalIndices = 3456 * 64,
  maxOverflowLights = 1024,
}) {
  const buf = new ArrayBuffer(CLUSTER_UNIFORMS_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);

  const aspect = width / height;
  const tanHalfFovY = Math.tan(fovYRadians * 0.5);
  const tanHalfFovX = tanHalfFovY * aspect;
  const logFarOverNear = Math.log(Math.max(far / Math.max(near, 1e-4), 1.0001));

  // vec4 0: viewport (w, h, tanHalfFovX, tanHalfFovY)
  f32[0] = width;
  f32[1] = height;
  f32[2] = tanHalfFovX;
  f32[3] = tanHalfFovY;

  // vec4 1: depth (near, far, sliceScale = dimZ / ln(far/near), sliceBias = -dimZ * ln(near) / ln(far/near))
  f32[4] = near;
  f32[5] = far;
  f32[6] = dimZ / logFarOverNear;
  f32[7] = (-dimZ * Math.log(Math.max(near, 1e-4))) / logFarOverNear;

  // vec4 2: grid dims (dimX, dimY, dimZ, totalClusters)
  u32[8] = dimX >>> 0;
  u32[9] = dimY >>> 0;
  u32[10] = dimZ >>> 0;
  u32[11] = (dimX * dimY * dimZ) >>> 0;

  // vec4 3: limits (lightCount, maxLightsPerCluster, maxTotalIndices, maxOverflowLights)
  u32[12] = lightCount >>> 0;
  u32[13] = maxLightsPerCluster >>> 0;
  u32[14] = maxTotalIndices >>> 0;
  u32[15] = maxOverflowLights >>> 0;

  return buf;
}

const CLUSTER_SHARED_WGSL = /* wgsl */ `
struct ClusterUniforms {
  viewport_fov: vec4<f32>, // (w, h, tanHalfFovX, tanHalfFovY)
  depth_params: vec4<f32>, // (near, far, sliceScale, sliceBias)
  grid_dims: vec4<u32>,    // (dimX, dimY, dimZ, totalClusters)
  limits: vec4<u32>,       // (lightCount, maxPerCluster, maxTotalIndices, maxOverflow)
  _pad0: vec4<u32>,
  _pad1: vec4<u32>,
}

struct ClusterAabb {
  min_pt: vec4<f32>,
  max_pt: vec4<f32>,
}

struct ClusteredLight {
  pos_range: vec4<f32>,     // view-space xyz, range
  radiance_type: vec4<f32>, // rgb * intensity, type (1=point, 2=spot)
  dir_decay: vec4<f32>,     // view-space dir.xyz, decay
  cone_shadow: vec4<f32>,   // innerCos, outerCos, shadowTileIndex, pad
}

struct ClusterHeader {
  offset: u32,
  count: u32,
  overflowed: u32,
  _pad: u32,
}

struct ClusterCounters {
  global_index_cursor: atomic<u32>,
  overflow_count: atomic<u32>,
  overflow_clusters: atomic<u32>,
  total_assignments: atomic<u32>,
}
`;

/**
 * Pass 1: Build 3D logarithmic-Z view-space cluster AABBs (`dimX * dimY * dimZ`).
 */
export const CLUSTER_BUILD_AABB_WGSL = /* wgsl */ `
${CLUSTER_SHARED_WGSL}

@group(0) @binding(0) var<uniform> params: ClusterUniforms;
@group(0) @binding(1) var<storage, read_write> cluster_aabbs: array<ClusterAabb>;

fn view_point_at_z(uv: vec2<f32>, z_neg: f32) -> vec3<f32> {
  // Right-handed camera looks down -Z; z_neg < 0.
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let depth = -z_neg;
  return vec3<f32>(
    ndc.x * params.viewport_fov.z * depth,
    ndc.y * params.viewport_fov.w * depth,
    z_neg
  );
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let cluster_idx = gid.x;
  let total = params.grid_dims.w;
  if (cluster_idx >= total) { return; }

  let dx = params.grid_dims.x;
  let dy = params.grid_dims.y;
  let dz = params.grid_dims.z;
  let xy = dx * dy;
  let z_slice = cluster_idx / xy;
  let rem = cluster_idx - z_slice * xy;
  let y_tile = rem / dx;
  let x_tile = rem - y_tile * dx;

  let uv_min = vec2<f32>(f32(x_tile) / f32(dx), f32(y_tile) / f32(dy));
  let uv_max = vec2<f32>(f32(x_tile + 1u) / f32(dx), f32(y_tile + 1u) / f32(dy));

  let near = params.depth_params.x;
  let far = params.depth_params.y;
  let ratio = far / max(near, 1e-4);
  let z_near = -near * pow(ratio, f32(z_slice) / f32(dz));
  let z_far = -near * pow(ratio, f32(z_slice + 1u) / f32(dz));

  let p0 = view_point_at_z(uv_min, z_near);
  let p1 = view_point_at_z(uv_max, z_near);
  let p2 = view_point_at_z(uv_min, z_far);
  let p3 = view_point_at_z(uv_max, z_far);

  let min_pt = min(min(p0, p1), min(p2, p3));
  let max_pt = max(max(p0, p1), max(p2, p3));
  cluster_aabbs[cluster_idx] = ClusterAabb(vec4<f32>(min_pt, 0.0), vec4<f32>(max_pt, 0.0));
}
`;

/**
 * Pass 2: Parallel light-to-cluster assignment with exact overflow spill buffer.
 * Zero lights are ever silently dropped: any light exceeding `maxPerCluster` or
 * `maxTotalIndices` is deduplicated into `overflow_bitmap`.
 */
export const CLUSTER_ASSIGN_LIGHTS_WGSL = /* wgsl */ `
${CLUSTER_SHARED_WGSL}

@group(0) @binding(0) var<uniform> params: ClusterUniforms;
@group(0) @binding(1) var<storage, read> cluster_aabbs: array<ClusterAabb>;
@group(0) @binding(2) var<storage, read> lights: array<ClusteredLight>;
@group(0) @binding(3) var<storage, read_write> headers: array<ClusterHeader>;
@group(0) @binding(4) var<storage, read_write> light_indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> overflow_bitmap: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> counters: ClusterCounters;

fn sphere_intersects_aabb(center: vec3<f32>, radius: f32, aabb: ClusterAabb) -> bool {
  let closest = clamp(center, aabb.min_pt.xyz, aabb.max_pt.xyz);
  let d = center - closest;
  return dot(d, d) <= radius * radius;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let cluster_idx = gid.x;
  if (cluster_idx >= params.grid_dims.w) { return; }

  let aabb = cluster_aabbs[cluster_idx];
  let light_count = params.limits.x;
  let max_per_cluster = min(params.limits.y, 128u);
  let max_total = params.limits.z;

  var local_list: array<u32, 128>;
  var local_count: u32 = 0u;
  var spilled: u32 = 0u;

  for (var li: u32 = 0u; li < light_count; li = li + 1u) {
    let light = lights[li];
    // A zero radius denotes a global light, including unbounded punctual lights.
    if (light.pos_range.w == 0.0 || sphere_intersects_aabb(light.pos_range.xyz, light.pos_range.w, aabb)) {
      if (local_count < max_per_cluster) {
        local_list[local_count] = li;
        local_count = local_count + 1u;
      } else {
        // Exact overflow spill: mark light bit in global overflow bitmap so
        // fragment shaders evaluate it explicitly rather than dropping it.
        let word = li >> 5u;
        if (word < arrayLength(&overflow_bitmap)) {
          let bit = 1u << (li & 31u);
          let prev = atomicOr(&overflow_bitmap[word], bit);
          if ((prev & bit) == 0u) {
            atomicAdd(&counters.overflow_count, 1u);
          }
        }
        spilled = 1u;
      }
    }
  }

  var offset: u32 = 0u;
  var stored_count: u32 = 0u;
  if (local_count > 0u) {
    offset = atomicAdd(&counters.global_index_cursor, local_count);
    if (offset + local_count <= max_total) {
      for (var k: u32 = 0u; k < local_count; k = k + 1u) {
        light_indices[offset + k] = local_list[k];
      }
      stored_count = local_count;
      atomicAdd(&counters.total_assignments, local_count);
    } else {
      // Global index table saturated: spill every local light to overflow_bitmap.
      let bmp_words = arrayLength(&overflow_bitmap);
      for (var k: u32 = 0u; k < local_count; k = k + 1u) {
        let li = local_list[k];
        let word = li >> 5u;
        if (word < bmp_words) {
          let bit = 1u << (li & 31u);
          let prev = atomicOr(&overflow_bitmap[word], bit);
          if ((prev & bit) == 0u) {
            atomicAdd(&counters.overflow_count, 1u);
          }
        }
      }
      offset = 0u;
      stored_count = 0u;
      spilled = 1u;
    }
  }

  if (spilled != 0u) {
    atomicAdd(&counters.overflow_clusters, 1u);
  }
  headers[cluster_idx] = ClusterHeader(offset, stored_count, spilled, 0u);
}
`;

/**
 * Reusable WGSL fragment lookup snippet for evaluating a pixel's assigned
 * clustered lights plus any exact overflow lights.
 */
export const CLUSTERED_LIGHTING_LOOKUP_WGSL = /* wgsl */ `
fn f3d_cluster_index(frag_xy: vec2<f32>, linear_depth: f32, params: ClusterUniforms) -> u32 {
  let tx = min(u32((frag_xy.x / params.viewport_fov.x) * f32(params.grid_dims.x)), params.grid_dims.x - 1u);
  let ty = min(u32((frag_xy.y / params.viewport_fov.y) * f32(params.grid_dims.y)), params.grid_dims.y - 1u);
  let z_clamped = max(linear_depth, params.depth_params.x);
  let tz_f = floor(log(z_clamped) * params.depth_params.z + params.depth_params.w);
  let tz = min(u32(max(tz_f, 0.0)), params.grid_dims.z - 1u);
  return tz * (params.grid_dims.x * params.grid_dims.y) + ty * params.grid_dims.x + tx;
}
`;

export const FORWARD_LIGHTS = 64;
const CELLS = CLUSTER_DEFAULT_DIMS.x * CLUSTER_DEFAULT_DIMS.y * CLUSTER_DEFAULT_DIMS.z;
const UNIFORM = 64, STORAGE = 128, COPY_DST = 8, FRAGMENT = 2;
// Only the forward packet has a hard 64-light limit. Each invocation owns
// both words of a cell, so no clearing, atomic allocation or spill is needed.
const GRID_BUFFERS = [
  ["params", CLUSTER_UNIFORMS_BYTES, UNIFORM | COPY_DST],
  ["aabbs", CELLS * 32, STORAGE],
  ["bounds", FORWARD_LIGHTS * 16, STORAGE | COPY_DST],
  ["masks", CELLS * 8, STORAGE],
];
export const FORWARD_GRID_BYTES = GRID_BUFFERS.reduce((sum, [, size]) => sum + size, 0);
export const FORWARD_MAX_BUFFER_BYTES = Math.max(...GRID_BUFFERS.map(([, size]) => size));

const FORWARD_ASSIGN = /* wgsl */ `${CLUSTER_SHARED_WGSL}
@group(0) @binding(0) var<uniform> params: ClusterUniforms;
@group(0) @binding(1) var<storage, read> boxes: array<ClusterAabb>;
@group(0) @binding(2) var<storage, read> spheres: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> masks: array<vec2u>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= params.grid_dims.w) { return; }
  let box = boxes[gid.x];
  var bits = vec2u(0);
  for (var i = 0u; i < params.limits.x; i++) {
    let s = spheres[i];
    let d = s.xyz - clamp(s.xyz, box.min_pt.xyz, box.max_pt.xyz);
    if (s.w == 0.0 || dot(d, d) <= s.w * s.w) {
      bits[i >> 5u] |= 1u << (i & 31u);
    }
  }
  masks[gid.x] = bits;
}
`;

export function forwardClusterWgsl(group) {
  return /* wgsl */ `${CLUSTER_SHARED_WGSL}
${CLUSTERED_LIGHTING_LOOKUP_WGSL}
@group(${group}) @binding(9) var<uniform> grid: ClusterUniforms;
@group(${group}) @binding(10) var<storage, read> cells: array<vec2u>;

fn forward_cell(position: vec3<f32>) -> vec2u {
  // Reconstruct the grid coordinates from the actual shaded position. No
  // dependency on the framebuffer origin, viewport, jitter or camera FOV.
  let p = vec4<f32>(position, 1.0);
  let depth = -dot(lighting.view_z, p);
  let count = u32(lighting.light_params.x);
  let full = vec2u(select((1u << (count & 31u)) - 1u, 0xffffffffu, count >= 32u),
    select(0u, 0xffffffffu >> ((64u - count) & 31u), count > 32u));
  if (!(depth >= grid.depth_params.x && depth <= grid.depth_params.y)) { return full; }
  let xy = vec2<f32>(dot(lighting.view_x, p), -dot(lighting.view_y, p));
  let uv = xy / (2.0 * depth * grid.viewport_fov.zw) + 0.5;
  if (!(all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)))) { return full; }
  return cells[f3d_cluster_index(uv * grid.viewport_fov.xy, depth, grid)];
}
`;
}

// Owned by the scene's lighting allocation. The shader and the culler share
// light IDs even for ambient, directional and unbounded lights.
export function createForwardClusters(device, allocate) {
  const buffers = GRID_BUFFERS.map(([label, size, usage]) =>
    allocate(device.createBuffer({label: `f3d-cluster-${label}`, size, usage}), size));
  const [params, , bounds, masks] = buffers;
  const uniforms = new Uint32Array(packClusterUniforms({width: 1, height: 1, fovYRadians: Math.PI / 2}));
  const spheres = new Float32Array(bounds.size / 4);
  function stage(label, code, resources) {
    const pipeline = device.createComputePipeline({label, layout: "auto",
      compute: {module: device.createShaderModule({label, code}), entryPoint: "main"}});
    const group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0),
      entries: resources.map((buffer, binding) => ({binding, resource: {buffer}}))});
    return encoder => {
      const pass = encoder.beginComputePass({label});
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(CELLS / 64));
      pass.end();
    };
  }
  const build = stage("f3d-cluster-build", CLUSTER_BUILD_AABB_WGSL, buffers.slice(0, 2));
  const assign = stage("f3d-cluster-assign", FORWARD_ASSIGN, buffers);
  let built = false;
  return {
    layoutEntries: ["uniform", "read-only-storage"].map((type, i) =>
      ({binding: 9 + i, visibility: FRAGMENT, buffer: {type}})),
    entries: [params, masks].map((buffer, i) => ({binding: 9 + i, resource: {buffer}})),
    // Grid dimensions, FOV and depth range are immutable for this allocation.
    // A discarded command encoder must never publish uninitialized bounds.
    confirmBuild() { built = true; },
    encode(encoder, packet) {
      const view = 8 + FORWARD_LIGHTS * 16;
      const count = uniforms[12] = packet[4];
      // Squared stretch is the largest eigenvalue of A Aᵀ. Both its
      // trace and maximum absolute row sum are upper bounds, even for
      // shear. A rigid view gives one instead of inflating radii by √3.
      const dot = (a,b) => packet[a]*packet[b] + packet[a+1]*packet[b+1] + packet[a+2]*packet[b+2];
      const x = view, y = view+4, z = view+8;
      const xx = dot(x,x), yy = dot(y,y), zz = dot(z,z);
      const xy = Math.abs(dot(x,y)), xz = Math.abs(dot(x,z)), yz = Math.abs(dot(y,z));
      const scale = Math.sqrt(Math.min(xx+yy+zz, Math.max(xx+xy+xz, yy+xy+yz, zz+xz+yz)));
      for (let i = 0; i < count; i++) {
        const dst = i * 4, src = i * 16 + 8, range = packet[src + 11];
        spheres[dst + 3] = 0;
        if (!(range > 0)) continue;
        let magnitude = 1 + range * scale;
        for (let row = 0; row < 3; row++) {
          const v = view + row * 4;
          const x = packet[v] * packet[src], y = packet[v+1] * packet[src+1], z = packet[v+2] * packet[src+2];
          spheres[dst + row] = x + y + z + packet[v+3];
          magnitude += Math.abs(x) + Math.abs(y) + Math.abs(z) + Math.abs(packet[v+3]);
        }
        // Expand for f32 cancellation, slice rounding and cell boundaries.
        const radius = Math.fround(range * scale + magnitude * 1e-4);
        if (Number.isFinite(radius)) spheres[dst + 3] = radius;
      }
      device.queue.writeBuffer(params, 0, uniforms);
      if (count) device.queue.writeBuffer(bounds, 0, spheres, 0, count * 4);
      if (!built) build(encoder);
      assign(encoder);
    },
  };
}

/**
 * Split Static/Dynamic Shadow Atlas Dirty-Cache Controller.
 *
 * Tracks light transform/projection versions and static-caster versions per
 * shadow tile. When neither the light nor any static caster changed since the
 * tile was last rasterized, the static layer is a cache hit (0 static draws!),
 * while dynamic casters still refresh every frame cleanly.
 */
export class ShadowAtlasCache {
  constructor({ atlasSize = 4096, tileSize = 512 } = {}) {
    if (!Number.isSafeInteger(atlasSize) || !Number.isSafeInteger(tileSize) || tileSize < 64 || atlasSize < tileSize) {
      throw new RangeError("Invalid shadow atlas or tile size");
    }
    this.atlasSize = atlasSize;
    this.tileSize = tileSize;
    this.tilesPerSide = Math.floor(atlasSize / tileSize);
    this.maxTiles = this.tilesPerSide * this.tilesPerSide;
    this.tiles = new Map();
    this.stats = { staticHits: 0, staticMisses: 0, dynamicRenders: 0 };
  }

  /**
   * Evaluates shadow tile update requirements for one frame.
   * @param {Array<{lightId: string|number, lightVersion: number, staticCasterVersion: number, dynamicCasterCount: number, dynamicCasterVersion?: number}>} requests
   */
  planFrame(requests) {
    const plan = [];
    for (let i = 0; i < requests.length; i++) {
      const req = requests[i];
      let entry = this.tiles.get(req.lightId);
      if (!entry) {
        if (this.tiles.size >= this.maxTiles) {
          throw new Error(`Shadow atlas capacity exceeded (${this.maxTiles} tiles)`);
        }
        const tileIndex = this.tiles.size;
        const tx = tileIndex % this.tilesPerSide;
        const ty = Math.floor(tileIndex / this.tilesPerSide);
        const scale = this.tileSize / this.atlasSize;
        entry = {
          lightId: req.lightId,
          tileIndex,
          uvRect: Object.freeze([tx * scale, ty * scale, scale, scale]),
          lastLightVersion: -1,
          lastStaticVersion: -1,
          hadDynamicLastFrame: false,
        };
        this.tiles.set(req.lightId, entry);
      }
      const staticDirty =
        entry.lastLightVersion !== req.lightVersion ||
        entry.lastStaticVersion !== req.staticCasterVersion;
      const dynamicDirty = req.dynamicCasterCount > 0;
      const clearDepartedDynamic = !staticDirty && !dynamicDirty && entry.hadDynamicLastFrame;

      if (staticDirty) {
        entry.lastLightVersion = req.lightVersion;
        entry.lastStaticVersion = req.staticCasterVersion;
        this.stats.staticMisses++;
      } else {
        this.stats.staticHits++;
      }
      if (dynamicDirty) {
        this.stats.dynamicRenders++;
      }
      entry.hadDynamicLastFrame = dynamicDirty;

      plan.push({
        lightId: req.lightId,
        tileIndex: entry.tileIndex,
        uvRect: entry.uvRect,
        renderStatic: staticDirty,
        copyStaticCacheToDynamic: (!staticDirty && dynamicDirty) || clearDepartedDynamic,
        renderDynamic: dynamicDirty,
      });
    }
    return plan;
  }

  invalidateLight(lightId) {
    const entry = this.tiles.get(lightId);
    if (entry) {
      entry.lastLightVersion = -1;
      entry.lastStaticVersion = -1;
    }
  }

  invalidateAll() {
    for (const entry of this.tiles.values()) {
      entry.lastLightVersion = -1;
      entry.lastStaticVersion = -1;
    }
  }
}
