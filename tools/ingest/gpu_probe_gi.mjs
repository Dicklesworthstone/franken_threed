/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) Production
 * BVH-Free Off-Screen Infinite-Bounce Hardware-Rasterized Mini-Cube G-Buffer
 * Probe GI Engine (`F3D-VQ2.17`, winner of `F3D-VQ2.16` head-to-head benchmark).
 *
 * Architecture (100% Core WebGPU 1.0, 0 fragment-stage storage atomics,
 * 0 texture-formats-tier1 compute writes, 0 build-time scene evaluator,
 * 0 GPU BVH, Plan §4.8 compliant for dynamic/network/Math.random scenes):
 *   1. Auto-fitted toroidal probe volume (`8x4x8 = 256` studio/mobile ~1.09 MB,
 *      `8x8x8 = 512` cinematic/desktop ~2.18 MB) + virtual backface relocation.
 *   2. Amortized hardware-rasterized `6 x 16x16` mini-cube G-buffer capture
 *      batched 4 probes into a `96x64` transient MRT scratch (~147 KB),
 *      sampling real hardware-filtered `map` UV atlases (with VQ2.11's 0.85
 *      bounce-only dielectric albedo shoulder) and `emissiveMap` radiance.
 *      Frame-0 synchronous center anchor probe seeds uncaptured probes
 *      immediately; subsequent frames stream 2-4 dirty probes nearest-camera
 *      within a strict triangle cap (`200K` tris/frame, culling `< 5 deg`
 *      sub-texel meshes).
 *   3. Core-WebGPU 1.0 fragment shader (`RENDER_ATTACHMENT`) updates padded
 *      `18x18` `rg16float` Chebyshev `(r, r^2)` radial visibility tiles.
 *   4. Flat cache-resident infinite-bounce compute relighting (normally up to
 *      128 probes per frame after seeding, 64 at the lowest adaptive tier) reusing live
 *      CSM3 cascade-2 `texture_depth_2d_array` (0 MB extra GI shadow map!),
 *      active punctual lights, emissives, live PMREM sky misses, and recursive
 *      bilinear feedback of the `10x10` `rgba16float` irradiance atlas.
 *      Skips relighting after two stable, complete sweeps (`maxRelDelta < 1e-3`).
 *
 * Honesty & Parity Contract:
 *   - Strictly inactive under `--visual-preset parity` (0 allocations, 0 passes).
 *   - Never injects synthetic `LightProbe` objects into `scene.children`.
 *   - Discloses CSM2 range attenuation (>120-160m) and dynamic-geometry
 *     re-capture latency (~0.2-0.8s, covered near-field by bitmask SSGI).
 */
import { allocateVisualResources, createVisualBindings } from './gpu_visual_bindings.mjs';

export const PROBE_GI_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  mode: 'raster-minicube-probes',
  coreWebGpu100Percent: true,
  disclosures: Object.freeze([
    'csm2-range-fallback-beyond-120m',
    'dynamic-geometry-recapture-amortized-nearfield-ssgi',
  ]),
});

export const PROBE_GI_SAMPLE_UNIFORM_BYTES = 112;

const TEX_BINDING = globalThis.GPUTextureUsage?.TEXTURE_BINDING ?? 0x04;
const STORAGE_BINDING = globalThis.GPUTextureUsage?.STORAGE_BINDING ?? 0x08;
const RENDER_ATTACHMENT = globalThis.GPUTextureUsage?.RENDER_ATTACHMENT ?? 0x10;
const COPY_DST = globalThis.GPUTextureUsage?.COPY_DST ?? 0x02;
const BUF_MAP_READ = globalThis.GPUBufferUsage?.MAP_READ ?? 0x01;
const BUF_COPY_SRC = globalThis.GPUBufferUsage?.COPY_SRC ?? 0x04;
const BUF_COPY_DST = globalThis.GPUBufferUsage?.COPY_DST ?? 0x08;
const BUF_INDEX = globalThis.GPUBufferUsage?.INDEX ?? 0x10;
const BUF_VERTEX = globalThis.GPUBufferUsage?.VERTEX ?? 0x20;
const BUF_UNIFORM = globalThis.GPUBufferUsage?.UNIFORM ?? 0x40;
const BUF_STORAGE = globalThis.GPUBufferUsage?.STORAGE ?? 0x80;
const GPUShaderStage = globalThis.GPUShaderStage ?? {VERTEX: 0x1, FRAGMENT: 0x2};

// ---------------------------------------------------------------------------
// Pure CPU Math & State-Machine Primitives (exported & unit-tested!)
// ---------------------------------------------------------------------------

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function posMod(n, m) {
  return ((n % m) + m) % m;
}

/**
 * Toroidal wrap-indexed probe slot for logical grid coordinate `(ix, iy, iz)`.
 */
export function toroidalProbeIndex(ix, iy, iz, grid, scroll = [0, 0, 0]) {
  const gx = grid[0], gy = grid[1], gz = grid[2];
  const wx = posMod(ix + (scroll[0] | 0), gx);
  const wy = posMod(iy + (scroll[1] | 0), gy);
  const wz = posMod(iz + (scroll[2] | 0), gz);
  return (wz * gy + wy) * gx + wx;
}

/**
 * World-space base position of logical grid coordinate `(ix, iy, iz)` inside `volume`.
 */
export function probeWorldPosition(ix, iy, iz, volume) {
  const gx = Math.max(2, volume.grid[0]);
  const gy = Math.max(2, volume.grid[1]);
  const gz = Math.max(2, volume.grid[2]);
  return [
    volume.bmin[0] + (volume.bmax[0] - volume.bmin[0]) * (ix / (gx - 1)),
    volume.bmin[1] + (volume.bmax[1] - volume.bmin[1]) * (iy / (gy - 1)),
    volume.bmin[2] + (volume.bmax[2] - volume.bmin[2]) * (iz / (gz - 1)),
  ];
}

/**
 * Auto-fits a finite room/courtyard or camera-centered toroidal clipmap probe
 * volume from live scene bounds and camera position.
 *
 * When a camera scrolls across a large outdoor/architectural world, only the
 * newly exposed toroidal boundary slices are returned in `dirtySlices`, keeping
 * all overlapping interior probes valid (zero full-volume thrash!).
 */
export function computeToroidalProbeVolume({
  cameraPos = [0, 1.5, 0],
  sceneBounds = null,
  grid = [8, 4, 8],
  maxSpan = 36.0,
  prevVolume = null,
} = {}) {
  const gx = Math.max(2, grid[0] | 0);
  const gy = Math.max(2, grid[1] | 0);
  const gz = Math.max(2, grid[2] | 0);
  const probeCount = gx * gy * gz;

  let sx, sy, sz, bmin, bmax, mode = 'scene-fit';
  let scroll = [0, 0, 0];
  let fullReset = !prevVolume || prevVolume.grid[0] !== gx || prevVolume.grid[1] !== gy || prevVolume.grid[2] !== gz;
  const dirtySlots = [];

  const validBounds = Boolean(
    sceneBounds?.min && sceneBounds?.max &&
    sceneBounds.min.every(Number.isFinite) && sceneBounds.max.every(Number.isFinite) &&
    sceneBounds.max[0] > sceneBounds.min[0] + 1e-3 &&
    sceneBounds.max[1] > sceneBounds.min[1] + 1e-3 &&
    sceneBounds.max[2] > sceneBounds.min[2] + 1e-3,
  );

  if (validBounds) {
    const spanX = sceneBounds.max[0] - sceneBounds.min[0];
    const spanY = sceneBounds.max[1] - sceneBounds.min[1];
    const spanZ = sceneBounds.max[2] - sceneBounds.min[2];
    const maxSceneSpan = Math.max(spanX, spanY, spanZ);

    if (maxSceneSpan <= maxSpan) {
      // Room / courtyard fit: inset slightly so boundary probes sit cleanly inside open air
      const insetX = Math.min(spanX * 0.08, 0.30);
      const insetY = Math.min(spanY * 0.08, 0.28);
      const insetZ = Math.min(spanZ * 0.08, 0.30);
      bmin = [
        sceneBounds.min[0] + insetX,
        sceneBounds.min[1] + insetY,
        sceneBounds.min[2] + insetZ,
      ];
      bmax = [
        Math.max(bmin[0] + 0.25, sceneBounds.max[0] - insetX),
        Math.max(bmin[1] + 0.25, sceneBounds.max[1] - insetY),
        Math.max(bmin[2] + 0.25, sceneBounds.max[2] - insetZ),
      ];
      sx = (bmax[0] - bmin[0]) / (gx - 1);
      sy = (bmax[1] - bmin[1]) / (gy - 1);
      sz = (bmax[2] - bmin[2]) / (gz - 1);
      if (prevVolume && prevVolume.mode === 'scene-fit') {
        const diff = Math.max(
          Math.abs(bmin[0] - prevVolume.bmin[0]), Math.abs(bmin[1] - prevVolume.bmin[1]), Math.abs(bmin[2] - prevVolume.bmin[2]),
          Math.abs(bmax[0] - prevVolume.bmax[0]), Math.abs(bmax[1] - prevVolume.bmax[1]), Math.abs(bmax[2] - prevVolume.bmax[2]),
        );
        if (diff < Math.min(sx, sy, sz) * 0.25) {
          // Keep existing volume exact to avoid micro-jitter invalidating static probes
          bmin = prevVolume.bmin;
          bmax = prevVolume.bmax;
          sx = prevVolume.cellSize[0];
          sy = prevVolume.cellSize[1];
          sz = prevVolume.cellSize[2];
          fullReset = false;
        } else {
          fullReset = true;
        }
      }
    } else {
      mode = 'toroidal-clipmap';
    }
  } else {
    mode = 'toroidal-clipmap';
  }

  if (mode === 'toroidal-clipmap') {
    const cellXZ = maxSpan / (gx - 1);
    const cellY = Math.min(maxSpan * 0.45, 16.0) / (gy - 1);
    sx = cellXZ;
    sy = cellY;
    sz = cellXZ;
    const halfX = 0.5 * sx * (gx - 1);
    const halfY = 0.5 * sy * (gy - 1);
    const halfZ = 0.5 * sz * (gz - 1);

    const cx = Math.round((cameraPos[0] ?? 0) / sx);
    const cy = Math.round((cameraPos[1] ?? 1.5) / sy);
    const cz = Math.round((cameraPos[2] ?? 0) / sz);
    scroll = [cx, cy, cz];
    bmin = [cx * sx - halfX, cy * sy - halfY, cz * sz - halfZ];
    bmax = [cx * sx + halfX, cy * sy + halfY, cz * sz + halfZ];

    if (prevVolume && prevVolume.mode === 'toroidal-clipmap' && !fullReset) {
      const dx = scroll[0] - prevVolume.scroll[0];
      const dy = scroll[1] - prevVolume.scroll[1];
      const dz = scroll[2] - prevVolume.scroll[2];
      if (Math.abs(dx) >= gx || Math.abs(dy) >= gy || Math.abs(dz) >= gz) {
        fullReset = true;
      } else if (dx !== 0 || dy !== 0 || dz !== 0) {
        const seen = new Set();
        for (let iz = 0; iz < gz; iz++) {
          const zNew = (dz > 0 && iz >= gz - dz) || (dz < 0 && iz < -dz);
          for (let iy = 0; iy < gy; iy++) {
            const yNew = (dy > 0 && iy >= gy - dy) || (dy < 0 && iy < -dy);
            for (let ix = 0; ix < gx; ix++) {
              const xNew = (dx > 0 && ix >= gx - dx) || (dx < 0 && ix < -dx);
              if (xNew || yNew || zNew) {
                const slot = toroidalProbeIndex(ix, iy, iz, [gx, gy, gz], scroll);
                if (!seen.has(slot)) {
                  seen.add(slot);
                  dirtySlots.push(slot);
                }
              }
            }
          }
        }
      }
    } else {
      fullReset = true;
    }
  }

  if (fullReset) {
    dirtySlots.length = 0;
    for (let i = 0; i < probeCount; i++) dirtySlots.push(i);
  }

  // Precompute slot -> world position table (indexed by physical toroidal slot!)
  const slotPositions = new Array(probeCount);
  for (let iz = 0; iz < gz; iz++) {
    for (let iy = 0; iy < gy; iy++) {
      for (let ix = 0; ix < gx; ix++) {
        const slot = toroidalProbeIndex(ix, iy, iz, [gx, gy, gz], scroll);
        slotPositions[slot] = [
          bmin[0] + sx * ix,
          bmin[1] + sy * iy,
          bmin[2] + sz * iz,
        ];
      }
    }
  }

  return {
    mode,
    grid: [gx, gy, gz],
    probeCount,
    bmin,
    bmax,
    cellSize: [sx, sy, sz],
    scroll,
    fullReset,
    dirtySlots,
    slotPositions,
  };
}

/**
 * Culls tiny sub-texel meshes (< 5 degrees projected angular span from a probe)
 * so 16x16 mini-cube capture never wastes quad overshading on bolts or pebbles.
 */
export function shouldCullSubTexelProbeMesh(sphere, probePos, minAngularSpanRad = (5 * Math.PI) / 180) {
  if (!sphere || !Number.isFinite(sphere.radius) || sphere.radius <= 0) return false;
  const dx = sphere.center[0] - probePos[0];
  const dy = sphere.center[1] - probePos[1];
  const dz = sphere.center[2] - probePos[2];
  const dist = Math.hypot(dx, dy, dz);
  if (dist <= sphere.radius * 1.25) return false; // Probe inside/near mesh -> never cull!
  return (2.0 * sphere.radius) / dist < minAngularSpanRad;
}

// Both cube captures consume the same packed XYZ/normal/UV stream. A public
// bounding box can be stale after an animation or include unuploaded edits.
// Bound the actual resident positions, including vertices outside drawRange so
// changing groups or ranges cannot invalidate the box.
function vertexBox(packed, first, end, indices = null) {
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let j = first; j < end; j++) {
    const i = (indices ? indices[j] : j) * 8;
    const x = packed[i], y = packed[i + 1], z = packed[i + 2];
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); z0 = Math.min(z0, z);
    x1 = Math.max(x1, x); y1 = Math.max(y1, y); z1 = Math.max(z1, z);
  }
  if (!(Math.max(-x0, -y0, -z0, x1, y1, z1) < 1e30)) return null;
  return [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2,
    (x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2];
}

const PROBE_BLOCK = 3 * 1024;
export const PROBE_CAPTURE_NEAR = 0.05;
export function probeVertexBounds(packed, indices, count, previous = null) {
  const n = packed.length / 8;
  if (!indices) return vertexBox(packed, 0, n);
  if (count > indices.length) return null;
  if (count < 4 * PROBE_BLOCK) {
    for (let i = 0; i < count; i++) if (indices[i] >= n) return null;
    return vertexBox(packed, 0, n);
  }
  // Stable topology can reuse the index extrema. Refit from this upload's
  // positions every time. For scattered indices, visit at most one block's
  // worth of points instead of traversing the whole mesh for every block.
  const spans = previous?.spans ?? new Uint32Array(2 * Math.ceil(count / PROBE_BLOCK));
  const boxes = [];
  for (let first = 0, k = 0; first < count; first += PROBE_BLOCK, k += 2) {
    const end = Math.min(count, first + PROBE_BLOCK);
    if (!previous?.spans) {
      let lo = n, hi = 0;
      for (let i = first; i < end; i++) {
        lo = Math.min(lo, indices[i]); hi = Math.max(hi, indices[i]);
      }
      if (hi >= n) return null;
      spans[k] = lo; spans[k + 1] = hi + 1;
    }
    const a = spans[k], b = spans[k + 1];
    boxes.push(b - a <= end - first ? vertexBox(packed, a, b) : vertexBox(packed, first, end, indices));
  }
  return {spans, boxes};
}

// Project the local box directly on a diagonal plane shared by two faces.
// A world AABB loses the correlation of the two components under rotation.
// E.g. if x-y > 0 throughout the box, neither -X nor +Y can see it.
function clippedFaces(box, m, i, j, s, center, slack, positive, negative) {
  const r = slack + Math.abs(m[i] + s * m[j]) * box[3] +
    Math.abs(m[i + 4] + s * m[j + 4]) * box[4] + Math.abs(m[i + 8] + s * m[j + 8]) * box[5];
  return center > r ? negative : center < -r ? positive : 0;
}

// A point on a 90-degree cube face must lie forward by at least the
// magnitude of both transverse components. Keep ties on both faces. Use
// the f32 model uniform and expand for dot-product and eye translation
// rounding (including cancellation). Uncertain bounds retain all faces.
export function probeFaceMask(box, model, base, eye, near = 0) {
  if (!box || model[base + 3] !== 0 || model[base + 7] !== 0 ||
      model[base + 11] !== 0 || model[base + 15] !== 1) return 63;
  let x0, x1, y0, y1, z0, z1, cx, cy, cz, slack = 0;
  for (let i = 0; i < 3; i++) {
    const a = model[base + i], b = model[base + i + 4], c = model[base + i + 8];
    const t = model[base + i + 12], p = Math.fround(eye[i]);
    const x = a * box[0], y = b * box[1], z = c * box[2];
    const center = x + y + z + t - p;
    const extent = Math.abs(a) * box[3] + Math.abs(b) * box[4] + Math.abs(c) * box[5];
    const scale = Math.abs(x) + Math.abs(y) + Math.abs(z) + Math.abs(t) + Math.abs(p) + extent;
    if (!(Math.max(scale, Math.abs(a), Math.abs(b), Math.abs(c)) < 1e30)) return 63;
    const pad = (1 + scale) * 0.000004, r = extent + pad;
    slack += pad;
    if (i === 0) { cx = center; x0 = center - r; x1 = center + r; }
    else if (i === 1) { cy = center; y0 = center - r; y1 = center + r; }
    else { cz = center; z0 = center - r; z1 = center + r; }
  }
  const x = Math.max(near, x0, -x1), y = Math.max(near, y0, -y1), z = Math.max(near, z0, -z1);
  const dx = Math.max(y, z), dy = Math.max(x, z), dz = Math.max(x, y);
  const faces = (x1 >= dx ? 1 : 0) | (-x0 >= dx ? 2 : 0) |
    (y1 >= dy ? 4 : 0) | (-y0 >= dy ? 8 : 0) | (z1 >= dz ? 16 : 0) | (-z0 >= dz ? 32 : 0);
  if (!(faces & (faces - 1))) return faces;
  // Face bits in cube order +X, -X, +Y, -Y, +Z, -Z.
  return faces & ~(
    clippedFaces(box, model, base, base + 1,  1, cx + cy, slack, 1 | 4, 2 | 8) |
    clippedFaces(box, model, base, base + 1, -1, cx - cy, slack, 1 | 8, 2 | 4) |
    clippedFaces(box, model, base, base + 2,  1, cx + cz, slack, 1 | 16, 2 | 32) |
    clippedFaces(box, model, base, base + 2, -1, cx - cz, slack, 1 | 32, 2 | 16) |
    clippedFaces(box, model, base + 1, base + 2,  1, cy + cz, slack, 4 | 16, 8 | 32) |
    clippedFaces(box, model, base + 1, base + 2, -1, cy - cz, slack, 4 | 32, 8 | 16));
}

// Trim clipped ends. Keep at most one interior gap per face, and only split
// the draw when doing so skips at least 8192 whole triangles. Both private
// capture shaders consume a triangle list and neither reads primitive IDs.
export function probeDrawFaces(dr, model, eye) {
  const bounds = dr.gpuGeo.bounds, base = dr.drawIndex * 64;
  if (!bounds?.boxes || dr.drawFirst % 3) {
    dr.ranges = null;
    return bounds?.boxes ? 63 : probeFaceMask(bounds, model, base, eye, PROBE_CAPTURE_NEAR);
  }
  // Six entries each for start, end, longest gap start and gap length.
  const ranges = dr.ranges ??= new Uint32Array(24);
  const end = dr.drawFirst + dr.drawCount;
  let faces = 0;
  for (let i = Math.floor(dr.drawFirst / PROBE_BLOCK); i * PROBE_BLOCK < end; i++) {
    const mask = probeFaceMask(bounds.boxes[i], model, base, eye, PROBE_CAPTURE_NEAR);
    for (let f = 0; f < 6; f++) if (mask & (1 << f)) {
      if (!(faces & (1 << f))) {
        ranges[f] = Math.max(dr.drawFirst, i * PROBE_BLOCK);
        ranges[f + 18] = 0;
      } else {
        const gap = i * PROBE_BLOCK - ranges[f + 6];
        if (gap >= 8 * PROBE_BLOCK && gap > ranges[f + 18]) {
          ranges[f + 12] = ranges[f + 6];
          ranges[f + 18] = gap;
        }
      }
      ranges[f + 6] = Math.min(end, (i + 1) * PROBE_BLOCK);
    }
    faces |= mask;
  }
  return faces;
}

export function drawProbeFace(pass, dr, face) {
  if (!(dr.faces & (1 << face))) return;
  const first = dr.ranges ? dr.ranges[face] : dr.drawFirst;
  const count = dr.ranges ? dr.ranges[face + 6] - first : dr.drawCount;
  pass.setBindGroup(1, dr.bg, [dr.drawIndex * 256]);
  pass.setVertexBuffer(0, dr.gpuGeo.vbuf);
  if (dr.gpuGeo.ibuf) {
    pass.setIndexBuffer(dr.gpuGeo.ibuf, dr.gpuGeo.indexFormat);
    const gap = dr.ranges?.[face + 18];
    if (gap) {
      const stop = dr.ranges[face + 12], resume = stop + gap;
      pass.drawIndexed(stop - first, 1, first);
      pass.drawIndexed(first + count - resume, 1, resume);
    } else pass.drawIndexed(count, 1, first);
  } else pass.draw(count, 1, first);
}

/**
 * Selects the next batch of dirty probes to capture this frame:
 *  - Frame 0: synchronous 1 center anchor probe nearest camera/scene center
 *    (seeds all uncaptured probes immediately to prevent dark/outdoor flash).
 *  - Steady streaming: up to `maxProbesPerFrame` (2-4) nearest-camera probes
 *    capped by `maxTrianglesPerFrame` (`150K-250K` tris/frame).
 */
export function selectDirtyProbeCaptureBatch({
  dirtySet,
  slotPositions,
  cameraPos = [0, 1.5, 0],
  maxProbesPerFrame = 4,
  maxTrianglesPerFrame = 200000,
  sceneTriangles = 1000,
  isFrame0 = false,
} = {}) {
  if (!dirtySet || dirtySet.size === 0) return [];
  const candidates = [];
  for (const slot of dirtySet) {
    const p = slotPositions[slot];
    if (!p) continue;
    const d2 = (p[0] - cameraPos[0]) ** 2 + (p[1] - cameraPos[1]) ** 2 + (p[2] - cameraPos[2]) ** 2;
    candidates.push({ slot, d2 });
  }
  candidates.sort((a, b) => a.d2 - b.d2);
  if (isFrame0) {
    return candidates.length > 0 ? [candidates[0].slot] : [];
  }
  const trisPerProbe = Math.max(1, sceneTriangles * 6);
  const triBudgetProbes = Math.max(1, Math.floor(maxTrianglesPerFrame / trisPerProbe));
  const limit = Math.max(1, Math.min(maxProbesPerFrame, triBudgetProbes, candidates.length));
  return candidates.slice(0, limit).map((c) => c.slot);
}

// Never wrap a dispatch across a sweep boundary. A budget increase can
// leave a short tail, and the next sweep must start with a fresh delta.
export function probeRelightCount(probeCount, start, budgetScale, firstFrame) {
  if (firstFrame) return probeCount;
  const batch = Math.min(128, probeCount);
  return Math.min(probeCount - start, budgetScale === .5 ? Math.ceil(batch / 2) : batch);
}

// Compare the actual RelightParams lighting words, including all RGB channels
// and attenuation. Batch position, camera scroll and hysteresis vary within a
// sweep and must never wake a frozen grid. writeBuffer snapshots this staging
// array synchronously, so the next frame can reuse it.
export function createProbeRelightUniforms() {
  const u32 = new Uint32Array(52 + 4 * 8); // RelightParams prefix and four PunctualLight records
  const f32 = new Float32Array(u32.buffer);
  const previous = new Uint32Array(u32.length);
  let initialized = false, lastShadow, lastEnv;
  return {
    u32, f32, i32: new Int32Array(u32.buffer),
    updateLighting({ sun, punctualLights, csm2, envDiffuseView, envIntensity, skyFallback }) {
      u32[8] = (sun ? 1 : 0) | (csm2?.view ? 2 : 0) | (envDiffuseView ? 4 : 0);
      u32[9] = Math.min(4, punctualLights.length);
      u32[10] = csm2?.layer ?? 2;
      if (sun) {
        f32.set(sun.direction, 24);
        f32.set(sun.color, 28);
      }
      if (envDiffuseView) f32[27] = envIntensity;
      else f32.set(skyFallback, 32);
      f32[31] = csm2?.bias ?? 0.002;
      f32[35] = csm2?.normalBias ?? 0.03;
      if (csm2?.view) f32.set(csm2.viewProjection ?? [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 36);
      for (let i = 0; i < u32[9]; i++) {
        const pl = punctualLights[i], o = 52 + i * 8;
        f32.set(pl.position, o);
        f32[o + 3] = pl.distance ?? 0;
        f32.set(pl.color, o + 4);
        f32[o + 7] = pl.decay ?? 2;
      }
      let changed = lastEnv !== envDiffuseView || lastShadow !== csm2?.view ||
        previous[8] !== u32[8] || previous[9] !== u32[9] || previous[10] !== u32[10];
      for (let i = 24; !changed && i < 52 + u32[9] * 8; i++) changed = previous[i] !== u32[i];
      if (!changed && initialized) return false;
      previous.set(u32);
      lastShadow = csm2?.view;
      lastEnv = envDiffuseView;
      const wake = initialized;
      initialized = true;
      return wake;
    },
  };
}

/**
 * Convergence & Auto-Freeze Hysteresis State Machine (`'cold' | 'converging' | 'frozen'`).
 *  - Cold / hard lighting cut: `h = 0.0` Jacobi burst (zero Monte Carlo direction noise!).
 *  - Smooth live light rotation: `h = 0.5` temporal smoothing.
 *  - Static scene + `maxRelDelta < maxDeltaThreshold` across `freezeConfirmSweeps`:
 *    transitions to `'frozen'` and skips relight dispatches.
 */
export function createProbeGiConvergenceState({
  probeCount = 256,
  maxDeltaThreshold = 1e-3,
  freezeConfirmSweeps = 2,
} = {}) {
  let state = 'cold'; // 'cold' | 'converging' | 'frozen'
  let hardBurstRemaining = 24;
  let postCaptureSettle = 0;
  let stableSweeps = 0;
  let lastMaxRelDelta = 1.0;
  let revision = 0;

  return {
    get state() { return state; },
    get lastMaxRelDelta() { return lastMaxRelDelta; },
    get isFrozen() { return state === 'frozen'; },
    get revision() { return revision; },
    onHardReset() {
      revision++;
      state = 'cold';
      hardBurstRemaining = 24;
      postCaptureSettle = 0;
      stableSweeps = 0;
      lastMaxRelDelta = 1.0;
    },
    onLightChanged({ hardCut = false } = {}) {
      revision++;
      if (state === 'frozen') state = 'converging';
      if (hardCut) hardBurstRemaining = Math.max(hardBurstRemaining, 16);
      postCaptureSettle = 0;
      stableSweeps = 0;
      lastMaxRelDelta = 1.0;
    },
    onGeometryCaptured() {
      revision++;
      if (state === 'frozen') state = 'converging';
      stableSweeps = 0;
    },
    nextRelightHysteresis({ capturedCount = 0 } = {}) {
      if (state === 'frozen') return null;
      if (capturedCount === 0) return null;
      if (hardBurstRemaining > 0) {
        hardBurstRemaining--;
        if (capturedCount >= probeCount && state === 'cold') state = 'converging';
        return 0.0;
      }
      if (capturedCount < probeCount) return 0.2;
      if (state === 'cold') {
        state = 'converging';
        postCaptureSettle = 8;
      }
      if (postCaptureSettle > 0) {
        postCaptureSettle--;
        return 0.2;
      }
      return 0.5;
    },
    recordSweepDelta(maxRelDelta, { allCaptured = true, sweepRevision = revision } = {}) {
      if (sweepRevision !== revision) return state;
      lastMaxRelDelta = Number.isFinite(maxRelDelta) ? maxRelDelta : 1.0;
      if (!allCaptured) {
        stableSweeps = 0;
        return state;
      }
      if (lastMaxRelDelta < maxDeltaThreshold) {
        stableSweeps++;
        if (stableSweeps >= freezeConfirmSweeps) {
          state = 'frozen';
        }
      } else {
        stableSweeps = 0;
        if (state === 'frozen') state = 'converging';
      }
      return state;
    },
  };
}

/**
 * Pure reference evaluator for exact bitmask occluded-sector complementarity +
 * probe-normalized rough specular (matches WGSL in `gpu_texture_visual_pipeline.mjs`).
 */
export function computeBitmaskComplementarityIndirect({
  eFar = [0, 0, 0],
  visUnoccludedFraction = 1.0,
  ssgiOccluded = [0, 0, 0],
  envDiffuseSh = [0, 0, 0],
  albedo = [0.8, 0.8, 0.8],
  metalness = 0.0,
  matAo = 1.0,
  roughness = 0.7,
  specEnvRad = [0, 0, 0],
  probeWeight = 1.0,
} = {}) {
  const PI = Math.PI;
  const invPi = 1.0 / PI;
  const pw = clamp(probeWeight, 0, 1);
  const vis = clamp(visUnoccludedFraction, 0, 1);
  const diffScale = (1.0 - clamp(metalness, 0, 1)) * clamp(matAo, 0, 1);

  const farDivPi = [eFar[0] * invPi, eFar[1] * invPi, eFar[2] * invPi];
  const baseFar = [
    envDiffuseSh[0] * (1 - pw) + farDivPi[0] * pw,
    envDiffuseSh[1] * (1 - pw) + farDivPi[1] * pw,
    envDiffuseSh[2] * (1 - pw) + farDivPi[2] * pw,
  ];
  const indirectDiffuse = [
    albedo[0] * diffScale * (baseFar[0] * vis + Math.max(0, ssgiOccluded[0])),
    albedo[1] * diffScale * (baseFar[1] * vis + Math.max(0, ssgiOccluded[1])),
    albedo[2] * diffScale * (baseFar[2] * vis + Math.max(0, ssgiOccluded[2])),
  ];

  // Probe-normalized rough specular (suppresses glowing outdoor sky on shadowed indoor rough floors!)
  const luma = (c) => 0.2126 * Math.max(0, c[0]) + 0.7152 * Math.max(0, c[1]) + 0.0722 * Math.max(0, c[2]);
  const envLuma = Math.max(luma(envDiffuseSh), 0.04);
  const probeLuma = luma(farDivPi);
  const ratio = clamp(probeLuma / envLuma, 0.01, 1.25);
  const rt = clamp((roughness - 0.35) / (0.70 - 0.35), 0, 1);
  const roughMask = rt * rt * (3 - 2 * rt) * pw;
  const specScale = 1.0 + (ratio - 1.0) * roughMask;
  const scaledSpecEnv = [specEnvRad[0] * specScale, specEnvRad[1] * specScale, specEnvRad[2] * specScale];

  return { indirectDiffuse, roughSpecScale: specScale, scaledSpecEnv };
}

/**
 * Packs `ProbeGiSampleParams` (112 bytes) for `MRT_V15_DEFERRED_INDIRECT_COMPOSITE_WGSL` Group 2.
 */
export function packProbeGiSampleUniforms({
  active = false,
  useChebyshev = true,
  grid = [8, 4, 8],
  cols = 16,
  rows = 16,
  scroll = [0, 0, 0],
  bmin = [-4, 0, -4],
  bmax = [4, 4, 4],
  cameraPos = [0, 1.5, 4],
  normalBias = 0.08,
  viewBias = 0.05,
  probeWeight = 1.0,
} = {}) {
  const buf = new ArrayBuffer(PROBE_GI_SAMPLE_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const i32 = new Int32Array(buf);
  const f32 = new Float32Array(buf);
  // 0..16: grid_flags = (gx, gy, gz, flags)
  u32[0] = grid[0] >>> 0;
  u32[1] = grid[1] >>> 0;
  u32[2] = grid[2] >>> 0;
  u32[3] = (active ? 1 : 0) | (useChebyshev ? 2 : 0);
  // 16..32: atlas = (cols, rows, 0, 0)
  u32[4] = cols >>> 0;
  u32[5] = rows >>> 0;
  u32[6] = 0;
  u32[7] = 0;
  // 32..48: scroll = (sx, sy, sz, 0) (signed!)
  i32[8] = scroll[0] | 0;
  i32[9] = scroll[1] | 0;
  i32[10] = scroll[2] | 0;
  i32[11] = 0;
  // 48..64: bmin = (x, y, z, normalBias)
  f32[12] = bmin[0]; f32[13] = bmin[1]; f32[14] = bmin[2]; f32[15] = normalBias;
  // 64..80: bmax = (x, y, z, viewBias)
  f32[16] = bmax[0]; f32[17] = bmax[1]; f32[18] = bmax[2]; f32[19] = viewBias;
  // 80..96: cam_pos = (x, y, z, probeWeight)
  f32[20] = cameraPos[0]; f32[21] = cameraPos[1]; f32[22] = cameraPos[2]; f32[23] = active ? clamp(probeWeight, 0, 1) : 0;
  // 96..112: pad
  f32[24] = 0; f32[25] = 0; f32[26] = 0; f32[27] = 0;
  return buf;
}

// ---------------------------------------------------------------------------
// Minimal Matrix Helpers for Mini-Cube Capture (right-handed Y-up WebGPU [0,1])
// ---------------------------------------------------------------------------
function norm3(x, y, z) {
  const l = Math.hypot(x, y, z) || 1;
  return [x / l, y / l, z / l];
}
function mulMat4(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return out;
}
function lookAtMat4(eye, dir, up) {
  const f = norm3(dir[0], dir[1], dir[2]);
  const r = norm3(f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]);
  const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
  const m = new Float32Array(16);
  m[0] = r[0]; m[4] = r[1]; m[8] = r[2]; m[12] = -(r[0] * eye[0] + r[1] * eye[1] + r[2] * eye[2]);
  m[1] = u[0]; m[5] = u[1]; m[9] = u[2]; m[13] = -(u[0] * eye[0] + u[1] * eye[1] + u[2] * eye[2]);
  m[2] = -f[0]; m[6] = -f[1]; m[10] = -f[2]; m[14] = f[0] * eye[0] + f[1] * eye[1] + f[2] * eye[2];
  m[15] = 1;
  return m;
}
function persp90WebGpu(near, far) {
  const m = new Float32Array(16);
  m[0] = 1.0;
  m[5] = 1.0;
  m[10] = far / (near - far);
  m[11] = -1.0;
  m[14] = (near * far) / (near - far);
  return m;
}

const FACE_DIRS = [
  [[1, 0, 0], [0, 1, 0]],
  [[-1, 0, 0], [0, 1, 0]],
  [[0, 1, 0], [0, 0, 1]],
  [[0, -1, 0], [0, 0, -1]],
  [[0, 0, 1], [0, 1, 0]],
  [[0, 0, -1], [0, 1, 0]],
];

// ---------------------------------------------------------------------------
// WGSL Shaders (100% Core WebGPU 1.0)
// ---------------------------------------------------------------------------
export const PROBE_GI_COMMON_WGSL = /* wgsl */ `
const F3D_GI_PI: f32 = 3.141592653589793;

fn gi_oct_encode(n_in: vec3<f32>) -> vec2<f32> {
  let len = length(n_in);
  let n = select(vec3<f32>(0.0, 1.0, 0.0), n_in / len, len > 1e-6);
  let l1 = abs(n.x) + abs(n.y) + abs(n.z);
  var p = n.xy / max(l1, 1e-6);
  if (n.z < 0.0) {
    let sx = select(-1.0, 1.0, p.x >= 0.0);
    let sy = select(-1.0, 1.0, p.y >= 0.0);
    p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sx, sy);
  }
  return p;
}

fn gi_oct_decode(p_in: vec2<f32>) -> vec3<f32> {
  var v = vec3<f32>(p_in.x, p_in.y, 1.0 - abs(p_in.x) - abs(p_in.y));
  if (v.z < 0.0) {
    let sx = select(-1.0, 1.0, v.x >= 0.0);
    let sy = select(-1.0, 1.0, v.y >= 0.0);
    let ox = (1.0 - abs(v.y)) * sx;
    let oy = (1.0 - abs(v.x)) * sy;
    v.x = ox;
    v.y = oy;
  }
  return normalize(v);
}

fn gi_bounce_albedo_shoulder(albedo: vec3<f32>, metalness: f32) -> vec3<f32> {
  let diffuse_alb = clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0)) * (1.0 - clamp(metalness, 0.0, 1.0));
  let luma = dot(diffuse_alb, vec3<f32>(0.2126, 0.7152, 0.0722));
  if (luma <= 0.80) { return diffuse_alb; }
  let over = luma - 0.80;
  let cap_luma = 0.80 + (0.05 * over) / (0.05 + over);
  return clamp(diffuse_alb * (cap_luma / max(luma, 1e-5)), vec3<f32>(0.0), vec3<f32>(0.85));
}

fn gi_pack_rgb9e5(rgb_in: vec3<f32>) -> u32 {
  let rgb = clamp(rgb_in, vec3<f32>(0.0), vec3<f32>(65408.0));
  let mx = max(rgb.r, max(rgb.g, rgb.b));
  if (mx <= 1e-7) { return 0u; }
  let exp_s = clamp(i32(floor(log2(mx))) + 16, 0, 31);
  let scale = exp2(f32(exp_s - 24));
  let r = min(u32(round(rgb.r / scale)), 511u);
  let g = min(u32(round(rgb.g / scale)), 511u);
  let b = min(u32(round(rgb.b / scale)), 511u);
  return r | (g << 9u) | (b << 18u) | (u32(exp_s) << 27u);
}

fn gi_unpack_rgb9e5(v: u32) -> vec3<f32> {
  let exp_s = i32((v >> 27u) & 31u);
  let scale = exp2(f32(exp_s - 24));
  return vec3<f32>(f32(v & 511u), f32((v >> 9u) & 511u), f32((v >> 18u) & 511u)) * scale;
}

fn gi_fib_dir_128(idx: u32) -> vec3<f32> {
  let y = 1.0 - (2.0 * (f32(idx) + 0.5)) / 128.0;
  let r = sqrt(max(1.0 - y * y, 0.0));
  let phi = f32(idx) * 2.39996323;
  return normalize(vec3<f32>(cos(phi) * r, y, sin(phi) * r));
}

fn gi_pos_mod(n: i32, m: i32) -> u32 {
  let r = n % m;
  return u32(select(r, r + m, r < 0));
}

fn gi_atlas_uv(slot: u32, dir: vec3<f32>, cols: u32, rows: u32, inner_px: f32) -> vec2<f32> {
  let tile_px = inner_px + 2.0;
  let col = slot % cols;
  let row = slot / cols;
  let oct_uv = gi_oct_encode(dir) * 0.5 + vec2<f32>(0.5);
  let local_px = vec2<f32>(1.0) + clamp(oct_uv, vec2<f32>(0.0), vec2<f32>(1.0)) * inner_px;
  let px = vec2<f32>(f32(col) * tile_px, f32(row) * tile_px) + local_px;
  return px / vec2<f32>(f32(cols) * tile_px, f32(rows) * tile_px);
}
`;

/**
 * Reusable sampling helper WGSL embedded directly into
 * `MRT_V15_DEFERRED_INDIRECT_COMPOSITE_WGSL` (Group 2, 5 bindings).
 */
export const PROBE_GI_COMPOSITE_SAMPLE_WGSL = /* wgsl */ `
struct ProbeGiSampleParams {
  grid_flags: vec4<u32>,  // gx, gy, gz, flags (bit0=active, bit1=chebyshev)
  atlas: vec4<u32>,       // cols, rows, 0, 0
  scroll: vec4<i32>,      // sx, sy, sz, 0
  bmin: vec4<f32>,        // xyz, normalBias
  bmax: vec4<f32>,        // xyz, viewBias
  cam_pos: vec4<f32>,     // xyz, probeWeight
  _pad: vec4<f32>,
}

@group(2) @binding(0) var<uniform> gi_u: ProbeGiSampleParams;
@group(2) @binding(1) var gi_irr_atlas: texture_2d<f32>;
@group(2) @binding(2) var gi_vis_atlas: texture_2d<f32>;
@group(2) @binding(3) var<storage, read> gi_offsets: array<vec4<f32>>;
@group(2) @binding(4) var gi_sampler: sampler;

fn f3d_gi_pos_mod(n: i32, m: i32) -> u32 {
  let r = n % m;
  return u32(select(r, r + m, r < 0));
}

fn f3d_gi_atlas_uv(slot: u32, dir: vec3<f32>, cols: u32, rows: u32, inner_px: f32) -> vec2<f32> {
  let tile_px = inner_px + 2.0;
  let col = slot % cols;
  let row = slot / cols;
  let oct_uv = f3d_oct_encode(dir) * 0.5 + vec2<f32>(0.5);
  let local_px = vec2<f32>(1.0) + clamp(oct_uv, vec2<f32>(0.0), vec2<f32>(1.0)) * inner_px;
  let px = vec2<f32>(f32(col) * tile_px, f32(row) * tile_px) + local_px;
  return px / vec2<f32>(f32(cols) * tile_px, f32(rows) * tile_px);
}

fn f3d_sample_probe_gi(wpos: vec3<f32>, n_w: vec3<f32>, view_w: vec3<f32>) -> vec4<f32> {
  if ((gi_u.grid_flags.w & 1u) == 0u || gi_u.cam_pos.w <= 1e-4) {
    return vec4<f32>(0.0);
  }
  let gx = max(gi_u.grid_flags.x, 2u);
  let gy = max(gi_u.grid_flags.y, 2u);
  let gz = max(gi_u.grid_flags.z, 2u);
  let cols = max(gi_u.atlas.x, 1u);
  let rows = max(gi_u.atlas.y, 1u);
  let use_cheb = (gi_u.grid_flags.w & 2u) != 0u;

  let span = max(gi_u.bmax.xyz - gi_u.bmin.xyz, vec3<f32>(1e-4));
  let norm_p = (wpos - gi_u.bmin.xyz) / span;
  // Keep probe_w = 1.0 across the entire room floor/walls/ceiling (which sit up to ~1 cell
  // outside inset probe centers) and smoothly blend to PMREM only well outside the volume!
  let edge_d = min(min(norm_p.x, 1.0 - norm_p.x), min(min(norm_p.y, 1.0 - norm_p.y), min(norm_p.z, 1.0 - norm_p.z)));
  let vol_fade = smoothstep(-0.24, -0.06, edge_d) * gi_u.cam_pos.w;
  if (vol_fade <= 1e-4) { return vec4<f32>(0.0); }

  let biased = wpos + n_w * gi_u.bmin.w + view_w * gi_u.bmax.w;
  let grid_f = clamp((biased - gi_u.bmin.xyz) / span, vec3<f32>(0.0), vec3<f32>(1.0))
    * vec3<f32>(f32(gx - 1u), f32(gy - 1u), f32(gz - 1u));
  let base = vec3<u32>(
    min(u32(floor(grid_f.x)), gx - 2u),
    min(u32(floor(grid_f.y)), gy - 2u),
    min(u32(floor(grid_f.z)), gz - 2u),
  );
  let alpha = clamp(grid_f - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));

  var sum_irr = vec3<f32>(0.0);
  var sum_w = 0.0;
  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let off = vec3<u32>(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
    let pc = base + off;
    let wx = f3d_gi_pos_mod(i32(pc.x) + gi_u.scroll.x, i32(gx));
    let wy = f3d_gi_pos_mod(i32(pc.y) + gi_u.scroll.y, i32(gy));
    let wz = f3d_gi_pos_mod(i32(pc.z) + gi_u.scroll.z, i32(gz));
    let slot = (wz * gy + wy) * gx + wx;
    let reloc = gi_offsets[slot];
    if (reloc.w < 0.0) { continue; }

    let pfrac = vec3<f32>(f32(pc.x) / f32(gx - 1u), f32(pc.y) / f32(gy - 1u), f32(pc.z) / f32(gz - 1u));
    let ppos = mix(gi_u.bmin.xyz, gi_u.bmax.xyz, pfrac) + reloc.xyz;
    let trilin = mix(vec3<f32>(1.0) - alpha, alpha, vec3<f32>(off));
    var w = max(trilin.x * trilin.y * trilin.z, 1e-4);

    let to_probe = ppos - wpos;
    let dist_p = length(to_probe);
    let dir_to_p = to_probe / max(dist_p, 1e-5);
    let bf = pow(max(0.0001, (dot(dir_to_p, n_w) + 1.0) * 0.5), 2.0) + 0.05;
    w *= bf;

    if (use_cheb) {
      let vis_uv = f3d_gi_atlas_uv(slot, -dir_to_p, cols, rows, 16.0);
      let mom = textureSampleLevel(gi_vis_atlas, gi_sampler, vis_uv, 0.0).rg;
      if (dist_p > mom.x && mom.x > 1e-4) {
        let vr = max(mom.y - mom.x * mom.x, 0.002);
        let diff = dist_p - mom.x;
        let ch = vr / (vr + diff * diff);
        w *= max(ch * ch * ch, 0.0005);
      }
    }

    let irr_uv = f3d_gi_atlas_uv(slot, n_w, cols, rows, 8.0);
    let irr = max(textureSampleLevel(gi_irr_atlas, gi_sampler, irr_uv, 0.0).rgb, vec3<f32>(0.0));
    sum_irr += sqrt(irr) * w;
    sum_w += w;
  }
  if (sum_w <= 1e-6) { return vec4<f32>(0.0); }
  let avg_s = sum_irr / sum_w;
  return vec4<f32>(avg_s * avg_s, vol_fade);
}
`;

const PROBE_CAPTURE_WGSL = /* wgsl */ `
${PROBE_GI_COMMON_WGSL}

struct FaceUniform {
  vp: mat4x4<f32>,
  probe_pos: vec4<f32>,
}

struct DrawUniform {
  model: mat4x4<f32>,
  albedo_metal: vec4<f32>,   // linear rgb, metalness
  emissive_flags: vec4<f32>, // linear rgb, flags (bit0=doubleSided, bit1=hasAlbedoMap, bit2=hasEmissiveMap)
}

@group(0) @binding(0) var<uniform> fu: FaceUniform;
@group(1) @binding(0) var<uniform> du: DrawUniform;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var emissive_tex: texture_2d<f32>;
@group(1) @binding(3) var linear_sampler: sampler;

struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) wnorm: vec3<f32>,
  @location(2) uv: vec2<f32>,
}

struct MiniMrtOut {
  @location(0) albedo_mask: vec4<f32>, // rgba8unorm
  @location(1) norm_dist: vec4<f32>,   // rgba16float
  @location(2) emissive: vec4<f32>,    // rgba16float
}

@vertex fn vs_main(
  @location(0) pos: vec3<f32>,
  @location(1) norm: vec3<f32>,
  @location(2) uv: vec2<f32>,
) -> VsOut {
  let wp = du.model * vec4<f32>(pos, 1.0);
  // Exact 3x3 cofactor (adjugate transpose) preserves normals under arbitrary non-uniform scale
  let c0 = du.model[0].xyz;
  let c1 = du.model[1].xyz;
  let c2 = du.model[2].xyz;
  let cof = mat3x3<f32>(cross(c1, c2), cross(c2, c0), cross(c0, c1));
  let det_sign = select(-1.0, 1.0, dot(c0, cross(c1, c2)) >= 0.0);
  let wn_raw = cof * norm * det_sign;
  let wn_len = length(wn_raw);
  var o: VsOut;
  o.clip = fu.vp * wp;
  o.wpos = wp.xyz;
  o.wnorm = select(vec3<f32>(0.0, 1.0, 0.0), wn_raw / wn_len, wn_len > 1e-6);
  o.uv = uv;
  return o;
}

@fragment fn fs_main(i: VsOut, @builtin(front_facing) ff: bool) -> MiniMrtOut {
  let flags = u32(du.emissive_flags.w + 0.5);
  let double_sided = (flags & 1u) != 0u;
  let has_alb_map = (flags & 2u) != 0u;
  let has_em_map = (flags & 4u) != 0u;
  let a_tex = textureSample(albedo_tex, linear_sampler, i.uv).rgb;
  let e_tex = textureSample(emissive_tex, linear_sampler, i.uv).rgb;
  let raw_alb = select(du.albedo_metal.rgb, du.albedo_metal.rgb * a_tex, has_alb_map);
  let alb = gi_bounce_albedo_shoulder(raw_alb, du.albedo_metal.w);
  let em_raw = select(du.emissive_flags.rgb, du.emissive_flags.rgb * e_tex, has_em_map);
  let is_front = ff || double_sided;
  let n = select(normalize(i.wnorm), -normalize(i.wnorm), !ff && double_sided);
  let d = length(i.wpos - fu.probe_pos.xyz);
  return MiniMrtOut(
    vec4<f32>(alb, select(0.5, 1.0, is_front)),
    vec4<f32>(gi_oct_encode(n), d, select(-1.0, 1.0, is_front)),
    vec4<f32>(select(vec3<f32>(0.0), max(em_raw, vec3<f32>(0.0)), is_front), 1.0),
  );
}
`;

const PROBE_COMPACT_AND_RELOC_WGSL = /* wgsl */ `
${PROBE_GI_COMMON_WGSL}

struct ProbeRay {
  albedo_mask: u32,
  oct_norm_dist: u32,
  emissive_rgb9e5: u32,
}

struct CompactParams {
  probe_slots: vec4<u32>,
  batch_count: u32,
  max_dist: f32,
  _pad0: u32,
  _pad1: u32,
  cell_size: vec4<f32>,
}

@group(0) @binding(0) var<uniform> cp: CompactParams;
@group(0) @binding(1) var scratch_alb: texture_2d<f32>;
@group(0) @binding(2) var scratch_nd: texture_2d<f32>;
@group(0) @binding(3) var scratch_em: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> probe_rays: array<ProbeRay>;
@group(0) @binding(5) var<storage, read_write> probe_offsets: array<vec4<f32>>;

var<workgroup> wg_rays: array<ProbeRay, 128>;

fn sample_cube_face(slot: u32, dir: vec3<f32>) -> vec2<i32> {
  let a = abs(dir);
  var face: u32 = 0u;
  var sc: f32 = 0.0;
  var tc: f32 = 0.0;
  var ma: f32 = 1.0;
  if (a.x >= a.y && a.x >= a.z) {
    ma = a.x;
    if (dir.x >= 0.0) { face = 0u; sc =  dir.z; tc = -dir.y; }
    else              { face = 1u; sc = -dir.z; tc = -dir.y; }
  } else if (a.y >= a.x && a.y >= a.z) {
    ma = a.y;
    if (dir.y >= 0.0) { face = 2u; sc =  dir.x; tc = -dir.z; }
    else              { face = 3u; sc =  dir.x; tc =  dir.z; }
  } else {
    ma = a.z;
    if (dir.z >= 0.0) { face = 4u; sc = -dir.x; tc = -dir.y; }
    else              { face = 5u; sc =  dir.x; tc = -dir.y; }
  }
  let u = clamp(0.5 * (sc / max(ma, 1e-6) + 1.0), 0.0, 0.999);
  let v = clamp(0.5 * (tc / max(ma, 1e-6) + 1.0), 0.0, 0.999);
  return vec2<i32>(i32(face * 16u) + clamp(i32(floor(u * 16.0)), 0, 15), i32(slot * 16u) + clamp(i32(floor(v * 16.0)), 0, 15));
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let b_slot = wid.x;
  if (b_slot >= cp.batch_count) { return; }
  let pidx = cp.probe_slots[b_slot];
  let ray_idx = lid.x;
  let dir = gi_fib_dir_128(ray_idx);
  let tc = sample_cube_face(b_slot, dir);
  let alb_m = textureLoad(scratch_alb, tc, 0);
  let nd = textureLoad(scratch_nd, tc, 0);
  let em = textureLoad(scratch_em, tc, 0).rgb;

  var flags: u32 = 0u;
  var dist = cp.max_dist;
  var oct_n = vec2<f32>(0.0);
  var alb = vec3<f32>(0.0);
  if (alb_m.a > 0.25) {
    flags = 1u;
    if (nd.w < 0.0) { flags = flags | 2u; }
    dist = clamp(nd.z, 0.0, cp.max_dist);
    oct_n = clamp(nd.xy, vec2<f32>(-1.0), vec2<f32>(1.0));
    alb = clamp(alb_m.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  }
  let ray = ProbeRay(
    u32(round(alb.r * 255.0)) | (u32(round(alb.g * 255.0)) << 8u) | (u32(round(alb.b * 255.0)) << 16u) | (flags << 24u),
    u32(round((oct_n.x * 0.5 + 0.5) * 255.0)) | (u32(round((oct_n.y * 0.5 + 0.5) * 255.0)) << 8u) | (pack2x16float(vec2<f32>(0.0, dist)) & 0xffff0000u),
    gi_pack_rgb9e5(em),
  );
  probe_rays[pidx * 128u + ray_idx] = ray;
  wg_rays[ray_idx] = ray;
  workgroupBarrier();

  if (ray_idx == 0u) {
    var back_count: u32 = 0u;
    var closest_back_d: f32 = 1e6;
    var closest_back_dir = vec3<f32>(0.0);
    var closest_front_d: f32 = 1e6;
    var farthest_front_d: f32 = 0.0;
    var farthest_front_dir = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < 128u; i = i + 1u) {
      let r = wg_rays[i];
      let rf = (r.albedo_mask >> 24u) & 255u;
      let rd = unpack2x16float(r.oct_norm_dist).y;
      let dvec = gi_fib_dir_128(i);
      if ((rf & 2u) != 0u) {
        back_count += 1u;
        if (rd < closest_back_d) { closest_back_d = rd; closest_back_dir = dvec; }
      } else if ((rf & 1u) != 0u) {
        if (rd < closest_front_d) { closest_front_d = rd; }
        if (rd > farthest_front_d) { farthest_front_d = rd; farthest_front_dir = dvec; }
      }
    }
    let max_off = cp.cell_size.xyz * 0.40;
    var off = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (back_count > 32u) {
      let push = closest_back_dir * (closest_back_d + 0.06);
      if (all(abs(push) <= max_off)) {
        off = vec4<f32>(push, 1.0);
      } else {
        off = vec4<f32>(0.0, 0.0, 0.0, -1.0);
      }
    } else if (closest_front_d < 0.06 && farthest_front_d > 0.25) {
      off = vec4<f32>(clamp(farthest_front_dir * min(0.06 - closest_front_d, 0.05), -max_off, max_off), 1.0);
    }
    probe_offsets[pidx] = off;
  }
}
`;

// Frame-0 anchor broadcast: copies center anchor's 128 rays into all uncaptured probes so frame 0 has coherent bounce immediately!
const SEED_ANCHOR_RAYS_WGSL = /* wgsl */ `
struct ProbeRay { albedo_mask: u32, oct_norm_dist: u32, emissive_rgb9e5: u32 }
struct SeedParams { anchor_slot: u32, probe_count: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> sp: SeedParams;
@group(0) @binding(1) var<storage, read_write> probe_rays: array<ProbeRay>;
@group(0) @binding(2) var<storage, read_write> probe_offsets: array<vec4<f32>>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let pidx = wid.x;
  if (pidx >= sp.probe_count || pidx == sp.anchor_slot) { return; }
  probe_rays[pidx * 128u + lid.x] = probe_rays[sp.anchor_slot * 128u + lid.x];
  if (lid.x == 0u) {
    probe_offsets[pidx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
}
`;

// 100% Core WebGPU 1.0 Fragment Shader updating rg16float Chebyshev (r, r^2) visibility atlas!
const PROBE_VIS_FRAG_WGSL = /* wgsl */ `
${PROBE_GI_COMMON_WGSL}

struct ProbeRay { albedo_mask: u32, oct_norm_dist: u32, emissive_rgb9e5: u32 }
struct VisParams {
  cols: u32,
  rows: u32,
  probe_count: u32,
  _pad0: u32,
  max_dist: f32,
  _pad1: f32,
  _pad2: f32,
  _pad3: f32,
}

@group(0) @binding(0) var<uniform> vp: VisParams;
@group(0) @binding(1) var<storage, read> probe_rays: array<ProbeRay>;

@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  let x = f32((vid & 1u) << 2u) - 1.0;
  let y = f32((vid & 2u) << 1u) - 1.0;
  return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let px = u32(floor(pos.x));
  let py = u32(floor(pos.y));
  let col = px / 18u;
  let row = py / 18u;
  let pidx = row * vp.cols + col;
  if (pidx >= vp.probe_count) { return vec4<f32>(vp.max_dist, vp.max_dist * vp.max_dist, 0.0, 1.0); }

  var ix = i32(px % 18u) - 1;
  var iy = i32(py % 18u) - 1;
  if (ix < 0) { ix = 0; iy = 15 - clamp(iy, 0, 15); }
  else if (ix > 15) { ix = 15; iy = 15 - clamp(iy, 0, 15); }
  if (iy < 0) { iy = 0; ix = 15 - clamp(ix, 0, 15); }
  else if (iy > 15) { iy = 15; ix = 15 - clamp(ix, 0, 15); }

  let oct_p = ((vec2<f32>(f32(ix), f32(iy)) + vec2<f32>(0.5)) / 16.0) * 2.0 - vec2<f32>(1.0);
  let tex_dir = gi_oct_decode(oct_p);
  var sum_r = 0.0;
  var sum_r2 = 0.0;
  var sum_w = 0.0;
  let base = pidx * 128u;
  for (var i: u32 = 0u; i < 128u; i = i + 1u) {
    let dir = gi_fib_dir_128(i);
    let c = max(dot(tex_dir, dir), 0.0);
    if (c > 0.0) {
      let w = pow(c, 32.0);
      if (w > 1e-4) {
        let d = clamp(unpack2x16float(probe_rays[base + i].oct_norm_dist).y, 0.0, vp.max_dist);
        sum_r += d * w;
        sum_r2 += d * d * w;
        sum_w += w;
      }
    }
  }
  let mr = select(vp.max_dist, sum_r / sum_w, sum_w > 1e-5);
  let mr2 = select(vp.max_dist * vp.max_dist, sum_r2 / sum_w, sum_w > 1e-5);
  return vec4<f32>(mr, mr2, 0.0, 1.0);
}
`;

// Flat Cache-Resident Infinite-Bounce Compute Relight (reuses live CSM3 cascade-2 + punctual lights + PMREM sky!)
const PROBE_RELIGHT_WGSL = /* wgsl */ `
${PROBE_GI_COMMON_WGSL}

struct ProbeRay { albedo_mask: u32, oct_norm_dist: u32, emissive_rgb9e5: u32 }

struct PunctualLight {
  pos_range: vec4<f32>, // xyz = pos, w = range (0 = infinite)
  color_decay: vec4<f32>, // rgb = color*intensity, w = decay
}

struct RelightParams {
  grid: vec4<u32>,          // gx, gy, gz, cols
  batch: vec4<u32>,         // rows, start_probe, batch_probes, probe_count
  flags: vec4<u32>,         // bit0=hasSun, bit1=hasCsm2, bit2=hasEnvCube, punctualCount, shadowLayer, 0
  scroll: vec4<i32>,        // sx, sy, sz, 0
  bmin: vec4<f32>,          // xyz, hysteresis
  bmax: vec4<f32>,          // xyz, max_dist
  sun_dir: vec4<f32>,       // xyz, envIntensity
  sun_color: vec4<f32>,     // rgb, csm2Bias
  sky_fallback: vec4<f32>,  // rgb, csm2NormalBias
  shadow_vp: mat4x4<f32>,
  punctual: array<PunctualLight, 4>,
}

@group(0) @binding(0) var<uniform> rl: RelightParams;
@group(0) @binding(1) var<storage, read> probe_rays: array<ProbeRay>;
@group(0) @binding(2) var<storage, read> probe_offsets: array<vec4<f32>>;
@group(0) @binding(3) var shadow_arr: texture_depth_2d_array;
@group(0) @binding(4) var shadow_cmp: sampler_comparison;
@group(0) @binding(5) var prev_irr: texture_2d<f32>;
@group(0) @binding(6) var vis_atlas: texture_2d<f32>;
@group(0) @binding(7) var env_diffuse: texture_cube<f32>;
@group(0) @binding(8) var linear_sampler: sampler;
@group(0) @binding(9) var dst_irr: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var<storage, read_write> max_delta_atomic: array<atomic<u32>, 4>;

var<workgroup> shared_rad: array<vec3<f32>, 128>;
var<workgroup> shared_dir: array<vec3<f32>, 128>;
var<workgroup> wg_delta: array<f32, 128>;

fn slot_world_pos(slot: u32) -> vec3<f32> {
  let gx = rl.grid.x;
  let gy = rl.grid.y;
  let gz = rl.grid.z;
  let wx = slot % gx;
  let wy = (slot / gx) % gy;
  let wz = slot / (gx * gy);
  let ix = gi_pos_mod(i32(wx) - rl.scroll.x, i32(gx));
  let iy = gi_pos_mod(i32(wy) - rl.scroll.y, i32(gy));
  let iz = gi_pos_mod(i32(wz) - rl.scroll.z, i32(gz));
  let f = vec3<f32>(
    f32(ix) / f32(max(gx - 1u, 1u)),
    f32(iy) / f32(max(gy - 1u, 1u)),
    f32(iz) / f32(max(gz - 1u, 1u)),
  );
  return mix(rl.bmin.xyz, rl.bmax.xyz, f) + probe_offsets[slot].xyz;
}

fn sample_csm2(wpos: vec3<f32>, n: vec3<f32>) -> f32 {
  if ((rl.flags.x & 2u) == 0u) { return 1.0; }
  let sp = rl.shadow_vp * vec4<f32>(wpos + n * max(rl.sky_fallback.w, 0.025), 1.0);
  let ndc = sp.xyz / max(sp.w, 1e-6);
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && ndc.z >= 0.0 && ndc.z <= 1.0;
  let c = textureSampleCompareLevel(
    shadow_arr, shadow_cmp,
    clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)),
    i32(rl.flags.z),
    clamp(ndc.z - max(rl.sun_color.w, 0.002), 0.0, 1.0),
  );
  return select(1.0, c, in_bounds);
}

fn sample_prev_volume(wpos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  let gx = rl.grid.x;
  let gy = rl.grid.y;
  let gz = rl.grid.z;
  let cols = rl.grid.w;
  let rows = rl.batch.x;
  let biased = wpos + n * 0.06;
  let span = max(rl.bmax.xyz - rl.bmin.xyz, vec3<f32>(1e-4));
  let grid_f = clamp((biased - rl.bmin.xyz) / span, vec3<f32>(0.0), vec3<f32>(1.0))
    * vec3<f32>(f32(gx - 1u), f32(gy - 1u), f32(gz - 1u));
  let base = vec3<u32>(
    min(u32(floor(grid_f.x)), gx - 2u),
    min(u32(floor(grid_f.y)), gy - 2u),
    min(u32(floor(grid_f.z)), gz - 2u),
  );
  let alpha = clamp(grid_f - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));
  var sum_i = vec3<f32>(0.0);
  var sum_w = 0.0;
  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let off = vec3<u32>(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
    let pc = base + off;
    let wx = gi_pos_mod(i32(pc.x) + rl.scroll.x, i32(gx));
    let wy = gi_pos_mod(i32(pc.y) + rl.scroll.y, i32(gy));
    let wz = gi_pos_mod(i32(pc.z) + rl.scroll.z, i32(gz));
    let slot = (wz * gy + wy) * gx + wx;
    if (probe_offsets[slot].w < 0.0) { continue; }
    let pfrac = vec3<f32>(f32(pc.x) / f32(gx - 1u), f32(pc.y) / f32(gy - 1u), f32(pc.z) / f32(gz - 1u));
    let ppos = mix(rl.bmin.xyz, rl.bmax.xyz, pfrac) + probe_offsets[slot].xyz;
    let tr = mix(vec3<f32>(1.0) - alpha, alpha, vec3<f32>(off));
    var w = max(tr.x * tr.y * tr.z, 1e-4);
    let to_p = ppos - wpos;
    let dp = length(to_p);
    let dir_p = to_p / max(dp, 1e-5);
    w *= pow(max(0.001, (dot(dir_p, n) + 1.0) * 0.5), 2.0) + 0.05;
    let vis_uv = gi_atlas_uv(slot, -dir_p, cols, rows, 16.0);
    let mom = textureSampleLevel(vis_atlas, linear_sampler, vis_uv, 0.0).rg;
    if (dp > mom.x && mom.x > 1e-4) {
      let vr = max(mom.y - mom.x * mom.x, 0.002);
      let df = dp - mom.x;
      let ch = vr / (vr + df * df);
      w *= max(ch * ch * ch, 0.001);
    }
    let uv = gi_atlas_uv(slot, n, cols, rows, 8.0);
    sum_i += max(textureSampleLevel(prev_irr, linear_sampler, uv, 0.0).rgb, vec3<f32>(0.0)) * w;
    sum_w += w;
  }
  return select(vec3<f32>(0.0), sum_i / sum_w, sum_w > 1e-5);
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  if (wid.x >= rl.batch.z) { return; }
  let slot = (rl.batch.y + wid.x) % rl.batch.w;
  let ray_idx = lid.x;
  let ray = probe_rays[slot * 128u + ray_idx];
  let dir = gi_fib_dir_128(ray_idx);
  shared_dir[ray_idx] = dir;

  let flags = (ray.albedo_mask >> 24u) & 255u;
  var rad = vec3<f32>(0.0);
  if ((flags & 1u) == 0u) {
    // Sky miss -> live PMREM diffuse environment (or sky fallback)
    if ((rl.flags.x & 4u) != 0u) {
      rad = max(textureSampleLevel(env_diffuse, linear_sampler, dir, 0.0).rgb, vec3<f32>(0.0)) * rl.sun_dir.w;
    } else {
      rad = rl.sky_fallback.rgb;
    }
  } else if ((flags & 2u) == 0u) {
    let alb = vec3<f32>(
      f32(ray.albedo_mask & 255u),
      f32((ray.albedo_mask >> 8u) & 255u),
      f32((ray.albedo_mask >> 16u) & 255u),
    ) / 255.0;
    let ox = (f32(ray.oct_norm_dist & 255u) / 255.0) * 2.0 - 1.0;
    let oy = (f32((ray.oct_norm_dist >> 8u) & 255u) / 255.0) * 2.0 - 1.0;
    let n = gi_oct_decode(vec2<f32>(ox, oy));
    let dist = unpack2x16float(ray.oct_norm_dist).y;
    let hit_pos = slot_world_pos(slot) + dir * dist;
    let em = gi_unpack_rgb9e5(ray.emissive_rgb9e5);

    var direct_rad = vec3<f32>(0.0);
    if ((rl.flags.x & 1u) != 0u) {
      let sun_dir = normalize(rl.sun_dir.xyz);
      let ndotl = max(dot(n, sun_dir), 0.0);
      if (ndotl > 1e-4) {
        let vis = sample_csm2(hit_pos, n);
        direct_rad += (alb / F3D_GI_PI) * rl.sun_color.rgb * ndotl * vis;
      }
    }
    let p_count = min(rl.flags.y, 4u);
    for (var pi: u32 = 0u; pi < p_count; pi = pi + 1u) {
      let pl = rl.punctual[pi];
      let to_l = pl.pos_range.xyz - hit_pos;
      let d2 = dot(to_l, to_l);
      let d = sqrt(max(d2, 1e-4));
      let ldir = to_l / d;
      let ndotl = max(dot(n, ldir), 0.0);
      if (ndotl > 1e-4) {
        var atten = 1.0 / max(pow(d, max(pl.color_decay.w, 0.0)), 0.01);
        if (pl.pos_range.w > 0.0) {
          let r_rat = clamp(d / pl.pos_range.w, 0.0, 1.0);
          let w_cut = max(1.0 - r_rat * r_rat * r_rat * r_rat, 0.0);
          atten *= w_cut * w_cut;
        }
        direct_rad += (alb / F3D_GI_PI) * pl.color_decay.rgb * ndotl * atten;
      }
    }
    let bounce_irr = sample_prev_volume(hit_pos, n);
    rad = em + direct_rad + (alb / F3D_GI_PI) * bounce_irr;
  }
  shared_rad[ray_idx] = clamp(rad, vec3<f32>(0.0), vec3<f32>(64.0));
  workgroupBarrier();

  let cols = rl.grid.w;
  let col = slot % cols;
  let row = slot / cols;
  let hyst = clamp(rl.bmin.w, 0.0, 0.98);
  var local_delta: f32 = 0.0;
  if (ray_idx < 100u) {
    let tx = ray_idx % 10u;
    let ty = ray_idx / 10u;
    var ix = i32(tx) - 1;
    var iy = i32(ty) - 1;
    if (ix < 0) { ix = 0; iy = 7 - clamp(iy, 0, 7); }
    else if (ix > 7) { ix = 7; iy = 7 - clamp(iy, 0, 7); }
    if (iy < 0) { iy = 0; ix = 7 - clamp(ix, 0, 7); }
    else if (iy > 7) { iy = 7; ix = 7 - clamp(ix, 0, 7); }

    let oct_p = ((vec2<f32>(f32(ix), f32(iy)) + vec2<f32>(0.5)) / 8.0) * 2.0 - vec2<f32>(1.0);
    let tex_n = gi_oct_decode(oct_p);
    var sum_irr = vec3<f32>(0.0);
    var sum_w = 0.0;
    for (var k: u32 = 0u; k < 128u; k = k + 1u) {
      let c = max(dot(tex_n, shared_dir[k]), 0.0);
      if (c > 0.0) {
        sum_irr += shared_rad[k] * c;
        sum_w += c;
      }
    }
    let new_irr = select(vec3<f32>(0.0), (sum_irr / sum_w) * F3D_GI_PI, sum_w > 1e-5);
    let dst_coord = vec2<i32>(i32(col * 10u + tx), i32(row * 10u + ty));
    let old_irr = max(textureLoad(prev_irr, dst_coord, 0).rgb, vec3<f32>(0.0));
    let blended = mix(new_irr, old_irr, hyst);
    textureStore(dst_irr, dst_coord, vec4<f32>(clamp(blended, vec3<f32>(0.0), vec3<f32>(64.0)), 1.0));
    if (tx >= 1u && tx <= 8u && ty >= 1u && ty <= 8u) {
      local_delta = clamp(length(blended - old_irr) / max(length(blended), 0.25), 0.0, 100.0);
    }
  }
  wg_delta[ray_idx] = local_delta;
  workgroupBarrier();
  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    if (ray_idx < stride) {
      wg_delta[ray_idx] = max(wg_delta[ray_idx], wg_delta[ray_idx + stride]);
    }
    workgroupBarrier();
  }
  if (ray_idx == 0u) {
    atomicMax(&max_delta_atomic[0], bitcast<u32>(wg_delta[0]));
  }
}
`;

const COPY_IRR_ATLAS_WGSL = /* wgsl */ `
@group(0) @binding(0) var src_irr: texture_2d<f32>;
@group(0) @binding(1) var dst_irr: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(dst_irr);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  textureStore(dst_irr, vec2<i32>(gid.xy), textureLoad(src_irr, vec2<i32>(gid.xy), 0));
}
`;

// Both owners must agree on the identity of the published stream. A new
// attribute (or interleaved owner) can start at the same version and count.
const probeStreams = new WeakMap();
let nextStream = 0;
function probeStream(attribute) {
  if (!attribute) return 0;
  const owner = attribute.data ?? attribute, version = owner.version, count = attribute.count;
  const old = probeStreams.get(attribute);
  if (old && old.owner === owner && old.version === version && old.count === count) return old.id;
  const id = ++nextStream;
  probeStreams.set(attribute, {owner, version, count, id});
  return id;
}

// Each capture owner has an independent residency. GI may borrow a matching
// reflection mesh for this encoding only. Both use the same 32-byte layout.
export function createProbeGeometryCache(device, {lend = false} = {}) {
  let disposed = false;
  // Geometry upload cache (bounded 16 MB with deferred retirement)
  let geoCache = new WeakMap();
  const selection = [];
  let revision = 0;
  function captureRevision(meshes) {
    // Transform and material signatures do not cover topology or ranges.
    // Compare the ordered selectors without retaining the scene or its arrays.
    let cursor = 0, changed = false;
    function check(value) {
      if (selection[cursor] !== value) { selection[cursor] = value; changed = true; }
      cursor++;
    }
    for (const mesh of meshes) {
      const g = mesh.geometry, a = g?.attributes;
      check(probeStream(a?.position)); check(probeStream(a?.normal));
      check(probeStream(a?.uv)); check(probeStream(g?.index));
      check(g?.drawRange?.start); check(g?.drawRange?.count);
      check(mesh.first); check(mesh.count);
    }
    if (selection.length !== cursor || changed) revision++;
    selection.length = cursor;
    return revision;
  }
  const ownedGeoBufs = new Map();
  const deferredRetireBufs = [];
  let geoCacheBytes = 0;
  const MAX_GEO_CACHE_BYTES = 16 * 1024 * 1024;
  function deferDestroyBuffers(bufs) {
    if (!bufs.length) return;
    const done = device.queue.onSubmittedWorkDone?.();
    if (done && typeof done.finally === 'function') {
      done.finally(() => { for (const b of bufs) b.destroy(); }).catch(() => {});
    } else {
      for (const b of bufs) b.destroy();
    }
  }
  function useGeometry(entry, submission) {
    // Untracked or overlapping encoders still read this version. Keep it
    // immutable for its remaining lifetime if we cannot prove queue order.
    if (entry.submission !== submission) {
      entry.submission = entry.submission?.submitted ? submission : null;
      ownedGeoBufs.set(entry.vbuf, entry.submission);
      if (entry.ibuf) ownedGeoBufs.set(entry.ibuf, entry.submission);
    }
    return entry;
  }
  function evict(buffer, lastUse) {
    // A queue fence cannot cover an unsubmitted encoder. For those versions
    // let WebGPU release the buffer when the referencing commands go away.
    if (lastUse?.submitted) deferredRetireBufs.push(buffer);
  }
  function uploadPacked(buffer, data, previous, borrowed = false) {
    // A naturally aligned index stream can be compared in place. Only retain
    // private words: the application can change its array between passes.
    let words = new Int32Array(data.buffer, data.byteOffset, data.byteLength / 4);
    let first = 0, end = words.length;
    if (previous && previous.length === end) {
      while (end >= 8 && ((previous[end - 1] ^ words[end - 1]) | (previous[end - 2] ^ words[end - 2]) |
        (previous[end - 3] ^ words[end - 3]) | (previous[end - 4] ^ words[end - 4]) |
        (previous[end - 5] ^ words[end - 5]) | (previous[end - 6] ^ words[end - 6]) |
        (previous[end - 7] ^ words[end - 7]) | (previous[end - 8] ^ words[end - 8])) === 0) end -= 8;
      while (end > 0 && previous[end - 1] === words[end - 1]) end--;
      if (!end) return previous;
      while (first < end && previous[first] === words[first]) first++;
    }
    if (borrowed) words = words.slice();
    if (first < end) device.queue.writeBuffer(buffer, first * 4, words, first, end - first);
    return words;
  }
  function getOrUploadGeometry(geometry, submission, reflectionGeometry = null) {
    const pos = geometry?.attributes?.position;
    if (!pos || pos.count <= 0) return null;
    if (!pos.array && typeof pos.getX !== 'function') return null;
    const norm = geometry.attributes?.normal;
    const uv = geometry.attributes?.uv;
    const idx = geometry.index;
    const posVer = probeStream(pos), normVer = probeStream(norm), uvVer = probeStream(uv), idxVer = probeStream(idx);
    const vKey = `${posVer}:${normVer}:${uvVer}:${idxVer}`;
    const prev = geoCache.get(geometry);
    if (prev?.vbuf && prev.vKey === vKey) return useGeometry(prev, submission);
    const shared = reflectionGeometry?.(device, geometry, vKey, pos, norm, uv, idx);
    if (shared) return shared;

    const vCount = pos.count;
    const vBytes = vCount * 32;
    const idxIsU32 = Boolean(idx && (idx.array instanceof Uint32Array || vCount > 65535));
    const idxBytes = idx && idx.count > 0 ? Math.ceil((idx.count * (idxIsU32 ? 4 : 2)) / 4) * 4 : 0;

    // An index or UV update is not permission to upload new CPU positions.
    // Keep accepted lanes even when an overlapping encoder needs new buffers.
    const prior = prev?.vertices?.length === vCount * 8 ? new Float32Array(prev.vertices.buffer) : null;
    const keepPos = prior && posVer === prev.posVer;
    const keepNorm = prior && normVer === prev.normVer;
    const keepUv = prior && uvVer === prev.uvVer;
    const packed = keepPos && keepNorm && keepUv ? prior : new Float32Array(vCount * 8);
    const posFast = !pos.isInterleavedBufferAttribute && pos.array instanceof Float32Array;
    const normFast = Boolean(norm && !norm.isInterleavedBufferAttribute && norm.array instanceof Float32Array);
    const uvFast = Boolean(uv && !uv.isInterleavedBufferAttribute && uv.array instanceof Float32Array);
    const pArr = posFast ? pos.array : null;
    const pStride = pos.itemSize || 3;
    const nArr = normFast ? norm.array : null;
    const nStride = norm?.itemSize || 3;
    const uArr = uvFast ? uv.array : null;
    const uStride = uv?.itemSize || 2;
    const hasNormGetter = Boolean(norm && typeof norm.getX === 'function');
    const hasUvGetter = Boolean(uv && typeof uv.getX === 'function');
    if (!keepPos && pArr && !norm && !uv && pStride === 3 && pArr.length >= vCount * 3) {
      for (let i = 0, o = 0; i < vCount * 3; i += 3, o += 8) {
        packed[o] = pArr[i]; packed[o + 1] = pArr[i + 1]; packed[o + 2] = pArr[i + 2];
        packed[o + 4] = 1;
      }
    } else if (!keepPos && !keepNorm && pArr && nArr && !uv && pStride === 3 && nStride === 3 &&
        pArr.length >= vCount * 3 && nArr.length >= vCount * 3) {
      // Contiguous XYZ and normal streams. The fresh array already has zero UVs.
      for (let i = 0, o = 0; i < vCount * 3; i += 3, o += 8) {
        packed[o] = pArr[i]; packed[o + 1] = pArr[i + 1]; packed[o + 2] = pArr[i + 2];
        packed[o + 3] = nArr[i]; packed[o + 4] = nArr[i + 1]; packed[o + 5] = nArr[i + 2];
      }
    } else if (packed !== prior) for (let i = 0; i < vCount; i++) {
      const o = i * 8;
      if (keepPos) {
        packed[o] = prior[o]; packed[o + 1] = prior[o + 1]; packed[o + 2] = prior[o + 2];
      } else if (posFast) {
        packed[o] = pArr[i * pStride] ?? 0;
        packed[o + 1] = pArr[i * pStride + 1] ?? 0;
        packed[o + 2] = pArr[i * pStride + 2] ?? 0;
      } else {
        packed[o] = pos.getX(i) ?? 0;
        packed[o + 1] = pos.getY(i) ?? 0;
        packed[o + 2] = pos.getZ(i) ?? 0;
      }
      if (keepNorm) {
        packed[o + 3] = prior[o + 3]; packed[o + 4] = prior[o + 4]; packed[o + 5] = prior[o + 5];
      } else if (normFast) {
        packed[o + 3] = nArr[i * nStride] ?? 0;
        packed[o + 4] = nArr[i * nStride + 1] ?? 1;
        packed[o + 5] = nArr[i * nStride + 2] ?? 0;
      } else if (hasNormGetter) {
        packed[o + 3] = norm.getX(i) ?? 0;
        packed[o + 4] = norm.getY(i) ?? 1;
        packed[o + 5] = norm.getZ(i) ?? 0;
      } else {
        packed[o + 3] = 0; packed[o + 4] = 1; packed[o + 5] = 0;
      }
      if (keepUv) {
        packed[o + 6] = prior[o + 6]; packed[o + 7] = prior[o + 7];
      } else if (uvFast) {
        packed[o + 6] = uArr[i * uStride] ?? 0;
        packed[o + 7] = uArr[i * uStride + 1] ?? 0;
      } else if (hasUvGetter) {
        packed[o + 6] = uv.getX(i) ?? 0;
        packed[o + 7] = uv.getY(i) ?? 0;
      }
    }

    let indexData = null, indexFormat = null, count = vCount, borrowed = false;
    if (idx && idx.array && idx.count > 0) {
      indexFormat = idxIsU32 ? 'uint32' : 'uint16';
      count = idx.count;
      if (prev?.indices?.byteLength === idxBytes && idxVer === prev.idxVer && indexFormat === prev.indexFormat) {
        indexData = prev.indices;
      } else {
        const raw = idx.array.length > count ? idx.array.subarray(0, count) : idx.array;
        const Index = idxIsU32 ? Uint32Array : Uint16Array;
        const src = raw instanceof Index ? raw : Index.from(raw);
        borrowed = !(src.byteLength & 3) && !(src.byteOffset & 3) &&
          src.buffer instanceof ArrayBuffer && !src.buffer.resizable;
        if (borrowed) indexData = src;
        else {
          indexData = new Uint8Array(Math.ceil(src.byteLength / 4) * 4);
          indexData.set(new Uint8Array(src.buffer, src.byteOffset, src.byteLength));
        }
      }
    }
    // Packing can invoke getters. Recheck ownership before the first write.
    const current = geoCache.get(geometry);
    const reuse = submission && !submission.submitted && prev?.vbuf && current === prev &&
      prev.submission?.submitted && prev.vbuf.size === vBytes && (prev.ibuf?.size ?? 0) === idxBytes &&
      (indexData?.byteLength ?? 0) === idxBytes && indexFormat === prev.indexFormat;
    let vbuf, vertices, ibuf = null, indices = null;
    try {
      if (reuse) geoCache.delete(geometry);
      vbuf = reuse ? prev.vbuf : device.createBuffer({ size: vBytes, usage: BUF_VERTEX | BUF_COPY_DST });
      if (indexData) ibuf = reuse ? prev.ibuf : device.createBuffer({ size: indexData.byteLength, usage: BUF_INDEX | BUF_COPY_DST });
      vertices = reuse && packed === prior ? prev.vertices : uploadPacked(vbuf, packed, reuse && prev.vertices);
      if (ibuf) indices = reuse && indexData === prev.indices ? prev.indices :
        uploadPacked(ibuf, indexData, reuse && prev.indices, borrowed);
    } catch (error) {
      if (reuse) {
        // Earlier queue writes cannot be undone. Keep only the accepted CPU
        // shadow so a retry cannot accidentally publish unrelated edits.
        ownedGeoBufs.delete(vbuf);
        ownedGeoBufs.delete(ibuf);
        geoCache.set(geometry, {...prev, vbuf: null, ibuf: null, source: null});
      }
      vbuf?.destroy();
      ibuf?.destroy();
      throw error;
    }
    if (!reuse) {
      if (current) {
        if (ownedGeoBufs.delete(current.vbuf)) evict(current.vbuf, current.submission);
        if (ownedGeoBufs.delete(current.ibuf)) evict(current.ibuf, current.submission);
        geoCacheBytes -= current.bytes;
      }
      if (geoCacheBytes + vBytes + idxBytes > MAX_GEO_CACHE_BYTES) {
        for (const [buffer, lastUse] of ownedGeoBufs) evict(buffer, lastUse);
        ownedGeoBufs.clear();
        geoCache = new WeakMap();
        geoCacheBytes = 0;
      }
    }
    ownedGeoBufs.set(vbuf, submission);
    if (ibuf) ownedGeoBufs.set(ibuf, submission);
    const indexView = indices && (idxIsU32 ? new Uint32Array(indices.buffer) : new Uint16Array(indices.buffer));
    const entry = { vbuf, ibuf, indexFormat, count, vKey, posVer, normVer, uvVer, idxVer, bytes: vBytes + idxBytes, submission,
      bounds: probeVertexBounds(packed, indexView, count,
        reuse && indices === prev.indices && count === prev.count ? prev.bounds : null) };
    if (entry.bytes <= MAX_GEO_CACHE_BYTES) {
      entry.vertices = vertices;
      entry.indices = indices;
    }
    // Both probe passes pack the same 32-byte vertex. Only lend direct arrays:
    // reading a custom attribute through its getters can have observable effects.
    if (lend && posFast && (!norm || normFast) && (!uv || uvFast) &&
        (!idx || ((idx.array instanceof Uint16Array || idx.array instanceof Uint32Array) && idx.count === idx.array.length))) {
      entry.source = {pos, norm, uv, idx, pArr, nArr, uArr, indices: idx?.array, pStride, nStride, uStride};
    }
    if (!reuse) geoCacheBytes += entry.bytes;
    geoCache.set(geometry, entry);
    return entry;
  }
  return {
    getOrUploadGeometry, captureRevision,
    // The visual pipeline encodes GI alongside reflection capture. Consult the
    // live cache so eviction or disposal invalidates the loan immediately.
    borrowGeometry(targetDevice, geometry, vKey, pos, norm, uv, idx, submission = null) {
      if (disposed || device !== targetDevice) return null;
      const entry = geoCache.get(geometry), s = entry?.source;
      if (!s || entry.vKey !== vKey || pos !== s.pos || norm !== s.norm || uv !== s.uv || idx !== s.idx ||
          pos.array !== s.pArr || (norm?.array ?? null) !== s.nArr || (uv?.array ?? null) !== s.uArr ||
          idx?.array !== s.indices || pos.isInterleavedBufferAttribute || norm?.isInterleavedBufferAttribute ||
          uv?.isInterleavedBufferAttribute || (pos.itemSize || 3) !== s.pStride ||
          (norm?.itemSize || 3) !== s.nStride || (uv?.itemSize || 2) !== s.uStride) return null;
      return useGeometry(entry, submission);
    },
    retire() {
      if (deferredRetireBufs.length) deferDestroyBuffers(deferredRetireBufs.splice(0));
    },
    dispose() {
      disposed = true;
      geoCache = new WeakMap();
      for (const b of ownedGeoBufs.keys()) b.destroy();
      ownedGeoBufs.clear();
      for (const b of deferredRetireBufs.splice(0)) b.destroy();
    },
  };
}

// ---------------------------------------------------------------------------
// Production WebGPU Probe GI Engine Owner
// ---------------------------------------------------------------------------
export async function createGpuProbeGiEngine(device, {
  grid = [8, 4, 8],
  maxSpan = 36.0,
  maxProbesPerFrame = 4,
  maxTrianglesPerFrame = 200000,
  label = 'f3d-probe-gi',
  checkLive,
} = {}) {
  const gx = Math.max(2, grid[0] | 0);
  const gy = Math.max(2, grid[1] | 0);
  const gz = Math.max(2, grid[2] | 0);
  const faceLayout = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 80 } }],
  });
  const drawLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 96 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ],
  });
  const capPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [faceLayout, drawLayout] });

  const VERT_LAYOUT = {
    arrayStride: 32,
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },  // pos
      { shaderLocation: 1, offset: 12, format: 'float32x3' }, // normal
      { shaderLocation: 2, offset: 24, format: 'float32x2' }, // uv
    ],
  };

  const [capPipe, compactPipe, seedPipe, visPipe, relightPipe, copyIrrPipe] = await Promise.all([
    device.createRenderPipelineAsync({
      label: `${label}/capture`,
      layout: capPipeLayout,
      vertex: { module: device.createShaderModule({ code: PROBE_CAPTURE_WGSL }), entryPoint: 'vs_main', buffers: [VERT_LAYOUT] },
      fragment: {
        module: device.createShaderModule({ code: PROBE_CAPTURE_WGSL }),
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba8unorm' }, { format: 'rgba16float' }, { format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    }),
    device.createComputePipelineAsync({ label: `${label}/compact`, layout: 'auto', compute: { module: device.createShaderModule({ code: PROBE_COMPACT_AND_RELOC_WGSL }), entryPoint: 'main' } }),
    device.createComputePipelineAsync({ label: `${label}/seed`, layout: 'auto', compute: { module: device.createShaderModule({ code: SEED_ANCHOR_RAYS_WGSL }), entryPoint: 'main' } }),
    device.createRenderPipelineAsync({
      label: `${label}/cheb-vis`,
      layout: 'auto',
      vertex: { module: device.createShaderModule({ code: PROBE_VIS_FRAG_WGSL }), entryPoint: 'vs_main' },
      fragment: { module: device.createShaderModule({ code: PROBE_VIS_FRAG_WGSL }), entryPoint: 'fs_main', targets: [{ format: 'rg16float' }] },
      primitive: { topology: 'triangle-list' },
    }),
    device.createComputePipelineAsync({ label: `${label}/relight`, layout: 'auto', compute: { module: device.createShaderModule({ code: PROBE_RELIGHT_WGSL }), entryPoint: 'main' } }),
    device.createComputePipelineAsync({ label: `${label}/copy-irr`, layout: 'auto', compute: { module: device.createShaderModule({ code: COPY_IRR_ATLAS_WGSL }), entryPoint: 'main' } }),
  ]);
  checkLive?.();
  return allocateVisualResources(device, fixed => prepareProbeGi(device, fixed, {
    gx, gy, gz, maxSpan, maxProbesPerFrame, maxTrianglesPerFrame, label,
    faceLayout, drawLayout, capPipe, compactPipe, seedPipe, visPipe, relightPipe, copyIrrPipe,
  }));
}

function prepareProbeGi(device, fixed, {
  gx, gy, gz, maxSpan, maxProbesPerFrame, maxTrianglesPerFrame, label,
  faceLayout, drawLayout, capPipe, compactPipe, seedPipe, visPipe, relightPipe, copyIrrPipe,
}) {
  const probeCount = gx * gy * gz;
  const cols = probeCount >= 512 ? 32 : 16;
  const rows = Math.ceil(probeCount / cols);

  const linearSampler = device.createSampler({
    label: `${label}/linear`, magFilter: 'linear', minFilter: 'linear',
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
  });
  const shadowCmp = device.createSampler({
    label: `${label}/shadow-cmp`, compare: 'less-equal', magFilter: 'linear', minFilter: 'linear',
  });

  // Fallback 1x1 white texture, dummy 1x1x3 depth array, dummy 1x1 cube
  const whiteTex = fixed.texture({ size: [1, 1, 1], format: 'rgba8unorm', usage: TEX_BINDING | COPY_DST });
  device.queue.writeTexture({ texture: whiteTex }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, [1, 1, 1]);
  const whiteView = whiteTex.createView();

  const dummyShadowTex = fixed.texture({ size: [1, 1, 3], format: 'depth32float', usage: TEX_BINDING | RENDER_ATTACHMENT });
  const dummyShadowView = dummyShadowTex.createView({ dimension: '2d-array' });
  const dummyCubeTex = fixed.texture({ size: [1, 1, 6], format: 'rgba16float', usage: TEX_BINDING });
  const dummyCubeView = dummyCubeTex.createView({ dimension: 'cube' });

  // Persistent steady-state GI resources (~1.09 MB for 256 probes / ~2.18 MB for 512 probes!)
  const rayBuf = fixed.buffer({ label: `${label}/rays`, size: probeCount * 128 * 12, usage: BUF_STORAGE | BUF_COPY_DST });
  const offsetsBuf = fixed.buffer({ label: `${label}/offsets`, size: probeCount * 16, usage: BUF_STORAGE | BUF_COPY_DST });
  const deltaBuf = fixed.buffer({ label: `${label}/delta`, size: 16, usage: BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST });
  const deltaReadBuf = fixed.buffer({ label: `${label}/delta-read`, size: 16, usage: BUF_COPY_DST | BUF_MAP_READ });
  const rayBufBinding = { buffer: rayBuf };
  const offsetsBufBinding = { buffer: offsetsBuf };
  const deltaBufBinding = { buffer: deltaBuf };

  const irrTex = [0, 1].map((i) => fixed.texture({
    label: `${label}/irr-${i}`, size: [cols * 10, rows * 10, 1], format: 'rgba16float', usage: TEX_BINDING | STORAGE_BINDING,
  }));
  const irrViews = irrTex.map((t) => t.createView());
  const visTex = fixed.texture({
    label: `${label}/vis-rg16f`, size: [cols * 18, rows * 18, 1], format: 'rg16float', usage: RENDER_ATTACHMENT | TEX_BINDING,
  });
  const visView = visTex.createView();

  // Transient 96x64 mini-cube capture scratch (~147 KB)
  const scratchAlb = fixed.texture({ label: `${label}/sc-alb`, size: [96, 64, 1], format: 'rgba8unorm', usage: RENDER_ATTACHMENT | TEX_BINDING });
  const scratchNd = fixed.texture({ label: `${label}/sc-nd`, size: [96, 64, 1], format: 'rgba16float', usage: RENDER_ATTACHMENT | TEX_BINDING });
  const scratchEm = fixed.texture({ label: `${label}/sc-em`, size: [96, 64, 1], format: 'rgba16float', usage: RENDER_ATTACHMENT | TEX_BINDING });
  const scratchDepth = fixed.texture({ label: `${label}/sc-depth`, size: [96, 64, 1], format: 'depth24plus', usage: RENDER_ATTACHMENT });
  const scratchAlbView = scratchAlb.createView();
  const scratchNdView = scratchNd.createView();
  const scratchEmView = scratchEm.createView();
  const scratchDepthView = scratchDepth.createView();

  const faceUniBuf = fixed.buffer({ label: `${label}/u-face`, size: 24 * 256, usage: BUF_UNIFORM | BUF_COPY_DST });
  const MAX_PROBE_DRAWS = 256;
  const drawUniBuf = fixed.buffer({ label: `${label}/u-draw`, size: MAX_PROBE_DRAWS * 256, usage: BUF_UNIFORM | BUF_COPY_DST });
  const compactUniBuf = fixed.buffer({ label: `${label}/u-compact`, size: 48, usage: BUF_UNIFORM | BUF_COPY_DST });
  const seedUniBuf = fixed.buffer({ label: `${label}/u-seed`, size: 16, usage: BUF_UNIFORM | BUF_COPY_DST });
  const visUniBuf = fixed.buffer({ label: `${label}/u-vis`, size: 32, usage: BUF_UNIFORM | BUF_COPY_DST });
  const relightUniforms = createProbeRelightUniforms();
  const relightUniBuf = fixed.buffer({ label: `${label}/u-relight`, size: relightUniforms.u32.byteLength, usage: BUF_UNIFORM | BUF_COPY_DST });
  const sampleUniBuf = fixed.buffer({ label: `${label}/u-sample`, size: PROBE_GI_SAMPLE_UNIFORM_BYTES, usage: BUF_UNIFORM | BUF_COPY_DST });

  const faceBg = device.createBindGroup({
    layout: faceLayout,
    entries: [{ binding: 0, resource: { buffer: faceUniBuf, size: 80 } }],
  });
  const defaultDrawBg = device.createBindGroup({
    layout: drawLayout,
    entries: [
      { binding: 0, resource: { buffer: drawUniBuf, size: 96 } },
      { binding: 1, resource: whiteView },
      { binding: 2, resource: whiteView },
      { binding: 3, resource: linearSampler },
    ],
  });

  const copyBgs = [0, 1].map((p) => device.createBindGroup({
    label: `${label}/copy-bg-${p}`,
    layout: copyIrrPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: irrViews[p] },
      { binding: 1, resource: irrViews[p ^ 1] },
    ],
  }));

  const bindings = createVisualBindings(device);
  const drawBgCache = new Map(); // Bounded (albedoView -> emissiveView -> sampler) bind group cache
  function getDrawBg(albView, emView, sampler) {
    if (!albView && !emView) return defaultDrawBg;
    const av = albView ?? whiteView;
    const ev = emView ?? whiteView;
    const smp = sampler ?? linearSampler;
    let m1 = drawBgCache.get(av);
    if (!m1) {
      if (drawBgCache.size > 64) drawBgCache.clear();
      m1 = new Map();
      drawBgCache.set(av, m1);
    }
    let m2 = m1.get(ev);
    if (!m2) {
      m2 = new Map();
      m1.set(ev, m2);
    }
    let bg = m2.get(smp);
    if (!bg) {
      bg = device.createBindGroup({
        layout: drawLayout,
        entries: [
          { binding: 0, resource: { buffer: drawUniBuf, size: 96 } },
          { binding: 1, resource: av },
          { binding: 2, resource: ev },
          { binding: 3, resource: smp },
        ],
      });
      m2.set(smp, bg);
    }
    return bg;
  }

  const geometryCache = createProbeGeometryCache(device);

  let disposed = false;
  let volume = null;
  const dirtySet = new Set();
  const capturedSet = new Set();
  let ping = 0;
  let relightCursor = 0;
  let relitProbes = 0;
  let lastSceneGeomSig = null, lastCaptureRevision = 0;
  let deltaReadInFlight = false;
  let sweepRevision = null, pendingRevision = null;
  let lastUpdateMs = 0;
  let isActive = false;
  const conv = createProbeGiConvergenceState({ probeCount });
  const faceUpload = new Float32Array(24 * 64);
  const drawUpload = new Float32Array(MAX_PROBE_DRAWS * 64);

  // Initialize sample uniform buffer inactive so Group 2 is always valid
  device.queue.writeBuffer(sampleUniBuf, 0, packProbeGiSampleUniforms({ active: false }));

  const steadyVramBytes =
    probeCount * 128 * 12 +
    probeCount * 16 +
    2 * (cols * 10) * (rows * 10) * 8 +
    (cols * 18) * (rows * 18) * 4;

  function pollDeltaReadback() {
    if (disposed || deltaReadInFlight || pendingRevision === null) return;
    const submittedRevision = pendingRevision;
    pendingRevision = null;
    deltaReadInFlight = true;
    deltaReadBuf.mapAsync(BUF_MAP_READ).then(() => {
      if (disposed) {
        try { deltaReadBuf.unmap(); } catch {}
        deltaReadInFlight = false;
        return;
      }
      const f = new Float32Array(deltaReadBuf.getMappedRange());
      const maxRelDelta = f[0];
      deltaReadBuf.unmap();
      deltaReadInFlight = false;
      conv.recordSweepDelta(maxRelDelta, { sweepRevision: submittedRevision });
    }).catch(() => {
      deltaReadInFlight = false;
    });
  }

  return Object.freeze({
    get disposed() { return disposed; },
    get active() { return isActive; },
    get relitProbes() { return relitProbes; },
    get compositeBinding() {
      return {
        uniformBuffer: sampleUniBuf,
        irrView: irrViews[ping],
        visView,
        offsetsBufBinding,
        sampler: linearSampler,
      };
    },
    get provenance() {
      return Object.freeze({
        mode: PROBE_GI_POLICY.mode,
        probeCount,
        capturedProbes: capturedSet.size,
        relitProbes,
        state: isActive ? conv.state : 'inactive',
        maxRelDelta: +conv.lastMaxRelDelta.toFixed(6),
        updateMs: +lastUpdateMs.toFixed(3),
        vramMb: +(steadyVramBytes / (1024 * 1024)).toFixed(3),
        coreWebGpu100Percent: true,
        disclosures: PROBE_GI_POLICY.disclosures,
      });
    },

    /**
     * Records capture (0 probes once static!) + flat infinite-bounce relight
     * (no relight dispatch once frozen) directly into `commandEncoder`.
     * Updates `sampleUniBuf` for `MRT_V15_DEFERRED_INDIRECT_COMPOSITE_WGSL`.
     */
    encodeFrame(commandEncoder, {
      cameraPos = [0, 1.5, 4],
      sceneBounds = null,
      probeMeshes = [],
      reflectionGeometry = null,
      submission = null,
      sceneGeomSig = '',
      sun = null,         // { direction, color }
      punctualLights = [], // [{ position, color, distance, decay }]
      csm2 = null,        // { view (2d-array), viewProjection, layer, bias, normalBias }
      envDiffuseView = null,
      envIntensity = 1.0,
      skyFallback = [0.08, 0.12, 0.18],
      probeBudgetScale = 1,
    } = {}) {
      if (disposed) throw new Error('F3D_PROBE_GI_DISPOSED');
      const t0 = performance.now();
      relitProbes = 0;

      // Require >= 2 opaque meshes so single-sphere void turntables use pure smooth PMREM
      if (!probeMeshes || probeMeshes.length < 2) {
        isActive = false;
        lastUpdateMs = 0;
        device.queue.writeBuffer(sampleUniBuf, 0, packProbeGiSampleUniforms({ active: false }));
        return { active: false, passesDispatched: 0 };
      }
      isActive = true;

      // 1. Update toroidal probe volume
      const nextVol = computeToroidalProbeVolume({
        cameraPos, sceneBounds, grid: [gx, gy, gz], maxSpan, prevVolume: volume,
      });
      if (nextVol.fullReset) {
        dirtySet.clear();
        capturedSet.clear();
        for (const s of nextVol.dirtySlots) dirtySet.add(s);
        conv.onHardReset();
      } else if (nextVol.dirtySlots.length > 0) {
        for (const s of nextVol.dirtySlots) {
          dirtySet.add(s);
          capturedSet.delete(s);
        }
        conv.onGeometryCaptured();
      }
      volume = nextVol;

      // Detect geometry / material changes -> re-dirty nearest probes (or full on major change)
      const revision = geometryCache.captureRevision(probeMeshes);
      if (lastSceneGeomSig !== null && (sceneGeomSig !== lastSceneGeomSig || revision !== lastCaptureRevision)) {
        for (let i = 0; i < probeCount; i++) dirtySet.add(i);
        conv.onGeometryCaptured();
      }
      lastSceneGeomSig = sceneGeomSig;
      lastCaptureRevision = revision;

      if (relightUniforms.updateLighting({ sun, punctualLights, csm2, envDiffuseView, envIntensity, skyFallback })) {
        conv.onLightChanged({ hardCut: false });
      }

      const maxDist = Math.max(
        6.0,
        Math.hypot(
          volume.bmax[0] - volume.bmin[0],
          volume.bmax[1] - volume.bmin[1],
          volume.bmax[2] - volume.bmin[2],
        ),
      );
      let passes = 0;

      // 2. Stage A: Amortized Mini-Cube G-Buffer Capture (1 synchronous anchor on frame 0; 2-4 dirty probes/frame thereafter!)
      // Zero CPU geometry/uniform overhead when `dirtySet.size === 0` (static/converged scenes!).
      const isFrame0 = capturedSet.size === 0;
      if (dirtySet.size > 0) {
        let totalSceneTris = 0;
        const preparedDraws = [];
        for (let i = 0; i < probeMeshes.length && preparedDraws.length < MAX_PROBE_DRAWS; i++) {
          const m = probeMeshes[i];
          const gpuGeo = geometryCache.getOrUploadGeometry(m.geometry, submission, reflectionGeometry);
          if (!gpuGeo) continue;
          const drRange = m.geometry?.drawRange;
          const rangeStart = Math.max(0, drRange?.start | 0);
          const rangeEnd = drRange && Number.isFinite(drRange.count)
            ? Math.min(gpuGeo.count, rangeStart + Math.max(0, drRange.count | 0))
            : gpuGeo.count;
          const gFirst = Math.max(rangeStart, m.first | 0);
          const gEnd = m.count !== undefined && Number.isFinite(m.count)
            ? Math.min(rangeEnd, gFirst + Math.max(0, m.count | 0))
            : rangeEnd;
          const drawCount = gEnd - gFirst;
          if (drawCount <= 0) continue;
          totalSceneTris += Math.floor(drawCount / 3);
          const base = preparedDraws.length * 64;
          drawUpload.set(m.worldMatrix, base);
          drawUpload[base + 16] = m.albedo[0];
          drawUpload[base + 17] = m.albedo[1];
          drawUpload[base + 18] = m.albedo[2];
          drawUpload[base + 19] = m.metalness ?? 0;
          drawUpload[base + 20] = m.emissive[0];
          drawUpload[base + 21] = m.emissive[1];
          drawUpload[base + 22] = m.emissive[2];
          const dFlags = (m.doubleSided ? 1 : 0) | (m.albedoView ? 2 : 0) | (m.emissiveView ? 4 : 0);
          drawUpload[base + 23] = dFlags;
          preparedDraws.push({
            drawIndex: preparedDraws.length,
            gpuGeo,
            drawFirst: gFirst,
            drawCount,
            worldSphere: m.worldSphere ?? null,
            bg: getDrawBg(m.albedoView, m.emissiveView, m.sampler),
          });
        }

        const batchSlots = selectDirtyProbeCaptureBatch({
          dirtySet,
          slotPositions: volume.slotPositions,
          cameraPos,
          maxProbesPerFrame,
          maxTrianglesPerFrame,
          sceneTriangles: totalSceneTris,
          isFrame0,
        });

        if (batchSlots.length > 0 && preparedDraws.length > 0) {
          device.queue.writeBuffer(drawUniBuf, 0, drawUpload, 0, preparedDraws.length * 64);
          const faceProj = persp90WebGpu(PROBE_CAPTURE_NEAR, maxDist);
          for (let b = 0; b < batchSlots.length; b++) {
            const p = volume.slotPositions[batchSlots[b]];
            for (let f = 0; f < 6; f++) {
              const [d, u] = FACE_DIRS[f];
              const vp = mulMat4(faceProj, lookAtMat4(p, d, u));
              const base = (b * 6 + f) * 64;
              faceUpload.set(vp, base);
              faceUpload[base + 16] = p[0];
              faceUpload[base + 17] = p[1];
              faceUpload[base + 18] = p[2];
              faceUpload[base + 19] = 0;
            }
          }
          device.queue.writeBuffer(faceUniBuf, 0, faceUpload, 0, batchSlots.length * 6 * 64);

          const rp = commandEncoder.beginRenderPass({
            label: `${label}/minicube-capture`,
            colorAttachments: [
              { view: scratchAlbView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
              { view: scratchNdView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: maxDist, a: 0 } },
              { view: scratchEmView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
            ],
            depthStencilAttachment: { view: scratchDepthView, depthLoadOp: 'clear', depthStoreOp: 'discard', depthClearValue: 1.0 },
          });
          rp.setPipeline(capPipe);
          for (let b = 0; b < batchSlots.length; b++) {
            const p = volume.slotPositions[batchSlots[b]];
            for (const dr of preparedDraws) {
              dr.faces = shouldCullSubTexelProbeMesh(dr.worldSphere, p) ? 0 :
                probeDrawFaces(dr, drawUpload, p);
            }
            for (let f = 0; f < 6; f++) {
              rp.setViewport(f * 16, b * 16, 16, 16, 0, 1);
              rp.setScissorRect(f * 16, b * 16, 16, 16);
              rp.setBindGroup(0, faceBg, [(b * 6 + f) * 256]);
              for (const dr of preparedDraws) drawProbeFace(rp, dr, f);
            }
          }
          rp.end();
          passes++;

          // Compact 128 x 12 B ProbeRay records + virtual backface relocation
          const cAb = new ArrayBuffer(48);
          const cU = new Uint32Array(cAb);
          const cF = new Float32Array(cAb);
          for (let b = 0; b < 4; b++) cU[b] = batchSlots[Math.min(b, batchSlots.length - 1)] >>> 0;
          cU[4] = batchSlots.length >>> 0;
          cF[5] = maxDist;
          cF.set([...volume.cellSize, 0], 8);
          device.queue.writeBuffer(compactUniBuf, 0, cAb);

          const cp = commandEncoder.beginComputePass({ label: `${label}/compact-reloc` });
          cp.setPipeline(compactPipe);
          cp.setBindGroup(0, bindings.group(compactPipe, [compactUniBuf, scratchAlbView, scratchNdView, scratchEmView, rayBufBinding, offsetsBufBinding]));
          cp.dispatchWorkgroups(batchSlots.length, 1, 1);
          cp.end();
          passes++;

          for (const s of batchSlots) {
            dirtySet.delete(s);
            capturedSet.add(s);
          }

          // Frame-0 synchronous center anchor broadcast to all uncaptured probes!
          if (isFrame0) {
            device.queue.writeBuffer(seedUniBuf, 0, new Uint32Array([batchSlots[0], probeCount, 0, 0]));
            const sp = commandEncoder.beginComputePass({ label: `${label}/seed-anchor` });
            sp.setPipeline(seedPipe);
            sp.setBindGroup(0, bindings.group(seedPipe, [seedUniBuf, rayBufBinding, offsetsBufBinding]));
            sp.dispatchWorkgroups(probeCount, 1, 1);
            sp.end();
            passes++;
          }

          // Core-WebGPU 1.0 fragment shader update of rg16float Chebyshev visibility tiles!
          const vAb = new ArrayBuffer(32);
          new Uint32Array(vAb, 0, 4).set([cols, rows, probeCount, 0]);
          new Float32Array(vAb, 16, 4).set([maxDist, 0, 0, 0]);
          device.queue.writeBuffer(visUniBuf, 0, vAb);
          const vp = commandEncoder.beginRenderPass({
            label: `${label}/cheb-vis`,
            colorAttachments: [{
              view: visView,
              loadOp: isFrame0 ? 'clear' : 'load',
              storeOp: 'store',
              clearValue: { r: maxDist, g: maxDist * maxDist, b: 0, a: 1 },
            }],
          });
          vp.setPipeline(visPipe);
          vp.setBindGroup(0, bindings.group(visPipe, [visUniBuf, rayBufBinding]));
          if (isFrame0) {
            vp.draw(3);
          } else {
            // Scissor strictly to the 2-4 newly captured 18x18 tiles!
            for (const slot of batchSlots) {
              const col = slot % cols;
              const row = Math.floor(slot / cols);
              vp.setScissorRect(col * 18, row * 18, 18, 18);
              vp.draw(3);
            }
          }
          vp.end();
          passes++;
        }
        geometryCache.retire();
      }

      // 3. Stage B: Skip relighting once the current grid and lights converge.
      const hyst = conv.nextRelightHysteresis({ capturedCount: capturedSet.size });
      if (hyst !== null) {
        const startProbe = isFrame0 ? 0 : relightCursor;
        const countNow = probeRelightCount(probeCount, startProbe, probeBudgetScale, isFrame0);
        const isSweepStart = startProbe === 0;
        const isSweepEnd = startProbe + countNow === probeCount;
        if (isSweepStart) {
          // A slow readback from before a light edit, or a sweep that
          // straddled re-capture, cannot certify the new irradiance.
          sweepRevision = !dirtySet.size && capturedSet.size === probeCount ? conv.revision : null;
          device.queue.writeBuffer(deltaBuf, 0, new Uint32Array([0, 0, 0, 0]));
        }

        const { u32: rU, i32: rI, f32: rF } = relightUniforms;
        rU.set([gx, gy, gz, cols, rows, startProbe, countNow, probeCount], 0);
        rI.set([volume.scroll[0], volume.scroll[1], volume.scroll[2], 0], 12);
        rF.set([...volume.bmin, hyst], 16);
        rF.set([...volume.bmax, maxDist], 20);
        device.queue.writeBuffer(relightUniBuf, 0, rU.buffer);

        if (countNow < probeCount) {
          const cp = commandEncoder.beginComputePass({ label: `${label}/copy-irr` });
          cp.setPipeline(copyIrrPipe);
          cp.setBindGroup(0, copyBgs[ping]);
          cp.dispatchWorkgroups(Math.ceil((cols * 10) / 8), Math.ceil((rows * 10) / 8), 1);
          cp.end();
          passes++;
        }

        const rp = commandEncoder.beginComputePass({ label: `${label}/relight` });
        rp.setPipeline(relightPipe);
        rp.setBindGroup(0, bindings.group(relightPipe, [
          relightUniBuf, rayBufBinding, offsetsBufBinding,
          csm2?.view ?? dummyShadowView, shadowCmp,
          irrViews[ping], visView,
          envDiffuseView ?? dummyCubeView, linearSampler,
          irrViews[ping ^ 1], deltaBufBinding,
        ]));
        rp.dispatchWorkgroups(countNow, 1, 1);
        rp.end();
        passes++;

        ping ^= 1;
        relitProbes = countNow;
        relightCursor = isSweepEnd ? 0 : startProbe + countNow;
        if (isSweepEnd && sweepRevision === conv.revision && !deltaReadInFlight && pendingRevision === null) {
          commandEncoder.copyBufferToBuffer(deltaBuf, 0, deltaReadBuf, 0, 16);
          pendingRevision = sweepRevision;
        }
      }

      // 4. Write composite sampling uniform for Wave 1b Group 2
      const minCell = Math.min(volume.cellSize[0], volume.cellSize[1], volume.cellSize[2]);
      device.queue.writeBuffer(sampleUniBuf, 0, packProbeGiSampleUniforms({
        active: capturedSet.size > 0,
        useChebyshev: true,
        grid: volume.grid,
        cols,
        rows,
        scroll: volume.scroll,
        bmin: volume.bmin,
        bmax: volume.bmax,
        cameraPos,
        normalBias: Math.min(0.18, minCell * 0.14),
        viewBias: Math.min(0.10, minCell * 0.08),
        probeWeight: 1.0,
      }));

      lastUpdateMs = passes > 0 ? performance.now() - t0 : 0;
      return { active: true, passesDispatched: passes, state: conv.state };
    },

    pollConvergenceReadback() {
      pollDeltaReadback();
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      bindings.clear();
      drawBgCache.clear();
      geometryCache.dispose();
      fixed.destroy();
    },
  });
}
