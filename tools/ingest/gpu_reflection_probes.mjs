/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) Auto-Placed
 * Parallax-Corrected Local Reflection Probes (`F3D-VQ2.28`).
 *
 * Closes the off-screen glossy interior reflection gap: low-roughness surfaces
 * (`roughness < 0.35`: chrome, glass trim, polished marble, car paint indoors)
 * reflect objects *behind* the camera accurately via Lagarde (2012) box-projected
 * parallax ray-AABB intersection instead of leaking outdoor global sky PMREM.
 *
 * Architecture (100% Core WebGPU 1.0, 0 extra sampled textures in Wave 1b composite!):
 *   1. Auto-places 1–4 interior reflection probes (`6 x 128^2 rgba16float`, 5 mips,
 *      ~1.05 MB each; capped to 1–2 on mobile VRAM budgets) from scene bounds and
 *      non-frustum-culled opaque geometry (`probeGiScene`), excluding small central
 *      hero meshes enclosing a probe center so a centered chrome sphere never
 *      occludes the room walls around it.
 *   2. Captures direct + emissive + ambient/hemisphere room radiance into a
 *      `128x128x6` `rgba16float` source cubemap (`alpha = 1` on geometry hit,
 *      `alpha = 0` on open sky miss) using exact WebGPU cubemap face projections.
 *      Runs ONLY on cold start or static-proof `sceneGeomSig`/`lightSig`
 *      invalidation (`0.00 ms` steady-state GPU cost!).
 *   3. Downsamples source mips and prefilters roughness levels (`r = 0..1`) via
 *      VQ2.9's GGX Hammersley Filtered Importance Sampling (FIS) algorithm with
 *      premultiplied hit-coverage alpha (zero dark halo around open windows!).
 *   4. Resolves parallax-corrected local reflections into `ssrWithProbes` using an
 *      exact algebraic merge over SSR (`w_tot = c_s + w_p - c_s * w_p`) so Wave 1b
 *      `TEX_MRT_V15_COMPOSITE_WGSL` stays strictly at 16/16 Core WebGPU 1.0
 *      sampled textures with zero layout changes.
 *
 * Honesty & Parity Contract:
 *   - Strictly inactive under `--visual-preset parity` (0 allocations, 0 passes).
 *   - Never injects synthetic probe objects into `scene.children`.
 *   - Records `isParity: false, allowParityBenchmarkClaim: false`.
 */
import { createVisualBindings } from './gpu_visual_bindings.mjs';
import { PROBE_CAPTURE_NEAR, probeVertexBounds, probeDrawFaces, drawProbeFace } from './gpu_probe_gi.mjs';
import { GBUFFER_PACKING_WGSL } from './gpu_gbuffer.mjs';
import { BOUNCE_DIELECTRIC_ALBEDO_SHOULDER_WGSL } from './gpu_xegtao.mjs';

export const REFLECTION_PROBES_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  coreWebGpu100Percent: true,
  faceResolution: 128,
  mipLevels: 5,
  desktopMaxProbes: 4,
  mobileMaxProbes: 2,
  approxMbPerProbe: 1.05,
});

export const MAX_LOCAL_REFLECTION_PROBES = 4;
export const REFLECTION_PROBE_RESOLVE_UNIFORM_BYTES = 304;

const TEX_BINDING = globalThis.GPUTextureUsage?.TEXTURE_BINDING ?? 0x04;
const STORAGE_BINDING = globalThis.GPUTextureUsage?.STORAGE_BINDING ?? 0x08;
const RENDER_ATTACHMENT = globalThis.GPUTextureUsage?.RENDER_ATTACHMENT ?? 0x10;
const COPY_DST = globalThis.GPUTextureUsage?.COPY_DST ?? 0x02;
const BUF_COPY_DST = globalThis.GPUBufferUsage?.COPY_DST ?? 0x08;
const BUF_INDEX = globalThis.GPUBufferUsage?.INDEX ?? 0x10;
const BUF_VERTEX = globalThis.GPUBufferUsage?.VERTEX ?? 0x20;
const BUF_UNIFORM = globalThis.GPUBufferUsage?.UNIFORM ?? 0x40;
const GPUShaderStage = globalThis.GPUShaderStage ?? { VERTEX: 0x1, FRAGMENT: 0x2 };

// Exact WebGPU cubemap face basis vectors matching `COMPUTE_PMREM_FIS_CUBE_WGSL` (`cube_direction`)
// and WebGPU `textureSampleLevel(cube, dir)`:
// For every face f in 0..5, right x up == +fwd, so clip = (dot(d,right), dot(d,up), A*z + B, z)
// maps NDC (ndc.x, ndc.y) to exact cubemap (u = 0.5*ndc.x + 0.5, v = 0.5 - 0.5*ndc.y).
const CUBE_FACE_BASIS = Object.freeze([
  // +X: d = (+1, +ndc.y, -ndc.x)
  { right: [0, 0, -1], up: [0, 1, 0], fwd: [1, 0, 0] },
  // -X: d = (-1, +ndc.y, +ndc.x)
  { right: [0, 0, 1], up: [0, 1, 0], fwd: [-1, 0, 0] },
  // +Y: d = (+ndc.x, +1, -ndc.y)
  { right: [1, 0, 0], up: [0, 0, -1], fwd: [0, 1, 0] },
  // -Y: d = (+ndc.x, -1, +ndc.y)
  { right: [1, 0, 0], up: [0, 0, 1], fwd: [0, -1, 0] },
  // +Z: d = (+ndc.x, +ndc.y, +1)
  { right: [1, 0, 0], up: [0, 1, 0], fwd: [0, 0, 1] },
  // -Z: d = (-ndc.x, +ndc.y, -1)
  { right: [-1, 0, 0], up: [0, 1, 0], fwd: [0, 0, -1] },
]);

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Selects a VRAM-conscious local reflection probe cap (`1–2` on mobile/tight VRAM,
 * up to `4` on desktop) without inspecting GPU vendor/device strings.
 */
export function selectReflectionProbeBudget({
  maxBufferSize = 256 * 1024 * 1024,
  isMobileViewport = false,
  requestedMaxProbes = null,
} = {}) {
  const defaultCap = (isMobileViewport || maxBufferSize <= 128 * 1024 * 1024)
    ? REFLECTION_PROBES_POLICY.mobileMaxProbes
    : REFLECTION_PROBES_POLICY.desktopMaxProbes;
  if (Number.isInteger(requestedMaxProbes) && requestedMaxProbes >= 1) {
    return clamp(requestedMaxProbes, 1, MAX_LOCAL_REFLECTION_PROBES);
  }
  return defaultCap;
}

/**
 * Pure CPU reference: Lagarde (2012) Box-Projected Parallax Correction.
 * Intersects ray `(worldPos, reflDir)` with axis-aligned box `[boxMin, boxMax]`
 * and returns the normalized direction from `probePos` to the farthest positive
 * AABB exit point (the interior wall hit).
 */
export function parallaxCorrectReflectionRay(worldPos, reflDir, probePos, boxMin, boxMax) {
  const dx = reflDir[0], dy = reflDir[1], dz = reflDir[2];
  const len = Math.hypot(dx, dy, dz);
  if (!(len > 1e-6)) return [0, 1, 0];
  const rx = dx / len, ry = dy / len, rz = dz / len;

  const invX = Math.abs(rx) < 1e-6 ? (rx >= 0 ? 1e6 : -1e6) : 1.0 / rx;
  const invY = Math.abs(ry) < 1e-6 ? (ry >= 0 ? 1e6 : -1e6) : 1.0 / ry;
  const invZ = Math.abs(rz) < 1e-6 ? (rz >= 0 ? 1e6 : -1e6) : 1.0 / rz;

  const tx0 = (boxMax[0] - worldPos[0]) * invX;
  const tx1 = (boxMin[0] - worldPos[0]) * invX;
  const ty0 = (boxMax[1] - worldPos[1]) * invY;
  const ty1 = (boxMin[1] - worldPos[1]) * invY;
  const tz0 = (boxMax[2] - worldPos[2]) * invZ;
  const tz1 = (boxMin[2] - worldPos[2]) * invZ;

  const tMaxX = Math.max(tx0, tx1);
  const tMaxY = Math.max(ty0, ty1);
  const tMaxZ = Math.max(tz0, tz1);
  const tHit = Math.max(Math.min(tMaxX, tMaxY, tMaxZ), 0.0);

  const hx = worldPos[0] + rx * tHit - probePos[0];
  const hy = worldPos[1] + ry * tHit - probePos[1];
  const hz = worldPos[2] + rz * tHit - probePos[2];
  const hLen = Math.hypot(hx, hy, hz);
  if (!(hLen > 1e-5)) return [rx, ry, rz];
  return [hx / hLen, hy / hLen, hz / hLen];
}

/**
 * Pure CPU reference: smooth containment weight `[0, 1]` of `worldPos` inside a
 * reflection probe's AABB `[boxMin, boxMax]` with soft border fade `blendMargin`.
 * Points slightly outside the box fade cleanly to 0; interior points stay 1.0.
 */
export function computeProbeBoxWeight(worldPos, boxMin, boxMax, blendMargin = 0.25) {
  const m = Math.max(blendMargin, 1e-4);
  let w = 1.0;
  for (let i = 0; i < 3; i++) {
    const dLo = worldPos[i] - boxMin[i];
    const dHi = boxMax[i] - worldPos[i];
    const dMin = Math.min(dLo, dHi);
    // Allow 10% slight outer slack so surfaces sitting right on the room wall stay weighted
    const t = clamp((dMin + m * 0.5) / (m * 1.5), 0.0, 1.0);
    const s = t * t * (3.0 - 2.0 * t);
    w *= s;
  }
  return w;
}

/**
 * Pure CPU reference: exact algebraic merge of SSR `(ssrRgb, ssrAlpha)` with
 * local parallax reflection probe `(probeRgbPremul, probeAlpha)` and global sky
 * fallback. Guarantees:
 *   `(1 - wTot) * S_global + wTot * mergedRgb == (1 - c_s) * ((1 - w_p) * S_global + w_p * S_local) + c_s * S_ssr`
 * for ALL `(c_s, w_p) in [0, 1]^2`.
 */
export function mergeSsrAndLocalProbe({
  ssrRgb = [0, 0, 0],
  ssrAlpha = 0,
  ssrStrength = 0.6,
  probeRgbPremul = [0, 0, 0],
  probeAlpha = 0,
  boxWeight = 1.0,
} = {}) {
  const cs = clamp(ssrAlpha * ssrStrength, 0, 1);
  const bw = clamp(boxWeight, 0, 1);
  const pa = clamp(probeAlpha, 0, 1);
  const wp = clamp(bw * pa, 0, 1);
  const wTot = clamp(cs + wp - cs * wp, 0, 1);
  if (wTot <= 1e-5) {
    return { rgb: [0, 0, 0], weight: 0 };
  }
  const invW = 1.0 / wTot;
  const probeFactor = (1.0 - cs) * bw;
  return {
    rgb: [
      Math.max(0, (probeFactor * Math.max(0, probeRgbPremul[0]) + cs * Math.max(0, ssrRgb[0])) * invW),
      Math.max(0, (probeFactor * Math.max(0, probeRgbPremul[1]) + cs * Math.max(0, ssrRgb[1])) * invW),
      Math.max(0, (probeFactor * Math.max(0, probeRgbPremul[2]) + cs * Math.max(0, ssrRgb[2])) * invW),
    ],
    weight: wTot,
  };
}

/**
 * Auto-places 1–4 parallax-corrected local reflection probes from live scene bounds
 * and camera position (no manual probe authoring required!).
 *
 * - Compact bounded rooms (`maxSpan <= 36m`): fits 1 probe centered in the room
 *   (or 2 along the dominant horizontal axis for elongated corridors with aspect >= 1.75,
 *   or 2x2 for wide rooms when `maxProbes >= 4` and horizontal span >= 14m).
 * - Larger open/multi-room scenes (`maxSpan > 36m`): centers a local camera-relative
 *   18m reflection volume snapped to a 4m grid so steady camera pans avoid thrash.
 */
export function computeAutoReflectionProbes({
  sceneBounds = null,
  cameraPos = [0, 1.5, 4],
  maxProbes = 2,
  maxRoomSpan = 36.0,
  meshCount = 0,
} = {}) {
  const cap = clamp(maxProbes | 0, 1, MAX_LOCAL_REFLECTION_PROBES);
  const validBounds = Boolean(
    sceneBounds?.min && sceneBounds?.max &&
    sceneBounds.min.every(Number.isFinite) && sceneBounds.max.every(Number.isFinite) &&
    sceneBounds.max[0] > sceneBounds.min[0] + 0.25 &&
    sceneBounds.max[1] > sceneBounds.min[1] + 0.25 &&
    sceneBounds.max[2] > sceneBounds.min[2] + 0.25,
  );
  if (!validBounds || meshCount < 2) {
    return [];
  }

  const minX = sceneBounds.min[0], minY = sceneBounds.min[1], minZ = sceneBounds.min[2];
  const maxX = sceneBounds.max[0], maxY = sceneBounds.max[1], maxZ = sceneBounds.max[2];
  const spanX = maxX - minX, spanY = maxY - minY, spanZ = maxZ - minZ;
  const maxSpan = Math.max(spanX, spanY, spanZ);

  if (maxSpan > maxRoomSpan) {
    // Large multi-room / exterior world: snap a local 18m box around camera on a 4m grid
    const snap = 4.0;
    const cx = Math.round((cameraPos[0] ?? 0) / snap) * snap;
    const cy = clamp(cameraPos[1] ?? 1.5, minY + 1.0, maxY - 0.5);
    const cz = Math.round((cameraPos[2] ?? 0) / snap) * snap;
    const halfXZ = 9.0;
    const halfY = Math.min(6.0, Math.max(2.0, spanY * 0.5));
    const bMin = [Math.max(minX, cx - halfXZ), Math.max(minY, cy - halfY), Math.max(minZ, cz - halfXZ)];
    const bMax = [Math.min(maxX, cx + halfXZ), Math.min(maxY, cy + halfY), Math.min(maxZ, cz + halfXZ)];
    const pos = [
      0.5 * (bMin[0] + bMax[0]),
      bMin[1] + 0.48 * (bMax[1] - bMin[1]),
      0.5 * (bMin[2] + bMax[2]),
    ];
    return [{
      position: pos,
      boxMin: bMin,
      boxMax: bMax,
      blendMargin: 1.25,
      mode: 'camera-snapped',
    }];
  }

  // Bounded room/interior fit: slight outer pad on AABB ensures wall surfaces sit strictly inside
  const pad = Math.min(0.08, Math.min(spanX, spanY, spanZ) * 0.02);
  const fullMin = [minX - pad, minY - pad, minZ - pad];
  const fullMax = [maxX + pad, maxY + pad, maxZ + pad];
  const blend = Math.max(0.2, Math.min(1.0, Math.min(spanX, spanY, spanZ) * 0.12));

  let nx = 1, nz = 1;
  if (cap >= 4 && spanX >= 14.0 && spanZ >= 14.0) {
    nx = 2; nz = 2;
  } else if (cap >= 2 && ((spanX >= spanZ * 1.75 && spanX >= 10.0) || (spanX >= 14.0 && spanX >= spanZ))) {
    nx = 2; nz = 1;
  } else if (cap >= 2 && ((spanZ >= spanX * 1.75 && spanZ >= 10.0) || spanZ >= 14.0)) {
    nx = 1; nz = 2;
  }

  const probes = [];
  const stepX = (fullMax[0] - fullMin[0]) / nx;
  const stepZ = (fullMax[2] - fullMin[2]) / nz;
  const overlapX = nx > 1 ? Math.min(stepX * 0.15, 1.0) : 0;
  const overlapZ = nz > 1 ? Math.min(stepZ * 0.15, 1.0) : 0;

  for (let iz = 0; iz < nz; iz++) {
    for (let ix = 0; ix < nx; ix++) {
      const x0 = Math.max(fullMin[0], fullMin[0] + ix * stepX - overlapX);
      const x1 = Math.min(fullMax[0], fullMin[0] + (ix + 1) * stepX + overlapX);
      const z0 = Math.max(fullMin[2], fullMin[2] + iz * stepZ - overlapZ);
      const z1 = Math.min(fullMax[2], fullMin[2] + (iz + 1) * stepZ + overlapZ);
      const pos = [
        0.5 * (x0 + x1),
        minY + 0.48 * spanY,
        0.5 * (z0 + z1),
      ];
      probes.push({
        position: pos,
        boxMin: [x0, fullMin[1], z0],
        boxMax: [x1, fullMax[1], z1],
        blendMargin: blend,
        mode: 'room-fit',
      });
    }
  }
  return probes;
}

/**
 * Returns `true` when `meshSphere` is a small central hero prop enclosing `probePos`
 * (e.g. a reflective chrome sphere dead-center in a room) and should be skipped during
 * that probe's cubemap capture so it never occludes the surrounding room walls.
 * Enclosing room shells (diameter >= 55% of room min span) are NEVER excluded.
 */
export function shouldExcludeEnclosingHeroMesh(meshSphere, probePos, probeBoxMin, probeBoxMax) {
  if (!meshSphere || !Number.isFinite(meshSphere.radius) || meshSphere.radius <= 0) return false;
  const minSpan = Math.min(
    probeBoxMax[0] - probeBoxMin[0],
    probeBoxMax[1] - probeBoxMin[1],
    probeBoxMax[2] - probeBoxMin[2],
  );
  if (meshSphere.radius * 2.0 >= minSpan * 0.55) return false;
  const dx = meshSphere.center[0] - probePos[0];
  const dy = meshSphere.center[1] - probePos[1];
  const dz = meshSphere.center[2] - probePos[2];
  return Math.hypot(dx, dy, dz) < meshSphere.radius * 1.15;
}

/**
 * Builds the exact WebGPU `[0, 1]` 90-degree cubemap face view-projection matrix
 * matching `CUBE_FACE_BASIS[face]` and `textureSampleLevel(cube, dir)`.
 */
export function buildCubeFaceViewProj(eye, face, near = PROBE_CAPTURE_NEAR, far = 64.0) {
  const { right, up, fwd } = CUBE_FACE_BASIS[face];
  const n = Math.max(near, 1e-3);
  const f = Math.max(far, n + 0.5);
  const zScale = f / (f - n);
  const zBias = -(f * n) / (f - n);

  const tx = -(right[0] * eye[0] + right[1] * eye[1] + right[2] * eye[2]);
  const ty = -(up[0] * eye[0] + up[1] * eye[1] + up[2] * eye[2]);
  const tz = -(fwd[0] * eye[0] + fwd[1] * eye[1] + fwd[2] * eye[2]);

  // Column-major mat4x4<f32>:
  // clip.x = dot(right, P - eye)
  // clip.y = dot(up,    P - eye)
  // clip.z = zScale * dot(fwd, P - eye) + zBias
  // clip.w = dot(fwd,   P - eye)
  return new Float32Array([
    right[0], up[0], zScale * fwd[0], fwd[0],
    right[1], up[1], zScale * fwd[1], fwd[1],
    right[2], up[2], zScale * fwd[2], fwd[2],
    tx,       ty,    zScale * tz + zBias, tz,
  ]);
}

// ---------------------------------------------------------------------------
// WGSL Shaders (100% Core WebGPU 1.0)
// ---------------------------------------------------------------------------

/**
 * Stage 1: Hardware-rasterized HDR cubemap capture into `128x128` `rgba16float` faces.
 * Shades diffuse albedo + emissive + directional sun (with optional CSM2 shadow) +
 * up to 4 punctual lights + ambient/hemisphere fill.
 * Writes `alpha = 1.0` on geometry hits; cleared background stays `alpha = 0.0` (sky window).
 */
export const REFLECTION_PROBE_CAPTURE_WGSL = /* wgsl */ `
${BOUNCE_DIELECTRIC_ALBEDO_SHOULDER_WGSL}

struct ProbeFaceUniform {
  view_proj: mat4x4<f32>,
  probe_pos: vec4<f32>,
}

struct ProbeLightUniform {
  sun_dir_has: vec4<f32>,    // xyz = toward sun, w = hasSun (0/1)
  sun_col_shadow: vec4<f32>, // xyz = sun rgb*intensity, w = hasCsm2 (0/1)
  ambient_count: vec4<f32>,  // xyz = ambient rgb, w = punctualCount
  hemi_sky: vec4<f32>,       // xyz = hemi sky rgb, w = hasHemi (0/1)
  hemi_ground: vec4<f32>,    // xyz = hemi ground rgb, w = csmBias
  hemi_dir: vec4<f32>,       // xyz = hemi up dir, w = csmNormalBias
  csm_vp: mat4x4<f32>,
  p_pos_range: array<vec4<f32>, 4>,
  p_col_decay: array<vec4<f32>, 4>,
}

struct ProbeDrawUniform {
  world: mat4x4<f32>,
  albedo_metal: vec4<f32>,   // rgb = baseColor, a = metalness
  emissive_flags: vec4<f32>, // rgb = emissive, a = flags (bit0=doubleSided, bit1=hasAlbTex, bit2=hasEmTex)
}

@group(0) @binding(0) var<uniform> face_u: ProbeFaceUniform;
@group(0) @binding(1) var<uniform> light_u: ProbeLightUniform;
@group(0) @binding(2) var csm_depth: texture_depth_2d_array;
@group(0) @binding(3) var csm_sampler: sampler_comparison;

@group(1) @binding(0) var<uniform> draw_u: ProbeDrawUniform;
@group(1) @binding(1) var alb_tex: texture_2d<f32>;
@group(1) @binding(2) var em_tex: texture_2d<f32>;
@group(1) @binding(3) var tex_sampler: sampler;

struct VsOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) world_normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
}

@vertex
fn vs_main(
  @location(0) pos: vec3<f32>,
  @location(1) norm: vec3<f32>,
  @location(2) uv: vec2<f32>,
) -> VsOut {
  let wp = (draw_u.world * vec4<f32>(pos, 1.0)).xyz;
  let c0 = draw_u.world[0].xyz;
  let c1 = draw_u.world[1].xyz;
  let c2 = draw_u.world[2].xyz;
  // Cofactor matrix adj(M)^T = det(M) * (M^-1)^T handles arbitrary non-uniform & negative scales
  let adj_t = mat3x3<f32>(cross(c1, c2), cross(c2, c0), cross(c0, c1));
  let wn_raw = adj_t * norm;
  let wn_len = length(wn_raw);
  let wn = select(vec3<f32>(0.0, 1.0, 0.0), wn_raw / wn_len, wn_len > 1e-6);
  var o: VsOut;
  o.clip_pos = face_u.view_proj * vec4<f32>(wp, 1.0);
  o.world_pos = wp;
  o.world_normal = wn;
  o.uv = uv;
  return o;
}

fn eval_csm2_shadow(wp: vec3<f32>, n: vec3<f32>) -> f32 {
  if (light_u.sun_col_shadow.w < 0.5) { return 1.0; }
  let sp = light_u.csm_vp * vec4<f32>(wp + n * light_u.hemi_dir.w, 1.0);
  if (sp.w <= 1e-5) { return 1.0; }
  let ndc = sp.xyz / sp.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && ndc.z >= 0.0 && ndc.z <= 1.0;
  let cmp_z = clamp(ndc.z - light_u.hemi_ground.w, 0.0, 1.0);
  let s = textureSampleCompareLevel(csm_depth, csm_sampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 2, cmp_z);
  return select(1.0, s, in_bounds);
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
  let flags = u32(draw_u.emissive_flags.w + 0.5);
  var alb = draw_u.albedo_metal.rgb;
  if ((flags & 2u) != 0u) {
    alb *= textureSample(alb_tex, tex_sampler, in.uv).rgb;
  }
  var em = draw_u.emissive_flags.rgb;
  if ((flags & 4u) != 0u) {
    em *= textureSample(em_tex, tex_sampler, in.uv).rgb;
  }
  let metal = clamp(draw_u.albedo_metal.a, 0.0, 1.0);
  let to_probe = normalize(face_u.probe_pos.xyz - in.world_pos);
  var n = normalize(in.world_normal);
  // Orient normal toward the probe for both BackSide rooms and DoubleSide walls
  if (dot(n, to_probe) < 0.0) {
    n = -n;
  }
  let diff_alb = f3d_bounce_dielectric_albedo(clamp(alb, vec3<f32>(0.0), vec3<f32>(1.0)), metal);
  let inv_pi = 0.31830988618;

  var irr = light_u.ambient_count.rgb;
  if (light_u.hemi_sky.w > 0.5) {
    let hw = dot(n, normalize(light_u.hemi_dir.xyz)) * 0.5 + 0.5;
    irr += mix(light_u.hemi_ground.rgb, light_u.hemi_sky.rgb, hw);
  }
  // Ensure enclosed rooms with dim lights still preserve clean diffuse readability
  var rad = em + diff_alb * (1.0 - metal * 0.85) * irr * inv_pi;

  // Directional sun contribution
  if (light_u.sun_dir_has.w > 0.5) {
    let ldir = normalize(light_u.sun_dir_has.xyz);
    let ndotl = max(dot(n, ldir), 0.0);
    if (ndotl > 0.0) {
      let sh = eval_csm2_shadow(in.world_pos, n);
      rad += diff_alb * (1.0 - metal * 0.85) * light_u.sun_col_shadow.rgb * (ndotl * sh * inv_pi);
    }
  }

  // Up to 4 punctual lights (PointLight / SpotLight approximation)
  let p_count = min(u32(light_u.ambient_count.w + 0.5), 4u);
  for (var i: u32 = 0u; i < p_count; i = i + 1u) {
    let lv = light_u.p_pos_range[i].xyz - in.world_pos;
    let d2 = max(dot(lv, lv), 1e-4);
    let d = sqrt(d2);
    let range = light_u.p_pos_range[i].w;
    var att = 1.0 / pow(max(d, 0.05), max(light_u.p_col_decay[i].w, 0.0));
    if (range > 0.0) {
      let r = clamp(d / range, 0.0, 1.0);
      let r2 = r * r;
      let win = max(1.0 - r2 * r2, 0.0);
      att *= win * win;
    }
    let ndotl = max(dot(n, lv / d), 0.0);
    rad += diff_alb * (1.0 - metal * 0.85) * light_u.p_col_decay[i].rgb * (ndotl * att * inv_pi);
  }

  // Clamp strictly within finite f16 range; alpha = 1.0 marks solid room geometry
  let clamped = clamp(rad, vec3<f32>(0.0), vec3<f32>(16000.0));
  return vec4<f32>(clamped, 1.0);
}
`;

/**
 * Stage 2: Box downsample cubemap mip chain (`2d-array` 6 faces) preserving
 * premultiplied hit-coverage alpha (`rgba16float`) for VQ2.9 FIS prefiltering.
 */
export const REFLECTION_PROBE_MIP_WGSL = /* wgsl */ `
struct MipParams {
  dst_size: u32,
  src_size: u32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> mp: MipParams;
@group(0) @binding(1) var src_face: texture_2d_array<f32>;
@group(0) @binding(2) var dst_face: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let size = mp.dst_size;
  let face = gid.z;
  if (gid.x >= size || gid.y >= size || face >= 6u) { return; }
  let smax = i32(max(mp.src_size, 1u)) - 1;
  let bx = i32(gid.x * 2u);
  let by = i32(gid.y * 2u);
  let c00 = textureLoad(src_face, vec2<i32>(min(bx, smax), min(by, smax)), i32(face), 0);
  let c10 = textureLoad(src_face, vec2<i32>(min(bx + 1, smax), min(by, smax)), i32(face), 0);
  let c01 = textureLoad(src_face, vec2<i32>(min(bx, smax), min(by + 1, smax)), i32(face), 0);
  let c11 = textureLoad(src_face, vec2<i32>(min(bx + 1, smax), min(by + 1, smax)), i32(face), 0);
  let avg = 0.25 * (c00 + c10 + c01 + c11);
  textureStore(dst_face, vec2<i32>(gid.xy), i32(face), clamp(avg, vec4<f32>(0.0), vec4<f32>(16000.0, 16000.0, 16000.0, 1.0)));
}
`;

/**
 * Stage 3: VQ2.9 GGX Hammersley Filtered Importance Sampling (FIS) cubemap prefilter
 * preserving premultiplied geometry-hit coverage alpha (`.a`) so window edges blend
 * seamlessly into global sky PMREM with zero dark fringes.
 */
export const REFLECTION_PROBE_FIS_WGSL = /* wgsl */ `
struct ProbeFisParams {
  src_size: u32,
  dst_size: u32,
  sample_count: u32,
  _pad0: u32,
  roughness: f32,
  max_src_mip: f32,
  _pad1: f32,
  _pad2: f32,
}

@group(0) @binding(0) var<uniform> u_fis: ProbeFisParams;
@group(0) @binding(1) var src_cube: texture_cube<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var dst_mip: texture_storage_2d_array<rgba16float, write>;

const PI: f32 = 3.141592653589793;

fn cube_direction(face: u32, uv: vec2<f32>) -> vec3<f32> {
  let p = uv * 2.0 - vec2<f32>(1.0);
  var d = vec3<f32>(1.0, -p.y, -p.x);
  switch (face) {
    case 1u: { d = vec3<f32>(-1.0, -p.y, p.x); }
    case 2u: { d = vec3<f32>(p.x, 1.0, p.y); }
    case 3u: { d = vec3<f32>(p.x, -1.0, -p.y); }
    case 4u: { d = vec3<f32>(p.x, -p.y, 1.0); }
    case 5u: { d = vec3<f32>(-p.x, -p.y, -1.0); }
    default: {}
  }
  return normalize(d);
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, a: f32) -> vec3<f32> {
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
  let size = u_fis.dst_size;
  let face = gid.z;
  if (gid.x >= size || gid.y >= size || face >= 6u) { return; }

  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / f32(size);
  let n = cube_direction(face, uv);

  if (u_fis.roughness <= 1e-4) {
    let mirror = textureSampleLevel(src_cube, linear_sampler, n, 0.0);
    textureStore(dst_mip, vec2<i32>(gid.xy), i32(face), vec4<f32>(clamp(mirror.rgb, vec3<f32>(0.0), vec3<f32>(16000.0)), clamp(mirror.a, 0.0, 1.0)));
    return;
  }

  let v = n;
  let a = max(u_fis.roughness * u_fis.roughness, 1e-4);
  let a2 = a * a;
  let fsrc = f32(u_fis.src_size);
  let sa_texel = (4.0 * PI) / (6.0 * fsrc * fsrc);
  let count = max(u_fis.sample_count, 1u);
  let fcount = f32(count);

  var prefiltered = vec4<f32>(0.0);
  var total_weight = 0.0;
  for (var i: u32 = 0u; i < count; i = i + 1u) {
    let xi = vec2<f32>(f32(i) / fcount, f32(reverseBits(i)) * 2.3283064365386963e-10);
    let h = importance_sample_ggx(xi, n, a);
    let l = normalize(2.0 * dot(v, h) * h - v);
    let ndotl = dot(n, l);
    if (ndotl > 0.0) {
      let ndoth = max(dot(n, h), 0.0);
      let vdoth = max(dot(v, h), 0.0);
      let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
      let d_ggx = a2 / max(PI * denom * denom, 1e-6);
      let pdf = max((d_ggx * ndoth) / max(4.0 * vdoth, 1e-6), 1e-6);
      let sa_sample = 1.0 / max(fcount * pdf, 1e-6);
      let mip_s = clamp(0.5 * log2(sa_sample / sa_texel) + 1.0, 0.0, u_fis.max_src_mip);
      let c = textureSampleLevel(src_cube, linear_sampler, l, mip_s);
      prefiltered += vec4<f32>(max(c.rgb, vec3<f32>(0.0)), clamp(c.a, 0.0, 1.0)) * ndotl;
      total_weight += ndotl;
    }
  }
  let out_val = prefiltered / max(total_weight, 1e-5);
  textureStore(dst_mip, vec2<i32>(gid.xy), i32(face), vec4<f32>(clamp(out_val.rgb, vec3<f32>(0.0), vec3<f32>(16000.0)), clamp(out_val.a, 0.0, 1.0)));
}
`;

/**
 * Stage 4: Full-res Lagarde (2012) Box-Projected Parallax Local Reflection Probe Resolve +
 * exact algebraic SSR merge into `out_refl`.
 *
 * Output `vec4(merged_rgb, w_tot)` replaces `ssr_tex` in `TEX_MRT_V15_COMPOSITE_WGSL`
 * with `cp.flags |= 64u` (pre-scaled confidence), adding 0 sampled textures to composite!
 */
export const REFLECTION_PROBE_RESOLVE_WGSL = /* wgsl */ `
${GBUFFER_PACKING_WGSL}

struct ProbeResolveParams {
  dims_flags: vec4<u32>,        // x=width, y=height, z=probeCount, w=flags (bit0=ortho, bit1=octNormal, bit2=hasSsr)
  proj_xy_far_str: vec4<f32>,   // x=tanHalfFovX, y=tanHalfFovY, z=far, w=ssrStrength
  proj_off_mip: vec4<f32>,      // x=projOffsetX, y=projOffsetY, z=maxProbeMip, w=0
  cam_pos: vec4<f32>,           // xyz=camera world pos, w=0
  world_from_view_0: vec4<f32>, // xyz=col0
  world_from_view_1: vec4<f32>, // xyz=col1
  world_from_view_2: vec4<f32>, // xyz=col2
  probe_pos: array<vec4<f32>, 4>, // xyz=probePos, w=blendMargin
  probe_min: array<vec4<f32>, 4>, // xyz=boxMin, w=0
  probe_max: array<vec4<f32>, 4>, // xyz=boxMax, w=0
}

@group(0) @binding(0) var<uniform> rp: ProbeResolveParams;
@group(0) @binding(1) var ssr_in: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
@group(0) @binding(3) var gbuf_normal_material: texture_2d<f32>;
@group(0) @binding(4) var gbuf_reactive_flags: texture_2d<f32>;
@group(0) @binding(5) var probe_cubes: texture_cube_array<f32>;
@group(0) @binding(6) var probe_sampler: sampler;
@group(0) @binding(7) var out_refl: texture_storage_2d<rgba16float, write>;

fn rp_box_weight(wp: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, margin: f32) -> f32 {
  let m = max(margin, 1e-4);
  let d = min(wp - bmin, bmax - wp);
  let t = clamp((d + vec3<f32>(m * 0.5)) / (m * 1.5), vec3<f32>(0.0), vec3<f32>(1.0));
  let s = t * t * (vec3<f32>(3.0) - 2.0 * t);
  return s.x * s.y * s.z;
}

fn rp_parallax_dir(wp: vec3<f32>, refl_w: vec3<f32>, ppos: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec3<f32> {
  let inv_d = vec3<f32>(
    select(1.0 / refl_w.x, select(-1e6, 1e6, refl_w.x >= 0.0), abs(refl_w.x) < 1e-6),
    select(1.0 / refl_w.y, select(-1e6, 1e6, refl_w.y >= 0.0), abs(refl_w.y) < 1e-6),
    select(1.0 / refl_w.z, select(-1e6, 1e6, refl_w.z >= 0.0), abs(refl_w.z) < 1e-6),
  );
  let t0 = (bmax - wp) * inv_d;
  let t1 = (bmin - wp) * inv_d;
  let tmax = max(t0, t1);
  let t_hit = max(min(tmax.x, min(tmax.y, tmax.z)), 0.0);
  let hit = wp + refl_w * t_hit;
  let corr = hit - ppos;
  let clen = length(corr);
  return select(refl_w, corr / clen, clen > 1e-5);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= rp.dims_flags.x || gid.y >= rp.dims_flags.y) { return; }
  let coord = vec2<i32>(gid.xy);
  let has_ssr = (rp.dims_flags.w & 4u) != 0u;
  let ssr_raw = select(vec4<f32>(0.0), textureLoad(ssr_in, coord, 0), has_ssr);
  let cs = clamp(ssr_raw.a * rp.proj_xy_far_str.w, 0.0, 1.0);
  let ssr_rgb = max(ssr_raw.rgb, vec3<f32>(0.0));

  let z_lin = textureLoad(linear_depth, coord, 0).x;
  let probe_count = min(rp.dims_flags.z, 4u);
  if (probe_count == 0u || z_lin >= rp.proj_xy_far_str.z * 0.995) {
    textureStore(out_refl, coord, vec4<f32>(ssr_rgb, cs));
    return;
  }

  let mrt_flags = f3d_unpack_mrt_flags(textureLoad(gbuf_reactive_flags, coord, 0).g);
  if ((mrt_flags & 8u) == 0u) {
    textureStore(out_refl, coord, vec4<f32>(ssr_rgb, cs));
    return;
  }

  let is_oct = (rp.dims_flags.w & 2u) != 0u;
  let ortho = (rp.dims_flags.w & 1u) != 0u;
  let g_nm = textureLoad(gbuf_normal_material, coord, 0);
  let n_v = select(
    normalize(select(vec3<f32>(0.0, 0.0, 1.0), g_nm.xyz, dot(g_nm.xyz, g_nm.xyz) > 1e-6)),
    f3d_oct_decode(g_nm.xy),
    is_oct,
  );
  let roughness = clamp(select(g_nm.w, g_nm.z, is_oct), 0.02, 1.0);

  let u = (f32(gid.x) + 0.5) / f32(max(rp.dims_flags.x, 1u));
  let v = (f32(gid.y) + 0.5) / f32(max(rp.dims_flags.y, 1u));
  let scale = select(z_lin, 1.0, ortho);
  let pos_v = vec3<f32>(
    ((u * 2.0 - 1.0) * rp.proj_xy_far_str.x + rp.proj_off_mip.x) * scale,
    ((1.0 - v * 2.0) * rp.proj_xy_far_str.y + rp.proj_off_mip.y) * scale,
    -z_lin,
  );
  let view_v = select(normalize(-pos_v), vec3<f32>(0.0, 0.0, 1.0), ortho);
  let refl_v = reflect(-view_v, n_v);
  let wfv = mat3x3<f32>(rp.world_from_view_0.xyz, rp.world_from_view_1.xyz, rp.world_from_view_2.xyz);
  let world_pos = rp.cam_pos.xyz + wfv * pos_v;
  let refl_w = normalize(wfv * refl_v);
  let lod = clamp(roughness * rp.proj_off_mip.z, 0.0, rp.proj_off_mip.z);

  var acc_rgb = vec3<f32>(0.0);
  var acc_alpha = 0.0;
  var acc_box = 0.0;
  for (var p: u32 = 0u; p < probe_count; p = p + 1u) {
    let bw = rp_box_weight(world_pos, rp.probe_min[p].xyz, rp.probe_max[p].xyz, rp.probe_pos[p].w);
    if (bw > 1e-4) {
      let cdir = rp_parallax_dir(world_pos, refl_w, rp.probe_pos[p].xyz, rp.probe_min[p].xyz, rp.probe_max[p].xyz);
      let s = textureSampleLevel(probe_cubes, probe_sampler, cdir, i32(p), lod);
      acc_rgb += max(s.rgb, vec3<f32>(0.0)) * bw;
      acc_alpha += clamp(s.a, 0.0, 1.0) * bw;
      acc_box += bw;
    }
  }

  var box_w = 0.0;
  var probe_rgb_premul = vec3<f32>(0.0);
  var probe_alpha = 0.0;
  if (acc_box > 1e-4) {
    let inv_b = 1.0 / acc_box;
    box_w = min(acc_box, 1.0);
    probe_rgb_premul = acc_rgb * inv_b;
    probe_alpha = clamp(acc_alpha * inv_b, 0.0, 1.0);
  }

  let wp = clamp(box_w * probe_alpha, 0.0, 1.0);
  let w_tot = clamp(cs + wp - cs * wp, 0.0, 1.0);
  if (w_tot <= 1e-5) {
    textureStore(out_refl, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
    return;
  }
  let merged_rgb = ((1.0 - cs) * box_w * probe_rgb_premul + cs * ssr_rgb) / w_tot;
  textureStore(out_refl, coord, vec4<f32>(clamp(merged_rgb, vec3<f32>(0.0), vec3<f32>(65000.0)), w_tot));
}
`;

export function packReflectionProbeResolveUniforms({
  width = 1,
  height = 1,
  probes = [],
  orthographic = false,
  octahedralNormals = true,
  hasSsr = false,
  tanHalfFovX = 1.0,
  tanHalfFovY = 1.0,
  farPlane = 100.0,
  ssrStrength = 0.6,
  projOffsetX = 0.0,
  projOffsetY = 0.0,
  maxProbeMip = REFLECTION_PROBES_POLICY.mipLevels - 1,
  cameraMatrixWorld = null,
} = {}) {
  const buf = new ArrayBuffer(REFLECTION_PROBE_RESOLVE_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  const count = Math.min(Array.isArray(probes) ? probes.length : 0, MAX_LOCAL_REFLECTION_PROBES);
  const flags = (orthographic ? 1 : 0) | (octahedralNormals ? 2 : 0) | (hasSsr ? 4 : 0);

  u32[0] = width >>> 0;
  u32[1] = height >>> 0;
  u32[2] = count >>> 0;
  u32[3] = flags >>> 0;

  f32[4] = tanHalfFovX;
  f32[5] = tanHalfFovY;
  f32[6] = farPlane;
  f32[7] = ssrStrength;

  f32[8] = projOffsetX;
  f32[9] = projOffsetY;
  f32[10] = maxProbeMip;
  f32[11] = 0;

  let w0 = [1, 0, 0], w1 = [0, 1, 0], w2 = [0, 0, 1], camPos = [0, 0, 0];
  if (cameraMatrixWorld && cameraMatrixWorld.length >= 16) {
    const norm3 = (x, y, z, fb) => {
      const l = Math.hypot(x, y, z);
      return l > 1e-6 && Number.isFinite(l) ? [x / l, y / l, z / l] : fb;
    };
    w0 = norm3(cameraMatrixWorld[0], cameraMatrixWorld[1], cameraMatrixWorld[2], w0);
    w1 = norm3(cameraMatrixWorld[4], cameraMatrixWorld[5], cameraMatrixWorld[6], w1);
    w2 = norm3(cameraMatrixWorld[8], cameraMatrixWorld[9], cameraMatrixWorld[10], w2);
    camPos = [cameraMatrixWorld[12] ?? 0, cameraMatrixWorld[13] ?? 0, cameraMatrixWorld[14] ?? 0];
  }
  f32.set([camPos[0], camPos[1], camPos[2], 0], 12);
  f32.set([w0[0], w0[1], w0[2], 0], 16);
  f32.set([w1[0], w1[1], w1[2], 0], 20);
  f32.set([w2[0], w2[1], w2[2], 0], 24);

  // probe_pos[0..3] at words 28..43, probe_min[0..3] at 44..59, probe_max[0..3] at 60..75
  for (let i = 0; i < count; i++) {
    const p = probes[i];
    f32.set([p.position[0], p.position[1], p.position[2], p.blendMargin ?? 0.35], 28 + i * 4);
    f32.set([p.boxMin[0], p.boxMin[1], p.boxMin[2], 0], 44 + i * 4);
    f32.set([p.boxMax[0], p.boxMax[1], p.boxMax[2], 0], 60 + i * 4);
  }
  return buf;
}

// ---------------------------------------------------------------------------
// Production WebGPU Parallax Reflection Probe System Owner
// ---------------------------------------------------------------------------

export async function createGpuReflectionProbeSystem(device, {
  maxProbes = null,
  resolution = REFLECTION_PROBES_POLICY.faceResolution,
  mipLevels = REFLECTION_PROBES_POLICY.mipLevels,
  depthShaderTransform = null,
  label = 'f3d-refl-probes',
} = {}) {
  const probeCap = selectReflectionProbeBudget({
    maxBufferSize: device?.limits?.maxBufferSize ?? 256 * 1024 * 1024,
    requestedMaxProbes: maxProbes,
  });
  const faceSize = clamp(resolution | 0, 32, 256);
  const mipCount = clamp(mipLevels | 0, 2, Math.floor(Math.log2(faceSize)) + 1);

  const linearSampler = device.createSampler({
    label: `${label}/linear`,
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  });
  const csmSampler = device.createSampler({
    label: `${label}/csm-cmp`,
    compare: 'less-equal',
    magFilter: 'linear',
    minFilter: 'linear',
  });

  // Fallback 1x1 white texture and dummy 1x1x3 CSM shadow depth array
  const whiteTex = device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: TEX_BINDING | COPY_DST });
  device.queue.writeTexture({ texture: whiteTex }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, [1, 1, 1]);
  const whiteView = whiteTex.createView();

  const dummyShadowTex = device.createTexture({ size: [1, 1, 3], format: 'depth32float', usage: TEX_BINDING | RENDER_ATTACHMENT });
  const dummyShadowView = dummyShadowTex.createView({ dimension: '2d-array' });

  // Single transient source cubemap (128x128x6, 5 mips) reused for capturing each probe sequentially
  const srcCubeTex = device.createTexture({
    label: `${label}/src-cube`,
    size: [faceSize, faceSize, 6],
    mipLevelCount: mipCount,
    format: 'rgba16float',
    usage: RENDER_ATTACHMENT | TEX_BINDING | STORAGE_BINDING,
  });
  const srcCubeView = srcCubeTex.createView({ dimension: 'cube' });
  const srcFaceRenderViews = Array.from({ length: 6 }, (_, f) =>
    srcCubeTex.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: f, arrayLayerCount: 1 }),
  );
  const srcMipArrayViews = Array.from({ length: mipCount }, (_, m) =>
    srcCubeTex.createView({ dimension: '2d-array', baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 6 }),
  );
  const scratchDepthTex = device.createTexture({
    label: `${label}/src-depth`,
    size: [faceSize, faceSize, 1],
    format: 'depth24plus',
    usage: RENDER_ATTACHMENT,
  });
  const scratchDepthView = scratchDepthTex.createView();

  // Lazy-sized persistent prefiltered cubemap array (allocates only `allocProbes` layers:
  // ~1.05 MB for a single room instead of over-allocating all 4 slots up front!)
  let allocProbes = 0;
  let prefilteredArrayTex = null;
  let prefilteredArrayView = null;
  let prefilteredWriteViews = [];
  const retiredTextures = new Set();

  function deferDestroyTextures(texs) {
    if (!texs.length) return;
    for (const t of texs) retiredTextures.add(t);
    const done = device.queue.onSubmittedWorkDone?.();
    if (done && typeof done.finally === 'function') {
      done.finally(() => {
        for (const t of texs) {
          if (retiredTextures.delete(t)) try { t.destroy?.(); } catch {}
        }
      }).catch(() => {});
    } else {
      for (const t of texs) {
        if (retiredTextures.delete(t)) try { t.destroy?.(); } catch {}
      }
    }
  }

  function ensurePrefilteredArray(neededCount) {
    const count = clamp(neededCount | 0, 1, probeCap);
    if (prefilteredArrayTex && allocProbes >= count) return;
    const oldTex = prefilteredArrayTex;
    allocProbes = count;
    prefilteredArrayTex = device.createTexture({
      label: `${label}/prefiltered-cube-array-${count}`,
      size: [faceSize, faceSize, count * 6],
      mipLevelCount: mipCount,
      format: 'rgba16float',
      usage: TEX_BINDING | STORAGE_BINDING,
    });
    prefilteredArrayView = prefilteredArrayTex.createView({
      dimension: 'cube-array',
      baseArrayLayer: 0,
      arrayLayerCount: count * 6,
    });
    prefilteredWriteViews = Array.from({ length: count }, (_, p) =>
      Array.from({ length: mipCount }, (_, m) =>
        prefilteredArrayTex.createView({
          dimension: '2d-array',
          baseMipLevel: m,
          mipLevelCount: 1,
          baseArrayLayer: p * 6,
          arrayLayerCount: 6,
        }),
      ),
    );
    bindings.clear();
    if (oldTex) deferDestroyTextures([oldTex]);
  }

  // Uniform buffers
  const MAX_CAPTURE_DRAWS = 256;
  const faceUniBuf = device.createBuffer({ label: `${label}/u-face`, size: probeCap * 6 * 256, usage: BUF_UNIFORM | BUF_COPY_DST });
  const lightUniBuf = device.createBuffer({ label: `${label}/u-light`, size: 288, usage: BUF_UNIFORM | BUF_COPY_DST });
  const drawUniBuf = device.createBuffer({ label: `${label}/u-draw`, size: MAX_CAPTURE_DRAWS * 256, usage: BUF_UNIFORM | BUF_COPY_DST });
  const mipUniBufs = Array.from({ length: mipCount - 1 }, (_, m) =>
    device.createBuffer({ label: `${label}/u-mip-${m + 1}`, size: 16, usage: BUF_UNIFORM | BUF_COPY_DST }),
  );
  const fisUniBufs = Array.from({ length: mipCount }, (_, m) =>
    device.createBuffer({ label: `${label}/u-fis-${m}`, size: 32, usage: BUF_UNIFORM | BUF_COPY_DST }),
  );
  const resolveUniBuf = device.createBuffer({
    label: `${label}/u-resolve`,
    size: REFLECTION_PROBE_RESOLVE_UNIFORM_BYTES,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });

  // Pre-fill immutable mip & FIS parameter buffers
  for (let m = 1; m < mipCount; m++) {
    const srcS = Math.max(1, faceSize >> (m - 1));
    const dstS = Math.max(1, faceSize >> m);
    device.queue.writeBuffer(mipUniBufs[m - 1], 0, new Uint32Array([dstS, srcS, 0, 0]));
  }
  for (let m = 0; m < mipCount; m++) {
    const dstS = Math.max(1, faceSize >> m);
    const roughness = mipCount > 1 ? m / (mipCount - 1) : 0;
    const samples = m === 0 ? 1 : m === 1 ? 16 : 32;
    const ab = new ArrayBuffer(32);
    const u = new Uint32Array(ab), f = new Float32Array(ab);
    u[0] = faceSize; u[1] = dstS; u[2] = samples; u[3] = 0;
    f[4] = roughness; f[5] = mipCount - 1; f[6] = 0; f[7] = 0;
    device.queue.writeBuffer(fisUniBufs[m], 0, ab);
  }

  const faceLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 80 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 288 } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
    ],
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
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x3' },
      { shaderLocation: 2, offset: 24, format: 'float32x2' },
    ],
  };

  const resolveCode = typeof depthShaderTransform === 'function'
    ? depthShaderTransform(REFLECTION_PROBE_RESOLVE_WGSL)
    : REFLECTION_PROBE_RESOLVE_WGSL;

  const [capPipe, mipPipe, fisPipe, resolvePipe] = await Promise.all([
    device.createRenderPipelineAsync({
      label: `${label}/capture`,
      layout: capPipeLayout,
      vertex: { module: device.createShaderModule({ code: REFLECTION_PROBE_CAPTURE_WGSL }), entryPoint: 'vs_main', buffers: [VERT_LAYOUT] },
      fragment: {
        module: device.createShaderModule({ code: REFLECTION_PROBE_CAPTURE_WGSL }),
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    }),
    device.createComputePipelineAsync({
      label: `${label}/mip`,
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: REFLECTION_PROBE_MIP_WGSL }), entryPoint: 'main' },
    }),
    device.createComputePipelineAsync({
      label: `${label}/fis`,
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: REFLECTION_PROBE_FIS_WGSL }), entryPoint: 'main' },
    }),
    device.createComputePipelineAsync({
      label: `${label}/resolve`,
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: resolveCode }), entryPoint: 'main' },
    }),
  ]);

  const defaultDrawBg = device.createBindGroup({
    layout: drawLayout,
    entries: [
      { binding: 0, resource: { buffer: drawUniBuf, size: 96 } },
      { binding: 1, resource: whiteView },
      { binding: 2, resource: whiteView },
      { binding: 3, resource: linearSampler },
    ],
  });
  const bindings = createVisualBindings(device);
  const drawBgCache = new Map();
  let cachedFaceBgView = null;
  let cachedFaceBg = null;
  function getFaceBg(shadowView) {
    const sv = shadowView ?? dummyShadowView;
    if (cachedFaceBg && cachedFaceBgView === sv) return cachedFaceBg;
    cachedFaceBgView = sv;
    cachedFaceBg = device.createBindGroup({
      layout: faceLayout,
      entries: [
        { binding: 0, resource: { buffer: faceUniBuf, size: 80 } },
        { binding: 1, resource: { buffer: lightUniBuf } },
        { binding: 2, resource: sv },
        { binding: 3, resource: csmSampler },
      ],
    });
    return cachedFaceBg;
  }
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
    if (!m2) { m2 = new Map(); m1.set(ev, m2); }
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

  // Geometry upload cache (bounded 16 MB with deferred retirement)
  let geoCache = new WeakMap();
  const ownedGeoBufs = new Set();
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
    if (entry.submission !== submission)
      entry.submission = entry.submission?.submitted ? submission : null;
    return entry;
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
  function getOrUploadGeometry(geometry, submission) {
    const pos = geometry?.attributes?.position;
    if (!pos || pos.count <= 0) return null;
    if (!pos.array && typeof pos.getX !== 'function') return null;
    const norm = geometry.attributes?.normal;
    const uv = geometry.attributes?.uv;
    const idx = geometry.index;
    const posVer = pos.data?.version ?? pos.version ?? 0;
    const normVer = norm?.data?.version ?? norm?.version ?? -1;
    const uvVer = uv?.data?.version ?? uv?.version ?? -1;
    const vKey = `${posVer}:${normVer}:${uvVer}:${idx?.version ?? -1}:${pos.count}:${idx?.count ?? 0}`;
    const prev = geoCache.get(geometry);
    if (prev && prev.vKey === vKey) return useGeometry(prev, submission);

    const vCount = pos.count;
    const vBytes = vCount * 32;
    const idxIsU32 = Boolean(idx && (idx.array instanceof Uint32Array || vCount > 65535));
    const idxBytes = idx && idx.count > 0 ? Math.ceil((idx.count * (idxIsU32 ? 4 : 2)) / 4) * 4 : 0;

    const packed = new Float32Array(vCount * 8);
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
    if (pArr && nArr && !uv && pStride === 3 && nStride === 3 &&
        pArr.length >= vCount * 3 && nArr.length >= vCount * 3) {
      // Contiguous XYZ and normal streams. The fresh array already has zero UVs.
      for (let i = 0, o = 0; i < vCount * 3; i += 3, o += 8) {
        packed[o] = pArr[i]; packed[o + 1] = pArr[i + 1]; packed[o + 2] = pArr[i + 2];
        packed[o + 3] = nArr[i]; packed[o + 4] = nArr[i + 1]; packed[o + 5] = nArr[i + 2];
      }
    } else for (let i = 0; i < vCount; i++) {
      const o = i * 8;
      if (posFast) {
        packed[o] = pArr[i * pStride] ?? 0;
        packed[o + 1] = pArr[i * pStride + 1] ?? 0;
        packed[o + 2] = pArr[i * pStride + 2] ?? 0;
      } else {
        packed[o] = pos.getX(i) ?? 0;
        packed[o + 1] = pos.getY(i) ?? 0;
        packed[o + 2] = pos.getZ(i) ?? 0;
      }
      if (normFast) {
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
      if (uvFast) {
        packed[o + 6] = uArr[i * uStride] ?? 0;
        packed[o + 7] = uArr[i * uStride + 1] ?? 0;
      } else if (hasUvGetter) {
        packed[o + 6] = uv.getX(i) ?? 0;
        packed[o + 7] = uv.getY(i) ?? 0;
      }
    }

    // Packing can invoke attribute getters. Check the last use and current
    // mapping afterwards, immediately before committing the queue writes.
    const reuse = submission && !submission.submitted && prev && prev.bytes === vBytes + idxBytes &&
      prev.vbuf.size === vBytes && (prev.ibuf?.size ?? 0) === idxBytes &&
      (!idxBytes || idx.array?.length >= idx.count && prev.indexFormat === (idxIsU32 ? 'uint32' : 'uint16')) &&
      prev.submission?.submitted && geoCache.get(geometry) === prev;
    if (reuse) {
      // A failed rewrite cannot leave the previous key pointing at new bytes.
      geoCache.delete(geometry);
    } else if (geoCacheBytes + vBytes + idxBytes > MAX_GEO_CACHE_BYTES) {
      for (const b of ownedGeoBufs) deferredRetireBufs.push(b);
      ownedGeoBufs.clear();
      geoCache = new WeakMap();
      geoCacheBytes = 0;
    } else if (prev && ownedGeoBufs.has(prev.vbuf)) {
      ownedGeoBufs.delete(prev.vbuf);
      deferredRetireBufs.push(prev.vbuf);
      if (prev.ibuf && ownedGeoBufs.has(prev.ibuf)) {
        ownedGeoBufs.delete(prev.ibuf);
        deferredRetireBufs.push(prev.ibuf);
      }
      geoCacheBytes = Math.max(0, geoCacheBytes - prev.bytes);
    }

    const vbuf = reuse ? prev.vbuf : device.createBuffer({ size: vBytes, usage: BUF_VERTEX | BUF_COPY_DST });
    const vertices = uploadPacked(vbuf, packed, reuse && prev.vertices);
    ownedGeoBufs.add(vbuf);
    let ibuf = null, indexFormat = null, count = vCount, indices = null;
    if (idx && idx.array && idx.count > 0) {
      const isU32 = idxIsU32;
      indexFormat = isU32 ? 'uint32' : 'uint16';
      const rawIdx = idx.array.length > idx.count ? idx.array.subarray(0, idx.count) : idx.array;
      const src = isU32
        ? (rawIdx instanceof Uint32Array ? rawIdx : Uint32Array.from(rawIdx))
        : (rawIdx instanceof Uint16Array ? rawIdx : Uint16Array.from(rawIdx));
      const padBytes = Math.ceil(src.byteLength / 4) * 4;
      ibuf = reuse ? prev.ibuf : device.createBuffer({ size: padBytes, usage: BUF_INDEX | BUF_COPY_DST });
      if (reuse && prev.indices && src.byteLength === padBytes && !(src.byteOffset & 3) &&
          src.buffer instanceof ArrayBuffer && !src.buffer.resizable) {
        indices = uploadPacked(ibuf, src, prev.indices, true);
      } else {
        const padded = new Uint8Array(padBytes);
        padded.set(new Uint8Array(src.buffer, src.byteOffset, src.byteLength));
        indices = uploadPacked(ibuf, padded, reuse && prev.indices);
      }
      ownedGeoBufs.add(ibuf);
      count = idx.count;
    }
    const indexView = indices && (idxIsU32 ? new Uint32Array(indices.buffer) : new Uint16Array(indices.buffer));
    const entry = { vbuf, ibuf, indexFormat, count, vKey, bytes: vBytes + idxBytes, submission,
      bounds: probeVertexBounds(packed, indexView, count,
        reuse && indices === prev.indices && count === prev.count ? prev.bounds : null) };
    if (submission && entry.bytes <= MAX_GEO_CACHE_BYTES) {
      entry.vertices = vertices;
      entry.indices = indices;
    }
    // Both probe passes pack the same 32-byte vertex. Only lend direct arrays:
    // reading a custom attribute through its getters can have observable effects.
    if (posFast && (!norm || normFast) && (!uv || uvFast) &&
        (idx?.array instanceof Uint16Array || idx?.array instanceof Uint32Array) && idx.count === idx.array.length) {
      entry.source = {pos, norm, uv, idx, pArr, nArr, uArr, indices: idx.array, pStride, nStride, uStride};
    }
    if (!reuse) geoCacheBytes += entry.bytes;
    geoCache.set(geometry, entry);
    return entry;
  }

  let disposed = false;
  let activeProbes = [];
  let lastCaptureSig = null;
  let totalCaptures = 0;
  let lastCaptureMs = 0;
  const faceUpload = new Float32Array(probeCap * 6 * 64);
  const drawUpload = new Float32Array(MAX_CAPTURE_DRAWS * 64);

  // Persistent VRAM bytes for the allocated prefiltered cube array (~1.05 MB per active probe)
  let mipTexels = 0;
  for (let m = 0; m < mipCount; m++) {
    const s = Math.max(1, faceSize >> m);
    mipTexels += s * s;
  }
  const bytesPerProbeCube = 6 * mipTexels * 8;
  const currentVramBytes = () => allocProbes * bytesPerProbeCube + (allocProbes > 0 ? bytesPerProbeCube + faceSize * faceSize * 4 : 0);

  return Object.freeze({
    get disposed() { return disposed; },
    // The visual pipeline encodes GI alongside reflection capture. Consult the
    // live cache so eviction or disposal invalidates the loan immediately.
    borrowGeometry(targetDevice, geometry, vKey, pos, norm, uv, idx, submission = null) {
      if (disposed || device !== targetDevice) return null;
      const entry = geoCache.get(geometry), s = entry?.source;
      if (!s || entry.vKey !== vKey || pos !== s.pos || norm !== s.norm || uv !== s.uv || idx !== s.idx ||
          pos.array !== s.pArr || (norm?.array ?? null) !== s.nArr || (uv?.array ?? null) !== s.uArr ||
          idx.array !== s.indices || pos.isInterleavedBufferAttribute || norm?.isInterleavedBufferAttribute ||
          uv?.isInterleavedBufferAttribute || (pos.itemSize || 3) !== s.pStride ||
          (norm?.itemSize || 3) !== s.nStride || (uv?.itemSize || 2) !== s.uStride) return null;
      return useGeometry(entry, submission);
    },
    get probeCap() { return probeCap; },
    get activeProbeCount() { return activeProbes.length; },
    get provenance() {
      return Object.freeze({
        optInOnly: true,
        isParity: false,
        allowParityBenchmarkClaim: false,
        coreWebGpu100Percent: true,
        resolution: faceSize,
        mipLevels: mipCount,
        probeCap,
        allocatedProbes: allocProbes,
        activeProbes: activeProbes.length,
        totalCaptures,
        lastCaptureMs: +lastCaptureMs.toFixed(3),
        persistentProbeVramMb: +((allocProbes * bytesPerProbeCube) / (1024 * 1024)).toFixed(3),
        vramMb: +(currentVramBytes() / (1024 * 1024)).toFixed(3),
      });
    },

    /**
     * Updates (captures + GGX FIS prefilters) local reflection probes ONLY on cold
     * start or static-proof invalidation (`0.00 ms` steady-state!).
     * Returns `{ active, probeCount, capturedThisFrame, passesDispatched }`.
     */
    encodeCaptureIfNeeded(commandEncoder, {
      probeGiScene = null,
      submission = null,
      ambientRgb = [0, 0, 0],
      hemiLights = [],
    } = {}) {
      if (disposed) throw new Error('F3D_REFL_PROBES_DISPOSED');
      const meshes = probeGiScene?.probeMeshes;
      if (!probeGiScene || !Array.isArray(meshes) || meshes.length < 2 || !probeGiScene.sceneBounds) {
        activeProbes = [];
        lastCaptureMs = 0;
        return { active: false, probeCount: 0, capturedThisFrame: false, passesDispatched: 0 };
      }

      const nextProbes = computeAutoReflectionProbes({
        sceneBounds: probeGiScene.sceneBounds,
        cameraPos: probeGiScene.cameraPos,
        maxProbes: probeCap,
        meshCount: meshes.length,
      });
      if (nextProbes.length === 0) {
        activeProbes = [];
        lastCaptureMs = 0;
        return { active: false, probeCount: 0, capturedThisFrame: false, passesDispatched: 0 };
      }

      const sun = probeGiScene.sun;
      const punctuals = probeGiScene.punctualLights ?? [];
      const h0 = hemiLights?.[0] ?? null;
      const layoutSig = nextProbes.map((p) =>
        `${Math.round(p.position[0] * 10)},${Math.round(p.position[1] * 10)},${Math.round(p.position[2] * 10)}:` +
        `${Math.round(p.boxMin[0] * 10)},${Math.round(p.boxMin[1] * 10)},${Math.round(p.boxMin[2] * 10)}:` +
        `${Math.round(p.boxMax[0] * 10)},${Math.round(p.boxMax[1] * 10)},${Math.round(p.boxMax[2] * 10)}`,
      ).join(';');
      const sunSig = sun
        ? `${Math.round(sun.direction[0] * 100)},${Math.round(sun.direction[1] * 100)},${Math.round(sun.direction[2] * 100)}:` +
          `${Math.round(sun.color[0] * 100)},${Math.round(sun.color[1] * 100)},${Math.round(sun.color[2] * 100)}`
        : 'none';
      const pSig = punctuals.slice(0, 4).map((l) =>
        `${Math.round(l.position[0] * 10)},${Math.round(l.position[1] * 10)},${Math.round(l.position[2] * 10)}:` +
        `${Math.round(l.color[0] * 100)},${Math.round(l.color[1] * 100)},${Math.round(l.color[2] * 100)}`,
      ).join('|');
      const ambSig = `${Math.round((ambientRgb[0] ?? 0) * 100)},${Math.round((ambientRgb[1] ?? 0) * 100)},${Math.round((ambientRgb[2] ?? 0) * 100)}`;
      const hSig = h0
        ? `${Math.round((h0.sky?.[0] ?? 0) * 100)},${Math.round((h0.sky?.[1] ?? 0) * 100)},${Math.round((h0.sky?.[2] ?? 0) * 100)}:` +
          `${Math.round((h0.ground?.[0] ?? 0) * 100)},${Math.round((h0.ground?.[1] ?? 0) * 100)},${Math.round((h0.ground?.[2] ?? 0) * 100)}:` +
          `${Math.round((h0.direction?.[0] ?? 0) * 10)},${Math.round((h0.direction?.[1] ?? 1) * 10)},${Math.round((h0.direction?.[2] ?? 0) * 10)}`
        : 'no-h';
      const sig = `${probeGiScene.sceneGeomSig}|${layoutSig}|${sunSig}|${pSig}|${ambSig}|${hSig}|${Boolean(probeGiScene.csm2)}`;

      activeProbes = nextProbes;
      if (sig === lastCaptureSig && prefilteredArrayTex && allocProbes >= activeProbes.length) {
        lastCaptureMs = 0;
        return { active: true, probeCount: activeProbes.length, capturedThisFrame: false, passesDispatched: 0 };
      }
      ensurePrefilteredArray(activeProbes.length);

      const t0 = performance.now();
      const preparedDraws = [];
      for (let i = 0; i < meshes.length && preparedDraws.length < MAX_CAPTURE_DRAWS; i++) {
        const m = meshes[i];
        const gpuGeo = getOrUploadGeometry(m.geometry, submission);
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
        const base = preparedDraws.length * 64;
        drawUpload.set(m.worldMatrix, base);
        drawUpload[base + 16] = m.albedo[0];
        drawUpload[base + 17] = m.albedo[1];
        drawUpload[base + 18] = m.albedo[2];
        drawUpload[base + 19] = m.metalness ?? 0;
        drawUpload[base + 20] = m.emissive[0];
        drawUpload[base + 21] = m.emissive[1];
        drawUpload[base + 22] = m.emissive[2];
        drawUpload[base + 23] = (m.doubleSided ? 1 : 0) | (m.albedoView ? 2 : 0) | (m.emissiveView ? 4 : 0);
        preparedDraws.push({
          drawIndex: preparedDraws.length,
          gpuGeo,
          drawFirst: gFirst,
          drawCount,
          worldSphere: m.worldSphere ?? null,
          bg: getDrawBg(m.albedoView, m.emissiveView, m.sampler),
        });
      }

      if (preparedDraws.length === 0) {
        activeProbes = [];
        lastCaptureMs = 0;
        return { active: false, probeCount: 0, capturedThisFrame: false, passesDispatched: 0 };
      }

      device.queue.writeBuffer(drawUniBuf, 0, drawUpload, 0, preparedDraws.length * 64);

      // Pack lighting uniform
      const csm2 = probeGiScene.csm2;
      const lBuf = new Float32Array(72); // 288 bytes
      lBuf.set([...(sun?.direction ?? [0, 1, 0]), sun ? 1 : 0], 0);
      lBuf.set([...(sun?.color ?? [0, 0, 0]), csm2?.view ? 1 : 0], 4);
      lBuf.set([ambientRgb[0] ?? 0, ambientRgb[1] ?? 0, ambientRgb[2] ?? 0, Math.min(4, punctuals.length)], 8);
      lBuf.set([...(h0?.sky ?? [0, 0, 0]), h0 ? 1 : 0], 12);
      lBuf.set([...(h0?.ground ?? [0, 0, 0]), csm2?.bias ?? 0.002], 16);
      lBuf.set([...(h0?.direction ?? [0, 1, 0]), csm2?.normalBias ?? 0.03], 20);
      lBuf.set(csm2?.viewProjection ?? [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 24);
      for (let i = 0; i < 4; i++) {
        const pl = punctuals[i];
        if (pl) {
          lBuf.set([pl.position[0], pl.position[1], pl.position[2], pl.distance ?? 0], 40 + i * 4);
          lBuf.set([pl.color[0], pl.color[1], pl.color[2], pl.decay ?? 2.0], 56 + i * 4);
        }
      }
      device.queue.writeBuffer(lightUniBuf, 0, lBuf);

      const sb = probeGiScene.sceneBounds;
      const maxDist = Math.max(
        12.0,
        Math.hypot(sb.max[0] - sb.min[0], sb.max[1] - sb.min[1], sb.max[2] - sb.min[2]) * 1.5,
      );
      for (let pIdx = 0; pIdx < activeProbes.length; pIdx++) {
        const pr = activeProbes[pIdx];
        for (let f = 0; f < 6; f++) {
          const vp = buildCubeFaceViewProj(pr.position, f, PROBE_CAPTURE_NEAR, maxDist);
          const base = (pIdx * 6 + f) * 64;
          faceUpload.set(vp, base);
          faceUpload[base + 16] = pr.position[0];
          faceUpload[base + 17] = pr.position[1];
          faceUpload[base + 18] = pr.position[2];
          faceUpload[base + 19] = 0;
        }
      }
      device.queue.writeBuffer(faceUniBuf, 0, faceUpload, 0, activeProbes.length * 6 * 64);

      const faceBg = getFaceBg(csm2?.view ?? null);
      let passes = 0;

      for (let pIdx = 0; pIdx < activeProbes.length; pIdx++) {
        const pr = activeProbes[pIdx];
        for (const dr of preparedDraws) {
          dr.faces = shouldExcludeEnclosingHeroMesh(dr.worldSphere, pr.position, pr.boxMin, pr.boxMax) ? 0 :
            probeDrawFaces(dr, drawUpload, pr.position);
        }
        // 1. Capture 6 cubemap faces into transient `srcCubeTex` mip 0
        for (let f = 0; f < 6; f++) {
          const rp = commandEncoder.beginRenderPass({
            label: `${label}/cap-p${pIdx}-f${f}`,
            colorAttachments: [{
              view: srcFaceRenderViews[f],
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: { r: 0, g: 0, b: 0, a: 0 }, // alpha=0 -> open sky window!
            }],
            depthStencilAttachment: {
              view: scratchDepthView,
              depthLoadOp: 'clear',
              depthStoreOp: 'discard',
              depthClearValue: 1.0,
            },
          });
          rp.setPipeline(capPipe);
          rp.setBindGroup(0, faceBg, [(pIdx * 6 + f) * 256]);
          for (const dr of preparedDraws) drawProbeFace(rp, dr, f);
          rp.end();
          passes += 1;
        }

        // 2. Generate source cubemap mip chain (`mip 1 .. mipCount-1`)
        for (let m = 1; m < mipCount; m++) {
          const dstS = Math.max(1, faceSize >> m);
          const cp = commandEncoder.beginComputePass({ label: `${label}/mip-p${pIdx}-m${m}` });
          cp.setPipeline(mipPipe);
          cp.setBindGroup(0, bindings.group(mipPipe, [mipUniBufs[m - 1], srcMipArrayViews[m - 1], srcMipArrayViews[m]]));
          cp.dispatchWorkgroups(Math.ceil(dstS / 8), Math.ceil(dstS / 8), 6);
          cp.end();
          passes += 1;
        }

        // 3. GGX FIS prefilter across roughness mips `0 .. mipCount-1` into persistent cube-array slot `pIdx`
        for (let m = 0; m < mipCount; m++) {
          const dstS = Math.max(1, faceSize >> m);
          const cp = commandEncoder.beginComputePass({ label: `${label}/fis-p${pIdx}-m${m}` });
          cp.setPipeline(fisPipe);
          cp.setBindGroup(0, bindings.group(fisPipe, [fisUniBufs[m], srcCubeView, linearSampler, prefilteredWriteViews[pIdx][m]]));
          cp.dispatchWorkgroups(Math.ceil(dstS / 8), Math.ceil(dstS / 8), 6);
          cp.end();
          passes += 1;
        }
      }

      if (deferredRetireBufs.length > 0) {
        deferDestroyBuffers(deferredRetireBufs.splice(0));
      }
      lastCaptureSig = sig;
      totalCaptures += 1;
      lastCaptureMs = performance.now() - t0;
      return { active: true, probeCount: activeProbes.length, capturedThisFrame: true, passesDispatched: passes };
    },

    /**
     * Resolves parallax-corrected local reflections merged over `ssrInTexture` into `outReflTexture`.
     */
    encodeResolve(commandEncoder, {
      width,
      height,
      ssrInTexture,
      linearDepthTexture,
      normalMaterialTexture,
      reactiveFlagsTexture,
      outReflTexture,
      hasSsr = false,
      ssrStrength = 0.6,
      orthographic = false,
      octahedralNormals = true,
      tanHalfFovX = 1.0,
      tanHalfFovY = 1.0,
      projOffsetX = 0.0,
      projOffsetY = 0.0,
      farPlane = 100.0,
      cameraMatrixWorld = null,
    }) {
      if (disposed || activeProbes.length === 0 || !prefilteredArrayView) return { active: false, passesDispatched: 0 };
      device.queue.writeBuffer(resolveUniBuf, 0, packReflectionProbeResolveUniforms({
        width,
        height,
        probes: activeProbes,
        orthographic,
        octahedralNormals,
        hasSsr,
        tanHalfFovX,
        tanHalfFovY,
        farPlane,
        ssrStrength,
        projOffsetX,
        projOffsetY,
        maxProbeMip: mipCount - 1,
        cameraMatrixWorld,
      }));
      const bg = bindings.group(resolvePipe, [
        resolveUniBuf,
        ssrInTexture,
        linearDepthTexture,
        normalMaterialTexture,
        reactiveFlagsTexture,
        prefilteredArrayView,
        linearSampler,
        outReflTexture,
      ]);
      const cp = commandEncoder.beginComputePass({ label: `${label}/resolve` });
      cp.setPipeline(resolvePipe);
      cp.setBindGroup(0, bg);
      cp.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
      cp.end();
      return { active: true, passesDispatched: 1 };
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      bindings.clear();
      drawBgCache.clear();
      cachedFaceBg = null;
      cachedFaceBgView = null;
      for (const b of ownedGeoBufs) b.destroy();
      ownedGeoBufs.clear();
      for (const b of deferredRetireBufs.splice(0)) b.destroy();
      whiteTex.destroy();
      dummyShadowTex.destroy();
      srcCubeTex.destroy();
      scratchDepthTex.destroy();
      prefilteredArrayTex?.destroy();
      prefilteredArrayTex = null;
      prefilteredArrayView = null;
      for (const t of retiredTextures) {
        retiredTextures.delete(t);
        try { t.destroy?.(); } catch {}
      }
      faceUniBuf.destroy();
      lightUniBuf.destroy();
      drawUniBuf.destroy();
      for (const b of mipUniBufs) b.destroy();
      for (const b of fisUniBufs) b.destroy();
      resolveUniBuf.destroy();
    },
  });
}
