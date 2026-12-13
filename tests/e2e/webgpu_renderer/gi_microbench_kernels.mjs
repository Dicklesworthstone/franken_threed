/**
 * WebGPU Prototype Kernels for `F3D-VQ2.16` Head-to-Head Off-Screen Raster GI
 * Microbenchmark:
 *   - Independent 128-spp 4-bounce GPU Path-Traced Reference
 *   - Shared Main-Camera G-Buffer + CSM2 Shadow Map + Probe Shading Evaluator
 *   - Candidate A: Hardware-Rasterized Relightable Mini-Cube G-Buffer Probes
 *     (16x16x6 GPURenderBundle capture, 128 x 12 B fixed octahedral rays,
 *      Core-WebGPU 1.0 fragment-updated rg16float Chebyshev visibility,
 *      flat 196.6 KB L2 compute relight reusing CSM2, infinite-bounce feedback)
 *   - Candidate B: Raster "Ray-Bundle" Surfel Radiosity
 *     (3-axis no-depth-test orthographic surfel capture + Core-WebGPU depth-peel
 *      fallback probe, exact sun visibility list with zero CSM2 range cap,
 *      per-direction projected 2D grid atomic linked-list depth sort & exchange)
 *
 * Strictly test-harness tooling (0 bytes in shipping FrankenThreeD bundles).
 */
import {
  EVAL_WIDTH,
  EVAL_HEIGHT,
  ATLAS_SIZE,
  AGX_TONEMAP_WGSL,
  PATH_TRACER_REF_WGSL,
  buildProceduralUvAtlasRgba8,
  mat4LookAt,
  mat4Mul,
  mat4OrthoWebGPU,
  mat4PerspectiveWebGPU,
  normalize3,
  cross3,
  sub3,
} from './gi_microbench_scenes.mjs';

const BPP = {
  rgba8unorm: 4,
  rgba16float: 8,
  rg16float: 4,
  r32float: 4,
  depth24plus: 4,
  depth32float: 4,
};

// ---------------------------------------------------------------------------
// Exact GPU VRAM Allocation Tracker (every GPUBuffer & GPUTexture measured!)
// ---------------------------------------------------------------------------
export function createTrackedAllocator(device) {
  let currentBytes = 0;
  let peakBytes = 0;
  const buffers = new Map();
  const textures = new Map();

  function track(size) {
    currentBytes += size;
    if (currentBytes > peakBytes) peakBytes = currentBytes;
  }

  return {
    createBuffer(desc) {
      const buf = device.createBuffer(desc);
      buffers.set(buf, desc.size);
      track(desc.size);
      return buf;
    },
    destroyBuffer(buf) {
      if (!buf) return;
      const sz = buffers.get(buf);
      if (sz !== undefined) {
        currentBytes -= sz;
        buffers.delete(buf);
      }
      buf.destroy();
    },
    createTexture(desc) {
      const tex = device.createTexture(desc);
      const bpp = BPP[desc.format] ?? 4;
      const [w, h = 1, d = 1] = Array.isArray(desc.size)
        ? desc.size
        : [desc.size.width, desc.size.height ?? 1, desc.size.depthOrArrayLayers ?? 1];
      const mips = desc.mipLevelCount ?? 1;
      let bytes = 0;
      for (let m = 0; m < mips; m++) {
        bytes += Math.max(1, w >> m) * Math.max(1, h >> m) * d * bpp;
      }
      textures.set(tex, bytes);
      track(bytes);
      return tex;
    },
    destroyTexture(tex) {
      if (!tex) return;
      const sz = textures.get(tex);
      if (sz !== undefined) {
        currentBytes -= sz;
        textures.delete(tex);
      }
      tex.destroy();
    },
    get currentBytes() { return currentBytes; },
    get peakBytes() { return peakBytes; },
    disposeAll() {
      for (const b of buffers.keys()) b.destroy();
      for (const t of textures.keys()) t.destroy();
      buffers.clear();
      textures.clear();
      currentBytes = 0;
    },
  };
}

// ---------------------------------------------------------------------------
// GPU Timestamp Query + Wall-Time Helper (supports xN batching to defeat
// Dawn's 100 us quantization cleanly on Chrome AND Safari!)
// ---------------------------------------------------------------------------
export function createGpuTimer(device) {
  const hasTimestamps = device.features.has('timestamp-query');
  const MAX_PAIRS = 128;
  const qs = hasTimestamps ? device.createQuerySet({ type: 'timestamp', count: MAX_PAIRS * 2 }) : null;
  const resolveBuf = hasTimestamps
    ? device.createBuffer({ size: MAX_PAIRS * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
    : null;
  const readBuf = hasTimestamps
    ? device.createBuffer({ size: MAX_PAIRS * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
    : null;

  return {
    hasTimestamps,
    async timeBatched(iterations, recordFn) {
      // 3 warmup submits to lift Apple Silicon GPU out of idle P-state before timing
      for (let w = 0; w < 3; w++) {
        const enc = device.createCommandEncoder();
        for (let k = 0; k < 4; k++) recordFn(enc, () => undefined);
        device.queue.submit([enc.finish()]);
      }
      await device.queue.onSubmittedWorkDone();

      const maxPassesPerIter = 8;
      const n = Math.min(iterations, Math.max(1, Math.floor(MAX_PAIRS / maxPassesPerIter)));
      const rounds = 5;
      const gpuSpanSamples = [];
      const gpuSumSamples = [];
      const wallSamples = [];
      let pairsPerIter = 0;

      for (let r = 0; r < rounds; r++) {
        let pairIdx = 0;
        const t0 = performance.now();
        const enc = device.createCommandEncoder();
        for (let i = 0; i < n; i++) {
          const nextTs = () => {
            if (!hasTimestamps || pairIdx >= MAX_PAIRS) return undefined;
            const idx = pairIdx++;
            return { querySet: qs, beginningOfPassWriteIndex: idx * 2, endOfPassWriteIndex: idx * 2 + 1 };
          };
          recordFn(enc, nextTs);
        }
        if (hasTimestamps && pairIdx > 0) {
          enc.resolveQuerySet(qs, 0, pairIdx * 2, resolveBuf, 0);
          enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, pairIdx * 16);
        }
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        wallSamples.push((performance.now() - t0) / n);
        pairsPerIter = Math.round(pairIdx / n);
        if (hasTimestamps && pairIdx > 0) {
          await readBuf.mapAsync(GPUMapMode.READ);
          const u64 = new BigUint64Array(readBuf.getMappedRange());
          let sumNs = 0n;
          let minStart = u64[0];
          let maxEnd = u64[1];
          for (let i = 0; i < pairIdx; i++) {
            const s = u64[i * 2];
            const e = u64[i * 2 + 1];
            if (e >= s) sumNs += (e - s);
            if (s < minStart) minStart = s;
            if (e > maxEnd) maxEnd = e;
          }
          readBuf.unmap();
          const spanNs = maxEnd >= minStart ? (maxEnd - minStart) : sumNs;
          gpuSpanSamples.push(Number(spanNs) / (n * 1e6));
          gpuSumSamples.push(Number(sumNs) / (n * 1e6));
        }
      }
      const median = (arr) => {
        const s = [...arr].sort((a, b) => a - b);
        return s[s.length >> 1];
      };
      const gpuMs = gpuSpanSamples.length ? median(gpuSpanSamples) : null;
      const gpuPassSumMs = gpuSumSamples.length ? median(gpuSumSamples) : null;
      const wallMs = median(wallSamples);
      return {
        gpuMs: gpuMs !== null ? +gpuMs.toFixed(4) : null,
        gpuPassSumMs: gpuPassSumMs !== null ? +gpuPassSumMs.toFixed(4) : null,
        wallMs: +wallMs.toFixed(4),
        bestMs: +(gpuMs !== null && gpuMs > 0 ? gpuMs : wallMs).toFixed(4),
        batchedIterations: n,
        rounds,
        timestampPairsPerIter: pairsPerIter,
      };
    },
    dispose() {
      qs?.destroy();
      resolveBuf?.destroy();
      readBuf?.destroy();
    },
  };
}

// ---------------------------------------------------------------------------
// Shared WGSL Math (Octahedral mapping, RGB9E5, VQ2.11 0.85 bounce shoulder,
// probe volume trilinear + Chebyshev variance sampling)
// ---------------------------------------------------------------------------
const COMMON_GI_WGSL = /* wgsl */ `
const PI: f32 = 3.141592653589793;

fn oct_encode(n_in: vec3<f32>) -> vec2<f32> {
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

fn oct_decode(p_in: vec2<f32>) -> vec3<f32> {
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

// VQ2.11 C1 bounce-only dielectric albedo conservation shoulder (0.80 -> 0.85)
fn bounce_albedo_shoulder(albedo: vec3<f32>) -> vec3<f32> {
  let luma = dot(max(albedo, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
  if (luma <= 0.80) { return clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0)); }
  let over = luma - 0.80;
  let cap_luma = 0.80 + (0.05 * over) / (0.05 + over);
  return clamp(albedo * (cap_luma / max(luma, 1e-5)), vec3<f32>(0.0), vec3<f32>(0.85));
}

fn pack_rgb9e5(rgb_in: vec3<f32>) -> u32 {
  let rgb = clamp(rgb_in, vec3<f32>(0.0), vec3<f32>(65408.0));
  let mx = max(rgb.r, max(rgb.g, rgb.b));
  if (mx <= 1e-7) { return 0u; }
  let exp_raw = i32(floor(log2(mx))) + 16;
  let exp_s = clamp(exp_raw, 0, 31);
  let scale = exp2(f32(exp_s - 15 - 9));
  let r = min(u32(round(rgb.r / scale)), 511u);
  let g = min(u32(round(rgb.g / scale)), 511u);
  let b = min(u32(round(rgb.b / scale)), 511u);
  return r | (g << 9u) | (b << 18u) | (u32(exp_s) << 27u);
}

fn unpack_rgb9e5(v: u32) -> vec3<f32> {
  let exp_s = i32((v >> 27u) & 31u);
  let scale = exp2(f32(exp_s - 15 - 9));
  let r = f32(v & 511u) * scale;
  let g = f32((v >> 9u) & 511u) * scale;
  let b = f32((v >> 18u) & 511u) * scale;
  return vec3<f32>(r, g, b);
}

// 128 deterministic spherical Fibonacci directions (zero Monte Carlo frame noise!)
fn fib_dir_128(idx: u32) -> vec3<f32> {
  let y = 1.0 - (2.0 * (f32(idx) + 0.5)) / 128.0;
  let r = sqrt(max(1.0 - y * y, 0.0));
  let phi = f32(idx) * 2.39996323;
  return normalize(vec3<f32>(cos(phi) * r, y, sin(phi) * r));
}

// Compute padded octahedral atlas UV for probe idx inside (atlas_cols x atlas_rows) grid
fn probe_atlas_uv(probe_idx: u32, dir: vec3<f32>, cols: u32, rows: u32, inner_px: f32) -> vec2<f32> {
  let tile_px = inner_px + 2.0;
  let col = probe_idx % cols;
  let row = probe_idx / cols;
  let oct_uv = oct_encode(dir) * 0.5 + vec2<f32>(0.5);
  let local_px = vec2<f32>(1.0) + clamp(oct_uv, vec2<f32>(0.0), vec2<f32>(1.0)) * inner_px;
  let px = vec2<f32>(f32(col) * tile_px, f32(row) * tile_px) + local_px;
  return px / vec2<f32>(f32(cols) * tile_px, f32(rows) * tile_px);
}
`;

// ---------------------------------------------------------------------------
// Shared Vertex Buffer Layout (64 bytes/vertex matching gi_microbench_scenes.mjs)
// ---------------------------------------------------------------------------
const VERTEX_BUFFER_LAYOUT = {
  arrayStride: 64,
  attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x4' },  // pos.xyz, useAtlas
    { shaderLocation: 1, offset: 16, format: 'float32x4' }, // normal.xyz, pad
    { shaderLocation: 2, offset: 32, format: 'float32x4' }, // albedo.rgb, uv.x
    { shaderLocation: 3, offset: 48, format: 'float32x4' }, // emissive.rgb, uv.y
  ],
};

// ---------------------------------------------------------------------------
// Shared CSM2 Directional Shadow Map + Main Camera G-Buffer + Final Evaluator
// ---------------------------------------------------------------------------
const SHADOW_MAP_WGSL = /* wgsl */ `
struct ShadowMat { vp: mat4x4<f32> }
@group(0) @binding(0) var<uniform> sm: ShadowMat;

@vertex fn vs_main(@location(0) pos_a: vec4<f32>) -> @builtin(position) vec4<f32> {
  return sm.vp * vec4<f32>(pos_a.xyz, 1.0);
}
`;

const MAIN_GBUFFER_WGSL = /* wgsl */ `
struct CamMat { vp: mat4x4<f32> }
@group(0) @binding(0) var<uniform> cm: CamMat;
@group(0) @binding(1) var atlas_tex: texture_2d<f32>;
@group(0) @binding(2) var atlas_sampler: sampler;

struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) wnorm: vec3<f32>,
  @location(2) albedo: vec3<f32>,
  @location(3) emissive: vec3<f32>,
  @location(4) uv_atlas: vec3<f32>,
}

struct GbufOut {
  @location(0) pos_hit: vec4<f32>,
  @location(1) norm_pad: vec4<f32>,
  @location(2) albedo_pad: vec4<f32>,
  @location(3) emissive_pad: vec4<f32>,
}

@vertex fn vs_main(
  @location(0) pos_a: vec4<f32>,
  @location(1) norm_p: vec4<f32>,
  @location(2) alb_u: vec4<f32>,
  @location(3) em_v: vec4<f32>,
) -> VsOut {
  var o: VsOut;
  o.clip = cm.vp * vec4<f32>(pos_a.xyz, 1.0);
  o.wpos = pos_a.xyz;
  o.wnorm = norm_p.xyz;
  o.albedo = alb_u.rgb;
  o.emissive = em_v.rgb;
  o.uv_atlas = vec3<f32>(alb_u.w, em_v.w, pos_a.w);
  return o;
}

@fragment fn fs_main(i: VsOut, @builtin(front_facing) ff: bool) -> GbufOut {
  let tex = textureSample(atlas_tex, atlas_sampler, i.uv_atlas.xy).rgb;
  let alb = select(i.albedo, i.albedo * tex, i.uv_atlas.z > 0.5);
  var n = normalize(i.wnorm);
  if (!ff) { n = -n; }
  return GbufOut(
    vec4<f32>(i.wpos, 1.0),
    vec4<f32>(n, 0.0),
    vec4<f32>(alb, 1.0),
    vec4<f32>(i.emissive, 1.0),
  );
}
`;

const EVAL_SHADE_WGSL = /* wgsl */ `
${COMMON_GI_WGSL}
${AGX_TONEMAP_WGSL}

struct EvalParams {
  dims_grid: vec4<u32>,     // width, height, gx, gy
  grid_atlas: vec4<u32>,    // gz, cols, rows, flags (bit0=useGI, bit1=useChebyshev)
  bmin: vec4<f32>,          // xyz, normal_bias
  bmax: vec4<f32>,          // xyz, view_bias
  eye: vec4<f32>,           // xyz, pad
  sun_dir: vec4<f32>,       // xyz, pad
  sun_color: vec4<f32>,     // rgb, pad
  sky_color: vec4<f32>,     // rgb, pad
  shadow_vp: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> ep: EvalParams;
@group(0) @binding(1) var g_pos: texture_2d<f32>;
@group(0) @binding(2) var g_norm: texture_2d<f32>;
@group(0) @binding(3) var g_albedo: texture_2d<f32>;
@group(0) @binding(4) var g_emissive: texture_2d<f32>;
@group(0) @binding(5) var shadow_tex: texture_depth_2d;
@group(0) @binding(6) var shadow_cmp: sampler_comparison;
@group(0) @binding(7) var irr_atlas: texture_2d<f32>;
@group(0) @binding(8) var vis_atlas: texture_2d<f32>;
@group(0) @binding(9) var linear_sampler: sampler;
@group(0) @binding(10) var<storage, read> probe_offsets: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> out_rgba8: array<u32>;

fn sample_shadow(wpos: vec3<f32>, n: vec3<f32>) -> f32 {
  let sp = ep.shadow_vp * vec4<f32>(wpos + n * 0.025, 1.0);
  let ndc = sp.xyz / max(sp.w, 1e-6);
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && ndc.z >= 0.0 && ndc.z <= 1.0;
  let cmp = textureSampleCompareLevel(shadow_tex, shadow_cmp, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), clamp(ndc.z - 0.0018, 0.0, 1.0));
  return select(1.0, cmp, in_bounds);
}

fn probe_base_pos(ix: u32, iy: u32, iz: u32) -> vec3<f32> {
  let gx = max(ep.dims_grid.z, 2u);
  let gy = max(ep.dims_grid.w, 2u);
  let gz = max(ep.grid_atlas.x, 2u);
  let f = vec3<f32>(f32(ix) / f32(gx - 1u), f32(iy) / f32(gy - 1u), f32(iz) / f32(gz - 1u));
  return mix(ep.bmin.xyz, ep.bmax.xyz, f);
}

fn sample_probe_irradiance(wpos: vec3<f32>, n: vec3<f32>, v_dir: vec3<f32>) -> vec3<f32> {
  let gx = ep.dims_grid.z;
  let gy = ep.dims_grid.w;
  let gz = ep.grid_atlas.x;
  let cols = ep.grid_atlas.y;
  let rows = ep.grid_atlas.z;
  let use_cheb = (ep.grid_atlas.w & 2u) != 0u;

  let biased = wpos + n * ep.bmin.w + v_dir * ep.bmax.w;
  let span = max(ep.bmax.xyz - ep.bmin.xyz, vec3<f32>(1e-4));
  let grid_f = clamp((biased - ep.bmin.xyz) / span, vec3<f32>(0.0), vec3<f32>(1.0)) * vec3<f32>(f32(gx - 1u), f32(gy - 1u), f32(gz - 1u));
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
    let pidx = (pc.z * gy + pc.y) * gx + pc.x;
    let p_rel = probe_offsets[pidx];
    if (p_rel.w < 0.0) { continue; } // deactivated probe inside solid wall
    let ppos = probe_base_pos(pc.x, pc.y, pc.z) + p_rel.xyz;
    let trilin = mix(vec3<f32>(1.0) - alpha, alpha, vec3<f32>(off));
    var w = max(trilin.x * trilin.y * trilin.z, 1e-4);

    // Smooth backface weight (Majercik DDGI)
    let to_probe = ppos - wpos;
    let dist_p = length(to_probe);
    let dir_to_probe = to_probe / max(dist_p, 1e-5);
    let bf = pow(max(0.0001, (dot(dir_to_probe, n) + 1.0) * 0.5), 2.0) + 0.05;
    w *= bf;

    // Chebyshev radial visibility test against thin walls!
    if (use_cheb) {
      let dir_from_probe = -dir_to_probe;
      let vis_uv = probe_atlas_uv(pidx, dir_from_probe, cols, rows, 16.0);
      let moments = textureSampleLevel(vis_atlas, linear_sampler, vis_uv, 0.0).rg;
      let mean_d = moments.x;
      let mean_d2 = moments.y;
      if (dist_p > mean_d && mean_d > 1e-4) {
        let variance = max(mean_d2 - mean_d * mean_d, 0.002);
        let diff = dist_p - mean_d;
        var cheb = variance / (variance + diff * diff);
        cheb = max(cheb * cheb * cheb, 0.0);
        w *= max(cheb, 0.0005);
      }
    }

    let irr_uv = probe_atlas_uv(pidx, n, cols, rows, 8.0);
    let irr = max(textureSampleLevel(irr_atlas, linear_sampler, irr_uv, 0.0).rgb, vec3<f32>(0.0));
    // Perceptual sqrt weighting suppresses bright leaks across thin dividers
    sum_irr += sqrt(irr) * w;
    sum_w += w;
  }
  if (sum_w <= 1e-6) { return vec3<f32>(0.0); }
  let avg_sqrt = sum_irr / sum_w;
  return avg_sqrt * avg_sqrt;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = ep.dims_grid.x;
  let h = ep.dims_grid.y;
  if (gid.x >= w || gid.y >= h) { return; }
  let coord = vec2<i32>(gid.xy);
  let pix = gid.y * w + gid.x;
  let pos_h = textureLoad(g_pos, coord, 0);
  var hdr = ep.sky_color.rgb;
  if (pos_h.w > 0.5) {
    let wpos = pos_h.xyz;
    let n = normalize(textureLoad(g_norm, coord, 0).xyz);
    let albedo = textureLoad(g_albedo, coord, 0).rgb;
    let emissive = textureLoad(g_emissive, coord, 0).rgb;
    let sun_dir = normalize(ep.sun_dir.xyz);
    let ndotl = max(dot(n, sun_dir), 0.0);
    let vis = select(0.0, sample_shadow(wpos, n), ndotl > 1e-4);
    var rad = emissive + (albedo / PI) * ep.sun_color.rgb * ndotl * vis;
    if ((ep.grid_atlas.w & 1u) != 0u) {
      let v_dir = normalize(ep.eye.xyz - wpos);
      let irr = sample_probe_irradiance(wpos, n, v_dir);
      rad += (albedo / PI) * irr;
    }
    hdr = rad;
  }
  let srgb = clamp(f3d_linear_to_srgb(f3d_agx_tonemap(hdr)), vec3<f32>(0.0), vec3<f32>(1.0));
  let r8 = u32(round(srgb.r * 255.0));
  let g8 = u32(round(srgb.g * 255.0));
  let b8 = u32(round(srgb.b * 255.0));
  out_rgba8[pix] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
`;

// ---------------------------------------------------------------------------
// Candidate A WGSL Shaders: Mini-Cube G-Buffer Capture + Compaction +
// Fragment Chebyshev Visibility (100% Core WebGPU 1.0!) + Flat L2 Relight
// ---------------------------------------------------------------------------
const MINICUBE_CAPTURE_WGSL = /* wgsl */ `
${COMMON_GI_WGSL}

struct FaceUniform {
  vp: mat4x4<f32>,
  probe_pos: vec4<f32>,
}

@group(0) @binding(0) var<uniform> fu: FaceUniform;
@group(0) @binding(1) var atlas_tex: texture_2d<f32>;
@group(0) @binding(2) var atlas_sampler: sampler;

struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) wnorm: vec3<f32>,
  @location(2) albedo: vec3<f32>,
  @location(3) emissive: vec3<f32>,
  @location(4) uv_atlas: vec3<f32>,
}

struct MiniMrtOut {
  @location(0) albedo_mask: vec4<f32>, // rgba8unorm: albedo.rgb, mask (1=front, 0.5=back, 0=sky)
  @location(1) norm_dist: vec4<f32>,   // rgba16float: oct_n.xy, dist, front_sign
  @location(2) emissive: vec4<f32>,    // rgba16float: emissive.rgb, 1.0
}

@vertex fn vs_main(
  @location(0) pos_a: vec4<f32>,
  @location(1) norm_p: vec4<f32>,
  @location(2) alb_u: vec4<f32>,
  @location(3) em_v: vec4<f32>,
) -> VsOut {
  var o: VsOut;
  o.clip = fu.vp * vec4<f32>(pos_a.xyz, 1.0);
  o.wpos = pos_a.xyz;
  o.wnorm = norm_p.xyz;
  o.albedo = alb_u.rgb;
  o.emissive = em_v.rgb;
  o.uv_atlas = vec3<f32>(alb_u.w, em_v.w, pos_a.w);
  return o;
}

@fragment fn fs_main(i: VsOut, @builtin(front_facing) ff: bool) -> MiniMrtOut {
  let tex = textureSample(atlas_tex, atlas_sampler, i.uv_atlas.xy).rgb;
  let raw_alb = select(i.albedo, i.albedo * tex, i.uv_atlas.z > 0.5);
  let alb = bounce_albedo_shoulder(raw_alb);
  let n = normalize(i.wnorm);
  let oct_n = oct_encode(n);
  let d = length(i.wpos - fu.probe_pos.xyz);
  return MiniMrtOut(
    vec4<f32>(alb, select(0.5, 1.0, ff)),
    vec4<f32>(oct_n, d, select(-1.0, 1.0, ff)),
    vec4<f32>(select(vec3<f32>(0.0), i.emissive, ff), 1.0),
  );
}
`;

// Compact 4 probes (batched in 96x64 scratch: 6 faces x 16x16 per probe) into 128 x 12 B ProbeRay records
const MINICUBE_COMPACT_WGSL = /* wgsl */ `
${COMMON_GI_WGSL}

struct ProbeRay {
  albedo_mask: u32,
  oct_norm_dist: u32,
  emissive_rgb9e5: u32,
}

struct CompactParams {
  probe_indices: vec4<u32>,
  batch_count: u32,
  max_dist: f32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> cp: CompactParams;
@group(0) @binding(1) var scratch_alb: texture_2d<f32>;
@group(0) @binding(2) var scratch_nd: texture_2d<f32>;
@group(0) @binding(3) var scratch_em: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> probe_rays: array<ProbeRay>;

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
  let fx = i32(face * 16u) + clamp(i32(floor(u * 16.0)), 0, 15);
  let fy = i32(slot * 16u) + clamp(i32(floor(v * 16.0)), 0, 15);
  return vec2<i32>(fx, fy);
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let slot = wid.x;
  if (slot >= cp.batch_count) { return; }
  let pidx = cp.probe_indices[slot];
  let ray_idx = lid.x;
  let dir = fib_dir_128(ray_idx);
  let tc = sample_cube_face(slot, dir);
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

  let r8 = u32(round(alb.r * 255.0));
  let g8 = u32(round(alb.g * 255.0));
  let b8 = u32(round(alb.b * 255.0));
  let ox8 = u32(round((oct_n.x * 0.5 + 0.5) * 255.0));
  let oy8 = u32(round((oct_n.y * 0.5 + 0.5) * 255.0));
  let dist_hi = pack2x16float(vec2<f32>(0.0, dist)) & 0xffff0000u;

  probe_rays[pidx * 128u + ray_idx] = ProbeRay(
    r8 | (g8 << 8u) | (b8 << 16u) | (flags << 24u),
    ox8 | (oy8 << 8u) | dist_hi,
    pack_rgb9e5(em),
  );
}
`;

// Virtual backface relocation pass (pushes inside-wall probes into open space)
const PROBE_RELOCATE_WGSL = /* wgsl */ `
${COMMON_GI_WGSL}

struct ProbeRay {
  albedo_mask: u32,
  oct_norm_dist: u32,
  emissive_rgb9e5: u32,
}

struct RelocParams {
  probe_count: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
  cell_size: vec4<f32>,
}

@group(0) @binding(0) var<uniform> rp: RelocParams;
@group(0) @binding(1) var<storage, read> probe_rays: array<ProbeRay>;
@group(0) @binding(2) var<storage, read_write> probe_offsets: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pidx = gid.x;
  if (pidx >= rp.probe_count) { return; }
  var back_count: u32 = 0u;
  var closest_back_d: f32 = 1e6;
  var closest_back_dir = vec3<f32>(0.0);
  var closest_front_d: f32 = 1e6;
  var closest_front_dir = vec3<f32>(0.0);
  var farthest_front_d: f32 = 0.0;
  var farthest_front_dir = vec3<f32>(0.0);

  let base = pidx * 128u;
  for (var i: u32 = 0u; i < 128u; i = i + 1u) {
    let r = probe_rays[base + i];
    let flags = (r.albedo_mask >> 24u) & 255u;
    let d = unpack2x16float(r.oct_norm_dist).y;
    let dir = fib_dir_128(i);
    if ((flags & 2u) != 0u) {
      back_count += 1u;
      if (d < closest_back_d) { closest_back_d = d; closest_back_dir = dir; }
    } else if ((flags & 1u) != 0u) {
      if (d < closest_front_d) { closest_front_d = d; closest_front_dir = dir; }
      if (d > farthest_front_d) { farthest_front_d = d; farthest_front_dir = dir; }
    }
  }

  var off = probe_offsets[pidx];
  let max_off = rp.cell_size.xyz * 0.42;
  if (back_count > 32u) {
    // Embedded inside geometry: push along closest backface normal direction
    let push = closest_back_dir * (closest_back_d + 0.06);
    let cand = off.xyz + push;
    if (all(abs(cand) <= max_off)) {
      off = vec4<f32>(cand, 1.0);
    } else {
      // Truly sealed deep inside wall -> mark inactive
      off = vec4<f32>(off.xyz, -1.0);
    }
  } else if (closest_front_d < 0.08 && farthest_front_d > 0.25) {
    let push = farthest_front_dir * min(0.08 - closest_front_d, 0.06);
    off = vec4<f32>(clamp(off.xyz + push, -max_off, max_off), 1.0);
  } else {
    off.w = 1.0;
  }
  probe_offsets[pidx] = off;
}
`;

// 100% Core WebGPU 1.0 Fragment Pass updating rg16float Chebyshev (r, r^2) visibility atlas!
// ZERO texture-formats-tier1 compute dependency!
const CHEBYSHEV_VIS_FRAG_WGSL = /* wgsl */ `
${COMMON_GI_WGSL}

struct ProbeRay {
  albedo_mask: u32,
  oct_norm_dist: u32,
  emissive_rgb9e5: u32,
}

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

  let lx = i32(px % 18u) - 1;
  let ly = i32(py % 18u) - 1;
  // Exact octahedral border wrap for seamless 1-texel bilinear padding
  var ix = lx;
  var iy = ly;
  if (ix < 0) { ix = 0; iy = 15 - clamp(iy, 0, 15); }
  else if (ix > 15) { ix = 15; iy = 15 - clamp(iy, 0, 15); }
  if (iy < 0) { iy = 0; ix = 15 - clamp(ix, 0, 15); }
  else if (iy > 15) { iy = 15; ix = 15 - clamp(ix, 0, 15); }

  let oct_p = ((vec2<f32>(f32(ix), f32(iy)) + vec2<f32>(0.5)) / 16.0) * 2.0 - vec2<f32>(1.0);
  let tex_dir = oct_decode(oct_p);

  var sum_r = 0.0;
  var sum_r2 = 0.0;
  var sum_w = 0.0;
  let base = pidx * 128u;
  for (var i: u32 = 0u; i < 128u; i = i + 1u) {
    let dir = fib_dir_128(i);
    let c = max(dot(tex_dir, dir), 0.0);
    if (c > 0.0) {
      let w = pow(c, 32.0); // Sharp angular lobe for Chebyshev depth moments
      if (w > 1e-4) {
        let ray = probe_rays[base + i];
        let d = clamp(unpack2x16float(ray.oct_norm_dist).y, 0.0, vp.max_dist);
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

// Flat Cache-Resident Infinite-Bounce Compute Relight (128 workgroups x 128 threads = 196.6 KB L2!)
const MINICUBE_RELIGHT_WGSL = /* wgsl */ `
${COMMON_GI_WGSL}

struct ProbeRay {
  albedo_mask: u32,
  oct_norm_dist: u32,
  emissive_rgb9e5: u32,
}

struct RelightParams {
  grid: vec4<u32>,          // gx, gy, gz, cols
  batch: vec4<u32>,         // rows, start_probe, batch_probes, probe_count
  bmin: vec4<f32>,          // xyz, hysteresis
  bmax: vec4<f32>,          // xyz, max_dist
  sun_dir: vec4<f32>,       // xyz, bounce_gain
  sun_color: vec4<f32>,
  sky_color: vec4<f32>,
  shadow_vp: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> rl: RelightParams;
@group(0) @binding(1) var<storage, read> probe_rays: array<ProbeRay>;
@group(0) @binding(2) var<storage, read> probe_offsets: array<vec4<f32>>;
@group(0) @binding(3) var shadow_tex: texture_depth_2d;
@group(0) @binding(4) var shadow_cmp: sampler_comparison;
@group(0) @binding(5) var prev_irr: texture_2d<f32>;
@group(0) @binding(6) var vis_atlas: texture_2d<f32>;
@group(0) @binding(7) var linear_sampler: sampler;
@group(0) @binding(8) var dst_irr: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var<storage, read_write> probe_energy: array<vec4<f32>>;

var<workgroup> shared_rad: array<vec3<f32>, 128>;
var<workgroup> shared_dir: array<vec3<f32>, 128>;

fn probe_pos_of(pidx: u32) -> vec3<f32> {
  let gx = rl.grid.x;
  let gy = rl.grid.y;
  let gz = rl.grid.z;
  let ix = pidx % gx;
  let iy = (pidx / gx) % gy;
  let iz = pidx / (gx * gy);
  let f = vec3<f32>(
    f32(ix) / f32(max(gx - 1u, 1u)),
    f32(iy) / f32(max(gy - 1u, 1u)),
    f32(iz) / f32(max(gz - 1u, 1u)),
  );
  return mix(rl.bmin.xyz, rl.bmax.xyz, f) + probe_offsets[pidx].xyz;
}

fn sample_csm2(wpos: vec3<f32>, n: vec3<f32>) -> f32 {
  let sp = rl.shadow_vp * vec4<f32>(wpos + n * 0.03, 1.0);
  let ndc = sp.xyz / max(sp.w, 1e-6);
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let ok = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && ndc.z >= 0.0 && ndc.z <= 1.0;
  let c = textureSampleCompareLevel(shadow_tex, shadow_cmp, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), clamp(ndc.z - 0.002, 0.0, 1.0));
  return select(1.0, c, ok);
}

fn sample_prev_volume(wpos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  let gx = rl.grid.x;
  let gy = rl.grid.y;
  let gz = rl.grid.z;
  let cols = rl.grid.w;
  let rows = rl.batch.x;
  let biased = wpos + n * 0.06;
  let span = max(rl.bmax.xyz - rl.bmin.xyz, vec3<f32>(1e-4));
  let grid_f = clamp((biased - rl.bmin.xyz) / span, vec3<f32>(0.0), vec3<f32>(1.0)) * vec3<f32>(f32(gx - 1u), f32(gy - 1u), f32(gz - 1u));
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
    let pidx = (pc.z * gy + pc.y) * gx + pc.x;
    if (probe_offsets[pidx].w < 0.0) { continue; }
    let ppos = probe_pos_of(pidx);
    let tr = mix(vec3<f32>(1.0) - alpha, alpha, vec3<f32>(off));
    var w = max(tr.x * tr.y * tr.z, 1e-4);
    let to_p = ppos - wpos;
    let dp = length(to_p);
    let dir_p = to_p / max(dp, 1e-5);
    w *= pow(max(0.001, (dot(dir_p, n) + 1.0) * 0.5), 2.0) + 0.05;
    let vis_uv = probe_atlas_uv(pidx, -dir_p, cols, rows, 16.0);
    let mom = textureSampleLevel(vis_atlas, linear_sampler, vis_uv, 0.0).rg;
    if (dp > mom.x && mom.x > 1e-4) {
      let vr = max(mom.y - mom.x * mom.x, 0.002);
      let df = dp - mom.x;
      let ch = vr / (vr + df * df);
      w *= max(ch * ch * ch, 0.001);
    }
    let uv = probe_atlas_uv(pidx, n, cols, rows, 8.0);
    sum_i += max(textureSampleLevel(prev_irr, linear_sampler, uv, 0.0).rgb, vec3<f32>(0.0)) * w;
    sum_w += w;
  }
  return select(vec3<f32>(0.0), sum_i / sum_w, sum_w > 1e-5);
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  if (wid.x >= rl.batch.z) { return; }
  let pidx = (rl.batch.y + wid.x) % rl.batch.w;
  let ray_idx = lid.x;
  let ray = probe_rays[pidx * 128u + ray_idx];
  let dir = fib_dir_128(ray_idx);
  shared_dir[ray_idx] = dir;

  let flags = (ray.albedo_mask >> 24u) & 255u;
  var rad = vec3<f32>(0.0);
  if ((flags & 1u) == 0u) {
    // Sky miss -> live sky radiance
    rad = rl.sky_color.rgb;
  } else if ((flags & 2u) == 0u) {
    // Valid frontface hit
    let alb = vec3<f32>(
      f32(ray.albedo_mask & 255u),
      f32((ray.albedo_mask >> 8u) & 255u),
      f32((ray.albedo_mask >> 16u) & 255u),
    ) / 255.0;
    let ox = (f32(ray.oct_norm_dist & 255u) / 255.0) * 2.0 - 1.0;
    let oy = (f32((ray.oct_norm_dist >> 8u) & 255u) / 255.0) * 2.0 - 1.0;
    let n = oct_decode(vec2<f32>(ox, oy));
    let dist = unpack2x16float(ray.oct_norm_dist).y;
    let hit_pos = probe_pos_of(pidx) + dir * dist;
    let em = unpack_rgb9e5(ray.emissive_rgb9e5);

    let sun_dir = normalize(rl.sun_dir.xyz);
    let ndotl = max(dot(n, sun_dir), 0.0);
    let vis = select(0.0, sample_csm2(hit_pos, n), ndotl > 1e-4);
    let direct_rad = (alb / PI) * rl.sun_color.rgb * ndotl * vis;
    let bounce_irr = sample_prev_volume(hit_pos, n);
    let indirect_rad = (alb / PI) * bounce_irr * rl.sun_dir.w;
    rad = em + direct_rad + indirect_rad;
  }
  shared_rad[ray_idx] = clamp(rad, vec3<f32>(0.0), vec3<f32>(64.0));
  workgroupBarrier();

  // First 100 threads write the 10x10 padded octahedral irradiance tile directly!
  let cols = rl.grid.w;
  let col = pidx % cols;
  let row = pidx / cols;
  let hyst = clamp(rl.bmin.w, 0.0, 0.98);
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
    let tex_n = oct_decode(oct_p);
    var sum_irr = vec3<f32>(0.0);
    var sum_w = 0.0;
    for (var k: u32 = 0u; k < 128u; k = k + 1u) {
      let c = max(dot(tex_n, shared_dir[k]), 0.0);
      if (c > 0.0) {
        sum_irr += shared_rad[k] * c;
        sum_w += c;
      }
    }
    // Hemisphere cosine integral: E(n) = pi * (sum L*cos / sum cos)
    let new_irr = select(vec3<f32>(0.0), (sum_irr / sum_w) * PI, sum_w > 1e-5);
    let dst_coord = vec2<i32>(i32(col * 10u + tx), i32(row * 10u + ty));
    let old_irr = max(textureLoad(prev_irr, dst_coord, 0).rgb, vec3<f32>(0.0));
    let blended = mix(new_irr, old_irr, hyst);
    textureStore(dst_irr, dst_coord, vec4<f32>(clamp(blended, vec3<f32>(0.0), vec3<f32>(64.0)), 1.0));
    if (tx == 4u && ty == 4u) {
      let rel_delta = length(blended - old_irr) / max(length(blended), 0.25);
      probe_energy[pidx] = vec4<f32>(blended, rel_delta);
    }
  }
}
`;

// Copy unchanged probes between ping-pong irradiance atlases when batch < probeCount
const COPY_IRR_WGSL = /* wgsl */ `
@group(0) @binding(0) var src_irr: texture_2d<f32>;
@group(0) @binding(1) var dst_irr: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(dst_irr);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  textureStore(dst_irr, vec2<i32>(gid.xy), textureLoad(src_irr, vec2<i32>(gid.xy), 0));
}
`;

// ---------------------------------------------------------------------------
// Candidate B WGSL Shaders: 3-Axis No-Depth-Test Surfel Capture (B1 fragment
// storage atomics + B2 Core-WebGPU depth-peel fallback) + Per-Direction
// Projected 2D Grid Linked-List Depth-Sorted Ray-Bundle Exchange
// ---------------------------------------------------------------------------
const SURFEL_CAPTURE_FRAG_STORAGE_WGSL = /* wgsl */ `
${COMMON_GI_WGSL}

struct Surfel {
  pos_oct: vec4<f32>,   // xyz = world pos, w = bitcast oct_normal u32
  col_em: vec4<u32>,    // x = albedo rgba8, y = emissive rgb9e5, z = flags, w = pad
}

struct CapParams {
  vp: mat4x4<f32>,
  axis_cap: vec4<u32>, // x = axis (0=X,1=Y,2=Z), y = max_surfels, z = pad, w = pad
}

@group(0) @binding(0) var<uniform> cp: CapParams;
@group(0) @binding(1) var atlas_tex: texture_2d<f32>;
@group(0) @binding(2) var atlas_sampler: sampler;
@group(0) @binding(3) var<storage, read_write> counter: array<atomic<u32>, 4>;
@group(0) @binding(4) var<storage, read_write> surfels: array<Surfel>;

struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) wnorm: vec3<f32>,
  @location(2) albedo: vec3<f32>,
  @location(3) emissive: vec3<f32>,
  @location(4) uv_atlas: vec3<f32>,
}

@vertex fn vs_main(
  @location(0) pos_a: vec4<f32>,
  @location(1) norm_p: vec4<f32>,
  @location(2) alb_u: vec4<f32>,
  @location(3) em_v: vec4<f32>,
) -> VsOut {
  var o: VsOut;
  o.clip = cp.vp * vec4<f32>(pos_a.xyz, 1.0);
  o.wpos = pos_a.xyz;
  o.wnorm = norm_p.xyz;
  o.albedo = alb_u.rgb;
  o.emissive = em_v.rgb;
  o.uv_atlas = vec3<f32>(alb_u.w, em_v.w, pos_a.w);
  return o;
}

@fragment fn fs_main(i: VsOut) -> @location(0) vec4<f32> {
  let tex = textureSample(atlas_tex, atlas_sampler, i.uv_atlas.xy).rgb;
  let n = normalize(i.wnorm);
  let an = abs(n);
  var dom: u32 = 2u;
  if (an.x >= an.y && an.x >= an.z) { dom = 0u; }
  else if (an.y >= an.x && an.y >= an.z) { dom = 1u; }
  if (dom != cp.axis_cap.x) { return vec4<f32>(0.0); }

  let idx = atomicAdd(&counter[0], 1u);
  if (idx < cp.axis_cap.y) {
    let alb = bounce_albedo_shoulder(select(i.albedo, i.albedo * tex, i.uv_atlas.z > 0.5));
    let oct = oct_encode(n);
    let ox = u32(round((oct.x * 0.5 + 0.5) * 65535.0));
    let oy = u32(round((oct.y * 0.5 + 0.5) * 65535.0));
    let oct_u = ox | (oy << 16u);
    let r8 = u32(round(alb.r * 255.0));
    let g8 = u32(round(alb.g * 255.0));
    let b8 = u32(round(alb.b * 255.0));
    surfels[idx] = Surfel(
      vec4<f32>(i.wpos, bitcast<f32>(oct_u)),
      vec4<u32>(r8 | (g8 << 8u) | (b8 << 16u) | (1u << 24u), pack_rgb9e5(i.emissive), 0u, 0u),
    );
  }
  return vec4<f32>(1.0);
}
`;

// Candidate B2 Core-WebGPU Depth-Peel MRT + Compute Extraction Fallback (0 fragment storage buffers!)
const SURFEL_PEEL_MRT_WGSL = /* wgsl */ `
${COMMON_GI_WGSL}

struct PeelParams {
  vp: mat4x4<f32>,
  axis_layer: vec4<u32>, // x = axis, y = layer (0 = first pass, >0 peels behind prev_depth)
}

@group(0) @binding(0) var<uniform> pp: PeelParams;
@group(0) @binding(1) var atlas_tex: texture_2d<f32>;
@group(0) @binding(2) var atlas_sampler: sampler;
@group(0) @binding(3) var prev_depth: texture_2d<f32>;

struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) wnorm: vec3<f32>,
  @location(2) albedo: vec3<f32>,
  @location(3) emissive: vec3<f32>,
  @location(4) uv_atlas: vec3<f32>,
}

struct PeelOut {
  @location(0) pos_d: vec4<f32>,
  @location(1) norm_alb: vec4<f32>,
}

@vertex fn vs_main(
  @location(0) pos_a: vec4<f32>,
  @location(1) norm_p: vec4<f32>,
  @location(2) alb_u: vec4<f32>,
  @location(3) em_v: vec4<f32>,
) -> VsOut {
  var o: VsOut;
  o.clip = pp.vp * vec4<f32>(pos_a.xyz, 1.0);
  o.wpos = pos_a.xyz;
  o.wnorm = norm_p.xyz;
  o.albedo = alb_u.rgb;
  o.emissive = em_v.rgb;
  o.uv_atlas = vec3<f32>(alb_u.w, em_v.w, pos_a.w);
  return o;
}

@fragment fn fs_main(i: VsOut) -> PeelOut {
  let tex = textureSample(atlas_tex, atlas_sampler, i.uv_atlas.xy).rgb;
  if (pp.axis_layer.y > 0u) {
    let prev_z = textureLoad(prev_depth, vec2<i32>(i.clip.xy), 0).w;
    if (i.clip.z <= prev_z + 1e-4) { discard; }
  }
  let alb = bounce_albedo_shoulder(select(i.albedo, i.albedo * tex, i.uv_atlas.z > 0.5));
  let oct = oct_encode(normalize(i.wnorm));
  return PeelOut(vec4<f32>(i.wpos, i.clip.z), vec4<f32>(oct, alb.r, alb.g));
}
`;

// Candidate B: Per-Direction Ray-Bundle Binning (atomic linked-list push for surfels + probes!)
const RAY_BUNDLE_CLEAR_WGSL = /* wgsl */ `
struct ClearParams { count: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> cp: ClearParams;
@group(0) @binding(1) var<storage, read_write> cell_head: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= cp.count) { return; }
  cell_head[gid.x] = 0xffffffffu;
}
`;

const RAY_BUNDLE_BIN_WGSL = /* wgsl */ `
struct Surfel {
  pos_oct: vec4<f32>,
  col_em: vec4<u32>,
}

struct BinParams {
  counts: vec4<u32>,     // surfel_count, probe_count, grid_res, mode (0=sun, 1=exchange)
  dir_u: vec4<f32>,      // tangent U axis
  dir_v: vec4<f32>,      // tangent V axis
  dir_w: vec4<f32>,      // ray direction D (depth axis)
  center_rad: vec4<f32>, // xyz = scene center, w = half_extent
  bmin: vec4<f32>,       // probe bounds min (xyz), gx
  bmax: vec4<f32>,       // probe bounds max (xyz), gy
  grid_z: vec4<f32>,     // gz, 0, 0, 0
}

@group(0) @binding(0) var<uniform> bp: BinParams;
@group(0) @binding(1) var<storage, read> surfels: array<Surfel>;
@group(0) @binding(2) var<storage, read_write> cell_head: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> node_next: array<u32>;
@group(0) @binding(4) var<storage, read_write> node_depth: array<f32>;

fn probe_pos(pidx: u32) -> vec3<f32> {
  let gx = u32(bp.bmin.w);
  let gy = u32(bp.bmax.w);
  let gz = u32(bp.grid_z.x);
  let ix = pidx % gx;
  let iy = (pidx / gx) % gy;
  let iz = pidx / (gx * gy);
  let f = vec3<f32>(
    f32(ix) / f32(max(gx - 1u, 1u)),
    f32(iy) / f32(max(gy - 1u, 1u)),
    f32(iz) / f32(max(gz - 1u, 1u)),
  );
  return mix(bp.bmin.xyz, bp.bmax.xyz, f);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n_surf = bp.counts.x;
  let n_prob = select(0u, bp.counts.y, bp.counts.w != 0u);
  let total = n_surf + n_prob;
  let idx = gid.x;
  if (idx >= total) { return; }

  var p: vec3<f32>;
  if (idx < n_surf) {
    p = surfels[idx].pos_oct.xyz;
  } else {
    p = probe_pos(idx - n_surf);
  }
  let rel = p - bp.center_rad.xyz;
  let r = max(bp.center_rad.w, 1e-3);
  let u = (dot(rel, bp.dir_u.xyz) / r) * 0.5 + 0.5;
  let v = (dot(rel, bp.dir_v.xyz) / r) * 0.5 + 0.5;
  let d = dot(rel, bp.dir_w.xyz);
  if (u < 0.0 || u >= 1.0 || v < 0.0 || v >= 1.0) {
    node_next[idx] = 0xffffffffu;
    return;
  }
  let gres = bp.counts.z;
  let cx = min(u32(floor(u * f32(gres))), gres - 1u);
  let cy = min(u32(floor(v * f32(gres))), gres - 1u);
  let cell = cy * gres + cx;
  node_depth[idx] = d;
  let prev = atomicExchange(&cell_head[cell], idx);
  node_next[idx] = prev;
}
`;

// Candidate B: Exact Sun-Direction Ray-Bundle Sort (frontmost sun-facing surfel lit; ZERO CSM2 cap!)
const RAY_BUNDLE_SUN_SORT_WGSL = /* wgsl */ `
${COMMON_GI_WGSL}

struct Surfel {
  pos_oct: vec4<f32>,
  col_em: vec4<u32>,
}

struct SunSortParams {
  counts: vec4<u32>,   // surfel_count, grid_res, pad, pad
  sun_dir: vec4<f32>,
  sun_color: vec4<f32>,
}

@group(0) @binding(0) var<uniform> sp: SunSortParams;
@group(0) @binding(1) var<storage, read> surfels: array<Surfel>;
@group(0) @binding(2) var<storage, read> cell_head: array<u32>;
@group(0) @binding(3) var<storage, read> node_next: array<u32>;
@group(0) @binding(4) var<storage, read> node_depth: array<f32>;
@group(0) @binding(5) var<storage, read_write> surfel_direct: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let gres = sp.counts.y;
  if (gid.x >= gres || gid.y >= gres) { return; }
  let cell = gid.y * gres + gid.x;
  var head = cell_head[cell];
  if (head == 0xffffffffu) { return; }

  // Find maximum depth (closest to sun along +sun_dir!)
  var max_d: f32 = -1e9;
  var cur = head;
  var iter: u32 = 0u;
  while (cur != 0xffffffffu && iter < 64u) {
    let d = node_depth[cur];
    if (d > max_d) { max_d = d; }
    cur = node_next[cur];
    iter += 1u;
  }

  // Light surfels within thin tolerance of frontmost blocker (zero CSM2 range cap!)
  let sun_dir = normalize(sp.sun_dir.xyz);
  cur = head;
  iter = 0u;
  while (cur != 0xffffffffu && iter < 64u) {
    let d = node_depth[cur];
    let s = surfels[cur];
    let em = unpack_rgb9e5(s.col_em.y);
    var lit = em;
    if (d >= max_d - 0.14) {
      let oct_u = bitcast<u32>(s.pos_oct.w);
      let ox = (f32(oct_u & 65535u) / 65535.0) * 2.0 - 1.0;
      let oy = (f32((oct_u >> 16u) & 65535u) / 65535.0) * 2.0 - 1.0;
      let n = oct_decode(vec2<f32>(ox, oy));
      let ndotl = max(dot(n, sun_dir), 0.0);
      let alb = vec3<f32>(
        f32(s.col_em.x & 255u),
        f32((s.col_em.x >> 8u) & 255u),
        f32((s.col_em.x >> 16u) & 255u),
      ) / 255.0;
      lit += (alb / PI) * sp.sun_color.rgb * ndotl;
    }
    surfel_direct[cur] = pack_rgb9e5(lit);
    cur = node_next[cur];
    iter += 1u;
  }
}
`;

// Candidate B: Per-Direction Ray-Bundle Depth Sort & Adjacent Pair Radiance Exchange
// Exchanges radiance between adjacent opposite-facing surfels AND inserts probes as
// two-sided receivers accumulating directional irradiance + radial distance moments!
const RAY_BUNDLE_EXCHANGE_WGSL = /* wgsl */ `
${COMMON_GI_WGSL}

struct Surfel {
  pos_oct: vec4<f32>,
  col_em: vec4<u32>,
}

struct ExchParams {
  counts: vec4<u32>,    // surfel_count, probe_count, grid_res, sample_n
  dir_w: vec4<f32>,     // xyz = ray direction D, w = alpha (1/N or EMA)
  sky_color: vec4<f32>, // rgb, max_dist
}

@group(0) @binding(0) var<uniform> ep: ExchParams;
@group(0) @binding(1) var<storage, read> surfels: array<Surfel>;
@group(0) @binding(2) var<storage, read> cell_head: array<u32>;
@group(0) @binding(3) var<storage, read> node_next: array<u32>;
@group(0) @binding(4) var<storage, read> node_depth: array<f32>;
@group(0) @binding(5) var<storage, read> surfel_direct: array<u32>;
@group(0) @binding(6) var<storage, read_write> surfel_irr: array<u32>;
@group(0) @binding(7) var<storage, read_write> probe_samples: array<vec4<f32>>; // 2 per probe: [0]=rad(+D)+dist, [1]=rad(-D)+dist

const MAX_CELL: u32 = 24u;

fn surfel_normal(s: Surfel) -> vec3<f32> {
  let oct_u = bitcast<u32>(s.pos_oct.w);
  let ox = (f32(oct_u & 65535u) / 65535.0) * 2.0 - 1.0;
  let oy = (f32((oct_u >> 16u) & 65535u) / 65535.0) * 2.0 - 1.0;
  return oct_decode(vec2<f32>(ox, oy));
}

fn surfel_albedo(s: Surfel) -> vec3<f32> {
  return vec3<f32>(
    f32(s.col_em.x & 255u),
    f32((s.col_em.x >> 8u) & 255u),
    f32((s.col_em.x >> 16u) & 255u),
  ) / 255.0;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let gres = ep.counts.z;
  if (gid.x >= gres || gid.y >= gres) { return; }
  let cell = gid.y * gres + gid.x;
  var cur = cell_head[cell];
  if (cur == 0xffffffffu) { return; }

  var ids: array<u32, 24>;
  var depths: array<f32, 24>;
  var n: u32 = 0u;
  while (cur != 0xffffffffu && n < MAX_CELL) {
    let d = node_depth[cur];
    // Insertion sort ascending by depth along D
    var j = n;
    while (j > 0u && depths[j - 1u] > d) {
      depths[j] = depths[j - 1u];
      ids[j] = ids[j - 1u];
      j -= 1u;
    }
    depths[j] = d;
    ids[j] = cur;
    n += 1u;
    cur = node_next[cur];
  }

  let n_surf = ep.counts.x;
  let dir = normalize(ep.dir_w.xyz);
  let alpha = clamp(ep.dir_w.w, 0.01, 1.0);
  let max_dist = ep.sky_color.w;

  // Sweep forward (receiving from -D neighbor) and backward (receiving from +D neighbor)
  // Maintain running last-seen opaque surfel in each direction so probes pass rays through!
  var rad_from_neg = ep.sky_color.rgb;
  var depth_neg = depths[0] - max_dist;
  var has_neg = false;
  for (var i: u32 = 0u; i < n; i = i + 1u) {
    let id = ids[i];
    if (id < n_surf) {
      let s = surfels[id];
      let sn = surfel_normal(s);
      let c_neg = max(dot(sn, -dir), 0.0);
      var s_irr = unpack_rgb9e5(surfel_irr[id]);
      if (c_neg > 0.05) {
        s_irr = mix(s_irr, rad_from_neg * c_neg * 2.0 * PI, alpha);
        surfel_irr[id] = pack_rgb9e5(s_irr);
      }
      // This surfel emits outward along +D if dot(sn, +D) > 0
      if (dot(sn, dir) > 0.05) {
        let alb = surfel_albedo(s);
        rad_from_neg = unpack_rgb9e5(surfel_direct[id]) + (alb / PI) * s_irr;
      } else {
        rad_from_neg = vec3<f32>(0.0);
      }
      depth_neg = depths[i];
      has_neg = true;
    } else {
      let pidx = id - n_surf;
      let dist_n = select(max_dist, clamp(depths[i] - depth_neg, 0.0, max_dist), has_neg);
      probe_samples[pidx * 2u + 1u] = vec4<f32>(rad_from_neg, dist_n);
    }
  }

  var rad_from_pos = ep.sky_color.rgb;
  var depth_pos = depths[n - 1u] + max_dist;
  var has_pos = false;
  var k: i32 = i32(n) - 1;
  while (k >= 0) {
    let u = u32(k);
    let id = ids[u];
    if (id < n_surf) {
      let s = surfels[id];
      let sn = surfel_normal(s);
      let c_pos = max(dot(sn, dir), 0.0);
      var s_irr = unpack_rgb9e5(surfel_irr[id]);
      if (c_pos > 0.05) {
        s_irr = mix(s_irr, rad_from_pos * c_pos * 2.0 * PI, alpha);
        surfel_irr[id] = pack_rgb9e5(s_irr);
      }
      if (dot(sn, -dir) > 0.05) {
        let alb = surfel_albedo(s);
        rad_from_pos = unpack_rgb9e5(surfel_direct[id]) + (alb / PI) * s_irr;
      } else {
        rad_from_pos = vec3<f32>(0.0);
      }
      depth_pos = depths[u];
      has_pos = true;
    } else {
      let pidx = id - n_surf;
      let dist_p = select(max_dist, clamp(depth_pos - depths[u], 0.0, max_dist), has_pos);
      probe_samples[pidx * 2u + 0u] = vec4<f32>(rad_from_pos, dist_p);
    }
    k -= 1;
  }
}
`;

// Candidate B: Accumulate directional probe samples (+D and -D) into 10x10 rgba16float irradiance atlas
const RAY_BUNDLE_PROBE_IRR_WGSL = /* wgsl */ `
${COMMON_GI_WGSL}

struct ProbeAccParams {
  atlas: vec4<u32>, // cols, rows, probe_count, reset (1 = clear/first)
  dir_a: vec4<f32>, // xyz = +D, w = alpha (1/N running mean)
}

@group(0) @binding(0) var<uniform> pa: ProbeAccParams;
@group(0) @binding(1) var<storage, read> probe_samples: array<vec4<f32>>;
@group(0) @binding(2) var prev_irr: texture_2d<f32>;
@group(0) @binding(3) var dst_irr: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<storage, read_write> probe_energy: array<vec4<f32>>;

@compute @workgroup_size(100, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let pidx = wid.x;
  if (pidx >= pa.atlas.z) { return; }
  let tx = lid.x % 10u;
  let ty = lid.x / 10u;
  var ix = i32(tx) - 1;
  var iy = i32(ty) - 1;
  if (ix < 0) { ix = 0; iy = 7 - clamp(iy, 0, 7); }
  else if (ix > 7) { ix = 7; iy = 7 - clamp(iy, 0, 7); }
  if (iy < 0) { iy = 0; ix = 7 - clamp(ix, 0, 7); }
  else if (iy > 7) { iy = 7; ix = 7 - clamp(ix, 0, 7); }

  let oct_p = ((vec2<f32>(f32(ix), f32(iy)) + vec2<f32>(0.5)) / 8.0) * 2.0 - vec2<f32>(1.0);
  let tex_n = oct_decode(oct_p);
  let dir = normalize(pa.dir_a.xyz);
  let s_pos = probe_samples[pidx * 2u + 0u];
  let s_neg = probe_samples[pidx * 2u + 1u];
  let c_pos = max(dot(tex_n, dir), 0.0);
  let c_neg = max(dot(tex_n, -dir), 0.0);
  // Antithetic pair estimator over hemisphere: E(n) = 2*pi * (L(+D)*max(n.D,0) + L(-D)*max(-n.D,0))
  let est = (s_pos.rgb * c_pos + s_neg.rgb * c_neg) * (2.0 * PI);

  let col = pidx % pa.atlas.x;
  let row = pidx / pa.atlas.x;
  let dst_c = vec2<i32>(i32(col * 10u + tx), i32(row * 10u + ty));
  let old = select(max(textureLoad(prev_irr, dst_c, 0).rgb, vec3<f32>(0.0)), vec3<f32>(0.0), pa.atlas.w != 0u);
  let alpha = clamp(pa.dir_a.w, 0.01, 1.0);
  let next = mix(old, est, alpha);
  textureStore(dst_irr, dst_c, vec4<f32>(clamp(next, vec3<f32>(0.0), vec3<f32>(64.0)), 1.0));
  if (tx == 4u && ty == 4u) {
    probe_energy[pidx] = vec4<f32>(next, length(next - old));
  }
}
`;

// Candidate B: Core-WebGPU Fragment Pass updating rg16float Chebyshev visibility from directional samples
const RAY_BUNDLE_VIS_FRAG_WGSL = /* wgsl */ `
${COMMON_GI_WGSL}

struct VisAccParams {
  atlas: vec4<u32>, // cols, rows, probe_count, reset
  dir_a: vec4<f32>, // xyz = +D, w = alpha
}

@group(0) @binding(0) var<uniform> va: VisAccParams;
@group(0) @binding(1) var<storage, read> probe_samples: array<vec4<f32>>;
@group(0) @binding(2) var prev_vis: texture_2d<f32>;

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
  let pidx = row * va.atlas.x + col;
  let coord = vec2<i32>(i32(px), i32(py));
  let old = select(textureLoad(prev_vis, coord, 0).rg, vec2<f32>(4.0, 16.0), va.atlas.w != 0u);
  if (pidx >= va.atlas.z) { return vec4<f32>(old, 0.0, 1.0); }

  let lx = i32(px % 18u) - 1;
  let ly = i32(py % 18u) - 1;
  var ix = lx;
  var iy = ly;
  if (ix < 0) { ix = 0; iy = 15 - clamp(iy, 0, 15); }
  else if (ix > 15) { ix = 15; iy = 15 - clamp(iy, 0, 15); }
  if (iy < 0) { iy = 0; ix = 15 - clamp(ix, 0, 15); }
  else if (iy > 15) { iy = 15; ix = 15 - clamp(ix, 0, 15); }

  let oct_p = ((vec2<f32>(f32(ix), f32(iy)) + vec2<f32>(0.5)) / 16.0) * 2.0 - vec2<f32>(1.0);
  let tex_dir = oct_decode(oct_p);
  let dir = normalize(va.dir_a.xyz);
  let w_pos = pow(max(dot(tex_dir, dir), 0.0), 16.0);
  let w_neg = pow(max(dot(tex_dir, -dir), 0.0), 16.0);
  var mom = old;
  let a = clamp(va.dir_a.w, 0.02, 1.0);
  if (w_pos > 0.15) {
    let d = probe_samples[pidx * 2u + 0u].w;
    mom = mix(mom, vec2<f32>(d, d * d), clamp(a * w_pos * 4.0, 0.0, 0.5));
  }
  if (w_neg > 0.15) {
    let d = probe_samples[pidx * 2u + 1u].w;
    mom = mix(mom, vec2<f32>(d, d * d), clamp(a * w_neg * 4.0, 0.0, 0.5));
  }
  return vec4<f32>(mom, 0.0, 1.0);
}
`;

// ---------------------------------------------------------------------------
// Helper: Build CSM2 Orthographic Shadow View-Projection covering scene bounds
// ---------------------------------------------------------------------------
function buildSunShadowVp(scene, sunDir) {
  const bmin = scene.surfelBoundsMin;
  const bmax = scene.surfelBoundsMax;
  const cx = 0.5 * (bmin[0] + bmax[0]);
  const cy = 0.5 * (bmin[1] + bmax[1]);
  const cz = 0.5 * (bmin[2] + bmax[2]);
  const r = 0.5 * Math.hypot(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]) + 1.0;
  const eye = [cx + sunDir[0] * r * 1.4, cy + sunDir[1] * r * 1.4, cz + sunDir[2] * r * 1.4];
  const up = Math.abs(sunDir[1]) > 0.95 ? [0, 0, 1] : [0, 1, 0];
  const view = mat4LookAt(eye, [cx, cy, cz], up);
  const proj = mat4OrthoWebGPU(-r, r, -r, r, 0.1, r * 3.0);
  return mat4Mul(proj, view);
}

// ---------------------------------------------------------------------------
// Helper: Readback u32 RGBA8 storage buffer -> Uint8Array
// ---------------------------------------------------------------------------
async function readRgba8Storage(device, buf, width, height) {
  const byteLen = width * height * 4;
  const read = device.createBuffer({ size: byteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, read, 0, byteLen);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const out = new Uint8Array(read.getMappedRange()).slice();
  read.unmap();
  read.destroy();
  return out;
}

async function readProbeEnergyStats(device, buf, probeCount) {
  const byteLen = probeCount * 16;
  const read = device.createBuffer({ size: byteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, read, 0, byteLen);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const f = new Float32Array(read.getMappedRange());
  let sumLuma = 0;
  let maxDelta = 0;
  let active = 0;
  for (let i = 0; i < probeCount; i++) {
    const r = f[i * 4], g = f[i * 4 + 1], b = f[i * 4 + 2], d = f[i * 4 + 3];
    if (Number.isFinite(r + g + b)) {
      sumLuma += 0.2126 * r + 0.7152 * g + 0.0722 * b;
      if (d > maxDelta) maxDelta = d;
      active++;
    }
  }
  read.unmap();
  read.destroy();
  return { meanLuma: active > 0 ? sumLuma / active : 0, maxDelta };
}

function computeConvergenceFrame90(history) {
  if (history.length < 2) return { frames90: 0, sec60Hz: 0 };
  const e0 = history[0].meanLuma;
  const eFinal = history[history.length - 1].meanLuma;
  const span = Math.abs(eFinal - e0);
  if (span < 1e-4) return { frames90: history[0].frame, sec60Hz: +(history[0].frame / 60).toFixed(3) };
  const tol = 0.10 * span;
  // Last frame that violates 10% error -> next frame is guaranteed 90%-converged!
  let lastBad = -1;
  for (let i = 0; i < history.length; i++) {
    if (Math.abs(history[i].meanLuma - eFinal) > tol) lastBad = i;
  }
  const idx = Math.min(history.length - 1, lastBad + 1);
  const f90 = history[idx].frame;
  return { frames90: f90, sec60Hz: +(f90 / 60).toFixed(3) };
}

// ---------------------------------------------------------------------------
// Shared Scene GPU Assets (Vertex Buffer, Atlas Texture, Shadow Map, G-Buffer)
// ---------------------------------------------------------------------------
export async function createSharedSceneGpu(device, scene, refScene) {
  const atlasTex = device.createTexture({
    size: [ATLAS_SIZE, ATLAS_SIZE, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture: atlasTex },
    buildProceduralUvAtlasRgba8(ATLAS_SIZE),
    { bytesPerRow: ATLAS_SIZE * 4, rowsPerImage: ATLAS_SIZE },
    [ATLAS_SIZE, ATLAS_SIZE, 1],
  );
  const atlasView = atlasTex.createView();
  const linearSampler = device.createSampler({
    magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
  });
  const shadowCmp = device.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' });

  const vbuf = device.createBuffer({
    size: scene.mesh.vertices.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(vbuf, 0, scene.mesh.vertices);

  const refVbuf = device.createBuffer({
    size: refScene.mesh.vertices.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(refVbuf, 0, refScene.mesh.vertices);

  // Shared 1024x1024 CSM2 directional shadow map (already rendered by F3D-VQ2.6 -> 0 MB extra GI shadow!)
  const shadowTex = device.createTexture({
    size: [1024, 1024, 1],
    format: 'depth32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const shadowView = shadowTex.createView();
  const shadowMatBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  // Main camera G-buffer (160x120)
  const mkGbuf = (fmt) => device.createTexture({
    size: [EVAL_WIDTH, EVAL_HEIGHT, 1],
    format: fmt,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const gPos = mkGbuf('rgba16float');
  const gNorm = mkGbuf('rgba16float');
  const gAlb = mkGbuf('rgba8unorm');
  const gEm = mkGbuf('rgba16float');
  const gDepth = device.createTexture({
    size: [EVAL_WIDTH, EVAL_HEIGHT, 1],
    format: 'depth24plus',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const camMatBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(camMatBuf, 0, mat4Mul(scene.projMatrix, scene.viewMatrix));

  const [shadowPipe, gbufPipe, evalPipe, ptPipe] = await Promise.all([
    device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module: device.createShaderModule({ code: SHADOW_MAP_WGSL }),
        entryPoint: 'vs_main',
        buffers: [{ arrayStride: 64, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    }),
    device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module: device.createShaderModule({ code: MAIN_GBUFFER_WGSL }),
        entryPoint: 'vs_main',
        buffers: [VERTEX_BUFFER_LAYOUT],
      },
      fragment: {
        module: device.createShaderModule({ code: MAIN_GBUFFER_WGSL }),
        entryPoint: 'fs_main',
        targets: [
          { format: 'rgba16float' },
          { format: 'rgba16float' },
          { format: 'rgba8unorm' },
          { format: 'rgba16float' },
        ],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    }),
    device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: EVAL_SHADE_WGSL }), entryPoint: 'main' },
    }),
    device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: PATH_TRACER_REF_WGSL }), entryPoint: 'main' },
    }),
  ]);

  // Render main G-buffer once
  {
    const bg = device.createBindGroup({
      layout: gbufPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: camMatBuf } },
        { binding: 1, resource: atlasView },
        { binding: 2, resource: linearSampler },
      ],
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [
        { view: gPos.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        { view: gNorm.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 1, b: 0, a: 0 } },
        { view: gAlb.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        { view: gEm.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
      ],
      depthStencilAttachment: { view: gDepth.createView(), depthLoadOp: 'clear', depthStoreOp: 'discard', depthClearValue: 1.0 },
    });
    pass.setPipeline(gbufPipe);
    pass.setBindGroup(0, bg);
    pass.setVertexBuffer(0, vbuf);
    pass.draw(scene.mesh.vertexCount);
    pass.end();
    device.queue.submit([enc.finish()]);
  }

  const shadowBg = device.createBindGroup({
    layout: shadowPipe.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: shadowMatBuf } }],
  });

  function renderShadowMap(sunDir) {
    const vp = buildSunShadowVp(scene, sunDir);
    device.queue.writeBuffer(shadowMatBuf, 0, vp);
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: { view: shadowView, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1.0 },
    });
    pass.setPipeline(shadowPipe);
    pass.setBindGroup(0, shadowBg);
    pass.setVertexBuffer(0, vbuf);
    pass.draw(scene.mesh.vertexCount);
    pass.end();
    device.queue.submit([enc.finish()]);
    return vp;
  }

  const evalUniBuf = device.createBuffer({ size: 224, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const evalOutBuf = device.createBuffer({
    size: EVAL_WIDTH * EVAL_HEIGHT * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });

  const gPosView = gPos.createView();
  const gNormView = gNorm.createView();
  const gAlbView = gAlb.createView();
  const gEmView = gEm.createView();

  async function evaluateShade({
    grid, cols, rows, irrView, visView, offsetsBuf, shadowVp, sunDir, useGI = true, useChebyshev = true, timer = null,
  }) {
    const buf = new ArrayBuffer(224);
    const u32 = new Uint32Array(buf);
    const f32 = new Float32Array(buf);
    u32[0] = EVAL_WIDTH; u32[1] = EVAL_HEIGHT; u32[2] = grid[0]; u32[3] = grid[1];
    u32[4] = grid[2]; u32[5] = cols; u32[6] = rows; u32[7] = (useGI ? 1 : 0) | (useChebyshev ? 2 : 0);
    const span = [
      (scene.probeBoundsMax[0] - scene.probeBoundsMin[0]) / Math.max(1, grid[0] - 1),
      (scene.probeBoundsMax[1] - scene.probeBoundsMin[1]) / Math.max(1, grid[1] - 1),
      (scene.probeBoundsMax[2] - scene.probeBoundsMin[2]) / Math.max(1, grid[2] - 1),
    ];
    const minCell = Math.min(span[0], span[1], span[2]);
    f32.set([...scene.probeBoundsMin, minCell * 0.14], 8);
    f32.set([...scene.probeBoundsMax, minCell * 0.08], 12);
    f32.set([...scene.eye, 0], 16);
    f32.set([...sunDir, 0], 20);
    f32.set([...scene.sunColor, 0], 24);
    f32.set([...scene.skyColor, 0], 28);
    f32.set(shadowVp, 32);
    device.queue.writeBuffer(evalUniBuf, 0, buf);

    const bg = device.createBindGroup({
      layout: evalPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: evalUniBuf } },
        { binding: 1, resource: gPosView },
        { binding: 2, resource: gNormView },
        { binding: 3, resource: gAlbView },
        { binding: 4, resource: gEmView },
        { binding: 5, resource: shadowView },
        { binding: 6, resource: shadowCmp },
        { binding: 7, resource: irrView },
        { binding: 8, resource: visView },
        { binding: 9, resource: linearSampler },
        { binding: 10, resource: { buffer: offsetsBuf } },
        { binding: 11, resource: { buffer: evalOutBuf } },
      ],
    });
    const wgX = Math.ceil(EVAL_WIDTH / 8);
    const wgY = Math.ceil(EVAL_HEIGHT / 8);
    let timing = null;
    if (timer) {
      timing = await timer.timeBatched(20, (enc, nextTs) => {
        const ts = nextTs();
        const p = enc.beginComputePass(ts ? { timestampWrites: ts } : {});
        p.setPipeline(evalPipe);
        p.setBindGroup(0, bg);
        p.dispatchWorkgroups(wgX, wgY, 1);
        p.end();
      });
    } else {
      const enc = device.createCommandEncoder();
      const p = enc.beginComputePass();
      p.setPipeline(evalPipe);
      p.setBindGroup(0, bg);
      p.dispatchWorkgroups(wgX, wgY, 1);
      p.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    const rgba8 = await readRgba8Storage(device, evalOutBuf, EVAL_WIDTH, EVAL_HEIGHT);
    return { rgba8, timing };
  }

  // Independent 128-spp 4-bounce GPU Path-Traced Ground-Truth Reference
  async function renderPathTracedReference(sunDir, totalSpp = 128) {
    const ptUniBuf = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const ptAccumBuf = device.createBuffer({ size: EVAL_WIDTH * EVAL_HEIGHT * 16, usage: GPUBufferUsage.STORAGE });
    const ptOutBuf = device.createBuffer({
      size: EVAL_WIDTH * EVAL_HEIGHT * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const bg = device.createBindGroup({
      layout: ptPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: ptUniBuf } },
        { binding: 1, resource: { buffer: refVbuf } },
        { binding: 2, resource: atlasView },
        { binding: 3, resource: linearSampler },
        { binding: 4, resource: { buffer: ptAccumBuf } },
        { binding: 5, resource: { buffer: ptOutBuf } },
      ],
    });
    const fwd = normalize3(sub3(scene.target, scene.eye));
    const right = normalize3(cross3(fwd, [0, 1, 0]));
    const up = cross3(right, fwd);
    const tanHalfY = Math.tan((scene.fovY * Math.PI) / 360);
    const batchSpp = 32;
    const batches = Math.ceil(totalSpp / batchSpp);
    const wgX = Math.ceil(EVAL_WIDTH / 8);
    const wgY = Math.ceil(EVAL_HEIGHT / 8);
    for (let b = 0; b < batches; b++) {
      const ab = new ArrayBuffer(144);
      const u32 = new Uint32Array(ab);
      const f32 = new Float32Array(ab);
      u32[0] = EVAL_WIDTH; u32[1] = EVAL_HEIGHT; u32[2] = refScene.mesh.triangleCount;
      u32[3] = Math.min(batchSpp, totalSpp - b * batchSpp);
      u32[4] = 4; // 4 indirect bounces
      u32[5] = b * batchSpp;
      u32[6] = 0; u32[7] = 0;
      f32.set([...scene.eye, 0], 8);
      f32.set([...right, 0], 12);
      f32.set([...up, 0], 16);
      f32.set([...fwd, tanHalfY], 20);
      f32.set([...sunDir, EVAL_WIDTH / EVAL_HEIGHT], 24);
      f32.set([...scene.sunColor, 0], 28);
      f32.set([...scene.skyColor, 0], 32);
      device.queue.writeBuffer(ptUniBuf, 0, ab);
      const enc = device.createCommandEncoder();
      const p = enc.beginComputePass();
      p.setPipeline(ptPipe);
      p.setBindGroup(0, bg);
      p.dispatchWorkgroups(wgX, wgY, 1);
      p.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    const rgba8 = await readRgba8Storage(device, ptOutBuf, EVAL_WIDTH, EVAL_HEIGHT);
    ptUniBuf.destroy();
    ptAccumBuf.destroy();
    ptOutBuf.destroy();
    return rgba8;
  }

  return {
    vbuf, atlasView, linearSampler, shadowView, shadowCmp,
    renderShadowMap, evaluateShade, renderPathTracedReference,
    dispose() {
      atlasTex.destroy(); vbuf.destroy(); refVbuf.destroy();
      shadowTex.destroy(); shadowMatBuf.destroy();
      gPos.destroy(); gNorm.destroy(); gAlb.destroy(); gEm.destroy(); gDepth.destroy();
      camMatBuf.destroy(); evalUniBuf.destroy(); evalOutBuf.destroy();
    },
  };
}

// ---------------------------------------------------------------------------
// Candidate A: Hardware-Rasterized Relightable Mini-Cube G-Buffer Probes
// ---------------------------------------------------------------------------
export async function runCandidateAMiniCube(device, scene, shared, timer, { tier = 'desktop' } = {}) {
  const alloc = createTrackedAllocator(device);
  const grid = tier === 'mobile' ? [8, 4, 8] : [8, 8, 8];
  const probeCount = grid[0] * grid[1] * grid[2]; // 256 mobile / 512 desktop
  const cols = tier === 'mobile' ? 16 : 32;
  const rows = probeCount / cols; // 16
  const batchProbes = tier === 'mobile' ? 128 : 128; // 196.6 KB L2 sequential sweep
  const maxDist = Math.hypot(
    scene.surfelBoundsMax[0] - scene.surfelBoundsMin[0],
    scene.surfelBoundsMax[1] - scene.surfelBoundsMin[1],
    scene.surfelBoundsMax[2] - scene.surfelBoundsMin[2],
  );

  // Persistent GI resources (tracked exact bytes!)
  const rayBuf = alloc.createBuffer({
    size: probeCount * 128 * 12,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const offsetsBuf = alloc.createBuffer({
    size: probeCount * 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const energyBuf = alloc.createBuffer({
    size: probeCount * 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const irrTex = [0, 1].map(() => alloc.createTexture({
    size: [cols * 10, rows * 10, 1],
    format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
  }));
  // Core WebGPU 1.0 rg16float Chebyshev visibility (RENDER_ATTACHMENT, ZERO storage writes!)
  const visTex = alloc.createTexture({
    size: [cols * 18, rows * 18, 1],
    format: 'rg16float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const irrViews = irrTex.map((t) => t.createView());
  const visView = visTex.createView();

  // Transient 96x64 mini-cube capture scratch (4 probes x 6 faces x 16x16 = ~147 KB!)
  const scratchAlb = alloc.createTexture({
    size: [96, 64, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const scratchNd = alloc.createTexture({
    size: [96, 64, 1], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const scratchEm = alloc.createTexture({
    size: [96, 64, 1], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const scratchDepth = alloc.createTexture({
    size: [96, 64, 1], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });

  // Dynamic uniform buffer for 4 probes x 6 faces = 24 faces per batch (256 B stride)
  const faceUniBuf = alloc.createBuffer({ size: 24 * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const compactUniBuf = alloc.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const relocUniBuf = alloc.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const visUniBuf = alloc.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const relightUniBuf = alloc.createBuffer({ size: 176, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  const captureBindLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 80 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ],
  });
  const capturePipeLayout = device.createPipelineLayout({ bindGroupLayouts: [captureBindLayout] });

  const [capPipe, compactPipe, relocPipe, visPipe, relightPipe, copyIrrPipe] = await Promise.all([
    device.createRenderPipelineAsync({
      layout: capturePipeLayout,
      vertex: { module: device.createShaderModule({ code: MINICUBE_CAPTURE_WGSL }), entryPoint: 'vs_main', buffers: [VERTEX_BUFFER_LAYOUT] },
      fragment: {
        module: device.createShaderModule({ code: MINICUBE_CAPTURE_WGSL }),
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba8unorm' }, { format: 'rgba16float' }, { format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: MINICUBE_COMPACT_WGSL }), entryPoint: 'main' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: PROBE_RELOCATE_WGSL }), entryPoint: 'main' } }),
    device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: device.createShaderModule({ code: CHEBYSHEV_VIS_FRAG_WGSL }), entryPoint: 'vs_main' },
      fragment: { module: device.createShaderModule({ code: CHEBYSHEV_VIS_FRAG_WGSL }), entryPoint: 'fs_main', targets: [{ format: 'rg16float' }] },
      primitive: { topology: 'triangle-list' },
    }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: MINICUBE_RELIGHT_WGSL }), entryPoint: 'main' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: COPY_IRR_WGSL }), entryPoint: 'main' } }),
  ]);

  const capBg = device.createBindGroup({
    layout: captureBindLayout,
    entries: [
      { binding: 0, resource: { buffer: faceUniBuf, size: 80 } },
      { binding: 1, resource: shared.atlasView },
      { binding: 2, resource: shared.linearSampler },
    ],
  });

  // Pre-record 24 GPURenderBundles (one per face slot in the 4-probe 96x64 batch!)
  const faceBundles = [];
  for (let slot = 0; slot < 4; slot++) {
    for (let f = 0; f < 6; f++) {
      const fIdx = slot * 6 + f;
      const bEnc = device.createRenderBundleEncoder({
        colorFormats: ['rgba8unorm', 'rgba16float', 'rgba16float'],
        depthStencilFormat: 'depth24plus',
      });
      bEnc.setPipeline(capPipe);
      bEnc.setBindGroup(0, capBg, [fIdx * 256]);
      bEnc.setVertexBuffer(0, shared.vbuf);
      bEnc.draw(scene.mesh.vertexCount);
      faceBundles.push(bEnc.finish());
    }
  }

  const compactBg = device.createBindGroup({
    layout: compactPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: compactUniBuf } },
      { binding: 1, resource: scratchAlb.createView() },
      { binding: 2, resource: scratchNd.createView() },
      { binding: 3, resource: scratchEm.createView() },
      { binding: 4, resource: { buffer: rayBuf } },
    ],
  });
  const relocBg = device.createBindGroup({
    layout: relocPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: relocUniBuf } },
      { binding: 1, resource: { buffer: rayBuf } },
      { binding: 2, resource: { buffer: offsetsBuf } },
    ],
  });
  const visBg = device.createBindGroup({
    layout: visPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: visUniBuf } },
      { binding: 1, resource: { buffer: rayBuf } },
    ],
  });

  const faceProj = mat4PerspectiveWebGPU(90, 1.0, 0.04, maxDist);
  const FACE_DIRS = [
    [[1, 0, 0], [0, 1, 0]],
    [[-1, 0, 0], [0, 1, 0]],
    [[0, 1, 0], [0, 0, 1]],
    [[0, -1, 0], [0, 0, -1]],
    [[0, 0, 1], [0, 1, 0]],
    [[0, 0, -1], [0, 1, 0]],
  ];

  function probeBasePos(pidx) {
    const ix = pidx % grid[0];
    const iy = Math.floor(pidx / grid[0]) % grid[1];
    const iz = Math.floor(pidx / (grid[0] * grid[1]));
    return [
      scene.probeBoundsMin[0] + (scene.probeBoundsMax[0] - scene.probeBoundsMin[0]) * (ix / (grid[0] - 1)),
      scene.probeBoundsMin[1] + (scene.probeBoundsMax[1] - scene.probeBoundsMin[1]) * (iy / (grid[1] - 1)),
      scene.probeBoundsMin[2] + (scene.probeBoundsMax[2] - scene.probeBoundsMin[2]) * (iz / (grid[2] - 1)),
    ];
  }

  const scratchAlbView = scratchAlb.createView();
  const scratchNdView = scratchNd.createView();
  const scratchEmView = scratchEm.createView();
  const scratchDepthView = scratchDepth.createView();

  // Stage A: Cold Mini-Cube Capture of ALL probes (batched 4 probes per 96x64 render pass)
  // + virtual backface relocation + Core-WebGPU fragment Chebyshev visibility update!
  const faceUpload = new Float32Array(24 * 64);
  const tCap0 = performance.now();
  for (let pStart = 0; pStart < probeCount; pStart += 4) {
    const count = Math.min(4, probeCount - pStart);
    for (let slot = 0; slot < count; slot++) {
      const p = probeBasePos(pStart + slot);
      for (let f = 0; f < 6; f++) {
        const [d, u] = FACE_DIRS[f];
        const vMat = mat4LookAt(p, [p[0] + d[0], p[1] + d[1], p[2] + d[2]], u);
        const vp = mat4Mul(faceProj, vMat);
        const base = (slot * 6 + f) * 64;
        faceUpload.set(vp, base);
        faceUpload.set([p[0], p[1], p[2], 0], base + 16);
      }
    }
    device.queue.writeBuffer(faceUniBuf, 0, faceUpload);
    const cAb = new ArrayBuffer(32);
    const cU = new Uint32Array(cAb);
    const cF = new Float32Array(cAb);
    for (let s = 0; s < 4; s++) cU[s] = Math.min(pStart + s, probeCount - 1);
    cU[4] = count; cF[5] = maxDist;
    device.queue.writeBuffer(compactUniBuf, 0, cAb);

    const enc = device.createCommandEncoder();
    const rp = enc.beginRenderPass({
      colorAttachments: [
        { view: scratchAlbView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        { view: scratchNdView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: maxDist, a: 0 } },
        { view: scratchEmView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
      ],
      depthStencilAttachment: { view: scratchDepthView, depthLoadOp: 'clear', depthStoreOp: 'discard', depthClearValue: 1.0 },
    });
    for (let slot = 0; slot < count; slot++) {
      for (let f = 0; f < 6; f++) {
        rp.setViewport(f * 16, slot * 16, 16, 16, 0, 1);
        rp.setScissorRect(f * 16, slot * 16, 16, 16);
        rp.executeBundles([faceBundles[slot * 6 + f]]);
      }
    }
    rp.end();

    const cp = enc.beginComputePass();
    cp.setPipeline(compactPipe);
    cp.setBindGroup(0, compactBg);
    cp.dispatchWorkgroups(count, 1, 1);
    cp.end();
    device.queue.submit([enc.finish()]);
    // Pace WebKit Metal command buffer ring every 32 probes during bulk cold capture
    if ((pStart + 4) % 32 === 0) await device.queue.onSubmittedWorkDone();
  }

  // Relocation + Core-WebGPU fragment Chebyshev visibility bake
  {
    const rAb = new ArrayBuffer(32);
    new Uint32Array(rAb).set([probeCount, 0, 0, 0], 0);
    new Float32Array(rAb).set([
      (scene.probeBoundsMax[0] - scene.probeBoundsMin[0]) / (grid[0] - 1),
      (scene.probeBoundsMax[1] - scene.probeBoundsMin[1]) / (grid[1] - 1),
      (scene.probeBoundsMax[2] - scene.probeBoundsMin[2]) / (grid[2] - 1),
      0,
    ], 4);
    device.queue.writeBuffer(relocUniBuf, 0, rAb);

    const vAb = new ArrayBuffer(32);
    new Uint32Array(vAb).set([cols, rows, probeCount, 0], 0);
    new Float32Array(vAb).set([maxDist, 0, 0, 0], 4);
    device.queue.writeBuffer(visUniBuf, 0, vAb);

    const enc = device.createCommandEncoder();
    const p1 = enc.beginComputePass();
    p1.setPipeline(relocPipe);
    p1.setBindGroup(0, relocBg);
    p1.dispatchWorkgroups(Math.ceil(probeCount / 64), 1, 1);
    p1.end();

    const p2 = enc.beginRenderPass({
      colorAttachments: [{ view: visView, loadOp: 'clear', storeOp: 'store', clearValue: { r: maxDist, g: maxDist * maxDist, b: 0, a: 1 } }],
    });
    p2.setPipeline(visPipe);
    p2.setBindGroup(0, visBg);
    p2.draw(3);
    p2.end();
    device.queue.submit([enc.finish()]);
  }
  await device.queue.onSubmittedWorkDone();
  const coldCaptureMs = +(performance.now() - tCap0).toFixed(3);
  const peakBytes = alloc.peakBytes;

  // Release transient capture scratch (aliased / freed after capture!)
  alloc.destroyTexture(scratchAlb);
  alloc.destroyTexture(scratchNd);
  alloc.destroyTexture(scratchEm);
  alloc.destroyTexture(scratchDepth);
  alloc.destroyBuffer(faceUniBuf);
  alloc.destroyBuffer(compactUniBuf);
  alloc.destroyBuffer(relocUniBuf);
  alloc.destroyBuffer(visUniBuf);
  const steadyBytes = alloc.currentBytes;

  // Stage B: Flat Cache-Resident Infinite-Bounce Relighting (128 probes/frame -> 4-frame sweep desktop / 2-frame mobile)
  const relightBgs = [0, 1].map((ping) => device.createBindGroup({
    layout: relightPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: relightUniBuf } },
      { binding: 1, resource: { buffer: rayBuf } },
      { binding: 2, resource: { buffer: offsetsBuf } },
      { binding: 3, resource: shared.shadowView },
      { binding: 4, resource: shared.shadowCmp },
      { binding: 5, resource: irrViews[ping] },
      { binding: 6, resource: visView },
      { binding: 7, resource: shared.linearSampler },
      { binding: 8, resource: irrViews[ping ^ 1] },
      { binding: 9, resource: { buffer: energyBuf } },
    ],
  }));
  const copyBgs = [0, 1].map((ping) => device.createBindGroup({
    layout: copyIrrPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: irrViews[ping] },
      { binding: 1, resource: irrViews[ping ^ 1] },
    ],
  }));

  let ping = 0;
  let cursor = 0;
  const writeRelightUni = (sunDir, shadowVp, startProbe, hyst) => {
    const ab = new ArrayBuffer(176);
    const u32 = new Uint32Array(ab);
    const f32 = new Float32Array(ab);
    u32.set([grid[0], grid[1], grid[2], cols, rows, startProbe, batchProbes, probeCount], 0);
    f32.set([...scene.probeBoundsMin, hyst], 8);
    f32.set([...scene.probeBoundsMax, maxDist], 12);
    f32.set([...sunDir, 1.0], 16);
    f32.set([...scene.sunColor, 0], 20);
    f32.set([...scene.skyColor, 0], 24);
    f32.set(shadowVp, 28);
    device.queue.writeBuffer(relightUniBuf, 0, ab);
  };

  const stepRelight = (sunDir, shadowVp, hyst) => {
    writeRelightUni(sunDir, shadowVp, cursor, hyst);
    const enc = device.createCommandEncoder();
    // Copy unchanged probes first so ping-pong stays 100% coherent
    const cp = enc.beginComputePass();
    cp.setPipeline(copyIrrPipe);
    cp.setBindGroup(0, copyBgs[ping]);
    cp.dispatchWorkgroups(Math.ceil((cols * 10) / 8), Math.ceil((rows * 10) / 8), 1);
    cp.end();

    const rp = enc.beginComputePass();
    rp.setPipeline(relightPipe);
    rp.setBindGroup(0, relightBgs[ping]);
    rp.dispatchWorkgroups(batchProbes, 1, 1);
    rp.end();
    device.queue.submit([enc.finish()]);
    ping ^= 1;
    cursor = (cursor + batchProbes) % probeCount;
  };

  // Cold-start Jacobi burst (h = 0.0 -> zero Monte Carlo direction noise!)
  const shadowVp = shared.renderShadowMap(scene.sunDir);
  const coldHistory = [{ frame: 0, meanLuma: 0, maxDelta: 1 }];
  let freezeFrame = null;
  for (let f = 1; f <= 64; f++) {
    stepRelight(scene.sunDir, shadowVp, 0.0);
    if (f % 4 === 0 || f <= 8) {
      await device.queue.onSubmittedWorkDone();
      const st = await readProbeEnergyStats(device, energyBuf, probeCount);
      coldHistory.push({ frame: f, ...st });
      if (freezeFrame === null && f >= 8 && st.maxDelta < 1e-3) freezeFrame = f;
    }
  }
  const coldConv = computeConvergenceFrame90(coldHistory);

  // Measure batched steady-state relight GPU time (FULL frame: copyIrr + 128-probe relight!)
  writeRelightUni(scene.sunDir, shadowVp, 0, 0.5);
  const relightTiming = await timer.timeBatched(16, (enc, nextTs) => {
    const ts0 = nextTs();
    const cp = enc.beginComputePass(ts0 ? { timestampWrites: ts0 } : {});
    cp.setPipeline(copyIrrPipe);
    cp.setBindGroup(0, copyBgs[ping]);
    cp.dispatchWorkgroups(Math.ceil((cols * 10) / 8), Math.ceil((rows * 10) / 8), 1);
    cp.end();

    const ts1 = nextTs();
    const rp = enc.beginComputePass(ts1 ? { timestampWrites: ts1 } : {});
    rp.setPipeline(relightPipe);
    rp.setBindGroup(0, relightBgs[ping]);
    rp.dispatchWorkgroups(batchProbes, 1, 1);
    rp.end();
  });

  // Render converged evaluation image + frozen steady-state sampling timing
  const evalRes = await shared.evaluateShade({
    grid, cols, rows, irrView: irrViews[ping], visView, offsetsBuf, shadowVp, sunDir: scene.sunDir, useGI: true, useChebyshev: true, timer,
  });

  // Live sun-rotation convergence measurement (h = 0.5 smooth tracking!)
  const shadowVpRot = shared.renderShadowMap(scene.sunDirRotated);
  const rotStart = await readProbeEnergyStats(device, energyBuf, probeCount);
  const rotHistory = [{ frame: 0, ...rotStart }];
  for (let f = 1; f <= 80; f++) {
    stepRelight(scene.sunDirRotated, shadowVpRot, 0.5);
    if (f % 4 === 0) {
      await device.queue.onSubmittedWorkDone();
      const st = await readProbeEnergyStats(device, energyBuf, probeCount);
      rotHistory.push({ frame: f, ...st });
    }
  }
  const sunRotateConv = computeConvergenceFrame90(rotHistory);

  alloc.disposeAll();
  return {
    candidate: 'A_minicube_probes',
    tier,
    probeCount,
    coreWebGpu100Percent: true,
    usesFragmentStorageAtomics: false,
    coldCaptureMs,
    amortizedPerProbeCaptureMs: +(coldCaptureMs / probeCount).toFixed(4),
    peakVramMb: +(peakBytes / (1024 * 1024)).toFixed(3),
    steadyVramMb: +(steadyBytes / (1024 * 1024)).toFixed(3),
    steadyRelightMs: relightTiming.bestMs,
    steadyRelightDetail: relightTiming,
    frozenSampleMs: evalRes.timing.bestMs,
    frozenSampleDetail: evalRes.timing,
    coldConvFrames90: coldConv.frames90,
    coldConvSec60Hz: coldConv.sec60Hz,
    freezeDetectedAtFrame: freezeFrame,
    sunRotateConvFrames90: sunRotateConv.frames90,
    sunRotateConvSec60Hz: sunRotateConv.sec60Hz,
    rgba8: evalRes.rgba8,
  };
}

// ---------------------------------------------------------------------------
// Candidate B: Raster "Ray-Bundle" Surfel Radiosity
// ---------------------------------------------------------------------------
export async function runCandidateBRayBundle(device, scene, shared, timer, { tier = 'desktop' } = {}) {
  const alloc = createTrackedAllocator(device);
  const grid = tier === 'mobile' ? [8, 4, 8] : [8, 8, 8];
  const probeCount = grid[0] * grid[1] * grid[2];
  const cols = tier === 'mobile' ? 16 : 32;
  const rows = probeCount / cols;
  const maxSurfels = tier === 'mobile' ? 131072 : 262144; // 128K mobile / 256K desktop
  const capRes = tier === 'mobile' ? 80 : 112; // Sized to fill ~30-75% of budget across all 3 axes without truncating walls!
  const sunGridRes = 128;
  const exchGridRes = tier === 'mobile' ? 64 : 88; // Matches cell ≈ 1.5s surfel spacing
  const dirsPerFrame = 2; // 2 Fibonacci directions per steady-state frame (4 antithetic directions!)
  const maxDist = Math.hypot(
    scene.surfelBoundsMax[0] - scene.surfelBoundsMin[0],
    scene.surfelBoundsMax[1] - scene.surfelBoundsMin[1],
    scene.surfelBoundsMax[2] - scene.surfelBoundsMin[2],
  );

  const fragStorageLimit = device.limits?.maxStorageBuffersInFragmentStage ?? 0;
  const supportsFragStorage = fragStorageLimit >= 2;

  // Persistent GI resources (tracked exact bytes — compact RGB9E5 surfel irradiance = 4 B/surfel!)
  const surfelBuf = alloc.createBuffer({ size: maxSurfels * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const counterBuf = alloc.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const surfelDirectBuf = alloc.createBuffer({ size: maxSurfels * 4, usage: GPUBufferUsage.STORAGE });
  const surfelIrrBuf = alloc.createBuffer({ size: maxSurfels * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const cellHeadBuf = alloc.createBuffer({ size: sunGridRes * sunGridRes * 4, usage: GPUBufferUsage.STORAGE });
  const nodeNextBuf = alloc.createBuffer({ size: (maxSurfels + probeCount) * 4, usage: GPUBufferUsage.STORAGE });
  const nodeDepthBuf = alloc.createBuffer({ size: (maxSurfels + probeCount) * 4, usage: GPUBufferUsage.STORAGE });
  const probeSamplesBuf = alloc.createBuffer({ size: probeCount * 32, usage: GPUBufferUsage.STORAGE });
  const offsetsBuf = alloc.createBuffer({ size: probeCount * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const energyBuf = alloc.createBuffer({ size: probeCount * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

  const irrTex = [0, 1].map(() => alloc.createTexture({
    size: [cols * 10, rows * 10, 1],
    format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
  }));
  const visTex = [0, 1].map(() => alloc.createTexture({
    size: [cols * 18, rows * 18, 1],
    format: 'rg16float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  }));
  const irrViews = irrTex.map((t) => t.createView());
  const visViews = visTex.map((t) => t.createView());

  // Transient orthographic capture target
  const capDummyTex = alloc.createTexture({
    size: [capRes, capRes, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const capUniBuf = alloc.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const clearUniBuf = alloc.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const binUniBuf = alloc.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const sunSortUniBuf = alloc.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const exchUniBuf = alloc.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const probeAccUniBuf = alloc.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const visAccUniBuf = alloc.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  // Also test Core-WebGPU depth-peel fallback compilation & 1-pass portability check!
  const [capPipe, peelPipe, clearPipe, binPipe, sunSortPipe, exchPipe, probeAccPipe, visAccPipe] = await Promise.all([
    supportsFragStorage
      ? device.createRenderPipelineAsync({
          layout: 'auto',
          vertex: { module: device.createShaderModule({ code: SURFEL_CAPTURE_FRAG_STORAGE_WGSL }), entryPoint: 'vs_main', buffers: [VERTEX_BUFFER_LAYOUT] },
          fragment: { module: device.createShaderModule({ code: SURFEL_CAPTURE_FRAG_STORAGE_WGSL }), entryPoint: 'fs_main', targets: [{ format: 'rgba8unorm' }] },
          primitive: { topology: 'triangle-list', cullMode: 'none' },
        })
      : Promise.resolve(null),
    device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: device.createShaderModule({ code: SURFEL_PEEL_MRT_WGSL }), entryPoint: 'vs_main', buffers: [VERTEX_BUFFER_LAYOUT] },
      fragment: { module: device.createShaderModule({ code: SURFEL_PEEL_MRT_WGSL }), entryPoint: 'fs_main', targets: [{ format: 'rgba16float' }, { format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: RAY_BUNDLE_CLEAR_WGSL }), entryPoint: 'main' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: RAY_BUNDLE_BIN_WGSL }), entryPoint: 'main' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: RAY_BUNDLE_SUN_SORT_WGSL }), entryPoint: 'main' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: RAY_BUNDLE_EXCHANGE_WGSL }), entryPoint: 'main' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: RAY_BUNDLE_PROBE_IRR_WGSL }), entryPoint: 'main' } }),
    device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: device.createShaderModule({ code: RAY_BUNDLE_VIS_FRAG_WGSL }), entryPoint: 'vs_main' },
      fragment: { module: device.createShaderModule({ code: RAY_BUNDLE_VIS_FRAG_WGSL }), entryPoint: 'fs_main', targets: [{ format: 'rg16float' }] },
      primitive: { topology: 'triangle-list' },
    }),
  ]);
  const depthPeelFallbackCompiles = Boolean(peelPipe);

  // Stage A: 3-Axis No-Depth-Test Orthographic Surfel Capture
  const bmin = scene.surfelBoundsMin;
  const bmax = scene.surfelBoundsMax;
  const center = [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2])];
  const halfExt = 0.5 * Math.max(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]) + 0.25;
  const ortho = mat4OrthoWebGPU(-halfExt, halfExt, -halfExt, halfExt, 0.1, halfExt * 2.5);
  const axisViews = [
    mat4LookAt([center[0] + halfExt * 1.2, center[1], center[2]], center, [0, 1, 0]), // +X
    mat4LookAt([center[0], center[1] + halfExt * 1.2, center[2]], center, [0, 0, -1]), // +Y
    mat4LookAt([center[0], center[1], center[2] + halfExt * 1.2], center, [0, 1, 0]), // +Z
  ];

  const tCap0 = performance.now();
  let surfelCount = 0;
  if (supportsFragStorage && capPipe) {
    device.queue.writeBuffer(counterBuf, 0, new Uint32Array([0, 0, 0, 0]));
    const capBg = device.createBindGroup({
      layout: capPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: capUniBuf } },
        { binding: 1, resource: shared.atlasView },
        { binding: 2, resource: shared.linearSampler },
        { binding: 3, resource: { buffer: counterBuf } },
        { binding: 4, resource: { buffer: surfelBuf } },
      ],
    });
    const dummyView = capDummyTex.createView();
    for (let axis = 0; axis < 3; axis++) {
      const ab = new ArrayBuffer(80);
      new Float32Array(ab, 0, 16).set(mat4Mul(ortho, axisViews[axis]));
      new Uint32Array(ab, 64, 4).set([axis, maxSurfels, 0, 0]);
      device.queue.writeBuffer(capUniBuf, 0, ab);
      const enc = device.createCommandEncoder();
      const rp = enc.beginRenderPass({
        colorAttachments: [{ view: dummyView, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
      });
      rp.setPipeline(capPipe);
      rp.setBindGroup(0, capBg);
      rp.setVertexBuffer(0, shared.vbuf);
      rp.draw(scene.mesh.vertexCount);
      rp.end();
      device.queue.submit([enc.finish()]);
    }
    const readCnt = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(counterBuf, 0, readCnt, 0, 16);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readCnt.mapAsync(GPUMapMode.READ);
    surfelCount = Math.min(maxSurfels, new Uint32Array(readCnt.getMappedRange())[0]);
    readCnt.unmap();
    readCnt.destroy();
  }
  const coldCaptureMs = +(performance.now() - tCap0).toFixed(3);
  const peakBytes = alloc.peakBytes;

  alloc.destroyTexture(capDummyTex);
  alloc.destroyBuffer(capUniBuf);
  const steadyBytes = alloc.currentBytes;

  // Bind groups for per-direction ray-bundle sorting & exchange
  const clearBg = device.createBindGroup({
    layout: clearPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: clearUniBuf } },
      { binding: 1, resource: { buffer: cellHeadBuf } },
    ],
  });
  const binBg = device.createBindGroup({
    layout: binPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: binUniBuf } },
      { binding: 1, resource: { buffer: surfelBuf } },
      { binding: 2, resource: { buffer: cellHeadBuf } },
      { binding: 3, resource: { buffer: nodeNextBuf } },
      { binding: 4, resource: { buffer: nodeDepthBuf } },
    ],
  });
  const sunSortBg = device.createBindGroup({
    layout: sunSortPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: sunSortUniBuf } },
      { binding: 1, resource: { buffer: surfelBuf } },
      { binding: 2, resource: { buffer: cellHeadBuf } },
      { binding: 3, resource: { buffer: nodeNextBuf } },
      { binding: 4, resource: { buffer: nodeDepthBuf } },
      { binding: 5, resource: { buffer: surfelDirectBuf } },
    ],
  });
  const exchBg = device.createBindGroup({
    layout: exchPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: exchUniBuf } },
      { binding: 1, resource: { buffer: surfelBuf } },
      { binding: 2, resource: { buffer: cellHeadBuf } },
      { binding: 3, resource: { buffer: nodeNextBuf } },
      { binding: 4, resource: { buffer: nodeDepthBuf } },
      { binding: 5, resource: { buffer: surfelDirectBuf } },
      { binding: 6, resource: { buffer: surfelIrrBuf } },
      { binding: 7, resource: { buffer: probeSamplesBuf } },
    ],
  });
  const probeAccBgs = [0, 1].map((p) => device.createBindGroup({
    layout: probeAccPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: probeAccUniBuf } },
      { binding: 1, resource: { buffer: probeSamplesBuf } },
      { binding: 2, resource: irrViews[p] },
      { binding: 3, resource: irrViews[p ^ 1] },
      { binding: 4, resource: { buffer: energyBuf } },
    ],
  }));
  const visAccBgs = [0, 1].map((p) => device.createBindGroup({
    layout: visAccPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: visAccUniBuf } },
      { binding: 1, resource: { buffer: probeSamplesBuf } },
      { binding: 2, resource: visViews[p] },
    ],
  }));

  function orthoBasis(dir) {
    const d = normalize3(dir);
    const up = Math.abs(d[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const u = normalize3(cross3(up, d));
    const v = cross3(d, u);
    return [u, v, d];
  }

  function runSunList(sunDir) {
    const [u, v, d] = orthoBasis(sunDir);
    device.queue.writeBuffer(clearUniBuf, 0, new Uint32Array([sunGridRes * sunGridRes, 0, 0, 0]));
    const bAb = new ArrayBuffer(128);
    new Uint32Array(bAb, 0, 4).set([surfelCount, probeCount, sunGridRes, 0]);
    new Float32Array(bAb, 16, 28).set([
      ...u, 0, ...v, 0, ...d, 0, ...center, halfExt,
      ...scene.probeBoundsMin, grid[0],
      ...scene.probeBoundsMax, grid[1],
      grid[2], 0, 0, 0,
    ]);
    device.queue.writeBuffer(binUniBuf, 0, bAb);

    const sAb = new ArrayBuffer(48);
    new Uint32Array(sAb, 0, 4).set([surfelCount, sunGridRes, 0, 0]);
    new Float32Array(sAb, 16, 8).set([...d, 0, ...scene.sunColor, 0]);
    device.queue.writeBuffer(sunSortUniBuf, 0, sAb);

    const enc = device.createCommandEncoder();
    const p0 = enc.beginComputePass();
    p0.setPipeline(clearPipe); p0.setBindGroup(0, clearBg);
    p0.dispatchWorkgroups(Math.ceil((sunGridRes * sunGridRes) / 64), 1, 1); p0.end();

    const p1 = enc.beginComputePass();
    p1.setPipeline(binPipe); p1.setBindGroup(0, binBg);
    p1.dispatchWorkgroups(Math.ceil(Math.max(1, surfelCount) / 64), 1, 1); p1.end();

    const p2 = enc.beginComputePass();
    p2.setPipeline(sunSortPipe); p2.setBindGroup(0, sunSortBg);
    p2.dispatchWorkgroups(Math.ceil(sunGridRes / 8), Math.ceil(sunGridRes / 8), 1); p2.end();
    device.queue.submit([enc.finish()]);
  }

  function fibHemiDir(idx, total) {
    // Upper hemisphere Fibonacci directions (antithetic exchange covers BOTH +D and -D!)
    const y = (idx + 0.5) / total;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const phi = idx * 2.39996323;
    return [Math.cos(phi) * r, y, Math.sin(phi) * r];
  }

  let pingIrr = 0;
  let pingVis = 0;
  let dirStep = 0;

  function stepDirection(dirIdx, sampleN, alphaOverride = null, reset = false) {
    const dir = fibHemiDir(dirIdx % 64, 64);
    const [u, v, d] = orthoBasis(dir);
    const alpha = alphaOverride !== null ? alphaOverride : Math.max(0.03, 1.0 / sampleN);

    device.queue.writeBuffer(clearUniBuf, 0, new Uint32Array([exchGridRes * exchGridRes, 0, 0, 0]));
    const bAb = new ArrayBuffer(128);
    new Uint32Array(bAb, 0, 4).set([surfelCount, probeCount, exchGridRes, 1]);
    new Float32Array(bAb, 16, 28).set([
      ...u, 0, ...v, 0, ...d, 0, ...center, halfExt,
      ...scene.probeBoundsMin, grid[0],
      ...scene.probeBoundsMax, grid[1],
      grid[2], 0, 0, 0,
    ]);
    device.queue.writeBuffer(binUniBuf, 0, bAb);

    const eAb = new ArrayBuffer(48);
    new Uint32Array(eAb, 0, 4).set([surfelCount, probeCount, exchGridRes, sampleN]);
    new Float32Array(eAb, 16, 8).set([...d, alpha, ...scene.skyColor, maxDist]);
    device.queue.writeBuffer(exchUniBuf, 0, eAb);

    const pAb = new ArrayBuffer(32);
    new Uint32Array(pAb, 0, 4).set([cols, rows, probeCount, reset ? 1 : 0]);
    new Float32Array(pAb, 16, 4).set([...d, alpha]);
    device.queue.writeBuffer(probeAccUniBuf, 0, pAb);
    device.queue.writeBuffer(visAccUniBuf, 0, pAb);

    const enc = device.createCommandEncoder();
    const p0 = enc.beginComputePass();
    p0.setPipeline(clearPipe); p0.setBindGroup(0, clearBg);
    p0.dispatchWorkgroups(Math.ceil((exchGridRes * exchGridRes) / 64), 1, 1); p0.end();

    const p1 = enc.beginComputePass();
    p1.setPipeline(binPipe); p1.setBindGroup(0, binBg);
    p1.dispatchWorkgroups(Math.ceil((surfelCount + probeCount) / 64), 1, 1); p1.end();

    const p2 = enc.beginComputePass();
    p2.setPipeline(exchPipe); p2.setBindGroup(0, exchBg);
    p2.dispatchWorkgroups(Math.ceil(exchGridRes / 8), Math.ceil(exchGridRes / 8), 1); p2.end();

    const p3 = enc.beginComputePass();
    p3.setPipeline(probeAccPipe); p3.setBindGroup(0, probeAccBgs[pingIrr]);
    p3.dispatchWorkgroups(probeCount, 1, 1); p3.end();

    const p4 = enc.beginRenderPass({
      colorAttachments: [{ view: visViews[pingVis ^ 1], loadOp: 'clear', storeOp: 'store', clearValue: { r: maxDist, g: maxDist * maxDist, b: 0, a: 1 } }],
    });
    p4.setPipeline(visAccPipe); p4.setBindGroup(0, visAccBgs[pingVis]); p4.draw(3); p4.end();

    device.queue.submit([enc.finish()]);
    pingIrr ^= 1;
    pingVis ^= 1;
  }

  // Cold start: exact sun list + 1/N running mean over 64 frames (2 dirs/frame = 128 antithetic sweeps!)
  runSunList(scene.sunDir);
  const coldHistory = [{ frame: 0, meanLuma: 0, maxDelta: 1 }];
  for (let f = 1; f <= 64; f++) {
    for (let k = 0; k < dirsPerFrame; k++) {
      dirStep++;
      stepDirection(dirStep - 1, dirStep, null, dirStep === 1);
    }
    if (f % 4 === 0 || f <= 8) {
      await device.queue.onSubmittedWorkDone();
      const st = await readProbeEnergyStats(device, energyBuf, probeCount);
      coldHistory.push({ frame: f, ...st });
    }
  }
  const coldConv = computeConvergenceFrame90(coldHistory);

  // Measure batched steady-state relight GPU time (FULL 2-direction frame: clear + bin + exchange + probeAcc + visAcc x2!)
  const relightTiming = await timer.timeBatched(5, (enc, nextTs) => {
    for (let d = 0; d < dirsPerFrame; d++) {
      const tsC = nextTs();
      const p0 = enc.beginComputePass(tsC ? { timestampWrites: tsC } : {});
      p0.setPipeline(clearPipe); p0.setBindGroup(0, clearBg);
      p0.dispatchWorkgroups(Math.ceil((exchGridRes * exchGridRes) / 64), 1, 1);
      p0.setPipeline(binPipe); p0.setBindGroup(0, binBg);
      p0.dispatchWorkgroups(Math.ceil((surfelCount + probeCount) / 64), 1, 1);
      p0.setPipeline(exchPipe); p0.setBindGroup(0, exchBg);
      p0.dispatchWorkgroups(Math.ceil(exchGridRes / 8), Math.ceil(exchGridRes / 8), 1);
      p0.setPipeline(probeAccPipe); p0.setBindGroup(0, probeAccBgs[pingIrr]);
      p0.dispatchWorkgroups(probeCount, 1, 1);
      p0.end();

      const tsV = nextTs();
      const pV = enc.beginRenderPass({
        ...(tsV ? { timestampWrites: tsV } : {}),
        colorAttachments: [{ view: visViews[pingVis ^ 1], loadOp: 'clear', storeOp: 'store', clearValue: { r: maxDist, g: maxDist * maxDist, b: 0, a: 1 } }],
      });
      pV.setPipeline(visAccPipe); pV.setBindGroup(0, visAccBgs[pingVis]); pV.draw(3); pV.end();
    }
  });

  // Render converged evaluation image + frozen steady-state sampling timing
  const shadowVp = shared.renderShadowMap(scene.sunDir);
  const evalRes = await shared.evaluateShade({
    grid, cols, rows, irrView: irrViews[pingIrr], visView: visViews[pingVis], offsetsBuf, shadowVp, sunDir: scene.sunDir, useGI: true, useChebyshev: true, timer,
  });

  // Live sun-rotation convergence measurement (re-run exact sun list + EMA tracking α = 0.08/dir)
  runSunList(scene.sunDirRotated);
  const rotStart = await readProbeEnergyStats(device, energyBuf, probeCount);
  const rotHistory = [{ frame: 0, ...rotStart }];
  for (let f = 1; f <= 80; f++) {
    for (let k = 0; k < dirsPerFrame; k++) {
      dirStep++;
      stepDirection(dirStep - 1, dirStep, 0.08, false);
    }
    if (f % 4 === 0) {
      await device.queue.onSubmittedWorkDone();
      const st = await readProbeEnergyStats(device, energyBuf, probeCount);
      rotHistory.push({ frame: f, ...st });
    }
  }
  const sunRotateConv = computeConvergenceFrame90(rotHistory);

  alloc.disposeAll();
  return {
    candidate: 'B_ray_bundle_surfels',
    tier,
    probeCount,
    surfelCount,
    maxSurfels,
    coreWebGpu100Percent: false,
    usesFragmentStorageAtomics: supportsFragStorage,
    maxStorageBuffersInFragmentStage: fragStorageLimit,
    depthPeelFallbackCompiles,
    coldCaptureMs,
    amortizedPerProbeCaptureMs: +(coldCaptureMs / probeCount).toFixed(4),
    peakVramMb: +(peakBytes / (1024 * 1024)).toFixed(3),
    steadyVramMb: +(steadyBytes / (1024 * 1024)).toFixed(3),
    steadyRelightMs: relightTiming.bestMs,
    steadyRelightDetail: relightTiming,
    frozenSampleMs: evalRes.timing.bestMs,
    frozenSampleDetail: evalRes.timing,
    coldConvFrames90: coldConv.frames90,
    coldConvSec60Hz: coldConv.sec60Hz,
    sunRotateConvFrames90: sunRotateConv.frames90,
    sunRotateConvSec60Hz: sunRotateConv.sec60Hz,
    rgba8: evalRes.rgba8,
  };
}
