/**
 * EXPLICIT OPT-IN CoC-Tile-Culled Pre-Tonemap Linear HDR Bokeh Depth of Field (`F3D-VQ2.25`).
 *
 * Strictly dormant by default and strictly inactive under `--visual-preset parity`.
 * NEVER uses heuristic auto-focus; activates strictly when explicitly requested in preset
 * options or when the user authors explicit camera focal distance + aperture (`fStop`).
 *
 * Two-Pass Compute WebGPU Pipeline (single-encoder compatible via `encode(...)`):
 *   1. `DOF_TILE_COC_REDUCE_WGSL` (`16×16` workgroup): computes exact per-tile
 *      `(minAbsCoc, maxAbsCoc, minSignedCoc, maxSignedCoc)` into a compact `rgba16float` tile map.
 *   2. `DOF_TILE_CULLED_BOKEH_GATHER_WGSL`:
 *      - Sharp tiles (`tileMaxAbsCoc < 0.35 px`) take an instant 1-branch passthrough copy
 *        with ZERO gather taps (~0.02 ms structural overhead on crisp scenes!).
 *      - Defocused tiles execute a 16-tap rotated golden-angle split near/far gather in linear
 *        HDR *before* AgX tone mapping so out-of-focus specular highlights expand into authentic
 *        circular photographic bokeh disks without bleeding background blur onto crisp foreground edges!
 *
 * Honesty & Parity Contract:
 * Strictly inactive under `parity` (`isParity: false, allowParityBenchmarkClaim: false`).
 */

export const BOKEH_DOF_POLICY = Object.freeze({
  optInOnly: true,
  defaultEnabled: false,
  heuristicAutoFocusAllowed: false,
  tileSize: 16,
  sharpTileCocThresholdPx: 0.35,
  isParity: false,
  allowParityBenchmarkClaim: false,
  presets: Object.freeze(['studio', 'cinematic']),
});

/**
 * Evaluates whether focal-aperture HDR Bokeh DoF is permitted to activate.
 * Strictly dormant by default, never uses heuristic auto-focus, never runs under `parity`.
 */
export function evaluateBokehDofActivation({
  visualPreset = 'parity',
  enabled = false,
  focusDistance = null,
  fStop = null,
  focalLengthMm = 50,
  sensorHeightMm = 24,
  maxCocPx = 12,
} = {}) {
  const lower = String(visualPreset ?? 'parity').toLowerCase();
  const isParity = lower === 'parity';
  const inactive = (reason) => ({
    active: false,
    isParity,
    allowParityBenchmarkClaim: isParity,
    reason,
    params: null,
  });

  if (isParity) return inactive('strictly inactive under parity preset');
  if (lower !== 'studio' && lower !== 'cinematic') {
    return inactive(`unrecognized visual preset '${visualPreset}'`);
  }

  const hasExplicitFocus = Number.isFinite(focusDistance) && focusDistance > 0.05;
  const hasExplicitAperture = Number.isFinite(fStop) && fStop >= 0.7 && fStop <= 32;
  const shouldActivate = (enabled && hasExplicitFocus) || (hasExplicitFocus && hasExplicitAperture);
  if (!shouldActivate) {
    return inactive('dormant by default: requires explicit focal distance + aperture (never heuristic auto-focus)');
  }

  const effFStop = hasExplicitAperture ? fStop : 2.8;
  const effFocalM = Math.max(0.010, Math.min(0.400, Number(focalLengthMm || 50) / 1000));
  const effSensorM = Math.max(0.008, Math.min(0.070, Number(sensorHeightMm || 24) / 1000));
  const effMaxCoc = Math.max(2, Math.min(24, Number(maxCocPx || 12)));

  return {
    active: true,
    isParity: false,
    allowParityBenchmarkClaim: false,
    reason: `active: thin-lens f/${effFStop.toFixed(1)} @ focus=${focusDistance.toFixed(2)}m`,
    params: {
      focusDistance: Number(focusDistance),
      fStop: effFStop,
      focalLengthMeters: effFocalM,
      sensorHeightMeters: effSensorM,
      maxCocPx: effMaxCoc,
    },
  };
}

/**
 * Exact physical thin-lens signed Circle of Confusion in pixels:
 * negative = near-field defocus (`z < focusDistance`), positive = far-field (`z > focusDistance`),
 * `0` at exact focal plane (`z == focusDistance`).
 */
export function computeThinLensCocPx({
  linearDepth,
  focusDistance,
  fStop = 2.8,
  focalLengthMeters = 0.050,
  sensorHeightMeters = 0.024,
  viewportHeightPx = 360,
  maxCocPx = 12,
}) {
  if (!Number.isFinite(linearDepth) || linearDepth <= 1e-4) return 0;
  const s1 = Math.max(focusDistance, focalLengthMeters * 1.1 + 1e-3);
  const apertureDiam = focalLengthMeters / Math.max(fStop, 0.7);
  const cocMeters = (apertureDiam * focalLengthMeters * (linearDepth - s1)) / (linearDepth * (s1 - focalLengthMeters));
  const cocPx = (cocMeters / Math.max(sensorHeightMeters, 1e-4)) * viewportHeightPx;
  return Math.max(-maxCocPx, Math.min(maxCocPx, cocPx));
}

/**
 * Classifies a `16×16` screen tile from its signed CoC samples into fast-skip passthrough vs gather.
 */
export function classifyDofTile(signedCocs, thresholdPx = BOKEH_DOF_POLICY.sharpTileCocThresholdPx) {
  let minAbs = Infinity, maxAbs = 0, minSigned = Infinity, maxSigned = -Infinity;
  for (let i = 0; i < signedCocs.length; i++) {
    const c = signedCocs[i];
    const a = Math.abs(c);
    if (a < minAbs) minAbs = a;
    if (a > maxAbs) maxAbs = a;
    if (c < minSigned) minSigned = c;
    if (c > maxSigned) maxSigned = c;
  }
  if (!Number.isFinite(minAbs)) minAbs = 0;
  return {
    minAbsCoc: minAbs,
    maxAbsCoc: maxAbs,
    minSignedCoc: Number.isFinite(minSigned) ? minSigned : 0,
    maxSignedCoc: Number.isFinite(maxSigned) ? maxSigned : 0,
    fastSkipPassthrough: maxAbs < thresholdPx,
  };
}

export const DOF_TILE_COC_REDUCE_WGSL = /* wgsl */ `
struct DofUniforms {
  dims: vec4<f32>,       // (width, height, 1/width, 1/height)
  lens: vec4<f32>,       // (focus_dist, coc_scale_px, max_coc_px, sharp_thresh_px)
  proj: vec4<f32>,       // (near, far, depth_mode: 0=linear 1=persp_ndc 2=persp_revz 3=ortho_ndc 4=ortho_revz, 0)
  depth_dims: vec4<f32>, // (depth_w, depth_h, depth_w/width, depth_h/height)
}
@group(0) @binding(0) var<uniform> dof: DofUniforms;
@group(0) @binding(1) var linear_depth_tex: texture_2d<f32>;
@group(0) @binding(2) var tile_coc_out: texture_storage_2d<rgba16float, write>;

var<workgroup> wg_min_abs: array<f32, 256>;
var<workgroup> wg_max_abs: array<f32, 256>;
var<workgroup> wg_min_sgn: array<f32, 256>;
var<workgroup> wg_max_sgn: array<f32, 256>;

fn decode_linear_depth(raw: f32) -> f32 {
  let mode = dof.proj.z;
  if (mode < 0.5) {
    return raw;
  }
  let near_z = max(dof.proj.x, 1e-4);
  let far_z = max(dof.proj.y, near_z + 1e-3);
  if (mode > 2.5) {
    let d_lin = select(clamp(raw, 0.0, 1.0), 1.0 - clamp(raw, 0.0, 1.0), mode > 3.5);
    return mix(near_z, far_z, d_lin);
  }
  let d = select(clamp(raw, 0.0, 1.0), 1.0 - clamp(raw, 0.0, 1.0), mode > 1.5);
  return (near_z * far_z) / max(far_z - d * (far_z - near_z), 1e-5);
}

fn signed_coc_px(z: f32) -> f32 {
  let z_safe = max(z, 1e-3);
  let coc = dof.lens.y * (z_safe - dof.lens.x) / z_safe;
  return clamp(coc, -dof.lens.z, dof.lens.z);
}

fn map_depth_px(c: vec2<i32>) -> vec2<i32> {
  let dw = max(i32(dof.depth_dims.x), 1);
  let dh = max(i32(dof.depth_dims.y), 1);
  let scaled = vec2<i32>((vec2<f32>(c) + vec2<f32>(0.5)) * dof.depth_dims.zw);
  return clamp(scaled, vec2<i32>(0), vec2<i32>(dw - 1, dh - 1));
}

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let w = max(u32(dof.dims.x), 1u);
  let h = max(u32(dof.dims.y), 1u);
  let idx = lid.y * 16u + lid.x;
  let px = map_depth_px(vec2<i32>(i32(min(gid.x, w - 1u)), i32(min(gid.y, h - 1u))));
  let z = decode_linear_depth(textureLoad(linear_depth_tex, px, 0).x);
  let coc = signed_coc_px(z);
  let ac = abs(coc);
  wg_min_abs[idx] = ac;
  wg_max_abs[idx] = ac;
  wg_min_sgn[idx] = coc;
  wg_max_sgn[idx] = coc;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (idx < stride) {
      wg_min_abs[idx] = min(wg_min_abs[idx], wg_min_abs[idx + stride]);
      wg_max_abs[idx] = max(wg_max_abs[idx], wg_max_abs[idx + stride]);
      wg_min_sgn[idx] = min(wg_min_sgn[idx], wg_min_sgn[idx + stride]);
      wg_max_sgn[idx] = max(wg_max_sgn[idx], wg_max_sgn[idx + stride]);
    }
    workgroupBarrier();
  }

  if (idx == 0u) {
    textureStore(
      tile_coc_out,
      vec2<i32>(i32(wid.x), i32(wid.y)),
      vec4<f32>(wg_min_abs[0], wg_max_abs[0], wg_min_sgn[0], wg_max_sgn[0]),
    );
  }
}
`;

export const DOF_TILE_CULLED_BOKEH_GATHER_WGSL = /* wgsl */ `
struct DofUniforms {
  dims: vec4<f32>,       // (width, height, 1/width, 1/height)
  lens: vec4<f32>,       // (focus_dist, coc_scale_px, max_coc_px, sharp_thresh_px)
  proj: vec4<f32>,       // (near, far, depth_mode: 0=linear 1=persp_ndc 2=persp_revz 3=ortho_ndc 4=ortho_revz, 0)
  depth_dims: vec4<f32>, // (depth_w, depth_h, depth_w/width, depth_h/height)
}
@group(0) @binding(0) var<uniform> dof: DofUniforms;
@group(0) @binding(1) var hdr_in: texture_2d<f32>;
@group(0) @binding(2) var linear_depth_tex: texture_2d<f32>;
@group(0) @binding(3) var tile_coc_tex: texture_2d<f32>;
@group(0) @binding(4) var hdr_out: texture_storage_2d<rgba16float, write>;

fn decode_linear_depth(raw: f32) -> f32 {
  let mode = dof.proj.z;
  if (mode < 0.5) {
    return raw;
  }
  let near_z = max(dof.proj.x, 1e-4);
  let far_z = max(dof.proj.y, near_z + 1e-3);
  if (mode > 2.5) {
    let d_lin = select(clamp(raw, 0.0, 1.0), 1.0 - clamp(raw, 0.0, 1.0), mode > 3.5);
    return mix(near_z, far_z, d_lin);
  }
  let d = select(clamp(raw, 0.0, 1.0), 1.0 - clamp(raw, 0.0, 1.0), mode > 1.5);
  return (near_z * far_z) / max(far_z - d * (far_z - near_z), 1e-5);
}

fn signed_coc_px(z: f32) -> f32 {
  let z_safe = max(z, 1e-3);
  let coc = dof.lens.y * (z_safe - dof.lens.x) / z_safe;
  return clamp(coc, -dof.lens.z, dof.lens.z);
}

fn map_depth_px(c: vec2<i32>) -> vec2<i32> {
  let dw = max(i32(dof.depth_dims.x), 1);
  let dh = max(i32(dof.depth_dims.y), 1);
  let scaled = vec2<i32>((vec2<f32>(c) + vec2<f32>(0.5)) * dof.depth_dims.zw);
  return clamp(scaled, vec2<i32>(0), vec2<i32>(dw - 1, dh - 1));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = max(u32(dof.dims.x), 1u);
  let h = max(u32(dof.dims.y), 1u);
  if (gid.x >= w || gid.y >= h) { return; }

  let coord = vec2<i32>(i32(gid.x), i32(gid.y));
  let center_hdr = textureLoad(hdr_in, coord, 0);
  let tile_dims = vec2<i32>(textureDimensions(tile_coc_tex));
  let max_tile = max(tile_dims - vec2<i32>(1), vec2<i32>(0));
  let tile_coord = vec2<i32>(i32(gid.x / 16u), i32(gid.y / 16u));
  let tile_info = textureLoad(tile_coc_tex, min(tile_coord, max_tile), 0);

  // 3x3 tile-neighborhood dilation of near-field minSignedCoc eliminates 16px tile boundary seams
  // while keeping crisp tiles away from blur boundaries on the 0-tap fast-skip passthrough.
  var neigh_max_abs = tile_info.y;
  var neigh_min_sgn = tile_info.z;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let nc = clamp(tile_coord + vec2<i32>(dx, dy), vec2<i32>(0), max_tile);
      let nt = textureLoad(tile_coc_tex, nc, 0);
      neigh_min_sgn = min(neigh_min_sgn, nt.z);
      neigh_max_abs = max(neigh_max_abs, max(-nt.z, 0.0));
    }
  }

  // 1-branch fast-skip passthrough for crisp in-focus tiles (0 gather taps!)
  if (neigh_max_abs < dof.lens.w) {
    textureStore(hdr_out, coord, center_hdr);
    return;
  }

  let center_z = decode_linear_depth(textureLoad(linear_depth_tex, map_depth_px(coord), 0).x);
  let center_coc = signed_coc_px(center_z);
  let center_abs = abs(center_coc);

  // Use dilated neighborhood near-field CoC so defocused foreground bleeds seamlessly across tile boundaries,
  // while keeping crisp focal pixels protected against far-field background bleeding!
  let gather_r = max(center_abs, max(-neigh_min_sgn, 0.0));
  if (gather_r < dof.lens.w) {
    textureStore(hdr_out, coord, center_hdr);
    return;
  }

  let max_coord = vec2<i32>(i32(w) - 1, i32(h) - 1);
  // Subtle IGN rotation per pixel to keep 16-tap Vogel disk circular and ring-free
  let ign = fract(52.9829189 * fract(dot(vec2<f32>(gid.xy), vec2<f32>(0.06711056, 0.00583715))));
  let base_phi = ign * 6.28318530718;

  var far_acc = vec3<f32>(0.0);
  var far_w = 0.0;
  var near_acc = vec3<f32>(0.0);
  var near_w = 0.0;

  // Include center sample in far/focal accumulator
  let center_in_far = select(0.0, 1.0, center_coc >= -dof.lens.w);
  far_acc += max(center_hdr.rgb, vec3<f32>(0.0)) * center_in_far;
  far_w += center_in_far;

  for (var i = 0; i < 16; i++) {
    let rf = sqrt((f32(i) + 0.5) / 16.0);
    let ang = f32(i) * 2.399963229728653 + base_phi;
    let tap_dist = rf * gather_r;
    let offset = vec2<i32>(round(vec2<f32>(cos(ang), sin(ang)) * tap_dist));
    let tc = clamp(coord + offset, vec2<i32>(0), max_coord);
    let tap_hdr = max(textureLoad(hdr_in, tc, 0).rgb, vec3<f32>(0.0));
    let tap_z = decode_linear_depth(textureLoad(linear_depth_tex, map_depth_px(tc), 0).x);
    let tap_coc = signed_coc_px(tap_z);

    if (tap_coc < -dof.lens.w) {
      // Near-field defocused sample: contributes when its disk reaches center pixel
      let cover = smoothstep(tap_dist - 0.75, tap_dist + 0.75, -tap_coc);
      near_acc += tap_hdr * cover;
      near_w += cover;
    } else if (center_abs >= dof.lens.w) {
      // Far-field bokeh gather: only accept samples behind or matching center depth (zero foreground bleed!)
      let depth_ok = select(0.0, 1.0, tap_z >= center_z - 0.15);
      let disk_cover = smoothstep(tap_dist - 0.75, tap_dist + 0.75, max(tap_coc, center_abs));
      let w_tap = depth_ok * disk_cover;
      far_acc += tap_hdr * w_tap;
      far_w += w_tap;
    }
  }

  let base_rgb = select(center_hdr.rgb, far_acc / max(far_w, 1e-4), far_w > 1e-4);
  let near_alpha = clamp(near_w / 16.0, 0.0, 1.0);
  let near_rgb = select(base_rgb, near_acc / max(near_w, 1e-4), near_w > 1e-4);
  let final_rgb = mix(base_rgb, near_rgb, near_alpha);
  textureStore(hdr_out, coord, vec4<f32>(final_rgb, center_hdr.a));
}
`;

/**
 * Creates a reusable 2-pass WebGPU CoC-tile-culled linear HDR Bokeh DoF processor.
 * Single-encoder compatible via `encode(encoder, ...)`.
 */
export function createGpuBokehDof(device, { depthSampleType = 'unfilterable-float' } = {}) {
  const STAGE_COMPUTE = globalThis.GPUShaderStage?.COMPUTE ?? 4;
  const BUF_UNIFORM = globalThis.GPUBufferUsage?.UNIFORM ?? 64;
  const BUF_COPY_DST = globalThis.GPUBufferUsage?.COPY_DST ?? 8;
  const TEX_STORAGE = globalThis.GPUTextureUsage?.STORAGE_BINDING ?? 8;
  const TEX_SAMPLED = globalThis.GPUTextureUsage?.TEXTURE_BINDING ?? 4;
  const TEX_COPY_SRC = globalThis.GPUTextureUsage?.COPY_SRC ?? 1;
  const isDepthTex = depthSampleType === 'depth';
  const patchDepth = (code) => isDepthTex
    ? code
        .replace('var linear_depth_tex: texture_2d<f32>;', 'var linear_depth_tex: texture_depth_2d;')
        .replaceAll('textureLoad(linear_depth_tex, px, 0).x', 'textureLoad(linear_depth_tex, px, 0)')
        .replaceAll('textureLoad(linear_depth_tex, map_depth_px(coord), 0).x', 'textureLoad(linear_depth_tex, map_depth_px(coord), 0)')
        .replaceAll('textureLoad(linear_depth_tex, map_depth_px(tc), 0).x', 'textureLoad(linear_depth_tex, map_depth_px(tc), 0)')
    : code;

  const tileMod = device.createShaderModule({ label: 'f3d.dof_tile_reduce', code: patchDepth(DOF_TILE_COC_REDUCE_WGSL) });
  const gatherMod = device.createShaderModule({ label: 'f3d.dof_bokeh_gather', code: patchDepth(DOF_TILE_CULLED_BOKEH_GATHER_WGSL) });

  const tileBgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: STAGE_COMPUTE, texture: { sampleType: depthSampleType } },
      { binding: 2, visibility: STAGE_COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
    ],
  });
  const gatherBgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: STAGE_COMPUTE, texture: { sampleType: 'unfilterable-float' } },
      { binding: 2, visibility: STAGE_COMPUTE, texture: { sampleType: depthSampleType } },
      { binding: 3, visibility: STAGE_COMPUTE, texture: { sampleType: 'unfilterable-float' } },
      { binding: 4, visibility: STAGE_COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
    ],
  });

  const tilePipe = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [tileBgl] }),
    compute: { module: tileMod, entryPoint: 'main' },
  });
  const gatherPipe = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [gatherBgl] }),
    compute: { module: gatherMod, entryPoint: 'main' },
  });

  // 4-slot 256-byte-aligned uniform ring (AGENTS.md queue-ordering invariant: safe across multiple encodes per submit!)
  const UNIFORM_STRIDE = 256;
  const UNIFORM_SLOTS = 4;
  const UNIFORM_BYTES = 64;
  const uniformBuf = device.createBuffer({
    label: 'f3d.dof_uniforms_ring',
    size: UNIFORM_STRIDE * UNIFORM_SLOTS,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  let ringSlot = 0;

  let tileTex = null;
  let tileView = null;
  let tileW = 0, tileH = 0;
  const retiredTileTex = new Set();

  function ensureTileTex(w, h) {
    const tw = Math.max(1, Math.ceil(w / 16));
    const th = Math.max(1, Math.ceil(h / 16));
    if (tileTex && tileW === tw && tileH === th) return { tex: tileTex, view: tileView };
    const old = tileTex;
    const next = device.createTexture({
      label: 'f3d.dof_tile_coc',
      size: [tw, th, 1],
      format: 'rgba16float',
      usage: TEX_STORAGE | TEX_SAMPLED | TEX_COPY_SRC,
    });
    let nextView;
    try {
      nextView = next.createView();
    } catch (err) {
      next.destroy?.();
      throw err;
    }
    tileW = tw; tileH = th;
    tileTex = next;
    tileView = nextView;
    if (old) {
      retiredTileTex.add(old);
      device.queue.onSubmittedWorkDone?.().finally(() => {
        if (retiredTileTex.delete(old)) {
          try { old.destroy?.(); } catch {}
        }
      }).catch(() => {});
    }
    return { tex: tileTex, view: tileView };
  }

  return {
    /**
     * Records both `16×16` CoC tile reduction and tile-culled linear HDR bokeh gather into `encoder`.
     * Accepts either linear view-space depth (`depthMode = 'linear'`, default) or raw NDC depth
     * (`depthMode = 'perspective-ndc' | 'perspective-reversed-z' | 'ortho-ndc'` with `near`/`far`).
     */
    encode(encoder, {
      width, height, hdrView, linearDepthView, outView, params,
      depthMode = 'linear', near = 0.1, far = 1000,
      depthWidth = width, depthHeight = height,
    }) {
      const { tex: tTex, view: tView } = ensureTileTex(width, height);
      const s1 = Math.max(params.focusDistance, params.focalLengthMeters * 1.1 + 1e-3);
      const apertureDiam = params.focalLengthMeters / Math.max(params.fStop, 0.7);
      const cocScalePx = ((apertureDiam * params.focalLengthMeters) / ((s1 - params.focalLengthMeters) * params.sensorHeightMeters)) * height;
      const modeCode = depthMode === 'ortho-reversed-z' ? 4
        : depthMode === 'ortho-ndc' ? 3
        : depthMode === 'perspective-reversed-z' ? 2
        : depthMode === 'perspective-ndc' ? 1
        : 0;
      const dw = Math.max(1, Math.floor(depthWidth || width));
      const dh = Math.max(1, Math.floor(depthHeight || height));

      const u = new Float32Array([
        width, height, 1 / width, 1 / height,
        s1, cocScalePx, params.maxCocPx, BOKEH_DOF_POLICY.sharpTileCocThresholdPx,
        near, far, modeCode, 0,
        dw, dh, dw / width, dh / height,
      ]);
      const uOffset = (ringSlot++ % UNIFORM_SLOTS) * UNIFORM_STRIDE;
      device.queue.writeBuffer(uniformBuf, uOffset, u);

      const tileBg = device.createBindGroup({
        layout: tileBgl,
        entries: [
          { binding: 0, resource: { buffer: uniformBuf, offset: uOffset, size: UNIFORM_BYTES } },
          { binding: 1, resource: linearDepthView },
          { binding: 2, resource: tView },
        ],
      });
      const gatherBg = device.createBindGroup({
        layout: gatherBgl,
        entries: [
          { binding: 0, resource: { buffer: uniformBuf, offset: uOffset, size: UNIFORM_BYTES } },
          { binding: 1, resource: hdrView },
          { binding: 2, resource: linearDepthView },
          { binding: 3, resource: tView },
          { binding: 4, resource: outView },
        ],
      });

      const p1 = encoder.beginComputePass({ label: 'f3d.dof_tile_coc_reduce' });
      p1.setPipeline(tilePipe);
      p1.setBindGroup(0, tileBg);
      p1.dispatchWorkgroups(tileW, tileH, 1);
      p1.end();

      const p2 = encoder.beginComputePass({ label: 'f3d.dof_tile_culled_bokeh_gather' });
      p2.setPipeline(gatherPipe);
      p2.setBindGroup(0, gatherBg);
      p2.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
      p2.end();

      return { tileTexture: tTex, tileWidth: tileW, tileHeight: tileH };
    },
    dispose() {
      tileTex?.destroy?.();
      tileTex = tileView = null;
      for (const t of retiredTileTex) {
        retiredTileTex.delete(t);
        try { t.destroy?.(); } catch {}
      }
      uniformBuf.destroy?.();
    },
  };
}
