/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) Compute 256-Bin
 * Log-Luminance Histogram Auto-Exposure & Temporal Eye Adaptation.
 *
 * Zero CPU readbacks: Pass 1 accumulates a tile-shared 256-bin log2-luminance
 * histogram directly from the linear HDR frame; Pass 2 trims bottom/top outlier
 * percentiles, computes target EV100 exposure, exponentially adapts over dt,
 * clears the histogram for the next frame, and writes `vec4(exposure, avgLuma, ev100, activePixels)`
 * into a GPU-resident storage buffer read directly by the tone-mapping pass.
 *
 * Honesty note: strictly opt-in under non-parity visual presets; never active
 * under `--visual-preset parity`.
 */

export const AUTO_EXPOSURE_VISUAL_PRESET_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  presets: Object.freeze(['studio', 'cinematic']),
});

export const AUTO_EXPOSURE_HISTOGRAM_BINS = 256;
export const AUTO_EXPOSURE_UNIFORM_BYTES = 48;
export const AUTO_EXPOSURE_STATE_BYTES = 16;

export function packAutoExposureUniforms({
  width = 1,
  height = 1,
  minLogLum = -8.0,
  maxLogLum = 4.0,
  keyValue = 0.18,
  minExposure = 0.25,
  maxExposure = 4.0,
  speedUp = 2.0,
  speedDown = 4.0,
  deltaTime = 1 / 60,
  lowPercent = 0.10,
  highPercent = 0.95,
  reset = false,
} = {}) {
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1) {
    throw new RangeError('Auto-exposure width and height must be positive integers');
  }
  const logRange = Math.max(maxLogLum - minLogLum, 1e-3);
  const lo = Math.max(0.0, Math.min(0.95, lowPercent));
  const hi = Math.max(lo + 0.01, Math.min(1.0, highPercent));
  const buf = new ArrayBuffer(AUTO_EXPOSURE_UNIFORM_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);

  // vec4 0: (width, height, flags, min_log_lum)
  u32[0] = width >>> 0;
  u32[1] = height >>> 0;
  u32[2] = reset ? 1 : 0;
  f32[3] = minLogLum;

  // vec4 1: (log_range, inv_log_range, key_value, delta_time)
  f32[4] = logRange;
  f32[5] = 1.0 / logRange;
  f32[6] = Math.max(0.01, Math.min(2.0, keyValue));
  f32[7] = Math.max(0.0, Math.min(1.0, Number.isFinite(deltaTime) ? deltaTime : 1 / 60));

  // vec4 2: (min_exposure, max_exposure, speed_up, speed_down)
  // Pack low/high percentiles cleanly into unused bits? No — keep explicit 64B struct or pack lo/hi!
  // Let's keep 48 bytes by storing lo/hi in u16x2 inside flags! (bit0=reset, bits8..15=lo*255, bits16..23=hi*255)
  const loByte = Math.round(lo * 255) & 0xff;
  const hiByte = Math.round(hi * 255) & 0xff;
  u32[2] = ((reset ? 1 : 0) | (loByte << 8) | (hiByte << 16)) >>> 0;

  f32[8] = Math.max(0.05, minExposure);
  f32[9] = Math.max(f32[8], maxExposure);
  f32[10] = Math.max(0.05, speedUp);
  f32[11] = Math.max(0.05, speedDown);
  return buf;
}

const AUTO_EXPOSURE_PARAMS_WGSL = /* wgsl */ `
struct AutoExposureParams {
  width: u32,
  height: u32,
  flags: u32,        // bit0=reset, bits8..15=lowPercent*255, bits16..23=highPercent*255
  min_log_lum: f32,
  log_range: f32,
  inv_log_lum_range: f32,
  key_value: f32,
  delta_time: f32,
  min_exposure: f32,
  max_exposure: f32,
  speed_up: f32,
  speed_down: f32,
}

fn f3d_luma_to_bin(rgb: vec3<f32>, min_log_lum: f32, inv_log_range: f32) -> u32 {
  let clean = clamp(rgb, vec3<f32>(0.0), vec3<f32>(65504.0));
  let lum = dot(clean, vec3<f32>(0.2126, 0.7152, 0.0722));
  if (!(lum > 1e-4)) {
    return 0u;
  }
  let log_lum = clamp((log2(lum) - min_log_lum) * inv_log_range, 0.0, 1.0);
  return clamp(u32(round(log_lum * 254.0)) + 1u, 1u, 255u);
}
`;

/**
 * Pass 1A (Texture-Native): 16x16 workgroup-shared 256-bin log2-luminance histogram
 * directly reading a linear HDR `texture_2d<f32>` (zero storage-buffer copy!).
 */
export const AUTO_EXPOSURE_HISTOGRAM_TEX_WGSL = /* wgsl */ `
${AUTO_EXPOSURE_PARAMS_WGSL}

@group(0) @binding(0) var<uniform> params: AutoExposureParams;
@group(0) @binding(1) var hdr_color: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> histogram_bins: array<atomic<u32>, 256>;

var<workgroup> local_hist: array<atomic<u32>, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32,
) {
  atomicStore(&local_hist[lidx], 0u);
  workgroupBarrier();

  if (gid.x < params.width && gid.y < params.height) {
    let rgb = textureLoad(hdr_color, vec2<i32>(gid.xy), 0).rgb;
    let bin = f3d_luma_to_bin(rgb, params.min_log_lum, params.inv_log_lum_range);
    atomicAdd(&local_hist[bin], 1u);
  }
  workgroupBarrier();

  let count = atomicLoad(&local_hist[lidx]);
  if (count > 0u) {
    atomicAdd(&histogram_bins[lidx], count);
  }
}
`;

/**
 * Pass 1B (Storage-Buffer Compat): 16x16 workgroup-shared 256-bin log2-luminance
 * histogram reading `array<vec4<f32>>`.
 */
export const AUTO_EXPOSURE_HISTOGRAM_BUF_WGSL = /* wgsl */ `
${AUTO_EXPOSURE_PARAMS_WGSL}

@group(0) @binding(0) var<uniform> params: AutoExposureParams;
@group(0) @binding(1) var<storage, read> hdr_color: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> histogram_bins: array<atomic<u32>, 256>;

var<workgroup> local_hist: array<atomic<u32>, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32,
) {
  atomicStore(&local_hist[lidx], 0u);
  workgroupBarrier();

  if (gid.x < params.width && gid.y < params.height) {
    let rgb = hdr_color[gid.y * params.width + gid.x].rgb;
    let bin = f3d_luma_to_bin(rgb, params.min_log_lum, params.inv_log_lum_range);
    atomicAdd(&local_hist[bin], 1u);
  }
  workgroupBarrier();

  let count = atomicLoad(&local_hist[lidx]);
  if (count > 0u) {
    atomicAdd(&histogram_bins[lidx], count);
  }
}
`;

/**
 * Pass 2: Percentile-trimmed log-luminance average + temporal EV100 eye adaptation.
 * Also zeroes `histogram_bins` in place so the next frame needs no separate clear!
 * Output `exposure_state = vec4<f32>(exposure, avg_luma, ev100, active_pixels)`.
 */
export const AUTO_EXPOSURE_ADAPT_WGSL = /* wgsl */ `
${AUTO_EXPOSURE_PARAMS_WGSL}

@group(0) @binding(0) var<uniform> params: AutoExposureParams;
@group(0) @binding(1) var<storage, read_write> histogram_bins: array<atomic<u32>, 256>;
@group(0) @binding(2) var<storage, read_write> exposure_state: vec4<f32>;

var<workgroup> bin_counts: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_index) lidx: u32) {
  let c = atomicExchange(&histogram_bins[lidx], 0u);
  bin_counts[lidx] = c;
  workgroupBarrier();

  if (lidx != 0u) { return; }

  // Sum non-black pixels (bins 1..255)
  var total_active: u32 = 0u;
  for (var i: u32 = 1u; i < 256u; i = i + 1u) {
    total_active += bin_counts[i];
  }

  let reset = (params.flags & 1u) != 0u;
  let prev_exp_raw = exposure_state.x;
  let prev_exp = select(
    clamp(prev_exp_raw, params.min_exposure, params.max_exposure),
    1.0,
    !(prev_exp_raw > 0.0) || reset,
  );

  if (total_active == 0u) {
    let fallback_exp = clamp(1.0, params.min_exposure, params.max_exposure);
    let rate = select(params.speed_down, params.speed_up, fallback_exp >= prev_exp);
    let blend = select(1.0 - exp(-params.delta_time * rate), 1.0, reset);
    let next_exp = mix(prev_exp, fallback_exp, blend);
    exposure_state = vec4<f32>(next_exp, 0.18, 0.0, 0.0);
    return;
  }

  let lo_frac = f32((params.flags >> 8u) & 255u) / 255.0;
  let hi_frac = max(lo_frac + 0.01, f32((params.flags >> 16u) & 255u) / 255.0);
  let lo_cut = f32(total_active) * lo_frac;
  let hi_cut = f32(total_active) * hi_frac;

  var accum_count = 0.0;
  var weighted_sum = 0.0;
  var kept_count = 0.0;
  for (var i: u32 = 1u; i < 256u; i = i + 1u) {
    let cnt = f32(bin_counts[i]);
    if (cnt <= 0.0) { continue; }
    let start_c = accum_count;
    let end_c = accum_count + cnt;
    accum_count = end_c;
    let keep_lo = max(start_c, lo_cut);
    let keep_hi = min(end_c, hi_cut);
    let kept = max(keep_hi - keep_lo, 0.0);
    if (kept > 0.0) {
      let t = f32(i - 1u) / 254.0;
      let bin_log_lum = params.min_log_lum + t * params.log_range;
      weighted_sum += bin_log_lum * kept;
      kept_count += kept;
    }
  }

  let avg_log_lum = select(
    params.min_log_lum + 0.5 * params.log_range,
    weighted_sum / kept_count,
    kept_count > 0.0,
  );
  let avg_luma = max(exp2(avg_log_lum), 1e-4);
  let target_exp = clamp(params.key_value / avg_luma, params.min_exposure, params.max_exposure);
  let rate = select(params.speed_down, params.speed_up, target_exp >= prev_exp);
  let blend = select(1.0 - exp(-params.delta_time * rate), 1.0, reset);
  let adapted_exp = clamp(mix(prev_exp, target_exp, blend), params.min_exposure, params.max_exposure);
  let ev100 = log2(max(avg_luma * (100.0 / 12.5), 1e-4));

  exposure_state = vec4<f32>(adapted_exp, avg_luma, ev100, f32(total_active));
}
`;

/**
 * Creates a reusable GPU-resident compute auto-exposure owner.
 * Dispatches 2 small compute passes (`histogram` + `adapt`) into any command
 * encoder and exposes `stateBuffer` for direct GPU binding in `animation_output.mjs`.
 */
export async function createGpuAutoExposure(device, {
  minLogLum = -8.0,
  maxLogLum = 4.0,
  keyValue = 0.18,
  minExposure = 0.25,
  maxExposure = 4.0,
  speedUp = 2.0,
  speedDown = 4.0,
  lowPercent = 0.10,
  highPercent = 0.95,
} = {}) {
  const histTexMod = device.createShaderModule({
    label: 'f3d-auto-exposure-hist-tex',
    code: AUTO_EXPOSURE_HISTOGRAM_TEX_WGSL,
  });
  const histBufMod = device.createShaderModule({
    label: 'f3d-auto-exposure-hist-buf',
    code: AUTO_EXPOSURE_HISTOGRAM_BUF_WGSL,
  });
  const adaptMod = device.createShaderModule({
    label: 'f3d-auto-exposure-adapt',
    code: AUTO_EXPOSURE_ADAPT_WGSL,
  });

  const [histTexPipe, histBufPipe, adaptPipe] = await Promise.all([
    device.createComputePipelineAsync({layout: 'auto', compute: {module: histTexMod, entryPoint: 'main'}}),
    device.createComputePipelineAsync({layout: 'auto', compute: {module: histBufMod, entryPoint: 'main'}}),
    device.createComputePipelineAsync({layout: 'auto', compute: {module: adaptMod, entryPoint: 'main'}}),
  ]);

  const uniformBuffer = device.createBuffer({
    label: 'f3d-auto-exposure-u',
    size: AUTO_EXPOSURE_UNIFORM_BYTES,
    usage: 64 | 8, // UNIFORM | COPY_DST
  });
  const histogramBuffer = device.createBuffer({
    label: 'f3d-auto-exposure-hist',
    size: AUTO_EXPOSURE_HISTOGRAM_BINS * 4,
    usage: 128 | 8, // STORAGE | COPY_DST
  });
  const stateBuffer = device.createBuffer({
    label: 'f3d-auto-exposure-state',
    size: AUTO_EXPOSURE_STATE_BYTES,
    usage: 128 | 8 | 4, // STORAGE | COPY_DST | COPY_SRC
  });
  device.queue.writeBuffer(histogramBuffer, 0, new Uint32Array(AUTO_EXPOSURE_HISTOGRAM_BINS));
  device.queue.writeBuffer(stateBuffer, 0, new Float32Array([1.0, 0.18, 0.0, 0.0]));

  const adaptBindGroup = device.createBindGroup({
    layout: adaptPipe.getBindGroupLayout(0),
    entries: [
      {binding: 0, resource: {buffer: uniformBuffer}},
      {binding: 1, resource: {buffer: histogramBuffer}},
      {binding: 2, resource: {buffer: stateBuffer}},
    ],
  });

  let disposed = false;
  let lastTimestamp = null;
  let frameCount = 0;

  function computeDt(timestamp, explicitDt) {
    if (typeof explicitDt === 'number' && Number.isFinite(explicitDt) && explicitDt >= 0) {
      return explicitDt;
    }
    if (typeof timestamp === 'number' && Number.isFinite(timestamp)) {
      const prev = lastTimestamp;
      lastTimestamp = timestamp;
      if (prev !== null && timestamp > prev) {
        return Math.min((timestamp - prev) * 0.001, 0.25);
      }
    }
    return 1 / 60;
  }

  function dispatchCommon(commandEncoder, pipeline, inputResource, {
    width,
    height,
    deltaTime,
    timestamp,
    reset = frameCount === 0,
    keyValue: kv = keyValue,
    minExposure: minE = minExposure,
    maxExposure: maxE = maxExposure,
    speedUp: su = speedUp,
    speedDown: sd = speedDown,
  }) {
    if (disposed) throw new Error('AUTO_EXPOSURE_DISPOSED: Auto-exposure owner is disposed');
    const dt = computeDt(timestamp, deltaTime);
    device.queue.writeBuffer(
      uniformBuffer,
      0,
      packAutoExposureUniforms({
        width,
        height,
        minLogLum,
        maxLogLum,
        keyValue: kv,
        minExposure: minE,
        maxExposure: maxE,
        speedUp: su,
        speedDown: sd,
        deltaTime: dt,
        lowPercent,
        highPercent,
        reset,
      }),
    );
    const histBg = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: uniformBuffer}},
        {binding: 1, resource: inputResource},
        {binding: 2, resource: {buffer: histogramBuffer}},
      ],
    });
    const pass1 = commandEncoder.beginComputePass({label: 'f3d-auto-exposure-hist'});
    pass1.setPipeline(pipeline);
    pass1.setBindGroup(0, histBg);
    pass1.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16), 1);
    pass1.end();

    const pass2 = commandEncoder.beginComputePass({label: 'f3d-auto-exposure-adapt'});
    pass2.setPipeline(adaptPipe);
    pass2.setBindGroup(0, adaptBindGroup);
    pass2.dispatchWorkgroups(1, 1, 1);
    pass2.end();

    frameCount += 1;
    return {stateBuffer, passesDispatched: 2};
  }

  return Object.freeze({
    get disposed() { return disposed; },
    get stateBuffer() { return stateBuffer; },
    get frameCount() { return frameCount; },
    get allocatedBytes() {
      return disposed ? 0 : AUTO_EXPOSURE_UNIFORM_BYTES + AUTO_EXPOSURE_HISTOGRAM_BINS * 4 + AUTO_EXPOSURE_STATE_BYTES;
    },
    dispatchTexture(commandEncoder, hdrTexture, opts = {}) {
      const width = opts.width ?? hdrTexture.width;
      const height = opts.height ?? hdrTexture.height;
      return dispatchCommon(commandEncoder, histTexPipe, hdrTexture.createView(), {...opts, width, height});
    },
    dispatchBuffer(commandEncoder, hdrBuffer, opts) {
      return dispatchCommon(commandEncoder, histBufPipe, {buffer: hdrBuffer}, opts);
    },
    reset() {
      frameCount = 0;
      lastTimestamp = null;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      uniformBuffer.destroy?.();
      histogramBuffer.destroy?.();
      stateBuffer.destroy?.();
    },
  });
}
