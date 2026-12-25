/**
 * Compute 256-bin log-luminance auto-exposure and temporal eye adaptation.
 * Eligible browser builds use forward Studio by default. Parity bypasses it.
 *
 * Pass 1 accumulates a tile-shared 256-bin log2-luminance
 * histogram directly from the linear HDR frame; Pass 2 trims bottom/top outlier
 * percentiles, computes target EV100 exposure, exponentially adapts over dt,
 * clears the histogram for the next frame, and writes `vec4(exposure, avgLuma, ev100, activePixels)`
 * into a GPU-resident storage buffer read directly by the tone-mapping pass.
 *
 * The optional convergence probe reads back state outside this GPU path.
 */

import {allocateVisualResources, createVisualUniformSlots} from './gpu_visual_bindings.mjs';

export const AUTO_EXPOSURE_VISUAL_PRESET_POLICY = Object.freeze({
  optInOnly: false,
  isParity: false,
  allowParityBenchmarkClaim: false,
  presets: Object.freeze(['studio', 'cinematic']),
});

export const AUTO_EXPOSURE_HISTOGRAM_BINS = 256;
export const AUTO_EXPOSURE_UNIFORM_BYTES = 48;
export const AUTO_EXPOSURE_STATE_BYTES = 16;
export const BILATERAL_GRID_W = 64;
export const BILATERAL_GRID_H = 36;
export const BILATERAL_GRID_D = 32;
export const BILATERAL_MIN_LOG_LUM = -8.0;
export const BILATERAL_MAX_LOG_LUM = 6.0;

/**
 * Pure reference radial center-weight `w in 1..4` matching `AUTO_EXPOSURE_HISTOGRAM_*_WGSL`.
 * Gives the framed center subject 4x the histogram weight of bright sky peeking at viewport edges.
 */
export function computeCenterWeight(u, v) {
  const dx = (u - 0.5) * 2.0;
  const dy = (v - 0.5) * 2.0;
  const r2 = Math.min(dx * dx + dy * dy, 4 / 3);
  return Math.max(1, Math.min(4, Math.round(4.0 - 2.25 * r2)));
}

/**
 * Pure reference UE5-style homogeneous bilateral-grid local exposure multiplier
 * matching `BILATERAL_LOCAL_EXPOSURE_WGSL`.
 * Preserves local detail (`logLum - baseLogLum`), compresses extreme shadow-vs-window
 * dynamic range gently, and guards true obsidian blacks (`lum <= 0.0005`).
 */
export function computeLocalExposureMultiplier(luma, baseLogLum, strength = 0.4) {
  const s = Math.max(0, Math.min(1, strength));
  if (s <= 1e-4 || !(luma > 1e-5)) return 1.0;
  const midLog = Math.log2(0.18);
  const deltaBase = baseLogLum - midLog;
  // UE5-style soft-knee dead-zone over ordinary PBR shading (~0.068..2.18 linear):
  // never flatten sunlit floors or sphere gradients; only recover deep shadows & >2.2-nit HDR windows!
  const shadowKnee = 1.4;
  const highlightKnee = 3.6;
  let rawAdj = 0.0;
  if (deltaBase > highlightKnee) {
    rawAdj = Math.max(-1.6 * s, -(deltaBase - highlightKnee) * (s * 0.65));
  } else if (deltaBase < -shadowKnee) {
    rawAdj = Math.min(1.4 * s, (-shadowKnee - deltaBase) * (s * 0.55));
  }
  // Smoothly suppress shadow boost near true black so nocturnal/void scenes stay crisp black
  const t = Math.max(0, Math.min(1, (luma - 0.0005) / (0.005 - 0.0005)));
  const blackGuard = t * t * (3 - 2 * t);
  const adj = rawAdj > 0 ? rawAdj * blackGuard : rawAdj;
  return Math.pow(2, adj);
}

/**
 * Shared WGSL helper for edge-preserving homogeneous bilateral-grid local exposure
 * (`F3D-VQ2.20`, consumed by both `animation_output.mjs` and `FUSED_FINAL_OUTPUT_WGSL`).
 */
export const BILATERAL_LOCAL_EXPOSURE_WGSL = /* wgsl */ `
fn f3d_apply_local_exposure(
  exposed_rgb: vec3<f32>,
  uv: vec2<f32>,
  local_grid: texture_3d<f32>,
  local_smp: sampler,
  strength: f32,
) -> vec3<f32> {
  let s = clamp(strength, 0.0, 1.0);
  if (s <= 1e-4) { return exposed_rgb; }
  let lum = dot(max(exposed_rgb, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
  if (!(lum > 1e-5)) { return exposed_rgb; }
  let log_lum = log2(lum);
  let z_norm = clamp((log_lum - (${BILATERAL_MIN_LOG_LUM.toFixed(1)})) / (${(BILATERAL_MAX_LOG_LUM - BILATERAL_MIN_LOG_LUM).toFixed(1)}), 0.0, 1.0);
  let z_uv = (z_norm * 31.0 + 0.5) / 32.0;
  let g = textureSampleLevel(local_grid, local_smp, vec3<f32>(clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)), z_uv), 0.0);
  if (g.y <= 1e-3) { return exposed_rgb; }
  let base_log = clamp(g.x / g.y, ${BILATERAL_MIN_LOG_LUM.toFixed(1)}, ${BILATERAL_MAX_LOG_LUM.toFixed(1)});
  let mid_log = -2.473931188; // log2(0.18)
  let delta_base = base_log - mid_log;
  // Soft-knee dead-zone preserves natural PBR shading contrast in [~0.068, ~2.18] linear;
  // gently recovers deep shadowed interiors (< 0.068) and compresses >2.2-nit HDR windows.
  var raw_adj = 0.0;
  if (delta_base > 3.6) {
    raw_adj = max(-1.6 * s, -(delta_base - 3.6) * (s * 0.65));
  } else if (delta_base < -1.4) {
    raw_adj = min(1.4 * s, (-1.4 - delta_base) * (s * 0.55));
  }
  let black_guard = smoothstep(0.0005, 0.005, lum);
  let adj = select(raw_adj, raw_adj * black_guard, raw_adj > 0.0);
  return exposed_rgb * exp2(adj);
}
`;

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
  centerWeighted = false,
  highlightCap = false,
  extractGlare = false,
  compactHighlights = false,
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
  f32[3] = minLogLum;

  // vec4 1: (log_range, inv_log_range, key_value, delta_time)
  f32[4] = logRange;
  f32[5] = 1.0 / logRange;
  f32[6] = Math.max(0.01, Math.min(2.0, keyValue));
  f32[7] = Math.max(0.0, Math.min(1.0, Number.isFinite(deltaTime) ? deltaTime : 1 / 60));

  // Bits 0..4 select reset, center weighting, highlight cap, glare and compact color metering.
  const loByte = Math.round(lo * 255) & 0xff;
  const hiByte = Math.round(hi * 255) & 0xff;
  u32[2] = ((reset ? 1 : 0) | (centerWeighted ? 2 : 0) | (highlightCap ? 4 : 0) |
    (extractGlare ? 8 : 0) | (compactHighlights ? 16 : 0) | (loByte << 8) | (hiByte << 16)) >>> 0;

  f32[8] = Math.max(0.05, minExposure);
  f32[9] = Math.max(f32[8], maxExposure);
  f32[10] = Math.max(0.05, speedUp);
  f32[11] = Math.max(0.05, speedDown);
  return buf;
}

const METER_COLOR_WGSL = /* wgsl */ `
// Test before clamping. An infinite component would otherwise become
// a peak highlight and can drive the whole frame's iris.
fn meter_color(rgb:vec3f) -> vec3f {
  let finite=bitcast<vec3u>(abs(rgb))<vec3u(0x7f800000u);
  return select(vec3f(0),clamp(rgb,vec3f(0),vec3f(65504)),finite);
}
`;
const AUTO_EXPOSURE_PARAMS_WGSL = /* wgsl */ `
${METER_COLOR_WGSL}
struct AutoExposureParams {
  width: u32,
  height: u32,
  flags: u32,        // bits 0..4 as above, bits8..15=lo*255, bits16..23=hi*255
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
  let clean = meter_color(rgb);
  let lum = dot(clean, vec3<f32>(0.2126, 0.7152, 0.0722));
  if (!(lum > 1e-4)) {
    return 0u;
  }
  let log_lum = clamp((log2(lum) - min_log_lum) * inv_log_range, 0.0, 1.0);
  return clamp(u32(round(log_lum * 254.0)) + 1u, 1u, 255u);
}

fn f3d_radial_weight(xy: vec2<u32>, width: u32, height: u32) -> u32 {
  let uv = (vec2<f32>(xy) + vec2<f32>(0.5)) / vec2<f32>(f32(max(width, 1u)), f32(max(height, 1u)));
  let d = (uv - vec2<f32>(0.5)) * 2.0;
  let r2 = min(dot(d, d), 1.3333333);
  return clamp(u32(round(4.0 - 2.25 * r2)), 1u, 4u);
}
`;

/**
 * Pass 1A (Texture-Native): 16x16 workgroup-shared 256-bin log2-luminance histogram
 * directly reading a linear HDR `texture_2d<f32>` (zero storage-buffer copy!).
 */
// Each metering group owns a 16x16 tile. Reduce in place, with disjoint
// writers at each level. Pack all scales in one filterable atlas so the
// display pass needs just one binding pair and no chain of blur passes.
// The two exposure dispatches already visit every tile and then converge
// in a single workgroup. Carry the hot-source moments across that boundary
// in the tail of the existing histogram allocation.
const meterLayout = glare => /* wgsl */ `
struct Meter {
  bins: array<atomic<u32>,256>,
  ${glare ? 'sources: array<vec4f,144>,' : ''}
}
`;

const glareExtraction = /* wgsl */ `
@group(0) @binding(3) var glare_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var glare_filter: sampler;
var<workgroup> highlights: array<vec3f,256>;
var<workgroup> moments: array<vec4f,256>;
fn bright_sample(p:vec2f) -> vec4f {
  let uv=p/vec2f(256,144);
  let size=textureDimensions(hdr_color);
  let s=textureSampleLevel(hdr_color,glare_filter,select(uv,uv.yx,size.y>size.x),0.0);
  let c=meter_color(s.rgb);
  let peak=max(c.r,max(c.g,c.b));
  // Clamp outliers as a single radiance vector to retain the hue of a glint.
  let luma=dot(c,vec3f(0.2126,0.7152,0.0722));
  let light=c*(smoothstep(0.85,2.4,peak)*min(1.0,12.0/max(peak,0.01)));
  // Give a compact emitter priority over its much larger, dimmer reflection.
  let hot=smoothstep(18.0,132.0,luma);
  return vec4f(light,hot*hot)*step(0.999,s.a);
}
fn pack_glare(p:vec2u,i:u32) {
  let q=vec2f(p)+0.5;
  let a=vec2f(0.32,0.32);
  let b=vec2f(a.x,-a.y);
  let s=bright_sample(q+a);
  let t=bright_sample(q-a);
  let u=bright_sample(q+b);
  let v=bright_sample(q-b);
  let light=0.25*(s+t+u+v);
  highlights[i]=light.rgb;
  let center=q-vec2f(128,72);
  let delta=0.25*(a*(s.w-t.w)+b*(u.w-v.w));
  moments[i]=vec4f(center*light.w+delta,
    (dot(center,center)+dot(a,a))*light.w+2.0*dot(center,delta),light.w);
  textureStore(glare_out,p,vec4f(light.rgb,1));
  for(var stride=1u;stride<=4u;stride*=2u){
    workgroupBarrier();
    if(all((p%vec2u(2u*stride))==vec2u(0))){
      let mean=0.25*(highlights[i]+highlights[i+stride]+highlights[i+16u*stride]+highlights[i+17u*stride]);
      highlights[i]=mean;
      moments[i]+=moments[i+stride]+moments[i+16u*stride]+moments[i+17u*stride];
      let offset=vec2u(256,144-144/stride);
      textureStore(glare_out,offset+p/(2u*stride),vec4f(mean,1));
    }
  }
  workgroupBarrier();
  if(i==0u){
    let tile=p/16u;
    var m=moments[0]+moments[8]+moments[128]+moments[136];
    // Hot mass is nonnegative. Reserve -1 for an empty tile. A dim source
    // can scatter even with zero hot mass. All four 8x8 means are sums
    // of nonnegative samples, so no cancellation or brightness cutoff.
    let sum=highlights[0]+highlights[8]+highlights[128]+highlights[136];
    if(all(sum==vec3f(0))){m.w=-1.0;}
    meter.sources[tile.x+16u*tile.y]=m;
  }
}
`;

const resolveSource = /* wgsl */ `
@group(0) @binding(3) var glare_out: texture_storage_2d<rgba16float,write>;
var<workgroup> tiles: array<vec4f,256>;
var<workgroup> support: array<u32,198>; // 16x9 plus a zero border
var<workgroup> emitter: vec3f;
fn resolve_source(i:u32) {
  var m=vec4f(0);
  if(i<144u && (params.flags & 8u)!=0u){
    m=meter.sources[i];
    support[19u+i+2u*(i/16u)]=u32(m.w>=0.0);
    m.w=max(0.0,m.w);
  }
  tiles[i]=m;
  for(var s=64u;s>0u;s/=4u){
    workgroupBarrier();
    if(i<s){tiles[i]+=tiles[i+s]+tiles[i+2u*s]+tiles[i+3u*s];}
  }
  if(i==0u){
    // A bright facade or several separated lights still scatter light,
    // but must never create a diffraction star at their mean position.
    let total=tiles[0];
    let mean=total.xyz/max(total.w,0.00001);
    let variance=max(0.0,mean.z-dot(mean.xy,mean.xy));
    let uv=mean.xy/vec2f(256,144)+0.5;
    let edge=min(uv,1.0-uv);
    // A sub-texel specular glint still contributes to the scatter pyramid.
    // Require a resolved source before adding a separate diffraction star.
    let power=smoothstep(1.0,5.0,total.w)*(1.0-smoothstep(1.0,6.0,variance))
      *smoothstep(0.0,0.065,min(edge.x,edge.y));
    emitter=vec3f(uv,power);
  }
}
fn publish_source(i:u32) {
  if(i<144u){
    // The coarsest level has two texels per tile on each axis. Its cubic
    // footprint reaches at most the adjacent tile, including at corners.
    let tile=vec2u(i%16u,i/16u);
    let first=tile.x+18u*tile.y;
    var lit=0u;
    for(var j=first;j<=first+36u;j+=18u){
      lit|=support[j]|support[j+1u]|support[j+2u];
    }
    // Replicate the emitter in spare space beyond the last packed level
    // (287,125). One load supplies both the star and the spread guard.
    textureStore(glare_out,vec2u(368,135)+tile,vec4f(emitter,f32(lit)));
  }
}
`;

function histogramTextureShader(compact, premultiplied, glare = false) {
  const coord = compact
    ? 'meter_pixel(gid.xy)'
    : 'vec2<i32>(gid.xy)';
  return /* wgsl */ `
${AUTO_EXPOSURE_PARAMS_WGSL}

@group(0) @binding(0) var<uniform> params: AutoExposureParams;
@group(0) @binding(1) var hdr_color: texture_2d<f32>;
${meterLayout(glare)}
@group(0) @binding(2) var<storage, read_write> meter: Meter;

var<workgroup> local_hist: array<atomic<u32>, 256>;
${glare ? glareExtraction : ''}
${compact ? `
// A fixed R2 sequence breaks lock with repeating window and lamp spacing.
// No frame seed: a held view must meter identically after an exposure reset.
fn meter_pixel(p:vec2u)->vec2i{
  let size=textureDimensions(hdr_color);
  let grid=vec2u(params.width,params.height);
  let offset=fract(vec2f(0.5)+f32(p.y*grid.x+p.x)*vec2f(0.754877666,0.569840291));
  let q=vec2u((vec2f(p)+offset)*vec2f(size)/vec2f(grid));
  return vec2i(select(min(q,size-1u),p,grid==size));
}` : ''}

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32,
) {
  atomicStore(&local_hist[lidx], 0u);
  ${glare ? 'if ((params.flags & 8u) != 0u) { pack_glare(gid.xy,lidx); }' : ''}
  workgroupBarrier();

  if (gid.x < params.width && gid.y < params.height) {
    let pixel = textureLoad(hdr_color, ${coord}, 0);
    let rgb = ${premultiplied ? 'pixel.rgb / max(pixel.a, 0.001)' : 'pixel.rgb'};
    let bin = f3d_luma_to_bin(rgb, params.min_log_lum, params.inv_log_lum_range);
    let w = select(1u, f3d_radial_weight(gid.xy, params.width, params.height), (params.flags & 2u) != 0u);
    let weight = ${premultiplied ? 'u32(round(f32(w) * clamp(pixel.a,0.0,1.0) * 16.0))' : 'w'};
    ${compact ? `
    // Adaptation excludes black from all ranks. Reuse that slot to count
    // chromatic highlights that Rec.709 luminance alone underweights.
    // Even at full coverage 256*144*4*16*256 fits in a u32.
    if (bin != 0u) {
      atomicAdd(&local_hist[bin], weight);
      if ((params.flags & 16u) != 0u && params.max_exposure > 1.0) {
        let c = meter_color(rgb);
        let chroma = max(c.r,max(c.g,c.b)) - min(c.r,min(c.g,c.b));
        // Ramp over the last stop of channel separation before linear white.
        // Leave dim colors alone even when most of the frame is saturated.
        let risk = smoothstep(max(0.5, 1.0 / params.max_exposure), 1.0, chroma);
        let count = u32(round(256.0 * f32(weight) * risk));
        if (count > 0u) { atomicAdd(&local_hist[0], count); }
      }
    }` : 'atomicAdd(&local_hist[bin], weight);'}
  }
  workgroupBarrier();

  let count = atomicLoad(&local_hist[lidx]);
  if (count > 0u) {
    atomicAdd(&meter.bins[lidx], count);
  }
}
`;
}
export const AUTO_EXPOSURE_HISTOGRAM_TEX_WGSL = histogramTextureShader(false, false);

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
    let w = select(1u, f3d_radial_weight(gid.xy, params.width, params.height), (params.flags & 2u) != 0u);
    atomicAdd(&local_hist[bin], w);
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
function adaptationShader(glare, compact = false) {
  return /* wgsl */ `
${AUTO_EXPOSURE_PARAMS_WGSL}
${meterLayout(glare)}

@group(0) @binding(0) var<uniform> params: AutoExposureParams;
@group(0) @binding(1) var<storage, read_write> meter: Meter;
@group(0) @binding(2) var<storage, read_write> exposure_state: vec4<f32>;
${glare ? resolveSource : ''}

var<workgroup> bin_counts: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_index) lidx: u32) {
  let c = atomicExchange(&meter.bins[lidx], 0u);
  bin_counts[lidx] = c;
  ${glare ? 'resolve_source(lidx);' : ''}
  workgroupBarrier();
  ${glare ? 'publish_source(lidx);' : ''}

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
    !(prev_exp_raw > 0.0) || reset${compact ? ' || bitcast<u32>(prev_exp_raw) >= 0x7f800000u' : ''},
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
  // A single percentile jumps between the wall and a lamp as the camera
  // pans. Meter the coverage of bright surfaces over a band of ranks. Ignore
  // the hottest half percent and bound each sample by the iris travel.
  let bright_lo = f32(total_active) * 0.96;
  let bright_hi = f32(total_active) * 0.995;
  let shoulder = log2(2.8);
  let dimmest = shoulder - log2(params.max_exposure);
  let brightest = shoulder - log2(params.min_exposure);
  let protect = (params.flags & 4u) != 0u;

  var accum_count = 0.0;
  var weighted_sum = 0.0;
  var kept_count = 0.0;
  var highlight_sum = 0.0;
  for (var i: u32 = 1u; i < 256u; i = i + 1u) {
    let cnt = f32(bin_counts[i]);
    if (cnt <= 0.0) { continue; }
    let start_c = accum_count;
    let end_c = accum_count + cnt;
    accum_count = end_c;
    let t = f32(i - 1u) / 254.0;
    let bin_log_lum = params.min_log_lum + t * params.log_range;
    if (protect && end_c > bright_lo && start_c < bright_hi) {
      let covered = min(end_c, bright_hi) - max(start_c, bright_lo);
      highlight_sum += covered * clamp(bin_log_lum, dimmest, brightest);
    }
    let keep_lo = max(start_c, lo_cut);
    let keep_hi = min(end_c, hi_cut);
    let kept = max(keep_hi - keep_lo, 0.0);
    if (kept > 0.0) {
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
  var raw_target_exp = params.key_value / avg_luma;
  if (protect) {
    let highlight_ev = highlight_sum / (bright_hi - bright_lo);
    raw_target_exp = min(raw_target_exp, exp2(shoulder - highlight_ev));
    // Close only the additional boost over the same 0.5%..4% coverage
    // band as the luminance guard. A single glint leaves exposure alone.
    if ((params.flags & 16u) != 0u && bin_counts[0] > 0u) {
      let coverage = f32(bin_counts[0]) / (256.0 * f32(total_active));
      let boost = 1.0 - smoothstep(0.005, 0.04, coverage);
      raw_target_exp = min(raw_target_exp, exp2(boost * log2(params.max_exposure)));
    }
  }
  let target_exp = clamp(raw_target_exp, params.min_exposure, params.max_exposure);
  let rate = select(params.speed_down, params.speed_up, target_exp >= prev_exp);
  let blend = select(1.0 - exp(-params.delta_time * rate), 1.0, reset);
  ${compact ? `// Move the automatic forward iris in stops. Preserve exact gain on
  // holds and cuts, and bound round-off at the end of a transition.
  var adapted_exp = prev_exp;
  if (reset || blend >= 1.0) {
    adapted_exp = target_exp;
  } else if (blend > 0.0 && target_exp != prev_exp) {
    let gain = exp2(mix(log2(prev_exp), log2(target_exp), blend));
    adapted_exp = clamp(gain, min(prev_exp, target_exp), max(prev_exp, target_exp));
  }` : 'let adapted_exp = clamp(mix(prev_exp, target_exp, blend), params.min_exposure, params.max_exposure);'}
  let ev100 = log2(max(avg_luma * (100.0 / 12.5), 1e-4));

  exposure_state = vec4<f32>(adapted_exp, avg_luma, ev100, f32(total_active));
}
`;
}
export const AUTO_EXPOSURE_ADAPT_WGSL = adaptationShader(false);

// Quarter-Res 64x36x32 Homogeneous Bilateral-Grid Splat (zero atomics, 40 workgroups total!)
const BILATERAL_GRID_SPLAT_WGSL = /* wgsl */ `
${METER_COLOR_WGSL}
struct BilateralSplatParams {
  width: u32,
  height: u32,
  grid_w: u32,
  grid_h: u32,
  min_log: f32,
  inv_log_range: f32,
  _pad0: f32,
  _pad1: f32,
}

@group(0) @binding(0) var<uniform> bp: BilateralSplatParams;
@group(0) @binding(1) var hdr_color: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> auto_exp: vec4<f32>;
@group(0) @binding(3) var dst_grid: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= bp.grid_w || gid.y >= bp.grid_h) { return; }
  var bins_num: array<f32, 32>;
  var bins_den: array<f32, 32>;
  for (var z: u32 = 0u; z < 32u; z = z + 1u) {
    bins_num[z] = 0.0;
    bins_den[z] = 0.0;
  }
  let exp_mult = clamp(auto_exp.x, 0.0625, 16.0);
  let x0 = (f32(gid.x) / f32(bp.grid_w)) * f32(bp.width);
  let y0 = (f32(gid.y) / f32(bp.grid_h)) * f32(bp.height);
  let sx = f32(bp.width) / f32(bp.grid_w);
  let sy = f32(bp.height) / f32(bp.grid_h);
  let max_px = vec2<i32>(i32(bp.width) - 1, i32(bp.height) - 1);

  for (var j: u32 = 0u; j < 4u; j = j + 1u) {
    let py = clamp(i32(floor(y0 + ((f32(j) + 0.5) * 0.25) * sy)), 0, max_px.y);
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
      let px = clamp(i32(floor(x0 + ((f32(i) + 0.5) * 0.25) * sx)), 0, max_px.x);
      let rgb = meter_color(textureLoad(hdr_color, vec2<i32>(px, py), 0).rgb) * exp_mult;
      let lum = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
      if (!(lum > 1e-5)) { continue; }
      let log_l = clamp(log2(lum), bp.min_log, bp.min_log + 1.0 / max(bp.inv_log_range, 1e-5));
      let zf = clamp((log_l - bp.min_log) * bp.inv_log_range, 0.0, 1.0) * 31.0;
      let z0 = min(u32(floor(zf)), 31u);
      let z1 = min(z0 + 1u, 31u);
      let frac = zf - f32(z0);
      let w0 = 1.0 - frac;
      bins_num[z0] += log_l * w0;
      bins_den[z0] += w0;
      bins_num[z1] += log_l * frac;
      bins_den[z1] += frac;
    }
  }
  for (var z: u32 = 0u; z < 32u; z = z + 1u) {
    textureStore(dst_grid, vec3<i32>(i32(gid.x), i32(gid.y), i32(z)), vec4<f32>(bins_num[z], bins_den[z], 0.0, 1.0));
  }
}
`;

// Separable 5-tap Gaussian [1, 4, 6, 4, 1]/16 3D bilateral grid blur along X, Y, or Z
const BILATERAL_GRID_BLUR_WGSL = /* wgsl */ `
struct BilateralBlurParams {
  axis: u32,
  grid_w: u32,
  grid_h: u32,
  grid_d: u32,
}

@group(0) @binding(0) var<uniform> bb: BilateralBlurParams;
@group(0) @binding(1) var src_grid: texture_3d<f32>;
@group(0) @binding(2) var dst_grid: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= bb.grid_w || gid.y >= bb.grid_h || gid.z >= bb.grid_d) { return; }
  let dims = vec3<i32>(i32(bb.grid_w) - 1, i32(bb.grid_h) - 1, i32(bb.grid_d) - 1);
  let step_v = select(
    select(vec3<i32>(0, 0, 1), vec3<i32>(0, 1, 0), bb.axis == 1u),
    vec3<i32>(1, 0, 0),
    bb.axis == 0u,
  );
  let p = vec3<i32>(i32(gid.x), i32(gid.y), i32(gid.z));
  let w = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
  var acc = vec2<f32>(0.0, 0.0);
  for (var k: i32 = -2; k <= 2; k = k + 1) {
    let c = clamp(p + step_v * k, vec3<i32>(0, 0, 0), dims);
    acc += textureLoad(src_grid, c, 0).rg * w[k + 2];
  }
  textureStore(dst_grid, p, vec4<f32>(acc.x, acc.y, 0.0, 1.0));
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
  centerWeighted = false,
  highlightCap = false,
  localExposure = false,
  localExposureStrength = 0.35,
  compactMeter = false,
  premultiplied = false,
  sensorGlare = false,
  checkLive,
} = {}, bloomWgsl = null) {
  const compact = compactMeter && !bloomWgsl && !localExposure;
  const glare = compact && sensorGlare && typeof device.createSampler === 'function';
  const histTexMod = device.createShaderModule({
    label: 'f3d-auto-exposure-hist-tex',
    code: bloomWgsl ? bloomWgsl + AUTO_EXPOSURE_HISTOGRAM_TEX_WGSL.replace(
      'textureLoad(hdr_color, vec2<i32>(gid.xy), 0)', 'f3d_bloom_pixel(hdr_color, vec2<i32>(gid.xy))',
    ) : compact ? histogramTextureShader(true, premultiplied, glare) : AUTO_EXPOSURE_HISTOGRAM_TEX_WGSL,
  });
  const histBufMod = device.createShaderModule({
    label: 'f3d-auto-exposure-hist-buf',
    code: AUTO_EXPOSURE_HISTOGRAM_BUF_WGSL,
  });
  const adaptMod = device.createShaderModule({
    label: 'f3d-auto-exposure-adapt',
    code: compact ? adaptationShader(glare, true) : AUTO_EXPOSURE_ADAPT_WGSL,
  });

  const wantLocalExp = localExposure === true && typeof device.createTexture === 'function' && typeof device.createSampler === 'function';
  const [histTexPipe, histBufPipe, adaptPipe, splatPipe, blurPipe] = await Promise.all([
    device.createComputePipelineAsync({layout: 'auto', compute: {module: histTexMod, entryPoint: 'main'}}),
    device.createComputePipelineAsync({layout: 'auto', compute: {module: histBufMod, entryPoint: 'main'}}),
    device.createComputePipelineAsync({layout: 'auto', compute: {module: adaptMod, entryPoint: 'main'}}),
    ...(wantLocalExp ? [
      device.createComputePipelineAsync({
        label: 'f3d-local-exp-splat',
        layout: 'auto',
        compute: {module: device.createShaderModule({label: 'f3d-local-exp-splat', code: BILATERAL_GRID_SPLAT_WGSL}), entryPoint: 'main'},
      }),
      device.createComputePipelineAsync({
        label: 'f3d-local-exp-blur',
        layout: 'auto',
        compute: {module: device.createShaderModule({label: 'f3d-local-exp-blur', code: BILATERAL_GRID_BLUR_WGSL}), entryPoint: 'main'},
      }),
    ] : []),
  ]);

  checkLive?.();
  return allocateVisualResources(device, fixed => prepareExposure(device, fixed, {
    withBloom: Boolean(bloomWgsl),
    histTexPipe, histBufPipe, adaptPipe, splatPipe, blurPipe, glare, compact, wantLocalExp,
    minLogLum, maxLogLum, keyValue, minExposure, maxExposure, speedUp, speedDown,
    lowPercent, highPercent, centerWeighted, highlightCap, localExposureStrength,
  }));
}

function prepareExposure(device, fixed, {
  withBloom,
  histTexPipe, histBufPipe, adaptPipe, splatPipe, blurPipe, glare, compact, wantLocalExp,
  minLogLum, maxLogLum, keyValue, minExposure, maxExposure, speedUp, speedDown,
  lowPercent, highPercent, centerWeighted, highlightCap, localExposureStrength,
}) {
  const atlas = glare ? fixed.texture({label:'F3D sensor glare', size:[384,144],
    format:'rgba16float', usage: 8 | 4}) : null;
  const glareAtlas = atlas ? {view:atlas.createView(), sampler:device.createSampler({minFilter:'linear',magFilter:'linear'})} : null;
  const histogramBuffer = fixed.buffer({
    label: 'f3d-auto-exposure-hist',
    size: AUTO_EXPOSURE_HISTOGRAM_BINS * 4 + (glare ? 144 * 16 : 0),
    usage: 128 | 8, // STORAGE | COPY_DST
  });
  const stateBuffer = fixed.buffer({
    label: 'f3d-auto-exposure-state',
    size: AUTO_EXPOSURE_STATE_BYTES,
    usage: 128 | 8 | 4, // STORAGE | COPY_DST | COPY_SRC
  });
  device.queue.writeBuffer(histogramBuffer, 0, new Uint32Array(AUTO_EXPOSURE_HISTOGRAM_BINS));
  device.queue.writeBuffer(stateBuffer, 0, new Float32Array([1.0, 0.18, 0.0, 0.0]));

  // Optional 64x36x32 rgba16float 3D bilateral grid (~1.18 MB total across ping-pong A/B)
  let bilateralTexA = null, bilateralTexB = null, bilateralViewA = null, bilateralViewB = null;
  let bilateralSampler = null;
  const blurUniformBufs = [];
  let blurBgX = null, blurBgY = null, blurBgZ = null;
  const bilateralBytes = wantLocalExp ? 2 * BILATERAL_GRID_W * BILATERAL_GRID_H * BILATERAL_GRID_D * 8 : 0;
  if (wantLocalExp) {
    const TEX_3D_USAGE = (globalThis.GPUTextureUsage?.TEXTURE_BINDING ?? 0x04) | (globalThis.GPUTextureUsage?.STORAGE_BINDING ?? 0x08);
    bilateralTexA = fixed.texture({
      label: 'f3d-local-exp-grid-a',
      dimension: '3d',
      size: [BILATERAL_GRID_W, BILATERAL_GRID_H, BILATERAL_GRID_D],
      format: 'rgba16float',
      usage: TEX_3D_USAGE,
    });
    bilateralTexB = fixed.texture({
      label: 'f3d-local-exp-grid-b',
      dimension: '3d',
      size: [BILATERAL_GRID_W, BILATERAL_GRID_H, BILATERAL_GRID_D],
      format: 'rgba16float',
      usage: TEX_3D_USAGE,
    });
    bilateralViewA = bilateralTexA.createView({dimension: '3d'});
    bilateralViewB = bilateralTexB.createView({dimension: '3d'});
    bilateralSampler = device.createSampler({
      label: 'f3d-local-exp-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });
    for (let axis = 0; axis < 3; axis++) {
      const b = fixed.buffer({label: `f3d-local-exp-blur-u-${axis}`, size: 16, usage: 64 | 8});
      device.queue.writeBuffer(b, 0, new Uint32Array([axis, BILATERAL_GRID_W, BILATERAL_GRID_H, BILATERAL_GRID_D]));
      blurUniformBufs.push(b);
    }
    const blurLayout = blurPipe.getBindGroupLayout(0);
    blurBgX = device.createBindGroup({
      layout: blurLayout,
      entries: [
        {binding: 0, resource: {buffer: blurUniformBufs[0]}},
        {binding: 1, resource: bilateralViewA},
        {binding: 2, resource: bilateralViewB},
      ],
    });
    blurBgY = device.createBindGroup({
      layout: blurLayout,
      entries: [
        {binding: 0, resource: {buffer: blurUniformBufs[1]}},
        {binding: 1, resource: bilateralViewB},
        {binding: 2, resource: bilateralViewA},
      ],
    });
    blurBgZ = device.createBindGroup({
      layout: blurLayout,
      entries: [
        {binding: 0, resource: {buffer: blurUniformBufs[2]}},
        {binding: 1, resource: bilateralViewA},
        {binding: 2, resource: bilateralViewB},
      ],
    });
  }

  // Histogram and adaptation are ordered GPU effects. Queue-written
  // parameters need their own slots even when reset() restarts frameCount.
  const uniforms = createVisualUniformSlots(() => fixed.group(() => {
    const uniformBuffer = fixed.buffer({
      label: 'f3d-auto-exposure-u', size: AUTO_EXPOSURE_UNIFORM_BYTES, usage: 64 | 8,
    });
    const splatUniformBuf = wantLocalExp
      ? fixed.buffer({label: 'f3d-local-exp-splat-u', size: 32, usage: 64 | 8})
      : null;
    const adaptBindGroup = device.createBindGroup({
      layout: adaptPipe.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: uniformBuffer}},
        {binding: 1, resource: {buffer: histogramBuffer}},
        {binding: 2, resource: {buffer: stateBuffer}},
        ...(glareAtlas ? [{binding: 3, resource: glareAtlas.view}] : []),
      ],
    });
    return {uniformBuffer, splatUniformBuf, adaptBindGroup, input: null, pipeline: null, histBg: null, splatInput: null, splatBg: null};
  }));

  let disposed = false;
  let lastTimestamp = null;
  let frameCount = 0;
  const MAP_READ = globalThis.GPUBufferUsage?.MAP_READ ?? 1;
  const COPY_DST_FLAG = globalThis.GPUBufferUsage?.COPY_DST ?? 8;
  const probeReadBuf = typeof device.createBuffer === 'function'
    ? fixed.buffer({
        label: 'f3d-auto-exposure-probe-read',
        size: AUTO_EXPOSURE_STATE_BYTES,
        usage: COPY_DST_FLAG | MAP_READ,
      })
    : null;
  let probePendingCopy = false;
  let probeInFlight = false;
  let probeCopyFrame = 0;
  let prevProbeFrame = -1;
  let prevAdaptedExp = null;
  let lastEvDelta = 0.0;
  let probeSamples = 0;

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

  function dispatchCommon(commandEncoder, pipeline, input, {
    width,
    height,
    bloom,
    deltaTime,
    timestamp,
    reset = frameCount === 0,
    keyValue: kv = keyValue,
    minExposure: minE = minExposure,
    maxExposure: maxE = maxExposure,
    speedUp: su = speedUp,
    speedDown: sd = speedDown,
    centerWeighted: cw = centerWeighted,
    highlightCap: hc = highlightCap,
    glareEnabled = true,
  }) {
    if (disposed) throw new Error('AUTO_EXPOSURE_DISPOSED: Auto-exposure owner is disposed');
    const slot = uniforms.next(commandEncoder);
    const {uniformBuffer, adaptBindGroup} = slot;
    const dt = computeDt(timestamp, deltaTime);
    const extractGlare = Boolean(glareEnabled && pipeline === histTexPipe && glareAtlas);
    // Bound histogram and glare work independently of canvas resolution.
    if (compact && pipeline === histTexPipe) {
      width = Math.min(width, 256);
      height = Math.min(height, 144);
    }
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
        centerWeighted: cw,
        highlightCap: hc,
        extractGlare,
        compactHighlights: compact && pipeline === histTexPipe && hc,
      }),
    );
    if (input !== slot.input || pipeline !== slot.pipeline || bloom !== slot.bloom) {
      slot.histBg = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: uniformBuffer}},
          {binding: 1, resource: pipeline === histTexPipe ? input.createView() : {buffer: input}},
          {binding: 2, resource: {buffer: histogramBuffer}},
          ...(pipeline === histTexPipe && glareAtlas ? [
            {binding: 3, resource: glareAtlas.view}, {binding: 4, resource: glareAtlas.sampler},
          ] : []),
          ...(pipeline === histTexPipe && withBloom ? [
            {binding: 3, resource: bloom.view},
            {binding: 4, resource: {buffer: bloom.uniform}},
          ] : []),
        ],
      });
      slot.input = input;
      slot.bloom = bloom;
      slot.pipeline = pipeline;
    }
    const pass1 = commandEncoder.beginComputePass({label: 'f3d-auto-exposure-hist'});
    pass1.setPipeline(pipeline);
    pass1.setBindGroup(0, slot.histBg);
    if (extractGlare) pass1.dispatchWorkgroups(16, 9, 1);
    else pass1.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16), 1);
    pass1.end();

    const pass2 = commandEncoder.beginComputePass({label: 'f3d-auto-exposure-adapt'});
    pass2.setPipeline(adaptPipe);
    pass2.setBindGroup(0, adaptBindGroup);
    pass2.dispatchWorkgroups(1, 1, 1);
    pass2.end();

    let passesDispatched = 2;
    if (wantLocalExp && pipeline === histTexPipe) {
      const sAb = new ArrayBuffer(32);
      new Uint32Array(sAb, 0, 4).set([width >>> 0, height >>> 0, BILATERAL_GRID_W, BILATERAL_GRID_H]);
      new Float32Array(sAb, 16, 4).set([BILATERAL_MIN_LOG_LUM, 1.0 / (BILATERAL_MAX_LOG_LUM - BILATERAL_MIN_LOG_LUM), 0, 0]);
      device.queue.writeBuffer(slot.splatUniformBuf, 0, sAb);
      if (slot.splatInput !== input) {
        slot.splatBg = device.createBindGroup({
          layout: splatPipe.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: {buffer: slot.splatUniformBuf}},
            {binding: 1, resource: input.createView()},
            {binding: 2, resource: {buffer: stateBuffer}},
            {binding: 3, resource: bilateralViewA},
          ],
        });
        slot.splatInput = input;
      }
      const pSplat = commandEncoder.beginComputePass({label: 'f3d-local-exp-splat'});
      pSplat.setPipeline(splatPipe);
      pSplat.setBindGroup(0, slot.splatBg);
      pSplat.dispatchWorkgroups(Math.ceil(BILATERAL_GRID_W / 8), Math.ceil(BILATERAL_GRID_H / 8), 1);
      pSplat.end();

      const wx = Math.ceil(BILATERAL_GRID_W / 8);
      const wy = Math.ceil(BILATERAL_GRID_H / 4);
      const wz = Math.ceil(BILATERAL_GRID_D / 4);
      for (const [lbl, bg] of [['x', blurBgX], ['y', blurBgY], ['z', blurBgZ]]) {
        const pb = commandEncoder.beginComputePass({label: `f3d-local-exp-blur-${lbl}`});
        pb.setPipeline(blurPipe);
        pb.setBindGroup(0, bg);
        pb.dispatchWorkgroups(wx, wy, wz);
        pb.end();
      }
      passesDispatched += 4;
    }

    frameCount += 1;
    return {stateBuffer, localExposureView: bilateralViewB, passesDispatched};
  }

  return Object.freeze({
    get disposed() { return disposed; },
    get stateBuffer() { return stateBuffer; },
    get glareAtlas() { return disposed ? null : glareAtlas; },
    get localExposureEnabled() { return wantLocalExp; },
    get localExposureStrength() { return wantLocalExp ? localExposureStrength : 0; },
    get localExposureView() { return bilateralViewB; },
    get localExposureSampler() { return bilateralSampler; },
    get frameCount() { return frameCount; },
    get lastEvDelta() { return lastEvDelta; },
    get exposureConverged() { return probeSamples < 1 ? true : Math.abs(lastEvDelta) < 1e-3; },
    encodeConvergenceProbe(commandEncoder) {
      if (disposed || !probeReadBuf || probeInFlight || probePendingCopy || typeof commandEncoder?.copyBufferToBuffer !== 'function') return false;
      commandEncoder.copyBufferToBuffer(stateBuffer, 0, probeReadBuf, 0, AUTO_EXPOSURE_STATE_BYTES);
      probeCopyFrame = frameCount;
      probePendingCopy = true;
      return true;
    },
    pollConvergenceProbe() {
      if (disposed || !probeReadBuf || !probePendingCopy || probeInFlight || typeof probeReadBuf.mapAsync !== 'function') return;
      const sampleFrame = probeCopyFrame;
      probePendingCopy = false;
      probeInFlight = true;
      probeReadBuf.mapAsync(MAP_READ).then(() => {
        if (disposed) {
          try { probeReadBuf.unmap(); } catch {}
          probeInFlight = false;
          return;
        }
        const f32 = new Float32Array(probeReadBuf.getMappedRange());
        const adapted = f32[0];
        probeReadBuf.unmap();
        probeInFlight = false;
        if (Number.isFinite(adapted) && adapted > 1e-6) {
          if (prevAdaptedExp !== null && prevAdaptedExp > 1e-6) {
            const frameSpan = Math.max(1, sampleFrame - prevProbeFrame);
            lastEvDelta = Math.abs(Math.log2(adapted / prevAdaptedExp)) / frameSpan;
          } else {
            lastEvDelta = 0.0;
          }
          prevAdaptedExp = adapted;
          prevProbeFrame = sampleFrame;
          probeSamples += 1;
        }
      }).catch(() => {
        probeInFlight = false;
      });
    },
    get allocatedBytes() {
      return disposed ? 0 : uniforms.slots.length * (AUTO_EXPOSURE_UNIFORM_BYTES + (wantLocalExp ? 32 : 0)) + AUTO_EXPOSURE_HISTOGRAM_BINS * 4 + AUTO_EXPOSURE_STATE_BYTES + bilateralBytes + (atlas ? 384*144*8 : 0);
    },
    dispatchTexture(commandEncoder, hdrTexture, opts = {}) {
      const width = opts.width ?? hdrTexture.width;
      const height = opts.height ?? hdrTexture.height;
      return dispatchCommon(commandEncoder, histTexPipe, hdrTexture, {...opts, width, height});
    },
    dispatchBuffer(commandEncoder, hdrBuffer, opts) {
      return dispatchCommon(commandEncoder, histBufPipe, hdrBuffer, opts);
    },
    reset() {
      frameCount = 0;
      lastTimestamp = null;
      prevAdaptedExp = null;
      prevProbeFrame = -1;
      lastEvDelta = 0.0;
      probeSamples = 0;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      fixed.destroy();
      uniforms.slots.length = 0;
      blurUniformBufs.length = 0;
    },
  });
}
