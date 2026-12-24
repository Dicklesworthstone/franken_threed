/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) Feature-Gated `shader-f16`
 * VQ Pass Variants & Post-Measurement Adaptive Scaling Governor (`F3D-VQ2.15`).
 *
 * 1. `shader-f16` VQ Kernel Variants:
 *    - Activates ONLY when `device.features.has('shader-f16')` is true (and not opted out).
 *    - Executes bandwidth/ALU-bound color & filter passes (Dual-Kawase Karis Bloom, TSR YCoCg
 *      neighborhood/resolve, SSGI temporal accumulation, bilateral upsample) in `f16` /
 *      `vec3<f16>` / `vec4<f16>` while keeping world/view positions, depth linearization,
 *      UV coordinates, and velocity strictly `f32`!
 *    - Clamps HDR inputs strictly inside `[0, 65000]` before narrowing to `f16` so half-float
 *      arithmetic never overflows `65504` into `Inf`/`NaN`.
 *
 * 2. Post-Measurement Adaptive Scaling Governor:
 *    - NEVER reads privacy-redacted `adapter.info.device` strings or GPU product lookup tables.
 *    - STRICTLY disabled under `--visual-preset parity` (`enabled: false, active: false`).
 *    - Strictly driven by live measured GPU timestamp samples (`totalNs`, `nominalQuantizationUs`,
 *      `unavailable`): automatically gates off reactive fine-tuning when timestamps are absent or
 *      when coarse quantization (e.g. 100 us Dawn grid) could destabilize tight budgets.
 *    - Conservative PI/hysteresis controller with minimum dwell (`>= 15` frames) adjusting knobs
 *      in strict perceptual order:
 *        Tier 0..9 : TSR `renderScale` in `[1.00 .. 0.55]` (0.05 steps, 0 reallocations via VQ2.13)
 *        Tier 10   : SSR roughness cutoff tightening
 *        Tier 11   : SSGI slice/step reduction
 *        Tier 12   : halve active probe relighting batches, retain shadow resolution
 *    - Records full `scaleHistogram` and `tierChanges` log in `renderer.info.f3d.visualPreset.governor`
 *      (Honesty Rule #7: never silent quality or resolution reduction!).
 */

export const VQ_F16_GOVERNOR_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  usesAdapterDeviceLookupTable: false,
  minDwellFrames: 15,
  defaultTargetFrameMs: 16.67,
  presets: Object.freeze(['studio', 'cinematic']),
});

/**
 * Returns true iff `shader-f16` is permitted by caller override AND actually negotiated
 * on the live `GPUDevice`. Strictly false under `parity` or when device lacks `shader-f16`.
 */
export function resolveShaderF16Enabled(device, override = 'auto', { isParity = false } = {}) {
  if (isParity) return false;
  if (override === false || override === 'off' || override === 'f32') return false;
  return Boolean(device?.features?.has?.('shader-f16'));
}

/**
 * Feature-gated `enable f16;` Dual-Kawase Karis HDR bloom shader.
 * Coordinates, lookups and the HDR Karis reduction use f32. Sample colors,
 * the bright pass, downsample and tent upsample use half precision.
 */
export function dualKawaseF16Wgsl(nativeFiltering = false) {
  return /* wgsl */ `
enable f16;

struct BloomInfo { threshold: f32, knee: f32, strength: f32, levels: u32 }
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> info: BloomInfo;

@vertex fn vertex_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

${nativeFiltering ? /* wgsl */ `
@group(0) @binding(2) var bloom_linear: sampler;

fn sample_bilinear_h(img: texture_2d<f32>, uv: vec2<f32>) -> vec3<f16> {
  let raw = textureSampleLevel(img, bloom_linear, uv, 0.0).rgb;
  return vec3<f16>(clamp(raw, vec3<f32>(0.0), vec3<f32>(65000.0)));
}
` : /* wgsl */ `
fn pixel_h(image: texture_2d<f32>, p: vec2<i32>) -> vec3<f16> {
  let raw = textureLoad(image, clamp(p, vec2<i32>(0), vec2<i32>(textureDimensions(image)) - vec2<i32>(1)), 0).rgb;
  return vec3<f16>(clamp(raw, vec3<f32>(0.0), vec3<f32>(65000.0)));
}

fn sample_bilinear_h(img: texture_2d<f32>, uv: vec2<f32>) -> vec3<f16> {
  let dims = vec2<f32>(textureDimensions(img));
  let q = uv * dims - vec2<f32>(0.5);
  let lo = vec2<i32>(floor(q));
  let fx = f16(fract(q.x));
  let fy = f16(fract(q.y));
  return mix(
    mix(pixel_h(img, lo), pixel_h(img, lo + vec2<i32>(1, 0)), fx),
    mix(pixel_h(img, lo + vec2<i32>(0, 1)), pixel_h(img, lo + vec2<i32>(1, 1)), fx),
    fy,
  );
}
`}

fn f3d_luma_h(c: vec3<f16>) -> f16 {
  return dot(max(c, vec3<f16>(0.0h)), vec3<f16>(0.2126h, 0.7152h, 0.0722h));
}

fn karis_avg4_h(a: vec3<f16>, b: vec3<f16>, c: vec3<f16>, d: vec3<f16>) -> vec3<f32> {
  // Compute reciprocal Karis weights in f32 so extreme HDR emitters (>16k nits) never
  // suffer f16 subnormal flush-to-zero black holes while keeping taps and blending in f16.
  let wa = 1.0 / (1.0 + f32(f3d_luma_h(a)));
  let wb = 1.0 / (1.0 + f32(f3d_luma_h(b)));
  let wc = 1.0 / (1.0 + f32(f3d_luma_h(c)));
  let wd = 1.0 / (1.0 + f32(f3d_luma_h(d)));
  let sum_w = max(wa + wb + wc + wd, 1e-6);
  let num = vec3<f32>(a) * wa + vec3<f32>(b) * wb + vec3<f32>(c) * wc + vec3<f32>(d) * wd;
  return clamp(num / sum_w, vec3<f32>(0.0), vec3<f32>(65000.0));
}

fn bright_h(color: vec3<f16>) -> vec3<f16> {
  let c = max(color, vec3<f16>(0.0h));
  let lum = f32(f3d_luma_h(c));
  var soft = 0.0;
  if (info.knee > 0.0) {
    let x = clamp(lum - info.threshold + info.knee, 0.0, 2.0 * info.knee);
    soft = (x * x) / (4.0 * info.knee);
  }
  let scale = f16(clamp(max(lum - info.threshold, soft) / max(lum, 1e-5), 0.0, 1.0));
  return c * scale;
}

override extract_scale: f32 = 1.0;
@fragment fn karis_extract_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  let dst_dims = max(vec2<f32>(textureDimensions(source)) * 0.5, vec2<f32>(1.0));
  let uv = p.xy / dst_dims;
  let t = 1.0 / vec2<f32>(textureDimensions(source));
  let a = bright_h(sample_bilinear_h(source, uv + vec2<f32>(-2.0, -2.0) * t));
  let b = bright_h(sample_bilinear_h(source, uv + vec2<f32>( 0.0, -2.0) * t));
  let c = bright_h(sample_bilinear_h(source, uv + vec2<f32>( 2.0, -2.0) * t));
  let d = bright_h(sample_bilinear_h(source, uv + vec2<f32>(-1.0, -1.0) * t));
  let e = bright_h(sample_bilinear_h(source, uv + vec2<f32>( 1.0, -1.0) * t));
  let f = bright_h(sample_bilinear_h(source, uv + vec2<f32>(-2.0,  0.0) * t));
  let g = bright_h(sample_bilinear_h(source, uv));
  let h = bright_h(sample_bilinear_h(source, uv + vec2<f32>( 2.0,  0.0) * t));
  let i = bright_h(sample_bilinear_h(source, uv + vec2<f32>(-1.0,  1.0) * t));
  let j = bright_h(sample_bilinear_h(source, uv + vec2<f32>( 1.0,  1.0) * t));
  let k = bright_h(sample_bilinear_h(source, uv + vec2<f32>(-2.0,  2.0) * t));
  let l = bright_h(sample_bilinear_h(source, uv + vec2<f32>( 0.0,  2.0) * t));
  let m = bright_h(sample_bilinear_h(source, uv + vec2<f32>( 2.0,  2.0) * t));

  let g0 = karis_avg4_h(d, e, i, j);
  let g1 = karis_avg4_h(a, b, f, g);
  let g2 = karis_avg4_h(b, c, g, h);
  let g3 = karis_avg4_h(f, g, k, l);
  let g4 = karis_avg4_h(g, h, l, m);

  // Keep the reduction in f32. Four bright taps can exceed 65504 before weighting.
  let color = g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
  return vec4<f32>(color * extract_scale, 1.000732421875);
}

@fragment fn kawase_downsample_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  let dst_dims = max(vec2<f32>(textureDimensions(source)) * 0.5, vec2<f32>(1.0));
  let uv = p.xy / dst_dims;
  let t = 1.0 / vec2<f32>(textureDimensions(source));
  let a = sample_bilinear_h(source, uv + vec2<f32>(-2.0, -2.0) * t);
  let b = sample_bilinear_h(source, uv + vec2<f32>( 0.0, -2.0) * t);
  let c = sample_bilinear_h(source, uv + vec2<f32>( 2.0, -2.0) * t);
  let d = sample_bilinear_h(source, uv + vec2<f32>(-1.0, -1.0) * t);
  let e = sample_bilinear_h(source, uv + vec2<f32>( 1.0, -1.0) * t);
  let f = sample_bilinear_h(source, uv + vec2<f32>(-2.0,  0.0) * t);
  let g = sample_bilinear_h(source, uv);
  let h = sample_bilinear_h(source, uv + vec2<f32>( 2.0,  0.0) * t);
  let i = sample_bilinear_h(source, uv + vec2<f32>(-1.0,  1.0) * t);
  let j = sample_bilinear_h(source, uv + vec2<f32>( 1.0,  1.0) * t);
  let k = sample_bilinear_h(source, uv + vec2<f32>(-2.0,  2.0) * t);
  let l = sample_bilinear_h(source, uv + vec2<f32>( 0.0,  2.0) * t);
  let m = sample_bilinear_h(source, uv + vec2<f32>( 2.0,  2.0) * t);
  var color = g * 0.125h;
  color += a * 0.03125h + c * 0.03125h + k * 0.03125h + m * 0.03125h;
  color += b * 0.0625h + f * 0.0625h + h * 0.0625h + l * 0.0625h;
  color += d * 0.125h + e * 0.125h + i * 0.125h + j * 0.125h;
  return vec4<f32>(min(max(vec3<f32>(color), vec3<f32>(0.0)), vec3<f32>(65504.0)), 1.0);
}

@fragment fn kawase_upsample_tent_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  let src_dims = vec2<f32>(textureDimensions(source));
  let dst_dims = max(src_dims * 2.0, vec2<f32>(1.0));
  let uv = p.xy / dst_dims;
  let t = 1.0 / src_dims;
  var color = sample_bilinear_h(source, uv + vec2<f32>(-1.0, -1.0) * t) * 0.0625h;
  color += sample_bilinear_h(source, uv + vec2<f32>( 0.0, -1.0) * t) * 0.125h;
  color += sample_bilinear_h(source, uv + vec2<f32>( 1.0, -1.0) * t) * 0.0625h;
  color += sample_bilinear_h(source, uv + vec2<f32>(-1.0,  0.0) * t) * 0.125h;
  color += sample_bilinear_h(source, uv) * 0.25h;
  color += sample_bilinear_h(source, uv + vec2<f32>( 1.0,  0.0) * t) * 0.125h;
  color += sample_bilinear_h(source, uv + vec2<f32>(-1.0,  1.0) * t) * 0.0625h;
  color += sample_bilinear_h(source, uv + vec2<f32>( 0.0,  1.0) * t) * 0.125h;
  color += sample_bilinear_h(source, uv + vec2<f32>( 1.0,  1.0) * t) * 0.0625h;
  return vec4<f32>(min(max(vec3<f32>(color), vec3<f32>(0.0)), vec3<f32>(65504.0)), 1.0);
}
`;
}

export const ANIMATION_BLOOM_DUAL_KAWASE_F16_WGSL = dualKawaseF16Wgsl();

// Shared by both resolve precisions. Depth and motion stay in f32.
export const tsrDepthShader = (age = false) => /* wgsl */ `
const TRACK_AGE = ${Boolean(age)};
struct TsrParams {
  in_width: u32,
  in_height: u32,
  out_width: u32,
  out_height: u32,
  frame_index: u32,
  reset_history: u32,
  blend_min: f32,
  blend_max: f32,
  variance_gamma: f32,
  jitter_x: f32,
  jitter_y: f32,
  has_reactive: u32,
  tex_width: u32,
  tex_height: u32,
  progressive_n: u32,
  flags: u32, // 1 = depth present, 2 = orthographic, 4 = known zero velocity
  previous_z: vec4f, // dot with ((2*uv-1) * view scale, linear z, 1)
}

@group(0) @binding(0) var<uniform> tp: TsrParams;
@group(0) @binding(1) var current_hdr: texture_2d<f32>;
@group(0) @binding(2) var history_hdr: texture_2d<f32>;
@group(0) @binding(3) var velocity_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var resolved_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var reactive_flags: texture_2d<f32>;
@group(0) @binding(7) var linear_depth: texture_2d<f32>;
@group(0) @binding(8) var history_depth: texture_2d<f32>;
@group(0) @binding(9) var depth_out: texture_storage_2d<${age?'rg32float':'r32float'}, write>;

// Each invocation starts with one current sample. Add only history that
// survived the same depth and coverage tests as the reconstructed color.
var<private> accepted_age: f32;
var<private> retained_age: f32;
fn temporal_weight(speed:f32,alpha:f32,reject:f32) -> f32 {
  if(!TRACK_AGE || (tp.flags & 1u)==0u){return alpha;}
  retained_age=min(31.0,accepted_age)*(1.0-smoothstep(0.0,8.0,speed)*0.75)*(1.0-reject);
  return max(alpha,1.0/(1.0+retained_age));
}
fn publish_history(pixel:vec2i,z:f32,color:vec4f) {
  textureStore(depth_out,pixel,vec4f(z,1.0+retained_age,0,0));
  textureStore(resolved_out,pixel,color);
}

fn finite_hdr(rgb:vec3f) -> vec3<bool> {
  return bitcast<vec3u>(abs(rgb))<vec3u(0x7f800000u);
}
fn clean_hdr(rgb:vec3f) -> vec3f {
  return select(vec3f(0),clamp(rgb,vec3f(0),vec3f(65504)),finite_hdr(rgb));
}

// In a flat region clipping alone makes a flash look like a perfect match.
// Compare the original history to the local distribution before crediting it.
fn history_change(previous:vec3f,mean:vec3f,sigma:vec3f) -> f32 {
  let delta=abs(previous-mean)/(vec3f(0.003+0.115*mean.x)+2.0*sigma);
  return smoothstep(1.2,2.3,max(delta.x,max(delta.y,delta.z)));
}

fn current_depth(coord: vec2i) -> f32 {
  var z = 0.0;
  if ((tp.flags & 1u) != 0u) { z = textureLoad(linear_depth, coord, 0).x; }
  return z;
}

// Both resolve precisions take these paths before reprojection. A sanitized
// current pixel may be displayed, but must fail next frame's history test.
// Reserve negative depth for it. Depth-free frames write zero.
fn resolve_immediate(coord:vec2i,pixel:vec2i,z:f32,raw:vec4f,cur:vec3f) -> bool {
  let valid=all(finite_hdr(raw.rgb));
  if (!valid || tp.reset_history!=0u ||
      (tp.has_reactive!=0u && textureLoad(reactive_flags,coord,0).r>0.5)) {
    publish_history(pixel,select(-1.0,z,valid),vec4f(cur,raw.a));
    return true;
  }
  if (tp.progressive_n==0u) { return false; }
  // Idle accumulation is an unclipped f32 running mean. A malformed
  // previous sample cannot contribute any of its channels to that mean.
  let prior=textureLoad(history_hdr,pixel,0).rgb;
  var settled=cur;
  if (all(finite_hdr(prior)) && textureLoad(history_depth,pixel,0).x>=0.0) {
    settled=mix(clamp(prior,vec3f(0),vec3f(65504)),cur,1.0/(f32(tp.progressive_n)+1.0));
  }
  publish_history(pixel,z,vec4f(clean_hdr(settled),raw.a));
  return true;
}

fn depth_tolerance(z: f32) -> f32 {
  // An absolute floor in world units merges distinct surfaces in small scenes.
  return 0.015 * z;
}

fn history_matches(old:f32,expected:f32,tolerance:f32) -> bool {
  if ((tp.flags & 1u)==0u) { return old>=0.0; }
  return old>0.0 && abs(old-expected)<=tolerance;
}

fn reproject_uv(uv: vec2f, coord: vec2i, hi: vec2i, z: f32) -> vec3f {
  // The camera pass clears velocity when there is no reprojection.
  // Only bypass dilation when there was also no object-motion merge.
  if ((tp.flags & 4u) != 0u) { return vec3f(uv,0); }
  let center = textureLoad(velocity_tex, coord, 0).xyz;
  // An object moving along the optical axis can have exactly zero XY
  // velocity. Keep its own prior depth and UV together in that case too.
  let perspective = (tp.flags & 2u) == 0u;
  if (perspective && center.z > 0.0) { return vec3f(uv-center.xy,center.z); }
  var best = coord;
  var nearest = z;
  if (z > 0.0) {
    // History is validated against the center surface. Borrowing motion
    // across its silhouette can skip over an occluder in the previous frame.
    let min_depth = z - depth_tolerance(z);
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        if (x == 0 && y == 0) { continue; }
        let p = clamp(coord + vec2i(x,y), vec2i(0), hi);
        let d = textureLoad(linear_depth, p, 0).x;
        if (d > min_depth && d < nearest) { nearest = d; best = p; }
      }
    }
  }
  var velocity = center.xy;
  if (any(best != coord)) {
    let neighbour = textureLoad(velocity_tex, best, 0).xyz;
    if (!perspective || neighbour.z == 0.0) { velocity = neighbour.xy; }
  }
  return vec3f(uv-velocity,0);
}

// 0 rejects history, 1 uses bilinear filtering, 2 uses the complete
// Catmull-Rom cross and 3 returns a depth-masked color and confidence.
fn history_support(uv: vec2f, projected: vec3f, z: f32, partial: ptr<function,vec4f>) -> u32 {
  let prev = projected.xy;
  if (!all(prev >= vec2f(0)) || !all(prev <= vec2f(1))) { return 0u; }
  let scale = select(z, 1.0, (tp.flags & 2u) != 0u);
  let camera_z = dot(tp.previous_z, vec4f((uv*2.0 - 1.0)*scale, z, 1.0));
  let expected = select(camera_z, projected.z, projected.z > 0.0);
  if ((tp.flags & 1u)!=0u && !(z > 0.0 && expected > 0.0)) { return 0u; }
  let tolerance = depth_tolerance(expected);
  let extent = vec2i(i32(tp.out_width), i32(tp.out_height));
  if (all(uv == prev)) {
    let prior = textureLoad(history_depth, vec2i(uv * vec2f(extent)), 0);
    let old = prior.x;
    if (TRACK_AGE) { accepted_age=prior.y; }
    return select(0u, 2u, history_matches(old,expected,tolerance));
  }
  let at = prev * vec2f(extent) - 0.5;
  let origin = vec2i(floor(at));
  // An integral sample has neither neighbours nor negative lobes.
  let fractional = fract(at) != vec2f(0.0);
  let first = origin;
  let last = first + select(vec2i(0), vec2i(1), fractional);
  var support = 2u;
  var invalid = 0u;
  var missing = 0.0;
  for (var y = first.y - i32(fractional.y); y <= last.y + i32(fractional.y); y++) {
    for (var x = first.x - i32(fractional.x); x <= last.x + i32(fractional.x); x++) {
      let outside = (x < first.x || x > last.x);
      let vertical = (y < first.y || y > last.y);
      if (outside && vertical) { continue; }
      let prior = textureLoad(history_depth, clamp(vec2i(x,y),vec2i(0),extent-1), 0);
      let old = prior.x;
      if (!history_matches(old,expected,tolerance)) {
        if (!outside && !vertical) {
          let corner = vec2i(x,y) - first;
          let w = select(1.0-fract(at), fract(at), corner != vec2i(0));
          missing += w.x*w.y;
          if (missing >= 0.125) { return 0u; }
          invalid |= 1u << u32(corner.x + 2*corner.y);
        }
        support = 1u;
      } else if (TRACK_AGE && !outside && !vertical) {
        let w = select(1.0-fract(at), fract(at), vec2i(x,y)!=first);
        accepted_age+=prior.y*w.x*w.y;
      }
    }
  }
  if (invalid == 0u) { return support; }
  if (TRACK_AGE) { accepted_age/=1.0-missing; }
  // Hardware bilinear sampling would mix the occluder into the surviving
  // color. Fetch only the valid taps, using the same clamp-to-edge rule.
  var color = vec3f(0);
  for (var i=0u; i<4u; i++) {
    if ((invalid & (1u << i)) != 0u) { continue; }
    let corner = vec2i(i32(i & 1u), i32(i >> 1u));
    let w = select(1.0-fract(at), fract(at), corner != vec2i(0));
    if (w.x*w.y > 0.0) {
      color += textureLoad(history_hdr,clamp(first+corner,vec2i(0),extent-1),0).rgb * (w.x*w.y);
    }
  }
  *partial = vec4f(color/(1.0-missing), 1.0-smoothstep(0.0,0.125,missing));
  return 3u;
}

// Keep the current pixel's Reinhard denominator away from zero on
// inversion. A peak of 7 maps to exactly 7/8 in half precision. Apply
// the same scale to the neighbourhood and history, then undo it once.
fn history_exposure(cur: vec3f) -> f32 {
  return 7.0 / max(7.0, max(cur.r, max(cur.g, cur.b)));
}

// The central Catmull-Rom weight can exceed one. Accumulate the five
// bilinear samples in f32 before converting to the working precision.
fn sample_history_catmull_rom(uv: vec2<f32>) -> vec3f {
  let dim = vec2<f32>(f32(tp.out_width), f32(tp.out_height));
  let inv_dim = vec2<f32>(1.0) / max(dim, vec2<f32>(1.0));
  let sample_pos = uv * dim;
  let tc1 = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
  let f = sample_pos - tc1;
  let f2 = f * f;
  let f3 = f2 * f;

  let w0 = f2 - 0.5 * (f3 + f);
  let w1 = 1.5 * f3 - 2.5 * f2 + vec2<f32>(1.0);
  let w3 = 0.5 * (f3 - f2);
  let w2 = vec2<f32>(1.0) - w0 - w1 - w3;

  let w12 = w1 + w2;
  let offset12 = w2 / max(w12, vec2<f32>(1e-5));
  let uv0 = clamp((tc1 - vec2<f32>(1.0)) * inv_dim, vec2<f32>(0.0), vec2<f32>(1.0));
  let uv3 = clamp((tc1 + vec2<f32>(2.0)) * inv_dim, vec2<f32>(0.0), vec2<f32>(1.0));
  let uv12 = clamp((tc1 + offset12) * inv_dim, vec2<f32>(0.0), vec2<f32>(1.0));

  let w_top = w12.x * w0.y;
  let w_left = w0.x * w12.y;
  let w_mid = w12.x * w12.y;
  let w_right = w3.x * w12.y;
  let w_bot = w12.x * w3.y;
  let w_sum = w_top + w_left + w_mid + w_right + w_bot;

  var res = textureSampleLevel(history_hdr, linear_sampler, vec2f(uv12.x, uv0.y), 0.0).rgb * w_top;
  res += textureSampleLevel(history_hdr, linear_sampler, vec2f(uv0.x, uv12.y), 0.0).rgb * w_left;
  res += textureSampleLevel(history_hdr, linear_sampler, uv12, 0.0).rgb * w_mid;
  res += textureSampleLevel(history_hdr, linear_sampler, vec2f(uv3.x, uv12.y), 0.0).rgb * w_right;
  res += textureSampleLevel(history_hdr, linear_sampler, vec2f(uv12.x, uv3.y), 0.0).rgb * w_bot;
  return res / max(w_sum, 1e-5);
}

fn sample_history(support: u32, partial: vec4f, uv: vec2f, prev: vec2f, pixel: vec2i) -> vec3f {
  var rgb: vec3f;
  if (support == 3u) { rgb = partial.rgb; }
  else if (all(prev == uv)) { rgb = textureLoad(history_hdr, pixel, 0).rgb; }
  else if (support == 1u) { rgb = textureSampleLevel(history_hdr, linear_sampler, prev, 0.0).rgb; }
  else { rgb = sample_history_catmull_rom(prev); }
  return rgb;
}
`;
export const TSR_DEPTH_WGSL = tsrDepthShader(false);

/** TsrParams occupies 80 bytes. Variance clipping and blending run in f16. */
export const tsrResolveF16 = age => /* wgsl */ `
enable f16;
${tsrDepthShader(age)}

fn rgb_to_ycocg_h(c: vec3<f16>) -> vec3<f16> {
  let y = dot(c, vec3<f16>(0.25h, 0.5h, 0.25h));
  let co = dot(c, vec3<f16>(0.5h, 0.0h, -0.5h));
  let cg = dot(c, vec3<f16>(-0.25h, 0.5h, -0.25h));
  return vec3<f16>(y, co, cg);
}

fn ycocg_to_rgb_h(ycc: vec3<f16>) -> vec3<f16> {
  let tmp = ycc.x - ycc.z;
  return max(vec3<f16>(tmp + ycc.y, ycc.x + ycc.z, tmp - ycc.y), vec3<f16>(0.0h));
}

fn tonemap_weight_h(c: vec3<f16>) -> vec3<f16> {
  let l = max(max(c.r, c.g), c.b);
  return c / (1.0h + l);
}

fn untonemap_weight_h(c: vec3<f16>) -> vec3<f16> {
  let l = max(max(c.r, c.g), c.b);
  return c / max(1.0h - l, 1e-3h);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= tp.out_width || gid.y >= tp.out_height) { return; }
  let out_coord = vec2<i32>(gid.xy);
  let out_dim = vec2<f32>(f32(tp.out_width), f32(tp.out_height));
  let in_dim = vec2<f32>(f32(tp.in_width), f32(tp.in_height));
  let tex_w = select(tp.in_width, tp.tex_width, tp.tex_width > 0u);
  let tex_h = select(tp.in_height, tp.tex_height, tp.tex_height > 0u);
  let tex_dim = vec2<f32>(f32(tex_w), f32(tex_h));
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / out_dim;

  let active_min = vec2<f32>(0.5) / tex_dim;
  let active_max = max(in_dim - vec2<f32>(0.5), vec2<f32>(0.5)) / tex_dim;
  let unjitter_px = uv * in_dim + vec2<f32>(tp.jitter_x, tp.jitter_y);
  let unjitter_uv = clamp(unjitter_px / tex_dim, active_min, active_max);
  let cur_rgba = textureSampleLevel(current_hdr, linear_sampler, unjitter_uv, 0.0);
  let cur_f32 = clean_hdr(cur_rgba.rgb);

  let in_max = vec2<i32>(i32(tp.in_width) - 1, i32(tp.in_height) - 1);
  let in_coord = clamp(vec2<i32>(unjitter_px), vec2<i32>(0), in_max);
  let surface_z = current_depth(in_coord);
  if (resolve_immediate(in_coord,out_coord,surface_z,cur_rgba,cur_f32)) { return; }

  let projected = reproject_uv(uv, in_coord, in_max, surface_z);
  let prev_uv = projected.xy;
  let vel = uv - prev_uv;
  var partial = vec4f(0,0,0,1);
  let support = history_support(uv, projected, surface_z, &partial);
  if (support == 0u) {
    publish_history(out_coord,surface_z,vec4f(cur_f32,cur_rgba.a));
    return;
  }

  let sample = sample_history(support, partial, uv, prev_uv, out_coord);
  if (!all(finite_hdr(sample))) {
    publish_history(out_coord,surface_z,vec4f(cur_f32,cur_rgba.a));
    return;
  }
  let hist_raw = clamp(sample,vec3f(0),vec3f(65504));
  if (all(hist_raw == cur_f32)) {
    _ = temporal_weight(length(vel*out_dim),0.0,1.0-partial.a);
    publish_history(out_coord,surface_z,vec4f(cur_f32,cur_rgba.a));
    return;
  }
  // 3x3 YCoCg variance box in f16 after compression to [0, 1].
  let exposure = history_exposure(cur_f32);
  var m1 = vec3<f16>(0.0h);
  var m2 = vec3<f16>(0.0h);
  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let sc = clamp(in_coord + vec2<i32>(dx, dy), vec2<i32>(0), in_max);
      let c_s = clean_hdr(textureLoad(current_hdr, sc, 0).rgb);
      let s = rgb_to_ycocg_h(tonemap_weight_h(vec3h(c_s * exposure)));
      m1 += s;
      m2 += s * s;
    }
  }
  let inv9 = 1.0h / 9.0h;
  let mean = m1 * inv9;
  let sigma = sqrt(max(m2 * inv9 - mean * mean, vec3<f16>(0.0h)));
  let gamma_h = f16(clamp(tp.variance_gamma, 0.25, 4.0));
  let box_min = mean - sigma * gamma_h;
  let box_max = mean + sigma * gamma_h;

  let previous = rgb_to_ycocg_h(tonemap_weight_h(vec3h(hist_raw * exposure)));
  let hist_y = clamp(previous, box_min, box_max);
  let hist_clamped = ycocg_to_rgb_h(hist_y);

  let cur_tm = tonemap_weight_h(vec3h(cur_f32 * exposure));
  let speed = length(vel * out_dim);
  let alpha = f16(clamp(mix(tp.blend_min, tp.blend_max, clamp(speed * 0.125, 0.0, 1.0)), 0.02, 0.95));
  // Match the f32 resolve's local rejection of displaced highlights.
  let peak = max(hist_clamped, cur_tm);
  let scale = max(0.002h, max(peak.r, max(peak.g, peak.b)));
  let delta = abs(hist_clamped - cur_tm);
  var reject = smoothstep(0.4h * scale, 0.8h * scale, max(delta.r, max(delta.g, delta.b)));
  if (TRACK_AGE && (tp.flags & 1u)!=0u) {
    reject=max(reject,f16(history_change(vec3f(previous),vec3f(mean),vec3f(sigma))));
  }
  if (support == 3u) { reject = mix(1.0h, reject, f16(partial.a)); }
  let weight=temporal_weight(speed,f32(alpha),f32(reject));
  let blended = untonemap_weight_h(mix(hist_clamped, cur_tm, mix(f16(weight), 1.0h, reject)));
  publish_history(out_coord,surface_z,vec4f(clean_hdr(vec3f(blended)/exposure),cur_rgba.a));
}
`;
export const TEX_TSR_TAA_RESOLVE_F16_WGSL = tsrResolveF16(false);

/**
 * Feature-gated `enable f16;` Half-Res SSGI / Bent-Normal Temporal Accumulation shader.
 * UV & velocity coordinates stay `f32`; 3x3 variance clamp & temporal blend run in `vec4<f16>`.
 */
export const SSGI_TEMPORAL_ACCUM_F16_WGSL = /* wgsl */ `
enable f16;

struct SsgiTempParams {
  half_width: u32,
  half_height: u32,
  reset_history: u32,
  signed_vec: u32,
  blend_alpha: f32,
  clamp_gamma: f32,
  _pad1: f32,
  _pad2: f32,
  full_width: u32,
  full_height: u32,
  prev_half_width: u32,
  prev_half_height: u32,
}

@group(0) @binding(0) var<uniform> tp: SsgiTempParams;
@group(0) @binding(1) var ssgi_curr: texture_2d<f32>;
@group(0) @binding(2) var ssgi_hist: texture_2d<f32>;
@group(0) @binding(3) var velocity_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var ssgi_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= tp.half_width || gid.y >= tp.half_height) { return; }
  let c = vec2<i32>(gid.xy);
  let cur_f = textureLoad(ssgi_curr, c, 0);
  if (tp.reset_history != 0u) {
    textureStore(ssgi_out, c, cur_f);
    return;
  }
  let hdim = vec2<f32>(f32(tp.half_width), f32(tp.half_height));
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / hdim;
  let tex_vdims = vec2<i32>(textureDimensions(velocity_tex));
  let vdims = vec2<i32>(
    select(tex_vdims.x, i32(tp.full_width), tp.full_width > 0u),
    select(tex_vdims.y, i32(tp.full_height), tp.full_height > 0u),
  );
  let vc = clamp(vec2<i32>(uv * vec2<f32>(vdims)), vec2<i32>(0), max(vdims - vec2<i32>(1), vec2<i32>(0)));
  let vel = textureLoad(velocity_tex, vc, 0).xy;
  let prev_uv = uv - vel;
  if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
    textureStore(ssgi_out, c, cur_f);
    return;
  }

  var m1 = vec4<f16>(0.0h);
  var m2 = vec4<f16>(0.0h);
  let max_c = vec2<i32>(i32(tp.half_width) - 1, i32(tp.half_height) - 1);
  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let s = vec4<f16>(clamp(textureLoad(ssgi_curr, clamp(c + vec2<i32>(dx, dy), vec2<i32>(0), max_c), 0), vec4<f32>(-16.0), vec4<f32>(64.0)));
      m1 += s;
      m2 += s * s;
    }
  }
  let inv9 = 1.0h / 9.0h;
  let mean = m1 * inv9;
  let sigma = sqrt(max(m2 * inv9 - mean * mean, vec4<f16>(0.0h)));
  let gamma = f16(clamp(tp.clamp_gamma, 0.25, 4.0));
  let box_min = select(max(mean - sigma * gamma, vec4<f16>(0.0h)), mean - sigma * gamma, tp.signed_vec != 0u);
  let hist_tex_dim = vec2<f32>(textureDimensions(ssgi_hist));
  let prev_hdim = vec2<f32>(
    f32(select(tp.half_width, tp.prev_half_width, tp.prev_half_width > 0u)),
    f32(select(tp.half_height, tp.prev_half_height, tp.prev_half_height > 0u)),
  );
  let hist_min = vec2<f32>(0.5) / hist_tex_dim;
  let hist_max = max(prev_hdim - vec2<f32>(0.5), vec2<f32>(0.5)) / hist_tex_dim;
  let hist_uv = clamp((prev_uv * prev_hdim) / hist_tex_dim, hist_min, hist_max);
  let hist_raw = vec4<f16>(clamp(textureSampleLevel(ssgi_hist, linear_sampler, hist_uv, 0.0), vec4<f32>(-16.0), vec4<f32>(64.0)));
  let hist = clamp(hist_raw, box_min, mean + sigma * gamma);
  let cur_h = vec4<f16>(clamp(cur_f, vec4<f32>(-16.0), vec4<f32>(64.0)));
  let blended = mix(hist, cur_h, f16(clamp(tp.blend_alpha, 0.05, 1.0)));
  if (tp.signed_vec != 0u) {
    let b3 = vec3<f32>(blended.xyz);
    let n_len = length(b3);
    let out_n = select(cur_f.xyz, b3 / max(n_len, 1e-6), n_len > 1e-5);
    textureStore(ssgi_out, c, vec4<f32>(out_n, clamp(f32(blended.a), 0.0, 1.0)));
  } else {
    textureStore(ssgi_out, c, vec4<f32>(max(vec3<f32>(blended.xyz), vec3<f32>(0.0)), clamp(f32(blended.a), 0.0, 1.0)));
  }
}
`;

/**
 * Feature-gated `enable f16;` Depth+Normal Bilateral Half-to-Full Upsample shader.
 * Depth deltas stay `f32`; normal decoding, roughness weighting, and 4-tap color blend run in `f16`.
 */
export const BILATERAL_HALF_TO_FULL_UPSAMPLE_F16_WGSL = bilateralUpsampleF16Wgsl(false);
export function bilateralUpsampleF16Wgsl(paired, resolveProbes = false) {
  return /* wgsl */ `
enable f16;

struct UpsampleParams {
  full_width: u32,
  full_height: u32,
  half_width: u32,
  half_height: u32,
  depth_sigma: f32,
  normal_power: f32,
  flags: u32,
  sky_far: f32,
}

@group(0) @binding(0) var<uniform> up: UpsampleParams;
@group(0) @binding(1) var half_src: texture_2d<f32>;
@group(0) @binding(2) var full_depth: texture_2d<f32>;
@group(0) @binding(3) var half_depth: texture_2d<f32>;
@group(0) @binding(4) var full_normal: texture_2d<f32>;
@group(0) @binding(5) var full_out: texture_storage_2d<rgba16float, write>;${paired ? `
@group(0) @binding(6) var bent_src: texture_2d<f32>;
@group(0) @binding(7) var bent_out: texture_storage_2d<rgba16float, write>;` : ''}

fn oct_wrap_up_h(v: vec2<f16>) -> vec2<f16> {
  return (vec2<f16>(1.0h) - abs(v.yx)) * vec2<f16>(select(-1.0h, 1.0h, v.x >= 0.0h), select(-1.0h, 1.0h, v.y >= 0.0h));
}

fn decode_n_up_h(nm: vec4<f32>, is_oct: bool) -> vec3<f16> {
  if (is_oct) {
    let e = vec2<f16>(clamp(nm.xy, vec2<f32>(-1.0), vec2<f32>(1.0)));
    var n = vec3<f16>(e.x, e.y, 1.0h - abs(e.x) - abs(e.y));
    if (n.z < 0.0h) {
      let w = oct_wrap_up_h(n.xy);
      n.x = w.x; n.y = w.y;
    }
    let len = length(vec3<f32>(n));
    return select(vec3<f16>(0.0h, 0.0h, 1.0h), vec3<f16>(vec3<f32>(n) / len), len > 1e-6);
  }
  let len = length(nm.xyz);
  return select(vec3<f16>(0.0h, 0.0h, 1.0h), vec3<f16>(nm.xyz / len), len > 1e-6);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= up.full_width || gid.y >= up.full_height) { return; }
  let fc = vec2<i32>(gid.xy);
  let z_c = textureLoad(full_depth, fc, 0).x;
  if (up.sky_far > 0.0 && z_c >= up.sky_far * 0.995) { return; }
  let is_oct = (up.flags & 1u) != 0u;
  let rough_aware = (up.flags & 2u) != 0u;
  let nm_c = textureLoad(full_normal, fc, 0);
  let n_c = decode_n_up_h(nm_c, is_oct);
  let r_c = f16(clamp(select(nm_c.w, nm_c.z, is_oct), 0.0, 1.0));

  let half_pos = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * 0.5 - vec2<f32>(0.5);
  let base_h = vec2<i32>(floor(half_pos));
  let frac = clamp(half_pos - vec2<f32>(base_h), vec2<f32>(0.0), vec2<f32>(1.0));
  let h_max = vec2<i32>(i32(up.half_width) - 1, i32(up.half_height) - 1);
  let f_max = vec2<i32>(i32(up.full_width) - 1, i32(up.full_height) - 1);

  let offsets = array<vec2<i32>, 4>(
    vec2<i32>(0, 0), vec2<i32>(1, 0),
    vec2<i32>(0, 1), vec2<i32>(1, 1),
  );
  let bweights = array<f32, 4>(
    (1.0 - frac.x) * (1.0 - frac.y),
    frac.x * (1.0 - frac.y),
    (1.0 - frac.x) * frac.y,
    frac.x * frac.y,
  );

  var accum = vec4<f32>(0.0);${paired ? '\n  var bent = vec4<f32>(0.0);' : ''}
  var wsum = 0.0;
  let inv_sigma = 1.0 / max(up.depth_sigma * max(z_c, 0.25), 1e-4);
  for (var i: u32 = 0u; i < 4u; i = i + 1u) {
    let hc = clamp(base_h + offsets[i], vec2<i32>(0), h_max);
    let z_s = textureLoad(half_depth, hc, 0).x;
    let dz = abs(z_c - z_s) * inv_sigma;
    let wz = exp(-min(dz * dz, 20.0));
    let nm_s = textureLoad(full_normal, clamp(hc * 2, vec2<i32>(0), f_max), 0);
    let n_s = decode_n_up_h(nm_s, is_oct);
    let nd = f32(max(dot(n_c, n_s), 0.0h));
    let wn = pow(nd, max(up.normal_power, 1.0));
    let r_s = f16(clamp(select(nm_s.w, nm_s.z, is_oct), 0.0, 1.0));
    let wr = select(1.0, exp(-f32(abs(r_c - r_s)) * 10.0), rough_aware);
    let w = max(bweights[i] * wz * wn * wr, 1e-5);
    let s_h = vec4<f16>(clamp(textureLoad(half_src, hc, 0), vec4<f32>(-16.0), vec4<f32>(65000.0)));
    accum += vec4<f32>(s_h) * w;${paired ? `
    let b_h = vec4<f16>(clamp(textureLoad(bent_src, hc, 0), vec4<f32>(-16.0), vec4<f32>(65000.0)));
    bent += vec4<f32>(b_h) * w;` : ''}
    wsum += w;
  }
  let result = accum / max(wsum, 1e-5);
  textureStore(full_out, fc, ${resolveProbes ? 'rp_mix(gid, z_c, nm_c, rp_store(result))' : 'result'});${paired ? '\n  textureStore(bent_out, fc, bent / max(wsum, 1e-5));' : ''}
}
`;
}

// Strict perceptual adjustment ladder:
// Tiers 0..9  : TSR renderScale 1.00 -> 0.55 in 0.05 increments (zero reallocation via VQ2.13)
// Tier 10     : SSR roughness cutoff tightened
// Tier 11     : SSGI slice/step reduction
// Tier 12     : probe relight budget scale reduction
const GOVERNOR_LADDER = Object.freeze([
  Object.freeze({ tier: 0,  renderScale: 1.00, ssrRoughnessScale: 1.0,  ssgiSlices: null, ssgiSteps: null, csmScale: 1.0,  probeBudgetScale: 1.0 }),
  Object.freeze({ tier: 1,  renderScale: 0.95, ssrRoughnessScale: 1.0,  ssgiSlices: null, ssgiSteps: null, csmScale: 1.0,  probeBudgetScale: 1.0 }),
  Object.freeze({ tier: 2,  renderScale: 0.90, ssrRoughnessScale: 1.0,  ssgiSlices: null, ssgiSteps: null, csmScale: 1.0,  probeBudgetScale: 1.0 }),
  Object.freeze({ tier: 3,  renderScale: 0.85, ssrRoughnessScale: 1.0,  ssgiSlices: null, ssgiSteps: null, csmScale: 1.0,  probeBudgetScale: 1.0 }),
  Object.freeze({ tier: 4,  renderScale: 0.80, ssrRoughnessScale: 1.0,  ssgiSlices: null, ssgiSteps: null, csmScale: 1.0,  probeBudgetScale: 1.0 }),
  Object.freeze({ tier: 5,  renderScale: 0.75, ssrRoughnessScale: 1.0,  ssgiSlices: null, ssgiSteps: null, csmScale: 1.0,  probeBudgetScale: 1.0 }),
  Object.freeze({ tier: 6,  renderScale: 0.70, ssrRoughnessScale: 1.0,  ssgiSlices: null, ssgiSteps: null, csmScale: 1.0,  probeBudgetScale: 1.0 }),
  Object.freeze({ tier: 7,  renderScale: 0.65, ssrRoughnessScale: 1.0,  ssgiSlices: null, ssgiSteps: null, csmScale: 1.0,  probeBudgetScale: 1.0 }),
  Object.freeze({ tier: 8,  renderScale: 0.60, ssrRoughnessScale: 1.0,  ssgiSlices: null, ssgiSteps: null, csmScale: 1.0,  probeBudgetScale: 1.0 }),
  Object.freeze({ tier: 9,  renderScale: 0.55, ssrRoughnessScale: 1.0,  ssgiSlices: null, ssgiSteps: null, csmScale: 1.0,  probeBudgetScale: 1.0 }),
  Object.freeze({ tier: 10, renderScale: 0.55, ssrRoughnessScale: 0.55, ssgiSlices: null, ssgiSteps: null, csmScale: 1.0,  probeBudgetScale: 1.0 }),
  Object.freeze({ tier: 11, renderScale: 0.55, ssrRoughnessScale: 0.55, ssgiSlices: 1,    ssgiSteps: 3,    csmScale: 1.0,  probeBudgetScale: 1.0 }),
  Object.freeze({ tier: 12, renderScale: 0.55, ssrRoughnessScale: 0.55, ssgiSlices: 1,    ssgiSteps: 3,    csmScale: 1.0,  probeBudgetScale: 0.5 }),
]);

/**
 * Creates a conservative, timestamp-driven PI/hysteresis adaptive quality governor (`F3D-VQ2.15`).
 *
 * Hard guarantees:
 *   - Strictly disabled under `parity` (returns inert no-op governor).
 *   - Never inspects `adapter.info.device` strings or GPU product lookup tables.
 *   - Enforces `minDwellFrames >= 15` between any tier changes to prevent step oscillation.
 *   - Detects absent or overly coarse quantized timestamps and safely gates off reactive stepping.
 */
export function createAdaptiveQualityGovernor({
  visualPreset = 'parity',
  enabled = true,
  targetFrameMs = VQ_F16_GOVERNOR_POLICY.defaultTargetFrameMs,
  minDwellFrames = VQ_F16_GOVERNOR_POLICY.minDwellFrames,
  warmupFrames = 8,
  initialRenderScale = 1.0,
  maxLogEntries = 64,
} = {}) {
  const presetName = String(visualPreset ?? 'parity').toLowerCase();
  const isParity = presetName === 'parity';
  const effEnabled = !isParity && Boolean(enabled);
  const targetMs = Math.max(2.0, Math.min(100.0, Number(targetFrameMs) || 16.67));
  const dwellMin = Math.max(15, Math.floor(Number(minDwellFrames) || 15));
  const warmup = Math.max(2, Math.floor(Number(warmupFrames) || 8));

  // Deadband hysteresis: scale down above 96% budget, scale back up only below 76% budget
  const upperThresholdMs = targetMs * 0.96;
  const lowerThresholdMs = targetMs * 0.76;

  function closestTier(scale) {
    let bestIdx = 0, bestDiff = Infinity;
    for (let i = 0; i <= 9; i++) {
      const d = Math.abs(GOVERNOR_LADDER[i].renderScale - scale);
      if (d < bestDiff) { bestDiff = d; bestIdx = i; }
    }
    return bestIdx;
  }
  let scale = effEnabled && Number.isFinite(initialRenderScale) ? Math.max(.5, Math.min(1, initialRenderScale)) : 1;
  let tier = closestTier(scale);

  let sampleCount = 0, windowSamples = 0;
  let lastFrame = -1, droppedSamples = 0, lastRaster = null;
  let framesSinceChange = dwellMin;
  let ewmaMs = null;
  let integralErr = 0;
  let state = isParity ? 'parity-disabled' : (effEnabled ? 'warmup' : 'disabled');
  let lastQuantizationUs = null;
  let quantizedStepStreak = 0;
  const scaleHistogram = Object.create(null);
  const tierChanges = [];

  function recordHistogram(scale) {
    const bucket = scale.toFixed(2);
    scaleHistogram[bucket] = (scaleHistogram[bucket] ?? 0) + 1;
  }

  function currentKnobs() {
    const knobs = GOVERNOR_LADDER[tier];
    return scale === knobs.renderScale ? knobs : Object.freeze({...knobs, renderScale: scale});
  }

  function provenance() {
    const k = currentKnobs();
    return Object.freeze({
      enabled: effEnabled,
      active: effEnabled && state === 'active',
      state,
      tier: k.tier,
      renderScale: k.renderScale,
      probeBudgetScale: k.probeBudgetScale,
      targetFrameMs: targetMs,
      minDwellFrames: dwellMin,
      samplesObserved: sampleCount,
      droppedSamples,
      lastFrame: lastFrame < 0 ? null : lastFrame,
      lastRaster,
      ewmaMs: ewmaMs !== null ? +ewmaMs.toFixed(3) : null,
      nominalQuantizationUs: lastQuantizationUs,
      scaleHistogram: Object.freeze({ ...scaleHistogram }),
      tierChanges: Object.freeze(tierChanges.map((e) => Object.freeze({ ...e }))),
      usesAdapterDeviceLookupTable: false,
      isParity,
      allowParityBenchmarkClaim: isParity,
    });
  }

  return {
    get enabled() { return effEnabled; },
    get tier() { return isParity ? 0 : tier; },
    get renderScale() { return currentKnobs().renderScale; },
    get knobs() { return currentKnobs(); },
    get provenance() { return provenance(); },
    // Rebase only on an application edit. Applying our own returned scale
    // must preserve dwell and the non-resolution tiers at the scale floor.
    setRenderScale(next) {
      if (!effEnabled || next === scale) return;
      scale = next;
      tier = closestTier(scale);
      ewmaMs = null;
      windowSamples = integralErr = quantizedStepStreak = 0;
      state = 'warmup';
    },

    /**
     * Ingests one measured GPU timestamp sample from `createVisualPassTimings` / `TelemetryRing`
     * (`{ frame, totalNs, gpuMs, nominalQuantizationUs, matchesNominalGrid, probeRelighting, unavailable }`)
     * and returns the current (or newly adjusted) quality knobs.
     */
    observe(sample = {}) {
      if (!effEnabled) {
        return { changed: false, knobs: GOVERNOR_LADDER[0], provenance: provenance() };
      }

      const knobsBefore = currentKnobs();
      // A missing interval, duplicate or partial pass sum must not count
      // toward warmup, dwell, recovery, or the histogram of measured frames.
      const gpuMs = Number.isFinite(sample.gpuMs)
        ? sample.gpuMs
        : (Number.isFinite(sample.totalNs) ? sample.totalNs / 1e6 : null);
      if (sample.unavailable || !Number.isSafeInteger(sample.frame) || sample.frame <= lastFrame ||
          sample.skippedPasses || !(gpuMs > 0)) {
        droppedSamples++;
        quantizedStepStreak = 0;
        state = 'gated-no-timestamps';
        return { changed: false, knobs: knobsBefore, provenance: provenance() };
      }

      // Gate 2: Quantization guard — if hardware/browser quantizes timestamps to a grid
      // whose 3x step exceeds our deadband margin `(upper - lower)` (e.g. coarse 1ms grid on
      // a 4ms budget), disable reactive fine-tuning rather than oscillating!
      const quantUs = Number.isFinite(sample.nominalQuantizationUs) && sample.nominalQuantizationUs > 0
        ? sample.nominalQuantizationUs
        : null;
      lastQuantizationUs = quantUs;
      const deadbandMs = upperThresholdMs - lowerThresholdMs;
      if (quantUs !== null && (quantUs / 1000) * 3.0 >= deadbandMs) {
        droppedSamples++;
        quantizedStepStreak = 0;
        state = 'gated-quantized';
        return { changed: false, knobs: knobsBefore, provenance: provenance() };
      }
      // A new canvas extent has a different workload. Keep the global dwell
      // and history, but warm up its cost estimate from fresh measurements.
      if (sample.raster && lastRaster &&
          (sample.raster.width !== lastRaster.width || sample.raster.height !== lastRaster.height)) {
        ewmaMs = null;
        windowSamples = integralErr = quantizedStepStreak = 0;
      }
      lastFrame = sample.frame;
      lastRaster = sample.raster ? Object.freeze({...sample.raster}) : null;
      recordHistogram(knobsBefore.renderScale);
      sampleCount++;
      windowSamples++;
      framesSinceChange++;
      state = windowSamples < warmup ? 'warmup' : 'active';
      // Four consecutive readings at one or two ticks establish headroom
      // even if a previous slow frame is still in the moving average.
      quantizedStepStreak = sample.matchesNominalGrid === true && quantUs !== null && gpuMs <= quantUs * .002
        ? quantizedStepStreak + 1 : 0;
      const nearFloor = quantizedStepStreak >= 4;
      ewmaMs = ewmaMs === null ? gpuMs : nearFloor
        ? ewmaMs * .8 + gpuMs * .2
        : ewmaMs * .82 + gpuMs * .18;

      if (windowSamples < warmup) {
        return { changed: false, knobs: knobsBefore, provenance: provenance() };
      }

      // Enforce strict minimum dwell window (`>= 15` frames) to guarantee zero oscillation!
      if (framesSinceChange < dwellMin) {
        return { changed: false, knobs: knobsBefore, provenance: provenance() };
      }

      // PI error relative to target deadband
      let nextTier = tier;
      let reason = null;
      // A slow first frame can dominate the average long after startup.
      // Require the latest measurement to confirm the direction of a step.
      if (nearFloor && tier > 0) {
        nextTier = tier - 1;
        reason = 'under-budget-step-up';
      } else if (ewmaMs > upperThresholdMs && gpuMs > upperThresholdMs) {
        integralErr = Math.min(targetMs * 4, Math.max(0, integralErr) + (ewmaMs - upperThresholdMs));
        const severeOverrun = ewmaMs > targetMs * 1.25;
        const step = severeOverrun && tier <= 7 ? 2 : 1;
        // Frozen or absent probes offer no additional work to trim.
        const limit = sample.probeRelighting === false ? 11 : GOVERNOR_LADDER.length - 1;
        if (tier < limit) {
          nextTier = Math.min(limit, tier + step);
          reason = severeOverrun ? 'over-budget-step-down-fast' : 'over-budget-step-down';
        }
      } else if (ewmaMs < lowerThresholdMs && gpuMs < lowerThresholdMs) {
        integralErr = Math.max(-targetMs * 4, Math.min(0, integralErr) - (lowerThresholdMs - ewmaMs));
        // Only recover when comfortably below lower deadband with sustained headroom
        if (tier > 0 && integralErr <= -(lowerThresholdMs * 0.08)) {
          nextTier = tier - 1;
          reason = 'under-budget-step-up';
        }
      } else {
        // Inside deadband: bleed integral gently toward 0, never step!
        integralErr *= 0.85;
      }

      if (nextTier !== tier) {
        const fromTier = tier;
        tier = nextTier;
        // The public scale range extends down to .5. Overload must never
        // increase a caller's smaller raster to the ladder's .55 floor.
        if (tier < 9 || scale >= .55) scale = GOVERNOR_LADDER[tier].renderScale;
        framesSinceChange = 0;
        integralErr = 0;
        if (tierChanges.length < maxLogEntries) {
          tierChanges.push({
            frame: sample.frame ?? sampleCount,
            fromTier,
            toTier: tier,
            renderScale: scale,
            probeBudgetScale: GOVERNOR_LADDER[tier].probeBudgetScale,
            ewmaMs: +ewmaMs.toFixed(3),
            reason,
          });
        }
        return { changed: true, knobs: currentKnobs(), provenance: provenance() };
      }

      return { changed: false, knobs: knobsBefore, provenance: provenance() };
    },
  };
}
