/** Projected depth comparison shared by lit animation shader variants. */
export const SHADOW_UNIFORM_BYTES = 96;
// The Three.js light profile appends a second cascade matrix plus two
// (tile, cascade) vec4 pairs for cascaded SunLight shadows.
export const SUN_SHADOW_EXTRA_BYTES = 128;
// Opt-in 3-cascade texel-snapped CSM + temporally-jittered IGN PCSS uniform block (288B).
export const CSM3_SHADOW_UNIFORM_BYTES = 288;

/**
 * Opt-in 3-Cascade Texel-Snapped CSM + Temporally-Jittered IGN PCSS WGSL helper
 * (`--visual-preset studio|cinematic`, `isParity: false`).
 * Uses 6-tap golden-angle Vogel blocker search + 8-tap variable-radius PCF disk
 * rotated per frame via `frame_index` so TAA resolves silky contact-hardening
 * penumbras at half the tap cost of static PCSS.
 */
export function projectedCsm3PcssWgsl(group) {
  return /* wgsl */ `
struct Csm3Shadow {
  clip_0: mat4x4<f32>,
  clip_1: mat4x4<f32>,
  clip_2: mat4x4<f32>,
  tile_0: vec4<f32>,
  tile_1: vec4<f32>,
  tile_2: vec4<f32>,
  cascade_0: vec4<f32>, // (near, far, fadeStart, radius)
  cascade_1: vec4<f32>,
  cascade_2: vec4<f32>,
  options: vec4<f32>,   // (bias, normalBias, strength, lightSize)
  texel: vec4<f32>,     // (1/atlasW, 1/atlasH, frameIndex, cascadeCount)
}

@group(${group}) @binding(1) var<uniform> csm3_info: Csm3Shadow;
@group(${group}) @binding(2) var csm3_depth: texture_depth_2d;
@group(${group}) @binding(3) var csm3_sampler: sampler_comparison;

fn csm3_temporal_ign(frag_xy: vec2<f32>, frame_f: f32) -> f32 {
  let j = (frame_f % 64.0) * 5.588238;
  return fract(52.9829189 * fract(dot(frag_xy + vec2<f32>(j, j * 0.713), vec2<f32>(0.06711056, 0.00583715))));
}

fn csm3_sample_cascade_pcss(clip_from_world: mat4x4<f32>, tile: vec4<f32>, shifted: vec3<f32>, frag_xy: vec2<f32>) -> f32 {
  let clip = clip_from_world * vec4<f32>(shifted, 1.0);
  if (clip.w <= 1e-5) { return 1.0; }
  let ndc = clip.xyz / clip.w;
  let local = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (any(local < vec2<f32>(0.0)) || any(local > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) { return 1.0; }
  let uv_min = tile.xy + csm3_info.texel.xy;
  let uv_max = tile.xy + tile.zw - csm3_info.texel.xy;
  let uv = clamp(tile.xy + local * tile.zw, uv_min, uv_max);
  let reference = ndc.z - csm3_info.options.x;
  let phi = csm3_temporal_ign(frag_xy, csm3_info.texel.z) * 6.28318530718;
  let dims = vec2<f32>(textureDimensions(csm3_depth));
  let max_c = vec2<i32>(dims) - vec2<i32>(1);
  let light_size = max(csm3_info.options.w, 0.5);
  let search_r = light_size * 3.0 * csm3_info.texel.xy;

  // 6-tap temporally-jittered Vogel blocker search (resolved across frames by TAA)
  var blocker_sum = 0.0;
  var blocker_cnt = 0.0;
  for (var i = 0; i < 6; i++) {
    let r = sqrt((f32(i) + 0.5) / 6.0);
    let th = f32(i) * 2.399963229728653 + phi;
    let tap_uv = clamp(uv + vec2<f32>(cos(th), sin(th)) * r * search_r, uv_min, uv_max);
    let tc = clamp(vec2<i32>(tap_uv * dims), vec2<i32>(0), max_c);
    let d = textureLoad(csm3_depth, tc, 0);
    if (d < reference) {
      blocker_sum += d;
      blocker_cnt += 1.0;
    }
  }
  if (blocker_cnt == 0.0) { return 1.0; }
  let avg_blocker = blocker_sum / blocker_cnt;
  let recv_dist = max(reference - avg_blocker, 0.0);
  let penumbra_texels = clamp(light_size * (0.65 + 22.0 * recv_dist / max(avg_blocker, 0.02)), 0.65, light_size * 5.0);
  let filter_r = penumbra_texels * csm3_info.texel.xy;

  // 8-tap temporally-jittered variable-radius hardware PCF
  var vis = 0.0;
  for (var j = 0; j < 8; j++) {
    let r = sqrt((f32(j) + 0.5) / 8.0);
    let th = f32(j) * 2.399963229728653 + phi + 0.5;
    let tap = clamp(uv + vec2<f32>(cos(th), sin(th)) * r * filter_r, uv_min, uv_max);
    vis += textureSampleCompareLevel(csm3_depth, csm3_sampler, tap, reference);
  }
  return vis / 8.0;
}

fn csm3_projected_shadow(position: vec3<f32>, normal: vec3<f32>, view_depth: f32, frag_xy: vec2<f32>) -> f32 {
  let shifted = position + normal * csm3_info.options.y;
  var shadow = 1.0;
  if (view_depth >= csm3_info.cascade_2.x && view_depth < csm3_info.cascade_2.y) {
    let s2 = csm3_sample_cascade_pcss(csm3_info.clip_2, csm3_info.tile_2, shifted, frag_xy);
    shadow = mix(s2, shadow, smoothstep(csm3_info.cascade_2.z, csm3_info.cascade_2.y, view_depth));
  }
  if (view_depth >= csm3_info.cascade_1.x && view_depth < csm3_info.cascade_1.y) {
    let s1 = csm3_sample_cascade_pcss(csm3_info.clip_1, csm3_info.tile_1, shifted, frag_xy);
    shadow = mix(s1, shadow, smoothstep(csm3_info.cascade_1.z, csm3_info.cascade_1.y, view_depth));
  }
  if (view_depth >= csm3_info.cascade_0.x && view_depth < csm3_info.cascade_0.y) {
    let s0 = csm3_sample_cascade_pcss(csm3_info.clip_0, csm3_info.tile_0, shifted, frag_xy);
    shadow = mix(s0, shadow, smoothstep(csm3_info.cascade_0.z, csm3_info.cascade_0.y, view_depth));
  }
  return mix(1.0, shadow, csm3_info.options.z);
}
`;
}

// Fixed 3x3 PCF, WebGPU clip depth 0..1, framebuffer Y downward. CompareLevel
// deliberately has no implicit derivatives: lit branches and alpha discard may
// be nonuniform. See https://www.w3.org/TR/WGSL/#texturesamplecomparelevel.
export function projectedShadowWgsl(group, sun = false) {
  return /* wgsl */ `
struct ProjectedShadow { clip_from_world: mat4x4<f32>, options: vec4<f32>, texel: vec4<f32>${sun ? ", clip_from_world_1: mat4x4<f32>, tile_0: vec4<f32>, tile_1: vec4<f32>, cascade_0: vec4<f32>, cascade_1: vec4<f32>" : ""} }
// Fragment framebuffer coordinate (screenCoordinate), set by fragment_main.
var<private> f3d_frag_coord: vec2<f32>;
@group(${group}) @binding(1) var<uniform> shadow_info: ProjectedShadow;
@group(${group}) @binding(2) var shadow_depth: texture_depth_2d;
@group(${group}) @binding(3) var shadow_sampler: sampler_comparison;
${sun ? `// r186 SunShadowNode / getSunShadow: one cascade, filtered over the atlas.
fn sun_cascade_shadow(clip_from_world: mat4x4<f32>, tile: vec4<f32>, shifted: vec3<f32>) -> f32 {
  let clip = clip_from_world * vec4<f32>(shifted, 1.0);
  let ndc = clip.xyz / clip.w;
  let local = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (any(local < vec2<f32>(0.0)) || any(local > vec2<f32>(1.0)) || ndc.z > 1.0) { return 1.0; }
  let uv = tile.xy + local * tile.zw;
  let reference = ndc.z - shadow_info.options.y;
  // In vogel5/cascade modes (texel.w == 1 or 2), texel.y stores glFragHeight (>0 on WebGL
  // surface, 0 on WebGPU) so the 96-byte shadow uniform budget stays unchanged.
  let gl_h = shadow_info.texel.y;
  let fc = select(f3d_frag_coord, vec2<f32>(f3d_frag_coord.x, gl_h - f3d_frag_coord.y), gl_h > 0.0);
  let y_sign = select(1.0, -1.0, gl_h > 0.0);
  let phi = fract(52.9829189 * fract(dot(fc, vec2<f32>(0.06711056, 0.00583715)))) * 6.28318530718;
  let radius = shadow_info.texel.z * shadow_info.texel.x;
  var visible = 0.0;
  for (var i = 0; i < 5; i++) {
    let r = sqrt((f32(i) + 0.5) / 5.0);
    let theta = f32(i) * 2.399963229728653 + phi;
    visible += textureSampleCompareLevel(shadow_depth, shadow_sampler, uv + vec2<f32>(cos(theta), sin(theta) * y_sign) * r * radius, reference);
  }
  return visible / 5.0;
}
` : ""}fn projected_shadow(position: vec3<f32>, normal: vec3<f32>) -> f32 {
  let shifted = position + normal * shadow_info.options.z;${sun ? `
  if (shadow_info.texel.w == 2.0) {
    // Cascades back to front; each fade band blends into the one behind it.
    let view_depth = -(dot(lighting.view_z.xyz, position) + lighting.view_z.w);
    var shadow = 1.0;
    if (view_depth >= shadow_info.cascade_1.x && view_depth < shadow_info.cascade_1.y) {
      shadow = mix(sun_cascade_shadow(shadow_info.clip_from_world_1, shadow_info.tile_1, shifted), shadow,
        smoothstep(shadow_info.cascade_1.z, shadow_info.cascade_1.y, view_depth));
    }
    if (view_depth >= shadow_info.cascade_0.x && view_depth < shadow_info.cascade_0.y) {
      shadow = mix(sun_cascade_shadow(shadow_info.clip_from_world, shadow_info.tile_0, shifted), shadow,
        smoothstep(shadow_info.cascade_0.z, shadow_info.cascade_0.y, view_depth));
    }
    return mix(1.0, shadow, shadow_info.options.w);
  }` : ""}
  let clip = shadow_info.clip_from_world * vec4<f32>(shifted, 1.0);
  if (clip.w <= 0.0) { return 1.0; }
  let ndc = clip.xyz / clip.w;
  if (any(ndc.xy < vec2<f32>(-1.0)) || any(ndc.xy > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) { return 1.0; }
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let reference = ndc.z - shadow_info.options.y;
  var visible = 0.0;
  if (shadow_info.texel.w == 3.0) {
    // Opt-in PCSS (Percentage-Closer Soft Shadows): 12-tap IGN Vogel blocker search
    // using raw depth reads via textureLoad(shadow_depth, ...), contact-hardening
    // penumbra estimation, and 16-tap variable-radius hardware PCF.
    let phi = fract(52.9829189 * fract(dot(f3d_frag_coord, vec2<f32>(0.06711056, 0.00583715)))) * 6.28318530718;
    let dims = vec2<f32>(textureDimensions(shadow_depth));
    let max_coord = vec2<i32>(dims) - vec2<i32>(1);
    let light_size = max(shadow_info.texel.z, 0.5);
    let search_radius = light_size * 4.0 * shadow_info.texel.xy;
    var blocker_sum = 0.0;
    var blocker_count = 0.0;
    for (var i = 0; i < 12; i++) {
      let r = sqrt((f32(i) + 0.5) / 12.0);
      let theta = f32(i) * 2.399963229728653 + phi;
      let tap_uv = clamp(uv + vec2<f32>(cos(theta), sin(theta)) * r * search_radius, vec2<f32>(0.0), vec2<f32>(1.0));
      let texel_coord = clamp(vec2<i32>(tap_uv * dims), vec2<i32>(0), max_coord);
      let depth_sample = textureLoad(shadow_depth, texel_coord, 0);
      if (depth_sample < reference) {
        blocker_sum += depth_sample;
        blocker_count += 1.0;
      }
    }
    if (blocker_count == 0.0) {
      return 1.0;
    }
    let avg_blocker = blocker_sum / blocker_count;
    let receiver_dist = max(reference - avg_blocker, 0.0);
    // Contact hardening: tiny penumbra right at contact (receiver_dist ~ 0),
    // smoothly widening as occluder-to-receiver separation grows.
    let penumbra_texels = clamp(light_size * (0.75 + 24.0 * receiver_dist / max(avg_blocker, 0.02)), 0.75, light_size * 6.0);
    let filter_radius = penumbra_texels * shadow_info.texel.xy;
    for (var j = 0; j < 16; j++) {
      let r = sqrt((f32(j) + 0.5) / 16.0);
      let theta = f32(j) * 2.399963229728653 + phi;
      let tap = clamp(uv + vec2<f32>(cos(theta), sin(theta)) * r * filter_radius, vec2<f32>(0.0), vec2<f32>(1.0));
      visible += textureSampleCompareLevel(shadow_depth, shadow_sampler, tap, reference);
    }
    return mix(1.0, visible / 16.0, shadow_info.options.w);
  }
  if (shadow_info.texel.w == 1.0) {
    // r186 PCFShadowFilter: five Vogel-disk taps of radius * texelSize.x,
    // rotated per pixel by interleaved gradient noise; clamp-to-edge taps.
    // On WebGL-authored renders, gl_FragCoord.y is bottom-left (H - position.y)
    // and shadowCoord.y is upward (-sin(theta) in WebGPU top-left texture UV).
    let gl_h = shadow_info.texel.y;
    let fc = select(f3d_frag_coord, vec2<f32>(f3d_frag_coord.x, gl_h - f3d_frag_coord.y), gl_h > 0.0);
    let y_sign = select(1.0, -1.0, gl_h > 0.0);
    let phi = fract(52.9829189 * fract(dot(fc, vec2<f32>(0.06711056, 0.00583715)))) * 6.28318530718;
    let radius = shadow_info.texel.z * shadow_info.texel.x;
    for (var i = 0; i < 5; i++) {
      let r = sqrt((f32(i) + 0.5) / 5.0);
      let theta = f32(i) * 2.399963229728653 + phi;
      visible += textureSampleCompareLevel(shadow_depth, shadow_sampler, uv + vec2<f32>(cos(theta), sin(theta) * y_sign) * r * radius, reference);
    }
    return mix(1.0, visible / 5.0, shadow_info.options.w);
  }
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let tap = uv + vec2<f32>(f32(x), f32(y)) * shadow_info.texel.xy;
      if (any(tap < vec2<f32>(0.0)) || any(tap > vec2<f32>(1.0))) { visible += 1.0; }
      else { visible += textureSampleCompareLevel(shadow_depth, shadow_sampler, tap, reference); }
    }
  }
  return mix(1.0, visible / 9.0, shadow_info.options.w);
}
`;
}

/** Snapshot a current map before any receiver GPU work, using its owning device. */
export function packProjectedShadow(device, input, lighting, output, fail) {
  if (!input || typeof input !== "object" || Array.isArray(input))
    fail("ANIMATION_RENDER_SHADOW", "Expected a projected shadow descriptor");
  for (const key of Object.keys(input))
    if (!["map", "lightIndex", "bias", "normalBias", "strength", "filter", "radius", "cascades", "glFragHeight"].includes(key))
      fail("ANIMATION_RENDER_SHADOW", `Unsupported shadow field: ${key}`);
  const { map, lightIndex = 0, bias = 0.0005, normalBias = 0, strength = 1, filter = "pcf3x3", radius = 1, glFragHeight = 0 } = input;
  if (!["pcf3x3", "vogel5", "pcss"].includes(filter) || typeof radius !== "number" || !Number.isFinite(Math.fround(radius)) || radius < 0 ||
      typeof glFragHeight !== "number" || !Number.isFinite(Math.fround(glFragHeight)) || glFragHeight < 0)
    fail("ANIMATION_RENDER_SHADOW", "Invalid shadow filter or radius");
  if (
    !Number.isSafeInteger(lightIndex) ||
    lightIndex < 0 ||
    lightIndex >= lighting[4] ||
    ![0, 2].includes(lighting[8 + lightIndex * 16 + 7])
  )
    fail("ANIMATION_RENDER_SHADOW", "Select an existing directional or spot light");
  if (
    ![bias, normalBias, strength].every(
      (v) => typeof v === "number" && Number.isFinite(Math.fround(v)),
    ) ||
    Math.abs(bias) > 1 ||
    normalBias < 0 ||
    strength < 0 ||
    strength > 1
  )
    fail("ANIMATION_RENDER_SHADOW", "Invalid shadow bias or strength");
  if (typeof map?.sample !== "function" || typeof map?.whenIdle !== "function")
    fail("ANIMATION_RENDER_SHADOW", "Expected an owned animation shadow map");
  const snapshot = map.sample(device);
  if (
    !snapshot ||
    !snapshot.view ||
    !snapshot.sampler ||
    !Object.isFrozen(snapshot) ||
    !Number.isSafeInteger(snapshot.version) ||
    snapshot.version < 1 ||
    ![snapshot.width, snapshot.height].every(
      (v) => Number.isSafeInteger(v) && v > 0 && v <= device.limits.maxTextureDimension2D,
    ) ||
    !Array.isArray(snapshot.viewProjection) ||
    snapshot.viewProjection.length !== 16 ||
    snapshot.viewProjection.some((v) => typeof v !== "number" || !Number.isFinite(Math.fround(v)))
  )
    fail("ANIMATION_RENDER_SHADOW", "Invalid shadow map snapshot");
  output.fill(0);
  output.set(snapshot.viewProjection);
  output.set([lightIndex, bias, normalBias, strength], 16);
  const usesVogel = input.cascades !== undefined || filter === "vogel5";
  output.set([1 / snapshot.width, usesVogel ? glFragHeight : 1 / snapshot.height, radius, filter === "pcss" ? 3 : filter === "vogel5" ? 1 : 0], 20);
  if (input.cascades !== undefined) {
    // Two cascades: matrices, atlas tiles (uv rects) and (begin, end, fade) depths.
    const cascades = input.cascades;
    if (output.length < (SHADOW_UNIFORM_BYTES + SUN_SHADOW_EXTRA_BYTES) / 4 || !Array.isArray(cascades) || cascades.length !== 2 ||
        !cascades.every((c) => c?.viewProjection?.length === 16 && c.tile?.length === 4 && c.cascade?.length === 4 &&
          [...c.viewProjection, ...c.tile, ...c.cascade].every((v) => typeof v === "number" && Number.isFinite(Math.fround(v)))))
      fail("ANIMATION_RENDER_SHADOW", "Cascaded shadows need two cascades on the Three.js light profile");
    output.set(cascades[0].viewProjection, 0);
    output[23] = 2;
    output.set(cascades[1].viewProjection, 24);
    output.set(cascades[0].tile, 40); output.set(cascades[1].tile, 44);
    output.set(cascades[0].cascade, 48); output.set(cascades[1].cascade, 52);
  }
  return {
    map,
    snapshot,
    check() {
      if (map.sample(device) !== snapshot)
        fail("ANIMATION_RENDER_SHADOW", "Shadow map changed while preparing the receiver");
    },
  };
}
