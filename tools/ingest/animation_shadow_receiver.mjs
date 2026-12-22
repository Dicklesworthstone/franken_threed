/** Projected depth comparison shared by lit animation shader variants. */
export const SHADOW_UNIFORM_BYTES = 96;
// The Three.js light profile appends a second cascade matrix plus two
// (tile, cascade) vec4 pairs for cascaded SunLight shadows.
export const SUN_SHADOW_EXTRA_BYTES = 128;
// A 16x16 grid of outward-rounded depth intervals. The first 128 bytes of
// this payload double as cascade parameters when the map changes modes.
export const TILED_SHADOW_BYTES = SHADOW_UNIFORM_BYTES + 16 * 16 * 2;
function tileReduction(size) {
  return /* wgsl */ `
@group(0) @binding(0) var depths:texture_depth_2d;
@group(0) @binding(1) var<storage,read_write> words:array<u32,${SHADOW_UNIFORM_BYTES/4+(1024/size)**2/2}>;
var<workgroup> ranges:array<vec4f,256>;
@compute @workgroup_size(16,16)
fn summarize(@builtin(workgroup_id) block:vec3u,@builtin(local_invocation_id) lane:vec3u,
             @builtin(local_invocation_index) i:u32){
  // Each group owns two adjacent tiles and writes one complete word.
  let origin=block.xy*vec2u(${2*size},${size})+lane.xy;
  var bounds=vec4f(1,1,0,0);
  for(var y=0u;y<${size}u;y+=16u){
    for(var x=0u;x<${size}u;x+=16u){
      let p=vec2i(origin+vec2u(x,y));
      let z=vec2f(textureLoad(depths,p,0),textureLoad(depths,p+vec2i(${size},0),0));
      bounds=vec4f(min(bounds.xy,z),max(bounds.zw,z));
    }
  }
  ranges[i]=bounds;
  for(var stride=128u;stride>0u;stride>>=1u){
    workgroupBarrier();
    if(i<stride){
      let other=ranges[i+stride];
      bounds=vec4f(min(bounds.xy,other.xy),max(bounds.zw,other.zw));
      ranges[i]=bounds;
    }
  }
  if(i==0u){
    let lo=vec2u(floor(bounds.xy*255.0));
    let hi=vec2u(ceil(bounds.zw*255.0));
    words[24u+block.x+${512/size}u*block.y]=lo.x|(hi.x<<8u)|(lo.y<<16u)|(hi.y<<24u);
  }
}`;
}

export function createShadowTiles(device, tileSize=64) {
  if(tileSize!==64 && tileSize!==128)throw new RangeError("Unsupported shadow tile size");
  let last, ready, pipeline;
  return (encoder, buffer, snapshot, words) => {
    // Only synthesized directional PCSS with a bounded footprint. A new
    // frozen snapshot is published even for an in-place depth redraw.
    if (words[23] < 4 || words[23] > 6 || words[22] > 5 ||
        snapshot.width !== 1024 || snapshot.height !== 1024) {
      // A full header upload (including a cascade) replaces the bounds.
      ready = last = null;
      return;
    }
    if (last !== snapshot) {
      last = snapshot;
      ready = null;
      return;
    }
    if (ready !== buffer) {
      pipeline ??= device.createComputePipeline({layout:"auto", compute:{
        module:device.createShaderModule({label:"F3D shadow depth bounds",code:tileReduction(tileSize)}),entryPoint:"summarize"}});
      const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
        {binding:0,resource:snapshot.view},{binding:1,resource:{buffer}}]});
      const pass=encoder.beginComputePass({label:"F3D shadow depth bounds"});
      const rows=1024/tileSize;
      pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(rows/2,rows);pass.end();
      ready=buffer;
    }
    // Modes 8..10 select the tiled form of modes 4..6. Publish only
    // the 96-byte header so subsequent submissions retain the ranges.
    words[23]+=4;
    return true;
  };
}
// Opt-in 3-cascade texture_depth_2d_array Auto-CSM3 + orthographic world-space
// Temporal IGN PCSS uniform block (exact 320 B, validated by Naga in f3d-shader).
export const CSM3_SHADOW_UNIFORM_BYTES = 320;

/**
 * Opt-in 3-Layer `texture_depth_2d_array` Auto-CSM3 + Orthographic World-Space
 * Temporally-Jittered IGN PCSS WGSL helper (`--visual-preset studio|cinematic`,
 * `isParity: false`).
 *
 * - Exact 320 B `Csm3Shadow` uniform block (`3 * mat4x4 + 8 * vec4`).
 * - Strict tightest-cascade selection (~90% of pixels evaluate 1 cascade) with
 *   smooth blending only across the +10% fitted overlap band (no white seams).
 * - Orthographic world-space penumbra sizing (`recv_world_dist = (ref - avg_blocker) * z_depth`,
 *   divided by `texel_world_size`) so penumbra width stays physically consistent in
 *   world meters across cascade transitions.
 * - Per-cascade `normal_bias` scaled to `texel_world_size`.
 * - 6-tap golden-angle Vogel blocker search + 8-tap variable-radius hardware PCF
 *   rotated per frame via `frame_index % 64`.
 */
export function projectedCsm3PcssWgsl(group, includeReceiverWrapper = false) {
  return /* wgsl */ `
struct Csm3Shadow {
  clip_0: mat4x4<f32>,
  clip_1: mat4x4<f32>,
  clip_2: mat4x4<f32>,
  meta_0: vec4<f32>,    // (zDepth, texelWorldSize, normalBiasWorld, depthBiasExtra)
  meta_1: vec4<f32>,
  meta_2: vec4<f32>,
  cascade_0: vec4<f32>, // (zNear, zFarEff, fadeStart, radius)
  cascade_1: vec4<f32>,
  cascade_2: vec4<f32>,
  options: vec4<f32>,   // (bias, baseNormalBias, strength, lightSize)
  texel: vec4<f32>,     // (1/layerW, 1/layerH, frameIndex, lightIndex)
}
// Fragment framebuffer coordinate (screenCoordinate), set by fragment_main.
var<private> f3d_frag_coord: vec2<f32>;
// World-space shadow thickness (meters) captured directly from VQ2.6 PCSS blocker search (F3D-VQ2.27, 0 extra fetches).
var<private> f3d_last_shadow_thickness: f32 = 0.0;
@group(${group}) @binding(1) var<uniform> csm3_info: Csm3Shadow;
@group(${group}) @binding(2) var csm3_depth: texture_depth_2d_array;
@group(${group}) @binding(3) var csm3_sampler: sampler_comparison;

fn csm3_temporal_ign(frag_xy: vec2<f32>, frame_f: f32) -> f32 {
  let j = (frame_f % 64.0) * 5.588238;
  return fract(52.9829189 * fract(dot(frag_xy + vec2<f32>(j, j * 0.713), vec2<f32>(0.06711056, 0.00583715))));
}

fn csm3_sample_cascade_pcss_ex(
  layer: i32,
  clip_from_world: mat4x4<f32>,
  c_meta: vec4<f32>,
  position: vec3<f32>,
  normal: vec3<f32>,
  frag_xy: vec2<f32>
) -> vec2<f32> {
  let shifted = position + normal * c_meta.z;
  let clip = clip_from_world * vec4<f32>(shifted, 1.0);
  if (clip.w <= 1e-5) { return vec2<f32>(1.0, 0.0); }
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) {
    return vec2<f32>(1.0, 0.0);
  }
  let reference = ndc.z - (csm3_info.options.x + c_meta.w);
  let phi = csm3_temporal_ign(frag_xy, csm3_info.texel.z) * 6.28318530718;
  let dims = vec2<f32>(textureDimensions(csm3_depth));
  let max_c = vec2<i32>(dims) - vec2<i32>(1);
  let z_depth = max(c_meta.x, 1e-4);
  let texel_world = max(c_meta.y, 1e-5);
  let light_size = max(csm3_info.options.w, 0.25);

  let search_world = max(0.08 * light_size, texel_world * 2.5);
  let search_texels = clamp(search_world / texel_world, 2.5, 18.0);
  let search_r = search_texels * csm3_info.texel.xy;

  // 6-tap temporally-jittered Vogel blocker search (resolved across frames by TAA)
  var blocker_sum = 0.0;
  var blocker_cnt = 0.0;
  for (var i = 0; i < 6; i++) {
    let r = sqrt((f32(i) + 0.5) / 6.0);
    let th = f32(i) * 2.399963229728653 + phi;
    let tap_uv = clamp(uv + vec2<f32>(cos(th), sin(th)) * r * search_r, vec2<f32>(0.0), vec2<f32>(1.0));
    let tc = clamp(vec2<i32>(tap_uv * dims), vec2<i32>(0), max_c);
    let d = textureLoad(csm3_depth, tc, layer, 0);
    if (d < reference) {
      blocker_sum += d;
      blocker_cnt += 1.0;
    }
  }
  if (blocker_cnt == 0.0) { return vec2<f32>(1.0, 0.0); }
  let avg_blocker = blocker_sum / blocker_cnt;
  // Orthographic world-space penumbra sizing & backlit thickness: distance along light ray = (ref - avg_blocker) * z_depth.
  let recv_world_dist = max(reference - avg_blocker, 0.0) * z_depth;
  let penumbra_world = recv_world_dist * (0.018 * light_size);
  let penumbra_texels = clamp(penumbra_world / texel_world, 0.75, 16.0);
  let filter_r = penumbra_texels * csm3_info.texel.xy;

  // 8-tap temporally-jittered variable-radius hardware PCF
  var vis = 0.0;
  for (var j = 0; j < 8; j++) {
    let r = sqrt((f32(j) + 0.5) / 8.0);
    let th = f32(j) * 2.399963229728653 + phi + 0.5;
    let tap = clamp(uv + vec2<f32>(cos(th), sin(th)) * r * filter_r, vec2<f32>(0.0), vec2<f32>(1.0));
    vis += textureSampleCompareLevel(csm3_depth, csm3_sampler, tap, layer, reference);
  }
  return vec2<f32>(vis / 8.0, recv_world_dist);
}

fn csm3_sample_cascade_pcss(
  layer: i32,
  clip_from_world: mat4x4<f32>,
  c_meta: vec4<f32>,
  position: vec3<f32>,
  normal: vec3<f32>,
  frag_xy: vec2<f32>
) -> f32 {
  return csm3_sample_cascade_pcss_ex(layer, clip_from_world, c_meta, position, normal, frag_xy).x;
}

fn csm3_projected_shadow(position: vec3<f32>, normal: vec3<f32>, view_depth: f32, frag_xy: vec2<f32>) -> f32 {
  f3d_last_shadow_thickness = 0.0;
  if (view_depth < csm3_info.cascade_0.x || view_depth >= csm3_info.cascade_2.y) {
    return 1.0;
  }
  var res = vec2<f32>(1.0, 0.0);
  if (view_depth < csm3_info.cascade_0.y) {
    res = csm3_sample_cascade_pcss_ex(0i, csm3_info.clip_0, csm3_info.meta_0, position, normal, frag_xy);
    if (view_depth > csm3_info.cascade_0.z) {
      let r1 = csm3_sample_cascade_pcss_ex(1i, csm3_info.clip_1, csm3_info.meta_1, position, normal, frag_xy);
      res = mix(res, r1, smoothstep(csm3_info.cascade_0.z, max(csm3_info.cascade_0.y, csm3_info.cascade_0.z + 1e-4), view_depth));
    }
  } else if (view_depth < csm3_info.cascade_1.y) {
    res = csm3_sample_cascade_pcss_ex(1i, csm3_info.clip_1, csm3_info.meta_1, position, normal, frag_xy);
    if (view_depth > csm3_info.cascade_1.z) {
      let r2 = csm3_sample_cascade_pcss_ex(2i, csm3_info.clip_2, csm3_info.meta_2, position, normal, frag_xy);
      res = mix(res, r2, smoothstep(csm3_info.cascade_1.z, max(csm3_info.cascade_1.y, csm3_info.cascade_1.z + 1e-4), view_depth));
    }
  } else {
    let r2 = csm3_sample_cascade_pcss_ex(2i, csm3_info.clip_2, csm3_info.meta_2, position, normal, frag_xy);
    res = mix(r2, vec2<f32>(1.0, 0.0), smoothstep(csm3_info.cascade_2.z, max(csm3_info.cascade_2.y, csm3_info.cascade_2.z + 1e-4), view_depth));
  }
  f3d_last_shadow_thickness = res.y;
  return mix(1.0, res.x, csm3_info.options.z);
}${includeReceiverWrapper ? `

fn projected_shadow(position: vec3<f32>, normal: vec3<f32>) -> f32 {
  let view_depth = -(dot(lighting.view_z.xyz, position) + lighting.view_z.w);
  return csm3_projected_shadow(position, normal, view_depth, f3d_frag_coord);
}` : ""}
`;
}

// Fixed 3x3 PCF, WebGPU clip depth 0..1, framebuffer Y downward. CompareLevel
// deliberately has no implicit derivatives: lit branches and alpha discard may
// be nonuniform. See https://www.w3.org/TR/WGSL/#texturesamplecomparelevel.
export function projectedShadowWgsl(group, sun = false, glRows = false, spots = false, tiles = false) {
  const layer = spots ? "layer, " : "";
  const tileSize=tiles===128?128:64;
  const rows=1024/tileSize;
  // The atlas stays top-down even when the receiver is already in GL rows.
  // Its Vogel offsets need the GL sign independently of the noise coordinate.
  const tapSign = glRows ? '-1.0' : 'select(1.0, -1.0, gl_h > 0.0)';
  return /* wgsl */ `
struct ProjectedShadow { clip_from_world: mat4x4<f32>, options: vec4<f32>, texel: vec4<f32>${tiles ? `, payload: array<vec4u,${rows*rows/8}>` : sun ? ", clip_from_world_1: mat4x4<f32>, tile_0: vec4<f32>, tile_1: vec4<f32>, cascade_0: vec4<f32>, cascade_1: vec4<f32>" : ""} }
// Fragment framebuffer coordinate (screenCoordinate), set by fragment_main.
var<private> f3d_frag_coord: vec2<f32>;
@group(${group}) @binding(1) var<uniform> ${spots ? "spot_layers: array<ProjectedShadow, 3>" : "shadow_info: ProjectedShadow"};
@group(${group}) @binding(2) var shadow_depth: texture_depth_2d${spots ? "_array" : ""};
@group(${group}) @binding(3) var shadow_sampler: sampler_comparison;
${tiles ? `fn depth_range(tile:vec2u)->vec2f {
  let pair=shadow_info.payload[${rows/8}u*tile.y+tile.x/8u][(tile.x/2u)&3u];
  let interval=pair>>((tile.x&1u)*16u);
  return vec2f(f32(interval&255u),f32((interval>>8u)&255u))/255.0;
}` : ""}
${sun ? `// r186 SunShadowNode / getSunShadow: one cascade, filtered over the atlas.
fn sun_cascade_shadow(clip_from_world: mat4x4<f32>, tile: vec4<f32>, shifted: vec3<f32>) -> f32 {
  let clip = clip_from_world * vec4<f32>(shifted, 1.0);
  let ndc = clip.xyz / clip.w;
  let local = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (any(local < vec2<f32>(0.0)) || any(local > vec2<f32>(1.0)) || ndc.z > 1.0) { return 1.0; }
  let uv = tile.xy + local * tile.zw;
  let reference = ndc.z - shadow_info.options.y;
  // A positive glFragHeight converts a top-down receiver to GL noise coordinates.
  let gl_h = shadow_info.texel.y;
  let fc = select(f3d_frag_coord, vec2<f32>(f3d_frag_coord.x, gl_h - f3d_frag_coord.y), gl_h > 0.0);
  let y_sign = ${tapSign};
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
` : ""}fn projected_shadow(position: vec3<f32>, normal: vec3<f32>${spots ? ", layer: i32" : ""}) -> f32 {${spots ? "\n  let shadow_info = spot_layers[layer];" : ""}
  let shifted = position + normal * shadow_info.options.z;${sun ? `
  if (shadow_info.texel.w == 2.0) {${tiles ? `
    // The same 128 bytes carry the original two-cascade parameters.
    let payload=shadow_info.payload;
    let second=mat4x4f(bitcast<vec4f>(payload[0]),bitcast<vec4f>(payload[1]),
                        bitcast<vec4f>(payload[2]),bitcast<vec4f>(payload[3]));
    let tile0=bitcast<vec4f>(payload[4]);
    let tile1=bitcast<vec4f>(payload[5]);
    let cascade0=bitcast<vec4f>(payload[6]);
    let cascade1=bitcast<vec4f>(payload[7]);` : `
    let second=shadow_info.clip_from_world_1;
    let tile0=shadow_info.tile_0;
    let tile1=shadow_info.tile_1;
    let cascade0=shadow_info.cascade_0;
    let cascade1=shadow_info.cascade_1;`}
    // Cascades back to front; each fade band blends into the one behind it.
    let view_depth = -(dot(lighting.view_z.xyz, position) + lighting.view_z.w);
    var shadow = 1.0;
    if (view_depth >= cascade1.x && view_depth < cascade1.y) {
      shadow = mix(sun_cascade_shadow(second, tile1, shifted), shadow,
        smoothstep(cascade1.z, cascade1.y, view_depth));
    }
    if (view_depth >= cascade0.x && view_depth < cascade0.y) {
      shadow = mix(sun_cascade_shadow(shadow_info.clip_from_world, tile0, shifted), shadow,
        smoothstep(cascade0.z, cascade0.y, view_depth));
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
  let mode = ${tiles ? "select(shadow_info.texel.w, shadow_info.texel.w - 4.0, shadow_info.texel.w >= 8.0)" : "shadow_info.texel.w"};
  let plane = mode == 4.0 || mode == 6.0;
  let fitted = mode >= 5.0;
  if (shadow_info.texel.w == 3.0 || plane || fitted) {
    // Opt-in PCSS (Percentage-Closer Soft Shadows): 12-tap IGN Vogel blocker search
    // using raw depth reads via textureLoad(shadow_depth, ...), contact-hardening
    // penumbra estimation, and 16-tap variable-radius hardware PCF.
    let phi = fract(52.9829189 * fract(dot(f3d_frag_coord, vec2<f32>(0.06711056, 0.00583715)))) * 6.28318530718;
    // Rotate a single jittered direction by the golden angle at each tap.
    let start = vec2f(cos(phi), sin(phi));
    let turn = mat2x2f(-0.737368878, 0.675490294, -0.675490294, -0.737368878);
    var direction = start;
    let dims = vec2<f32>(textureDimensions(shadow_depth));
    let max_coord = vec2<i32>(dims) - vec2<i32>(1);
    let light_size = max(shadow_info.texel.z, 0.5);
    let search_radius = light_size * 4.0 * shadow_info.texel.xy;
    var gradient = vec2f(0);
    var step_z = 0.0;
    var compare_z = reference;
    if (plane) {
      // Orthographic rows are orthogonal. Express the normal in light
      // space and measure depth change per UV, including texture Y flip.
      let rows = transpose(shadow_info.clip_from_world);
      let x = rows[0].xyz * 0.5;
      let y = rows[1].xyz * -0.5;
      let z = rows[2].xyz;
      let normal_z = dot(normal,normalize(z));
      let slope = -length(z) * select(-1.0,1.0,normal_z>=0.0) / max(abs(normal_z),0.12);
      gradient = slope * vec2f(dot(normal,x)/dot(x,x),dot(normal,y)/dot(y,y));
      step_z = length(z) * max(shadow_info.texel.x/length(x),shadow_info.texel.y/length(y));
      // Hardware bilinear PCF shares a single reference across four
      // texels. Cover this footprint only, independent of the blur radius.
      compare_z -= 0.18*step_z + dot(abs(gradient),shadow_info.texel.xy) + 2e-7;
    }
    var strength = shadow_info.options.w;
    if (fitted) {
      strength *= 1.0 - smoothstep(0.68, 0.98, max(abs(ndc.x), abs(ndc.y)));
    }${tiles ? `
    if (shadow_info.texel.w >= 8.0) {
      // The blocker disk reaches 4 radii, PCF reaches 6 plus its bilinear
      // neighbors. With radius <=5 the full span is under 64 texels.
      let reach=6.0*light_size+1.5;
      let lo=vec2u(max(vec2f(0),uv*dims-reach))/${tileSize}u;
      let hi=vec2u(min(dims-1.0,uv*dims+reach))/${tileSize}u;
      let a=depth_range(lo);
      let b=depth_range(hi);
      let c=depth_range(vec2u(lo.x,hi.y));
      let d=depth_range(vec2u(hi.x,lo.y));
      let zmin=min(min(a.x,b.x),min(c.x,d.x));
      let zmax=max(max(a.y,b.y),max(c.y,d.y));
      let margin=dot(abs(gradient),reach*shadow_info.texel.xy)+2e-6;
      if(compare_z+margin<zmin){return 1.0;}
      if(compare_z-margin>zmax && zmax<1.0){return 1.0-strength;}
    }` : ""}
    var blocker_sum = 0.0;
    var blocker_count = 0.0;
    for (var i = 0; i < 12; i++) {
      // Retain a center sample and concentrate the next taps near it so
      // narrow blockers cannot fall between the center and the outer ring.
      let t = (f32(i) + select(0.5,0.0,plane)) / 12.0;
      let r = select(sqrt(t), t, plane && fitted);
      let tap_uv = clamp(uv + direction * r * search_radius, vec2<f32>(0.0), vec2<f32>(1.0));
      direction = turn * direction;
      let texel_coord = clamp(vec2<i32>(tap_uv * dims), vec2<i32>(0), max_coord);
      let depth_sample = textureLoad(shadow_depth, texel_coord, ${layer}0);
      let delta = (vec2f(texel_coord)+0.5)/dims - uv;
      let blocker = depth_sample - dot(gradient,delta);
      if (blocker < compare_z) {
        blocker_sum += blocker;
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
    var penumbra_texels = clamp(light_size * (0.75 + 24.0 * receiver_dist / max(avg_blocker, 0.02)), 0.75, light_size * 6.0);
    if (plane) {
      // A directional source subtends a constant angle. Its penumbra
      // depends on separation in texels, not absolute light-camera Z.
      // The filter samples a disk radius. The 0.009-radian solar spread
      // at the default light size of three is its full diameter.
      let spread = select(0.034, 0.0015, fitted) * light_size;
      let width = spread*receiver_dist/max(step_z,1e-12);
      penumbra_texels = min(select(0.8 + width, sqrt(0.64 + width*width), fitted), light_size*6.0);
    }
    let filter_radius = penumbra_texels * shadow_info.texel.xy;
    direction = start;
    for (var j = 0; j < 16; j++) {
      let r = sqrt((f32(j) + 0.5) / 16.0);
      let tap = clamp(uv + direction * r * filter_radius, vec2<f32>(0.0), vec2<f32>(1.0));
      direction = turn * direction;
      visible += textureSampleCompareLevel(shadow_depth, shadow_sampler, tap, ${layer}compare_z + dot(gradient,tap-uv));
    }
    return mix(1.0, visible / 16.0, strength);
  }
  if (shadow_info.texel.w == 1.0) {
    // r186 PCFShadowFilter: five Vogel-disk taps of radius * texelSize.x,
    // rotated per pixel by interleaved gradient noise; clamp-to-edge taps.
    // On WebGL-authored renders, gl_FragCoord.y is bottom-left (H - position.y)
    // and shadowCoord.y is upward (-sin(theta) in WebGPU top-left texture UV).
    let gl_h = shadow_info.texel.y;
    let fc = select(f3d_frag_coord, vec2<f32>(f3d_frag_coord.x, gl_h - f3d_frag_coord.y), gl_h > 0.0);
    let y_sign = ${tapSign};
    let phi = fract(52.9829189 * fract(dot(fc, vec2<f32>(0.06711056, 0.00583715)))) * 6.28318530718;
    let radius = shadow_info.texel.z * shadow_info.texel.x;
    for (var i = 0; i < 5; i++) {
      let r = sqrt((f32(i) + 0.5) / 5.0);
      let theta = f32(i) * 2.399963229728653 + phi;
      visible += textureSampleCompareLevel(shadow_depth, shadow_sampler, uv + vec2<f32>(cos(theta), sin(theta) * y_sign) * r * radius, ${layer}reference);
    }
    return mix(1.0, visible / 5.0, shadow_info.options.w);
  }
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let tap = uv + vec2<f32>(f32(x), f32(y)) * shadow_info.texel.xy;
      if (any(tap < vec2<f32>(0.0)) || any(tap > vec2<f32>(1.0))) { visible += 1.0; }
      else { visible += textureSampleCompareLevel(shadow_depth, shadow_sampler, tap, ${layer}reference); }
    }
  }
  return mix(1.0, visible / 9.0, shadow_info.options.w);
}
`;
}

/**
 * How far light travels between entering a body and reaching `position`, in world units, from the
 * nearest surface in the map of `projectedShadowWgsl`. Negative where that map cannot tell.
 * The caster must draw the side that faces the light: far sides only show where light leaves.
 */
export function shadowThicknessWgsl(spots = false) {
  return /* wgsl */ `
fn shadow_thickness(position: vec3<f32>, light_position: vec3<f32>${spots ? ", layer: i32" : ""}) -> f32 {${spots ? "\n  let shadow_info = spot_layers[layer];" : ""}
  // Two cascades share an atlas that this single projection does not address.
  if (shadow_info.texel.w == 2.0) { return -1.0; }
  let clip = shadow_info.clip_from_world * vec4<f32>(position, 1.0);
  if (clip.w <= 0.0) { return -1.0; }
  let ndc = clip.xyz / clip.w;
  if (any(abs(ndc.xy) > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) { return -1.0; }
  let dims = vec2<f32>(textureDimensions(shadow_depth));
  let cell = min(vec2<i32>(vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * dims), vec2<i32>(dims) - 1);
  let depth = min(textureLoad(shadow_depth, cell, ${spots ? "layer, " : ""}0), ndc.z);
  let rows = transpose(shadow_info.clip_from_world);
  let along = dot(rows[3].xyz, rows[3].xyz);
  if (along < 1e-12) { return (ndc.z - depth) / length(rows[2].xyz); }
  // Depth is a + b / w. Along a ray from the lamp, distance grows with w.
  let a = dot(rows[2].xyz, rows[3].xyz) / along;
  let b = clip.z - a * clip.w;
  return max(1.0 - b / ((depth - a) * clip.w), 0.0) * length(light_position - position);
}
`;
}

/** Snapshot a current map before any receiver GPU work, using its owning device. */
export function packProjectedShadow(device, input, lighting, output, fail, spots = false) {
  if (spots) {
    const layers = input?.spots;
    if (!Array.isArray(layers) || layers.length < 1 || layers.length > 3 ||
        Object.keys(input).some(k => !["map", "spots", "glFragHeight"].includes(k)) ||
        output.byteLength !== 3 * SHADOW_UNIFORM_BYTES)
      fail("ANIMATION_RENDER_SHADOW", "Expected one to three spotlight layers");
    output.fill(0);
    let result;
    for (let i = 0; i < layers.length; i++) {
      const {viewProjection, ...params} = layers[i] ?? {};
      const index = params.lightIndex;
      if (Object.keys(params).some(k => !["lightIndex", "bias", "normalBias", "strength", "filter", "radius"].includes(k)) ||
          !Number.isInteger(index) || lighting[8 + index * 16 + 7] !== 2 ||
          layers.slice(0, i).some(previous => previous.lightIndex === index) ||
          !Array.isArray(viewProjection) || viewProjection.length !== 16 ||
          ![...viewProjection].every(v => typeof v === "number" && Number.isFinite(Math.fround(v))))
        fail("ANIMATION_RENDER_SHADOW", "Invalid spotlight layer or source light index");
      const words = output.subarray(i * 24, (i + 1) * 24);
      const packed = packProjectedShadow(device, {...params, map: input.map, glFragHeight: input.glFragHeight}, lighting, words, fail);
      if (packed.snapshot.viewDimension !== "2d-array" || packed.snapshot.arrayLayers !== 3 ||
          (result && packed.snapshot !== result.snapshot))
        fail("ANIMATION_RENDER_SHADOW", "Expected a single current three-layer spotlight map");
      words.set(viewProjection);
      result = packed;
    }
    return result;
  }
  if (!input || typeof input !== "object" || Array.isArray(input))
    fail("ANIMATION_RENDER_SHADOW", "Expected a projected shadow descriptor");
  for (const key of Object.keys(input))
    if (!["map", "lightIndex", "bias", "normalBias", "strength", "filter", "radius", "cascades", "glFragHeight", "receiverPlane", "fitted"].includes(key))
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
  const plane = input.receiverPlane ?? false;
  const fitted = input.fitted ?? false;
  if (typeof plane !== "boolean" || typeof fitted !== "boolean" || ((plane || fitted) && (filter !== "pcss" || input.cascades !== undefined ||
      lighting[8 + lightIndex * 16 + 7] !== 0 || output[3] || output[7] || output[11] || output[15] !== 1 ||
      [0,1,2].some(i => Math.hypot(output[i],output[i+4],output[i+8]) < 1e-12))))
    fail("ANIMATION_RENDER_SHADOW", "Receiver plane requires orthographic directional PCSS");
  const usesVogel = input.cascades !== undefined || filter === "vogel5";
  const pcssMode = 3 + Number(plane) + 2 * Number(fitted);
  output.set([1 / snapshot.width, usesVogel ? glFragHeight : 1 / snapshot.height, radius, filter === "pcss" ? pcssMode : filter === "vogel5" ? 1 : 0], 20);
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

/** Snapshot and pack a 3-layer Auto-CSM3 `texture_depth_2d_array` shadow (320 B). */
export function packCsm3Shadow(device, input, lighting, output, fail) {
  if (!input || typeof input !== "object" || Array.isArray(input))
    fail("ANIMATION_RENDER_SHADOW", "Expected a CSM3 shadow descriptor");
  for (const key of Object.keys(input))
    if (!["map", "csm3", "lightIndex", "bias", "normalBias", "strength", "lightSize", "frameIndex", "cascades", "glFragHeight"].includes(key))
      fail("ANIMATION_RENDER_SHADOW", `Unsupported CSM3 shadow field: ${key}`);
  const {
    map,
    lightIndex = 0,
    bias = 0.0005,
    normalBias = 0,
    strength = 1,
    lightSize = 2.0,
    frameIndex = 0,
    cascades,
  } = input;
  if (
    !Number.isSafeInteger(lightIndex) ||
    lightIndex < 0 ||
    lightIndex >= lighting[4] ||
    lighting[8 + lightIndex * 16 + 7] !== 0
  )
    fail("ANIMATION_RENDER_SHADOW", "CSM3 shadow requires an existing directional light");
  if (
    ![bias, normalBias, strength, lightSize, frameIndex].every(
      (v) => typeof v === "number" && Number.isFinite(Math.fround(v)),
    ) ||
    Math.abs(bias) > 1 ||
    normalBias < 0 ||
    strength < 0 ||
    strength > 1 ||
    lightSize <= 0 ||
    frameIndex < 0
  )
    fail("ANIMATION_RENDER_SHADOW", "Invalid CSM3 shadow parameters");
  if (typeof map?.sample !== "function" || typeof map?.whenIdle !== "function")
    fail("ANIMATION_RENDER_SHADOW", "Expected an owned animation shadow map");
  const snapshot = map.sample(device);
  if (
    !snapshot ||
    !snapshot.view ||
    !snapshot.sampler ||
    !Object.isFrozen(snapshot) ||
    snapshot.arrayLayers !== 3 ||
    snapshot.viewDimension !== "2d-array" ||
    !Number.isSafeInteger(snapshot.version) ||
    snapshot.version < 1 ||
    ![snapshot.width, snapshot.height].every(
      (v) => Number.isSafeInteger(v) && v > 0 && v <= device.limits.maxTextureDimension2D,
    )
  )
    fail("ANIMATION_RENDER_SHADOW", "Invalid 3-layer CSM3 shadow map snapshot");
  if (
    output.length < CSM3_SHADOW_UNIFORM_BYTES / 4 ||
    !Array.isArray(cascades) ||
    cascades.length !== 3 ||
    !cascades.every(
      (c) =>
        c?.viewProjection?.length === 16 &&
        c.meta?.length === 4 &&
        c.cascade?.length === 4 &&
        [...c.viewProjection, ...c.meta, ...c.cascade].every(
          (v) => typeof v === "number" && Number.isFinite(Math.fround(v)),
        ),
    )
  )
    fail("ANIMATION_RENDER_SHADOW", "CSM3 requires three valid cascades for the 320-byte uniform block");
  output.fill(0);
  output.set(cascades[0].viewProjection, 0);
  output.set(cascades[1].viewProjection, 16);
  output.set(cascades[2].viewProjection, 32);
  output.set(cascades[0].meta, 48);
  output.set(cascades[1].meta, 52);
  output.set(cascades[2].meta, 56);
  output.set(cascades[0].cascade, 60);
  output.set(cascades[1].cascade, 64);
  output.set(cascades[2].cascade, 68);
  output.set([bias, normalBias, strength, lightSize], 72);
  output.set([1 / snapshot.width, 1 / snapshot.height, frameIndex % 64, lightIndex], 76);
  return {
    map,
    snapshot,
    check() {
      if (map.sample(device) !== snapshot)
        fail("ANIMATION_RENDER_SHADOW", "CSM3 shadow map changed while preparing the receiver");
    },
  };
}
