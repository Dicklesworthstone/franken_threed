/** Explicit final output pass for linear-sRGB scene textures. No frame loop,
 * scene traversal, or ownership of the device/input/output. The forward Studio
 * path owns a cached, filtered floor shadow when it supplies a virtual ground.
 * Tone operators port the pinned Three.js r186 shader equations (MIT):
 * https://github.com/mrdoob/three.js/blob/148ef33ecb6d2502ff796d4554abd1549c95d519/src/renderers/shaders/ShaderChunk/tonemapping_pars_fragment.glsl.js
 * Copyright three.js authors. This is an opt-in whole-image operation, NOT a
 * substitute for per-material toneMapped semantics or complete renderer parity.
 * Input is a single-sample linear RGBA8/BGRA8, RGBA16F or RGBA32F texture.
 * Source and destination extents must match; no implicit resize/filter/flip.
 * Negative radiance is clamped before mapping unless sourceOutput retains
 * the native r186 RenderOutputNode profile. Alpha is not tone mapped.
 */
import {checkedGpuOperation, scopedGpuOperation, subscribeGpuDeviceLoss, waitForGpuWork} from "./gpu_device_loss.mjs";
import {AGX_LOOK_MODES, AGX_LOOK_PARAMS, AGX_PUNCHY_SHADOW_WGSL, LINEAR_SRGB_TO_DISPLAY_P3_MATRIX} from "./visual_preset.mjs";
import {BILATERAL_LOCAL_EXPOSURE_WGSL} from "./gpu_auto_exposure.mjs";

export class AnimationOutputError extends Error {
  constructor(code, message) {
    super(`${code}: ${message}`);
    this.name = "AnimationOutputError";
    this.code = code;
  }
}
const fail = (code, message) => {
  throw new AnimationOutputError("ANIMATION_OUTPUT_" + code, message);
};
export const ANIMATION_TONE_MAPPINGS = Object.freeze([
  "none",
  "linear",
  "reinhard",
  "cineon",
  "aces-filmic",
  "agx",
  "neutral",
]);
// Private output mode. The source requested no tone mapping. Use the
// existing adapted light meter to fade AgX in only for dark scenes.
const AUTOMATIC_AGX = 7;
const formats = [
  "rgba8unorm",
  "bgra8unorm",
  "rgba8unorm-srgb",
  "bgra8unorm-srgb",
  "rgba16float",
  "rgba32float",
];
const sourceFormats = ["rgba8unorm", "bgra8unorm", "rgba16float", "rgba32float"];
const alphaModes = ["straight", "premultiplied", "opaque"];
const object = (v, label) => {
  if (!v || typeof v !== "object" || Array.isArray(v)) fail("OPTIONS", `Expected ${label}`);
  return v;
};
const positive = (v, label) => {
  if (!Number.isSafeInteger(v) || v < 1) fail("TEXTURE", `Invalid ${label}`);
  return v;
};
export function animationOutputSettings(input, defaults) {
  const mode = input.toneMapping ?? defaults.toneMapping,
    exposure = input.exposure ?? defaults.exposure;
  const inputAlpha = input.inputAlpha ?? defaults.inputAlpha,
    outputAlpha = input.outputAlpha ?? defaults.outputAlpha;
  if (!ANIMATION_TONE_MAPPINGS.includes(mode))
    fail("TONE_MAPPING", "Unknown tone mapping operator");
  // Bounded f32 exposure keeps the admitted half-float radiance domain within
  // the operators' polynomial arithmetic range, including unpremultiplication.
  if (
    typeof exposure !== "number" ||
    !Number.isFinite(exposure) ||
    exposure < 0 ||
    exposure > 65504
  )
    fail("EXPOSURE", "Exposure must be in [0,65504]");
  if (!["straight", "premultiplied"].includes(inputAlpha) || !alphaModes.includes(outputAlpha))
    fail("ALPHA", "Invalid alpha convention");
  return { toneMapping: mode, exposure, inputAlpha, outputAlpha };
}
/** Capture a working-linear to output-linear transform before preparation can
 * yield. WGSL mat3 columns each occupy 16 bytes, including their fourth padding
 * word; callers supply only the nine column-major matrix elements. */
export function animationOutputColorMatrix(input) {
  if (input === undefined || input === null) return null;
  if ((!Array.isArray(input) && !ArrayBuffer.isView(input)) || input.length !== 9)
    fail("COLOR_SPACE", "Expected nine column-major output matrix elements");
  const matrix = Array.from(input);
  if (matrix.some(value => typeof value !== "number" || !Number.isFinite(Math.fround(value))))
    fail("COLOR_SPACE", "Output matrix elements must be finite f32 values");
  return Object.freeze(matrix.map(Math.fround));
}
// Column-major matrices, like the pinned GLSL constructors. Do not transpose
// these a second time when moving between GLSL, WGSL and scalar test oracles.
export const ANIMATION_OUTPUT_WGSL = /* wgsl */ `
struct OutputInfo { exposure: f32, mode: u32, input_premultiplied: u32, output_alpha: u32 }
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> info: OutputInfo;
fn linear_to_srgb(v: vec3<f32>) -> vec3<f32> {
  return select(12.92*v,1.055*pow(max(v,vec3<f32>(0.0)),vec3<f32>(1.0/2.4))-0.055,v>vec3<f32>(0.0031308));
}
fn srgb_to_linear(v: vec3<f32>) -> vec3<f32> {
  return select(v/12.92,pow((max(v,vec3<f32>(0.0))+0.055)/1.055,vec3<f32>(2.4)),v>vec3<f32>(0.04045));
}
fn tone_map(input_color: vec3<f32>) -> vec3<f32> {
  // NoToneMapping, unlike LinearToneMapping, ignores exposure and does not clip.
  if (info.mode == 0u) { return input_color; }
  var color = input_color * info.exposure;
  if (info.mode == 1u) { return clamp(color,vec3<f32>(0.0),vec3<f32>(1.0)); }
  if (info.mode == 2u) { return clamp(color/(vec3<f32>(1.0)+color),vec3<f32>(0.0),vec3<f32>(1.0)); }
  if (info.mode == 3u) {
    color=max(vec3<f32>(0.0),color-0.004);
    return pow((color*(6.2*color+0.5))/(color*(6.2*color+1.7)+0.06),vec3<f32>(2.2));
  }
  if (info.mode == 4u) {
    let input_matrix=mat3x3<f32>(vec3<f32>(0.59719,0.07600,0.02840),vec3<f32>(0.35458,0.90834,0.13383),vec3<f32>(0.04823,0.01566,0.83777));
    let output_matrix=mat3x3<f32>(vec3<f32>(1.60475,-0.10208,-0.00327),vec3<f32>(-0.53108,1.10813,-0.07276),vec3<f32>(-0.07367,-0.00605,1.07602));
    color=input_matrix*(color/0.6);
    color=(color*(color+0.0245786)-0.000090537)/(color*(0.983729*color+0.4329510)+0.238081);
    return clamp(output_matrix*color,vec3<f32>(0.0),vec3<f32>(1.0));
  }
  if (info.mode == 5u) {
    let to_rec2020=mat3x3<f32>(vec3<f32>(0.6274,0.0691,0.0164),vec3<f32>(0.3293,0.9195,0.0880),vec3<f32>(0.0433,0.0113,0.8956));
    let from_rec2020=mat3x3<f32>(vec3<f32>(1.6605,-0.1246,-0.0182),vec3<f32>(-0.5876,1.1329,-0.1006),vec3<f32>(-0.0728,-0.0083,1.1187));
    let inset=mat3x3<f32>(vec3<f32>(0.856627153315983,0.137318972929847,0.11189821299995),vec3<f32>(0.0951212405381588,0.761241990602591,0.0767994186031903),vec3<f32>(0.0482516061458583,0.101439036467562,0.811302368396859));
    let outset=mat3x3<f32>(vec3<f32>(1.1271005818144368,-0.1413297634984383,-0.14132976349843826),vec3<f32>(-0.11060664309660323,1.157823702216272,-0.11060664309660294),vec3<f32>(-0.016493938717834573,-0.016493938717834257,1.2519364065950405));
    color=inset*(to_rec2020*color);
    color=clamp((log2(max(color,vec3<f32>(1e-10)))+12.47393)/(4.026069+12.47393),vec3<f32>(0.0),vec3<f32>(1.0));
    let x2=color*color; let x4=x2*x2;
    color=15.5*x4*x2-40.14*x4*color+31.96*x4-6.868*x2*color+0.4298*x2+0.1191*color-0.00232;
    color=pow(max(outset*color,vec3<f32>(0.0)),vec3<f32>(2.2));
    return clamp(from_rec2020*color,vec3<f32>(0.0),vec3<f32>(1.0));
  }
  // Khronos PBR Neutral. Compression threshold is 0.8 - 0.04.
  let x=min(color.r,min(color.g,color.b));
  let offset=select(0.04,x-6.25*x*x,x<0.08);
  color-=offset;
  let peak=max(color.r,max(color.g,color.b));
  if (peak<0.76) { return color; }
  let d=0.24; let new_peak=1.0-d*d/(peak+d-0.76);
  color*=new_peak/peak;
  let g=1.0-1.0/(0.15*(peak-new_peak)+1.0);
  return mix(color,vec3<f32>(new_peak),g);
}
@vertex fn vertex_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
  let p=vec2<f32>(f32((index<<1u)&2u),f32(index&2u));
  return vec4<f32>(p*2.0-1.0,0.0,1.0);
}
@fragment fn fragment_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  let pixel=textureLoad(source,vec2<i32>(position.xy),0);
  let alpha=clamp(pixel.a,0.0,1.0);
  // TRANSPARENT_OUTPUT
  var color=max(pixel.rgb,vec3<f32>(0.0));
  if (info.input_premultiplied != 0u) {
    if (alpha>0.0) { color/=alpha; } else { color=vec3<f32>(0.0); }
  }
  color=tone_map(color);
  // OUTPUT_GAMUT
  // OUTPUT_TRANSFER
  if (info.output_alpha == 1u) { color*=alpha; }
  // ATTACHMENT_TRANSFER: inverse only when hardware performs the final OETF.
  return vec4<f32>(color,select(alpha,1.0,info.output_alpha==2u));
}
`;
export const ANIMATION_DITHER_MODES = Object.freeze(["none", "blue-noise-triangular"]);

/**
 * Interleaved Gradient Noise shaped into a zero-mean triangular PDF
 * (`[-0.5/255, +0.5/255]`) to eliminate 8-bit dark-gradient banding while
 * preserving unbiased average luminance (Jimenez / Vlachos / Gjøl formulation).
 */
export const ANIMATION_OUTPUT_DITHER_WGSL = /* wgsl */ `
fn f3d_ign(p: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}
fn f3d_blue_noise_triangular_dither(color: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
  let n0 = f3d_ign(frag_xy);
  let n1 = f3d_ign(frag_xy + vec2<f32>(1.0, 0.0));
  // Triangular PDF in [-0.5, +0.5] scaled to 1/255 quantization step.
  let tri = (n0 - n1) * (0.5 / 255.0);
  // Decorrelated per-channel offsets avoid luma-locked chroma speckle.
  let tri_g = (f3d_ign(frag_xy + vec2<f32>(0.0, 1.0)) - n0) * (0.5 / 255.0);
  let tri_b = (n1 - f3d_ign(frag_xy + vec2<f32>(1.0, 1.0))) * (0.5 / 255.0);
  return clamp(color + vec3<f32>(tri, tri_g, tri_b), vec3<f32>(0.0), vec3<f32>(1.0));
}
`;

// Clamp to the centres of the outer texels of each packed level. Hardware
// bilinear filtering must not read a neighbouring level across the seam.
const sensorGlareWgsl = /* wgsl */ `
@group(0) @binding(3) var glare_atlas: texture_2d<f32>;
@group(0) @binding(4) var glare_sampler: sampler;
fn lens_detail(color:vec3f, p:vec2i) -> vec3f {
  let last=vec2i(textureDimensions(source))-1;
  let dx=vec2i(1,0);
  let dy=vec2i(0,1);
  let around=0.25*(textureLoad(source,max(p-dx,vec2i(0)),0)+textureLoad(source,min(p+dx,last),0)
                  +textureLoad(source,max(p-dy,vec2i(0)),0)+textureLoad(source,min(p+dy,last),0));
  if(around.a<0.9999){return color;}
  // Roll off sharpening at silhouettes. Bound each channel too, so a
  // bright saturated neighbour cannot put a dark fringe on a fine line.
  let diff=color-around.rgb;
  let y=vec3f(0.2126,0.7152,0.0722);
  let contrast=dot(abs(diff),y)/max(0.01,dot(color+around.rgb,y));
  let gain=0.56*(1.0-smoothstep(0.07,0.27,contrast));
  return color+(info.contact.z*gain)*clamp(diff,-0.23*color,0.23*color);
}
fn glare_level(uv:vec2f, origin:vec2f, size:vec2f) -> vec3f {
  // Cubic B-spline reconstruction. Pair adjacent positive weights into
  // four bilinear taps so even a one-texel glint has smooth shoulders.
  let q=uv*size-0.5;
  let f=fract(q);
  let g=1.0-f;
  let w0=g*g*g/6.0;
  let w3=f*f*f/6.0;
  let hi=w3+(4.0-6.0*g*g+3.0*g*g*g)/6.0;
  let base=floor(q)+0.5;
  let a=(origin+clamp(base-w0/(1.0-hi),vec2f(0.5),size-0.5))/vec2f(384,144);
  let b=(origin+clamp(base+1.0+w3/hi,vec2f(0.5),size-0.5))/vec2f(384,144);
  let top=mix(textureSampleLevel(glare_atlas,glare_sampler,a,0.0),
              textureSampleLevel(glare_atlas,glare_sampler,vec2f(b.x,a.y),0.0),hi.x);
  let bottom=mix(textureSampleLevel(glare_atlas,glare_sampler,vec2f(a.x,b.y),0.0),
                 textureSampleLevel(glare_atlas,glare_sampler,b,0.0),hi.x);
  return mix(top,bottom,hi.y).rgb;
}
fn lens_scatter(color:vec3f, xy:vec2f) -> vec3f {
  let extent=vec2f(textureDimensions(source));
  let st=xy/extent;
  let uv=select(st,st.yx,extent.y>extent.x);
  let tile=clamp(vec2i(uv*vec2f(16,9)),vec2i(0),vec2i(15,8));
  let emitter=textureLoad(glare_atlas,vec2i(368,135)+tile,0);
  var spread=vec3f(0);
  if(emitter.w>0.0){
    spread=0.24*glare_level(uv,vec2f(0),vec2f(256,144))
          +0.28*glare_level(uv,vec2f(256,0),vec2f(128,72))
          +0.27*glare_level(uv,vec2f(256,72),vec2f(64,36))
          +0.21*glare_level(uv,vec2f(256,108),vec2f(32,18));
  }
  let peak=max(color.r,max(color.g,color.b));
  let local=color*(smoothstep(0.85,2.4,peak)*min(1.0,12.0/max(peak,0.01)));
  var result=color+0.075*(spread-local);
  if(emitter.z>0.0){
    // Work in sensor heights, undoing the meter's portrait transpose.
    let center=select(emitter.xy,emitter.yx,extent.y>extent.x);
    let scale=extent/min(extent.x,extent.y);
    let delta=(st-center)*scale;
    let r2=dot(delta,delta);
    if(r2<0.16){
      let texel=clamp(emitter.xy*vec2f(256,144),vec2f(0.5),vec2f(255.5,143.5));
      let radiance=textureSampleLevel(glare_atlas,glare_sampler,texel/vec2f(384,144),0.0).rgb;
      // An odd five-sided aperture makes ten opposing diffraction rays.
      // cos(5 theta) from a direction cosine avoids polar seams and atan.
      let r=sqrt(max(r2,1e-8));
      let u=clamp(dot(delta,vec2f(0.99875,0.04998))/r,-1.0,1.0);
      let blade=u*(5.0+u*u*(16.0*u*u-20.0));
      let rays=pow(min(1.0,abs(blade)),82.0)/(1.0+950.0*r2);
      // Limit veiling flare from a solar disc without clipping the disc
      // itself. Keep one scalar for every channel to preserve its tint.
      let veil=0.13/(1.0+410.0*r2)+0.24/(1.0+5600.0*r2);
      let energy=radiance*emitter.z;
      let flux=max(energy.r,max(energy.g,energy.b));
      result+=energy*inverseSqrt(1.0+0.021*flux*flux)*(veil+0.14*rays)*(1.0-smoothstep(0.18,0.4,r));
    }
  }
  // A lens-only frame stores the vertical scale in the unused depth
  // offset, keeping contact.x zero so the depth gather remains off.
  let focal=select(abs(info.contact.x),info.contact.y,info.contact.x==0.0);
  if(info.mode==${AUTOMATIC_AGX}u && info.lens.x>0.0 && focal>0.0){
    // Off-axis falloff follows the projection, including shifted lenses.
    let ray=(st-0.5-info.lens.yz)/vec2f(info.lens.x,focal);
    let cos2=1.0/(1.0+dot(ray,ray));
    result*=mix(0.92,1.0,cos2*cos2);
  }
  return mix(color,result,info.contact.z);
}
`;

const STUDIO_MASK_SIZE=320;
function smoothUnit(value){
  const t=Math.min(1,Math.max(0,value));
  return t*t*(3-2*t);
}

// Project the actual triangles into four height bands. A near occluder
// casts a sharp contact, a high one a penumbra. Max blending keeps coverage
// independent of face order, winding and the number of overlapping parts.
// Filter when the projection changes, leaving one texture fetch per receiver.
function createStudioMask(device) {
  const size=STUDIO_MASK_SIZE, format="rgba8unorm";
  const pipelines=new Map();
  let mask, scratch, view, heights, heightView, poses, group, shapeLayout, module, filters, previous;
  function allocate(n) {
    return device.createTexture({label:"Studio key mask",size:[n,n],format,usage:4|16});
  }
  function init() {
    mask?.destroy();
    mask=allocate(size);
    view=mask.createView();
    scratch=allocate(size);
    // Keep the nearest surface along the key as well as the four soft
    // coverage bands. Height increases towards the light on every ray.
    heights=device.createTexture({label:"Studio key height",size:[size,size],format:"r16float",usage:4|16});
    heightView=heights.createView();
    const temp=scratch.createView();
    poses=device.createBuffer({label:"Studio shadow transforms",size:64*48,usage:64|8});
    const layout=device.createBindGroupLayout({entries:[{binding:0,visibility:1,buffer:{type:"uniform"}}]});
    group=device.createBindGroup({layout,entries:[{binding:0,resource:{buffer:poses}}]});
    shapeLayout=device.createPipelineLayout({bindGroupLayouts:[layout]});
    module=device.createShaderModule({label:"Studio key projection",code:/* wgsl */ `
      @group(0) @binding(0) var<uniform> poses:array<mat3x4f,64>;
      struct Projected { @builtin(position) clip:vec4f, @location(0) height:f32 }
      @vertex fn project_key(@location(0) p:vec3f,@builtin(instance_index) i:u32) -> Projected {
        let q=vec4f(p,1)*poses[i];
        return Projected(vec4f(q.x,-q.y,0.5,1),q.z);
      }
      struct KeyMask { @location(0) coverage:vec4f, @location(1) height:f32 }
      @fragment fn cover(inpt:Projected) -> KeyMask {
        let width=inpt.height*${size}.0*0.095;
        let band=smoothstep(vec3f(1.1,2.7,5.4),vec3f(1.6,3.7,7.4),vec3f(width));
        return KeyMask(vec4f(1.0-band.x,band.x-band.y,band.y-band.z,band.z),inpt.height);
      }
      @group(0) @binding(1) var src:texture_2d<f32>;
      @vertex fn full(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
        return vec4f(vec2f(f32((i<<1u)&2u),f32(i&2u))*2.0-1.0,0,1);
      }
      override horizontal:bool;
      @fragment fn blur(@builtin(position) p:vec4f) -> @location(0) vec4f {
        let axis=select(vec2i(0,1),vec2i(1,0),horizontal);
        let center=vec2i(p.xy);
        var total=textureLoad(src,center,0);
        var norm=vec4f(1);
        for(var j=1;j<=18;j++){
          let d=axis*j;
          let w=exp2(-0.721348*vec4f(f32(j*j))/vec4f(0.81,4.84,20.25,64));
          total+=w*(textureLoad(src,max(center-d,vec2i(0)),0)+
                    textureLoad(src,min(center+d,vec2i(${size-1})),0));
          norm+=2.0*w;
        }
        return total/norm;
      }`});
    filters=[true,false].map(horizontal=>{
      const pipeline=device.createRenderPipeline({layout:"auto",vertex:{module,entryPoint:"full"},
        fragment:{module,entryPoint:"blur",constants:{horizontal},targets:[{format}]}});
      const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
        entries:[{binding:1,resource:horizontal?view:temp}]});
      return {pipeline,bind,target:horizontal?temp:view};
    });
  }
  function begin(encoder,label,...targets){
    return encoder.beginRenderPass({label,colorAttachments:targets.map(view=>({view,loadOp:"clear",
      clearValue:[0,0,0,0],storeOp:"store"}))});
  }
  function encode(encoder,shadow,fallback){
    if(!shadow){
      if(!mask && fallback)return fallback;
      if(!mask){mask=allocate(1);view=mask.createView();}
      return view;
    }
    // A fresh scene snapshot may wrap the same resident buffers. Compare
    // their upload revisions and actual vertex inputs, never wrapper identity.
    if(previous===shadow)return view;
    if(previous && previous.casters.length===shadow.casters.length &&
      shadow.casters.every((c,i)=>{
        const p=previous.casters[i];
        return c.vertex===p.vertex && c.index===p.index && c.stride===p.stride && c.offset===p.offset &&
          c.format===p.format && c.count===p.count && c.primaryRevision===p.primaryRevision &&
          c.indexRevision===p.indexRevision;
      }) && shadow.poses.every((v,i)=>v===previous.poses[i])){
      previous=shadow;
      return view;
    }
    if(!poses)init();
    device.queue.writeBuffer(poses,0,shadow.poses);
    const pass=begin(encoder,"F3D studio shadow",view,heightView);
    pass.setBindGroup(0,group);
    for(let i=0;i<shadow.casters.length;i++){
      const c=shadow.casters[i];
      let pipeline=pipelines.get(c.stride);
      if(!pipeline){
        const max={operation:"max",srcFactor:"one",dstFactor:"one"};
        pipeline=device.createRenderPipeline({layout:shapeLayout,vertex:{module,entryPoint:"project_key",
          buffers:[{arrayStride:c.stride,attributes:[{shaderLocation:0,offset:0,format:"float32x3"}]}]},
          fragment:{module,entryPoint:"cover",targets:[format,"r16float"].map(format=>({format,blend:{color:max,alpha:max}}))}});
        pipelines.set(c.stride,pipeline);
      }
      pass.setPipeline(pipeline);
      pass.setVertexBuffer(0,c.vertex,c.offset);
      if(c.index){
        pass.setIndexBuffer(c.index,c.format);
        pass.drawIndexed(c.count,1,0,0,i);
      }else pass.draw(c.count,1,0,i);
    }
    pass.end();
    for(const filter of filters){
      const blur=begin(encoder,"Studio shadow blur",filter.target);
      blur.setPipeline(filter.pipeline);blur.setBindGroup(0,filter.bind);blur.draw(3);blur.end();
    }
    previous=shadow;
    return view;
  }
  return {encode,get heightView(){return heightView;},get bytes(){return poses ? 64*48+10*size*size : mask ? 4 : 0;},
    dispose(){mask?.destroy();scratch?.destroy();heights?.destroy();poses?.destroy();pipelines.clear();previous=null;}};
}

// Gather the hemisphere above the visible tangent plane. Perspective depth
// is affine on a plane. The nearer of the two one-sided derivatives usually
// stays on the receiver even where a silhouette cuts across the pixel quad.
function contactWgsl(samples, studioShadows, cachedSky, quadContact) {
  return /* wgsl */ `
@group(0) @binding(7) var contact_z: texture_depth_${samples === 4 ? "multisampled_" : ""}2d;
${studioShadows ? `
@group(0) @binding(8) var studio_mask: texture_2d<f32>;
@group(0) @binding(9) var studio_filter: sampler;
@group(0) @binding(10) var studio_height: texture_2d<f32>;
fn key_occlusion(ray:vec3f,inv:f32,sun:vec3f,angle:f32) -> f32 {
  let east=info.surface[2].xyz;
  let up=info.surface[1].xyz;
  let delta=ray*(info.surface[0].w/inv)-info.surface[0].xyz;
  let y=dot(delta,up);
  let xz=vec2f(dot(delta,east),dot(delta,cross(east,up)));
  let uv=0.5+(xz-(sun.xz/sun.y)*(y-0.5*info.surface[1].w))*info.lens.w;
  let size=vec2f(textureDimensions(studio_height));
  if(any(abs(uv-0.5)>0.5-1.0/size)){return 0.0;}
  // Compare before filtering so the silhouette of a high roof doesn't
  // turn into an opaque wall. Increase the bias on grazing receivers.
  let bias=(0.65+0.82*sun.y/max(angle,0.12))/size.x;
  let gap=textureGather(0,studio_height,studio_filter,uv)-y*info.lens.w;
  let cover=smoothstep(vec4f(bias),vec4f(bias+2.0/size.x),gap);
  let f=fract(uv*size-0.5);
  return mix(mix(cover.w,cover.z,f.x),mix(cover.x,cover.y,f.x),f.y);
}
fn studio_key_shadow(uv:vec2f) -> f32 {
  var key=vec2f(0.645,-0.34)/0.685;
  if(info.contact.w==3.0){key=-info.sweep_clear.xz/info.sweep_clear.y;}
  let st=0.5+(uv-key*(0.5*info.surface[1].w))*info.lens.w;
  if(any(abs(st-0.5)>=vec2f(0.5))){return 0.0;}
  // Bands divide the coverage of a single triangle. Sum before applying
  // the penumbra curve so a change of filter width inside a solid does
  // not leave a bright contour between height bands.
  let coverage=textureSampleLevel(studio_mask,studio_filter,st,0.0);
  return smoothstep(0.0,0.9,dot(coverage,vec4f(1)));
}` : ""}
${contactGatherWgsl(samples,false,quadContact)}
${contactSurfacesWgsl(studioShadows,samples,cachedSky,quadContact)}`;
}

// The same local hemisphere is available when a Three.js composition
// already samples a pass with a depth buffer. Keep bindings with
// the caller so the two paths agree on slopes, rejection and color bleed.
function contactGatherWgsl(samples, composition = false, quadContact = false) {
  const depthType=samples===4?'texture_depth_multisampled_2d':'texture_depth_2d';
  return /* wgsl */ `${quadContact ? "var<private> contact_break:vec2f;" : ""}
// A nonzero side points to the preferred neighbour when both sides fit.
struct F3dContactSlope { value:f32, alternate:f32, side:i32 }
fn f3d_slope(zbuf:${depthType}, p:vec2i, axis:vec2i, last:vec2i, z:f32, scale:f32) -> F3dContactSlope {
  let a=textureLoad(zbuf,max(p-axis,vec2i(0)),0);
  let b=textureLoad(zbuf,min(p+axis,last),0);
  let left=all(p>=axis) && a>0.0 && a<1.0;
  let right=all(p+axis<=last) && b>0.0 && b<1.0;
  if(!left && !right){return F3dContactSlope();}
  // On a distant plane the two one-sided slopes can disagree by a
  // depth step. Always picking the flatter one turns terraces into
  // occluders. Use both samples unless the curvature exceeds two steps.
  let da=a-z;
  let db=z-b;
  let tolerance=2.0/16777216.0;
  if(left && right && abs(da-db)<=tolerance){return F3dContactSlope((a-b)*0.5,0.0,0);}
  ${quadContact ? `if(left && right){contact_break+=vec2f(axis)*abs((da-db)*scale);}
  ` : ""}let take_a=left && (!right || abs(da)<abs(db));
  let preferred=F3dContactSlope(select(db,da,take_a),0.0,0);
  // At a diagonal crease the flatter differences can come from different
  // faces. Only check a bend larger than a quarter projected pixel. Trust
  // the steeper side if it extends through the center and the other fails.
  if(!left || !right || abs((da-db)*scale)<=0.25 || any(p<2*axis) || any(p+2*axis>last)){
    return preferred;
  }
  let toward_steep=select(-axis,axis,take_a);
  let steep=select(a,b,take_a);
  let next=textureLoad(zbuf,p+2*toward_steep,0);
  if(next<=0.0 || next>=1.0 || abs((next-steep)-(steep-z))>tolerance){return preferred;}
  let shallow=select(b,a,take_a);
  let prev=textureLoad(zbuf,p-2*toward_steep,0);
  if(prev<=0.0 || prev>=1.0){return preferred;}
  let alternate=select(da,db,take_a);
  if(abs((prev-shallow)-(shallow-z))>tolerance){return F3dContactSlope(alternate,0.0,0);}
  return F3dContactSlope(preferred.value,alternate,select(1,-1,take_a));
}
// For two unit normals the squared difference is 2*(1-cos(theta)).
// Keep smooth slopes, isolate hard folds and invalid (zero normal) lanes.
fn f3d_contact_agreement(n:vec3f) -> vec2f {
  let x=dpdxFine(n);
  let y=dpdyFine(n);
  return 1.0-smoothstep(vec2f(0.04),vec2f(0.32),vec2f(dot(x,x),dot(y,y)));
}
// A circle perpendicular to the local view ray projects to an ellipse.
// Its radial stretch is sqrt(1 + |ray|²). Factor the outer product
// once per pixel. This form stays finite on the optical axis.
fn f3d_contact_basis(ray:vec2f) -> mat2x2f {
  let radial=ray/(1.0+sqrt(1.0+dot(ray,ray)));
  return mat2x2f(vec2f(1,0)+radial*ray.x,vec2f(0,1)+radial*ray.y);
}
fn f3d_bounce_level(rgb:vec3f) -> f32 {
  return dot(max(rgb,vec3f(0)),vec3f(0.2126,0.7152,0.0722));
}
fn f3d_contact_return(donor:vec3f,receiver_level:f32) -> vec3f {
  // Screen radiance is a proxy for incident light. A dim neighbour has
  // less influence on a bright receiver. A common divisor keeps the hue
  // and bounds even a saturated HDR emitter to one return per channel.
  let light=max(donor,vec3f(0));
  let peak=max(light.r,max(light.g,light.b));
  return light/max(peak,0.10+0.20*receiver_level+mix(peak,f3d_bounce_level(light),0.25));
}
fn f3d_gather(zbuf:${depthType},image:texture_2d<f32>,contact:vec2f,lens:vec3f,
              p:vec2i,z:f32,receiver:vec3f,view_normal:ptr<function,vec3f>) -> vec3f {
  let extent=vec2i(textureDimensions(zbuf));
  let h=f32(extent.y);
  let focal=h*abs(contact.x);
  let aspect=select(1.0,lens.x*f32(extent.x)/focal,lens.x>0.0);
  let inv=select(1.0-z,z,contact.x<0.0)+contact.y;
  let scale=h*contact.x/max(inv,1e-7);
  let last=extent-vec2i(1);
  let sx=f3d_slope(zbuf,p,vec2i(1,0),last,z,scale);
  let sy=f3d_slope(zbuf,p,vec2i(0,1),last,z,scale);
  var slopes=vec2f(sx.value,sy.value);
  // Exactly on a crease both planes extend through the center. If the
  // two preferred neighbours disagree at their shared corner, keep the
  // horizontal neighbour and take the vertical slope of the other side.
  if(sx.side!=0 && sy.side!=0){
    let side=vec2i(sx.side,sy.side);
    let d=textureLoad(zbuf,p+side,0);
    if(d>0.0 && d<1.0 && abs(z-d-dot(slopes,vec2f(side)))>4.0/16777216.0){
      slopes.y=sy.alternate;
    }
  }
  let g=scale*slopes;
  let axis=vec2f(aspect,1.0);
  let ray=(vec2f(p)+0.5-(0.5+lens.yz)*vec2f(extent))/(focal*axis);
  let normal=normalize(vec3f(-g*axis,1.0-dot(g*axis,ray)));
  *view_normal=normal*vec3f(1,-1,1);
  // Work in projected pixel units at the receiver. The radius tracks lens
  // magnification without assuming a particular world unit or near plane.
  let radius=clamp(${composition ? "0.063" : "0.105"}*focal,4.0,max(4.0,0.13*h));
  let bias=0.14+min(radius,abs(scale)*1.2e-7);
  // A two-pixel derivative can still be half a depth step off per axis.
  // Project that diagonal uncertainty once per receiver, keeping the
  // original grazing-angle cutoff when the depth buffer resolves it.
  let horizon=clamp(abs(scale)*(0.70710678/16777216.0),0.075,0.35);
  // Rotate each raster quad as a unit by the fractional parts of sqrt(2)
  // and sqrt(3) along the two axes. Each lane starts in a different
  // quadrant without locking a direction to every other scanline.
  let j=fract(52.9829189*fract(dot(vec2f(p),vec2f(0.06711056,0.00583715))));
  let phase=dot(floor(vec2f(p)*0.5),vec2f(0.41421356,0.73205081));
  let angle=6.2831853*fract(phase+0.5*f32(p.x & 1)+0.25*f32(p.y & 1));
  var dir=vec2f(cos(angle),sin(angle));
  ${quadContact ? `// Preserve gradients near a contact. Disregard subpixel bends and
  // depth jumps beyond the reach of the gather.
  contact_break=smoothstep(vec2f(0.25),vec2f(1),contact_break)*
                (1.0-smoothstep(vec2f(0.5),vec2f(1),contact_break/radius));
  ` : ""}let basis=f3d_contact_basis(ray);
  let level=f3d_bounce_level(receiver);
  var blocked=0.0;
  var returned=vec3f(0);
  for(var i=0u;i<12u;i++){
    let t=(f32(i)+0.25+0.5*j)/12.0;
    let sector=normalize(basis*dir);
    let offset=round(sector*(1.5+radius*t*t)*axis);
    // A stride of 19/48 turn visits each of the 48 sectors exactly
    // once across four lanes and twelve radii before lens correction.
    dir=mat2x2f(-0.7933533,0.6087614,-0.6087614,-0.7933533)*dir;
    let q=p+vec2i(offset);
    if(any(q<vec2i(0)) || any(q>last)){continue;}
    let depth=textureLoad(zbuf,q,0);
    if(depth<=0.0 || depth>=1.0){continue;}
    // Divide the view-space displacement by the sampled depth. In this
    // basis the projected tangent cancels exactly on a tilted plane.
    let dz=(z-depth)*scale;
    let delta=vec3f(offset/axis-ray*dz,dz);
    let dist2=dot(delta,delta);
    let reach=radius*max(0.0,1.0+dz/focal);
    let facing=(dot(normal,delta)-bias)*inverseSqrt(max(dist2,1e-6));
    let weight=max(facing-horizon,0.0)*max(0.0,1.0-dist2/max(reach*reach,1e-5));
    if(weight>0.0){
      let donor=textureLoad(image,q,0);
      if(donor.a<0.999){continue;}
      blocked+=weight;
      var bounce=weight*f3d_contact_return(donor.rgb,level);
      // Only long, appreciable returns justify another depth fetch. A
      // foreground break suppresses color transfer, never geometric AO.
      let peak=max(bounce.r,max(bounce.g,bounce.b));
      if(dot(offset,offset)>=16.0 && peak>0.01){
        // Project the view-space midpoint, including under reversed Z.
        let donor_inv=select(1.0-depth,depth,contact.x<0.0)+contact.y;
        let f=inv/max(inv+donor_inv,1e-7);
        let midpoint=p+vec2i(round(f*offset));
        let middle=textureLoad(zbuf,midpoint,0);
        // Require a break in front of both endpoints. This preserves
        // continuous slopes and the donor's own silhouette.
        let gap=(select(z,depth,dz>0.0)-middle)*scale;
        let covered=smoothstep(0.75+bias,2.0+bias,gap);
        // A translucent surface can write depth too. Check its opacity
        // only when it would otherwise block the return.
        if(covered>0.0 && textureLoad(image,midpoint,0).a>=0.999){
          bounce*=1.0-covered*smoothstep(0.01,0.03,peak);
        }
      }
      returned+=bounce;
    }
  }
  // Return some intercepted radiance in the neighbour's hue.
  return vec3f(blocked)-0.58*returned;
}
`;
}

export const PASS_CONTACT_WGSL = /* wgsl */ `
fn f3dPassLight(beauty: vec4f, image: texture_2d<f32>, zbuf: texture_depth_2d, coord: vec2f, proj: mat4x4f, pixel: vec2f) -> vec4f {
  let extent=vec2i(textureDimensions(zbuf));
  if(extent.x*extent.y>2560*1440 || any(textureDimensions(image)!=vec2u(extent))){return beauty;}
  let p=clamp(vec2i(coord*vec2f(extent)),vec2i(0),extent-1);
  let z=textureLoad(zbuf,p,0);
  let focal=0.5*proj[1].y;
  let inv=1.0-z+max(0.0,-proj[2].z-1.0);
  let valid=beauty.a>=0.999 && z>0.0 && z<1.0 && proj[2].w == -1.0 && focal>0.0;
  var normal=vec3f(0);
  var blocked=vec3f(0);
  if(valid){
    let lens=0.5*vec3f(abs(proj[0].x),-proj[2].x,proj[2].y);
    blocked=f3d_gather(zbuf,image,vec2f(focal,max(0.0,-proj[2].z-1.0)),lens,p,z,beauty.rgb,&normal);
  }
  let v=vec4f(blocked,select(-1.0,inv,valid));
  let dx=dpdxFine(v);
  let dy=dpdyFine(v);
  let agreement=f3d_contact_agreement(normal);
  if(!valid){return beauty;}
  let gap=vec2f(dx.w,dy.w)*(focal*f32(extent.y)/max(inv,1e-7));
  let blend=agreement*(1.0-smoothstep(vec2f(1.0),vec2f(5.0),abs(gap)));
  let w=blend/(1.0+blend.x+blend.y)*(1.0-2.0*vec2f(vec2i(pixel) & vec2i(1)));
  let density=max(vec3f(0),blocked+w.x*dx.xyz+w.y*dy.xyz);
  let visibility=exp2(-0.72*density*smoothstep(vec3f(0),vec3f(0.68),density));
  let peak=max(beauty.r,max(beauty.g,beauty.b));
  let shade=mix(vec3f(1),visibility,0.86/(1.0+0.25*peak*peak));
  return vec4f(beauty.rgb*shade,beauty.a);
}
${contactGatherWgsl(1,true)}`;

function contactSurfacesWgsl(studioShadows,samples,cachedSky,quadContact) {
  return /* wgsl */ `
fn studio_shadow(local:vec2f,lift:f32) -> f32 {
  let soft=(local-vec2f(0.4,-0.24)*(1.0+lift))/(1.0+0.55*lift);
  let r2=dot(local,local);
  // The projected silhouette already resolves contacts. A second dark
  // spot at the box center would fill in the space between raised legs.
  let close=select(1.0,0.13,info.lens.w>0.0)*exp2(-5.0*lift);
  let broad=select(0.74,0.23,info.lens.w>0.0);
  return (1.0-broad*exp2(-0.89*dot(soft,soft)-1.5*lift))*
    (1.0-0.86*close*exp2(-2.6*r2))*(1.0-0.77*close*exp2(-12.0*r2));
}
// Intersect the camera ray with the support plane. Only clear samples ever
// get a sweep. Reflections borrow visible linear HDR color before lens flare.
fn studio_sweep(p:vec2i,color:vec3f) -> vec3f {
  let extent=vec2f(textureDimensions(contact_z));
  let scale=vec2f(info.lens.x,-abs(info.contact.x));
  let origin=0.5+info.lens.yz;
  let ray=vec3f(((vec2f(p)+0.5)/extent-origin)/scale,-1.0);
  let c=info.surface[0].xyz;
  let up=info.surface[1].xyz;
  let x=info.surface[2].xyz;
  let z=cross(x,up);
  let slope=-dot(up,ray);
  let elevation=-dot(c,up);
  let screen=ray*(-c.z)-c;
  let offset=screen/max(1.0,info.surface[1].w);
  let glow=offset.xy-vec2f(-0.36,0.38);
  let halo=exp2(-2.4*dot(glow,glow));
  let neutral=vec3f(0.010,0.013,0.019);
  let wall=color*(vec3f(0.16,0.20,0.28)+halo*vec3f(1.04,1.02,0.98))+neutral*(0.26+halo);
  if(slope<=0.0){return wall;}
  let t=elevation/slope;
  let delta=ray*t-c;
  let uv=vec2f(dot(delta,x),dot(delta,z));
  let d2=dot(uv,uv);
  if(d2>=64.0){return wall;}
  let key=uv+vec2f(1.1,-0.4);
  let radiance=color+neutral;
  let sweep=mix(wall,radiance*(0.48+1.12*exp2(-0.17*dot(key,key))),1.0-smoothstep(4.0,64.0,d2));
  var shade=1.0;
  var distance2=d2;
  var center_z=c.z;
  var inverse_radius=1.0;
  var base_box=vec4f(0);
  var separation=1e8;
  if(info.contact.w < -1.0){
    // Accumulate contact from every base. Trace only one reflection cone
    // at the local scale and depth of the closest projected footprint.
    distance2=1e8;
    for(var i=0u;i<u32(-info.contact.w);i++){
      let part=info.supports[i][0];
      let local=(uv-part.xy)*part.zw;
      let r2=dot(local,local);
      shade*=studio_shadow(local,info.lifts[i]);
      if(r2<distance2){
        separation=distance2;
        distance2=r2;
        base_box=part;
        center_z=c.z+dot(part.xy,vec2f(x.z,z.z));
        inverse_radius=sqrt(part.z*part.w);
      }else{
        separation=min(separation,r2);
      }
    }
  }else{
    let aspect=info.surface[2].w;
    shade=studio_shadow(uv*vec2f(1.0/aspect,aspect),0.0);
  }
  ${studioShadows ? `if(info.lens.w>0.0){
    // Keep local contact under the bases. The projected silhouette
    // replaces the broad oval occlusion from the directional key.
    shade*=1.0-0.63*studio_key_shadow(uv);
  }` : ""}
  let floor_rgb=sweep*shade;
  if(distance2>12.0 || center_z>=0.0){return floor_rgb;}
  // The near surface can hide the underside. Limit the parallax correction
  // to the footprint instead of cutting a hole in the reflection there.
  let reflected=reflect(ray,up);
  if(reflected.z>=-0.12){return floor_rgb;}
  let span=(-center_z-t)/(-reflected.z);
  if(span*inverse_radius < -1.35){return floor_rgb;}
  let first=t*ray+span*reflected;
  let projected=origin+scale*first.xy/(-first.z);
  let depth=textureLoad(contact_z,vec2i(clamp(projected*extent,vec2f(0),extent-1.0)),0);
  var reach=span;
  if(depth>0.0&&depth<1.0){
    let inverse=select(1.0-depth,depth,info.contact.x<0.0)+info.contact.y;
    let surface=(info.surface[0].w/inverse-t)/(-reflected.z);
    reach=mix(span,surface,0.55*smoothstep(0.0,0.7,surface*inverse_radius)*(1.0-smoothstep(1.0,1.5,abs(surface-span)*inverse_radius)));
  }
  let hit=t*ray+reach*reflected;
  if(hit.z>=0.0){return floor_rgb;}
  let sample_px=(origin+scale*hit.xy/(-hit.z))*extent;
  let height=max(0.0,reach*slope)*inverse_radius;
  let fade=(1.0-smoothstep(2.0,12.0,distance2))*smoothstep(-1.25,0.0,span*inverse_radius)*
           smoothstep(0.0,1.2,separation-distance2);
  let strength=0.26*exp2(-height*4.6);
  let blur=0.85+extent.y*abs(scale.y)*min(0.19,0.16*height)/(-hit.z*inverse_radius);
  var mirror=vec3f(0);
  var tap=vec2f(0.0,1.0);
  for(var i=0;i<8;i++){
    let q=vec2i(sample_px+tap*(blur*sqrt((f32(i)+0.5)/8.0)));
    if(all(q>=vec2i(0))&&all(q<vec2i(extent))){
      let d=textureLoad(contact_z,q,0);
      if(d>0.0&&d<1.0){
        let rgb=textureLoad(source,q,0).rgb;
        // Reuse the reflection cone for contact. Suppress light only
        // where the donor is close in 3D, even on thin feet and ledges.
        let donor_depth=info.surface[0].w/(select(1.0-d,d,info.contact.x<0.0)+info.contact.y);
        let donor_ray=vec3f(((vec2f(q)+0.5)/extent-origin)/scale,-1.0);
        let point=donor_ray*donor_depth;
        let gap=(point-ray*t)*inverse_radius;
        let contact=1.0/(1.0+42.0*dot(gap,gap));
        // Another object may cover the reflected silhouette. A sample from
        // outside this footprint would paint its color onto the wrong floor.
        let donor_uv=vec2f(dot(point-c,x),dot(point-c,z));
        let offset=abs((donor_uv-base_box.xy)*base_box.zw);
        let inside=1.0-smoothstep(0.98,1.04,max(offset.x,offset.y));
        mirror+=inside*mix(strength*(min(rgb,3.0*radiance+0.2)-floor_rgb),-0.78*floor_rgb,contact);
      }
    }
    tap=mat2x2f(-0.73737,0.67549,-0.67549,-0.73737)*tap;
  }
  return floor_rgb+mirror*(fade/8.0);
}
// Borrow a nearby subject's visible HDR silhouette for polished metal.
// Rotate the reflected ray's transverse offset into the donor's camera
// plane. A side-on reflection would otherwise collapse to a thin line.
fn studio_surface(p:vec2i,inv:f32,normal:vec3f,color:vec3f) -> vec3f {
  let extent=vec2f(textureDimensions(contact_z));
  let scale=vec2f(info.lens.x,-abs(info.contact.x));
  let origin=0.5+info.lens.yz;
  let ray=vec3f(((vec2f(p)+0.5)/extent-origin)/scale,-1.0);
  let point=ray*(info.surface[0].w/inv);
  let c=info.surface[0].xyz;
  let up=info.surface[1].xyz;
  let x=info.surface[2].xyz;
  let axes=mat3x3f(x,up,cross(x,up));
  let local=(point-c)*axes;
  var finish=vec3f(0);
  var receiver=-1;
  var inv_size=vec3f(0);
  var radial=vec3f(0);
  for(var i=0u;i<u32(-info.contact.w);i++){
    let box=info.supports[i][0];
    let material=info.supports[i][1];
    let bottom=info.lifts[i]*inverseSqrt(box.z*box.w);
    if(all(abs(local.xz-box.xy)*box.zw<=vec2f(1.003)) &&
       abs(local.y-bottom-0.5*material.w)<=0.502*material.w){
      if(receiver>=0){return color;}
      finish=material.rgb;
      receiver=i32(i);
      inv_size=vec3f(box.z,2.0/material.w,box.w);
      radial=(local-vec3f(box.x,bottom+0.5*material.w,box.y))*inv_size;
    }
  }
  if(receiver<0){return color;}
  // The virtual floor masks the bright studio cards at the underside.
  let height=max(0.0,local.y)*sqrt(inv_size.x*inv_size.z);
  let base=color*(1.0-0.85*exp2(-7.0*height)*smoothstep(-0.18,0.92,-dot(normal,up)));
  if(all(finish==vec3f(0))){return base;}
  // A one-pixel depth difference can move a reflected highlight by many
  // texels. Average across a wider baseline only on the same smooth face.
  let last=vec2i(extent)-1;
  var n=normal;
  if(all(p>=vec2i(3)) && all(p+3<=last)){
    let dx=vec2i(3,0);
    let dy=vec2i(0,3);
    let g=scale*extent*sign(info.contact.x)/(6.0*inv)*vec2f(
      textureLoad(contact_z,p-dx,0)-textureLoad(contact_z,p+dx,0),
      textureLoad(contact_z,p-dy,0)-textureLoad(contact_z,p+dy,0));
    let broad=normalize(vec3f(-g,1.0-dot(g,ray.xy)));
    n=normalize(mix(normal,broad,smoothstep(0.976,0.998,dot(normal,broad))));
  }
  // On a smooth ellipsoid use its continuous normal where both depth and
  // slope agree. Retain geometric normals on flat faces and silhouettes.
  if(abs(dot(radial,radial)-1.0)<0.04){
    let curved=normalize(axes*(radial*inv_size));
    let fit=1.0-smoothstep(0.012,0.04,abs(dot(radial,radial)-1.0));
    n=normalize(mix(n,curved,fit*smoothstep(0.98,0.997,dot(curved,n))));
  }
  let reflected=reflect(normalize(ray),n);
  let gloss=max(finish.x,max(finish.y,finish.z));
  var closest=1e6;
  var bounce=vec3f(0);
  var weight=0.0;
  for(var i=0u;i<u32(-info.contact.w);i++){
    if(i32(i)==receiver){continue;}
    let box=info.supports[i][0];
    let material=info.supports[i][1];
    let half_size=vec3f(1.0/box.z,0.5*material.w,1.0/box.w);
    let middle=vec3f(box.x,half_size.y+info.lifts[i]*sqrt(half_size.x*half_size.z),box.y);
    let center=c+axes*middle;
    let travel=dot(center-point,reflected);
    if(travel<=0.0 || travel>=closest || center.z>=0.0){continue;}
    let delta=point+travel*reflected-center;
    if(dot(delta,delta)>dot(half_size,half_size)){continue;}
    let incident=normalize(center);
    let denom=1.0+dot(incident,reflected);
    if(denom<0.12){continue;}
    let sample_pos=center+delta-(incident+reflected)*(dot(delta,incident)/denom);
    if(sample_pos.z>=0.0){continue;}
    let px=(origin+scale*sample_pos.xy/(-sample_pos.z))*extent;
    let width=1.0+min(extent.y*0.035,extent.y*abs(scale.y)*travel*(0.005+0.043*(1.0-gloss))/(-sample_pos.z));
    let taps=array<vec2f,5>(vec2f(0),vec2f(.81,.36),vec2f(-.81,-.36),vec2f(.36,-.81),vec2f(-.36,.81));
    var total=vec3f(0);
    var hits=0.0;
    for(var j=0u;j<5u;j++){
      let q=vec2i(floor(px+width*taps[j]));
      if(any(q<vec2i(0)) || any(q>last)){continue;}
      let d=textureLoad(contact_z,q,0);
      if(d<=0.0 || d>=1.0){continue;}
      let depth=info.surface[0].w/(select(1.0-d,d,info.contact.x<0.0)+info.contact.y);
      let donor=vec3f(((vec2f(q)+0.5)/extent-origin)/scale,-1.0)*depth;
      if(any(abs((donor-c)*axes-middle)>half_size*1.003)){continue;}
      total+=textureLoad(source,q,0).rgb;
      hits+=1.0;
    }
    if(hits==0.0){continue;}
    closest=travel;
    bounce=total/hits;
    weight=0.2*hits*smoothstep(0.12,0.35,denom);
  }
  return base*(1.0-weight*gloss)+weight*finish*bounce;
}
${cachedSky ? daylightSkyWgsl(true) : DAYLIGHT_SKY_WGSL}
// An authored Sky already occupies the clear samples of the linear HDR
// source. A partially covered resolve cannot supply sky radiance alone.
fn reflected_sky_texel(q:vec2i) -> vec4f {
  if(any(q<vec2i(0)) || any(q>=vec2i(textureDimensions(contact_z)))){return vec4f(0);}
  let clear=select(1.0,0.0,info.contact.x<0.0);
  if(textureLoad(contact_z,q,0)!=clear){return vec4f(0);}
  ${samples===4 ? `if(textureLoad(contact_z,q,1)!=clear || textureLoad(contact_z,q,2)!=clear ||
     textureLoad(contact_z,q,3)!=clear){return vec4f(0);}` : ""}
  let sky=textureLoad(source,q,0);
  return select(vec4f(0),vec4f(sky.rgb,1),sky.a>=0.999);
}
${samples===4 ? `// Reject resolved color that straddles a silhouette. Sample zero was
// already checked by the trace or filter before calling this function.
fn paving_covered(q:vec2i,hit:f32,tolerance:f32) -> bool {
  let z=vec3f(textureLoad(contact_z,q,1),textureLoad(contact_z,q,2),textureLoad(contact_z,q,3));
  let depth=select(1.0-z,z,info.contact.x<0.0);
  return all(depth>vec3f(0)) && all(abs(depth-hit)<vec3f(tolerance));
}` : ""}
// A thin water film on satin paving. The same hollows absorb diffuse
// light, settle the reflected normal and narrow the reflection cone.
fn paving_light(uv:vec2f,ray:vec3f,dir:vec3f,normal:vec3f,sample_depth:f32,color:vec3f,key:vec3f) -> vec3f {
  let up=info.surface[1].xyz;
  // The support under a sky-lit model is in footprint radii. For an
  // authored road the receiver and the depth scale are in scene units.
  let ground=info.contact.w==3.0;
  let x=select(info.surface[0].xyz,info.surface[2].xyz,ground);
  let c=info.surface[0].xyz;
  let plane=select(info.lifts,vec4f(0,0,dot(c,up),0.46),ground);
  let bounds=select(info.supports[0][0],vec4f(-dot(c,x),-dot(c,cross(x,up)),5,5),ground);
  // MSAA depth and the pixel-centre ray can differ by half a pixel.
  // Check coverage in pixel units, then anchor the film to the plane.
  let pixel=1.0/(abs(info.contact.x)*f32(textureDimensions(contact_z).y));
  let slope=dot(ray,up);
  if(dot(normal,up)<0.96 || abs(slope*sample_depth-plane.z)>max(0.008,0.55*pixel*sample_depth)){return color;}
  if(slope>=-1e-6){return color;}
  let depth=plane.z/slope;
  let w=dir.xz*(length(ray)*depth)+bounds.xy;
  if(any(abs(w-plane.xy)>bounds.zw)){return color;}
  let strip=info.supports[0][1];
  let unit=select(info.sweep_clear.w,3.4,ground);
  var basis=mat2x2f(1,0,0,1);
  var local_plane=w;
  let setts=!ground && strip.z>0.0 && strip.w>3.0*strip.z;
  if(setts){
    basis=mat2x2f(vec2f(strip.y,strip.x),vec2f(-strip.x,strip.y));
    let offset=basis*(w-plane.xy);
    if(any(abs(offset)>strip.zw)){return color;}
    local_plane=offset+strip.zw;
  }
  let p=local_plane*unit;
  let footprint=depth*pixel*unit;
  let span=footprint/max(0.04,-dir.y);
  var grit=0.0;
  var chip=0.0;
  if(span<0.028){grit=(cloud_noise(p*73.0)-0.5)*(1.0-smoothstep(0.006,0.028,span));}
  if(span<0.17){chip=(cloud_noise(p*9.0)-0.5)*(1.0-smoothstep(0.035,0.17,span));}
  var joint=0.0;
  var glint=0.0;
  var crown=vec2f(0);
  var bed=0.0;
  if(setts && span<0.19){
    // Stagger courses across the street. Filter the long and short axes
    // separately at grazing angles, where many rows fit inside one pixel.
    let view_xz=basis*dir.xz;
    let radius=max(vec2f(0.0002),0.54*sqrt(vec2f(footprint*footprint)+span*span*view_xz*view_xz));
    let row=floor(p.y/0.174);
    let phase=cloud_noise(vec2f(row,1.35));
    let pitch=vec2f(0.25+0.13*phase,0.174);
    let cell=p/pitch+vec2f(phase*2.41,0);
    let stone=cloud_noise(floor(cell)+4.0)-0.5;
    let local=fract(cell)-0.5;
    let seam=(0.5-abs(local))*pitch;
    let corner=max(vec2f(0),vec2f(0.017)-seam);
    let wear=0.004+0.004*chip+0.002*grit+0.0015*stone+
      (length(corner)-max(corner.x,corner.y));
    let fade=1.0-smoothstep(0.035,0.19,span);
    // Integrate both sides of a narrow joint inside the footprint.
    let cut=saturate((min(seam+radius,vec2f(wear))-max(seam-radius,vec2f(-wear)))/(2.0*radius));
    joint=fade*max(cut.x,cut.y);
    bed=fade*stone;
    // Integrate the raised lip over the same footprint. Only the edge
    // tipping away from the eye catches the grazing sky reflection.
    let lip=saturate((min(seam+radius,vec2f(wear+0.006))-max(seam-radius,vec2f(wear)))/(2.0*radius));
    glint=fade*dot(lip,max(vec2f(0),sign(local)*view_xz))*(0.6+stone);
    crown=fade*(local*(0.35+0.9*stone)+sign(local)*lip);
  }
  // The recessed joints retain water first. Higher crowns stay rough
  // until a deeper continuous film overtops the whole course.
  let low=0.60*cloud_noise(p*vec2f(0.62,0.37))+0.30*cloud_noise(p*2.17)+0.10*cloud_noise(p*vec2f(2.8,0.2))+0.17*chip+0.08*grit;
  let wet=smoothstep(0.28,0.65,low+0.17*joint);
  let film=smoothstep(0.56,0.67,low-0.13*bed);
  let relief=1.0-smoothstep(0.61,0.77,low);
  let base=color*(1.06+0.65*grit+0.34*chip+0.48*bed)*(1.0-select(0.53,0.29,ground)*wet)*(1.0-0.76*joint*relief);
  // Tilt the reflection in the stone's own basis. The depth trace and
  // reflected sky must follow the same ray as the camera turns.
  let tilt=transpose(basis)*(vec2f(chip+grit,chip-grit)+crown*relief)*(0.017-0.015*film);
  let reflected_dir=reflect(dir,normalize(vec3f(tilt.x,1.0,tilt.y)));
  let reflected=reflected_dir.x*x+reflected_dir.y*up+reflected_dir.z*cross(x,up);
  let scale=vec2f(info.lens.x,-abs(info.contact.x));
  let size=vec2f(textureDimensions(contact_z));
  // In projected coordinates the ray advances by axis*t and its inverse
  // depth scales by 1+reflected.z*t. Clip at infinity or the first edge
  // before dividing, including for rays parallel to the camera plane.
  let axis=scale*(reflected.xy+ray.xy*reflected.z);
  let exits=max(axis/(1.0-uv),-axis/uv);
  let limit=max(-reflected.z,max(exits.x,exits.y));
  if(limit<=1e-6){return base;}
  let delta=axis/limit;
  let dz=reflected.z/limit;
  let clipped=limit > -reflected.z;
  // Keep the original step size on the visible prefix, including one
  // last interior sample before the exit. Bisect the first bracket.
  let fraction=min(1.0,max(0.12,-reflected.z)/limit);
  let stride=0.125/fraction;
  let end=select(1.0,0.99999,clipped);
  var lo=0.0;
  var hi=end;
  var hit_depth=0.0;
  for(var i=0;i<13;i++){
    let s=select(min(lo+stride,end),0.5*(lo+hi),hit_depth>0.0);
    let st=uv+s*delta;
    if(any(st<vec2f(0))||any(st>=vec2f(1))){break;}
    let z=textureLoad(contact_z,vec2i(st*size),0);
    let d=select(1.0-z,z,info.contact.x<0.0);
    if(d>0.0 && (d+info.contact.y)*depth>info.surface[0].w*(1.0+s*dz)){hi=s;hit_depth=d;}
    else{lo=s;if(s==end){break;}}
    if(hit_depth>0.0 && hi-lo<=0.004){break;}
  }
  let sample_px=(uv+hi*delta)*size;
  let width=1.0+size.y*abs(scale.y)*plane.w*hi*fraction*(0.061-0.048*film);
  let edge=min(sample_px,size-sample_px);
  let confidence=smoothstep(0.0,2.0*width,min(edge.x,edge.y));
  var mirror=vec3f(0);
  var support=1.0;
  var visibility=1.0;
  // A smooth pool resolves clouds. A broken coat also sees diffuse
  // skylight across the wider cone, even when its center hits white cloud.
  if(hit_depth==0.0){
    if(reflected_dir.y<=0.0){return base;}
    if(ground){
      // No independent PMREM is guaranteed to match this frame's Sky.
      if(clipped){return base;}
      let center=reflected_sky_texel(vec2i(floor(sample_px)));
      if(center.w==0.0){return base;}
      let dx=vec2f(width,0);
      let dy=dx.yx;
      let sky=2.0*center+reflected_sky_texel(vec2i(floor(sample_px+dx)))+reflected_sky_texel(vec2i(floor(sample_px-dx)))
        +reflected_sky_texel(vec2i(floor(sample_px+dy)))+reflected_sky_texel(vec2i(floor(sample_px-dy)));
      mirror=sky.rgb/sky.w;
      support=confidence;
    }
  }else{
    // The trace already sampled the center depth. Reject unrelated
    // foreground donors before fetching their color. Use relative
    // inverse depth so the tolerance follows the reflected distance.
    let gap=(hit_depth+info.contact.y)*depth/info.surface[0].w-(1.0+hi*dz);
    if(gap>=0.13){return base;}
    visibility=1.0-smoothstep(0.018,0.13,gap);
    let tolerance=(hit_depth+info.contact.y)*(0.16-0.08*film);
    ${samples===4 ? "if(!paving_covered(vec2i(sample_px),hit_depth,tolerance)){return base;}" : ""}
    let center=textureLoad(source,vec2i(sample_px),0);
    if(center.a<0.999){return base;}
    var total=1.0;
    mirror=center.rgb;
    for(var i=-2;i<=2;i++){
      if(i==0){continue;}
      let q=vec2i(floor(sample_px+vec2f(f32(i)*0.22,f32(i))*width));
      if(any(q<vec2i(0)) || any(q>=vec2i(size))){continue;}
      let z=textureLoad(contact_z,q,0);
      let d=select(1.0-z,z,info.contact.x<0.0);
      let gap=abs(d-hit_depth);
      if(d<=0.0 || gap>=tolerance){continue;}
      ${samples===4 ? "if(!paving_covered(q,hit_depth,tolerance)){continue;}" : ""}
      let weight=1.0-smoothstep(0.25*tolerance,tolerance,gap);
      let tap=textureLoad(source,q,0);
      if(tap.a<0.999){continue;}
      mirror+=weight*tap.rgb;
      total+=weight;
    }
    mirror/=total;
    support=smoothstep(1.0,3.0,total);
    if(ground || reflected_dir.y<=0.0){support*=confidence;}
  }
  // Only inferred daylight supplies radiance beyond the viewport. Keep
  // failed depth support separate from loss of screen coverage.
  if(!ground && reflected_dir.y>0.0 && (hit_depth==0.0 || (confidence<1.0 && support>0.0))){
    let clear=info.sweep_clear.rgb;
    let clouds=daylight_sky(reflected_dir,info.surface[2].xyz,clear,key);
    let sky=mix(clouds,clear,plane.w*(1.0-0.84*film));
    mirror=mix(sky,mix(base,mirror,support),select(confidence,0.0,hit_depth==0.0));
    support=1.0;
  }
  let fresnel=0.021+0.979*pow(clamp(1.0+dir.y,0.0,1.0),5.0);
  let coat=select(0.068+0.17*wet+0.762*film,0.37+0.25*wet+0.38*film,ground)*(1.0-0.86*joint*relief);
  // In the authored Sky layout sweep_clear holds a direction, not RGB.
  let glancing=select(glint*(1.0-film)*wet*fresnel,0.0,ground);
  return mix(base,mirror,visibility*support*coat*fresnel)+info.sweep_clear.rgb*0.53*glancing;
}
// Along a directional ray, both the pixel offset and the inverse depth
// vary linearly with distance / (1 - distance * key.z).
fn projected_occlusion(p:vec2i,ray:vec3f,key:vec3f,inv:f32,taps:i32) -> f32 {
  let extent=vec2f(textureDimensions(contact_z));
  let focal=extent*vec2f(info.lens.x,-abs(info.contact.x));
  let axis=(key.xy+key.z*ray.xy)*focal;
  let dither=fract(52.9829189*fract(dot(vec2f(p),vec2f(0.06711056,0.00583715))));
  var shade=0.0;
  for(var i=0;i<taps;i++){
    let u=(f32(i)+0.38+0.42*dither)*(1.0/f32(taps));
    let t=0.002+0.114*u*u;
    let q=p+vec2i(round(t*axis));
    if(any(q<vec2i(0)) || any(q>=vec2i(extent))){break;}
    let depth=textureLoad(contact_z,q,0);
    let gap=(select(1.0-depth,depth,info.contact.x<0.0)+info.contact.y)/inv-1.0-t*key.z;
    let hit=smoothstep(0.0015,0.005,gap)*(1.0-smoothstep(0.07,0.22,gap));
    shade=max(shade,hit*(1.0-u*u));
  }
  return shade;
}
fn daylight(p:vec2i,color:vec3f,inv:f32,uncovered:f32,normal:vec3f) -> vec3f {
  let uv=(vec2f(p)+0.5)/vec2f(textureDimensions(contact_z));
  let ray=vec3f((uv-0.5-info.lens.yz)/vec2f(info.lens.x,-abs(info.contact.x)),-1.0);
  let x=info.surface[0].xyz;
  let up=info.surface[1].xyz;
  let dir=normalize(vec3f(dot(x,ray),dot(up,ray),dot(cross(x,up),ray)));
  let clear=info.sweep_clear.rgb;
  let sun=info.surface[2].xyz;
  let key=daylight_key(info.surface[2].w,info.surface[1].w);
  // The sky and its reflections already include their own cloud mask.
  let transmission=1.0-info.lens.w;
  let field=info.sweep_clear.w<0.0;
  var sky=vec3f(0);
  if(uncovered>0.0){
    var sky_ray=dir;
    if(field){
      // Lift the cloud bank above the far edge of a finite field.
      sky_ray=normalize(dir+vec3f(0.0,0.22,0.0));
    }
    sky=daylight_sky(sky_ray,sun,clear,key);
    if(field){
      let height=smoothstep(0.0,0.30,sky_ray.y);
      sky=mix(vec3f(0.81,0.55,0.44)+clear*0.43,sky*vec3f(0.32,0.57,0.88),height);
    }
    if(uncovered==1.0){return sky;}
  }
  // Recover path length in scene units before applying airlight. Leave
  // the first few metres alone, cap the veil for very large worlds.
  let distance=length(ray)*info.surface[0].w*abs(info.sweep_clear.w)/max(inv,1e-9);
  let veil=min(0.47,1.0-exp2(-0.0019*max(0.0,distance-9.0)));
  let air=clear*0.94+transmission*key*(0.29/(1.0+6.0*max(0.0,1.0-dot(dir,sun))));
  if(uncovered>0.0){
    let covered=max(vec3f(0),textureLoad(source,p,0).rgb-clear*uncovered);
    return covered*(1.0-veil)+air*(veil*(1.0-uncovered))+sky*uncovered;
  }
  var surface=color;
  if(field){
    let light=sun.x*x+sun.y*up+sun.z*cross(x,up);
    let nl=saturate(dot(light,normal));
    var shade=0.0;
    if(nl>0.0){shade=projected_occlusion(p,ray,light,inv,6);}
    let beam=transmission*(1.0-shade);
    let diffuse=mix(vec3f(0.31,0.39,0.54),clear,0.18*info.lens.w)+
      daylight_key(1.0,info.surface[1].w)*vec3f(1.44,1.16,0.95)*(nl*beam);
    let sheen=pow(saturate(dot(reflect(normalize(ray),normal),light)),18.0);
    surface=color*diffuse+key*(sheen*beam*min(1.0,max(color.g,color.b)));
  }
  if(info.lifts.w>0.0 && dir.y<0.0){
    surface=paving_light(uv,ray,dir,normal,info.surface[0].w/max(inv,1e-9),color,key);
  }
  return mix(surface,air,veil);
}
fn sky_diffuse(color:vec3f,fill:vec3f,direct:vec3f,beam:ptr<function,vec3f>) -> vec3f {
  let energy=max(color.r,max(color.g,color.b));
  let protect=smoothstep(1.3,4.5,energy);
  // Only our added sun has already passed an independent visibility test.
  *beam=color*direct*(1.0-protect);
  return mix(color*(fill+direct),color,protect);
}
fn contact_visibility(lit:vec3f,beam:vec3f,visibility:vec3f) -> vec3f {
  return lit*visibility+beam*(1.0-visibility);
}
fn sky_light(p:vec2i,color:vec3f,inv:f32,normal:vec3f,uncovered:f32,beam:ptr<function,vec3f>) -> vec3f {
  let extent=vec2f(textureDimensions(contact_z));
  let focal=extent*vec2f(info.lens.x,-abs(info.contact.x));
  let ray=vec3f((vec2f(p)+0.5-extent*(0.5+info.lens.yz))/focal,-1.0);
  let grounded=info.lens.w>0.0;
  let east=select(info.surface[0].xyz,info.surface[2].xyz,grounded);
  let up=info.surface[1].xyz;
  let south=cross(east,up);
  let sun=info.sweep_clear.xyz;
  let key=sun.x*east+sun.y*up+sun.z*south;
  let low=1.0-smoothstep(0.08,0.55,sun.y);
  let transmission=1.0-info.lifts.z;
  let solar=mix(vec3f(1,0.96,0.89),vec3f(1.42,0.72,0.32),low);
  if(uncovered>0.0){
    let dir=normalize(vec3f(dot(ray,east),dot(ray,up),dot(ray,south)));
    // The source has already shaded clouds and the sun disc, including
    // its MSAA silhouette. Only the optional ground needs composition.
    var sky=color;
    ${studioShadows ? `if(grounded && dir.y<0.0){
      let c=info.surface[0].xyz;
      let depth=dot(c,up)/dot(ray,up);
      let delta=ray*depth-c;
      let uv=vec2f(dot(delta,east),dot(delta,south));
      let r2=dot(uv,uv);
      let near=(1.0-smoothstep(8.0,64.0,r2))*smoothstep(0.0,0.18,-dir.y);
      let shade=studio_key_shadow(uv);
      let matte=mix(vec3f(0.46,0.35,0.31),vec3f(0.105,0.135,0.19),smoothstep(0.0,0.57,-dir.y));
      let shadow=mix(vec3f(1),vec3f(0.18,0.25,0.37),shade*transmission)*(1.0-0.52*exp2(-1.5*r2));
      var floor_light=matte*shadow*mix(vec3f(0.70,0.76,0.84),vec3f(1),transmission);
      if(r2<24.0 && near>0.0){
        let uv0=(vec2f(p)+0.5)/extent;
        let gloss=paving_light(uv0,ray,dir,up,depth,floor_light,0.45*solar);
        floor_light=mix(floor_light,gloss,1.0-smoothstep(9.0,24.0,r2));
      }
      sky=mix(sky,floor_light,near*info.supports[0][0].y);
    }` : ""}
    return mix(color,sky,uncovered);
  }
  let angle=dot(normal,key);
  let ndl=smoothstep(-0.09,0.62,angle);
  var shade=0.0;
  if(angle>0.0){
    ${studioShadows ? `if(grounded){
      shade=key_occlusion(ray,inv,sun,angle);
      let weight=info.supports[0][0].y;
      if(weight<1.0){shade=mix(projected_occlusion(p,ray,key,inv,10),shade,weight);}
    }else{` : ""}
    shade=projected_occlusion(p,ray,key,inv,10);
    ${studioShadows ? "}" : ""}
  }
  let fill=mix(vec3f(0.52,0.68,0.87),vec3f(0.76,0.81,0.88),info.lifts.z);
  let direct=solar*(ndl*transmission*(1.0-shade)*0.94);
  if(info.lifts.w>0.0){
    // Fade only the added light. The source already shaded the Sky.
    let weight=1.0-info.lifts.w;
    return sky_diffuse(color,mix(vec3f(1),fill,weight),direct*weight,beam);
  }
  return sky_diffuse(color,fill,direct,beam);
}
fn catcher_light(p:vec2i,base:vec3f) -> vec3f {
  let size=vec2f(textureDimensions(contact_z));
  let origin=0.5+info.lens.yz;
  let scale=vec2f(info.lens.x,-abs(info.contact.x));
  let ray=vec3f(((vec2f(p)+0.5)/size-origin)/scale,-1.0);
  let up=info.surface[0].xyz;
  let angle=-dot(ray,up);
  if(angle<=0.025){return base;}
  let hit=ray*(info.surface[0].w/angle);
  let uv=vec4f(hit,1)*info.surface;
  if(any(abs(uv.yz)>vec2f(1))){return base;}
  // March outwards from the feet. Only accept donors near the reflected
  // ray in view space. A distant wall or a clear texel cannot cast a print.
  let dir=reflect(ray,up);
  var shadow=0.0;
  var light=vec3f(0);
  var total=0.0;
  for(var i=0;i<10;i++){
    let t=(f32(i)+0.85)*0.1;
    let dist=0.36*t*t;
    let point=ray+dist*dir;
    let st=origin-scale*point.xy/point.z;
    if(any(st<vec2f(0)) || any(st>=vec2f(1))){break;}
    let q=vec2i(st*size);
    let z=textureLoad(contact_z,q,0);
    if(z<=0.0 || z>=1.0){continue;}
    let inv=select(1.0-z,z,info.contact.x<0.0)+info.contact.y;
    let gap=abs(point.z-info.sweep_clear.x/(hit.z*inv));
    let weight=1.0-smoothstep(0.006,0.036+0.24*dist,gap);
    if(weight>0.0){
      let donor=textureLoad(source,q,0);
      if(donor.a<0.999){continue;}
      shadow=max(shadow,exp2(-95.0*(dist+gap)));
      light+=weight*exp2(-10.0*dist)*(min(donor.rgb,base*2.0)-base);
      total+=weight;
    }
  }
  let mirror=0.43*light/max(1.0,total);
  return (base+mirror)*(1.0-0.86*shadow);
}
fn lamp_halo(p:vec2i) -> vec3f {
  let size=vec2f(textureDimensions(contact_z));
  let lamp=info.surface[0];
  let delta=(vec2f(p)+0.5-lamp.xy*size)/size.y;
  let r2=dot(delta,delta);
  if(r2>0.09){return vec3f(0);}
  let q=clamp(vec2i(lamp.xy*size),vec2i(0),vec2i(size)-1);
  let z=textureLoad(contact_z,q,0);
  let inv=select(1.0-z,z,info.contact.x<0.0)+info.contact.y;
  let relative=abs(inv-lamp.z)/max(lamp.z,1e-7);
  if(relative>=0.04 || z<=0.0 || z>=1.0){return vec3f(0);}
  let core=textureLoad(source,q,0);
  let power=smoothstep(2.0,16.0,max(core.r,max(core.g,core.b))*info.exposure);
  let strength=power*(1.0-smoothstep(0.012,0.04,relative))*smoothstep(0.98,1.0,core.a);
  let h=8.0/(1.0+22000.0*r2)+0.49/(1.0+480.0*r2);
  let d=delta*inverseSqrt(max(1e-9,r2));
  let iris=4.0*d.x*d.y*(d.x*d.x-d.y*d.y);
  let rays=pow(min(1.0,abs(iris)),48.0)/(1.0+2350.0*r2);
  return info.surface[1].rgb*strength*sqrt(lamp.w)*(h+1.5*rays)*(1.0-smoothstep(0.03,0.09,r2));
}
fn contact_light(p:vec2i,input_rgb:vec3f,alpha:f32) -> vec3f {
  if(info.contact.x==0.0){return input_rgb;}
  var color=input_rgb;
  var z=textureLoad(contact_z,p,0);
  let twilight=select(0.0,info.lifts.w,info.contact.w==3.0);
  ${samples===4 ? `let clear_z=select(1.0,0.0,info.contact.x<0.0);
  let clear_first=z==clear_z;
  var uncovered=0.0;
  var floor_color=vec3f(0);
  if((info.contact.w<0.0 || info.contact.w==2.0 || info.contact.w==3.0) && alpha>=0.999){
    let depths=vec4f(z,textureLoad(contact_z,p,1),textureLoad(contact_z,p,2),textureLoad(contact_z,p,3));
    uncovered=dot(vec4f(0.25),select(vec4f(0),vec4f(1),depths==vec4f(clear_z)));
    // Take depth from a covered sample even when sample zero is clear.
    if(clear_first && twilight<1.0){z=select(depths.y,select(depths.z,depths.w,depths.z==clear_z),depths.y==clear_z);}
  }` : ""}
  let inv=select(1.0-z,z,info.contact.x<0.0)+info.contact.y;
  var valid=z>0.0 && z<1.0 && alpha>=0.999 && all(p<vec2i(textureDimensions(contact_z)));
  if(info.contact.w==1.0){
    let uv=(vec2f(p)+0.5)/vec2f(textureDimensions(contact_z));
    let ray=(uv-0.5-info.lens.yz)/vec2f(info.lens.x,-abs(info.contact.x));
    let pool=info.surface*vec3f(ray,-1.0);
    if(pool.w>inv && all(abs(pool.xy)<=vec2f(pool.z))){valid=false;}
  }
  var blocked=vec3f(0);
  var view_normal=vec3f(0);
  if(valid){blocked=f3d_gather(contact_z,source,info.contact.xy,info.lens.xyz,p,z,color,&view_normal);}
  // Share estimates between adjacent lanes of the raster quad. Weight
  // against relative depth as in a bilateral upsample, so sky and distant
  // silhouettes cannot contaminate a surface. Derivatives stay uniform.
  var value=vec4f(blocked,select(-1.0,inv,valid));
  ${samples===4 ? `// Ordinary contact reads sample zero. Fade a replacement sample out
  // of the quad too, before the neighbouring pixels take derivatives.
  if(clear_first && twilight>0.0){
    value=mix(value,vec4f(0,0,0,-1),twilight);
    view_normal*=1.0-twilight;
    ${quadContact ? "contact_break*=1.0-twilight;" : ""}
  }` : ""}
  let dx=dpdxFine(value);
  let dy=dpdyFine(value);
  let agreement=f3d_contact_agreement(view_normal);
  ${quadContact ? `// The fourth lane covers the missing quadrant. Exchange estimates
  // before any lane exits and check for a bend on either side of a pair.
  let diag=quadSwapDiagonal(value)-value;
  let nd=quadSwapDiagonal(view_normal)-view_normal;
  let across=max(contact_break,vec2f(quadSwapX(contact_break.x),quadSwapY(contact_break.y)));
  ` : ""}if(info.contact.w==4.0 && alpha>=0.999){color+=lamp_halo(p);}
  if(info.contact.w==5.0 && alpha>=0.999 && z==select(1.0,0.0,info.contact.x<0.0)){
    return catcher_light(p,color);
  }
  var beam=vec3f(0);
  var strength=select(1.0,1.0-info.lens.w,info.contact.w==0.0);
  if(info.contact.w==3.0 && alpha>=0.999){
    let sky=${samples===4 ? 'uncovered' : 'select(0.0,1.0,z==select(1.0,0.0,info.contact.x<0.0))'};
    if(twilight<1.0 && (sky>0.0 || valid)){color=sky_light(p,color,inv,view_normal,sky,&beam);}
    if(sky>0.0){
      ${samples===4 ? `if(twilight==0.0 || clear_first){return color;}
      // A partly covered source pixel bypasses daylight contact. Its
      // covered first sample receives ordinary contact by the horizon.
      strength=twilight*(1.0-info.supports[0][0].x);
      uncovered=0.0;` : "return color;"}
    }else{
      strength=1.0-twilight*info.supports[0][0].x;
    }
  }
  if(info.contact.w==2.0 && alpha>=0.999){
    ${samples===4 ? "if(uncovered>0.0){return daylight(p,color,inv,uncovered,view_normal);}" :
      "if(z==select(1.0,0.0,info.contact.x<0.0)){return daylight(p,color,inv,1.0,view_normal);}"}
  }
  if(info.contact.w<0.0 && alpha>=0.999){
    ${samples===4 ? `// Undo only the known clear contribution of the HDR resolve. Shade
    // the covered fraction too, or bright sky leaks under metal edges.
    if(uncovered>0.0){
      floor_color=studio_sweep(p,info.sweep_clear.rgb);
      if(uncovered==1.0){return floor_color;}
      color=max(vec3f(0),textureLoad(source,p,0).rgb-uncovered*info.sweep_clear.rgb)/(1.0-uncovered);
      // Neighbour depths represent sample zero and may straddle the
      // silhouette. They cannot establish occlusion for a partial pixel.
      if(info.contact.w>=-1.0 || !valid){return mix(color,floor_color,uncovered);}
      // The pixel center can be outside the triangle, where extrapolated
      // Fresnel turns into isolated white points. Limit only that overshoot
      // against a fully covered sample just inside the same silhouette.
      let q=p+vec2i(round(vec2f(-view_normal.x,view_normal.y)));
      if(any(q!=p) && all(q>=vec2i(0)) && all(q<vec2i(textureDimensions(contact_z)))){
        let dz=vec4f(textureLoad(contact_z,q,0),textureLoad(contact_z,q,1),
                     textureLoad(contact_z,q,2),textureLoad(contact_z,q,3));
        if(all(abs(dz-z)<vec4f(0.04*inv)) && all(dz>vec4f(0)) && all(dz<vec4f(1))){
          color=min(color,1.2*textureLoad(source,q,0).rgb+0.002);
        }
      }
    }` : `if(z==select(1.0,0.0,info.contact.x<0.0)){return studio_sweep(p,color);}`}
  }
  if(!valid){return color;}
  let gap=vec2f(dx.w,dy.w)*(abs(info.contact.x)*f32(textureDimensions(contact_z).y)/max(inv,1e-7));
  let blend=${quadContact ? "mix(vec2f(0.83),vec2f(0.5),across)" : "0.83"}*agreement*(1.0-smoothstep(vec2f(1.0),vec2f(5.0),abs(gap)));
  ${quadContact ? `// The diagonal must agree directly and through both axial neighbours.
  // Allow sqrt(2) times the axial depth change over its longer baseline.
  let diagonalDepth=abs(diag.w)*(abs(info.contact.x)*f32(textureDimensions(contact_z).y)/max(inv,1e-7));
  let sameDepth=1.0-smoothstep(1.414,7.071,diagonalDepth);
  let w=blend.x*blend.y*sameDepth*(1.0-smoothstep(0.04,0.32,dot(nd,nd)));
  let norm=1.0/(1.0+blend.x+blend.y+w);
  let weight=norm*blend*(1.0-2.0*vec2f(p & vec2i(1)));
  let filtered=blocked+weight.x*dx.xyz+weight.y*dy.xyz+diag.xyz*(w*norm);` : `let weight=blend/(1.0+blend.x+blend.y)*(1.0-2.0*vec2f(p & vec2i(1)));
  let filtered=blocked+weight.x*dx.xyz+weight.y*dy.xyz;`}
  // Protect self-luminous pixels and keep lens glare outside the AO.
  let peak=max(color.r,max(color.g,color.b));
  let occlusion=clamp(1.0-exp2(-0.82*filtered),vec3f(0),vec3f(0.82));
  var lit=color;
  if(info.contact.w < -1.0){
    lit=studio_surface(p,inv,view_normal,color);
  }
  ${studioShadows ? `if(info.contact.w<0.0 && info.lens.w>0.0){
    let east=info.surface[2].xyz;
    let up=info.surface[1].xyz;
    let key=vec3f(-0.645,0.685,0.34);
    let angle=dot(view_normal,key.x*east+key.y*up+key.z*cross(east,up));
    if(angle>0.0){
      let uv=(vec2f(p)+0.5)/vec2f(textureDimensions(contact_z));
      let ray=vec3f((uv-0.5-info.lens.yz)/vec2f(info.lens.x,-abs(info.contact.x)),-1.0);
      let shade=key_occlusion(ray,inv,key,angle)*smoothstep(0.0,0.5,angle);
      lit*=1.0-vec3f(0.61,0.50,0.38)*shade/(1.0+0.22*peak*peak);
    }
  }` : ""}
  ${samples===4 ? `if(uncovered>0.0){return mix(lit,floor_color,uncovered);}` : ""}
  let visibility=1.0-strength*occlusion/(1.0+0.25*peak*peak);
  lit=contact_visibility(lit,beam,visibility);
  if(info.contact.w==2.0){return daylight(p,lit,inv,0.0,view_normal);}
  return lit;
}
`;
}
// Shared by visible sky and daylight material reflections.
export const DAYLIGHT_SKY_WGSL = daylightSkyWgsl(false);
function daylightSkyWgsl(cached) {
  const noise=cached?"sky_lattice":"cloud_noise";
  return /* wgsl */ `
// Integer lattice hashes keep the cloud field stationary across camera
// turns and consistent between direct and reflected rays.
fn cloud_noise(p:vec2f) -> f32 {
  let cell=bitcast<vec2u>(vec2i(floor(p)));
  let stride=vec2u(0x9e3779b9u,0x85ebca6bu);
  var h=vec4u(dot(cell,stride))+vec4u(0u,stride,stride.x+stride.y);
  h=(h^(h>>vec4u(16u)))*0x7feb352du;
  h=(h^(h>>vec4u(15u)))*0x846ca68bu;
  let v=vec4f(h>>vec4u(8u))*(1.0/16777216.0);
  let f=fract(p);
  let t=f*f*(3.0-2.0*f);
  let rows=mix(v.xz,v.yw,t.x);
  return mix(rows.x,rows.y,t.y);
}
${cached ? `
@group(0) @binding(11) var cloud_grid:texture_2d<u32>;
@group(0) @binding(12) var grid_sampler:sampler;
fn sky_lattice(p:vec2f) -> f32 {
  // Gather around the corner between texel centres, then restore hash order.
  let v=vec4f(textureGather(0,cloud_grid,grid_sampler,(floor(p)+97.0)/192.0).wzxy)*(1.0/16777216.0);
  let f=fract(p);
  let t=f*f*(3.0-2.0*f);
  let rows=mix(v.xz,v.yw,t.x);
  return mix(rows.x,rows.y,t.y);
}` : ""}
fn daylight_key(power:f32,warmth:f32) -> vec3f {
  return power*mix(vec3f(1),vec3f(1.32,0.81,0.42),saturate(warmth));
}
fn daylight_sky(dir:vec3f,sun:vec3f,clear:vec3f,key:vec3f) -> vec3f {
  let elevation=max(0.0,dir.y);
  let angle=max(0.0,1.0-dot(dir,sun));
  let halo=1.0/(1.0+19.0*angle);
  let horizon=clear*1.32+key*(0.34+halo);
  if(elevation==0.0){return horizon;}
  let q=dir.xz*vec2f(2.3,3.6)/(elevation+0.21);
  let turn=mat2x2f(1.69,1.28,-1.28,1.69);
  let broad=${noise}(q);
  var density=0.38*broad;
  var octave=turn*q+vec2f(1.6,-2.1)*broad;
  var amplitude=0.265;
  ${cached ? `for(var i=0;i<2;i++){
    density+=amplitude*sky_lattice(octave);
    octave=turn*octave;
    amplitude*=0.61;
  }` : ""}
  for(var i=${cached?2:0};i<5;i++){
    density+=amplitude*cloud_noise(octave);
    octave=turn*octave;
    amplitude*=0.61;
  }
  // Offset the upper deck towards the sun. A gap there illuminates
  // the leading edge of the lower deck even outside the solar halo.
  let light=${noise}(q+0.38*sun.xz);
  let cover=smoothstep(0.38,0.56,density);
  let rim=smoothstep(-0.16,0.24,0.55*(broad-light)+0.48-density);
  let blue=clear*mix(vec3f(1.55,1.42,1.34),vec3f(0.17,0.47,1.07),pow(elevation,0.31));
  let silver=clear.g*vec3f(0.76,0.87,1.05)*(1.52-density)+key*(0.12+2.14*rim);
  let vault=mix(blue,silver,cover)+key*(2.4*halo+12.0*exp2(-122.0*angle))*(1.0-0.84*cover);
  return mix(horizon,vault,smoothstep(0.0,0.13,elevation));
}
`;
}

// Only the normalized daylight rays use this grid. |q| <= 3.6/0.21,
// |turn| < 2.121 and the first warp is <= 2.65. The second octave thus
// stays within 83 cells of zero. Higher octaves and paving stay analytic.
const skyGrids=new WeakMap();
const skyGridBytes=192*192*4;
function acquireSkyGrid(device) {
  let grid=skyGrids.get(device);
  if(!grid){
    const words=new Uint32Array(192*192);
    for(let y=-96;y<96;y++)for(let x=-96;x<96;x++){
      let h=Math.imul(x,0x9e3779b9)+Math.imul(y,0x85ebca6b);
      h=Math.imul(h^(h>>>16),0x7feb352d);
      words[(y+96)*192+x+96]=Math.imul(h^(h>>>15),0x846ca68b)>>>8;
    }
    const size=[192,192];
    const texture=device.createTexture({label:"Daylight noise",size,format:"r32uint",usage:6});
    try {
      device.queue.writeTexture({texture},words,{bytesPerRow:768},size);
      grid={texture,view:texture.createView(),sampler:device.createSampler({}),users:0};
      skyGrids.set(device,grid);
    } catch(error) {texture.destroy();throw error;}
  }
  grid.users++;
  return grid;
}
function releaseSkyGrid(device,grid){
  if(grid && --grid.users===0){
    skyGrids.delete(device);
    grid.texture.destroy();
  }
}
/** Builds the final output shader WGSL for inspection, compilation, or hardware GPU testing. */
export function buildAnimationOutputWgsl({
  format = "bgra8unorm",
  outputColorSpace = "srgb",
  outputColorMatrix = null,
  sourceOutput = false,
  extendedHdr = false,
  dither = "none",
  autoExposure = false,
  contactSamples = 0,
  quadContact = false,
  cachedSky = false,
  studioShadows = false,
  sensorGlare = false,
  agxLook = "none",
  localExposure = false,
  localExposureStrength = 0.35,
} = {}) {
  if (![0,1,4].includes(contactSamples)) fail("OPTIONS", "Expected zero, one or four contact depth samples");
  if (typeof sensorGlare !== "boolean" || (sensorGlare && !contactSamples && !autoExposure))
    fail("OPTIONS", "Sensor glare requires metered color or the forward contact projection");
  if (!ANIMATION_DITHER_MODES.includes(dither)) {
    fail("OPTIONS", `Unknown dither mode: ${dither}`);
  }
  if (typeof autoExposure !== "boolean") {
    fail("OPTIONS", "autoExposure must be boolean");
  }
  if (typeof extendedHdr !== "boolean" || (extendedHdr && format !== "rgba16float"))
    fail("OPTIONS", "Extended highlights require an rgba16float presentation target");
  if (!AGX_LOOK_MODES.includes(agxLook)) {
    fail("OPTIONS", `Unknown AgX look: ${agxLook}`);
  }
  if (typeof localExposure !== "boolean") {
    fail("OPTIONS", "localExposure must be boolean");
  }
  const base0 = sourceOutput === true
    ? ANIMATION_OUTPUT_WGSL
        .replace("var color=max(pixel.rgb,vec3<f32>(0.0));", "var color=pixel.rgb;")
        .replace(
          "return select(12.92*v,1.055*pow(max(v,vec3<f32>(0.0)),vec3<f32>(1.0/2.4))-0.055,v>vec3<f32>(0.0031308));",
          "return mix(pow(v,vec3<f32>(0.41666))*vec3<f32>(1.055)-vec3<f32>(0.055),v*vec3<f32>(12.92),vec3<f32>(v<=vec3<f32>(0.0031308)));",
        )
        .replace("color*(0.983729*color+0.4329510)", "color*((color+0.4329510)*0.983729)")
        .replace(
          "15.5*x4*x2-40.14*x4*color+31.96*x4-6.868*x2*color+0.4298*x2+0.1191*color-0.00232",
          "(15.5*(x4*x2)-40.14*(x4*color))+((31.96*x4-6.868*(x2*color))+(0.4298*x2+(0.1191*color-0.00232)))",
        )
        .replace("x-6.25*x*x", "x-6.25*(x*x)")
        .replace("let d=0.24;", "let d=1.0-0.76;")
        .replace("(peak+d-0.76)", "(peak+(d-0.76))")
    : ANIMATION_OUTPUT_WGSL;
  let base = autoExposure
    ? base0
        .replace(
          "@group(0) @binding(1) var<uniform> info: OutputInfo;",
          "@group(0) @binding(1) var<uniform> info: OutputInfo;\n@group(0) @binding(2) var<storage, read> auto_exposure: vec4<f32>;",
        )
        .replace(
          "var color = input_color * info.exposure;",
          "var color = input_color * (info.exposure * clamp(auto_exposure.x, 0.0625, 16.0));",
        )
    : base0;
  if (sensorGlare) base = base.replace("color=tone_map(color);",
    `if(info.mode==${AUTOMATIC_AGX}u && info.contact.z>0.0 && alpha>=0.999){color=lens_detail(color,vec2i(position.xy));}
  color=tone_map(color);`);
  if (contactSamples) base = base.replace("color=tone_map(color);",
    "color=contact_light(vec2i(position.xy),color,alpha);\n  color=tone_map(color);");
  if (sensorGlare) base = base.replace("color=tone_map(color);",
    "if(info.contact.z>0.0 && alpha>=0.999){color=lens_scatter(color,position.xy);}\n  color=tone_map(color);");
  if (localExposure) {
    const leStrength = Math.max(0, Math.min(1, Number.isFinite(localExposureStrength) ? localExposureStrength : 0.35));
    const bindAnchor = autoExposure
      ? "@group(0) @binding(2) var<storage, read> auto_exposure: vec4<f32>;"
      : "@group(0) @binding(1) var<uniform> info: OutputInfo;";
    base = base
      .replace(
        bindAnchor,
        `${bindAnchor}\n@group(0) @binding(5) var local_exp_grid: texture_3d<f32>;\n@group(0) @binding(6) var local_exp_sampler: sampler;`,
      )
      .replace("fn tone_map(input_color: vec3<f32>) -> vec3<f32> {", "fn tone_map(input_color: vec3<f32>, frag_uv: vec2<f32>) -> vec3<f32> {")
      .replace(
        autoExposure
          ? "var color = input_color * (info.exposure * clamp(auto_exposure.x, 0.0625, 16.0));"
          : "var color = input_color * info.exposure;",
        `${autoExposure ? "var color = input_color * (info.exposure * clamp(auto_exposure.x, 0.0625, 16.0));" : "var color = input_color * info.exposure;"}\n  color = f3d_apply_local_exposure(color, frag_uv, local_exp_grid, local_exp_sampler, ${leStrength.toFixed(4)});`,
      )
      .replace(
        "color=tone_map(color);",
        "color=tone_map(color, position.xy / max(vec2<f32>(textureDimensions(source)), vec2<f32>(1.0)));",
      );
  }
  const lookParams = AGX_LOOK_PARAMS[agxLook] ?? AGX_LOOK_PARAMS.none;
  if(sensorGlare && autoExposure && !sourceOutput && !extendedHdr && !localExposure && agxLook==="none"){
    // Expand the middle stops before AgX compresses highlights. Leave
    // black, middle grey and the bright end pinned, and keep the hue.
    base = base.replace("color=inset*(to_rec2020*color);", `
    let y=dot(max(color,vec3f(0)),vec3f(0.2126,0.7152,0.0722));
    let stop=(y-0.21)/(y+0.21);
    color*=1.0+0.56*stop*(1.0-stop*stop);
    color=inset*(to_rec2020*color);`);
  }
  const punchy = lookParams === AGX_LOOK_PARAMS.punchy;
  if (lookParams.code !== 0) {
    const graded = `pow(agx_s,vec3<f32>(${lookParams.power.toFixed(4)}))`;
    base = base.replace(
      "color=pow(max(outset*color,vec3<f32>(0.0)),vec3<f32>(2.2));",
      `let agx_s=clamp(outset*color,vec3<f32>(0.0),vec3<f32>(1.0));
    let agx_p=${punchy ? `f3d_punchy_shadow(agx_s,${graded})` : graded};
    let agx_l=dot(agx_p,vec3<f32>(0.2126,0.7152,0.0722));
    color=pow(clamp(mix(vec3<f32>(agx_l),agx_p,${lookParams.saturation.toFixed(4)}),vec3<f32>(0.0),vec3<f32>(1.0)),vec3<f32>(2.2));`,
    );
  }
  const agxClamp = "return clamp(from_rec2020*color,vec3<f32>(0.0),vec3<f32>(1.0));";
  if (extendedHdr) {
    // Preserve the SDR AgX response through scene white. Roll the excess
    // into the remaining 1000/203 headroom in linear light, before transfer.
    // A shared shoulder for all channels preserves the source highlight hue.
    base = base.replace("color=inset*(to_rec2020*color);",
      "let highlight=max(color,vec3f(0));\n    color=inset*(to_rec2020*color);")
      .replace(agxClamp, `let sdr=clamp(from_rec2020*color,vec3f(0),vec3f(1));
    let peak_rgb=max(1.0,max(highlight.x,max(highlight.y,highlight.z)));
    let shoulder=(peak_rgb-1.0)/(peak_rgb+5.0);
    return sdr+(highlight/peak_rgb)*((1000.0/203.0-1.0)*shoulder*shoulder);`);
  } else if (autoExposure && !sourceOutput) {
    // For global ACES metering, taper only the extra camera gain above
    // middle gray. One factor preserves hue. The exposed peak remains
    // monotonic, with at most (gain - 1) * 0.18 added to bright reflections.
    if (!localExposure) base = base.replace("if (info.mode == 4u) {", `if (info.mode == 4u) {
    let gain = clamp(auto_exposure.x, 0.0625, 16.0);
    if (gain > 1.0) {
      let scene = input_color * info.exposure;
      let peak = max(scene.r, max(scene.g, scene.b)) / 0.18;
      color = scene * (1.0 + (gain - 1.0) * inverseSqrt(1.0 + peak * peak));
    }`);
    // Compress the last fifth of the distance from gray to the SDR gamut
    // boundary. A shared chroma scale avoids flattening one primary while
    // the others keep rising. The shoulder enters with unit slope.
    const shoulder = `
fn f3d_sdr_shoulder(input_rgb: vec3f) -> vec3f {
    var rgb=input_rgb;
    let brightest=max(rgb.r,max(rgb.g,rgb.b));
    if (brightest>0.8) {
      let gray=clamp(dot(rgb,vec3f(0.2126,0.7152,0.0722)),0.0,1.0);
      let knee=0.2*(1.0-gray);
      let excess=brightest-(1.0-knee);
      if (excess>0.0) {
        let loss=excess*excess/max((excess+knee)*(brightest-gray),1e-8);
        rgb=mix(rgb,vec3f(gray),loss);
      }
    }
    return clamp(rgb,vec3f(0),vec3f(1));
}
`;
    base = shoulder + base
      .replace(agxClamp, "return f3d_sdr_shoulder(from_rec2020*color);")
      .replace("return clamp(output_matrix*color,vec3<f32>(0.0),vec3<f32>(1.0));",
        "return f3d_sdr_shoulder(output_matrix*color);");
  }
  if (autoExposure && !sourceOutput && !extendedHdr && !localExposure) {
    // Near daylight white, avoid mapping an already exposed surface to
    // middle gray. The gain is temporally adapted on the GPU. Preserve the
    // explicit AgX operator and the HDR shoulder on their original paths.
    // Fade only the meter and curve, never the user's exposure control.
    base = base.replace("if (info.mode == 5u) {", `if (info.mode == 5u || info.mode == ${AUTOMATIC_AGX}u) {
    if (info.mode == ${AUTOMATIC_AGX}u && auto_exposure.x <= 0.75) { return input_color * info.exposure; }`)
      .replace("return f3d_sdr_shoulder(from_rec2020*color);",
        `if (info.mode == ${AUTOMATIC_AGX}u && auto_exposure.x < 1.35) {
      return mix(clamp(input_color * info.exposure,vec3f(0),vec3f(1)), f3d_sdr_shoulder(from_rec2020*color),
        smoothstep(0.75, 1.35, auto_exposure.x));
    }
    return f3d_sdr_shoulder(from_rec2020*color);`);
  }
  const quantizes8Bit = !format.endsWith("float");
  // Zero coverage clears the input and multiplies the final RGB by zero.
  // Contact lighting needs derivatives across the whole quad. Float output
  // also retains the sign of zero, unlike a normalized canvas.
  const transparentOutput = quantizes8Bit && !contactSamples
    ? "if (info.input_premultiplied != 0u && info.output_alpha == 1u && alpha == 0.0) { return vec4f(0.0); }"
    : "";
  const applyDither = dither === "blue-noise-triangular" && quantizes8Bit;
  // Alpha-to-coverage can resolve more RGB than alpha. When the straight
  // color overflows P3 too, clipping after the matrix leaks other primaries
  // into saturated edges. Bound the source in that case only.
  const automaticP3 = !sourceOutput && !extendedHdr && quantizes8Bit && outputColorSpace === "srgb" &&
    outputColorMatrix?.length === 9 && LINEAR_SRGB_TO_DISPLAY_P3_MATRIX.every((x, i) =>
      Math.fround(outputColorMatrix[i]) === Math.fround(x));
  const gamut = automaticP3 ? `let p3=info.output_matrix*color;
  if (info.input_premultiplied != 0u && info.output_alpha == 1u && alpha < 1.0 && any(p3 > vec3f(1.0))) {
    color=info.output_matrix*min(color,vec3f(1.0));
  } else { color=p3; }` : outputColorMatrix ? "color=info.output_matrix*color;" : "";
  const transferChunk = [
    outputColorSpace === "srgb" ? "color=linear_to_srgb(color);" : "",
    applyDither ? "color=f3d_blue_noise_triangular_dither(color, position.xy);" : "",
  ]
    .filter(Boolean)
    .join("\n  ");
  return (contactSamples && quadContact ? "enable subgroups;\n" : "") +
    (localExposure ? BILATERAL_LOCAL_EXPOSURE_WGSL : "") +
    (punchy ? AGX_PUNCHY_SHADOW_WGSL : "") +
    (applyDither ? ANIMATION_OUTPUT_DITHER_WGSL : "") +
    (sensorGlare ? sensorGlareWgsl : "") +
    (contactSamples ? contactWgsl(contactSamples,studioShadows,cachedSky,quadContact) : "") +
    base
      .replace(
        "output_alpha: u32 }",
        "output_alpha: u32" + (outputColorMatrix ? ", output_matrix: mat3x3<f32>" : "") +
          (contactSamples || sensorGlare ? ", contact: vec4f, lens: vec4f" : "") +
          (contactSamples ? ", surface: mat3x4f, sweep_clear: vec4f, lifts: vec4f, supports: array<mat2x4f,4>" : "") + " }",
      )
      .replace("// TRANSPARENT_OUTPUT", transparentOutput)
      .replace("// OUTPUT_GAMUT", gamut)
      .replace("// OUTPUT_TRANSFER", transferChunk)
      .replace("// ATTACHMENT_TRANSFER:", format.endsWith("-srgb") ? "color=srgb_to_linear(color); //" : "//");
}

/** Create one reusable output pipeline. render() consumes two GPUTextures, not
 * opaque views, so dimensions, usage, format, samples and feedback are checked
 * before writes. A canvas current texture is a valid destination. An -srgb view
 * is created only for an explicitly configured -srgb format; the caller must
 * have enabled that viewFormat on a non-sRGB base texture/canvas configuration.
 * Output color space selects the 'srgb' or 'linear' transfer. An optional
 * outputColorMatrix converts linear primaries after tone mapping and before
 * that transfer. It is captured at construction, independent of caller edits.
 * Premultiplication happens AFTER
 * the chosen transfer, matching canvas premultiplied display storage. For an
 * -srgb attachment the shader undoes that transfer before hardware reapplies it;
 * otherwise semi-transparent pixels would be double-encoded or darkened.
 * signal cancels initialization, not an already submitted GPU operation.
 */
export async function createGpuAnimationOutput(device, options = {}, bloomWgsl = null) {
  object(options, "output options");
  for (const key of Object.keys(options))
    if (
      ![
        "format",
        "outputColorSpace",
        "outputColorMatrix",
        "toneMapping",
        "exposure",
        "inputAlpha",
        "outputAlpha",
        "sourceOutput",
        "extendedHdr",
        "dither",
        "autoExposure",
        "contactSamples",
        "glareAtlas",
        "agxLook",
        "localExposure",
        "localExposureStrength",
        "signal",
      ].includes(key)
    )
      fail("OPTIONS", `Unknown option: ${key}`);
  const format = options.format ?? "bgra8unorm",
    outputColorSpace = options.outputColorSpace ?? "srgb",
    dither = options.dither ?? "none",
    autoExposure = options.autoExposure === true,
    automaticAgx = autoExposure && !options.sourceOutput && !options.extendedHdr && !options.localExposure,
    contactSamples = options.contactSamples ?? 0,
    glareAtlas = options.glareAtlas,
    agxLook = options.agxLook ?? "none",
    localExposure = options.localExposure === true,
    localExposureStrength = options.localExposureStrength ?? 0.35,
    signal = options.signal;
  if (glareAtlas && (bloomWgsl || (!contactSamples && !autoExposure) || !glareAtlas.view || !glareAtlas.sampler))
    fail("OPTIONS", "Expected a forward glare texture and filter");
  if (options.autoExposure !== undefined && typeof options.autoExposure !== "boolean")
    fail("OPTIONS", "autoExposure must be boolean");
  if (!ANIMATION_DITHER_MODES.includes(dither))
    fail("OPTIONS", `Unknown dither mode: ${dither}`);
  if (!AGX_LOOK_MODES.includes(agxLook))
    fail("OPTIONS", `Unknown AgX look: ${agxLook}`);
  if (options.localExposure !== undefined && typeof options.localExposure !== "boolean")
    fail("OPTIONS", "localExposure must be boolean");
  const outputColorMatrix = animationOutputColorMatrix(options.outputColorMatrix);
  const contactOffset = outputColorMatrix ? 64 : 16;
  const studioShadows=Boolean(contactSamples && device?.createRenderPipeline && device.createTexture && device.createSampler);
  let studioMask, studioFilter, boundMask, prepareSky, skyGrid, cachedSky, usingGrid=false;
  // Contact + lens, shared plane, clear, lifts and four pairs of support rows.
  const parameterBytes = contactOffset + (contactSamples ? 15*16 : glareAtlas ? 32 : 0);
  if (options.sourceOutput !== undefined && typeof options.sourceOutput !== 'boolean')
    fail("OPTIONS", "sourceOutput must be boolean");
  if (
    !formats.includes(format) ||
    !["linear", "srgb"].includes(outputColorSpace) ||
    (format.endsWith("-srgb") && outputColorSpace !== "srgb")
  )
    fail("FORMAT", "Unsupported output format/color-space combination");
  const defaults = Object.freeze(
    animationOutputSettings(options, {
      toneMapping: "none",
      exposure: 1,
      inputAlpha: "premultiplied",
      outputAlpha: "premultiplied",
    }),
  );
  if (
    signal !== undefined &&
    (!signal ||
      typeof signal.addEventListener !== "function" ||
      typeof signal.removeEventListener !== "function")
  )
    fail("OPTIONS", "Expected an AbortSignal");
  const abort = () => {
    if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");
  };
  abort();
  for (const name of [
    "createBuffer",
    "createShaderModule",
    "createBindGroupLayout",
    "createPipelineLayout",
    "createRenderPipelineAsync",
    "createBindGroup",
    "createCommandEncoder",
    "pushErrorScope",
    "popErrorScope",
  ])
    if (typeof device?.[name] !== "function") fail("DEVICE", `Missing WebGPU ${name}`);
  for (const name of ["writeBuffer", "submit", "onSubmittedWorkDone"])
    if (typeof device.queue?.[name] !== "function") fail("DEVICE", `Missing WebGPU queue.${name}`);
  let disposed = false,
    terminal = null,
    busy = false,
    uniform,
    pipeline,
    layout,
    boundSource,
    boundDepth,
    boundAutoExposure,
    boundLocalExpView,
    boundLocalExpSampler,
    boundBloom,
    boundGroup,
    version = 0,
    releaseDeviceLoss = null;
  const pendingValidation = new Set();
  let rejectStop;
  const stopped = new Promise((_, reject) => {
    rejectStop = reject;
  });
  stopped.catch(() => {});
  function release() {
    releaseDeviceLoss?.(); releaseDeviceLoss = null;
    pendingValidation.clear();
    uniform?.destroy();
    uniform = undefined;
    studioMask?.dispose();
    releaseSkyGrid(device,skyGrid);
    skyGrid=cachedSky=prepareSky=undefined;
    studioMask = studioFilter = boundMask = undefined;
    boundSource = undefined;
    boundDepth = undefined;
    boundAutoExposure = undefined;
    boundLocalExpView = undefined;
    boundLocalExpSampler = undefined;
    boundBloom = undefined;
    boundGroup = undefined;
    pipeline = undefined;
    layout = undefined;
  }
  function stop(error) {
    if (!terminal && !disposed) {
      terminal = error;
      release();
      rejectStop(error);
    }
  }
  function live() {
    if (terminal) throw terminal;
    if (disposed) fail("DISPOSED", "Output pass is disposed");
  }
  if (device.lost && typeof device.lost.then === "function")
    releaseDeviceLoss = subscribeGpuDeviceLoss(device.lost,
      (info) =>
        stop(
          new AnimationOutputError("ANIMATION_OUTPUT_DEVICE_LOST", info?.message ?? "Device lost"),
        ),
      stop,
    );
  const gpuError = error => fail("GPU", error.message ?? "GPU output failure");
  function checked(operation, optional=false) {
    live();
    const checked = checkedGpuOperation(device, operation, gpuError).then(result => {
      live();
      return result;
    });
    if(!optional)checked.catch(stop);
    return checked;
  }
  const onAbort = () => stop(signal.reason ?? new DOMException("Aborted", "AbortError"));
  signal?.addEventListener("abort", onAbort, { once: true });
  try {
    abort();
    // The native renderer retains RenderOutputNode's signed RGB and exact
    // source transfer and tone-expression grouping. The explicit helper keeps its
    // original nonnegative-radiance profile unless that source mode is chosen.
    const quadContact=!!contactSamples && !bloomWgsl && device.features?.has?.('subgroups') === true;
    const outputSource = cachedSky => buildAnimationOutputWgsl({
      format,
      outputColorSpace,
      outputColorMatrix,
      sourceOutput: options.sourceOutput === true,
      extendedHdr: options.extendedHdr,
      dither,
      autoExposure,
      contactSamples,
      quadContact,
      cachedSky,
      studioShadows,
      sensorGlare: Boolean(glareAtlas),
      agxLook,
      localExposure,
      localExposureStrength,
    });
    const compile = cached => {
      const outputCode=outputSource(cached);
      const code = bloomWgsl ? bloomWgsl + outputCode.replace(
      "textureLoad(source,vec2<i32>(position.xy),0)", "f3d_bloom_pixel(source,vec2<i32>(position.xy))",
      ) : outputCode;
      const module = device.createShaderModule({ label: "Animation HDR output", code });
      if(studioShadows && !cached){
        studioMask=createStudioMask(device);
        studioFilter=glareAtlas?.sampler??device.createSampler({magFilter:"linear",minFilter:"linear"});
      }
      const groupLayout = device.createBindGroupLayout({
        entries: [
          {
            binding: 0,
            visibility: 2,
            texture: { sampleType: "unfilterable-float", viewDimension: "2d" },
          },
          { binding: 1, visibility: 2, buffer: { type: "uniform", minBindingSize: parameterBytes } },
          ...(contactSamples ? [{binding: 7, visibility: 2, texture: {sampleType: "depth", multisampled: contactSamples === 4}}] : []),
          ...(studioShadows ? [{binding:8,visibility:2,texture:{sampleType:"float"}},
            {binding:9,visibility:2,sampler:{type:"filtering"}},
            {binding:10,visibility:2,texture:{sampleType:"float"}}] : []),
          ...(cached ? [{binding:11,visibility:2,texture:{sampleType:"uint"}},
            {binding:12,visibility:2,sampler:{type:"non-filtering"}}] : []),
          ...(glareAtlas ? [
            {binding: 3, visibility: 2, texture: {sampleType: "float"}},
            {binding: 4, visibility: 2, sampler: {type: "filtering"}},
          ] : []),
          ...(autoExposure
            ? [{ binding: 2, visibility: 2, buffer: { type: "read-only-storage", minBindingSize: 16 } }]
            : []),
          ...(bloomWgsl ? [
            { binding: 3, visibility: 2, texture: { sampleType: "unfilterable-float" } },
            { binding: 4, visibility: 2, buffer: { type: "uniform", minBindingSize: 16 } },
          ] : []),
          ...(localExposure ? [
            { binding: 5, visibility: 2, texture: { sampleType: "float", viewDimension: "3d" } },
            { binding: 6, visibility: 2, sampler: { type: "filtering" } },
          ] : []),
        ],
      });
      const ready=device.createRenderPipelineAsync({
        label: "Animation HDR output " + format,
        layout: device.createPipelineLayout({ bindGroupLayouts: [groupLayout] }),
        vertex: { module, entryPoint: "vertex_main" },
        fragment: { module, entryPoint: "fragment_main", targets: [{ format }] },
        primitive: { topology: "triangle-list" },
      });
      return Promise.resolve(ready).then(value=>({pipeline:value,layout:groupLayout}));
    };
    ({pipeline,layout}=await waitForGpuWork(checked(()=>compile(false)), stopped));
    const limits=device.limits;
    if(studioShadows && device.queue.writeTexture && !device.adapterInfo?.isFallbackAdapter &&
        limits?.maxBindingsPerBindGroup>=13 && limits.maxTextureDimension2D>=192 &&
        limits.maxSampledTexturesPerShaderStage>=7 && limits.maxSamplersPerShaderStage>=4){
      // The first frame uses the analytic pipeline. Never block presentation
      // or publish a replacement until both compilation and upload succeed.
      prepareSky=()=>{
        prepareSky=undefined;
        const warming=checked(()=>compile(true),true).then(async variant=>{
          if(disposed || terminal)return;
          const uploaded=checked(()=>{
            skyGrid=acquireSkyGrid(device);
            return skyGrid.ready;
          },true);
          // Concurrent owners must also wait for the first upload's scopes.
          if(skyGrid)skyGrid.ready??=uploaded;
          await uploaded;
          if(!disposed && !terminal)cachedSky=variant;
        }).catch(()=>{
          releaseSkyGrid(device,skyGrid);
          skyGrid=undefined;
        });
        pendingValidation.add(warming);
        warming.then(()=>pendingValidation.delete(warming));
      };
    }
    live();
    abort();
    await waitForGpuWork(
      checked(() => {
        uniform = device.createBuffer({
          label: "Animation output parameters",
          size: parameterBytes,
          usage: 8 | 64,
        });
      }),
      stopped,
    );
    live();
    abort();
  } catch (error) {
    release();
    throw error;
  } finally {
    signal?.removeEventListener("abort", onAbort);
  }
  function texture(input, label, usage) {
    object(input, label);
    const result = {
      texture: input,
      width: positive(input.width, label + " width"),
      height: positive(input.height, label + " height"),
      format: input.format,
    };
    if (
      input.dimension !== "2d" ||
      input.depthOrArrayLayers !== 1 ||
      input.sampleCount !== 1 ||
      !Number.isInteger(input.usage) ||
      (input.usage & usage) !== usage ||
      typeof input.createView !== "function"
    )
      fail("TEXTURE", `Invalid ${label} dimension, samples, usage or view`);
    return result;
  }
  const result = Object.freeze({
    format,
    outputColorSpace,
    outputColorMatrix,
    defaults,
    get version() {
      return version;
    },
    get allocatedBytes() {
      return uniform ? parameterBytes+(studioMask?.bytes??0)+(skyGrid?skyGridBytes:0) : 0;
    },
    get disposed() {
      return disposed;
    },
    get failed() {
      return terminal !== null;
    },
    // A supplied encoder contains the linear HDR passes for this presentation.
    // Finish and submit here so validation and timestamps cover the whole list.
    render(frame, pendingEncoder, bloom) {
      live();
      if (busy) fail("REENTRANT", "Output operation cannot be reentered");
      busy = true;
      try {
        object(frame, "output frame");
        for (const key of Object.keys(frame))
          if (
            !["source", "target", "toneMapping", "exposure", "inputAlpha", "outputAlpha", "timestamp", "autoExposureBuffer", "localExposureView", "localExposureSampler", "contactDepth", "contactProjection", "contactFade", "contactWater", "contactGround", "contactSky", "contactSun", "cloudShade", "contactLamp", "contactCatcher", "studioShadow", "automaticTone", "sensorGlare"].includes(
              key,
            )
          )
            fail("OPTIONS", `Unknown frame option: ${key}`);
        if (autoExposure && (!frame.autoExposureBuffer || typeof frame.autoExposureBuffer !== "object"))
          fail("OPTIONS", "Auto-exposure pipeline requires frame.autoExposureBuffer");
        if (localExposure && (!frame.localExposureView || !frame.localExposureSampler))
          fail("OPTIONS", "Local-exposure pipeline requires frame.localExposureView and frame.localExposureSampler");
        if (bloomWgsl && (!bloom?.view || !bloom.uniform)) fail("OPTIONS", "Missing bloom mip");
        const source = texture(frame.source, "source", 4),
          target = texture(frame.target, "target", 16),
          selected = animationOutputSettings(frame, defaults);
        if (source.texture === target.texture)
          fail("FEEDBACK", "Source and destination must differ");
        if (!sourceFormats.includes(source.format))
          fail("FORMAT", "Source must contain linear RGBA8/BGRA8, RGBA16F or RGBA32F radiance");
        if (
          target.format !== format &&
          !(format.endsWith("-srgb") && target.format === format.slice(0, -5))
        )
          fail("FORMAT", "Target format differs from the pipeline");
        if (source.width !== target.width || source.height !== target.height)
          fail("EXTENT", "Source and target sizes must match");
        if (version === Number.MAX_SAFE_INTEGER) fail("VERSION", "Submission counter exhausted");
        const bytes = new ArrayBuffer(parameterBytes),
          data = new DataView(bytes);
        data.setFloat32(0, selected.exposure, true);
        const autoCurve = automaticAgx && frame.automaticTone === true && selected.toneMapping === "agx";
        data.setUint32(4, autoCurve ? AUTOMATIC_AGX : ANIMATION_TONE_MAPPINGS.indexOf(selected.toneMapping), true);
        data.setUint32(8, selected.inputAlpha === "premultiplied" ? 1 : 0, true);
        data.setUint32(12, alphaModes.indexOf(selected.outputAlpha), true);
        if (contactSamples) {
          const depth = frame.contactDepth;
          if (!depth || depth.sampleCount !== contactSamples || !(depth.usage & 4) || depth.dimension !== "2d" ||
              depth.depthOrArrayLayers !== 1 || depth.width !== source.width || depth.height !== source.height ||
              !depth.format?.startsWith("depth") || typeof depth.createView !== "function")
            fail("TEXTURE", "Contact depth must match the scene target");
        }
        let shadow;
        if (contactSamples || glareAtlas) {
          const projection = frame.contactProjection;
          if (projection) {
            if (!Number.isFinite(Math.fround(projection[0])) || !Number.isFinite(Math.fround(projection[1])) || projection[1] < 0)
              fail("OPTIONS", "Invalid contact depth projection");
            data.setFloat32(contactOffset, projection[0], true);
            data.setFloat32(contactOffset+4, projection[1], true);
            if (glareAtlas && frame.sensorGlare !== false) {
              const strength = frame.sensorGlare ?? 1;
              if (strength !== true && !(Number.isFinite(strength) && strength >= 0 && strength <= 1))
                fail("OPTIONS", "Invalid lens strength");
              data.setFloat32(contactOffset+8, strength, true);
            }
            for(let i=0;i<3;i++){
              const lens=projection[i+2] ?? 0;
              if(!Number.isFinite(Math.fround(lens))) fail("OPTIONS","Invalid contact lens");
              data.setFloat32(contactOffset+16+i*4,lens,true);
            }
            // Shared payload. 1 selects water, 2 daylight, 3 sky sun,
            // 4 lamp, 5 matte floor. Negative counts select studio supports.
            const ground=frame.contactSun && !(studioMask && frame.studioShadow) ? null : frame.contactGround;
            const surface=frame.contactWater??ground??frame.contactSky??frame.contactSun;
            const extra=frame.contactCatcher??frame.contactLamp;
            if(contactSamples && ((!surface && !extra) || frame.contactSun) && frame.contactFade!==undefined){
              const fade=frame.contactFade;
              if(!Number.isFinite(fade) || fade<0 || fade>1)fail("OPTIONS","Invalid contact fade");
              data.setFloat32(contactOffset+(frame.contactSun?112:28),fade,true);
            }
            if(contactSamples && !surface && extra && projection[2]>0){
              const floor=Boolean(frame.contactCatcher);
              if(!(extra instanceof Float32Array && extra.every(Number.isFinite) &&
                   (floor ? extra.length===16 && extra[3]>0 && extra[12]>0 :
                            extra.length===8 && extra[2]>0 && extra[3]>=0)))fail("OPTIONS","Invalid floor or lamp projection");
              data.setFloat32(contactOffset+12,floor?5:4,true);
              for(let i=0;i<extra.length;i++)data.setFloat32(contactOffset+32+i*4,extra[i],true);
            }
            if(contactSamples && surface && projection[2]>0){
              const water=Boolean(frame.contactWater);
              const sky=!water&&!ground;
              const sun=!water&&!frame.contactSky&&frame.contactSun;
              const count=surface.length===16?1:(surface.length-20)/8;
              const validLength=water||(sky&&sun)?surface.length===12:sky?surface.length===16||surface.length===24||surface.length===28:
                surface.length===16 || (Number.isInteger(count)&&count>=2&&count<=4);
              if(!(surface instanceof Float32Array && validLength && surface.every(Number.isFinite)))
                fail("OPTIONS","Invalid surface contact projection");
              for(let i=20;!sky&&i<surface.length;i+=8){
                if(surface[i+2]<=0 || surface[i+3]<=0 || surface[i+7]<=0)
                  fail("OPTIONS","Invalid studio support dimensions");
              }
              data.setFloat32(contactOffset+12,water?1:sun?3:sky?2:-count,true);
              if(!water && !sky && studioMask && frame.studioShadow){
                shadow=frame.studioShadow;
                data.setFloat32(contactOffset+28,shadow.scale,true);
              }
              for(let i=0;i<surface.length;i++)data.setFloat32(contactOffset+32+i*4,surface[i],true);
              if(sun || (!water && sky)){
                // Authored ground uses lens.w for the shadow scale. Its
                // third lift and the inferred sky's lens.w are otherwise free.
                const shade=frame.cloudShade??0;
                if(!Number.isFinite(shade) || shade<0 || shade>1)fail("OPTIONS","Invalid daylight occlusion");
                data.setFloat32(contactOffset+(sun?104:28),shade,true);
              }
              if(sun){
                if(!(sun instanceof Float32Array && sun.length===12 && sun.every(Number.isFinite) && sun[9]>0) ||
                   (ground && surface.length!==16))fail("OPTIONS","Invalid solar projection");
                // The single outdoor support needs no wall colour or
                // separate lift values. Reuse those slots for the sky.
                for(let i=0;i<4;i++)data.setFloat32(contactOffset+80+i*4,sun[8+i],true);
                data.setFloat32(contactOffset+96,sun[3],true);
                data.setFloat32(contactOffset+100,sun[7],true);
                data.setFloat32(contactOffset+108,1-smoothUnit(sun[9]/.03),true);
                if(shadow){
                  // Keep every previously supported fit at full strength.
                  // As the sun sets, long shadows cover fewer texels per
                  // footprint radius. Fade these earlier without moving UVs.
                  const t=smoothUnit((sun[9]-.03)/.09);
                  const density=smoothUnit((STUDIO_MASK_SIZE*shadow.scale-4)/12);
                  data.setFloat32(contactOffset+116,t*(t+(1-t)*density),true);
                }
              }
            }
          }
        }
        if (outputColorMatrix) for (let column = 0; column < 3; column++)
          for (let row = 0; row < 3; row++)
            data.setFloat32(16 + column * 16 + row * 4, outputColorMatrix[column * 3 + row], true);
        if(prepareSky && data.getFloat32(contactOffset+12,true)===2)prepareSky();
        if(cachedSky){
          ({pipeline,layout}=cachedSky);
          usingGrid=true;
          cachedSky=undefined;
          boundSource=undefined;
        }
        let syncError, next;
        try {
          // Query creation has its own validation and may call the Inspector.
          const timestampWrites = frame.timestamp?.writes();
          const {checks} = scopedGpuOperation(device, () => {
            const encoder = pendingEncoder ?? device.createCommandEncoder({ label: "Animation output" });
            const mask = studioMask?.encode(encoder,shadow,glareAtlas?.view);
            if (
              boundMask !== mask ||
              boundSource !== source.texture ||
              (contactSamples && boundDepth !== frame.contactDepth) ||
              boundBloom !== bloom ||
              (autoExposure && boundAutoExposure !== frame.autoExposureBuffer) ||
              (localExposure && (boundLocalExpView !== frame.localExposureView || boundLocalExpSampler !== frame.localExposureSampler))
            ) {
              const view = source.texture.createView({
                dimension: "2d",
                baseMipLevel: 0,
                mipLevelCount: 1,
                baseArrayLayer: 0,
                arrayLayerCount: 1,
              });
              boundGroup = device.createBindGroup({
                layout,
                entries: [
                  { binding: 0, resource: view },
                  { binding: 1, resource: { buffer: uniform, size: parameterBytes } },
                  ...(contactSamples ? [{binding: 7, resource: frame.contactDepth.createView({aspect: "depth-only"})}] : []),
                  ...(mask ? [{binding:8,resource:mask},{binding:9,resource:studioFilter},
                    {binding:10,resource:studioMask.heightView??mask}] : []),
                  ...(usingGrid ? [
                    {binding:11,resource:skyGrid.view},{binding:12,resource:skyGrid.sampler}] : []),
                  ...(glareAtlas ? [
                    {binding: 3, resource: glareAtlas.view}, {binding: 4, resource: glareAtlas.sampler},
                  ] : []),
                  ...(autoExposure
                    ? [{ binding: 2, resource: { buffer: frame.autoExposureBuffer, size: 16 } }]
                    : []),
                  ...(bloomWgsl ? [
                    { binding: 3, resource: bloom.view },
                    { binding: 4, resource: { buffer: bloom.uniform } },
                  ] : []),
                  ...(localExposure ? [
                    { binding: 5, resource: frame.localExposureView },
                    { binding: 6, resource: frame.localExposureSampler },
                  ] : []),
                ],
              });
              boundSource = source.texture;
              boundMask = mask;
              boundDepth = frame.contactDepth;
              boundBloom = bloom;
              boundAutoExposure = autoExposure ? frame.autoExposureBuffer : undefined;
              boundLocalExpView = localExposure ? frame.localExposureView : undefined;
              boundLocalExpSampler = localExposure ? frame.localExposureSampler : undefined;
            }
            const view = target.texture.createView({
              format,
              dimension: "2d",
              baseMipLevel: 0,
              mipLevelCount: 1,
              baseArrayLayer: 0,
              arrayLayerCount: 1,
            });
            device.queue.writeBuffer(uniform, 0, bytes);
            const pass = encoder.beginRenderPass({
              label: "Animation output",
              timestampWrites,
              colorAttachments: [
                { view, loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 0] },
              ],
            });
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, boundGroup);
            pass.draw(3);
            pass.end();
            device.queue.submit([encoder.finish()]);
          }, gpuError, {throwOnPop:true});
          // A submitted timestamp can outlive this output pass when the
          // renderer changes canvas profiles. Retiring the pass cancels its
          // own waits, but the Inspector still needs the real scope result.
          next = Promise.all(checks).then(() => { if (terminal) throw terminal; });
        } catch (error) {
          syncError = {error};
          next = Promise.reject(error);
        }
        next.catch(stop);
        pendingValidation.add(next);
        const settled = () => pendingValidation.delete(next);
        next.then(settled, settled);
        frame.timestamp?.validate(next);
        if (syncError) {
          stop(syncError.error);
          throw syncError.error;
        }
        version++;
        return result;
      } finally {
        busy = false;
      }
    },
    // Already submitted commands keep their native resources alive. Only
    // their outstanding validation must settle to replace this output pass.
    async whenValidated() {
      live();
      await waitForGpuWork(Promise.all(pendingValidation), stopped);
      live();
    },
    async whenIdle(fence) {
      live();
      try {
        await waitForGpuWork(Promise.all([
          ...pendingValidation,
          fence?.device === device ? fence.done : device.queue.onSubmittedWorkDone(),
        ]), stopped);
        live();
        return result;
      } catch (error) {
        stop(error);
        throw error;
      }
    },
    dispose() {
      if (busy) fail("REENTRANT", "Cannot dispose during output submission");
      if (!disposed) {
        disposed = true;
        release();
        rejectStop(new AnimationOutputError("ANIMATION_OUTPUT_DISPOSED", "Output pass disposed"));
      }
    },
  });
  return result;
}
