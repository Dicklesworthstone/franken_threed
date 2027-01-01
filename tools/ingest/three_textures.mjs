/** Versioned source Texture residency for the explicit r186 scene bridge.
 * Owns GPU textures/samplers and private WebGL video conversion canvases.
 * Never decodes URLs, replaces source images,
 * closes caller images or controls playback. prepare() admits a whole set before
 * allocations; update() uploads only requested texture/source versions. Native
 * failures are terminal, callback exceptions preserve their source upload history.
 *
 * DataTextures: R/RG/RGBA, manual/generated mipmaps and RGBA row ranges
 * across normalized byte, half/float and signed/unsigned integer storage.
 * Packed RGB9E5/RGB11F data retains one Uint32 word per texel. Sampling does
 * not require renderability; RGB11F mip generation checks its device feature.
 * Decoded image/canvas/ImageData: browser external-copy sRGB profile.
 * CubeTextures admit six matching byte/image faces with authored or generated
 * mips. VideoTextures copy ready HTMLVideoElement frames into stable 2D residency,
 * using the source's frame versions and built-in update() fallback. No frame
 * callbacks, playback controls or frame loop are installed here.
 * Native ImageBitmap copies preserve source flipY/premultiplyAlpha flags. The
 * WebGL 2D profile uses the straight-alpha ImageBitmapLoader decode as-is.
 * DataArrayTexture/Data3DTexture share this owner, its budgets and source versions.
 * Byte/half/float volumes support padded full uploads and GPU-generated mipmaps;
 * arrays also support source layerUpdates. See THREE_VOLUME_TEXTURES.md.
 * Integer data (signed/unsigned 8/16/32-bit R/RG/RGBA) uses the same residency
 * with exact typed storage and nearest sampling, including arrays and volumes.
 * Compressed 2D/array/cube sources upload authored BC, ETC/EAC and ASTC blocks
 * through this same owner; optional device features are checked before allocation.
 * See THREE_COMPRESSED_TEXTURES.md for block layout and format boundaries.
 * Native typed data uses tightly packed rows and ignores premultiplyAlpha;
 * the WebGL-compatible profile retains unpack alignment. Allocated depth
 * textures use their separate owner; external depth borrows native storage.
 * See THREE_TEXTURES.md for source-state, color, bounds and completion contracts.
 */
import {subscribeGpuDeviceLoss, waitForGpuWork} from './gpu_device_loss.mjs';
import {foldToksvigNormalVarianceMips, generateCoveragePreservingAlphaMips} from './asset_conditioning.mjs';

export class ThreeTextureError extends Error {
  constructor(code,message){super(`THREE_TEXTURE_${code}: ${message}`);this.name='ThreeTextureError';this.code='THREE_TEXTURE_'+code;}
}
const fail=(code,message)=>{throw new ThreeTextureError(code,message);};
// GPU bakers must not start fresh CPU history for a texture already owned by
// a WebGL scene pool. These weak keys observe ownership without owning pixels.
const webglResidencies=new WeakMap(),webglSourceResidencies=new WeakMap();
export const hasThreeWebGLTextureResidency=(device,texture)=>
  (webglResidencies.get(device)?.get(texture)??0)>0||
  (webglSourceResidencies.get(device)?.get(texture?.source)??0)>0;
const integer=(v,min,max,label)=>{if(!Number.isSafeInteger(v)||v<min||v>max)fail('VALUE',`Invalid ${label}`);return v;};
const imageBrands=new WeakMap();
function instance(value,name){
  const Type=globalThis[name];
  if(typeof Type!=='function')return false;
  // r186 Textures.getSize selects special dimensions for local media only.
  if(name==='VideoFrame'||name==='HTMLVideoElement')return value instanceof Type;
  // copyExternalImageToTexture accepts browser images from other windows.
  // Check the WebIDL receiver, never a caller's own width or toStringTag.
  // Only the kind is stable. Dimensions and pixels can change between uses.
  const known=imageBrands.get(value);
  if(known)return known===name;
  const read=Object.getOwnPropertyDescriptor(Type.prototype,name==='HTMLImageElement'?'naturalWidth':'width')?.get;
  if(!read)return value instanceof Type;
  try{read.call(value);}catch{return false;}
  imageBrands.set(value,name);
  return true;
}
export {instance as isThreeTextureSource};
function hasGpuTextureBrand(texture){
  const Texture=globalThis.GPUTexture;
  if(typeof Texture!=='function')return true; // Recording hosts have no WebGPU constructors.
  // A device acquired in another window creates textures with that window's
  // prototype. The WebIDL getter checks the native receiver across realms.
  const width=Object.getOwnPropertyDescriptor(Texture.prototype,'width')?.get;
  if(!width)return texture instanceof Texture;
  try{width.call(texture);return true;}catch{return false;}
}
// Canvas pixels can come from another window. Check their built-in slots,
// independent of that window's constructors or an own Symbol.toStringTag.
const componentKind=Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Uint8Array.prototype),Symbol.toStringTag).get;
const resizable=Object.getOwnPropertyDescriptor(ArrayBuffer.prototype,'resizable')?.get;
const bufferLength=Object.getOwnPropertyDescriptor(ArrayBuffer.prototype,'byteLength').get;
function fixedBuffer(buffer){
  // Both ArrayBuffer getters reject SharedArrayBuffer receivers.
  try{return resizable?!resizable.call(buffer):bufferLength.call(buffer)>=0;}
  catch{return false;}
}
// Camera capture and upload must select the same component representation
// even when the source view and its buffer belong to another window.
export function fixedTexturePixelType(view,Type){
  const kind=componentKind.call(view);
  if(Type===Uint8Array&&kind==='Uint8ClampedArray')Type=Uint8ClampedArray;
  return kind===Type.name&&fixedBuffer(view.buffer)?Type:null;
}
// Same native downsample profile as gltf_textures.mjs. The source and destination
// views select linear vs sRGB filtering; no gamma approximation or CPU mip bake.
const MIP_VERTEX=`
@group(0) @binding(0) var source: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i:u32) -> @builtin(position) vec4<f32> {
  let p=vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(p*2.0-1.0,0.0,1.0);
}
`;
const MIP_SHADER=MIP_VERTEX+`
@group(0) @binding(1) var linearSampler: sampler;
@fragment fn fs(@builtin(position) p:vec4<f32>) -> @location(0) vec4<f32> {
  let size=max(textureDimensions(source)/2u,vec2<u32>(1u));
  return textureSampleLevel(source,linearSampler,p.xy/vec2<f32>(size),0.0);
}`;
// Match r186's triangle order and interpolated UVs on the native WebGPU path.
// Dividing pixel centers by the target dimensions rounds differently on odd
// extents, changing stored texels and every subsequent reduction that uses them.
export const NATIVE_MIP_SHADER=`
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linearSampler: sampler;
struct Vertex { @builtin(position) position:vec4f, @location(0) uv:vec2f }
@vertex fn vs(@builtin(vertex_index) i:u32) -> Vertex {
  let p=array(vec2f(-1,-1),vec2f(-1,3),vec2f(3,-1))[i];
  return Vertex(vec4f(p,0,1),p*vec2f(0.5,-0.5)+vec2f(0.5));
}
@fragment fn fs(v:Vertex) -> @location(0) vec4f {
  return textureSample(source,linearSampler,v.uv);
}`;
const ELEMENT_FLIP=Object.freeze({kind:'html-flip'});
const ELEMENT_FLIP_SHADER=MIP_VERTEX+`
@fragment fn fs(@builtin(position) p:vec4f) -> @location(0) vec4f {
  return textureLoad(source,vec2i(i32(p.x),i32(textureDimensions(source).y)-1-i32(p.y)),0);
}`;

// Match the ordinary bilinear footprint, including odd sizes and 1D tails.
// Compute over the uploaded, correctly oriented pixels in their sampling
// color space. No canvas readback or extra pyramid for large image maps.
const IMAGE_MIP=MIP_VERTEX+`
@group(0) @binding(1) var linearSampler: sampler;
struct Footprint { uv:vec2f, lo:vec2i, hi:vec2i, w:vec4f }
fn footprint(p:vec2f)->Footprint {
  let size=textureDimensions(source);
  let uv=p/vec2f(max(size/2u,vec2u(1)));
  let q=uv*vec2f(size)-0.5;
  let f=fract(q);
  let lo=vec2i(floor(q));
  let w=vec4f(1.0-f.x,f.x,1.0-f.x,f.x)*vec4f(1.0-f.y,1.0-f.y,f.y,f.y);
  return Footprint(uv,lo,min(lo+1,vec2i(size)-1),w);
}
`;
// Color weighting alone has no dependency on the material's cutoff.
const GPU_CUTOUT=Object.freeze({kind:'alpha-cutout'});
// GPUColorWrite bits, also used by the browser-independent upload planner.
const GREEN=2,RGB=7,ALPHA=8,RGBA=15;
const MASK_PIXELS=128*128;
const SINGLE_MAP_FILTER_PIXELS=128*128;
const CUTOUT_MIP=IMAGE_MIP+`
@fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f {
  let k=footprint(p.xy);
  let a=textureLoad(source,k.lo,0);
  let b=textureLoad(source,vec2i(k.hi.x,k.lo.y),0);
  let c=textureLoad(source,vec2i(k.lo.x,k.hi.y),0);
  let d=textureLoad(source,k.hi,0);
  let w=k.w*vec4f(a.a,b.a,c.a,d.a);
  let color=(a.rgb*w.x+b.rgb*w.y+c.rgb*w.z+d.rgb*w.w)/max(dot(w,vec4f(1)),1e-8);
  // Preserve the ordinary alpha decision at every level.
  return vec4f(color,textureSampleLevel(source,linearSampler,k.uv,0.0).a);
}`;

const roughnessMip=(packedRG,separate,saveMean,readGreen)=>IMAGE_MIP+`
@group(0) @binding(2) var normals: texture_2d<f32>;
fn axis(p:vec2i)->vec3f {
  var n=textureLoad(normals,p,0).xyz*2.0-1.0;${packedRG?`
  n.z=sqrt(saturate(1.0-dot(n.xy,n.xy)));`:''}
  return n*inverseSqrt(max(dot(n,n),1e-10));
}
fn broadening(len:f32,gap:vec2f)->f32 {
  let variance=1.0-len*len;
  let spread=1.0-0.75*saturate(dot(gap,gap)/(variance*variance));
  return 2.0*min(4.0,(1.0-len)/max(len,1e-4))*spread;
}
fn moments(n:vec2f)->vec2f {
  return vec2f(n.x*n.x-n.y*n.y,2.0*n.x*n.y);
}
${readGreen?`// The published green contains roughness^4 plus variance, raised to
// the fourth root. Recover the increment using the private original.
fn fourth(x:f32)->f32 {let y=x*x; return y*y;}
fn increment(p:vec2i)->f32 {
  return max(0.0,fourth(textureLoad(source,p,0).g)-fourth(textureLoad(normals,p,0).a));
}`:''}
// For n = 2m+1, output i covers [2i+i/m, 2i+2+(i+1)/m).
// Split that interval at source texel boundaries and normalize by n/m.
fn axis_weights(n:i32,i:i32)->vec3f {
  if(n==1){return vec3f(1,0,0);}
  if(n%2==0){return vec3f(0.5,0.5,0);}
  let m=n/2;
  return vec3f(vec3i(m-i,m,i+1))/f32(n);
}
${saveMean?`struct MipPair { @location(0) orm:vec4f, @location(1) normal:vec4f }`:''}
@fragment fn fs(@builtin(position) p:vec4f)->${saveMean?'MipPair':'@location(0) vec4f'} {
  let k=footprint(p.xy);
  var orm=textureSampleLevel(source,linearSampler,k.uv,0.0);${readGreen?`
  orm.g=textureSampleLevel(normals,linearSampler,k.uv,0.0).a;`:''}${saveMean?`
  let authored=orm.g;`:''}
  // Bilinear filtering can skip whole rows of normals on odd levels.
  // Integrate only directions and independent variance over the full
  // footprint. Authored channels keep the ordinary bilinear sample.
  let size=vec2i(textureDimensions(source));
  let uneven=((size & vec2i(1))==vec2i(1)) & (size>vec2i(1));
  var mean=vec3f(0);
  var extra=0.0;${separate||readGreen?`
  var prior=0.0;`:''}
  if(any(uneven)){
    let dst=vec2i(p.xy);
    let start=2*dst;
    let taps=min(size,select(vec2i(2),vec2i(3),uneven));
    let wx=axis_weights(size.x,dst.x);
    let wy=axis_weights(size.y,dst.y);
    var second=vec2f(0);
    for(var y=0;y<taps.y;y++){
      for(var x=0;x<taps.x;x++){
        let pos=start+vec2i(x,y);
        let w=wx[x]*wy[y];
        let n=axis(pos);
        mean+=w*n;
        second+=w*moments(n.xy);${separate?`
        let width=1.0-textureLoad(source,pos,0).a;
        let square=width*width;
        prior+=w*square*square;`:readGreen?`
        prior+=w*increment(pos);`:''}
      }
    }
    let len=length(mean);
    if(len<0.99999){extra=broadening(len,second-moments(mean.xy));}
  }else{
    let a=axis(k.lo);
    let b=axis(vec2i(k.hi.x,k.lo.y));
    let c=axis(vec2i(k.lo.x,k.hi.y));
    let d=axis(k.hi);
    mean=a*k.w.x+b*k.w.y+c*k.w.z+d*k.w.w;
    let len=length(mean);
    if(len<0.99999){
      let x=vec4f(a.x,b.x,c.x,d.x)-mean.x;
      let y=vec4f(a.y,b.y,c.y,d.y)-mean.y;
      extra=broadening(len,vec2f(dot(x*x-y*y,k.w),2.0*dot(x*y,k.w)));
    }${separate?`
    // Gather in k.w order (top left, top right, bottom left, bottom right).
    let widths=1.0-textureGather(3,source,linearSampler,k.uv).wzxy;
    let squared=widths*widths;
    prior=dot(squared*squared,k.w);`:readGreen?`
    prior=dot(vec4f(increment(k.lo),increment(vec2i(k.hi.x,k.lo.y)),
      increment(vec2i(k.lo.x,k.hi.y)),increment(k.hi)),k.w);`:''}
  }${readGreen?`
  extra+=prior;`:''}${separate?`
  orm.a=1.0-sqrt(sqrt(saturate(prior+extra)));`:`
  if(extra>0.0){
    let r2=orm.g*orm.g;
    orm.g=sqrt(sqrt(saturate(r2*r2+extra)));
  }`}
  ${saveMean?`// RG8 stores XY, so normalize before dropping Z.
  let dir=mean*inverseSqrt(max(dot(mean,mean),1e-10));
  return MipPair(orm,vec4f(dir*0.5+0.5,authored));`:'return orm;'}
}`;

// A 3D mip reduces all three axes. Each destination slice is a distinct color
// attachment; firstInstance carries its index without a per-pass uniform buffer.
// Pixel/slice centers map to floor-halved NPOT extents, including 1D tails.
const VOLUME_MIP_SHADER=`
@group(0) @binding(0) var source: texture_3d<f32>;
@group(0) @binding(1) var linearSampler: sampler;
struct Vertex {
  @builtin(position) position: vec4<f32>,
  @location(0) @interpolate(flat) slice: u32,
}
@vertex fn vs(@builtin(vertex_index) i:u32, @builtin(instance_index) slice:u32) -> Vertex {
  let p=vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return Vertex(vec4<f32>(p*2.0-1.0,0.0,1.0),slice);
}
@fragment fn fs(v:Vertex) -> @location(0) vec4<f32> {
  let size=max(textureDimensions(source)/2u,vec3<u32>(1u));
  let p=vec3<f32>(v.position.xy,f32(v.slice)+0.5)/vec3<f32>(size);
  return textureSampleLevel(source,linearSampler,p,0.0);
}`;

/** Metadata-only admission, shared with source backgrounds. No allocation,
 * pixel copying, upload acknowledgement or GPU services. maxPixels bounds all
 * base faces/layers/voxels together; maxTextureBytes includes every mip level.
 */
export function inspectThreeTexture(texture, three, limits={}) {
  return textureInspector(three,limits)(texture);
}
function textureInspector(T,{
  maxTextureBytes=128*1024*1024,maxPixels=16*1024*1024,maxDimension=32768,maxDimension3D=32768,maxLayers=2048,float32Filterable=false,features=new Set(),
  imageSnapshots=null,mediaSnapshots=null,nativeTargetDescriptors=null,nativeCube=false,nativeMedia=false,webglVersioning=false,minAnisotropy=1,
}={}) {
  if(T?.REVISION!=='186'||typeof T.Texture!=='function')fail('SOURCE','Supply the pinned r186 module');
  integer(maxTextureBytes,1,Number.MAX_SAFE_INTEGER,'texture budget');
  integer(maxPixels,1,Number.MAX_SAFE_INTEGER,'pixel capacity');integer(maxDimension,1,32768,'texture dimension');
  integer(maxDimension3D,1,32768,'3D texture dimension');
  integer(maxLayers,1,Number.MAX_SAFE_INTEGER,'texture layers');
  integer(minAnisotropy,1,16,'minimum anisotropy');
  if(!features||typeof features.has!=='function')fail('OPTIONS','Expected a device feature set');
  if(typeof nativeCube!=='boolean')fail('OPTIONS','Expected a native cube upload profile');
  if(typeof webglVersioning!=='boolean')fail('OPTIONS','Expected a boolean WebGL upload profile');
  const wraps=new Map([[T.ClampToEdgeWrapping,'clamp-to-edge'],[T.RepeatWrapping,'repeat'],[T.MirroredRepeatWrapping,'mirror-repeat']]);
  const filters=new Map([[T.NearestFilter,['nearest','nearest',false]],[T.LinearFilter,['linear','nearest',false]],
    [T.NearestMipmapNearestFilter,['nearest','nearest',true]],[T.NearestMipmapLinearFilter,['nearest','linear',true]],
    [T.LinearMipmapNearestFilter,['linear','nearest',true]],[T.LinearMipmapLinearFilter,['linear','linear',true]]]);
  function samplerFilters(t){
    const filter=filters.get(t.minFilter),mag=filters.get(t.magFilter);
    if(!filter||!mag||mag[2]||!wraps.has(t.wrapS)||!wraps.has(t.wrapT))fail('SAMPLER','Unsupported texture sampling');
    return {filter,mag};
  }
  function mapSampler(t,levels,{filter,mag}=samplerFilters(t),anisotropy=integer(t.anisotropy,1,16,'anisotropy'),filterable=true){
    return {addressModeU:wraps.get(t.wrapS),addressModeV:wraps.get(t.wrapT),magFilter:mag[0],minFilter:filter[0],
      mipmapFilter:filter[1],lodMinClamp:0,lodMaxClamp:nativeMedia?32:filter[2]?levels-1:0,
      maxAnisotropy:mag[0]==='linear'&&t.minFilter===T.LinearMipmapLinearFilter?Math.max(anisotropy,filterable?minAnisotropy:1):1};
  }
  function srgbTransfer(colorSpace) {
    if(!nativeMedia||!T.ColorManagement){
      if(![T.NoColorSpace,T.LinearSRGBColorSpace,T.SRGBColorSpace].includes(colorSpace))
        fail('COLOR','Unsupported texture color space');
      return colorSpace===T.SRGBColorSpace;
    }
    const management=T.ColorManagement;
    if(colorSpace!==T.NoColorSpace&&(typeof colorSpace!=='string'||!management?.spaces?.[colorSpace]))
      fail('COLOR','Native texture color space is not registered');
    const transfer=management?.getTransfer(colorSpace);
    if(transfer===undefined||transfer!==T.LinearTransfer&&transfer!==T.SRGBTransfer)
      fail('COLOR','Native texture color spaces require the source linear or sRGB transfer');
    // Native r186 selects a hardware transfer by registered metadata, even
    // when ColorManagement.enabled is false. No extra primaries transform is added.
    return transfer===T.SRGBTransfer;
  }
  // Ignore absent constants in descriptor-only clients. Never let an undefined
  // format/type accidentally select an integer profile.
  const integerChannels=new Map([['RedIntegerFormat',1],['RGIntegerFormat',2],['RGBAIntegerFormat',4]]
    .filter(([name])=>Number.isInteger(T[name])).map(([name,n])=>[T[name],n]));
  const integerTypes=new Map([
    ['ByteType',Int8Array,'8sint','sint'],['UnsignedByteType',Uint8Array,'8uint','uint'],
    ['ShortType',Int16Array,'16sint','sint'],['UnsignedShortType',Uint16Array,'16uint','uint'],
    ['IntType',Int32Array,'32sint','sint'],['UnsignedIntType',Uint32Array,'32uint','uint'],
  ].filter(([name])=>Number.isInteger(T[name])).map(([name,Kind,suffix,sampleType])=>[T[name],{Kind,suffix,sampleType}]));
  const normalizedTypes=new Map([
    ['ByteType',Int8Array,'8snorm'],['ShortType',Int16Array,'16snorm'],['UnsignedShortType',Uint16Array,'16unorm'],
  ].filter(([name])=>Number.isInteger(T[name])).map(([name,Kind,suffix])=>[T[name],{Kind,suffix}]));
  // Pinned r186 compressed formats. Block geometry belongs to storage, never
  // to unpackAlignment. BC6H/RGTC/EAC do not have an sRGB view variant.
  const compressedFormats=new Map([
    ['RGB_S3TC_DXT1_Format','bc1-rgba-unorm',4,4,8,'bc',true],
    ['RGBA_S3TC_DXT1_Format','bc1-rgba-unorm',4,4,8,'bc',true],
    ['RGBA_S3TC_DXT3_Format','bc2-rgba-unorm',4,4,16,'bc',true],
    ['RGBA_S3TC_DXT5_Format','bc3-rgba-unorm',4,4,16,'bc',true],
    ['RED_RGTC1_Format','bc4-r-unorm',4,4,8,'bc',false],
    ['SIGNED_RED_RGTC1_Format','bc4-r-snorm',4,4,8,'bc',false],
    ['RED_GREEN_RGTC2_Format','bc5-rg-unorm',4,4,16,'bc',false],
    ['SIGNED_RED_GREEN_RGTC2_Format','bc5-rg-snorm',4,4,16,'bc',false],
    ['RGB_BPTC_SIGNED_Format','bc6h-rgb-float',4,4,16,'bc',false],
    ['RGB_BPTC_UNSIGNED_Format','bc6h-rgb-ufloat',4,4,16,'bc',false],
    ['RGBA_BPTC_Format','bc7-rgba-unorm',4,4,16,'bc',true],
    ['RGB_ETC1_Format','etc2-rgb8unorm',4,4,8,'etc2',true],
    ['RGB_ETC2_Format','etc2-rgb8unorm',4,4,8,'etc2',true],
    ['RGBA_ETC2_EAC_Format','etc2-rgba8unorm',4,4,16,'etc2',true],
    ['R11_EAC_Format','eac-r11unorm',4,4,8,'etc2',false],
    ['SIGNED_R11_EAC_Format','eac-r11snorm',4,4,8,'etc2',false],
    ['RG11_EAC_Format','eac-rg11unorm',4,4,16,'etc2',false],
    ['SIGNED_RG11_EAC_Format','eac-rg11snorm',4,4,16,'etc2',false],
    ...[[4,4],[5,4],[5,5],[6,5],[6,6],[8,5],[8,6],[8,8],[10,5],[10,6],[10,8],[10,10],[12,10],[12,12]]
      .map(([w,h])=>[`RGBA_ASTC_${w}x${h}_Format`,`astc-${w}x${h}-unorm`,w,h,16,'astc',true]),
    // KTX2Loader may return a CompressedTexture with uncompressed RGBA8 mips.
    ['RGBAFormat','rgba8unorm',1,1,4,null,true],
  ].filter(([name])=>Number.isInteger(T[name])).map(([name,...profile])=>[T[name],profile]));
  function describeCompressed(t,initialize){
    const array=t.isCompressedArrayTexture===true;
    // CompressedTextureLoader (e.g. DDSLoader) loads cubemaps into a plain
    // CompressedTexture with a 6-face image array without setting isCubeTexture.
    const arrayCube=!array&&t.isCompressedTexture===true&&Array.isArray(t.image);
    const cube=t.isCubeTexture===true||arrayCube;
    if(t.isData3DTexture||t.isDataArrayTexture||t.isDataTexture||t.isVideoTexture||t.isDepthTexture||
        t.isRenderTargetTexture||t.isFramebufferTexture||t.isExternalTexture||cube&&array||
        (array?typeof T.CompressedArrayTexture!=='function'||!(t instanceof T.CompressedArrayTexture):
          cube?!(typeof T.CompressedCubeTexture==='function'&&t instanceof T.CompressedCubeTexture)&&
            !(typeof T.CubeTexture==='function'&&t instanceof T.CubeTexture)&&
            !(arrayCube&&typeof T.CompressedTexture==='function'&&t instanceof T.CompressedTexture):
          typeof T.CompressedTexture!=='function'||!(t instanceof T.CompressedTexture)))
      fail('SOURCE','Expected a source compressed 2D, array or cube texture');
    // r186 WebGPU starts with a default texel. A requested version allocates
    // all levels before testing dataReady. Neither case consumes CPU blocks.
    const nativeAllocation=nativeMedia&&!cube
      ?t.version===0?'default':t.source?.dataReady===false?'unready':null:null;
    const placeholder=nativeAllocation==='default';
    if(!Number.isSafeInteger(t.version)||t.version<(initialize||placeholder?0:1)||!Number.isSafeInteger(t.source?.version)||
        t.source.version<0||!nativeAllocation&&t.source.dataReady!==true)fail('NOT_READY','Set needsUpdate after providing ready compressed mips');
    if(cube&&(!Array.isArray(t.image)||t.image.length!==6))fail('SOURCE','Compressed cubes require six faces');
    const chains=cube?t.image.map(face=>face?.mipmaps):[t.mipmaps];
    if(chains.some(mips=>!Array.isArray(mips)))fail('MIPS','Expected compressed mip arrays');
    if(!nativeAllocation&&chains.some(mips=>mips.length===0))fail('NOT_READY','Compressed mip data has not loaded');
    const first=nativeAllocation?null:chains[0][0],image=cube?(t.image[0].image??t.image[0]):t.image;
    const width=placeholder?1:integer(image?.width??first?.width,1,maxDimension,'compressed width');
    const height=placeholder?1:integer(image?.height??first?.height,1,maxDimension,'compressed height');
    const layers=cube?6:array&&!placeholder?integer(t.image?.depth,1,maxLayers,'compressed layers'):1;
    if(layers>maxLayers||width*height*layers>maxPixels)fail('LIMIT','Compressed texture exceeds layer or pixel capacity');
    if(cube&&width!==height)fail('SOURCE','Compressed cube faces must be square');
    const profile=compressedFormats.get(t.format);
    if(!profile)fail('FORMAT','Compressed source has no supported WebGPU block format');
    const [format,blockWidth,blockHeight,blockBytes,family,srgb]=profile;
    if(family&&!features.has('texture-compression-'+family))fail('FEATURE',`Device did not enable texture-compression-${family}`);
    if(family&&(width%blockWidth||height%blockHeight)&&!features.has('texture-compression-unaligned'))
      fail('FEATURE','Unaligned compressed base extents require texture-compression-unaligned; pixels are never resized');
    if(!family&&t.type!==T.UnsignedByteType)fail('FORMAT','Uncompressed CompressedTexture mips require RGBA8 bytes');
    const srgbColor=srgbTransfer(t.colorSpace);
    if(!nativeMedia&&srgbColor&&!srgb)fail('COLOR','Compressed format has no matching color-space view');
    if(t.internalFormat!==null||t.compareFunction!=null||t.flipY!==false||t.premultiplyAlpha!==false||t.generateMipmaps!==false)
      fail('FORMAT','Compressed uploads require authored mips, unchanged block orientation/alpha and no internal override');
    if(t.onUpdate!==null&&typeof t.onUpdate!=='function')fail('SOURCE','Invalid upload callback');
    if(![1,2,4,8].includes(t.unpackAlignment))fail('SOURCE','Invalid unpack alignment');
    if(!nativeMedia&&(!Array.isArray(t.updateRanges)||t.updateRanges.length))fail('RANGE','Compressed textures do not use pixel updateRanges');
    const levels=placeholder?1:chains[0].length||1,full=1+Math.floor(Math.log2(Math.max(width,height)));
    if(levels>full||cube&&chains.some(mips=>mips.length!==levels))fail('MIPS','Invalid or inconsistent compressed mip count');
    const filter=filters.get(t.minFilter),mag=filters.get(t.magFilter);
    if(!filter||!mag||mag[2]||!wraps.has(t.wrapS)||!wraps.has(t.wrapT)||array&&!wraps.has(t.wrapR))
      fail('SAMPLER','Unsupported compressed texture sampling');
    const anisotropy=integer(t.anisotropy,1,16,'anisotropy');
    if(!nativeMedia&&anisotropy>1&&mag[0]==='linear'&&t.minFilter===T.NearestMipmapLinearFilter)
      fail('SAMPLER','Anisotropic nearest minification requires an explicit sampler profile');
    const sampler={addressModeU:wraps.get(t.wrapS),addressModeV:wraps.get(t.wrapT),magFilter:mag[0],minFilter:filter[0],
      mipmapFilter:filter[1],lodMinClamp:0,lodMaxClamp:nativeMedia?32:filter[2]?levels-1:0,
      maxAnisotropy:mag[0]==='linear'&&t.minFilter===T.LinearMipmapLinearFilter?Math.max(anisotropy,minAnisotropy):1,
      ...(array?{addressModeW:wraps.get(t.wrapR)}:{})};
    let bytes=0;const uploads=[];
    for(const [layer,mips] of chains.entries())for(let level=0;level<levels;level++){
      const w=Math.max(1,width>>level),h=Math.max(1,height>>level);
      const row=Math.ceil(w/blockWidth)*blockBytes,rowsPerImage=Math.ceil(h/blockHeight);
      const depth=array?layers:1,size=row*rowsPerImage*depth;
      if(size>maxTextureBytes-bytes)fail('LIMIT','Compressed mip residency exceeds byte capacity');
      bytes+=size;
      if(nativeAllocation)continue;
      const mip=mips[level];
      if(mip?.width!==w||mip.height!==h)fail('MIPS','Compressed mip dimensions differ from their source extent');
      const data=mip.data;
      // Compression formats describe bytes, independently of the view's element
      // type. In particular, the pinned KTX2 HDR worker returns BC6H blocks in a
      // Uint16Array while retaining HalfFloatType on the public texture.
      if(!ArrayBuffer.isView(data)||!fixedBuffer(data.buffer))
        fail('STORAGE','Expected fixed unshared compressed buffer views');
      try{new Uint8Array(data.buffer,0,0);}catch{fail('STORAGE','Compressed source blocks are detached');}
      const bytesPerRow=family||nativeMedia?row:Math.ceil(row/t.unpackAlignment)*t.unpackAlignment;
      const sliceBytes=bytesPerRow*rowsPerImage;
      const required=(rowsPerImage*depth-1)*bytesPerRow+row;
      if(family?data.byteLength!==size:data.byteLength<required||data.byteLength>sliceBytes*depth)
        fail('STORAGE','Compressed mip blocks do not exactly fill every layer');
      uploads.push({image:mip,level,layer,depth,bytesPerRow,rowsPerImage,sliceBytes,
        copyWidth:Math.ceil(w/blockWidth)*blockWidth,copyHeight:rowsPerImage*blockHeight});
    }
    let layerUpdates=null;
    if(array&&!nativeAllocation){
      if(!(t.layerUpdates instanceof Set)||t.layerUpdates.size>layers||typeof t.clearLayerUpdates!=='function')
        fail('RANGE','Expected a bounded compressed layerUpdates Set');
      layerUpdates=[...t.layerUpdates];for(const layer of layerUpdates)integer(layer,0,layers-1,'updated layer');
    }
    const viewFormat=srgbColor&&srgb?format+'-srgb':format,viewDimension=cube?'cube':array?'2d-array':'2d';
    // r186 WebGPU uses RGBA BC1 for both DXT1 variants. WebGL RGB must
    // sample opaque black even for selector 3 in a three-color block.
    const rgbBC1=!nativeMedia&&t.format===T.RGB_S3TC_DXT1_Format;
    const swizzle=rgbBC1&&features.has('texture-component-swizzle')?'rgb1':undefined;
    const key=JSON.stringify(['compressed',t.format,width,height,layers,levels,format,viewFormat,viewDimension,sampler,family?null:nativeMedia?1:t.unpackAlignment]);
    return {source:t.source,width,height,layers,levels,cube,array,layered:array,volume:false,blockUploads:true,nativeUpload:nativeMedia,
      nativeAllocation,
      compressed:family!==null,bytes,format,viewFormat,viewDimension,sampler,key,data:true,manual:true,rgbBC1,swizzle,
      uploads,images:uploads.map(u=>u.image),layerUpdates,sampleType:'float',blockWidth,blockHeight,blockBytes};
  }
  function dimensions(image,data,video=false,volume=false){
    if(!image||image.complete===false)fail('NOT_READY','Source image has not loaded');
    const media=video&&nativeMedia?mediaSnapshots?.get(image):null;
    const frame=video&&nativeMedia&&instance(image,'VideoFrame'),bitmap=video&&nativeMedia&&instance(image,'ImageBitmap');
    const videoWidth=media?.width??(frame?image.displayWidth:bitmap?image.width:image.videoWidth);
    const videoHeight=media?.height??(frame?image.displayHeight:bitmap?image.height:image.videoHeight);
    if(video&&!nativeMedia&&(!(videoWidth>0)||!(videoHeight>0)))fail('NOT_READY','Video has no decoded frame dimensions');
    const limit=volume?maxDimension3D:maxDimension;
    const width=integer(video?videoWidth||1:data?image.width:image.naturalWidth??image.width,1,limit,'image width');
    const height=integer(video?videoHeight||1:data?image.height:image.naturalHeight??image.height,1,limit,'image height');
    if(width*height>maxPixels)fail('LIMIT','Source exceeds pixel budget');return {width,height};
  }
  function describeExternal(t,texture){
    if(!nativeMedia||typeof T.ExternalTexture!=='function'||!(t instanceof T.ExternalTexture)||
        t.isCubeTexture||t.isArrayTexture||t.is3DTexture||t.isDataTexture||t.isStorageTexture||
        t.isDataArrayTexture||t.isData3DTexture||t.isVideoTexture||t.isRenderTargetTexture||t.renderTarget!=null)
      fail('SOURCE','External textures require the native source 2D color or depth profile');
    if(!texture||typeof texture.createView!=='function'||
        !hasGpuTextureBrand(texture)||
        texture.dimension!=='2d'||texture.depthOrArrayLayers!==1||texture.sampleCount!==1||
        !Number.isSafeInteger(texture.usage)||(texture.usage&4)===0)
      fail('SOURCE','ExternalTexture requires a single-sample 2D GPUTexture with TEXTURE_BINDING usage');
    const width=integer(texture.width,1,maxDimension,'external width');
    const height=integer(texture.height,1,maxDimension,'external height');
    const levels=integer(texture.mipLevelCount,1,1+Math.floor(Math.log2(Math.max(width,height))),'external mip levels');
    if(width*height>maxPixels)fail('LIMIT','External texture exceeds the pixel capacity');
    const format=texture.format,depth=t.isDepthTexture===true;
    const integerFormat=/^(?:r|rg|rgba)(?:8|16|32)(sint|uint)$/.exec(format);
    const integral=integerFormat!==null;
    const depthTypes=new Map([['depth16unorm',T.UnsignedShortType],['depth24plus',T.UnsignedIntType],['depth32float',T.FloatType]]);
    const comparisons=new Map([[T.NeverCompare,'never'],[T.LessCompare,'less'],[T.EqualCompare,'equal'],
      [T.LessEqualCompare,'less-equal'],[T.GreaterCompare,'greater'],[T.NotEqualCompare,'not-equal'],
      [T.GreaterEqualCompare,'greater-equal'],[T.AlwaysCompare,'always']]);
    if(depth){
      if(!depthTypes.has(format)||t.type!==depthTypes.get(format)||t.format!==T.DepthFormat||
          levels!==1||t.normalized===true||t.colorSpace!==T.NoColorSpace)
        fail('FORMAT','External depth requires one native depth-only mip, matching DepthFormat/type and NoColorSpace');
      if(t.compareFunction!==null&&!comparisons.has(t.compareFunction))
        fail('SAMPLER','External depth comparison requires a source compare function or null');
    }else if(!integral&&!/^(?:r|rg|rgba)(?:8unorm|16float|32float)$|^(?:rgba|bgra)8unorm-srgb$|^bgra8unorm$/.test(format))
      fail('FORMAT','External color sampling requires normalized byte, floating-point or integer GPU storage');
    if(integral){
      // WGSLNodeBuilder selects the shader component from Texture.type, not
      // GPUTexture.format. Integer loads widen native 8/16-bit components to
      // i32/u32 without converting or re-uploading the caller's image.
      const type=integerFormat[1]==='sint'?T.IntType:T.UnsignedIntType;
      if(t.type!==type||!integerChannels.has(t.format)||t.normalized===true||
          t.colorSpace!==T.NoColorSpace||t.compareFunction!=null)
        fail('FORMAT','External integer metadata requires a matching signed or unsigned source type, integer format and NoColorSpace');
    }else if(!depth&&(![T.UnsignedByteType,T.HalfFloatType,T.FloatType].includes(t.type)||
        ![T.RedFormat,T.RGFormat,T.RGBAFormat].includes(t.format)||t.compareFunction!=null))
      fail('FORMAT','External color metadata requires a floating-point source sampler');
    integer(t.version,0,Number.MAX_SAFE_INTEGER,'external texture version');
    srgbTransfer(t.colorSpace);
    const filter=filters.get(t.minFilter),mag=filters.get(t.magFilter);
    if(!filter||!mag||mag[2]||!wraps.has(t.wrapS)||!wraps.has(t.wrapT))
      fail('SAMPLER','Unsupported external texture sampling');
    const anisotropy=integer(t.anisotropy,1,16,'anisotropy');
    const filterable=!integral&&!depth&&(!format.endsWith('32float')||float32Filterable);
    if(integral&&(mag[0]!=='nearest'||filter[0]!=='nearest'||filter[1]!=='nearest'))
      fail('SAMPLER','External integer textures require nearest sampling');
    if(!integral&&!depth&&!filterable&&(mag[0]==='linear'||filter[0]==='linear'||filter[1]==='linear'))
      fail('SAMPLER','Linear external float32 sampling requires float32-filterable');
    const sampler={addressModeU:wraps.get(t.wrapS),addressModeV:wraps.get(t.wrapT),
      magFilter:mag[0],minFilter:filter[0],mipmapFilter:filter[1],lodMinClamp:0,lodMaxClamp:32,
      maxAnisotropy:mag[0]==='linear'&&t.minFilter===T.LinearMipmapLinearFilter&&filterable?Math.max(anisotropy,minAnisotropy):1};
    const comparisonSampler=depth&&t.compareFunction!==null?{...sampler,compare:comparisons.get(t.compareFunction)}:null;
    // Pinned updateSampler forces ordinary depth reads to nearest, even when
    // the same texture also has linearly filtered comparison bindings.
    if(depth)Object.assign(sampler,{magFilter:'nearest',minFilter:'nearest',mipmapFilter:'nearest',maxAnisotropy:1});
    // The caller owns these pixels and their GPU queue history. Texture image,
    // flipY, premultiplication and generateMipmaps do not upload or alter them.
    return {source:texture,externalTexture:texture,nativeAllocation:'external',native2D:true,
      width,height,levels,layers:1,viewDimension:'2d',cube:false,volume:false,array:false,layered:false,
      format,viewFormat:format,integral,sampleType:depth?'depth':integral?integerFormat[1]:filterable?'float':'unfilterable-float',sampler,
      ...(depth?{comparisonSampler}:{}),
      key:JSON.stringify(['external',width,height,levels,format,sampler]),bytes:0,
      data:false,images:[],uploads:[],manual:true,renderable:(texture.usage&16)!==0};
  }
  function describe(t,{initialize=false,externalTexture,mediaExtent,residentColorSpace}={},capturedImage=false,webgpuMaps=false){
    if(typeof initialize!=='boolean')fail('OPTIONS','initialize must be boolean');
    if(t?.isExternalTexture)return describeExternal(t,externalTexture===undefined?t.sourceTexture:externalTexture);
    const nativeTarget=nativeMedia&&nativeTargetDescriptors?.has(t)===true;
    if(nativeTarget&&(t.isCompressedTexture||t.isCubeTexture&&t.image?.[0]?.isCompressedTexture))
      fail('SOURCE','Detached target allocations require uncompressed color textures');
    if(t instanceof T.Texture&&(t.isCompressedTexture===true||t.isCubeTexture===true&&t.image?.[0]?.isCompressedTexture===true))
      return describeCompressed(t,initialize);
    if(!(t instanceof T.Texture)||t.isDepthTexture||
      t.isFramebufferTexture||t.isRenderTargetTexture&&!nativeTarget||t.isExternalTexture)
      fail('SOURCE','Expected a data texture, VideoTexture or CubeTexture');
    const video=t.isVideoTexture===true,cube=t.isCubeTexture===true;
    const html=nativeMedia&&t.isHTMLTexture===true;
    if(html&&(typeof T.HTMLTexture!=='function'||!(t instanceof T.HTMLTexture)||cube||video||t.isDataTexture))
      fail('SOURCE','Element sampling requires an HTMLTexture');
    const volume=t.isData3DTexture===true,nativeArray=nativeTarget&&t.isArrayTexture===true&&!volume;
    const array=t.isDataArrayTexture===true||nativeArray,layered=volume||array;
    // Native Textures.updateTexture allocates a one-texel default before the
    // first requested upload, and full empty storage when dataReady is false.
    // These are real zero-initialized GPU allocations, not captured CPU pixels.
    let nativeAllocation=nativeTarget?'target':nativeMedia
      ?t.version===0?(volume?null:'default'):t.source?.dataReady===false?'unready':html?'html':null:null;
    // RenderTarget(depth > 1) uses an ordinary Texture with isArrayTexture;
    // detached clones keep that source class and allocate their own array.
    if(layered&&(video||cube||t.isDataTexture||volume&&array||!nativeArray&&(
        typeof T[volume?'Data3DTexture':'DataArrayTexture']!=='function'||
        !(t instanceof T[volume?'Data3DTexture':'DataArrayTexture']))))
      fail('SOURCE','Expected an unambiguous source Data3DTexture or DataArrayTexture');
    if(!nativeAllocation&&(layered||t.isDataTexture)&&(!t.image||t.image.data==null))fail('NOT_READY','Source texture data has not loaded');
    const layers=layered?nativeAllocation==='default'?1:
      integer(nativeAllocation==='unready'?(t.image?.depth||1):t.image?.depth,1,volume?maxDimension3D:maxLayers,'image depth'):cube?6:1;
    const media=video&&nativeMedia?mediaSnapshots?.get(t.image):null,frame=video&&t.isVideoFrameTexture===true;
    const mediaDefault=video&&nativeMedia&&t.version===0;
    if(video&&(typeof T.VideoTexture!=='function'||!(t instanceof T.VideoTexture)||cube||t.isDataTexture||
        (frame? !nativeMedia||typeof T.VideoFrameTexture!=='function'||!(t instanceof T.VideoFrameTexture)||
          t.update!==T.VideoFrameTexture.prototype.update||!media&&!mediaDefault&&!instance(t.image,'VideoFrame'):
          !media&&!instance(t.image,'HTMLVideoElement')||typeof T.VideoTexture.prototype.update!=='function'||t.update!==T.VideoTexture.prototype.update)))
      fail('SOURCE','Video requires a source VideoTexture/VideoFrameTexture, its media source and built-in update hook');
    // HAVE_CURRENT_DATA is the platform value 2. Legacy uploads wait for a
    // current frame; native queued media can retain its private previous frame.
    const videoReady=video&&!nativeAllocation&&(media?media.ready:frame? t.image.displayWidth>0&&t.image.displayHeight>0:
      integer(t.image.readyState,0,4,'video readyState')>=2);
    if(cube&&(typeof T.CubeTexture!=='function'||!(t instanceof T.CubeTexture)||
        nativeAllocation!=='default'&&(!Array.isArray(t.image)||!t.image[0]||!nativeAllocation&&t.image.length!==6)))
      fail('SOURCE','CubeTexture requires six ready source faces or a native loading allocation');
    if(!volume&&layers>maxLayers)fail('LIMIT','Native texture array-layer limit is too small');
    // Normalized/float and integer formats have distinct shader sample types.
    // Copy integer bits verbatim; never normalize or cast them through Float32.
    const integral=integerChannels.has(t.format),kind=integral?integerTypes.get(t.type):null;
    const norm=integral?null:normalizedTypes.get(t.type);
    const norm16=norm?.Kind.BYTES_PER_ELEMENT===2;
    // r186 selects normalized 16-bit storage only with both the public flag
    // and the enabled feature. Its integer fallback is not a float sampler.
    // Its native allocation also requests renderability for signed 8-bit data.
    if(norm&&!features.has('texture-formats-tier1'))
      fail('FORMAT','Normalized integer textures require the source texture-formats-tier1 device feature');
    if(norm16&&t.normalized!==true)
      fail('FORMAT','16-bit normalized textures require normalized=true');
    if(norm16&&cube)fail('FORMAT','Normalized 16-bit cubes require a source-compatible sampler path');
    const packed=t.format===T.RGBFormat&&T.RGBFormat!==undefined
      ?T.UnsignedInt5999Type!==undefined&&t.type===T.UnsignedInt5999Type?'rgb9e5ufloat'
        :T.UnsignedInt101111Type!==undefined&&t.type===T.UnsignedInt101111Type?'rg11b10ufloat':null:null;
    const bpc=packed?4:integral?(kind?.Kind.BYTES_PER_ELEMENT??0):norm?norm.Kind.BYTES_PER_ELEMENT:t.type===T.UnsignedByteType?1:t.type===T.HalfFloatType?2:t.type===T.FloatType?4:0;
    if(!bpc||t.internalFormat!==null||t.compareFunction!=null)
      fail('FORMAT','Expected supported non-depth storage without internal overrides');
    // channels/bpc describe the physical array elements, not shader components:
    // both packed RGB formats occupy one four-byte word, never three floats.
    const channels=packed?1:integral?integerChannels.get(t.format):new Map([[T.RedFormat,1],[T.RGFormat,2],[T.RGBAFormat,4]]).get(t.format);
    if(!channels)fail('FORMAT','Expected R, RG or RGBA storage, or packed RGB9E5/RGB11F data');
    if(integral&&t.colorSpace!==T.NoColorSpace)fail('COLOR','Integer textures carry data, not color-space transfers');
    const colorSpace=t.colorSpace,srgbColor=srgbTransfer(colorSpace),srgbView=channels===4&&bpc===1&&!norm&&!integral;
    if(!nativeMedia&&srgbColor&&!srgbView)fail('COLOR','Unsupported transfer function or channel format');
    if(!Number.isSafeInteger(t.version)||t.version<(video||initialize||nativeAllocation?0:1)||!Number.isSafeInteger(t.source?.version)||t.source.version<0||
        !nativeAllocation&&t.source.dataReady!==true)
      fail('NOT_READY','Set needsUpdate after providing ready source data');
    if(t.onUpdate!==null&&typeof t.onUpdate!=='function')fail('SOURCE','Invalid upload callback');
    const controls=samplerFilters(t),{filter,mag}=controls;
    const wrapR=nativeArray&&t.wrapR===undefined?T.ClampToEdgeWrapping:t.wrapR;
    if(layered&&!wraps.has(wrapR))fail('SAMPLER','Unsupported depth-axis wrapping');
    for(const name of ['flipY','premultiplyAlpha','generateMipmaps'])if(typeof t[name]!=='boolean')fail('SOURCE',`Expected boolean ${name}`);
    if(layered&&((t.flipY&&(!nativeMedia||volume))||t.premultiplyAlpha&&!nativeMedia))
      fail('FORMAT','Layered transforms require native array uploads; the source cannot flip volume data');
    if(![1,2,4,8].includes(t.unpackAlignment))fail('SOURCE','Invalid unpack alignment');
    // WebGPUTextureUtils uses width * bytesPerTexel, independently of the
    // WebGL UNPACK_ALIGNMENT setting, including selected array layers.
    // Fixed Studio meshes use the source WebGPU 2D upload rules even
    // though their general scene owner does not allocate native media.
    const fixedMap=webgpuMaps&&!nativeMedia&&!video&&!cube&&!layered&&!t.mipmaps?.length;
    const nativePixels=nativeMedia||fixedMap;
    const alignment=nativePixels?1:t.unpackAlignment;
    const anisotropy=integer(t.anisotropy,1,16,'anisotropy');
    // Native WebGPU enables anisotropy only when all filters are linear.
    // The WebGL profile cannot change anisotropic nearest minification.
    if(!nativeMedia&&anisotropy>1&&mag[0]==='linear'&&t.minFilter===T.NearestMipmapLinearFilter)
      fail('SAMPLER','Anisotropic nearest minification requires an explicit sampler profile');
    const data=layered||(cube?!nativeAllocation&&t.image[0]?.isDataTexture===true:t.isDataTexture===true);
    if(!nativeAllocation&&(integral||norm||bpc!==1)&&(!data||video))fail('FORMAT','Integer, signed normalized, half-float and float storage require data textures');
    // r186 integer textureLoad bindings have no sampler. Preserve the
    // authored filter settings and check actual sampler uses at layout time.
    const integerLoad=nativeMedia&&integral&&data&&!cube&&bpc===4;
    if(integral&&!integerLoad&&(mag[0]!=='nearest'||filter[0]!=='nearest'||filter[1]!=='nearest'||anisotropy!==1))
      fail('SAMPLER','Integer textures require nearest sampling without anisotropy');
    if(!Array.isArray(t.mipmaps))fail('SOURCE','Expected source mipmaps');
    // Native Textures.getMipLevels uses the length, but WebGPUTextureUtils
    // uploads only image to level zero for uncompressed arrays and volumes.
    // The other levels can receive GPU copies; their JS entries are never read.
    const reservedMips=nativeMedia&&layered&&nativeAllocation!=='default'?t.mipmaps.length:0;
    const generate=t.generateMipmaps&&!reservedMips;
    if(integral&&generate)fail('MIPS','Integer textures require authored mip levels, not filtered mip generation');
    // generateMipmap on half-float/float storage: render-pass box filtering, as for
    // bytes; float32 needs float32-filterable (WebGL: OES_texture_float_linear).
    if(!integral&&!packed&&bpc===4&&generate&&!float32Filterable)fail('MIPS','Generated float32 mipmaps need the float32-filterable device feature');
    const filterable=!integral&&!norm16&&(!!packed||bpc!==4||float32Filterable);
    // Native non-cube FloatType and normalized-16 graphs use the pinned
    // builder's sampler-free loads, including its explicit-level 2D filter.
    // Keep the public sampler controls and raw storage; the WebGL profile
    // and cube sampling still require actual hardware filtering support.
    if(!filterable&&!integerLoad&&!(nativeMedia&&(norm16||!cube&&t.type===T.FloatType))&&(mag[0]==='linear'||filter[0]==='linear'||filter[1]==='linear'))
      fail('SAMPLER','Linear filtering of float32 textures needs the float32-filterable device feature');
    const capturedImages=new WeakSet(),imageExtents=new WeakSet();let imagesPending=false;
    const unwrap=image=>{
      const capturedMedia=nativeMedia?mediaSnapshots?.get(image):null;
      if(capturedMedia?.image){image=capturedMedia.image;capturedImages.add(image);}
      const captured=imageSnapshots?.get(image);
      // A direct scene copy releases its DOM source after upload. Its frozen
      // dimensions still describe the GPU image for samplers and GPU copies.
      if(captured===null)imageExtents.add(image);
      else if(captured){
        if(captured===image){imageExtents.add(image);imagesPending=true;}
        image=captured;capturedImages.add(image);
      }
      if(!cube)return image;
      if(data){
        if(typeof T.DataTexture!=='function'||!(image instanceof T.DataTexture)||image.isDataTexture!==true)
          fail('SOURCE','Cube byte faces must all be source DataTextures');
        return image.image;
      }
      return image;
    };
    const base=nativeAllocation==='default'?[{width:1,height:1}]:cube
      ?nativeAllocation?[t.image[0]?.image??t.image[0]]:t.image.map(unwrap):[unwrap(t.image)];
    if(nativeAllocation==='unready'&&(!base[0]||!cube&&base[0].complete===false))fail('NOT_READY','Source image is unavailable or incomplete');
    // WebGPUTextureUtils copies the original storage extent. Hosts differ
    // on whether a smaller VideoFrame fills that rectangle or throws.
    const decoded=video&&nativeMedia&&!mediaDefault?media?.decoded??dimensions(base[0],false,true):null;
    const allocation=decoded&&(media??(mediaExtent&&dimensions(mediaExtent,true)));
    const smaller=allocation&&(decoded.width<allocation.width||decoded.height<allocation.height);
    const smallerFrame=frame&&videoReady&&smaller;
    if(allocation&&(!videoReady||smaller&&!frame))nativeAllocation='unready';
    const {width,height}=allocation||decoded||(nativeAllocation==='default'?{width:1,height:1}:html
      ?{width:integer((t.image?.offsetWidth??t.image?.width)||1,1,maxDimension,'element width'),
        height:integer((t.image?.offsetHeight??t.image?.height)||1,1,maxDimension,'element height')}
      :nativeAllocation==='unready'||nativeTarget
      ?{width:integer(base[0].width||1,1,volume?maxDimension3D:maxDimension,'image width'),height:integer(base[0].height||1,1,volume?maxDimension3D:maxDimension,'image height')}
      :dimensions(base[0],data,video,volume)),full=1+Math.floor(Math.log2(Math.max(width,height,volume?layers:1)));
    if(cube&&width!==height)fail('SOURCE','Cube faces must be square');
    if(width*height*layers>maxPixels)fail('LIMIT','All texture faces/layers/voxels together exceed the pixel budget');
    const manual=!reservedMips&&nativeAllocation!=='default'&&t.mipmaps.length>0;
    // r186's uncompressed array/3D branches upload only image at level zero.
    // Do not reinterpret their ignored mipmaps array as an authored pyramid.
    if(layered&&manual)fail('MIPS','Authored array and 3D mipmaps require an explicit source profile');
    // Native uploads own an ordinary 2D image, so generated levels use
    // the same downsample pass as other external images after each copy.
    if(video&&(manual||!nativeMedia&&(t.generateMipmaps||filter[2])))
      fail('MIPS','Video needs native sampling for generated levels and cannot supply authored mips');
    // r186 uploads a 2D texture's authored mips (images, canvases or data) and
    // then sets texture.generateMipmaps=false itself (see update()).
    if(manual&&cube&&t.generateMipmaps&&!nativeTarget)fail('MIPS','Authored cube mips require generation disabled');
    // r186 uncompressed cubes list ADDITIONAL mip levels; ordinary DataTextures
    // include the base level in mipmaps. Do not drop or duplicate either base.
    // The native target allocation computes generated levels from width/height,
    // even for a deep volume. Explicit levels may still use its full 3D extent.
    const generatedLevels=nativeTarget&&volume?1+Math.floor(Math.log2(Math.max(width,height))):full;
    const levels=nativeAllocation==='default'?1:reservedMips||(manual?t.mipmaps.length+Number(cube):generate?generatedLevels:1);
    // WebGL2 allocates immutable texStorage2D/3D with `levels` mips (r186 WebGLTextures.getMipLevels),
    // clamping LOD to [0, levels - 1] (OpenGL ES 3.0 §3.8.13). E.g. TIFFLoader sets LinearMipmapLinearFilter
    // on a DataTexture with generateMipmaps=false (levels=1, lodMaxClamp=0).
    if(levels>full||(!nativeMedia&&!webglVersioning&&filter[2]&&levels!==full))fail('MIPS','Mipmapped filtering requires a complete source pyramid');
    if(norm16&&!manual&&!reservedMips&&levels>1)fail('MIPS','Normalized 16-bit mipmaps require authored source levels');
    const renderable=norm?features.has('texture-formats-tier1'):!packed||packed==='rg11b10ufloat'&&features.has('rg11b10ufloat-renderable');
    if(nativeMedia&&array&&t.flipY&&(!filterable||!renderable))
      fail('FORMAT','Native array flipY requires the source filterable render-attachment format');
    if(packed&&!renderable&&!manual&&!reservedMips&&levels>1)
      fail('MIPS',packed==='rgb9e5ufloat'?'RGB9E5 mipmaps require authored source levels':
        'Generated RGB11F mipmaps need the rg11b10ufloat-renderable device feature');
    const uploads=[];
    if(nativeAllocation){ /* Source readiness controls allocation, not image validation or upload. */ }
    else if(cube){
      // Native WebGPU flips the +Y/-Y faces as well as each face's rows.
      const faceLayer=layer=>nativeCube&&t.flipY&&[2,3].includes(layer)?5-layer:layer;
      for(let layer=0;layer<6;layer++)uploads.push({image:base[layer],level:0,layer:faceLayer(layer)});
      for(let mip=0;mip<t.mipmaps.length;mip++){
        const faces=t.mipmaps[mip]?.image;
        if(!Array.isArray(faces)||faces.length!==6)fail('MIPS','Each authored cube mip needs six faces');
        for(let layer=0;layer<6;layer++)uploads.push({image:unwrap(faces[layer]),level:mip+1,layer:faceLayer(layer)});
      }
    }else for(const [level,image] of (manual?t.mipmaps:base).entries())uploads.push({image:unwrap(image),level,layer:0});
    let bytes=0;
    for(let level=0;level<levels;level++)bytes+=Math.max(1,width>>level)*Math.max(1,height>>level)*channels*bpc*(volume?Math.max(1,layers>>level):layers);
    if(cube&&nativeAllocation==='default')bytes=24;
    if(bytes>maxTextureBytes)fail('LIMIT','Texture exceeds byte budget');
    if(!nativeAllocation&&data&&t.premultiplyAlpha&&!nativePixels&&
        (t.format!==T.RGBAFormat||t.type!==T.UnsignedByteType||nativeCube&&cube))
      fail('FORMAT','WebGL data premultiplication requires unsigned-byte RGBA storage');
    for(const upload of uploads){
      const {image,level}=upload;
      if(!data){
        const bitmap=instance(image,'ImageBitmap');
        if(!(video||bitmap||imageExtents.has(image)||instance(image,'HTMLImageElement')||instance(image,'HTMLCanvasElement')||instance(image,'OffscreenCanvas')||instance(image,'ImageData')))
          fail('SOURCE','Use decoded images, ImageBitmaps, canvases or ImageData');
        // WebGL consumes ImageBitmapLoader's straight-alpha decode as-is.
        // Only the actual bitmap level ignores the public flags. A private
        // bitmap of a canvas still needs the canvas's upload transforms.
        if(bitmap&&!capturedImages.has(image)&&!nativePixels&&!capturedImage){
          if(!cube)upload.decodedBitmap=true;
          else if(!nativeCube&&(t.flipY||t.premultiplyAlpha))
            fail('SOURCE','ImageBitmap cube faces require flipY=false and premultiplyAlpha=false');
        }
        if(channels!==4)fail('FORMAT','External images require RGBA storage');
        if(instance(image,'ImageData')&&image.colorSpace&&image.colorSpace!=='srgb')fail('COLOR','ImageData requires the sRGB copy profile');
      }
      if(decoded)continue; // A video upload uses the checked rectangle above.
      const extent=dimensions(image,data,video,volume);
      if(extent.width!==Math.max(1,width>>level)||extent.height!==Math.max(1,height>>level))fail('MIPS','Invalid face or authored mip dimensions');
      if(data){
        const a=image.data,Kind=packed?Uint32Array:integral?kind.Kind:norm?norm.Kind:bpc===1?Uint8Array:bpc===2?Uint16Array:Float32Array;
        // ImageData.data clamps on CPU assignment. Uploads read the same
        // unsigned bytes and share the same residency as a Uint8Array.
        if(!fixedTexturePixelType(a,Kind))
          fail('STORAGE',`Expected fixed, unshared ${Kind.name}${Kind===Uint8Array?' or Uint8ClampedArray':''} source`);
        try{new Uint8Array(a.buffer,0,0);}catch{fail('STORAGE','Source pixels are detached');}
        const row=image.width*channels*bpc,pitch=Math.ceil(row/alignment)*alignment;
        if(a.byteLength<((layered?layers:1)*image.height-1)*pitch+row)fail('STORAGE','Source pixels do not fill the unpacked image');
      }
    }
    const images=uploads.map(entry=>entry.image);
    // WebGPUTextureUtils selects layers, never WebGL pixel ranges. Do not
    // inspect or acknowledge those requests on behalf of another renderer.
    if(!nativePixels&&!Array.isArray(t.updateRanges))fail('RANGE','Expected source update ranges');
    if(!nativePixels&&t.updateRanges.length){
      if(cube||layered||!data||manual||channels!==4)fail('RANGE','Partial source uploads require RGBA base pixels');
      checkWebGLRanges(t,width,height);
    }
    let layerUpdates=null;
    if(array&&!nativeAllocation){
      if(!(t.layerUpdates instanceof Set)||t.layerUpdates.size>layers||typeof t.clearLayerUpdates!=='function')
        fail('RANGE','Expected a bounded source layerUpdates Set and clearLayerUpdates hook');
      layerUpdates=[...t.layerUpdates];
      for(const layer of layerUpdates)integer(layer,0,layers-1,'updated layer');
      // r186 slices partial-layer data with a tightly packed byte count. Do not
      // silently switch its offset convention when UNPACK_ALIGNMENT adds padding.
      if(layerUpdates.length&&width*channels*bpc%alignment!==0)
        fail('RANGE','Partial layer uploads require tightly packed source rows');
    }
    const prefix=channels===4?'rgba':channels===2?'rg':'r';
    const baseFormat=packed??(integral?prefix+kind.suffix:norm?prefix+norm.suffix:bpc===1?prefix+'8unorm':bpc===2?prefix+'16float':prefix+'32float');
    // r186's cube default helper constructs an ordinary byte CubeTexture; its
    // format argument keys the cache but is not forwarded to createTexture.
    const cubeDefault=cube&&nativeAllocation==='default';
    // r186 uploads new pixels into the existing 2D allocation. Only a
    // default placeholder or disposal allows the next upload to choose
    // another transfer. Still validate the current public tag above.
    const allocationColorSpace=nativeMedia&&srgbView&&!video&&!html&&!layered&&!cube&&!nativeTarget&&nativeAllocation!=='default'
      ?residentColorSpace??colorSpace:undefined;
    const srgb=allocationColorSpace===undefined||allocationColorSpace===colorSpace?srgbColor:srgbTransfer(allocationColorSpace);
    // WebGLTextures forces linear storage for video. The r186 map and
    // emissive chunks decode after filtering, so an sRGB view decodes twice.
    // Native WebGPU instead converts the external image into its sampled format.
    const requestedFormat=srgb&&srgbView&&!(webglVersioning&&video)?'rgba8unorm-srgb':baseFormat,
      viewFormat=cubeDefault?'rgba8unorm':requestedFormat,
      format=nativeAllocation==='default'||(nativeMedia&&video)?viewFormat:baseFormat;
    const sampler=mapSampler(t,levels,controls,anisotropy,filterable);
    if(layered)sampler.addressModeW=wraps.get(wrapR);
    const viewDimension=volume?'3d':array?'2d-array':cube?'cube':'2d';
    // Typed native uploads ignore alpha premultiplication. Ignored source
    // metadata must not change the upload bytes or split compatible residency.
    const premultiplyAlpha=nativePixels&&data?false:t.premultiplyAlpha;
    // Fixed WebGPU maps have independent samplers. Only generated levels
    // can depend on the wrap and filtering of a conditioned mip chain.
    const storageSampler=fixedMap&&levels===1?null:sampler;
    const key=JSON.stringify([width,height,levels,format,viewFormat,storageSampler,t.flipY,premultiplyAlpha,alignment,generate&&!manual,manual,data,...(nativeAllocation==='default'?['native-default',viewDimension,layers]:layered?[viewDimension,layers,reservedMips]:cube?['cube']:video?['video']:[])]);
    return {source:t.source,width,height,levels,layers,cube,volume,array,layered,layerUpdates,viewDimension,video,videoReady,decoded,smallerFrame,nativeMedia:nativeMedia&&video,nativeAllocation,reservedMips,
      native2D:nativeMedia&&!layered&&!cube,native2DData:nativeMedia&&data&&!layered&&!cube,nativeUpload:nativePixels,fixedMap,
      imagesPending,bytes,format,viewFormat,requestedFormat,allocationColorSpace,sampler,key,data,images,uploads,manual,channels,bpc,
      integral,packed,renderable:cubeDefault||renderable,sampleType:integral?kind.sampleType:filterable?'float':'unfilterable-float',
      nativeData:nativeMedia&&data,flipY:t.flipY,premultiplyAlpha,alignment};
  }
  describe.mapSampler=mapSampler;
  return describe;
}

export function createGpuThreeTextures(device,{
  three:T,maxTextureBytes=128*1024*1024,maxTextures=256,maxPixels=16*1024*1024,label='f3d-three-textures',
  imageSnapshots=null,mediaSnapshots=null,nativeTargetDescriptors=null,nativeCube=false,nativeMedia=false,webglVersioning=false,minAnisotropy=1,
  visualConditioning=false,conditioningHints=null,roughnessSources=null,cutoutSources=null,queuedDataMap=null,webgpuMaps=false,watchMap=null,webglInfo=null,
}={}) {
  if(T?.REVISION!=='186'||typeof T.Texture!=='function')fail('SOURCE','Supply the pinned r186 module');
  integer(maxTextureBytes,1,Number.MAX_SAFE_INTEGER,'texture budget');integer(maxTextures,1,65536,'texture capacity');
  integer(maxPixels,1,Number.MAX_SAFE_INTEGER,'pixel capacity');if(typeof label!=='string')fail('VALUE','Expected a label');
  if(typeof webglVersioning!=='boolean')fail('OPTIONS','Expected a boolean WebGL upload profile');
  integer(minAnisotropy,1,16,'minimum anisotropy');
  const describe=textureInspector(T,{maxTextureBytes,maxPixels,imageSnapshots,mediaSnapshots,nativeTargetDescriptors,nativeCube,nativeMedia,webglVersioning,minAnisotropy,features:device?.features??new Set(),float32Filterable:device?.features?.has?.('float32-filterable')===true,
    maxDimension:device?.limits?.maxTextureDimension2D??32768,maxDimension3D:device?.limits?.maxTextureDimension3D??1,maxLayers:device?.limits?.maxTextureArrayLayers??1});
  const records=new WeakMap(),residents=new Set(),sources=new Map(),pipelines=new Map(),samplers=new Map();
  const defaults=new Map(),defaultSources=new WeakMap();
  let programs=webgpuMaps?new WeakMap():null;
  let textureBytes=0,disposed=false,terminal=null,busy=false,pending=Promise.resolve(),mipSampler=null,rejectStop,releaseDeviceLoss=null;
  const stopped=new Promise((_,reject)=>{rejectStop=reject;});stopped.catch(()=>{});
  const stats={allocations:0,uploads:0,writeCalls:0,externalCopies:0,mipPasses:0,conditionedUploads:0};
  const pairUploads=visualConditioning&&conditioningHints?new Map():null;
  const waiting=pairUploads&&new Map();
  // Charge private pixels to actual residencies, including shared normals
  // only once. A sparse pool can keep a full-size pair under the same cap.
  const snapshotBudget=Math.floor(maxTextureBytes/8);
  let snapshotBytes=0,tailBytes=0;
  // Derived levels are optional. They must yield space to the accepted
  // bases and cutout chains that would have fit without them.
  const tails=pairUploads&&new Set();
  function retainTail(shape,tail){
    shape.tail=tail;
    tails.add(shape);
    tail.dependents.add(shape);
    tailBytes+=tail.bytes;
  }
  function releaseTail(shape){
    tails.delete(shape);
    shape.tail.dependents.delete(shape);
    tailBytes-=shape.tail.bytes;
    shape.tail=null;
  }
  // A shared normal can support several roughness chains. Drop just those
  // chains when its pixels retire, before they evict unrelated live levels.
  function releaseDependents(normal){
    if(normal?.dependents)for(const shape of normal.dependents)releaseTail(shape);
  }
  function makeRoom(bytes){
    if(bytes>snapshotBudget-snapshotBytes)return false;
    if(bytes+tailBytes>snapshotBudget-snapshotBytes){
      for(const shape of tails){
        releaseTail(shape);
        if(bytes+tailBytes<=snapshotBudget-snapshotBytes)break;
      }
    }
    return true;
  }
  function replaceShape(a,shape){
    const old=a.filterShape;
    if(old?.tail)releaseTail(old);
    if(!shape)releaseDependents(old);
    snapshotBytes-=old?.roughness?.byteLength??0;
    snapshotBytes-=old?.normals?.byteLength??0;
    if(old?.maskChain)snapshotBytes-=a.bytes;
    a.filterShape=shape;
    return old;
  }
  function inspect(t,options){
    const r=records.get(t),accepted=r?.description;
    const input=queuedDataMap?.(t);
    if(accepted?.externalTexture){
      // r186 retains unchanged imports. Depth updates discard the backend
      // record (without destroying external storage) before importing again;
      // ordinary external colors instead require explicit disposal.
      if(r.version===t.version)return describe(t,{...options,externalTexture:accepted.externalTexture});
      if(t.isDepthTexture!==true)fail('INITIALIZED','ExternalTexture must be disposed before requesting reinitialization');
    }
    // Both rendering paths check Texture.version before reading image data.
    // Fixed WebGPU maps select sampler state separately at binding time.
    // Video's fallback hook can request a version from the current image, so
    // only a built-in rVFC no-op may reuse accepted video metadata unchanged.
    if(accepted&&(webglVersioning||accepted.fixedMap)&&r.version===(input?.view??t).version&&
        (!accepted.video||accepted.nativeMedia||
          t.update===T.VideoTexture.prototype.update&&instance(t.image,'HTMLVideoElement')&&
          'requestVideoFrameCallback' in t.image))return accepted;
    // setTextureCube binds WebGL's default cube before the first requested
    // upload, even while CubeTextureLoader has only filled some face slots.
    if(webglVersioning&&!nativeMedia&&!options?.initialize&&t?.isCubeTexture&&
        t instanceof T.CubeTexture&&!t.isRenderTargetTexture&&!t.isDepthTexture&&t.version===0)
      fail('NOT_READY','Cube texture has not requested its first upload');
    // Only upload data and parameters are private. Allocation sharing and
    // disposal stay keyed by the actual accepted Source and Texture.
    // WebGPUTextureUtils applies both upload flags to bitmaps. WebGL
    // applies them only to a private capture of an image or canvas.
    const d=describe(input?.view??t,options,!!input?.publication.ready,webgpuMaps);
    if(input)d.source=input.publication.source;
    if(d.nativeAllocation==='default')d.source=defaultSources.get(t)??d.source;
    // WebGPU Textures.updateTexture versions each Texture independently.
    // Clones sharing a CPU Source may have different published pixels.
    if(d.fixedMap)d.key+='/'+t.id;
    // WebGLTextures.getTextureCacheKey distinguishes source options even
    // when they lower to the same sampler (e.g. wrapR on a 2D texture).
    if(webglVersioning && (d.viewDimension==='2d'||d.viewDimension==='cube'||t.isF3DMorphTexture) && !d.nativeMedia){
      const key=webglTextureCacheKey(input?.view??t);
      // Video shares the source cache key, but has its own frame upload clock.
      if(!d.video)d.webglKey=key;
      d.key+='/'+key;
    }
    // A ready rVFC video has no source upload until its first requested version.
    // Automatic bindings use their existing default texture while it is pending.
    if(webglVersioning&&d.video&&!d.nativeMedia&&t.version===0&&
        'requestVideoFrameCallback' in t.image)fail('NOT_READY','Video has not requested its first frame upload');
    return d;
  }
  function remember(r,d){
    if(!webglVersioning&&!d.fixedMap&&!d.externalTexture||r.description===d)return;
    if(d.fixedMap&&r.description&&d.levels===1)r.resource.sampler=samplerFor(d.sampler);
    // Warm inspection needs metadata only. Do not keep replaced image/mipmap
    // payloads alive; Source and GPU residency already have their existing owner.
    const {images,uploads,layerUpdates,...description}=d;
    r.description=Object.freeze({...description,sampler:Object.freeze({...d.sampler})});
  }
  function live(){if(disposed)fail('DISPOSED','Texture owner is disposed');if(terminal)throw terminal;}
  // The renderer's lifetime record holds a WeakRef. A material can switch away
  // and then back without publishing new pixels. Charge the resident
  // allocation until the last source owner releases it.
  const target=r=>r.texture??r.lifetime.ref.deref();
  const listener=r=>()=>{
    if(busy)fail('REENTRANT','Cannot dispose source during upload');
    drop(target(r),r);
  };
  function drop(t,r=records.get(t)){if(!r||!residents.delete(r))return;
    if(r.lifetime)r.lifetime.releases.delete(r.listener);
    else t.removeEventListener('dispose',r.listener);
    if(t)records.delete(t);
    if(webglVersioning){
      for(const [registry,key] of [[webglResidencies,t],[webglSourceResidencies,r.resource.source]]){
        if(!key)continue;
        const owners=registry.get(device),count=owners.get(key)-1;if(count)owners.set(key,count);else owners.delete(key);
      }
    }
    if(--r.resource.refs===0){const a=r.resource;if(!a.external)a.texture.destroy();textureBytes-=a.bytes;sources.get(a.source)?.delete(a.key);
      if(webglInfo && a.memoryMap===webglInfo.memoryMap)webglInfo.memory.textures--;
      replaceShape(a,null);a.conditioned=null;
      if(sources.get(a.source)?.size===0)sources.delete(a.source);}}
  function release(){releaseDeviceLoss?.();releaseDeviceLoss=null;for(const r of residents)drop(target(r),r);
    for(const variants of sources.values())for(const r of variants.values())if(!r.external)r.texture.destroy();
    sources.clear();defaults.clear();textureBytes=0;pipelines.clear();samplers.clear();programs=null;mipSampler=null;}
  function stop(error){if(!terminal){terminal=error;release();rejectStop(error);}return terminal;}
  // Scope only owned GPU work. Source getters, range clearing and onUpdate
  // can issue their own GPU commands; their errors belong to the application.
  function native(fn){return checked(fn,true);}
  function checked(fn,terminalOnThrow=false){
    let result,caught,failed=false,setup=true,scopes=0;const reports=[];
    try{
      device.pushErrorScope('validation');scopes++;
      device.pushErrorScope('out-of-memory');scopes++;
      setup=false;result=fn();
    }catch(error){caught=error;failed=true;}
    finally{
      // Drain every scope that was installed, even when a later push or pop
      // throws. Observe pop failures after returned allocations acquire owners.
      while(scopes>0){scopes--;try{reports.push(Promise.resolve(device.popErrorScope()));}catch(error){reports.push(Promise.reject(error));}}
    }
    // Native scopes resolve with error payloads. Turn each payload into a
    // rejection before joining so a stalled sibling cannot conceal failure.
    const checked=Promise.all(reports.map(report=>report.then(error=>{
      if(error)throw new ThreeTextureError('DEVICE',error.message||'Texture operation failed');
    }))).catch(e=>{throw stop(e);});
    pending=Promise.all([pending,checked]).then(()=>{});pending.catch(()=>{});
    // writeTexture lends native storage to an explicit operation, whose own
    // synchronous exception keeps its existing nonterminal caller semantics.
    if(failed){if(setup||terminalOnThrow)throw stop(caught);throw caught;}
    return result;
  }
  function samplerFor(descriptor){
    const key=JSON.stringify(descriptor);let sampler=samplers.get(key);
    if(!sampler){
      sampler=native(()=>device.createSampler(descriptor));
      // Existing bindings keep their sampler alive; the lookup cache itself
      // stays bounded when an application repeatedly edits sampler controls.
      if(samplers.size>=maxTextures)samplers.delete(samplers.keys().next().value);
      samplers.set(key,sampler);
    }
    return sampler;
  }
  // Without a constant-alpha view, admit the original BC1 blocks only
  // when their visible texels agree. Inspect only a requested publication.
  function checkRgbBlocks(t,d){
    const tex=queuedDataMap?.(t)?.view??t;
    if(!tex.version||match(t,d)?.version===tex.version||sources.get(d.source)?.get(d.key)?.sourceVersion===tex.source.version)return;
    const selected=d.layerUpdates?.length?d.layerUpdates:null;
    for(const {image,bytesPerRow,sliceBytes,depth} of d.uploads){
      const {data,width,height}=image;
      for(let j=0;j<(selected?.length??depth);j++){
        const view=new DataView(data.buffer,data.byteOffset+(selected?.[j]??j)*sliceBytes,sliceBytes);
        for(let i=0;i<sliceBytes;i+=8){
          if(view.getUint16(i,true)>view.getUint16(i+2,true))continue;
          const code=view.getUint32(i+4,true),black=code&(code>>>1)&0x55555555;
          if(!black)continue;
          const x=4*(i%bytesPerRow/8),y=4*Math.floor(i/bytesPerRow);
          for(let k=0;k<16;k++)if((black&(1<<(2*k)))&&x+k%4<width&&y+(k>>2)<height)
            fail('FEATURE','Opaque black RGB DXT1 selectors require texture-component-swizzle');
        }
      }
    }
  }
  function plans(input,{initialize=false}={}){
    live();const list=[];for(const t of input){if(list.length>=maxTextures)fail('LIMIT','Requested texture count exceeds capacity');list.push(t);}
    return [...new Set(list)].map(t=>{
      const d=inspect(t,{initialize:initialize||records.has(t)});
      if(d.rgbBC1&&!d.swizzle)checkRgbBlocks(t,d);
      return {t,d};
    });
  }
  // Mark normals needed for a new typed pair before either map uploads.
  function planPair(t,d){
    if(!pairUploads||!d.data||d.levels<2||match(t,d)?.version===(queuedDataMap?.(t)?.view??t).version)return;
    const hint=conditioningHints.get(t);
    if(hint?.kind==='toksvig-roughness'&&hint.normalTexture.isDataTexture)
      pairUploads.set(hint.normalTexture,null);
  }
  function validatePlans(list,uploading=false){
    // A finalizer may still be queued. Reclaim dead entries before a
    // capacity check could reject an otherwise admissible upload.
    if(watchMap && (residents.size+list.length>maxTextures ||
        textureBytes+list.reduce((sum,{d})=>sum+d.bytes,0)>maxTextureBytes)){
      for(const r of residents)if(!target(r))drop(undefined,r);
    }
    let addedBytes=0,addedCount=0;const newKeys=new Map();
    for(const {t,d} of list){
      if(d.imagesPending)fail('NOT_READY','Captured source image is still preparing');
      if(d.video&&!d.nativeMedia&&!d.videoReady&&!match(t,d))fail('NOT_READY','A new video residency requires a current decoded frame');
      if(!d.data&&!d.nativeAllocation&&typeof device.queue.copyExternalImageToTexture!=='function')
        fail('DEVICE','External source uploads require GPUQueue.copyExternalImageToTexture');
      if(!records.has(t))addedCount++;
      if(uploading)planPair(t,d);
      if(!sources.get(d.source)?.has(d.key)){
        let keys=newKeys.get(d.source);if(!keys)newKeys.set(d.source,keys=new Set());
        if(!keys.has(d.key)){keys.add(d.key);addedBytes+=d.bytes;}
      }
    }
    if(residents.size+addedCount>maxTextures||textureBytes+addedBytes>maxTextureBytes)fail('LIMIT','Aggregate texture residency budget exceeded');
  }
  function match(t,d){const r=records.get(t);return r&&r.resource.source===d.source&&r.resource.key===d.key?r:null;}
  // WebGL UNPACK_PREMULTIPLY_ALPHA_WEBGL truncates in the encoded byte
  // domain. Pack only the requested pixels, leaving source and padding alone.
  function premultiplyRGBA8(src,row,pitch,height,flipY){
    const out=new Uint8Array(row*height);
    for(let y=0;y<height;y++){
      let i=(flipY?height-1-y:y)*pitch;
      for(let j=y*row,end=j+row;j<end;j+=4,i+=4){
        const alpha=src[i+3];
        out[j]=src[i]*alpha/255;
        out[j+1]=src[i+1]*alpha/255;
        out[j+2]=src[i+2]*alpha/255;
        out[j+3]=alpha;
      }
    }
    return out;
  }
  function mipPipeline(format,volume,filter,writeMask,meanFormat,readGreen){
    const normal=filter?.normalResource;
    const separate=filter?.separateVariance;
    const packedRG=normal?.filterShape.packedRG&&!readGreen;
    const key=(filter?.kind??(volume?'3d':'2d'))+'/'+format+'/'+writeMask+(packedRG?'/rg':'')+
      (separate?'/variance':'')+(meanFormat?'/'+meanFormat:'')+(readGreen?'/green':'');
    let pipeline=pipelines.get(key);
    if(!pipeline){
      const code=normal?roughnessMip(packedRG,separate,meanFormat,readGreen):filter===GPU_CUTOUT?CUTOUT_MIP:
        filter===ELEMENT_FLIP?ELEMENT_FLIP_SHADER:volume?VOLUME_MIP_SHADER:nativeMedia?NATIVE_MIP_SHADER:MIP_SHADER;
      const targets=[{format,writeMask}];
      if(meanFormat)targets.push({format:meanFormat});
      pipeline=native(()=>{
        const module=device.createShaderModule({code});
        return device.createRenderPipeline({label:label+'/mips',layout:'auto',
          vertex:{module,entryPoint:'vs'},fragment:{module,entryPoint:'fs',targets},primitive:{topology:'triangle-list'}});
      });
      pipelines.set(key,pipeline);
    }
    return pipeline;
  }
  function downsample(resource,d,force=false,filter=null,writeMask=RGBA){
    if((d.manual||d.reservedMips)&&!force||d.levels===1)return;
    const normal=filter?.normalResource;
    mipSampler??=native(()=>device.createSampler({minFilter:'linear',magFilter:'linear'}));
    const encoder=native(()=>device.createCommandEncoder({label:label+'/mips'}));
    // Store the mean alongside the roughness that used it. The next pass
    // reads that exact view. No normal is needed after the final reduction.
    const start=filter?.tailStart;
    const format=filter?.tailFormat;
    const green=start&&!filter.separateVariance&&format==='rgba8unorm';
    const pipeline=(!start||start>1||!green)&&mipPipeline(d.viewFormat,d.volume,filter,writeMask);
    const first=start&&mipPipeline(d.viewFormat,false,filter,writeMask,format);
    const middle=green&&start<d.levels-2?mipPipeline(d.viewFormat,false,filter,writeMask,format,true):first;
    const last=green?mipPipeline(d.viewFormat,false,filter,writeMask,null,true):pipeline;
    const tail=start?native(()=>device.createTexture({label:label+'/normal-mips',format,
      size:[Math.max(1,d.width>>start),Math.max(1,d.height>>start),1],mipLevelCount:d.levels-1-start,usage:4|16})):null;
    if(tail)stats.allocations++;
    const draw=(pipe,source,target,layer,normals,load,next)=>{
      const entries=[{binding:0,resource:source},{binding:1,resource:mipSampler}];
      if(normals)entries.push({binding:2,resource:normals});
      const group=device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries});
      const colorAttachments=[{view:target,...(d.volume?{depthSlice:layer}:{}),loadOp:load?'load':'clear',storeOp:'store',clearValue:[0,0,0,0]}];
      if(next)colorAttachments.push({view:next,loadOp:'clear',storeOp:'store',clearValue:[0,0,0,0]});
      const pass=encoder.beginRenderPass({colorAttachments});
      pass.setPipeline(pipe);pass.setBindGroup(0,group);
      if(d.volume)pass.draw(3,1,0,layer);else pass.draw(3);
      pass.end();stats.mipPasses++;
    };
    let normals;
    const drawMip=(level,layer)=>native(()=>{
      const view=i=>resource.texture.createView({format:d.viewFormat,baseMipLevel:i,mipLevelCount:1,
        ...(d.volume?{dimension:'3d'}:d.cube||d.array?{dimension:'2d',baseArrayLayer:layer,arrayLayerCount:1}:{})});
      if(normal&&!normals)normals=normal.texture.createView({baseMipLevel:level-1,mipLevelCount:1});
      const next=tail&&level>=start&&level<d.levels-1?tail.createView({baseMipLevel:level-start,mipLevelCount:1}):null;
      const pipe=!tail||level<start?pipeline:level===start?first:next?middle:last;
      draw(pipe,view(level-1),view(level),layer,normals,writeMask!==RGBA,next);
      normals=next;
    });
    try{
      if(d.volume){
        // Every source slice at level L must exist before reducing level L+1.
        for(let level=1;level<d.levels;level++)for(let layer=0;layer<Math.max(1,d.layers>>level);layer++)drawMip(level,layer);
      }else{
        // Preserve the ordinary/cube command order: independent 2D layer chains.
        for(let layer=0;layer<d.layers;layer++)for(let level=1;level<d.levels;level++)drawMip(level,layer);
      }
      native(()=>device.queue.submit([encoder.finish()]));
    }finally{tail?.destroy();}
  }
  // Keep the accepted source until the next requested upload.
  // UV transforms and channel selection are live draw state.
  function conditioningSource(t){
    const r=records.get(t);
    const input=queuedDataMap?.(t);
    return r&&(webglVersioning||r.description?.fixedMap)&&r.version===(input?.view??t).version?r.resource.source:input?.publication.source??t.source;
  }
  function matchingUV(t,n,roughSampler,normalSampler){
    if(normalSampler.addressModeU!==roughSampler.addressModeU||normalSampler.addressModeV!==roughSampler.addressModeV||
      n.channel!==t.channel||n.matrixAutoUpdate!==t.matrixAutoUpdate)return false;
    if(!t.matrixAutoUpdate)return n.matrix.elements.every((v,i)=>v===t.matrix.elements[i]);
    return n.rotation===t.rotation&&n.offset.x===t.offset.x&&n.offset.y===t.offset.y&&
      n.repeat.x===t.repeat.x&&n.repeat.y===t.repeat.y&&n.center.x===t.center.x&&n.center.y===t.center.y;
  }
  // Only a complete upload establishes that every generated level belongs
  // to this base. In particular, updateRanges is cleared during the upload.
  function filterShape(t,d){
    const packedRG=d.data&&d.format==='rg8unorm';
    if(!pairUploads||d.manual||d.reservedMips||
       d.cube||d.layered||d.video||t.isCanvasTexture||d.nativeAllocation||d.premultiplyAlpha||
       (!packedRG&&d.format!=='rgba8unorm')||d.uploads?.length!==1)return null;
    const mipped=d.levels>1&&d.sampler.lodMaxClamp!==0&&t.minFilter!==T.LinearFilter&&t.minFilter!==T.NearestFilter;
    // A single-level upload can still supply normal directions, including
    // after a normalScale change. Only the roughness destination needs mips.
    const {image,decodedBitmap}=d.uploads[0];
    if(d.data){
      if(!d.nativeUpload&&t.updateRanges.length)return null;
    }else if(!instance(image,'HTMLImageElement')&&!instance(image,'ImageBitmap')&&!instance(image,'ImageData'))return null;
    return {width:d.width,height:d.height,mipped,levels:d.levels,sampler:d.sampler,packedRG,linear:packedRG||d.viewFormat==='rgba8unorm',
      filterSingle:d.width*d.height<=SINGLE_MAP_FILTER_PIXELS,
      flipY:!decodedBitmap&&d.flipY};
  }
  // Bilinear coverage search is bounded to small decoded masks. Retain
  // copyExternalImageToTexture for level zero and use its flip convention.
  function maskBytes(image,shape){
    const {width,height,flipY}=shape;
    if(width*height>MASK_PIXELS)return null;
    try{
      let data;
      if(instance(image,'ImageData'))data=image.data;
      else{
        if(typeof OffscreenCanvas!=='function')return null;
        const ctx=new OffscreenCanvas(width,height).getContext('2d',{willReadFrequently:true});
        if(!ctx)return null;
        ctx.drawImage(image,0,0,width,height);
        data=ctx.getImageData(0,0,width,height).data;
      }
      if(componentKind.call(data)!=='Uint8ClampedArray'||!fixedBuffer(data.buffer))return null;
      if(!flipY)return data;
      const flipped=new Uint8Array(data.length),stride=width*4;
      for(let y=0;y<height;y++)flipped.set(data.subarray(y*stride,(y+1)*stride),(height-1-y)*stride);
      return flipped;
    }catch{return null;} // e.g. a browser without readable 2D pixels
  }
  function opaqueAlpha(data,width,height){
    if(data?.length!==width*height*4)return false;
    for(let i=3;i<data.length;i+=4)if(data[i]!==255)return false;
    return true;
  }
  // Only compare tightly packed bytes during a requested upload. An
  // identical write still advances the source and invokes onUpdate.
  function samePixels(saved,data){
    if(!saved||saved.length!==data.length)return false;
    for(let i=0;i<data.length;i++)if(saved[i]!==data[i])return false;
    return true;
  }
  // replaceShape retired this private base and debited its bytes. A full
  // upload on the same allocation can refill it even if pairing is paused.
  // Only changed inputs to a derived channel invalidate that channel.
  function refreshBase(saved,data,channels=0){
    snapshotBytes+=saved.byteLength;
    let changed=0;
    if(channels){
      // A single packed map can drive occlusion, roughness and metalness.
      // Compare the accepted bytes even for views at unaligned offsets.
      let r=0,g=0,b=0,a=0;
      for(let i=0;i<data.length;i+=4){
        r|=saved[i]^data[i];g|=saved[i+1]^data[i+1];
        b|=saved[i+2]^data[i+2];a|=saved[i+3]^data[i+3];
        // For normal maps a single changed direction invalidates the pair.
        if(channels===RGB&&(r|g|b))break;
      }
      changed=(r?1:0)|(g?GREEN:0)|(b?4:0)|(a?ALPHA:0);
    }else if(!samePixels(saved,data))changed=RGBA;
    if(changed)saved.set(data);
    return changed;
  }
  function matchesTail(x,y,separateVariance){
    return x.tail&&x.tail.dependents===y.dependents&&x.tail.separateVariance===separateVariance;
  }
  function needsFold(tail){
    return !tail.separateVariance&&(tail.changed&GREEN)!==0;
  }
  function samePair(old,n,b,normalVersion,separateVariance){
    return old?.normalTexture===n&&old.normalResource===b&&old.normalVersion===normalVersion&&
      !!old.separateVariance===separateVariance;
  }
  function canReplay(x,y,previous,next){
    if(!next||!matchesTail(x,y,next.separateVariance))return false;
    if(!x.tail.changed)return true;
    // A partial replay is useful only when returning to a previous pair.
    // Live edits can use the current GPU levels without uploading them.
    return !next.fromBase&&!samePair(previous,next.normalTexture,next.normalResource,
      next.normalVersion,next.separateVariance);
  }
  function residentPair(t,a,hint,normal,fromBase,old){
    const n=hint.normalTexture,b=normal?.resource;
    const captured=queuedDataMap?.(n),input=captured?.view??n;
    const x=a.filterShape,y=b?.filterShape;
    if(!x?.mipped||!x.linear||!y?.linear||b===a||b.conditioned||normal.version!==input.version||
       (!webglVersioning&&b.source!==(captured?.publication.source??n.source))||
       conditioningHints.get(n)?.kind!=='normal'||x.width!==y.width||x.height!==y.height||
       x.flipY!==y.flipY||!matchingUV(queuedDataMap?.(t)?.view??t,input,x.sampler,y.sampler))return null;
    // Direct texture owners may first request independent variance
    // after upload. Inspect the accepted bytes once, including a negative
    // result, even if the callback has since replaced the public image.
    if(hint.separateVariance&&x.opaque===undefined&&x.roughness)
      x.opaque=opaqueAlpha(x.roughness,x.width,x.height);
    const separateVariance=!!(hint.separateVariance&&x.opaque);
    const normalVersion=y.normalVersion??b.sourceVersion;
    if(samePair(old,n,b,normalVersion,separateVariance))return old;
    let tailStart=0,tailFormat;
    if(!fromBase&&(!matchesTail(x,y,separateVariance)||needsFold(x.tail))){
      // Reuse resident normal levels up to the first uneven reduction.
      // Beyond it the ordinary bilinear chain may omit entire directions.
      let pixels=0;
      for(let i=1;i<x.levels-1;i++){
        const w=x.width>>(i-1),h=x.height>>(i-1);
        if(!tailStart&&(i>=y.levels||(w>1&&w%2)||(h>1&&h%2))){
          // Green can already contain broadening by the time the odd
          // level is reached. Save its input before that reduction.
          tailStart=separateVariance?i:Math.max(1,i-1);
          if(tailStart<i)pixels=Math.max(1,w)*Math.max(1,h);
        }
        if(tailStart)pixels+=Math.max(1,x.width>>i)*Math.max(1,x.height>>i);
      }
      if(tailStart){
        const spare=maxTextureBytes-textureBytes;
        if(y.packedRG&&pixels*2<=spare&&(separateVariance||pixels*4>spare))tailFormat='rg8unorm';
        else if(pixels*4<=spare)tailFormat='rgba8unorm';
        else{
          // A base-only normal cannot supply the remaining reductions.
          // Reuse the two accepted snapshots if GPU scratch is exhausted.
          if(y.levels<x.levels-1){
            if(!x.roughness||!y.normals)return null;
            fromBase=true;
          }
          tailStart=0;
        }
      }
    }
    return {...hint,separateVariance,normalResource:b,normalVersion,tailStart,tailFormat,fromBase};
  }
  // A cold roughness upload can wait for its normal instead of generating
  // two pyramids. Publish ordinary levels before any upload callback can
  // observe the texture, or if a batch stops before its normal arrives.
  function flushWaiting(){
    if(!waiting?.size)return;
    if(!terminal)for(const {a,d} of waiting.values()){
      a.conditioned=null;
      downsample(a,d);
    }
    waiting.clear();
  }
  function endBatch(){
    try{flushWaiting();}
    finally{pairUploads?.clear();busy=false;}
  }
  function refreshPair(t,d,a,hint,roughness,initial,previous=a.conditioned,changed=initial?RGBA:0){
    const x=a.filterShape,normal=records.get(hint.normalTexture),y=normal?.resource.filterShape;
    // Prefer the GPU for large single-map edits.
    const normals=y&&(pairUploads.get(y)??(y.filterSingle?y.normals:null));
    // A redundant normal upload does not turn a large single-map edit
    // into a two-map change. Keep the resident filter even across a
    // callback that temporarily required ordinary mips.
    const freshPair=!!(roughness&&normals&&!(x.gpuFiltered&&y.normalVersion!==undefined));
    // A level-zero write leaves the old mips intact. A callback flush
    // clears both the active pairing and any pending channel mask.
    const retained=!freshPair&&(previous?.separateVariance||!(changed&GREEN))?previous:null;
    const next=residentPair(t,a,hint,normal,freshPair,a.conditioned??retained);
    if(!initial&&(a.conditioned??null)===next)return;
    let gpuFiltered=true;
    if(next&&next===retained){
      // The normal is unchanged. Keep its variance and every untouched
      // channel at the original footprint, including folded green.
      downsample(a,d,false,null,next.separateVariance?changed&RGB:changed);
    }else if(canReplay(x,y,previous,next)){
      // On reactivation restore the original footprints, then replace only
      // the edited components from GPU level zero. The CPU levels stay
      // unchanged, so every replay must apply the same cumulative mask.
      writeMips(a,x.tail.levels);
      gpuFiltered=x.tail.changed!==0;
      if(gpuFiltered)downsample(a,d,false,needsFold(x.tail)?next:null,x.tail.changed);
    }else if(next?.fromBase){
      gpuFiltered=false;
      const {width,height,sampler}=x;
      const acceptedNormals=normals??y.normals;
      const mips=foldToksvigNormalVarianceMips(
        {width,height,channels:y.packedRG?2:4,data:acceptedNormals},{width,height,data:roughness??x.roughness},
        {wrapX:sampler.addressModeU,wrapY:sampler.addressModeV,directional:true,separateVariance:next.separateVariance});
      writeMips(a,mips);
      // A single even 2x2 reduction already has the full footprint on
      // the GPU. Longer or uneven chains can lose both Kaiser weights
      // and directional moments when only one map is uploaded again.
      const added=(x.roughness?0:mips[0].data.byteLength)+(y.normals?0:acceptedNormals.byteLength);
      if(Math.max(width,height)>2&&makeRoom(added)){
        snapshotBytes+=added;
        x.roughness??=mips[0].data;
        y.normals=acceptedNormals;
        // A material can temporarily disable this pairing. Replaying
        // large, unchanged maps through the resident GPU estimate would
        // lose directional moments and the original Kaiser footprint.
        if(!x.filterSingle){
          if(x.tail)releaseTail(x);
          const bytes=a.bytes-x.roughness.byteLength;
          if(makeRoom(bytes)){
            mips[0].data=x.roughness;
            const dependents=y.dependents??=new Set();
            retainTail(x,{bytes,dependents,separateVariance:next.separateVariance,levels:mips,changed:0});
          }
        }
      }
    }else{
      // Refresh the variance channel and restore the authored value of
      // the old one if variance moved. Neither step depends on red or blue.
      let writeMask=RGBA;
      if(next&&previous?.kind===next.kind){
        writeMask=changed|(previous.separateVariance?ALPHA:GREEN)|(next.separateVariance?ALPHA:GREEN);
      }
      downsample(a,d,false,next,writeMask);
    }
    a.conditioned=next;
    if(next){
      if(!x.filterSingle)x.gpuFiltered=gpuFiltered;
      stats.conditionedUploads++;
    }
  }
  // Uniform order can put roughness first, and a later normal-only upload
  // can change its mips. Resolve against resident versions after the whole
  // batch without moving callbacks or reading newer public image contents.
  function finishPairs(list){
    if(!pairUploads)return;
    for(const {t,d} of list){
      const hint=conditioningHints.get(t);
      if(hint?.kind!=='toksvig-roughness')continue;
      const a=records.get(t)?.resource;
      if(!a?.filterShape||a.filterShape.packedRG)continue;
      const x=a.filterShape;
      const pending=waiting.get(t);
      const needsLevels=waiting.delete(t)&&!a.conditioned;
      // Only the upload that owns this exact base can reuse the live
      // channels. Aliases may have replaced it earlier in the batch.
      const live=needsLevels&&pending.shape===x?pending:null;
      refreshPair(t,d,a,hint,pairUploads.get(x)??(x.filterSingle?x.roughness:null),needsLevels,
        live?.old,live?.changed);
    }
  }
  // A new use can invalidate a previous filter without a texture upload.
  // Regenerate from GPU level zero, which may differ from the public array.
  function checkConditionedMips(t,d,a){
    const old=a.conditioned,hint=conditioningHints.get(t);
    if(a.filterShape?.mipped&&!a.filterShape.packedRG&&hint?.kind==='alpha-cutout'){
      if(old===GPU_CUTOUT){
        if(a.filterShape.maskChain?.alphaTest!==hint.alphaTest)return;
      }else if(old?.kind===hint.kind&&old.alphaTest===hint.alphaTest)return;
      // A cutoff change can use only pixels the owner already accepted.
      applyCutout(a,d,hint.alphaTest,a.filterShape.mask);
      return;
    }
    if(!old)return;
    if(a.filterShape&&old.kind==='toksvig-roughness'&&hint?.kind===old.kind)return; // finishPairs
    downsample(a,d);a.conditioned=null;
  }
  // Work from exactly the full, tightly packed bytes just handed to the
  // queue. In particular a partial update clears its public ranges before
  // downsampling, so the absence of ranges there cannot prove a full upload.
  function applyCutout(a,d,alphaTest,data,old,previous){
    const {width,height,sampler}=d;
    const shape=a.filterShape;
    const cached=previous?.maskChain??shape.maskChain;
    const unchanged=old?.kind==='alpha-cutout'&&old.alphaTest===alphaTest;
    if(cached&&cached.alphaTest===alphaTest&&(!previous||data&&samePixels(cached.levels[0].data,data))){
      // A large typed mask can return to its original cutoff after a
      // fade. Restore its exact chain without filtering on every frame.
      if(!shape.maskChain){shape.maskChain=cached;snapshotBytes+=a.bytes;}
      if(!unchanged){writeMips(a,cached.levels);stats.conditionedUploads++;}
    }else if(data&&unchanged&&samePixels(previous?.mask,data)){
      shape.mask=previous.mask;
    }else if(data?.byteLength===width*height*4){
      const levels=generateCoveragePreservingAlphaMips({width,height,data},{
        wrapX:sampler.addressModeU,wrapY:sampler.addressModeV,alphaTest,shaderCutoff:true,
        bilinear:sampler.minFilter==='linear',isSrgb:d.viewFormat==='rgba8unorm-srgb'});
      if(width*height<=MASK_PIXELS)shape.mask=levels[0].data;
      else if(makeRoom(a.bytes)){
        // Eligible masks are tightly packed RGBA8 with a complete chain.
        shape.maskChain={alphaTest,levels};
        snapshotBytes+=a.bytes;
      }
      writeMips(a,levels);
      stats.conditionedUploads++;
    }else{
      downsample(a,d,false,GPU_CUTOUT);
      a.conditioned=GPU_CUTOUT;
      stats.conditionedUploads++;
      return;
    }
    // A caller can edit the same hint object between frames.
    a.conditioned={kind:'alpha-cutout',alphaTest};
  }
  function writeMips(a,levels){
    for(let level=1;level<levels.length;level++){
      const mip=levels[level];
      native(()=>device.queue.writeTexture({texture:a.texture,mipLevel:level},mip.data,
        {bytesPerRow:mip.width*4},[mip.width,mip.height,1]));
      stats.writeCalls++;
    }
  }
  function uploadElement(texture,d,element){
    const queue=device.queue;
    if(typeof queue.copyElementImageToTexture!=='function')return;
    if(!element)fail('SOURCE','Element uploads require the current canvas paint record');
    if(!element.requested){element.requested=true;element.canvas.requestPaint();return;}
    const {width,height,format}=d;
    if(d.flipY&&textureBytes+width*height*d.channels*d.bpc>maxTextureBytes)fail('LIMIT','Element flip exceeds texture budget');
    const target=d.flipY?native(()=>device.createTexture({label:label+'/element',size:[width,height],format,usage:2|4|16})):texture;
    if(d.flipY)stats.allocations++;
    try{
      if(element.seed)native(()=>{
        const encoder=device.createCommandEncoder({label:label+'/element-seed'});
        encoder.copyTextureToTexture({texture:element.seed},{texture:target},[width,height,1]);
        queue.submit([encoder.finish()]);
      });
      native(()=>queue.copyElementImageToTexture.length===2
        ?queue.copyElementImageToTexture({source:element.image},{destination:{texture:target},width,height})
        :queue.copyElementImageToTexture(element.image,width,height,{texture:target}));
      stats.externalCopies++;stats.uploads++;
      if(!d.flipY)return;
      const pipeline=mipPipeline(format,false,ELEMENT_FLIP,RGBA);
      native(()=>{
        const encoder=device.createCommandEncoder({label:label+'/element-flip'});
        const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:target.createView()}]});
        const pass=encoder.beginRenderPass({colorAttachments:[{view:texture.createView({mipLevelCount:1}),loadOp:'clear',storeOp:'store'}]});
        pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.draw(3);pass.end();
        queue.submit([encoder.finish()]);
      });
    }finally{if(d.flipY)target.destroy();}
  }
  function webglVideoSource(image,a,d){
    // Direct WebGPU video copies and WebGL texImage2D can round YUV to RGB
    // differently. Use the browser's 2D conversion at the decoded extent,
    // without a CPU readback. Replace the entire preceding frame, alpha too.
    if(typeof OffscreenCanvas!=='function'||image.videoWidth!==d.width||image.videoHeight!==d.height)return image;
    const context=a.videoContext??=new OffscreenCanvas(d.width,d.height).getContext('2d');
    if(!context||context.isContextLost?.())return image;
    context.globalCompositeOperation='copy';
    context.drawImage(image,0,0);
    return context.canvas;
  }
  function upload(t,r,d,element){
    const captured=queuedDataMap?.(t),input=captured?.view??t;
    if(d.externalTexture){r.version=t.version;r.resource.sourceVersion=t.source.version;return;}
    if((!d.video||d.nativeMedia)&&input.version===0){r.version=0;return;}
    if(d.video&&!d.nativeMedia){
      if(!d.videoReady)return;
      // The pinned hook is a no-op with requestVideoFrameCallback. On older
      // hosts it requests one upload per consuming update, after set admission.
      // Never subscribe, seek, play, pause or dispose the application's video.
      t.update();
    }
    const a=r.resource;
    if((a.conditioned||a.filterShape)&&(r.version===input.version||a.sourceVersion===input.source.version))checkConditionedMips(t,d,a);
    if(r.version===input.version)return;
    // Target clones receive independent zero-initialized storage. Like the
    // source Textures.updateTexture target branch, allocation never uploads an
    // image, generates mips, or invokes the ordinary upload callback.
    if(d.nativeAllocation==='target'){r.version=t.version;return;}
    // WebGLTextures tests Source.version across sampler keys. Keep the
    // actual uploaded version on each image for its own visible pixels.
    const variants=d.webglKey && sources.get(d.source);
    const lifetime=variants && !captured && (r.lifetime || webglInfo && watchMap?.(t));
    lifetime?.projectImage?.(d.source,d.webglKey,input.version,input.source.version);
    if((variants && a.sourceVersion!==-1?variants.sourceVersion:a.sourceVersion)!==input.source.version){
      let mask=null,roughness=null,matchedBase=false,changed=RGBA;
      const previousTail=a.filterShape?.tail;
      const previous=replaceShape(a,filterShape(input,d)),old=a.conditioned;
      a.conditioned=null;
      const candidate=a.filterShape&&conditioningHints.get(t);
      const colorMips=a.filterShape?.mipped&&!a.filterShape.packedRG;
      const hint=colorMips||candidate?.kind==='normal'?candidate:null;
      // A conflict or a temporary material edit can suppress both hints.
      // Keep matching private pixels, but publish ordinary mips in that case.
      const inactive=!hint&&a.filterShape&&previous;
      const inspectAlpha=colorMips&&a.filterShape.linear&&
        (hint?.separateVariance||roughnessSources?.has(d.source));
      // Keep accepted color pixels for a later alpha test, including shared
      // sources. Only an active cutout can justify a canvas readback.
      const keepMask=colorMips&&d.width*d.height<=MASK_PIXELS&&
        (hint?.kind==='alpha-cutout'||cutoutSources?.has(d.source)&&
          (d.data||instance(d.uploads[0].image,'ImageData')||cutoutSources.get?.(d.source)!==false));
      if(d.nativeAllocation==='unready'){ /* Keep allocated or GPU-seeded pixels until a ready requested version. */ }
      else if(d.nativeAllocation==='html')uploadElement(a.texture,d,element);
      else if(d.data){
        if(d.blockUploads){
          for(const u of d.uploads){
            const data=new Uint8Array(u.image.data.buffer,u.image.data.byteOffset,u.image.data.byteLength);
            const write=(layer,data,depth)=>{
              native(()=>device.queue.writeTexture({texture:a.texture,mipLevel:u.level,origin:[0,0,layer]},data,
                {bytesPerRow:u.bytesPerRow,rowsPerImage:u.rowsPerImage},[u.copyWidth,u.copyHeight,depth]));stats.writeCalls++;
            };
            if(d.layerUpdates?.length)for(const layer of d.layerUpdates)
              write(layer,data.subarray(layer*u.sliceBytes,(layer+1)*u.sliceBytes),1);
            else write(u.layer,data,u.depth);
          }
          if(d.layerUpdates?.length)t.clearLayerUpdates();
        }else if(d.layered){
          const row=d.width*d.channels*d.bpc,pitch=Math.ceil(row/d.alignment)*d.alignment;
          const src=new Uint8Array(t.image.data.buffer,t.image.data.byteOffset,t.image.data.byteLength);
          if(d.flipY){
            // Source flips selected array layers independently. Reuse one
            // private slice, preserve selection order and leave CPU data alone.
            const data=new Uint8Array(row*d.height),slice=pitch*d.height;
            const selected=d.layerUpdates?.length?d.layerUpdates:null;
            for(let index=0;index<(selected?.length??d.layers);index++){
              const layer=selected?selected[index]:index;
              for(let y=0;y<d.height;y++)data.set(src.subarray(layer*slice+(d.height-1-y)*pitch,layer*slice+(d.height-1-y)*pitch+row),y*row);
              native(()=>device.queue.writeTexture({texture:a.texture,origin:[0,0,layer]},data,
                {bytesPerRow:row,rowsPerImage:d.height},[d.width,d.height,1]));stats.writeCalls++;
            }
            if(selected)t.clearLayerUpdates();
          }else if(d.layerUpdates?.length){
            const slice=pitch*d.height;
            for(const layer of d.layerUpdates){
              native(()=>device.queue.writeTexture({texture:a.texture,origin:[0,0,layer]},
                src.subarray(layer*slice,(layer+1)*slice),{bytesPerRow:pitch,rowsPerImage:d.height},[d.width,d.height,1]));stats.writeCalls++;
            }
            t.clearLayerUpdates();
          }else{
            native(()=>device.queue.writeTexture({texture:a.texture},src,{bytesPerRow:pitch,rowsPerImage:d.height},[d.width,d.height,d.layers]));stats.writeCalls++;
          }
        }else if(!d.nativeUpload&&input.updateRanges.length){
          // r186's ranges count RGBA components for every scalar type. GL's
          // row/skip pixel state addresses the padded source in bytes. flipY
          // acts inside each one-row rectangle, so both y offsets stay put. An
          // intrinsic byte view also avoids invoking application subarray or
          // species hooks that the pinned GL upload never calls.
          const rowBytes=d.width*4*d.bpc,pitch=Math.ceil(rowBytes/d.alignment)*d.alignment;
          for(const range of webglRanges(input,d.width)){
            const pixel=Math.floor(range.start/4),x=pixel%d.width,y=Math.floor(pixel/d.width),width=Math.ceil(range.count/4);
            if(width){const source=input.image.data,offset=y*pitch+x*4*d.bpc;
              const src=new Uint8Array(source.buffer,source.byteOffset+offset,source.byteLength-offset);
              const data=d.premultiplyAlpha?premultiplyRGBA8(src,width*4,pitch,1,false):src;
              native(()=>device.queue.writeTexture({texture:a.texture,origin:[x,y,0]},data,{bytesPerRow:pitch},[width,1,1]));}
            if(width)stats.writeCalls++;
          }
          if(!captured)t.clearUpdateRanges();
          else if(!captured.publication.rangesCleared){
            // A later render may already have added or replaced a request.
            // Only acknowledge the unchanged rows actually uploaded here.
            const {rows,writes}=captured.publication,done=new Set(writes);
            let keep=0;
            for(const entry of t.updateRanges){
              const row=done.has(entry)&&rows.get(entry);
              if(!row||row.start!==entry.start||row.count!==entry.count)t.updateRanges[keep++]=entry;
            }
            t.updateRanges.length=keep;
          }
        }else for(const {level,layer,image} of d.uploads){
          // Rows in bytes: GL UNPACK_ALIGNMENT pads each source row to the alignment.
          const row=image.width*d.channels*d.bpc,pitch=Math.ceil(row/d.alignment)*d.alignment;
          const src=new Uint8Array(image.data.buffer,image.data.byteOffset,image.data.byteLength);
          let data=src;
          // r186's typed-data helper flips the base after every authored mip
          // upload, for 2D and cube data. Higher mip rows remain unchanged.
          const flipY=(d.nativeData||nativeCube&&d.cube)&&d.manual?d.flipY&&level===0&&d.levels%2===1:d.flipY;
          // Only tightly packed, visible texels belong to a snapshot.
          const conditionPixels=inspectAlpha||keepMask||inactive?.roughness||inactive?.normals||
            inactive?.maskChain||inactive?.mask||hint&&(hint.kind!=='normal'||previous?.normals||pairUploads.has(t));
          if(d.premultiplyAlpha)data=premultiplyRGBA8(src,row,pitch,image.height,flipY);
          else if(flipY||conditionPixels&&pitch!==row){
            data=new Uint8Array(row*image.height);
            for(let y=0;y<image.height;y++){
              const offset=(flipY?image.height-1-y:y)*pitch;
              data.set(src.subarray(offset,offset+row),y*row);
            }
          }
          const size=[image.width,image.height,1];
          native(()=>device.queue.writeTexture({texture:a.texture,mipLevel:level,...(d.cube?{origin:[0,0,layer]}:{})},data,{bytesPerRow:data===src?pitch:row},size));stats.writeCalls++;
          if(!conditionPixels||level!==0)continue;
          if(data.byteLength>row*d.height)data=data.subarray(0,row*d.height);
          if(inactive?.maskChain&&samePixels(inactive.maskChain.levels[0].data,data)){
            a.filterShape.maskChain=inactive.maskChain;
            snapshotBytes+=a.bytes;
            matchedBase=true;
          }else if(samePixels(inactive?.mask,data)){
            a.filterShape.mask=inactive.mask;
            matchedBase=true;
          }else if(keepMask&&!hint&&!opaqueAlpha(data,d.width,d.height))a.filterShape.mask=data.slice();
          if(hint?.kind==='alpha-cutout')mask=data;
          else if(a.filterShape.linear&&data.byteLength===row*d.height){
            if(hint?.kind==='toksvig-roughness'||inactive?.roughness){
              roughness=data;
              if(previous?.roughness){
                a.filterShape.roughness=previous.roughness;
                const active=hint?.kind==='toksvig-roughness'&&old?.kind===hint.kind;
                changed=refreshBase(previous.roughness,data,active||previousTail?RGBA:0);
                matchedBase=changed===0;
                if(!a.filterShape.filterSingle)a.filterShape.gpuFiltered=!matchedBase||previous.gpuFiltered;
                if(previousTail){
                  // Independent variance depends only on the normal. The
                  // opaque-base check still controls whether it may be used.
                  previousTail.changed|=previousTail.separateVariance?changed&RGB:changed;
                  if(previousTail.changed!==RGBA)retainTail(a.filterShape,previousTail);
                }
              }
            }
            if(inactive?.normals||hint?.kind==='normal'&&(previous?.normals||pairUploads.has(t))){
              // Key by this exact upload, so aliases, partial writes and
              // native copies cannot revive bytes from a prior residency.
              if(previous?.normals){
                a.filterShape.normals=previous.normals;
                const normalChanges=refreshBase(previous.normals,data,a.filterShape.packedRG?0:RGB);
                matchedBase=normalChanges===0;
                // Alpha is published on the normal texture but neither the
                // CPU nor GPU variance calculation reads it.
                if(!(normalChanges&RGB)){
                  a.filterShape.normalVersion=previous.normalVersion??a.sourceVersion;
                  a.filterShape.dependents=previous.dependents;
                }
              }
              if(hint&&pairUploads.has(t))pairUploads.set(a.filterShape,a.filterShape.normals??data.slice());
            }
          }
          if(inspectAlpha){
            const known=!(changed&ALPHA)&&previous?.opaque!==undefined;
            a.filterShape.opaque=known?previous.opaque:opaqueAlpha(data,d.width,d.height);
          }
        }
      }else if(!d.video||d.videoReady)for(const {image,level,layer,decodedBitmap} of d.uploads){
        if(imageSnapshots?.get(image)===null)fail('NOT_READY','A resident image extent cannot supply a new upload');
        // A live DOM source can synchronously refuse a copy. The next source
        // remains usable. GPU scope failures stay terminal.
        const liveSource=d.nativeMedia&&instance(image,'HTMLVideoElement')||d.nativeUpload&&
          (instance(image,'HTMLImageElement')||instance(image,'HTMLCanvasElement')||instance(image,'OffscreenCanvas'));
        const source=webglVersioning&&d.video&&!d.nativeMedia?webglVideoSource(image,a,d):image;
        const copy=liveSource?checked:native;
        copy(()=>{
          try {
            device.queue.copyExternalImageToTexture({source,flipY:!decodedBitmap&&d.flipY},
              {texture:a.texture,colorSpace:'srgb',premultipliedAlpha:!decodedBitmap&&d.premultiplyAlpha,mipLevel:level,
                ...(d.cube?{origin:[0,0,layer]}:{})},
              [Math.max(1,d.width>>level),Math.max(1,d.height>>level)]);
            stats.externalCopies++;
          } catch(error) {
            // A rejected rectangle leaves the preceding GPU image intact.
            if(!d.smallerFrame||error?.name!=='OperationError')throw error;
          }
        });
      }
      if(!d.data&&(inspectAlpha||keepMask)){
        const image=d.uploads[0].image;
        const data=!keepMask&&instance(image,'ImageData')?image.data:maskBytes(image,a.filterShape);
        if(inspectAlpha)a.filterShape.opaque=opaqueAlpha(data,d.width,d.height);
        if(data&&keepMask){
          if(hint?.kind==='alpha-cutout')mask=data;
          else if(!opaqueAlpha(data,d.width,d.height))a.filterShape.mask=new Uint8Array(data);
        }
      }
      if(a.filterShape&&!a.filterShape.dependents)releaseDependents(previous);
      if(hint?.kind==='alpha-cutout'){
        applyCutout(a,d,hint.alphaTest,mask,old,previous);
      }else if(hint?.kind==='toksvig-roughness'){
        // Keep an identical chain until we can check the actual normal,
        // UVs and storage mode. A callback flush replaces it with ordinary
        // levels and clears the old pairing before it becomes observable.
        const reuse=old?.kind===hint.kind&&matchedBase;
        const ordinary=!old&&matchedBase;
        if(reuse)a.conditioned=old;
        if(a.filterShape.linear&&
            conditioningHints.get(hint.normalTexture)?.kind==='normal'&&
            records.get(hint.normalTexture)?.version!==(queuedDataMap?.(hint.normalTexture)?.view??hint.normalTexture).version){
          if(roughness&&hint.normalTexture.isDataTexture)pairUploads.set(a.filterShape,a.filterShape.roughness??roughness.slice());
          // If ordinary levels already match, callbacks can use them
          // directly. finishPairs still checks the pairing after upload.
          if(!ordinary)waiting.set(t,{a,d,shape:a.filterShape,old,changed});
        }else refreshPair(t,d,a,hint,roughness,!reuse&&!ordinary,old,changed);
      }else if(old||!matchedBase){
        // A changed base or a former conditioned role needs a fresh chain.
        // Paused video already has all levels, zeroed or copied from its prior image.
        if(!d.nativeMedia||(d.videoReady&&!d.nativeAllocation))downsample(a,d);
      }
      if(!d.nativeAllocation)stats.uploads++;a.sourceVersion=input.source.version;
      if(variants)variants.sourceVersion=a.sourceVersion;
      // WebGLTextures.uploadTexture: authored 2D mips turn generation off.
      if(d.manual&&!d.cube&&!d.native2D)t.generateMipmaps=false;
      // Upstream acknowledges the source BEFORE onUpdate, and the texture AFTER.
      // A callback exception is not a driver error and is not replayed on retry.
      if(input.onUpdate){flushWaiting();t.onUpdate(t);}
    }
    r.version=input.version;
    if(lifetime?.projectImage)lifetime.imageVersion=r.version;
  }
  // initialize:true reserves ready storage for a version-zero source without
  // uploading its CPU bytes or mutating source versions. Built-in BatchedMesh
  // requests its first indirect upload inside onBeforeRender, after preparation.
  function prepare(input,{initialize=false,copyFrom=null,copyOnly=false,element=null,writtenLayers=null}={}){
    if(typeof initialize!=='boolean')fail('OPTIONS','initialize must be boolean');
    const list=plans(input,{initialize});if(busy)fail('REENTRANT','Cannot prepare during a texture operation');busy=true;
    try{
      // Immutable sampled versions normally start from their captured CPU
      // pixels. A copied destination instead preserves its preceding GPU
      // content when detaching a shared allocation or applying a partial host
      // update. Already uploaded scene layers are excluded from a late seed.
      let seed=null;
      if(copyFrom!==null){
        if(list.length!==1)fail('OPTIONS','A GPU seed requires exactly one sampled destination');
        seed=check(copyFrom);
        const d=list[0].d,s=seed.d;
        if(d.externalTexture||s.externalTexture)
          fail('COPY','Borrowed external texture residency currently supports sampling only');
        if(!['2d','2d-array','3d','cube'].includes(d.viewDimension)||d.viewDimension!==s.viewDimension||
          d.levels!==s.levels||d.layers!==s.layers||d.width!==s.width||d.height!==s.height||d.format!==s.format)
          fail('COPY','Sampled GPU seeds require matching complete mip and layer storage');
        if(d.source===s.source&&d.key===s.key)fail('COPY','A sampled GPU seed requires independent storage');
      }else if(copyOnly)fail('OPTIONS','A copy-only initialization requires a GPU seed');
      if(writtenLayers&&(!copyOnly||!seed.d.array||!(writtenLayers instanceof Set)))
        fail('OPTIONS','Preserving uploaded layers requires a seeded array copy');
      validatePlans(list,!copyOnly);
      for(const {t,d} of list){
        let r=match(t,d),created=false;
        if(!r){
          let resource=sources.get(d.source)?.get(d.key);
          if(!resource){
            const texture=d.externalTexture??native(()=>device.createTexture({label,size:[d.width,d.height,d.layers],format:d.format,
              ...(d.layered?{dimension:d.volume?'3d':'2d'}:{}),
              // COPY_SRC lets captured sampled inputs feed native texture copies.
              // The allocation, upload versions and disposal owner stay shared.
              viewFormats:d.format===d.viewFormat?[]:[d.viewFormat],mipLevelCount:d.levels,usage:d.integral||d.blockUploads||d.renderable===false?1|2|4:1|2|4|16}));
            resource={texture,source:d.source,key:d.key,bytes:d.bytes,external:!!d.externalTexture,sourceVersion:-1,refs:0};
            // Own immediately so a subsequent native view/sampler failure retires it.
            let keys=sources.get(d.source);if(!keys)sources.set(d.source,keys=new Map());keys.set(d.key,resource);textureBytes+=d.bytes;
            try{
              resource.view=native(()=>texture.createView({format:d.viewFormat,...(d.swizzle?{swizzle:d.swizzle}:{}),
                ...(d.cube||d.layered?{dimension:d.viewDimension}:{})}));
              // Integer cubemaps are read through typed textureLoad after cube
              // projection. This is another view of the same six owned layers,
              // with the same upload history and disposal, not a copied image.
              if(d.cube&&d.integral)resource.cubeArrayView=native(()=>texture.createView({format:d.viewFormat,dimension:'2d-array',baseArrayLayer:0,arrayLayerCount:6}));
              resource.sampler=samplerFor(d.sampler);
            }
            catch(e){if(!d.externalTexture)texture.destroy();keys.delete(d.key);textureBytes=Math.max(0,textureBytes-d.bytes);throw e;}
            if(!d.externalTexture)stats.allocations++;
            // Ordinary images follow the public bind and dispose epoch,
            // which can precede this physical allocation by several draws.
            if(webglInfo && !d.externalTexture && !(watchMap && d.webglKey)){
              resource.memoryMap=webglInfo.memoryMap;
              webglInfo.memory.textures++;
            }
            created=true;
          }
          resource.refs++;drop(t);
          r={resource,version:-1};
          // A deferred draw can install this residency after the public
          // texture has already been disposed and reused for another frame.
          r.lifetime=queuedDataMap?.(t)?.publication.lifetime;
          if(watchMap && !r.lifetime && (webglInfo && (d.cube||t.isF3DMorphTexture) && d.webglKey ||
             d.viewDimension==='2d' && !d.video && !d.externalTexture && !d.manual &&
             !d.blockUploads && !d.nativeAllocation && d.channels===4))r.lifetime=watchMap(t);
          if(!r.lifetime?.ref)r.texture=t;
          r.listener=listener(r);
          records.set(t,r);residents.add(r);
          if(r.lifetime)r.lifetime.releases.add(r.listener);
          else t.addEventListener('dispose',r.listener);
          if(webglVersioning)for(const [registry,key] of [[webglResidencies,t],[webglSourceResidencies,resource.source]]){
            let owners=registry.get(device);if(!owners)registry.set(device,owners=new WeakMap());owners.set(key,(owners.get(key)??0)+1);
          }
        }
        // When flipping a partial element paint, preserve the untouched
        // texels in the copy destination before flipping the whole image.
        if(seed&&created&&!copyOnly&&d.nativeAllocation==='html'&&d.flipY){
          element={...element,seed:seed.r.resource.texture};
        }else if(seed&&(created||writtenLayers)){
          const encoder=native(()=>device.createCommandEncoder({label:label+'/preserve-copy'}));
          for(let level=0;level<d.levels;level++){
            const depth=d.volume?Math.max(1,d.layers>>level):d.layers;
            // Reserved array mips have no CPU upload above level zero.
            const skip=level&&d.reservedMips?null:writtenLayers;
            let start=0;
            for(let end=skip?0:depth;end<=depth;end++){
              if(end<depth&&!skip.has(end))continue;
              if(end>start)native(()=>encoder.copyTextureToTexture(
                {texture:seed.r.resource.texture,mipLevel:level,origin:[0,0,start]},
                {texture:r.resource.texture,mipLevel:level,origin:[0,0,start]},
                [Math.ceil(Math.max(1,d.width>>level)/(d.blockWidth??1))*(d.blockWidth??1),
                  Math.ceil(Math.max(1,d.height>>level)/(d.blockHeight??1))*(d.blockHeight??1),end-start]));
              start=end+1;
            }
          }
          native(()=>device.queue.submit([encoder.finish()]));
          if(copyOnly){r.resource.sourceVersion=t.source.version;r.version=t.version;}
        }
        remember(r,d);
        if(!copyOnly)upload(t,r,d,element);
      }
      if(!copyOnly)finishPairs(list);
      return api;
    }finally{endBatch();}
  }
  function check(t){live();const d=inspect(t,{initialize:records.has(t)}),r=match(t,d);if(!r)fail('PREPARE','Prepare the current texture storage and sampler before drawing');return {r,d};}
  // r186's WGSLNodeBuilder emits textureLoad and a specific wrap function
  // for Nearest/Nearest. That choice belongs to the render object, even
  // when a new image or Texture takes over the same material slot.
  const nearestLoad=t=>t.minFilter===T.NearestFilter&&t.magFilter===T.NearestFilter;
  function mapProgram(object,source,state=source,lifetime,create=false){
    let group=programs?.get(source);
    if(!group&&!create)return;
    lifetime??=watchMap?.(source);
    if(!group||group.revision!==state.version||group.lifetime!==lifetime){
      group={revision:state.version,lifetime,objects:new WeakMap(),latest:{key:'',fields:Object.create(null)},next:1};
      programs.set(source,group);
    }
    const owner=object??source;
    let program=group.objects.get(owner);
    if(program)return program;
    // Meshes first drawn with the same controls can still share a single
    // material description and geometry binding. Split only on divergence.
    program=group.latest;
    for(const name in program.fields){
      const field=program.fields[name],t=Object.getOwnPropertyDescriptor(state,name)?.value,input=queuedDataMap?.(t)?.view??t;
      if(!input||field.load!==nearestLoad(input)||field.wrapS!==input.wrapS||field.wrapT!==input.wrapT||
          field.magFilter!==input.magFilter||field.minFilter!==input.minFilter||field.anisotropy!==input.anisotropy){
        program=group.latest={key:'|sampler'+group.next++,fields:Object.create(null)};
        break;
      }
    }
    group.objects.set(owner,program);
    return program;
  }
  function binding(t,slot){
    const {r,d}=check(t),a=r.resource;
    let sampler=a.sampler,samplerDescriptor;
    if(d.fixedMap&&slot&&d.sampleType==='float'){
      const {object,material,state,lifetime,field}=slot,input=queuedDataMap?.(t)?.view??t;
      const {fields}=mapProgram(object,material,state,lifetime,true);
      let selected=fields[field];
      // A compiled sampler follows Sampler.update through texture swaps,
      // disposal and version changes. A compiled load stays a load.
      if(!selected||!selected.load&&(selected.version!==input.version||selected.residency!==r.identity)){
        const descriptor=Object.freeze(describe.mapSampler(input,d.levels));
        const {minFilter,magFilter,wrapS,wrapT,anisotropy}=input;
        const load=!selected&&nearestLoad(input);
        selected=fields[field]={load,texture:t.id,version:input.version,residency:load?null:(r.identity??={}),
          minFilter,magFilter,wrapS,wrapT,anisotropy,descriptor,sampler:samplerFor(descriptor)};
      }
      sampler=selected.sampler;samplerDescriptor=selected.descriptor;
    }
    const result={view:a.view,sampler,samplerDescriptor:samplerDescriptor??Object.freeze({...d.sampler}),version:r.version,sourceVersion:a.sourceVersion,
      ...(a.cubeArrayView?{cubeArrayView:a.cubeArrayView}:{}),
      ...(d.layered?{viewDimension:d.viewDimension}:{}),sampleType:d?.sampleType??'float',filtering:(d?.sampleType??'float')==='float'};
    // Bindings precede the frame's upload batch. Read the actual residency
    // after normal-only updates and alias invalidation. Only paired maps
    // need this accessor, shared across all bindings for the same residency.
    if(pairUploads&&conditioningHints.get(t)?.kind==='toksvig-roughness'){
      Object.defineProperty(result,'roughnessMode',a.modeDescriptor??={
        get(){return a.conditioned?.kind==='toksvig-roughness'?(a.conditioned.separateVariance?2:1):0;},
      });
    }
    return Object.freeze(result);
  }
  function update(input){
    const list=plans(input);if(busy)fail('REENTRANT','Cannot update during a texture operation');
    busy=true;
    try{
      for(const {t,d} of list){
        if(!match(t,d))fail('PREPARE','Texture structure changed; call prepare');
        planPair(t,d);
      }
      for(const {t,d} of list){const r=match(t,d);remember(r,d);upload(t,r,d);}
      finishPairs(list);
      return api;
    }
    finally{endBatch();}
  }
  const api=Object.freeze({prepare,update,binding,inspect,conditioningSource,
    // WebGPUTextureUtils creates real default textures on first use, never
    // during layout inspection. Even a byte cube is keyed by requested format.
    // Keep private image/acknowledgement data on the captured descriptor.
    bindDefault(t,shape,privateDestination){
      live();
      const key=(shape.cube?'cube:':'2d:')+(shape.requestedFormat??shape.viewFormat);
      let texture=defaults.get(key);
      if(!texture){
        texture=shape.cube?new T.CubeTexture():new T.Texture();
        texture.minFilter=texture.magFilter=T.NearestFilter;
        defaults.set(key,texture);
      }
      if(!privateDestination)defaultSources.set(t,texture.source);
    },
    // The sampled-input owner has retired the previous private descriptor.
    // Move only its exclusive storage. The next prepare must still upload
    // the new image and acknowledge the new descriptor's own callback.
    reuseDataTexture(previous,next){
      const r=records.get(previous),a=r?.resource;
      if(!a||busy||!nativeMedia||webglVersioning||watchMap||queuedDataMap||visualConditioning||a.refs!==1||a.external||
         records.has(next)||Object.getPrototypeOf(previous)!==T.DataTexture?.prototype||
         Object.getPrototypeOf(next)!==T.DataTexture?.prototype||
         previous.removeEventListener!==T.Texture.prototype.removeEventListener||
         next.addEventListener!==T.Texture.prototype.addEventListener)return;
      const d=inspect(next);
      if(!d.native2DData||d.nativeAllocation||d.manual||d.levels!==1||d.key!==a.key||sources.has(d.source))return;
      const old=sources.get(a.source);
      previous.removeEventListener('dispose',r.listener);records.delete(previous);
      old.delete(a.key);if(!old.size)sources.delete(a.source);
      a.source=d.source;a.sourceVersion=-1;sources.set(a.source,new Map([[a.key,a]]));
      r.texture=next;r.version=-1;records.set(next,r);next.addEventListener('dispose',r.listener);
    },
    mapVariant(object,source,state,lifetime){return mapProgram(object,source,state,lifetime)?.key??'';},
    // Off-camera panels can reuse an earlier program. Looking one up
    // must never create a binding or advance its disposal history.
    mapSamplers(object,material,state,lifetime){
      const group=programs?.get(material);
      if(group&&group.revision===state.version&&(lifetime?group.lifetime===lifetime:!group.lifetime?.retired))
        return group.objects.get(object)?.fields;
    },
    // Watched textures survive a scene switch. A disposal after queue
    // admission keeps accepted reads alive but starts a new upload lifetime.
    publishedMapSource(t){
      const r=records.get(t);
      if(!disposed&&!terminal&&r?.lifetime&&!r.lifetime.retired&&r.version>0&&
          r.version===t.version&&r.description&&(webglVersioning||r.description.fixedMap))
        return r.resource.source;
    },
    sampler(descriptor){live();return samplerFor(descriptor);},
    validatePreparation(input){validatePlans(plans(input));},
    // Borrowed native storage, for consumers such as the background renderer.
    // The pool remains its sole owner; callers must not destroy this texture.
    nativeTexture(t){return check(t).r.resource.texture;},
    // The caller has already prepared both copy endpoints. Keep the submitted
    // write in this owner's native validation and completion history.
    writeTexture(t,run,{validation=null,generateMipmaps=false}={}){
      live();if(busy)fail('REENTRANT','Cannot write during a texture operation');
      if(typeof run!=='function')fail('OPTIONS','Expected a synchronous native texture write');
      const {r,d}=check(t);if(!['2d','2d-array','3d','cube'].includes(d.viewDimension))
        fail('COPY','Sampled writes require 2D, array, volume or cube storage');
      if(d.externalTexture&&(d.externalTexture.usage&2)===0)
        fail('COPY','External texture writes require native COPY_DST usage');
      if(d.volume&&generateMipmaps)
        fail('COPY','Ordinary volume copies do not generate mipmaps in the pinned native backend');
      if(generateMipmaps&&d.levels>1&&(d.integral||d.sampleType==='unfilterable-float'||d.renderable===false))
        fail('COPY','Generated sampled mips require filterable floating-point samples');
      busy=true;
      try{return checked(()=>{
        // A throw or invalid return cannot undo writes already issued by
        // the borrower. Retire saved pixels even on a nonterminal error.
        let value;
        try{value=run(r.resource.texture);}
        finally{replaceShape(r.resource,null);r.resource.conditioned=null;}
        if(value?.then){Promise.resolve(value).catch(()=>{});fail('OPTIONS','Native sampled writes cannot cross an await');}
        live();
        if(generateMipmaps)downsample(r.resource,d,true);
        return value;
      });}finally{
        busy=false;
        if(validation){pending=Promise.all([pending,validation]).then(()=>{}).catch(error=>{throw stop(error);});pending.catch(()=>{});}
      }
    },
    retain(input,otherBindings){
      live();if(busy)fail('REENTRANT','Cannot evict during upload');
      const keep=new Set(input);
      resident:for(const r of residents){
        if(watchMap && r.lifetime && r.version>0)continue;
        const t=target(r);
        if(keep.has(t))continue;
        if(otherBindings)for(const owned of otherBindings.values())if(owned.has(t))continue resident;
        drop(t,r);
      }
    },
    get disposed(){return disposed;},get failed(){return terminal!==null;},
    get diagnostics(){return Object.freeze({...stats,textureBytes,textures:residents.size,resources:[...sources.values()].reduce((n,m)=>n+m.size,0)});},
    get validation(){live();return waitForGpuWork(pending,stopped).then(()=>{live();});},
    async whenIdle(fence){live();try{const done=fence?.device===device?fence.done:device.queue.onSubmittedWorkDone();await waitForGpuWork(Promise.all([pending,done]),stopped);live();return api;}catch(e){if(!disposed)stop(e);throw e;}},
    dispose(){if(busy)fail('REENTRANT','Cannot dispose during upload');if(!disposed){disposed=true;release();rejectStop(new ThreeTextureError('DISPOSED','Texture owner is disposed'));}},
  });
  if(!device?.limits||!Number.isSafeInteger(device.limits.maxTextureDimension2D)||typeof device.createTexture!=='function'||
    typeof device.createSampler!=='function'||typeof device.queue?.writeTexture!=='function'||typeof device.queue.onSubmittedWorkDone!=='function'||
    typeof device.pushErrorScope!=='function'||typeof device.popErrorScope!=='function'||typeof device.lost?.then!=='function')fail('DEVICE','Supply a WebGPU device with texture uploads');
  releaseDeviceLoss=subscribeGpuDeviceLoss(device.lost,
    info=>{if(!disposed)stop(new ThreeTextureError('LOST',info?.message||'Device lost'));},e=>{if(!disposed)stop(e);});
  return api;
}

function checkWebGLRanges(t,width,height){
  for(const r of t.updateRanges){
    integer(r.start,0,width*height*4,'range start');integer(r.count,0,width*height*4-r.start,'range count');
    const x=Math.floor(r.start/4)%width,count=Math.ceil(r.count/4);
    if(x+count>width)fail('RANGE','Source partial updates must fit one pixel row');
  }
}
function webglRanges(t,width){
  const rs=t.updateRanges;rs.sort((a,b)=>a.start-b.start);let last=0;
  const row=i=>Math.floor(Math.floor(i/4)/width);
  for(let i=1;i<rs.length;i++){const a=rs[last],b=rs[i];
    if(b.start<=a.start+a.count+1&&row(b.start)===row(a.start)&&row(b.start+b.count-1)===row(b.start))a.count=Math.max(a.count,b.start+b.count-a.start);
    else rs[++last]=b;}
  rs.length=last+1;return rs;
}

export function webglTextureCacheKey(tex){
  return [tex.wrapS,tex.wrapT,tex.wrapR||0,tex.magFilter,tex.minFilter,tex.anisotropy,tex.internalFormat,
    tex.format,tex.type,tex.generateMipmaps,tex.premultiplyAlpha,tex.flipY,tex.unpackAlignment,tex.colorSpace].join();
}

// The fixed deformer uses a storage buffer, but WebGL setProgram selects the
// published bone texture. Keep each renderer's requested rows until disposal.
const boneUploads=new WeakMap();
function forgetBoneUpload({target}){
  boneUploads.delete(target);
  target.removeEventListener('dispose',forgetBoneUpload);
}

/** Source-scene binding policy over an existing shared texture owner.
 * `state` exposes the bridge's borrowed bindings, lazy owner, and current scan,
 * pending and frame sets. Getters keep those sets live across preparation retries.
 * Real source textures, including program volumes and morph arrays, always use
 * the same owner. Only bounded zero-initialized sampler defaults are private.
 */
export function createThreeTextureBindings(device,state) {
  const defaults=new Map(),pendingBindings=new Set();let disposed=false;
  const fail=(code,message)=>state.fail(code,message);
  const dimension=t=>t?.isData3DTexture===true?'3d':(t?.isDataArrayTexture===true||t?.isCompressedArrayTexture===true)?'2d-array':(t?.isCubeTexture===true||(t?.isCompressedTexture===true&&Array.isArray(t.image)))?'cube':'2d';
  function live(){if(disposed)fail('DISPOSED','Source texture bindings are disposed');}
  function placeholder(t=null,reflection=null){
    live();
    const sourceDimension=reflection?.dimension??dimension(t),viewDimension=reflection?.viewDimension??sourceDimension;
    const glsl=reflection?.glslType??'';
    const T=state.three;
    const integral=T&&['RedIntegerFormat','RGIntegerFormat','RGBAIntegerFormat'].some(k=>T[k]!==undefined&&t?.format===T[k]);
    const signed=integral&&['ByteType','ShortType','IntType'].some(k=>T[k]!==undefined&&t.type===T[k]);
    const sampleType=reflection?.sampleType??(reflection?.comparison?'depth':glsl.startsWith('u')?'uint':glsl.startsWith('i')?'sint':integral?signed?'sint':'uint':'float');
    if(!['2d','2d-array','3d','cube'].includes(viewDimension)||!['float','uint','sint','depth'].includes(sampleType)||(sampleType==='depth'&&viewDimension==='3d'))
      fail('TEXTURE','Unsupported default texture view dimension');
    const key=sourceDimension+'/'+viewDimension+'/'+sampleType;
    let result=defaults.get(key);
    if(!result){
      const format=sampleType==='depth'?'depth32float':sampleType==='uint'?'rgba8uint':sampleType==='sint'?'rgba8sint':'rgba8unorm';
      const texture=device.createTexture({label:'f3d-default-texture',size:[1,1,sourceDimension==='cube'?6:1],
        format,dimension:viewDimension==='3d'?'3d':'2d',usage:4});
      try{
        result=Object.freeze({texture,view:texture.createView({dimension:viewDimension}),
          sampler:device.createSampler({label:'f3d-default-texture',...(sampleType==='depth'?{compare:'less-equal'}:{})}),
          samplerDescriptor:Object.freeze({addressModeU:'clamp-to-edge',addressModeV:'clamp-to-edge',addressModeW:'clamp-to-edge',lodMaxClamp:0}),
          viewDimension,sampleType,filtering:sampleType==='float'});
      }catch(error){texture.destroy();throw error;}
      defaults.set(key,result);
    }
    return result;
  }
  function binding(t,reflection=null,{initialize=false,slot}={}){
    live();
    const checked=b=>{
      const actual=b.sampleType??'float',expected=reflection?.sampleType;
      if(expected&&actual!==expected&&!(expected==='float'&&actual==='unfilterable-float'))
        fail('TEXTURE',`Sampler ${reflection.name??reflection.glslType??''} requires ${expected} storage, not ${actual}`);
      if(reflection?.dimension==='cube'&&reflection.viewDimension==='2d-array'){
        if(b.cubeArrayView)return {...b,view:b.cubeArrayView,viewDimension:'2d-array'};
        if(b.viewDimension!=='2d-array')fail('TEXTURE','Integer cube sampling requires a layered view of the acknowledged cube image');
      }
      return b;
    };
    if(state.textures.has(t)){
      const b=state.textures.get(t);
      if(!b?.view||!b.sampler||b.version!==t.version||!b.webglVersioned&&b.sourceVersion!==t.source.version)
        fail('TEXTURE','Supply a completed texture binding matching both texture and source upload versions');
      if(b.ready){
        if(!state.textureScan)fail('PREPARE','A captured borrowed texture is still preparing');
        pendingBindings.add(b.ready);
      }
      return checked(b);
    }
    if(!state.autoTextures)fail('TEXTURE','Supply an acknowledged binding or enable automatic textures');
    if(t.onUpdate!==null && !((t.isDataTexture===true||t.isCubeTexture===true) && typeof t.onUpdate==='function' && state.webglDataHook?.(t)))
      fail('HOOK','Custom texture upload callbacks require the explicit texture owner');
    const owner=state.ownedTextures(),scan=state.textureScan,pending=state.pendingTextures;
    if(scan||pending.has(t)){
      let shape;
      try{shape=owner.inspect(t,{initialize});}
      catch(error){
        if(error?.code!=='THREE_TEXTURE_NOT_READY')throw error;
        pending.add(t);return placeholder(t,reflection);
      }
      if(pending.has(t))fail('PREPARE','A source texture finished loading; prepare() binds it');
      // Inspection tokens never reach addMesh: prepare() resolves them to the
      // shared owner's native view/sampler after all real sources are admitted.
      scan.add(t);
      return checked({view:t,sampler:t,samplerDescriptor:shape.sampler,viewDimension:shape.viewDimension,sampleType:shape.sampleType,
        ...(shape.cube&&shape.integral?{cubeArrayView:t}:{})});
    }
    let result;
    try{result=owner.binding(t,slot);}
    catch(error){
      // The renderer's deferred-preparation boundary recognizes scene errors,
      // not the shared owner's lower-level error namespace.
      // A material can introduce a still-loading texture after scene preparation.
      // Rescan it so it joins the same placeholder-to-upload lifecycle.
      if(error?.code==='THREE_TEXTURE_PREPARE'||error?.code==='THREE_TEXTURE_NOT_READY')fail('PREPARE',error.message);
      throw error;
    }
    state.frameTextures?.add(t);
    return checked(result);
  }
  function bonePalette(skeleton,owner){
    const t=skeleton.boneTexture,T=state.three;
    if(!t?.isDataTexture)return null;
    let owners=boneUploads.get(t);
    const old=owners?.get(owner),size=skeleton.bones.length*16;
    if(old&&old.version===t.version)return old.data.length===size?old.data:null;
    const {data,width,height}=t.image??{};
    if(t.type!==T.FloatType||t.format!==T.RGBAFormat||t.flipY||t.premultiplyAlpha||!t.source?.dataReady||
        !t.version||!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width%4||width*height*4<size||
        !ArrayBuffer.isView(data)||componentKind.call(data)!=='Float32Array'||
        !fixedBuffer(data.buffer)||data.length<size)return null;
    const words=new Float32Array(data.buffer,data.byteOffset,size);
    let snapshot;
    if(t.updateRanges.length){
      if(!old||old.data.length!==size)return null;
      checkWebGLRanges(t,width,height);
      snapshot=old.data.slice();
      for(const {start,count} of webglRanges(t,width)){
        const first=Math.floor(start/4)*4;
        if(first<size)snapshot.set(words.subarray(first,first+Math.ceil(count/4)*4),first);
      }
      t.clearUpdateRanges();
    }else snapshot=words.slice();
    if(!owners){
      boneUploads.set(t,owners=new WeakMap());
      t.addEventListener('dispose',forgetBoneUpload);
    }
    owners.set(owner,{version:t.version,data:snapshot});
    return snapshot;
  }
  return Object.freeze({binding,placeholder,dimension,bonePalette,
    async prepare(){const pending=[...pendingBindings];pendingBindings.clear();await Promise.all(pending);live();},
    dispose(){if(!disposed){disposed=true;for(const b of defaults.values())b.texture.destroy();defaults.clear();}},
  });
}
