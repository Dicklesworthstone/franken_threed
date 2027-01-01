/** Explicit, source-owned Three.js r186 Scene -> new WebGPU draw execution.
 * The application supplies its pinned Three module, live scene and GPUDevice.
 * No WebGLRenderer is constructed, no scene is cloned, and no frame loop is
 * installed. prepare() is the explicit asynchronous structural-edit boundary;
 * render(camera, attachments) remains synchronous and immediately submits.
 *
 * alphaMaps:true admits live source alphaMap opacity in color and masked
 * shadow draws; scalar alpha testing may also coexist with transparent blends.
 * See THREE_SCENE_ALPHA.md for the explicit profile and retained boundaries.
 * textureTransforms:true admits independent live source texture matrices and
 * uv/uv1/uv2/uv3 selection, including skin/morph and masked shadow draws. Channel
 * edits require prepare(); matrix edits do not. See THREE_SCENE_UV.md.
 * This admits rigid/instanced Mesh plus source skin/morph deformation. It
 * is NOT a constructor replacement or complete Three.js renderer compatibility.
 * Unsupported renderable families and shader/render hooks fail explicitly.
 * fog:{} admits live source Fog/FogExp2 and material.fog exclusion without a
 * new preparation boundary. Mixed receivers preserve order through color spans;
 * camera depth is derived before GPU work. See THREE_SCENE_FOG.md.
 * environment:{} filters a ready source HDR panorama for Standard materials;
 * intensity/rotation remain live. background:{} draws an unfiltered ready HDR
 * panorama behind perspective scenes. shadow:{} opts into one directional/spot map,
 * shared animated casters and selective receivers; it is not filter parity.
 * Ready byte/image/canvas textures receive
 * owned native residency by default; a borrowed binding Map still overrides it.
 * No network image decoding is started by scene preparation or rendering.
 * See THREE_SCENE.md for the supported source and preparation contract.
 */
import {createGpuAnimationRenderer} from './animation_render.mjs';
import {deferCanvasClear} from './gpu_canvas.mjs';
import {scopedGpuOperation, waitForGpuWork} from './gpu_device_loss.mjs';
import {createSurfaceBackdrop} from './visual_preset.mjs';
import {dracoOcclusion, hasDracoOcclusion, useDracoOcclusion} from './asset_gi_bake.mjs';
import {createGpuBufferGeometry, bufferGeometrySnapshot, createGpuInstanceAttributes, isFixedGeometryInput,
  instanceAttributesSnapshot, inspectInstanceAttributes,createGpuProgramGeometry,programGeometrySnapshot,programGeometrySource,
  canReplaceImmutableProgramGeometry,replaceImmutableProgramGeometry,createGpuResidencyAccount} from './gpu_buffer_geometry.mjs';
import {createGpuThreeTextures,createThreeTextureBindings} from './three_textures.mjs';
import {evaluateSssActivation} from './gpu_penner_sss.mjs';
import {hasThreeDeformation, inspectThreeDeformation, createGpuThreeDeformation,
  updateGpuThreeDeformations} from './three_deformation.mjs';
import {createThreeSceneRaster,threeSceneRasterKey} from './three_scene_raster.mjs';
import {threeSpriteCount,threeSpriteWorldMatrix} from './three_sprites.mjs';
import {hasThreeNodeProgram,isClosedThreeMaterialSnapshot} from './three_node_program.mjs';
import {rejectQueuedMaterialAccess} from './three_material_snapshot.mjs';
import {isRetiredBundleGeometry,bundleGeometryBase,isSameResidencyBundleReplacement} from './three_node_bundle_geometry.mjs';
import {applyThreePassMaterial, applyThreePassClear,
  recordThreePassMaterial, recordThreePassClear} from './three_pass_state.mjs';
export class ThreeSceneError extends Error {
  constructor(code,message){super(`THREE_SCENE_${code}: ${message}`);this.name='ThreeSceneError';this.code='THREE_SCENE_'+code;}
}
const fail=(code,message)=>{throw new ThreeSceneError(code,message);};
const fixedAccessorKeys=['reflectivity'];
const integer=(n,min,max,label)=>{
  if(!Number.isSafeInteger(n)||n<min||n>max)fail('LIMIT',`Invalid ${label}`);return n;
};
// r186 renderBufferDirect reads the group after both before-render hooks.
// Only the submitted range uses edge indices. Callbacks retain the source
// object, including an unbounded count until clipping to the uint32 extent.
function programGroupRange(group,wire){
  if(!group)return null;
  const {start,count}=group,factor=wire?2:1;
  return {start:integer(start,0,Number.MAX_SAFE_INTEGER,'group start')*factor,
    count:count===Infinity?0xffffffff:integer(count,0,Number.MAX_SAFE_INTEGER,'group count')*factor};
}
// renderBufferDirect selects drawRange after the hooks. A derived edge
// index predates those hooks and onAfterRender may restore the source range
// before a queued command is staged. Capture only this use's selectors.
function programDrawShape(item,shape){
  const {start,count}=(item.sourceGeometry??item.geometry).drawRange,factor=item.wire?2:1;
  const extent=shape.indexBuffer?shape.indexCount:shape.vertexCount;
  const begin=integer(start,0,Number.MAX_SAFE_INTEGER,'draw-range start')*factor;
  const length=count===Infinity?Infinity:integer(count,0,Number.MAX_SAFE_INTEGER,'draw-range count')*factor;
  const first=Math.min(begin,extent);
  return {drawRange:{first,count:Math.min(length,extent-first)},drawRangePastEnd:begin>extent,
    instanced:shape.instanced,instanceCapacity:shape.instanceCapacity};
}
const finite=(n,label)=>{if(typeof n!=='number'||!Number.isFinite(n))fail('VALUE',`Invalid ${label}`);return n;};
function same(a,b){
  if(a===b)return true;
  if(a.length!==b.length)return false;
  for(let i=0;i<a.length;i++)if(a[i]!==b[i])return false;
  return true;
}
// A private pass changes only these raster fields. Geometry, shaders, texture
// bindings and the remaining material raster stay on the prepared registration.
const samePassRaster=(a,b)=>a===b||!!a&&!!b&&a.writeMask===b.writeMask&&
  a.depthWriteEnabled===b.depthWriteEnabled&&a.stencilReference===b.stencilReference&&
  (a.stencil===b.stencil||!!a.stencil&&!!b.stencil&&a.stencil.readMask===b.stencil.readMask&&
    a.stencil.writeMask===b.stencil.writeMask&&['front','back'].every(face=>
      ['compare','failOp','depthFailOp','passOp'].every(key=>a.stencil[face][key]===b.stencil[face][key])));
const rgba=(color,alpha=1)=>[color.r,color.g,color.b,alpha];
const rgb=color=>[color.r,color.g,color.b];
const position=object=>{const e=object.matrixWorld.elements;return [e[12],e[13],e[14]];};
// One intact rectangular shadow receiver. Transform view-space hits back
// to the actual quad so a reflection cannot spill onto the backdrop.
function catcherProjection(draws,camera,three){
  if(!camera.isPerspectiveCamera || camera.isArrayCamera || draws.length<2)return null;
  let plane;
  for(const draw of draws){
    const {material:m,geometry:g,object}=draw;
    if(m.depthWrite)continue;
    if(plane || draw.program || !object.receiveShadow || !m.isMeshPhongMaterial || !m.depthTest ||
       !m.colorWrite || m.wireframe || m.map || m.normalMap || m.alphaMap || m.vertexColors ||
       m.opacity!==1 || object.isInstancedMesh || g.type!=='PlaneGeometry' || !g.parameters || draw.group ||
       g.attributes.position.count!==4 || g.attributes.position.version || g.index?.count!==6 ||
       g.index.version || g.drawRange.start || g.drawRange.count<6 || g.morphAttributes.position)return null;
    const {r,g:green,b}=m.color;
    if(Math.min(r,green,b)<0.52 || Math.max(r,green,b)-Math.min(r,green,b)>0.01)return null;
    plane=draw;
  }
  if(!plane)return null;
  const world=plane.object.matrixWorld, e=world.elements, eye=camera.matrixWorld.elements;
  const height=eye[13]-e[13];
  if(!(height>camera.near && e[9]>0 && Math.abs(e[1])+Math.abs(e[5])<1e-6 && world.determinant()>0))return null;
  const {width,height:span}=plane.geometry.parameters;
  if(!(width>0 && span>0))return null;
  const t=new three.Matrix4().copy(world).invert().multiply(camera.matrixWorld).elements;
  const row=(i,size)=>[t[i],t[i+4],t[i+8],t[i+12]].map(v=>2*v/size);
  const data=new Float32Array([eye[1],eye[5],eye[9],height,...row(0,width),...row(1,span),
    camera.near*camera.far/(camera.far-camera.near),0,0,0]);
  return data.every(Number.isFinite)?data:null;
}
// A point light by itself is invisible. Only consider a lamp with a drawn,
// luminous housing at its origin. Confirm its visibility in the HDR image.
function lampProjection(point,draws,camera,three){
  if(!point || point.intensity<=0 || !camera.isPerspectiveCamera || camera.isArrayCamera)return null;
  const bulb=draws.find(({object,material})=>object.parent?.isPointLight &&
    material.isMeshStandardMaterial && material.emissiveIntensity>0 &&
    Math.max(material.emissive.r,material.emissive.g,material.emissive.b)>0);
  if(!bulb)return null;
  const center=new three.Vector3(...point.position);
  const offset=center.distanceTo(new three.Vector3().setFromMatrixPosition(bulb.object.matrixWorld));
  center.applyMatrix4(camera.matrixWorldInverse);
  const depth=-center.z;
  if(!(depth>camera.near && depth<camera.far && offset<0.001*depth))return null;
  center.applyMatrix4(camera.projectionMatrix);
  if(Math.max(Math.abs(center.x),Math.abs(center.y))>=1)return null;
  const intensity=point.intensity/(depth*depth);
  const inv=camera.near/(camera.far-camera.near)*camera.far/depth;
  if(!(inv>0 && intensity>0))return null;
  const data=new Float32Array([0.5+0.5*center.x,0.5-0.5*center.y,inv,Math.min(100,intensity),...point.color,0]);
  return data.every(Number.isFinite)?data:null;
}
// Only infer open air from a sky-coloured clear and an above-horizon key.
// An arbitrary backdrop or a depthless overlay must keep its authored colour.
function daylightBackdrop(camera,r,g,b){
  return camera.isPerspectiveCamera && !camera.isArrayCamera &&
    b>=.28 && b<=1 && b>=g && g>=r && r>=.23*b && g>=.54*b && b-r>=.04;
}
// Scale only when both clip planes indicate a large-unit world.
const daylightUnit=camera=>Math.max(1,Math.min(camera.near*40,camera.far/850));
// One world-space sample along the key, independent of the camera. Match
// the two admitted cloud fields. Neither a coverage knob nor the visibility
// of the disc itself measures how much daylight reaches a surface.
function skyGradient(x,y,u,v){
  // r186 Sky's sinless gradient hash is sensitive to f32 rounding.
  const f=Math.fround, fract=t=>t-Math.floor(t);
  const a=fract(f(x*f(.1031))), b=fract(f(y*f(.1030))), c=fract(f(x*f(.0973)));
  const k=f(33.33);
  const d=f(f(f(a*f(b+k))+f(b*f(c+k)))+f(c*f(a+k)));
  const p=f(a+d), q=f(b+d), r=f(c+d);
  return (2*fract(f(f(p+q)*r))-1)*u+(2*fract(f(f(p+r)*q))-1)*v;
}
function skyNoise(x,y){
  const i=Math.floor(x), j=Math.floor(y), u=x-i, v=y-j;
  const fade=t=>t*t*t*(t*(6*t-15)+10);
  const s=fade(u), t=fade(v);
  const a=skyGradient(i,j,u,v)*(1-s)+skyGradient(i+1,j,u-1,v)*s;
  const b=skyGradient(i,j+1,u,v-1)*(1-s)+skyGradient(i+1,j+1,u-1,v-1)*s;
  return 1.6*(a*(1-t)+b*t);
}
const clampSun=x=>Math.min(1,Math.max(0,x));
function sunFade(x){
  const t=clampSun(x);
  return t*t*(3-2*t);
}
function skyOpacity(x,y,z,coverage,density,elevation,scale,drift){
  if(coverage<=0 || density<=0)return 0;
  const height=y*(1-.9*elevation);
  if(!(height>0))return 0;
  const u=x/height*scale+drift, v=z/height*scale+drift;
  let noise=0, a=u*1000, b=v*1000;
  for(let i=0;i<4;i++){
    noise+=skyNoise(a,b)/(1<<i);
    a=2*a+300*drift;
    b=2*b+300*drift;
  }
  const local=clampSun(coverage+.222*skyNoise(u*300,v*300));
  const depth=Math.max(0,clampSun(.7*noise+.5)+local-1);
  return (1-Math.exp(-12*depth*density))*sunFade(y/(.03+.06*elevation));
}
// Same integer lattice and octave transforms as DAYLIGHT_SKY_WGSL.
function cloudValue(h){
  h=Math.imul(h^(h>>>16),0x7feb352d);
  h=Math.imul(h^(h>>>15),0x846ca68b);
  return (h>>>8)/16777216;
}
function cloudNoise(x,y){
  const i=Math.floor(x), j=Math.floor(y), u=sunFade(x-i), v=sunFade(y-j);
  const dx=0x9e3779b9,dy=0x85ebca6b,h=Math.imul(i,dx)+Math.imul(j,dy);
  const a=cloudValue(h)*(1-u)+cloudValue(h+dx)*u;
  const b=cloudValue(h+dy)*(1-u)+cloudValue(h+dy+dx)*u;
  return a*(1-v)+b*v;
}
function daylightOpacity(x,y,z){
  let u=2.3*x/(y+.21), v=3.6*z/(y+.21);
  const broad=cloudNoise(u,v);
  let density=.38*broad, amplitude=.265;
  for(let i=0;i<5;i++){
    const a=1.69*u-1.28*v, b=1.28*u+1.69*v;
    u=a+(i===0?1.6*broad:0);
    v=b+(i===0?-2.1*broad:0);
    density+=amplitude*cloudNoise(u,v);
    amplitude*=.61;
  }
  return .84*sunFade((density-.38)/.18)*sunFade(y/.13);
}
function solarOcclusion(cache,view,authored=false,elevation=0,scale=0,drift=0){
  const x=view[8],y=view[9],z=view[10];
  const coverage=authored?view[3]:0, density=authored?view[7]:0;
  if(cache.x===x && cache.y===y && cache.z===z && cache.authored===authored &&
     cache.coverage===coverage && cache.density===density && cache.elevation===elevation &&
     cache.scale===scale && cache.drift===drift)return cache.opacity;
  const result=authored?skyOpacity(x,y,z,coverage,density,elevation,scale,drift):daylightOpacity(x,y,z);
  const opacity=Number.isFinite(result)?clampSun(result):0;
  Object.assign(cache,{x,y,z,authored,coverage,density,elevation,scale,drift,opacity});
  return opacity;
}
// A visible r186 Sky used alongside image lighting still carries its
// original solar direction. The PMREM alone has lost that information.
function skySun(opaque,draws,camera,three,captured,cache){
  let item;
  for(const d of opaque){
    if(!d.program || !d.material.isShaderMaterial)continue;
    // A queued rigid draw can be a private view inheriting the source
    // Sky. Only unwrap the exact view registered for this pass.
    const proto=Object.getPrototypeOf(d.object);
    const source=captured?.get(proto)===d.object?proto:d.object;
    if(Object.getOwnPropertyDescriptor(source,'isSky')?.value!==true)continue;
    const m=d.material;
    // A replacement shader may interpret the same uniform names differently.
    const sky=Object.getOwnPropertyDescriptor(Object.getPrototypeOf(source),'constructor')?.value;
    const shader=sky && Object.getOwnPropertyDescriptor(sky,'SkyShader')?.value;
    if(!shader || m.vertexShader!==shader.vertexShader || m.fragmentShader!==shader.fragmentShader)return null;
    if(item || m.depthWrite || m.side!==three.BackSide || m.transparent ||
       m.onBeforeCompile!==three.Material.prototype.onBeforeCompile)return null;
    item=d;
  }
  if(!item)return null;
  // Read the same per-draw f32 snapshot as the sky shader. Re-reading live
  // uniforms can invoke getters twice or observe a different cloud field.
  const bytes=draws.find(draw=>draw.source===item)?.programUniforms;
  if(!bytes)return null;
  const reflection=item.desc[0].program.program.reflection;
  if(cache.reflection!==reflection){
    const offsets=Object.fromEntries(reflection.uniforms.filter(u=>u.blockName===undefined).map(u=>[u.name,u.offset]));
    // Specialization must have retained the stock Sky fields.
    const fields=['sunPosition','cloudCoverage','cloudDensity','showSunDisc','cloudScale','cloudElevation','time','cloudSpeed'];
    cache.offsets=fields.every(name=>Number.isInteger(offsets[name]) && offsets[name]>=0)?offsets:null;
    if(cache.offsets)cache.end=Math.max(offsets.sunPosition+12,...fields.map(name=>offsets[name]+4));
    cache.reflection=reflection;
  }
  const slot=cache.offsets;
  if(!slot || bytes.byteLength<cache.end)return null;
  const data=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const read=offset=>data.getFloat32(offset,true);
  const x=read(slot.sunPosition),y=read(slot.sunPosition+4),z=read(slot.sunPosition+8);
  if(!(y>0))return null;
  const size=Math.hypot(x,y,z);
  if(!Number.isFinite(size))return null;
  const e=camera.matrixWorld.elements;
  const view=new Float32Array([e[0],e[4],e[8],read(slot.cloudCoverage),
    e[1],e[5],e[9],read(slot.cloudDensity),x/size,y/size,z/size,read(slot.showSunDisc)]);
  // A positive component can round to zero after normalization to f32.
  // In that case the source sky still draws without a projected key.
  if(!(view[9]>0) || !view.every(Number.isFinite) || !(Math.abs(Math.hypot(e[1],e[5],e[9])-1)<.001))return null;
  const drift=view[3]>0 && view[7]>0 ? Math.fround(read(slot.time)*read(slot.cloudSpeed)) : 0;
  solarOcclusion(cache,view,true,read(slot.cloudElevation),read(slot.cloudScale),drift);
  return view;
}
// Keep a moving vehicle or articulated detail out of the ground fit.
// Require one shared rigid pose to account for most of the model, and
// let the ordinary footprint checks reject floors, interiors and crowds.
function skyGround(draws,camera,sun,footprint){
  // Below the end of the ground fade there is no projected contribution.
  if(!(sun[9]>.03) || draws.length>128)return null;
  let largest=0,total=0,anchor;
  for(const d of draws){
    const count=d.studioShape?.vertexCount;
    if(!count)continue;
    total+=count;
    if(count>largest){largest=count;anchor=d.object.matrixWorld;}
  }
  if(!anchor)return null;
  let mass=0;
  const rigid=draws.filter(d=>{
    if(!d.studioShape?.positionBounds || d.material.alphaTest || !d.object.matrixWorld.equals(anchor))return false;
    mass+=d.studioShape.vertexCount;
    return true;
  });
  if(mass<.8*total || rigid.length<2 || rigid.length>64)return null;
  const fit=footprint(rigid,camera,undefined,sun);
  return fit?.shadow && fit.plane.length===16 ? fit : null;
}
function daylightProjection(draws,camera,clear,lights,three,sky,fieldIntensity=0){
  const [r,g,b]=clear;
  let key,lum=0;
  for(const light of lights){
    if(light.type!=='directional'||light.direction[1]>=0)continue;
    const [x,y,z]=light.color;
    const power=(.2126*x+.7152*y+.0722*z)*light.intensity;
    if(power>lum){key=light;lum=power;}
  }
  if(fieldIntensity>0){
    key={direction:[.645,-.685,-.34],color:[1,.85,.69]};
    lum=fieldIntensity;
  }
  if(!key)return null;
  const [x,y,z]=key.direction,n=-Math.hypot(x,y,z);
  const e=camera.matrixWorld.elements;
  if(Math.abs(Math.hypot(e[1],e[5],e[9])-1)>.001)return null;
  // In large-unit worlds a fixed nine-unit clear zone can already be
  // behind the nearest surface. Scale only when both clip planes agree.
  // The sign of the inverse unit distinguishes the synthetic field key
  // from a source light. Use a shorter haze distance for dense geometry.
  const unit=daylightUnit(camera)*(fieldIntensity>0?-0.28:1);
  // The sky must survive looking upwards until every mesh is culled.
  // Only the optional ground reflection depends on visible geometry.
  let paving;
  for(const d of draws){
    const state=d.desc?.[0]?.options;
    if(fieldIntensity>0&&d.program){
      if(!state?.raster?.depthWriteEnabled || state.raster.writeMask!==15 || state.raster.blend ||
         state.topology!=='triangles' || d.material.onBeforeCompile!==three.Material.prototype.onBeforeCompile)return null;
      continue;
    }
    if(d.program||d.nodeProgram||!state?.depthWrite||!state.depthTest||!state.colorWrite)return null;
    if(sky&&d.studioWorld&&paving!==null){
      const plane=daylightPaving(d,e,three);
      if(plane)paving=paving?null:plane;
    }
  }
  // Camera basis rows for the world-locked sky, perspective depth numerator,
  // colour temperature of the sun, direction and smoothly bounded radiance.
  const payload=new Float32Array([
    e[0],e[4],e[8],camera.near/(1-camera.near/camera.far),
    e[1],e[5],e[9],Math.max(0,key.color[0]-key.color[2]),
    x/n,y/n,z/n,lum/(lum+1),
    r,g,b,1/unit,...(paving??[]),
  ]);
  return payload.every(Number.isFinite)?payload:null;
}
// A single broad, dark, satin slab can receive broken sky reflections.
// Use resident positions and instance transforms so unuploaded CPU edits
// cannot move the reflecting plane. Do not guess across a field of instances.
function daylightPaving(d,eye,three){
  const g=d.studioShape,v=d.desc[0].values;
  if(!g.positionBounds||g.vertexCount>36||g.indexCount>36||d.group||g.drawRange.first||
     g.drawRange.count!==(g.indexBuffer?g.indexCount:g.vertexCount)||d.object.instanceColor)return null;
  const [r,green,b]=v.baseColor,peak=Math.max(r,green,b);
  if(peak>.22||Math.min(r,green,b)<.56*peak)return null;
  let e=d.studioWorld;
  if(d.object.isInstancedMesh){
    const inst=d.studioInstance;
    if(inst?.instanceCount!==1)return null;
    const mat=new Float32Array(16);
    if(!inst.copyPrimaryFloats?.(mat))return null;
    e=new three.Matrix4().multiplyMatrices({elements:e},{elements:mat}).elements;
  }
  const box=g.positionBounds(e[1],e[5],e[9]);
  if(!box)return null;
  const dx=Math.abs(e[0])*box.dx+Math.abs(e[4])*box.dy+Math.abs(e[8])*box.dz;
  const dz=Math.abs(e[2])*box.dx+Math.abs(e[6])*box.dy+Math.abs(e[10])*box.dz;
  const y=box.top+e[13]-eye[13];
  if(!(y<-.12&&Math.min(dx,dz)>1.8&&box.top-box.bottom<.09*Math.min(dx,dz)))return null;
  const plane=[e[0]*box.x+e[4]*box.y+e[8]*box.z+e[12],e[2]*box.x+e[6]*box.y+e[10]*box.z+e[14],
    y,v.roughnessFactor,eye[12],eye[14],dx,dz];
  // Long, dark strips of untextured paving can resolve individual setts.
  // Use the resident long axis, not the world AABB or the camera heading.
  // Keep polished floors, named continuous finishes and sheared slabs smooth.
  if(v.roughnessFactor<.27||/(asphalt|tarmac|concrete|resin|marble|metal)/i.test(d.material.name+' '+d.object.name))return plane;
  let u=0,w=0,half=0,across=0,otherX=0,otherZ=0;
  for(let i=0;i<12;i+=4){
    const r=i===0?box.dx:i===4?box.dy:box.dz;
    const x=r*e[i],z=r*e[i+2],length=Math.hypot(x,z);
    if(length>half){
      across=half;otherX=u;otherZ=w;
      half=length;u=x;w=z;
    }else if(length>across){
      across=length;otherX=x;otherZ=z;
    }
  }
  if(across>1.8&&half>3*across&&Math.abs(u*otherX+w*otherZ)<.001*half*across)
    plane.push(u/half,w/half,across,half);
  return plane;
}
const MAPS=[['map','baseColorTexture'],['normalMap','normalTexture'],['emissiveMap','emissiveTexture'],
  ['aoMap','occlusionTexture'],['specularMap','specularTexture'],['gradientMap','gradientTexture'],['alphaMap','alphaTexture']];
const COAT_MAPS=[['clearcoatMap','clearcoatTexture'],['clearcoatRoughnessMap','clearcoatRoughnessTexture'],
  ['clearcoatNormalMap','clearcoatNormalTexture']];
const PHYSICAL_SPECULAR_MAPS=[['specularIntensityMap','specularIntensityTexture'],['specularColorMap','specularColorTexture']];
const FIXED_MAP_NAMES=[...MAPS,...COAT_MAPS,...PHYSICAL_SPECULAR_MAPS].map(([name])=>name)
  .concat('matcap','metalnessMap','roughnessMap');
// Only opacity-bearing maps belong in depth materials. Never forward unrelated
// color-map channel/transform keys into a masked shadow binding.
const opacityFields=values=>Object.fromEntries(['baseColorTexture','alphaTexture']
  .filter(key=>values?.[key]!==undefined).map(key=>[key,values[key]]));
// Only a discard can make color or opacity affect the depth pass. Keep the
// full material on the color path, including texture updates and callbacks.
const shadowUsesAlpha=desc=>desc.options.alphaMode!=='OPAQUE'||desc.options.alphaTest||desc.hashedAlphaKind;
// The all-zero initial row also describes the zero scale exactly.
function sunSpan(rows,i,x,y,z){
  if(rows[i]===x&&rows[i+1]===y&&rows[i+2]===z)return rows[i+3];
  const extent=Math.hypot(x,y,z);
  rows[i]=x;rows[i+1]=y;rows[i+2]=z;rows[i+3]=extent;
  return extent;
}
// A transformed sphere has support r * |M^T n| along a plane normal.
// The longest column alone can miss sheared casters. For an interior
// center no scale calculation is needed. Keep the source radius as a
// lower bound so neither the camera nor its fitted light loses a draw.
export function intersectsDaylightMesh(object,frustum,three){
  if(!object.isMesh||object.isInstancedMesh||object.isSkinnedMesh||object.isBatchedMesh||
      object.intersectsFrustum!==three.Mesh.prototype.intersectsFrustum||frustum.planes?.length!==6)
    return object.intersectsFrustum(frustum);
  const matrix=object.matrixWorld,m=matrix.elements;
  if(m[3]!==0||m[7]!==0||m[11]!==0||m[15]!==1||
      matrix.getMaxScaleOnAxis!==three.Matrix4.prototype.getMaxScaleOnAxis)return object.intersectsFrustum(frustum);
  const bounds=object.boundingSphere===undefined?object.geometry:object;
  if(bounds.boundingSphere===null)bounds.computeBoundingSphere();
  const sphere=bounds.boundingSphere;
  if(!sphere||!(sphere.radius>=0))return object.intersectsFrustum(frustum);
  const c=sphere.center;
  const x=m[0]*c.x+m[4]*c.y+m[8]*c.z+m[12];
  const y=m[1]*c.x+m[5]*c.y+m[9]*c.z+m[13];
  const z=m[2]*c.x+m[6]*c.y+m[10]*c.z+m[14];
  let radius;
  for(let i=0;i<6;i++){
    const plane=frustum.planes[i],n=plane.normal;
    const d=n.x*x+n.y*y+n.z*z+plane.constant;
    if(d>=0)continue;
    radius??=sphere.radius*matrix.getMaxScaleOnAxis();
    if(!(d < -radius))continue;
    // For unit normals the support is at most sqrt(3) times that radius.
    if(d < -2*radius)return false;
    const support=sphere.radius*Math.hypot(n.x*m[0]+n.y*m[1]+n.z*m[2],
      n.x*m[4]+n.y*m[5]+n.z*m[6],n.x*m[8]+n.y*m[9]+n.z*m[10]);
    if(d < -support)return false;
  }
  return true;
}
// Project the local sphere onto view Z. The row length includes nonuniform
// scale and parent shear, without transforming a box or allocating a matrix.
function includeShadowReceiver(bounds,m,v,range){
  if(bounds.boundingSphere===null)bounds.computeBoundingSphere?.();
  const sphere=bounds.boundingSphere;
  if(!sphere||sphere.radius<0)return;
  const x=v[2]*m[0]+v[6]*m[1]+v[10]*m[2];
  const y=v[2]*m[4]+v[6]*m[5]+v[10]*m[6];
  const z=v[2]*m[8]+v[6]*m[9]+v[10]*m[10];
  const depth=-(x*sphere.center.x+y*sphere.center.y+z*sphere.center.z+v[2]*m[12]+v[6]*m[13]+v[10]*m[14]+v[14]);
  const extent=sphere.radius*Math.hypot(x,y,z);
  if(Number.isFinite(depth+extent)){
    range.near=Math.min(range.near,depth-extent);
    range.far=Math.max(range.far,depth+extent);
  }
}
const DEPTH=['never','always','less','less-equal','equal','greater-equal','greater','not-equal'];
// Source renderable family -> native primitive topology. LineLoop is excluded:
// the r186 WebGPU renderer reports it and draws nothing (see render traversal).
const topologyOf=object=>object.isPoints?'points':object.isLineSegments?'lines':object.isLine?'line-strip':'triangles';
// Indexed line strips fix their index format in the native pipeline.
const srgbEncode=rgb=>rgb.map(c=>c<=0.0031308?c*12.92:1.055*Math.pow(c,0.41666)-0.055);
const stripSignature=(shape,topology)=>topology==='line-strip'&&shape.indexFormat?shape.signature+'|'+shape.indexFormat:shape.signature;
const programSignature=(shape,native,topology)=>(native?'node-program:':'program:')+stripSignature(shape,native?topology:null);
const drawable=object=>object.isMesh||object.isSprite||object.isPoints||(object.isLine&&!object.isLineLoop);

// The texture owner may outlive a bridge. Keep its lookup independent of
// any one scene closure and expose only the active request's private inputs.
const textureReaders=(state,conditioned)=>({
  queuedDataMap:t=>state.current?.inputs?.get(t),
  ...(conditioned?{
    conditioningHints:{get:t=>state.current?.hints.get(t)},
    roughnessSources:{has:s=>state.current?.roughness?.has(s)},
    cutoutSources:{has:s=>state.current?.cutouts.has(s),get:s=>state.current?.cutouts.get(s)},
  }:{}),
});

// Only independent pixel rectangles commute. Each child keeps its ordered
// subsequence of the captured draws, including both sides of transparent
// meshes. Never infer a missing viewport or repeat live layer selection.
function disjointNodeBatches(views,draws,pixelRatio,three){
  if(!views||views.length<2||draws.length<2)return null;
  const batches=[];
  for(const {viewport} of views){
    if(!viewport||!viewport[2]||!viewport[3])return null;
    const [x,y,w,h]=viewport;
    for(const {viewport:[u,v,a,b]} of batches)
      if(x<u+a&&u<x+w&&y<v+b&&v<y+h)return null;
    batches.push({viewport,draws:[]});
  }
  for(const draw of draws){
    if(!draw.source.nodeProgram)return null;
    const item=draw.source.packet;
    if(!item.nodeViews||item.nodeBundle||item.nodeIndirect||item.occlusionTest||
       item.nodeStorage?.length||item.nodeVertexStorage?.length||item.listMaterial.transmission>0||
       draw.source.binding.topology!=='triangles'||Object.getPrototypeOf(item.object)!==three.Mesh.prototype||
       Object.hasOwn(item.object,'onBeforeRender')||Object.hasOwn(item.object,'onAfterRender'))return null;
    for(const {index,viewport,uniforms} of item.nodeViews){
      const batch=batches[index];
      // Capture precedes submission. A callback can change a child viewport
      // between two objects even when the final camera rectangles are disjoint.
      if(!batch||!viewport||viewport.some((n,k)=>Math.floor(n*pixelRatio)!==batch.viewport[k]))return null;
      batch.draws.push({...draw,nodeUniforms:uniforms});
    }
  }
  return batches;
}

function directCameraViews({source}){
  const item=source?.nodeProgram&&source.packet;
  return item&&item.nodeDirect&&item.nodeViews&&!item.nodeBundle&&!item.nodeIndirect&&
    !item.occlusionTest&&!item.nodeStorage?.length&&!item.nodeVertexStorage?.length&&!(item.listMaterial.transmission>0);
}

// A native ArrayCamera already captured one immutable packet per selected
// child. Keep object/side/view order (even for overlapping rectangles) unless
// the caller explicitly selected the existing disjoint view-major order.
function nativeViewPass(draws,batches,capacity,pixelRatio,viewport){
  let count=0;
  for(const draw of draws){
    if(!directCameraViews(draw))return null;
    count+=draw.source.nodeViews.length;
    if(count>capacity)return null;
  }
  if(!count)return null;
  const expanded=[],drawViewports=[];
  if(batches){
    for(const batch of batches)for(const draw of batch.draws){
      expanded.push(draw);drawViewports.push(batch.viewport);
    }
  }else for(const draw of draws)for(const view of draw.source.nodeViews){
    // Missing rectangles inherit earlier state. Keep the original span path
    // for those and for zero-area views, which issue no draw.
    if(!view.viewport)return null;
    const physical=view.viewport.map(n=>Math.floor(n*pixelRatio));
    if(!physical[2]||!physical[3])return null;
    physical.push(viewport?.[4]??0,viewport?.[5]??1);
    expanded.push({...draw,nodeUniforms:view.uniforms});drawViewports.push(physical);
  }
  return {draws:expanded,drawViewports,renderBundles:false};
}

// Unlit fixed meshes carry their entire camera dependence in the packed clip
// matrix. Keep sprites, per-view fog, lights and other receivers on spans.
function unlitViewPass(draws,views,sourceLayers){
  if(!draws.length||views.some(v=>v.fog||!v.viewport?.[2]||!v.viewport[3])||
     draws.some(({source:item,receiveShadow,receiveEnvironment})=>!item||item.nodeProgram||item.program||
       item.object.isSprite||receiveShadow||receiveEnvironment||item.desc.some(d=>d.options.shading!=='unlit')))return null;
  const expanded=[],drawViewports=[],drawViewProjections=[];
  let sourceCount=0,previous;
  for(const draw of draws){
    for(const view of views)if(sourceLayers(draw.source.object,view.camera)){
      expanded.push(draw);drawViewports.push(view.viewport);drawViewProjections.push(view.viewProjection);
      if(previous!==draw.source)sourceCount++;
    }
    previous=draw.source;
  }
  return {draws:expanded,drawViewports,drawViewProjections,renderBundles:false,sourceCount};
}

// One partially occupied culling workgroup can still require two complete
// depth reductions. Prefer direct rendering for a small geometry list at
// high pixel density. This is a work estimate, not a timing threshold.
function preferDirectDraws(draws,depth){
  if(draws.length>=64)return false;
  let elements=0;
  for(const draw of draws)elements+=draw.count*(draw.source?.hizInstances?.instanceCount??draw.instanceCount??1);
  return elements*2<depth.width*depth.height;
}

export function createThreeProgramBackgroundBox(three){
  const shader=three.ShaderLib.backgroundCube;
  const box=new three.Mesh(new three.BoxGeometry(1,1,1),new three.ShaderMaterial({name:'BackgroundCubeMaterial',uniforms:three.UniformsUtils.clone(shader.uniforms),
    vertexShader:shader.vertexShader,fragmentShader:shader.fragmentShader,side:three.BackSide,depthTest:false,depthWrite:false,fog:false,allowOverride:false}));
  box.geometry.deleteAttribute('normal');box.geometry.deleteAttribute('uv');
  box.onBeforeRender=function(renderer,scene,camera){this.matrixWorld.copyPosition(camera.matrixWorld);};
  Object.defineProperty(box.material,'envMap',{get(){return this.uniforms.envMap.value;}});
  return box;
}

export async function createGpuThreeScene(device,scene,{
  three, textures=new Map(), autoTextures=true, texture:textureOptions={}, textureState={}, renderer:renderOptions={}, geometry:geometryOptions={},
  maxNodes=16384,maxGeometries=256,maxBindings=1024,maxGeometryBytes=128*1024*1024,sortObjects=true,
  maxInstanceMeshes=256,maxInstanceBytes=128*1024*1024,batchDisjointViews,
  deformation:deformationOptions={},maxDeformedMeshes=256,maxDeformationBytes=128*1024*1024,shadow=null,environment=null,background=null,fog=null,clipping=null,textureTransforms=false,alphaMaps=false,signal,
  program:programSupport=null,overrideMaterial:initialOverride=undefined,nodeFrame:initialNodeFrame=null,backgroundState:initialBackgroundState=undefined,
  materialFrame:initialMaterialFrame=null,excludedObjects:initialExcludedObjects=null,sourceAttributeCallbacks=true,instanceHistory=null,fullscreenPass=false,autoHiZ=false,
}={}) {
  if(three?.REVISION!=='186'||typeof three.Matrix4!=='function'||typeof three.Frustum!=='function'||
      typeof three.Mesh!=='function'||!(scene instanceof three.Object3D))fail('SOURCE','Supply the pinned r186 module and an Object3D root');
  if(typeof sourceAttributeCallbacks!=='boolean')fail('OPTIONS','Expected a boolean source attribute callback profile');
  // Keep non-Scene program defaults private, as in WebGLRenderer._emptyScene.
  // Constructing a Scene for a fullscreen quad emits a spurious DevTools event
  // and advances public Object3D IDs. Traversal and callbacks still use root.
  const root=scene;
  if(root.isScene!==true)scene={
    background:null,environment:null,fog:null,overrideMaterial:null,
    backgroundBlurriness:0,backgroundIntensity:1,environmentIntensity:1,
    backgroundRotation:three.Euler&&new three.Euler(),environmentRotation:three.Euler&&new three.Euler(),
  };
  // A pass may capture only the override selector while keeping source objects,
  // callbacks, geometry and textures live. Never rewrite the caller's Scene
  // across an asynchronous preparation boundary.
  let passOverride=initialOverride===undefined?scene.overrideMaterial:initialOverride;
  // Native graphs arrive as call-time draw packets from the facade. Preparation
  // consumes descriptors only; it never replays NodeFrame updates or reads later
  // values from the application's UniformNodes.
  let passNodeFrame=initialNodeFrame;
  const maxNodeDraws=renderOptions.maxDraws??1024;
  let preparedNodeDraws=renderOptions.deferDrawArena?0:maxNodeDraws,prepareNodeDraws;
  // Native facade calls may wait for preparation after a retained helper has
  // restored the public scene. Keep this pass's background and environment here;
  // the source Scene itself and its callback identity remain untouched.
  let passBackgroundState=initialBackgroundState;
  const backgroundScene=()=>passBackgroundState??scene;
  const programScene=()=>passBackgroundState?.webglScene??scene;
  const sourceEnvironment=()=>passBackgroundState&&Object.hasOwn(passBackgroundState,'environment')?passBackgroundState.environment:programScene().environment;
  // Fixed materials use per-request value views, while caches, disposal and
  // source-visible draw identities continue to use the original materials.
  let passMaterialFrame=initialMaterialFrame;
  let passExcludedObjects=initialExcludedObjects;
  const capturedInstance=o=>passMaterialFrame?.instanceFrame?.objects.get(o)??o;
  const trimAllowed=o=>passMaterialFrame?.instanceFrame?.trimInstances?.has(o) ||
    Object.getOwnPropertyDescriptor(o,'frustumCulled')?.value===true;
  const materialState=m=>passMaterialFrame?.materials.get(m)??m;
  const wireframeMaterial=m=>passMaterialFrame?.instanceFrame?.wireframes?.get(m)??materialState(m)?.wireframe===true;
  const sourceMaterial=o=>passMaterialFrame?.objects.has(o)?passMaterialFrame.objects.get(o):
    passNodeFrame?.materialArrays?.get(o)??o.material;
  // Queued private meshes inherit live .material. Lighting must see the
  // accepted values too, including panels outside the camera frustum.
  const roomMaterial=o=>materialState(passMaterialFrame?.instanceFrame?.roomOnly?.get(o)??sourceMaterial(o));
  const sourceMaterials=o=>{const m=sourceMaterial(o);return Array.isArray(m)?m:[m];};
  const colorMaterial=m=>m&&materialState(m).allowOverride===true&&passOverride!==null?passOverride:m;
  const colorPhaseEnabled=(original,object)=>{
    const phases=passNodeFrame?.phases;
    if(!phases)return true;
    // Projection has already visited the public material. When both lists
    // agree, a queued copy needs no second transmission or backdrop lookup.
    if(phases.opaque===phases.transparent)return phases.opaque!==false;
    if(fixedGeometry(object)?.vertexProgram)return true;
    const state=materialState(original);
    const bimodalHashed=hashedAlphaKindOf(state)==='bimodal-blend';
    const transparent=!bimodalHashed&&(state?.transparent===true||state?.transmission>0||state?.transmissionNode?.isNode===true||state?.backdropNode?.isNode===true);
    return phases[transparent?'transparent':'opaque']!==false;
  };
  const colorMaterials=o=>sourceMaterials(o).filter(m=>colorPhaseEnabled(m,o)||shadowEnabled&&o.castShadow).map(colorMaterial).map(materialState);
  // Pinned AO passes restore hidden points/lines immediately after render(), and
  // offscreen target passes (e.g. Reflector/Refractor/CubeCamera) hide self-sampling
  // meshes before invoking render(). Their accepted exclusions follow the same
  // admission and traversal path as native node packets without mutating source objects.
  const excludedNodeObject=o=>passNodeFrame?.excludedObjects?.has(o)===true||passMaterialFrame?.excludedObjects?.has(o)===true||passExcludedObjects?.has(o)===true;
  const bundledNodeObject=o=>passNodeFrame?.bundleObjects?.has(o)===true;
  const capturedNodeLight=o=>passNodeFrame?.nativeLights?.has(o)===true;
  // A captured fixed vertex program already selected its material. Scanning
  // the queued copy again can invoke a getter on the wrong receiver.
  const capturedNodeObject=o=>passNodeFrame&&(passNodeFrame.objects.has(o)||
    !fixedGeometry(o)?.vertexProgram&&colorMaterials(o).some(hasThreeNodeProgram));
  // Ordinary facade draws can retain raw attribute history before entering the
  // queue. Public geometry identities stay intact; only GPU inputs use the
  // captured view. A null selection was culled or excluded at source capture.
  const fixedGeometry=o=>passNodeFrame?.fixedGeometries?.get(o);
  const executionGeometry=source=>passMaterialFrame?.instanceFrame?.geometryView?.(source)??instanceHistory?.geometryView?.(source)??source;
  const executionInstance=object=>instanceHistory?.instanceView?.(object)??object;
  const fixedObject=o=>fixedGeometry(o)?.object??o;
  const sourceChildren=o=>passNodeFrame?.sceneHierarchy?.get(o)??passNodeFrame?.capturedHierarchy?.get(o)??passNodeFrame?.fixedScene?.hierarchy.get(o)??passMaterialFrame?.instanceFrame?.hierarchy.get(o)??o.children;
  const sourceOrder=o=>passNodeFrame?.fixedScene?.states.get(o)?.renderOrder??passMaterialFrame?.instanceFrame?.orders.get(o)??o.renderOrder;
  const sourceLayers=(o,camera)=>{
    const state=passNodeFrame?.fixedScene?.states.get(o);
    const mask=state?.layers??passMaterialFrame?.instanceFrame?.layers.get(o);
    return mask!==undefined?(mask&camera.layers.mask)!==0:o.layers.test(camera.layers);
  };
  const spriteCount=o=>threeSpriteCount(fixedObject(o));
  // Native packets already select one side and one binding. Other routes
  // still expand double-sided materials and repeated sprites here.
  const drawsPerView=item=>item.nodeProgram?1:item.bindings.length*(item.object.isSprite&&!item.program?spriteCount(item.object):1);
  const sourceGeometry=o=>fixedGeometry(o)?.source??o.geometry;
  if(!(textures instanceof Map)||typeof sortObjects!=='boolean'||typeof autoTextures!=='boolean')fail('OPTIONS','Expected a texture binding Map and boolean texture/sorting options');
  if(!textureOptions||typeof textureOptions!=='object'||Array.isArray(textureOptions))fail('OPTIONS','Expected texture ownership options');
  for(const key of Object.keys(textureOptions))if(!['maxTextureBytes','maxTextures','maxPixels','label','minAnisotropy','visualConditioning'].includes(key))fail('OPTIONS',`Unsupported texture option: ${key}`);
  integer(maxNodes,1,1048576,'node capacity');integer(maxGeometries,1,65536,'geometry capacity');
  integer(maxBindings,1,32768,'material binding capacity');integer(maxGeometryBytes,1,Number.MAX_SAFE_INTEGER,'geometry budget');
  integer(maxInstanceMeshes,1,65536,'instance mesh capacity');integer(maxInstanceBytes,1,Number.MAX_SAFE_INTEGER,'instance budget');
  if(renderOptions.format===null||renderOptions.indirectLights===false||renderOptions.threeLights===false||
      (renderOptions.maxMeshes!==undefined&&renderOptions.maxMeshes!==2*maxBindings))
    fail('OPTIONS','Source scenes require color, source light profiles and two preparation slots per binding');
  for(const key of Object.keys(geometryOptions))if(!['maxAttributes','label'].includes(key))fail('OPTIONS',`Unsupported geometry option: ${key}`);
  if(!deformationOptions||typeof deformationOptions!=='object'||Array.isArray(deformationOptions))fail('OPTIONS','Expected deformation limits');
  deformationOptions={...deformationOptions};
  for(const key of Object.keys(deformationOptions))if(!['maxVertices','maxJoints','maxMorphTargets','maxComponents'].includes(key))fail('OPTIONS',`Unsupported deformation option: ${key}`);
  integer(maxDeformedMeshes,1,65536,'deformed mesh capacity');integer(maxDeformationBytes,1,Number.MAX_SAFE_INTEGER,'deformation budget');
  if(signal!==undefined&&(!signal||typeof signal.aborted!=='boolean'||typeof signal.addEventListener!=='function'||
      typeof signal.removeEventListener!=='function'))fail('OPTIONS','Expected AbortSignal');
  if(fog!==null&&(!fog||typeof fog!=='object'||Array.isArray(fog)||Object.keys(fog).length))
    fail('OPTIONS','Expected empty source fog options or null');
  if(typeof textureTransforms!=='boolean'||(renderOptions.textureTransforms!==undefined&&renderOptions.textureTransforms!==textureTransforms))
    fail('OPTIONS','renderer.textureTransforms must agree with the boolean source textureTransforms option');
  if(typeof alphaMaps!=='boolean'||(renderOptions.alphaMaps!==undefined&&renderOptions.alphaMaps!==alphaMaps))
    fail('OPTIONS','renderer.alphaMaps must agree with the boolean source alphaMaps option');
  const uvApi=textureTransforms?await import('./three_scene_uv.mjs'):null;
  const clippingEnabled=clipping!==null;
  const maxClippingPlanes=integer(renderOptions.maxClippingPlanes??8,1,64,'clipping plane capacity');
  if(renderOptions.clipping!==undefined&&renderOptions.clipping!==clippingEnabled)
    fail('OPTIONS','renderer.clipping must agree with the source clipping:{} option');
  if(clippingEnabled&&(!clipping||typeof clipping!=='object'||Array.isArray(clipping)))
    fail('OPTIONS','Expected source clipping controls or null');
  const clippingApi=clippingEnabled?await import('./animation_clipping.mjs'):null;
  const fogEnabled=fog!==null;
  if(renderOptions.fog!==undefined&&renderOptions.fog!==fogEnabled)
    fail('OPTIONS','renderer.fog must agree with the source fog:{} option');
  // Disabled packages do not import the optional native fog dependency graph.
  const fogApi=fogEnabled?await import('./three_fog.mjs'):null;
  if(shadow!==null&&(!shadow||typeof shadow!=='object'||Array.isArray(shadow)))fail('OPTIONS','Expected shadow options or null');
  for(const key of Object.keys(shadow??{}))if(!['maxBytes','blend','filter','texelSnap','staticCache','csm3','csm3Size','csm3Lambda','csm3LightSize','csm3Temporal','csm3MaxDistance','stagingMode','rendererShadowMapEnabled'].includes(key))fail('OPTIONS',`Unsupported source shadow option: ${key}`);
  // A renderer with shadowMap disabled deliberately ignores dormant source
  // flags. A standalone bridge without shadow configuration still rejects them.
  const shadowDisabled=shadow?.rendererShadowMapEnabled===false&&(shadow.stagingMode??'none')==='none';
  const shadowEnabled=shadow!==null&&!shadowDisabled,shadowBlend=shadow?.blend??'reject',maxShadowBytes=shadow?.maxBytes??64*1024*1024;
  const shadowFilter=shadow?.filter??'vogel5',shadowTexelSnap=shadow?.texelSnap??false,shadowStaticCache=shadow?.staticCache??false;
  const shadowCsm3=shadow?.csm3??false,shadowCsm3Size=shadow?.csm3Size??1024,shadowCsm3Lambda=shadow?.csm3Lambda??0.72;
  const shadowCsm3LightSize=shadow?.csm3LightSize??2.0,shadowCsm3Temporal=shadow?.csm3Temporal??true,shadowCsm3MaxDistance=shadow?.csm3MaxDistance;
  const shadowStagingMode=shadow?.stagingMode??'none';
  const shadowSpotLayers=shadowEnabled&&!shadowCsm3&&shadowStagingMode!=='none'&&renderOptions.visualQuality?.spotLayers===true;
  if(!['none','shadows','full','ground'].includes(shadowStagingMode))fail('OPTIONS',`Unsupported shadow stagingMode: ${shadowStagingMode}`);
  const shadowRendererMapEnabled=shadow?.rendererShadowMapEnabled??(shadowStagingMode==='none');
  if(!['reject','skip'].includes(shadowBlend))fail('OPTIONS','Shadow blend policy must be reject or skip');
  if(!['pcf3x3','vogel5','pcss'].includes(shadowFilter))fail('OPTIONS',`Unsupported source shadow filter: ${shadowFilter}`);
  if(typeof shadowTexelSnap!=='boolean')fail('OPTIONS','Shadow texelSnap must be boolean');
  if(typeof shadowStaticCache!=='boolean')fail('OPTIONS','Shadow staticCache must be boolean');
  if(typeof shadowCsm3!=='boolean')fail('OPTIONS','Shadow csm3 must be boolean');
  integer(maxShadowBytes,1,Number.MAX_SAFE_INTEGER,'shadow budget');
  if(shadowEnabled&&renderOptions.shadows===false)fail('OPTIONS','Source shadows require receiver pipelines');
  // Keep ordinary source-scene packages independent of this optional module.
  const hashedAlphaEnabled=renderOptions.visualQuality?.hashedAlpha===true;
  const surfaceLight=renderOptions.visualQuality?.surfaceLight;
  const studioFootprint=renderOptions.visualQuality?.studioFootprint;
  // Only world direction and the cloud inputs affect the one-entry
  // estimate. Camera, clear color, light and IBL stay live each frame.
  const solarCache={};
  // Bound automatic recognition to three resident panels per candidate.
  // Keep their world-space row stable when the camera moves or pans up.
  let paneSample,paneLocal,paneMatrix;
  function windowRows(item){
    const g=item.studioShape;
    if(!g?.positionBounds || !((item.geometry.type==='BoxGeometry'&&g.vertexCount===24&&g.indexCount===36)||
        (item.geometry.type==='PlaneGeometry'&&g.vertexCount===4&&g.indexCount===6)))return null;
    paneSample??=new Float32Array(48);
    if(!item.studioInstance.copyPrimaryFloats?.(paneSample))return null;
    const box=g.positionBounds(0,1,0);
    if(!box||Math.abs(box.y)>.001)return null;
    paneLocal??=new three.Matrix4();paneMatrix??=new three.Matrix4();
    let height,low=Infinity,high=-Infinity;
    for(let i=0;i<3;i++){
      paneLocal.fromArray(paneSample,16*i);
      const e=paneMatrix.multiplyMatrices({elements:item.paneWorld},paneLocal).elements;
      const h=Math.abs(e[5])*box.dy;
      const x=Math.hypot(e[0],e[2])*box.dx,z=Math.hypot(e[8],e[10])*box.dz;
      const w=Math.max(x,z);
      if(!(h>.42&&h<2.2&&w>.26&&w<2.6&&Math.min(x,z)<Math.min(.17,.19*Math.min(h,w)))||
         Math.abs(e[1])+Math.abs(e[9])+Math.abs(e[4])+Math.abs(e[6])>.001||
         (i&&Math.abs(h-height)>.015*height))return null;
      height??=h;
      low=Math.min(low,e[13]);high=Math.max(high,e[13]);
    }
    return {height,shopRow:high-low>2*height?low:null};
  }
  const roomLighting=surfaceLight && !surfaceLight.singlePlane;
  const assetAo=renderOptions.visualQuality?.forwardStudio===true && !roomLighting && !renderOptions.mrtGbuffer;
  if(assetAo)renderOptions={...renderOptions,visualQuality:{...renderOptions.visualQuality,dracoOcclusion}};
  const surfaceSignature=(shape,topology)=>{
    // Deformation signatures are identity tokens. Only extend the static
    // layout string when a private occlusion stream is actually bound.
    const signature=stripSignature(shape,topology);
    return assetAo && hasDracoOcclusion(shape.source)?signature+'|asset-ao':signature;
  };
  const internalReversedZ=renderOptions.visualQuality?.internalReversedZ===true&&!programSupport;
  const REVERSED_DEPTH_COMPARE=Object.freeze({less:'greater','less-equal':'greater-equal',greater:'less','greater-equal':'less-equal'});
  const fixedLightCapacity=renderOptions.visualQuality?.clusters?.FORWARD_LIGHTS??8;
  let hashedAlphaTaaActive=hashedAlphaEnabled&&renderOptions.visualQuality?.taaEnabled!==false;
  let lastHashedAlphaStats=hashedAlphaEnabled?Object.freeze({hashedAlphaMaskDraws:0,hashedAlphaBimodalDraws:0}):null;
  const shadowApi=(shadowEnabled||hashedAlphaEnabled)?await import('./three_shadows.mjs'):null;
  const shadowPalette=shadowEnabled&&renderOptions.fixedMaterials?.length?{}:undefined;
  const hashedAlphaKindOf=(m,taaOn=hashedAlphaTaaActive)=>{
    if(!hashedAlphaEnabled||!shadowApi||!m)return null;
    // The mask path requires a cutoff, and only transparent draws can
    // be promoted from blending. Neither applies to ordinary opaque paint.
    if(m.transparent===false&&m.alphaTest===0)return null;
    const cls=shadowApi.classifyHashedAlphaMaterial(m,three,{
      enabled:true,
      taaActive:taaOn,
      alphaTextureComponent:programRoute()?'g':'r',
    });
    return cls.mode==='none'?null:cls.mode;
  };
  let shadowOwner=null,pendingShadow=null,casters=new Map(),shadowStats=null,interiorOcclusionGuardActive=false,lastStagingPlan=null;
  if(environment!==null&&(!environment||typeof environment!=='object'||Array.isArray(environment)))fail('OPTIONS','Expected environment options or null');
  const environmentOptions=Object.freeze({...environment});
  for(const key of Object.keys(environmentOptions))if(!['maxBytes','maxPixels','size','diffuseSize','lutSize','samples','maxSampleWork','autoIbl','autoIblIntensity','scattering','foldFlatAmbient','indirectAlbedoCap','presetName','skyBackdrop','isCompositedAlpha','backgroundLighting'].includes(key))
    fail('OPTIONS',`Unsupported source environment option: ${key}`);
  const environmentEnabled=environment!==null,maxEnvironmentBytes=environmentOptions.maxBytes??128*1024*1024;
  const autoIblMode=environmentOptions.autoIbl??'none';
  if(!['auto','none','studio-softbox','sky-dome','twilight','nocturnal'].includes(autoIblMode))fail('OPTIONS',`Unsupported autoIbl mode: ${autoIblMode}`);
  const autoIblIntensity=environmentOptions.autoIblIntensity??1.0;
  if(typeof autoIblIntensity!=='number'||!Number.isFinite(autoIblIntensity)||autoIblIntensity<0)fail('OPTIONS','Invalid autoIblIntensity');
  const envScattering=environmentOptions.scattering??'single';
  if(!['single','multiple'].includes(envScattering))fail('OPTIONS',`Unsupported environment scattering: ${envScattering}`);
  const foldFlatAmbient=environmentOptions.foldFlatAmbient===true&&autoIblMode!=='none';
  const indirectAlbedoCap=environmentOptions.indirectAlbedoCap??(autoIblMode!=='none'?0.85:1.0);
  const envPresetName=environmentOptions.presetName??(autoIblMode==='sky-dome'||autoIblMode==='twilight'?'cinematic':'studio');
  const envSkyBackdrop=environmentOptions.skyBackdrop===true;
  const envCompositedAlpha=environmentOptions.isCompositedAlpha===true;
  integer(maxEnvironmentBytes,1,Number.MAX_SAFE_INTEGER,'environment budget');
  if(environmentEnabled&&renderOptions.environment===false)fail('OPTIONS','Source environments require IBL pipelines');
  const environmentApi=environmentEnabled?await import('./three_environment.mjs'):null;
  const computePmremApi=environmentEnabled&&autoIblMode!=='none'?await import('./gpu_compute_pmrem.mjs'):null;
  const atmoLawApi=environmentEnabled&&autoIblMode!=='none'?await import('./visual_preset.mjs'):null;
  let environmentOwner=null,pendingEnvironment=null,autoIblOwner=null,pendingAutoIbl=null,autoIblBgSignature=null,lastFoldedAmbient=null,lastContinuousLaw=null;
  if(background!==null&&(!background||typeof background!=='object'||Array.isArray(background)))fail('OPTIONS','Expected background options or null');
  const backgroundOptions=Object.freeze({...background});
  for(const key of Object.keys(backgroundOptions))if(!['maxBytes','maxPixels','label'].includes(key))fail('OPTIONS',`Unsupported source background option: ${key}`);
  // Source program execution and the output transfer are independent. Offscreen
  // programs/backgrounds write linear values into their native attachment.
  const programBackgroundOwned=background!==null&&!!programSupport;
  const backgroundEnabled=background!==null&&!programBackgroundOwned,maxBackgroundBytes=backgroundOptions.maxBytes??128*1024*1024;
  integer(maxBackgroundBytes,1,Number.MAX_SAFE_INTEGER,'background budget');
  if(backgroundEnabled&&renderOptions.outputTransfer==='srgb')fail('OPTIONS','Texture background passes do not encode shader-side sRGB output');
  const backgroundApi=backgroundEnabled?await import('./three_background.mjs'):null;
  let backgroundOwner=null,pendingBackground=null,backgroundPasses=0,backgroundColorPasses=0;
  const sourceBackground=()=>{
    const selected=backgroundScene().background;
    return passNodeFrame?.phases?.opaque!==false&&!passNodeFrame?.background&&selected!=null&&!selected.isColor?selected:null;
  };
  const sourceFog=()=>passNodeFrame?.sceneFogNode||passNodeFrame?.sceneHierarchy?null:(scene.fog??null);
  const stencilAttachment=['depth24plus-stencil8','depth32float-stencil8'].includes(renderOptions.depthFormat);
  const sourceRaster=createThreeSceneRaster(three,{stencilAttachment,fail});
  const opaqueLayouts=new Map();
  const models=new Map([
    [three.MeshBasicMaterial.prototype,'unlit'],[three.MeshLambertMaterial.prototype,'lambert'],
    [three.MeshPhongMaterial.prototype,'phong'],[three.MeshToonMaterial.prototype,'toon'],
    [three.MeshStandardMaterial.prototype,'metallic-roughness'],
    ...['LineBasicMaterial','PointsMaterial','SpriteMaterial'].filter(name=>typeof three[name]==='function').map(name=>[three[name].prototype,'unlit']),
    // Node-material classes of the WebGPU build with every node slot null are the
    // same shading models: the source WebGPU renderer converts the classic
    // materials into exactly these classes. Any assigned node fails explicitly.
    ...[['MeshBasicNodeMaterial','unlit'],['MeshLambertNodeMaterial','lambert'],['MeshPhongNodeMaterial','phong'],
      ['MeshToonNodeMaterial','toon'],['MeshStandardNodeMaterial','metallic-roughness'],['LineBasicNodeMaterial','unlit'],
      ['PointsNodeMaterial','unlit'],['SpriteNodeMaterial','unlit'],['MeshPhysicalMaterial','metallic-roughness'],['MeshPhysicalNodeMaterial','metallic-roughness'],
      ['MeshNormalMaterial','normal'],['MeshNormalNodeMaterial','normal'],
      ['MeshMatcapMaterial','matcap'],['MeshMatcapNodeMaterial','matcap']].filter(([name])=>typeof three[name]==='function').map(([name,model])=>[three[name].prototype,model]),
  ]);
  const geometries=new Map(),instances=new Map(),materials=new Map(),deformations=new Map();
  const hizBoxes=new WeakMap();
  let hizMatrices;
  function hizLocalBox(shape){
    if(shape?.primaryRevision===undefined||!shape.positionBounds)return null;
    const {primaryRevision,indexRevision,indexBuffer,signature:layout,vertexCount,indexCount}=shape;
    const vertex=shape.vertexBuffers[0],cached=hizBoxes.get(vertex);
    if(cached&&cached.primaryRevision===primaryRevision&&cached.indexRevision===indexRevision&&
        cached.indexBuffer===indexBuffer&&cached.layout===layout&&
        cached.vertexCount===vertexCount&&cached.indexCount===indexCount)return cached;
    // Keep just the box, not the per-block scratch for projected heights.
    const local=shape.positionBounds(0,1,0);
    if(!local)return null;
    const {x,y,z,dx,dy,dz}=local;
    const box={x,y,z,dx,dy,dz,primaryRevision,indexRevision,indexBuffer,layout,vertexCount,indexCount};
    hizBoxes.set(vertex,box);
    return box;
  }
  const pendingDeformations=new Set(),deformationLifetime=new AbortController();
  // The camera's scenes share residency, but each keeps its own bindings.
  // Leave a prior bridge's set intact until its replacement succeeds.
  let textureOwner=textureState.owner,textureScan=null,shadowMoments=null,frameTextures=null;
  const bridgeTextures=textureState.bindings;
  let retainedTextures=new Set(),usingTextures=false;
  if(bridgeTextures)for(const [prepared,owned] of bridgeTextures)if(prepared.scene===root)retainedTextures=owned;
  function retainTextures(owned){
    retainedTextures=owned;
    bridgeTextures?.set(bridge,owned);
    textureOwner?.retain(owned,bridgeTextures);
  }
  const batchHistoryBuffers=new Map();
  let batchHistoryBytes=0,batchHistoryValidation=Promise.resolve(),passBatchHistory=null;
  let programShadowMode=false,programShadowSticky=false,preparedShadowMode=false,programShadowOwner=null,programLightMode=false,nativeLightMode=false;
  let preparedShadowOnly=false;
  let programTransmissionMode=false,transmissionOwner=null,programViewportSize=null,transmissionCamera=null,transmissionView=null;
  let waterTransmission=null;
  let opaqueTransmission=null;
  const conditioningHints=textureOptions.visualConditioning===true?new Map():null;
  const separateVariance=!!conditioningHints && renderOptions.visualQuality?.forwardStudio===true &&
    renderOptions.visualQuality.specularAA==='kaplanyan-hill' && !renderOptions.mrtGbuffer;
  // A normal can arrive later, or two materials can start agreeing on
  // its strength. Record alpha eligibility at upload, independently of
  // whether the current consumers agree to use the derived mips.
  const roughnessSources=separateVariance?new Set():null;
  const cutoutSources=conditioningHints&&new Map();
  const textureUses={hints:conditioningHints,roughness:roughnessSources,cutouts:cutoutSources,inputs:null};
  function selectTextures(frame){
    textureUses.inputs=frame?.dataMaps;
    textureState.current=textureUses;
  }
  // One Source can back several public maps. Incompatible uses must agree
  // on ordinary mip generation, regardless of material traversal order.
  const conditioningSources=conditioningHints&&new Map();
  function resetConditioningUses(){
    conditioningHints?.clear();conditioningSources?.clear();roughnessSources?.clear();cutoutSources?.clear();
  }
  function registerConditioningUse(t,hint){
    if(!t?.isTexture)return;
    const source=textureOwner?textureOwner.conditioningSource(t):t.source;
    if(!source)return;
    const old=conditioningHints.get(t);
    if(old!==undefined){
      if(!old||hint&&old.kind===hint.kind&&old.alphaTest===hint.alphaTest&&old.normalTexture===hint.normalTexture)
        return source;
      hint=null;
    }
    // UV transforms do not affect a cutout's stored texels. A clone with
    // the same cutoff can use the same chain. Track the group only once a
    // clone appears so a later conflicting use can revoke every member.
    const owners=conditioningSources.get(source);
    if(owners===undefined)conditioningSources.set(source,t);
    else if(owners===null)hint=null;
    else if(owners!==t){
      const group=Array.isArray(owners);
      const first=conditioningHints.get(group?owners[0]:owners);
      if(hint?.kind==='alpha-cutout'&&first?.kind===hint.kind&&first.alphaTest===hint.alphaTest){
        if(group)owners.push(t);else conditioningSources.set(source,[owners,t]);
      }else{
        if(group)for(const owner of owners)conditioningHints.set(owner,null);
        else conditioningHints.set(owners,null);
        conditioningSources.set(source,null);
        hint=null;
      }
    }
    conditioningHints.set(t,hint);
    return source;
  }
  function registerConditioningHints(m,object){
    if(!roomLighting && !passMaterialFrame?.roomMasks && (m.emissiveMap || m.isMeshBasicMaterial && m.map))
      textureState.rememberEmitter?.(object,m);
    // The upload owner consumes WebGL ranges before room capture. Preserve
    // the requested rows without acknowledging any upload on its behalf.
    if(surfaceLight && programSupport){
      const masks=passMaterialFrame?.roomMasks;
      if(m.map?.updateRanges?.length && !masks?.has(m.map))surfaceLight.captureMapRows(m.map);
      if(m.emissiveMap?.updateRanges?.length && !masks?.has(m.emissiveMap))surfaceLight.captureMapRows(m.emissiveMap);
    }
    if(m.map?.isTexture){
      // A single texture cutoff only describes a hard mask with no other
      // alpha input. One material can be shared by RGB and RGBA geometries.
      const cutout=m.alphaTest>0&&m.alphaTest<=1&&!m.alphaMap&&!m.transparent&&m.opacity===1&&
        !m.vertexColors&&!m.alphaToCoverage&&!m.alphaHash;
      // A later material edit can enable alpha testing without a new upload.
      // Keep an active cutout request even if an ordinary alias follows it.
      const source=registerConditioningUse(m.map,cutout?{kind:'alpha-cutout',alphaTest:m.alphaTest}:null);
      if(source&&(cutout||!cutoutSources.has(source)))cutoutSources.set(source,cutout);
    }
    if(m.isMeshMatcapMaterial||m.isMeshMatcapNodeMaterial)registerConditioningUse(m.matcap,null);
    const normal=m.normalMap;
    // Variance from unscaled normal texels is invariant to axis reflection,
    // but not to changes in normal strength, including disabling the map.
    // The upload owner checks the actual sampled orientations and mip chains.
    const paired=m.roughnessMap?.isTexture&&normal?.isTexture&&
      m.normalMapType===three.TangentSpaceNormalMap&&Math.abs(m.normalScale?.x)===1&&Math.abs(m.normalScale?.y)===1;
    const roughSource=registerConditioningUse(m.roughnessMap,paired?{kind:'toksvig-roughness',normalTexture:normal,separateVariance}:null);
    if(roughSource)roughnessSources?.add(roughSource);
    registerConditioningUse(normal,paired?{kind:'normal'}:null);
    if(m.metalnessMap!==m.roughnessMap)registerConditioningUse(m.metalnessMap,null);
    for(const [name] of MAPS)if(name!=='map'&&name!=='normalMap'&&
      !(name==='aoMap'&&m.aoMap===m.roughnessMap))registerConditioningUse(m[name],null);
    if(m.isMeshPhysicalMaterial){
      for(const [name] of COAT_MAPS)registerConditioningUse(m[name],null);
      for(const [name] of PHYSICAL_SPECULAR_MAPS)registerConditioningUse(m[name],null);
    }
  }
  const studioMaps=renderOptions.visualQuality?.forwardStudio===true;
  const webgpuMaps=studioMaps&&!programSupport;
  const mapVariant=(object,m)=>webgpuMaps&&!textureScan&&object&&m&&textureOwner?
    textureOwner.mapVariant(object,m,materialState(m),passMaterialFrame?.mapLifetimes?.get(m)):'';
  function roomSamplers(object){
    const m=sourceMaterial(object);
    return textureOwner?.mapSamplers(object,m,materialState(m),passMaterialFrame?.mapLifetimes?.get(m));
  }
  const ownedTextures=()=>textureOwner??=textureState.owner??=createGpuThreeTextures(device,{...textureOptions,three,webglVersioning:!!programSupport,
    ...textureReaders(textureState,conditioningHints),watchMap:textureState.watchMap,webgpuMaps,webglInfo:textureState.webglInfo});
  const textureBindings=createThreeTextureBindings(device,{
    three,textures,autoTextures,ownedTextures,fail,
    webglDataHook:programSupport && textureState.watchMap ?
      t=>textureUses.inputs?.has(t) || busy && !preparing && !passMaterialFrame : null,
    get textureScan(){return textureScan;},
    get frameTextures(){return frameTextures;},
    get pendingTextures(){return pendingTextures;},
  });
  // live() and the byte budgets run once per prepared draw. Geometry, program
  // and instance residencies this scene creates report their byte changes and
  // failure to these accounts; every removal from those collections disposes
  // the residency (zero bytes), so an account equals a scan of its collections.
  // A residency without this scene's account, or any failure, uses the scan.
  const geometryAccount=createGpuResidencyAccount(),instanceAccount=createGpuResidencyAccount();
  let scanResidency=false;
  const held=(account,gpu)=>{if(!account.holds(gpu))scanResidency=true;return gpu;};
  const anyFailed=collection=>{for(const g of collection)if(g.failed)return true;return false;};
  const anyProgramFailed=()=>{for(const m of programGeometries.values())if(anyFailed(m.values()))return true;return false;};
  const residencyFailed=()=>(scanResidency||geometryAccount.failed||instanceAccount.failed)&&
    (anyFailed(geometries.values())||anyProgramFailed()||anyFailed(instances.values()));
  const resourceFailed=()=>!!renderer?.failed||!!textureOwner?.failed||!!shadowOwner?.failed||!!pendingShadow?.failed||!!environmentOwner?.failed||!!pendingEnvironment?.failed||!!autoIblOwner?.failed||!!pendingAutoIbl?.failed||!!backgroundOwner?.failed||!!pendingBackground?.failed||
    residencyFailed()||anyFailed(deformations.values())||anyFailed(pendingDeformations);
  let programTargetSize=null;
  // Native node draws the last preparation left out, kept for later passes: entry -> preparations since drawn.
  let retired=new Map();
  let sourcePrimitives=null;
  let entries=[],lookup=new Map(),renderer,meshOwner,disposed=false,terminal=null,busy=false,preparing=false,prepareVersion=0,sourceDraws=0,logicalDraws=0,drawCalls=0,lastRenderMetadata=null,lastOpaqueShadowFrame=null;
  let nativeBundleBindings=new WeakMap();
  // End the owner's wait without claiming to cancel already-issued GPU work.
  // Renderer registration still retires its private resources if it resolves late.
  let rejectStopped;
  const stopped=new Promise((_,reject)=>{rejectStopped=reject;});stopped.catch(()=>{});
  const wait = work => waitForGpuWork(work, stopped);
  const vp=new three.Matrix4(),clip=new three.Matrix4(),frustum=new three.Frustum(),center=new three.Vector3();
  // One numeric row per fitted caster, independent of object identity.
  // Translation and local sphere edits always use the current values.
  let sunSpans=null;
  // Only the main visual canvas publishes motion history. Keep the previous
  // unjittered clip transform through any shadow, target or preparation work.
  let presentedMotion=null;
  const motionStreams=renderOptions.mrtGbuffer?new Map():null;
  // Instance streams have stable native identities. Preserve the GPU-visible
  // bytes after the draw. Fused deformers can retain their own output instead.
  function encodeMotionStreams(encoder,streams){
    let instanceBytesUsed=instanceBytes(),deformedBytesUsed=deformationBytes();
    for(const [object,entry] of streams){
      if(entry.deformer?.presentOutput)continue;
      const {source,instanced}=entry;
      const size=source.size;
      if(instanced?instanceBytesUsed+size>maxInstanceBytes:deformedBytesUsed+size>maxDeformationBytes)continue;
      if(instanced)instanceBytesUsed+=size;else deformedBytesUsed+=size;
      let buffer=motionStreams.get(object);
      if(!buffer||buffer.size!==size){
        buffer?.destroy();
        buffer=device.createBuffer({label:'f3d-previous-vertices',size,usage:32|8});
        motionStreams.set(object,buffer);
      }
      encoder.copyBufferToBuffer(source,0,buffer,0,size);
      entry.saved=buffer;
    }
  }
  // Program geometries: source -> attribute-layout key -> residency.
  const programGeometries=new Map();
  const programGpus=()=>[...programGeometries.values()].flatMap(m=>[...m.values()]);
  const sumBytes=(n,collection)=>{for(const g of collection)n+=g.bufferBytes;return n;};
  const geometryBytes=()=>{
    if(!scanResidency)return geometryAccount.bytes;
    let n=sumBytes(0,geometries.values());for(const m of programGeometries.values())n=sumBytes(n,m.values());return n;
  };
  const instanceBytes=()=>scanResidency?sumBytes(0,instances.values()):instanceAccount.bytes;
  // Meshes sharing source geometry share immutable deformer inputs; count those once.
  // Meshes sharing source geometry share immutable deformer inputs through this
  // token (see createGpuThreeDeformation's cache option); count those bytes once.
  const deformationInputs={};
  const deformationBytes=()=>(deformationInputs.bytes??0)+sumBytes(sumBytes(0,deformations.values()),pendingDeformations);
  function live(){
    if(disposed)fail('DISPOSED','Source scene bridge is disposed');if(terminal)throw terminal;
    if(resourceFailed()){
      terminal=new ThreeSceneError('DEVICE','A source-scene GPU resource failed');release();throw terminal;
    }
  }
  function release(){
    sunSpans=null;
    if(motionStreams){for(const buffer of motionStreams.values())buffer.destroy();motionStreams.clear();}
    presentedMotion=null;
    signal?.removeEventListener('abort',onAbort);
    deformationLifetime.abort();
    backgroundOwner?.dispose();pendingBackground?.dispose();backgroundOwner=null;pendingBackground=null;
    environmentOwner?.dispose();pendingEnvironment?.dispose();environmentOwner=null;pendingEnvironment=null;
    autoIblOwner?.dispose();pendingAutoIbl?.dispose();autoIblOwner=null;pendingAutoIbl=null;autoIblBgSignature=null;lastFoldedAmbient=null;
    pmremOwner?.dispose();pmremOwner=null;programShadowOwner?.dispose();programShadowOwner=null;transmissionOwner?.dispose();transmissionOwner=null;shadowOwner?.dispose();pendingShadow?.dispose();shadowOwner=null;pendingShadow=null;casters.clear();
    for(const entry of [...entries,...retired.keys()])entry.mesh.dispose();entries=[];retired.clear();lookup.clear();
    nativeBundleBindings=new WeakMap();
    for(const gpu of [...deformations.values(),...pendingDeformations])gpu.dispose();deformations.clear();pendingDeformations.clear();
    for(const [m,state] of materials)m.removeEventListener('dispose',state.listener);materials.clear();
    for(const gpu of geometries.values())gpu.dispose();geometries.clear();
    for(const gpu of programGpus())gpu.dispose();programGeometries.clear();
    for(const gpu of instances.values())gpu.dispose();instances.clear();renderer?.dispose();
    if(usingTextures){
      usingTextures=false;
      resetConditioningUses();
      if(bridgeTextures?.delete(bridge)&&textureOwner&&!textureOwner.disposed&&!textureOwner.failed)
        textureOwner.retain([],bridgeTextures);
      if(--textureState.users===0&&!bridgeTextures){
        textureState.owner?.dispose();
        textureState.owner=null;
      }
    }
    releaseBatchHistory();
    textureBindings.dispose();
  }
  function onAbort(){
    if(disposed||terminal)return;
    terminal=new ThreeSceneError('ABORTED','Source scene initialization or lifetime was aborted');
    rejectStopped(terminal);
    if(!busy||preparing)release();
  }
  function failed(error){
    if(resourceFailed()){terminal??=error;release();}
    throw error;
  }
  function trackMaterial(m){
    if(!materials.has(m)){
      if(materials.size>=2*maxBindings)fail('LIMIT','Source material identity capacity exceeded');
      const state={epoch:0,listener:null};
      state.listener=()=>{state.epoch++;for(const entry of [...entries,...retired.keys()])if(entry.material===m)entry.mesh.dispose();};
      materials.set(m,state);m.addEventListener('dispose',state.listener);
    }
    return materials.get(m).epoch;
  }
  const programDeformed=new WeakSet(),programHooked=new WeakSet(),programGeometries_=new WeakSet();
  // InstancedMesh.morphTexture (setMorphAt): r186 programs read per-instance
  // influences (USE_INSTANCING_MORPH); only the program route draws them.
  const instancedMorph=object=>object.isInstancedMesh===true&&object.morphTexture!=null&&programRoute();
  function geometryAdmission(g,object){
    // Admission only reads selectors. A live execution view mirrors exactly
    // these public fields and need not be installed for every culled object.
    const fixed=fixedGeometry(object),view=fixed?.geometry??passMaterialFrame?.instanceFrame?.geometryView?.(g)??g;
    // Captured effect passes retain the source morph-atlas generation and bone
    // palette. ShaderLib consumes those accepted inputs directly; rebuilding
    // deformation from later CPU attributes would lose source upload history.
    const captured=passMaterialFrame?.instanceFrame;
    if(programRoute()&&captured?.programDeformation&&captured.deformations.has(object))programDeformed.add(object);
    if(!(g instanceof three.BufferGeometry))fail('GEOMETRY','Expected source BufferGeometry');
    // InstancedBufferGeometry (renderInstances over geometry.instanceCount) draws through programs.
    if(view.isInstancedBufferGeometry){
      const list=colorMaterials(object);
      const programs=list.every(m=>m?.isShaderMaterial)||(programRoute()&&list.every(m=>!m||programCapable(m)));
      if(!programs&&!capturedNodeObject(object))fail('GEOMETRY','Expected source BufferGeometry');
      programGeometries_.add(g);
    }
    // Captured fixed views already proved rigid. A later geometry replacement
    // cannot redirect an accepted draw into the live deformation owner.
    const deformed=!fixed&&hasThreeDeformation(object);
    if(deformed&&!programDeformed.has(object)&&!programToneMapping()&&!programDepthMode()&&!capturedNodeObject(object)){
      try{inspectThreeDeformation(object,{...deformationOptions,three,sourceAttributeCallbacks});}
      catch(error){
        // WebGL surface: what the core deformer refuses, the object's ShaderLib
        // program skins/morphs itself (r186 shader path).
        const list=colorMaterials(object);
        if(!String(error?.code).startsWith('THREE_DEFORMATION_')||!programRoute()||!list.every(m=>!m||programCapable(m)))throw error;
        programDeformed.add(object);
      }
    }
    // Native projection already consumed this list. Neither its preparation
    // nor a single-material draw is a second source group selection.
    if(!passNodeFrame?.objects.has(object)&&Array.isArray(sourceMaterial(object))){
      const groups=fixed?.groups??passMaterialFrame?.instanceFrame?.projectedGroups?.get(object)??view?.groups;
      if(!Array.isArray(groups)||groups.length>maxNodes)fail('LIMIT','Geometry group capacity exceeded');
    }
    // WebGL callbacks (e.g. onUpload(disposeArray)) run at this bridge's upload
    // boundary. The native WebGPU source surface never reads this property.
    if(sourceAttributeCallbacks){
      // Extra vertex slots require a program that binds inputs by name.
      // Select all such geometries here, before the bounded preparation retries.
      const owners=new Set(),attributes=view.attributes;
      for(const name of Object.keys(attributes)){
        const a=attributes[name];
        owners.add(a.isInterleavedBufferAttribute?a.data:a);
        if(!deformed&&programRoute()&&!isFixedGeometryInput(name))programGeometries_.add(g);
      }
      const index=view.index,canCapture=instanceHistory?.canCaptureUploads?.();
      if(index)owners.add(index);
      for(const owner of owners){
        const callback=owner.onUploadCallback;
        if(typeof callback!=='function')fail('HOOK','Expected an attribute upload callback function');
        // A warm draw uploads after projection, too late for a callback to
        // observe the previous frame or affect the next projected geometry.
        if(!canCapture||owner===index)continue;
        const prototype=owner.isInterleavedBuffer?three.InterleavedBuffer.prototype:three.BufferAttribute.prototype;
        if(callback!==prototype.onUploadCallback&&!instanceHistory.isCurrent(owner))
          fail('PREPARE','Capture pending vertex uploads before drawing');
      }
    }
  }
  function instanceAdmission(object){
    if(typeof three.InstancedMesh!=='function'||!(object instanceof three.InstancedMesh))
      fail('OBJECT','Expected a source InstancedMesh from the supplied module');
    const shape=inspectInstanceAttributes(object);
    for(const a of [object.instanceMatrix,object.instanceColor])if(sourceAttributeCallbacks&&a&&a.onUploadCallback!==three.BufferAttribute.prototype.onUploadCallback){
      // The ordinary WebGL facade can still take its synchronous projection
      // snapshot before this warm draw issues any effects. An unchanged image
      // has no callback to deliver and can stay on the live path.
      if(instanceHistory?.projectGeometry&&typeof a.onUploadCallback==='function'){
        if(instanceHistory.isCurrent(a))continue;
        if(busy&&!preparing&&!passMaterialFrame)fail('PREPARE','Capture pending instance uploads before drawing');
      }
      fail('HOOK','Effectful instance upload callbacks require the explicit instance API');
    }
    return shape;
  }
  function graph(camera=programCamera){
    if(fogEnabled)fogApi.inspectThreeFog(sourceFog(),three);
    const nodes=[],seen=new Set(),stack=[root];
    while(stack.length){
      const object=capturedInstance(stack.pop());
      if(!(object instanceof three.Object3D)||seen.has(object)||!Array.isArray(object.children))fail('GRAPH','Expected an acyclic source hierarchy');
      seen.add(object);nodes.push(object);if(nodes.length>maxNodes)fail('LIMIT','Source node capacity exceeded');
      // Accepted bundle packets own this entire subtree, including children
      // removed or added while asynchronous pipeline preparation was pending.
      if(bundledNodeObject(object))continue;
      const children=sourceChildren(object);
      if(children.length+stack.length+nodes.length>maxNodes)fail('LIMIT','Source node capacity exceeded');
      for(let i=children.length-1;i>=0;i--)stack.push(children[i]);
      // Source projection skips hidden objects before touching render hooks,
      // materials or geometry. Keep hierarchy/capacity validation, while the
      // accepted native capture retains inherited visibility through any await.
      if(excludedNodeObject(object)||bundledNodeObject(object)||fixedGeometry(object)===null)continue;
      // The synchronous source lifecycle already admitted every native draw.
      // Scene after-hooks may have replaced its public geometry or callbacks;
      // only the retained bindings and upload leases belong to this request.
      if(passNodeFrame?.sceneHierarchy&&capturedNodeObject(object))continue;
      // Suppressed color lists retain hierarchy traversal and shadow casters,
      // but acquire no color material, geometry or upload work for this pass.
      const material=sourceMaterial(object);
      if(material&&!(Array.isArray(material)?material.some(m=>colorPhaseEnabled(m,object)):colorPhaseEnabled(material,object))&&!(shadowEnabled&&object.castShadow))continue;
      if(!fixedGeometry(object)&&(object.onBeforeRender!==three.Object3D.prototype.onBeforeRender||object.onAfterRender!==three.Object3D.prototype.onAfterRender)){
        // WebGL surface: program draws run the callbacks around each draw, in
        // draw order, as renderObject does; the core path never could.
        const list=colorMaterials(object);
        if(!capturedNodeObject(object)&&(!programRoute()||!(object.isMesh||object.isLine||object.isPoints)||!list.every(m=>!m||programCapable(m))))
          fail('HOOK','Custom render callbacks are not admitted by this source bridge');
        if(!capturedNodeObject(object))programHooked.add(object);
      }else programHooked.delete(object);
      if(object.isMesh){
        if(Array.isArray(sourceMaterial(object))&&sourceMaterial(object).length>maxBindings)fail('LIMIT','Source material array exceeds capacity');
        if(!programRoute()&&!capturedNodeObject(object)&&colorMaterials(object).some(m=>m?.isSpriteMaterial||m?.isSpriteNodeMaterial))
          fail('MATERIAL','Native sprite materials currently require a Sprite object');
        if((object.isBatchedMesh&&!programRoute()&&!capturedNodeObject(object))||object.intersectsFrustum!==(object.isSkinnedMesh?three.SkinnedMesh?.prototype.intersectsFrustum:three.Mesh.prototype.intersectsFrustum))
          fail('OBJECT','Use the explicit animation/instance path for this mesh family');
        // BatchedMesh (WebGL surface): its ShaderLib program with r186's
        // no-WEBGL_multi_draw path, one draw per multi-draw entry.
        if(object.isBatchedMesh&&!capturedNodeObject(object)){
          programDeformed.add(object);
        }
        if(!shadowEnabled&&!shadowDisabled&&!capturedNodeObject(object)&&(object.castShadow||object.receiveShadow))fail('SHADOW','Enable shadow:{} to own source shadows');
        if(shadowEnabled){
          if(typeof object.castShadow!=='boolean'||typeof object.receiveShadow!=='boolean')fail('SHADOW','Expected boolean source shadow flags');
        }
        geometryAdmission(sourceGeometry(object),object);
        if(instancedMorph(object))programDeformed.add(object);
        // Native draws already captured their instance storage and active count.
        // Async preparation must not reread a later live instance configuration.
        else if(object.isInstancedMesh&&!capturedNodeObject(object))instanceAdmission(object);
      } else if(object.isLine||object.isPoints){
        // One-pixel native lines/points with LineBasicMaterial/PointsMaterial.
        // LineLoop: the WebGL surface draws it (gl.LINE_LOOP) through programs;
        // elsewhere r186 WebGPU reports and skips it at draw time.
        if(object.isLineLoop&&!programRoute()){}
        else{
          if(Array.isArray(sourceMaterial(object))&&sourceMaterial(object).length>maxBindings)fail('LIMIT','Source material array exceeds capacity');
          if(object.intersectsFrustum!==(object.isPoints?three.Points:three.Line).prototype.intersectsFrustum)
            fail('OBJECT','Custom frustum tests are not admitted');
          // Line and point casters draw through the source program shadow port.
          if(!shadowDisabled&&!capturedNodeObject(object)&&(object.castShadow||object.receiveShadow)&&!(programRoute()&&shadowEnabled))
            fail('SHADOW','Line and point shadows are not admitted');
          geometryAdmission(sourceGeometry(object),object);
        }
      } else if(object.isSprite){
        const list=colorMaterials(object);
        if(programRoute()){
          // WebGL-authored sprites retain their existing SpriteMaterial program.
          if(!list.every(m=>!m||programCapable(m)))fail('OBJECT','Sprites need a program-capable material');
        }else{
          if(!(object instanceof three.Sprite)||object.intersectsFrustum!==three.Sprite.prototype.intersectsFrustum)
            fail('OBJECT','Expected a source Sprite without custom frustum tests');
          // Captured native draws already validated their source material and
          // effective override (including the renderer's shadow-pass material).
          if(!capturedNodeObject(object)){
            if(Array.isArray(sourceMaterial(object))||!list.every(m=>m?.isSpriteMaterial||m?.isSpriteNodeMaterial))
              fail('MATERIAL','Native sprites require SpriteMaterial or SpriteNodeMaterial');
            spriteCount(object);
          }
          geometryAdmission(sourceGeometry(object),object);
        }
      }
    }
    const activeNodes=nodes.filter(object=>!excludedNodeObject(object)&&!bundledNodeObject(object)&&fixedGeometry(object)!==null);
    // Captured native programs own their light selection and uniform bytes.
    // Fixed or mixed scenes still use the ordinary fixed-light admission below.
    nativeLightMode=!!passNodeFrame&&activeNodes.every(object=>!drawable(object)||capturedNodeObject(object));
    // Shadow ownership: the core's single projected map, or (WebGL surface) the
    // r186 WebGLShadowMap port drawing depth/distance programs for every caster.
    const shadowLights=(sourceShadowMaps()||programShadowOwner)&&programRoute()&&!passMaterialFrame?.shadowFrame
      ? activeNodes.filter(o=>o.isLight&&o.castShadow) : null;
    programShadowMode=wantsProgramShadows(activeNodes,shadowLights);
    // When the last light stops casting, even a custom shadow callback is
    // dormant. Keep validating the fixed renderer and captured shadow passes.
    const checkFixedCasters=sourceShadowMaps()&&!programShadowMode&&shadowLights?.length!==0;
    // If the projected list exceeds the selected packet capacity,
    // let ShaderLib shade the entire list, keeping source order and shadow IDs.
    // Ordinary small scenes need no extra traversal for layer/visibility tests.
    const queuedLights=passBackgroundState?.queuedLights;
    programLightMode=programShadowMode;
    if(programRoute()&&!programLightMode){
      let lightCount=0;
      for(const o of queuedLights?.values()??activeNodes)if(o.isLight){
        if(o.isLightProbe||o.isRectAreaLight||(o.isSpotLight&&o.map)){programLightMode=true;break;}
        lightCount++;
      }
      if(!programLightMode&&lightCount>fixedLightCapacity)programLightMode=programLightList(camera).length>fixedLightCapacity;
    }
    // Transmissive materials (r186 renderTransmissionPass) re-render the opaque
    // list offscreen through programs: every draw takes the program route.
    waterTransmission=null;
    const transmits=m=>materialState(m)?.transmission>0;
    const hasTransmission=o=>{
      const m=sourceMaterial(o);
      return Array.isArray(m)?m.some(transmits):transmits(m);
    };
    programTransmissionMode=passOverride===null&&programRoute()&&!!programSupport.createTransmission&&activeNodes.some(hasTransmission);
    if(programTransmissionMode && surfaceLight?.waterPlane && !programLightMode && !camera?.isArrayCamera){
      // A single ordinary pool can trace its own refraction against room
      // charts. Keep mixed glass, shader hooks and program-only variants on
      // the original transmission path, including their opaque replay.
      const surfaces=activeNodes.filter(hasTransmission);
      const o=surfaces[0],m=sourceMaterial(o);
      // Opaque hooks observe the offscreen target and can change the next
      // draw. Keep the original replay whenever those effects are possible.
      const hooked=m=>m && materialState(m).onBeforeRender!==three.Material.prototype.onBeforeRender;
      const needsReplay=other=>{
        if(other===o)return false;
        const material=roomMaterial(other);
        return programHooked.has(other) || (Array.isArray(material)?material.some(hooked):hooked(material)) ||
          surfaceLight.waterPlane(other,material);
      };
      if(surfaces.length===1 && m?.isMeshPhysicalMaterial && m.side===three.FrontSide &&
          m.onBeforeCompile===three.Material.prototype.onBeforeCompile &&
          m.onBeforeRender===three.Material.prototype.onBeforeRender &&
          m.customProgramCacheKey===three.Material.prototype.customProgramCacheKey &&
          !programHooked.has(o) && !programDeformed.has(o) && m.blending===three.NormalBlending &&
          surfaceLight.waterPlane(o,materialState(m)) &&
          !activeNodes.some(needsReplay)){
        waterTransmission=o;
        programTransmissionMode=false;
        if(materialDescription(m,clippingState(),'triangles',o).some(d=>d.program)){
          waterTransmission=null;
          programTransmissionMode=true;
        }
      }
    }
    if(queuedLights&&!programLightMode&&!nativeLightMode)for(const value of queuedLights.values())light(value);
    for(const object of activeNodes){
      if(!nativeLightMode&&!capturedNodeLight(object)&&(object.isLightProbeGrid||object.isLightProbe&&!programRoute()))fail('OBJECT',`Unsupported source renderable: ${object.type}`);
      if(!queuedLights&&!programLightMode&&!nativeLightMode&&object.isLight&&!capturedNodeLight(object))light(object);
      if(checkFixedCasters&&object.isMesh&&object.castShadow&&!capturedNodeObject(object)){
        if(object.customDepthMaterial!=null||object.customDistanceMaterial!=null||
            object.onBeforeShadow!==three.Object3D.prototype.onBeforeShadow||object.onAfterShadow!==three.Object3D.prototype.onAfterShadow)
          fail('HOOK','Custom shadow materials and callbacks need their original renderer');
        const source=sourceMaterials(object);
        if(shadowBlend==='reject'&&source.some(m=>materialState(m)?.transparent&&hashedAlphaKindOf(materialState(m))!=='bimodal-blend'))fail('SHADOW','BLEND casters require the explicit shadow.blend:skip policy');
      }
    }
    if((!fogEnabled&&sourceFog()!==null)||(!environmentEnabled&&sourceEnvironment()!=null&&!passNodeFrame?.sceneEnvironmentNode&&!passNodeFrame?.sceneHierarchy&&!programEnvironmentOwned())||(!backgroundEnabled&&!programBackgroundOwned&&sourceBackground()!==null))
      fail('SCENE','Enable source fog:{}, environment:{} or background:{} for the corresponding source effect');
    if(backgroundEnabled&&sourceBackground()!==null){
      backgroundApi.inspectThreeBackground(sourceBackground(),three,backgroundOptions);
      backgroundApi.inspectThreeBackgroundState(backgroundScene());
    }
    // Validate explicit lighting here. Optional skylight needs the material
    // descriptions from desired() before deciding whether to filter it.
    const environmentSource=coreEnvironment(false);
    if(environmentSource!==null)environmentApi.inspectThreeEnvironment(environmentSource,three,environmentOptions);
    if(shadowEnabled){
      if(passOverride!==null&&!programRoute()&&!nativeLightMode&&(shadowStagingMode==='none'||shadowRendererMapEnabled))
        fail('SHADOW','Source shadow mode does not infer overrideMaterial depth semantics');
      // Explicit shadows reject multiple owners here. Automatic selection
      // needs current world matrices and camera layers, unavailable in graph().
      if(shadowStagingMode==='none')shadowLight(activeNodes);
    }
    return nodes;
  }
  // Automatic staging can own a light even when the source renderer has
  // disabled shadow maps. Dormant castShadow flags must not make ShaderLib
  // require a texture that the source shadow owner never rendered.
  function sourceShadowMaps(){
    return shadowEnabled && (passMaterialFrame?.shadowFrame ||
      (passBackgroundState?.shadowMapEnabled ?? (programSupport && shadowStagingMode==='none'
        ? shadowControls().enabled : shadowRendererMapEnabled)));
  }
  function wantsProgramShadows(nodes,lights){
    if(!programRoute()||!programSupport.createShadows)return false;
    // Disabling WebGLShadowMap.render stops writes. A previously selected
    // program can still read the last map, even while a new one cannot.
    if(!sourceShadowMaps())return !!programShadowOwner&&shadowStagingMode==='none'&&!!lights?.length;
    if(passMaterialFrame?.shadowFrame)return true;
    if(!lights?.length)return false;
    // A single ordinary directional light can still need the two moment
    // filters. The fixed depth-comparison path cannot represent VSM.
    if(three.VSMShadowMap!==undefined && shadowControls().type===three.VSMShadowMap)return true;
    // A captured frame can be the first writer. Even after removing the
    // fog or map that selected ShaderLib, a frozen receiver still reads it.
    if(lights.some(o=>o.shadow?.map&&programSupport.shadowBinding?.(o.shadow.map.depthTexture)))return true;
    // Probe lighting selects ShaderLib even when a single shadow map could use
    // the fixed path. Decide ownership before render's preparation check so a
    // probe added to an already prepared shadow scene can transition safely.
    const selected=passBackgroundState?.queuedLights?.values()??nodes;
    for(const o of selected)if(o.isLightProbe)return true;
    // The native single-map owner derives casters from color bindings. With an
    // override, preserve the ORIGINAL shadow materials through the program owner.
    // ShadowMaterial already requires ShaderLib. Discovering that in the color
    // scan would allocate a trial light and the DFG lookup ahead of the map.
    if(passOverride!==null||programShadowSticky||lights.length>1||programToneMapping()||programDepthMode()||nodes.some(o=>
      o.receiveShadow&&o.isMesh&&sourceMaterials(o).some(m=>m?.isShadowMaterial)||o.castShadow&&
      (o.isLine||o.isPoints||o.isBatchedMesh||sourceMaterials(o).some(wireframeMaterial)||
        o.customDepthMaterial!=null||o.customDistanceMaterial!=null||
        o.onBeforeShadow!==three.Object3D.prototype.onBeforeShadow||o.onAfterShadow!==three.Object3D.prototype.onAfterShadow)))return true;
    try{shadowApi.inspectThreeShadow(lights[0],three);return false;}
    catch(error){if(String(error?.code).startsWith('THREE_SHADOW_'))return true;throw error;}
  }
  const lightingLayerFilter=camera=>camera?o=>sourceLayers(o,camera):
    passBackgroundState?.spotMask!==undefined?o=>!!(o.layers.mask&passBackgroundState.spotMask):null;
  function resolveShadowSelection(nodes,camera=null,explicitShadowMap=shadowRendererMapEnabled){
    if(programShadowMode||nativeLightMode)return {light:null,plan:null};
    if(shadowStagingMode==='none'){
      const lights=nodes.filter(o=>!excludedNodeObject(o)&&o.isLight&&o.castShadow);
      if(programSupport&&!sourceShadowMaps()){
        const prior=shadowOwner?.source;
        return {light:prior&&lights.includes(prior)?prior:null,plan:null};
      }
      if(lights.length>1)fail('SHADOW','Only one source projected shadow light is admitted');
      return {light:lights[0]??null,plan:null};
    }
    if(passOverride!==null&&!explicitShadowMap)return {light:null,plan:null};
    const plan=shadowApi.planAutoShadowStaging(nodes,{
      stagingMode:shadowStagingMode,
      captured:passMaterialFrame?.instanceFrame?.staging,
      spotLayers:shadowSpotLayers,
      previousSpotOwner:shadowOwner?.source,
      receiverFrustum:camera&&!camera.isArrayCamera?frustum:null,
      rendererShadowMapEnabled:explicitShadowMap,
      maxDraws:renderOptions.maxDraws??1024,
      camera,
      interiorGuardActive:interiorOcclusionGuardActive,
      csm3Size:shadowCsm3Size,
      allowCsm3:shadowCsm3,
      excludedNodeObject,
      layerFilter:lightingLayerFilter(camera),
      hashedAlpha:hashedAlphaEnabled,
      taaActive:hashedAlphaTaaActive,
      alphaTextureComponent:programRoute()?'g':'r',
      three,
    });
    return {light:plan.spotOwner??plan.light,plan};
  }
  function shadowLight(nodes){
    return resolveShadowSelection(nodes,null).light;
  }
  function light(source){
    source=passNodeFrame?.fixedScene?.lights.get(source)??passMaterialFrame?.instanceFrame?.lights?.get(source)??source;
    if(!shadowDisabled&&source.castShadow){
      if(!shadowEnabled)fail('SHADOW','A source shadow light cannot silently become an unshadowed light');
      if(!programSupport||sourceShadowMaps())shadowApi.inspectThreeShadow(source,three);
    }
    let type;
    if(source.isAmbientLight)type='ambient';else if(source.isHemisphereLight)type='hemisphere';
    else if(source.isDirectionalLight||source.isSunLight)type='directional';else if(source.isPointLight)type='point';
    else if(source.isSpotLight)type='spot';else fail('LIGHT',`Unsupported source light: ${source.type}`);
    if(source.map)fail('LIGHT','Projected source light textures are not admitted');
    const result={type,color:rgb(source.color),intensity:source.intensity};
    if(result.color.some(v=>typeof v!=='number'||!Number.isFinite(v)||v<0||v>1)||
        finite(source.intensity,'light intensity')<0||!Number.isFinite(Math.fround(source.intensity)))fail('LIGHT','Invalid source radiance');
    if(type==='hemisphere'){result.direction=position(source);result.groundColor=rgb(source.groundColor);}
    if(type==='point'||type==='spot'){
      result.position=position(source);result.decay=source.decay;
      if(finite(source.decay,'light decay')<0||finite(source.distance,'light distance')<0)fail('LIGHT','Invalid source light falloff');
      if(source.distance!==0)result.range=source.distance;
    }
    if(type==='directional'||type==='spot'){
      // r186 SunLight shines from its position toward the world origin (no target).
      const a=position(source),b=source.isSunLight?[0,0,0]:position(source.target);result.direction=b.map((v,i)=>v-a[i]);
    }
    if(type==='spot'){
      if(finite(source.angle,'spot angle')<0||source.angle>Math.PI/2||finite(source.penumbra,'spot penumbra')<0||source.penumbra>1)
        fail('LIGHT','Invalid source spot cone');
      result.outerConeAngle=source.angle;result.innerConeAngle=source.angle*(1-source.penumbra);
    }
    return result;
  }
  // Source planes and controls stay borrowed. Snapshot ordinary numeric data
  // at a use boundary without invoking getters or changing Plane/Vector3 state.
  function clippingValue(object,name,fallback){
    const descriptor=Object.getOwnPropertyDescriptor(object,name);
    if(!descriptor)return fallback;
    if(!Object.hasOwn(descriptor,'value'))fail('CLIPPING','Clipping fields must be ordinary data properties');
    return descriptor.value;
  }
  function sourcePlanes(planes){
    if(!Array.isArray(planes)||planes.length>maxClippingPlanes)fail('CLIPPING','Invalid or excessive source clipping planes');
    return clippingApi.snapshotAnimationClipping(Array.from(planes,plane=>{
      if(!plane||Object.getPrototypeOf(plane)!==three.Plane?.prototype)fail('CLIPPING','Expected a pinned source Plane');
      const normal=clippingValue(plane,'normal');
      if(!normal||Object.getPrototypeOf(normal)!==three.Vector3.prototype)fail('CLIPPING','Expected a source Vector3 plane normal');
      return ['x','y','z'].map(axis=>clippingValue(normal,axis)).concat(clippingValue(plane,'constant'));
    }),maxClippingPlanes);
  }
  function clippingState(){
    if(!clippingEnabled)return null;
    const controls=passBackgroundState?.webglClipping??clipping;
    for(const key of Object.keys(controls))if(!['planes','localClippingEnabled'].includes(key))fail('CLIPPING',`Unsupported clipping control: ${key}`);
    const localClippingEnabled=clippingValue(controls,'localClippingEnabled',false);
    if(typeof localClippingEnabled!=='boolean')fail('CLIPPING','localClippingEnabled must be boolean');
    return {planes:sourcePlanes(clippingValue(controls,'planes',[])),localClippingEnabled};
  }
  /** Current native binding for a source texture: an acknowledged caller binding,
   * the owned residency, or a dimension-matched zero default while it loads.
   * Program volume and morph arrays follow the same scan/update/retain lifetime
   * as ordinary maps; they must not allocate or upload during description. */
  function textureBinding(t,reflection=null,initialize=false,slot){
    const generated=pmremOwner?.binding(t)??programShadowOwner?.binding(t)??programSupport?.shadowBinding?.(t)??transmissionOwner?.binding(t);
    if(generated)return generated;
    // A scan needs only the reflected sampler type. Resolving a pending
    // shadow attachment as an ordinary target would copy an empty image.
    if(textureScan&&(t?.isDepthTexture||shadowMoments?.has(t)))return placeholderBinding(t,reflection);
    return textureBindings.binding(t,reflection,{initialize,slot});
  }
  // BatchedMesh requests the first ID upload in its per-view callback.
  // Reserve the same version-zero storage for both passes, even when a
  // shadow caster is invisible to the color camera. Leave its bytes alone.
  const programTextureBinding=(texture,reflection,object)=>
    textureBinding(texture,reflection,object.isBatchedMesh===true&&texture===object._indirectTexture);
  function checkedBatchHistory(operation){
    const {value,checks}=scopedGpuOperation(device,operation,error=>{
      throw new ThreeSceneError('DEVICE',error.message??'Batched texture history failed');
    },{throwOnPop:true});
    batchHistoryValidation=Promise.all([batchHistoryValidation,...checks]).then(()=>{});
    batchHistoryValidation.catch(error=>{terminal??=error;rejectStopped(terminal);if(!busy||preparing)release();});
    return value;
  }
  function releaseBatchHistory(){
    for(const buffers of batchHistoryBuffers.values())for(const buffer of buffers)buffer.destroy();
    batchHistoryBuffers.clear();batchHistoryBytes=0;
  }
  // A BatchedMesh can request different IDs, matrices and colors in each shadow,
  // transmission or child-camera callback. Capture uploaded texels, not CPU arrays:
  // versionless CPU edits must never become visible through history replay.
  // Buffers are reused only in later synchronous frames, after all consumers
  // of this frame have been submitted to the same queue.
  function captureBatchHistory(object,history){
    const sources=[object._indirectTexture,object._matricesTexture,object._colorsTexture].filter(Boolean);
    for(const source of sources){
      textureBinding(source);
      if(textures.has(source))fail('CAMERA','Batched texture history requires owned source texture residency');
    }
    textureOwner.update(sources);
    // Version and descriptor reads can invoke application getters. Resolve
    // them before opening device scopes, even for a partly reused snapshot.
    const pending=[];
    const snapshots=sources.map(source=>{
      const texture=textureOwner.nativeTexture(source),{sourceVersion}=textureOwner.binding(source);
      const previous=history.latest.get(texture);
      if(previous?.sourceVersion===sourceVersion)return previous;
      const shape=textureOwner.inspect(source,{initialize:true});
      if(shape.layers!==1||shape.levels!==1||!['r32uint','rgba32float'].includes(shape.format))
        fail('CAMERA','Batched texture histories require the source ID, matrix and color formats');
      const bytesPerRow=Math.ceil(shape.width*shape.channels*shape.bpc/256)*256;
      integer(bytesPerRow*shape.height,1,device.limits.maxBufferSize,'batched texture history size');
      const snapshot={texture,buffer:null,bytesPerRow,width:shape.width,height:shape.height,sourceVersion};
      pending.push(snapshot);history.latest.set(texture,snapshot);
      return snapshot;
    });
    if(!pending.length)return snapshots;
    const maxBytes=textureOptions.maxTextureBytes??128*1024*1024;
    return checkedBatchHistory(()=>{
      const encoder=device.createCommandEncoder({label:'f3d-program-batch-capture'});
      if(typeof encoder.copyTextureToBuffer!=='function'||typeof encoder.copyBufferToTexture!=='function')
        fail('CAMERA','BatchedMesh per-view indirect texture histories require both GPU texture copy directions');
      for(const snapshot of pending){
        const {texture,bytesPerRow,width,height}=snapshot,size=bytesPerRow*height;
        const buffers=batchHistoryBuffers.get(size)??[],index=history.used.get(size)??0;
        let buffer=buffers[index];
        if(!buffer){
          if(size>maxBytes-batchHistoryBytes-textureOwner.diagnostics.textureBytes)
            fail('LIMIT','Batched texture histories exceed the shared texture byte budget');
          buffer=device.createBuffer({label:'f3d-program-batch-history',size,usage:4|8});
          buffers.push(buffer);batchHistoryBuffers.set(size,buffers);batchHistoryBytes+=size;
        }
        history.used.set(size,index+1);
        snapshot.buffer=buffer;
        encoder.copyTextureToBuffer({texture},{buffer,bytesPerRow,rowsPerImage:height},[width,height,1]);
      }
      device.queue.submit([encoder.finish()]);
      return snapshots;
    });
  }
  function restoreBatchHistory(snapshots){
    checkedBatchHistory(()=>{
      const encoder=device.createCommandEncoder({label:'f3d-program-batch-restore'});
      encodeBatchHistory(encoder,snapshots);
      // Queue writes during later callbacks have already happened. Restore and
      // submit before the corresponding draws, not merely before encoding them.
      device.queue.submit([encoder.finish()]);
    });
  }
  function encodeBatchHistory(encoder,snapshots){
    for(const {texture,buffer,bytesPerRow,width,height} of snapshots)
      encoder.copyBufferToTexture({buffer,bytesPerRow,rowsPerImage:height},{texture},[width,height,1]);
  }
  function captureProgramBatch(object){
    if(!passBatchHistory)fail('FRAME','Batch pass capture requires an active source render');
    passBatchHistory.objects.add(object);
    const snapshots=captureBatchHistory(object,passBatchHistory);
    return encoder=>encodeBatchHistory(encoder,snapshots);
  }
  // A core layout refusal selects ShaderLib for that geometry. Another
  // mesh with the same material and active streams can still use the core.
  const usesProgramGeometry=(object,geometry)=>programDeformed.has(object)||programGeometries_.has(object.geometry)||
    programGeometries_.has(geometry??fixedGeometry(object)?.geometry??executionGeometry(object.geometry));
  const programVariant=(object,geometry=fixedGeometry(object)?.geometry??executionGeometry(object.geometry))=>{
    const route=usesProgramGeometry(object,geometry)?'program:':'';
    const a=geometry.attributes,instanced=object.isInstancedMesh===true,instanceColor=instanced&&object.instanceColor!==null;
    const normal=!!a.normal,color=a.color?.itemSize??0,uv1=!!a.uv1,uv2=!!a.uv2,uv3=!!a.uv3;
    const index=geometry.index?.array.constructor.name??'',skin=object.isSkinnedMesh===true?'skin:'+object.id:'';
    const ao=assetAo&&hasDracoOcclusion(geometry),morph=geometry.morphAttributes;
    const positions=morph.position?.length||0,normals=morph.normal?.length||0,colors=morph.color?.length||0;
    if(!instanced&&normal&&color===0&&!uv1&&!uv2&&!uv3&&!skin&&!ao&&!positions&&!normals&&!colors)
      return route+'rigid:'+index;
    return route+[instanced,instanceColor,normal,color,uv1,uv2,uv3,index,skin,ao,positions,normals,colors].join(',');
  };
  // The attribute source a program reads: the geometry, or for InstancedMesh a
  // per-object view adding instanceMatrix/instanceColor as WebGLRenderer binds them.
  const programSources=new WeakMap(),wireSources=new WeakMap();
  function programSource(object,wire=false){
    const g=executionGeometry(object.geometry);
    // Wireframe: r186 getWireframeAttribute's edge index over the same streams (gl.LINES).
    if(wire){
      const base=programSource(object),w=wireframeGeometry(g);
      if(base===g)return w;
      let view=wireSources.get(object);
      if(!view||view.base!==base||view.wire!==w){
        view={base,wire:w,geometry:g,attributes:base.attributes,get index(){return w.index;},get drawRange(){return w.drawRange;},morphAttributes:base.morphAttributes,isInstancedBufferGeometry:false};
        wireSources.set(object,view);
      }
      return view;
    }
    if(object.isLineLoop)return loopGeometry(g);
    // Indexed point programs retain source vertex IDs through the shared
    // point-run lowering; gathering a second CPU geometry loses upload history.
    if(!object.isInstancedMesh)return g;
    let view=programSources.get(object);
    const attributes={...g.attributes,instanceMatrix:object.instanceMatrix,...(object.instanceColor?{instanceColor:object.instanceColor}:{})};
    if(!view||view.geometry!==g||Object.keys(attributes).some(k=>view.attributes[k]!==attributes[k])||Object.keys(view.attributes).length!==Object.keys(attributes).length){
      view={geometry:g,attributes,get index(){return g.index;},get drawRange(){return g.drawRange;},morphAttributes:g.morphAttributes,isInstancedBufferGeometry:false};
      programSources.set(object,view);
    }
    return view;
  }
  // Per-object program resources (instance streams, a skeleton's bone texture)
  // make the object the record key.
  const loopDrawn=object=>(object.isLineLoop===true||object.isSprite===true)&&programRoute();
  /** gl.LINE_LOOP over the draw range as a line strip: a derived index that
   * returns to the first vertex, sharing the source attributes. */
  const loopViews=new WeakMap(),loopIds=new WeakMap();let loopId=0;
  const idOfLoop=o=>{let id=loopIds.get(o);if(id===undefined)loopIds.set(o,id=++loopId);return id;};
  function loopGeometry(g){
    const index=g.index,count=g.attributes.position?.count??0,total=index?index.count:count,range=g.drawRange;
    const start=Math.min(range.start,total),end=Math.min(total,range.count===Infinity?total:range.start+range.count);
    const key=[index?idOfLoop(index)+':'+index.version:'',total,start,end,...Object.entries(g.attributes).map(([k,a])=>k+idOfLoop(a))].join(',');
    let view=loopViews.get(g);
    if(!view||view.key!==key){
      const n=Math.max(0,end-start),indices=new (count>65535?Uint32Array:Uint16Array)(n?n+1:0);
      for(let i=0;i<n;i++)indices[i]=index?index.array[start+i]:start+i;
      if(n)indices[n]=indices[0];
      const derived=new three.BufferGeometry();
      for(const [name,attribute] of Object.entries(g.attributes))derived.setAttribute(name,attribute);
      derived.setIndex(new three.BufferAttribute(indices,1));
      view={key,geometry:derived};loopViews.set(g,view);
    }
    return view.geometry;
  }
  const programKeyOf=object=>object.isInstancedMesh||object.isSkinnedMesh?object:executionGeometry(object.geometry);
  const programCapable=m=>m?.isShaderMaterial===true||(programRoute()&&programSupport.shaderLibMaterial(m));
  // Program route on the WebGL surface: ShaderMaterial, and ShaderLib programs
  // for built-in materials (WebGLRenderer's own GLSL) where the core lacks a feature.
  const programRoute=()=>!!programSupport;
  // WebGLRenderer tone-maps inside each material's shader (toneMapped), before
  // blending and sRGB encoding. With tone mapping on the shader-encoded path,
  // every draw is its ShaderLib program; anything else is a TONE_MAPPING error
  // (the facade then keeps its whole-image output pass instead).
  const programToneMapping=(state=programSupport?.state?.())=>(state?.toneMapping??three.NoToneMapping)!==three.NoToneMapping;
  // Non-sRGB WebGL canvas outputs need the source primary/transfer functions
  // in each material. Offscreen programs keep their existing linear contract.
  const programColorOutput=(state=programSupport?.state?.())=>state?.canvasOutput===true&&
    state.outputColorSpace!==three.SRGBColorSpace;
  // Source logarithmic/reversed depth changes shader and raster conventions,
  // including shadow/deformation variants; every material uses its program.
  const programReversedDepth=()=>programRoute()&&programSupport.state?.().reversedDepthBuffer===true;
  const programDepthMode=(state=programSupport?.state?.())=>state?.logarithmicDepthBuffer===true||state?.reversedDepthBuffer===true;
  // ShaderLib owns in-shader tone mapping, recorded WebGL conversions and
  // environments outside the fixed panorama owner's source formats.
  function programEnvironmentOwned(state){
    const env=sourceEnvironment();
    if(!programRoute()||!env)return false;
    // Renderer-route PMREMGenerator.fromScene captures: r186 PMREM through programs.
    state??=programSupport.state?.();
    if(programToneMapping(state)||programColorOutput(state)||programDepthMode(state)||!environmentEnabled||env.isF3DSceneEnvironment===true)return true;
    // A queued parity draw already accepted this image for r186 PMREM.
    // Refiltering through the fixed owner would read the live pixels again.
    if(state?.pmrem?.get(env)?.lifetime||state?.renderer?._webglEnvironments?.get(env)?.lifetime)return true;
    // A baked PMREM target is already a GPU atlas, never a CPU panorama.
    // Selecting its program directly avoids constructing a source rejection
    // for every material on every pass of an environment-lit composer.
    if(env.isRenderTargetTexture===true&&env.mapping===three.CubeUVReflectionMapping)return true;
    try{environmentApi.inspectThreeEnvironment(env,three,environmentOptions);return false;}
    catch(error){if(String(error?.code).startsWith('THREE_ENVIRONMENT_'))return true;throw error;}
  }
  // Captured native node programs bind the source PMREM atlas themselves.
  // Keep the fixed environment owner only for scenes with fixed draws.
  // A captured scene environment node overrides the ordinary texture even
  // when fixed unlit draws share the pass.
  const borrowSky=environmentOptions.backgroundLighting===true&&!roomLighting&&autoIblMode==='none';
  let skyReceivers=false,declinedSky=null;
  function coreEnvironment(acceptSky=skyReceivers){
    if(!environmentEnabled||nativeLightMode||passNodeFrame?.sceneEnvironmentNode||programEnvironmentOwned())return null;
    const explicit=sourceEnvironment();
    if(explicit!=null)return explicit;
    if(!acceptSky||scene.environmentNode||backgroundScene().backgroundNode||passNodeFrame?.background)return null;
    const sky=backgroundScene().background;
    if(!sky?.isTexture||sky.isRenderTargetTexture||sky.isVideoTexture)return null;
    // The owner checks the live source signature on every draw. Plan the
    // transient upload only when choosing a new map at a prepare boundary.
    if(!preparing&&sky===environmentOwner?.source)return sky;
    const {shape}=environmentApi.inspectBackgroundIblCandidate(sky,three,environmentOptions);
    if(!shape)return null;
    if(environmentOwner&&same(shape.signature,environmentOwner.signature))return sky;
    // If replacing the previous owner did not fit, keep the decision for
    // this draw even after retiring it. A later prepare can retry.
    if(!preparing)return declinedSky&&same(shape.signature,declinedSky)?null:sky;
    const maxBytes=maxEnvironmentBytes-(environmentOwner?.allocatedBytes??0);
    const fits=environmentApi.canFilterBackground(device,shape,{...environmentOptions,maxBytes});
    declinedSky=fits?null:shape.signature;
    return fits?sky:null;
  }
  function environmentDescriptor(owner){
    if(!owner||!borrowSky||sourceEnvironment()!=null)return environmentApi.threeEnvironmentDescriptor(owner,programScene(),three);
    const bg=backgroundScene();
    return environmentApi.threeEnvironmentDescriptor(owner,{
      environmentIntensity:bg.backgroundIntensity??1,environmentRotation:bg.backgroundRotation,
    },three);
  }
  const hasUserEnvironment=()=>Boolean(sourceEnvironment()||scene.environmentNode||passNodeFrame?.sceneEnvironmentNode);
  let programCamera=null;
  /** WebGLRenderer light collection order: depth-first, visible, camera layers. */
  function programLightList(camera){
    if(passMaterialFrame?.shadowFrame)return passMaterialFrame.shadowFrame.lights(camera);
    const captured=passMaterialFrame?.instanceFrame?.lights??passBackgroundState?.queuedLights;
    if(captured)return [...captured.values()];
    const out=[],walk=o=>{
      if(!o.visible||excludedNodeObject(o))return;
      if(o.isLight&&(!camera||o.layers.test(camera.layers)))out.push(o);
      for(const c of o.children)walk(c);
    };
    walk(root);return out;
  }
  function programEnvironment(m,activeScene=scene){
    // WebGLRenderer.getProgram: environment for Lambert/Phong/Standard; PMREM unless
    // Lambert/Phong carry their own envMap. Admitted: raw cube reflection/refraction maps.
    const environment=(m.isMeshLambertMaterial||m.isMeshPhongMaterial||m.isMeshStandardMaterial)?(activeScene?.environment??null):null;
    const usePMREM=m.isMeshStandardMaterial||(m.isMeshLambertMaterial&&!m.envMap)||(m.isMeshPhongMaterial&&!m.envMap);
    // ShaderMaterial: material.envMap when it defines one (WebGLBackground's box).
    const source=m.isShaderMaterial?(m.envMap??null):(m.envMap||environment);
    if(!source)return {envMap:null,envMapRotation:m.envMapRotation};
    const envMapRotation=m.envMap?m.envMapRotation:activeScene?.environmentRotation;
    if(source.isF3DSceneEnvironment===true||source.isF3DPMREMSource===true)return {envMap:pmremPlaceholder(source),envMapRotation};
    if(usePMREM){
      // WebGLEnvironments.getPMREM: cube-UV target once the source is complete.
      const r=pmrem().lookup(source);
      if(r.state==='ready')return {envMap:r.texture,envMapRotation};
      if(r.state==='direct')return {envMap:source,envMapRotation};
      if(r.state==='needed'){
        if(textureScan){pmremRequests.add(source);textureBinding(source);}
        else if(!pendingTextures.has(source))fail('PREPARE','A PMREM environment source is complete; prepare() generates it');
      }
      // Incomplete or still loading: r186 renders without the environment.
      return {envMap:null,envMapRotation};
    }
    if(source.mapping===three.CubeUVReflectionMapping)return {envMap:source,envMapRotation};
    if(source.mapping===three.EquirectangularReflectionMapping||source.mapping===three.EquirectangularRefractionMapping)
      return {envMap:equirectCube(source),envMapRotation};
    // CompressedTextureLoader (e.g. DDSLoader) loads cubemaps into a plain
    // CompressedTexture with a 6-face image array and sets mapping in onLoad.
    // While still loading (version === 0, no mips/faces), render without envMap.
    if(source.isCompressedTexture===true&&!source.isCompressedArrayTexture&&source.version===0&&!Array.isArray(source.image)&&!source.mipmaps?.length)
      return {envMap:null,envMapRotation};
    const isCube=source.isCubeTexture===true||(source.isCompressedTexture===true&&!source.isCompressedArrayTexture&&Array.isArray(source.image));
    if(!isCube||![three.CubeReflectionMapping,three.CubeRefractionMapping].includes(source.mapping))
      fail('TEXTURE','Equirectangular/render-target environment maps need cube conversion, not admitted yet');
    return {envMap:source,envMapRotation};
  }
  let pmremOwner=null,pmremRequests=new Set(),cubeRequests=new Set(),sceneRequests=new Set(),frameSkeletons=null;
  // WebGLObjects.update runs before material visibility is tested. A shared
  // skeleton updates once per source frame, even across several draws.
  const updateObject=o=>{
    if(!sourceAttributeCallbacks)return;
    // Queued draws already projected at capture. Repeating that step here
    // could revive a source disposed while its private view was in flight.
    if(!passMaterialFrame?.instanceFrame)instanceHistory?.projectGeometry?.(o.geometry);
    if(!o.isSkinnedMesh)return;
    const skeleton=o.skeleton;
    if(!skeleton||frameSkeletons?.has(skeleton))return;
    skeleton.update();
    (frameSkeletons??=new WeakSet()).add(skeleton);
  };
  /** WebGLEnvironments.getCube for an equirect source: the converted cube
   * render-target texture, or null while incomplete/loading (r186 renders
   * without it); a complete source is generated at the preparation boundary. */
  /** Renderer-route PMREMGenerator results (fromScene captures, fromCubemap
   * sources): the cube-UV texture generated at preparation, else null. */
  function pmremPlaceholder(t){
    if(t.isF3DSceneEnvironment===true){
      const r=pmrem().lookupScene(t);
      if(r.state==='ready')return r.texture;
      if(textureScan)sceneRequests.add(t);
      else fail('PREPARE','A PMREM scene capture is generated at prepare()');
      return null;
    }
    const source=t.f3dPMREMSource,r=pmrem().lookup(source);
    if(r.state==='ready')return r.texture;
    if(r.state==='needed'){
      if(textureScan){pmremRequests.add(source);textureBinding(source);}
      else if(!pendingTextures.has(source))fail('PREPARE','A PMREM cube source is complete; prepare() generates it');
    }
    return null;
  }
  function equirectCube(source){
    const r=pmrem().lookupCube(source);
    if(r.state==='ready')return r.texture;
    if(r.state==='needed'){
      if(textureScan){cubeRequests.add(source);textureBinding(source);}
      else if(!pendingTextures.has(source))fail('PREPARE','An equirectangular environment is complete; prepare() converts it');
    }
    return null;
  }
  const programShadows=()=>programShadowOwner??=(programSupport.createShadows?.(device,{bindingOf:programTextureBinding,
    sourceOf:programSource,instanceHistory,sourceAttributeCallbacks,
    createUniformPageAllocator:renderOptions.createUniformPageAllocator,
    clipping:programClippingControls,updateObject,captureBatch:captureProgramBatch})??
    fail('SHADOW','Program shadow maps need the program shadow owner'));
  // The renderer's shadowMap controls and the renderer object passed to shadow callbacks.
  const shadowControls=()=>{
    const settings=programSupport.state?.().shadowMap??{enabled:true,autoUpdate:true,needsUpdate:false,type:three.PCFShadowMap};
    const enabled=passBackgroundState?.shadowMapEnabled;
    return enabled!==undefined&&enabled!==settings.enabled?{...settings,enabled}:settings;
  };
  const shadowRenderer=()=>programSupport.state?.().renderer??null;
  const castingLights=camera=>programLightList(camera).filter(l=>l.castShadow);
  const shadowScene=()=>passMaterialFrame?.shadowFrame?.root??root;
  // Shadow preparation tests layers only. Before a real view is selected,
  // use the default mask without allocating public camera IDs or UUIDs.
  let defaultShadowView;
  const shadowView=()=>passMaterialFrame?.shadowFrame?.camera??programCamera??
    programSupport.state?.().cameraSnapshot??(defaultShadowView??={layers:new three.Layers()});
  const shadowBoundary=error=>{if(error?.code==='THREE_PROGRAM_SHADOW_PREPARE')fail('PREPARE',error.message);throw error;};
  const transmission=()=>transmissionOwner??=(programSupport.createTransmission?.(device,{scene:root,bindingOf:t=>t?textureBinding(t):placeholderBinding(),
    createUniformPageAllocator:renderOptions.createUniformPageAllocator,captureBatch:captureProgramBatch})??
    fail('MATERIAL','Transmission needs the program transmission owner'));
  /** r186 transmissionRenderTarget[camera.id]: (camera.viewport || current viewport) x transmissionResolutionScale. */
  function transmissionSize(camera){
    const scale=shadowRenderer()?.transmissionResolutionScale??1,v=camera?.viewport;
    const [w,h]=v?[v.z,v.w]:programViewportSize??[1,1];
    return [w*scale,h*scale];
  }
  const transmissionTarget=()=>{
    // Construction scans textures before prepareOnce installs programCamera.
    // The queued source view already owns the per-camera transmission target.
    const view=programCamera??programSupport.state?.().cameraSnapshot;
    const camera=transmissionView??(view?.isArrayCamera?view.cameras[0]:view)??(transmissionCamera??=new three.Camera());
    return transmission().target(camera,...transmissionSize(camera));
  };
  function inTransmissionView(camera,run){
    const previous=transmissionView;transmissionView=camera;
    try{return run();}finally{transmissionView=previous;}
  }
  // WebGLClipping inputs for programs: the source Plane objects, not snapshots.
  const programClippingControls=()=>clippingEnabled?passBackgroundState?.webglClipping??
    {planes:clippingValue(clipping,'planes',[]),localClippingEnabled:clippingValue(clipping,'localClippingEnabled',false)===true}:null;
  const pmrem=()=>pmremOwner??=(programSupport.createPMREM?.(device,t=>textureBinding(t))??fail('MATERIAL','PMREM environments need the program PMREM owner'));
  // r186 WebGLBackground.addToRenderList on the program route: the same
  // plane/box meshes and ShaderLib background programs, drawn first.
  const programBackgroundMeshes={plane:null,box:null};
  let bgRotation=null,bgFlip=null;
  let surfaceBackdrop;
  function programBackground(opaque,transparent,nodes){
    const scene=programScene();
    const c=scene.background;
    if(programRoute() && c?.isColor && !passOverride && !passNodeFrame){
      const state=programSupport.state?.(), owner=state?.renderer;
      const surface=state?.surfaceLighting && state.canvasOutput && (scene.environment || scene.fog?.isFog);
      const baked=renderOptions.visualQuality?.daylightSky && state?.forwardStudio &&
        !scene.environment && !scene.fog && c.r>=c.g && c.g>=c.b && c.b>0.44 && c.r-c.b>0.04 &&
        nodes.length<=128 && nodes.some(o=>o.isMesh && sourceMaterial(o)?.isMeshBasicMaterial && sourceMaterial(o).transparent);
      if((surface || baked) && !owner?.alpha && state.passBackgroundClear?.color && !owner.getScissorTest()){
        // Prepare the single binding before visibility and transforms are
        // known. Only the submitted lists determine the live footprint.
        surfaceBackdrop??=createSurfaceBackdrop(three,programSupport.createBackdropMesh);
        if(!opaque)return surfaceBackdrop.mesh;
        return surfaceBackdrop.update(scene,programCamera,opaque,transparent,
          surface && state.shadowMap.enabled?castingLights(programCamera):[],baked);
      }
    }
    if(!programBackgroundOwned)return null;
    return programToneMapping()?toneMappedProgram(programBackgroundMesh):programBackgroundMesh();
  }
  function programBackgroundMesh(){
    const scene=programScene();
    bgRotation??=new three.Matrix4();bgFlip??=new three.Matrix3().set(-1,0,0,0,1,0,0,0,1);
    let background=scene.background;
    if(!background?.isTexture)return null;
    // Meter the defocused sky separately from the radiance reflected by
    // objects. Ease into the shared-environment look as blur is animated
    // from zero. Sharp borrowed skies and room windows retain their view.
    let backdrop=0;
    if(renderOptions.visualQuality?.forwardStudio&&!roomLighting&&background.mapping===three.EquirectangularReflectionMapping){
      if(background===sourceEnvironment())backdrop=1;
      else if(borrowSky&&background===environmentOwner?.source&&scene.backgroundBlurriness>0){
        const t=Math.min(1,scene.backgroundBlurriness/0.15);
        backdrop=t*t*(3-2*t);
      }
    }
    const blur=Math.max(scene.backgroundBlurriness,0.25*backdrop);
    if(background.isF3DSceneEnvironment===true||background.isF3DPMREMSource===true){
      background=pmremPlaceholder(background);
      if(!background)return null;
    }else if(blur>0){
      // WebGLEnvironments.get(background, usePMREM = true)
      const r=pmrem().lookup(background);
      if(r.state==='ready')background=r.texture;
      else if(r.state==='direct'){}
      else{
        if(r.state==='needed'){
          if(textureScan){pmremRequests.add(background);textureBinding(background);}
          else if(!pendingTextures.has(background))fail('PREPARE','A PMREM background source is complete; prepare() generates it');
        }
        return null;
      }
    }else if(background.mapping===three.EquirectangularReflectionMapping||background.mapping===three.EquirectangularRefractionMapping){
      // WebGLEnvironments.getCube: the converted cube render target.
      background=equirectCube(background);
      if(!background)return null;
    }
    if(background.isCompressedTexture===true&&!background.isCompressedArrayTexture&&background.version===0&&!Array.isArray(background.image)&&!background.mipmaps?.length)
      return null;
    const isCubeBackground=background.isCubeTexture===true||(background.isCompressedTexture===true&&!background.isCompressedArrayTexture&&Array.isArray(background.image));
    const ShaderLib=three.ShaderLib,toneMapped=three.ColorManagement.getTransfer(background.colorSpace)!==three.SRGBTransfer;
    if(isCubeBackground||background.mapping===three.CubeUVReflectionMapping){
      const box=programBackgroundMeshes.box??=programSupport.state?.().renderer?._webglSkyBox?.()??createThreeProgramBackgroundBox(three);
      const u=box.material.uniforms;
      u.envMap.value=background;u.backgroundBlurriness.value=blur;u.backgroundIntensity.value=scene.backgroundIntensity*(1-0.76*backdrop);
      u.backgroundRotation.value.setFromMatrix4(bgRotation.makeRotationFromEuler(scene.backgroundRotation)).transpose();
      if(isCubeBackground&&background.isRenderTargetTexture===false)u.backgroundRotation.value.premultiply(bgFlip);
      box.material.toneMapped=toneMapped;box.layers.enableAll();
      return box;
    }
    let plane=programBackgroundMeshes.plane;
    if(!plane){
      plane=new three.Mesh(new three.PlaneGeometry(2,2),new three.ShaderMaterial({name:'BackgroundMaterial',uniforms:three.UniformsUtils.clone(ShaderLib.background.uniforms),
        vertexShader:ShaderLib.background.vertexShader,fragmentShader:ShaderLib.background.fragmentShader,side:three.FrontSide,depthTest:false,depthWrite:false,fog:false,allowOverride:false}));
      plane.geometry.deleteAttribute('normal');
      Object.defineProperty(plane.material,'map',{get(){return this.uniforms.t2D.value;}});
      programBackgroundMeshes.plane=plane;
    }
    const u=plane.material.uniforms;
    u.t2D.value=background;u.backgroundIntensity.value=scene.backgroundIntensity;plane.material.toneMapped=toneMapped;
    if(background.matrixAutoUpdate===true)background.updateMatrix();
    u.uvTransform.value.copy(background.matrix);plane.layers.enableAll();
    return plane;
  }
  // WebGLRenderer.setProgram does not recompile on a shadowMap.enabled
  // toggle. Only a submitted receiver chooses the variant; speculative
  // texture scans and preparation of culled objects must not publish it.
  function shadowVariant(m,enabled,layout,draw){
    const state=materials.get(m),version=materialState(m).version;
    if(state.shadowVersion===version&&state.lightLayout===layout&&state.shadowEpoch===state.epoch)return state.shadowProgram;
    if(draw){
      state.shadowVersion=version;
      state.shadowEpoch=state.epoch;
      state.lightLayout=layout;
      state.shadowProgram=enabled;
    }
    return enabled;
  }
  function programDescription(source,topology,object,direct=null){
    // A queued WebGL draw selects the shader, raster and uniforms from
    // the same accepted values. Hooks and disposal belong to the source.
    const m=!direct&&passMaterialFrame?.instanceFrame?materialState(source):source;
    // Source programs expect conventional mip channels, even when a core
    // draw in the same scene would understand independent normal variance.
    if(separateVariance){
      const hint=conditioningHints.get(materialState(source)?.roughnessMap);
      if(hint)hint.separateVariance=false;
    }
    if(!programRoute())fail('MATERIAL',`Unsupported source material: ${m?.type}`);
    if(!object)fail('MATERIAL','Program materials need their object for program assembly');
    // The program owner already collected the visible lights for this
    // projection. Read the live flags on that list. Walking every mesh per
    // material is quadratic for a crowd with independently tinted skins.
    // A direct draw can supply its own camera outside the projection.
    const shadows=sourceShadowMaps() && (!direct && programSupport.lightList
      ? programSupport.lightList.some(light=>light.castShadow)
      : castingLights(programCamera).length>0);
    // A dormant caster has no depth pass when this view has no shadow light.
    if(shadows&&object.castShadow&&!programShadowMode)fail('PROGRAM_SHADOW','Program shadow casters draw through the program shadow map');
    if(programSupport.needsLights(m)&&shadows&&!programShadowMode)
      fail('PROGRAM_SHADOW','Programs receiving shadow-casting lights read the program shadow map');
    const epoch=trackMaterial(source);
    const receiveShadows=programShadowMode&&(shadowStagingMode==='none'&&programSupport.needsLights(m)
      ?shadowVariant(source,shadows,programSupport.lightsLayout,false):shadows);
    const activeScene=direct?(direct.scene??null):programScene();
    const {envMap,envMapRotation}=programEnvironment(m,activeScene);
    const sides=!direct&&m.transparent&&m.side===three.DoubleSide&&!m.forceSinglePass?[three.BackSide,three.FrontSide]:[m.side];
    const fog=activeScene?.fog??null;
    const environmentIntensity=(m.isMeshStandardMaterial||m.isMeshLambertMaterial||m.isMeshPhongMaterial)&&!m.envMap&&activeScene?.environment?activeScene.environmentIntensity:undefined;
    return sides.map(side=>{
      const clip=programSupport.clippingState(programClippingControls(),m,direct?.camera??programCamera);
      const compileOptions={fog,side,envMap,glRows:renderOptions.glRows,shadows:receiveShadows,clipping:{numPlanes:clip.numPlanes,numIntersection:clip.numIntersection}};
      if(!direct && assetAo &&
          topology==='triangles' && m.type==='MeshStandardMaterial' && !m.transparent && !m.alphaTest &&
          !m.aoMap && !m.lightMap && !m.displacementMap && !m.flatShading && !object.isInstancedMesh &&
          !object.isSkinnedMesh && !object.isBatchedMesh && m.onBeforeCompile===three.Material.prototype.onBeforeCompile &&
          hasDracoOcclusion(executionGeometry(object.geometry))) compileOptions.vertexAo=true;
      if(m!==source)compileOptions.materialValues=m;
      const compiled=programSupport.compile(source,object,compileOptions);
      const reflection=compiled.program.reflection;
      const refreshOptions={fog,envMap,envMapRotation,environmentIntensity,...(m.transmission>0?{transmissionRenderTarget:transmissionTarget()}:{})};
      if(m!==source)refreshOptions.materialValues=m;
      const previous=direct?.previous;
      const retained=previous&&previous.material===source&&previous.camera===direct.camera&&previous.version===m.version&&
        previous.desc.program.key===compiled.key&&previous.desc.refreshOptions.environmentIntensity===environmentIntensity&&
        previous.desc.refreshOptions.envMap===envMap&&previous.desc.refreshOptions.fog===fog&&m.uniformsNeedUpdate!==true?previous:null;
      const uniforms=retained?null:programSupport.refresh(source,refreshOptions);
      const sourceTextures=[],bindings=[],textureKey=[];
      const samplers=programSupport.objectSamplers?.(m,object)??null;
      for(const t of reflection.textures){
        if(retained){
          const index=sourceTextures.length,texture=retained.desc.programTextures[index],binding=retained.desc.options.textures[index];
          sourceTextures.push(texture);bindings.push(binding);textureKey.push(texture,binding.view,binding.sampler);continue;
        }
        const value=samplers?.[t.name]??uniforms?.[t.name]?.value,texture=t.element===null?value:value?.[t.element];
        if(texture!=null&&!(texture instanceof three.Texture))fail('TEXTURE',`Uniform ${t.name} is not a texture`);
        if(conditioningHints&&texture?.isTexture&&(m.isShaderMaterial||
          !['map','normalMap','roughnessMap','metalnessMap','aoMap'].includes(t.name)))registerConditioningUse(texture,null);
        if(texture&&t.dimension!==textureBindings.dimension(texture))fail('TEXTURE',`Uniform ${t.name} texture dimension differs from its sampler`);
        const shadowMap=!!texture&&!!(programShadowOwner?.binding(texture)??programSupport?.shadowBinding?.(texture));
        // A shadow sampler without a rendered map (r186 binds an incomplete unit).
        if(!texture&&!textureScan&&/Shadow/.test(t.glslType))fail('SHADOW',`Shadow map ${t.name} was never rendered`);
        if(direct&&texture&&!textures.has(texture)&&!shadowMap){
          ownedTextures().prepare([texture]);retainedTextures.add(texture);
        }
        const binding=texture?programTextureBinding(texture,t,object):placeholderBinding(null,t);
        if(texture&&t.comparison&&!shadowMap&&!textureScan&&
            (!texture.isDepthTexture||!binding.samplerDescriptor?.compare))
          fail('TEXTURE',`Sampler ${t.glslType} requires an acknowledged depth comparison binding`);
        sourceTextures.push(texture??null);bindings.push({view:binding.view,sampler:binding.sampler,sampleType:binding.sampleType??'float',samplerDescriptor:binding.samplerDescriptor,depthReferenceClamp:binding.depthReferenceClamp});textureKey.push(texture??null,binding.view,binding.sampler);
      }
      const raster=programSupport.raster(m,{side,topology});
      const options={program:compiled.program,textures:bindings,raster,topology,
        ...(topology==='line-strip'&&programSource(object).index?{stripIndexFormat:programSource(object).index.array instanceof Uint16Array?'uint16':'uint32'}:{})};
      const rasterKey=!raster.blend&&!raster.blendConstant&&!raster.stencil
        ?`${raster.writeMask}|${raster.depthCompare}|${raster.depthWriteEnabled?1:0}|${raster.cullMode}|${raster.frontFace}|${raster.depthBias}|${raster.depthBiasSlopeScale}|${raster.alphaToCoverage?1:0}`
        :JSON.stringify(raster);
      const structural=[epoch,'program',compiled.key,topology,side,rasterKey,...textureKey];
      return {options,values:{},structural,clipped:null,program:compiled,programTextures:sourceTextures,programSide:side,programEnv:{envMap,envMapRotation},compileOptions,refreshOptions,retained};
    });
  }
  /** Under in-shader tone mapping a draw the program route cannot take is a
   * TONE_MAPPING error: the facade keeps its whole-image output pass instead. */
  function toneMappedProgram(build){
    try{return build();}
    catch(error){
      if(error?.code==='THREE_SCENE_PREPARE'||error?.code==='THREE_SCENE_LIMIT'||error?.code==='THREE_SCENE_TONE_MAPPING')throw error;
      throw new ThreeSceneError('TONE_MAPPING',`In-shader tone mapping needs every draw on the program route: ${error.message}`);
    }
  }
  // Upstream WebGLPrograms.js:319-324: lit triangle meshes without a vertex
  // normal attribute (and without a normalMap) implicitly fall back to flat shading.
  const implicitFlatOf=(m,topology,object,selected)=>{
    const mat=materialState(m);
    if(topology!=='triangles'||!object||wireframeMaterial(mat)||mat?.normalMap)return false;
    // Ordinary WebGPU toon programs without directional lighting can omit
    // the normal stream. Keep the fixed shader on its geometric normal path.
    const fixedToon=fixedGeometry(object)?.inputs&&(mat?.isMeshToonMaterial||mat?.isMeshToonNodeMaterial);
    if(!(fixedToon||mat?.isMeshLambertMaterial||mat?.isMeshPhongMaterial||mat?.isMeshStandardMaterial||mat?.isMeshPhysicalMaterial))return false;
    const g=selected??fixedGeometry(object)?.geometry??executionGeometry(object.geometry);
    return Boolean(g?.attributes&&g.attributes.normal===undefined);
  };
  const poolInterface=(m,object)=>m.side===three.FrontSide && object && m===object.material && surfaceLight?.waterPlane?.(object);
  const windowName=/(?:^|[ _.-])(?:windows?|glazing|shopfront|storefront)(?:$|[ _.-])/i;
  // A shared finish can cover windows and opaque trim. Only unnamed
  // instances are eligible for the automatic facade and lamp heuristics.
  function panelKey(m,object){
    if(!studioFootprint||!object||models.get(Object.getPrototypeOf(materialState(m)))!=='metallic-roughness')return '';
    const name=object.name;
    return name?(windowName.test(name)?'|window':''):object.isInstancedMesh?'|unnamed-batch':'';
  }
  // Two meshes sharing a material and every stream can still require
  // different execution paths. Only program draws run object callbacks.
  const fixedProgram=(object,material)=>{
    const fixed=fixedGeometry(object);
    return fixed?.groupPrograms?.get(material)??fixed?.vertexProgram;
  };
  const vertexVariant=(object,material)=>fixedProgram(object,material)?.variant??'';
  const descriptionKey=(m,topology,object,selected)=>(programCapable(m)&&object?topology+'|'+programVariant(object,selected):topology)+
    vertexVariant(object,m)+
    (programHooked.has(object)?'|hooks':'')+(implicitFlatOf(m,topology,object,selected)?'|flat':'')+
    (poolInterface(m,object)?'|water':'')+panelKey(m,object)+mapVariant(object,m);
  function materialDescription(m,clippingFrame,topology='triangles',object=null,selected){
    if(conditioningHints&&(textureScan||frameTextures))registerConditioningHints(materialState(m),object);
    if(materialState(m)?.isShaderMaterial)return programDescription(m,topology,object);
    // The facade builds a fresh snapshot including device features. Share
    // it within this route decision only, never across materials or passes.
    const state=programSupport?.state?.();
    if(object&&programRoute()&&programSupport.shaderLibMaterial(m)){
      // GL point sizes need the program route; elsewhere the core path renders
      // what it admits and the ShaderLib program covers what it rejects.
      // GL point sizes, dashed lines (lineDistance) and line loops need their programs.
      // WebGL's normal ShaderLib writes packed normals directly. The native
      // node-material/core path converts that display color from sRGB first;
      // using it here corrupts normal-buffer inputs to every AO pass.
      if(m.isPointsMaterial||m.isLineDashedMaterial||m.isMeshMatcapMaterial||m.isMeshNormalMaterial||object.isLineLoop||object.isSprite)return programDescription(m,topology,object);
      // Keep GL stencil conversion on its existing ShaderLib route. The core
      // material mapper below follows WebGPU's unsigned reference contract.
      if((m.stencilWrite&&stencilAttachment)||state?.passState)return programDescription(m,topology,object);
      if(programToneMapping(state))return toneMappedProgram(()=>programDescription(m,topology,object));
      if(programColorOutput(state)||programDepthMode(state))return programDescription(m,topology,object);
      if(programTransmissionMode)return programDescription(m,topology,object);
      // Shader hooks (onBeforeCompile/onBeforeRender) need the material's own program.
      if(usesProgramGeometry(object,selected)||programHooked.has(object)||
        wireframeMaterial(m)&&(object.isInstancedMesh||hasThreeDeformation(object))||
        m.onBeforeCompile!==three.Material.prototype.onBeforeCompile||m.onBeforeRender!==three.Material.prototype.onBeforeRender)return programDescription(m,topology,object);
      // Program shadow maps are only read by programs: every receiver draws one.
      if(programLightMode&&programSupport.needsLights(m))return programDescription(m,topology,object);
      if(programEnvironmentOwned(state)&&(m.isMeshStandardMaterial||m.isMeshLambertMaterial||m.isMeshPhongMaterial))return programDescription(m,topology,object);
      // WebGL ShaderLib applies fog_fragment AFTER colorspace_fragment (blending in sRGB on
      // sRGB canvas output), whereas the core path blends fog in linear working space.
      if(sourceFog()!==null&&m.fog===true&&three.SRGBColorSpace!==undefined&&state?.outputColorSpace===three.SRGBColorSpace)return programDescription(m,topology,object);
      // Avoid throwing & capturing ThreeSceneError stacks every frame for ordinary
      // ShaderLib maps rejected by coreDescription, while still falling through to
      // coreDescription whenever an accessor or custom material hook must fail.
      {
        const ms=materialState(m);
        if(ms&&models.has(Object.getPrototypeOf(ms))&&
          ['lightMap','bumpMap','displacementMap','envMap'].some(k=>{const d=Object.getOwnPropertyDescriptor(ms,k);return d&&Object.hasOwn(d,'value')&&Boolean(d.value);})){
          const isPhys=Object.getOwnPropertyDescriptor(ms,'isMeshPhysicalMaterial')?.value===true;
          let hasDisallowedAccessor=false;
          for(const k of Object.getOwnPropertyNames(ms)){
            const d=Object.getOwnPropertyDescriptor(ms,k);
            if(d&&!Object.hasOwn(d,'value')&&!(k==='reflectivity'&&isPhys)){hasDisallowedAccessor=true;break;}
          }
          if(!hasDisallowedAccessor&&
            ms.onBeforeRender===three.Material.prototype.onBeforeRender&&
            ms.onBeforeCompile===three.Material.prototype.onBeforeCompile&&
            ms.customProgramCacheKey===(ms.isNodeMaterial?three.NodeMaterial:three.Material).prototype.customProgramCacheKey)
            return programDescription(m,topology,object);
        }
      }
      try{return coreDescription(m,clippingFrame,topology,object,selected);}
      catch(error){
        if(error?.code!=='THREE_SCENE_MATERIAL'&&error?.code!=='THREE_SCENE_TEXTURE')throw error;
        try{return programDescription(m,topology,object);}
        catch(programError){throw new ThreeSceneError(programError.code?.replace(/^THREE_(SCENE|PROGRAM|WEBGL_PROGRAM)_/,'')||'MATERIAL',`${error.message}; ShaderLib route: ${programError.message}`);}
      }
    }
    if(programToneMapping(state))fail('TONE_MAPPING',`In-shader tone mapping needs every draw on the program route: ${m?.type}`);
    if(programColorOutput(state))fail('MATERIAL',`The selected output color space needs the source material program: ${m?.type}`);
    if(programDepthMode(state))fail('DEPTH_MODE',`The selected depth mode needs the source material program: ${m?.type}`);
    return coreDescription(m,clippingFrame,topology,object,selected);
  }
  function checkMaterialWord(word,key){
    if(!Number.isFinite(Math.fround(finite(word,key))))fail('VALUE',`${key} exceeds the material f32 profile`);
  }
  function coreDescription(m,clippingFrame,topology='triangles',object=null,selected){
    const source=m;m=materialState(m);
    const shading=models.get(Object.getPrototypeOf(m));
    if(!shading)fail('MATERIAL',`Unsupported source material: ${m?.type}`);
    const primitive=m.isLineBasicMaterial?'line':m.isPointsMaterial?'point':'surface';
    // Wireframe meshes keep their full (lit, textured) material on line lists,
    // as the source WebGPU renderer draws them.
    const wire=wireframeMaterial(source)&&primitive==='surface'&&topology==='lines';
    if(topology!=='triangles'&&!wire&&primitive==='surface'&&shading!=='unlit')
      fail('MATERIAL',`Lit ${m.type} on ${topology} primitives is not admitted`);
    if(topology!=='triangles'&&!wire&&(m.map||m.alphaMap))fail('MATERIAL','Textured line/point primitives are not admitted');
    if(wire&&m.flatShading)fail('MATERIAL','Flat-shaded wireframes are not admitted');
    // Capture already checked and sealed ordinary private copies. Only the
    // physical alias still depends on a writable flag. For every other object
    // retain all descriptor probes, including proxy traps for symbols.
    let accessor=false,reflectivity=false;
    for(const key of isClosedThreeMaterialSnapshot(m)?fixedAccessorKeys:Reflect.ownKeys(m)){
      const descriptor=Object.getOwnPropertyDescriptor(m,key);
      if(descriptor&&typeof key==='string'&&!Object.hasOwn(descriptor,'value')){
        if(key==='reflectivity')reflectivity=true;
        else if(m===source||descriptor.get!==rejectQueuedMaterialAccess||descriptor.set!==rejectQueuedMaterialAccess)accessor=true;
      }
    }
    if(accessor||reflectivity&&!m.isMeshPhysicalMaterial)fail('HOOK','Accessor-backed material fields are not admitted');
    // The translated GL program cannot sample the local mirror. The
    // forward physical path supports clearcoat and authored F0/F90.
    const nativePhysical=m.isMeshPhysicalMaterial && (!programRoute() || object && surfaceLight?.planeReceiver?.(object));
    const liquid=waterTransmission!==null && object===waterTransmission;
    if(m.isMeshPhysicalMaterial){
      // With every physical extension neutral, r186 shades Physical exactly as
      // Standard: f0 = ((ior-1)/(ior+1))^2 * specularColor * specularIntensity = 0.04
      // and F90 = 1. Native clearcoat adds the pinned dielectric lobe; every
      // other active physical extension still requires its own implementation.
      // A selected pool uses the room shader's own Fresnel and refraction.
      const extension=[...(nativePhysical?[]:['clearcoat']),'sheen',...(liquid?[]:['transmission']),'iridescence','anisotropy','dispersion'].find(k=>m[k]!==0)??
        ((m._retroreflectivity??0)!==0?'retroreflectivity':null);
      if(extension)fail('MATERIAL',`MeshPhysicalMaterial ${extension} is not admitted yet`);
      if(!nativePhysical&&((!liquid&&m.ior!==1.5)||m.specularIntensity!==1||m.specularColor.r!==1||m.specularColor.g!==1||m.specularColor.b!==1))
        fail('MATERIAL','MeshPhysicalMaterial non-default ior/specular is not admitted yet');
      const map=[...(nativePhysical?[]:[...COAT_MAPS,...PHYSICAL_SPECULAR_MAPS].map(([key])=>key)),'sheenColorMap','sheenRoughnessMap','transmissionMap',
        'thicknessMap','iridescenceMap','iridescenceThicknessMap','anisotropyMap'].find(k=>m[k]!=null);
      if(map)fail('MATERIAL',`MeshPhysicalMaterial ${map} is not admitted yet`);
    }
    const vertex=fixedProgram(object,source);
    if(m.isNodeMaterial){
      // The source projection already selected the fixed program. Only
      // live or unselected materials still need graph admission here.
      if(!vertex||m===source){
        for(const key of Object.keys(m))if(key.endsWith('Node')&&m[key]!==null)fail('MATERIAL',`Custom ${key} on ${m.type} requires the node shader path`);
      }
      if(!['unlit','normal','matcap'].includes(shading)&&m.lights!==true)fail('MATERIAL','Node materials with lights disabled are not admitted');
    }
    if(m.onBeforeRender!==three.Material.prototype.onBeforeRender||m.onBeforeCompile!==three.Material.prototype.onBeforeCompile||
        m.customProgramCacheKey!==(m.isNodeMaterial?three.NodeMaterial:three.Material).prototype.customProgramCacheKey)fail('HOOK','Custom material shader/render hooks require their original component');
    if((wireframeMaterial(source)&&topology==='triangles')||m.alphaHash||m.alphaToCoverage||(!clippingEnabled&&m.clippingPlanes?.length))
      fail('MATERIAL','Wireframe, hashed/coverage alpha and clipping are not admitted');
    const raster=sourceRaster(liquid?Object.create(m,{transparent:{value:true}}):m,topology);
    if(m.alphaMap&&!alphaMaps)fail('MATERIAL','Enable alphaMaps before drawing source opacity textures');
    for(const key of ['lightMap','bumpMap','displacementMap','envMap'])if(m[key])fail('MATERIAL',`Unsupported source map: ${key}`);
    if(![0,1,2].includes(m.side)||!Number.isInteger(m.depthFunc)||!DEPTH[m.depthFunc])fail('MATERIAL','Unsupported side/depth state');
    if(finite(m.alphaTest,'alpha test')<0||m.alphaTest>1)fail('MATERIAL','Invalid source alpha test');
    if(shadowEnabled&&m.shadowSide!=null&&![0,1,2].includes(m.shadowSide))fail('SHADOW','Invalid source shadowSide');
    for(const key of ['transparent','vertexColors','depthTest','depthWrite','colorWrite'])
      if(typeof m[key]!=='boolean')fail('MATERIAL',`Expected boolean ${key}`);
    if((!vertex||m===source||m.transparent&&m.side===three.DoubleSide)&&typeof m.forceSinglePass!=='boolean')
      fail('MATERIAL','Expected boolean forceSinglePass');
    if(fogEnabled&&typeof m.fog!=='boolean')fail('MATERIAL','Expected boolean fog');
    let clipped=null;
    if(clippingEnabled){
      const clipIntersection=m.clipIntersection,clipShadows=m.clipShadows;
      if(typeof clipIntersection!=='boolean'||typeof clipShadows!=='boolean')fail('CLIPPING','Material clipping flags must be boolean');
      const planes=clippingFrame.localClippingEnabled?m.clippingPlanes:null;
      const clippingPlanes=planes===null?[]:sourcePlanes(planes);
      if(clippingFrame.planes.length+clippingPlanes.length>maxClippingPlanes)fail('CLIPPING','Combined global and material planes exceed capacity');
      clipped={clippingPlanes,clipIntersection,clipShadows};
    }
    const hashedAlphaKind=hashedAlphaKindOf(m);
    const promoteBimodal=hashedAlphaKind==='bimodal-blend';
    const options={shading,...(topology==='triangles'?{}:{topology}),vertexColors:vertex?.vertexColors??m.vertexColors,
      flatShading:shading!=='unlit'&&((vertex?.flatShading??m.flatShading)===true||implicitFlatOf(source,topology,object,selected)),
      // r186 NodeBuilder.isOpaque(): only non-transparent NormalBlending forces
      // output alpha to one; every other blending keeps the diffuse alpha.
      // F3D-VQ2.8: admitted bimodal foliage/hair cards render into opaque Thin-MRT
      // via temporal 3D hashed alpha without mutating material.transparent/alphaTest.
      alphaMode:promoteBimodal?'MASK':liquid||m.transparent||m.blending!==three.NormalBlending?'BLEND':m.alphaTest>0?'MASK':'OPAQUE',
      alphaCutoff:promoteBimodal?0.0:m.alphaTest>0?m.alphaTest:0.5,
      alphaTest:promoteBimodal?true:m.alphaTest>0,
      depthTest:m.depthTest,depthWrite:promoteBimodal?true:m.depthWrite,
      depthCompare:internalReversedZ?(REVERSED_DEPTH_COMPARE[DEPTH[m.depthFunc]]??DEPTH[m.depthFunc]):DEPTH[m.depthFunc],
      colorWrite:m.colorWrite};
    Object.assign(options,raster.options);
    if(internalReversedZ){
      if(typeof options.depthBias==='number'&&options.depthBias!==0)options.depthBias=-options.depthBias;
      if(typeof options.depthBiasSlopeScale==='number'&&options.depthBiasSlopeScale!==0)options.depthBiasSlopeScale=-options.depthBiasSlopeScale;
    }
    const values={baseColor:m.color?rgba(m.color,m.opacity):[1,1,1,m.opacity],...raster.values};
    // Blend a fraction of the real opaque scene through the chart-traced
    // image so submerged geometry outside the chart set remains visible.
    if(liquid)values.baseColor[3]*=1-0.32*m.transmission;
    let coat=null;
    if(nativePhysical){
      Object.assign(values,{ior:finite(m.ior,'ior'),specularIntensity:finite(m.specularIntensity,'specular intensity'),
        specularColor:rgb(m.specularColor)});
      if(values.ior<=0||values.specularIntensity<0)fail('VALUE','IOR must be positive and specular intensity nonnegative');
      if(finite(m.clearcoat,'clearcoat')<0||m.clearcoat>1)fail('VALUE','Clearcoat must be in [0,1]');
      if(m.clearcoat>0){
        if(topology!=='triangles')fail('MATERIAL','Native clearcoat requires triangle surfaces');
        coat={clearcoatFactor:m.clearcoat,clearcoatRoughnessFactor:finite(m.clearcoatRoughness,'clearcoat roughness'),
          ...(m.clearcoatNormalMap?{clearcoatNormalScale:[m.clearcoatNormalScale.x,m.clearcoatNormalScale.y]}:{})};
        if(coat.clearcoatRoughnessFactor<0||coat.clearcoatRoughnessFactor>1||
          Object.values(coat).flat().some(v=>!Number.isFinite(Math.fround(finite(v,'clearcoat parameter')))))
          fail('VALUE','Clearcoat parameters must fit finite f32 and roughness must be in [0,1]');
        options.mutableClearcoat=true;
      }
    }
    if(options.alphaTest&&!promoteBimodal)values.alphaCutoff=m.alphaTest;
    if(!['unlit','normal','matcap'].includes(shading)){
      const emission=rgb(m.emissive);
      for(let i=0;i<3;i++)emission[i]*=m.emissiveIntensity;
      values.emissiveFactor=emission;
    }
    if(shading==='phong'){values.specularColor=rgb(m.specular);values.shininess=m.shininess;}
    if(shading==='metallic-roughness'){
      values.metallicFactor=m.metalness;values.roughnessFactor=m.roughness;
      if(renderOptions.visualQuality?.pennerSss===true){
        const sss=evaluateSssActivation(m,renderOptions.visualQuality.presetName??'studio');
        if(sss.active){
          values.sssParams=[
            renderOptions.visualQuality.scatterThrough?0:sss.wrappedSssStrength,sss.backlitStrength,sss.attenuationDistance,sss.normalDistortion,
            sss.transmissionTint[0],sss.transmissionTint[1],sss.transmissionTint[2],sss.backlitPower,
            // A map of far sides shows where light leaves the body, not where it entered.
            sss.unmeasuredThickness,shadowEnabled&&object?.castShadow&&(m.shadowSide??(m.side===2?2:1))!==1?1:0,0,0,
          ];
        }
      }
    }
    let transform=null,mapChannels,mapTransforms,roughnessBinding;const textureKey=[];
    function texture(t,field,name){
      if(vertex?.unmapped||vertex?.mapChannel!==undefined&&name!=='map')return;
      const generated=field==='matcapTexture',input=passMaterialFrame?.dataMaps?.get(t)?.view??t;
      if(!(t instanceof three.Texture)||t.isCubeTexture||(t.isCompressedTexture===true&&!t.isCompressedArrayTexture&&Array.isArray(t.image))||t.isVideoTexture||(!generated&&!textureTransforms&&input.channel!==0))fail('TEXTURE','Expected a current, ordinary UV0 texture binding');
      const binding=textureBinding(t,null,false,webgpuMaps&&!textureScan?
        {object,material:source,state:m,lifetime:passMaterialFrame?.mapLifetimes?.get(source),field:name}:undefined);
      if(separateVariance && t===m.roughnessMap && !textures.has(t))roughnessBinding=binding;
      if(binding.sampleType&&binding.sampleType!=='float')fail('TEXTURE','Unfilterable float textures need the program route');
      options[field]={view:binding.view,sampler:binding.sampler};textureKey.push(field,t,binding.view,binding.sampler);
      if(textureTransforms&&field!=='gradientTexture'){
        const coordinate=uvApi.threeTextureCoordinates(input,three,{generated});
        if(!generated){
          const channel=vertex?.mapChannel??coordinate.channel;
          (mapChannels??={})[field]=channel;textureKey.push(channel);
        }
        (mapTransforms??={})[field]=coordinate.transform;
      }else if(field!=='gradientTexture'){
        if(input.matrixAutoUpdate)input.updateMatrix();const e=input.matrix.elements,next=[e[0],e[1],e[3],e[4],e[6],e[7]];
        if(transform&&!same(transform,next))fail('TEXTURE','Independent mutable map transforms require an extended geometry profile');
        transform=next;
      }
    }
    for(const [name,field] of MAPS)if(m[name])texture(m[name],field,name);
    if(shading==='matcap'&&m.matcap)texture(m.matcap,'matcapTexture','matcap');
    if(coat)for(const [name,field] of COAT_MAPS)if(m[name])texture(m[name],field,name);
    if(nativePhysical)for(const [name,field] of PHYSICAL_SPECULAR_MAPS)if(m[name])texture(m[name],field,name);
    if(m.metalnessMap||m.roughnessMap){
      if(m.metalnessMap===m.roughnessMap)texture(m.metalnessMap,'metallicRoughnessTexture','metalnessMap');
      else{
        if(programRoute())fail('TEXTURE','Independent metallic and roughness maps use the source ShaderLib program on the WebGL route');
        // Each source map has its own identity, channel and live UV transform.
        // A missing map leaves its scalar factor intact, without a dummy image.
        if(m.metalnessMap)texture(m.metalnessMap,'metallicTexture','metalnessMap');
        if(m.roughnessMap)texture(m.roughnessMap,'roughnessTexture','roughnessMap');
      }
    }
    if(m.normalMap){
      if(m.normalMapType!==three.TangentSpaceNormalMap)fail('MATERIAL','The current profile requires tangent-space normal maps');
      // r186 selects NormalRGPacking by source format, even for borrowed views.
      const format=(passMaterialFrame?.dataMaps?.get(m.normalMap)?.view??m.normalMap).format;
      if(format!==undefined&&(format===three.RGFormat||format===three.RED_GREEN_RGTC2_Format||format===three.RG11_EAC_Format)){
        options.packedNormalMap=true;
        textureKey.push('packed-normal');
      }
      values.normalScale=[m.normalScale.x,m.normalScale.y];
    }
    if(m.aoMap)values.occlusionStrength=m.aoMapIntensity;
    if(transform)values.uvTransform=transform;
    for(const key in values)if(Object.hasOwn(values,key)){
      const value=values[key];
      if(Array.isArray(value)){
        for(let i=0;i<value.length;i++)checkMaterialWord(value[i],key);
      }else checkMaterialWord(value,key);
    }
    if(values.baseColor.some(v=>v<0)||m.opacity>1||(!['unlit','matcap'].includes(shading)&&values.baseColor.some(v=>v>1))||
        values.emissiveFactor?.some(v=>v<0)||values.specularColor?.some(v=>v<0)||values.shininess<0||
        values.metallicFactor<0||values.metallicFactor>1||values.roughnessFactor<0||values.roughnessFactor>1||
        values.occlusionStrength<0||values.occlusionStrength>1)fail('VALUE','Source material is outside the admitted factor profile');
    if(mapChannels)options.mapChannels=mapChannels;
    if(mapTransforms)values.mapTransforms=mapTransforms;
    const epoch=trackMaterial(source);
    // Draw a flat pool once, from either side. The fragment shader selects
    // the index ratio from the eye height. Leave material.side untouched.
    const sides=poolInterface(source,object)?['double']:!promoteBimodal&&m.transparent&&m.side===three.DoubleSide&&!m.forceSinglePass?['back','front']:[['front','back','double'][m.side]];
    // Let authored normals, relief and finish maps win. Decide this from the
    // accepted material, never from a later mutation of the public mesh.
    const plain=!!studioFootprint && shading==='metallic-roughness' && !m.isMeshPhysicalMaterial &&
      options.alphaMode==='OPAQUE' && !textureKey.length && !m.vertexColors && !m.bumpMap && !m.wireframe;
    const bare=plain && !values.emissiveFactor.some(x=>x>0);
    const paving=bare && values.roughnessFactor>=.15 && values.roughnessFactor<=.41 && values.metallicFactor<=.08;
    const exterior=bare && !m.envMap && !m.alphaHash && topology==='triangles';
    // Single panes need a semantic cue. The renderer can also recognize
    // repeated thin panes from the resident instance stream.
    const clearPane=exterior && values.roughnessFactor<.29 && values.metallicFactor<=.08;
    const glazing=clearPane && (windowName.test(m.name)||windowName.test(object?.name));
    const paint=values.baseColor;
    const repeated=clearPane && !m.name && !object?.name && object?.isInstancedMesh &&
      Math.max(paint[0],paint[1],paint[2])<.12 &&
      Math.min(paint[0],paint[1],paint[2])>=.30*Math.max(paint[0],paint[1],paint[2]);
    const backlit=plain && !bare && !m.name && !object?.name && object?.isInstancedMesh &&
      !m.envMap && !m.alphaHash && topology==='triangles' && values.metallicFactor<=.08 &&
      values.emissiveFactor[0]>=values.emissiveFactor[1] && values.emissiveFactor[1]>=values.emissiveFactor[2] &&
      values.emissiveFactor[2]>.04*values.emissiveFactor[0];
    let finish=0;
    if(renderOptions.visualQuality?.forwardStudio && m.isMeshStandardMaterial && m.map &&
        !m.normalMap && !m.roughnessMap && !m.metalnessMap && !m.bumpMap && !coat &&
        !m.transparent && !m.transmission && !m.alphaTest && !m.alphaMap && !m.emissiveMap &&
        m.map.wrapS===three.RepeatWrapping && m.map.wrapT===three.RepeatWrapping &&
        Math.max(Math.abs(m.map.repeat.x),Math.abs(m.map.repeat.y))>1){
      finish=/(?:^|[ _.-])(?:tiles?|ceramic|porcelain)(?:$|[ _.-])/i.test(m.name+' '+m.map.name)?2:1;
    }
    // One immutable layout per shading model for ordinary front faces. Only
    // share pipeline inputs. Colors, maps, clips and Studio cues stay local.
    const ordinary=epoch===0&&topology==='triangles'&&sides.length===1&&sides[0]==='front'&&
      !options.vertexColors&&!options.flatShading&&options.alphaMode==='OPAQUE'&&!options.alphaTest&&
      options.depthTest&&options.depthWrite&&options.colorWrite&&m.depthFunc===three.LessEqualDepth&&
      raster.key==='{}'&&!coat&&!hashedAlphaKind&&!textureKey.length&&(!shadowEnabled||m.shadowSide==null);
    return sides.map(side=>{
      const layout=ordinary&&opaqueLayouts.get(shading);
      const config=layout?layout.config:{...options,side};
      const structural=layout?layout.structural:[epoch,shading,topology,side,config.vertexColors,config.flatShading,config.alphaMode,config.alphaTest,!!coat,
        config.depthTest,config.depthWrite,config.depthCompare,config.colorWrite,raster.key,...(hashedAlphaKind?[hashedAlphaKind]:[]),...(shadowEnabled?[m.shadowSide??null]:[]),...textureKey];
      if(ordinary&&!layout)opaqueLayouts.set(shading,{config,structural});
      return {options:config,values,structural,clipped,coat,hashedAlphaKind,finish,paving,exterior,glazing,repeated,backlit,roughnessBinding,...(fogEnabled?{receiveFog:m.fog}:{})};
    });
  }
  // Derived wireframe geometries share the source attributes; only the edge
  // index is owned. Rebuilt when the source index/position version or identity
  // changes (r186 Geometries.getWireframeIndex), with drawRange scaled by two.
  const wireframes=new WeakMap();
  function wireframeGeometry(g){
    if(instanceHistory?.wireframeGeometry)return instanceHistory.wireframeGeometry(g,{accept:busy&&!preparing});
    const position=g.attributes.position,index=g.index;
    if(!position)fail('GEOMETRY','Wireframe geometry requires positions');
    const version=index?index.version:position.version,id=index??position;
    let w=wireframes.get(g);
    if(!w)wireframes.set(g,w={geometry:new three.BufferGeometry(),version:-1,id:null});
    const derived=w.geometry;
    for(const [name,attribute] of Object.entries(g.attributes))if(derived.attributes[name]!==attribute)derived.setAttribute(name,attribute);
    for(const name of Object.keys(derived.attributes))if(!g.attributes[name])derived.deleteAttribute(name);
    if(w.version!==version||w.id!==id){
      const indices=[];
      if(index){const a=index.array;for(let i=0;i<a.length;i+=3)indices.push(a[i],a[i+1],a[i+1],a[i+2],a[i+2],a[i]);}
      else for(let i=0,l=position.array.length/3-1;i<l;i+=3)indices.push(i,i+1,i+1,i+2,i+2,i);
      derived.setIndex(new (position.count>=65535?three.Uint32BufferAttribute:three.Uint16BufferAttribute)(indices,1));
      w.version=version;w.id=id;
    }
    const range=g.drawRange;
    derived.setDrawRange(range.start*2,range.count===Infinity?Infinity:range.count*2);
    return derived;
  }
  // Textures whose source data is not ready yet (e.g. an image still loading).
  let pendingTextures=new WeakSet();
  function placeholderBinding(texture=null,reflection=null){
    return textureBindings.placeholder(texture,reflection);
  }
  // Texture discovery, preparation, validation and submission consult the
  // same accepted programs. Retain one layout per program, never the mesh,
  // geometry, uniforms or selected draw ranges.
  const nativeDescriptions=new WeakMap();
  function nodeDescription(binding){
    const {nodeProgram,raster,material}=binding;
    const topology=nodeProgram.topology??(nodeProgram.wireframe?'lines':'triangles');
    const stripIndexFormat=nodeProgram.stripIndexFormat;
    const epoch=trackMaterial(material),key=nodeProgram.key,rasterKey=binding.bundleRasterKey??threeSceneRasterKey(raster);
    const last=nativeDescriptions.get(nodeProgram);
    if(last&&last.options.raster===raster){
      const state=last.structural;
      if(state[0]===epoch&&state[2]===key&&state[3]===topology&&state[4]===stripIndexFormat&&state[5]===rasterKey)
        return last;
    }
    const desc={nodeProgram,options:{nodeProgram,raster,topology,...(stripIndexFormat?{stripIndexFormat}:{})},values:{},clipped:null,
      structural:[epoch,'native-node',key,topology,stripIndexFormat,rasterKey]};
    if(Object.isFrozen(nodeProgram)&&Object.isFrozen(raster))nativeDescriptions.set(nodeProgram,desc);
    return desc;
  }
  function canMoveProgramGeometry(oldSource,targetSource,gpu){
    const oldMap=programGeometries.get(oldSource),targetMap=programGeometries.get(targetSource);
    if(!oldMap)return false;
    let found=false;
    for(const [k,g] of oldMap)if(g===gpu){
      found=true;
      if(targetMap?.has(k)&&targetMap.get(k)!==gpu)return false;
    }
    return found;
  }
  // Native bindings (including retired siblings) share one authoritative
  // source per allocation. A replacement needn't walk the entire scene.
  function bindingSource(entry){
    return entry.nodeProgram?programGeometrySource(entry.programGeometry,device):entry.programSource;
  }
  function replacementBinding(records,desc,targetSource,geometryKey){
    return records?.find(e=>{
      if(e.mesh.disposed||!e.nodeProgram||!e.programGeometry||!same(e.structural,desc.structural))return false;
      const source=bindingSource(e);
      return (geometryKey===undefined||programGeometries.get(source)?.get(geometryKey)===e.programGeometry)&&
        isSameResidencyBundleReplacement(source,targetSource)&&canMoveProgramGeometry(source,targetSource,e.programGeometry)&&
        canReplaceImmutableProgramGeometry(e.programGeometry,device,targetSource);
    });
  }
  function commitProgramGeometryReplacement(gpu,oldSource,targetSource){
    if(!replaceImmutableProgramGeometry(gpu,device,targetSource))
      fail('PREPARE','Prepare the captured native node program before drawing it');
    const oldMap=programGeometries.get(oldSource);
    if(oldMap){
      let targetMap=programGeometries.get(targetSource);
      if(!targetMap)programGeometries.set(targetSource,targetMap=new Map());
      for(const [k,g] of [...oldMap])if(g===gpu){oldMap.delete(k);targetMap.set(k,gpu);}
      if(!oldMap.size)programGeometries.delete(oldSource);
    }
  }
  function nativeDrawBinding(packet,planned=null){
    // A recorded bundle preserves its frozen program and raster selection.
    // Match it once per published lookup. The mesh can still be disposed or
    // move to a newer geometry generation between preflight and submission.
    const source=packet.binding,targetSource=source.programGeometry??source.geometry;
    const entry=packet.nodeBundle&&nativeBundleBindings.get(source);
    const current=entry&&entry.key===packet.object&&entry.material===packet.material&&
      !entry.mesh.disposed&&bindingSource(entry)===targetSource&&materials.get(entry.material)?.epoch===entry.structural[0];
    const desc=current?null:nodeDescription(source);
    const records=current?null:lookup.get(packet.object)?.get(packet.material);
    let binding=current?entry:null;
    if(records)for(const candidate of records){
      if(!candidate.mesh.disposed&&candidate.nodeProgram&&bindingSource(candidate)===targetSource&&
          same(candidate.structural,desc.structural)){binding=candidate;break;}
    }
    if(binding){
      if(planned?.has(binding.programGeometry)&&planned.get(binding.programGeometry).targetSource!==targetSource)
        fail('PREPARE','Prepare the captured native node program before drawing it');
      if(!current&&packet.nodeBundle&&source.bundle&&source.bundleRasterKey!==undefined&&
          source.material===packet.material&&source.object===packet.object&&Object.isFrozen(source)&&Object.isFrozen(source.nodeProgram)){
        // Publishing a new lookup clears these matches before removing any
        // material listeners. Disposal still advances the live epoch in place.
        nativeBundleBindings.set(source,binding);
      }
      return binding;
    }
    if(planned){
      binding=replacementBinding(records,desc,targetSource);
      if(binding){
        const existing=planned.get(binding.programGeometry);
        if(existing){
          if(existing.targetSource!==targetSource)
            fail('PREPARE','Prepare the captured native node program before drawing it');
        }else planned.set(binding.programGeometry,{oldSource:bindingSource(binding),targetSource});
        return binding;
      }
    }
    fail('PREPARE','Prepare the captured native node program before drawing it');
  }
  function nativeDrawDemand({draws}){
    if(batchDisjointViews===false||!draws[0]?.nodeViews)return draws.length;
    let count=0;
    for(const draw of draws)count+=draw.nodeViews?.length??1;
    return Math.max(count,draws.length);
  }
  function assertNativePrepared(nodeFrame){
    live();
    // Preparation is retryable only before resource transactions. In
    // particular, borrowed framebuffer destinations terminalize callback
    // failures because those callbacks may already have submitted GPU writes.
    if(preparedNodeDraws<maxNodeDraws&&nativeDrawDemand(nodeFrame)>preparedNodeDraws)
      fail('PREPARE','Reserve uniform pages for the larger native pass');
    const planned=new Map();
    for(const packet of nodeFrame.draws)nativeDrawBinding(packet,planned);
  }
  function desired(nodes,stagingPlan){
    const clippingFrame=clippingState();
    const out=[],descriptions=new Map(),seen=new Map(),usedGeometry=new Set(),usedInstances=new Set(),usedDeformations=new Set();
    const get=(m,topology='triangles',object=null)=>{
      let byTopology=descriptions.get(m);if(!byTopology)descriptions.set(m,byTopology=new Map());
      const key=descriptionKey(m,topology,object);
      if(!byTopology.has(key)){
        const describe=()=>materialDescription(m,clippingFrame,topology,object);
        // Every child needs its own transmission sampler group even when it
        // shares a material and shader with all other views. Keep these variants
        // together so preparing a later child cannot evict an earlier binding.
        const cameras=programCamera?.isArrayCamera&&m.transmission>0?programCamera.cameras:null;
        byTopology.set(key,cameras?.length?cameras.flatMap(child=>inTransmissionView(child,describe)):describe());
      }
      return byTopology.get(key);
    };
    if(programRoute())programSupport.setLights(programLightList(programCamera));
    for(const object of nodes)if(drawable(object)||loopDrawn(object)){
      if(excludedNodeObject(object)||capturedNodeObject(object)||fixedGeometry(object)===null)continue;
      const topology=topologyOf(object),fixed=fixedGeometry(object);
      const g=fixed?.geometry??executionGeometry(object.geometry),instanceSource=!fixed&&object.isInstancedMesh?executionInstance(object):null;
      const deformationSource=!fixed&&hasThreeDeformation(object)?object:null,key=deformationSource??instanceSource??g;
      const instanceSignature=instanceSource&&!instancedMorph(instanceSource)?instanceAdmission(instanceSource).signature:null;
      const captured=passMaterialFrame?.instanceFrame;
      const prop=surfaceLight && captured?.roomOnly?.get(object);
      // A lighting-only panel already has its chart input. Preparing a
      // camera binding here would acknowledge a texture the draw never used.
      if(prop && passMaterialFrame.roomMaskPanels?.has(object) && !stagingPlan?.casters.has(object))continue;
      // Only texture-free solids can enter here after the texture scan.
      // Prepare their own binding so a later camera turn can use it directly.
      const hidden=prop||(captured?.staging&&stagingPlan?.synthesized&&stagingPlan.casters.has(object)&&captured.staging.offCamera.get(object));
      const source=hidden?[hidden]:sourceMaterials(object);
      for(const original of source){
        if(!original||!colorPhaseEnabled(original,object)&&!(shadowEnabled&&object.castShadow))continue;
        // The original controls list admission, not the selected program. Do not
        // compile its shader or upload its maps when an override suppresses them.
        const m=colorMaterial(original);
        if(fixed?.groupPrograms&&!fixed.groupPrograms.has(m))continue;
        const wire=object.isMesh&&wireframeMaterial(m);
        const isProgram=programCapable(m)&&get(m,wire?'lines':topology,object).some(d=>d.program);
        if(wire&&!isProgram&&(instanceSource||deformationSource))fail('MATERIAL','Wireframe instanced or deformed meshes are not admitted');
        const t=wire?'lines':topology,geometry=wire?wireframeGeometry(g):g,itemKey=isProgram?programKeyOf(object):wire?geometry:key;
        let set=seen.get(itemKey);if(!set)seen.set(itemKey,set=new Map());
        const route=isProgram?t+'|program':t+vertexVariant(object,m)+mapVariant(object,m);
        const topologies=set.get(m)??new Set();if(topologies.has(route))continue;topologies.add(route);set.set(m,topologies);
        usedGeometry.add(geometry);if(instanceSource&&!isProgram)usedInstances.add(instanceSource);
        if(deformationSource)usedDeformations.add(deformationSource);
        if(usedDeformations.size>maxDeformedMeshes)fail('LIMIT','Source deformed mesh capacity exceeded');
        for(const desc of get(m,t,object)){
          if(desc.program){out.push({key:itemKey,geometry,instanceSource:null,instanceSignature:null,deformationSource:null,material:m,desc,programSource:programSource(object,wire)});continue;}
          if(desc.options.mapChannels)uvApi.checkThreeMapChannels(g,desc.options.mapChannels);
          out.push({key:itemKey,geometry,objectGeometry:object.geometry,instanceSource,instanceSignature,deformationSource,material:m,desc});
          if(out.length>maxBindings||usedGeometry.size>maxGeometries||usedInstances.size>maxInstanceMeshes)fail('LIMIT','Source geometry/material binding capacity exceeded');
        }
      }
    }
    if(passNodeFrame)for(const binding of passNodeFrame.bindings){
      usedGeometry.add(binding.geometry);
      out.push({key:binding.object,geometry:binding.geometry,instanceSource:null,instanceSignature:null,deformationSource:null,
        material:binding.material,desc:nodeDescription(binding),programSource:binding.programGeometry??binding.geometry});
    }
    const bg=programBackground(null,null,nodes);
    if(bg)for(const desc of get(bg.material,'triangles',bg))out.push({key:programKeyOf(bg),geometry:bg.geometry,instanceSource:null,instanceSignature:null,deformationSource:null,material:bg.material,desc,programSource:programSource(bg)});
    if(usedGeometry.size>maxGeometries||usedInstances.size>maxInstanceMeshes||out.length>maxBindings)fail('LIMIT','Source geometry/instance/material binding capacity exceeded');
    return out;
  }
  /** Texture scan; a program draw that needs shadows the core map cannot give it
   * switches this bridge to program shadow maps (sticky) and rescans. */
  function scanWithShadowRoute(){
    try{return scanTextures();}
    catch(error){
      if(error?.code!=='THREE_SCENE_PROGRAM_SHADOW'||programShadowSticky||!programSupport?.createShadows)throw error;
      programShadowSticky=true;pendingTextures=new WeakSet();pmremRequests=new Set();cubeRequests=new Set();sceneRequests=new Set();
      return scanTextures();
    }
  }
  function scanTextures(){
    resetConditioningUses();
    textureScan=new Set();
    try{
      const nodes=passMaterialFrame?.shadowOnly?null:graph();
      if(programShadowMode||passMaterialFrame?.shadowOnly){
        const camera=shadowView();
        try{shadowMoments=programShadows().scanTextures(castingLights(camera),shadowScene(),camera,shadowControls(),shadowRenderer());}
        catch(error){shadowBoundary(error);}
      }
      if(nodes)desired(nodes);
      return textureScan;
    }finally{textureScan=null;shadowMoments=null;}
  }
  function sameDesired(a,b){return a.length===b.length&&a.every((item,i)=>item.key===b[i].key&&item.geometry===b[i].geometry&&item.programSource===b[i].programSource&&item.deformationSource===b[i].deformationSource&&item.instanceSignature===b[i].instanceSignature&&item.material===b[i].material&&same(item.desc.structural,b[i].desc.structural));}
  // Cameras of one frame (a main view, robot eyes, a shadow pass) each capture
  // their own draws: the objects they see, through source views of their own.
  // Native node draws one pass leaves out stay resident for RETAIN_PREPARES
  // preparations, so the next camera reuses their geometry residency, record
  // and pipeline instead of rebuilding them. Retired draws are only found
  // through lookup when a later frame captures them again.
  // Together with the published draws they stay within maxBindings (the
  // renderer holds 2*maxBindings meshes across a preparation) and within
  // RETAIN_BYTE_SHARE of the geometry budget, oldest dropped first.
  const RETAIN_PREPARES=8,RETAIN_BYTE_SHARE=0.75;
  function retainUndrawn(next){
    const drawn=new Set(next),kept=[];
    for(const [entry,age] of retired)if(!drawn.has(entry))kept.push([entry,age+1]);
    for(const entry of entries)if(!drawn.has(entry)&&!retired.has(entry))kept.push([entry,1]);
    // A storage view drawn now replaces its base view's draws for good.
    const replaced=new Set();
    for(const entry of next){const base=bundleGeometryBase(bindingSource(entry));if(base)replaced.add(base);}
    // Composer ping-pong inputs and multi-use blur targets alternate two
    // immutable bindings on one private quad. Keep just the preceding draw
    // when it shares the same geometry and layout. Lookup still checks the
    // material, program, raster, texture, view and sampler on every use.
    const quad=fullscreenPass&&next.length===1&&next[0].programGeometry?next[0]:null;
    // Pass variants and direct bindings keep their own lifetimes.
    const retainable=kept.filter(([entry,age])=>(entry.nodeProgram===true||
      (quad&&age===1&&entries.length===1&&entry.programGeometry===quad.programGeometry&&entry.signature===quad.signature))&&
      entry.programGeometry&&entry.passVariant!==true&&entry.direct!==true&&
      // A source its bundle owner retired (replaced attributes) is never drawn again.
      !entry.mesh.disposed&&age<=RETAIN_PREPARES&&!isRetiredBundleGeometry(bindingSource(entry))&&!replaced.has(bindingSource(entry)))
      .sort((a,b)=>a[1]-b[1]);
    const gpus=new Set(next.map(e=>e.programGeometry).filter(Boolean));
    let bytes=sumBytes(0,geometries.values());for(const gpu of gpus)bytes+=gpu.bufferBytes;
    const out=new Map();
    for(const [entry,age] of retainable){
      if(next.length+out.size>=maxBindings)break;
      const gpu=entry.programGeometry,more=gpus.has(gpu)?0:gpu.bufferBytes;
      if(bytes+more>RETAIN_BYTE_SHARE*maxGeometryBytes)continue;
      out.set(entry,age);if(more){gpus.add(gpu);bytes+=more;}
    }
    return out;
  }
  // A residency that would exceed the geometry budget first displaces the
  // retired draws: wait until submitted work no longer reads them, then free
  // the residencies only they hold.
  async function evictRetired(next){
    if(!retired.size)return false;
    await wait(bridge.whenIdle());live();
    const keep=new Set([...entries,...next].map(e=>e.programGeometry).filter(Boolean));
    for(const entry of retired.keys())entry.mesh.dispose();
    retired=new Map();
    for(const [source,byKey] of programGeometries){
      for(const [key,gpu] of byKey)if(!keep.has(gpu)){gpu.dispose();byKey.delete(key);}
      if(!byKey.size)programGeometries.delete(source);
    }
    return true;
  }
  function publish(next,nextRetired,usedGeometry,usedInstances){
    const drawn=new Set(next);
    for(const entry of entries)if(!drawn.has(entry)&&!nextRetired.has(entry))entry.mesh.dispose();
    for(const entry of retired.keys())if(!drawn.has(entry)&&!nextRetired.has(entry))entry.mesh.dispose();
    retired=nextRetired;
    entries=next;lookup=new Map();nativeBundleBindings=new WeakMap();const usedMaterials=new Set();
    for(const entry of [...next,...retired.keys()]){
      let byMaterial=lookup.get(entry.key);if(!byMaterial)lookup.set(entry.key,byMaterial=new Map());
      let records=byMaterial.get(entry.material);if(!records)byMaterial.set(entry.material,records=[]);records.push(entry);usedMaterials.add(entry.material);
    }
    const usedDeformations=new Set(next.map(e=>e.deformation).filter(Boolean));
    for(const [source,gpu] of deformations)if(!usedDeformations.has(gpu)){gpu.dispose();deformations.delete(source);}
    for(const gpu of usedDeformations){deformations.set(gpu.source,gpu);pendingDeformations.delete(gpu);}
    for(const [g,gpu] of geometries)if(!usedGeometry.has(g)){gpu.dispose();geometries.delete(g);}
    const usedProgramGpus=new Set([...next,...retired.keys()].map(e=>e.programGeometry).filter(Boolean));
    for(const [source,byKey] of programGeometries){
      for(const [key,gpu] of byKey)if(!usedProgramGpus.has(gpu)){gpu.dispose();byKey.delete(key);}
      if(!byKey.size)programGeometries.delete(source);
    }
    for(const [source,gpu] of instances)if(!usedInstances.has(source)){gpu.dispose();instances.delete(source);}
    for(const [m,state] of materials)if(!usedMaterials.has(m)){m.removeEventListener('dispose',state.listener);materials.delete(m);}
  }
  /** One retry per mesh the core deformer refused at capture: the next pass
   * describes it as its ShaderLib program. */
  async function prepare(options={}){
    if(!options||typeof options!=='object'||Array.isArray(options)||Object.keys(options).some(k=>!['overrideMaterial','nodeFrame','backgroundState','materialFrame','excludedObjects'].includes(k)))
      fail('OPTIONS','Expected preparation options with optional overrideMaterial, native node frame and background state');
    const explicit=Object.hasOwn(options,'overrideMaterial');
    const selected=explicit?options.overrideMaterial:scene.overrideMaterial;
    for(let attempt=0;;attempt++){
      try{passNodeFrame=options.nodeFrame??null;passBackgroundState=options.backgroundState;passMaterialFrame=options.materialFrame??null;passExcludedObjects=options.excludedObjects??null;return await prepareOnce(selected,!explicit);}
      catch(error){if(error?.code!=='THREE_SCENE_DEFORMATION_ROUTE'||attempt>=8)throw error;}
    }
  }
  async function prepareOnce(selectedOverride,observeLiveOverride){
    live();if(busy)fail('REENTRANT','A source-scene operation is already running');busy=true;preparing=true;
    selectTextures(passMaterialFrame);
    passOverride=selectedOverride;
    const created=[],added=[],addedInstances=[],createdDeformations=[],nextDeformations=new Map(),createdCasters=[];
    let nextShadow=shadowOwner,nextEnvironment=environmentOwner,nextAutoIbl=autoIblOwner,nextAutoIblBgSignature=autoIblBgSignature,nextBackground=backgroundOwner;
    const nextCasters=new Map();
    try{
      if(programRoute())programCamera=programSupport.state?.().cameraSnapshot??programCamera;
      // Validate all source materials and texture inputs before allocating any
      // textures. Temporary inspection placeholders never reach renderer.addMesh.
      pendingTextures=new WeakSet();pmremRequests=new Set();cubeRequests=new Set();sceneRequests=new Set();
      let owned;
      owned=scanWithShadowRoute();
      // Each captured child can need a distinct slot in the same submission.
      // Grow before resource effects, never inside a draw.
      // compileAsync can register all bindings with an empty draw list.
      const demand=passNodeFrame?Math.max(1,nativeDrawDemand(passNodeFrame)):0;
      if(demand>preparedNodeDraws&&preparedNodeDraws<maxNodeDraws){
        const count=Math.min(maxNodeDraws,Math.max(256,2**Math.ceil(Math.log2(demand))));
        await prepareNodeDraws(count);live();
        preparedNodeDraws=count;
      }
      // The scan admits version-zero storage only for the built-in batching ids;
      // ordinary unrequested sources remain typed defaults. No upload is implied.
      // Preparation may grow source residency. Prior history consumers are
      // already submitted; retire their cache before sharing that byte budget.
      releaseBatchHistory();
      // A later object can register a shared instance-morph Source during the
      // scan. Earlier aliases then belong to that same borrowed history.
      textureOwner?.prepare([...owned].filter(texture=>!textures.has(texture)),{initialize:true});
      await wait(textureBindings.prepare());live();
      preparedShadowMode=programShadowMode;
      if(programShadowMode||passMaterialFrame?.shadowOnly){
        const camera=shadowView();
        await wait(programShadows().prepare(castingLights(camera),shadowScene(),camera,shadowControls(),shadowRenderer())).catch(shadowBoundary);live();
      }
      if(passMaterialFrame?.shadowOnly){
        textureOwner?.update(owned);retainTextures(owned);
        preparedShadowOnly=true;prepareVersion++;return bridge;
      }
      // PMREM sources are owned textures now; generate their cube-UV targets
      // before the descriptions that bind them.
      for(const source of pmremRequests)if(!pendingTextures.has(source)){await wait(pmrem().generate(source));live();}
      for(const source of cubeRequests)if(!pendingTextures.has(source)){await wait(pmrem().convert(source));live();}
      for(const source of sceneRequests){await wait(pmrem().generateScene(source));live();}
      const nodes=graph(),next=[];
      const selShadow=shadowEnabled?resolveShadowSelection(nodes,null):{light:null,plan:null};
      const selected=selShadow.light,prepStagingPlan=selShadow.plan;
      const request=desired(nodes,prepStagingPlan);
      const shadowSignature=selected?shadowApi.inspectThreeShadow(selected,three).signature:null;
      const selectedBackground=backgroundEnabled?sourceBackground():null;
      const backgroundSignature=selectedBackground?backgroundApi.inspectThreeBackground(selectedBackground,three,backgroundOptions).signature:null;
      const needsSky=borrowSky&&request.some(item=>item.desc.options.shading==='metallic-roughness');
      declinedSky=null;
      const selectedEnvironment=coreEnvironment(needsSky);
      const environmentSignature=selectedEnvironment?environmentApi.inspectThreeEnvironment(selectedEnvironment,three,environmentOptions).signature:null;
      for(const item of request){
        live();let gpu,signature,deformation=null;
        if(item.desc.program||item.desc.nodeProgram){
          const native=!!item.desc.nodeProgram,compiled=item.desc.nodeProgram??item.desc.program;
          let byKey=programGeometries.get(item.programSource);
          if(!byKey)programGeometries.set(item.programSource,byKey=new Map());
          // Native triangles use r186's widened index upload. A line strip
          // sharing this geometry still needs its declared strip index format.
          const topology=item.desc.options.topology;
          const geometryKey=native&&topology==='triangles'?'webgpu-triangles:'+compiled.attributesKey:compiled.attributesKey;
          gpu=byKey.get(geometryKey);
          // A new program elsewhere can send an entire scene back through
          // preparation. Preserve the same retired-buffer reuse as a warm draw.
          if(native&&!gpu){
            const prior=replacementBinding(lookup.get(item.key)?.get(item.material),item.desc,item.programSource,geometryKey);
            if(prior){
              gpu=prior.programGeometry;
              commitProgramGeometryReplacement(gpu,bindingSource(prior),item.programSource);
            }
          }
          if(!gpu){
            // Both transmission replay and the main pass read this private
            // attribute. Never attach it to the public geometry or its export.
            const ao=compiled.vertexAo && dracoOcclusion(item.programSource);
            const create=()=>(native?createGpuProgramGeometry:programSupport.createGeometry)(device,item.programSource,native?compiled.attributes:compiled.program.reflection.attributes,{...geometryOptions,maxBytes:maxGeometryBytes,
              ...(ao?{privateAttribute:{name:'f3dAssetAo',attribute:new three.BufferAttribute(ao.data,1)}}:{}),
              instanceHistory,sceneOwnedBuffers:true,account:geometryAccount,
              ...(native?{attributeTypes:'webgpu',topology}:{}),
              maxInitialBytes:Math.max(0,maxGeometryBytes-geometryBytes())});
            try{gpu=create();}
            catch(error){
              if(!String(error?.code).endsWith('_LIMIT')||!await evictRetired(next))throw error;
              gpu=create();if(!programGeometries.has(item.programSource))programGeometries.set(item.programSource,byKey);
            }
            byKey.set(geometryKey,held(geometryAccount,gpu));
          }else gpu.update({maxAdditionalBytes:Math.max(0,maxGeometryBytes-geometryBytes())});
          signature=programSignature((native?programGeometrySnapshot:programSupport.geometrySnapshot)(gpu,device),native,item.desc.options.topology);
          let entry=lookup.get(item.key)?.get(item.material)?.find(e=>!e.mesh.disposed&&e.programGeometry===gpu&&e.signature===signature&&same(e.structural,item.desc.structural));
          if(!entry){
            const mesh=await wait(renderer.addMesh(gpu,item.desc.options));
            entry={key:item.key,geometry:item.geometry,instanceSource:null,instanceSignature:null,material:item.material,structural:item.desc.structural,
              topology:item.desc.options.topology,signature,deformation:null,mesh,programGeometry:gpu,
              programSource:native?undefined:item.programSource,nodeProgram:native};created.push(entry);live();
          }
          next.push(entry);
          continue;
        }
        if(item.deformationSource){
          deformation=nextDeformations.get(item.deformationSource);
          if(!deformation){
            const old=deformations.get(item.deformationSource);
            if(old?.matches())deformation=old;
            else{
              const available=maxDeformationBytes-deformationBytes();
              if(available<1)fail('LIMIT','Deformation replacement exceeds the old-plus-new GPU budget');
              try{deformation=await createGpuThreeDeformation(device,item.deformationSource,{...deformationOptions,three,sourceAttributeCallbacks,
                motionHistory:Boolean(renderOptions.mrtGbuffer),maxBytes:available,signal:deformationLifetime.signal,cache:deformationInputs});}
              catch(error){
                // Data the core deformer refuses at capture (e.g. a non-affine
                // inverse bind): the object's ShaderLib program takes it instead.
                const object=item.deformationSource,list=colorMaterials(object);
                if(!String(error?.code).startsWith('THREE_DEFORMATION_')||!programRoute()||!list.every(m=>!m||programCapable(m)))throw error;
                programDeformed.add(object);
                fail('DEFORMATION_ROUTE','A deformed mesh moved to its ShaderLib program');
              }
              pendingDeformations.add(deformation);createdDeformations.push(deformation);live();
            }
            nextDeformations.set(item.deformationSource,deformation);
          }
          gpu=deformation.deformer;signature=deformation.signature;
        }else{
          gpu=geometries.get(item.geometry);
          if(!gpu){
            try{gpu=createGpuBufferGeometry(device,item.geometry,{...geometryOptions,maxBytes:maxGeometryBytes,sourceAttributeCallbacks,instanceHistory,sceneOwnedBuffers:true,
              account:geometryAccount,maxInitialBytes:Math.max(0,maxGeometryBytes-geometryBytes())});}
            catch(error){
              // WebGL surface: a geometry layout the core cannot stream (e.g. an
              // extra lineDistance attribute) is drawn by its programs, which
              // bind attributes by name and ignore the rest, as GL does.
              if(error?.code!=='GEOMETRY_GPU_SHAPE'||!programRoute()||!programCapable(item.material))throw error;
              programGeometries_.add(item.geometry);if(item.objectGeometry)programGeometries_.add(item.objectGeometry);
              fail('DEFORMATION_ROUTE','A geometry moved to its ShaderLib programs');
            }
            geometries.set(item.geometry,held(geometryAccount,gpu));added.push(item.geometry);
          }else gpu.update({maxAdditionalBytes:Math.max(0,maxGeometryBytes-geometryBytes())});
          signature=surfaceSignature(bufferGeometrySnapshot(gpu,device),item.desc.options.topology);
        }
        let instanceGpu=null;
        if(item.instanceSource){
          instanceGpu=instances.get(item.instanceSource);
          if(!instanceGpu){
            instanceGpu=createGpuInstanceAttributes(device,item.instanceSource,{maxBytes:maxInstanceBytes,sourceAttributeCallbacks,instanceHistory,
              sceneOwnedBuffers:instanceHistory?.isPrivateGeometry?.(item.instanceSource)===true,
              account:instanceAccount,maxInitialBytes:Math.max(0,maxInstanceBytes-instanceBytes()),label:'f3d-source-instances'});
            instances.set(item.instanceSource,held(instanceAccount,instanceGpu));addedInstances.push(item.instanceSource);
          }else instanceGpu.update({maxAdditionalBytes:Math.max(0,maxInstanceBytes-instanceBytes())});
        }
        let entry=lookup.get(item.key)?.get(item.material)?.find(e=>!e.mesh.disposed&&e.geometry===item.geometry&&
          e.deformation===deformation&&e.signature===signature&&e.instanceSignature===item.instanceSignature&&same(e.structural,item.desc.structural));
        if(!entry){
          const surface=deformation?{indices:deformation.surface.indices,texCoords:deformation.surface.texCoords,
            vertexColors:item.desc.options.vertexColors?deformation.surface.vertexColors:null,
            ...(item.desc.options.mapChannels?uvApi.threeDeformedMapCoordinates(item.desc.options.mapChannels,deformation.surface):{})}:{};
          const mesh=await wait(renderer.addMesh(gpu,{...item.desc.options,...item.desc.values,...item.desc.coat,...surface,...(instanceGpu?{instances:instanceGpu}:{})}));
          entry={key:item.key,geometry:item.geometry,instanceSource:item.instanceSource,instanceSignature:item.instanceSignature,
            material:item.material,structural:item.desc.structural,topology:item.desc.options.topology,signature,deformation,mesh};created.push(entry);live();
        }
        next.push(entry);
      }
      if(transmissionOwner?.pending){await wait(transmissionOwner.prepare());live();}
      // Reuse a frozen map and existing caster registrations across unrelated
      // preparation. Only source light/camera/extent replacement allocates a map.
      // Charge the old map until its last submitted use has drained.
      if(shadowEnabled){
        if(!selected)nextShadow=null;
        else if(!shadowOwner||shadowOwner.source!==selected||!shadowOwner.matches()){
          if(shadowCsm3&&(!selected.isDirectionalLight||selected.isSunLight))
            fail('PREPARE','Shadow light changed away from CSM3 DirectionalLight; rebuild scene bridge');
          const available=maxShadowBytes-(shadowOwner?.allocatedBytes??0);
          if(available<1)fail('LIMIT','Shadow replacement exceeds the old-plus-new GPU budget');
          const effectiveCsm3Size=prepStagingPlan?.mapSize&&Number.isSafeInteger(prepStagingPlan.mapSize)&&prepStagingPlan.mapSize>=64&&prepStagingPlan.mapSize<=4096?prepStagingPlan.mapSize:shadowCsm3Size;
          nextShadow=await shadowApi.createGpuThreeShadow(device,selected,{three,maxBytes:available,clipping:clippingEnabled,maxClippingPlanes,textureTransforms,alphaMaps,alphaTextureComponent:programRoute()?'g':'r',
            casterLayouts:shadowPalette?.layouts,
            ...(shadowSpotLayers?{spotLayers:true}:{}),
            ...(shadowFilter!=='vogel5'?{filter:shadowFilter}:{}),...(shadowTexelSnap?{texelSnap:true}:{}),...(shadowStaticCache?{staticCache:true}:{}),
            ...(shadowCsm3?{csm3:true,csm3Size:effectiveCsm3Size,csm3Lambda:shadowCsm3Lambda,csm3LightSize:shadowCsm3LightSize,csm3Temporal:shadowCsm3Temporal,csm3MaxDistance:shadowCsm3MaxDistance}:{}),
            ...(hashedAlphaEnabled?{hashedAlpha:true}:{}),
            ...(prepStagingPlan?{synthesized:prepStagingPlan.synthesized,overrideMapSize:prepStagingPlan.overrideMapSize,overrideBias:prepStagingPlan.overrideBias}:{}),
            maxDraws:renderOptions.maxDraws??1024,maxMeshes:2*maxBindings,signal:deformationLifetime.signal});
          pendingShadow=nextShadow;live();
        }
        if(nextShadow)for(let i=0;i<next.length;i++){
          const entry=next[i],item=request[i],{options,values}=item.desc;
          if(item.desc.program)continue;
          // BLEND receivers remain fully rendered, but never acquire a guessed
          // translucent depth material. Actual BLEND casters reject or skip.
          if(options.alphaMode==='BLEND'||options.topology)continue;
          let caster=nextShadow===shadowOwner?casters.get(entry):null;
          if(!caster||caster.disposed){
            const gpu=entry.deformation?.deformer??geometries.get(entry.geometry);
            const coverage=shadowUsesAlpha(item.desc);
            const surface=entry.deformation?{indices:entry.deformation.surface.indices,
              texCoords:coverage?entry.deformation.surface.texCoords:null,
              vertexColors:coverage&&options.vertexColors?entry.deformation.surface.vertexColors:null}:{};
            const baseChannels=coverage&&textureTransforms?opacityFields(options.mapChannels):{};
            const depth={...(textureTransforms?{mapChannels:baseChannels}:{}),shading:'unlit',alphaMode:options.alphaMode,alphaCutoff:options.alphaCutoff,alphaTest:options.alphaTest,
              vertexColors:coverage?options.vertexColors:false,baseColor:values.baseColor,
              // Native source profile: explicit shadowSide, otherwise reversed
              // material side, matching the retained WebGL depth-map default.
              side:['front','back','double'][materialState(item.material).shadowSide??[1,0,2][materialState(item.material).side]],
              ...(coverage?opacityFields(options):{}),
              ...(values.uvTransform?{uvTransform:values.uvTransform}:{}),...surface,
              ...(coverage&&textureTransforms&&entry.deformation?uvApi.threeDeformedMapCoordinates(baseChannels,entry.deformation.surface):{}),
              ...(entry.instanceSource?{instances:instances.get(entry.instanceSource)}:{})};
            caster=await wait(nextShadow.addMesh(gpu,depth,Boolean(entry.deformation)));createdCasters.push(caster);live();
          }
          // A solid rigid caster has no texture, lighting or paint inputs to
          // depth. Keep just the fixed side and binding for the shadow pass.
          if(shadowStaticCache&&!entry.solidDepth&&!shadowUsesAlpha(item.desc)&&
              !entry.instanceSource&&!entry.deformation&&entry.key===entry.geometry){
            const m=materialState(item.material);
            const prototype=Object.getPrototypeOf(m);
            if((prototype===three.MeshLambertMaterial.prototype||prototype===three.MeshPhongMaterial.prototype||
                prototype===three.MeshStandardMaterial.prototype)&&m.shadowSide==null){
              entry.solidDepth={prototype,side:m.side,front:options.side==='front'};
            }
          }
          nextCasters.set(entry,caster);
        }
      }
      // Filter only at an explicit preparation boundary. Keep the old map
      // usable until the replacement and every preceding draw have completed.
      if(environmentEnabled){
        if(!selectedEnvironment){
          nextEnvironment=null;
          if(hasUserEnvironment()){
            nextAutoIbl=null;nextAutoIblBgSignature=null;
          }else if(autoIblMode!=='none'&&computePmremApi){
            const bgScene=backgroundScene();
            const bgCandidate=environmentApi.inspectBackgroundIblCandidate(bgScene?.background,three,environmentOptions);
            const wantBgDerived=bgCandidate.kind==='cube'||bgCandidate.kind==='equirect';
            const desiredSource=wantBgDerived?'scene.background':`procedural-${autoIblMode}`;
            const needsRebuild=!autoIblOwner||autoIblOwner.disposed||autoIblOwner.failed||
              autoIblOwner.autoIblSource!==desiredSource||
              (wantBgDerived&&(!autoIblBgSignature||!same(autoIblBgSignature,bgCandidate.signature)))||
              (!wantBgDerived&&autoIblOwner.mode!==autoIblMode);
            if(needsRebuild){
              let uploadedBg=null;
              try{
                let buildOpts;
                if(wantBgDerived){
                  uploadedBg=await wait(
                    environmentApi.uploadThreeEnvironmentSourceTexture(device,bgScene.background,{
                      three,maxPixels:environmentOptions.maxPixels,signal:deformationLifetime.signal,
                    }),
                  );
                  live();
                  buildOpts={
                    mode:autoIblMode,
                    ...(environmentOptions.size!==undefined?{size:environmentOptions.size}:{}),
                    backgroundTexture:uploadedBg.texture,
                    backgroundKind:uploadedBg.kind,
                    autoIblSource:'scene.background',
                    signal:deformationLifetime.signal,
                  };
                }else{
                  const nodesNow=graph();
                  const layerFilter=lightingLayerFilter(null);
                  const sun=computePmremApi.extractDominantSunLight(nodesNow,{excludedNodeObject,layerFilter});
                  const foldedAmb=computePmremApi.extractFoldableAmbientLights(nodesNow,{
                    hasUserEnvironment:false,foldFlatAmbient,indirectAlbedoCap,excludedNodeObject,layerFilter,
                  });
                  buildOpts={
                    mode:autoIblMode,
                    ...(environmentOptions.size!==undefined?{size:environmentOptions.size}:{}),
                    sunDirection:sun.sunDirection,
                    lightColor:sun.lightColor,
                    hasAnalyticSun:sun.hasAnalyticSun,
                    bgTint:bgCandidate.bgTint,
                    foldedAmbient:foldedAmb,
                    indirectAlbedoCap,
                    autoIblSource:`procedural-${autoIblMode}`,
                    signal:deformationLifetime.signal,
                  };
                }
                const construction=computePmremApi.createGpuProceduralIblEnvironment(device,buildOpts).then(value=>{
                  if(disposed||terminal){value.dispose();throw terminal??new ThreeSceneError('DISPOSED','Source scene is disposed');}
                  pendingAutoIbl=value;return value;
                });
                const built=await wait(construction);live();
                nextAutoIbl=built;
                nextAutoIblBgSignature=wantBgDerived?uploadedBg.signature:null;
                if(uploadedBg){
                  const bgTexToRetire=uploadedBg.texture;
                  uploadedBg=null;
                  const done=device.queue.onSubmittedWorkDone?.();
                  if(done&&typeof done.finally==='function')done.finally(()=>bgTexToRetire.destroy?.()).catch(()=>{});
                  else bgTexToRetire.destroy?.();
                }
              }catch(err){
                uploadedBg?.texture?.destroy?.();
                throw err;
              }
            }
          }
        }
        else{
          nextAutoIbl=null;nextAutoIblBgSignature=null;
          if(!environmentOwner||environmentOwner.source!==selectedEnvironment||!environmentOwner.matches()){
            const available=maxEnvironmentBytes-(environmentOwner?.allocatedBytes??0);
            if(available<1)fail('LIMIT','Environment replacement exceeds the old-plus-new GPU budget');
            const construction=environmentApi.createGpuThreeEnvironment(device,selectedEnvironment,
              {...environmentOptions,three,maxBytes:available,signal:deformationLifetime.signal}).then(value=>{
                if(disposed||terminal){value.dispose();throw terminal??new ThreeSceneError('DISPOSED','Source scene is disposed');}
                pendingEnvironment=value;return value;
              });
            nextEnvironment=await wait(construction);live();
          }
        }
      }
      // Keep the original-resolution background separate from the filtered IBL
      // map. Replacements retain and charge the previous submitted resource.
      if(backgroundEnabled){
        if(!selectedBackground)nextBackground=null;
        else if(!backgroundOwner||backgroundOwner.source!==selectedBackground||!backgroundOwner.matches()){
          const available=maxBackgroundBytes-(backgroundOwner?.allocatedBytes??0);
          if(available<1)fail('LIMIT','Background replacement exceeds the old-plus-new GPU budget');
          const construction=backgroundApi.createGpuThreeBackground(device,selectedBackground,
            {...backgroundOptions,three,maxBytes:available,format:renderOptions.format??'rgba8unorm',
              sampleCount:renderOptions.sampleCount??1,signal:deformationLifetime.signal}).then(value=>{
              if(disposed||terminal){value.dispose();throw terminal??new ThreeSceneError('DISPOSED','Source scene is disposed');}
              pendingBackground=value;return value;
            });
          nextBackground=await wait(construction);live();
        }
      }
      // Retirement must not reject a preceding submitted draw's dependency
      // wait. Drain only when pruning whole owners (never on ordinary updates),
      // then recheck source structure after this additional asynchronous boundary.
      // Program draws bind their own streams. A shared source geometry only
      // keeps its fixed residency if a fixed draw or an upload history needs it.
      const usedGeometry=new Set(),usedInstances=new Set(next.map(e=>e.instanceSource));
      if(geometries.size)for(const entry of next){
        if(entry.deformation||usedGeometry.has(entry.geometry))continue;
        const fixed=geometries.get(entry.geometry);
        if(fixed&&(!entry.programGeometry||!geometryAccount.canReplay(fixed)))usedGeometry.add(entry.geometry);
      }
      const usedDeformations=new Set(next.map(e=>e.deformation).filter(Boolean));
      const nextRetired=retainUndrawn(next);
      const usedProgramGpus=new Set([...next,...nextRetired.keys()].map(e=>e.programGeometry).filter(Boolean));
      if([...geometries.keys()].some(g=>!usedGeometry.has(g))||[...instances.keys()].some(s=>!usedInstances.has(s))||
          [...deformations.values()].some(g=>!usedDeformations.has(g))||
          [...programGeometries.values()].some(byKey=>[...byKey.values()].some(gpu=>!usedProgramGpus.has(gpu)))||
          (shadowOwner&&(shadowOwner!==nextShadow||[...casters.keys()].some(e=>!nextCasters.has(e))))||
          (environmentOwner&&environmentOwner!==nextEnvironment)||(autoIblOwner&&autoIblOwner!==nextAutoIbl)||(backgroundOwner&&backgroundOwner!==nextBackground)){
        await bridge.whenIdle();live();
      }
      // A layout can change while a pipeline await is outstanding, even when
      // the source geometry identity is unchanged. Do not publish that stale
      // registration; current content versions are uploaded at this boundary.
      const checked=new Set();
      for(const entry of next){
        if(entry.programGeometry){
          if(!checked.has(entry.programGeometry)){entry.programGeometry.update({maxAdditionalBytes:Math.max(0,maxGeometryBytes-geometryBytes())});checked.add(entry.programGeometry);}
          const signature=programSignature((entry.nodeProgram?programGeometrySnapshot:programSupport.geometrySnapshot)(entry.programGeometry,device),entry.nodeProgram,entry.topology);
          if(signature!==entry.signature)fail('CHANGED','Geometry layout changed during preparation');
          continue;
        }
        if(entry.deformation){
          entry.deformation.check();
        }else{
          const gpu=geometries.get(entry.geometry);
          if(!checked.has(gpu)){gpu.update({maxAdditionalBytes:Math.max(0,maxGeometryBytes-geometryBytes())});checked.add(gpu);}
          if(surfaceSignature(bufferGeometrySnapshot(gpu,device),entry.topology)!==entry.signature)fail('CHANGED','Geometry layout changed during preparation');
        }
        if(entry.instanceSource){
          const native=instances.get(entry.instanceSource);
          if(!checked.has(native)){native.update({maxAdditionalBytes:Math.max(0,maxInstanceBytes-instanceBytes())});checked.add(native);}
          if(instanceAttributesSnapshot(native,device).signature!==entry.instanceSignature)fail('CHANGED','Instance layout changed during preparation');
        }
      }
      if(observeLiveOverride&&scene.overrideMaterial!==selectedOverride)fail('CHANGED','Source override material changed during preparation');
      if(!sameDesired(request,desired(graph(),prepStagingPlan)))fail('CHANGED','Source structure changed while pipelines were being prepared');
      if(shadowEnabled){
        const current=shadowLight(graph());
        if(current!==selected||(current&&!same(shadowSignature,shadowApi.inspectThreeShadow(current,three).signature)))
          fail('CHANGED','Source shadow light/camera/extent changed during preparation');
        nextShadow?.check();
      }
      if(environmentEnabled){
        const current=coreEnvironment(needsSky);
        if(current!==selectedEnvironment||(current&&!same(environmentSignature,environmentApi.inspectThreeEnvironment(current,three,environmentOptions).signature)))
          fail('CHANGED','Source environment changed during preparation');
        nextEnvironment?.check();
        environmentDescriptor(nextEnvironment);
      }
      textureOwner?.update(owned);
      // Material texture callbacks may change the source while acknowledging
      // uploads. Recheck the background AFTER those callbacks, before publish.
      if(backgroundEnabled){
        const current=sourceBackground();
        if(current!==selectedBackground||(current&&!same(backgroundSignature,backgroundApi.inspectThreeBackground(current,three,backgroundOptions).signature)))
          fail('CHANGED','Source background changed during preparation');
        nextBackground?.check();if(current)backgroundApi.inspectThreeBackgroundState(backgroundScene());
      }
      if(shadowOwner!==nextShadow){shadowOwner?.dispose();shadowStats=null;lastOpaqueShadowFrame=null;}
      else for(const [entry,caster] of casters)if(!nextCasters.has(entry))caster.dispose();
      shadowOwner=nextShadow;pendingShadow=null;casters=nextCasters;pmremOwner?.collect();lastOpaqueShadowFrame=null;
      if(environmentOwner!==nextEnvironment)environmentOwner?.dispose();
      environmentOwner=nextEnvironment;pendingEnvironment=null;skyReceivers=needsSky;
      if(autoIblOwner!==nextAutoIbl)autoIblOwner?.dispose();
      autoIblOwner=nextAutoIbl;pendingAutoIbl=null;autoIblBgSignature=nextAutoIblBgSignature;
      if(backgroundOwner!==nextBackground)backgroundOwner?.dispose();
      backgroundOwner=nextBackground;pendingBackground=null;
      // A camera turn can cull a mesh for several preparations. Evicting
      // its published map would reveal unrequested CPU edits on return.
      // Keep existing bindings only, without uploading or invoking getters.
      if(studioMaps&&passMaterialFrame&&retainedTextures.size&&
          (retainedTextures.size>owned.size||[...retainedTextures].some(t=>!owned.has(t)))){
        for(const m of passMaterialFrame.materials.values())for(const field of FIXED_MAP_NAMES){
          const t=Object.getOwnPropertyDescriptor(m,field)?.value;
          if(t&&retainedTextures.has(t))owned.add(t);
        }
      }
      publish(next,nextRetired,usedGeometry,usedInstances);
      retainTextures(owned);
      preparedShadowOnly=false;prepareVersion++;return bridge;
    }catch(error){
      if(nextBackground!==backgroundOwner)nextBackground?.dispose();pendingBackground=null;
      if(nextEnvironment!==environmentOwner)nextEnvironment?.dispose();pendingEnvironment=null;
      if(nextAutoIbl!==autoIblOwner)nextAutoIbl?.dispose();
      if(pendingAutoIbl&&pendingAutoIbl!==autoIblOwner&&pendingAutoIbl!==nextAutoIbl)pendingAutoIbl.dispose();pendingAutoIbl=null;
      for(const caster of createdCasters)caster.dispose();
      if(nextShadow!==shadowOwner)nextShadow?.dispose();pendingShadow=null;
      for(const entry of created)entry.mesh.dispose();
      for(const gpu of createdDeformations){gpu.dispose();pendingDeformations.delete(gpu);}
      for(const g of added){geometries.get(g)?.dispose();geometries.delete(g);}
      for(const source of addedInstances){instances.get(source)?.dispose();instances.delete(source);}
      if(!textureOwner?.disposed&&!textureOwner?.failed)textureOwner?.retain(retainedTextures,bridgeTextures);
      return failed(error);
    }finally{busy=false;preparing=false;passNodeFrame=null;passBackgroundState=undefined;passMaterialFrame=null;passExcludedObjects=null;textureState.current=textureUses.inputs=null;}
  }
  function checkCamera(camera){
    if(!(camera instanceof three.Camera)||(!camera.isPerspectiveCamera&&!camera.isOrthographicCamera)||(camera.reversedDepth&&!nativeLightMode&&!programRoute()))
      fail('CAMERA','Supply a perspective or orthographic source camera; reversed depth requires a complete native draw capture');
    if(![three.WebGLCoordinateSystem,three.WebGPUCoordinateSystem].includes(camera.coordinateSystem))fail('CAMERA','Unknown source clip convention');
  }
  function cameraFrame(camera,matricesUpdated=false,taaJitter=null){
    checkCamera(camera);
    if(!matricesUpdated){
      if(root.matrixWorldAutoUpdate===true)root.updateMatrixWorld();
      if(camera.parent===null&&camera.matrixWorldAutoUpdate===true)camera.updateMatrixWorld();
    }
    vp.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
    frustum.setFromProjectionMatrix(vp,camera.coordinateSystem,camera.reversedDepth);clip.copy(vp);
    if(camera.coordinateSystem===three.WebGLCoordinateSystem&&!programReversedDepth())
      for(let c=0;c<4;c++)clip.elements[c*4+2]=0.5*(vp.elements[c*4+2]+vp.elements[c*4+3]);
    if(internalReversedZ&&!camera.reversedDepth&&!camera.isArrayCamera)
      for(let c=0;c<4;c++)clip.elements[c*4+2]=clip.elements[c*4+3]-clip.elements[c*4+2];
    if(taaJitter&&!camera.isArrayCamera){
      const dx=(2*taaJitter[0])/taaJitter[2],dy=(-2*taaJitter[1])/taaJitter[3];
      for(let c=0;c<4;c++){const w=clip.elements[c*4+3];clip.elements[c*4]+=dx*w;clip.elements[c*4+1]+=dy*w;}
    }
    return camera.isOrthographicCamera?{viewDirection:[camera.matrixWorld.elements[8],camera.matrixWorld.elements[9],camera.matrixWorld.elements[10]]}:
      {cameraPosition:position(camera)};
  }
  function arrayCameraViews(camera,profile,frame){
    if(!camera.isArrayCamera)return null;
    // WebGL sources draw camera-major and invoke callbacks with each child.
    // Modern WebGPU sources draw object-major and share the parent's list.
    if(camera.isMultiViewCamera||!Array.isArray(camera.cameras)||camera.cameras.length>256)
      fail('CAMERA','Expected an ordinary ArrayCamera with at most 256 views');
    const pixelRatio=profile.pixelRatio??1;
    finite(pixelRatio,'array camera pixel ratio');if(pixelRatio<=0)fail('CAMERA','Expected positive camera pixel ratio');
    // WebGL reads each child at renderScene entry, after callbacks in earlier
    // views. Native WebGPU packets keep their existing eager capture contract.
    return programRoute()?new Array(camera.cameras.length):
      camera.cameras.map(child=>arrayCameraView(camera,child,profile,frame,pixelRatio));
  }
  function arrayCameraView(camera,child,profile,frame,pixelRatio=profile.pixelRatio??1){
      checkCamera(child);if(child.isArrayCamera)fail('CAMERA','Nested ArrayCamera views are not admitted');
      const projected=new three.Matrix4().multiplyMatrices(child.projectionMatrix,child.matrixWorldInverse);
      const childFrustum=new three.Frustum().setFromProjectionMatrix(projected,child.coordinateSystem,child.reversedDepth);
      const viewProjection=projected.elements.slice();
      if(child.coordinateSystem===three.WebGLCoordinateSystem&&profile.clipSpace!=='webgpu'&&!programReversedDepth())
        for(let c=0;c<4;c++)viewProjection[c*4+2]=0.5*(projected.elements[c*4+2]+projected.elements[c*4+3]);
      if(viewProjection.some(n=>!Number.isFinite(Math.fround(n))))fail('CAMERA','ArrayCamera projection must fit finite f32');
      // Source culling uses the child's convention, but the native renderer
      // always uploads its raw matrix. A newly inserted WebGL-convention child
      // is not reprojected while the parent's convention already matches.
      const shadingCamera=profile.clipSpace==='webgpu'&&child.coordinateSystem!==three.WebGPUCoordinateSystem?
        Object.assign(Object.create(child),{coordinateSystem:three.WebGPUCoordinateSystem}):child;
      let viewport=null;
      if(child.viewport){
        const v=child.viewport;
        viewport=[v.x,v.y,v.z,v.w].map(n=>Math.floor(finite(n,'array camera viewport')*pixelRatio));
        if(viewport.some(n=>n<0))fail('CAMERA','ArrayCamera viewports must be nonnegative');
        if(programRoute()){
          const height=profile.targetSize?.[1]??programTargetSize?.[1];
          if(!Number.isFinite(height))fail('CAMERA','WebGL ArrayCamera needs its physical framebuffer size');
          if(!renderOptions.glRows)viewport[1]=height-viewport[1]-viewport[3];
        }
        viewport.push(frame.viewport?.[4]??0,frame.viewport?.[5]??1);
      }
      return {camera:child,frustum:childFrustum,viewProjection,viewport,
        lighting:{...((programRoute()?child:camera).isOrthographicCamera?{viewDirection:[child.matrixWorld.elements[8],child.matrixWorld.elements[9],child.matrixWorld.elements[10]]}:
          {cameraPosition:position(child)}),viewMatrix:child.matrixWorldInverse.elements.slice()},
        fog:fogEnabled&&!nativeLightMode?fogApi.threeFogDescriptor(sourceFog(),shadingCamera,three):null,
        // Pinned Background inserts a default-layer mesh after parent culling.
        background:backgroundOwner&&(child.layers.mask&1)!==0?backgroundOwner.capture(backgroundScene(),child):null};
  }
  function render(camera,frame,options={},continueScene,temporalShadow){
    live();if(busy)fail('REENTRANT','A source-scene operation is already running');busy=true;
    let backgroundSubmitted=false,drawCallbacksRan=false;
    const publicRenderer=programRoute()?shadowRenderer():null;
    const passProgram=programSupport?.state?.(),passState=passProgram?.passState??null;
    const previousDrawContext=publicRenderer?._programDrawContext;
    const previousTextures=textureState.current;
    const finishGeometrySubmission=instanceHistory?.beginPrivateSubmission?.();
    try{
      if(!frame||typeof frame!=='object')fail('FRAME','Supply borrowed render attachments');
      if(!options||typeof options!=='object'||Array.isArray(options)||Object.keys(options).some(k=>!['overrideMaterial','matricesUpdated','nodeFrame','backgroundState','materialFrame','excludedObjects','sortState','framebuffer','depthbuffer','onDrawCallbacks','taaJitter','phase','temporalFrameIndex','taaEnabled','taaResetFrame','rendererShadowMapEnabled','hillaireSkyView','isCompositedAlpha','mipLodBias','hizCuller','hizCullLogDepth','hizCullLogDepthMode'].includes(k))||
          options.mipLodBias!==undefined&&(typeof options.mipLodBias!=='number'||!Number.isFinite(options.mipLodBias))||
          options.onDrawCallbacks!==undefined&&typeof options.onDrawCallbacks!=='function'||
          options.phase!==undefined&&!['all','opaque','transparent'].includes(options.phase)||
          options.temporalFrameIndex!==undefined&&(!Number.isSafeInteger(options.temporalFrameIndex)||options.temporalFrameIndex<0)||
          options.taaEnabled!==undefined&&typeof options.taaEnabled!=='boolean'||
          options.taaResetFrame!==undefined&&typeof options.taaResetFrame!=='boolean'||
          options.rendererShadowMapEnabled!==undefined&&typeof options.rendererShadowMapEnabled!=='boolean'||
          options.isCompositedAlpha!==undefined&&typeof options.isCompositedAlpha!=='boolean'||
          options.taaJitter!==undefined&&options.taaJitter!==null&&(!Array.isArray(options.taaJitter)||options.taaJitter.length!==4||options.taaJitter.some(n=>typeof n!=='number'||!Number.isFinite(n))||options.taaJitter[2]<=0||options.taaJitter[3]<=0))
        fail('OPTIONS','Expected draw options with optional overrideMaterial, native node frame, background state and matrix-update flag');
      if(hashedAlphaEnabled&&options.taaEnabled!==undefined)hashedAlphaTaaActive=options.taaEnabled;
      const phase=options.phase??'all';
      // Consume the prepass only in the matching transparent half of a
      // split frame. A new frame, camera or failed submission invalidates it.
      const reuseTransmission=phase==='transparent'&&opaqueTransmission?.camera===camera&&
        opaqueTransmission.sortState===options.sortState&&opaqueTransmission.materialFrame===options.materialFrame&&
        opaqueTransmission.backgroundState===options.backgroundState;
      opaqueTransmission=null;
      passOverride=Object.hasOwn(options,'overrideMaterial')?options.overrideMaterial:scene.overrideMaterial;
      passNodeFrame=options.nodeFrame??null;
      passBackgroundState=options.backgroundState;
      passMaterialFrame=options.materialFrame??null;
      selectTextures(passMaterialFrame);
      passExcludedObjects=options.excludedObjects??null;
      if(passMaterialFrame?.shadowOnly){
        frameTextures=new Set();frameSkeletons=null;programCamera=camera;programSupport.beginFrame?.();
        let submit;
        try{submit=programShadows().render(castingLights(camera),shadowScene(),camera,shadowControls(),shadowRenderer(),{passState});}
        catch(error){shadowBoundary(error);}
        textureOwner?.update(frameTextures);
        if(submit){submit();live();}
        return bridge;
      }
      if(preparedShadowOnly)fail('PREPARE','Call prepare() before rendering color after a shadow-only pass');
      const sorting=options.sortState?.sortObjects??passNodeFrame?.sortObjects??sortObjects;
      // Framebuffer size for program gl_FragCoord; not a core renderer frame key.
      programTargetSize=frame.targetSize??null;
      programViewportSize=frame.viewportSize??null;
      const arrayProfile=frame.arrayCamera??{};
      const occlusion=frame.occlusion??null;
      if(['targetSize','viewportSize','arrayCamera','occlusion'].some(key=>Object.hasOwn(frame,key))){
        // Keep canvas attachment getters lazy until preparation checks pass.
        // Spreading here acquires an image even when this draw must be deferred.
        const descriptors=Object.getOwnPropertyDescriptors(frame);
        delete descriptors.targetSize;delete descriptors.viewportSize;delete descriptors.arrayCamera;delete descriptors.occlusion;
        frame=Object.defineProperties({},descriptors);
      }
      for(const key of ['draws','viewProjection','lighting','fog','clippingPlanes',...(shadowEnabled?['shadow']:[]),...(environmentEnabled?['environment']:[]),...(backgroundEnabled?['background']:[])])if(Object.hasOwn(frame,key))fail('FRAME',`${key} belongs to the source scene/camera`);
      const clippingFrame=clippingState();
      // A material can change its alpha cutoff or texture pairing without
      // changing the source pixels. Collect the uses of this submission.
      resetConditioningUses();
      frameTextures=new Set();
      const nodes=graph(camera);
      if(programShadowMode!==preparedShadowMode)fail('PREPARE','Shadow ownership changed; call prepare()');
      if(shadowEnabled&&shadowStagingMode==='none'){
        if(shadowLight(nodes)!==(shadowOwner?.source??null))fail('PREPARE','Call prepare() after changing the source shadow light');
        shadowOwner?.check();
      }
      let environmentFrame=null;
      if(environmentEnabled){
        if(coreEnvironment()!==(environmentOwner?.source??null))fail('PREPARE','Call prepare() after changing the source environment');
        if(autoIblMode!=='none'&&!hasUserEnvironment()&&!environmentOwner&&(!autoIblOwner||autoIblOwner.disposed))
          fail('PREPARE','Call prepare() after removing source environment to synthesize auto-IBL');
        environmentOwner?.check();
        const sourceDesc=environmentDescriptor(environmentOwner);
        if(sourceDesc){
          environmentFrame=envScattering==='multiple'?{...sourceDesc,scattering:'multiple'}:sourceDesc;
        }
      }
      if(backgroundEnabled){
        if(sourceBackground()!==(backgroundOwner?.source??null))fail('PREPARE','Call prepare() after changing the source background');
        backgroundOwner?.check();
      }
      const lighting=cameraFrame(camera,options.matricesUpdated===true,options.taaJitter??null);lighting.lights=[];
      const taaResetFrame=(temporalShadow??options).taaResetFrame===true;
      // Evaluate non-mutating auto-staging plan AFTER root.updateMatrixWorld() has run!
      let frameStagingPlan=null;
      const liveShadowMap=options.rendererShadowMapEnabled??passBackgroundState?.shadowMapEnabled??shadowRendererMapEnabled;
      if(shadowEnabled&&shadowStagingMode!=='none'){
        let frameSel=resolveShadowSelection(nodes,camera,liveShadowMap);
        if(frameSel.plan&&!frameSel.plan.cameraInsideCasterBounds&&interiorOcclusionGuardActive){
          interiorOcclusionGuardActive=false;
          frameSel=resolveShadowSelection(nodes,camera,liveShadowMap);
        }
        if(frameSel.light!==(shadowOwner?.source??null))fail('PREPARE','Call prepare() after changing the source shadow light');
        shadowOwner?.check();
        frameStagingPlan=frameSel.plan;
        if(phase!=='transparent')lastStagingPlan=frameStagingPlan;
      }
      // Update dynamic auto-IBL AFTER cameraFrame (root.updateMatrixWorld has run!),
      // honoring live scene.backgroundRotation/Intensity for background-derived IBL,
      // balanced 1-face/frame sun tracking for procedural rigs, energy-conserving
      // flat Ambient/Hemisphere folding (F3D-VQ2.11), and Continuous Energy &
      // Nocturnal Low-Key Law + Hillaire Sky-View IBL unification (F3D-VQ2.10).
      let foldAmbientActive=false;
      const frameSun=environmentEnabled&&computePmremApi?
        computePmremApi.extractDominantSunLight(nodes,{excludedNodeObject,layerFilter:lightingLayerFilter(camera)}):null;
      const frameSunDirection=frameSun?.sunDirection??null;
      let frameContinuousLaw=null;
      lastFoldedAmbient=null;
      if(environmentEnabled&&computePmremApi&&atmoLawApi){
        const bgScene=backgroundScene();
        const summary=computePmremApi.extractSceneLightingSummary(nodes,bgScene,{
          excludedNodeObject,
          layerFilter:o=>sourceLayers(o,camera),
        });
        frameContinuousLaw=atmoLawApi.evaluateContinuousLightingLaw(summary,{
          autoIblOverride:autoIblMode,
          presetName:envPresetName,
          hasUserBackground:summary.hasUserBackground||Boolean(passNodeFrame?.background),
          isCompositedAlpha:options.isCompositedAlpha===true||envCompositedAlpha,
          skyBackdrop:envSkyBackdrop,
        });
        if(phase!=='transparent')lastContinuousLaw=frameContinuousLaw;
      }
      if(environmentEnabled&&!environmentFrame&&!hasUserEnvironment()&&autoIblOwner&&!autoIblOwner.disposed){
        const bgScene=backgroundScene();
        const foldedAmb=computePmremApi?computePmremApi.extractFoldableAmbientLights(nodes,{
          hasUserEnvironment:false,foldFlatAmbient,indirectAlbedoCap,excludedNodeObject,
          layerFilter:o=>sourceLayers(o,camera),
        }):null;
        foldAmbientActive=Boolean(foldedAmb?.active);
        if(foldAmbientActive&&phase!=='transparent')lastFoldedAmbient=foldedAmb;
        if(autoIblOwner.autoIblSource==='scene.background'){
          const bgInt=typeof bgScene?.backgroundIntensity==='number'&&Number.isFinite(bgScene.backgroundIntensity)&&bgScene.backgroundIntensity>=0?bgScene.backgroundIntensity:1.0;
          const rot=bgScene?.backgroundRotation;
          let rot3=[1,0,0,0,1,0,0,0,1];
          if(rot?.isEuler&&['XYZ','YXZ','ZXY','ZYX','YZX','XZY'].includes(rot.order)&&[rot.x,rot.y,rot.z].every(v=>typeof v==='number'&&Number.isFinite(v))){
            const e=new three.Matrix4().makeRotationFromEuler(rot).elements;
            rot3=[e[0],e[4],e[8],e[1],e[5],e[9],e[2],e[6],e[10]];
          }
          environmentFrame={map:autoIblOwner,intensity:Math.fround(bgInt*autoIblIntensity),rotation:rot3,scattering:envScattering};
        }else{
          const lawScale=frameContinuousLaw&&!(foldedAmb?.isZeroKeyScene)?frameContinuousLaw.iblIntensity:1.0;
          if(computePmremApi&&phase!=='transparent'){
            const sun=frameSun;
            const bg=bgScene?.background;
            const bgTint=bg?.isColor?[Math.max(0,bg.r||0),Math.max(0,bg.g||0),Math.max(0,bg.b||0),0.35]:[0,0,0,0];
            const useHillaireSkyForIbl=Boolean(
              options.hillaireSkyView?.view &&
              (frameContinuousLaw?.skyWeight ?? 0) >= 0.35 &&
              !(foldedAmb?.isZeroKeyScene),
            );
            const skySyncParams=useHillaireSkyForIbl?{
              sunDirection:sun.sunDirection,
              nocturnalFactor:frameContinuousLaw?.nocturnalFactor??0,
              twilightFactor:frameContinuousLaw?.twilightFactor??0,
            }:null;
            const expectedSkyVersion=useHillaireSkyForIbl
              ?(typeof options.hillaireSkyView.peekVersion==='function'
                ?options.hillaireSkyView.peekVersion(skySyncParams)
                :options.hillaireSkyView.version)
              :0;
            autoIblOwner.updateDynamic({
              sunDirection:sun.sunDirection,lightColor:sun.lightColor,hasAnalyticSun:sun.hasAnalyticSun,bgTint,
              ...(useHillaireSkyForIbl
                ?{
                    skyViewView:options.hillaireSkyView.view,
                    skyViewVersion:expectedSkyVersion,
                    encodeSkyViewIfDirty:typeof options.hillaireSkyView.encodeIfDirty==='function'
                      ?(enc=>options.hillaireSkyView.encodeIfDirty(enc,skySyncParams))
                      :null,
                  }
                :{skyViewView:null,skyViewVersion:0}),
              ...(foldedAmb??{}),
            });
          }
          environmentFrame={map:autoIblOwner,intensity:Math.fround(autoIblIntensity*lawScale),rotation:[1,0,0,0,1,0,0,0,1],scattering:envScattering};
        }
      }
      const arrayViews=arrayCameraViews(camera,arrayProfile,frame);
      const motionFrame=renderOptions.mrtGbuffer&&phase!=='transparent'&&!arrayViews ? new WeakMap() : null;
      const streams=motionFrame?new Map():null;
      let hasMotionDraws=false;
      const programArray=programRoute()&&arrayViews!==null;
      const batchHistory=programRoute()?{used:new Map(),latest:new Map(),updates:new Map(),objects:new Set()}:null;
      passBatchHistory=batchHistory;
      const cullingFrustum=arrayViews&&!programArray?{
        intersectsObject:object=>arrayViews.some(view=>view.frustum.intersectsObject(object)),
        intersectsSprite:object=>arrayViews.some(view=>view.frustum.intersectsSprite(object)),
      }:frustum;
      if(programRoute()){programCamera=camera;programSupport.beginFrame?.();programSupport.setLights(programLightList(camera));programSupport.setLightsView(camera);}
      // View rotation for view-space shading models (MeshNormalMaterial).
      lighting.viewMatrix=camera.matrixWorldInverse.elements;
      // Capture against this frame's updated camera before texture, geometry,
      // deformation, shadow or background queue effects. Type/removal is live.
      // An empty ArrayCamera has no culling frustums, but upstream's draw path
      // falls back to the parent camera for objects with frustumCulled=false.
      const singleCamera=arrayViews?.length===0?Object.assign(Object.create(camera),{isArrayCamera:false}):camera;
      const fogFrame=fogEnabled&&!nativeLightMode&&!arrayViews?.length?fogApi.threeFogDescriptor(sourceFog(),singleCamera,three):null;
      const backgroundFrame=phase!=='transparent'&&!arrayViews?.length?backgroundOwner?.capture(backgroundScene(),singleCamera)??null:null;
      const lightSources=[],casterObjects=[],casterItems=[],shadowDraws=[],probeGiObjects=[];
      const fixtures=!passOverride && !nativeLightMode && !programLightMode && !arrayViews &&
        !renderOptions.mrtGbuffer && renderOptions.visualQuality?.fixtures;
      let emitters;
      const hiddenProps=surfaceLight?.acceptsHidden && phase!=='transparent' && !passOverride ? [] : null;
      let programPoint=null;
      const addLight=(source,value)=>{
        if(surfaceLight && programLightMode && value.isPointLight && !value.map)
          programPoint={position:position(value),color:rgb(value.color),intensity:value.intensity,range:value.distance,decay:value.decay};
        const validated=!programLightMode&&!nativeLightMode?light(value):null;
        if(foldAmbientActive&&(value.isAmbientLight||value.isHemisphereLight))return;
        if(validated)lighting.lights.push(validated);
        lightSources.push(source);
      };
      const queuedLights=passBackgroundState?.queuedLights;
      if(queuedLights)for(const [source,value] of queuedLights)addLight(source,value);
      // The automatic light needs the receiver bounds even with a neutral
      // or default clear. Sky replacement has its own checks below.
      const daylightView=renderOptions.visualQuality?.daylightSky&&(camera.isPerspectiveCamera||camera.isOrthographicCamera)&&
        !camera.isArrayCamera&&phase==='all'&&!passOverride;
      const fitSun=daylightView&&frameStagingPlan?.synthesized&&!shadowOwner?.csm3Active&&shadowOwner?.source.isDirectionalLight;
      const fitReceivers=fitSun||(shadowOwner?.csm3Active&&frameStagingPlan?.synthesized&&shadowCsm3MaxDistance==null);
      const receiverRange=fitReceivers?{near:Infinity,far:0}:null;
      const opaque=[],transmissive=[],transparent=[],transmissionBacks=[],stack=[{object:root,groupOrder:0}],descriptions=new Map();
      const projectionOrder=!sorting&&passNodeFrame?new Map():null;
      const get=(m,topology,object,selected)=>{
        // Common layouts are shared by many materials in the same pass.
        const key=descriptionKey(m,topology,object,selected);
        let materials=descriptions.get(key);if(!materials)descriptions.set(key,materials=new Map());
        let desc=materials.get(m);
        if(!desc){desc=materialDescription(m,clippingFrame,topology,object,selected);materials.set(m,desc);}
        return desc;
      };
      let liveView;
      function projectedGeometry(source){
        if(passMaterialFrame||passNodeFrame||!instanceHistory?.geometryView)return executionGeometry(source);
        return liveView=instanceHistory.geometryView(source,liveView)??source;
      }
      function append(object,groupOrder,z,shadowPass=false){
        const fixed=fixedGeometry(object);
        if(capturedNodeObject(object)||fixed===null)return;
        const source=fixed?.source??object.geometry,topology=topologyOf(object);
        if(object.isSprite&&!programRoute()&&spriteCount(object)===0)return;
        function push(original,sourceGroup){
              const originalState=materialState(original);
              // Animated passes and upload callbacks can select a material
              // before a later object changes its public visibility.
              const frame=passMaterialFrame?.instanceFrame;
              const projected=frame?.deformations?.has(object)||!shadowPass&&frame?.projectedMaterials?.has(object);
              if(!originalState||!projected&&!originalState.visible||!shadowPass&&!colorPhaseEnabled(original,object))return;
              const originalHashedKind=originalState.transparent?hashedAlphaKindOf(originalState):null;
              if(shadowPass&&originalState.transparent&&originalHashedKind!=='bimodal-blend'){
                if(shadowBlend==='skip')return;
                fail('SHADOW','BLEND casters require the explicit skip policy');
              }
              const material=shadowPass?original:colorMaterial(original);
              // Source WebGPU wireframe: a derived edge index drawn as a line
              // list, with draw ranges and groups scaled by two.
              const wire=object.isMesh&&wireframeMaterial(material);
              if(wire&&shadowPass)fail('SHADOW','Wireframe shadow casters are not admitted');
              const selected=fixed?.geometry??projectedGeometry(source),g=wire?wireframeGeometry(selected):selected;
              // Resolve the live selectors once per group. Program variants
              // and implicit flat shading inspect the original streams, even
              // when the actual draw uses a derived wireframe index.
              const desc=get(material,wire?'lines':topology,object,fixed?undefined:selected);
              if(programCapable(material)&&desc.some(d=>d.program)){
                if(shadowPass)return;
                const records=lookup.get(programKeyOf(object))?.get(material);
                const bindings=desc.map(d=>records?.find(e=>!e.mesh.disposed&&e.programGeometry&&same(e.structural,d.structural)));
                if(bindings.some(e=>!e))fail('PREPARE','Call prepare() after changing geometry, program or texture bindings');
                if(opaque.length+transmissive.length+transparent.length>=(renderOptions.maxDraws??1024))fail('LIMIT','Source draw list exceeds capacity');
                // WebGLRenderList.push: transmission > 0 joins the transmissive list.
                (originalState.transmission>0?transmissive:originalState.transparent?transparent:opaque).push({object,geometry:g,material,listMaterial:original,group:sourceGroup,wire,groupOrder,z,desc,bindings,shadowPass:false,program:true,
                  sourceGeometry:source,sourceGroup,renderOrder:sourceOrder(object)});
                return;
              }
              const group=wire&&sourceGroup?{start:sourceGroup.start*2,count:sourceGroup.count*2,materialIndex:sourceGroup.materialIndex}:sourceGroup;
              const instanceSource=!fixed&&object.isInstancedMesh?executionInstance(object):null;
              const instanceSignature=instanceSource?instanceAdmission(instanceSource).signature:null;
              const deformationSource=!fixed&&hasThreeDeformation(object)?object:null;
              const records=lookup.get(deformationSource??instanceSource??g)?.get(material);
              if(textureTransforms)for(const d of desc)if(d.options.mapChannels)uvApi.checkThreeMapChannels(g,d.options.mapChannels);
              const bindings=desc.map(d=>records?.find(e=>!e.mesh.disposed&&e.geometry===g&&
                e.instanceSignature===instanceSignature&&same(e.structural,d.structural)));
              if(bindings.some(e=>!e))fail('PREPARE','Call prepare() after changing geometry, instance layout, material structure or texture bindings');
              if((shadowPass?casterItems.length:opaque.length+transmissive.length+transparent.length)>=(renderOptions.maxDraws??1024))fail('LIMIT','Source draw list exceeds capacity');
              // Source list partition and sorting precede the draw-time override.
              if(shadowPass&&bindings.some(e=>!casters.has(e)||casters.get(e).disposed))fail('PREPARE','Prepare the source caster material before drawing it');
              const routeOpaqueHashed=originalHashedKind==='bimodal-blend'&&desc[0]?.hashedAlphaKind==='bimodal-blend';
              (shadowPass?casterItems:object===waterTransmission?transparent:originalState.transmission>0?transmissive:(originalState.transparent&&!routeOpaqueHashed)?transparent:opaque).push({object,geometry:g,material,listMaterial:original,group,groupOrder,z,desc,bindings,shadowPass,
                sourceGeometry:source,sourceGroup,renderOrder:sourceOrder(object)});
            }
        const selectedMaterial=sourceMaterial(object)??(shadowPass&&frameStagingPlan?.synthesized
          ?passMaterialFrame?.instanceFrame?.staging?.offCamera.get(object):null);
        if(Array.isArray(selectedMaterial))for(const group of fixed?.groups??passMaterialFrame?.instanceFrame?.projectedGroups?.get(object)??source.groups)push(selectedMaterial[group.materialIndex],group);
        else push(selectedMaterial,null);
      }
      let visited=0;
      while(stack.length){
        const item=stack.pop(),object=capturedInstance(item.object);let groupOrder=item.groupOrder;
        if(++visited>maxNodes)fail('LIMIT','Source traversal capacity exceeded');
        projectionOrder?.set(object,visited);
        if(excludedNodeObject(object)||bundledNodeObject(object)||(passNodeFrame?.visibility?.get(object)??passMaterialFrame?.instanceFrame?.visibility.get(object)??object.visible!==false)===false)continue;
        if(surfaceLight && phase!=='transparent' && passNodeFrame?.roomPanels?.has(object))probeGiObjects.push(object);
        if(fixedGeometry(object)!==null&&sourceLayers(object,camera)){
          if(object.isGroup)groupOrder=sourceOrder(object);
          else if(object.isLOD){if(object.autoUpdate&&!passNodeFrame?.visibility?.has(object)&&!passMaterialFrame?.instanceFrame?.visibility.has(object))object.update(camera);}
          else if((passNodeFrame?.replayLights?.has(object)??object.isLight)&&!capturedNodeLight(object)){
            if(!queuedLights)addLight(object,object);
          }
          else if(object.isLineLoop&&!programRoute()){
            // Source r186 WebGPU behavior: report and draw nothing for this object.
            (three.error??console.error)('Renderer: Objects of type THREE.LineLoop are not supported. Please use THREE.Line or THREE.LineSegments.');
          }
          else if((drawable(object)||loopDrawn(object))&&!capturedNodeObject(object)){
            // A caster outside the viewing frustum can still shadow a receiver.
            // Preserve source visibility/layers/LOD, but use the light frustum.
            if(shadowOwner&&object.isMesh&&(frameStagingPlan?.synthesized?frameStagingPlan.casters.has(object):object.castShadow))casterObjects.push(object);
            if((renderOptions.mrtGbuffer||surfaceLight)&&phase!=='transparent'&&object.isMesh&&!object.isBatchedMesh)probeGiObjects.push(object);
            if(fixtures && object.isMesh && !object.isBatchedMesh){
              const state=roomMaterial(object);
              const glow=state?.emissive;
              if(glow && Math.max(glow.r,glow.g,glow.b)*state.emissiveIntensity>1){
                const emitter=fixtures.capture(fixedObject(object),state,executionGeometry(sourceGeometry(object)));
                if(emitter)(emitters??=[]).push(emitter);
              }
            }
            if(passMaterialFrame?.instanceFrame?.roomOnly?.has(object))hiddenProps?.push(object);
            else if(fixedGeometry(object)||!object.frustumCulled||
                (daylightView?intersectsDaylightMesh(object,cullingFrustum,three):object.intersectsFrustum(cullingFrustum))){
            if(phase!=='transparent')updateObject(object);
            const g=sourceGeometry(object),fixed=fixedGeometry(object);
            let z=fixed?.z??0;
            if(sorting&&!fixed){
              if(object.isSprite){
                // Source sprite sorting uses its origin, never mutable geometry bounds.
                const e=object.matrixWorld.elements,p=vp.elements;
                z=p[2]*e[12]+p[6]*e[13]+p[10]*e[14]+p[14];
              }else{
                const bounds=object.boundingSphere!==undefined?object: g;
                if(bounds.boundingSphere===null)bounds.computeBoundingSphere();
                z=center.copy(bounds.boundingSphere.center).applyMatrix4(object.matrixWorld).applyMatrix4(vp).z;
              }
            }
            const before=fitReceivers?opaque.length+transmissive.length+transparent.length:0;
            append(object,groupOrder,z);
            if(fitReceivers&&frameStagingPlan.receivers.has(object)&&opaque.length+transmissive.length+transparent.length>before){
              const bounds=object.boundingSphere!==undefined?object:g;
              includeShadowReceiver(bounds,fixedObject(object).matrixWorld.elements,camera.matrixWorldInverse.elements,receiverRange);
            }
            }else if(hiddenProps && object.isMesh && hiddenProps.length<32 && !object.isBatchedMesh)hiddenProps.push(object);
          }
        }
        const children=sourceChildren(object);
        for(let i=children.length-1;i>=0;i--)stack.push({object:children[i],groupOrder});
      }
      // r186 advances info.render.frame after projection and before shadows.
      // A shadow update also covers the next projection. The transparent half
      // of a split submission belongs to the same source render.
      if(phase!=='transparent'){
        frameSkeletons=null;
        instanceHistory?.observeRender?.();
      }
      if(lighting.lights.length>fixedLightCapacity)fail('LIMIT','Visible source lights exceed the renderer capacity');
      if(surfaceLight && phase!=='transparent')
        surfaceLight.update(probeGiObjects,lighting.lights,lighting.cameraPosition,programPoint,undefined,
          passNodeFrame?.roomPanels,backgroundScene(),bgRotation??=new three.Matrix4(),environmentFrame,!!programSupport,
          passMaterialFrame?roomMaterial:null,passMaterialFrame?.roomMasks,passMaterialFrame?.roomSky,
          webgpuMaps?roomSamplers:null);
      if(emitters){
        const selected=lighting.fixtures=fixtures.select(emitters,lighting.lights,fixedLightCapacity);
        if(roomLighting && selected.length){
          const half=surfaceLight.fixtureClearance();
          for(const f of selected)for(let k=0;k<3;k++)f[12+k]=half[k];
        }
      }
      // Keep the single-source path small. For multiple lights the direct
      // pass tags each pixel with its contributing packet index, not the
      // position of that light within a culled list or shadow layer.
      let contactSources=null;
      if(options.temporalFrameIndex!==undefined&&phase!=='transparent'&&!arrayViews&&renderOptions.mrtGbuffer){
        const lights=lighting.lights;
        let first=-1,primaryCount=0,primarySlots=0;
        for(let i=0;i<lights.length;i++){
          const l=lights[i];
          if(l.type==='ambient'||l.type==='hemisphere'||l.intensity===0||!l.color.some(c=>c>0))continue;
          const directional=l.type==='directional';
          if(directional)center.fromArray(l.direction).transformDirection(camera.matrixWorldInverse).negate();
          else center.fromArray(l.position);
          // Share the first three potentially visible direct slots between
          // raster and contact passes. This is only a compact encoding hint:
          // keep the full source table, including off-frustum lights.
          if(primaryCount<3&&(!l.range||frustum.intersectsSphere({center,radius:l.range}))){
            primarySlots|=i<<(6*primaryCount++);
          }
          if(!directional)center.applyMatrix4(camera.matrixWorldInverse);
          if(first<0){
            first=i;
            contactSources=[center.x,center.y,center.z,directional?0:1];
            continue;
          }
          if(contactSources.length===4){
            const table=new Float32Array(4*lights.length);
            table.set(contactSources,first*4);
            contactSources=table;
          }
          center.toArray(contactSources,i*4);
          contactSources[i*4+3]=directional?0:1;
        }
        if(primaryCount===3)lighting.contactSlots=primarySlots;
      }
      const shadowLightSource=shadowSpotLayers?frameStagingPlan?.light:shadowOwner?.source;
      const lightIndex=shadowOwner?lightSources.indexOf(shadowLightSource):-1;
      const reuseOpaqueShadow=phase==='transparent'&&shadowOwner&&lightIndex>=0&&
        lastOpaqueShadowFrame?.owner===shadowOwner&&lastOpaqueShadowFrame?.lightIndex===lightIndex;
      // WebGLShadowMap checks the renderer before consulting individual lights.
      // A private Studio shadow has no source update request to consume.
      const fixedWebGL=programSupport&&shadowStagingMode==='none'&&lightIndex>=0;
      const sourceMap=fixedWebGL&&!liveShadowMap?{enabled:false,autoUpdate:false,needsUpdate:false}:
        lightIndex>=0&&programSupport&&liveShadowMap&&!frameStagingPlan?.synthesized?shadowControls():null;
      // A renderer toggle alone is not a WebGL program change. Light counts
      // are local to this scene, independent of intervening views of other scenes.
      const lightLayout=fixedWebGL?programSupport.lightsLayout:null;
      const refreshRequested=sourceMap?.needsUpdate===true;
      const worldBounds=(object,conservative=false,box=null,slot=0)=>{
        const g=sourceGeometry(object);
        const bounds=object.boundingSphere!==undefined?object:g;
        if(!bounds)return null;
        if(bounds.boundingSphere===null&&typeof bounds.computeBoundingSphere==='function')bounds.computeBoundingSphere();
        const bs=bounds.boundingSphere;
        if(!bs||!Number.isFinite(bs.radius))return null;
        const e=object.matrixWorld.elements;
        const cx=e[0]*bs.center.x+e[4]*bs.center.y+e[8]*bs.center.z+e[12];
        const cy=e[1]*bs.center.x+e[5]*bs.center.y+e[9]*bs.center.z+e[13];
        const cz=e[2]*bs.center.x+e[6]*bs.center.y+e[10]*bs.center.z+e[14];
        // The support of an affine-transformed sphere along each world
        // axis is its radius times the corresponding matrix row length.
        // This also covers negative scale and shear without inflating
        // every axis to the length of the longest one.
        let x,y,z;
        if(box&&fitSun){
          const i=slot*12;
          x=bs.radius*sunSpan(sunSpans,i,e[0],e[4],e[8]);
          y=bs.radius*sunSpan(sunSpans,i+4,e[1],e[5],e[9]);
          z=bs.radius*sunSpan(sunSpans,i+8,e[2],e[6],e[10]);
        }else{
          const sx=Math.hypot(e[0],e[1],e[2]),sy=Math.hypot(e[4],e[5],e[6]),sz=Math.hypot(e[8],e[9],e[10]);
          const r=bs.radius*(conservative?Math.hypot(sx,sy,sz):Math.max(sx,sy,sz,1e-6));
          if(!box)return [cx,cy,cz,r];
          x=y=z=r;
        }
        const {min,max}=box;
        if(cx-x<min[0])min[0]=cx-x; if(cx+x>max[0])max[0]=cx+x;
        if(cy-y<min[1])min[1]=cy-y; if(cy+y>max[1])max[1]=cy+y;
        if(cz-z<min[2])min[2]=cz-z; if(cz+z>max[2])max[2]=cz+z;
      };
      // Moving the eye along the orthographic view axis changes depth, not
      // image scale. Fit the occupied interval instead of the first 32 units.
      const receiverFar=receiverRange?.far??0;
      const fitSunDistance=fitSun&&lighting.lights[lightIndex]?.direction?.[1]<0
        ? (camera.isOrthographicCamera?receiverFar:Math.min(receiverFar,32*daylightUnit(camera))):0;
      let casterBounds=null;
      if(lightIndex>=0&&!reuseOpaqueShadow&&(shadowOwner.csm3Active||fitSunDistance>0)&&casterObjects.length){
        const box={min:[Infinity,Infinity,Infinity],max:[-Infinity,-Infinity,-Infinity]};
        if(fitSun){
          const capacity=sunSpans?.length??0,required=casterObjects.length*12;
          if(capacity<required)sunSpans=new Float64Array(Math.max(required,Math.min(maxNodes*12,capacity*2)));
        }
        for(let i=0;i<casterObjects.length;i++)worldBounds(casterObjects[i],false,box,i);
        if(box.min[0]<=box.max[0])casterBounds=box;
      }
      const shadowFrame=lightIndex<0?null:reuseOpaqueShadow?lastOpaqueShadowFrame.frame:shadowOwner.csm3Active
        ? shadowOwner.capture(camera,{sourceMap,frameIndex:options.temporalFrameIndex??0,taaEnabled:options.taaEnabled!==false,taaResetFrame,casterBounds,receiverFar})
        : shadowSpotLayers?shadowOwner.capture(camera,{spots:frameStagingPlan.spots.map(source=>({source,lightIndex:lightSources.indexOf(source)}))})
        : shadowOwner.capture(camera,{
            stagingPlan:frameStagingPlan,casterBounds,sourceMap,
            fitSunDistance,
            fitSunNear:camera.isOrthographicCamera?receiverRange?.near:undefined,
            // The full camera depth range can sample the fitted map, even
            // beyond the distance used to choose its texel density.
            receiverClip:fitSun && !arrayViews && !occlusion && !passNodeFrame &&
              casterObjects.some(o=>o.isInstancedMesh && o.count>512) ? clip.elements : null,
          });
      // Before the first manual update r186 binds an ordinary empty texture
      // to sampler2DShadow. WebGL rejects draws using that sampler, even if
      // receiveShadow is false. Native error queries stay on the exact route.
      const sourceShadow=sourceMap?.enabled?shadowLightSource.shadow:null;
      const unboundPcf=sourceShadow&&!shadowFrame&&sourceMap.type===three.PCFShadowMap&&
        (shadowLightSource.isDirectionalLight||shadowLightSource.isSpotLight)&&sourceShadow.map===null&&
        !programSupport.fixedShadowPublications.has(sourceShadow);
      // Fitted automatic maps can see many more objects than the camera.
      // Avoid describing a color program for each depth draw. The normal
      // execution loop still owns buffer updates, matrix publication, draw
      // ranges and the static depth signature.
      const simpleDepth=shadowFrame?.fitted&&frameStagingPlan?.synthesized&&!passMaterialFrame&&!shadowSpotLayers&&
        !passNodeFrame&&!passOverride&&!programLightMode&&!programTransmissionMode&&
        !programToneMapping()&&!programColorOutput()&&!programDepthMode()&&!programEnvironmentOwned()&&
        !programSupport?.state?.()?.passState&&
        !clippingFrame?.planes.length&&!clippingFrame?.localClippingEnabled;
      if(!reuseOpaqueShadow&&shadowFrame?.update)for(const object of casterObjects){
        if(object.frustumCulled&&shadowFrame.frustum!==null){
          const visible=shadowFrame.fitted
            ? intersectsDaylightMesh(object,shadowFrame.frustum,three):object.intersectsFrustum(shadowFrame.frustum);
          if(!visible)continue;
        }
        if(simpleDepth&&!object.isInstancedMesh&&!object.isBatchedMesh&&!hasThreeDeformation(object)&&
            !programHooked.has(object)&&!programDeformed.has(object)){
          const m=object.material;
          if(m?.visible&&!m.transparent&&m.opacity===1&&m.blending===three.NormalBlending&&
              m.alphaTest===0&&!m.alphaHash&&!m.alphaToCoverage&&!m.wireframe&&!m.displacementMap&&
              !m.clippingPlanes&&!m.stencilWrite&&m.shadowSide==null&&!m.envMap&&!m.lightMap&&!m.bumpMap&&
              m.onBeforeCompile===three.Material.prototype.onBeforeCompile&&
              m.onBeforeRender===three.Material.prototype.onBeforeRender&&
              m.customProgramCacheKey===three.Material.prototype.customProgramCacheKey){
            const source=object.geometry,geometry=projectedGeometry(source);
            const entry=lookup.get(geometry)?.get(m)?.[0],depth=entry?.solidDepth;
            const caster=depth&&casters.get(entry);
            // Only this owner retires casters, by replacing the map. Material
            // disposal synchronously increments the prepared binding's epoch.
            if(caster&&depth.side===m.side&&depth.prototype===Object.getPrototypeOf(m)&&
                !programGeometries_.has(source)&&!programGeometries_.has(geometry)&&materials.get(m)?.epoch===entry.structural[0]){
              if(casterItems.length>=(renderOptions.maxDraws??1024))fail('LIMIT','Source draw list exceeds capacity');
              casterItems.push({object,geometry,material:m,rigid:entry,caster,shadowPass:true});
              continue;
            }
          }
        }
        if(!frameStagingPlan?.synthesized)updateObject(object);
        append(object,0,0,true);
      }
      let nativeBackground = null, capturedViews = false;
      const bundleTail = [];
      const plannedNativeGeometry=new Map();
      if(passNodeFrame)for(const packet of passNodeFrame.draws){
        const binding=nativeDrawBinding(packet,plannedNativeGeometry);
        capturedViews ||= packet.nodeViews!=null;
        if(packet.nodeBundle){
          // Bundle order, range and resource selection are already captured.
          // Keep the immutable per-use packet, including its own uniform bytes.
          // Only the prepared binding is shared between frames.
          bundleTail.push({packet,binding,nodeProgram:true,nodeBundle:true,
            object:packet.object,material:packet.material,geometry:packet.geometry,sourceGeometry:packet.sourceGeometry,
            nodeViews:packet.nodeViews,instanceCount:packet.instanceCount,nodeIndirect:packet.nodeIndirect});
          continue;
        }
        // Keep the sort keys, prepared binding and backend draw identity
        // here. Read per-use uniforms, storage and copies from the packet.
        const draw={packet,binding,shadowPass:false,nodeProgram:true,nodeDirect:packet.nodeDirect,
          object:packet.object,material:packet.material,geometry:packet.geometry,sourceGeometry:packet.sourceGeometry,group:packet.group,
          groupOrder:packet.groupOrder,renderOrder:packet.renderOrder,z:packet.z,listMaterial:packet.listMaterial,
          nodeViews:packet.nodeViews,instanceCount:packet.instanceCount,nodeIndirect:packet.nodeIndirect};
        if(packet.background)nativeBackground=draw;
        else (packet.transmissionBack?transmissionBacks:packet.listMaterial.transparent?transparent:opaque).push(draw);
      }
      const sortLists=()=>{
      if(sorting&&!passNodeFrame?.sortCaptured){
        const order=(a,b)=>a.groupOrder-b.groupOrder||(a.renderOrder??a.object.renderOrder)-(b.renderOrder??b.object.renderOrder);
        const variant=item=>(item.object.isInstancedMesh?2:0)+(item.object.isSkinnedMesh?1:0);
        const opaqueDefault=(a,b)=>order(a,b)||(programRoute()?a.listMaterial.id-b.listMaterial.id||variant(a)-variant(b):0)||a.z-b.z||a.object.id-b.object.id;
        const transparentDefault=(a,b)=>order(a,b)||b.z-a.z||a.object.id-b.object.id;
        const sortItems=new Map();
        const sourceItem=item=>{
          if(item.nodeProgram)item=item.packet;
          if(!sortItems.has(item))sortItems.set(item,{id:item.object.id,object:item.object,
            geometry:item.sourceGeometry??item.geometry,material:item.sourceMaterial??item.listMaterial,
            ...(programRoute()?{materialVariant:variant(item)}:{}),
            groupOrder:item.groupOrder,renderOrder:item.renderOrder,z:item.z,
            group:item.sourceGroup??null,...(programRoute()?{}:{clippingContext:item.binding?.clippingContext})});
          return sortItems.get(item);
        };
        const sortList=(list,custom,fallback)=>{
          if(list.length>1)list.sort(custom?(a,b)=>custom(sourceItem(a),sourceItem(b)):fallback);
        };
        sortList(opaque,options.sortState?.opaqueSort,opaqueDefault);
        // WebGLRenderList sorts transmissive before transparent. Preserve that
        // observable comparator order, including source material/group identities.
        sortList(transmissive,options.sortState?.transparentSort,transparentDefault);
        sortList(transparent,options.sortState?.transparentSort,transparentDefault);
        transmissionBacks.sort((a,b)=>order(a,b)||b.z-a.z||a.object.id-b.object.id);
      }else if(projectionOrder){
        // Fixed and native packets are prepared separately, but disabling
        // sorting preserves their original shared projection order.
        const order=(a,b)=>projectionOrder.get(a.object)-projectionOrder.get(b.object);
        opaque.sort(order);transparent.sort(order);transmissionBacks.sort(order);
      }
      };
      const deferTransmissionSort=programRoute()&&transmissive.length>0&&passOverride===null;
      if(!deferTransmissionSort)sortLists();
      // Native sky draws lead even when fixed meshes share this scene or sorting is disabled.
      if(nativeBackground)opaque.unshift(nativeBackground);
      // WebGLBackground.addToRenderList: after sorting, the background mesh leads.
      const bg=programBackground(opaque,transparent,nodes);
      if(bg){
        const desc=get(bg.material,'triangles',bg),records=lookup.get(programKeyOf(bg))?.get(bg.material);
        const bindings=desc.map(d=>records?.find(e=>!e.mesh.disposed&&e.programGeometry&&same(e.structural,d.structural)));
        if(bindings.some(e=>!e))fail('PREPARE','Call prepare() after changing the source background');
        opaque.unshift({object:bg,geometry:bg.geometry,material:bg.material,listMaterial:bg.material,group:null,groupOrder:0,z:0,desc,bindings,shadowPass:false,program:true});
      }
      // Lists are read-only after sorting. A single populated phase already
      // has the final order, including a scene made entirely of bundles.
      const tailItems=()=>transmissive.length||transmissionBacks.length||transparent.length&&bundleTail.length
        ? [...transmissive,...transmissionBacks,...transparent,...bundleTail]
        : transparent.length?transparent:bundleTail;
      const phaseItems=tail=>phase==='opaque'?opaque:phase==='transparent'?tail
        : !opaque.length?tail:!tail.length?opaque:[...opaque,...tail];
      const transparentItems=tailItems(),draws=[],framebufferCopies=[];
      let items=phaseItems(transparentItems);
      const drawObjects=occlusion||arrayViews||capturedViews||'hizCuller' in options?[]:null;
      const transmissionVariants=new Map();
      function itemForView(item,child){
        if(!programArray||!item.program||!(item.material.transmission>0))return item;
        let variants=transmissionVariants.get(child);
        if(!variants)transmissionVariants.set(child,variants=new Map());
        if(!variants.has(item)){
          const desc=inTransmissionView(child,()=>programDescription(item.material,item.desc[0].options.topology,item.object));
          const records=lookup.get(programKeyOf(item.object))?.get(item.material);
          const bindings=desc.map(d=>records?.find(e=>!e.mesh.disposed&&e.programGeometry&&same(e.structural,d.structural)));
          if(bindings.some(entry=>!entry))fail('PREPARE','ArrayCamera transmission sampler bindings need preparation');
          variants.set(item,{...item,desc,bindings});
        }
        return variants.get(item);
      }
      if(programArray)for(const child of camera.cameras)for(const item of items)itemForView(item,child);
      const copiesAtDraw = copies => {
        if(copies?.length)framebufferCopies.push({index:draws.length,copies});
      };
      if(items.reduce((n,item)=>n+drawsPerView(item)*
          (item.nodeProgram?item.nodeViews?.length??1:programArray?arrayViews.length:arrayViews?.length?arrayViews.filter(v=>sourceLayers(item.object,v.camera)).length:1),0)>(renderOptions.maxDraws??1024))
        fail('LIMIT','Expanded source draws exceed capacity');
      // Complete texture/material preflight first, then publish requested bytes
      // before this frame's immediate draw submission. Stable views keep bundles
      // valid; changing a sampler/storage description requires prepare().
      // WebGLRenderer order: shadow maps render after the render list is built,
      // then setupLights() reads their state; depth passes submit after uploads.
      const updated=new Set(),activeDeformations=new Map();
      // Camera culling does not imply invisibility to the mirror or sun.
      // Reuse prepared geometry only, without adding a camera draw or
      // firing camera callbacks on an object outside the frustum.
      if(hiddenProps)for(const object of hiddenProps){
        if(!surfaceLight.acceptsHidden(object))continue;
        const gpu=geometries.get(executionGeometry(sourceGeometry(object)));
        if(!gpu)continue;
        if(!updated.has(gpu)){
          gpu.update({maxAdditionalBytes:Math.max(0,maxGeometryBytes-geometryBytes())});
          updated.add(gpu);
        }
        const shape=bufferGeometrySnapshot(gpu,device);
        const c=object.material.color;
        surfaceLight.collect({...shape,...shape.drawRange},object,shape,
          fixedObject(object).matrixWorld.elements,[c.r,c.g,c.b,1]);
      }
      const transmissionPasses=[],transmissionCameras=programArray?camera.cameras:[camera];
      // renderTransmissionPass (skipped under overrideMaterial, as r186 does):
      // prepare every child before callbacks, then run all children after the
      // shadow maps and uploads and before any main-camera opaque draws.
      // The WebGL transmission prepass (including DoubleSide backs) already
      // ran before the opaque draws of this same split canvas frame.
      if(transmissive.length&&passOverride===null&&!reuseTransmission){
        const passItem=(item,d,i,side=d.programSide)=>{
          const gpu=item.bindings[i].programGeometry,m=item.material,object=item.object;
          if(!updated.has(gpu)){gpu.update({maxAdditionalBytes:Math.max(0,maxGeometryBytes-geometryBytes())});updated.add(gpu);}
          return {object,material:m,group:item.group,side,gpu,sourceObject:object,topology:d.options.topology,stripIndexFormat:d.options.stripIndexFormat,
            drawGroup:()=>programGroupRange(item.group,item.wire),
            drawShape:(shape,hooked)=>{
              if(hooked)drawCallbacksRan=true;
              return drawCallbacksRan?programDrawShape(item,shape):shape;
            },
            compile:()=>programSupport.compile(m,object,{...d.compileOptions,side,renderTarget:true}),
            refresh:()=>programSupport.refresh(m,d.refreshOptions),
            pack:(bytes,cam,size,reflection,drawId=null)=>{
              const clip=programSupport.clippingState(programClippingControls(),m,cam);
              return programSupport.pack(reflection,programSupport.refresh(m,d.refreshOptions),object,cam,bytes,{targetSize:size,material:m,textureBindings:d.options.textures,
                values:{...(d.program.vertexAo?{f3dAoStrength:useDracoOcclusion(item.geometry,object)?1:0}:{}),
                  ...(programSupport.bindsClippingPlanes(m)?{clippingPlanes:clip.planes}:{}),...(drawId!==null?{_gl_DrawID:drawId}:{})}});
            }};
        };
        // r186 refreshes the material for the BackSide draw and again for its next draw.
        const refreshed=item=>()=>programSupport.refresh(item.material,item.desc[0].refreshOptions);
        for(const child of transmissionCameras){
          checkCamera(child);if(child.isArrayCamera&&programArray)fail('CAMERA','Nested ArrayCamera views are not admitted');
          const passItems=opaque.flatMap(original=>{
            const item=itemForView(original,child);
            return item.program?item.desc.map((d,i)=>({...passItem(item,d,i),listItem:original})):fail('MATERIAL','Transmission passes re-render opaque draws through programs');
          });
          const transmissiveItems=transmissive.map(original=>{
            const item=itemForView(original,child);
            return {object:item.object,material:item.material,listItem:original,
              backSide:{...passItem(item,item.desc[0],0,three.BackSide),beforeDraw:refreshed(item),afterDraw:refreshed(item)}};
          });
          const [width,height]=transmissionSize(child);
          programSupport.setLightsView(child);
          const prepared=transmission().preflight(passItems,transmissiveItems,child,{width,height});
          transmissionPasses.push({child,passItems,transmissiveItems,prepared});
        }
        programSupport.setLightsView(camera);
        if(transmissionPasses.some(pass=>!pass.prepared))fail('PREPARE','Transmission pass programs need preparation');
      }
      if(deferTransmissionSort){
        // User comparators are observable. Missing offscreen or per-view
        // bindings must finish preparation before a comparator can run once.
        const background=bg?opaque.shift():null;
        sortLists();
        if(background)opaque.unshift(background);
        const sortedTransparent=tailItems();
        items=phaseItems(sortedTransparent);
        if(transmissionPasses.length){
          // The prepass also renders back faces excluded from the opaque list.
          const all=phase==='all'?items:[...opaque,...sortedTransparent];
          const order=new Map(all.map((item,index)=>[item,index]));
          for(const pass of transmissionPasses){
            pass.passItems.sort((a,b)=>order.get(a.listItem)-order.get(b.listItem));
            pass.transmissiveItems.sort((a,b)=>order.get(a.listItem)-order.get(b.listItem));
          }
        }
      }
      // Accumulate privately until the complete source draw succeeds. Auxiliary
      // source passes count even when the backend reuses their physical work.
      const primitives=programSupport?{calls:0,triangles:0,lines:0,points:0}:null;
      const previousPrimitives=phase==='transparent'?temporalShadow?.opaquePrimitives:null;
      let submitShadows=null;
      if(programShadowMode){
        try{submitShadows=programShadows().render(castingLights(camera),shadowScene(),camera,shadowControls(),shadowRenderer(),
          {passState,countSource:phase==='transparent'?null:countSource});}catch(error){shadowBoundary(error);}
        programSupport.setLights(programLightList(camera));programSupport.setLightsView(camera);
      }
      textureOwner?.update(frameTextures);
      if(submitShadows){
        // onAfterShadow can request another upload after its draw was captured.
        // Save those accepted bytes before replay replaces the shared residency;
        // restoring an older snapshot would leave a fresh version with stale texels.
        for(const object of batchHistory.objects)captureBatchHistory(object,batchHistory);
        submitShadows();
      }
      if(submitShadows&&batchHistory?.latest.size)restoreBatchHistory([...batchHistory.latest.values()]);
      for(const [index,pass] of transmissionPasses.entries()){
        if(transmissionCameras[index]!==pass.child)fail('CAMERA','A transmission callback replaced an unprepared child camera');
        const [width,height]=transmissionSize(pass.child);
        programSupport.setLightsView(pass.child);
        // Once callbacks start, a later resource mutation must never retry and
        // replay their effects or an already-submitted transmission prefix.
        backgroundSubmitted=true;
        try{transmission().render(pass.passItems,pass.transmissiveItems,pass.child,{width,height,prepared:pass.prepared,
          background:backgroundScene().background,renderer:shadowRenderer(),sourceScene:root,passState,countSource})();}
        catch(error){if(error?.code==='THREE_PROGRAM_TRANSMISSION_PREPARE')fail('PREPARE',error.message);throw error;}
        if(batchHistory?.latest.size)restoreBatchHistory([...batchHistory.latest.values()]);
      }
      // WebGL builds and sorts one parent-frustum list, then renders each
      // child's entire list. Pack uniforms and run callbacks in that same order;
      // overlapping views and shared mutable uniforms make it observable.
      let programSourceDraws=0;
      // WebGLInfo counts the original range, before per-view instance trimming,
      // point expansion, bundling or synthetic shadow/output passes. Use only
      // accepted snapshots. A failed attempt must not publish a partial count.
      function countSource(topology,shape,first,count,instances,batch=false,copies=1){
        if(shape?.drawRangePastEnd)return;
        const range=shape?.drawRange;
        if(range&&!batch)count=Math.min(first+count,range.first+range.count)-Math.max(first,range.first);
        if(shape?.instanced)instances=Math.min(instances,shape.instanceCapacity);
        // r186 still dispatches an empty range, but renderInstances skips
        // zero instances. Negative group intersections never reach WebGL.
        if(count<0||!instances)return;
        primitives.calls+=copies;
        instances*=copies;
        if(topology==='points')primitives.points+=instances*count;
        else if(topology==='lines')primitives.lines+=instances*(count/2);
        else if(topology==='line-strip')primitives.lines+=instances*(count-1);
        else primitives.triangles+=instances*(count/3);
      }
      const preparedDeformations=new Set();
      let shadowSubmitted=reuseOpaqueShadow;
      // GL clears before material selection. Resolve its masks once now, while
      // leaving attachment getters lazy until a draw/callback prefix submits.
      let clearPolicy={loadOp:frame.loadOp,depthLoadOp:frame.depthLoadOp,clearColor:frame.clearColor,
        ...(frame.clearColors===undefined?{}:{clearColors:frame.clearColors}),
        ...(frame.stencilLoadOp===undefined?{}:{stencilLoadOp:frame.stencilLoadOp,clearStencil:frame.clearStencil})};
      let clearRequested=passProgram?.passClear;
      if(phase!=='transparent'&&backgroundScene().background?.isColor&&!passNodeFrame?.background){
        clearPolicy.clearColor=rgba(backgroundScene().background);clearPolicy.loadOp='clear';
        if(passProgram?.canvasOutput){
          const color=backgroundScene().background.getRGB({},passProgram.outputColorSpace);
          clearPolicy.clearColor=[color.r,color.g,color.b,1].map(c=>Math.max(0,Math.min(1,c)));
        }else if(renderOptions.outputTransfer==='srgb')clearPolicy.clearColor=[...srgbEncode(clearPolicy.clearColor.slice(0,3)),1];
        if(Array.isArray(clearPolicy.clearColors))clearPolicy.clearColors=[clearPolicy.clearColor,...clearPolicy.clearColors.slice(1)];
        if(passState&&passProgram.passBackgroundClear){
          clearRequested=passProgram.passBackgroundClear;
          clearPolicy.loadOp=clearRequested.color?'clear':'load';
          clearPolicy.depthLoadOp=clearRequested.depth?'clear':'load';
          if(clearPolicy.stencilLoadOp!==undefined)clearPolicy.stencilLoadOp=clearRequested.stencil?'clear':'load';
        }
      }
      if(passState)clearPolicy=applyThreePassClear(passState,clearPolicy,clearRequested);
      else if(publicRenderer)recordThreePassClear(publicRenderer,clearPolicy,clearRequested);
      const selectPassRaster=(material,raster)=>{
        if(passState)return applyThreePassMaterial(passState,material,raster);
        recordThreePassMaterial(publicRenderer,material);
        return raster;
      };
      const passMesh=(binding,description,material)=>{
        const raster=selectPassRaster(material,description.options.raster);
        if(raster===description.options.raster)return binding.mesh;
        const variants=binding.passVariants??=[];
        const found=variants.find(entry=>!entry.mesh.disposed&&samePassRaster(entry.passRaster,raster));
        if(found)return found.mesh;
        // The existing owner charges each immutable binding and its uniforms.
        // Never evict a registration referenced by an earlier pending draw.
        entries=entries.filter(entry=>!entry.mesh.disposed);
        if(entries.length>=maxBindings)fail('LIMIT','Postprocessing raster binding capacity exceeded');
        const mesh=renderer.addProgramMeshImmediate(binding.programGeometry,{...description.options,raster});
        const entry={...binding,mesh,passRaster:raster,passVariants:undefined,passVariant:true};
        binding.passVariants=variants.filter(entry=>!entry.mesh.disposed);binding.passVariants.push(entry);entries.push(entry);
        return mesh;
      };
      const preparedFrame=()=>{
        const added=[...activeDeformations.keys()].filter(owner=>!preparedDeformations.has(owner));
        if(added.length){
          // Scene-owned output buffers have a single writer. Keep capture and
          // validation even when the submitted palette and weights match.
          live();updateGpuThreeDeformations(added,{skipUnchanged:true,bonePalettes:activeDeformations});live();
          for(const owner of added)preparedDeformations.add(owner);
        }
        const revDepthClear=internalReversedZ&&!camera.reversedDepth&&!camera.isArrayCamera&&!passNodeFrame?.draws?.length;
        const prepared={...frame,...clearPolicy,viewProjection:clip.elements,lighting,draws,
          ...(revDepthClear?{clearDepth:1-(clearPolicy.clearDepth??frame.clearDepth??1)}:{}),
          ...(options.mipLodBias!==undefined&&options.mipLodBias!==0?{mipLodBias:options.mipLodBias}:{}),
          ...(clippingFrame?{clippingPlanes:clippingFrame.planes}:{})};
        if(occlusion)prepared.occlusion={session:occlusion,objects:drawObjects};
        if(fogEnabled)prepared.fog=fogFrame;
        if(environmentEnabled)prepared.environment=environmentFrame;
        if(shadowEnabled){
          prepared.shadow=null;
          if(!shadowSubmitted){
            if(shadowFrame){
              shadowOwner.render(shadowFrame,shadowDraws);live();
              if(sourceShadow&&shadowFrame.update)programSupport.fixedShadowPublications.add(sourceShadow);
            }
            shadowSubmitted=true;
            // r186 acknowledges the renderer even if every light was idle.
            if(refreshRequested)sourceMap.needsUpdate=false;
            if(phase==='opaque')lastOpaqueShadowFrame=shadowFrame?{owner:shadowOwner,frame:shadowFrame,lightIndex}:null;
            else if(phase==='all')lastOpaqueShadowFrame=null;
          }
          if(shadowFrame){
            const shadowDesc=shadowOwner.descriptor(shadowFrame,lightIndex,lighting.lights.length);
            const glShadowHeight=programRoute()&&!renderOptions.glRows?(programTargetSize?.[1]??programViewportSize?.[1]??0):0;
            prepared.shadow=glShadowHeight>0?{...shadowDesc,glFragHeight:glShadowHeight}:shadowDesc;
          }
        }
        return prepared;
      };
      // A source callback can read the color produced by the preceding draws,
      // or overwrite a render target sampled by those draws (e.g. multiple Reflectors).
      // Submit that prefix now, then resume with load operations; no callback
      // replay or CPU readback is involved. The same boundary serves hidden
      // renderBufferDirect draws discovered during an addon callback.
      const boundary={first:0,started:false,logical:0,calls:0,passes:0,direct:0};
      let pendingTargetRead=false;
      const updateOwnedFrameTextures=()=>{
        const owned=frameTextures?.size?[...frameTextures].filter(t=>retainedTextures.has(t)&&!textures.has(t)):null;
        if(owned?.length)textureOwner?.update(owned);
      };
      const submitProgramSpans=(prepared,first,end,loaded=false)=>{
        const boundaries=[first,...[...(batchHistory?.updates.keys()??[])].filter(index=>index>first&&index<end),end];
        let logical=0,calls=0,passes=0;
        for(let part=0;part<boundaries.length-1;part++){
          const start=boundaries[part],snapshot=batchHistory?.updates.get(start);
          if(snapshot)restoreBatchHistory(snapshot);
          renderer.render({...prepared,draws:draws.slice(start,boundaries[part+1]),...(loaded?{loadOp:'load',depthLoadOp:'load',
            ...(prepared.stencilLoadOp!==undefined?{stencilLoadOp:'load'}:{})}:{})});
          backgroundSubmitted=true;loaded=true;
          logical+=renderer.drawCount;calls+=renderer.drawCallCount;passes+=renderer.colorPassCount??1;live();
        }
        return {logical,calls,passes};
      };
      if(publicRenderer?._shaderEncodedOutput&&!programArray){
        const target=publicRenderer.getRenderTarget(),face=publicRenderer._activeCubeFace,mip=publicRenderer._activeMipmapLevel;
        const matches=(t,f,m)=>t===target&&f===face&&m===mip;
        const check=()=>{
          if(!matches(publicRenderer.getRenderTarget(),publicRenderer._activeCubeFace,publicRenderer._activeMipmapLevel))
            fail('FRAME','Draw-time framebuffer operations require the active render attachment');
        };
        const flush=()=>{
          check();
          if(boundary.started&&boundary.first===draws.length)return;
          updateOwnedFrameTextures();
          const prepared=preparedFrame();
          if(backgroundFrame&&!backgroundSubmitted){
            if(sourceBackground()!==backgroundOwner.source)fail('PREPARE','Source background changed during frame preparation');
            backgroundOwner.render(backgroundFrame,{colorView:prepared.colorView,depthSlice:prepared.depthSlice,loadOp:prepared.loadOp,clearColor:prepared.clearColor,timestamp:prepared.timestamp});
            backgroundSubmitted=true;live();
            if(Array.isArray(prepared.colorViews)&&prepared.colorViews.length>1){
              const restOp=prepared.loadOp??'clear';
              prepared.loadOps=['load',...prepared.colorViews.slice(1).map(()=>restOp)];
            }else prepared.loadOp='load';
          }
          const result=submitProgramSpans(prepared,boundary.first,draws.length,boundary.started);
          boundary.started=true;boundary.first=draws.length;pendingTargetRead=false;
          boundary.logical+=result.logical;boundary.calls+=result.calls;boundary.passes+=result.passes;
        };
        const clear=clearFrame=>{
          flush();
          const prepared=preparedFrame();
          const revDepth=internalReversedZ&&!camera.reversedDepth&&!camera.isArrayCamera&&!passNodeFrame?.draws?.length;
          const reflect=rect=>renderOptions.glRows&&clearFrame.targetSize?[rect[0],clearFrame.targetSize[1]-rect[1]-rect[3],...rect.slice(2)]:rect;
          const clearSpec={...prepared,draws:[],
            loadOp:clearFrame.loadOp??'load',
            ...(clearFrame.clearColor!==undefined?{clearColor:clearFrame.clearColor}:{}),
            ...(clearFrame.clearColors!==undefined?{clearColors:clearFrame.clearColors}:{}),
            ...(prepared.depthLoadOp!==undefined||clearFrame.depthLoadOp!==undefined?{
              depthLoadOp:clearFrame.depthLoadOp??'load',
              ...(clearFrame.clearDepth!==undefined?{clearDepth:revDepth?1-clearFrame.clearDepth:clearFrame.clearDepth}:{}),
            }:{}),
            ...(prepared.stencilLoadOp!==undefined?{
              stencilLoadOp:clearFrame.stencilLoadOp??'load',
              ...(clearFrame.clearStencil!==undefined?{clearStencil:clearFrame.clearStencil}:{}),
            }:{})};
          delete clearSpec.loadOps;
          delete clearSpec.occlusion;
          if(clearFrame.viewport!==undefined)clearSpec.viewport=reflect(clearFrame.viewport); else delete clearSpec.viewport;
          if(clearFrame.scissor!==undefined)clearSpec.scissor=reflect(clearFrame.scissor); else delete clearSpec.scissor;
          renderer.render(clearSpec);
          backgroundSubmitted=true;boundary.started=true;
          boundary.passes+=renderer.colorPassCount??1;live();
        };
        publicRenderer._programDrawContext={check,matches,flush,clear,copy(owner,lease){
          check();
          const source=typeof options.framebuffer==='function'?options.framebuffer():options.framebuffer;
          if(!source)fail('FRAME','Draw-time framebuffer copies require the borrowed resolved color texture');
          owner.validateDispatch([lease]);
          owner.withDispatch([lease],()=>{
            const encoder=device.createCommandEncoder({label:'f3d-public-framebuffer-copy'});
            if(owner.encodeFramebufferCopy(lease,encoder,source)!==false)device.queue.submit([encoder.finish()]);
          });
          live();
        },draw(drawCamera,drawScene,geometry,material,object,group){
          flush();
          if(!(drawCamera instanceof three.Camera)||!(geometry instanceof three.BufferGeometry)||
              !(object instanceof three.Object3D)||!material?.isShaderMaterial||
              !(drawScene===null||drawScene instanceof three.Scene)||object.isBatchedMesh)
            fail('SOURCE','Direct draws require source ShaderMaterial geometry, an ordinary object and camera');
          if(draws.length>=(renderOptions.maxDraws??1024))fail('LIMIT','Direct source draws exceed frame capacity');
          const sourceObject=object.geometry===geometry?object:Object.create(object,{geometry:{value:geometry}});
          const wire=object.isMesh&&material.wireframe===true,topology=wire?'lines':topologyOf(object);
          const frontFaceCW=(object.isMesh===true&&(object.matrixWorld.determinantAffine?.()??object.matrixWorld.determinant())<0)!==(renderOptions.glRows===true);
          // renderBufferDirect does not call object/material draw hooks or update
          // model-view matrices. It consumes the caches supplied by its caller.
          const desc=programDescription(material,topology,sourceObject,{scene:drawScene,camera:drawCamera,previous:boundary.last})[0];
          const raster=selectPassRaster(material,desc.options.raster);
          const reflection=desc.program.program.reflection,bytes=new Uint8Array(reflection.uniformBufferSize);
          const clipState=programSupport.clippingState(programClippingControls(),material,drawCamera);
          const current=programSupport.pack(reflection,desc.retained?null:programSupport.uniformsFor(material),sourceObject,drawCamera,bytes,
            {targetSize:programTargetSize,material,textureBindings:desc.options.textures,retainedUniforms:desc.retained,values:programSupport.bindsClippingPlanes(material)?{clippingPlanes:clipState.planes}:{}});
          if(current.some((texture,index)=>(texture??null)!==desc.programTextures[index]))
            fail('MATERIAL','A direct program changed sampler identities while packing its uniforms');
          if(material.uniformsNeedUpdate===true)material.uniformsNeedUpdate=false;
          boundary.last={object,geometry,material,camera:drawCamera,version:material.version,desc,bytes,receiveShadow:object.receiveShadow};
          const source=programSource(sourceObject,wire);
          let byKey=programGeometries.get(source);
          if(!byKey){
            if(geometries.size+programGeometries.size>=maxGeometries)fail('LIMIT','Direct geometry residency exceeds capacity');
            programGeometries.set(source,byKey=new Map());
          }
          let gpu=byKey.get(desc.program.attributesKey);
          if(!gpu){
            gpu=programSupport.createGeometry(device,source,reflection.attributes,{...geometryOptions,maxBytes:maxGeometryBytes,sceneOwnedBuffers:true,
              account:geometryAccount,maxInitialBytes:Math.max(0,maxGeometryBytes-geometryBytes())});
            byKey.set(desc.program.attributesKey,held(geometryAccount,gpu));
          }else gpu.update({maxAdditionalBytes:Math.max(0,maxGeometryBytes-geometryBytes())});
          const shape=programSupport.geometrySnapshot(gpu,device);
          const signature=programSignature(shape,false,topology);
          let entry=entries.find(record=>record.direct&&!record.mesh.disposed&&record.material===material&&record.programGeometry===gpu&&
            record.signature===signature&&same(record.structural,desc.structural)&&samePassRaster(record.passRaster,raster));
          if(!entry){
            entries=entries.filter(record=>!record.mesh.disposed);
            if(entries.length>=maxBindings){
              const oldest=entries.find(record=>record.direct);
              if(!oldest)fail('LIMIT','Direct program binding capacity exceeded');
              oldest.mesh.dispose();entries.splice(entries.indexOf(oldest),1);
            }
            const mesh=renderer.addProgramMeshImmediate(gpu,{...desc.options,raster});
            entry={key:programKeyOf(sourceObject),geometry,material,programGeometry:gpu,programSource:source,topology,signature,
              structural:desc.structural,mesh,direct:true,passRaster:raster};entries.push(entry);
          }
          const span=programGroupRange(group,wire),first=span?.start??0,count=span?.count??0xffffffff;
          const instanceCount=object.isInstancedMesh?integer(object.count,0,0xffffffff,'direct instance count'):
            geometry.isInstancedBufferGeometry?Math.min(geometry.instanceCount,0xffffffff):1;
          draws.push({mesh:entry.mesh,first,count,programUniforms:bytes,frontFaceCW,instanceCount,source:boundary.last,
            ...(fogEnabled?{receiveFog:false}:{}),...(shadowEnabled?{receiveShadow:false}:{}),...(environmentEnabled?{receiveEnvironment:false}:{})});
          countSource(topology,shape,first,count,instanceCount);
          boundary.direct++;flush();
        }};
      }
      function* executions(){
        for(const item of casterItems)yield {item,view:null};
        if(!programArray){for(const item of items)yield {item,view:null};return;}
        // Upstream captures the array and its length once, then reads each
        // element at that view's entry. Replacing a later element is observable;
        // replacing camera.cameras or appending a view inside a callback is not.
        const cameras=camera.cameras,count=cameras.length;
        if(!Array.isArray(cameras)||count>256)fail('CAMERA','Expected at most 256 ordinary ArrayCamera views');
        arrayViews.length=count;
        let activeViewport=frame.viewport??null;
        for(let index=0;index<count;index++){
          const view=arrayCameraView(camera,cameras[index],arrayProfile,frame);
          activeViewport=view.viewport??activeViewport;
          // The effective viewport is used for both source program uniforms
          // (including point sprites) and the eventual immutable GPU packet.
          view.viewport=activeViewport;arrayViews[index]=view;
          programSupport.setLightsView(view.camera);
          for(const item of items){
            // renderObjects checks layers immediately before each renderObject;
            // previous callbacks may change this object or this child's layers.
            if(!sourceLayers(item.object,view.camera))continue;
            if(draws.length+drawsPerView(item)>(renderOptions.maxDraws??1024))fail('LIMIT','Expanded source draws exceed capacity');
            programSourceDraws++;yield {item:itemForView(item,view.camera),view};
          }
        }
      }
      const temporalHashedNow=hashedAlphaEnabled&&options.taaEnabled!==false&&hashedAlphaTaaActive&&!taaResetFrame;
      const temporalHashFrame=(options.temporalFrameIndex??0)%64;
      let hashedAlphaMaskDraws=0,hashedAlphaBimodalDraws=0;
      // The room water shader replaces r186's opaque replay. Only the visible
      // pool triggers it. Casters precede that opaque prefix in executions().
      let replay=waterTransmission&&phase!=='transparent'&&transparent.some(item=>item.object===waterTransmission)
        ? opaque.length : 0;
      const expandViews=programArray||casterItems.length>0;
      for(const execution of expandViews?executions():items){
        const item=expandViews?execution.item:execution,view=expandViews?execution.view:null;
        const copies=replay>0&&!item.shadowPass?2:1;
        if(copies===2)replay--;
        const drawCamera=item.shadowPass?shadowLightSource.shadow.camera:view?.camera??camera;
        if(item.nodeProgram){
          const {binding}=item,gpu=binding.programGeometry;
          const pendingReplace=plannedNativeGeometry.get(gpu);
          if(pendingReplace){
            plannedNativeGeometry.delete(gpu);
            commitProgramGeometryReplacement(gpu,pendingReplace.oldSource,pendingReplace.targetSource);
          }
          if(!updated.has(gpu)){gpu.update({maxAdditionalBytes:Math.max(0,maxGeometryBytes-geometryBytes())});updated.add(gpu);}
          if(binding.signature!==programSignature(programGeometrySnapshot(gpu,device),true,binding.topology))
            fail('PREPARE','Native node geometry layout changed; prepare the captured program again');
          const packet=item.packet;
          copiesAtDraw(packet.nodeFramebufferCopies);
          drawObjects?.push({object:packet.object,material:packet.material,native:true,views:packet.nodeViews,
            tested:packet.occlusionTest===true,bundle:!!packet.nodeBundle});
          draws.push({mesh:binding.mesh,first:packet.first,count:packet.count,instanceCount:packet.instanceCount,
            firstInstance:packet.firstInstance??0,nodeUniforms:packet.nodeUniforms,nodeResources:packet.nodeResources,
            nodeIndirect:packet.nodeIndirect,frontFaceCW:packet.frontFaceCW,nodeRangeCaptured:true,source:item,
            ...(fogEnabled?{receiveFog:false}:{}),...(shadowEnabled?{receiveShadow:false}:{}),...(environmentEnabled?{receiveEnvironment:false}:{})});
          copiesAtDraw(packet.nodeFramebufferAfterCopies);
          continue;
        }
        if(item.program){
          const gpu=item.bindings[0].programGeometry;
          if(!updated.has(gpu)){gpu.update({maxAdditionalBytes:Math.max(0,maxGeometryBytes-geometryBytes())});updated.add(gpu);}
          const shape=programSupport.geometrySnapshot(gpu,device);
          if(item.bindings.some(e=>e.signature!=='program:'+shape.signature))
            fail('PREPARE','Program geometry layout changed; call prepare() before drawing it');
          const object=item.object;
          // renderObject: onBeforeRender, matrices, draw (uniforms packed now), onAfterRender.
          const hasBeforeRender=object.onBeforeRender!==three.Object3D.prototype.onBeforeRender;
          const hasAfterRender=object.onAfterRender!==three.Object3D.prototype.onAfterRender;
          // CubeUV materials take the program path even for a rigid glTF.
          // Use the uploaded positions only for unmodified built-in draws.
          if(studioFootprint && !item.shadowPass && opaque.length<=128)
            item.studioShape=!hasBeforeRender && !hasAfterRender &&
              item.material.onBeforeCompile===three.Material.prototype.onBeforeCompile &&
              item.material.onBeforeRender===three.Material.prototype.onBeforeRender ? shape : null;
          if(hasBeforeRender&&!object.isBatchedMesh&&pendingTargetRead&&draws.length>boundary.first&&publicRenderer?._programDrawContext)
            publicRenderer._programDrawContext.flush();
          if(hasBeforeRender){
            instanceHistory?.observeRender?.(primitives,previousPrimitives);
            drawCallbacksRan=true;object.onBeforeRender(shadowRenderer(),root,drawCamera,object.geometry,item.material,item.group);
          }
          object.modelViewMatrix.multiplyMatrices(drawCamera.matrixWorldInverse,object.matrixWorld);
          object.normalMatrix.getNormalMatrix(object.modelViewMatrix);
          // renderBufferDirect: material.onBeforeRender(renderer, scene, camera, geometry, object, group).
          if(item.material.onBeforeRender!==three.Material.prototype.onBeforeRender){
            if(!object.isBatchedMesh&&pendingTargetRead&&draws.length>boundary.first&&publicRenderer?._programDrawContext)
              publicRenderer._programDrawContext.flush();
            instanceHistory?.observeRender?.(primitives,previousPrimitives);
            drawCallbacksRan=true;item.material.onBeforeRender(shadowRenderer(),root,drawCamera,object.geometry,object,item.group);
          }
          const span=programGroupRange(item.group,item.wire),start=span?.start??0,count=span?.count??0xffffffff;
          const drawShape=drawCallbacksRan&&!object.isBatchedMesh?programDrawShape(item,shape):shape;
          const frontFaceCW=(object.isMesh===true&&object.matrixWorld.determinant()<0)!==(renderOptions.glRows===true);
          const g=object.geometry;
          const instanceCount=object.isInstancedMesh?integer(object.count,0,0xffffffff,'instance count'):g.isInstancedBufferGeometry?Math.min(g.instanceCount,0xffffffff):1;
          // Only the stock rigid ShaderLib transform is bounded by the
          // accepted position and instanceMatrix streams.
          if(instanceCount>512 && object.isInstancedMesh && renderOptions.visualQuality?.forwardStudio &&
             !programArray && !arrayViews && !hasBeforeRender && !hasAfterRender && !drawCallbacksRan &&
             !object.isBatchedMesh && !hasThreeDeformation(object) && !object.morphTexture &&
             !programDepthMode() && !occlusion && three.MeshStandardMaterial &&
             Object.getPrototypeOf(item.material)===three.MeshStandardMaterial.prototype &&
             !item.material.displacementMap && !item.material.wireframe &&
             item.material.onBeforeCompile===three.Material.prototype.onBeforeCompile &&
             item.material.onBeforeRender===three.Material.prototype.onBeforeRender &&
             item.material.defines && Object.keys(item.material.defines).every(k=>k==='STANDARD') &&
             trimAllowed(object))item.trimProgramInstances=true;
          // BatchedMesh: onBeforeRender just rewrote the indirect ids; upload them
          // (setProgram binds textures after the callback), then r186's
          // no-multi-draw loop: _gl_DrawID = i, render(starts[i] / bytes, counts[i]).
          if(object.isBatchedMesh){
            const snapshot=captureBatchHistory(object,batchHistory);
            if(object._multiDrawCount>0)batchHistory.updates.set(draws.length,snapshot);
          }
          const multi=object.isBatchedMesh?Array.from({length:object._multiDrawCount},(_,k)=>{
            const index=item.geometry.index,bpe=index?index.array.BYTES_PER_ELEMENT:1;
            return {id:k,first:object._multiDrawStarts[k]/bpe,count:object._multiDrawCounts[k]};
          }):null;
          for(let i=0;i<item.bindings.length;i++){
            const d=item.desc[i],reflection=d.program.program.reflection;
            if(programShadowMode&&shadowStagingMode==='none'&&programSupport.needsLights(item.material))
              shadowVariant(item.material,d.compileOptions.shadows,programSupport.lightsLayout,true);
            if(programArray&&item.bindings.length===2){item.material.side=d.programSide;item.material.needsUpdate=true;}
            const material=d.compileOptions.materialValues??item.material;
            const mesh=passMesh(item.bindings[i],d,material);
            const clip=programSupport.clippingState(programClippingControls(),material,drawCamera);
            // Built-in uniforms are copies. A before hook may just have
            // repainted the material, or an earlier after hook restored it.
            // ShaderMaterial already supplies its own live uniform values.
            const refreshPaint=drawCallbacksRan&&!item.material.isShaderMaterial;
            const paint=refreshPaint&&(!multi||multi.length)?programSupport.refresh(item.material,d.refreshOptions):null;
            for(const sub of multi??[null]){
              const bytes=new Uint8Array(reflection.uniformBufferSize);
              const values={...(programSupport.bindsClippingPlanes(item.material)?{clippingPlanes:clip.planes}:{}),...(sub?{_gl_DrawID:sub.id}:{})};
              if(d.program.vertexAo)values.f3dAoStrength=useDracoOcclusion(item.geometry,object)?1:0;
              if(surfaceLight?.patches && item.material.isMeshStandardMaterial &&
                 item.material.onBeforeCompile===three.Material.prototype.onBeforeCompile)
                values.f3dRadiantPanels=surfaceLight.patches;
              const targetSize=view?.viewport&&programTargetSize?[...programTargetSize.slice(0,2),...view.viewport.slice(2,4)]:programTargetSize;
              const uniforms=paint??(programArray?programSupport.refresh(item.material,d.refreshOptions):programSupport.uniformsFor(item.material));
              const current=programSupport.pack(reflection,uniforms,object,drawCamera,bytes,{targetSize,material:item.material,textureBindings:d.options.textures,values});
              if(current.some((t,k)=>(t??null)!==d.programTextures[k]))fail('PREPARE','Program texture uniforms changed; call prepare()');
              for(let k=0;k<current.length;k++){
                const t=current[k];
                if(!t)continue;
                const generated=pmremOwner?.binding(t)??programShadowOwner?.binding(t)??programSupport?.shadowBinding?.(t)??transmissionOwner?.binding(t);
                if(generated)continue;
                if(textures.has(t)){
                  pendingTargetRead=true;
                  // A draw callback (e.g. Reflector.onBeforeRender) may have just
                  // rendered into this target; refresh its sampled orientation copy
                  // before this draw submits so it reads the current frame.
                  if(drawCallbacksRan){
                    const refreshed=textures.get(t);
                    const bound=d.options.textures[k];
                    if(refreshed&&bound&&(refreshed.view&&bound.view&&refreshed.view!==bound.view||
                        refreshed.sampler&&bound.sampler&&refreshed.sampler!==bound.sampler))
                      fail('PREPARE','Render target binding changed during draw callback; call prepare()');
                  }
                }else if(retainedTextures.has(t)){
                  frameTextures?.add(t);
                }
              }
              // Programs evaluate fog/lighting in their own source; never core receivers.
              if(programArray)drawObjects.push({object,material:item.material,view});
              countSource(d.options.topology,drawShape,sub?sub.first:start,sub?sub.count:count,instanceCount,!!sub,copies);
              draws.push({mesh,first:sub?sub.first:start,count:sub?sub.count:count,programUniforms:bytes,frontFaceCW,instanceCount,source:item,
                ...(sub?{programRangeCaptured:true}:{programDrawRange:drawShape.drawRange}),
                ...(sub&&span?{programRangeGroup:span}:{}),
                ...(fogEnabled?{receiveFog:false}:{}),...(shadowEnabled?{receiveShadow:false}:{}),...(environmentEnabled?{receiveEnvironment:false}:{})});
            }
            if(programArray&&item.material.isShaderMaterial&&item.material.uniformsNeedUpdate===true)item.material.uniformsNeedUpdate=false;
          }
          if(programArray&&item.bindings.length===2)item.material.side=three.DoubleSide;
          boundary.last=null;
          if(hasAfterRender){
            if(!object.isBatchedMesh&&pendingTargetRead&&draws.length>boundary.first&&publicRenderer?._programDrawContext)
              publicRenderer._programDrawContext.flush();
            drawCallbacksRan=true;
            instanceHistory?.observeRender?.(primitives,previousPrimitives);
            object.onAfterRender(shadowRenderer(),root,drawCamera,object.geometry,item.material,item.group);
          }
          continue;
        }
        if(publicRenderer)recordThreePassMaterial(publicRenderer,item.material);
        const deformation=item.rigid?null:item.bindings[0].deformation;
        let shape;
        if(deformation){
          deformation.check();
          const skeleton=sourceAttributeCallbacks&&item.object.isSkinnedMesh&&item.object.skeleton;
          if(skeleton&&skeleton.boneTexture===null)skeleton.computeBoneTexture();
          if(!activeDeformations.has(deformation))activeDeformations.set(deformation,
            skeleton?textureBindings.bonePalette(skeleton,textureState):null);
          shape={signature:deformation.signature,indexBuffer:deformation.surface.indices,
            indexCount:deformation.indexCount,vertexCount:deformation.vertexCount};
        }else{
          const gpu=geometries.get(item.geometry);
          if(!updated.has(gpu)){gpu.update({maxAdditionalBytes:Math.max(0,maxGeometryBytes-geometryBytes())});updated.add(gpu);}
          shape=bufferGeometrySnapshot(gpu,device);
          if(options.hizCuller&&!item.shadowPass)item.hizShape=shape;
          if(item.rigid){
            if(item.rigid.signature!==surfaceSignature(shape,item.rigid.topology))
              fail('PREPARE','Geometry layout changed; call prepare() before drawing it');
            const object=item.object;
            object.modelViewMatrix.multiplyMatrices(drawCamera.matrixWorldInverse,object.matrixWorld);
            object.normalMatrix.getNormalMatrix(object.modelViewMatrix);
            shadowDraws.push({mesh:item.caster,worldMatrix:object.matrixWorld.elements,
              first:shape.drawRange.first,count:shape.drawRange.count,
              flipShadowSide:!!shadowFrame.receiverPlane&&item.rigid.solidDepth.front});
            continue;
          }
          if(studioFootprint&&!item.shadowPass&&(opaque.length<=64||item.desc[0].paving||item.desc[0].repeated))item.studioShape=shape;
        }
        const instanceSource=item.bindings[0].instanceSource;
        let sourceInstances=1;
        if(instanceSource){
          const native=instances.get(instanceSource);
          if(!updated.has(native)){native.update({maxAdditionalBytes:Math.max(0,maxInstanceBytes-instanceBytes())});updated.add(native);}
          const snapshot=instanceAttributesSnapshot(native,device);
          sourceInstances=snapshot.instanceCount;
          if(options.hizCuller&&!item.shadowPass)item.hizInstances=snapshot;
          if(item.desc[0].paving||item.desc[0].repeated||item.desc[0].backlit)item.studioInstance=snapshot;
          if(item.bindings.some(e=>e.instanceSignature!==snapshot.signature))
            fail('PREPARE','Instance layout changed; call prepare() before drawing it');
        }
        if(item.bindings.some(e=>e.signature!==surfaceSignature(shape,item.desc[0].options.topology)))fail('PREPARE','Geometry layout changed; call prepare() before drawing it');
        const extent=shape.indexBuffer?shape.indexCount:shape.vertexCount;
        const start=item.group?integer(item.group.start,0,Number.MAX_SAFE_INTEGER,'group start'):0;
        const length=item.group?.count??Infinity;
        if(length!==Infinity)integer(length,0,Number.MAX_SAFE_INTEGER,'group count');
        // Source counts use the signed intersection. A clamped shadow or
        // deformation command alone cannot distinguish disjoint ranges.
        let first=Math.min(start,extent),count=Math.min(length,extent-first),sourceCount=length;
        if(item.shadowPass&&shape.drawRange){
          // Static shadow lookup happens before the GPU renderer intersects
          // drawRange. Include the effective span even without a buffer write.
          const end=Math.min(first+count,shape.drawRange.first+shape.drawRange.count);
          first=Math.max(first,shape.drawRange.first);
          count=Math.max(0,end-first);
        }else if(deformation){
          // The immutable core deformer needs the explicit intersection.
          const range=item.geometry.drawRange;
          const rangeStart=integer(range?.start,0,Number.MAX_SAFE_INTEGER,'draw range start'),rangeCount=range.count;
          if(rangeCount!==Infinity)integer(rangeCount,0,Number.MAX_SAFE_INTEGER,'draw range count');
          first=Math.max(start,rangeStart);
          sourceCount=Math.min(start+length,rangeStart+rangeCount,extent)-first;
          first=Math.min(first,extent);
          count=Math.max(0,sourceCount);
        }
        // Array-camera nodes use private arrays of model-view/normal matrices;
        // they do not overwrite the object's public single-camera caches.
        if(!fixedGeometry(item.object)?.object&&(item.shadowPass||programArray||!arrayViews?.length)){
          item.object.modelViewMatrix.multiplyMatrices(drawCamera.matrixWorldInverse,item.object.matrixWorld);
          item.object.normalMatrix.getNormalMatrix(item.object.modelViewMatrix);
        }
        for(let i=0;i<item.bindings.length;i++){
          if(programArray&&item.bindings.length===2&&!item.shadowPass){item.material.side=i===0?three.BackSide:three.FrontSide;item.material.needsUpdate=true;}
          const values=item.desc[i].values,clipped=item.desc[i].clipped,worldMatrix=item.object.isSprite?
            threeSpriteWorldMatrix(three,fixedObject(item.object),materialState(item.material),drawCamera):fixedObject(item.object).matrixWorld.elements;
          // Later view callbacks may rewrite the public transform before these
          // immutable per-view draw spans reach GPU packing.
          const common={worldMatrix:programArray?worldMatrix.slice():worldMatrix,first,count};
          if(instanceSource && renderOptions.visualQuality?.forwardStudio && !deformation && !occlusion &&
              !item.object.isBatchedMesh && !item.object.isSkinnedMesh && !item.object.morphTargetInfluences?.length &&
              !materialState(item.material).displacementMap && !arrayViews && !programArray && trimAllowed(item.object)){
            common.trimInstances=true;
          }
          if(item.studioShape&&item.desc[i].paving)item.studioWorld=worldMatrix;
          if(item.desc[i].repeated)item.paneWorld=worldMatrix;
          if(motionFrame&&!item.shadowPass&&!item.object.isBatchedMesh){
            const object=item.object;
            let entry=motionFrame.get(object);
            if(!entry){
              const geometry=sourceGeometry(object),position=geometry.attributes?.position;
              const version=position?.data?.version??position?.version;
              const index=geometry.index,indexVersion=index?.version;
              const previous=presentedMotion?.get(object);
              const native=instanceSource?instanceAttributesSnapshot(instances.get(instanceSource),device):null;
              const deformer=item.bindings[i].deformation?.deformer;
              const source=native?.vertexBuffers[0]??deformer?.vertexBuffer;
              const instanced=Boolean(native),instanceCount=native?.instanceCount;
              const current=new three.Matrix4().multiplyMatrices(vp,{elements:worldMatrix}).elements;
              const changed=previous&&(previous.position!==position||previous.version!==version||
                previous.index!==index||previous.indexVersion!==indexVersion||previous.instanceCount!==instanceCount||
                previous.deformer!==deformer||Boolean(previous.source)!==Boolean(source)||source&&(!previous.saved||previous.saved.size!==source.size));
              entry={position,version,index,indexVersion,current,source,deformer,instanced,instanceCount,
                motionClip:changed?null:{current,previous:previous?.current??current,buffer:previous?.saved}};
              if(source&&(source.usage&4)&&source.size)streams.set(object,entry);
              motionFrame.set(object,entry);
            }
            if(entry.motionClip){common.motionClip=entry.motionClip;hasMotionDraws=true;}
          }
          const hk=item.desc[i].hashedAlphaKind??null;
          if(!item.shadowPass&&item.desc[i].coat)item.bindings[i].mesh.setClearcoat(item.desc[i].coat);
          // With receiver-plane bias we can store the entry surface.
          // Exit depths detach a curved caster from the ground at contact.
          if(item.shadowPass&&sourceMap)countSource(item.desc[i].options.topology,shape,start,sourceCount,sourceInstances);
          if(item.shadowPass)shadowDraws.push({mesh:casters.get(item.bindings[i]),...common,baseColor:values.baseColor,
            ...(shadowFrame.fitted&&shadowFrame.receiverPlane&&item.desc[i].options.side==='front'&&
                materialState(item.material).shadowSide==null?{flipShadowSide:true}:{}),
            ...(shadowOwner?.csm3Active||shadowSpotLayers?{casterKey:item.object,casterSubKey:`${i}:${first}:${count}`,worldSphere:worldBounds(item.object,shadowSpotLayers),neverPromote:Boolean(item.object.isSkinnedMesh||item.object.isInstancedMesh||item.object.morphTargetInfluences?.length||item.bindings[i].deformation)}:{}),
            ...(hk&&hashedAlphaEnabled&&options.taaEnabled!==false&&hashedAlphaTaaActive?{hashedAlpha:true}:{}),
            ...(textureTransforms&&shadowUsesAlpha(item.desc[i])?{mapTransforms:opacityFields(values.mapTransforms)}:{}),
            ...(clipped?{clippingPlanes:clipped.clipShadows?clipped.clippingPlanes:[],clipIntersection:clipped.clipIntersection}:{}),
            ...(values.uvTransform?{uvTransform:values.uvTransform}:{}),
            ...(values.alphaCutoff!==undefined?{alphaCutoff:values.alphaCutoff}:{})});
          else {
            let receiveShadow=shadowEnabled&&(frameStagingPlan?.synthesized?frameStagingPlan.receivers.has(item.object):item.object.receiveShadow);
            if(fixedWebGL&&programSupport.needsLights(item.material)){
              if(!shadowVariant(item.material,liveShadowMap,lightLayout,true))receiveShadow=false;
              else if(unboundPcf)common.count=0;
            }else if(unboundPcf&&programSupport.needsLights(item.material))common.count=0;
            const drawHashedFrame=hk&&temporalHashedNow?temporalHashFrame:null;
            const bimodalResetFallback=hk==='bimodal-blend'&&!temporalHashedNow;
            for(let instance=0,instances=item.object.isSprite?spriteCount(item.object):1;instance<instances;instance++){
              if(primitives)countSource(item.desc[i].options.topology,shape,start,sourceCount,sourceInstances,false,copies);
              if(drawHashedFrame!==null){if(hk==='mask')hashedAlphaMaskDraws++;else if(hk==='bimodal-blend')hashedAlphaBimodalDraws++;}
              drawObjects?.push({object:item.object,material:item.material,view});draws.push({mesh:item.bindings[i].mesh,...common,...values,source:item,
              ...(drawHashedFrame!==null?{hashedAlphaFrame:drawHashedFrame}:bimodalResetFallback?{alphaCutoff:0.5}:{}),
              ...(clipped?{clippingPlanes:clipped.clippingPlanes,clipIntersection:clipped.clipIntersection}:{}),
              ...(fogEnabled?{receiveFog:item.desc[i].receiveFog}:{}),
              ...(shadowEnabled?{receiveShadow}:{}),
              ...(environmentEnabled?{receiveEnvironment:item.desc[i].options.shading==='metallic-roughness'||(foldAmbientActive&&['lambert','phong','toon'].includes(item.desc[i].options.shading))}:{})});
            }
          }
        }
        if(programArray&&item.bindings.length===2&&!item.shadowPass)item.material.side=three.DoubleSide;
        boundary.last=null;
      }
      // The retained WebGL behavior updates public versions twice per double-
      // sided transparent item. Native ArrayCamera rendering selects its side
      // pipelines without incrementing those source material versions.
      for(const item of items)if(programRoute()&&!arrayViews&&!item.nodeProgram&&item.bindings.length===2){
        item.material.side=three.BackSide;item.material.needsUpdate=true;
        item.material.side=three.FrontSide;item.material.needsUpdate=true;
        item.material.side=three.DoubleSide;
      }
      // No background pass, copy or callback prefix may consume history
      // before the draw whose final attachment descriptor proves the clear.
      if(renderOptions.glRows&&phase==='all'&&!continueScene&&!boundary.started&&!drawCallbacksRan&&
          !backgroundFrame&&!arrayViews&&!framebufferCopies.length&&!batchHistory?.updates.size&&clearPolicy.loadOp==='clear')
        deferCanvasClear(options.framebuffer);
      const prepared=preparedFrame();
      // Snapshot daylight before encoding so the material and the camera
      // see the same sky, including on an asynchronous first presentation.
      // Orthographic views have no perspective sky projection. Keep their
      // Studio fill even on a neutral clear when fitting the sun.
      const allowSky=renderOptions.visualQuality?.daylightSky&&!camera.isOrthographicCamera;
      const plainStage=(studioFootprint||allowSky)&&phase==='all'&&!transparentItems.length&&!backgroundOwner&&!fogFrame&&!passOverride&&
        !clippingFrame?.planes.length&&!arrayViews&&clearPolicy.clearColor?.[3]===1&&
        clearPolicy.loadOp!=='load'&&clearPolicy.depthLoadOp!=='load';
      let studio=plainStage&&studioFootprint
        ? studioFootprint(opaque,camera,clearPolicy.clearColor,
            !lightSources.length&&!lighting.fixtures?.length&&(!environmentEnabled||
              (!environmentFrame&&opaque.every(item=>item.program&&item.material.isMeshStandardMaterial)))) : null;
      // The sun can light a subject against an authored neutral clear. Keep
      // the clear itself, and never synthesize a horizon in the contact pass.
      const clear=plainStage&&allowSky&&!studio&&!passNodeFrame?.background&&!sourceBackground()&&!scene.fog
        ? clearPolicy.clearColor:null;
      const sky=clear&&daylightBackdrop(camera,clear[0],clear[1],clear[2]);
      const neutral=clear&&shadowFrame?.fitted&&clear[0]===clear[1]&&clear[1]===clear[2];
      // For a field of repeated opaque meshes under image lighting the
      // environment supplies no directional light record. Align the sky
      // with the existing Studio softbox. Never add a light to the graph.
      const field=sky&&!lightSources.length&&!lighting.fixtures?.length&&sourceEnvironment()?.isTexture&&
        programScene().environmentIntensity>0&&opaque.length===1&&opaque[0].object.isInstancedMesh&&
        opaque[0].object.count>=64&&opaque[0].material.isMeshStandardMaterial;
      const daylight=sky||neutral?daylightProjection(opaque,camera,clear,lighting.lights,three,sky,
        field?programScene().environmentIntensity:0):null;
      const sun=allowSky&&!studio&&!daylight&&!lightSources.length&&phase==='all'&&!passOverride&&
        !fogFrame&&!arrayViews&&!clippingFrame?.planes.length&&!shadowFrame&&!drawCallbacksRan&&
        clearPolicy.loadOp!=='load'&&clearPolicy.depthLoadOp!=='load'&&sourceEnvironment()?.isTexture
        ? skySun(opaque,draws,camera,three,passMaterialFrame?.instanceFrame?.objects,solarCache) : null;
      const cloudShade=sun?solarCache.opacity:daylight&&sky?solarOcclusion(solarCache,daylight):0;
      if(sun&&studioFootprint)studio=skyGround(opaque,camera,sun,studioFootprint);
      const bulb=programPoint && !studio && !daylight && !sun && phase==='all' && !passOverride &&
        !arrayViews && !drawCallbacksRan && lightSources.filter(light=>light.isPointLight).length===1
        ? lampProjection(programPoint,opaque,camera,three) : null;
      const catcher=allowSky && !studio && !daylight && !sun && !bulb && phase==='all' && !passOverride &&
        shadowFrame && !arrayViews && !drawCallbacksRan && !transparentItems.length && !transmissive.length &&
        !clippingFrame?.planes.length ? catcherProjection(opaque,camera,three) : null;
      if(daylight && !environmentFrame){
        if(shadowFrame?.fitted)lighting.daylight=daylight[11];
        let panes,emitters;
        for(const item of opaque){
          if(item.nodeProgram||item.object.instanceColor||item.bindings[0].deformation)continue;
          const desc=item.desc[0];
          if(desc.exterior){
            item.daylight=daylight;
            item.cloudShade=cloudShade;
          }
          if(item.studioInstance?.instanceCount>=3 && !item.group){
            if(desc.repeated){
              item.windowRows=windowRows(item);
              if(item.windowRows?.shopRow!=null)(panes??=new Map()).set(item.geometry,item.windowRows);
            }
            if(desc.backlit)(emitters??=[]).push(item);
          }
        }
        // A light batch can contain street lamps and illuminated windows.
        // Only accept panes sharing a dark batch's geometry and height.
        if(panes && emitters)for(const item of emitters){
          const rows=panes.get(item.geometry);
          if(!rows)continue;
          item.paneHeight=rows.height;
          item.cloudShade=cloudShade;
          item.daylight=daylight;
        }
      }
      // WebGPUBackend records the same source callbacks once, then executes
      // the captured draws in camera order on independent color/depth layers.
      // Select all views before the first clear so a short target cannot
      // partially publish a frame. Ordinary ArrayCamera viewports share one.
      const layers=arrayViews?.length&&arrayProfile.layerFrame
        ?arrayViews.map((_,index)=>({...prepared,...arrayProfile.layerFrame(index)})):null;
      const nativeArray=!programArray&&arrayViews?.length&&!occlusion&&!framebufferCopies.length;
      const batches=nativeArray&&!layers&&batchDisjointViews===true&&disjointNodeBatches(arrayViews,draws,arrayProfile.pixelRatio??1,three);
      const combineViews=nativeArray&&batchDisjointViews!==false&&!arrayViews.some(view=>view.background)&&
        (!prepared.operations||prepared.operations.canCombinePasses?.());
      const viewPass=combineViews&&!layers&&
        (draws[0]?.source?.nodeProgram
          ?nativeViewPass(draws,batches,meshOwner.nodeDrawCapacity,arrayProfile.pixelRatio??1,frame.viewport)
          :unlitViewPass(draws,arrayViews,sourceLayers));
      if(layers&&combineViews&&draws.length<=meshOwner.nodeDrawCapacity&&draws.every(directCameraViews)){
        // A camera index selects the layer even when earlier cameras are
        // masked out. Each layer clears and resolves exactly once, including
        // empty layers. Keep the source draw order within each layer.
        for(const output of layers)output.draws=[];
        for(const draw of draws)for(const view of draw.source.nodeViews)
          layers[view.index].draws.push({...draw,nodeUniforms:view.uniforms});
        logicalDraws=drawCalls=sourceDraws=backgroundPasses=backgroundColorPasses=0;
        for(const output of layers){
          renderer.render({...output,renderBundles:false,...(fogEnabled?{fog:null}:{})});backgroundSubmitted=true;live();
          logicalDraws+=renderer.drawCount;drawCalls+=renderer.drawCallCount;
          for(const draw of output.draws)if(draw.instanceCount!==0&&!draw.nodeIndirect?.skip)sourceDraws++;
          backgroundColorPasses+=renderer.colorPassCount??1;
        }
      }else if(viewPass){
        // A single pass clears, resolves and applies source stores just once.
        const {sourceCount,...pass}=viewPass;
        renderer.render({...prepared,...pass,...(fogEnabled?{fog:null}:{})});backgroundSubmitted=true;live();
        logicalDraws=renderer.drawCount;drawCalls=renderer.drawCallCount;
        sourceDraws=sourceCount??pass.draws.reduce((n,draw)=>n+(draw.instanceCount===0?0:1),0);
        backgroundPasses=0;backgroundColorPasses=renderer.colorPassCount??1;
      }else if(programArray){
        // Clear once, then submit each camera's span with immutable packed
        // uniforms. Empty arrays still clear, but never fall back to the parent.
        renderer.render({...prepared,draws:[]});backgroundSubmitted=true;live();
        const loaded={...prepared,loadOp:'load',depthLoadOp:'load',...(prepared.stencilLoadOp!==undefined?{stencilLoadOp:'load'}:{})};
        let activeViewport=frame.viewport??null,first=0,passes=renderer.colorPassCount??1,backgrounds=0;
        logicalDraws=0;drawCalls=0;
        for(const view of arrayViews){
          activeViewport=view.viewport??activeViewport;
          let end=first;while(drawObjects[end]?.view===view)end++;
          if(!activeViewport||activeViewport[2]!==0&&activeViewport[3]!==0){
            if(view.background){backgroundOwner.render(view.background,{colorView:prepared.colorView,depthSlice:prepared.depthSlice,loadOp:'load',
              viewport:activeViewport,scissor:frame.scissor??null,screenSize:arrayProfile.targetSize??null,timestamp:prepared.timestamp});backgrounds++;live();}
            const boundaries=[first,...[...batchHistory.updates.keys()].filter(index=>index>first&&index<end),end];
            for(let part=0;part<boundaries.length-1;part++){
              const start=boundaries[part],snapshot=batchHistory.updates.get(start);
              if(snapshot)restoreBatchHistory(snapshot);
              renderer.render({...loaded,viewport:activeViewport,viewProjection:view.viewProjection,
                lighting:{...view.lighting,lights:lighting.lights},draws:draws.slice(start,boundaries[part+1]),...(fogEnabled?{fog:view.fog}:{})});
              logicalDraws+=renderer.drawCount;drawCalls+=renderer.drawCallCount;passes+=renderer.colorPassCount??1;live();
            }
          }
          first=end;
        }
        // A final culled batch may still request texture uploads without any
        // draws. Keep shared residency at the last source-visible upload after
        // replaying the older versions consumed by preceding views.
        if(batchHistory.latest.size)restoreBatchHistory([...batchHistory.latest.values()]);
        sourceDraws=programSourceDraws;backgroundPasses=backgrounds;backgroundColorPasses=passes+backgrounds;
      }else if(arrayViews?.length||capturedViews){
        // Ordered view spans keep their uniforms immutable across overlapping
        // viewports and intervening copies. Preserve each attachment until
        // that layer's last span, even when the source discards its contents.
        const discardStores={},retainStores={};
        for(const key of ['storeOp','depthStoreOp','stencilStoreOp'])if(prepared[key]==='discard'){
          discardStores[key]='discard';retainStores[key]='store';
        }
        const discards=Object.keys(discardStores).length!==0;
        let passes=0,logical=0,calls=0,backgrounds=0;
        const emptyPass=output=>{
          renderer.render({...output,draws:[],...(occlusion?{occlusion:{session:occlusion,objects:[]}}:{})});
          backgroundSubmitted=true;passes+=renderer.colorPassCount??1;live();
        };
        for(let layer=0;layer<(layers?.length??1);layer++){
          const output=layers?layers[layer]:prepared,children=layers?[arrayViews[layer]]:arrayViews;
          emptyPass({...output,...retainStores});
          const loaded={...output,...retainStores,loadOp:'load',depthLoadOp:'load',...(output.stencilLoadOp!==undefined?{stencilLoadOp:'load'}:{})};
          let activeViewport=frame.viewport??null,geometrySubmitted=false,nextCopy=0;
          const priorBackgrounds=backgrounds;
          const submit=span=>{
            renderer.render({...loaded,...span});
            geometrySubmitted=true;logical+=renderer.drawCount;calls+=renderer.drawCallCount;passes+=renderer.colorPassCount??1;live();
          };
          for(const view of children)if(view.background){
            if(!layers)activeViewport=view.viewport??activeViewport;
            if(activeViewport&&(activeViewport[2]===0||activeViewport[3]===0))continue;
            backgroundOwner.render(view.background,{colorView:output.colorView,depthSlice:output.depthSlice,loadOp:'load',viewport:activeViewport,
              scissor:frame.scissor??null,screenSize:arrayProfile.targetSize??null,timestamp:output.timestamp});
            backgrounds++;live();
          }
          const copyAt=index=>{
            while(framebufferCopies[nextCopy]?.index===index){
              const source=typeof options.framebuffer==='function'?options.framebuffer():options.framebuffer;
              if(!source)fail('FRAME','Native framebuffer copies require the borrowed resolved color texture');
              const copies=framebufferCopies[nextCopy++].copies;
              const copy=markers=>{
                const encoder=device.createCommandEncoder({label:'f3d-native-framebuffer-copy'});
                for(const marker of markers)passNodeFrame.textureOwner.encodeFramebufferCopy(marker.lease,encoder,source,options.depthbuffer,layer);
                device.queue.submit([encoder.finish()]);live();
              };
              // A source copy ends its pass with the requested stores.
              if(discards)for(const marker of copies){emptyPass({...loaded,...discardStores});copy([marker]);}
              else copy(copies);
            }
          };
          if(batches){
            for(const batch of batches)if(batch.draws.length)submit({...batch,...(fogEnabled?{fog:null}:{})});
          }else for(let i=0;i<draws.length;){
            copyAt(i);
            const {object,material,native,views:nativeViews}=drawObjects[i];
            const repetitions=object.isSprite&&!native?spriteCount(object):1;
            const views=native?(nativeViews??[{viewport:null,uniforms:draws[i].nodeUniforms}]):children;
            for(const view of views){
              if(native?layers&&view.index!==layer:!sourceLayers(object,view.camera))continue;
              // The source per-layer bundle inherits the target's pass viewport.
              if(!layers&&view.viewport)activeViewport=native?[...view.viewport.map(n=>Math.floor(n*(arrayProfile.pixelRatio??1))),
                frame.viewport?.[4]??0,frame.viewport?.[5]??1]:view.viewport;
              if(activeViewport&&(activeViewport[2]===0||activeViewport[3]===0))continue;
              // NodeBuilder selects perspective attenuation from the ArrayCamera;
              // the per-view matrix uniform comes from the current child.
              const draw=native?{...draws[i],nodeUniforms:view.uniforms}:object.isSprite?{...draws[i],worldMatrix:threeSpriteWorldMatrix(three,fixedObject(object),materialState(material),view.camera,
                {perspective:camera.isPerspectiveCamera===true})}:draws[i];
              for(let instance=0;instance<repetitions;instance++)submit({
                viewport:activeViewport,viewProjection:native?output.viewProjection:view.viewProjection,
                lighting:native?lighting:{...view.lighting,lights:lighting.lights},draws:[draw],
                ...(occlusion?{occlusion:{session:occlusion,objects:[drawObjects[i]]}}:{}),...(fogEnabled?{fog:native?null:view.fog}:{})});
            }
            i+=repetitions;
          }
          copyAt(draws.length);
          // A background-only layer needs a resolve after its last write.
          if(discards||backgrounds>priorBackgrounds&&!geometrySubmitted&&output.resolveTarget)emptyPass({...loaded,...discardStores});
        }
        logicalDraws=logical;drawCalls=calls;sourceDraws=items.reduce((n,item)=>n+(item.nodeProgram?
          item.instanceCount===0||item.nodeIndirect?.skip?0:item.nodeViews?.length??1:arrayViews.filter(v=>sourceLayers(item.object,v.camera)).length),0);
        backgroundPasses=backgrounds;backgroundColorPasses=passes+backgrounds;
      }else{
      if(drawCallbacksRan&&!boundary.started)updateOwnedFrameTextures();
      if(backgroundFrame&&!backgroundSubmitted){
        if(sourceBackground()!==backgroundOwner.source)fail('PREPARE','Source background changed during frame preparation');
        backgroundOwner.render(backgroundFrame,{colorView:prepared.colorView,depthSlice:prepared.depthSlice,loadOp:prepared.loadOp,clearColor:prepared.clearColor,timestamp:prepared.timestamp});
        backgroundSubmitted=true;live();
        // Only color loads the prefix. The first geometry pass still honors the
        // original depth clear/load policy and clears MRT attachments 1..N.
        if(Array.isArray(prepared.colorViews)&&prepared.colorViews.length>1){
          const restOp=prepared.loadOp??'clear';
          prepared.loadOps=['load',...prepared.colorViews.slice(1).map(()=>restOp)];
        }else prepared.loadOp='load';
      }
      let passes=0;
      if(boundary.started){
        if(options.hizCuller&&phase!=='transparent')options.hizCuller.resetHistory?.();
        publicRenderer._programDrawContext.flush();
        logicalDraws=boundary.logical;drawCalls=boundary.calls;passes=boundary.passes;
      }else if(framebufferCopies.length){
        if(options.hizCuller&&phase!=='transparent')options.hizCuller.resetHistory?.();
        // Source ViewportTextureNode updates execute during synchronous capture,
        // but their reads belong here: after the preceding color draws. Every
        // span submits before its copy, and copy plus mip generation share one
        // encoder. Later spans load all attachments and restore viewport/scissor.
        const source=typeof options.framebuffer==='function'?options.framebuffer():options.framebuffer;
        if(!source)fail('FRAME','Native framebuffer copies require the borrowed resolved color texture');
        let first=0,loaded=false;
        logicalDraws=0;drawCalls=0;
        const span=end=>{
          renderer.render({...prepared,draws:draws.slice(first,end),
            ...(occlusion?{occlusion:{session:occlusion,objects:drawObjects.slice(first,end)}}:{}),...(loaded?{loadOp:'load',depthLoadOp:'load',
            ...(prepared.stencilLoadOp!==undefined?{stencilLoadOp:'load'}:{})}:{})});
          backgroundSubmitted=true;loaded=true;first=end;
          logicalDraws+=renderer.drawCount;drawCalls+=renderer.drawCallCount;passes+=renderer.colorPassCount??1;live();
        };
        for(const boundary of framebufferCopies){
          if(!loaded||boundary.index!==first)span(boundary.index);
          const encoder=device.createCommandEncoder({label:'f3d-native-framebuffer-copy'});
          for(const marker of boundary.copies)passNodeFrame.textureOwner.encodeFramebufferCopy(marker.lease,encoder,source,options.depthbuffer);
          device.queue.submit([encoder.finish()]);live();
        }
        span(draws.length);
      }else if(batchHistory?.updates.size){
        if(options.hizCuller&&phase!=='transparent')options.hizCuller.resetHistory?.();
        const result=submitProgramSpans(prepared,0,draws.length);
        logicalDraws=result.logical;drawCalls=result.calls;passes=result.passes;
      }else{
        // A split frame submits its opaque composite before reusing uniforms
        // for transparency. Only continue a single uninterrupted draw span.
        const forward=phase==='all'&&renderOptions.visualQuality?.forwardStudio;
        const join=continueScene&&(forward||phase!=='all'&&renderOptions.mrtGbuffer)&&
          !drawCallbacksRan&&!occlusion&&!batchHistory?.latest.size&&
          !items.some(item=>item.nodeProgram||!forward&&item.program);
        // F3D-VQ2.28: Optional 2-phase GPU frustum + conservative Hi-Z occlusion culling
        let hizCull=null;
        if(options.hizCuller&&!options.hizCuller.disposed&&phase!=='transparent'&&
            options.depthbuffer&&options.depthbuffer.sampleCount===1&&
            ((options.depthbuffer.usage??0)&4)===4&&!drawCallbacksRan&&!occlusion&&
            !batchHistory?.latest.size&&draws.length>=2&&camera.matrixWorldInverse?.elements&&
            (!autoHiZ||!preferDirectDraws(draws,options.depthbuffer))){
          const objectBounds=new Array(draws.length).fill(null);
          let eligibleCount=0;
          const tmpM=new three.Matrix4(),instM=new three.Matrix4(),worldM=new three.Matrix4();
          for(let ci=0;ci<draws.length;ci++){
            const d=draws[ci],obj=drawObjects?.[ci]?.object,dMat=drawObjects?.[ci]?.material;
            if(!obj||obj.frustumCulled===false||obj.isSkinnedMesh||obj.isBatchedMesh||obj.isSprite||
                obj.isLine||obj.isPoints||obj.morphTargetInfluences?.length>0||
                (dMat?.displacementMap&&((dMat.displacementScale??1)!==0||(dMat.displacementBias??0)!==0))||
                d.source?.program||d.source?.nodeProgram||d.source?.bindings?.some(b=>b?.deformation))continue;
            // Public boxes, positions and matrices may all describe a different
            // upload. Only the snapshots used by this draw can justify rejection.
            const inst=d.source?.hizInstances,cnt=inst?.instanceCount;
            if((obj.isInstancedMesh&&!inst)||(inst&&(!cnt||cnt>512)))continue;
            const local=hizLocalBox(d.source?.hizShape);
            if(!local)continue;
            const {x,y,z,dx,dy,dz}=local;
            let wMinX=Infinity,wMinY=Infinity,wMinZ=Infinity,wMaxX=-Infinity,wMaxY=-Infinity,wMaxZ=-Infinity;
            const expandMat=e=>{
              if(e[3]!==0||e[7]!==0||e[11]!==0||e[15]!==1)return false;
              const cx=e[0]*x+e[4]*y+e[8]*z+e[12],ex=Math.abs(e[0])*dx+Math.abs(e[4])*dy+Math.abs(e[8])*dz;
              const cy=e[1]*x+e[5]*y+e[9]*z+e[13],ey=Math.abs(e[1])*dx+Math.abs(e[5])*dy+Math.abs(e[9])*dz;
              const cz=e[2]*x+e[6]*y+e[10]*z+e[14],ez=Math.abs(e[2])*dx+Math.abs(e[6])*dy+Math.abs(e[10])*dz;
              wMinX=Math.min(wMinX,cx-ex);wMaxX=Math.max(wMaxX,cx+ex);
              wMinY=Math.min(wMinY,cy-ey);wMaxY=Math.max(wMaxY,cy+ey);
              wMinZ=Math.min(wMinZ,cz-ez);wMaxZ=Math.max(wMaxZ,cz+ez);
              return true;
            };
            if(inst){
              if(!hizMatrices||hizMatrices.length<cnt*16)hizMatrices=new Float32Array(cnt*16);
              if(!inst.copyPrimaryFloats?.(hizMatrices.subarray(0,cnt*16)))continue;
              worldM.fromArray(d.worldMatrix);
              let ii=0;
              for(;ii<cnt;ii++){
                instM.fromArray(hizMatrices,ii*16);
                if(!expandMat(tmpM.multiplyMatrices(worldM,instM).elements))break;
              }
              if(ii!==cnt)continue;
            }else if(!expandMat(d.worldMatrix))continue;
            if(!Number.isFinite(wMinX+wMaxX+wMinY+wMaxY+wMinZ+wMaxZ))continue;
            const cx=0.5*(wMinX+wMaxX),cy=0.5*(wMinY+wMaxY),cz=0.5*(wMinZ+wMaxZ);
            const ex=Math.max(0.5*(wMaxX-wMinX),1e-4)+0.01;
            const ey=Math.max(0.5*(wMaxY-wMinY),1e-4)+0.01;
            const ez=Math.max(0.5*(wMaxZ-wMinZ),1e-4)+0.01;
            objectBounds[ci]={boundSphere:[cx,cy,cz,Math.hypot(ex,ey,ez)],aabbHalfExtents:[ex,ey,ez]};
            eligibleCount++;
          }
          if(eligibleCount>=2){
            const vpArr=prepared.viewport;
            const scArr=prepared.scissor;
            const dw=(Array.isArray(vpArr)||ArrayBuffer.isView(vpArr))&&vpArr[2]>0?Math.floor(vpArr[2]):options.depthbuffer.width;
            const dh=(Array.isArray(vpArr)||ArrayBuffer.isView(vpArr))&&vpArr[3]>0?Math.floor(vpArr[3]):options.depthbuffer.height;
            const vpOriginOk=!vpArr||(vpArr[0]===0&&vpArr[1]===0&&(vpArr[4]??0)===0&&(vpArr[5]??1)===1);
            const scCoversOk=!scArr||(scArr[0]===0&&scArr[1]===0&&scArr[2]>=dw&&scArr[3]>=dh);
            if(vpOriginOk&&scCoversOk){
              const revZ=Boolean(camera.reversedDepth||(internalReversedZ&&!camera.isArrayCamera&&!passNodeFrame?.draws?.length));
              const mwi=camera.matrixWorldInverse.elements;
              hizCull={
                culler:options.hizCuller,
                depthTexture:options.depthbuffer,
                depthWidth:dw,
                depthHeight:dh,
                texWidth:options.depthbuffer.width,
                texHeight:options.depthbuffer.height,
                curViewProj:clip.elements,
                curViewZRow:[-mwi[2],-mwi[6],-mwi[10],-mwi[14]],
                near:Number.isFinite(camera.near)?camera.near:0.1,
                far:Number.isFinite(camera.far)?camera.far:1000.0,
                reversedZ:revZ,
                orthographic:camera.isOrthographicCamera===true,
                logarithmicDepthBuffer:Boolean(options.hizCullLogDepth),
                logarithmicDepthMode:options.hizCullLogDepthMode??'webgpu',
                objectBounds,
              };
            }else{
              options.hizCuller.resetHistory?.();
            }
          }else{
            options.hizCuller.resetHistory?.();
          }
        }else if(options.hizCuller&&phase!=='transparent'){
          options.hizCuller.resetHistory?.();
        }
        renderer.render(hizCull?{...prepared,hizCull}:prepared,join?continueScene:undefined);
        live();logicalDraws=renderer.drawCount;drawCalls=renderer.drawCallCount;passes=renderer.colorPassCount??1;
      }
      sourceDraws=boundary.direct+items.reduce((count,item)=>count+Number(!item.nodeProgram||item.instanceCount!==0&&!item.nodeIndirect?.skip),0);
      backgroundPasses=backgroundFrame?1:0;
      if(backgroundEnabled)backgroundColorPasses=passes+backgroundPasses;
      }
      if(!programArray&&batchHistory?.latest.size)restoreBatchHistory([...batchHistory.latest.values()]);
      sourcePrimitives=primitives&&Object.freeze(primitives);
      shadowStats=shadowFrame?Object.freeze({lightIndex,casters:shadowDraws.length,
        mapVersion:shadowOwner.version,updated:shadowFrame.update,
        ...(shadowFrame.spots?{spotLightIndices:Object.freeze(shadowFrame.spots.map(s=>s.lightIndex))}:{}),
        ...(shadowOwner.csm3Diagnostics?{csm3:shadowOwner.csm3Diagnostics}:{})}):null;
      if(phase!=='transparent'){
        if(hashedAlphaEnabled)lastHashedAlphaStats=Object.freeze({hashedAlphaMaskDraws,hashedAlphaBimodalDraws});
        const ambientRgb=[0,0,0],hemiLights=[];
        for(const l of lighting.lights){
          if(l.type==='ambient'){
            ambientRgb[0]+=l.color[0]*l.intensity;
            ambientRgb[1]+=l.color[1]*l.intensity;
            ambientRgb[2]+=l.color[2]*l.intensity;
          }else if(l.type==='hemisphere'){
            hemiLights.push({
              sky:[l.color[0]*l.intensity,l.color[1]*l.intensity,l.color[2]*l.intensity],
              ground:[l.groundColor[0]*l.intensity,l.groundColor[1]*l.intensity,l.groundColor[2]*l.intensity],
              direction:l.direction,
            });
          }
        }
        let synthesizedShadowProbe=null;
        if(frameStagingPlan?.synthesized&&frameStagingPlan.useCsm3&&frameStagingPlan.cameraInsideCasterBounds&&!interiorOcclusionGuardActive&&shadowOwner?.source){
          const s=shadowOwner.source;
          const se=s.matrixWorld?.elements,te=s.target?.matrixWorld?.elements;
          const lp=se?[se[12],se[13],se[14]]:[s.position.x,s.position.y,s.position.z];
          const lt=te?[te[12],te[13],te[14]]:[0,0,0];
          const dx=lp[0]-lt[0],dy=lp[1]-lt[1],dz=lp[2]-lt[2];
          const dLen=Math.hypot(dx,dy,dz)||1;
          synthesizedShadowProbe={
            active:true,
            alreadyTriggered:interiorOcclusionGuardActive,
            sunDirection:[dx/dLen,dy/dLen,dz/dLen],
            onMeasured:({triggered})=>{if(triggered&&!disposed)interiorOcclusionGuardActive=true;},
          };
        }
        // F3D-VQ2.23: Expose live VQ2.6 CSM3 cascade depth array + matrices (0 MB extra shadow map!)
        let csm3Shadow=null;
        if(renderOptions.mrtGbuffer&&shadowOwner?.csm3Active&&shadowFrame?.csm3&&shadowSubmitted&&shadowFrame.cascades?.length>=3){
          try{
            const sSnap=shadowOwner.sample(device);
            const c0=shadowFrame.cascades[0],c1=shadowFrame.cascades[1],c2=shadowFrame.cascades[2];
            if(sSnap?.view&&c0?.viewProjection&&c1?.viewProjection&&c2?.viewProjection){
              let csmSunCol=[1.0,0.95,0.88],csmSunDir=frameSunDirection??[0.35,0.42,-0.84],bestLum=-1;
              for(const l of lighting.lights){
                if(l.type==='directional'&&l.intensity>1e-4){
                  const col=[l.color[0]*l.intensity,l.color[1]*l.intensity,l.color[2]*l.intensity];
                  const lum=0.2126*col[0]+0.7152*col[1]+0.0722*col[2];
                  if(lum>bestLum){
                    bestLum=lum;csmSunCol=col;
                    const dx=-(l.direction?.[0]??0),dy=-(l.direction?.[1]??-1),dz=-(l.direction?.[2]??0);
                    const dl=Math.hypot(dx,dy,dz)||1;
                    csmSunDir=[dx/dl,dy/dl,dz/dl];
                  }
                }
              }
              csm3Shadow={
                view:sSnap.view,
                cascades:[c0.viewProjection,c1.viewProjection,c2.viewProjection],
                splits:[c0.far??16,c1.far??48,c2.far??120],
                bias:Math.max(Math.abs(shadowFrame.bias??0),0.0015),
                sunDirection:csmSunDir,
                sunColor:csmSunCol,
              };
            }
          }catch{csm3Shadow=null;}
        }
        // F3D-VQ2.17: Collect non-frustum-culled opaque meshes (so off-screen walls behind
        // the camera bounce warm light!) + live lights + CSM3 cascade-2 reuse (0 MB extra shadow map!)
        let probeGiScene=null;
        if(renderOptions.mrtGbuffer&&probeGiObjects.length>=2){
          const probeMeshes=[];
          let bMinX=Infinity,bMinY=Infinity,bMinZ=Infinity,bMaxX=-Infinity,bMaxY=-Infinity,bMaxZ=-Infinity;
          let sigAcc=probeGiObjects.length*31;
          const expandBox=(g,e)=>{
            if(g.boundingBox===null&&typeof g.computeBoundingBox==='function')g.computeBoundingBox();
            const bb=g.boundingBox;
            if(bb&&Number.isFinite(bb.min.x)&&Number.isFinite(bb.max.x)){
              const xs=[bb.min.x,bb.max.x],ys=[bb.min.y,bb.max.y],zs=[bb.min.z,bb.max.z];
              for(let xi=0;xi<2;xi++)for(let yi=0;yi<2;yi++)for(let zi=0;zi<2;zi++){
                const vx=xs[xi],vy=ys[yi],vz=zs[zi];
                const wx=e[0]*vx+e[4]*vy+e[8]*vz+e[12];
                const wy=e[1]*vx+e[5]*vy+e[9]*vz+e[13];
                const wz=e[2]*vx+e[6]*vy+e[10]*vz+e[14];
                if(wx<bMinX)bMinX=wx;if(wx>bMaxX)bMaxX=wx;
                if(wy<bMinY)bMinY=wy;if(wy>bMaxY)bMaxY=wy;
                if(wz<bMinZ)bMinZ=wz;if(wz>bMaxZ)bMaxZ=wz;
              }
            }
          };
          const readTexView=(tex)=>{
            if(!tex||!tex.isTexture||tex.isCubeTexture||tex.isData3DTexture||!textureOwner||textureOwner.disposed)return null;
            try{const b=textureOwner.binding(tex);return b?.view?{view:b.view,sampler:b.sampler}:null;}catch{return null;}
          };
          const tmpMat=new three.Matrix4(),instMat=new three.Matrix4();
          const hashMat4=(e)=>{
            let h=0;
            for(let k=0;k<15;k++){if((k&3)===3)continue;h=(Math.imul(h,31)+Math.round(e[k]*100))|0;}
            return h;
          };
          const emitMatDraw=(g,e,rawMat,worldSphere,first,count)=>{
            if(!rawMat||rawMat.visible===false)return;
            if(rawMat.transparent===true&&!(rawMat.alphaTest>0))return;
            const col=rawMat.color;
            const baseCol=col?[Math.max(0,col.r??1),Math.max(0,col.g??1),Math.max(0,col.b??1)]:[1,1,1];
            const isUnlitBasic=rawMat.isMeshBasicMaterial===true;
            const albedo=isUnlitBasic?[0,0,0]:baseCol;
            const metalness=isUnlitBasic?0:(typeof rawMat.metalness==='number'&&Number.isFinite(rawMat.metalness)?rawMat.metalness:0);
            const emCol=rawMat.emissive;
            const emInt=typeof rawMat.emissiveIntensity==='number'&&Number.isFinite(rawMat.emissiveIntensity)?rawMat.emissiveIntensity:1;
            const emissive=isUnlitBasic
              ? baseCol
              : (emCol?[Math.max(0,(emCol.r??0)*emInt),Math.max(0,(emCol.g??0)*emInt),Math.max(0,(emCol.b??0)*emInt)]:[0,0,0]);
            const doubleSided=rawMat.side===three.DoubleSide;
            const albBind=isUnlitBasic?null:readTexView(rawMat.map);
            const emBind=readTexView(isUnlitBasic?rawMat.map:rawMat.emissiveMap);
            const posAttr=g.attributes.position;
            const pVer=(posAttr.data?.version??posAttr.version??0)|0;
            probeMeshes.push({
              geometry:g,worldMatrix:e,albedo,metalness,emissive,doubleSided,worldSphere,
              ...(first!==undefined?{first,count}:{}),
              albedoView:albBind?.view??null,emissiveView:emBind?.view??null,sampler:albBind?.sampler??emBind?.sampler??null,
            });
            const mHash=(Math.imul(Math.round((albedo[0]*3+albedo[1]*5+albedo[2]*7)*100),31)+
              Math.round((emissive[0]*3+emissive[1]*5+emissive[2]*7+metalness*11)*100)+((rawMat.version|0)*13)+pVer)|0;
            sigAcc=(Math.imul(sigAcc,31)+hashMat4(e)+mHash)|0;
          };
          for(const obj of probeGiObjects){
            const g=sourceGeometry(obj);
            if(!g?.attributes?.position)continue;
            const isMulti=Array.isArray(obj.material)&&Array.isArray(g.groups)&&g.groups.length>0;
            const singleMat=Array.isArray(obj.material)?obj.material[0]:obj.material;
            if(!isMulti&&(!singleMat||singleMat.visible===false||(singleMat.transparent===true&&!(singleMat.alphaTest>0))))continue;
            const spRaw=worldBounds(obj);
            const worldSphere=spRaw?{center:[spRaw[0],spRaw[1],spRaw[2]],radius:spRaw[3]}:null;
            if(obj.isInstancedMesh&&obj.instanceMatrix?.array){
              const cnt=Math.min(obj.count|0,64);
              for(let ii=0;ii<cnt;ii++){
                instMat.fromArray(obj.instanceMatrix.array,ii*16);
                tmpMat.multiplyMatrices(obj.matrixWorld,instMat);
                const e=Float32Array.from(tmpMat.elements);
                expandBox(g,e);
                if(isMulti){
                  for(const grp of g.groups)emitMatDraw(g,e,obj.material[grp.materialIndex??0],null,grp.start,grp.count);
                }else emitMatDraw(g,e,singleMat,null);
              }
            }else{
              const e=obj.matrixWorld.elements;
              expandBox(g,e);
              if(isMulti){
                for(const grp of g.groups)emitMatDraw(g,e,obj.material[grp.materialIndex??0],worldSphere,grp.start,grp.count);
              }else emitMatDraw(g,e,singleMat,worldSphere);
            }
          }
          let sun=null;
          const punctualLights=[];
          for(const l of lighting.lights){
            if(l.type==='directional'&&l.intensity>1e-4){
              const dx=-(l.direction?.[0]??0),dy=-(l.direction?.[1]??-1),dz=-(l.direction?.[2]??0);
              const dl=Math.hypot(dx,dy,dz)||1;
              const col=[l.color[0]*l.intensity,l.color[1]*l.intensity,l.color[2]*l.intensity];
              const lum=0.2126*col[0]+0.7152*col[1]+0.0722*col[2];
              if(!sun||lum>sun.lum)sun={direction:[dx/dl,dy/dl,dz/dl],color:col,lum};
            }else if((l.type==='point'||l.type==='spot')&&l.intensity>1e-4&&punctualLights.length<4){
              // A bounded light that cannot reach any captured surface must
              // not displace a later local light from the four probe slots.
              const [x,y,z]=l.position;
              if(l.range>0&&Math.hypot(Math.max(0,bMinX-x,x-bMaxX),
                Math.max(0,bMinY-y,y-bMaxY),Math.max(0,bMinZ-z,z-bMaxZ))>=l.range)continue;
              punctualLights.push({
                position:l.position,
                color:[l.color[0]*l.intensity,l.color[1]*l.intensity,l.color[2]*l.intensity],
                distance:l.range??0,
                decay:l.decay??2,
              });
            }
          }
          let csm2=null;
          if(shadowOwner?.csm3Active&&shadowFrame?.csm3&&shadowSubmitted&&shadowFrame.cascades?.length>=3){
            try{
              const sSnap=shadowOwner.sample(device);
              const c2=shadowFrame.cascades[2];
              if(sSnap?.view&&c2?.viewProjection){
                csm2={
                  view:sSnap.view,
                  viewProjection:c2.viewProjection,
                  layer:2,
                  bias:Math.max(Math.abs(shadowFrame.bias??0),0.002),
                  normalBias:Math.max(shadowFrame.normalBias??0,0.03),
                };
              }
            }catch{csm2=null;}
          }
          const camE=camera.matrixWorld?.elements;
          const cameraPos=camE?[camE[12],camE[13],camE[14]]:[0,1.5,4];
          const bg=backgroundScene()?.background;
          const skyFallback=bg?.isColor?[Math.max(0,bg.r??0),Math.max(0,bg.g??0),Math.max(0,bg.b??0)]:[0.08,0.12,0.18];
          probeGiScene={
            cameraPos,
            sceneBounds:Number.isFinite(bMinX)?{min:[bMinX,bMinY,bMinZ],max:[bMaxX,bMaxY,bMaxZ]}:null,
            probeMeshes,
            sceneGeomSig:`${probeMeshes.length}:${sigAcc}`,
            sun:sun?{direction:sun.direction,color:sun.color}:null,
            punctualLights,
            csm2,
            skyFallback,
          };
        }
        const reflectionProbeAmbientRgb=lastFoldedAmbient?.foldedAmbientRgb
          ?[ambientRgb[0]+(lastFoldedAmbient.foldedAmbientRgb[0]??0),ambientRgb[1]+(lastFoldedAmbient.foldedAmbientRgb[1]??0),ambientRgb[2]+(lastFoldedAmbient.foldedAmbientRgb[2]??0)]
          :ambientRgb;
        const reflectionProbeHemiLights=hemiLights.length>0
          ?hemiLights
          :(lastFoldedAmbient&&(lastFoldedAmbient.foldedHemisphereSkyRgb?.some(v=>v>1e-5)||lastFoldedAmbient.foldedHemisphereGroundRgb?.some(v=>v>1e-5))
            ?[{sky:lastFoldedAmbient.foldedHemisphereSkyRgb,ground:lastFoldedAmbient.foldedHemisphereGroundRgb,direction:lastFoldedAmbient.foldedHemisphereDirection??[0,1,0]}]
            :hemiLights);
        if(phase==='opaque'&&transmissionPasses.length)
          opaqueTransmission={camera,sortState:options.sortState,materialFrame:options.materialFrame,backgroundState:options.backgroundState};
        lastRenderMetadata={
          ...(motionFrame?{hasMotionDraws,
            encodeMotion:streams.size?encoder=>encodeMotionStreams(encoder,streams):null,
            commitMotion(){
              for(const entry of streams.values())if(entry.deformer?.presentOutput)entry.saved=entry.deformer.presentOutput();
              for(const [object,buffer] of motionStreams)if(streams.get(object)?.saved!==buffer){
                buffer.destroy();motionStreams.delete(object);
              }
              presentedMotion=motionFrame;
            }}:{}),
          hasTransparentDraws:transparentItems.length>0,
          hasFixedMrtDraws:opaque.some(it=>!it.program&&!it.nodeProgram),
          hasNonGbufferDraws:opaque.some(it=>it.program||it.nodeProgram),
          hasArrayViews:Boolean(arrayViews?.length||programArray),
          environmentFrame,
          fogFrame,
          ambientRgb,
          hemiLights,
          reflectionProbeAmbientRgb,
          reflectionProbeHemiLights,
          sunDirection:frameSunDirection,
          contactSources,
          contactSlots:lighting.contactSlots,
          continuousLaw:frameContinuousLaw,
          panelLighting:surfaceLight?.panelLighting,
          contactWater:surfaceLight?.contactWater?.(camera),
          contactGround:studio?.plane??null,
          contactSky:sky?daylight:null,
          contactSun:sun,cloudShade,
          contactLamp:bulb,
          contactCatcher:catcher,
          studioShadow:studio?.shadow??null,
          synthesizedShadowProbe,
          csm3Shadow,
          probeGiScene,
          cameraMatrixWorld:camera.matrixWorld?.elements?Array.from(camera.matrixWorld.elements):null,
        };
      }
      // Notify only after hooks and the complete source draw finish. The
      // facade then reads live mip flags before the target owner filters them.
      if(drawCallbacksRan)options.onDrawCallbacks?.();
      return bridge;
    }catch(error){
      // A successful background prefix cannot be rolled back after color fails.
      // Do not expose a partially submitted owner as safe for accidental retry.
      if(backgroundSubmitted){terminal??=error;rejectStopped(terminal);}
      return failed(error);
    }finally{
      if(publicRenderer)publicRenderer._programDrawContext=previousDrawContext;
      finishGeometrySubmission?.();
      textureState.current=previousTextures;textureUses.inputs=null;
      busy=false;frameTextures=null;passNodeFrame=null;passBackgroundState=undefined;passMaterialFrame=null;passExcludedObjects=null;passBatchHistory=null;if(disposed||terminal)release();
    }
  }
  const bridge=Object.freeze({scene:root,prepare,render,assertNativePrepared,
    getShader(object,material){
      live();
      const geometry=executionGeometry(object.geometry),keys=new Set([object,geometry]);
      if(object.isInstancedMesh&&instanceHistory?.instanceKey)keys.add(instanceHistory.instanceKey(object));
      if(object.isMesh&&wireframeMaterial(material))keys.add(wireframeGeometry(geometry));
      // Program meshes carry the original object key; fixed meshes share their
      // source geometry/material key. The ordinary (front) side is last when
      // a transparent DoubleSide material compiled both source passes.
      const entry=entries.findLast(entry=>keys.has(entry.key)&&entry.material===material&&!entry.mesh.disposed);
      return entry?renderer.getShader(entry.mesh):null;
    },
    get disposed(){return disposed;},get failed(){return terminal!==null||resourceFailed();},
    get hasShadowMap(){
      return !!programSupport&&shadowStagingMode==='none'&&(!!programShadowOwner||shadowOwner?.version>0&&shadowOwner.matches());
    },
    get lastRenderMetadata(){return lastRenderMetadata;},
    get diagnostics(){return Object.freeze({prepareVersion,sourceDraws,sourcePrimitives,logicalDraws,
      surfaceLight:surfaceLight?.diagnostics??null,
      drawCalls,geometryCount:geometries.size,geometryBytes:geometryBytes(),
      instanceMeshCount:instances.size,instanceBytes:instanceBytes(),
      deformedMeshCount:deformations.size,deformationBytes:deformationBytes(),
      // The normal steady state owns one renderer record per binding.
      // Retired variants, pending preparation and disposal can break that correspondence.
      materialBindings:!preparing&&!retired.size&&meshOwner?.meshCount===entries.length
        ? entries.length : entries.filter(e=>!e.mesh.disposed).length,
      rendererBytes:renderer?.allocatedBytes??0,
      textures:textureOwner?.diagnostics??null,
      batchHistoryBytes,
      shadowBytes:(shadowOwner?.allocatedBytes??0)+(pendingShadow?.allocatedBytes??0),shadowStats,
      staging:lastStagingPlan?.provenance??null,
      hashedAlpha:lastHashedAlphaStats,
      environmentBytes:(environmentOwner?.allocatedBytes??0)+(pendingEnvironment?.allocatedBytes??0)+(autoIblOwner?.allocatedBytes??0)+(pendingAutoIbl?.allocatedBytes??0),
      autoIbl:borrowSky&&environmentOwner&&!hasUserEnvironment()?Object.freeze({
        autoIblSource:'scene.background',pmremSize:environmentOwner.plan.size,
        mipLevels:environmentOwner.plan.levels,pmremBackend:'fragment-ggx',
      }):autoIblOwner&&!environmentOwner&&!hasUserEnvironment()?Object.freeze({
        ...autoIblOwner.provenance,
        ...(lastFoldedAmbient?{
          foldFlatAmbient:true,
          foldedLightCount:lastFoldedAmbient.foldedLightCount,
          isZeroKeyScene:lastFoldedAmbient.isZeroKeyScene,
          foldedAmbientRgb:lastFoldedAmbient.foldedAmbientRgb,
          foldedHemisphereSkyRgb:lastFoldedAmbient.foldedHemisphereSkyRgb,
          foldedHemisphereGroundRgb:lastFoldedAmbient.foldedHemisphereGroundRgb,
          indirectAlbedoCap:lastFoldedAmbient.indirectAlbedoCap,
        }:{}),
        ...(lastContinuousLaw?{continuousLaw:lastContinuousLaw}:{}),
      }):null,
      continuousLaw:lastContinuousLaw,
      backgroundBytes:(backgroundOwner?.allocatedBytes??0)+(pendingBackground?.allocatedBytes??0),backgroundPasses,
      colorPasses:backgroundEnabled?backgroundColorPasses:shadowEnabled||environmentEnabled||fogEnabled?(renderer?.colorPassCount??0):null,
      bundles:renderer?.bundleDiagnostics??null});},
    async whenIdle(fence){live();try{let qDone;const qFence=fence?.device===device?fence:{device,get done(){return (qDone??=device.queue.onSubmittedWorkDone());}};await wait(Promise.all([renderer.whenIdle(qFence),programShadowOwner?.whenIdle(qFence),transmissionOwner?.whenIdle(qFence),textureOwner?.whenIdle(qFence),batchHistoryValidation,shadowOwner?.whenIdle(qFence),pendingShadow?.whenIdle(qFence),environmentOwner?.whenIdle(qFence),pendingEnvironment?.whenIdle(qFence),autoIblOwner?.whenIdle(qFence),pendingAutoIbl?.whenIdle(qFence),backgroundOwner?.whenIdle(qFence),pendingBackground?.whenIdle(qFence),...[...geometries.values(),...programGpus(),...instances.values(),...deformations.values(),...pendingDeformations].map(g=>g.whenIdle(qFence))]));live();return bridge;}catch(error){return failed(error);}},
    dispose(){if(busy&&!preparing)fail('REENTRANT','Cannot dispose during source submission');if(!disposed){disposed=true;rejectStopped(new ThreeSceneError('DISPOSED','Source scene bridge is disposed'));release();}},
  });
  try{
    // Source validation precedes even the renderer's uniform allocation.
    textureState.users=(textureState.users??0)+1;
    usingTextures=true;
    selectTextures(initialMaterialFrame);
    signal?.addEventListener('abort',onAbort,{once:true});if(signal?.aborted)onAbort();live();
    scanWithShadowRoute();
    const construction=createGpuAnimationRenderer(device,{...renderOptions,shadowPalette,textureTransforms,alphaMaps,alphaTextureComponent:programRoute()?'g':'r',clipping:clippingEnabled,...(backgroundEnabled?{format:renderOptions.format??'rgba8unorm',sampleCount:renderOptions.sampleCount??1}:{}),...(shadowEnabled?{shadows:true,...(shadowCsm3?{shadowMode:'csm3'}:shadowSpotLayers?{shadowMode:'spots'}:{})}:{}),...(environmentEnabled?{environment:true}:{}),...(fogEnabled?{fog:true}:{}),
      drawLightReceivers:shadowEnabled||environmentEnabled,indirectLights:true,threeLights:true,maxMeshes:2*maxBindings}).then(value=>{
      if(disposed||terminal){value.dispose();throw terminal??new ThreeSceneError('DISPOSED','Source scene is disposed');}
      prepareNodeDraws=value.prepareNodeDraws;
      meshOwner=value;
      renderer=value;
      if(!value.drawLightReceivers){
        if(shadowEnabled)renderer=shadowApi.withThreeShadowReceivers(renderer,renderOptions.maxDraws??1024);
        if(environmentEnabled)renderer=environmentApi.withThreeEnvironmentReceivers(renderer,renderOptions.maxDraws??1024);
      }
      if(fogEnabled)renderer=fogApi.withThreeFogReceivers(renderer,renderOptions.maxDraws??1024);
      return renderer;
    });
    await wait(construction);live();await prepare({...(initialOverride===undefined?{}:{overrideMaterial:initialOverride}),nodeFrame:initialNodeFrame,backgroundState:initialBackgroundState,materialFrame:initialMaterialFrame,excludedObjects:initialExcludedObjects});return bridge;
  }catch(error){textureState.current=textureUses.inputs=null;disposed=true;release();throw error;}
}
