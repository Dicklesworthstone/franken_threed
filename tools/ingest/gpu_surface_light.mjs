// World-space diffuse transport for the forward path. The geometry cache uses
// rectangular charts, with a coarse volume for objects without a chart. All
// lighting is linear. Only the fragment pass evaluates view-dependent gloss.
const LIMIT = 32, LIT_LIMIT = 48, RAYS = 8;
const MAX_TEXELS=65536, NX=12, NY=8, NZ=12, SLICE=NX*NY, PROBES=SLICE*NZ;
const MAP_WORDS=128*128+16*16, MAP_BYTES=4*MAP_WORDS;
const EMISSION_WORDS=8+16*4; // independent UV rows and sixteen linear patch averages
const PATCHES=12;
const SUN_GRID=256, SUN_BYTES=SUN_GRID*SUN_GRID*8;
const SKY_BASE=512, SKY_DETAIL=2048, SKY_ROUGH=128;
const skySize=w=>(w*w+SKY_ROUGH*SKY_ROUGH)/2;
const WATER_GRID=192, ATLAS=512, PROP_VERTICES=240000;
const VIEW_WORDS=4+16; // eye and reflection view-projection
const MIRROR_SCALE=0.92; // leave space around the frustum for wave displacement
const STRIP=2*(WATER_GRID+1)+2;
const WAVE_POINTS=(WATER_GRID+1)**2, WAVE_BYTES=WAVE_POINTS*24;
const WAKES=4, RIM_BINS=32, SKIN_DRY=5, PORE_DRY=18;
const BOX_LIMIT=8;
const CONTACT=1536;
const common = /* wgsl */ `
struct Panel {
  center: vec4f, // w = face count, negative on the first face of a bounded group
  u: vec4f, v: vec4f, // unit tangent, half extent
  n: vec4f, // w = surface detail, packed tile grid (>=2), or negative pool depth
  color: vec4f, // w = transmission
  emission: vec4f, // w = basic (1), metal fitting (-1), emissive rectangle (2, double-sided 3)
  tex_u: vec4f, tex_v: vec4f, // unmapped group head uses tex_v for center, radius squared
}
struct LightCell { sky: vec4f, bounce: vec4f, lamp: vec4f }
struct EmissionMap { u:vec4f, v:vec4f, tiles:array<vec4f,16> }
struct DiffusePair { minimum:vec3f, partner:u32, second:vec3f }
struct SolarCell { sky: vec3f, axis:f32, bounce: vec3f, moment: vec4f, resolved: vec3f }
// Only xyz of the affine transform is consumed. world[0].w stores
// roughness for secondary lighting, color.w stores metalness.
struct Prop { world:mat4x4f, color:vec4f }
struct Emitter { hit:vec4f, normal:vec4f, radiance:vec4f }
struct ContactBox { center:vec4f, x:vec4f, y:vec4f, z:vec4f } // center.w < 0 for a lower support
struct Room {
  state: vec4f, // chart count, previous samples, ray bias, transport weight
  sun: vec4f, sunlight: vec4f, sky: vec4f, // sky.w bits: refresh lamps, sample area lights
  lamp: vec4f, lampColor: vec4f, cone: vec4f, bounds: vec4f,
  panels: array<Panel, ROOM_PANELS>,
  cells: array<LightCell, ROOM_CELLS>,
  moment: array<vec4f, ROOM_PROBES>,
  eye: vec4f, mirrorClip: mat4x4f, prop: array<Prop, 32>,
  images: array<u32,ROOM_IMAGE_WORDS>,
  emitters: array<Emitter,${PATCHES}>,
  lobes: array<vec4f,ROOM_LOBES>, // resolved directional RGB, accumulated path weight
  panelFlux: array<vec4f,ROOM_CELLS-ROOM_PROBES>,
  // Probes use panelAxes. Reuse their former direct slots for unordered
  // face links (48*48 masks fit exactly in 1152 vec4s).
  links: array<vec2u,2u*ROOM_PROBES>,
  pairs: array<DiffusePair,ROOM_PANELS>,
  chartMoment: array<vec4f,ROOM_CELLS>, // probe tail holds cell separators
  panelAxes: array<vec4f,ROOM_LOBES>,
  radiance: array<vec4f,ROOM_CELLS>,
  waterLight: array<vec4f,ROOM_WET_CELLS>, // window irradiance and packed water entry
  solar: array<SolarCell,ROOM_SOLAR_CELLS>,
  solarAxes: array<vec3f,ROOM_SOLAR_AXES>,
  secondAxes: array<vec3f,ROOM_SOLAR_AXES>,
  gridMin: vec4f, gridStep: vec4f, // w = chart texel count, window lighting enabled
  sampling: vec4f, // floor Y, paths per batch, submerged emitters, daylight gain
  sunRect: vec4f, // conservative min/max UV of transmitting panes
  probeLo: vec4f, probeHi: vec4f, // inner centres, w = lamp gain and first omitted texel
  ambient: vec4f, // w > 0 is the second emitter's first face id + 1
  panelScale: vec4f, // RGB and luminance relative to the last geometric bake
  medium: vec4f, // extinction per world unit, w = authored pool absorption
  charts: array<vec4u,ROOM_PANELS>, // width, height, first cell, emission map (1 tiled, 2 equal tile means)
  skyChance: array<f32,max(4u,ROOM_PANELS)>, // secondary proposal probability per face
  owners: array<u32,ROOM_BLOCKS>, // one panel per 64-thread bake group
  emissionMaps: array<EmissionMap,ROOM_PANELS>,
  supportMap: array<u32,ROOM_SUPPORT_WORDS>, // two half-float heights per word
  optics: vec4f, // water chart + 1, time, moving shadow enabled, focal depth
  waves: array<vec4f,${WAKES}>, // water impulses, or inverse prop volume extent in dry rooms
  drift: array<vec2f,${WAKES}>, // horizontal velocities in the same coordinates per second
  rim: array<vec2f,ROOM_RIM>, // dry times for the exposed film and porous substrate
  boxCount: vec4f, // x = count, y = incomplete refraction, z = submerged draws, w = pool shelter
  boxes: array<ContactBox,${BOX_LIMIT}>,
  exterior: array<vec4f,6>, // inverse rotation and flags, two disjoint caps, radial shapes
  hemisphere: array<vec4f,3>, // RGB rows of world-space gradient and spherical mean
  panorama: array<u32,ROOM_SKY_WORDS>,
  // Projected, tinted intervals. One dummy entry for rooms without glazing.
  columns: array<vec2u>,
}
fn projected_mirror() -> bool {
  return any(vec3f(room.mirrorClip[0].w,room.mirrorClip[1].w,room.mirrorClip[2].w)!=vec3f(0));
}
fn mirror_uv(q:vec4f) -> vec2f {
  if(q.w<=0.0){return vec2f(-1);}
  return vec2f(0.5)+vec2f(0.5,-0.5)*${MIRROR_SCALE}*q.xy/q.w;
}
// RGB9E5 has one exponent per texel. Decode before interpolation.
fn unpack_radiance(bits:u32) -> vec3f {
  let m=vec3u(bits,bits>>9u,bits>>18u)&vec3u(511u);
  return vec3f(m)*exp2(f32(bits>>27u)-24.0);
}
fn sky_texel(i:u32) -> vec3f {
  let bits=room.panorama[i];
  if(room.exterior[0].w==2.0){return unpack_radiance(bits);}
  return unpack4x8unorm(bits).rgb;
}
fn sky_sample(c:vec3f,robust:bool) -> vec4f {
  // Karis weights suppress a single hot texel in a reflection of
  // a reflection. Renormalize after filtering to retain uniform HDR.
  let weight=select(1.0,1.0/(1.0+max(c.r,max(c.g,c.b))),robust);
  return vec4f(c,1)*weight;
}
fn sky_level(uv:vec2f,width:i32,start:u32,robust:bool) -> vec3f {
  let height=width/2;
  let xy=uv*vec2f(f32(width),f32(height))-0.5;
  let base=vec2i(floor(xy));
  let x0=u32((base.x+width)%width);
  let x1=(x0+1u)%u32(width);
  let y0=start+u32(clamp(base.y,0,height-1)*width);
  let y1=start+u32(clamp(base.y+1,0,height-1)*width);
  let f=fract(xy);
  let a=mix(sky_sample(sky_texel(y0+x0),robust),sky_sample(sky_texel(y0+x1),robust),f.x);
  let b=mix(sky_sample(sky_texel(y1+x0),robust),sky_sample(sky_texel(y1+x1),robust),f.x);
  let sample=mix(a,b,f.y);
  return sample.rgb/sample.w;
}
fn analytic_sky(base:vec3f,d:vec3f,factor:f32) -> vec3f {
  if(room.exterior[5].z==0.0){return base*factor;}
  // Only the inferred ambient and solar sky use the world-up falloff.
  // Each hemisphere instead interpolates its own ground and sky colors
  // along its light axis. The base already contains their combined mean.
  let r=room.hemisphere[0];
  let g=room.hemisphere[1];
  let b=room.hemisphere[2];
  let mean=vec3f(r.w,g.w,b.w);
  let slope=vec3f(dot(r.xyz,d),dot(g.xyz,d),dot(b.xyz,d));
  return max(base-mean,vec3f(0))*factor+max(mean+slope,vec3f(0));
}
fn filtered_sky(d:vec3f,cone:f32,secondary:bool) -> vec3f {
  if(ROOM_SKY_WORDS<=4u || room.exterior[0].w==0.0){
    return analytic_sky(room.sky.rgb,d,0.38+0.62*max(0.0,d.y));
  }
  let r=vec3f(dot(room.exterior[0].xyz,d),dot(room.exterior[1].xyz,d),dot(room.exterior[2].xyz,d));
  // The same longitude and latitude as the visible panorama. Wrap only
  // longitude. The poles have no distinguished azimuth.
  var u=0.5;
  if(any(r.xz!=vec2f(0))){u+=atan2(r.z,r.x)*0.159154943;}
  let v=0.5+asin(clamp(r.y,-1.0,1.0))*0.318309886;
  let uv=vec2f(u,v);
  // A cone's diameter in radians covers 2*cone*width/(2*pi) texels.
  // Bilinear reconstruction broadens the coarse texel to a tent.
  let blend=smoothstep(3.14159265/f32(SKY_WIDTH),4.71238898/f32(SKY_ROUGH),cone);
  var radiance=vec3f(0);
  let robust=secondary && room.exterior[0].w==2.0;
  if(blend<1.0){radiance=sky_level(uv,SKY_WIDTH,0u,robust);}
  if(blend>0.0){
    radiance=mix(radiance,sky_level(uv,SKY_ROUGH,u32(SKY_WIDTH*SKY_WIDTH/2),robust),blend);
  }
  return radiance*room.exterior[1].w;
}
fn sky_reflection(d:vec3f,cone:f32) -> vec3f {
  return filtered_sky(d,cone,false);
}
fn outdoor_light(d:vec3f) -> vec3f {
  return sky_reflection(d,0.0);
}
fn sun_frame() -> mat3x3f {
  let w=room.sun.xyz;
  let u=normalize(cross(w,select(vec3f(0,1,0),vec3f(1,0,0),abs(w.y)>0.95)));
  return mat3x3f(u,cross(w,u),w);
}
struct RoomHit { t: f32, id: i32, uv: vec2f }
fn panel_uv(p: Panel, x: vec3f) -> vec2f {
  let q = x - p.center.xyz;
  return vec2f(dot(q,p.u.xyz)/p.u.w, dot(q,p.v.xyz)/p.v.w);
}
fn chart_coord(c:vec4u,uv:vec2f) -> vec2f {
  return clamp((uv+1.0)*0.5*vec2f(c.xy)-0.5,vec2f(0),vec2f(c.xy)-1.0001);
}
fn chart_index(c:vec4u,xy:vec2u) -> u32 {
  return c.z+xy.x+xy.y*c.x;
}
// Stretch the interior while retaining two centres near each boundary.
// Interpolate linearly *between* centres, including the two breakpoints.
const probe_size=vec3f(${NX},${NY},${NZ});
fn probe_position(ijk:vec3f)->vec3f {
  let a=room.probeLo.xyz;
  let b=room.probeHi.xyz;
  let mid=a+(ijk-1.0)*(b-a)/(probe_size-3.0);
  let q=select(select(mid,a/3.0,ijk<vec3f(1)),probe_size-(probe_size-b)/3.0,ijk>probe_size-2.0);
  return room.gridMin.xyz+q*room.gridStep.xyz;
}
fn probe_coord(x:vec3f) -> vec3f {
  let q=(x-room.gridMin.xyz)/room.gridStep.xyz;
  let a=room.probeLo.xyz;
  let b=room.probeHi.xyz;
  let mid=1.0+(q-a)*(probe_size-3.0)/(b-a);
  let lo=q*1.5/a-0.5;
  let hi=probe_size-0.5-(probe_size-q)*1.5/(probe_size-b);
  return clamp(select(select(mid,lo,q<a),hi,q>b),vec3f(0),probe_size-1.0001);
}
fn probe_index(t:vec3f) -> u32 {
  return u32(t.x)+${NX}u*u32(t.y)+${SLICE}u*u32(t.z);
}
fn support_uv(x:vec3f) -> vec2f {
  return (x.xz-room.gridMin.xz)/(room.gridStep.xz*vec2f(${NX},${NZ}));
}
fn support_height(y:f32) -> f32 {
  return (y-room.sampling.x)/max(room.bounds.w*0.12,0.00001);
}
fn volume_scale() -> vec3f {
  // Keep the wave impulse slots independent of the prop grid.
  return 1.0/max(room.gridStep.xyz*vec3f(${NX},${NY},${NZ}),vec3f(max(1e-5,room.bounds.w*0.48)));
}
// Only reject a whole group if even the infinite line misses. Keep the
// original plane tests and ordering for tangencies, hits and close calls.
fn misses_group(sphere:vec4f,x:vec3f,d:vec3f) -> bool {
  let offset=sphere.xyz-x;
  let dist2=dot(offset,offset);
  let len2=dot(d,d);
  if(!(dist2<1e24 && len2>1e-12 && len2<1e10)){return false;}
  let perp=cross(offset,d);
  return dot(perp,perp)>len2*(sphere.w+dist2*1e-5);
}
// Only the axis along the projected ray stretches at grazing incidence.
fn panel_cone(p:Panel,d:vec3f,t:f32,cone:f32) -> vec2f {
  let tilt=vec2f(dot(d,p.u.xyz),dot(d,p.v.xyz))/max(0.16,abs(dot(p.n.xyz,d)));
  return t*cone*sqrt(1.0+tilt*tilt)/vec2f(p.u.w,p.v.w);
}
struct ReflectionHit { hit: RoomHit, light: vec4f }
fn trace_panels(x: vec3f, d: vec3f, limit: f32, cone:f32, gloss:f32) -> ReflectionHit {
  var h = RoomHit(limit,-1,vec2f(0));
  var light=vec4f(0);
  var lightDepth=limit;
  for(var i=0; i<i32(room.state.x); i++) {
    let p = room.panels[i];
    if(p.center.w<0.0 && misses_group(p.tex_v,x,d)){i+=i32(-p.center.w)-1;continue;}
    let cosine = dot(d,p.n.xyz);
    if(abs(cosine)<0.00001){continue;}
    let t = dot(p.center.xyz-x,p.n.xyz)/cosine;
    if(t<=room.state.z || t>=h.t){continue;}
    let uv = panel_uv(p,x+d*t);
    if(cone>0.0 && p.emission.w>=2.0 && (cosine<0.0 || p.emission.w==3.0)){
      let radius=max(vec2f(0.00001),panel_cone(p,d,t,cone));
      if(any(abs(uv)>1.0+5.0*radius)){continue;}
      let overlap=min(uv+radius,vec2f(1))-max(uv-radius,vec2f(-1));
      var coverage=saturate(overlap/(2.0*radius));
      if(gloss>0.0){
        // Integral of the projected GGX slope density along each axis.
        // Use a box only for the fraction due to pixel coverage.
        let lo=uv-1.0;
        let hi=uv+1.0;
        let r2=radius*radius;
        let lobe=0.5*(hi*inverseSqrt(hi*hi+r2)-lo*inverseSqrt(lo*lo+r2));
        coverage=mix(coverage,saturate(lobe),saturate(gloss/cone));
      }
      let weight=coverage.x*coverage.y;
      if(weight<0.999 || gloss>=0.12){
        // A grazing tail from a nearby strip must not suppress a
        // brighter reflection farther down the same bank of lights.
        let center=0.5*(clamp(uv+radius,vec2f(-1),vec2f(1))+clamp(uv-radius,vec2f(-1),vec2f(1)));
        let rgb=panel_emission(u32(i),p,center,false,radius,vec3f(1));
        if(weight>0.0 && dot(rgb,vec3f(weight))>dot(light.rgb,vec3f(light.w))){
          light=vec4f(rgb,weight);
          lightDepth=t;
        }
        continue;
      }
    }
    if(all(abs(uv)<=vec2f(1.0))){ h=RoomHit(t,i,uv); }
  }
  return ReflectionHit(h,select(vec4f(0),light,lightDepth<h.t));
}
fn room_hit(x: vec3f, d: vec3f, limit: f32) -> RoomHit {
  return trace_panels(x,d,limit,0.0,0.0).hit;
}
fn address(t:f32,mode:u32) -> f32 {
  if(mode==1u){return fract(t);}
  if(mode==2u){return 1.0-abs(fract(t*0.5)*2.0-1.0);}
  return clamp(t,0.0,1.0);
}
fn map_texel(i:u32,encoding:u32) -> vec4f {
  let bits=room.images[i];
  if(encoding==2u){return vec4f(unpack_radiance(bits),1);}
  let pixel=unpack4x8unorm(bits);
  if(encoding==0u){return pixel;}
  let c=pixel.rgb;
  return vec4f(select(pow((c+0.055)/1.055,vec3f(2.4)),c/12.92,c<vec3f(0.04045)),pixel.a);
}
fn map_level(u:vec4f,v:vec4f,uv:vec2f,wide:bool) -> vec4f {
  if(u.w==0.0){return vec4f(1);}
  let q=vec3f(0.5+0.5*uv,1);
  let mode=u32(v.w);
  let wrap=vec2u(mode%3u,mode/3u%3u);
  let t=vec2f(address(dot(u.xyz,q),wrap.x),address(dot(v.xyz,q),wrap.y));
  let width=select(128u,16u,wide);
  // A negative slot selects RGB9E5 for both levels of an HDR mask.
  let start=(u32(abs(u.w))-1u)*${MAP_WORDS}u+select(0u,16384u,wide);
  let encoding=select(u32(!wide && mode%18u>=9u),2u,u.w<0.0);
  // A small source is replicated into the high level. Sample using
  // its native pixel centers, including across a repeating seam.
  let small=!wide && mode>=36u;
  var size=vec2i(i32(width));
  if(small){
    let packed=mode/36u-1u;
    size=vec2i(1+vec2u(packed%128u,packed/128u));
  }
  if(!wide && mode%36u>=18u){
    var p=min(vec2u(t*vec2f(size)),vec2u(size-1));
    if(small){p=vec2u((vec2f(p)+0.5)*(128.0/vec2f(size)));}
    return map_texel(start+p.y*width+p.x,encoding);
  }
  // Decode each tap before filtering. Mirrored repeats share an edge.
  let texel=t*vec2f(size)-0.5;
  let end=size-1;
  let p=vec2i(floor(texel));
  let repeat=wrap==vec2u(1);
  var lo=vec2u(select(max(p,vec2i(0)),end,repeat & (p<vec2i(0))));
  var hi=vec2u(select(min(p+1,end),vec2i(0),repeat & (p>=end)));
  if(small){
    let scale=128.0/vec2f(size);
    lo=vec2u((vec2f(lo)+0.5)*scale);
    hi=vec2u((vec2f(hi)+0.5)*scale);
  }
  let f=fract(texel);
  let a=start+lo.y*width;
  let b=start+hi.y*width;
  return mix(mix(map_texel(a+lo.x,encoding),map_texel(a+hi.x,encoding),f.x),
    mix(map_texel(b+lo.x,encoding),map_texel(b+hi.x,encoding),f.x),f.y);
}
fn panel_level(p:Panel, uv:vec2f, wide:bool) -> vec4f {
  return map_level(p.tex_u,p.tex_v,uv,wide);
}
fn filtered_map(u:vec4f,v:vec4f,uv:vec2f,extent:vec2f) -> vec4f {
  let footprint=64.0*max(length(u.xy*extent),length(v.xy*extent));
  var texel=map_level(u,v,uv,footprint>=6.0);
  if(footprint>0.75 && footprint<6.0 && u.w!=0.0){
    texel=mix(texel,map_level(u,v,uv,true),smoothstep(0.75,6.0,footprint));
  }
  return texel;
}
fn panel_emission(id:u32,p:Panel,uv:vec2f,back:bool,extent:vec2f,base:vec3f) -> vec3f {
  if(back && p.emission.w==2.0){return vec3f(0);}
  if(p.emission.w==1.0){return p.emission.rgb*base;}
  if(room.charts[id].w==0u){return p.emission.rgb;}
  return p.emission.rgb*filtered_map(room.emissionMaps[id].u,room.emissionMaps[id].v,uv,extent).rgb;
}
fn panel_map(p:Panel, uv:vec2f) -> vec4f {
  return panel_level(p,uv,false);
}
fn pane_transmission(p:Panel,uv:vec2f) -> vec3f {
  if(p.n.w<0.0){return vec3f(0.96);}
  let pixel=panel_map(p,uv);
  return mix(vec3f(1),p.color.rgb*pixel.rgb*p.color.w,pixel.a);
}
fn wet_interval(p:Panel,a:vec3f,b:vec3f) -> vec2f {
  let start=vec3f(panel_uv(p,a),2.0*(a.y-p.center.y)/p.n.w-1.0);
  let end=vec3f(panel_uv(p,b),2.0*(b.y-p.center.y)/p.n.w-1.0);
  let d=end-start;
  let parallel=abs(d)<vec3f(1e-6);
  if(any(parallel & (abs(start)>vec3f(1)))){return vec2f(0);}
  let inv=1.0/select(d,vec3f(1),parallel);
  let t0=(-1.0-start)*inv;
  let t1=(1.0-start)*inv;
  let lo=select(min(t0,t1),vec3f(0),parallel);
  let hi=select(max(t0,t1),vec3f(1),parallel);
  return vec2f(max(0.0,max(lo.x,max(lo.y,lo.z))),min(1.0,min(hi.x,min(hi.y,hi.z))));
}
fn medium_filter(span:f32) -> vec3f {
  if(room.medium.w==0.0 || span<=0.0){return vec3f(1);}
  let loss=room.medium.xyz;
  // -1 is complete extinction. Avoid log(0) and infinity * zero.
  return select(exp(-max(vec3f(0),loss)*span),vec3f(0),loss<vec3f(0));
}
fn wet_filter(x:vec3f,delta:vec3f) -> vec3f {
  if(ROOM_WET_CELLS==1u || room.optics.x<=0.0 || room.medium.w==0.0){return vec3f(1);}
  let p=room.panels[u32(room.optics.x)-1u];
  if(min(x.y,x.y+delta.y)>=p.center.y){return vec3f(1);}
  let interval=wet_interval(p,x,x+delta);
  return medium_filter((interval.y-interval.x)*length(delta));
}
// A colored pane filters the ray, but never hides an opaque wall behind it.
fn pane_visibility(x: vec3f,d: vec3f,limit: f32) -> vec3f {
  var filterColor = vec3f(1);
  for(var i=0; i<i32(room.state.x); i++) {
    let p=room.panels[i];
    if(p.center.w<0.0 && misses_group(p.tex_v,x,d)){i+=i32(-p.center.w)-1;continue;}
    let denom=dot(d,p.n.xyz);
    if(abs(denom)<0.00001){continue;}
    let t=dot(p.center.xyz-x,p.n.xyz)/denom;
    if(t<=room.state.z || t>=limit){continue;}
    let uv=panel_uv(p,x+d*t);
    if(all(abs(uv)<=vec2f(1.0))){
      if(p.color.w==0.0){return vec3f(0);}
      filterColor*=pane_transmission(p,uv);
    }
  }
  return filterColor;
}
fn room_visibility(x:vec3f,d:vec3f,limit:f32) -> vec3f {
  let panes=pane_visibility(x,d,limit);
  if(all(panes==vec3f(0))){return panes;}
  return panes*wet_filter(x,d*limit);
}
fn direct_sun(x: vec3f, n: vec3f) -> vec3f {
  let nl=max(dot(n,room.sun.xyz),0.0);
  if(nl<=0.0){return vec3f(0);}
  return room.sunlight.rgb*nl*room_visibility(x,room.sun.xyz,1e8);
}
fn lamp_cone(d: vec3f) -> f32 {
  if(room.cone.w < -1.0){return 1.0;}
  if(room.cone.w < 0.0){
    let delta=d-room.cone.xyz;
    let t=-dot(delta,delta);
    if(room.lampColor.w==room.cone.w){return step(room.cone.w,t);}
    return smoothstep(room.cone.w,room.lampColor.w,t);
  }
  return smoothstep(room.cone.w, max(room.lampColor.w,room.cone.w+0.0001),dot(d,room.cone.xyz));
}
fn lamp_ray_flux(x: vec3f,n: vec3f,l: vec3f,dist: f32) -> vec3f {
  let range=dist/max(room.lamp.w,room.state.z);
  let gate=max(0.0,1.0-range*range*range*range);
  let gain=max(dot(n,l),0.0)*lamp_cone(-l)*gate*gate;
  if(gain<=0.0){return vec3f(0);}
  return room.lampColor.rgb * gain / max(0.01,pow(dist,room.sun.w)) * room_visibility(x,l,dist);
}
fn lamp_flux(x: vec3f,n: vec3f) -> vec3f {
  let delta=room.lamp.xyz-x;
  let dist=max(length(delta),room.state.z);
  return lamp_ray_flux(x,n,delta/dist,dist);
}
// The cache can be reused at a different brightness. An absolute power
// floor would turn a dim, focused return into an omnidirectional one.
fn lamp_axis(moment:vec4f) -> vec3f {
  if(moment.w<=0.0){return vec3f(0);}
  return moment.xyz/moment.w;
}
`;

const bake = filteredProbes => /* wgsl */ `
@group(0) @binding(0) var<storage,read_write> room: Room;
${filteredProbes?`@group(0) @binding(1) var probe_out:texture_storage_3d<rgba16float,write>;
fn store_axis(pos:vec3u,rgb:vec3f){
  let unsafeRange=any(bitcast<vec3u>(abs(rgb))>vec3u(bitcast<u32>(65504.0))) ||
    any((abs(rgb)>vec3f(0)) & (abs(rgb)<vec3f(0.00006103515625)));
  textureStore(probe_out,pos,select(vec4f(rgb,0),vec4f(0,0,0,1),unsafeRange));
}`:''}
${common}
// One ray per light-space column, from outside the bounding sphere. Keep
// the illuminated interval between the last pane and the first solid face.
// This is independent of the eye and of changes to the handheld light.
@compute @workgroup_size(8,8)
fn sun_main(@builtin(global_invocation_id) gid:vec3u){
  let i=gid.x+gid.y*${SUN_GRID}u;
  let last=ROOM_SUN_BASE+i;
  room.columns[last]=vec2u(0);
  if(ROOM_SUN_BASE>0u && room.sunlight.w>1.0){room.columns[i]=vec2u(0);}
  let uv=(vec2f(gid.xy)+0.5)/${SUN_GRID}.0-0.5;
  let span=room.bounds.w*7.0;
  let center=room.bounds.xyz+2.0*room.bounds.w;
  let entry=center+sun_frame()*vec3f(uv,0.5)*span;
  let d=-room.sun.xyz;
  var t=0.0;
  var tint=vec3f(1);
  var overflow=0u;
  for(var layer=0;layer<=i32(room.state.x);layer++){
    let hit=room_hit(entry+t*d,d,span-t);
    if(hit.id>=0 && room.panels[hit.id].n.w<0.0){
      // Preserve the illumination reaching the water even in open air.
      // Without a window the air interval has zero length. Trace the bent
      // segment once per column. Alpha 1..254 holds the depth fraction to
      // the first submerged blocker. Zero is dark and 255 is air only.
      let end=t+hit.t;
      let start=select(t,end,t==0.0);
      let below=refract(d,vec3f(0,1,0),0.75019);
      let reach=room_hit(entry+d*end,below,span);
      let depth=saturate(below.y*reach.t/room.panels[hit.id].n.w);
      let code=(1.0+round(depth*253.0))/255.0;
      room.columns[last]=vec2u(pack4x8unorm(vec4f(tint,code)),pack2x16float(vec2f(start,end)/span)|overflow);
      break;
    }
    if(hit.id<0 || room.panels[hit.id].color.w==0.0){
      if(t>0.0 && any(tint>vec3f(0.5/255.0))){
        room.columns[last]=vec2u(pack4x8unorm(vec4f(tint,1)),pack2x16float(vec2f(t,t+hit.t)/span)|overflow);
      }else{room.columns[last]=vec2u(0,overflow);}
      break;
    }
    if(layer>0){
      // Preserve the gap even if the next pane absorbs all remaining
      // light. The unused sign bit of nonnegative start depth marks a
      // column that needs a longer traversal than the cached pair.
      if(layer==1 && ROOM_SUN_BASE>0u){
        room.columns[i]=vec2u(pack4x8unorm(vec4f(tint,1)),pack2x16float(vec2f(t,t+hit.t)/span));
      }else{overflow=0x8000u;}
    }
    tint*=pane_transmission(room.panels[hit.id],hit.uv);
    t+=hit.t;
  }
}
fn random_bits(seed:u32) -> u32 {
  var v=seed*747796405u+2891336453u;
  v=((v>>((v>>28u)+4u))^v)*277803737u;
  return (v>>22u)^v;
}
fn scramble(seed:u32) -> f32 {
  return f32(random_bits(seed))*2.3283064e-10;
}
// First two Sobol dimensions, digitally shifted per chart texel. The
// second coordinate uses the binary Pascal transform of the index.
// Compute the common part once per block, even for a partial block.
fn chart_block(seed:u32,first:u32) -> vec2u {
  let x=first & ~7u;
  var y=x;
  y^=(y>>1u)&0x55555555u;
  y^=(y>>2u)&0x33333333u;
  y^=(y>>4u)&0x0f0f0f0fu;
  y^=(y>>8u)&0x00ff00ffu;
  y^=y>>16u;
  let bits=reverseBits(vec2u(x,y));
  // Vary the phase inside each eighth while preserving nested strata.
  let shift=vec2u(random_bits(seed),random_bits(seed+3217u));
  return (bits ^ (bits>>vec2u(3)) ^ shift)>>vec2u(8);
}
fn chart_sample(block:vec2u,k:u32) -> vec2f {
  // Low three index bits contribute these eighths by XOR. The shift
  // above also echoes them three places lower. Keep exactly 24 bits
  // so conversion to f32 cannot round a sample to the horizon at 1.
  let eighths=array<vec2u,8>(vec2u(0,0),vec2u(4,4),vec2u(2,6),vec2u(6,2),
                             vec2u(1,5),vec2u(5,1),vec2u(3,3),vec2u(7,7));
  return vec2f(block ^ (eighths[k]*((1u<<21u)+(1u<<18u))))*(1.0/16777216.0);
}
fn polar_about(n:vec3f,axis:vec3f,z:f32,r2:f32,azimuth:f32) -> vec3f {
  let a=azimuth*6.2831853;
  let u=normalize(cross(n,axis));
  return n*z+sqrt(max(0.0,r2))*(u*cos(a)+cross(n,u)*sin(a));
}
fn polar_ray(n:vec3f,z:f32,r2:f32,azimuth:f32) -> vec3f {
  let axis=select(vec3f(0,0,1),vec3f(0,1,0),abs(n.z)>0.9);
  return polar_about(n,axis,z,r2,azimuth);
}
fn cosine_ray(n:vec3f, pair:vec2f) -> vec3f {
  // A remapped variate can round just past one on a reciprocal multiply.
  let z=sqrt(max(0.0,1.0-pair.x));
  return polar_ray(n,z,1.0-z*z,pair.y);
}
struct SkyGuide { a:vec4f, b:vec4f, shape:vec2f }
fn sky_guide(n:vec3f,probe:bool) -> SkyGuide {
  if(ROOM_SKY_WORDS<=4u || room.exterior[3].w==0.0){return SkyGuide();}
  let a=room.exterior[3];
  let b=room.exterior[4];
  let shape=room.exterior[5].xy;
  if(probe){return SkyGuide(a,b,shape);}
  // A low sun can light a wall via the floor even when the edge
  // of the sampling cap dips below the floor's horizon.
  let useB=b.w>0.0 && dot(n,b.xyz)>-sqrt(2.0*b.w);
  if(dot(n,a.xyz)>-sqrt(2.0*a.w)){return SkyGuide(a,select(vec4f(0),b,useB),shape);}
  return SkyGuide(select(vec4f(0),b,useB),vec4f(0),shape.yx);
}
fn cap_ray(guide:SkyGuide,pair:vec2f) -> vec3f {
  var cap=guide.a;
  var u=pair.x;
  var a=guide.shape.x;
  if(guide.b.w>0.0){
    cap=select(guide.a,guide.b,u>=0.5);
    a=select(a,guide.shape.y,u>=0.5);
    u=2.0*u-select(0.0,1.0,u>=0.5);
  }
  // Invert F(t)=a*t/(1+(a-1)*t) in fractional solid angle. A zero
  // shape retains the broader linear density for extended sources.
  var t:f32;
  if(a>0.0){t=u/(a-(a-1.0)*u);}
  else{t=2.0*u/(1.75+sqrt(3.0625-3.0*u));}
  // Keep the radial component even when z rounds to one.
  let delta=cap.w*t;
  if(a>0.0){
    // Turn with the panorama. Offset the azimuth strata diagonally
    // across the texel grid so they sample both sides of narrow peaks.
    let north=room.exterior[1].xyz;
    let axis=select(north,room.exterior[0].xyz,abs(dot(north,cap.xyz))>0.99);
    return polar_about(cap.xyz,axis,1.0-delta,delta*(2.0-delta),pair.y+0.125);
  }
  return polar_ray(cap.xyz,1.0-delta,delta*(2.0-delta),pair.y);
}
fn sky_weight(guide:SkyGuide,d:vec3f,aim:bool,pdf:f32,q:f32) -> f32 {
  // Use chord length to resolve narrow peaks without subtracting
  // nearly equal cosines. Apply the same density to either proposal.
  var cap=guide.a;
  var chord2=dot(d-cap.xyz,d-cap.xyz);
  var a=guide.shape.x;
  var mass=q;
  if(guide.b.w>0.0){
    mass*=0.5;
    let other=dot(d-guide.b.xyz,d-guide.b.xyz);
    if(other*cap.w<chord2*guide.b.w){cap=guide.b;chord2=other;a=guide.shape.y;}
  }
  if(aim || chord2<=2.0*cap.w){
    let t=saturate(chord2/(2.0*cap.w));
    var density=1.75-1.5*t;
    if(a>0.0){let k=1.0+(a-1.0)*t;density=a/(k*k);}
    let ratio=pdf*cap.w;
    return ratio/(mass*density+(1.0-q)*ratio);
  }
  return 1.0/(1.0-q);
}
// Rotate a cube uniformly once per eight paths. Opposite corners come in
// pairs, including when dense rooms schedule just two paths per dispatch.
// Each complete set has zero mean and isotropic second moment.
fn probe_frame(seed:u32) -> mat3x3f {
  let y=2.0*scramble(seed)-1.0;
  let r=sqrt(max(0.0,1.0-y*y));
  let a=scramble(seed+3217u)*6.2831853;
  let z=vec3f(r*cos(a),y,-r*sin(a));
  let tangent=vec3f(-sin(a),0,-cos(a));
  let twist=scramble(seed+592137u)*6.2831853;
  let u=tangent*cos(twist)+cross(z,tangent)*sin(twist);
  return mat3x3f(u,cross(z,u),z)*0.577350269;
}
fn probe_ray(frame:mat3x3f,j:u32) -> vec3f {
  let corner=select(j>>1u,7u-(j>>1u),(j&1u)!=0u);
  return frame*select(vec3f(-1),vec3f(1),(vec3u(corner)&vec3u(1,2,4))!=vec3u(0));
}
// Store runoff from nearby glazing and fittings in the unused chart lanes.
// Only evaluate this when geometry changes, never per displayed fragment.
fn runoff(x:vec3f, n:vec3f) -> vec2f {
  var result=vec2f(0);
  let unit=room.bounds.w;
  for(var i=0;i<i32(room.state.x);i++){
    let p=room.panels[i];
    let pane=p.color.w>0.0;
    if(!pane && p.emission.w>=0.0){continue;}
    if(abs(dot(n,p.n.xyz))<0.96){continue;}
    let delta=p.center.xyz-x;
    let gap=delta.y-abs(p.u.y)*p.u.w-abs(p.v.y)*p.v.w;
    if(gap<0.0 || gap>unit || abs(dot(delta,n))>0.06*unit){continue;}
    let uv=panel_uv(p,x+vec3f(0,delta.y,0));
    let amount=(1.0-smoothstep(0.9,1.0,max(abs(uv.x),abs(uv.y))))*exp(-3.0*gap/unit);
    result=max(result,select(vec2f(0,amount),vec2f(amount,0),pane));
  }
  return result;
}
// Sample the beam in equal solid angles. A narrow beam stays centered.
// An omni light samples the whole sphere. One dispatch produces the
// footprint for every receiver, only when the light or its blockers move.
@compute @workgroup_size(${PATCHES})
fn beam_main(@builtin(local_invocation_index) i:u32) {
  room.emitters[i].hit=vec4f(0);
  let spot=room.cone.w>=-1.0;
  let axis=select(vec3f(0,1,0),room.cone.xyz,spot);
  let narrow=spot && room.cone.w<0.0;
  let solid=select(2.0,select(1.0-room.cone.w,-0.5*room.cone.w,narrow),spot);
  let cap=solid*(f32(i)+0.5)/${PATCHES}.0;
  let z=1.0-cap;
  let a=f32(i)*2.39996323;
  let u=normalize(cross(axis,select(vec3f(0,0,1),vec3f(0,1,0),abs(axis.z)>0.9)));
  let d=axis*z+sqrt(max(0.0,cap*(2.0-cap)))*(u*cos(a)+cross(axis,u)*sin(a));
  var origin=room.lamp.xyz;
  var distance=0.0;
  for(var b=0u;b<6u;b++){
    let h=room_hit(origin,d,room.lamp.w-distance);
    if(h.id<0){return;}
    let p=room.panels[h.id];
    distance+=h.t;
    origin+=h.t*d;
    if(p.color.w>0.0){continue;}
    let normal=faceForward(p.n.xyz,d,p.n.xyz);
    let hit=origin+normal*room.state.z;
    let area=2.0*solid*distance*distance/(${PATCHES}.0*max(0.1,-dot(normal,d)));
    let r2=min(1.27324*p.u.w*p.v.w,area);
    // Bias the visibility origin only. Reconstructing the lamp direction
    // from that offset can move an oblique hit outside a narrow cone.
    let radiance=lamp_ray_flux(hit,normal,-d,distance)*p.color.rgb*panel_map(p,h.uv).rgb*0.31830989;
    room.emitters[i]=Emitter(vec4f(hit,r2),vec4f(normal,0),vec4f(radiance,0));
    return;
  }
}
fn cell_position(idx:u32,end:u32) -> vec3f {
  var x:vec3f;
  if(idx>=end){
    let k=idx-end;
    let ijk=vec3f(f32(k%${NX}u),f32((k/${NX}u)%${NY}u),f32(k/${SLICE}u));
    x=probe_position(ijk);
  }else{
    let id=room.owners[idx/64u];
    let c=room.charts[id];
    let local=idx-c.z;
    let p=room.panels[id];
    let uv=(vec2f(f32(local%c.x),f32(local/c.x))+0.5)*2.0/vec2f(c.xy)-1.0;
    x=p.center.xyz+p.u.xyz*uv.x*p.u.w+p.v.xyz*uv.y*p.v.w+p.n.xyz*room.state.z;
  }
  return x;
}
// Vector irradiance of a rectangular source. Each edge contributes the
// angle it subtends about the receiver, around its great-circle normal.
fn arc_flux(a:vec3f,b:vec3f) -> vec3f {
  let axis=cross(a,b);
  let sine=length(axis);
  return axis*(atan2(sine,dot(a,b))/max(sine,1e-12));
}
fn rectangle_flux(delta:vec3f,u:vec3f,v:vec3f) -> vec3f {
  let a=normalize(delta-u-v);
  let b=normalize(delta+u-v);
  let c=normalize(delta+u+v);
  let d=normalize(delta-u+v);
  let vector=arc_flux(a,b)+arc_flux(b,c)+arc_flux(c,d)+arc_flux(d,a);
  // Divide by 2 pi for the Lambertian return. The chart axes may be
  // mirrored or swapped, independent of the material's emitting side.
  return vector*(0.159154943*sign(dot(cross(u,v),delta)));
}
// A strip straddling the tangent plane contributes from its positive
// half-space only. Close the spherical polygon along the horizon and aim
// the visibility ray inside the surviving portion of the physical panel.
struct Horizon { flux:f32, aim:vec3f, other:vec3f }
fn clipped_flux(p:vec3f,u:vec3f,v:vec3f,n:vec3f) -> Horizon {
  let corners=array<vec3f,4>(p-u-v,p+u-v,p+u+v,p-u+v);
  // A convex quad clips to at most five vertices. Allow a sixth for
  // alternating signs from roundoff on a nearly coplanar strip.
  var polygon:array<vec3f,6>;
  var count=0u;
  var sum=vec3f(0);
  var back=vec4f(0);
  var a=corners[3];
  var da=dot(a,n);
  for(var i=0u;i<4u;i++){
    let b=corners[i];
    let db=dot(b,n);
    if((da<0.0 && db>0.0) || (da>0.0 && db<0.0)){
      let contact=mix(a,b,da/(da-db));
      polygon[count]=normalize(contact);
      sum+=contact;
      back+=vec4f(contact,1);
      count++;
    }
    if(db>=0.0){
      polygon[count]=normalize(b);
      sum+=b;
      count++;
    }
    if(db<=0.0){back+=vec4f(b,1);}
    a=b;
    da=db;
  }
  if(count<3u){return Horizon(0.0,p,p);}
  a=polygon[count-1u];
  var vector=vec3f(0);
  for(var i=0u;i<count;i++){
    vector+=arc_flux(a,polygon[i]);
    a=polygon[i];
  }
  let flux=max(0.0,dot(n,vector)*(0.159154943*sign(dot(cross(u,v),p))));
  return Horizon(flux,sum/f32(count),back.xyz/max(back.w,1.0));
}
fn panel_radius(p:Panel,axis:vec3f) -> f32 {
  return abs(dot(axis,p.u.xyz))*p.u.w+abs(dot(axis,p.v.xyz))*p.v.w;
}
// A separating plane for both endpoints excludes the entire bundle of
// segments between two charts. Include the receiver bias and roundoff.
fn separated(a:Panel,b:Panel,p:Panel,axis:vec3f,extent:f32) -> bool {
  let x=dot(a.center.xyz-p.center.xyz,axis);
  let y=dot(b.center.xyz-p.center.xyz,axis);
  let r=panel_radius(a,axis);
  let s=panel_radius(b,axis);
  let pad=2.0*room.state.z+1e-6*dot(abs(a.center.xyz)+abs(b.center.xyz)+abs(p.center.xyz),abs(axis));
  return min(x-r,y-s)>extent+pad || max(x+r,y+s)< -extent-pad;
}
fn link_index(a:u32,b:u32)->u32 {return min(a,b)*ROOM_PANELS+max(a,b);}
@compute @workgroup_size(8,8)
fn link_main(@builtin(global_invocation_id) gid:vec3u){
  if(gid.x>=gid.y || gid.y>=u32(room.state.x)){return;}
  let a=room.panels[gid.x];
  let b=room.panels[gid.y];
  var mask=vec2u(0);
  for(var j=0u;j<u32(room.state.x);j++){
    if(j==gid.x || j==gid.y){continue;}
    let p=room.panels[j];
    if(separated(a,b,p,p.n.xyz,0.0) || separated(a,b,p,p.u.xyz,p.u.w) ||
       separated(a,b,p,p.v.xyz,p.v.w)){continue;}
    mask[j/32u]|=1u<<(j%32u);
  }
  room.links[link_index(gid.x,gid.y)]=mask;
  // Rank clear diffuse links by the same projected area in both
  // directions. This midpoint estimate only selects a partner. Each
  // actual receiver integrates its own finite source below.
  var factors=vec2f(0);
  if(all(mask==vec2u(0)) && room.optics.x==0.0 && a.color.w==0.0 && b.color.w==0.0 &&
     a.tex_u.w==0.0 && b.tex_u.w==0.0 && a.emission.w==0.0 && b.emission.w==0.0){
    let delta=b.center.xyz-a.center.xyz;
    let h=dot(delta,a.n.xyz);
    let k=-dot(delta,b.n.xyz);
    if(h>panel_radius(b,a.n.xyz)+room.state.z && k>panel_radius(a,b.n.xyz)+room.state.z){
      let areas=4.0*vec2f(a.u.w*a.v.w,b.u.w*b.v.w);
      let d2=dot(delta,delta);
      let exchange=min(min(areas.x,areas.y),areas.x*areas.y*h*k/(3.14159265*d2*d2));
      factors=exchange/areas;
    }
  }
  // The reverse triangle is disjoint from the ordered visibility masks.
  room.links[gid.y*ROOM_PANELS+gid.x]=bitcast<vec2u>(factors);
}
var<workgroup> minima:array<vec3f,64>;
var<workgroup> secondMinima:array<vec3f,64>;
@compute @workgroup_size(64)
fn pair_main(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
  let i=group.x;
  let chart=room.charts[i];
  var best=0.0;
  var partner=ROOM_PANELS;
  for(var j=0u;j<u32(room.state.x);j++){
    if(i==j){continue;}
    let factors=bitcast<vec2f>(room.links[max(i,j)*ROOM_PANELS+min(i,j)]);
    let factor=select(factors.x,factors.y,i>j);
    if(factor>best){best=factor;partner=j;}
  }
  // The smallest direct RGB across a chart is a nonnegative constant
  // part of every hit. Never subtract a center sample from a dark edge.
  var low=vec3f(1e30);
  let split=ROOM_MIXED && room.ambient.w>0.0;
  var second=vec3f(0);
  if(partner!=ROOM_PANELS){
    if(split){second=low;}
    for(var k=lane;k<chart.x*chart.y;k+=64u){
      low=min(low,room.panelFlux[chart.z+k].rgb);
      if(split){second=min(second,room.solar[chart.z+k].sky);}
    }
  }else{low=vec3f(0);}
  minima[lane]=low;
  secondMinima[lane]=second;
  for(var stride=32u;stride!=0u;stride>>=1u){
    workgroupBarrier();
    if(lane<stride){
      minima[lane]=min(minima[lane],minima[lane+stride]);
      if(split){secondMinima[lane]=min(secondMinima[lane],secondMinima[lane+stride]);}
    }
  }
  if(lane==0u){room.pairs[i]=DiffusePair(minima[0],partner,secondMinima[0]);}
}
fn link_visibility(x:vec3f,aim:vec3f,mask:vec2u) -> vec3f {
  if(all(mask==vec2u(0))){return vec3f(1);}
  let dist=length(aim);
  let d=aim/dist;
  var tint=vec3f(1);
  for(var word=0u;word<2u;word++){
    for(var bits=mask[word];bits!=0u;bits&=bits-1u){
      let p=room.panels[32u*word+firstTrailingBit(bits)];
      let denom=dot(d,p.n.xyz);
      if(abs(denom)<0.00001){continue;}
      let t=dot(p.center.xyz-x,p.n.xyz)/denom;
      if(t<=room.state.z || t>=dist-room.state.z){continue;}
      let uv=panel_uv(p,x+d*t);
      if(all(abs(uv)<=vec2f(1))){
        if(p.color.w==0.0){return vec3f(0);}
        tint*=pane_transmission(p,uv);
      }
    }
  }
  return tint;
}
fn power(rgb:vec3f) -> f32 {
  return dot(rgb,vec3f(0.2126,0.7152,0.0722));
}
// Classify a whole receiver-to-light pyramid. Project its four edges to
// each candidate plane. Bounds can prove clear or covered for any convex
// projection. Only aligned rectangles use the bounds as an exact shadow.
struct Cover { tint:vec3f, loss:vec3f, box:vec4f, extra:vec4f, extraLoss:vec3f, refine:vec2u }
fn coverage(x:vec3f,p:vec3f,u:vec3f,v:vec3f,mask:vec2u) -> Cover {
  var result:Cover;
  result.tint=vec3f(1);
  for(var word=0u;word<2u;word++){
    for(var bits=mask[word];bits!=0u;bits&=bits-1u){
      let bit=1u<<firstTrailingBit(bits);
      let b=room.panels[32u*word+firstTrailingBit(bits)];
      let extent=abs(b.u.xyz)*b.u.w+abs(b.v.xyz)*b.v.w+room.state.z;
      let halfLight=abs(u)+abs(v);
      let relative=b.center.xyz-x;
      if(any(relative+extent<min(vec3f(0),p-halfLight)) ||
         any(relative-extent>max(vec3f(0),p+halfLight))){continue;}
      let depth=dot(b.center.xyz-x,b.n.xyz);
      let n=b.n.xyz*sign(depth);
      let h=dot(n,p);
      let slope=abs(dot(n,u))+abs(dot(n,v));
      if(h+slope<=abs(depth)){continue;}
      if(h-slope<=abs(depth)+room.state.z || abs(depth)<=room.state.z){
        result.refine[word]|=bit;
        continue;
      }
      let a=p-u-v;let c=p+u-v;let e=p+u+v;let f=p-u+v;
      let q0=panel_uv(b,x+a*(abs(depth)/dot(n,a)));
      let q1=panel_uv(b,x+c*(abs(depth)/dot(n,c)));
      let q2=panel_uv(b,x+e*(abs(depth)/dot(n,e)));
      let q3=panel_uv(b,x+f*(abs(depth)/dot(n,f)));
      let lo=min(min(q0,q1),min(q2,q3));
      let hi=max(max(q0,q1),max(q2,q3));
      if(any(lo>vec2f(1)) || any(hi<vec2f(-1))){continue;}
      if(b.color.w>0.0 && b.tex_u.w>0.0){result.refine[word]|=bit;continue;}
      var filterColor=vec3f(0);
      if(b.color.w>0.0){filterColor=pane_transmission(b,vec2f(0));}
      if(all(lo>=vec2f(-1)) && all(hi<=vec2f(1))){
        result.tint*=filterColor;
        if(all(result.tint==vec3f(0))){return result;}
        continue;
      }
      let du=(q1-q0)*0.5;
      let dv=(q3-q0)*0.5;
      let diagonal=abs(du.y)+abs(dv.x)<1e-6;
      let swapped=abs(du.x)+abs(dv.y)<1e-6;
      if(slope>1e-6*h || !(diagonal || swapped)){
        result.refine[word]|=bit;
        continue;
      }
      let origin=(q0+q2)*0.5;
      let offset=select(origin.yx,origin,diagonal);
      let scale=select(vec2f(du.y,dv.x),vec2f(du.x,dv.y),diagonal);
      if(any(abs(scale)<vec2f(1e-7))){result.refine[word]|=bit;continue;}
      let l=(-1.0-offset)/scale;
      let r=(1.0-offset)/scale;
      let box=clamp(vec4f(min(l,r),max(l,r)),vec4f(-1),vec4f(1));
      if(any(box.xy>=box.zw) || all(filterColor==vec3f(1))){continue;}
      if(any(result.loss!=vec3f(0))){
        // Cut along both rectangles and apply their filters per patch.
        // Beyond that bound use the original grid for the entire mask,
        // so traversal order never decides which edges get priority.
        if(any(result.extra!=vec4f(0))){
          return Cover(vec3f(1),vec3f(0),vec4f(0),vec4f(0),vec3f(0),mask);
        }
        result.extra=box;
        result.extraLoss=1.0-filterColor;
        continue;
      }
      result.box=box;
      result.loss=1.0-filterColor;
    }
  }
  return result;
}
// Free probes can see a narrow doorway between three opaque panels.
// Return the visible rectangle and one cutout, in light coordinates.
// Negative width leaves non-rectangular projections on the sampled path.
fn probe_opening(x:vec3f,p:vec3f,u:vec3f,v:vec3f,mask:vec2u)->array<vec4f,2> {
  let unknown=array(vec4f(1,1,-1,-1),vec4f(0));
  let full=vec4f(-1,-1,1,1);
  let forward=normalize(cross(u,v))*sign(dot(cross(u,v),p));
  var open=full;
  var cut=vec4f(0);
  var count=0u;
  for(var word=0u;word<2u;word++){
    for(var bits=mask[word];bits!=0u;bits&=bits-1u){
      let b=room.panels[32u*word+firstTrailingBit(bits)];
      let delta=b.center.xyz-x;
      let depth=dot(b.n.xyz,delta);
      let n=b.n.xyz*sign(depth);
      let h=abs(depth);
      if(dot(n,p)+abs(dot(n,u))+abs(dot(n,v))<=h){continue;}
      if(h<=room.state.z || b.color.w>0.0 || dot(p-delta,forward)<=panel_radius(b,forward)+room.state.z){return unknown;}
      // For ray r=p+s*u+t*v, W=dot(n,r) must exceed h. Substituting
      // x+r*h/W in the four edge tests gives linear cuts in (s,t).
      var box=full;
      for(var j=0u;j<5u;j++){
        var plane=n;
        var offset=h;
        if(j>0u){
          let edge=select(b.u,b.v,j>2u);
          let a=select(edge.xyz,-edge.xyz,(j&1u)==0u);
          plane=(edge.w+dot(delta,a))*n-h*a;
          offset=0.0;
        }
        let d=dot(plane,p)-offset;
        let slope=vec2f(dot(plane,u),dot(plane,v));
        let l=box.xy*slope;let r=box.zw*slope;
        if(d+dot(min(l,r),vec2f(1))>=0.0){continue;}
        if(d+dot(max(l,r),vec2f(1))<=0.0){box=vec4f(0);break;}
        let k=u32(slope.y!=0.0);
        if(slope[1u-k]!=0.0 || slope[k]==0.0){return unknown;}
        box[k+select(0u,2u,slope[k]<0.0)]=clamp(-d/slope[k],box[k],box[k+2u]);
      }
      if(any(box.xy>=box.zw)){continue;}
      if(count==3u){return unknown;}
      count++;
      // Each jamb spanning the original light trims an edge inward,
      // independently of the order in which panels were encountered.
      let lo=box.xy==full.xy;
      let hi=box.zw==full.zw;
      let spans=(lo&hi).yx;
      if(any(spans&(lo|hi))){
        open=vec4f(select(open.xy,max(open.xy,box.zw),spans&lo),
          select(open.zw,min(open.zw,box.xy),spans&hi));
        if(any(open.xy>=open.zw)){return array(vec4f(0),vec4f(0));}
      }else{
        if(any(cut!=vec4f(0))){return unknown;}
        cut=box;
      }
    }
  }
  // A lintel can leave a gap on either side. Subtract only the part
  // of its shadow inside the remaining opening.
  return array(open,vec4f(max(open.xy,cut.xy),min(open.zw,cut.zw)));
}
// Preserve the regular two- or four-way subdivision and merge both
// sorted pairs of projected edges. Shared edges enter the grid once.
struct PatchGrid { edge:array<f32,9>, count:u32 }
fn patch_grid(m:u32,a:vec2f,b:vec2f) -> PatchGrid {
  let lo=min(a,b);let hi=max(a,b);
  let cuts=vec4f(lo.x,min(hi.x,lo.y),max(hi.x,lo.y),hi.y);
  var grid:PatchGrid;
  grid.edge[0]=-1.0;
  for(var i=1u;i<=m;i++){
    let end=2.0*f32(i)/f32(m)-1.0;
    for(var j=0u;j<4u;j++){
      if(cuts[j]>grid.edge[grid.count] && cuts[j]<end){
        grid.count++;
        grid.edge[grid.count]=cuts[j];
      }
    }
    grid.count++;
    grid.edge[grid.count]=end;
  }
  return grid;
}
fn incident_patch(p:vec3f,u:vec3f,v:vec3f,n:vec3f) -> Horizon {
  let center=dot(n,p);
  let span=abs(dot(n,u))+abs(dot(n,v));
  if(center<= -span){return Horizon(0.0,p,p);}
  if(center<span){return clipped_flux(p,u,v,n);}
  return Horizon(max(0.0,dot(n,rectangle_flux(p,u,v))),p,p);
}
// Split a finite solid angle across all six cosine hemispheres. The
// signed vector is the difference of the two opposing integrals, so at
// most one horizon clip is needed per axis.
fn angular_flux(p:vec3f,u:vec3f,v:vec3f) -> array<f32,6> {
  let energy=rectangle_flux(p,u,v);
  var weights:array<f32,6>;
  for(var a=0u;a<3u;a++){
    let k=2u*a+u32(energy[a]<0.0);
    var back=0.0;
    if(abs(p[a])<abs(u[a])+abs(v[a])){
      var opposite=vec3f(0);
      opposite[a]=select(-1.0,1.0,energy[a]<0.0);
      back=clipped_flux(p,u,v,opposite).flux;
    }
    weights[k]=abs(energy[a])+back;
    weights[k^1u]=back;
  }
  return weights;
}
// Cache direct irradiance before tracing any paths. All bounces can then
// sample a small bright fixture without waiting for a random ray to hit it.
@compute @workgroup_size(64)
fn area_main(@builtin(global_invocation_id) gid: vec3u) {
  let idx=gid.x;
  let second=gid.y!=0u;
  let end=u32(room.gridMin.w);
  let x=cell_position(idx,end);
  var n=vec3f(0,1,0);
  var face=ROOM_PANELS;
  if(idx<end){face=room.owners[idx/64u];n=room.panels[face].n.xyz;}
  var flux=vec3f(0);
  var direction=vec3f(0);
  var axes:array<vec3f,6>;
  for(var i=0u;i<u32(room.state.x);i++){
    let p=room.panels[i];
    if(p.emission.w<2.0 || i==face){continue;}
    // Only two emitting meshes can split. Their faces are contiguous,
    // including every side of an emissive box.
    if(second!=(room.ambient.w>0.0 && f32(i+1u)>=room.ambient.w)){continue;}
    // The submerged connection to an above-water chart is evaluated
    // through the interface. Don't count the straight segment as well.
    if(room.gridStep.w>0.0 && room.sampling.z>0.0 && face!=ROOM_PANELS && n.y<0.85){
      let pool=room.panels[u32(room.optics.x)-1u];
      if(x.y>pool.center.y+room.state.z*3.0 && p.center.y<pool.center.y &&
        p.center.y>=pool.center.y+pool.n.w && all(abs(panel_uv(pool,p.center.xyz))<=vec2f(1))){continue;}
    }
    let delta=p.center.xyz-x;
    let facing=-dot(p.n.xyz,delta);
    if(abs(facing)<=room.state.z || (facing<0.0 && p.emission.w!=3.0)){continue;}
    // Chart construction sorts the axes by length. Resolve visibility
    // along a fluorescent strip so a post cannot extinguish both ends.
    let pattern=room.charts[i].w;
    let mapped=pattern==1u;
    var emission=p.emission.rgb;
    if(pattern==2u){emission*=room.emissionMaps[i].tiles[0].rgb;}
    let count=select(1u,4u,!mapped && p.v.w>3.0*p.u.w);
    let u=p.u.xyz*p.u.w;
    let v=p.v.xyz*(p.v.w/f32(count));
    var mask=vec2u(0);
    if(idx<end){
      if(room.state.x>2.0){mask=room.links[link_index(face,i)];}
    }
    else{
      // A free probe has no owner chart. Its finite pyramid still
      // supports the same point-level coverage test.
      for(var b=0u;b<u32(room.state.x);b++){
        if(b!=i){mask[b/32u]|=1u<<(b%32u);}
      }
    }
    for(var j=0u;j<count;j++){
      let toLight=delta+v*(2.0*f32(j)+1.0-f32(count));
      if(idx<end && dot(n,toLight)<= -(abs(dot(n,u))+abs(dot(n,v)))){continue;}
      let radiance=emission*wet_filter(x,toLight);
      if(!mapped && idx<end && all(mask==vec2u(0))){
        let full=incident_patch(toLight,u,v,n);
        let rgb=radiance*full.flux;
        flux+=rgb;
        direction+=normalize(full.aim)*power(rgb);
        continue;
      }
      var cover=coverage(x,toLight,u,v,mask);
      if(all(cover.tint==vec3f(0))){continue;}
      var origin=toLight;
      var span=vec2f(1);
      if(idx>=end && !mapped && any(cover.refine!=vec2u(0)) && all(cover.loss==vec3f(0))){
        let pair=probe_opening(x,toLight,u,v,cover.refine);
        let open=pair[0];
        if(open.z>=open.x){
          if(any(open.xy>=open.zw)){continue;}
          let center=(open.xy+open.zw)*0.5;
          origin+=u*center.x+v*center.y;
          span=(open.zw-open.xy)*0.5;
          cover.box=pair[1];
          cover.loss=vec3f(1);
          cover.refine=vec2u(0);
        }
      }
      let halfSize=(cover.box.zw-cover.box.xy)*0.5;
      let mid=(cover.box.xy+cover.box.zw)*0.5;
      let shadowCenter=toLight+u*mid.x+v*mid.y;
      let source=radiance*cover.tint;
      let refine=mapped || any(cover.refine!=vec2u(0)) || any(cover.extra!=vec4f(0));
      if(!refine && idx<end){
        let full=incident_patch(toLight,u,v,n);
        if(full.flux<=0.0){continue;}
        var received=source*full.flux;
        var axis=normalize(full.aim)*power(received);
        if(all(halfSize>vec2f(0))){
          let shadow=incident_patch(shadowCenter,u*halfSize.x,v*halfSize.y,n);
          let lost=source*cover.loss*min(full.flux,shadow.flux);
          received-=lost;
          axis-=normalize(shadow.aim)*power(lost);
        }
        flux+=received;
        direction+=axis*min(1.0,power(received)/max(length(axis),1e-12));
      }else if(!refine){
        let full=angular_flux(origin,u*span.x,v*span.y);
        var lost:array<f32,6>;
        if(all(halfSize>vec2f(0))){
          lost=angular_flux(shadowCenter,u*halfSize.x,v*halfSize.y);
        }
        for(var k=0u;k<6u;k++){
          let remaining=max(0.0,full[k]-lost[k]);
          // Coincident spherical edges can differ by a few ulps. A
          // fully masked lobe must not glow behind a very bright source.
          let clear=select(remaining,0.0,remaining<=full[k]*2e-6);
          axes[k]+=source*mix(vec3f(full[k]),vec3f(clear),cover.loss);
        }
      }else{
        let m=select(2u,4u,pattern!=0u || (idx<end && room.sampling.y>=8.0 && count==1u));
        let xs=patch_grid(m,cover.box.xz,cover.extra.xz);
        let ys=patch_grid(m,cover.box.yw,cover.extra.yw);
        for(var q=0u;q<xs.count*ys.count;q++){
          let ix=q%xs.count;let iy=q/xs.count;
          let lo=vec2f(xs.edge[ix],ys.edge[iy]);
          let hi=vec2f(xs.edge[ix+1u],ys.edge[iy+1u]);
          let inside=all(lo>=cover.box.xy) && all(hi<=cover.box.zw);
          let overlap=all(lo>=cover.extra.xy) && all(hi<=cover.extra.zw);
          let loss=select(vec3f(0),cover.loss,inside);
          let extraLoss=select(vec3f(0),cover.extraLoss,overlap);
          let center=(lo+hi)*0.5;let size=(hi-lo)*0.5;
          var light=source*((1.0-loss)*(1.0-extraLoss));
          if(mapped){
            // The shadow cuts subdivide, but never straddle, the 4x4 cells.
            let cell=min(vec2u((center+1.0)*2.0),vec2u(3));
            light*=room.emissionMaps[i].tiles[4u*cell.y+cell.x].rgb;
          }
          if(all(light==vec3f(0))){continue;}
          let aim=toLight+u*center.x+v*center.y;
          let du=u*size.x;let dv=v*size.y;
          if(idx<end){
            let tile=incident_patch(aim,du,dv,n);
            if(tile.flux<=0.0){continue;}
            let rgb=light*link_visibility(x,tile.aim,cover.refine)*tile.flux;
            flux+=rgb;
            direction+=normalize(tile.aim)*power(rgb);
            continue;
          }
          // Clip inside each patch before testing the ray so light
          // above a partition cannot bleed into the lower probe lobe.
          let incoming=light*link_visibility(x,aim,cover.refine);
          let energy=rectangle_flux(aim,du,dv);
          for(var a=0u;a<3u;a++){
            let k=2u*a+u32(energy[a]<0.0);
            if(abs(aim[a])<abs(du[a])+abs(dv[a])){
              var opposite=vec3f(0);
              opposite[a]=select(-1.0,1.0,energy[a]<0.0);
              let clip=clipped_flux(aim,du,dv,opposite);
              axes[k]+=(abs(energy[a])+clip.flux)*light*link_visibility(x,clip.other,cover.refine);
              if(clip.flux>0.0){axes[k^1u]+=clip.flux*light*link_visibility(x,clip.aim,cover.refine);}
            }else{axes[k]+=abs(energy[a])*incoming;}
          }
        }
      }
    }
  }
  // The three signed bytes fit exactly in a float. No NaN bit patterns.
  let axis=direction/max(power(flux),1e-7);
  if(idx<end){
    let packed=f32(pack4x8snorm(vec4f(axis,0)));
    if(second){room.solar[idx].sky=flux;room.solar[idx].axis=packed;}
    else{room.panelFlux[idx]=vec4f(flux,packed);}
  }else{
    for(var k=0u;k<6u;k++){
      let slot=(idx-end)*6u+k;
      if(second){room.secondAxes[slot]=axes[k];}
      else{room.panelAxes[slot]=vec4f(axes[k],0);}
    }
  }
}
// Find the exit point on calm water by equating the optical tangents
// on both sides of the interface. Cache visibility and the finite source
// solid angle on the receiving chart. Waves redistribute this light later.
fn submerged_return(pool:Panel,id:u32,lamp:Panel,x:vec3f,n:vec3f,height:f32) -> vec3f {
  let depth=pool.center.y-lamp.center.y;
  if(depth<=room.state.z || depth> -pool.n.w || any(abs(panel_uv(pool,lamp.center.xyz))>vec2f(1))){return vec3f(0);}
  let delta=x.xz-lamp.center.xz;
  let run=length(delta);
  var lo=0.0;
  var hi=min(run,1.14*depth);
  for(var k=0;k<8;k++){
    let a=0.5*(lo+hi);
    let b=run-a;
    if(1.333*a*length(vec2f(b,height))<b*length(vec2f(a,depth))){lo=a;}else{hi=a;}
  }
  let offset=delta*(0.5*(lo+hi)/max(run,1e-6));
  let wet=vec3f(offset.x,depth,offset.y);
  let exitPoint=lamp.center.xyz+wet;
  let uv=panel_uv(pool,exitPoint);
  if(any(abs(uv)>=vec2f(1))){return vec3f(0);}
  let air=exitPoint-x;
  let incident=normalize(wet);
  let outgoing=normalize(air);
  let cosine=dot(lamp.n.xyz,incident);
  let facing=select(max(0.0,cosine),abs(cosine),lamp.emission.w==3.0)*max(0.0,dot(n,outgoing));
  if(facing<=0.0){return vec3f(0);}
  let visibility=room_visibility(x,outgoing,length(air)-room.state.z)*
    room_visibility(lamp.center.xyz,incident,length(wet)-room.state.z);
  let area=4.0*lamp.u.w*lamp.v.w;
  let span=length(wet)+1.333*length(air);
  // For authored water room_visibility already filtered the wet leg.
  var trans=vec3f(1);
  if(room.medium.w==0.0){trans=exp(-vec3f(0.36,0.08,0.06)*length(wet)*5.0/max(pool.u.w,pool.v.w));}
  var emission=lamp.emission.rgb;
  if(room.charts[id].w==2u){
    emission*=room.emissionMaps[id].tiles[0].rgb;
  }else if(room.charts[id].w==1u){
    var mean=vec3f(0);
    for(var j=0u;j<16u;j++){mean+=room.emissionMaps[id].tiles[j].rgb;}
    emission*=mean*0.0625;
  }
  return emission*trans*visibility*(facing*area/(area+span*span)*smoothstep(0.0,0.24,-outgoing.y));
}
// Integrate the upper parts of the visible windows in the virtual room
// reflected below the pool. Store both incoming color and the centroid of
// the illuminated footprint. Only wave focusing changes after the bake.
fn window_bounce(idx:u32,x:vec3f,n:vec3f) -> vec4f {
  if(ROOM_WET_CELLS==1u || room.optics.x==0.0 || room.gridStep.w==0.0){return vec4f(0);}
  let pool=room.panels[u32(room.optics.x)-1u];
  let height=x.y-pool.center.y;
  var transmitted=vec3f(0);
  room.waterLight[idx+ROOM_WET_CELLS/2u]=vec4f(0);
  if(height<room.state.z*3.0){return vec4f(0);}
  var sum=vec3f(0);
  var center=vec2f(0);
  let image=x-vec3f(0,2.0*height,0);
  for(var i=0u;i<u32(room.state.x);i++){
    let pane=room.panels[i];
    if(room.sampling.z>0.0 && pane.emission.w>=2.0){
      transmitted+=submerged_return(pool,i,pane,x,n,height);
    }
    if(pane.color.w<=0.0 || pane.n.w<0.0){continue;}
    let above=vec3f(0,1,0)-pane.n.xyz*pane.n.y;
    let top=abs(dot(above,pane.u.xyz))*pane.u.w+abs(dot(above,pane.v.xyz))*pane.v.w;
    // Long clerestories occupy a range of azimuths. Their far end can
    // illuminate the ceiling even when the centre ray misses the pool.
    let count=select(1u,5u,pane.v.w>2.0*pane.u.w && abs(pane.v.y)<0.25);
    for(var j=0u;j<count;j++){
      let along=(2.0*f32(j)+1.0)/f32(count)-1.0;
      let source=pane.center.xyz+above*top*0.65+along*pane.v.xyz*pane.v.w;
      if(source.y<=pool.center.y+room.state.z){continue;}
      let delta=source-image;
      let incoming=normalize(delta);
      let down=incoming*vec3f(1,-1,1);
      let facing=dot(n,down);
      if(facing<=0.0){continue;}
      let t=height/incoming.y;
      let entry=x+down*t;
      let uv=panel_uv(pool,entry);
      let margin=1.0-max(abs(uv.x),abs(uv.y));
      if(margin<=0.0){continue;}
      let visibility=room_visibility(x,down,t-room.state.z)*room_visibility(entry,incoming,1e8);
      let aperture=4.0*pane.u.w*pane.v.w*abs(dot(pane.n.xyz,incoming));
      let weight=aperture/(dot(delta,delta)*f32(count)+aperture);
      let sky=filtered_sky(incoming,0.1,true);
      let halo=room.sunlight.rgb*pow(saturate(dot(incoming,room.sun.xyz)),8.0)*0.35;
      let energy=(sky+halo)*visibility*(weight*facing*smoothstep(0.0,0.19,margin));
      center+=uv*power(energy);
      sum+=energy;
    }
  }
  // Two 12-bit coordinates are exactly representable in a float.
  room.waterLight[idx+ROOM_WET_CELLS/2u]=vec4f(transmitted,0);
  let pos=vec2u(0.5+4095.0*saturate(center*(0.5/max(power(sum),1e-6))+0.5));
  return vec4f(sum,f32(pos.x+4096u*pos.y));
}
// A complete axis cut only needs one coordinate. For partial, oblique or
// overlapping cuts keep all candidate faces in two exact 24-bit integers
// in the same slot. The maximum room has 48 panels, including glass.
fn cell_separators(k:u32,low:vec3f) -> vec4f {
  let ijk=vec3u(k%${NX}u,(k/${NX}u)%${NY}u,k/${SLICE}u);
  if(any(ijk+1u>=vec3u(probe_size))){return vec4f(0);}
  let high=probe_position(vec3f(ijk+1u));
  // Clamped receivers can lie between the last probe and the room wall.
  // Include that strip in the candidate search on each outer face. Only
  // cuts strictly between probe centres can still use the axis shortcut.
  let start=select(low,room.gridMin.xyz,ijk==vec3u(0));
  let end=select(high,room.gridMin.xyz+probe_size*room.gridStep.xyz,ijk+2u==vec3u(probe_size));
  let half_size=(end-start)*0.5;
  let mid=start+half_size;
  var cut=vec3f(0);
  var mask=0u;
  var candidates=vec2u(0);
  var partial=false;
  for(var j=0u;j<u32(room.state.x);j++){
    let p=room.panels[j];
    if(p.color.w>0.0){continue;}
    let normal=abs(p.n.xyz);
    let delta=mid-p.center.xyz;
    if(abs(dot(delta,p.n.xyz))>dot(half_size,normal)+room.state.z){continue;}
    let extent=vec2f(dot(half_size,abs(p.u.xyz)),dot(half_size,abs(p.v.xyz)));
    let offset=abs(vec2f(dot(delta,p.u.xyz),dot(delta,p.v.xyz)));
    let size=vec2f(p.u.w,p.v.w);
    if(any(offset>size+extent+room.state.z)){continue;}
    candidates[j/24u]|=1u<<(j%24u);
    let axis=select(select(2u,1u,normal.y>0.99999),0u,normal.x>0.99999);
    let d=p.center[axis];
    if(normal[axis]<0.99999 || normal[(axis+1u)%3u]+normal[(axis+2u)%3u]>1e-6 ||
       d<=low[axis]+room.state.z || d>=high[axis]-room.state.z || any(offset+extent>size)){
      partial=true;continue;
    }
    let bit=1u<<axis;
    if((mask&bit)!=0u && cut[axis]!=d){partial=true;}
    cut[axis]=d;mask|=bit;
  }
  if(partial){return vec4f(vec2f(candidates),0,-1);}
  return vec4f(cut,f32(mask));
}
// A shorter dispatch skips one contiguous run of already complete charts.
// Keep the physical indices for both chart sampling and probe seeds.
fn bake_index(i:u32,total:u32,groups:u32)->u32 {
  let gap=total-64u*groups;
  return i+select(0u,gap,i>=u32(room.probeHi.w));
}
@compute @workgroup_size(64)
fn bake_main(@builtin(global_invocation_id) gid: vec3u,@builtin(num_workgroups) groups:vec3u) {
  let end=u32(room.gridMin.w);
  let idx=bake_index(gid.x,end+ROOM_PROBES,groups.x);
  let probe=idx>=end;
  let x=cell_position(idx,end);
  var n=vec3f(0,1,0);
  if(!probe){n=room.panels[room.owners[idx/64u]].n.xyz;}
  let areaActive=room.sky.w>=2.0;
  let split=ROOM_MIXED && room.ambient.w>0.0;
  let exposure=select(room.sampling.w,1.0,split);
  let prior=room.state.y;
  if(prior>=0.0){
    var wear=vec2f(room.cells[idx].sky.w,room.cells[idx].bounce.w);
    if(prior==0.0){
      wear=vec2f(0);
      if(probe){room.chartMoment[idx]=cell_separators(idx-end,x);}
      if(ROOM_WET_CELLS>1u && !probe){room.waterLight[idx]=window_bounce(idx,x,n);}
      if(!probe && abs(n.y)<0.15 && room.panels[room.owners[idx/64u]].color.w==0.0){wear=runoff(x,n);}
    }
    var sky=vec3f(0);
    var indirect=vec3f(0);
    var moment=vec4f(0);
    var lobes:array<vec4f,6>;
    // In dry mixed rooms the same path carries two independent radiance
    // sums. Normalize only the sun and its inferred sky to the bake power.
    var solar=vec3f(0);
    var solarSky=vec3f(0);
    var solarMoment=vec4f(0);
    var solarAxes:array<vec3f,6>;
    let rays=u32(room.sampling.y);
    var partner=ROOM_PANELS;
    var baseline=vec3f(0);
    var secondBaseline=vec3f(0);
    var form=0.0;
    if(areaActive && !probe && room.state.x>2.0){
      let id=room.owners[idx/64u];
      let other=room.pairs[id].partner;
      if(other<ROOM_PANELS && room.pairs[other].partner==id &&
         (any(room.pairs[other].minimum>vec3f(0)) || any(room.pairs[other].second>vec3f(0)))){
        partner=other;
        baseline=room.pairs[other].minimum;
        secondBaseline=room.pairs[other].second;
        let p=room.panels[other];
        if(prior==0.0){
          form=saturate(dot(n,rectangle_flux(p.center.xyz-x,p.u.xyz*p.u.w,p.v.xyz*p.v.w)));
        }else{form=room.radiance[idx].w;}
        let reflectance=min(p.color.rgb,vec3f(0.88));
        indirect=baseline*reflectance*(0.82*form*f32(rays));
        if(split){solar=secondBaseline*reflectance*(0.82*form*f32(rays));}
      }
    }
    var frame:mat3x3f;
    var block:vec2u;
    let guide=sky_guide(n,probe);
    let guided=guide.a.w>0.0;
    let shift=select(2u,1u,rays==2u);
    var skyBlock:vec2u;
    if(guided){skyBlock=chart_block(idx*15731u+8123u,u32(prior)>>shift);}
    if(probe){frame=probe_frame(idx*15731u+(u32(prior)&~7u)*19260817u);}
    else if(!guided){block=chart_block(idx*15731u,u32(prior));}
    for(var j=0u;j<rays;j++){
      let seed=idx*15731u+(u32(prior)+j)*19260817u;
      let k=(u32(prior)+j)&7u;
      var origin=x;
      var d:vec3f;
      var weight=1.0;
      if(guided){
        // One ray in four (one in two for dense batches) samples the cap.
        let stride=1u<<shift;
        let aim=(k & (stride-1u))==0u;
        if(aim){
          let pair=chart_sample(skyBlock,((u32(prior)+j)>>shift)&7u);
          d=cap_ray(guide,pair);
          if(!probe && dot(n,d)<=0.0){continue;}
        }else if(probe){
          // Keep the unguided sphere samples balanced. Six directions
          // form an octahedron, four a tetrahedron, in the rotated frame.
          if(stride==4u){d=frame[(k&3u)-1u]*select(1.73205081,-1.73205081,k>=4u);}
          else{d=probe_ray(frame,array<u32,4>(0u,3u,5u,6u)[k>>1u]);}
        }else{
          // Compact the cosine sequence. Replacing every fourth index
          // in place would leave the same angular strata empty forever.
          let sample=u32(prior)+j;
          let ordinal=sample-(sample>>shift)-1u;
          if(j==1u || (ordinal&7u)==0u){block=chart_block(idx*15731u,ordinal);}
          d=cosine_ray(n,chart_sample(block,ordinal&7u));
        }
        let q=1.0/f32(stride);
        // Target density times 2*pi for the cosine hemisphere or sphere.
        let pdf=select(2.0*max(dot(n,d),0.0),0.5,probe);
        weight=sky_weight(guide,d,aim,pdf,q);
      }else if(probe){d=probe_ray(frame,k);}
      else{d=cosine_ray(n,chart_sample(block,k));}
      let initial=d;
      let before=sky+indirect;
      let sunBefore=solar+solarSky;
      var throughGlass=true;
      var aperture=0.0;
      var throughput=vec3f(weight);
      var pathWeight=weight;
      var areaGain=1.0;
      var removed=vec3f(0);
      var secondRemoved=vec3f(0);
      var b=0u;
      // Crossing a pane is transmission, not a diffuse bounce. Bound the
      // path separately to avoid infinite loops through coincident glass.
      for(var segment=0u;segment<12u;segment++){
        let h=room_hit(origin,d,1e8);
        if(ROOM_WET_CELLS>1u && room.medium.w!=0.0){
          throughput*=wet_filter(origin,d*min(h.t,8.0*room.bounds.w));
          if(all(throughput==vec3f(0))){break;}
        }
        if(h.id<0){
          // A sunlit translucent pane is a broad source. Only add its
          // scattered component for rays that actually reach the outdoors.
          let scatter=room.sunlight.rgb*(0.31830989*aperture);
          var incoming:vec3f;
          if(ROOM_MIXED){
            var sun=scatter;
            if(room.exterior[0].w==0.0){
              let factor=0.38+0.62*max(0.0,d.y);
              incoming=analytic_sky(room.ambient.rgb,d,factor);
              sun+=room.sunlight.rgb*vec3f(0.085,0.15,0.31)*factor;
            }else{incoming=outdoor_light(d);}
            // Route the unattenuated source first. Both fields share the
            // same path and must apply its glass and diffuse losses once.
            if(room.ambient.w<0.0){sun+=incoming;incoming=vec3f(0);}
            incoming*=throughput;
            if(throughGlass){solarSky+=sun*throughput;}else{solar+=sun*throughput;}
          }else{incoming=(outdoor_light(d)+scatter)*throughput;}
          if(throughGlass){sky+=incoming;}else{indirect+=incoming;}
          break;
        }
        let p=room.panels[h.id];
        origin+=h.t*d;
        if(p.color.w>0.0){
          // A specular interface redirects the sunlight. A diffuse pane
          // scatters it. Counting the pool as a glowing skylight washes
          // out everything below the surface, even in a shaded room.
          if(p.n.w>=0.0){aperture=max(aperture,abs(dot(room.sun.xyz,p.n.xyz))*(1.0-p.color.w));}
          if(p.n.w<0.0 && d.y>0.0){
            // A submerged path can only see the air inside Snell's window.
            // Continue internal reflections and attenuate the wet segment.
            let exit=refract(d,vec3f(0,-1,0),1.333);
            if(room.medium.w==0.0){throughput*=exp(-vec3f(0.31,0.064,0.043)*h.t*(5.0/max(p.u.w,p.v.w)));}
            if(dot(exit,exit)<0.5){
              d.y=-d.y;
              origin+=d*room.state.z;
              continue;
            }
            d=exit;
          }
          throughput*=pane_transmission(p,h.uv);
          if(all(throughput==vec3f(0))){break;}
          origin+=d*room.state.z;
          continue;
        }
        let normal=faceForward(p.n.xyz,d,p.n.xyz);
        aperture=0.0;
        throughGlass=false;
        origin+=room.state.z*normal;
        let texel=panel_map(p,h.uv).rgb;
        let albedo=texel*p.color.rgb;
        // A direct hit on an area source is accounted for by the explicit
        // connection above. Never add its full radiance a second time.
        if(p.emission.w<2.0){
          indirect+=throughput*panel_emission(u32(h.id),p,h.uv,false,vec2f(0),texel);
        }
        throughput*=min(albedo,vec3f(0.88));
        // Emission has already been collected. An absorbing hit cannot
        // contribute either a direct shadow ray or a later bounce.
        if(all(throughput==vec3f(0))){break;}
        if(areaActive && dot(normal,p.n.xyz)>0.0){
          let chart=room.charts[h.id];
          let cell=vec2u(chart_coord(chart,h.uv)+0.5);
          // Limit white-room washout from repeated panel bounces without
          // changing the energy of unrelated daylight paths.
          areaGain*=0.82;
          let targetCell=chart_index(chart,cell);
          var received=room.panelFlux[targetCell].rgb;
          var otherReceived=vec3f(0);
          if(split){otherReceived=room.solar[targetCell].sky;}
          if(segment==0u && u32(h.id)==partner){
            received-=baseline;
            removed=throughput*areaGain*baseline;
            if(split){
              otherReceived-=secondBaseline;
              secondRemoved=throughput*areaGain*secondBaseline;
            }
          }
          indirect+=throughput*areaGain*received;
          if(split){solar+=throughput*areaGain*otherReceived;}
        }
        let direct=throughput*direct_sun(origin,normal)*0.31830989;
        if(ROOM_MIXED){solar+=direct;}else{indirect+=direct;}
        b++;
        if(b==5u || max(throughput.x,max(throughput.y,throughput.z))<0.015*pathWeight){break;}
        let bounceSeed=seed+1471u*b;
        let pair=vec2f(scramble(bounceSeed),scramble(bounceSeed+3217u));
        let local=sky_guide(normal,false);
        if(local.a.w>0.0){
          let q=room.skyChance[h.id];
          let aim=pair.x<q;
          if(aim){
            d=cap_ray(local,vec2f(min(1.0,pair.x/q),pair.y));
          }else{
            d=cosine_ray(normal,vec2f((pair.x-q)/(1.0-q),pair.y));
          }
          // Keep earlier bounces. This draw has zero density under the
          // target cosine, so it ends the path without a replacement.
          let cosine=dot(normal,d);
          if(cosine<=0.0){break;}
          let w=sky_weight(local,d,aim,2.0*cosine,q);
          throughput*=w;
          // Keep the cutoff in physical reflectance units. Probe lobes
          // are normalized with the first direction's weight alone.
          pathWeight*=w;
        }else{d=cosine_ray(normal,pair);}
      }
      // Preserve the sampled angular moment, including the component
      // integrated analytically for scalar irradiance.
      let light=max(vec3f(0),sky+indirect-before+removed);
      let sunPath=max(vec3f(0),solar+solarSky-sunBefore+secondRemoved)/exposure;
      if(ROOM_MIXED){solarMoment+=vec4f(initial,1.0)*power(sunPath);}
      moment+=vec4f(initial,1.0)*power(light);
      if(probe){
        // Six overlapping cosine-power lobes retain directional color.
        // Use the paths already traced for diffuse, with no second bake.
        let w2=initial*initial;
        for(var axis=0u;axis<3u;axis++){
          let k=2u*axis+select(0u,1u,initial[axis]<0.0);
          lobes[k]+=vec4f(light,weight)*w2[axis]*w2[axis];
          if(ROOM_MIXED){solarAxes[k]+=sunPath*w2[axis]*w2[axis];}
        }
      }
    }
    // A gain change during convergence must leave every sample in the
    // original exposure. Keep geometric weights and wear unscaled.
    if(!ROOM_MIXED && room.sampling.w!=1.0){
      sky/=room.sampling.w;indirect/=room.sampling.w;moment/=room.sampling.w;
      if(probe){
        for(var k=0u;k<6u;k++){lobes[k]=vec4f(lobes[k].rgb/room.sampling.w,lobes[k].w);}
      }
    }
    // With only a local beam the stochastic sums are exactly zero.
    // Still initialize the charts and clear any old probe lighting.
    let count=max(1.0,prior+f32(rays));
    let denom=1.0/count;
    // The resolve dispatch writes filtered RGB for these charts. Leave
    // the raw sums and reciprocal form factor available for continuation.
    let resolve=!probe && (room.exterior[0].w>0.0 || (areaActive && room.state.x>2.0));
    if(ROOM_MIXED){
      // In a split bake sky and axis are immutable source data read by
      // other invocations. Never replace the entire struct here.
      var a=vec3f(0);
      if(!split){
        a=(room.solar[idx].sky*prior+solarSky/exposure)*denom;
        room.solar[idx].sky=a;
      }
      let b=(room.solar[idx].bounce*prior+solar/exposure)*denom;
      room.solar[idx].bounce=b;
      room.solar[idx].moment=(room.solar[idx].moment*prior+solarMoment)*denom;
      if(!resolve){room.solar[idx].resolved=a+b;}
    }
    room.cells[idx].sky=vec4f((room.cells[idx].sky.rgb*prior+sky)*denom,wear.x);
    room.cells[idx].bounce=vec4f((room.cells[idx].bounce.rgb*prior+indirect)*denom,wear.y);
    if(!resolve){room.radiance[idx]=vec4f(room.cells[idx].sky.rgb+room.cells[idx].bounce.rgb,form);}
    else if(prior==0.0){room.radiance[idx].w=form;}
    if(!probe){
      room.chartMoment[idx]=(room.chartMoment[idx]*prior+moment)*denom;
    }else{
      room.moment[idx-end]=(room.moment[idx-end]*prior+moment)*denom;
      // These stores are independent. In ascending order Metal 3 can
      // retain the previous -Z lobe across interleaved room readbacks.
      for(var iter=0u;iter<6u;iter++){
        let k=5u-iter;
        let slot=6u*(idx-end)+k;
        // Normalize once per bake. The confidence floor belongs only to
        // sampled paths. The panel integral is known even with zero hits.
        var panel=vec3f(0);
        if(areaActive){panel=room.panelAxes[slot].rgb;}
        var paths=lobes[k];
        if(prior>0.0){
          // A panel edit restarts the bake, so the prior direct term is
          // identical. Recover just the weighted path sum before merging.
          let old=room.lobes[slot];
          paths+=vec4f((old.rgb-panel)*max(old.w,0.02*prior),old.w);
        }
        let confidence=max(paths.w,0.02*count);
        if(ROOM_MIXED){
          let old=room.lobes[slot].w;
          let weight=select(0.0,max(old,0.02*prior),prior>0.0);
          var second=vec3f(0);
          if(split){second=room.secondAxes[slot];}
          room.solarAxes[slot]=second+((room.solarAxes[slot]-second)*weight+solarAxes[k])/confidence;
        }
        room.lobes[slot]=vec4f(panel+paths.rgb/confidence,paths.w);
        ${filteredProbes?`
        // Six Z slabs share one binding. The source remains f32 for
        // continued accumulation and for out-of-range interpolation.
        let i=idx-end;
        let pos=vec3u(i%${NX}u,(i/${NX}u)%${NY}u,i/${SLICE}u+k*${NZ}u);
        store_axis(pos,room.lobes[slot].rgb);
        if(ROOM_MIXED){store_axis(pos+vec3u(${NX}u,0,0),room.solarAxes[slot]);}`:""}
      }
    }
  }
  if((u32(room.sky.w)&1u)==0u){return;}
  // Check both sides of the transport path. An emitter can be in the
  // beam yet hidden from the receiver by a partition.
  var lamp=vec3f(0);
  var incident=vec4f(0);
  // A panel-only room can use the direct slot without a second fetch.
  // In a mixed room it must hold just the scalable beam response.
  if(areaActive && room.lamp.w<=0.0 && !probe){lamp=room.panelFlux[idx].rgb;}
  if(room.lamp.w>0.0){
    for(var i=0u;i<${PATCHES}u;i++){
      let e=room.emitters[i];
      let r2=e.hit.w;
      if(r2<=0.0){continue;}
      let delta=e.hit.xyz-x;
      let dist=max(length(delta),room.state.z);
      let l=delta/dist;
      let facing=select(dot(n,l),0.25,probe);
      let f=max(dot(e.normal.xyz,-l),0.0)*r2/max(dist*dist+r2,1e-6);
      if(f>0.0 && facing>0.0){
        let incoming=e.radiance.rgb*f*room_visibility(x,l,dist-room.state.z);
        lamp+=incoming*facing;
        // Measure spread before the receiver cosine so a grazing patch
        // cannot make two broad sources look like one focused beam.
        incident+=vec4f(l,1)*power(incoming);
      }
    }
  }
  let axis=lamp_axis(incident);
  room.cells[idx].lamp=vec4f(lamp,f32(pack4x8snorm(vec4f(axis,0))));
}
// Resolve from immutable accumulators. Chart dimensions are multiples of
// eight. Each group shares a one-texel border. The 64 overlapping filters
// load 100 cells and clamp coordinates at the edges of the face.
var<workgroup> tile_bounce:array<vec3f,100>;
var<workgroup> tile_sky:array<vec3f,100>;
var<workgroup> tile_sun:array<vec3f,100>;
@compute @workgroup_size(64)
fn resolve_main(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32,
                @builtin(num_workgroups) groups:vec3u) {
  let start=bake_index(64u*group.x,u32(room.gridMin.w),groups.x);
  let c=room.charts[room.owners[start/64u]];
  let tile=(start-c.z)/64u;
  let across=c.x/8u;
  let origin=8u*vec2u(tile%across,tile/across);
  let panorama=room.exterior[0].w>0.0;
  for(var j=lane;j<100u;j+=64u){
    let q=vec2i(origin+vec2u(j%10u,j/10u))-1;
    let k=chart_index(c,vec2u(clamp(q,vec2i(0),vec2i(c.xy)-1)));
    tile_bounce[j]=room.cells[k].bounce.rgb;
    if(panorama){tile_sky[j]=room.cells[k].sky.rgb;}
    if(ROOM_MIXED){
      tile_sun[j]=room.solar[k].bounce+select(vec3f(0),room.solar[k].sky,panorama);
    }
  }
  workgroupBarrier();
  let xy=vec2u(lane%8u,lane/8u);
  let idx=chart_index(c,origin+xy);
  let first=xy.y*10u+xy.x;
  var sum=vec3f(0);
  var daylight=vec3f(0);
  var sunSum=vec3f(0);
  for(var y=0u;y<3u;y++){
    for(var x=0u;x<3u;x++){
      let k=first+10u*y+x;
      let weight=select(1.0,2.0,x==1u)*select(1.0,2.0,y==1u);
      sum+=tile_bounce[k]*weight;
      if(ROOM_MIXED){sunSum+=tile_sun[k]*weight;}
      if(panorama){daylight+=tile_sky[k]*weight;}
    }
  }
  room.radiance[idx]=vec4f(sum/16.0+select(room.cells[idx].sky.rgb,daylight/16.0,panorama),room.radiance[idx].w);
  if(ROOM_MIXED){room.solar[idx].resolved=sunSum/16.0+select(room.solar[idx].sky,vec3f(0),panorama || room.ambient.w>0.0);}
}
`;

// Early HDR bounces use a separable 9x9 tent in place of the regular
// resolve. The 8x8 group shares a four-texel border within this face.
// Two 16x16 tiles, the three 8x16 row buffers and tile_sun fit in 16 KiB.
const HDR_PREVIEW_BYTES=2*256*16+128*(16+16+8)+100*16;
const HDR_PREVIEW_SAMPLES=128;
const hdrResolve=/* wgsl */ `
var<workgroup> hdr_bounce:array<vec3f,256>;
var<workgroup> hdr_sky:array<vec3f,256>;
var<workgroup> bounce_rows:array<vec4f,128>;
var<workgroup> sky_rows:array<vec4f,128>;
var<workgroup> sky_support:array<vec2f,128>; // lit weight and minimum luminance
@compute @workgroup_size(64)
fn resolve_hdr(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
  // A sky lights every chart. Bakes that skip completed faces have no sky.
  let start=64u*group.x;
  let c=room.charts[room.owners[group.x]];
  let tile=(start-c.z)/64u;
  let across=c.x/8u;
  let origin=8u*vec2u(tile%across,tile/across);
  let samples=room.state.y+room.sampling.y;
  let bright=room.exterior[3].w>0.0 && samples<64.0;
  // With independently dimmable panels the sky lives in the second field.
  let second=ROOM_MIXED && room.ambient.w<0.0;
  for(var j=lane;j<256u;j+=64u){
    let offset=vec2i(vec2u(j%16u,j/16u))-4;
    let q=vec2i(origin)+offset;
    let k=chart_index(c,vec2u(clamp(q,vec2i(0),vec2i(c.xy)-1)));
    if(second){
      hdr_bounce[j]=room.solar[k].bounce;
      hdr_sky[j]=room.solar[k].sky;
    }else{
      hdr_bounce[j]=room.cells[k].bounce.rgb;
      hdr_sky[j]=room.cells[k].sky.rgb;
    }
    // Keep the other source on its original one-texel border.
    let p=offset+1;
    if(ROOM_MIXED && all(p>=vec2i(0)) && all(p<vec2i(10))){
      let i=p.y*10+p.x;
      if(second){
        tile_sun[i]=room.cells[k].bounce.rgb+room.cells[k].sky.rgb;
      }else{
        tile_sun[i]=room.solar[k].bounce+room.solar[k].sky;
      }
    }
  }
  workgroupBarrier();
  // The fourth components carry the sky's second luminance moment
  // and its first horizontal moment, with no extra workgroup storage.
  for(var row=lane;row<128u;row+=64u){
    let base=(row/8u)*16u+row%8u;
    var h=vec4f(0);
    var sky=vec4f(0);
    var hits=0.0;
    var low=1e30;
    for(var x=0u;x<9u;x++){
      let dx=f32(x)-4.0;
      let w=5.0-abs(dx);
      h+=vec4f(hdr_bounce[base+x],0)*w;
      if(bright){
        let s=hdr_sky[base+x];
        let l=power(s);
        hits+=select(0.0,w,l>0.0);
        low=min(low,l);
        sky+=vec4f(s,l*dx)*w;
        h.w+=l*l*w;
      }
    }
    bounce_rows[row]=h;
    if(bright){sky_rows[row]=sky;sky_support[row]=vec2f(hits,low);}
  }
  workgroupBarrier();
  let xy=vec2u(lane%8u,lane/8u);
  let idx=chart_index(c,origin+xy);
  let first=xy.y*10u+xy.x;
  let corner=(xy.y+3u)*16u+xy.x+3u;
  var visible=0.0;
  var sum=vec3f(0);
  var daylight=vec3f(0);
  var sunSum=vec3f(0);
  for(var y=0u;y<3u;y++){
    for(var x=0u;x<3u;x++){
      let k=corner+16u*y+x;
      let weight=select(1.0,2.0,x==1u)*select(1.0,2.0,y==1u);
      sum+=hdr_bounce[k]*weight;
      daylight+=hdr_sky[k]*weight;
      if(bright && any(hdr_sky[k]>vec3f(0))){visible+=weight;}
      if(ROOM_MIXED){sunSum+=tile_sun[first+10u*y+x]*weight;}
    }
  }
  var v=vec4f(0);
  var sky=vec4f(0);
  var vertical=0.0;
  var hits=0.0;
  var darkest=1e30;
  for(var y=0u;y<9u;y++){
    let dy=f32(y)-4.0;
    let w=5.0-abs(dy);
    v+=bounce_rows[lane+8u*y]*w;
    if(bright){
      let s=sky_rows[lane+8u*y];
      sky+=s*w;
      vertical+=power(s.rgb)*dy*w;
      let support=sky_support[lane+8u*y];
      hits+=support.x*w;
      darkest=min(darkest,support.y);
    }
  }
  // Do not add light to a channel blocked throughout the original footprint.
  let fade=smoothstep(8.0,${HDR_PREVIEW_SAMPLES}.0,samples);
  let bounce=select(vec3f(0),mix(v.rgb/625.0,sum/16.0,fade),sum>vec3f(0));
  var direct=daylight/16.0;
  if(bright){
    // Preserve a coherent edge, even on its lit side. The tent has
    // weight 25² and position variance 4 along each axis. Measure the
    // fraction of luminance variance explained by a linear gradient.
    let broad=sky.rgb/625.0;
    let mean=power(broad);
    let secondMoment=v.w/625.0;
    let covariance=vec2f(sky.w,vertical)/625.0;
    let slope=dot(covariance,covariance)/max(1e-12,4.0*(secondMoment-mean*mean));
    // Opposite edges of a thin shadow cancel in the gradient. Protect
    // dark gaps where the surrounding light is consistent. A few rare
    // hits have low mean² / second moment even in a uniformly lit region.
    let consistency=mean*mean/max(1e-12,secondMoment);
    let gap=smoothstep(0.4,0.65,consistency)*(1.0-smoothstep(0.1,0.3,darkest/max(1e-8,mean)));
    let keep=max(gap,max(smoothstep(0.0625,0.25,slope),smoothstep(8.0,64.0,samples)));
    // Smooth the brightness of lit texels, retaining the 3x3 fraction
    // that received light. A narrow sunbeam keeps its width and energy.
    let filtered=sky.rgb*(visible/(16.0*max(hits,1.0)));
    direct=select(vec3f(0),mix(filtered,direct,keep),daylight>vec3f(0));
  }
  let lit=bounce+direct;
  room.radiance[idx]=vec4f(select(lit,sunSum/16.0,second),room.radiance[idx].w);
  if(ROOM_MIXED){room.solar[idx].resolved=select(sunSum/16.0,lit,second);}
}
`;

// Integrate in sun coordinates, stopping exactly at the shaded surface.
// Stable per-ray jitter trades regularly spaced bands for a fine grain.
const daylightScatter=/* wgsl */ `
// Clip whole step indices, never the ray or the sampling phase. A near
// parallel axis can reject the entire segment but cannot shorten it.
fn sun_steps(a:vec2f,s:vec2f)->vec2i {
  let lo=room.sunRect.xy-a;
  let hi=room.sunRect.zw-a;
  if(any(max(s*16.0,vec2f(0))<lo) || any(min(s*16.0,vec2f(0))>hi)){return vec2i(0);}
  let flat=abs(s)<vec2f(1e-6);
  let inv=1.0/select(s,vec2f(1),flat);
  let entry=select(min(lo*inv,hi*inv),vec2f(0),flat);
  let exit=select(max(lo*inv,hi*inv),vec2f(16),flat);
  return vec2i(i32(floor(max(0.0,max(entry.x,entry.y)))),i32(ceil(min(16.0,min(exit.x,exit.y)))));
}
const air_density=vec3f(0.035,0.039,0.045);
// The march runs from the receiver towards the eye. The depth stored
// in a sun column runs opposite to q.z. Locate the lit interval's center
// in view distance even if the ray crosses the column in reverse.
fn air_segment(interval:vec2f,step_z:f32,center:f32,stride:f32)->vec4f {
  var width=1.0;
  var distance=center;
  if(step_z==0.0){
    if(interval.x>0.0 || interval.y<0.0 || interval.x>=interval.y){return vec4f(0);}
  }else{
    let edge=clamp(interval/abs(step_z),vec2f(-0.5),vec2f(0.5));
    width=edge.y-edge.x;
    if(width<=0.0){return vec4f(0);}
    distance+=sign(step_z)*(edge.x+edge.y)*0.5*stride;
  }
  // The clipped box diagonal is below one span, so optical depth is
  // below 0.045. The quadratic transmittance error is below 0.000016.
  let tau=air_density*distance;
  return vec4f(1.0-tau*(1.0-0.5*tau),1.0)*width;
}
fn column_light(c:vec2u,d:f32,dz:f32,center:f32,stride:f32) -> vec4f {
  let z=unpack2x16float(c.y&0xffff7fffu);
  if(dz==0.0 && d==z.y){return vec4f(0);}
  return air_segment(z-d,dz,center,stride)*vec4f(unpack4x8unorm(c.x).rgb,1);
}
// Rare overflow, or a tight binding limit. Revisit only the affected
// column and stop at the far edge of this integration step.
fn layered_air(ij:vec2u,d:f32,dz:f32,center:f32,stride:f32) -> vec4f {
  let uv=(vec2f(ij)+0.5)/${SUN_GRID}.0-0.5;
  let span=7.0*room.bounds.w;
  let origin=room.bounds.xyz+2.0*room.bounds.w+sun_frame()*vec3f(uv,0.5)*span;
  let ray=-room.sun.xyz;
  var t=0.0;
  var tint=vec3f(1);
  var sum=vec4f(0);
  for(var j=0;j<=i32(room.state.x);j++){
    let hit=room_hit(origin+t*ray,ray,span-t);
    let end=t+hit.t;
    if(t>0.0 && (dz!=0.0 || d<end/span) && any(tint>vec3f(0.5/255.0))){
      sum+=air_segment(vec2f(t,end)/span-d,dz,center,stride)*vec4f(tint,1);
    }
    if(end/span>d+0.5*abs(dz) || hit.id<0){break;}
    let pane=room.panels[hit.id];
    if(pane.color.w==0.0 || pane.n.w<0.0){break;}
    tint*=pane_transmission(pane,hit.uv);
    t=end;
  }
  return sum;
}
fn sun_integral(x:vec3f, eye:vec4f, pixel:vec2f) -> vec4f {
  if(room.sunlight.w<=0.0 || eye.w>0.0){return vec4f(0);}
  if(room.optics.x>0.0){
    let p=room.panels[u32(room.optics.x)-1u];
    if(max(eye.y,x.y)<=p.center.y && min(eye.y,x.y)>=p.center.y+p.n.w &&
        all(abs(panel_uv(p,eye.xyz))<=vec2f(1)) && all(abs(panel_uv(p,x))<=vec2f(1))){
      return vec4f(0);
    }
  }
  let distance=length(eye.xyz-x);
  let v=(eye.xyz-x)/max(distance,1e-7);
  let basis=transpose(sun_frame());
  let span=7.0*room.bounds.w;
  let p=(x-room.bounds.xyz-2.0*room.bounds.w)/span;
  let inv=sign(v)/max(abs(v),vec3f(1e-6));
  let exit=max((-0.286-p)*inv,(0.286-p)*inv);
  let end=select(exit,vec3f(2.0),abs(v)<vec3f(1e-6));
  let path=min(distance/span,min(end.x,min(end.y,end.z)));
  if(path<=0.0 || any(abs(p)>vec3f(0.286))){return vec4f(0);}
  let a=basis*p+0.5;
  let stepRay=basis*v*(path/16.0);
  let steps=sun_steps(a.xy,stepRay.xy);
  if(steps.x>=steps.y){return vec4f(0);}
  let seed=fract(dot(pixel,vec2f(0.06711056,0.00583715)));
  let jitter=fract(52.983*seed);
  // Integrate the overlap of a step and the illuminated depth interval.
  // Only jitter the lateral lookup. Moving the step ends as well would
  // leave gaps at the eye and sample behind the visible surface.
  let stride=path/16.0;
  var fog=vec3f(0);
  var litSteps=0.0;
  for(var k=steps.x;k<steps.y;k++){
    let q=a+stepRay*(f32(k)+0.5);
    let uv=q.xy+stepRay.xy*(fract(jitter+0.618034*f32(k))-0.5);
    let ij=vec2u(clamp(uv*${SUN_GRID}.0,vec2f(0),vec2f(${SUN_GRID-1})));
    let index=ij.y*${SUN_GRID}u+ij.x;
    let c=room.columns[ROOM_SUN_BASE+index];
    let d=1.0-q.z;
    let center=(15.5-f32(k))*stride;
    var segment=column_light(c,d,stepRay.z,center,stride);
    if((c.y&0x8000u)!=0u){
      segment=layered_air(ij,d,stepRay.z,center,stride);
    }else if(ROOM_SUN_BASE>0u && room.sunlight.w>1.0){
      segment+=column_light(room.columns[index],d,stepRay.z,center,stride);
    }
    if(segment.w>0.0){
      let visibility=prop_visibility(uv,d);
      fog+=segment.rgb*visibility;
      litSteps+=segment.w*visibility;
    }
  }
  // A broad air component and a Henyey-Greenstein forward lobe. Haze
  // should peak near the light, not across an entire bank of windows.
  let mu=clamp(dot(-v,room.sun.xyz),-1.0,1.0);
  let g=0.78;
  let phaseInv=inverseSqrt(1.0+g*g-2.0*g*mu);
  let phase=0.038+0.043*(1.0-g*g)*phaseInv*phaseInv*phaseInv;
  return vec4f(fog*phase,litSteps)*(path/16.0);
}
fn sun_filter(x:vec3f,eye:vec4f,pixel:vec2f) -> vec4f {
  // Average the integral with the two adjacent lanes of this primitive.
  // A fine derivative is right minus left or bottom minus top.
  let s=sun_integral(x,eye,pixel);
  let parity=vec2f(1)-2.0*vec2f(vec2u(pixel)%vec2u(2));
  return s+(parity.x*dpdxFine(s)+parity.y*dpdyFine(s))/3.0;
}
fn sun_air(color:vec3f,s:vec4f) -> vec3f {
  if(s.w<=0.0){return color;}
  let transmission=exp(-s.w*air_density);
  // Sunlight already includes eye-path extinction. Keep the original
  // illuminated length for sky haze and attenuation of the receiver.
  return color*transmission+(1.0-transmission)*room.sky.rgb*0.012+room.sunlight.rgb*air_density*s.rgb;
}
`;

// Directional bands in the plane's own axes. A travelling wave of
// wave number k advances at sqrt(g*k). Both light paths use the same phase.
const ripples=/* wgsl */ `
fn water_slope(st:vec2f,k:vec2f,amplitude:f32,phase:f32) -> vec2f {
  let angle=dot(st,k)-sqrt(9.81*length(k))*room.optics.y+phase;
  return normalize(k)*(amplitude*cos(angle));
}
// Short circulation waves cross the longer wind swell in sheltered
// water. The surface, reflected sky and refracted bed share their phase.
fn circulation(st:vec2f,broad:bool) -> vec2f {
  let t=room.optics.y;
  let q=st+0.085*vec2f(sin(2.9*st.x+3.6*st.y+t),cos(4.1*st.y-3.8*st.x-t*1.3));
  let envelope=(0.75+0.35*cos(2.9*q.x+1.3*q.y-t)*cos(2.1*q.y-t*0.73))*room.boxCount.w;
  let surge=water_slope(q,vec2f(7,-11),0.017,0.45)+water_slope(q,vec2f(-12,-7),0.015,2.5)
    +water_slope(q,vec2f(14,-2),0.012,0.7);
  // The angular width of a window washes out the short crests on
  // the long reflected path. Retain those crests for the closer bed.
  if(broad){return surge*envelope;}
  let crossing=water_slope(q,vec2f(15,-19),0.018,1.1)+water_slope(q,vec2f(-27,12),0.016,3.1)
    +water_slope(q,vec2f(12,29),0.015,4.2)+water_slope(q,vec2f(36,9),0.009,2.7);
  return (surge+0.71*crossing)*envelope;
}
// xy is the slope shared with the caustic pass, z is aerated coverage.
fn wake_at(st:vec2f) -> vec3f {
  var wake=vec3f(0);
  for(var i=0u;i<${WAKES}u;i++){
    let pulse=room.waves[i];
    let age=room.optics.y-pulse.z;
    if(pulse.w<=0.0 || age<0.0 || age>=1.25){continue;}
    let delta=st-pulse.xy;
    // Bound both the ring and the two shoulders before projecting into the
    // wake frame. Their maximum reach is radius + travel + 1.28*span + 0.38.
    let reach=1.71*pulse.w+0.92*age+1.12;
    if(dot(delta,delta)>reach*reach){continue;}
    let r=length(delta);
    let front=r-pulse.w-age*0.92;
    let rise=smoothstep(0.0,0.08,age);
    let velocity=room.drift[i];
    let speed=length(velocity);
    let drive=smoothstep(0.45,2.4,speed)*smoothstep(0.035,0.28,pulse.w);
    if(abs(front)<0.55){
      let envelope=(1.0-smoothstep(0.0,1.25,age))*rise*exp(-16.0*front*front);
      wake+=vec3f(delta/max(r,0.001)*(0.14*envelope*sin(front*19.0)*(1.0-0.65*drive)),0);
    }
    if(drive==0.0 || age>=0.48){continue;}
    // Each moving contact sheds two oblique crests. Leave each pair in
    // its original heading when the prop turns or reverses.
    let heading=velocity/speed;
    let axis=vec2f(-heading.y,heading.x);
    let along=dot(delta,heading);
    let across=dot(delta,axis);
    let span=0.18+0.55*pulse.w+0.065*min(speed,6.0);
    let gap=abs(across)-pulse.w-0.92*age+0.28*along+0.065*along*along;
    if(abs(along)>=span || abs(gap)>=0.38){continue;}
    let weight=drive*rise*(1.0-smoothstep(0.2,0.48,age))*(1.0-smoothstep(0.0,span,abs(along)));
    let crest=weight*exp(-32.0*gap*gap);
    let outward=sign(across)*axis+0.28*heading;
    let air=crest*smoothstep(1.1,3.0,speed)*(1.0-smoothstep(0.02,0.16,abs(gap)));
    wake+=vec3f(outward*(0.19*crest*sin(gap*17.0)),air);
  }
  return wake;
}
fn wave_slope(p:Panel,uv:vec2f) -> vec3f {
  let st=uv*vec2f(p.u.w,p.v.w)*(5.0/max(p.u.w,p.v.w));
  let wake=wake_at(st);
  let swell=water_slope(st,vec2f(3,1),0.049,1.1)+water_slope(st,vec2f(-1,4),0.038,0.3)
    +water_slope(st,vec2f(7,-6),0.042,4.3)+water_slope(st,vec2f(5,11),0.036,1.5);
  // Shorter waves ride the swell. Their curvature folds sunlight into
  // moving ribbons even in shallow water where long waves barely focus.
  // Bend the wave fronts around slower crossing swells instead of leaving
  // coherent straight bands running across a whole interior.
  let bend=vec2f(sin(2.7*st.y+1.6*st.x-room.optics.y*1.1),
    cos(3.1*st.x-1.3*st.y+room.optics.y*0.8));
  let q=st+0.52*swell+0.068*bend;
  let ripple=water_slope(q,vec2f(18,6),0.025,2.2)+water_slope(q,vec2f(-11,21),0.024,5.6)
    +water_slope(q,vec2f(31,-14),0.029,0.8)+water_slope(q,vec2f(-19,-33),0.021,2.6)
    +water_slope(q,vec2f(4,37),0.021,4.1);
  // Vary the chop across the swell. Leave actual displacements from
  // moving objects untouched, even in the sheltered part of a wave.
  let wind=0.62*swell+ripple*(0.84+0.26*sin(1.7*q.x-2.1*q.y-room.optics.y*1.3));
  // A sheltered basin has no sustained wind fetch. Weak residual waves
  // carry the reflected image, while a swimmer still displaces the water.
  let slope=wind*mix(1.0,0.072,room.boxCount.w)+wake.xy;
  return vec3f(slope,saturate(wake.z));
}
fn wave_normal(p:Panel,slope:vec2f)->vec3f {
  return normalize(p.n.xyz*sign(p.n.y)-p.u.xyz*slope.x-p.v.xyz*slope.y);
}
fn water_surface(p:Panel,uv:vec2f) -> vec4f {
  let slope=wave_slope(p,uv);
  return vec4f(wave_normal(p,slope.xy),slope.z);
}
fn water_path(n:vec3f) -> vec3f {
  let ray=refract(-room.sun.xyz,n,0.75019);
  return ray/max(-ray.y,0.1);
}
// Average the two polarizations. The critical angle is especially visible
// when looking up through a rippled surface from inside the pool.
fn water_fresnel(cosine:f32,eta:f32) -> f32 {
  let c=saturate(cosine);
  let k=1.0-eta*eta*(1.0-c*c);
  if(k<=0.0){return 1.0;}
  let t=sqrt(k);
  let a=vec2f(eta*c,c);
  let b=vec2f(t,eta*t);
  let r=(a-b)/(a+b);
  return 0.5*dot(r,r);
}
`;

// Project equal-energy patches to three depths (RGB) and back into air (A).
// Each instance writes one additive channel, including overlapping folds.
const focusShader=shared=>/* wgsl */ `
@group(0) @binding(0) var<storage,read> room:Room;
${common}
${ripples}
${shared?`
struct Slopes { wind:vec2f, broad:vec2f, close:vec2f }
@group(0) @binding(1) var<storage,read_write> wave_out:array<Slopes>;
@group(0) @binding(2) var<storage,read> wave_in:array<Slopes>;
@compute @workgroup_size(64)
fn wave_grid(@builtin(global_invocation_id) gid:vec3u){
  let j=gid.x;
  if(j>=${WAVE_POINTS}u){return;}
  let p=room.panels[u32(room.optics.x)-1u];
  let uv=vec2f(f32(j%${WATER_GRID+1}u),f32(j/${WATER_GRID+1}u))/${WATER_GRID}.0;
  wave_out[j].wind=wave_slope(p,2.0*uv-1.0).xy;
  if(room.gridStep.w>0.0){
    let st=(2.0*uv-1.0)*vec2f(p.u.w,p.v.w)*(5.0/max(p.u.w,p.v.w));
    wave_out[j].broad=circulation(st,true);
    wave_out[j].close=circulation(st,false);
  }
}`:''}
struct Focus { @builtin(position) clip:vec4f, @location(0) source:vec2f, @location(1) @interpolate(flat) layer:u32 }
@vertex fn focus(@builtin(vertex_index) id:u32,@builtin(instance_index) layer:u32) -> Focus {
  // Duplicate the first and last vertex so the strip can turn the corner
  // without a triangle transporting light across the entire pool.
  let row=id/${STRIP}u;
  let i=clamp(id%${STRIP}u,1u,${STRIP-2}u)-1u;
  let uv=vec2f(f32(i/2u),f32(row+(i&1u)))/${WATER_GRID}.0;
  let p=room.panels[u32(room.optics.x)-1u];
  ${shared?`let slopes=wave_in[(row+(i&1u))*${WATER_GRID+1}u+i/2u];
  let n=wave_normal(p,slopes.wind);`:'let n=water_surface(p,2.0*uv-1.0).xyz;'}
  var offset:vec3f;
  if(layer>=4u){
    // The broad, elevated sky and the grazing sun have very different
    // focal lengths. Integrate the same waves at two reflected heights
    // and at the refracted bed, independent of the solar direction.
    let sky=vec3f(0,-1,0);
    ${shared?'let local=select(slopes.close,slopes.broad,layer<6u);':`
    let st=(2.0*uv-1.0)*vec2f(p.u.w,p.v.w)*(5.0/max(p.u.w,p.v.w));
    let local=circulation(st,layer==4u || layer==5u);`}
    let lens=normalize(n-(p.u.xyz*local.x+p.v.xyz*local.y));
    let ray=reflect(sky,lens);
    let depth=room.optics.w;
    offset=ray/max(0.25,ray.y)*depth*select(1.2,2.6,layer==5u);
    if(layer==7u){
      // Divergence from the submerged source shortens the effective
      // propagation distance. Keep this lens separate from reflected sky.
      let transmitted=refract(-sky,-lens,1.333);
      offset=transmitted/max(0.25,transmitted.y)*depth*4.0;
    }else if(layer==6u){
      let bent=refract(sky,lens,0.75019);
      offset=bent/max(0.25,-bent.y)*depth*2.7;
    }
  }else if(layer==3u){
    let r=reflect(-room.sun.xyz,n);
    let flat=reflect(-room.sun.xyz,vec3f(0,1,0));
    offset=(r/max(0.12,r.y)-flat/max(0.12,flat.y))*(0.30*room.optics.w);
  }else{
    let depth=vec3f(0.25,0.58,1.0)[layer]*room.optics.w;
    offset=(water_path(n)-water_path(vec3f(0,1,0)))*depth;
  }
  let dest=2.0*uv-1.0+vec2f(dot(offset,p.u.xyz)/p.u.w,dot(offset,p.v.xyz)/p.v.w);
  return Focus(vec4f(dest.x,-dest.y,0,1),uv*${ATLAS}.0,layer%4u);
}
@fragment fn energy(in:Focus) -> @location(0) vec4f {
  let a=dpdx(in.source);
  let b=dpdy(in.source);
  var flux=vec4f(0);
  flux[in.layer]=min(6.0,abs(a.x*b.y-a.y*b.x));
  return flux;
}
`;

// The same sun column feeds the visible BRDF, secondary rays and shadow map.
// xyz points toward the light. w is the submerged distance to its entry.
const poolSun=/* wgsl */ `
fn pool_ray(x:vec3f) -> vec4f {
  if(room.optics.x>0.0 && room.sun.y>0.0){
    let p=room.panels[u32(room.optics.x)-1u];
    let depth=p.center.y-x.y;
    if(depth>room.state.z && depth<=-p.n.w+room.state.z && all(abs(panel_uv(p,x))<=vec2f(1))){
      let l=-refract(-room.sun.xyz,vec3f(0,1,0),0.75019);
      let t=depth/l.y;
      if(all(abs(panel_uv(p,x+l*t))<=vec2f(1))){return vec4f(l,t);}
    }
  }
  return vec4f(room.sun.xyz,0);
}
// Unfold the wet segment onto the air ray. Preserve both the entry texel
// and distance ordering of props above and below the interface.
fn pool_shadow_position(x:vec3f,ray:vec4f) -> vec3f {
  return x+(ray.xyz-room.sun.xyz)*ray.w;
}
// A level bed intercepts the same flux per unit area after refraction.
fn pool_irradiance(ray:vec4f) -> f32 {
  return select(1.0,room.sun.y/max(ray.y,0.001),ray.w>0.0);
}
`;

// Keep the air and water integrals separate. Only the part of a segment
// inside the finite pool should tint a wall, prop or view of the sky.
const waterColumn=/* wgsl */ `
var<private> water_reflection:f32;
var<private> water_resolved:bool;
// Reproject the flat-interface prop capture along the bent per-pixel ray.
// A texel stores the surface-relative depth in alpha, biased by one to
// distinguish a hit right on the waterline from an empty texel.
fn submerged(p:Panel,x:vec3f,v:vec3f,ray:vec3f,limit:f32) -> vec4f {
  if(room.boxCount.z==0.0 || room.eye.w!=room.optics.x || ray.y>=-0.001){return vec4f(0);}
  let flat=refract(-v,vec3f(0,1,0),0.75019);
  let shift=ray/(-ray.y)-flat/(-flat.y);
  let origin=panel_uv(p,x)*0.5+0.5;
  let delta=0.5*vec2f(dot(shift,p.u.xyz)/p.u.w,dot(shift,p.v.xyz)/p.v.w);
  let base=textureLoad(wet_props,vec2i(origin*${ATLAS}.0),0).a;
  let depth=select(0.35*min(-p.n.w,limit*(-ray.y)),(base-1.0)*(-p.n.w),base>=1.0);
  let uv=origin+delta*depth;
  if(any(abs(uv-0.5)>vec2f(0.5))){return vec4f(0);}
  let prop=textureSampleLevel(wet_props,mirror_sampler,uv,0.0);
  let travel=(prop.a-1.0)*p.n.w/ray.y;
  if(prop.a<1.0 || travel>=limit){return vec4f(0);}
  return vec4f(prop.rgb,max(travel,0.00001));
}
// Captured before discard. Project each frequency onto both pixel axes so
// a long grazing footprint can still resolve waves across its short axis.
var<private> water_pixel:mat2x3f;
// Four corners of one patch in water space. Fade toward the mean before
// the holes shrink below a pixel, including across a foreshortened crest.
fn foam_patch(uv:vec2f,width:f32) -> f32 {
  if(width>=1.0){return 0.5;}
  let tile=vec2u(vec2i(floor(uv)));
  let u=vec4u(tile.x)+vec4u(0,1,0,1);
  let v=vec4u(tile.y)+vec4u(0,0,1,1);
  let seed=u*1597334677u+v*3812015801u;
  let bits=(seed^(seed>>vec4u(16)))*2246822519u;
  let values=vec4f(bits>>vec4u(8))*(1.0/16777216.0);
  let f=smoothstep(vec2f(0),vec2f(1),fract(uv));
  let rows=mix(values.xz,values.yw,f.x);
  return mix(mix(rows.x,rows.y,f.y),0.5,smoothstep(0.35,1.0,width));
}
fn rim_water(side:u32,q:f32) -> vec2f {
  let t=clamp((q+1.0)*${RIM_BINS/2}.0,0.0,${RIM_BINS}.0);
  let j=min(u32(t),${RIM_BINS-1}u);
  let i=side*${RIM_BINS+1}u+j;
  let dry=vec2f(${SKIN_DRY},${PORE_DRY});
  // Decay before interpolation so a dry neighbour never resets a splash.
  let a=saturate((room.rim[i]-room.optics.y)/dry);
  let b=saturate((room.rim[i+1u]-room.optics.y)/dry);
  return mix(a,b,t-f32(j));
}
// Anchor the broken film in basin space. Mineral edges and absorbent
// joints follow the authored tile transform instead.
fn deck_film(p:Panel,uv:vec2f,x:vec3f,rough:f32) -> vec3f {
  if(room.optics.x<=0.0){return vec3f(0);}
  let pool=room.panels[u32(room.optics.x)-1u];
  let size=vec2f(pool.u.w,pool.v.w);
  let scale=4.0/min(size.x,size.y);
  let height=(x.y-pool.center.y)*scale;
  if(height<0.0 || height>0.24){return vec3f(0);}
  let q=panel_uv(pool,x);
  let st=q*size*scale;
  let edge=abs(st)-size*scale;
  if(all(edge<vec2f(0))){return vec3f(0);}
  let distance=length(max(vec2f(0),edge));
  if(distance>=2.6){return vec3f(0);}
  let width=max(length(water_pixel[0]),length(water_pixel[1]))*scale;
  var water=vec2f(0);
  if(edge.x>=0.0){water=rim_water(select(0u,1u,q.x>0.0),q.y);}
  if(edge.y>=0.0){water=max(water,rim_water(select(2u,3u,q.y>0.0),q.x));}
  var joint=0.0;
  if(p.n.w>=2.0 && p.tex_u.w>0.0){
    let tile=tile_detail(p,uv,water_pixel);
    joint=tile.grout;
  }
  let patches=foam_patch(st*2.1,width*2.1);
  let beads=foam_patch(st*9.7,width*9.7);
  let drops=foam_patch(st*43.0,width*43.0);
  let coverage=0.54*patches+0.29*beads+0.17*drops+0.22*exp(-5.0*distance);
  let falloff=(1.0-smoothstep(0.52,2.6,distance))*(1.0-smoothstep(0.08,0.24,height));
  let rim=0.028+0.075*smoothstep(0.01,0.12,width);
  let meniscus=(1.0-smoothstep(0.01,0.11,distance))*0.43;
  let pores=max(joint,smoothstep(0.27,0.8,rough));
  let splash=water*(1.0-smoothstep(0.02,0.42+0.8*patches,distance));
  let wet=mix(splash.x,splash.y,pores);
  let puddle=smoothstep(0.54-rim,0.54+rim,coverage-0.27*(1.0-falloff));
  let standing=max(meniscus,puddle);
  let damp=max(standing,wet*(0.63+0.37*beads))*falloff;
  let film=mix(damp,min(damp,max(standing,splash.x)),pores)*(1.0-0.82*joint);
  let mark=abs(distance-0.12-0.13*beads);
  let chalk=(1.0-smoothstep(0.01,0.045+width,mark))*(1.0-smoothstep(0.025,0.16,width));
  return vec3f(film,damp,falloff*(1.0-damp)*drops*(0.47*joint+0.28*chalk));
}
fn capillary(st:vec2f,pixel:mat2x2f,exposure:f32) -> vec4f {
  let kx=vec4f(62,-46,9,113);
  let ky=vec4f(33,94,-72,-38);
  let dx=kx*pixel[0].x+ky*pixel[0].y;
  let dy=kx*pixel[1].x+ky*pixel[1].y;
  let spread=dx*dx+dy*dy;
  // Box average to second order, tapered to zero at the sampling limit.
  // Each sinusoid contributes half its squared amplitude to slope variance.
  let taper=smoothstep(vec4f(2.25),vec4f(9.87),spread);
  let keep=(1.0-taper)/(1.0+spread/24.0);
  let amp=vec4f(0.027,0.024,0.025,0.018)*exposure;
  // z broadens the lobe. w isolates the part lost at the sampling limit
  // so box averaging a still-resolved wave leaves its brightness alone.
  let lost=1.0-keep*keep;
  let variance=0.5*vec2f(dot(amp*amp,lost),dot(amp*amp,lost*taper));
  if(all(keep==vec4f(0))){return vec4f(0,0,variance);}
  let k=sqrt(kx*kx+ky*ky);
  let phase=kx*st.x+ky*st.y+vec4f(1.9,3.7,0.7,2.4)-sqrt(9.81*k)*room.optics.y;
  let tilt=cos(phase)*(amp/k)*keep;
  return vec4f(dot(tilt,kx),dot(tilt,ky),variance);
}
// The prop pass stores 1 - 0.5*h/(h+eyeH) in alpha. Reproject
// the tilted ray at that height, then refine once at the displaced point.
// The flat-plane intersection stays fixed for a prop touching the water.
fn mirror_fraction(uv:vec2f,fallback:f32) -> f32 {
  if(any(uv<vec2f(0)) || any(uv>=vec2f(1))){return fallback;}
  let a=textureLoad(mirror_map,vec2i(uv*${ATLAS}.0),0).a;
  return select(fallback,2.0*(1.0-a),a>=0.5);
}
fn water_mirror(p:Panel,x:vec3f,d:vec3f,uv:vec2f) -> vec3f {
  let h=max(abs(room.eye.y-p.center.y),1e-6);
  let scale=h/max(abs(d.y),0.001);
  let guess=0.5*room.optics.w;
  if(projected_mirror()){
    // Project the virtual prop below the surface. Interpolating in clip
    // space by height fraction avoids an unbounded displacement near 1.
    // The deck and the water share a virtual camera. Reproject a raised
    // receiver into that camera, subtracting the rise from the path.
    let rise=x.y-p.center.y;
    let start=x-vec3f(0,2.0*rise,0);
    let origin=room.mirrorClip*vec4f(start,1);
    let stepRay=room.mirrorClip*vec4f(d.x,-d.y,d.z,0)*scale;
    let f=mirror_fraction(mirror_uv(origin),(guess+rise)/(guess+rise+h));
    let t=max(0.0,f/max(0.0001,1.0-f)-rise/h);
    let refined=mirror_fraction(mirror_uv(origin+stepRay*t),f);
    let path=max(0.0,refined/max(0.0001,1.0-refined)-rise/h);
    return vec3f(mirror_uv(origin+stepRay*path),scale*path);
  }
  let delta=room.eye.xyz-x+d*scale;
  let shift=0.5*vec2f(dot(delta,p.u.xyz)/p.u.w,dot(delta,p.v.xyz)/p.v.w);
  let f=mirror_fraction(uv,guess/(guess+h));
  let refined=mirror_fraction(uv+shift*f,f);
  return vec3f(uv+shift*refined,scale*refined/max(0.0001,1.0-refined));
}
// Project both screen differentials to a *single* reflected height. Taking
// differences of neighbouring hit points instead would blur across railings.
fn mirror_axis(dp:vec3f,n:vec3f,d:vec3f,ratio:f32,clip:vec4f)->vec2f {
  let delta=dp+ratio*reflect(dp,n);
  let atHeight=delta-d*(delta.y/d.y);
  let dc=room.mirrorClip*vec4f(atHeight,0);
  return vec2f(0.5,-0.5)*${MIRROR_SCALE}*(dc.xy-dc.w*clip.xy/clip.w)/clip.w;
}
fn mirror_ellipse(a:vec2f,b:vec2f,r:f32)->mat2x2f {
  let base=mat2x2f(r,0,0,r);
  // The projected pixel's covariance is (aaᵀ + bbᵀ)/12. The two
  // differentials can be nearly parallel at grazing incidence.
  let diag=a*a+b*b;
  let trace=diag.x+diag.y;
  if(trace<=6.0*r*r){return base;}
  let skew=vec2f(diag.x-diag.y,2.0*(a.x*a.y+b.x*b.y));
  let gap=length(skew);
  let limit=max(r,2.0/${ATLAS}.0);
  let major=min(limit,sqrt((trace+gap)/12.0));
  if(major<=r){return base;}
  let minor=clamp(sqrt(max(0.0,trace-gap)/12.0),r,limit);
  if(gap<=1e-5*trace || minor==major){return mat2x2f(major,0,0,major);}
  let field=select(vec2f(skew.y,gap-skew.x),vec2f(gap+skew.x,skew.y),skew.x>=0.0);
  let u=normalize(field);
  return mat2x2f(u*major,vec2f(-u.y,u.x)*minor);
}
fn mirror_taps(k:mat2x2f)->mat2x2f {
  // A thin cross puts both short-axis taps on the same stripe. Rotate
  // in unit-circle space so all four positions differ along the long
  // axis, preserving the covariance and maximum radius.
  let short2=dot(k[1],k[1]);
  let long2=dot(k[0],k[0]);
  if(long2<=9.0*short2){return k;}
  let t=smoothstep(9.0*short2,16.0*short2,long2)/3.0;
  let cs=normalize(vec2f(1,t));
  return k*mat2x2f(cs,vec2f(-cs.y,cs.x));
}
fn mirror_kernel(x:vec3f,n:vec3f,d:vec3f,path:f32,r:f32)->mat2x2f {
  let base=mat2x2f(r,0,0,r);
  if(abs(d.y)<0.002){return base;}
  let level=room.panels[u32(room.optics.x)-1u].center.y;
  let pos=x+d*path;
  let clip=room.mirrorClip*vec4f(pos.x,2.0*level-pos.y,pos.z,1);
  if(clip.w<=1e-5){return base;}
  let ratio=path/max(length(room.eye.xyz-x),1e-5);
  let a=mirror_axis(water_pixel[0],n,d,ratio,clip);
  let b=mirror_axis(water_pixel[1],n,d,ratio,clip);
  return mirror_ellipse(a,b,r);
}
// Fraction of the projected GGX distribution left by the glint cap.
// Integrate min(width/(1-(1-width)*s)^2, 1/limit) over s=cos²(theta).
fn water_energy(width:f32,limit:f32) -> f32 {
  if(width>=limit){return 1.0;}
  if(width*limit>=1.0){return 1.0/limit;}
  let t=sqrt(width/limit);
  return (t*(2.0-t)-width)/(1.0-width);
}
// GGX with a finite angular footprint to keep glints bounded on a
// polished surface. The incident irradiance already includes N.L.
fn water_gloss(n:vec3f,v:vec3f,l:vec3f,variance:f32,unresolved:f32) -> f32 {
  let nl=dot(n,l);
  let nv=dot(n,v);
  if(min(nl,nv)<=0.0){return 0.0;}
  let h=normalize(l+v);
  let nh=saturate(dot(n,h));
  let denom=1.0-(1.0-variance)*nh*nh;
  let density=variance*0.31830989/(denom*denom);
  let visibility=0.5/(nl*sqrt(nv*nv+variance*(1.0-nv*nv))+nv*sqrt(nl*nl+variance*(1.0-nl*nl)));
  let fresnel=water_fresnel(dot(v,h),0.75019);
  let peak=min(12.0,density*visibility*fresnel);
  // Broadening a clipped highlight recovers light already removed by the
  // cap. Keep its projected energy at locally fixed visibility and Fresnel.
  let limit=visibility*fresnel*(0.31830989/12.0);
  if(unresolved<=0.0 || variance-unresolved>=limit){return peak;}
  return peak*water_energy(variance-unresolved,limit)/water_energy(variance,limit);
}
fn pool_column(uv:vec2f) -> vec4f {
  let ij=vec2u(clamp(uv*${SUN_GRID}.0,vec2f(0),vec2f(${SUN_GRID-1})));
  return unpack4x8unorm(room.columns[ROOM_SUN_BASE+ij.x+ij.y*${SUN_GRID}u].x);
}
fn pool_reach(code:f32) -> f32 {
  return (code*255.0-1.0)/253.0;
}
fn reflected_access(uv:vec2f) -> vec3f {
  let c=pool_column(uv);
  return select(vec3f(0),c.rgb,c.a>0.0 && c.a<1.0);
}
fn pool_focus(uv:vec2f,depth:f32) -> f32 {
  let f=textureSampleLevel(pool_flux,mirror_sampler,uv,0,0.0);
  let d=depth/room.optics.w;
  let shallow=mix(1.0,f.r,smoothstep(0.0,0.25,d));
  let mid=mix(shallow,f.g,smoothstep(0.25,0.58,d));
  return mix(mid,f.b,smoothstep(0.58,1.0,d));
}
fn window_sample(data:vec4f) -> vec3f {
  let weight=dot(data.rgb,vec3f(0.2126,0.7152,0.0722));
  let xy=vec2f(f32(u32(data.w)%4096u),floor(data.w/4096.0))/4095.0;
  return vec3f(xy*weight,weight);
}
fn window_return(id:u32,uv:vec2f,x:vec3f) -> vec3f {
  if(room.optics.x==0.0 || room.gridStep.w<=0.0){return vec3f(0);}
  let pool=room.panels[u32(room.optics.x)-1u];
  let height=x.y-pool.center.y;
  if(height<=room.state.z){return vec3f(0);}
  let c=room.charts[id];
  let t=chart_coord(c,uv);
  let i=chart_index(c,vec2u(t));
  let f=fract(t);
  // The centroid is packed with the color. Load each chart texel once.
  let a=room.waterLight[i];
  let b=room.waterLight[i+1u];
  let c0=room.waterLight[i+c.x];
  let c1=room.waterLight[i+c.x+1u];
  let light=mix(mix(a.rgb,b.rgb,f.x),mix(c0.rgb,c1.rgb,f.x),f.y);
  var lamps=vec3f(0);
  if(room.sampling.z>0.0){
    let j=i+ROOM_WET_CELLS/2u;
    lamps=mix(mix(room.waterLight[j].rgb,room.waterLight[j+1u].rgb,f.x),
      mix(room.waterLight[j+c.x].rgb,room.waterLight[j+c.x+1u].rgb,f.x),f.y);
  }
  if(all(light+lamps<=vec3f(0))){return vec3f(0);}
  // Unfold walls towards the water. Projecting straight down on a
  // vertical receiver would broadcast one sample up its entire height.
  let n=room.panels[id].n.xyz;
  let unfolded=x+vec3f(n.x,0,n.z)*height*(1.0-smoothstep(0.1,0.8,abs(n.y)));
  let footprint=0.5+0.5*panel_uv(pool,unfolded);
  let d=height/room.optics.w;
  if(any(lamps>vec3f(0))){
    // Fold the projected footprint at the banks, avoiding a clamped
    // stripe outside the vertical extent of the pool.
    let coords=1.0-abs(2.0*fract(0.5*footprint)-1.0);
    let flux=textureSampleLevel(pool_flux,mirror_sampler,coords,1,0.0).a;
    let lens=0.38*min(6.0,flux)+0.62*min(7.0,flux*flux);
    lamps*=0.31831*mix(1.0,lens,smoothstep(0.0,1.0,d));
  }
  if(all(light<=vec3f(0))){return lamps;}
  let p=mix(mix(window_sample(a),window_sample(b),f.x),
    mix(window_sample(c0),window_sample(c1),f.x),f.y);
  let st=mix(footprint,p.xy/max(p.z,1e-6),0.44*smoothstep(0.0,0.01,p.z));
  if(any(abs(st-0.5)>=vec2f(0.5))){return lamps;}
  let radius=clamp(0.0015*d,0.001,0.004);
  let du=vec2f(0.81,0.41)*radius;
  let dv=vec2f(-du.y,du.x);
  let peak=textureSampleLevel(pool_flux,mirror_sampler,st,1,0.0);
  let focus=0.4*peak.rg+
    0.15*(textureSampleLevel(pool_flux,mirror_sampler,st+du,1,0.0).rg+
      textureSampleLevel(pool_flux,mirror_sampler,st-du,1,0.0).rg+
      textureSampleLevel(pool_flux,mirror_sampler,st+dv,1,0.0).rg+
      textureSampleLevel(pool_flux,mirror_sampler,st-dv,1,0.0).rg);
  let beam=mix(focus.x,focus.y,smoothstep(1.2,2.6,d));
  let edge=min(st,1.0-st);
  let sharp=mix(peak.x,peak.y,smoothstep(1.2,2.6,d));
  let net=0.34*max(0.0,beam-1.0)+0.66*max(0.0,sharp-1.48);
  let sky=light*smoothstep(0.0,0.08,min(edge.x,edge.y))*
    (0.045+2.5*smoothstep(0.0,0.6,d)*min(4.0,net));
  return sky+lamps;
}
// Reconstruct fine joints on the refracted path. The chart color map is
// a transport mip, so a thin ceramic joint can disappear at this stage.
// Keep its phase locked to the source UVs, including rotated charts.
struct Glaze { color:vec3f, normal:vec3f, roughness:f32 }
struct TileDetail { st:vec2f, edge:vec2f, width:vec2f, grout:f32, fade:vec2f }
// Intersect the neighboring water rays with the receiver's tangent plane,
// holding the local refracted direction fixed. The hit normal faces the ray.
// A horizontal water footprint can span many vertical rows on a pool wall.
fn refracted_pixel(ray:vec3f,n:vec3f) -> mat2x3f {
  let direction=ray/max(1e-5,-dot(ray,n));
  let dx=water_pixel[0];
  let dy=water_pixel[1];
  return mat2x3f(dx+direction*dot(dx,n),dy+direction*dot(dy,n));
}
fn tile_detail(p:Panel,uv:vec2f,pixel:mat2x3f) -> TileDetail {
  let grid=vec2f(p.n.w%32.0,floor(p.n.w/32.0));
  let q=vec3f(0.5+uv*0.5,1);
  let st=grid*vec2f(dot(p.tex_u.xyz,q),dot(p.tex_v.xyz,q));
  let invSize=0.5/vec2f(p.u.w,p.v.w);
  let basis=mat2x3f(p.u.xyz,p.v.xyz);
  let grad=basis*mat2x2f(grid.x*p.tex_u.xy*invSize,grid.y*p.tex_v.xy*invSize);
  let dx=pixel[0]*grad;
  let dy=pixel[1]*grad;
  let width=max(vec2f(0.002),sqrt(dx*dx+dy*dy)*0.5);
  let edge=0.5-abs(fract(st)-0.5);
  let overlap=min(edge+width,vec2f(0.018))-max(edge-width,vec2f(-0.018));
  let cover=mix(saturate(overlap/(2.0*width)),vec2f(0.036),smoothstep(vec2f(0.19),vec2f(0.48),width));
  let fade=1.0-smoothstep(vec2f(0.045),vec2f(0.32),2.0*width);
  return TileDetail(st,edge,width,(cover.x+cover.y-cover.x*cover.y)*max(fade.x,fade.y),fade);
}
fn wet_glaze(p:Panel,uv:vec2f,ray:vec3f,n:vec3f) -> Glaze {
  let tile=tile_detail(p,uv,refracted_pixel(ray,n));
  let grid=vec2f(p.n.w%32.0,floor(p.n.w/32.0));
  let st=tile.st;
  let edge=tile.edge;
  let width=tile.width;
  let grout=tile.grout;
  let fade=min(tile.fade.x,tile.fade.y);
  if(all(tile.fade==vec2f(0))){return Glaze(vec3f(1),n,0.29);}
  let invSize=0.5/vec2f(p.u.w,p.v.w);
  let cell=floor(st);
  let grain=fract(sin(dot(cell,vec2f(47.13,19.37)))*1251.6)-0.5;
  let mineral=grain*vec3f(0.21,0.14,0.085)*fade-0.76*grout;
  // Rotate the two tile slopes through the actual texture transform.
  // A bevel tilts the specular peak away from the tile, while the grout
  // itself is matte. Unresolved relief broadens into one lobe.
  let local=fract(st)-0.5;
  let tilt=fract(vec2f(19.31,43.71)*grain)-0.5;
  let slope=(tilt*0.052+local*0.08)*fade+sign(local)*(1.0-smoothstep(vec2f(0.022),0.052+width,edge))*0.32*tile.fade;
  let du=grid.x*p.tex_u.xy*invSize;
  let dv=grid.y*p.tex_v.xy*invSize;
  let grad=(du*slope.x+dv*slope.y)/max(0.0001,max(length(du),length(dv)));
  let normal=normalize(n+(p.u.xyz*grad.x+p.v.xyz*grad.y)*(1.0-grout));
  return Glaze(vec3f(1)+mineral,normal,mix(mix(0.29,0.15+grain*0.12,fade),0.84,grout));
}
// Light returning from the pool bed reaches the undersides of swimmers.
// Sample the sun column feeding that patch, including its first obstruction.
fn pool_fill(p:Panel,x:vec3f,n:vec3f) -> vec3f {
  let depth=p.center.y-x.y;
  if(depth<=0.0 || depth>=-p.n.w || any(abs(panel_uv(p,x))>vec2f(1))){return vec3f(0);}
  let path=water_path(vec3f(0,1,0));
  let facing=dot(n,normalize(path));
  if(facing<=0.0){return vec3f(0);}
  let hit=room_hit(x,vec3f(0,-1,0),-p.n.w-depth+room.state.z);
  if(hit.id<0){return vec3f(0);}
  let bed=room.panels[hit.id];
  if(bed.color.w>0.0 || abs(bed.n.y)<0.9999){return vec3f(0);}
  let bedDepth=depth+hit.t;
  let entry=x-vec3f(0,hit.t,0)-bedDepth*path;
  let uv=panel_uv(p,entry);
  if(any(abs(uv)>vec2f(1))){return vec3f(0);}
  let q=transpose(sun_frame())*(entry-room.bounds.xyz-2.0*room.bounds.w)/(7.0*room.bounds.w);
  let access=pool_column(q.xy+0.5);
  if(access.a==1.0 || pool_reach(access.a)+0.005<bedDepth/(-p.n.w)){return vec3f(0);}
  let flux=pool_focus(0.5+0.5*uv,bedDepth);
  let gain=mix(1.0,min(flux,4.0),0.42)*facing*prop_visibility(q.xy+0.5,0.5-q.z+bedDepth*length(path)/(7.0*room.bounds.w));
  let loss=absorption(bedDepth*length(path)+hit.t,p);
  let albedo=bed.color.rgb*panel_map(bed,hit.uv).rgb;
  return room.sunlight.rgb*access.rgb*loss*albedo*(0.24*gain*room.sun.y*(1.0-water_fresnel(room.sun.y,0.75019)));
}
// Trace the reflected sun back to its point of incidence. Its incoming leg
// can be shaded by a pane or prop, and the outgoing leg by a room partition.
fn pool_return(x:vec3f,n:vec3f) -> vec3f {
  if(room.optics.x==0.0 || room.sun.y<=0.04 || all(room.sunlight.rgb==vec3f(0))){return vec3f(0);}
  let p=room.panels[u32(room.optics.x)-1u];
  let height=x.y-p.center.y;
  if(height<0.0){return pool_fill(p,x,n);}
  let down=room.sun.xyz*vec3f(1,-1,1);
  let facing=dot(n,down);
  if(height<=room.state.z || facing<=0.0){return vec3f(0);}
  let distanceToPool=height/room.sun.y;
  let entry=x+distanceToPool*down;
  let uv=panel_uv(p,entry);
  let margin=1.0-max(abs(uv.x),abs(uv.y));
  if(margin<=0.0){return vec3f(0);}
  let q=transpose(sun_frame())*(entry-room.bounds.xyz-2.0*room.bounds.w)/(7.0*room.bounds.w);
  // A distant wall receives reflected sun from a patch of water. Filter
  // its lighting footprint so a single column cannot stamp a rectangular
  // window or a staircase of texels onto the receiving wall.
  let center=q.xy+0.5;
  let size=clamp(0.12*distanceToPool/(7.0*room.bounds.w),1.0/${SUN_GRID}.0,0.032);
  let a=vec2f(0.41,0.18)*size;
  let b=vec2f(a.y,-a.x);
  let c=vec2f(0.33,0.91)*size;
  let e=vec2f(c.y,-c.x);
  let access=0.2*reflected_access(center)
    +0.13*(reflected_access(center+a)+reflected_access(center-a)+reflected_access(center+b)+reflected_access(center-b))
    +0.07*(reflected_access(center+c)+reflected_access(center-c)+reflected_access(center+e)+reflected_access(center-e));
  if(all(access==vec3f(0))){return vec3f(0);}
  // Frames and other meshes cast shadows into the same extended source.
  // A single central comparison cuts hard silhouettes into soft caustics.
  let z=0.5-q.z;
  let shade=0.25*(prop_visibility(center+a,z)+prop_visibility(center-a,z)
    +prop_visibility(center+b,z)+prop_visibility(center-b,z));
  let filterColor=room_visibility(x,down,distanceToPool-room.state.z)*shade;
  // The sun has a finite angular diameter. On a distant wall a point
  // sample of the reflected flux produces pinpricks and striping.
  let st=0.5+0.5*uv;
  let width=0.5*distanceToPool*0.00465/vec2f(p.u.w,p.v.w);
  let u=width*vec2f(0.87,0.49);
  let v=width*vec2f(-0.49,0.87);
  let flux=0.25*(textureSampleLevel(pool_flux,mirror_sampler,st+u,0,0.0).a+
    textureSampleLevel(pool_flux,mirror_sampler,st-u,0,0.0).a+
    textureSampleLevel(pool_flux,mirror_sampler,st+v,0,0.0).a+
    textureSampleLevel(pool_flux,mirror_sampler,st-v,0,0.0).a);
  let focus=mix(1.0,min(3.2,flux),smoothstep(0.0,0.3,height/room.optics.w));
  // A given angular spread projects farther along the surface at low
  // incidence. Fade the caustic before the raised lip clips the ray.
  let penumbra=clamp(0.24*distanceToPool/(room.sun.y*min(p.u.w,p.v.w)),0.04,0.85);
  return room.sunlight.rgb*access*filterColor
    *(focus*water_fresnel(room.sun.y,0.75019)*facing*smoothstep(0.08,0.08+penumbra,margin));
}
fn water_column(rgb:vec3f,eye:vec3f,x:vec3f,seed:f32) -> vec3f {
  if(room.optics.x==0.0){return rgb;}
  if(room.medium.w!=0.0 && all(room.medium.xyz==vec3f(0))){return rgb;}
  let p=room.panels[u32(room.optics.x)-1u];
  if(min(x.y,eye.y)>=p.center.y){return rgb;}
  let interval=wet_interval(p,eye,x);
  let delta=x-eye;
  let span=(interval.y-interval.x)*length(delta);
  if(span<=room.state.z){return rgb;}
  let trans=absorption(span,p);
  // Diffuse light enters from above, then travels from the scatterer
  // back to the eye. Use the wet midpoint for the broad sky term.
  let mid=eye+(0.5*(interval.x+interval.y))*delta;
  let scatter=vec3f(0.008,0.115,0.13)*medium_filter(p.center.y-mid.y+0.5*span);
  let haze=scatter*room.sky.rgb*mix(1.0,0.15,room.boxCount.w);
  var light=vec3f(0);
  // Suspended particles scatter the light entering the water regardless
  // of the bed's albedo. Integrate only the portion inside the basin, even
  // when the ray terminates on a submerged prop or reflects internally.
  if(room.gridStep.w>0.0){
    let incident=chart_light(u32(room.optics.x)-1u,panel_uv(p,mid));
    light=incident*scatter*(1.0-exp(-0.48*span/room.optics.w));
  }
  if(room.sun.y>0.0 && any(room.sunlight.rgb>vec3f(0))){
    // Project the ends of the ray to the wave plane once. The refracted
    // sunlight coordinates and light-space depths are affine along it.
    let ray=water_path(vec3f(0,1,0));
    let a=eye+interval.x*delta;
    let b=eye+interval.y*delta;
    let topA=a-ray*(p.center.y-a.y);
    let topB=b-ray*(p.center.y-b.y);
    let uvA=0.5+0.5*panel_uv(p,topA);
    let uvB=0.5+0.5*panel_uv(p,topB);
    let basis=transpose(sun_frame())*(1.0/(7.0*room.bounds.w));
    let center=room.bounds.xyz+2.0*room.bounds.w;
    let qa=basis*(topA-center);
    let qb=basis*(topB-center);
    let depthScale=length(ray)/(7.0*room.bounds.w);
    let thickness=span*5.0/max(p.u.w,p.v.w);
    let mu=saturate(dot(normalize(delta),-normalize(ray)));
    let forward=mu*mu*mu;
    let phase=0.0045+0.044*forward*forward;
    var sun=vec3f(0);
    for(var i=0u;i<8u;i++){
      let f=(f32(i)+seed)*0.125;
      let uv=mix(uvA,uvB,f);
      if(any(uv<vec2f(0)) || any(uv>vec2f(1))){continue;}
      let q=mix(qa,qb,f);
      let access=pool_column(q.xy+0.5);
      let depth=p.center.y-mix(a.y,b.y,f);
      if(access.a==0.0 || access.a==1.0 || depth/(-p.n.w)>pool_reach(access.a)+0.005){continue;}
      let shadow=prop_visibility(q.xy+0.5,0.5-q.z+depth*depthScale);
      let lens=pool_focus(uv,depth);
      let extinction=exp(-0.21*thickness*f)*medium_filter(depth*length(ray)+span*f);
      sun+=access.rgb*shadow*extinction*mix(0.48,min(lens,3.5),0.64);
    }
    let incident=room.sun.y*length(ray)*(1.0-water_fresnel(room.sun.y,0.75019));
    light+=sun*vec3f(0.23,0.79,1.0)*room.sunlight.rgb*(phase*thickness*0.125*incident);
  }
  return mix(haze,rgb,trans)+light;
}
fn pool_view(rgb:vec3f,eye:vec4f,x:vec3f,pixel:vec2f) -> vec3f {
  if(eye.w>0.0){return rgb;}
  return water_column(rgb,eye.xyz,x,fract(52.983*fract(dot(pixel,vec2f(0.06711056,0.00583715)))));
}
`;

const supportRings=/* wgsl */ `
fn support_rings(i:vec2i) -> f32 {
  var near=0.0;
  var wide=0.0;
  for(var k=0;k<8;k++){
    let axis=array<vec2i,8>(vec2i(2,1),vec2i(-1,2),vec2i(-2,-1),vec2i(1,-2),
      vec2i(1,2),vec2i(-2,1),vec2i(-1,-2),vec2i(2,-1))[k];
    near+=support_at(i+axis);
    wide+=support_at(i+axis*4);
  }
  return 0.32*near/8.0+0.17*wide/8.0;
}`;

function fragment(group,profile,horizon) {
  const {glossy:mirror,glazing,water,propShadows:shadows,volume,singlePlane}=profile;
  const opaque=[water&&"!waterFace",glazing&&"pane_opacity>=1.0"].filter(Boolean).join(" && ");
  const header = /* wgsl */ `
@group(${group}) @binding(12) var<storage,read> room: Room;
${mirror?`@group(${group}) @binding(13) var mirror_map:texture_2d<f32>;`:""}
${mirror||volume||profile.filteredContacts||profile.filteredProbes?`@group(${group}) @binding(14) var mirror_sampler:sampler;`:""}
${profile.filteredContacts?`@group(${group}) @binding(20) var contacts:texture_2d_array<f32>;`:""}
${profile.filteredProbes?`@group(${group}) @binding(21) var probe_map:texture_3d<f32>;`:""}
${common}`;
  if(singlePlane)return header+/* wgsl */ `
// The atlas stores premultiplied radiance and coverage. Where the virtual
// camera sees no object, leave the original environment entirely intact.
fn plane_reflection(x:vec3f,rough:f32) -> vec4f {
  if(room.eye.w<=0.0 || rough>=0.4){return vec4f(0);}
  let center=mirror_uv(room.mirrorClip*vec4f(x,1));
  if(any(abs(center-0.5)>vec2f(0.5))){return vec4f(0);}
  // The six-texel filter's variance is 2.25 per axis (previously 0.75).
  // Scale the footprint by 1/sqrt(3) so the lobe does not simply widen.
  let lod=log2(1.0+rough*rough*(${ATLAS}.0*0.22*inverseSqrt(3.0)));
  return textureSampleLevel(mirror_map,mirror_sampler,center,lod)*(1.0-smoothstep(0.2,0.4,rough));
}
`;
  return header+/* wgsl */ `
${mirror?`
// Within one bilinear cell the two axis-aligned pairs each average to
// the center, including the encoded coverage channel.
fn compact_mirror(center:vec2f,a:vec2f,b:vec2f)->bool {
  let margin=abs(fract(center*${ATLAS}.0)-0.5);
  return a.y==0.0 && b.x==0.0 && all(abs(vec2f(a.x,b.y))*${ATLAS}.0<margin);
}`:""}
${volume?`
@group(${group}) @binding(${water?19:16}) var nearby:texture_3d<f32>;
// Visibility in the hemisphere of a chart or uncharted prop. Start
// outside the emitting voxel to avoid darkening the object's own face.
// The filtered voxels store premultiplied outgoing light as well as cover.
fn local_diffuse(x:vec3f,n:vec3f,irradiance:vec3f) -> vec3f {
  if(room.eye.w==0.0 || dot(n,n)<0.5 || !projected_mirror()){return irradiance;}
  let scale=volume_scale();
  let uv=(x-room.bounds.xyz-2.0*room.bounds.w)*scale+0.5;
  let cell=1.0/vec3f(textureDimensions(nearby));
  let axis=normalize(n*scale/cell);
  let u=normalize(cross(axis,select(vec3f(0,1,0),vec3f(1,0,0),abs(axis.y)>0.9)));
  let v=cross(axis,u);
  let center=uv+axis*cell*1.62;
  if(any(abs(center-0.5)>0.5-2.0*cell)){return irradiance;}
  let dx=cell*(1.32*u+0.48*v);
  let dy=cell*(1.32*v-0.48*u);
  let hit=0.36*textureSampleLevel(nearby,mirror_sampler,center,0.0)
    +0.16*(textureSampleLevel(nearby,mirror_sampler,center-dx,0.0)
      +textureSampleLevel(nearby,mirror_sampler,center+dx,0.0)
      +textureSampleLevel(nearby,mirror_sampler,center-dy,0.0)
      +textureSampleLevel(nearby,mirror_sampler,center+dy,0.0));
  return irradiance*(1.0-0.83*hit.a)+min(2.0*hit.rgb,irradiance*hit.a);
}
fn nearby_prop(x:vec3f,n:vec3f,d:vec3f,limit:f32,cone:f32) -> vec4f {
  if(room.eye.w==0.0 || !projected_mirror()){return vec4f(0);}
  let scale=volume_scale();
  let uv=(x-room.bounds.xyz-2.0*room.bounds.w)*scale+0.5;
  let dir=d*scale;
  let cells=vec3f(textureDimensions(nearby));
  let step=1.0/max(length(dir*cells),0.00001);
  let bias=n*scale*(0.95/max(length(n*scale*cells),0.00001));
  var hit=vec4f(0);
  let span=limit/step;
  for(var i=2;i<22;i++){
    if(hit.a>=0.98){break;}
    // Reserve four taps for frames, trim and slats just in front of
    // the analytic panel. A clear sky has no far endpoint.
    let end=i>=18;
    if(end && span>256.0){break;}
    let s=select(f32(i),span+f32(i)-21.5,end);
    if(!end && s>=span){i=17;continue;}
    if(s<1.0){continue;}
    let t=step*s;
    let q=uv+dir*t+bias*(1.0-smoothstep(2.0,6.0,s));
    let edge=(0.5-abs(q-0.5))*cells;
    if(any(edge<=vec3f(0))){continue;}
    let cell=textureSampleLevel(nearby,mirror_sampler,q,0);
    let near=smoothstep(1.5,4.0,s)*(1.0-smoothstep(2.0,8.0,s*cone));
    let far=select((1.0-smoothstep(12.0,18.0,s))*smoothstep(0.0,4.0,span-s),
      1.0-smoothstep(2.0,4.0,span-s),end);
    let weight=(1.0-hit.a)*near*far*smoothstep(0.0,0.6,min(edge.x,min(edge.y,edge.z)));
    hit+=cell*weight;
  }
  return vec4f(hit.rgb*4.0,hit.a);
}
`:""}
${shadows?`@group(${group}) @binding(15) var prop_depth:texture_depth_2d;
@group(${group}) @binding(17) var prop_sampler:sampler_comparison;
fn prop_visibility(uv:vec2f,d:f32) -> f32 {
  if(room.optics.z==0.0 || any(uv<vec2f(0)) || any(uv>=vec2f(1))){return 1.0;}
  return textureSampleCompareLevel(prop_depth,prop_sampler,uv,d-1.5/${ATLAS}.0);
}`:`fn prop_visibility(uv:vec2f,d:f32) -> f32 {return 1.0;}`}
${water?`@group(${group}) @binding(16) var pool_flux:texture_2d_array<f32>;
@group(${group}) @binding(18) var wet_props:texture_2d<f32>;
${ripples}
${poolSun}
fn absorption(depth:f32,p:Panel) -> vec3f {
  if(room.medium.w!=0.0){return medium_filter(depth);}
  let loss=vec3f(0.26,0.036,0.025)+vec3f(0.18,0.054,0.046)*(1.0-clamp(p.color.rgb,vec3f(0),vec3f(1)));
  return exp(-loss*depth*(5.0/max(p.u.w,p.v.w)));
}
${waterColumn}
fn pool_sun(x:vec3f,ray:vec4f) -> vec3f {
  if(ray.w==0.0){return room_visibility(x,room.sun.xyz,1e8);}
  let p=room.panels[u32(room.optics.x)-1u];
  let depth=p.center.y-x.y;
  let top=x+ray.xyz*ray.w;
  let uv=panel_uv(p,top)*0.5+0.5;
  let q=transpose(sun_frame())*(top-room.bounds.xyz-2.0*room.bounds.w)/(7.0*room.bounds.w);
  let code=pool_column(q.xy+0.5).a;
  if(code>0.0 && code<1.0 && depth/(-p.n.w)>pool_reach(code)+0.005){return vec3f(0);}
  // Keep room_visibility's pane test at the refracted entry. An opaque
  // blocker ends the whole beam before any of the three flux lookups.
  let panes=pane_visibility(top,room.sun.xyz,1e8);
  if(all(panes==vec3f(0))){return vec3f(0);}
  let tint=panes*wet_filter(top,room.sun.xyz*1e8)*(1.0-water_fresnel(room.sun.y,0.75019));
  let flux=pool_focus(uv,depth);
  // Separate wavelengths along the projected sun in the panel's own axes.
  let spread=vec2f(dot(room.sun.xyz,p.u.xyz)/p.u.w,dot(room.sun.xyz,p.v.xyz)/p.v.w)*(0.0034*depth);
  let split=vec3f(pool_focus(uv+spread,depth),flux,pool_focus(uv-spread,depth));
  let focus=mix(vec3f(flux),split,0.55);
  return tint*absorption(ray.w,p)*mix(vec3f(1),min(focus,vec3f(5)),0.88);
}`:""}
fn room_sun_visibility(x:vec3f${water?",ray:vec4f":""},limit:f32) -> vec3f {
  var visibility=1.0;
  ${shadows?`if(room.optics.z>0.0){
    let receiver=${water?"pool_shadow_position(x,ray)":"x"};
    let q=transpose(sun_frame())*(receiver-room.bounds.xyz-2.0*room.bounds.w)/(7.0*room.bounds.w);
    let uv=q.xy+0.5;
    let d=0.5-q.z;
    // A rotated grid of bilinear comparisons avoids locking the penumbra
    // to a pair of depth texel rows, especially under low sun.
    let a=vec2f(0.375,1.125)/${ATLAS}.0;
    let b=vec2f(a.y,-a.x);
    visibility=0.25*(prop_visibility(uv+a,d)+prop_visibility(uv-a,d)
      +prop_visibility(uv+b,d)+prop_visibility(uv-b,d));
  }`:""}
  return min(limit,visibility)*${water?"pool_sun(x,ray)":"room_visibility(x,room.sun.xyz,1e8)"};
}
fn room_sun_filter(x:vec3f${water?",ray:vec4f":""}) -> vec3f {
  return room_sun_visibility(x${water?",ray":""},1.0);
}
fn surface_sun(x:vec3f,n:vec3f) -> vec3f {
  ${water?`let ray=pool_ray(x);
  let nl=dot(n,ray.xyz)*pool_irradiance(ray);`:"let nl=dot(n,room.sun.xyz);"}
  if(nl<=0.0){return vec3f(0);}
  return room.sunlight.rgb*nl*room_sun_filter(x${water?",ray":""});
}
${glazing?daylightScatter:""}
fn baked_light(i:u32) -> vec3f {
  let base=room.radiance[i].rgb*room.panelScale.rgb;
  if(ROOM_MIXED){return base+room.solar[i].resolved*room.sampling.w;}
  return base*room.sampling.w;
}
fn cached_light(i:u32) -> vec3f {
  let light=baked_light(i);
  if(room.lamp.w<=0.0 && room.sky.w<2.0){return light;}
  var direct=vec3f(0);
  if(room.lamp.w>0.0){direct=room.cells[i].lamp.rgb*room.probeLo.w;}
  if(room.sky.w>=2.0){
    direct+=room.panelFlux[i].rgb*room.panelScale.rgb;
    if(ROOM_MIXED && room.ambient.w>0.0){direct+=room.solar[i].sky*room.sampling.w;}
  }
  return light+direct;
}
fn bilerp_light(i:u32,step:u32,f:vec2f) -> vec3f {
  return mix(mix(cached_light(i),cached_light(i+1u),f.x),
    mix(cached_light(i+step),cached_light(i+step+1u),f.x),f.y);
}
fn chart_light(id:u32,uv:vec2f) -> vec3f {
  let c=room.charts[id];
  let t=chart_coord(c,uv);
  return bilerp_light(chart_index(c,vec2u(t)),c.x,fract(t));
}
// Adjust only the lamp's diffuse share. Decode before interpolation so
// neighbouring cells cannot blend packed bits or steer a different light.
fn lamp_tilt(lamp:vec4f,n:vec3f,g:vec3f,response:f32) -> vec3f {
  let axis=unpack4x8snorm(u32(lamp.w)).xyz;
  let h=dot(axis,g);
  let focus=smoothstep(0.90,0.98,length(axis))*smoothstep(0.18,0.36,h);
  let ratio=clamp(1.0+dot(axis,n-g)/max(h,0.18),0.18,2.4);
  return lamp.rgb*(focus*(ratio-response));
}
fn lamp_relief(id:u32,uv:vec2f,n:vec3f,g:vec3f,response:f32) -> vec3f {
  if(room.lamp.w<=0.0 || dot(n,g)<=0.0 || dot(n-g,n-g)<1e-7){return vec3f(0);}
  let c=room.charts[id];
  let t=chart_coord(c,uv);
  let i=chart_index(c,vec2u(t));
  let a=mix(lamp_tilt(room.cells[i].lamp,n,g,response),lamp_tilt(room.cells[i+1u].lamp,n,g,response),fract(t.x));
  let b=mix(lamp_tilt(room.cells[i+c.x].lamp,n,g,response),lamp_tilt(room.cells[i+c.x+1u].lamp,n,g,response),fract(t.x));
  return mix(a,b,fract(t.y))*room.probeLo.w;
}
fn chart_moment(i:u32) -> vec4f {
  var m=room.chartMoment[i]*room.panelScale.w;
  if(ROOM_MIXED){m+=room.solar[i].moment*room.sampling.w;}
  else{m*=room.sampling.w;}
  if(room.sky.w>=2.0){
    let lamp=room.panelFlux[i];
    let luma=vec3f(0.2126,0.7152,0.0722);
    m+=vec4f(unpack4x8snorm(u32(lamp.w)).xyz,1.0)*dot(lamp.rgb*room.panelScale.rgb,luma);
    if(ROOM_MIXED && room.ambient.w>0.0){
      m+=vec4f(unpack4x8snorm(u32(room.solar[i].axis)).xyz,1.0)*dot(room.solar[i].sky,luma)*room.sampling.w;
    }
  }
  return m;
}
fn chart_response(id:u32,uv:vec2f,n:vec3f,g:vec3f,r:vec3f,rough:f32) -> vec2f {
  let tilt=n-g*dot(n,g);
  if(dot(n,g)<=0.0 || (rough<=0.26 && dot(tilt,tilt)<1e-7)){return vec2f(1);}
  let c=room.charts[id];
  let t=chart_coord(c,uv);
  let i=chart_index(c,vec2u(t));
  let a=mix(chart_moment(i),chart_moment(i+1u),fract(t.x));
  let b=mix(chart_moment(i+c.x),chart_moment(i+c.x+1u),fract(t.x));
  let m=mix(a,b,fract(t.y));
  let axis=m.xyz/max(m.w,1e-6);
  // Cosine sampling gives even a uniform sky a normal component. Only
  // tangential energy should create relief under diffuse illumination.
  let focus=smoothstep(0.68,0.98,length(axis));
  let broad=1.0+2.666667*dot(axis,tilt);
  let narrow=1.0+dot(axis,n-g)/max(dot(axis,g),0.18);
  // Recover a directional reflection from the same irradiance samples.
  // For constant radiance the cosine-weighted mean is 2/3 along g.
  // Subtract that bias before evaluating the lobe along the mirror ray.
  let axial=dot(axis,g);
  let slope=2.666667*(axis-g*axial)+g*clamp(12.0*axial-8.0,-1.0,1.0);
  let specular=1.0+0.68*dot(slope,r-g);
  return clamp(vec2f(mix(broad,narrow,focus),specular),vec2f(0.18),vec2f(2.4));
}
fn stain_at(i:u32) -> vec2f {
  return vec2f(room.cells[i].sky.w,room.cells[i].bounce.w);
}
fn chart_wear(id:u32,uv:vec2f) -> vec2f {
  let c=room.charts[id];
  let t=chart_coord(c,uv);
  let i=chart_index(c,vec2u(t));
  return mix(mix(stain_at(i),stain_at(i+1u),fract(t.x)),mix(stain_at(i+c.x),stain_at(i+c.x+1u),fract(t.x)),fract(t.y));
}
// The first angular moment gives the cosine convolution its directional
// response on uncharted geometry. Interpolate flux before normalizing.
fn axis_moment(i:u32) -> vec4f {
  let base=room.moment[i]*room.panelScale.w;
  if(ROOM_MIXED){return base+room.solar[u32(room.gridMin.w)+i].moment*room.sampling.w;}
  return base*room.sampling.w;
}
// Probe RGB contains one quarter of incident power, the spherical mean
// of a clamped cosine. Restore the cosine only for a focused return.
fn lamp_response(moment:vec4f,n:vec3f)->f32 {
  let axis=lamp_axis(moment);
  let focus=length(axis);
  return mix(1.0,4.0*max(0.0,dot(axis,n))/max(focus,1e-6),smoothstep(0.90,0.98,focus));
}
fn corner_offset(j:u32)->vec3u {
  return (vec3u(j)>>vec3u(0,1,2))&vec3u(1);
}
fn corner_weight(f:vec3f,offset:vec3u)->f32 {
  let w=select(1.0-f,f,offset!=vec3u(0));
  return w.x*w.y*w.z;
}
fn corner_index(offset:vec3u)->u32 {
  return offset.x+${NX}u*offset.y+${SLICE}u*offset.z;
}
struct ProbeRegion { f:vec3f, visible:u32, scale:f32, index:u32 }
fn probe_region(x:vec3f)->ProbeRegion {
  let t=probe_coord(x);
  let k=probe_index(t);
  let cut=room.chartMoment[u32(room.gridMin.w)+k];
  let f=fract(t);
  if(cut.w>=0.0){
    // Keep the original lower corner even for an exact upper weight.
    let split=(vec3u(u32(cut.w))&vec3u(1,2,4))!=vec3u(0);
    return ProbeRegion(select(f,select(vec3f(0),vec3f(1),x>=cut.xyz),split),255u,1,k);
  }
  // Test finite segments rather than closing a whole cell at a doorway.
  let low=probe_position(floor(t));
  let high=probe_position(floor(t)+1.0);
  var visible=255u;
  for(var word=0u;word<2u;word++){
    var bits=u32(cut[word]);
    while(bits!=0u){
      let p=room.panels[24u*word+firstTrailingBit(bits)];
      bits&=bits-1u;
      let side=dot(x-p.center.xyz,p.n.xyz);
      // Common at an exterior wall: the entire cell is on our side.
      let toward=p.n.xyz*sign(side);
      let nearest=select(low,high,toward<vec3f(0));
      if(dot(nearest-p.center.xyz,toward)>room.state.z){continue;}
      for(var j=0u;j<8u;j++){
        if((visible&(1u<<j))==0u){continue;}
        let q=select(low,high,corner_offset(j)!=vec3u(0));
        let other=dot(q-p.center.xyz,p.n.xyz);
        // The bake ignores hits inside its ray bias. A probe on the
        // panel can therefore see both rooms, regardless of winding.
        if(abs(other)<=room.state.z && all(abs(panel_uv(p,q))<=vec2f(1))){
          visible&=~(1u<<j);continue;
        }
        if((other>=0.0)==(side>=0.0)){continue;}
        let hit=x+(q-x)*(side/(side-other));
        if(all(abs(panel_uv(p,hit))<=vec2f(1))){visible&=~(1u<<j);}
      }
    }
  }
  if(visible==255u){return ProbeRegion(f,visible,1,k);}
  var support=0.0;
  for(var j=0u;j<8u;j++){
    if((visible&(1u<<j))!=0u){support+=corner_weight(f,corner_offset(j));}
  }
  // No reachable tap means no inferred contribution inside the enclosure.
  if(support<=0.0){return ProbeRegion(f,0u,0,k);}
  return ProbeRegion(f,visible,1.0/support,k);
}
fn probe_lamp(i:u32,region:ProbeRegion,n:vec3f)->vec3f {
  var flux=vec3f(0);
  var moment=vec4f(0);
  for(var j=0u;j<8u;j++){
    if((region.visible&(1u<<j))==0u){continue;}
    let offset=corner_offset(j);
    let lamp=room.cells[i+corner_index(offset)].lamp;
    let rgb=lamp.rgb*(region.scale*corner_weight(region.f,offset));
    flux+=rgb;
    // Decode before interpolation. Opposing returns cancel direction
    // without losing their energy or steering the other room lights.
    moment+=vec4f(unpack4x8snorm(u32(lamp.w)).xyz,1)*dot(rgb,vec3f(.2126,.7152,.0722));
  }
  return flux*(room.probeLo.w*lamp_response(moment,n));
}
fn grid_light(region:ProbeRegion,n:vec3f,v:vec3f,rough:f32) -> vec3f {
  let k=region.index;
  if(region.visible==0u){return vec3f(0);}
  let i=u32(room.gridMin.w)+k;
  var lamp=vec3f(0);
  if(room.lamp.w>0.0){lamp=probe_lamp(i,region,n);}
  if(room.sky.w>=2.0){
    // The baked directional colors include the panels. The moving lamp
    // updates independently and must never enter the accumulation.
    if(region.visible!=255u){return masked_lobes(region,n)+lamp;}
    return probe_diffuse(k,region.f,n)+lamp;
  }
  var a=vec4f(0);
  var flux=vec3f(0);
  for(var j=0u;j<8u;j++){
    if((region.visible&(1u<<j))==0u){continue;}
    let offset=corner_offset(j);
    let weight=region.scale*corner_weight(region.f,offset);
    let index=corner_index(offset);
    a+=axis_moment(k+index)*weight;
    flux+=baked_light(i+index)*weight;
  }
  let strength=length(a.xyz);
  let key=a.xyz/max(strength,1e-6);
  let facing=dot(key,n);
  let directionality=clamp(strength/max(a.w,1e-6),0.0,1.0);
  // Redirect a little of the forward studio fill toward the measured
  // aperture. Keep it out of unlit rooms and off back-facing surfaces.
  let wrap=max(0.0,0.18+0.82*facing);
  let fresnel=pow(1.0-clamp(dot(n,v),0.0,1.0),3.0);
  let rim=fresnel*wrap*(1.0-rough*0.5);
  let fill=room.sky.rgb*smoothstep(0.0,0.015,strength)*directionality;
  return lamp+flux*clamp(1.0+2.0*directionality*facing,0.08,3.0)+fill*(0.39*wrap*wrap+0.68*rim);
}
fn axis_sample(i:u32,dir:u32,w:f32) -> vec3f {
  let slot=i*6u+dir;
  let base=room.lobes[slot].rgb*room.panelScale.rgb;
  if(ROOM_MIXED){return (base+room.solarAxes[slot]*room.sampling.w)*w;}
  return base*w;
}
fn probe_gloss(i:u32,dirs:vec3u,w:vec3f) -> vec3f {
  return axis_sample(i,dirs.x,w.x)+axis_sample(i,dirs.y,w.y)+axis_sample(i,dirs.z,w.z);
}
${profile.filteredProbes?`
fn filtered_axis(i:u32,f:vec3f,dir:u32) -> vec4f {
  // Use the already wall-clipped fractions, including exact upper
  // corners, without allowing a tap to enter the adjacent slab.
  let start=vec3u(i%${NX}u,(i/${NX}u)%${NY}u,i/${SLICE}u);
  let p=clamp(vec3f(start)+f,vec3f(0),probe_size-1.0);
  let dims=probe_size*vec3f(select(1.0,2.0,ROOM_MIXED),1,6);
  let uvw=(p+vec3f(0.5,0.5,0.5+f32(dir)*probe_size.z))/dims;
  let base=textureSampleLevel(probe_map,mirror_sampler,uvw,0.0);
  // Keep both terms on the same interpolation path as the sun dims.
  // Switching precision at unit gain would also shift unrelated colors.
  if(ROOM_MIXED){
    let sun=textureSampleLevel(probe_map,mirror_sampler,uvw+vec3f(0.5,0,0),0.0);
    return vec4f(base.rgb*room.panelScale.rgb+sun.rgb*room.sampling.w,base.a+sun.a);
  }
  return vec4f(base.rgb*room.panelScale.rgb,base.a);
}`:""}
// Flat faces can use one of the six lobes at each corner. Keep the
// generic path for varying normals and glossy rays. Even a tiny nonzero
// component can pick up a bright source on a different axis.
var<private> perturbed_normal:bool;
fn probe_diffuse(i:u32,f:vec3f,n:vec3f) -> vec3f {
  let used=vec3u(n!=vec3f(0));
  if(perturbed_normal || normal_spread!=0.0 || used.x+used.y+used.z!=1u){
    return probe_reflection(i,f,n);
  }
  let axis=used.y+2u*used.z;
  let dir=2u*axis+u32(n[axis]<0.0);
  let w=n[axis]*n[axis];
  ${profile.filteredProbes?`{
    let sample=filtered_axis(i,f,dir);
    if(sample.a==0.0){return sample.rgb*(w*select(room.sampling.w,1.0,ROOM_MIXED));}
  }`:""}
  let a=mix(axis_sample(i,dir,w),axis_sample(i+1u,dir,w),f.x);
  let b=mix(axis_sample(i+${NX}u,dir,w),axis_sample(i+${NX+1}u,dir,w),f.x);
  let c=mix(axis_sample(i+${SLICE}u,dir,w),axis_sample(i+${SLICE+1}u,dir,w),f.x);
  let e=mix(axis_sample(i+${SLICE+NX}u,dir,w),axis_sample(i+${SLICE+NX+1}u,dir,w),f.x);
  return mix(mix(a,b,f.y),mix(c,e,f.y),f.z)*select(room.sampling.w,1.0,ROOM_MIXED);
}
fn masked_lobes(region:ProbeRegion,d:vec3f)->vec3f {
  let dirs=select(vec3u(0,2,4),vec3u(1,3,5),d<vec3f(0));
  var rgb=vec3f(0);
  for(var j=0u;j<8u;j++){
    if((region.visible&(1u<<j))==0u){continue;}
    let offset=corner_offset(j);
    let weight=region.scale*corner_weight(region.f,offset);
    rgb+=probe_gloss(region.index+corner_index(offset),dirs,d*d)*weight;
  }
  return rgb*select(room.sampling.w,1.0,ROOM_MIXED);
}
fn rough_reflection(region:ProbeRegion,d:vec3f) -> vec3f {
  if(region.visible!=255u){return masked_lobes(region,d);}
  return probe_reflection(region.index,region.f,d);
}
fn probe_reflection(i:u32,f:vec3f,d:vec3f) -> vec3f {
  let dirs=select(vec3u(0,2,4),vec3u(1,3,5),d<vec3f(0));
  let w=d*d;
  ${profile.filteredProbes?`{
    let x=filtered_axis(i,f,dirs.x);
    let y=filtered_axis(i,f,dirs.y);
    let z=filtered_axis(i,f,dirs.z);
    if(!any((vec3f(x.a,y.a,z.a)>vec3f(0)) & (w>vec3f(0)))){
      return (x.rgb*w.x+y.rgb*w.y+z.rgb*w.z)*select(room.sampling.w,1.0,ROOM_MIXED);
    }
  }`:""}
  return probe_corners(i,f,dirs,w);
}
fn probe_corners(i:u32,f:vec3f,dirs:vec3u,w:vec3f) -> vec3f {
  let a=mix(probe_gloss(i,dirs,w),probe_gloss(i+1u,dirs,w),f.x);
  let b=mix(probe_gloss(i+${NX}u,dirs,w),probe_gloss(i+${NX+1}u,dirs,w),f.x);
  let c=mix(probe_gloss(i+${SLICE}u,dirs,w),probe_gloss(i+${SLICE+1}u,dirs,w),f.x);
  let e=mix(probe_gloss(i+${SLICE+NX}u,dirs,w),probe_gloss(i+${SLICE+NX+1}u,dirs,w),f.x);
  return mix(mix(a,b,f.y),mix(c,e,f.y),f.z)*select(room.sampling.w,1.0,ROOM_MIXED);
}
// Integrate along the visible view segment. Reject occluded samples even
// when the wall between the light and the camera is outside the frustum.
fn beam(x:vec3f,v:vec3f,depth:f32) -> vec3f {
  if(room.cone.w < -1.0 || room.lamp.w<=0.0 || depth<=0.0){return vec3f(0);}
  // Clip the view segment to the finite cone before integration. Uniform
  // steps from camera to wall produce disconnected rings in narrow beams.
  let rel=x-room.lamp.xyz;
  let axis=room.cone.xyz;
  let k=room.cone.w*room.cone.w;
  let u=dot(axis,v);
  let h=dot(axis,rel);
  let closest=-dot(v,rel);
  let off=rel+v*closest;
  let half2=room.lamp.w*room.lamp.w-dot(off,off);
  if(half2<=0.0 || max(h,h+u*depth)<=0.0){return vec3f(0);}
  let halfSpan=sqrt(half2);
  var lo=max(0.0,closest-halfSpan);
  var hi=min(depth,closest+halfSpan);
  var a=u*u-k;
  var b=h*u+k*closest;
  var c=h*h-k*dot(rel,rel);
  var disc=b*b-a*c;
  if(room.cone.w<0.0){
    // sin²(theta) |p|² - |axis cross p|² avoids subtracting nearly
    // equal squared lengths for rays that run along the beam.
    let s2=-room.cone.w*(1.0+0.25*room.cone.w);
    let lateral=cross(axis,rel);
    let slope=cross(axis,v);
    a=s2-dot(slope,slope);
    b=-s2*closest-dot(lateral,slope);
    c=s2*dot(rel,rel)-dot(lateral,lateral);
    // A transverse ray can lose both roots to cancellation in b²−ac.
    // Express the discriminant in the plane perpendicular to the ray.
    let miss=dot(slope,off);
    disc=(1.0-s2)*(s2*dot(off,off)-miss*miss);
  }
  if(abs(a)<select(1e-6,1e-6*(-room.cone.w),room.cone.w<0.0)){
    if(b>0.0){lo=max(lo,-0.5*c/b);}
    else if(b<0.0){hi=min(hi,-0.5*c/b);}
    else if(c<=0.0){return vec3f(0);}
  }else{
    if(disc<=0.0 && a<0.0){return vec3f(0);}
    let radius=sqrt(max(0.0,disc))/abs(a);
    let center=-b/a;
    if(a<0.0){lo=max(lo,center-radius);hi=min(hi,center+radius);}
    else if(u>0.0){lo=max(lo,center+radius);}
    else{hi=min(hi,center-radius);}
  }
  if(hi<=lo){return vec3f(0);}
  // Equiangular samples concentrate work near the bulb. The change of
  // variable integrates inverse-square falloff with a finite source radius.
  let r=sqrt(dot(off,off)+0.25);
  let start=atan((lo-closest)/r);
  let stepAngle=(atan((hi-closest)/r)-start)/6.0;
  var haze=vec3f(0);
  for(var j=0;j<6;j++){
    let delta=off+v*(r*tan(start+(f32(j)+0.5)*stepAngle));
    let dist=max(length(delta),room.state.z);
    let d=delta/dist;
    let weight=lamp_cone(d);
    if(weight>0.0 && dist<room.lamp.w){
      let t=dist/room.lamp.w;
      let falloff=1.0-t*t*t*t;
      haze+=weight*falloff*falloff*room_visibility(room.lamp.xyz,d,dist);
    }
  }
  return haze*room.lampColor.rgb*(0.00085*stepAngle/r);
}
// A pool surface or a pane can sit flush with the deck. Only opaque
// receivers should pick up the floor's direct and indirect contact terms.
fn floor_receiver(id:i32,n:vec3f) -> bool {
  return id>=0 && n.y>0.7 && room.panels[id].color.w==0.0;
}
// The lightmap is too coarse for a narrow gap between a prop and a wall.
// Evaluate the gap in the box frame so silhouettes stay attached in motion.
// Diffuse visibility includes the instanced boxes. Only the compact
// support below a prop also attenuates its reflected light.
${profile.filteredContacts?`
fn floor_contact(x:vec3f) -> f32 {
  let q=support_uv(x);
  if(abs(support_height(x.y))>0.025 || any(abs(q-0.5)>vec2f(0.5))){return 1.0;}
  let center=textureSampleLevel(contacts,mirror_sampler,q,0,0.0).r;
  return 1.0-0.45*center*center-textureSampleLevel(contacts,mirror_sampler,q,1,0.0).r;
}
// Limit the live shadow only at the caster itself, where bias can open
// a light gap. The broad halo attenuates ambient illumination separately.
fn floor_sun(x:vec3f) -> f32 {
  let q=support_uv(x);
  if(abs(support_height(x.y))>0.025 || any(abs(q-0.5)>vec2f(0.5))){return 1.0;}
  return 1.0-smoothstep(0.85,1.0,textureSampleLevel(contacts,mirror_sampler,q,0,0.0).r);
}
`:`
fn support_at(ij:vec2i) -> f32 {
  let p=vec2u(clamp(ij,vec2i(0),vec2i(${CONTACT-1})));
  return unpack2x16float(room.supportMap[p.y*${CONTACT/2}u+p.x/2u])[p.x%2u];
}
${supportRings}
// Integrate the near horizon from the lowest caster over the primary
// floor. Tiny chair feet and rail flanges survive the coarse diffuse bake.
fn floor_contact(x:vec3f) -> f32 {
  if(ROOM_SUPPORT_WORDS<=4u || abs(support_height(x.y))>0.025){return 1.0;}
  let q=support_uv(x);
  if(any(abs(q-0.5)>vec2f(0.5))){return 1.0;}
  let st=q*${CONTACT}.0-0.5;
  let i=vec2i(floor(st));
  let f=fract(st);
  let center=mix(mix(support_at(i),support_at(i+vec2i(1,0)),f.x),
    mix(support_at(i+vec2i(0,1)),support_at(i+vec2i(1)),f.x),f.y);
  return 1.0-0.45*center*center-support_rings(i);
}`}
fn contact_visibility(x:vec3f,n:vec3f) -> vec2f {
  var blocked=0.0;
  var support=0.0;
  for(var i=0u;i<u32(room.boxCount.x);i++){
    let b=room.boxes[i];
    let d=b.center.xyz-x;
    if(b.center.w<0.0){
      // The lower surface can obscure a support even where the camera
      // hides the gap. A point on the prop itself is above this slice.
      // A closed, flat-topped support also occludes the underside resting
      // on it. A sphere or open tube has no such upper plane.
      let below=n.y<0.0;
      if(below && b.y.w==0.0){continue;}
      let height=select(d.y,-d.y-b.y.w,below)/(-b.center.w);
      if(height < -0.04 || height>=1.0){continue;}
      let uv=vec2f(dot(d,b.x.xyz),dot(d,b.y.xyz));
      let r2=dot(uv,uv);
      let gap=1.0-smoothstep(0.0,1.0,abs(height));
      let core=1.0-smoothstep(b.x.w,1.0,r2);
      support=max(support,gap*core*abs(n.y));
      continue;
    }
    if(dot(d,d)>b.center.w){continue;}
    let axes=mat3x3f(b.x.xyz,b.y.xyz,b.z.xyz);
    let size=vec3f(b.x.w,b.y.w,b.z.w);
    // A plane tangent to its own box has no volume above the horizon.
    let h=dot(d,n)+dot(abs(n*axes),size);
    if(h<=room.state.z){continue;}
    let gap=length(max(abs(d*axes)-size,vec3f(0)));
    let reach=min(h,min(size.x,min(size.y,size.z)));
    let weight=max(0.0,1.0-gap/reach);
    blocked=max(blocked,weight*weight);
  }
  // A cap under a polished prop masks the environment on the return
  // path too. Fade the reflection smoothly as the gap closes.
  let spec=1.0-0.76*support;
  return vec2f(1.0-0.76*max(blocked,support),select(spec,spec*spec,n.y<0.0));
}
fn reflected_light(origin:vec3f,d:vec3f,h:RoomHit,cone:f32,extent:vec2f) -> vec3f {
  if(h.id<0){return sky_reflection(d,cone);}
  let p=room.panels[h.id];
  let hn=faceForward(p.n.xyz,d,p.n.xyz);
  let q=origin+h.t*d+hn*room.state.z;
  ${water?`if(p.n.w<0.0){
    // A polished object sees the pool below, not a backlit window.
    return mix(rough_reflection(probe_region(q),d),outdoor_light(reflect(d,vec3f(0,1,0))),water_fresnel(abs(d.y),0.75019));
  }`:""}
  let texel=filtered_map(p.tex_u,p.tex_v,h.uv,extent);
  // Charts are baked for the outward normal. The underside of a
  // bench cannot reflect the illumination of its sunlit top.
  let back=dot(hn,p.n.xyz)<0.0 && p.color.w==0.0;
  var bounce=chart_light(u32(h.id),h.uv);
  if(back){bounce=grid_light(probe_region(q),hn,-d,1.0);}
  let emission=panel_emission(u32(h.id),p,h.uv,back,extent,texel.rgb);
  let radiance=emission+p.color.rgb*texel.rgb*(bounce
    +(surface_sun(q,hn)+lamp_flux(q,hn))*0.31830989);
  if(p.color.w<=0.0){return radiance;}
  let sky=sky_reflection(d,cone);
  return mix(sky,radiance*(1.0-p.color.w)+sky*p.color.rgb*texel.rgb*p.color.w,texel.a);
}
var<private> normal_spread:f32;
// A narrow rounded edge on a closed rectangular solid catches highlights
// from adjacent faces. Restrict to the exterior so a room shell, cut-out
// plane or an authored normal map never receives an inverted bevel.
fn box_finish(id:i32,x:vec3f,n:vec3f) -> vec3f {
  if(id<0 || room.panels[id].center.w!= -6.0){return n;}
  var face=id;
  var radius=room.bounds.w*0.0025;
  for(var j=id;j<id+6;j++){
    let side=room.panels[j];
    if(dot(side.n.xyz,n)>0.8){face=j;}
    radius=min(radius,0.065*min(side.u.w,side.v.w));
  }
  let p=room.panels[face];
  if(dot(n,p.n.xyz)<0.8 || radius<=0.0 || dot(p.center.xyz-room.panels[id].tex_v.xyz,p.n.xyz)<=0.0){return n;}
  let uv=panel_uv(p,x);
  let edge=(1.0-abs(uv))*vec2f(p.u.w,p.v.w);
  if(min(edge.x,edge.y)>radius){return n;}
  let tilt=sign(uv)*(1.0-smoothstep(vec2f(0),vec2f(radius),edge));
  return normalize(n+0.92*(p.u.xyz*tilt.x+p.v.xyz*tilt.y));
}
${glazing?"var<private> pane_opacity:f32;":""}
fn surface_light(id:i32,x:vec3f,n:vec3f,v:vec3f,base:vec3f,metal:f32,rough:f32,f0:vec3f,lit:vec3f,depth:f32${horizon?",horizon:f32":""}) -> vec3f {
  let origin=x+n*room.state.z;
  // A fully metallic prop has no substrate. Its broad reflection comes
  // entirely from rough_reflection, even at the matte cutoff.
  let needsDiffuse=id>=0 || metal!=1.0;
  var indirect=vec3f(0);
  var glossyCorrection=vec3f(0);
  var relief=vec3f(0);
  var finish=rough;
  var planar=vec4f(0);
  var tint=vec3f(1);
  var reflectedN=n;
  ${water?"var waterFace=false; var reflectedPath=1e8; var sparkleN=n; var subpixel=0.0; var unresolved=0.0; var froth=0.0; var film=0.0;":""}
  var contact=1.0;
  var region:ProbeRegion;
  if(id<0){
    if(needsDiffuse){
      region=probe_region(origin);
      indirect=grid_light(region,n,v,rough);
    }
  }else{
    var face=id;
    var best=-1.0;
    for(var j=id;j<id+i32(abs(room.panels[id].center.w));j++){
      let score=dot(room.panels[j].n.xyz,n);
      if(score>best){face=j;best=score;}
    }
    let p=room.panels[face];
    let uv=panel_uv(p,x);
    let response=chart_response(u32(face),uv,n,p.n.xyz,reflect(-v,n),rough);
    let irradiance=chart_light(u32(face),uv);
    relief=lamp_relief(u32(face),uv,n,p.n.xyz,response.x);
    indirect=irradiance*response.x;
    glossyCorrection=irradiance*(response.y-response.x);
    ${water?`waterFace=f32(face+1)==room.optics.x;
    if(waterFace){
      let size=vec2f(p.u.w,p.v.w);
      let scale=5.0/max(size.x,size.y);
      let st=uv*size*scale;
      let surface=water_surface(p,uv);
      let swell=surface.xyz;
      let axes=mat2x3f(p.u.xyz,p.v.xyz);
      let slope=swell*axes;
      let gap=max(vec2f(0),1.0-abs(uv))*size*scale;
      let edge=sign(uv)*0.22*exp(-95.0*gap);
      let side=select(-1.0,1.0,v.y>=0.0);
      let up=vec3f(0,1,0);
      let rim=smoothstep(0.0,0.07,min(gap.x,gap.y));
      // Shelter fine ripples on the lee side of the dominant travelling wave.
      let windward=smoothstep(-0.1,0.1,dot(slope,normalize(vec2f(3,1))));
      let pixel=transpose(axes)*water_pixel*scale;
      // Shelter damps long wind waves. Local circulation still excites
      // surface tension waves, including in an enclosed basin.
      // Carry the short waves with the underlying swell. Limit advection
      // in a wake and widen the footprint as the wave fronts compress.
      let drift=room.boxCount.w*slope*inverseSqrt(1.0+1600.0*dot(slope,slope));
      let distortion=vec2f(sin(st.x*3.2+st.y*3.6+room.optics.y),cos(st.y*4.7-3.8*st.x-room.optics.y*1.3));
      let fine=capillary(st+0.21*slope+1.8*drift+0.054*distortion,pixel*(1.0+0.52*room.boxCount.w),
        rim*mix(0.37,0.94,windward));
      if(surface.w>0.0 && side>0.0){
        let width=max(length(pixel[0]),length(pixel[1]));
        let parcel=st+0.13*slope;
        let clump=foam_patch(st*6.0,width*6.0);
        let bubbles=foam_patch(parcel*21.0,width*21.0);
        let pores=foam_patch(parcel*79.0,width*79.0);
        let mass=0.35*clump+0.26*bubbles+0.39*pores;
        froth=rim*surface.w*smoothstep(0.56,0.87,mass)*0.58;
      }
      subpixel=fine.z;
      let medium=circulation(st,false);
      let resolvedBand=1.0-smoothstep(0.028,0.095,max(length(pixel[0]),length(pixel[1])));
      let lost=dot(medium,medium)*(1.0-resolvedBand)*0.5;
      subpixel+=lost;
      unresolved=fine.w+lost;
      let detail=axes*(fine.xy+medium*resolvedBand*rim);
      let wave=mix(up,swell,rim);
      // Let the large reflected image and transmitted bed follow just the
      // resolved shoulder. Compact sources see the full local slope.
      let resolved=mix(0.30,0.78,room.boxCount.w);
      reflectedN=normalize(wave-axes*edge-resolved*detail*mix(1.0,1.58,room.boxCount.w))*side;
      // Hide back-facing wave facets at grazing angles. Otherwise the
      // reflected ray hits this very same plane from just above the surface.
      let nv=dot(v,reflectedN);
      let limit=0.56*abs(v.y);
      if(nv<limit){
        reflectedN=normalize(mix(reflectedN,up*side,(limit-nv)/(abs(v.y)-nv)));
      }
      sparkleN=normalize(reflectedN-(1.0-resolved)*detail*side);
      finish=clamp(rough,0.035,0.16);
    }else if(room.optics.x>0.0 && p.color.w==0.0 && n.y<0.85){
      indirect+=window_return(u32(face),uv,x);
    }`:""}
    if(p.color.w>0.0 && p.n.w>=0.0){
      // A clear pane transmits the scene already in the framebuffer.
      // Only its scattering fraction can turn incident sun into diffuse
      // radiance. Preserve the backlighting of translucent stained glass.
      let back=max(-dot(n,room.sun.xyz),0.0);
      let scatter=1.0-smoothstep(0.48,1.0,p.color.w);
      glossyCorrection*=scatter;
      relief*=scatter;
      indirect=scatter*(indirect+p.color.w*(analytic_sky(room.sky.rgb,-n,1)+room.sunlight.rgb*back*0.31830989));
    }
    // Vary finish in surface space. Keep photographic color in its own map.
    if(p.n.w==1.0 && p.color.w==0.0 && p.emission.w==0.0){
      let xy=uv*vec2f(p.u.w,p.v.w)*3.0/room.bounds.w;
      let mottling=sin(dot(xy,vec2f(2.7,1.35))+sin(xy.y*4.2))*sin(xy.y*3.73+xy.x);
      finish=clamp(rough+0.09*mottling,0.02,1.0);
      tint*=1.0+0.055*mottling;
    }
    ${water?`if(room.optics.x>0.0 && abs(p.n.y)<0.25 && p.color.w==0.0 && p.emission.w==0.0){
      let pool=room.panels[u32(room.optics.x)-1u];
      let scale=4.0/min(pool.u.w,pool.v.w);
      let distance=(abs(panel_uv(pool,x))-1.0)*vec2f(pool.u.w,pool.v.w)*scale;
      let above=(x.y-pool.center.y)*scale;
      if(abs(max(distance.x,distance.y))<0.12 && abs(above)<0.23){
        let width=scale*max(length(water_pixel[0]),length(water_pixel[1]));
        let along=dot(x,cross(p.n.xyz,vec3f(0,1,0)))*scale;
        let deposit=foam_patch(vec2f(along*8.0,above*31.0),width*31.0);
        let wet=1.0-smoothstep(0.0,0.13+0.06*deposit,abs(above));
        let chalk=(1.0-smoothstep(0.006,0.028+width,abs(above-0.038)))*deposit;
        tint*=1.0-0.24*wet+0.41*chalk;
        finish=mix(finish,0.12,wet*(1.0-chalk));
      }
    }`:""}
    ${water?`if(p.n.y>0.999 && n.y>0.65 && p.color.w==0.0 && p.emission.w==0.0 && metal<0.05 && rough>0.16 && rough<0.85){
      let coat=deck_film(p,uv,x,rough);
      film=coat.x;
      // A water coating smooths the microfacets and attenuates the
      // substrate on both trips. Preserve the original dry finish.
      reflectedN=normalize(mix(n,p.n.xyz,0.79*film));
      finish=mix(finish,0.075,film);
      tint*=mix(vec3f(1),vec3f(0.47,0.51,0.54),coat.y)+coat.z*vec3f(1,0.96,0.88);
    }`:""}
    if(abs(p.n.y)<0.15 && p.color.w==0.0 && metal<0.5){
      let wear=chart_wear(u32(face),uv);
      if(any(wear>vec2f(0.001))){
        let along=dot(x,cross(p.n.xyz,vec3f(0,1,0)))/room.bounds.w;
        let a=along*157.0+0.4*sin(x.y*6.0/room.bounds.w);
        let flow=0.38+0.62*pow(abs(sin(a+sin(a*0.53))*cos(a*1.97)),2.0);
        tint*=1.0-flow*(vec3f(0.4,0.34,0.27)*wear.x+vec3f(0.18,0.55,0.78)*wear.y);
        finish=mix(finish,0.26,flow*wear.x);
      }
    }
    ${mirror?`${water?`let deck=film>0.0 && room.eye.w==room.optics.x && projected_mirror() &&
      abs(support_height(x.y))<=0.025 && room.eye.y>x.y && reflect(-v,reflectedN).y>0.001;`:""}
    if((f32(face+1)==room.eye.w${water?" || deck":""}) && finish<0.52){
      var center=uv*0.5+0.5;
      if(p.n.w>=0.0 && projected_mirror()){
        let clip=room.mirrorClip*vec4f(x,1);
        center=mirror_uv(clip);
        if(p.n.w>=2.0){
          // Perturb the virtual sightline, not the texture axes. A small
          // ripple should not move farther on a larger floor chart.
          let ray=reflect(reflect(-v,reflectedN),p.n.xyz);
          center=mirror_uv(clip+room.mirrorClip*vec4f(ray*length(x-room.eye.xyz)*0.25,0));
        }
      }else if(p.n.w>=2.0){
        center+=vec2f(dot(reflectedN,p.u.xyz),dot(reflectedN,p.v.xyz))*0.16;
      }
      ${water?`if(waterFace || deck){
        let hit=water_mirror(room.panels[u32(room.optics.x)-1u],x,reflect(-v,reflectedN),center);
        center=hit.xy;
        reflectedPath=hit.z;
      }`:""}
      var r=finish*finish*0.052;
      ${water?`if(waterFace){
        let pixel=max(length(water_pixel[0]),length(water_pixel[1]));
        let footprint=min(2.0/${ATLAS}.0,0.24*pixel/min(p.u.w,p.v.w));
        if(projected_mirror()){
          r=max(r,0.38/${ATLAS}.0+0.10*sqrt(subpixel));
        }else{
          r=max(r,footprint+0.0016*smoothstep(0.5,2.0,reflectedPath));
        }
      }`:""}
      if(all(abs(center-0.5)<=vec2f(0.5))){
        var kernel=mat2x2f(r,0,0,r);
        ${water?`if((waterFace || deck) && projected_mirror()){
          kernel=mirror_taps(mirror_kernel(x,reflectedN,reflect(-v,reflectedN),reflectedPath,r));
        }`:""}
        let a=kernel[0];
        let b=kernel[1];
        if(compact_mirror(center,a,b)){
          planar=textureSampleLevel(mirror_map,mirror_sampler,center,0.0);
        }else{
          planar=0.25*(textureSampleLevel(mirror_map,mirror_sampler,center+a,0.0)
            +textureSampleLevel(mirror_map,mirror_sampler,center-a,0.0)
            +textureSampleLevel(mirror_map,mirror_sampler,center+b,0.0)
            +textureSampleLevel(mirror_map,mirror_sampler,center-b,0.0));
        }
      }
      // Dry receivers use proximity for contact. Water returns separately.
      contact=1.0-0.76*smoothstep(0.5,1.0,planar.a);
      ${water?`if(waterFace || deck){
        // Decode the projected height before using filtered alpha for coverage.
        let level=room.panels[u32(room.optics.x)-1u].center.y;
        let h=abs(room.eye.y-level);
        let y=reflectedPath*abs(reflect(-v,reflectedN).y)+max(x.y-level,0.0);
        planar.a=saturate(planar.a/(1.0-0.5*y/max(y+h,0.00001)));
        if(deck){planar*=film;contact=1.0;}
      }else`:""}{planar.a=min(1.0,planar.a*2.0);}
    }`:""}
  }
  ${water?`if(needsDiffuse && !waterFace){indirect+=pool_return(x,n)*0.31830989;}`:""}
  ${volume?`if(needsDiffuse${opaque?" && "+opaque:""}){
    let nearbyLight=local_diffuse(x,n,indirect);
    relief*=nearbyLight/max(indirect,vec3f(1e-7));
    indirect=nearbyLight;
  }`:""}
  var visibility=vec2f(1);
  if(room.boxCount.x>0.0){
    visibility=contact_visibility(x,n);
    indirect*=visibility.x;
  }
  if(floor_receiver(id,n)){
    let ao=floor_contact(x);
    ${profile.filteredContacts?`let combined=min(visibility.x,ao);
    indirect*=combined/max(visibility.x,1e-6);
    visibility.x=combined;`:"contact*=ao;"}
  }
  let diffuse=indirect+relief*visibility.x;
  var rgb=tint*(lit+base*(1.0-metal)*diffuse*(1.0-f0));
  let blur=smoothstep(0.12,0.52,finish);
  let d=reflect(-v,reflectedN);
  var reflected=vec3f(0);
  var glint=vec3f(0);
  var reflection:ReflectionHit;
  var cone=max(finish*finish,2.0*normal_spread);
  // Coverage masks both the sharp room image and the emitter glint.
  // Underwater reflection still needs the distance to the traced panel.
  let covered=planar.w==1.0${water?" && !waterFace":""};
  if(!covered && (blur<1.0 || (room.sky.w>=2.0 && finish<0.68))){
    // Intersect the reflected view ray with the same world-space surfaces
    // used by the baker. The reflected point can be behind the camera.
    ${water?`if(waterFace){
      // Account for the water normals spanned by a pixel at grazing angles.
      let span=max(length(water_pixel[0]),length(water_pixel[1]));
      let surface=room.panels[id];
      cone+=min(0.09,span*4.0/max(surface.u.w,surface.v.w)+2.0*sqrt(subpixel));
    }`:""}
    reflection=trace_panels(origin,d,1e8,cone,finish*finish);
    // Retain the narrow emitter after the wider room image has faded
    // into probe lighting. Split its energy over the same crossfade.
    glint=reflection.light.rgb*(reflection.light.w*(1.0-planar.w)*(1.0-smoothstep(0.42,0.68,finish)));
  }
  if(covered){
    reflected=planar.rgb;
  }else if(blur<1.0){
    let h=reflection.hit;
    var extent=vec2f(0);
    if(h.id>=0){extent=panel_cone(room.panels[h.id],d,h.t,cone);}
    var incoming=reflected_light(origin,d,h,cone,extent);
    // Diffuse irradiance at the eye-facing surface is unrelated to
    // either side of a reflected seam. For a lobe crossing a panel
    // edge, trace one additional ray just beyond that edge.
    if(((id<0 && metal>0.0)${water?" || waterFace || film>0.0":""}) && h.id>=0 && cone>0.0 && reflection.light.w==0.0){
      let edge=(1.0-abs(h.uv))/max(extent,vec2f(0.00001));
      let distance=min(edge.x,edge.y);
      if(distance<1.0){
        let p=room.panels[h.id];
        let axis=select(p.v.xyz*sign(h.uv.y)*extent.y*p.v.w,p.u.xyz*sign(h.uv.x)*extent.x*p.u.w,edge.x<edge.y);
        let across=normalize(d+axis*((0.5+0.5*distance)/h.t));
        let second=trace_panels(origin,across,1e8,cone,finish*finish).hit;
        var spread=vec2f(0);
        if(second.id>=0){spread=panel_cone(room.panels[second.id],across,second.t,cone);}
        incoming=mix(incoming,reflected_light(origin,across,second,cone,spread),0.5*(1.0-smoothstep(0.0,1.0,distance)));
      }
    }
    incoming=mix(incoming,reflection.light.rgb,reflection.light.w);
    ${volume?`if(id<0 && metal>0.0 && finish<0.4){
      let local=nearby_prop(origin,n,d,h.t,cone);
      let confidence=smoothstep(0.0,0.35,metal)*(1.0-smoothstep(0.2,0.4,finish))*(1.0-reflection.light.w);
      incoming+=(local.rgb-incoming*local.a)*(0.85*confidence);
    }`:""}
    reflected=incoming*(1.0-planar.w)+planar.rgb;
    ${water?`if(waterFace && v.y<0.0){
      // pool_view handles eye to interface. The reflected segment ends
      // at the nearer of the room or a prop, even under total reflection.
      let limit=4.0*max(room.panels[id].u.w,room.panels[id].v.w);
      let travel=min(limit,min(h.t,select(1e8,reflectedPath,planar.a>0.5)));
      reflected=water_column(reflected,x,x+d*travel,0.5);
    }`:""}
  }
  // A scuffed surface broadens the reflected image rather than abruptly
  // losing all environment light. Very matte dielectrics reuse irradiance.
  if(blur>0.0){
    var wide=indirect+glossyCorrection*visibility.x;
    if(metal>0.0 || finish<0.52){
      // Surface variation can cross the matte cutoff within one tile.
      // Fade the broad lobe into irradiance before dropping its lookup.
      let weight=select(1.0-smoothstep(0.36,0.52,finish),1.0,metal>0.0);
      // Reuse the exact same visible corners for both lobes of a prop.
      if(id>=0 || !needsDiffuse){region=probe_region(origin);}
      wide=mix(wide,rough_reflection(region,d),weight);
    }
    reflected=mix(reflected,wide+glint,blur);
  }
  ${water?`if(waterFace){
    // Once the refracted scene is resolved, compositing the original straight
    // view over it would put a second floor through the submerged geometry.
    let immersed=v.y<0.0;
    let eta=select(0.75019,1.333,immersed);
    let ray=refract(-v,reflectedN,eta);
    // Outside Snell's window the underside acts as a perfect mirror.
    if(dot(ray,ray)<0.5){
      water_reflection=1.0;
      return reflected;
    }
    let h=room_hit(x,ray,1e8);
    var prop=vec4f(0);
    if(!immersed && room.boxCount.y==0.0){
      prop=submerged(room.panels[id],x,v,ray,h.t);
      water_resolved=prop.w>0.0 || (h.id>=0 && room.panels[max(h.id,0)].color.w==0.0);
    }
    let deep=vec3f(0.025,0.22,0.27)*(indirect+room.sky.rgb);
    var through=deep;
    if(immersed){through=outdoor_light(ray);}
    if(prop.w>0.0){
      through=water_column(prop.rgb,x,x+ray*prop.w,0.5);
    }else if(h.id>=0){
      let bottom=room.panels[h.id];
      var hn=faceForward(bottom.n.xyz,ray,bottom.n.xyz);
      let q=x+ray*h.t+hn*room.state.z;
      let base=panel_map(bottom,h.uv).rgb;
      var diffuse=bottom.color.rgb*base;
      var ambient=chart_light(u32(h.id),h.uv);
      var glaze=0.0;
      if(!immersed){
        if(bottom.n.w>=2.0 && bottom.tex_u.w!=0.0){
          let tile=wet_glaze(bottom,h.uv,ray,hn);
          diffuse*=tile.color;
          hn=tile.normal;
          glaze=tile.roughness;
        }
        if(room.gridStep.w>0.0){
          let pool=room.panels[id];
          let st=0.5+0.5*panel_uv(pool,q);
          let wave=textureSampleLevel(pool_flux,mirror_sampler,st,1,0.0).b;
          let depth=saturate((pool.center.y-q.y)/room.optics.w);
          // The irradiance on the surface also enters the water. Use
          // the local chart so an enclosed, unlit pool remains dark.
          let incident=chart_light(u32(id),st*2.0-1.0);
          let transmission=absorption(depth*room.optics.w,pool);
          // The baked bed already sees the sky inside Snell's window.
          // Use a small forward-scattering fill and focus the clear part
          // into bright folds, leaving troughs between the wave fronts.
          ambient+=incident*transmission*(0.23*max(0.0,hn.y));
          ambient*=mix(1.0,min(5.0,wave),0.94*depth);
        }
      }
      let sun=surface_sun(q,hn);
      let emission=panel_emission(u32(h.id),bottom,h.uv,dot(ray,bottom.n.xyz)>0.0,vec2f(0),base);
      through=emission+diffuse*(ambient+(sun+lamp_flux(q,hn))*0.31830989);
      if(glaze>0.0 && any(sun>vec3f(0))){
        let light=pool_ray(q).xyz;
        let h=normalize(light-ray);
        let nh=saturate(dot(h,hn));
        let a2=max(0.0008,glaze*glaze*glaze*glaze);
        let den=1.0-(1.0-a2)*nh*nh;
        let smith=max(0.045,4.0*dot(light,hn)*dot(-ray,hn));
        // Water against glazed ceramic has a much smaller F0 than air.
        through+=sun*min(2.0,0.0035*0.31831*a2/(den*den*smith));
      }
      if(!immersed){through=water_column(through,x,x+ray*h.t,0.5);}
    }
    let fresnel=water_fresnel(dot(v,reflectedN),eta);
    water_reflection=fresnel;
    if(immersed){
      let disk=pow(saturate(dot(ray,room.sun.xyz)),660.0);
      through+=room.sunlight.rgb*disk*room_visibility(x,ray,1e8);
      return mix(through,reflected,fresnel);
    }
    let variance=0.000045+subpixel+finish*finish*finish*finish;
    let solar=surface_sun(origin,sparkleN);
    var glints=solar*water_gloss(sparkleN,v,room.sun.xyz,variance,unresolved);
    var foamLight=analytic_sky(room.sky.rgb,sparkleN,1)+solar*0.31830989;
    let delta=room.lamp.xyz-origin;
    if(delta.y>0.0 && any(room.lampColor.rgb>vec3f(0))){
      let lamp=lamp_flux(origin,sparkleN);
      glints+=lamp*water_gloss(sparkleN,v,normalize(delta),variance+0.0016,unresolved);
      foamLight+=lamp*0.31830989;
    }
    water_reflection=max(fresnel,froth);
    return mix(mix(through,reflected,fresnel)+glints,foamLight*vec3f(0.82,0.92,0.96),froth);
  }`:""}
  let grazing=1.0-clamp(dot(v,n),0.0,1.0);
  var F=mix(f0,max(f0,vec3f(1.0-finish)),grazing*grazing*grazing*grazing*grazing);
  ${water?`if(film>0.0){
    F=mix(F,vec3f(water_fresnel(dot(v,reflectedN),0.75019)),film);
  }`:""}
  ${glazing?`if(id>=0 && pane_opacity>0.0 && pane_opacity<1.0 && room.state.w>=1.0){
    let pane=room.panels[id];
    if(pane.n.w>=0.0 && pane.color.w>0.0 && pane.tex_u.w==0.0){
      // A clear pane's reflected light survives even where the material
      // itself is almost transparent. Blend in straight linear color so
      // the framebuffer contributes transmission * (1 - Fresnel).
      let a=pane_opacity;
      let spec=saturate(max(F.r,max(F.g,F.b)));
      pane_opacity=a+(1.0-a)*spec;
      var light=((1.0-spec)*a*rgb+F*reflected)*contact;
      // A low-dynamic-range sky cannot hold the solar disc. Restore its
      // angular footprint only through a visible, clear exterior opening.
      // The depth sentinel excludes parallel rays from orthographic views.
      if(depth>0.0 && room.sunlight.w>0.0 && room.sun.y>0.0 && room.exterior[0].w<2.0){
        let separation=length(v+room.sun.xyz);
        if(separation<0.055){
          let direct=room_sun_filter(x${water?",vec4f(0)":""});
          let disc=1.0-smoothstep(0.0035,0.0058,separation);
          let halo=(1.0-smoothstep(0.0,0.055,separation))/(1.0+12000.0*separation*separation);
          light+=room.sunlight.rgb*direct*pane.color.rgb*((1.0-pane_opacity)*(64.0*disc+1.8*halo));
        }
      }
      return light/pane_opacity+beam(x,v,depth);
    }
  }`:""}
  let roughVisibility=max(smoothstep(0.1,0.5,finish),-n.y);
  rgb+=F*reflected*mix(1.0,visibility.y,roughVisibility)${horizon?"*select(1.0,horizon,id<0 || room.panels[id].color.w==0.0)":""};
  return rgb*contact+beam(x,v,depth);
}
`;
}

// Perspective mirrors use the reflected camera frustum. Other mirrors
// project onto the chart from the virtual eye. The room panels themselves
// use exact rays, including when they lie behind the real camera.
const reflectionShader = (water,singlePlane) => /* wgsl */ `
@group(0) @binding(0) var<storage,read> room: Room;
${common}
${water?poolSun:""}
struct Vertex {
  @builtin(position) clip:vec4f, @location(0) x:vec3f, @location(1) color:vec4f,
  @location(2) @interpolate(flat) rough:f32,
}
@vertex fn support_vs(@location(0) pos:vec3f,@builtin(instance_index) i:u32) -> @builtin(position) vec4f {
  let x=(room.prop[i].world*vec4f(pos,1)).xyz;
  let uv=support_uv(x);
  return vec4f(uv*vec2f(2,-2)+vec2f(-1,1),0.005+support_height(x.y)*0.995,1);
}
@fragment fn support_fs(@builtin(position) p:vec4f) -> @location(0) f32 {
  return 1.0-p.z;
}
// Retain the reflected lobe on metals in every secondary view. A floor
// should show the same metal and window as a water surface in its place.
fn prop_light(in:Vertex,n:vec3f,view:vec3f,diffuse:vec3f) -> vec3f {
  if(in.color.w<=0.0){return in.color.rgb*diffuse;}
  let d=reflect(-view,n);
  let h=room_hit(in.x,d,1e8);
  ${singlePlane?`// A ray from the metal can see the polished receiver again. Follow
  // that reflection to the sky instead of treating the plane as diffuse.
  var direction=d;
  var cone=in.rough*in.rough;
  var reflected=vec3f(1);
  var surface=vec3f(0);
  if(h.id>=0){
    let panel=room.panels[h.id];
    let normal=faceForward(panel.n.xyz,d,panel.n.xyz);
    // The only panel cannot occlude itself.
    let flux=analytic_sky(room.sky.rgb,normal,0.14)+0.31830989*room.sunlight.rgb*max(0.0,dot(normal,room.sun.xyz));
    let rim=pow(1.0-saturate(dot(-d,normal)),5.0);
    reflected=mix(panel.tex_v.rgb,vec3f(panel.tex_u.x),rim);
    surface=panel_emission(u32(h.id),panel,h.uv,dot(normal,panel.n.xyz)<0.0,vec2f(cone),vec3f(1))
      +panel.color.rgb*flux*(1.0-saturate(reflected));
    direction=reflect(d,normal);
    cone=length(vec2f(cone,panel.tex_v.w));
  }
  let gloss=surface+reflected*filtered_sky(direction,cone,true);`:`
  var gloss=filtered_sky(d,in.rough*in.rough,true);
  if(h.id>=0){
    let panel=room.panels[h.id];
    if(panel.n.w<0.0){
      gloss*=vec3f(0.07,0.23,0.22);
    }else{
      let point=in.x+d*h.t;
      let normal=faceForward(panel.n.xyz,d,panel.n.xyz);
      let flux=analytic_sky(room.sky.rgb,normal,0.14)+0.31830989*direct_sun(point,normal);
      let texel=panel_level(panel,h.uv,true).rgb;
      let emission=panel_emission(u32(h.id),panel,h.uv,dot(normal,panel.n.xyz)<0.0,vec2f(in.rough*in.rough),texel);
      gloss=emission+panel.color.rgb*texel*mix(flux,gloss,panel.color.w);
    }
  }`}
  return in.color.rgb*mix(diffuse,gloss,in.color.w);
}
${water?`
// Solve for the intersection of the refracted sightline with a flat
// interface. The air/water slope ratio depends on the distance from the
// eye to that intersection. Three fixed iterations keep the waterline fixed.
@vertex fn wet_vs(@location(0) pos:vec3f,@builtin(instance_index) i:u32) -> Vertex {
  let p=room.panels[u32(room.optics.x)-1u];
  let obj=room.prop[i];
  let x=(obj.world*vec4f(pos,1)).xyz;
  let below=p.center.y-x.y;
  let h=max(room.eye.y-p.center.y,room.state.z);
  let r=x.xz-room.eye.xz;
  let a=dot(r,r)*(1.0-0.75019*0.75019);
  var f=1.0;
  var slope=0.0;
  for(var j=0;j<3;j++){
    slope=0.75019*inverseSqrt(h*h+a*f*f);
    f=1.0/(1.0+max(0.0,below)*slope);
  }
  // Extend upper endpoints through the clip plane. Clamping them to
  // the waterline leaves a gap where a tall triangle crosses the surface.
  let offset=below*slope;
  let uv=panel_uv(p,x)+offset*panel_uv(p,room.eye.xyz);
  return Vertex(vec4f(uv.x,-uv.y,below/(-p.n.w)+offset,1.0+offset),x,obj.color,obj.world[0].w);
}
@fragment fn wet_fs(in:Vertex) -> @location(0) vec4f {
  let normal=normalize(cross(dpdx(in.x),dpdy(in.x)));
  let view=-refract(normalize(in.x-room.eye.xyz),vec3f(0,1,0),0.75019);
  let n=faceForward(normal,-view,normal);
  let sun=pool_ray(in.x);
  let entry=in.x+sun.w*sun.xyz;
  let direct=room.sunlight.rgb*max(dot(n,sun.xyz),0.0)*pool_irradiance(sun)*room_visibility(entry,room.sun.xyz,1e8)*medium_filter(sun.w);
  let flux=analytic_sky(room.sky.rgb,n,0.22+0.13*n.y)+(direct+lamp_flux(in.x,n))*0.31830989;
  let p=room.panels[u32(room.optics.x)-1u];
  let depth=saturate((p.center.y-in.x.y)/(-p.n.w));
  let contact=1.0-0.58*smoothstep(0.84,1.0,depth);
  return vec4f(prop_light(in,n,view,flux)*contact,1.0+depth);
}`:""}
@vertex fn shadow_vs(@location(0) pos:vec3f,@builtin(instance_index) i:u32) -> @builtin(position) vec4f {
  let x=(room.prop[i].world*vec4f(pos,1)).xyz;
  let caster=${water?"pool_shadow_position(x,pool_ray(x))":"x"};
  let q=transpose(sun_frame())*(caster-room.bounds.xyz-2.0*room.bounds.w)/(7.0*room.bounds.w);
  return vec4f(q.x*2.0,-q.y*2.0,0.5-q.z,1);
}
@vertex fn vs(@location(0) pos:vec3f,@builtin(instance_index) i:u32) -> Vertex {
  let panel=room.panels[u32(room.eye.w)-1u];
  let obj=room.prop[i];
  let x=(obj.world*vec4f(pos,1)).xyz;
  let side=dot(room.eye.xyz-panel.center.xyz,panel.n.xyz);
  let h=dot(x-panel.center.xyz,panel.n.xyz)*sign(side);
  let eyeH=abs(side);
  if(projected_mirror()){
    // A top-down atlas squeezes the tops of tall objects into a few
    // texels near the eye. Allocate the same texels in screen space with
    // a guard band for waves. Use increasing depth for either camera Z convention.
    let mirrored=x-2.0*dot(x-panel.center.xyz,panel.n.xyz)*panel.n.xyz;
    let clip=room.mirrorClip*vec4f(mirrored,1);
    return Vertex(vec4f(${MIRROR_SCALE}*clip.xy,clip.w-0.01*eyeH,clip.w),x,obj.color,obj.world[0].w);
  }
  let q=panel_uv(panel,x)*eyeH+panel_uv(panel,room.eye.xyz)*h;
  return Vertex(vec4f(q.x,-q.y,h,h+eyeH),x,obj.color,obj.world[0].w);
}
@fragment fn fs(in:Vertex) -> @location(0) vec4f {
  let normal=normalize(cross(dpdx(in.x),dpdy(in.x)));
  let p=room.panels[u32(room.eye.w)-1u];
  let eye=room.eye.xyz-2.0*dot(room.eye.xyz-p.center.xyz,p.n.xyz)*p.n.xyz;
  // Test only the real part of the reflected path. A virtual eye lies
  // beneath the floor and would falsely classify the floor as a blocker.
  let ray=in.x-eye;
  let height=dot(in.x-p.center.xyz,p.n.xyz);
  let side=dot(room.eye.xyz-p.center.xyz,p.n.xyz);
  if(height*side<0.0){discard;}
  let fraction=abs(height)/(abs(height)+abs(side));
  var dist=length(ray)*fraction;
  ${water?`// A near-coplanar deck is an additional receiver. Stop at the deck
  // when the virtual ray crosses it outside the pool, retaining blockers
  // between the prop and the deck. Never shorten the path inside the pool.
  let rise=room.sampling.x-p.center.y;
  if(p.n.w<0.0 && projected_mirror() && side>0.0 && rise>0.0 && rise<0.06*min(p.u.w,p.v.w) && ray.y>rise){
    let hit=in.x-ray*((in.x.y-room.sampling.x)/ray.y);
    if(any(abs(panel_uv(p,hit))>vec2f(1))){
      dist=length(ray)*max(0.0,(in.x.y-room.sampling.x)/ray.y);
    }
  }`:""}
  // The water shader filters the reflected segment at the reprojected
  // hit distance. Only resolve intervening geometry in the mirror atlas.
  let transmission=pane_visibility(in.x,-normalize(ray),dist-room.state.z);
  if(all(transmission==vec3f(0))){discard;}
  let n=faceForward(normal,ray,normal);
  let direct=direct_sun(in.x,n)+lamp_flux(in.x,n);
  let flux=analytic_sky(room.sky.rgb,n,0.21+0.16*n.y)+direct*0.31830989;
  let view=-normalize(ray);
  var color=prop_light(in,n,view,flux);
  ${water?`if(p.n.w<0.0){
    // A dark dielectric still reflects the bright sky at the rim. Use
    // the broad environment lobe without tracing a second glossy path.
    let rim=pow(1.0-saturate(dot(n,view)),5.0);
    let fill=(0.04+0.18*rim)*(1.0-in.color.w)*min(room.exterior[0].w,1.0);
    color=mix(color,room.sky.rgb*(0.28+0.22*n.y),fill);
    return vec4f(color*transmission,1.0-0.5*fraction);
  }`:""}
  ${singlePlane?"return vec4f(color,1.0);":`let proximity=exp(-abs(height)/max(room.state.z,room.bounds.w*0.04));
  return vec4f(color*transmission,0.5+0.5*proximity);`}
}
`;

const volumeSize=[128,64,128];
const [vx,vy,vz]=volumeSize, volumeBytes=vx*vy*vz*4;
// Rasterize in the three principal directions so a thin vertical surface
// is present even when it is edge-on to the floor or the sun.
const volumeShader=/* wgsl */ `
@group(0) @binding(1) var<storage,read_write> voxels:array<atomic<u32>>;
const cells3=vec3i(${vx},${vy},${vz});
struct Voxel { @builtin(position) clip:vec4f, @location(0) uv:vec3f, @location(1) @interpolate(flat) color:vec4f }
@vertex fn cover(@location(0) pos:vec3f,@builtin(instance_index) i:u32) -> Voxel {
  let obj=room.prop[i/3u];
  let p=(obj.world*vec4f(pos,1)).xyz;
  let q=(p-room.bounds.xyz-2.0*room.bounds.w)*volume_scale();
  let axis=i%3u;
  let uv=select(select(q.xy,q.xz,axis==1u),q.zy,axis==2u);
  return Voxel(vec4f(2.0*uv,0,1),q+0.5,vec4f(obj.color.rgb,f32(2u-axis)));
}
fn splat(index:vec3i,c:vec3f,w:f32){
  // Coverage occupies the high byte. The best-covered surface wins
  // independently of raster order. Store premultiplied linear light.
  if(all(index>=vec3i(0)) && all(index<cells3)){
    atomicMax(&voxels[index.x+cells3.x*(index.y+cells3.y*index.z)],pack4x8unorm(vec4f(c*w,w)));
  }
}
@fragment fn deposit(in:Voxel,@builtin(front_facing) front:bool){
  let p=in.uv/volume_scale();
  let raw=cross(dpdx(p),dpdy(p));
  let voxel=in.uv*vec3f(cells3);
  let axis=u32(in.color.w);
  let normal=abs(cross(dpdx(voxel),dpdy(voxel)));
  if(normal[axis]<max(normal.x,max(normal.y,normal.z))*0.99){return;}
  if(any(abs(in.uv-0.5)>=vec3f(0.5))){return;}
  let n=normalize(select(raw,-raw,front));
  let x=p+room.bounds.xyz+2.0*room.bounds.w-0.5/volume_scale();
  let flux=analytic_sky(room.sky.rgb,n,0.2+0.13*n.y)+direct_sun(x+n*room.state.z,n)*0.31831;
  let color=saturate(in.color.rgb*flux*0.25);
  let t=voxel[axis]-0.5;
  var cell=vec3i(voxel);
  cell[axis]=i32(floor(t));
  splat(cell,color,1.0-fract(t));
  cell[axis]++;
  splat(cell,color,fract(t));
}
`;

// A wider footprint lets the same reflection cone use a finer level.
// Integrate premultiplied radiance and coverage on refresh, keeping a
// single trilinear lookup at display resolution.
const mirrorMips = /* wgsl */ `
@group(0) @binding(0) var source:texture_2d<f32>;
@group(0) @binding(1) var linear_filter:sampler;
@vertex fn full(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
  return vec4f(f32(i&1u)*4.0-1.0,f32(i>>1u)*4.0-1.0,0,1);
}
@fragment fn soften(@builtin(position) p:vec4f) -> @location(0) vec4f {
  let pixel=1.0/vec2f(textureDimensions(source));
  let uv=2.0*p.xy*pixel;
  // [1,2,2,2,2,1]/10 per axis. Each outer tap spans two texels.
  let x=vec2f(pixel.x*(11.0/6.0),0);
  let y=vec2f(0,pixel.y*(11.0/6.0));
  return 0.16*textureSampleLevel(source,linear_filter,uv,0)
    +0.12*(textureSampleLevel(source,linear_filter,uv-x,0)+textureSampleLevel(source,linear_filter,uv+x,0)
          +textureSampleLevel(source,linear_filter,uv-y,0)+textureSampleLevel(source,linear_filter,uv+y,0))
    +0.09*(textureSampleLevel(source,linear_filter,uv-x-y,0)+textureSampleLevel(source,linear_filter,uv+x-y,0)
          +textureSampleLevel(source,linear_filter,uv-x+y,0)+textureSampleLevel(source,linear_filter,uv+x+y,0));
}
`;

// Clip the receiver in homogeneous space. A large floor can surround the
// whole viewport without a single visible corner. Never cull the reflected
// props by this frustum. Ambiguous projections keep the uncropped capture.
function mirrorFootprint(){
  // Four vertices plus at most one new vertex per WebGPU clip plane.
  let a=new Float64Array(40),b=a.slice();
  return (p,m,rect)=>{
    let n=4;
    for(let i=0;i<4;i++){
      const u=i===1||i===2?p.w:-p.w,v=i>=2?p.h:-p.h;
      const x=p.center[0]+p.u[0]*u+p.v[0]*v;
      const y=p.center[1]+p.u[1]*u+p.v[1]*v;
      const z=p.center[2]+p.u[2]*u+p.v[2]*v;
      for(let k=0;k<4;k++){
        a[i*4+k]=m[k]*x+m[k+4]*y+m[k+8]*z+m[k+12];
        if(!Number.isFinite(a[i*4+k]))return -1;
      }
    }
    // The caller has converted GL clip depth to 0..w. Test both ends,
    // including reversed depth. Expand slightly for f32 boundary error.
    for(let side=0;side<6;side++){
      let out=0,prev=4*(n-1);
      const axis=side>>1,sign=side%2?1:-1;
      const scale=side===5?2e-6:1.000002;
      for(let i=0;i<n*4;i+=4){
        const d=scale*a[i+3]+sign*a[i+axis];
        const e=scale*a[prev+3]+sign*a[prev+axis];
        if((d<0)!==(e<0)){
          const f=e/(e-d);
          for(let j=0;j<4;j++)b[out++]=a[prev+j]+f*(a[i+j]-a[prev+j]);
        }
        if(d>=0)for(let j=0;j<4;j++)b[out++]=a[i+j];
        prev=i;
      }
      if(!out)return 0;
      const tmp=a;a=b;b=tmp;n=out/4;
    }
    let left=1,right=-1,top=1,bottom=-1,area=0;
    for(let i=0;i<n*4;i+=4){
      const w=a[i+3],j=(i+4)%(n*4);
      if(w<=1e-6)return -1;
      const x=a[i]/w,y=-a[i+1]/w;
      area+=(y*a[j]+x*a[j+1])/a[j+3];
      left=Math.min(left,x);right=Math.max(right,x);
      top=Math.min(top,y);bottom=Math.max(bottom,y);
    }
    rect[0]=left;rect[1]=top;rect[2]=right;rect[3]=bottom;
    return Number.isFinite(area)?Math.abs(area):-1;
  };
}

// Reject only if every corner lies beyond the same homogeneous side
// plane. The prop shader replaces clip Z, so the camera's depth planes
// cannot reject a reflection. Include cancellation in the f32 margin.
function outsideView(view,p,at,box,m,clip){
  const cx=p[at],cy=p[at+1],cz=p[at+2];
  const nx=p[at+12],ny=p[at+13],nz=p[at+14];
  const side=(view[0]-cx)*nx+(view[1]-cy)*ny+(view[2]-cz)*nz;
  const origin=1+Math.abs(cx)+Math.abs(cy)+Math.abs(cz);
  const eyeError=1e-5*(origin+Math.abs(view[0])+Math.abs(view[1])+Math.abs(view[2]));
  const scale=box?MIRROR_SCALE:1;
  let mask=box && Math.abs(side)>eyeError?31:15;
  for(let i=0;i<(box?8:4);i++){
    let x,y,z,error;
    if(box){
      const a=box.x+(i&1?box.dx:-box.dx), b=box.y+(i&2?box.dy:-box.dy), c=box.z+(i&4?box.dz:-box.dz);
      x=m[0]*a+m[4]*b+m[8]*c+m[12];
      y=m[1]*a+m[5]*b+m[9]*c+m[13];
      z=m[2]*a+m[6]*b+m[10]*c+m[14];
      error=1e-5*(origin+Math.abs(a)*(Math.abs(m[0])+Math.abs(m[1])+Math.abs(m[2]))+
        Math.abs(b)*(Math.abs(m[4])+Math.abs(m[5])+Math.abs(m[6]))+
        Math.abs(c)*(Math.abs(m[8])+Math.abs(m[9])+Math.abs(m[10]))+Math.abs(m[12])+Math.abs(m[13])+Math.abs(m[14]));
      const h=(x-cx)*nx+(y-cy)*ny+(z-cz)*nz;
      if(!(h*Math.sign(side)< -error))mask&=15;
      x-=2*h*nx;y-=2*h*ny;z-=2*h*nz;
    }else{
      // The water surface is planar. Its shader bends rays, not vertices.
      const a=p[at+7]*(i&1?1:-1),b=p[at+11]*(i&2?1:-1);
      x=cx+p[at+4]*a+p[at+8]*b;
      y=cy+p[at+5]*a+p[at+9]*b;
      z=cz+p[at+6]*a+p[at+10]*b;
      error=1e-5*origin+0.001*(Math.abs(a)+Math.abs(b));
    }
    const u=scale*(view[4]*x+view[8]*y+view[12]*z+view[16]);
    const v=scale*(view[5]*x+view[9]*y+view[13]*z+view[17]);
    const w=view[7]*x+view[11]*y+view[15]*z+view[19];
    const margin=error*(Math.abs(view[4])+Math.abs(view[5])+Math.abs(view[7])+
      Math.abs(view[8])+Math.abs(view[9])+Math.abs(view[11])+Math.abs(view[12])+Math.abs(view[13])+Math.abs(view[15]))+
      1e-5*(1+Math.abs(view[16])+Math.abs(view[17])+Math.abs(view[19]));
    if(!(Math.abs(u)+Math.abs(v)+Math.abs(w)+margin<1e35))return false;
    // Expand each plane independently: multiplying a padded W by a
    // negative or near-zero scissor edge would shrink the visible region.
    mask&=16|(u<(clip?clip[0]*w:-w)-margin?1:0)|(u>(clip?clip[2]*w:w)+margin?2:0)|
              (v<(clip?clip[1]*w:-w)-margin?4:0)|(v>(clip?clip[3]*w:w)+margin?8:0);
    if(!mask)return false;
  }
  return true;
}

function createPropViews(device,layoutCode,baseBytes,profile) {
  const {glossy,propShadows:shadows,water,volume,singlePlane,supportOffset,filteredContacts}=profile;
  let supportMap,supportView,haloView,filter,filterGroup,supportFrames=0;
  const floorFrame=supportOffset?new Float32Array(6):null;
  const size=ATLAS, slots=32, maxVertices=PROP_VERTICES, pipelines=new Map();
  let texture,wet,depth,shadowDepth,fixedDepth,shader,shadowFrames=0,cast=false,wasCasting=false;
  let wetFrames=0, wetDraws=0, lastWet=false;
  let rebuild=false, shadowDraws=0, shadowVertices=0, fixedFrames=0;
  const words=new Float32Array(VIEW_WORDS+slots*20), prev=words.slice(), rows=[];
  let grid,scratch,volumeFrames=0,volumeValid=false,volumeDraws=0,volumeVertices=0;
  let fixedVolume=null, volumeReuses=0;
  let tintChanged=false,finishChanged=false;
  let lastCount=0, draws=0, frames=0, vertices=0, changed=true;
  const mipBytes=singlePlane?8*((size/2)**2+(size/4)**2+(size/8)**2):0;
  const levels=[];
  let filtered=0, maxRoughness=null;
  function planeRoughness(rough){
    maxRoughness=Math.max(maxRoughness??0,rough);
  }
  let soften;
  function dropCache(){
    fixedVolume?.destroy();
    fixedVolume=null;
  }
  function allocate(remember) {
    const make=(format,bpp,usage)=>remember(device.createTexture({size:[size,size],format,usage}),size*size*bpp).createView();
    const entries=[];
    if(supportOffset){
      const layers=filteredContacts?2:1;
      supportMap=remember(device.createTexture({label:'F3D floor contacts',
        size:[CONTACT,CONTACT,layers],format:'r16float',usage:filteredContacts?16|4|1:16|1}),CONTACT*CONTACT*2*layers);
      supportView=supportMap.createView({dimension:'2d',arrayLayerCount:1});
      if(filteredContacts){
        // Read and write disjoint layers. Never sample the array view in this pass.
        haloView=supportMap.createView({dimension:'2d',baseArrayLayer:1,arrayLayerCount:1});
        entries.push({binding:20,resource:supportMap.createView({dimension:'2d-array'})});
        const module=device.createShaderModule({label:'F3D floor halo',code:`
          @group(0) @binding(0) var source:texture_2d<f32>;
          fn support_at(i:vec2i) -> f32 {
            return textureLoad(source,clamp(i,vec2i(0),vec2i(${CONTACT-1})),0).r;
          }
          ${supportRings}
          @vertex fn full(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
            return vec4f(f32(i&1u)*4.0-1.0,f32(i>>1u)*4.0-1.0,0,1);
          }
          @fragment fn halo(@builtin(position) p:vec4f) -> @location(0) f32 {
            return support_rings(vec2i(p.xy));
          }`});
        filter=device.createRenderPipeline({layout:'auto',vertex:{module,entryPoint:'full'},
          fragment:{module,entryPoint:'halo',targets:[{format:'r16float'}]}});
        filterGroup=device.createBindGroup({layout:filter.getBindGroupLayout(0),entries:[{binding:0,resource:supportView}]});
      }
    }
    const sampler=glossy||volume||filteredContacts?device.createSampler({magFilter:'linear',minFilter:'linear',mipmapFilter:singlePlane?'linear':'nearest'}):null;
    if(glossy){
      const map=remember(device.createTexture({size:[size,size],format:'rgba16float',mipLevelCount:singlePlane?4:1,usage:16|4|1}),size*size*8+mipBytes);
      depth=make('depth24plus',4,16);
      texture=map.createView({baseMipLevel:0,mipLevelCount:1});
      entries.push({binding:13,resource:singlePlane?map.createView():texture});
      if(singlePlane)prepareFilter(map,sampler);
    }else if(volume){
      // Rasterization needs an attachment even when only writing storage.
      depth=remember(device.createTexture({size:[vx,vz],format:'depth24plus',usage:16}),vx*vz*4).createView();
    }
    function prepareFilter(map,sampler){
      const module=device.createShaderModule({label:'F3D mirror filter',code:mirrorMips});
      soften=device.createRenderPipeline({layout:'auto',vertex:{module,entryPoint:'full'},
        fragment:{module,entryPoint:'soften',targets:[{format:'rgba16float'}]}});
      let source=texture;
      for(let i=1;i<4;i++){
        const view=map.createView({baseMipLevel:i,mipLevelCount:1});
        const group=device.createBindGroup({layout:soften.getBindGroupLayout(0),entries:[
          {binding:0,resource:source},{binding:1,resource:sampler}]});
        levels.push({view,group});
        source=view;
      }
    }
    if(sampler)entries.push({binding:14,resource:sampler});
    if(volume){
      scratch=remember(device.createBuffer({label:'F3D prop coverage',size:volumeBytes,usage:128|8|4}),volumeBytes);
      grid=remember(device.createTexture({label:'F3D local reflections',size:volumeSize,dimension:'3d',format:'rgba8unorm',usage:4|2}),volumeBytes);
      entries.push({binding:water?19:16,resource:grid.createView()});
    }
    if(water){
      wet=make('rgba16float',8,16|4|1);
      entries.push({binding:18,resource:wet});
    }
    if(shadows){
      const layer=usage=>remember(device.createTexture({size:[size,size],format:'depth24plus',usage}),size*size*4);
      shadowDepth=layer(16|4|2);
      fixedDepth=layer(16|1);
      entries.push({binding:15,resource:shadowDepth.createView()});
      entries.push({binding:17,resource:device.createSampler({compare:'less-equal',magFilter:'linear',minFilter:'linear'})});
    }
    return entries;
  }
  // The camera sorts its own draws. A different order must not change
  // which props reach the mirror or invalidate a stationary sun view.
  // Keep one extra set of candidates to fill gaps in the vertex budget.
  const candidates=[];
  const extents=new WeakMap();
  const localBoxes=new WeakMap();
  function mirrorSource(g,cmd,index){
    // A complete resident bound also encloses any legal subrange. The
    // sampled span used for priority can miss even a large triangle.
    if(index!==0 || !g.positionBounds || g.primaryRevision==null ||
       cmd.vertexBuffers[0]!==g.vertexBuffers[0] || (cmd.indexBuffer??null)!==(g.indexBuffer??null) ||
       (g.indexBuffer && (!g.readIndex || cmd.indexFormat!==g.indexFormat || g.indexRevision==null)) ||
       !(cmd.first>=0 && cmd.first+cmd.count<=(g.indexBuffer?g.indexCount:g.vertexCount)) ||
       g.vertexCount>maxVertices || g.indexCount>maxVertices)return null;
    return g;
  }
  function mirrorBounds(g){
    const key=g.vertexBuffers[0],old=localBoxes.get(key);
    if(old && old.av===g.primaryRevision && old.iv===g.indexRevision && old.index===g.indexBuffer &&
       old.format===g.indexFormat && old.signature===g.signature && old.vertices===g.vertexCount &&
       old.count===g.indexCount)return old.box;
    const b=g.positionBounds(0,1,0);
    const box=b && {x:b.x,y:b.y,z:b.z,dx:b.dx,dy:b.dy,dz:b.dz};
    localBoxes.set(key,{av:g.primaryRevision,iv:g.indexRevision,index:g.indexBuffer,format:g.indexFormat,
      signature:g.signature,vertices:g.vertexCount,count:g.indexCount,box});
    return box;
  }
  function filterFloor(pass){
    if(!draws)return;
    // Reuse projected mirror bounds. The outer ring reaches eight texels.
    // Clear the entire layer, including the previous footprint on a move.
    let left=CONTACT,top=CONTACT,right=0,bottom=0;
    for(let i=0;i<draws;i++){
      const row=rows[i],m=row.data;
      const b=row.boundsSource && mirrorBounds(row.boundsSource);
      if(!b){left=top=0;right=bottom=CONTACT;break;}
      for(let k=0;k<=2;k+=2){
        const start=floorFrame[k/2],scale=CONTACT/(floorFrame[2+k/2]*(k?NZ:NX));
        const x=m[k]*b.x,y=m[k+4]*b.y,z=m[k+8]*b.z;
        const p=(x+y+z+m[k+12]-start)*scale;
        const error=1e-5*(Math.abs(x)+Math.abs(y)+Math.abs(z)+Math.abs(m[k+12])+Math.abs(start));
        const radius=(Math.abs(m[k])*b.dx+Math.abs(m[k+4])*b.dy+Math.abs(m[k+8])*b.dz+error)*scale+10;
        const lo=Math.floor(p-radius),hi=Math.ceil(p+radius);
        if(k){top=Math.min(top,lo);bottom=Math.max(bottom,hi);}
        else{left=Math.min(left,lo);right=Math.max(right,hi);}
      }
    }
    if(Number.isFinite(left+right+top+bottom)){
      left=Math.max(left,0);top=Math.max(top,0);right=Math.min(right,CONTACT);bottom=Math.min(bottom,CONTACT);
      if(right<=left || bottom<=top)return;
      pass.setScissorRect(left,top,right-left,bottom-top);
    }
    pass.setPipeline(filter);pass.setBindGroup(0,filterGroup);pass.draw(3);
  }
  function propArea(g,cmd,m,stride,offset){
    if(g.primaryRevision==null || !g.samplePositionSpan)return 0;
    const key=g.vertexBuffers[0];
    let e=extents.get(key);
    if(!e || e.av!==g.primaryRevision || e.iv!==g.indexRevision || e.indices!==g.indexBuffer ||
       e.first!==cmd.first || e.count!==cmd.count || e.stride!==stride || e.offset!==offset ||
       e.vertices!==g.vertexCount || e.format!==g.indexFormat){
      const span=g.samplePositionSpan(cmd.first,cmd.count);
      e={av:g.primaryRevision,iv:g.indexRevision,indices:g.indexBuffer,first:cmd.first,
        count:cmd.count,stride,offset,vertices:g.vertexCount,format:g.indexFormat,span};
      extents.set(key,e);
    }
    if(!e.span)return 0;
    // Compare local area in world units. Rotation and translation leave
    // the priority alone. A long window frame can outweigh a dense knob.
    const w=e.span[0]*Math.hypot(m[0],m[1],m[2]);
    const h=e.span[1]*Math.hypot(m[4],m[5],m[6]);
    const d=e.span[2]*Math.hypot(m[8],m[9],m[10]);
    return Math.fround(w*h+h*d+w*d)||0;
  }
  let kept=0;
  const footprintOf=mirrorFootprint(),rect=new Float64Array(4),crop=new Int32Array(4);
  const clip=new Float64Array(4);
  let planes,bufferPanels,initialIndex,cropped=false;
  function begin(eye,index,sun,receivers,panels) {
    maxRoughness=null;
    planes=receivers;bufferPanels=panels;
    wetDraws=kept=0;
    words.set(eye??[0,0,0]);
    // eye.w is zero without reflections, negative for the grid alone
    // and a one-based panel index only when a mirror view is available.
    initialIndex=words[3]=eye?(volume && index<0?-1:index+1):0;
    cast=shadows && sun;
    draws=vertices=0;
    rebuild=false;
    shadowDraws=shadowVertices=0;
  }
  function collect(cmd,object,geometry,world,rgba,under) {
    if((!initialIndex && !cast) || !cmd.count || cmd.count>maxVertices || !object ||
        !standardMesh(object) || object.material.transparent || object.material.transmission ||
        cmd.instanceCount!=null || !geometry || object.geometry.isInstancedBufferGeometry)return;
    // Wet draws decide whether the refracted image is complete during
    // collection. Never evict a prop already accepted for that path.
    if(water && (kept>=slots || cmd.count+vertices>maxVertices))return;
    const index=geometry.layouts.findIndex(l=>l.attributes.some(a=>a.shaderLocation===0 && a.format==='float32x3'));
    if(index<0)return;
    const layout=geometry.layouts[index],offset=layout.attributes.find(a=>a.shaderLocation===0).offset;
    const area=water?0:propArea(geometry,cmd,world,layout.arrayStride,offset);
    let at=kept;
    if(!water){
      let low=0;
      while(low<at){
        const mid=(low+at)>>>1,prior=candidates[mid];
        const order=prior.area-area || object.id-prior.id || cmd.first-prior.first;
        if(order<0)at=mid;
        else low=mid+1;
      }
      if(at===slots*2)return;
    }
    const end=Math.min(kept,slots*2-1);
    const item=candidates[end]??{data:new Float32Array(20)};
    for(let i=end;i>at;i--)candidates[i]=candidates[i-1];
    candidates[at]=item;
    kept=end+1;
    const g=object.geometry;
    item.area=area;
    item.boundsSource=initialIndex>0?mirrorSource(geometry,cmd,index):null;
    // A recorded pass can use a fresh view of the same source object.
    // The id identifies the caster, never the contents of its buffers.
    item.id=object.id;
    item.vertex=cmd.vertexBuffers[index];
    item.indices=cmd.indexBuffer;
    item.offset=offset;
    item.stride=layout.arrayStride;
    item.first=cmd.first;
    item.count=cmd.count;
    item.under=under;
    item.format=cmd.indexFormat;
    item.av=geometry.primaryRevision??g.attributes.position.data?.version??g.attributes.position.version;
    item.iv=geometry.readIndex?geometry.indexRevision:g.index?.version;
    // Snapshot the per-use data before the next draw reuses its scratch.
    item.data.set(world);
    item.data.set(rgba,16);
    item.data[19]=object.material.metalness??0;
    item.data[3]=item.data[19]>0?(object.material.roughness??0):0;
    if(under)wetDraws++;
    if(water)vertices+=cmd.count;
    return true;
  }
  function selectProps(){
    let baseChanged=false;
    draws=vertices=0;
    tintChanged=finishChanged=false;
    candidates.length=kept;
    for(const item of candidates){
      if(draws===slots)break;
      if(vertices+item.count>maxVertices)continue;
      const row=rows[draws]??={};
      // Sorting can recycle a different candidate for an unchanged slot.
      // The culler must use the transform about to be uploaded, even then.
      row.data=item.data;
      const start=VIEW_WORDS+draws*20;
      words.set(item.data,start);
      const tinted=words[start+16]!==prev[start+16] || words[start+17]!==prev[start+17] ||
        words[start+18]!==prev[start+18];
      tintChanged ||= tinted;
      const finish=words[start+3]!==prev[start+3] || words[start+19]!==prev[start+19];
      finishChanged ||= finish;
      draws++;
      vertices+=item.count;
      let moved=row.vertex!==item.vertex || row.indices!==item.indices || row.stride!==item.stride ||
        row.offset!==item.offset || row.first!==item.first || row.count!==item.count ||
        row.av!==item.av || row.iv!==item.iv || row.format!==item.format ||
        !!row.boundsSource!==!!item.boundsSource;
      // Finish changes update reflected color, never the depth silhouette.
      for(let i=start;!moved && i<start+16;i++)moved=i!==start+3 && words[i]!==prev[i];
      row.edited=moved || tinted || finish || row.id!==item.id;
      row.boundsSource=item.boundsSource;
      // Color can animate independently of shadow depth. Once a prop
      // changes, keep it out of the stationary field until slot turnover.
      if(volume && row.id===item.id && !row.dynamic && (moved || tinted)){
        row.dynamic=true;
        baseChanged=true;
      }
      if(!moved && row.id===item.id && row.under===item.under)continue;
      if(row.id!==item.id){
        row.dynamic=row.moving=false;
        baseChanged=true;
        rebuild=changed=true;
      }else if(moved){
        // Once a caster moves it must never leave an old silhouette behind.
        if(!row.moving)rebuild=true;
        row.moving=changed=true;
      }
      if(row.under!==item.under)changed=true;
      if(row.stride!==item.stride || row.offset!==item.offset)row.key=item.stride+':'+item.offset;
      Object.assign(row,item);
    }
    return baseChanged;
  }
  function encode(encoder,buffer,relight,daylight,complete,projection,spareBytes,sunGain,chart) {
    const membershipChanged=selectProps();
    words[3]=draws?initialIndex:0;
    cropped=false;
    if(!water && words[3]>0 && projection && (projection[3] || projection[7] || projection[11])){
      let best=0;
      words[3]=volume?-1:0;
      for(let i=0;i<planes.length;i++){
        if(!planes[i])continue;
        const score=footprintOf(planes[i],projection,rect);
        if(score<0){words[3]=initialIndex;cropped=false;break;}
        if(score<=best)continue;
        best=score;words[3]=i+1;
        // Three six-texel filters plus trilinear sampling fit in 32
        // source texels. Perturbed tile sightlines need the full atlas.
        cropped=singlePlane || bufferPanels[i*32+47]<2;
        const pad=singlePlane?32:10;
        for(let k=0;k<2;k++){
          crop[k]=Math.max(0,Math.floor(size*(0.5+0.5*MIRROR_SCALE*rect[k]))-pad);
          crop[k+2]=Math.min(size,Math.ceil(size*(0.5+0.5*MIRROR_SCALE*rect[k+2]))+pad)-crop[k];
        }
      }
    }
    // Use the final padded scissor, with framebuffer Y down. Full captures
    // (including waves and perturbed tiles) retain the whole mirror frustum.
    const left=cropped?2*crop[0]/size-1:-1, right=cropped?2*(crop[0]+crop[2])/size-1:1;
    const bottom=cropped?1-2*(crop[1]+crop[3])/size:-1, top=cropped?1-2*crop[1]/size:1;
    const cropChanged=clip[0]!==left || clip[1]!==bottom || clip[2]!==right || clip[3]!==top;
    clip[0]=left;clip[1]=bottom;clip[2]=right;clip[3]=top;
    const perspective=words[3] && projection && (projection[3] || projection[7] || projection[11]);
    if(singlePlane && !perspective)words[3]=0;
    if(perspective)words.set(projection,4);
    else words.fill(0,4,VIEW_WORDS);
    const end=VIEW_WORDS+draws*20;
    const casting=cast && draws>0;
    // Both captures use the eye and finish, but the submerged projection
    // is anchored to the pool. Only the mirror uses the camera matrix.
    // The grid stores incident light times base color. The sunlight pass
    // uses geometry alone.
    const sceneChanged=changed || lastCount!==draws || tintChanged;
    let refresh=words[3]>0 && (relight || cropChanged || lastCount!==draws);
    if(words[3]>0)for(let i=0;!refresh && i<4;i++)refresh=words[i]!==prev[i];
    const refreshWet=words[3]>0 && (refresh || sceneChanged || finishChanged);
    if(words[3]>0)for(let i=4;!refresh && i<VIEW_WORDS;i++)refresh=words[i]!==prev[i];
    if(refresh || refreshWet){
      // Only the final selection of a projected mirror needs exact bounds.
      // On a fixed view an edit can leave the atlas untouched only when
      // both footprints are outside. A departure must erase the old image.
      const all=refresh,projected=words[7] || words[11] || words[15];
      for(let i=0;i<draws;i++){
        const row=rows[i];
        if(!all && !row.edited)continue;
        const box=projected && row.boundsSource && mirrorBounds(row.boundsSource);
        const hidden=!!box && outsideView(words,bufferPanels,32*words[3],box,row.data,clip);
        if(!row.hidden || !hidden)refresh=true;
        row.hidden=hidden;
      }
    }
    rebuild ||= !wasCasting || daylight || lastCount!==draws;
    const redraw=casting && (changed || rebuild);
    const active=volume && Boolean(perspective);
    const baseChanged=membershipChanged || daylight || sunGain || !volumeValid || lastCount!==draws;
    const fill=active && (sceneChanged || !volumeValid || daylight || sunGain);
    // support_vs depends on the floor projection and the caster transforms.
    // A light change can invalidate the bake without moving either.
    let footprint=supportMap && (changed || lastCount!==draws);
    if(supportMap && draws && (daylight || footprint)){
      const span=bufferPanels[31];
      footprint ||= floorFrame[0]!==chart[0] || floorFrame[1]!==chart[2] ||
        floorFrame[2]!==chart[4] || floorFrame[3]!==chart[6] || floorFrame[4]!==chart[8] || floorFrame[5]!==span;
      if(footprint)floorFrame.set([chart[0],chart[2],chart[4],chart[6],chart[8],span]);
    }
    // Water uses the eye even without a captured prop or a floor refresh.
    const eyeMoved=water && (words[0]!==prev[0] || words[1]!==prev[1] || words[2]!==prev[2]);
    if(refresh || refreshWet || redraw || fill || footprint || eyeMoved || active!==volumeValid || words[3]!==prev[3]){
      device.queue.writeBuffer(buffer,baseBytes,words,0,end);
      prev.set(words);
    }
    volumeValid=active;
    wasCasting=casting;
    changed=false;
    lastCount=draws;
    rows.length=draws;
    if(footprint){
      draw(encoder,buffer,'contact');
      if(filteredContacts){
        const pass=encoder.beginRenderPass({label:'F3D floor halo',colorAttachments:[
          {view:haloView,loadOp:'clear',clearValue:[0,0,0,0],storeOp:'store'}]});
        filterFloor(pass);
        pass.end();
      }else encoder.copyTextureToBuffer({texture:supportMap},{buffer,offset:supportOffset,bytesPerRow:CONTACT*2},[CONTACT,CONTACT]);
      supportFrames++;
    }
    if(redraw){
      const split=rows.some(r=>r.moving) && rows.some(r=>!r.moving);
      if(split){
        if(rebuild){draw(encoder,buffer,'fixed');fixedFrames++;}
        encoder.copyTextureToTexture({texture:fixedDepth},{texture:shadowDepth},[size,size,1]);
      }
      draw(encoder,buffer,split?'moving':'all');
      shadowFrames++;
    }
    rebuild=false;
    volumeDraws=volumeVertices=0;
    if(fill){
      let stationary=0;
      for(const row of rows)if(!row.dynamic)stationary+=row.count;
      // Avoid a 4 MiB transfer for a handful of triangles. Small rooms,
      // uniform motion and tight budgets retain the full raster path.
      const split=stationary>=4096 && stationary<vertices && spareBytes>=volumeBytes;
      if(!split){
        dropCache();
        encoder.clearBuffer(scratch);
        draw(encoder,buffer,'volume');
      }else{
        if(!fixedVolume || baseChanged){
          fixedVolume??=device.createBuffer({label:'F3D stationary coverage',size:volumeBytes,usage:4|8});
          encoder.clearBuffer(scratch);
          draw(encoder,buffer,'volume',false);
          encoder.copyBufferToBuffer(scratch,0,fixedVolume,0,volumeBytes);
        }else{
          encoder.copyBufferToBuffer(fixedVolume,0,scratch,0,volumeBytes);
          volumeReuses++;
        }
        // atomicMax on packed coverage is order independent. Restoring
        // before depositing movers also uncovers any props behind them.
        draw(encoder,buffer,'volume',true);
      }
      encoder.copyBufferToTexture({buffer:scratch,bytesPerRow:vx*4,rowsPerImage:vy},{texture:grid},volumeSize);
      volumeFrames++;
    }
    if(refresh){
      draw(encoder,buffer,'mirror');
      filtered=0;
      frames++;
    }
    if(singlePlane && words[3]>0 && filtered<levels.length){
      // Match plane_reflection's trilinear footprint, allowing for f32
      // rounding. Missing or varying material bounds need the full chain.
      const needed=maxRoughness===null ? levels.length : Math.min(levels.length,
        Math.ceil(Math.log2(1+maxRoughness**2*size*0.22/Math.sqrt(3))+1e-4));
      let x=crop[0],y=crop[1],right=x+crop[2],bottom=y+crop[3];
      for(let i=0;filtered<needed;i++){
        // Output j touches [2j-2,2j+3]. Clear the full attachment so a
        // smaller crop cannot expose stale reflections from a previous view.
        const dim=size>>(i+1);
        x=Math.max(0,Math.floor((x-2)/2));y=Math.max(0,Math.floor((y-2)/2));
        right=Math.min(dim,Math.ceil((right+2)/2));bottom=Math.min(dim,Math.ceil((bottom+2)/2));
        if(i<filtered)continue;
        const {view,group}=levels[i];
        const pass=encoder.beginRenderPass({label:'F3D mirror filter',colorAttachments:[{view,loadOp:'clear',storeOp:'store'}]});
        if(cropped)pass.setScissorRect(x,y,right-x,bottom-y);
        pass.setPipeline(soften);pass.setBindGroup(0,group);pass.draw(3);pass.end();
        filtered=i+1;
      }
    }
    // Only the water face reads the submerged atlas. The mirror also
    // serves deck reflections, and caustics can illuminate dry geometry.
    // Leaving lastWet false forces a fresh capture on re-entry.
    const captureWet=complete && wetDraws>0 &&
      !(perspective && words[3]>0 && bufferPanels[32*words[3]+15]<0 && outsideView(words,bufferPanels,32*words[3]));
    if(captureWet && (refreshWet || !lastWet)){draw(encoder,buffer,'wet');wetFrames++;}
    lastWet=captureWet;
    return casting;
  }
  function draw(encoder,buffer,mode,dynamic){
    const voxel=mode==='volume', under=mode==='wet', contact=mode==='contact';
    const shadow=!voxel && !under && !contact && mode!=='mirror';
    shader??=device.createShaderModule({label:'F3D prop views',code:layoutCode+reflectionShader(water,singlePlane)+(volume?volumeShader:'')});
    const pass=encoder.beginRenderPass(contact?{label:'F3D floor contacts',colorAttachments:[
      {view:supportView,loadOp:'clear',clearValue:[0,0,0,0],storeOp:'store'}]}
      :voxel?{label:'F3D local reflections',colorAttachments:[],
      depthStencilAttachment:{view:depth,depthLoadOp:'clear',depthClearValue:1,depthStoreOp:'discard'}}
      :shadow?{label:'F3D moving sunlight blockers',colorAttachments:[],
      depthStencilAttachment:{view:(mode==='fixed'?fixedDepth:shadowDepth).createView(),
        depthLoadOp:mode==='moving'?'load':'clear',depthClearValue:1,depthStoreOp:'store'}}
      :{label:under?'F3D refracted props':'F3D mirrored props',colorAttachments:[{
      view:under?wet:texture,loadOp:'clear',clearValue:[0,0,0,0],storeOp:'store'}],
      depthStencilAttachment:{view:depth,depthLoadOp:'clear',depthClearValue:1,depthStoreOp:'discard'}});
    if(voxel)pass.setViewport(0,0,vx,vz,0,1);
    if(mode==='mirror' && cropped)pass.setScissorRect(...crop);
    for(let i=0;i<draws;i++){
      const r=rows[i];
      if(dynamic!==undefined && r.dynamic!==dynamic)continue;
      if(mode==='mirror' && r.hidden)continue;
      if((under && !r.under) || (mode==='fixed' && r.moving) || (mode==='moving' && !r.moving))continue;
      if(voxel){volumeDraws++;volumeVertices+=3*r.count;}
      if(shadow){shadowDraws++;shadowVertices+=r.count;}
      const key=contact?'contact:'+r.key:voxel?'volume:'+r.key:shadow?'sun:'+r.key:under?'wet:'+r.key:r.key;
      if(!pipelines.has(key)){
        const highest={operation:'max',srcFactor:'one',dstFactor:'one'};
        const pipe=device.createRenderPipeline({label:contact?'F3D floor contacts':voxel?'F3D prop volume':shadow?'F3D sun caster':'F3D reflected mesh',layout:'auto',
          vertex:{module:shader,entryPoint:contact?'support_vs':voxel?'cover':shadow?'shadow_vs':under?'wet_vs':'vs',buffers:[{arrayStride:r.stride,attributes:[
            {shaderLocation:0,offset:r.offset,format:'float32x3'}]}]},
          fragment:contact?{module:shader,entryPoint:'support_fs',targets:[{format:'r16float',blend:{color:highest,alpha:highest}}]}:
            voxel?{module:shader,entryPoint:'deposit',targets:[]}:shadow?undefined:{module:shader,entryPoint:under?'wet_fs':'fs',targets:[{format:'rgba16float'}]},
          depthStencil:contact?undefined:{format:'depth24plus',depthCompare:voxel?'always':'less',depthWriteEnabled:!voxel}});
        const group=device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer}},
          ...(voxel?[{binding:1,resource:{buffer:scratch}}]:[])]});
        pipelines.set(key,[pipe,group]);
      }
      const [pipeline,bg]=pipelines.get(key);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0,bg);
      pass.setVertexBuffer(0,r.vertex);
      if(r.indices){
        pass.setIndexBuffer(r.indices,r.format);
        pass.drawIndexed(r.count,voxel?3:1,r.first,0,voxel?3*i:i);
      }else pass.draw(r.count,voxel?3:1,r.first,voxel?3*i:i);
    }
    pass.end();
  }
  return {begin,collect,encode,allocate,dropCache,planeRoughness,get cacheBytes(){return fixedVolume?volumeBytes:0;},
    bytes:mipBytes+size*size*((glossy?12:0)+(shadows?8:0)+(water?8:0))+(volume?2*volumeBytes+(glossy?0:vx*vz*4):0)+(supportOffset?CONTACT*CONTACT*(filteredContacts?4:2):0),
    get stats(){return {frames,draws,vertices,size,shadowFrames,fixedFrames,shadowDraws,shadowVertices,supportFrames,
      ...(volume?{volumeFrames,volumeDraws,volumeVertices,volumeReuses}:{}),...(water?{wetFrames,wetDraws}:{})};}};
}

// A subdivided Three.js plane is still one lightmap chart. Verify every
// position and both triangles of every cell before using the outer corners.
function gridRect(g,a,ix){
  const nx=Math.floor(g.parameters?.widthSegments), ny=Math.floor(g.parameters?.heightSegments);
  if(!(nx>0 && ny>0 && nx*ny<=512*512) || ix?.count!==6*nx*ny || a.count!==(nx+1)*(ny+1))return null;
  const lower=ny*(nx+1);
  const corners=[0,lower,nx,lower+nx].map(i=>[a.getX(i),a.getY(i),a.getZ(i),i]);
  const [origin,b,c]=corners;
  const dx=sub(c,origin),dy=sub(b,origin);
  const tolerance=1e-5*Math.min(Math.hypot(dx[0],dx[1],dx[2]),Math.hypot(dy[0],dy[1],dy[2]));
  if(!(tolerance>0 && Number.isFinite(tolerance)))return null;
  for(let y=0,k=0;y<=ny;y++)for(let x=0;x<=nx;x++){
    const i=y*(nx+1)+x;
    const u=x/nx,v=y/ny;
    if(!(Math.abs(a.getX(i)-origin[0]-dx[0]*u-dy[0]*v)<=tolerance &&
         Math.abs(a.getY(i)-origin[1]-dx[1]*u-dy[1]*v)<=tolerance &&
         Math.abs(a.getZ(i)-origin[2]-dx[2]*u-dy[2]*v)<=tolerance))return null;
    if(x===nx || y===ny)continue;
    const j=i+nx+1;
    if(ix.getX(k++)!==i || ix.getX(k++)!==j || ix.getX(k++)!==i+1 ||
       ix.getX(k++)!==j || ix.getX(k++)!==j+1 || ix.getX(k++)!==i+1)return null;
  }
  return [corners];
}

// Derive the actual triangles' orientation and extents. Never turn an
// arbitrary model's bounding box into an opaque wall.
function rects(g) {
  const a=g?.attributes?.position, ix=g?.index;
  const size=ix?.count??a?.count;
  if(!a || a.isInterleavedBufferAttribute || g.drawRange?.start || g.drawRange?.count<size)return null;
  if(g.type==='PlaneGeometry' && size>6)return gridRect(g,a,ix);
  if(size!==6 && !(g.type==='BoxGeometry' && size===36))return null;
  const groups=g.type==='BoxGeometry'?g.groups:[{start:0,count:size}];
  if(!groups.length || groups.length>6)return null;
  const out=[];
  for(const {start,count} of groups){
    if(count!==6)return null;
    const corner=i=>[a.getX(i),a.getY(i),a.getZ(i),i];
    // Accept indexed and expanded quads only when the common edge is
    // the diagonal, so missing or overlapping triangles never become walls.
    const points=[];
    const triangle=Array.from({length:6},(_,i)=>{
      const p=corner(ix?ix.getX(start+i):start+i);
      let j=points.findIndex(q=>p[0]===q[0]&&p[1]===q[1]&&p[2]===q[2]);
      if(j<0)j=points.push(p)-1;
      return j;
    });
    if(points.length!==4 || new Set(triangle.slice(0,3)).size!==3 || new Set(triangle.slice(3)).size!==3)return null;
    const [b,c]=triangle.slice(3).filter(i=>i!==3);
    const s=points[b].slice(0,3),t=points[c].slice(0,3);
    const opposite=points[3-b-c].slice(0,3);
    if(Math.hypot(...s.map((v,i)=>v+t[i]-opposite[i]-points[3][i]))>1e-5*Math.hypot(...sub(s,t)))return null;
    out.push(points);
  }
  return out;
}

const sub=(a,b)=>a.map((x,i)=>x-b[i]);
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const unit=(a,len=Math.hypot(...a))=>a.map(x=>x/len);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const color=(c,s=1)=>c?[c.r*s,c.g*s,c.b*s]:[0,0,0];
function panel(points,e) {
  const [a,b,c,d]=points.map(([x,y,z])=>[0,1,2].map(i=>e[i]*x+e[4+i]*y+e[8+i]*z+e[12+i]));
  // Winding flips with a mirrored world transform. Three.js flips its
  // front face too, so transport must use the inverse-transpose normal.
  const orientation=dot(cross(e.slice(0,3),e.slice(4,7)),e.slice(8,11))<0?-1:1;
  const n=unit(cross(sub(b,a),sub(c,a))).map(x=>orientation*x);
  const sides=[b,c,d].map((q,i)=>({delta:sub(q,a),id:points[i+1][3]}));
  sides.sort((x,y)=>dot(x.delta,x.delta)-dot(y.delta,y.delta));
  const [u,v,diag]=sides.map(s=>s.delta), w=Math.hypot(...u), h=Math.hypot(...v);
  if(!(w>1e-5 && h>1e-5) || Math.abs(dot(u,v))>1e-4*w*h ||
     Math.hypot(...sub(sub(diag,u),v))>w*1e-4)return null;
  return {center:a.map((x,i)=>x+diag[i]/2),u:unit(u,w),v:unit(v,h),n,w:w/2,h:h/2,
    corners:[points[0][3],sides[0].id,sides[1].id]};
}

// Enclose the accepted world-space rectangles, including transformed and
// edited boxes. Pad for panel()'s orthogonality tolerance and f32 packing.
function panelGroup(faces) {
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
  for(const p of faces){
    for(let i=0;i<3;i++){
      const extent=Math.abs(p.u[i])*p.w+Math.abs(p.v[i])*p.h;
      lo[i]=Math.min(lo[i],p.center[i]-extent);
      hi[i]=Math.max(hi[i],p.center[i]+extent);
    }
  }
  const group={faces,lo,hi,sphere:null};
  if(faces.length!==6 || !faces.every(p=>Math.abs(dot(p.n,p.u))<1e-5 && Math.abs(dot(p.n,p.v))<1e-5))return group;
  const center=lo.map((v,i)=>(v+hi[i])*0.5);
  const radius=0.5*Math.hypot(...sub(hi,lo));
  const scale=Math.max(...center.map(Math.abs));
  if(radius>1e-5 && radius<1e12 && scale<radius*1e4){
    group.sphere=[...center,(radius*1.002+scale*2e-5)**2];
  }
  return group;
}

// The source shader keeps the full-resolution texture. Transport uses a
// bounded copy made only at a published version, never an arbitrary CPU edit.
const linearByte=Float32Array.from({length:256},(_,i)=>{
  const c=i/255;
  return 255*(c<=0.04045?c/12.92:((c+0.055)/1.055)**2.4);
});
// At e.g. 192 -> 128 a center tap misses every third source texel.
// Integrate exact overlaps up to a four-texel footprint (at most five
// taps). Weights use integer units of 1/target and sum to source.
// Integral reductions already cover every texel. Wider footprints keep
// their bounded, phase-varied samples below.
function fractionalSpans(source,target){
  if(source<=target || source>4*target || source%target===0)return null;
  return Array.from({length:target},(_,x)=>{
    const start=x*source,end=start+source,first=Math.floor(start/target),weights=[];
    for(let j=first;j*target<end;j++){
      weights.push(Math.min(end,(j+1)*target)-Math.max(start,j*target));
    }
    return {first,weights};
  });
}

function imageSource(texture,targetWidth,targetHeight,pitch=0,premultiply=null) {
  const image=texture.image, w=image?.width, h=image?.height;
  if(!w || !h || texture.isVideoTexture || texture.isCompressedTexture)return null;
  let data=image.data;
  if(data){
    if(!(data instanceof Uint8Array || data instanceof Uint8ClampedArray) ||
       (pitch?data.length<pitch*(h-1)+4*w:data.length!==4*w*h))return null;
  }else{
    if(typeof OffscreenCanvas==='undefined')return null;
    try{
      const ctx=new OffscreenCanvas(targetWidth,targetHeight).getContext('2d');
      ctx.imageSmoothingQuality='high';
      ctx.drawImage(image,0,0,targetWidth,targetHeight);
      data=ctx.getImageData(0,0,targetWidth,targetHeight).data;
    }catch{return null;}
  }
  if(!image.data)return {data,width:targetWidth,height:targetHeight,premultiply};
  // Point sampling a 512px tile at every fourth texel can erase *all*
  // grout lines. Integrate the footprint in linear light.
  const nx=Math.min(4,Math.floor(w/targetWidth)),ny=Math.min(4,Math.floor(h/targetHeight));
  const cols=fractionalSpans(w,targetWidth),rows=fractionalSpans(h,targetHeight);
  if(nx<2 && ny<2 && !cols && !rows)return {data,width:w,height:h,pitch,premultiply};
  const width=Math.min(w,targetWidth),height=Math.min(h,targetHeight);
  const out=new Uint8Array(width*height*4),sum=cols||rows?new Float64Array(4):new Float32Array(4);
  const dx=Math.max(1,nx),dy=Math.max(1,ny),srgb=texture.colorSpace==='srgb';
  const area=(cols?w:dx)*(rows?h:dy);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    sum.fill(0);
    // When a stratum covers several source texels, a fixed center can
    // select one stripe everywhere. Pair complementary phases and vary
    // them across the output so the four taps still span the footprint.
    const fx=w>4*width?((13*x+37*y&127)+.5)/128:.5;
    const fy=h>4*height?((43*x+19*y&127)+.5)/128:.5;
    const cx=cols?.[x],cy=rows?.[y];
    for(let j=0;j<(cy?.weights.length??dy);j++)for(let i=0;i<(cx?.weights.length??dx);i++){
      const u=cx?cx.first+i:Math.floor((x+(i+(i&1?1-fx:fx))/dx)*w/width);
      const v=cy?cy.first+j:Math.floor((y+(j+(j&1?1-fy:fy))/dy)*h/height);
      const weight=(cx?cx.weights[i]:1)*(cy?cy.weights[j]:1);
      const src=v*(pitch||4*w)+4*u;
      for(let c=0;c<4;c++){
        const t=premultiply && c<3?premultiply(data[src+c]*data[src+3]/255):data[src+c];
        sum[c]+=weight*(srgb && c<3?linearByte[t]:t);
      }
    }
    for(let c=0;c<4;c++){
      let t=sum[c]/area;
      if(srgb && c<3)t=t<=0.0031308*255?12.92*t:255*(1.055*(t/255)**(1/2.4)-0.055);
      out[4*(y*width+x)+c]=Math.round(t);
    }
  }
  return {data:out,width,height};
}

function panoramaSource(tex) {
  // r186 EquirectangularReflectionMapping, RGBAFormat. Only published,
  // CPU-backed linear HDR data can enter the packed radiance path.
  if(!tex?.isTexture || tex.mapping!==303 || tex.format!==1023 || tex.isRenderTargetTexture ||
      tex.isVideoTexture || tex.isCubeTexture || tex.isCompressedTexture)return null;
  const image=tex.image;
  if(tex.type===1009)return image;
  return linearHdr(tex) && image.width===image.height*2?image:null;
}

function skyResolution(image){
  return image.width>=SKY_DETAIL && image.height>=SKY_DETAIL/2?SKY_DETAIL:SKY_BASE;
}

// WebGPUTextureUtils writes a typed base image in full. Neither the
// WebGL row list nor external-image premultiplication alters those bytes.
function wholeSkyUpload(tex,webgl){
  return !(tex.updateRanges?.length || tex.premultiplyAlpha) ||
    !webgl && tex.isDataTexture && !tex.mipmaps?.length && tex.onUpdate==null;
}

// Only ordinary data panoramas can accompany a native WebGPU sky draw
// without taking a node, texture callback or partial-upload history away from it.
export function independentRoomSky(tex){
  if(!tex?.isDataTexture || tex.onUpdate!=null || !wholeSkyUpload(tex,false))return false;
  const image=panoramaSource(tex);
  return !!image && (tex.type!==1009 || image.data instanceof Uint8Array &&
    image.width>0 && image.height>0 && image.data.length===image.width*image.height*4);
}

function linearHdr(tex){
  const image=tex.image;
  return tex.isDataTexture && tex.format===1023 && (tex.colorSpace==='' || tex.colorSpace==='srgb-linear') &&
    Number.isSafeInteger(image?.width) && image.width>0 && Number.isSafeInteger(image.height) && image.height>0 &&
    image.data?.length===image.width*image.height*4 &&
    ((tex.type===1015 && image.data instanceof Float32Array) || (tex.type===1016 && image.data instanceof Uint16Array));
}

// Linear RGB9E5 covers HDR glass and sun highlights in the same four
// bytes as an LDR sky. Round up the exponent on a mantissa carry.
function packRadiance(r,g,b) {
  const peak=Math.max(r,g,b);
  if(peak===0)return 0;
  let e=Math.max(0,Math.floor(Math.log2(peak))+16);
  let scale=2**(24-e);
  if(peak*scale>=511.5){e++;scale*=0.5;}
  return (e<<27)|(Math.round(b*scale)<<18)|(Math.round(g*scale)<<9)|Math.round(r*scale);
}

function addRadiance(out,start,bits,weight) {
  const scale=weight*2**((bits>>>27)-24);
  for(let k=0;k<3;k++)out[start+k]+=((bits>>>(9*k))&511)*scale;
}

// One prefiltered level for glossy rays. Average linear radiance before
// packing and leave sharp rays, diffuse transport and the backdrop alone.
function finishRadiance(pixels,start,low,scale,hdr) {
  for(let i=0,j=start;i<low.length;i+=3,j++){
    const r=low[i]*scale,g=low[i+1]*scale,b=low[i+2]*scale;
    pixels[j]=hdr?packRadiance(r,g,b):Math.round(r)|(Math.round(g)<<8)|(Math.round(b)<<16);
  }
}

// Reuse the reduced image as scratch after packing the glossy level.
// Only refine neighborhoods that carry a significant share of the sky.
function skyCaps(pixels,w,low){
  let peak=0,total=0,at=0;
  for(let j=0;j<SKY_ROUGH/2;j++){
    const area=Math.sin((j+.5)*2*Math.PI/SKY_ROUGH);
    for(let i=0;i<SKY_ROUGH;i++){
      const k=3*(j*SKY_ROUGH+i);
      const energy=area*(.2126*low[k]+.7152*low[k+1]+.0722*low[k+2]);
      low[k]=energy;
      total+=energy;
      if(energy>peak){peak=energy;at=j*SKY_ROUGH+i;}
    }
  }
  if(!(peak>total*.015))return null;
  const first=skyCapOptions(pixels,w,at,peak,total);
  if(!first)return null;
  let next=-1,second=total*.015;
  for(let i=0;i<low.length/3;i++){
    if(low[i*3]<=second)continue;
    const x=Math.abs(i%SKY_ROUGH-at%SKY_ROUGH);
    if(Math.min(x,SKY_ROUGH-x)<=2 && Math.abs(Math.floor(i/SKY_ROUGH)-Math.floor(at/SKY_ROUGH))<=2)continue;
    second=low[i*3];next=i;
  }
  const other=next<0?null:skyCapOptions(pixels,w,next,second,total);
  // The shader evaluates at most one cap density per direction. If
  // recentering would merge two lights, try the original bounds first.
  if(other){
    for(const a of first)for(const b of other){
      if(Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])>
        Math.sqrt(2*a[3])+Math.sqrt(2*b[3]))return [a,b];
    }
  }
  return [first[0]];
}

function skyCapOptions(pixels,w,at,peak,total){
  const block=w/SKY_ROUGH;
  const x0=block*(at%SKY_ROUGH),y0=block*Math.floor(at/SKY_ROUGH);
  let mass=0,mx=0,my=0,flux=0;
  let left=Infinity,right=-Infinity,bottom=Infinity,top=-Infinity;
  const luma=bits=>((bits&511)*.2126+((bits>>>9)&511)*.7152+((bits>>>18)&511)*.0722)*2**((bits>>>27)-24);
  // A single intense sun can occupy a fraction of a coarse texel.
  // For a dominant peak keep eight stops of its halo in the proposal.
  // The regular rays still see the entire sky at its original radiance.
  let threshold=peak/(32*block*block);
  if(peak>total*.05){
    for(let y=y0;y<y0+block;y++)for(let x=x0;x<x0+block;x++){
      threshold=Math.max(threshold,luma(pixels[y*w+x])/256);
    }
  }
  for(let y=Math.max(0,y0-2*block);y<Math.min(w/2,y0+3*block);y++){
    const area=Math.sin((y+.5)*2*Math.PI/w);
    for(let x=x0-2*block;x<x0+3*block;x++){
      const f=luma(pixels[y*w+(x+w)%w]);
      if(f<=threshold)continue;
      // A peak can straddle several coarse cells. Estimate its share
      // using linear radiance even though the fit emphasizes the core.
      flux+=f*area;
      const p=f*f;
      mx+=p*x;my+=p*y;mass+=p;
      left=Math.min(left,x);right=Math.max(right,x);
      bottom=Math.min(bottom,y);top=Math.max(top,y);
    }
  }
  if(left>right)return null;
  // Keep the full bilinear footprint even when a faint halo pulls
  // the bounding box away from the core. Unwrap x around the peak.
  const step=2*Math.PI/w;
  function bound(x,y){
    const lon=(x+.5-w/2)*step,lat=(y+.5-w/4)*step;
    const xz=Math.cos(lat),up=Math.sin(lat);
    const edge=Math.cos(step*(1+Math.max(x-left,right-x)));
    const cosine=a=>xz*Math.cos(a)*edge+up*Math.sin(a);
    const lo=Math.max(-Math.PI/2,(bottom-.5-w/4)*step);
    const hi=Math.min(Math.PI/2,(top+1.5-w/4)*step);
    return [xz*Math.cos(lon),up,xz*Math.sin(lon),1-Math.min(cosine(lo),cosine(hi)),0,Math.min(1,flux/total)];
  }
  const fallback=bound((left+right)/2,(bottom+top)/2);
  if(bottom===0 || top===w/2-1)return [fallback];
  const fit=bound(mx/mass,my/mass);
  // For density a/(1+(a-1)t)^2 the second moment is proportional
  // to A/a + 2C + aB. Estimate it once on upload, including the
  // bilinear tent of even a single bright pixel.
  let A=0,B=0,C=0,D=0;
  const sample=(i,j)=>luma(pixels[j*w+(i+w)%w]);
  for(let j=bottom-1;j<=top;j++)for(let i=left-1;i<=right;i++){
    const f00=sample(i,j),f10=sample(i+1,j),f01=sample(i,j+1),f11=sample(i+1,j+1);
    for(let u=.25;u<1;u+=.5)for(let v=.25;v<1;v+=.5){
      const f=(f00*(1-u)+f10*u)*(1-v)+(f01*(1-u)+f11*u)*v;
      const theta=(i+u+.5-w/2)*step,lat=(j+v+.5-w/4)*step;
      const area=Math.cos(lat),x=area*Math.cos(theta),y=Math.sin(lat),z=area*Math.sin(theta);
      const t=(1-x*fit[0]-y*fit[1]-z*fit[2])/fit[3];
      const old=(1-x*fallback[0]-y*fallback[1]-z*fallback[2])/fallback[3];
      const e=f*f*area;
      A+=e*(1-t)**2;B+=e*t*t;C+=e*t*(1-t);D+=e/(1.75-1.5*old);
    }
  }
  // Broaden the optimum for independent samples to leave more
  // strata in the tails of the low-discrepancy sequence. Keep the
  // original density unless the estimate improves by at least 5%.
  const a=Math.min(64,Math.max(1,Math.sqrt(A/B)/2));
  if((A/a+2*C+a*B)*fit[3]>=.95*D*fallback[3])return [fallback];
  fit[4]=a;
  return [fit,fallback];
}

function hdrPixels(texture,w,h,sky,previous,ranged,flip=texture.flipY) {
  const {data:source,width,height}=texture.image;
  // Half-float input is a Uint16Array, including on engines without
  // Float16Array. Decode its actual subview, never the entire backing store.
  const data=texture.type===1016 && typeof Float16Array==='function'?
    new Float16Array(source.buffer,source.byteOffset,source.length):source;
  const half=data instanceof Uint16Array;
  const level=sky?SKY_ROUGH:16;
  const block=w/level;
  const pixels=new Uint32Array(sky?skySize(w):MAP_WORDS);
  const low=new Float32Array(level*(h/block)*3);
  const mean=[0,0,0];
  const nx=Math.max(1,Math.min(4,Math.floor(width/w)));
  const ny=Math.max(1,Math.min(4,Math.floor(height/h)));
  const cols=ranged?null:fractionalSpans(width,w),rows=ranged?null:fractionalSpans(height,h);
  const weight=1/((cols?width:nx)*(rows?height:ny));
  const rgb=[0,0,0];
  function add(src,amount){
    for(let k=0;k<3;k++){
      let a=data[src+k];
      if(half){
        const exp=(a>>10)&31;
        if(exp===31)return false;
        a=(a&32768)?0:exp===0?a*2**-24:(1024+(a&1023))*2**(exp-25);
      }else if(!Number.isFinite(a)){return false;}
      rgb[k]+=Math.max(0,Math.min(65408,a))*amount;
    }
    return true;
  }
  if(ranged){
    if(previous instanceof Uint32Array)pixels.set(previous);
    if(!visitMapRows(texture,(src,dst)=>{
      rgb.fill(0);
      if(!add(src,1))return false;
      pixels[dst/4]=packRadiance(rgb[0],rgb[1],rgb[2]);
      return true;
    }))return null;
  }
  let total=0;
  for(let y=0;y<h;y++){
    const row=flip?h-y-1:y;
    const area=sky?Math.sin(Math.PI*(y+0.5)/h):0;
    total+=area*w;
    for(let x=0;x<w;x++){
      if(ranged){
        rgb.fill(0);
        addRadiance(rgb,0,pixels[y*w+x],1);
      }else{
        rgb.fill(0);
        const fx=width>4*w?((13*x+37*row&127)+.5)/128:.5;
        const fy=height>4*h?((43*x+19*row&127)+.5)/128:.5;
        const cx=cols?.[x],cy=rows?.[row];
        for(let j=0;j<(cy?.weights.length??ny);j++)for(let i=0;i<(cx?.weights.length??nx);i++){
          const u=cx?cx.first+i:Math.floor((x+(i+(i&1?1-fx:fx))/nx)*width/w);
          const v=cy?cy.first+j:Math.floor((row+(j+(j&1?1-fy:fy))/ny)*height/h);
          if(!add(4*(v*width+u),weight*(cx?cx.weights[i]:1)*(cy?cy.weights[j]:1)))return null;
        }
        pixels[y*w+x]=packRadiance(rgb[0],rgb[1],rgb[2]);
      }
      const dst=3*(Math.floor(y/block)*level+Math.floor(x/block));
      for(let k=0;k<3;k++){
        mean[k]+=area*rgb[k];
        low[dst+k]+=rgb[k];
      }
    }
  }
  finishRadiance(pixels,w*h,low,1/(block*block),true);
  return sky?{pixels,mean:mean.map(c=>c/total),hdr:true,caps:skyCaps(pixels,w,low)}:pixels;
}

function panoramaPixels(texture,w) {
  const h=w/2;
  if(texture.type!==1009)return hdrPixels(texture,w,h,true);
  const source=imageSource(texture,w,h);
  if(!source)return null;
  const {data,width,height}=source;
  const out=new Uint8Array(4*skySize(w));
  const low=new Float32Array(SKY_ROUGH*SKY_ROUGH/2*3);
  const block=w/SKY_ROUGH;
  const srgb=texture.colorSpace==='srgb';
  for(let y=0;y<h;y++){
    const j=Math.floor((texture.flipY?h-y-0.5:y+0.5)*height/h);
    for(let x=0;x<w;x++){
      const src=(j*width+Math.floor((x+0.5)*width/w))*4;
      const dst=4*(y*w+x);
      const cell=3*(Math.floor(y/block)*SKY_ROUGH+Math.floor(x/block));
      for(let k=0;k<3;k++){
        out[dst+k]=srgb?Math.round(linearByte[data[src+k]]):data[src+k];
        low[cell+k]+=out[dst+k];
      }
    }
  }
  // Solid-angle mean for secondary views and in-scattering. The panorama
  // can illuminate a room even when the sun is completely hidden.
  const mean=[0,0,0];
  let weight=0;
  for(let y=0;y<32;y++){
    const area=Math.sin(Math.PI*(y+0.5)/32);
    for(let x=0;x<64;x++){
      const at=4*((y+0.5)*h/32*w+(x+0.5)*w/64);
      for(let k=0;k<3;k++)mean[k]+=area*out[at+k];
      weight+=area;
    }
  }
  finishRadiance(new Uint32Array(out.buffer),w*h,low,(SKY_ROUGH/w)**2,false);
  return {pixels:out,mean:mean.map(c=>c/(255*weight))};
}

function publishedSky(skies,tex){
  const record=skies.get(tex);
  return record && record.version===tex.version && record.sourceVersion===tex.source?.version?record:null;
}

// The size belongs to the publication too. Replacing texture.image alone
// must not switch the shader stride or expose the new CPU pixels.
export function captureRoomSky(skies,tex,width,remaining=Infinity,webgl=true){
  const image=panoramaSource(tex);
  if(!image || !(tex.version>0) || tex.source?.dataReady===false || !wholeSkyUpload(tex,webgl))return null;
  const record=publishedSky(skies,tex);
  width??=record?.width??skyResolution(image);
  if(record?.width===width){
    if(!record.pending && record.pixels?.byteLength>remaining)return false;
    return record;
  }
  if(4*skySize(width)>remaining)return false;
  const version=tex.version,sourceVersion=tex.source?.version;
  const current={width,height:width/2,version,sourceVersion,pending:0,...panoramaPixels(tex,width)};
  skies.set(tex,current);
  return current;
}

// Apply WebGL row writes to the published atlas, never to a fresh copy
// of the live array. As in r186 each request addresses a single row, so
// flipY has no effect on its destination. Large images use the atlas
// texel centers for these incremental edits.
function visitMapRows(texture,copy){
  const {width,height}=texture.image;
  const edge=(x,n)=>Math.ceil(x*128/n-.5);
  const ranges=texture.updateRanges.slice().sort((a,b)=>a.start-b.start);
  for(let i=0;i<ranges.length;i++){
    const {start,count}=ranges[i],row=Math.floor(start/(width*4));
    let end=start+count;
    while(i+1<ranges.length && ranges[i+1].start<=end+1 &&
          Math.floor(ranges[i+1].start/(width*4))===row){
      const next=ranges[++i];
      end=Math.max(end,next.start+next.count);
    }
    const left=Math.floor(start/4)-row*width,right=left+Math.ceil((end-start)/4);
    if(row<0 || row>=height || left<0 || right>width)return false;
    for(let y=edge(row,height);y<edge(row+1,height);y++){
      for(let x=edge(left,width);x<edge(right,width);x++){
        const src=4*(row*width+Math.floor((x+.5)*width/128));
        const dst=4*(y*128+x);
        if(!copy(src,dst))return false;
      }
    }
  }
  return true;
}

function updateMapRows(texture,previous,pitch,premultiply){
  const {data,width,height}=texture.image??{};
  if(!(data instanceof Uint8Array || data instanceof Uint8ClampedArray) ||
     !(width>0 && height>0) || data.length<pitch*(height-1)+4*width)return null;
  const pixels=previous instanceof Uint8Array?previous.slice(0,65536):new Uint8Array(65536);
  if(!visitMapRows(texture,(src,dst)=>{
    src+=Math.floor(src/(4*width))*(pitch-4*width);
    for(let c=0;c<4;c++)pixels[dst+c]=premultiply && c<3?premultiply(data[src+c]*data[src+3]/255):data[src+c];
    return true;
  }))return null;
  return {data:pixels,width:128,height:128};
}

// Only use full-image filtering if every source component was published.
// A one-row GL write never flips, even when these rows cover the image.
function completeRows(texture){
  const {width,height}=texture.image??{},stride=4*width;
  if(!(width>128 || height>128) || texture.updateRanges.length<height)return false;
  let end=0;
  for(const {start,count} of texture.updateRanges.slice().sort((a,b)=>a.start-b.start)){
    if(start<0 || start>end || count<0 || start%stride+count>stride)return false;
    end=Math.max(end,start+count);
  }
  return end===stride*height;
}

function mapPixels(texture,previous,ranged,webgl) {
  const partial=ranged && !completeRows(texture);
  if(linearHdr(texture))return hdrPixels(texture,128,128,false,previous,partial,!ranged && texture.flipY);
  const decoded=webgl && typeof ImageBitmap==='function' && texture.image instanceof ImageBitmap;
  const typed=texture.isDataTexture;
  // Apply requested upload conversion in encoded bytes, before sRGB
  // decoding and footprint filtering. Partial writes leave old texels alone.
  const multiply=texture.premultiplyAlpha && !decoded && (!typed || webgl);
  const premultiply=multiply?(typed?Math.trunc:Math.round):null;
  const row=4*texture.image?.width;
  const pitch=typed && webgl && texture.unpackAlignment===8?Math.ceil(row/8)*8:row;
  const source=partial?updateMapRows(texture,previous,pitch,premultiply):imageSource(texture,128,128,pitch,premultiply);
  if(!source)return null;
  const {data,width,height,premultiply:convert}=source;
  // WebGL receives a decoded bitmap in its authored orientation. A WebGPU
  // upload still uses the public flip, as do canvas and ordinary image maps.
  const flip=texture.flipY && !ranged && !decoded;
  const out=new Uint8Array(MAP_BYTES);
  const reduced=new Float32Array(16*16*4), srgb=texture.colorSpace==='srgb';
  for(let y=0;y<128;y++)for(let x=0;x<128;x++){
    const j=Math.floor((flip?127.5-y:y+0.5)*height/128);
    const src=j*(source.pitch||4*width)+Math.floor((x+0.5)*width/128)*4;
    const dst=(y*128+x)*4;
    const block=((y>>3)*16+(x>>3))*4;
    for(let i=0;i<4;i++){
      const value=out[dst+i]=convert && i<3?convert(data[src+i]*data[src+3]/255):data[src+i];
      reduced[block+i]+=srgb && i<3?linearByte[value]:value;
    }
  }
  for(let i=0;i<reduced.length;i++)out[65536+i]=Math.round(reduced[i]/64);
  return out;
}

// Fold a spatially constant mask into the existing analytic emitter. Alpha
// never multiplies r186 emissive radiance, even when the color map is shared.
function constantEmission(pixels,srgb){
  if(pixels instanceof Uint32Array){
    const bits=pixels[0];
    for(let i=1;i<16384;i++)if(pixels[i]!==bits)return null;
    const color=[0,0,0];
    addRadiance(color,0,bits,1);
    return color;
  }
  for(let i=4;i<65536;i+=4){
    if(pixels[i]!==pixels[0] || pixels[i+1]!==pixels[1] || pixels[i+2]!==pixels[2])return null;
  }
  return [0,1,2].map(i=>(srgb?linearByte[pixels[i]]:pixels[i])/255);
}

// Integrate each quarter of the chart along both axes. One point per
// patch can miss every lit stripe. Use the published 128² copy and cache
// these weights independently of lamp intensity and camera position.
function emissionTiles(pixels,uv,out){
  // Use the same source centers, boundary modes and linear-light taps
  // as map_level. A constant UV on a color boundary can light a room.
  const flags=uv[7],srgb=flags%18>=9,nearest=flags%36>=18;
  const s=flags%3,t=Math.floor(flags/3)%3,packed=Math.floor(flags/36)-1;
  const w=packed<0?128:packed%128+1,h=packed<0?128:Math.floor(packed/128)+1;
  const address=(x,mode)=>{
    if(mode===1)return x-Math.floor(x);
    if(mode===2)return 1-Math.abs(x-2*Math.floor(x/2)-1);
    return Math.max(0,Math.min(1,x));
  };
  const index=(i,n,mode)=>{
    if(i<0)i=mode===1?n-1:0;
    if(i>=n)i=mode===1?0:n-1;
    return Math.floor((i+.5)*128/n);
  };
  const sums=new Float64Array(64),hdr=pixels instanceof Uint32Array;
  const tap=(dst,x,y,weight)=>{
    if(hdr)return addRadiance(sums,dst,pixels[128*y+x],weight);
    const src=4*(128*y+x);
    for(let c=0;c<3;c++){
      const value=pixels[src+c];
      sums[dst+c]+=weight*(srgb?linearByte[value]:value);
    }
  };
  // One sample per chart texel, with 32 different phases per tile on
  // each axis. A fixed half-texel phase aliases a twice-repeated stripe
  // into an entirely black (or entirely white) source.
  for(let y=0;y<128;y++)for(let x=0;x<128;x++){
    const a=(x+((13*y&31)+.5)/32)/128,b=(y+((19*x&31)+.5)/32)/128;
    const u=w*address(uv[0]*a+uv[1]*b+uv[2],s);
    const v=h*address(uv[4]*a+uv[5]*b+uv[6],t);
    const dst=4*(4*(y>>5)+(x>>5));
    if(nearest){
      tap(dst,index(Math.floor(u),w,s),index(Math.floor(v),h,t),1);
      continue;
    }
    const i=Math.floor(u-.5),j=Math.floor(v-.5),fx=u-.5-i,fy=v-.5-j;
    const left=index(i,w,s),right=index(i+1,w,s),top=index(j,h,t),bottom=index(j+1,h,t);
    tap(dst,left,top,(1-fx)*(1-fy));tap(dst,right,top,fx*(1-fy));
    tap(dst,left,bottom,(1-fx)*fy);tap(dst,right,bottom,fx*fy);
  }
  const mean=[0,0,0];
  for(let i=0;i<64;i+=4)for(let c=0;c<3;c++){
    out[i+c]=sums[i+c]/(hdr?1024:1024*255);
    mean[c]+=out[i+c]/16;
  }
  return mean;
}

// Measure the published map once. A sheet can hold several rows of tiles
// per repetition. Require a continuous dark joint between lighter cells
// on BOTH sides at every division to reject stripes and checkerboards.
function tileGrid(texture,pixels,inspectSource=true) {
  if(!pixels)return 0;
  // The lighting map samples cell centers. Even high-quality drawImage
  // can erase every narrow joint in a 1K sheet downsampled to 128px.
  // Probe the boundaries separately, without darkening the lighting map.
  const image=texture.image;
  let data=pixels, stride=128, sx=1, sy=1;
  if(inspectSource && (image.width>128 || image.height>128)){
    sx=image.width/128;
    sy=image.height/128;
    if(image.data){
      data=image.data;
      stride=image.width;
    }else{
      try{
        const ctx=new OffscreenCanvas(128,128).getContext('2d');
        ctx.drawImage(image,0.5-0.5/sx,0.5-0.5/sy,128,128);
        data=ctx.getImageData(0,0,128,128).data;
        sx=sy=1;
      }catch{sx=sy=1;}
    }
  }
  const luma=(x,y)=>{
    const i=4*(stride*Math.floor(y*sy)+Math.floor(x*sx));
    return data[i]+2*data[i+1]+data[i+2];
  };
  function divisions(value) {
    grid: for(let n=16;n>0;n--){
      const step=128/n;
      for(let k=0;k<n;k++){
        const x=Math.round(k*step);
        const a=Math.floor((k-0.5)*step)&127,b=Math.floor((k+0.5)*step);
        let hits=0;
        for(let t=2;t<128;t+=4){
          const seam=Math.min(value(x,t),value((x-1)&127,t));
          if(seam<(n===1?0.55:0.81)*Math.min(value(a,t),value(b,t)))hits++;
        }
        if(hits<25)continue grid;
      }
      return n;
    }
    return 0;
  }
  const u=divisions(luma),v=u && divisions((x,y)=>luma(y,x));
  return v?u+32*v:0;
}

// RepeatWrapping, MirroredRepeatWrapping, otherwise ClampToEdgeWrapping.
const wrapMode=x=>x===1000?1:x===1002?2:0;
// 3 × 3 boundary choices, two color spaces and two filters. Store the
// optional native dimensions above those 36 modes in the same exact f32.
const mapMode=(tex,srgb=tex.colorSpace==='srgb')=>wrapMode(tex.wrapS)+3*wrapMode(tex.wrapT)+(srgb?9:0)+(tex.magFilter===1003?18:0);
// One pixel publication can be sampled by different material bindings.
// Prefer the camera's sampler or compiled nearest-load coordinates. A
// lighting-only surface may have no camera binding yet.
// The transfer function belongs to the published texture view in both cases.
function roomMode(record,tex,source,m,webgl,selectedMap){
  if(webgl)return record.mode;
  if(selectedMap && (selectedMap.load || selectedMap.texture===tex.id && selectedMap.version===record.version))
    return mapMode(selectedMap,record.mode%18>=9);
  const bindings=record.bindings??=new WeakMap();
  let selected=bindings.get(source);
  if(!selected||selected.id!==m.id||selected.revision!==m.version){
    selected={id:m.id,revision:m.version,mode:mapMode(tex,record.mode%18>=9)};
    bindings.set(source,selected);
  }
  return selected.mode;
}
// The public auto-updated matrix can still hold last frame's values.
function mapTransform(tex){
  if(!tex.matrixAutoUpdate)return tex.matrix.elements;
  const co=Math.cos(tex.rotation),si=Math.sin(tex.rotation);
  const xx=tex.repeat.x*co,xy=tex.repeat.x*si,yx=-tex.repeat.y*si,yy=tex.repeat.y*co;
  const tx=tex.offset.x+tex.center.x-xx*tex.center.x-xy*tex.center.y;
  const ty=tex.offset.y+tex.center.y-yx*tex.center.x-yy*tex.center.y;
  return [xx,yx,0,xy,yy,0,tx,ty,1];
}
// Compose the chart basis with the authored UV matrix without modifying it.
function chartUV(tex,uv,corners,out,at,slot,history,record,mode) {
  const [a,b,c]=corners;
  // Keep published corners independent of chart orientation, texture
  // transforms and pose changes. A subdivided grid still needs only three.
  const owner=uv.isInterleavedBufferAttribute?uv.data:uv;
  let points=history.get(uv);
  if(!points)history.set(uv,points=new Map());
  function point(i){
    let p=points.get(i);
    if(p && p.version===owner.version)return p;
    const start=i*(owner.stride??uv.itemSize)+(uv.offset??0);
    const changed=j=>!p || !owner.updateRanges?.length ||
      owner.updateRanges.some(r=>j>=r.start && (!r.count || j<r.start+r.count));
    const x=changed(start)?uv.getX(i):p.x,y=changed(start+1)?uv.getY(i):p.y;
    points.set(i,p={x,y,version:owner.version});
    return p;
  }
  const {x:ox,y:oy}=point(a),u=point(b),v=point(c);
  const ux=u.x-ox,uy=u.y-oy,vx=v.x-ox,vy=v.y-oy;
  const [xx,yx,,xy,yy,,tx,ty]=mapTransform(tex);
  const flags=mode+36*record.small;
  out.set([xx*ux+xy*uy,xx*vx+xy*vy,xx*ox+xy*oy+tx,slot,
    yx*ux+yy*uy,yx*vx+yy*vy,yx*ox+yy*oy+ty,flags],at);
}


function standardMesh(obj,m=obj.material) {
  return obj.isMesh && !obj.isInstancedMesh && !obj.isSkinnedMesh && !obj.isBatchedMesh &&
    !obj.morphTargetInfluences?.length && m?.visible && !m.wireframe && !m.alphaTest &&
    !m.displacementMap && !m.clippingPlanes?.length &&
    (m.isMeshStandardMaterial || m.isMeshLambertMaterial || m.isMeshPhongMaterial || m.isMeshBasicMaterial);
}

export function isRoomProp(o){
  return standardMesh(o) && !o.material.transparent && !o.material.transmission &&
    !o.geometry.isInstancedBufferGeometry;
}

// A compact arrangement on an opaque clear can receive a virtual studio sweep
// in the output pass. Work from the draws that survived projection. Never call
// computeBoundingBox on a borrowed geometry or visit the scene a second time.
export function createStudioFootprint(){
  const bounds=new WeakMap();
  const transforms=new Map();
  let previous;
  function project(draws,cx,floor,cz,rx,rz,h,r,key){
    if(key!==true && !(Number.isFinite(key[9]) && key[9]>0))return null;
    const kx=key===true ? .645/.685 : -key[8]/key[9];
    const kz=key===true ? -.34/.685 : -key[10]/key[9];
    // Orbit without re-sorting, packing poses or allocating per-mesh data.
    // A replacement bounds record has no previous transform.
    if(previous && kx===previous.kx && kz===previous.kz && draws.length===previous.casters.length && draws.every(({object})=>{
      const world=transforms.get(bounds.get(object));
      if(!world)return false;
      const e=object.matrixWorld.elements;
      for(let j=0;j<16;j++)if(world[j]!==e[j])return false;
      return true;
    }))return previous;
    // Parallel projection onto y=floor along the world-space Studio key
    // in animation_render. Center its swept box and leave room for the blur.
    const span=2.4*Math.max(rx+.5*Math.abs(kx)*h,rz+.5*Math.abs(kz)*h);
    // A subnormal scale may flush to zero in the receiver shader.
    if(!(Number.isFinite(span) && span>0 && r/span>=2**-126))return null;
    // Draw order may change on orbit. Each caster gets its own 48-byte
    // affine pose, independent of material sorting and queue write order.
    const objects=draws.map(d=>d.object).sort((a,b)=>a.id-b.id);
    const casters=objects.map(o=>bounds.get(o));
    const poses=new Float32Array(12*objects.length);
    transforms.clear();
    for(let i=0;i<objects.length;i++){
      const e=objects[i].matrixWorld.elements;
      transforms.set(casters[i],e.slice());
      for(let j=0;j<4;j++){
        const y=e[4*j+1]-(j===3?floor:0),dy=y-(j===3 ? .5*h : 0);
        const k=12*i+j;
        poses[k]=2*(e[4*j]-(j===3?cx:0)+kx*dy)/span;
        poses[k+4]=2*(e[4*j+2]-(j===3?cz:0)+kz*dy)/span;
        poses[k+8]=y/span;
      }
    }
    previous=poses.every(Number.isFinite)?{casters,poses,scale:r/span,kx,kz}:null;
    return previous;
  }
  return function footprint(draws,camera,clear=[0,0,0,1],castKey=false){
    if(!draws.length || draws.length>64 || !camera.isPerspectiveCamera || camera.isArrayCamera)return null;
    let x0=Infinity,y0=Infinity,z0=Infinity,x1=-Infinity,y1=-Infinity,z1=-Infinity;
    let vertices=0,corners=0,lit=false,slabBottom=Infinity,slabArea=0;
    const assemblies=draws.length>1?new Map():null;
    for(const {object,studioShape:g,material:m,group} of draws){
      if(!g?.positionBounds || group || !isRoomProp(object) || m.alphaHash || !m.depthWrite || !m.depthTest || !m.colorWrite)return null;
      lit ||= m.isMeshStandardMaterial || m.isMeshPhongMaterial || m.isMeshLambertMaterial;
      const count=g.indexBuffer?g.indexCount:g.vertexCount;
      if(g.primaryRevision===undefined || g.drawRange.first || g.drawRange.count!==count || count%3)return null;
      vertices+=g.vertexCount;corners+=count;
      if(vertices>300000 || corners>1800000)return null;
      const e=object.matrixWorld.elements,layout=g.signature;
      // Translation and yaw leave the local up row unchanged. Invalidate
      // on tilt or accepted GPU writes, including edits to just the indices.
      let b=bounds.get(object);
      if(b && (b.vertex!==g.vertexBuffers[0] || b.index!==g.indexBuffer || b.layout!==layout ||
          b.count!==count || b.vertices!==g.vertexCount || b.format!==g.indexFormat ||
          b.primaryRevision!==g.primaryRevision || b.indexRevision!==g.indexRevision))b=null;
      if(!b || b.upX!==e[1] || b.upY!==e[5] || b.upZ!==e[9]){
        const box=g.positionBounds(e[1],e[5],e[9],b);
        if(!box)return null;
        b={...box,vertex:g.vertexBuffers[0],index:g.indexBuffer,layout,count,vertices:g.vertexCount,
          stride:g.layouts[0].arrayStride,offset:g.layouts[0].attributes[0].offset,format:g.indexFormat,
          primaryRevision:g.primaryRevision,indexRevision:g.indexRevision};
        bounds.set(object,b);
      }
      const x=e[0]*b.x+e[4]*b.y+e[8]*b.z+e[12],dx=Math.abs(e[0])*b.dx+Math.abs(e[4])*b.dy+Math.abs(e[8])*b.dz;
      const z=e[2]*b.x+e[6]*b.y+e[10]*b.z+e[14],dz=Math.abs(e[2])*b.dx+Math.abs(e[6])*b.dy+Math.abs(e[10])*b.dz;
      // Defer the ground test until we have the whole model. A small
      // elevated horizontal part (e.g. a label) is not a floor.
      if(b.top-b.bottom<.12*Math.max(dx,dz) && Math.min(dx,dz)>.2*Math.max(dx,dz)){
        slabBottom=Math.min(slabBottom,b.bottom+e[13]);
        slabArea=Math.max(slabArea,dx*dz);
      }
      // Parts of one glTF root share a contact patch. Separate objects
      // get independent patches so the gaps between them stay lit.
      if(assemblies){
        let root=object,depth=0;
        while(root.parent&&!root.parent.isScene){
          if(++depth>32)return null;
          root=root.parent;
        }
        let part=assemblies.get(root);
        if(!part){
          if(assemblies.size===4)return null;
          part={l:Infinity,d:Infinity,n:Infinity,r:-Infinity,u:-Infinity,f:-Infinity,material:m};
          assemblies.set(root,part);
        }
        if(part.material!==m)part.material=null;
        part.l=Math.min(part.l,x-dx);part.r=Math.max(part.r,x+dx);
        part.d=Math.min(part.d,b.bottom+e[13]);part.u=Math.max(part.u,b.top+e[13]);
        part.n=Math.min(part.n,z-dz);part.f=Math.max(part.f,z+dz);
      }
      x0=Math.min(x0,x-dx);x1=Math.max(x1,x+dx);
      y0=Math.min(y0,b.bottom+e[13]);y1=Math.max(y1,b.top+e[13]);
      z0=Math.min(z0,z-dz);z1=Math.max(z1,z+dz);
    }
    const rx=(x1-x0)*.5,rz=(z1-z0)*.5,h=y1-y0;
    if(slabBottom<=y0+.1*h || slabArea>.2*rx*rz)return null;
    const count=assemblies?.size??1;
    let r=Math.sqrt(rx*rz);
    if(count>1){
      r=0;
      for(const part of assemblies.values()){
        const a=(part.r-part.l)*.5,b=(part.f-part.n)*.5,s=Math.sqrt(a*b);
        if(!(s>0 && part.u-part.d>.4*s && part.u-part.d<12*s && a<5*b && b<5*a))return null;
        r=Math.max(r,s);
      }
      // Avoid inferring a tabletop across a landscape or a vertical stack.
      if(Math.max(rx,rz)>5*r)return null;
      r=Math.max(r,.36*Math.max(rx,rz));
    }
    if(!lit || !(r>0 && h>.4*r && h<12*r && rx<5*rz && rz<5*rx))return null;
    const e=camera.matrixWorld.elements,x=(x0+x1)*.5-e[12],y=y0-e[13],z=(z0+z1)*.5-e[14];
    const depth=-(e[8]*x+e[9]*y+e[10]*z);
    if(!(camera.near>0 && camera.far>camera.near) || Math.abs(e[1]*e[1]+e[5]*e[5]+e[9]*e[9]-1)>.001)return null;
    if(!(depth>1.25*r && -y>.08*r && -y<depth*.92 && depth<40*r))return null;
    // Plane center in view space, world up and world X. Express distances
    // in footprint radii so centimeter and meter assets look alike.
    const plane=[(e[0]*x+e[1]*y+e[2]*z)/r,(e[4]*x+e[5]*y+e[6]*z)/r,-depth/r,
      camera.near/(1-camera.near/camera.far)/r,e[1],e[5],e[9],h/r,e[0],e[4],e[8],rx/r,
      clear[0],clear[1],clear[2],1];
    // An arrangement adds four lifts, then two vec4 rows per assembly.
    // Store offsets and inverse extents in the same units as the plane.
    const rows=count>1?new Float32Array(20+8*count):new Float32Array(plane);
    if(count>1){
      rows.set(plane);
      let i=0;
      for(const part of assemblies.values()){
        const ox=(part.l-x0+part.r-x1)*.5/r,oz=(part.n-z0+part.f-z1)*.5/r;
        const sx=2*r/(part.r-part.l),sz=2*r/(part.f-part.n);
        const lift=(part.d-y0)*Math.sqrt(sx*sz)/r;
        if(lift>1.25 || sx*sz>100)return null;
        for(let j=20;j<20+8*i;j+=8){
          if(Math.hypot(rows[j]-ox,rows[j+1]-oz)<.1)return null;
        }
        rows[16+i]=lift;
        const j=20+8*i;
        rows[j]=ox;rows[j+1]=oz;rows[j+2]=sx;rows[j+3]=sz;
        rows[j+7]=(part.u-part.d)/r;
        i++;
        // The resolved color has no material ID. Allow polished receivers
        // only when the entire assembly has one known, uniform metal finish.
        const m=part.material;
        if(m?.isMeshStandardMaterial && m.metalness>.6 && m.roughness<.38 &&
           !m.map && !m.metalnessMap && !m.roughnessMap && !m.normalMap && !m.vertexColors &&
           !m.emissiveMap && m.emissive && !m.emissive.r && !m.emissive.g && !m.emissive.b && !m.clearcoat){
          const gloss=Math.min(.94,3*(.38-m.roughness))*Math.min(1,m.metalness)/
            Math.max(1,m.color.r,m.color.g,m.color.b);
          rows[j+4]=gloss*m.color.r;rows[j+5]=gloss*m.color.g;rows[j+6]=gloss*m.color.b;
        }
      }
    }
    if(!rows.every(Number.isFinite))return null;
    const shadow=castKey?project(draws,(x0+x1)*.5,y0,(z0+z1)*.5,rx,rz,h,r,castKey):null;
    return {plane:rows,shadow};
  };
}

// Finite light sources for the ordinary forward path. Use accepted geometry
// bytes, not constructor parameters (which miss translate/scale and edits).
// The cache owns no scene state. Recompute the world pose and power per view.
export function createFixtureCapture(){
  const bounds=new WeakMap();
  function capture(object,m,g){
    if(!m?.visible || !m.emissive || !(m.isMeshStandardMaterial || m.isMeshPhongMaterial || m.isMeshLambertMaterial) ||
       !(m.emissiveIntensity>0) || Math.max(m.emissive.r,m.emissive.g,m.emissive.b)*m.emissiveIntensity<=1 ||
       m.emissiveMap || m.transparent || m.transmission || m.alphaTest || m.wireframe || !m.colorWrite ||
       m.displacementMap || m.clippingPlanes?.length || object.isInstancedMesh || object.isSkinnedMesh ||
       object.morphTargetInfluences?.length || g.isInstancedBufferGeometry)return null;
    const attr=g.attributes.position;
    if(!attr || attr.itemSize!==3 || attr.isInterleavedBufferAttribute || !(attr.array instanceof Float32Array) ||
       attr.count<4 || attr.count>16384 || g.drawRange.start!==0 || g.drawRange.count<(g.index?.count??attr.count))return null;
    let b=bounds.get(attr);
    if(!b || b.version!==attr.version || b.count!==attr.count){
      const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
      for(let i=0;i<attr.count*3;i+=3)for(let k=0;k<3;k++){
        lo[k]=Math.min(lo[k],attr.array[i+k]);
        hi[k]=Math.max(hi[k],attr.array[i+k]);
      }
      b={version:attr.version,count:attr.count,center:lo.map((x,i)=>(x+hi[i])/2),half:sub(hi,lo).map(x=>x/2)};
      bounds.set(attr,b);
    }
    const e=object.matrixWorld.elements;
    const center=[0,1,2].map(i=>e[12+i]+b.center[0]*e[i]+b.center[1]*e[4+i]+b.center[2]*e[8+i]);
    const axes=[0,4,8].map(i=>[e[i],e[i+1],e[i+2]]);
    const half=b.half.map((v,i)=>v*Math.hypot(...axes[i]));
    const [long,mid,short]=[0,1,2].sort((i,j)=>half[j]-half[i]);
    if(!(half[short]>1e-6) || half[long]>1e6)return null;
    const basis=axes.map(v=>unit(v));
    if(basis.some((v,i)=>Math.abs(dot(v,basis[(i+1)%3]))>0.001))return null;
    // Signed span distinguishes a line segment, a circular tube and a bulb.
    let radius=half[short],span=0,axis=basis[long];
    if(g.type==='TorusGeometry'){
      if(g.parameters?.arc!==Math.PI*2 || half[long]>1.05*half[mid] || half[mid]<=2*radius)return null;
      span=radius-(half[long]+half[mid])*0.5;
      axis=basis[short];
    }else if(half[long]>3*half[mid] && half[mid]<3*radius){
      span=half[long];
      radius=Math.sqrt(half[mid]*radius);
    }else if(g.type!=='SphereGeometry' || half[long]>1.25*radius)return null;
    const rgb=color(m.emissive,m.emissiveIntensity);
    const peak=Math.max(...rgb);
    if(!Number.isFinite(peak) || rgb.some(x=>!(x>=0)))return null;
    // Fade through the HDR threshold and cap power without clipping the hue.
    const gain=Math.min(1,peak-1,64/peak);
    const area=radius*(radius+Math.abs(span)*(span<0?4:1.27));
    const reach=Math.sqrt(area*peak*gain*64);
    const words=[...center,radius,...rgb.map(x=>x*gain),reach,...axis,span,0,0,0,0];
    return words.every(x=>Number.isFinite(Math.fround(x)))?words:null;
  }
  return capture;
}

// Retain at most four fixtures, in descending flux order. Authored lights
// always keep their slots, including a PointLight inside its own visible bulb.
export function selectFixtures(candidates,lights,capacity){
  const selected=[];
  const limit=Math.min(4,capacity-lights.length);
  if(limit<=0)return selected;
  for(const f of candidates){
    if(lights.some(l=>l.position && Math.hypot(l.position[0]-f[0],l.position[1]-f[1],l.position[2]-f[2])<=1.5*f[3]))continue;
    let at=0;
    while(at<selected.length && selected[at][7]>=f[7])at++;
    if(at<limit){
      selected.splice(at,0,f);
      if(selected.length>limit)selected.pop();
    }
  }
  return selected;
}

function waterMaterial(o,m=o.material){
  if(!m.isMeshStandardMaterial || !(m.transmission>0 || (m.transparent && m.opacity>0 && m.opacity<1)))return false;
  return o.isWater===true || /(?:^|[ _.-])(?:water|ocean|lake|pond|poolwater)(?:$|[ _.-])/i.test(o.name+' '+m.name)
    || (m.transmission>0 && Math.abs(m.ior-1.333)<0.006);
}

// Validating a subdivided plane can visit hundreds of thousands of
// triangles. Share its verified corners across selection, capture and
// lighting until the source replaces or publishes the geometry.
function panelRects(g,shapes){
  const a=g?.attributes?.position,ix=g?.index,n=ix?.count??a?.count;
  if(!a || (n!==6 && g.type!=='PlaneGeometry' && !(n===36 && g.type==='BoxGeometry')))return null;
  if(!shapes)return rects(g);
  const row=shapes.get(g),start=g.drawRange?.start,count=g.drawRange?.count;
  const nx=g.parameters?.widthSegments,ny=g.parameters?.heightSegments;
  const groups=g.type==='BoxGeometry'?g.groups:null;
  if(groups?.length>6)return null;
  if(row && row.a===a && row.av===a.version && row.ix===ix && row.iv===ix?.version &&
     row.n===n && row.vertices===a.count && row.type===g.type && row.start===start && row.count===count &&
     row.nx===nx && row.ny===ny && (!groups || groups.length===row.groups?.length &&
       groups.every((group,i)=>group.start===row.groups[i].start && group.count===row.groups[i].count)))return row.points;
  const points=rects(g);
  shapes.set(g,{a,av:a.version,ix,iv:ix?.version,n,vertices:a.count,type:g.type,start,count,nx,ny,points,
    groups:groups?.map(({start,count})=>({start,count}))});
  return points;
}

export function isRoomPanel(obj,shapes){
  return standardMesh(obj) && Boolean(panelRects(obj.geometry,shapes));
}

function polishedPlane(m){
  return m.isMeshStandardMaterial && m.roughness<0.4 && !m.transparent && !m.transmission &&
    m.colorWrite!==false && !m.alphaMap;
}

function areaSource(m){
  return m.emissive && !m.isMeshBasicMaterial && m.colorWrite!==false &&
    !m.transparent && !m.transmission && Math.max(m.emissive.r,m.emissive.g,m.emissive.b)>0;
}

// Basic cards already supply radiance on a ray hit. Integrate bright,
// opaque ones as rectangles. Leave ordinary displays and surfaces whose
// output depends on other material inputs on their existing path.
function basicPower(m,record){
  if(!m.isMeshBasicMaterial || m.colorWrite===false || m.transparent || m.alphaHash ||
     m.vertexColors || m.alphaMap || m.aoMap || m.lightMap || m.envMap)return 0;
  const {r,g,b}=m.color;
  const gain=Math.max(r,g,b);
  if(!record)return !m.map && gain>1?gain:0;
  if(!record.hdr && gain<=1)return 0;
  // A floating point image or a bright tint can still yield an ordinary
  // SDR display. Inspect the published texels once, independently of tint.
  if(!record.peak){
    const {pixels}=record,srgb=record.mode%18>=9;
    if(record.constant===undefined)record.constant=constantEmission(pixels,srgb);
    const peak=record.peak=record.constant??[0,0,0];
    if(!record.constant && record.hdr){
      for(let i=0;i<16384;i++){
        const bits=pixels[i],scale=2**((bits>>>27)-24);
        for(let c=0;c<3;c++)peak[c]=Math.max(peak[c],((bits>>>(9*c))&511)*scale);
      }
    }else if(!record.constant){
      for(let i=0;i<65536;i+=4)for(let c=0;c<3;c++)peak[c]=Math.max(peak[c],pixels[i+c]);
      for(let c=0;c<3;c++)peak[c]=(srgb?linearByte[peak[c]]:peak[c])/255;
    }
  }
  const power=Math.max(r*record.peak[0],g*record.peak[1],b*record.peak[2]);
  return power>1?power:0;
}

// Leave room for three environment textures, the source shadow, the mirror,
// prop depth and the volume. With both pool textures and both filters,
// even the sixth Phong or Toon map would exceed a 16-texture limit.
const litMaps=['map','normalMap','emissiveMap','aoMap','alphaMap'];
const classicMaps=[...litMaps,'specularMap','gradientMap'];
const physicalMaps=[...litMaps,'roughnessMap','metalnessMap',
  'clearcoatMap','clearcoatNormalMap','clearcoatRoughnessMap','specularIntensityMap','specularColorMap'];
export function roomCandidate(root,background=root.background,limits,acceptedSky,options) {
  return captureRoomLayout(root,background,options)(limits,acceptedSky);
}

// WebGL can queue several different rooms before a device exists. Capture
// geometry and material decisions now and apply the real binding limits later.
export function captureRoomLayout(root,background=root.background,{shapes,skies,visit}={}) {
  let polished=false, singlePlane=false, rigid=false;
  let slotsUsed=7,lastMaterial;
  function countSlots(m){
    if(!m || m===lastMaterial)return;
    lastMaterial=m;
    const physical=m.isMeshStandardMaterial;
    if(!physical && !m.isMeshPhongMaterial && !m.isMeshToonMaterial && !m.isMeshLambertMaterial)return;
    let slots=7;
    for(const key of physical?physicalMaps:classicMaps)if(m[key])slots++;
    slotsUsed=Math.max(slotsUsed,slots);
  }
  let count=0, glossy=false, faces=0, ordinary=0, glazing=false, water=false, sun=false, props=false;
  let planes=0, shell=false, steady=false,emitters=0,fill=false,panes=0;
  let maps;
  root.traverseVisible?.(obj=>{
    visit?.(obj);
    if(obj.isDirectionalLight)sun=true;
    if(obj.isAmbientLight || obj.isHemisphereLight)steady=fill=true;
    if(Array.isArray(obj.material))obj.material.forEach(countSlots);
    else countSlots(obj.material);
    if(!standardMesh(obj))return;
    const charts=panelRects(obj.geometry,shapes)?.length;
    if(!charts){
      if(!obj.material.transparent && !obj.material.transmission){
        props=true;
        const g=obj.geometry, size=g.index?.count??g.attributes.position?.count;
        if(!g.isInstancedBufferGeometry && obj.material.colorWrite!==false &&
           size>0 && size<=PROP_VERTICES && g.drawRange?.count!==0)rigid=true;
        if(!obj.geometry.isInstancedBufferGeometry && obj.material.metalness>0 && obj.material.roughness<0.4)polished=true;
      }
      return;
    }
    count++;
    faces+=charts;
    const emission=obj.material.emissive;
    if(obj.material.isMeshBasicMaterial || (emission && Math.max(emission.r,emission.g,emission.b)>0))steady=true;
    if(charts===1)planes++;
    else if(obj.material.side===1)shell=true;
    if(count===1 && charts===1 && polishedPlane(obj.material))singlePlane=true;
    for(const tex of [obj.material.map,obj.material.emissiveMap]){
      if(tex && !tex.isRenderTargetTexture && obj.geometry.attributes[tex.channel?'uv'+tex.channel:'uv'])(maps??=new Set()).add(tex);
    }
    if(!areaSource(obj.material))ordinary+=charts;
    else emitters++;
    if(obj.material.transmission>0 || (obj.material.transparent && obj.material.opacity>0 && obj.material.opacity<1)){
      glazing=true;panes+=charts;
    }
    if(charts===1 && !obj.material.transparent && obj.material.roughness<0.4)glossy=true;
    if(charts===1 && waterMaterial(obj))water=true;
  });
  const mapCount=Math.min(maps?.size??0,2*(faces>LIMIT?LIT_LIMIT:LIMIT));
  const image=panoramaSource(background);
  const width=image?(skies && publishedSky(skies,background))?.width??skyResolution(image):0;
  // A dense field of boxes alone isn't evidence of a room. For an actual
  // enclosure keep the same bounded atlas even as more objects arrive.
  const architecture=water || planes>=2 || shell;
  return (limits,acceptedSky)=>{
    const sky=acceptedSky===undefined?width:acceptedSky?.width??0;
    const textures=limits?.maxSampledTexturesPerShaderStage??16;
    const fits=textures>=Math.max(16,slotsUsed) && (limits?.maxTextureDimension3D??128)>=128 &&
      (limits?.maxStorageBufferBindingSize??volumeBytes)>=volumeBytes && (limits?.maxBufferSize??volumeBytes)>=volumeBytes;
    // A showroom floor is a reflector, not an enclosure. Keep the source
    // environment and forward lighting, including on the receiver itself.
    if(count===1 && singlePlane && rigid && fits && !water)
      return {singlePlane:true,glossy:true,...(sky?{panorama:true}:{}),...(acceptedSky?.width===SKY_DETAIL?{detailedSky:true}:{})};
    // The seven reserved slots already include a mirror, depth and volume.
    const extra=fits && limits?.maxSamplersPerShaderStage>=16?textures-slotsUsed-(water?2:0):0;
    const filteredContacts=extra>=1 && rigid && (water || sun);
    return count>=2 && (architecture || (ordinary<=LIMIT && faces<=LIT_LIMIT)) ? {glossy:glossy||water,
      ...(extra>Number(filteredContacts) && props && limits?.maxStorageTexturesPerShaderStage>=1?{filteredProbes:true}:{}),
      ...(!water && fits && ((sun && (steady || sky)) || emitters>1 || (emitters && (fill || sky)))?{mixedDaylight:true}:{}),
      ...(filteredContacts?{filteredContacts:true}:{}),
      ...(fits && (water?rigid && slotsUsed+2<=textures:polished)?{volume:true}:{}),
      ...(sky && !water?{panorama:true}:{}),
      ...(mapCount>4?{mapCount}:{}),
      ...(sky===SKY_DETAIL?{detailedSky:true}:{}),
      ...(faces>LIMIT?{large:true}:{}),...(glazing?{glazing}: {}),...(panes>1 && sun?{layered:true}:{}),
      ...(water?{water}:{}),...(sun&&props?{propShadows:true}:{})} : null;
  };
}


// Opaque panel test shared by point-to-lamp segments and sky directions.
// Keep the point relative to the tested rectangle throughout.
function panelBlocked(words,count,at,point,ray,near,far) {
  for(let j=32;j<32+count*32;j+=32){
    if(j===at || words[j+19])continue;
    const a=words[j+12],b=words[j+13],c=words[j+14];
    const denom=ray[0]*a+ray[1]*b+ray[2]*c;
    if(Math.abs(denom)<1e-6)continue;
    let x=point[0]-words[j],y=point[1]-words[j+1],z=point[2]-words[j+2];
    const t=-(x*a+y*b+z*c)/denom;
    if(t<=near || t>=far)continue;
    x+=t*ray[0];y+=t*ray[1];z+=t*ray[2];
    if(Math.abs(x*words[j+4]+y*words[j+5]+z*words[j+6])<=words[j+7] &&
       Math.abs(x*words[j+8]+y*words[j+9]+z*words[j+10])<=words[j+11])return true;
  }
  return false;
}

// A face aimed at a bright patch can still be in deep shade. Estimate
// coverage once on relight. The traced path always checks real visibility.
function skyChances(words,count,exterior,caps,out){
  if(!(exterior[15]>0))return;
  // Two disjoint patches can have very different coverage on the same
  // face. Keep their joint proposal until they can be estimated separately.
  if(exterior[19]>0){out.fill(.25,0,count);return;}
  const ray=exterior.subarray(12,15),share=caps[0][5];
  const point=[0,0,0],offsets=[-.55,.55];
  for(let i=0;i<count;i++){
    const at=32+i*32;
    const cosine=Math.min(1,Math.abs(dot(ray,words.subarray(at+12,at+15))));
    let visible=0;
    for(const x of offsets)for(const y of offsets){
      const u=x*words[at+7],v=y*words[at+11];
      for(let j=0;j<3;j++)point[j]=words[at+j]+u*words[at+4+j]+v*words[at+8+j];
      if(!panelBlocked(words,count,at,point,ray,words[2],Infinity))visible+=.25;
    }
    // The second moment scales with visible area, so allocate by its
    // square root. Half a sample of prior support protects narrow slits.
    // Keep both proposals even at grazing angles or under a full roof.
    const strength=Math.max(.25*share,cosine*Math.sqrt((visible+.125)/1.125));
    out[i]=.125+Math.min(.5,2*share)*strength;
  }
}

// ShaderLib point shadows already own the six shadow views. Reduce the same
// scene panels to four diffuse emitters for this path's packed uniforms.
function pointPatches(words,count,light,out) {
  out.fill(0);
  if(!light || !count || !(light.intensity>0))return 0;
  const lamp=light.position, picks=[];
  for(let i=0;i<count;i++){
    const at=32+32*i;
    if(words[at+19])continue;
    const point=Array.from(words.subarray(at,at+3));
    const delta=sub(lamp,point);
    const n=words.subarray(at+12,at+15);
    const height=dot(n,delta);
    if(height<=words[2])continue;
    for(const k of [at+4,at+8]){
      const extent=words[k+3],axis=words.subarray(k,k+3);
      const offset=Math.min(extent,Math.max(-extent,dot(delta,axis)));
      for(let c=0;c<3;c++)point[c]+=axis[c]*offset;
    }
    const ray=sub(lamp,point),d=Math.hypot(...ray);
    if(light.range && d>=light.range)continue;
    const r2=Math.min(words[at+7]*words[at+11],d*d);
    const cutoff=light.range?(1-(d/light.range)**4)**2:1;
    const flux=light.intensity*height/d*cutoff/(Math.PI*Math.max(.01,d**light.decay));
    picks.push({at,point,n,ray,r2,flux,score:flux*r2});
  }
  picks.sort((a,b)=>b.score-a.score);
  let used=0;
  for(const {at,point,n,ray,r2,flux} of picks){
    if(panelBlocked(words,count,at,point,ray,.0001,.9999))continue;
    const rgb=light.color.map((v,k)=>v*words[at+16+k]*flux);
    if(!rgb.some(v=>v>0))continue;
    out.set([...point,r2,...n,0,...rgb,0],used*12);
    if(++used===4)break;
  }
  return used;
}

// r186 BoxGeometry lays out four corners per face. Each bit chooses the
// first or opposite endpoint along one local axis. Verify the uploaded shape
// and all six quads before treating an indexed draw as a solid blocker.
const BOX_CORNERS=[7,6,5,4,2,3,0,1,2,6,3,7,1,5,0,4,3,7,1,5,6,2,4,0];
const BOX_FACE=[0,2,1,2,3,1];
function boxShape(g,xyz){
  if(g?.vertexCount!==24 || g.indexCount!==36 || !g.readIndex || !g.copyPrimaryFloats?.(xyz))return false;
  for(let i=0;i<36;i++)if(g.readIndex(i)!==4*Math.floor(i/6)+BOX_FACE[i%6])return false;
  for(let i=0;i<24;i++)for(let j=0;j<3;j++)
    if(xyz[3*i+j]!==xyz[(BOX_CORNERS[i]&(4>>j)?0:18)+j])return false;
  return true;
}

function packBox(words,at,world,m,base,xyz){
  if(m[base+3]!==0 || m[base+7]!==0 || m[base+11]!==0 || m[base+15]!==1)return false;
  for(let i=0;i<3;i++){
    words[at+i]=world[12+i]+world[i]*m[base+12]+world[i+4]*m[base+13]+world[i+8]*m[base+14];
  }
  let radius2=0,minHalf=Infinity;
  for(let j=0;j<3;j++){
    const col=base+4*j, offset=at+4+4*j;
    for(let i=0;i<3;i++){
      const v=world[i]*m[col]+world[4+i]*m[col+1]+world[8+i]*m[col+2];
      words[offset+i]=v;
      words[at+i]+=v*(xyz[j]+xyz[18+j])*0.5;
    }
    const length=Math.hypot(words[offset],words[offset+1],words[offset+2]);
    const half=length*Math.abs(xyz[j]-xyz[18+j])*0.5;
    if(!(half>1e-6 && half<1e7))return false;
    for(let i=0;i<3;i++)words[offset+i]/=length;
    for(let axis=at+4;axis<offset;axis+=4){
      const cosine=words[axis]*words[offset]+words[axis+1]*words[offset+1]+words[axis+2]*words[offset+2];
      if(Math.abs(cosine)>1e-5)return false; // shear
    }
    words[offset+3]=half;
    radius2+=half*half;
    minHalf=Math.min(minHalf,half);
  }
  words[at+3]=(Math.sqrt(radius2)+minHalf)**2;
  return Number.isFinite(words[at]+words[at+1]+words[at+2]);
}

// Fit an ellipse to a shallow slice of an upright rigid mesh. Only
// referenced, published positions contribute. Keep the shape in local
// coordinates so translation, yaw and scale never require a new scan.
function lowerSupport(g) {
  const n=g.vertexCount;
  const xyz=new Float32Array(n*3), used=new Uint8Array(n);
  if(!g.copyPrimaryFloats(xyz))return null;
  for(let i=0;i<g.indexCount;i+=3){
    const a=g.readIndex(i),b=g.readIndex(i+1),c=g.readIndex(i+2);
    if(a>=n || b>=n || c>=n)return null;
    if(a!==b && b!==c && a!==c)used[a]=used[b]=used[c]=1;
  }
  let bottom=Infinity,top=-Infinity;
  for(let i=0;i<n;i++)if(used[i]){
    bottom=Math.min(bottom,xyz[3*i+1]);
    top=Math.max(top,xyz[3*i+1]);
  }
  if(!(top>bottom))return null;
  const cut=bottom+0.065*(top-bottom);
  let x0=Infinity,x1=-Infinity,z0=Infinity,z1=-Infinity,count=0;
  for(let i=0;i<n;i++)if(used[i] && xyz[3*i+1]<=cut){
    x0=Math.min(x0,xyz[3*i]);x1=Math.max(x1,xyz[3*i]);
    z0=Math.min(z0,xyz[3*i+2]);z1=Math.max(z1,xyz[3*i+2]);
    count++;
  }
  const x=(x0+x1)*0.5,z=(z0+z1)*0.5,rx=x1-x,rz=z1-z;
  if(count<8 || !(rx>0 && rz>0))return null;
  // Reject a hollow ring or separated feet surrounding an empty center.
  let center=false,base=false,cap=false,flat=true;
  for(let i=0;i<n;i++)if(used[i]){
    const y=xyz[3*i+1];
    const r2=((xyz[3*i]-x)/rx)**2+((xyz[3*i+2]-z)/rz)**2;
    if(y<=cut && r2<0.18)center=true;
    if(r2<1e-6 && y===bottom)base=true;
    if(r2<1e-6 && y===top)cap=true;
    if((y!==bottom && y!==top) || (r2>=1e-6 && Math.abs(r2-1)>0.05))flat=false;
  }
  return center?{x,z,bottom,rx,rz,height:top-bottom,flat:flat && base && cap}:null;
}

// Estimate overhead cover at a fixed set of points on the actual water
// chart. Count a point only once, including for overlapping roof panels.
// A small floating platform or a light fixture cannot shelter a pool.
function poolShelter(words,at,count) {
  const extent=Math.max(words[at+7],words[at+11]);
  let covered=0;
  for(let i=32;i<32+32*count;i+=32){
    const height=words[i+1]-words[at+1];
    if(Math.abs(words[i+13])<0.25 ||
       words[i+19]>0 || words[i+23]>=2)continue;
    const dx=words[at]-words[i], dz=words[at+2]-words[i+2];
    for(let v=-2;v<=2;v++)for(let u=-2;u<=2;u++){
      const bit=1<<((v+2)*5+u+2);
      if(covered&bit)continue;
      const a=u*0.4*words[at+7], b=v*0.4*words[at+11];
      const x=dx+a*words[at+4]+b*words[at+8], z=dz+a*words[at+6]+b*words[at+10];
      // Intersect the vertical ray with this facet of a pitched roof.
      const y=-(x*words[i+12]+z*words[i+14])/words[i+13];
      if(height+y<0.1*extent || height+y>2*extent)continue;
      if(Math.abs(x*words[i+4]+y*words[i+5]+z*words[i+6])<=words[i+7] &&
         Math.abs(x*words[i+8]+y*words[i+9]+z*words[i+10])<=words[i+11])covered|=bit;
    }
  }
  let hits=0;
  for(;covered;covered&=covered-1)hits++;
  const t=Math.max(0,(hits-10)/15);
  return t*t*(3-2*t);
}

// Publish one lighting copy per texture version. The history belongs to
// the renderer so a cold queue can capture it before a bridge exists.
function readRoomMap(maps,texture,webgl,input){
  const record=maps.get(texture);
  // A resident camera view carries only transforms. Read a first lighting
  // chart here at admission, before the source can be edited again.
  const tex=input?.publication.resident?texture:input?.view??texture;
  if(tex.source?.dataReady===false)return record;
  if(!record || (maps.version?.(texture)??record.version)!==tex.version){
    const {width,height}=tex.image??{};
    // r186 WebGLTextures.getTextureCacheKey selects fresh storage after
    // sampler or unpack changes. Unwritten rows then start at zero.
    const storage=webgl && texture.source?[texture.source,[tex.wrapS,tex.wrapT,tex.wrapR||0,tex.magFilter,tex.minFilter,
      tex.anisotropy,tex.internalFormat,tex.format,tex.type,tex.generateMipmaps,tex.premultiplyAlpha,
      tex.flipY,tex.unpackAlignment,tex.colorSpace].join()]:null;
    const previous=storage && (maps.shared?.(storage)??record);
    const same=previous?.storage && previous.width===width && previous.height===height &&
      storage[0]===previous.storage[0] && storage[1]===previous.storage[1];
    if(same && previous.sourceVersion!==undefined && previous.sourceVersion===tex.source.version)return previous;
    const ranged=webgl && tex.updateRanges?.length;
    const pixels=mapPixels(tex,same?previous.pixels:null,ranged,webgl && !input?.publication.ready);
    // Data textures retain source centers. The canvas path already
    // rasterized its image at the target resolution.
    const small=tex.image?.data && (width<128 || height<128)?Math.min(width,128)+128*(Math.min(height,128)-1):0;
    const hdr=pixels instanceof Uint32Array;
    // A grid inferred from the live array would reveal unpublished edits.
    const raw=!ranged && !tex.premultiplyAlpha && !(storage && tex.unpackAlignment===8 && width%2);
    return {version:tex.version,sourceVersion:tex.source?.version,width,height,pixels,small,hdr,storage,mode:mapMode(tex),grid:hdr?0:tileGrid(tex,pixels,raw),pending:0};
  }
  return record;
}

function roomMap(maps,tex,allowRanges){
  if(!tex?.matrix || tex.isRenderTargetTexture)return null;
  const record=readRoomMap(maps,tex,allowRanges);
  if(record && (record!==maps.get(tex) || record.storage && maps.version && maps.version(tex)!==tex.version))maps.set(tex,record);
  return record?.pixels?record:null;
}

// RGB9E5 stores no alpha. Opaque basic panels emit the map color directly.
const roomColorMap=(tex,m)=>tex && (tex.type===1009 ||
  m.isMeshBasicMaterial && !m.transparent && (tex.type===1015 || tex.type===1016));

// A visible light can be loaded before the rest of a room. Remember its
// camera publication before a later CPU edit or WebGL range consumption.
export function rememberPanelEmission(maps,shapes,webgl,object,m){
  const tex=m.isMeshBasicMaterial?m.map:m.emissiveMap;
  if(tex?.version>0 && (maps.version?.(tex)??maps.get(tex)?.version)!==tex.version && !tex.isVideoTexture &&
     !tex.isCubeTexture && !tex.isCompressedTexture && object && standardMesh(object,m) &&
     panelRects(object.geometry,shapes))roomMap(maps,tex,webgl);
}

// Queued materials preserve public texture identity. Keep only the bounded
// light transport inputs here, without consuming camera upload ranges.
// Stage new records until the entire frame fits, including its sky.
export function captureRoomMasks(frame,nodeFrame,maps,webgl,room,remaining,dataMaps,shapes){
  const instances=frame.instanceFrame;
  let masks,lighting;
  for(const [object,source] of frame.objects){
    const view=instances?.objects.get(object);
    if(instances && !view)continue;
    const selected=view?instances.roomOnly?.get(view)??frame.objects.get(view):source;
    const m=frame.materials.get(selected);
    if(!m)continue;
    const base=Object.getOwnPropertyDescriptor(m,'map')?.value;
    const mask=Object.getOwnPropertyDescriptor(m,'emissiveMap')?.value;
    if(!(base || mask) || !standardMesh(object,m) ||
        nodeFrame?.fixedGeometries?.get(object)===null && !nodeFrame.roomPanels?.has(object) ||
        !panelRects(object.geometry,shapes))continue;
    if(lighting===undefined){
      const profile=room();
      lighting=!!profile && !profile.singlePlane;
      if(!lighting && !dataMaps)return;
    }
    const emits=m.emissiveIntensity && (m.emissive?.r || m.emissive?.g || m.emissive?.b);
    for(const tex of [(emits || dataMaps?.has(mask)) && mask,roomColorMap(base,m) && base]){
      if(!tex?.isTexture || !tex.matrix || tex.isRenderTargetTexture ||
         tex.isVideoTexture || tex.isCompressedTexture || tex.isCubeTexture)continue;
      if(!lighting && (!dataMaps.has(tex) || tex!==mask && !m.isMeshBasicMaterial))continue;
      // A prop sharing the texture still needs its own mirror geometry.
      if(instances?.roomOnly?.has(view))(frame.roomMaskPanels??=new Set()).add(view);
      if(masks?.has(tex))continue;
      const record=tex.version>0?readRoomMap(maps,tex,webgl,dataMaps?.get(tex)):null;
      if(record?.pixels && !record.pending && (remaining-=record.pixels.byteLength)<0)return false;
      (masks??=new Map()).set(tex,{record,id:tex.id,type:tex.type,channel:tex.channel,wrapS:tex.wrapS,wrapT:tex.wrapT,magFilter:tex.magFilter,
        repeat:{x:tex.repeat.x,y:tex.repeat.y},matrix:{elements:mapTransform(tex).slice()}});
      if(masks.size===2*LIT_LIMIT)return {masks,remaining};
    }
  }
  if(masks)return {masks,remaining};
}

// One resident buffer per participating scene. A settled, camera-only frame
// neither dispatches the baker nor uploads the lightmaps.
export function createSurfaceLight(device,{glossy=false,glazing=false,layered=false,water=false,panorama=false,propShadows=false,
  volume=false,large=false,detailedSky=false,mapCount=4,singlePlane=false,filteredContacts=false,mixedDaylight=false,filteredProbes=false}={},maps=new WeakMap(),skies=new WeakMap(),shapes=new WeakMap()) {
  glossy ||= water || singlePlane;
  glazing ||= water;
  // Use the larger layout only for rooms with many faces. Shader
  // strides, CPU uploads and the view passes all share one capacity.
  const capacity=singlePlane?1:large?LIT_LIMIT:LIMIT;
  // Share repeated maps across faces. Keep the original four slots for
  // small rooms. A face can have independent color and emission maps.
  const mapCapacity=Math.min(singlePlane?1:2*capacity,Math.max(4,Math.floor(mapCount)));
  const probes=singlePlane?1:PROBES, texels=singlePlane?256:MAX_TEXELS;
  const WORDS=8*4+capacity*32, cells=texels+probes;
  const baseBytes=WORDS*4+cells*48+probes*16;
  const IMAGE_OFFSET=baseBytes+(VIEW_WORDS+32*20)*4;
  const wetCells=water?2*texels:1;
  // DiffusePair has two 16-byte rows per face, including vec3 alignment.
  const solarOffset=IMAGE_OFFSET+mapCapacity*MAP_BYTES+PATCHES*48+probes*12*16+cells*48+wetCells*16+capacity*32;
  const chartHeader=36;
  const chanceStart=chartHeader+4*capacity,ownerStart=chanceStart+Math.max(4,capacity);
  const emissionStart=ownerStart+texels/64;
  const chartData=new Float32Array(emissionStart+capacity*EMISSION_WORDS);
  const sizes=new Uint32Array(chartData.buffer,4*chartHeader,4*capacity);
  const chances=chartData.subarray(chanceStart,ownerStart);
  const owners=new Uint32Array(chartData.buffer,4*ownerStart);
  const hasSupport=(water || propShadows) && !singlePlane;
  filteredContacts=hasSupport && filteredContacts;
  const supportWords=hasSupport && !filteredContacts?CONTACT*CONTACT/2:4;
  const skyWidth=detailedSky?SKY_DETAIL:SKY_BASE;
  const skyWords=water || panorama?skySize(skyWidth):4;
  const hdrPreview=skyWords>4 && (device.limits?.maxComputeWorkgroupStorageSize??16384)>=HDR_PREVIEW_BYTES;
  const optics=new Float32Array(4+6*WAKES), uploaded=optics.slice();
  const rimWater=new Float32Array(water?8*(RIM_BINS+1):4);
  const boxes=new Float32Array(4+16*BOX_LIMIT), lastBoxes=boxes.slice();
  const exterior=new Float32Array(36),hemisphere=new Float32Array(12);
  // The optional sun field shares one binding with the charts, contacts and
  // sky. Decide before generating WGSL or sizing a second filtered probe field.
  let tailBytes=chartData.byteLength+4*supportWords+optics.byteLength+rimWater.byteLength+
    boxes.byteLength+exterior.byteLength+4*skyWords+(glazing?SUN_BYTES:16);
  const limit=Math.min(device.limits?.maxStorageBufferBindingSize??Infinity,device.limits?.maxBufferSize??Infinity);
  const pairedColumns=glazing && layered && solarOffset+96+tailBytes+SUN_BYTES<=limit;
  if(pairedColumns)tailBytes+=SUN_BYTES;
  mixedDaylight &&= !singlePlane && !water && solarOffset+cells*64+probes*6*32+tailBytes<=limit;
  const solarCells=mixedDaylight?cells:1,solarAxes=mixedDaylight?probes*6:1;
  const chartOffset=solarOffset+solarCells*64+solarAxes*32;
  const supportOffset=hasSupport?chartOffset+chartData.byteLength:0;
  const BYTES=chartOffset+chartData.byteLength+4*supportWords;
  const rimOffset=BYTES+optics.byteLength;
  const boxOffset=rimOffset+rimWater.byteLength;
  const skyOffset=boxOffset+boxes.byteLength;
  const bufferBytes=chartOffset+tailBytes;
  let activeTexels=0, directTexels=0, batch=RAYS,framePressure=false;
  // Project the actual panes onto the same basis as sun_main. Pad for
  // texel-centre quantization and float rounding. Ambiguous frames use
  // the full interval, including skew and large world offsets.
  function sunRect(){
    const w=next.subarray(4,7),span=7*next[31];
    const center=next.slice(28,31).map(x=>x+2*next[31]);
    const full=[0,0,1,1];
    if(!next[11] || Math.abs(Math.abs(w[1])-0.95)<1e-6 ||
       center.some(x=>Math.abs(x)>span*1024))return full;
    const u=unit(cross(w,Math.abs(w[1])>0.95?[1,0,0]:[0,1,0]));
    const axes=[u,cross(w,u)],rect=[1,1,0,0];
    for(let i=32;i<32+count*32;i+=32){
      if(next[i+19]<=0 || next[i+15]<0)continue;
      const a=next.subarray(i+4,i+7),b=next.subarray(i+8,i+11);
      if(Math.abs(dot(a,b))>1e-5)return full;
      const delta=sub(next.subarray(i,i+3),center);
      for(let k=0;k<2;k++){
        const axis=axes[k],t=0.5+dot(axis,delta)/span;
        const r=(Math.abs(dot(axis,a))*next[i+7]+Math.abs(dot(axis,b))*next[i+11])/span+2/SUN_GRID;
        rect[k]=Math.min(rect[k],t-r);
        rect[k+2]=Math.max(rect[k+2],t+r);
      }
    }
    return rect;
  }
  // With a black exterior and only analytical sources, a single diffuse
  // rectangle cannot see its own return. Every other hit absorbs the ray.
  // Its direct field remains live. Other charts and probes can still see it.
  function directOnly(){
    let face=-1;
    for(let i=0;i<count;i++){
      const at=32+32*i;
      if(!(next[at+16] || next[at+17] || next[at+18]))continue;
      if(face>=0)return 0;
      face=i;
      // Keep the ordinary path if f32 placement can lose the normal
      // bias and let rays start behind their own plane.
      if(Math.max(Math.abs(next[at]),Math.abs(next[at+1]),Math.abs(next[at+2]))*1e-6>next[2])return 0;
    }
    if(face<0)return activeTexels;
    chartData[23]=sizes[4*face+2];
    return sizes[4*face]*sizes[4*face+1];
  }
  // Allocate by projected surface area in world space. Round each dimension
  // to eight so groups never straddle receivers. The grid fits the real
  // enclosure independently of the cubic sunlight projection.
  function layoutCharts(lo,hi){
    activeTexels=0;
    if(!count || singlePlane)return;
    const span=next[31]*4;
    let density=192/Math.max(span,1e-6);
    do{
      activeTexels=0;
      for(let i=0;i<count;i++){
        const at=32+32*i;
        const rate=next[at+19]>0 || next[at+23]>=2?density*0.35:density;
        const w=8*Math.max(1,Math.round(next[at+7]*rate/4));
        const h=8*Math.max(1,Math.round(next[at+11]*rate/4));
        sizes[4*i]=w;
        sizes[4*i+1]=h;
        sizes[4*i+2]=activeTexels;
        activeTexels+=w*h;
      }
      density*=Math.min(0.96,Math.sqrt(texels/activeTexels));
    }while(activeTexels>texels);
    for(let i=0;i<count;i++){
      const start=sizes[4*i+2];
      owners.fill(i,start/64,(start+sizes[4*i]*sizes[4*i+1])/64);
    }
    for(let i=0;i<3;i++){
      const length=Math.max(hi[i]-lo[i],span*0.08,1e-6);
      chartData[i]=(hi[i]+lo[i]-length)*0.5;
      const cells=[NX,NY,NZ][i],step=length/cells;
      chartData[4+i]=step;
      // Pull the outer probes into narrow recesses behind inset panels.
      // Bound the distortion so a trim strip cannot collapse the grid.
      let near=1.125,far=1.125;
      for(let j=32;j<32+count*32;j+=32){
        if(Math.abs(next[j+12+i])<0.999 || next[j+19]>0 || next[j+23]>=2)continue;
        const d=(next[j+i]-chartData[i])/step;
        if(d>0.125)near=Math.min(near,Math.max(0.625,d*0.84));
        if(cells-d>0.125)far=Math.min(far,Math.max(0.625,(cells-d)*0.84));
      }
      chartData[16+i]=near;
      chartData[20+i]=cells-far;
    }
    chartData.set(sunRect(),12);
    chartData[3]=activeTexels;
    // Limit the work of each batch in dense rooms without changing the
    // final sample count or the sequence of ray seeds.
    batch=activeTexels*count>1400000?2:RAYS;
    chartData[9]=batch;
    // Prefer the walking surface over a large submerged bottom.
    let area=0;
    chartData[8]=lo[1];
    for(let i=32;i<32+count*32;i+=32){
      if(next[i+13]<0.999 || next[i+19] || next[i+23]>=2 ||
         (optics[0] && next[i+1]<next[33+32*(optics[0]-1)]-next[2]))continue;
      const size=next[i+7]*next[i+11];
      if(size>area){area=size;chartData[8]=next[i+1];}
    }
  }
  const layoutCode=`const ROOM_PANELS=${capacity}u; const ROOM_CELLS=${cells}u; const ROOM_SKY_WORDS=${skyWords}u;
const ROOM_IMAGE_WORDS=${mapCapacity*MAP_WORDS}u;
const ROOM_WET_CELLS=${wetCells}u;
const ROOM_MIXED=${mixedDaylight};
const ROOM_SUN_BASE=${pairedColumns?SUN_GRID*SUN_GRID:0}u;
const ROOM_SOLAR_CELLS=${solarCells}u; const ROOM_SOLAR_AXES=${solarAxes}u;
const ROOM_RIM=${water?4*(RIM_BINS+1):2}u;
const ROOM_SUPPORT_WORDS=${supportWords}u;
const ROOM_BLOCKS=${texels/64}u; const ROOM_PROBES=${probes}u; const ROOM_LOBES=${6*probes}u;
const SKY_WIDTH=${skyWidth}i; const SKY_ROUGH=${SKY_ROUGH}i;\n`;
  filteredProbes &&= !singlePlane;
  const probeFields=mixedDaylight?2:1;
  const probeBytes=filteredProbes?probes*6*8*probeFields:0;
  let probeView;
  const profile={glossy,glazing,water,propShadows,volume,singlePlane,supportOffset,filteredContacts,filteredProbes};
  const mirror=glossy||volume||propShadows?createPropViews(device,layoutCode,baseBytes,profile):null;
  let rimDirty=false;
  const positions=new Float32Array(72), matrices=[];
  let boxUploads=0, waterLevel=null, waterDrawn=false;
  const supports=new WeakMap();
  const footprints=new Float32Array(BOX_LIMIT*16);
  let supportCount=0, supportScans=0, remaining=0;
  function support(cmd,o,g,m){
    // Zero is a valid resident revision.
    const version=g?.primaryRevision;
    if(version==null || !g.readIndex || !g.copyPrimaryFloats || cmd.first!==0 ||
      cmd.count!==g.indexCount || cmd.count%3 || g.vertexCount<16 || g.vertexCount>16384 ||
      cmd.count>98304 || !o || !isRoomProp(o) || o.material.colorWrite===false ||
      o.material.aoMap || o.material.lightMap || cmd.record?.blended || cmd.record?.alphaTest ||
      m[1]!==0 || m[9]!==0 || m[4]!==0 || m[6]!==0 || !(m[5]>0))return;
    const key=g.vertexBuffers[0];
    let row=supports.get(key);
    if(!row || row.version!==version || row.index!==g.indexBuffer || row.iv!==g.indexRevision ||
       row.count!==g.indexCount || row.vertices!==g.vertexCount){
      const cost=Math.max(cmd.count,g.vertexCount);
      if(cost>remaining)return;
      remaining-=cost;
      supportScans++;
      row={version,index:g.indexBuffer,iv:g.indexRevision,
        count:g.indexCount,vertices:g.vertexCount,shape:lowerSupport(g)};
      supports.set(key,row);
    }
    const s=row.shape;
    if(!s)return;
    const sx=Math.hypot(m[0],m[2]),sz=Math.hypot(m[8],m[10]);
    let rx=s.rx*sx,rz=s.rz*sz;
    const x=m[12]+m[0]*s.x+m[8]*s.z,z=m[14]+m[2]*s.x+m[10]*s.z;
    let y=m[13]+m[5]*s.bottom,top=y+s.height*m[5];
    const bias=previous[2];
    if(!(Math.min(0.65*rx,0.65*rz,top-y)>bias*4 && Math.min(rx,rz)*6>=Math.max(rx,rz)) ||
      Math.abs(m[0]*m[8]+m[2]*m[10])>1e-5*sx*sz)return;
    // Contiguous, concentric disks form a single support. Only the outer
    // ends can receive a prop. Keep separate slots across an actual gap.
    const disk=s.flat && Math.abs(rx-rz)<0.001*rx;
    if(disk)for(let j=(supportCount-1)*16;j>=0;j-=16){
      const radius=footprints[j+12];
      if(!(radius>0) || Math.abs(radius-rx)>0.05*Math.min(radius,rx) ||
         Math.abs(footprints[j]-x)>bias || Math.abs(footprints[j+2]-z)>bias)continue;
      const bottom=footprints[j+1],end=bottom+footprints[j+11];
      if(bottom>top+bias || y>end+bias)continue;
      y=Math.min(y,bottom);
      top=Math.max(top,end);
      rx=rz=Math.min(rx,rz,radius);
      footprints.copyWithin(j,j+16,supportCount*16);
      supportCount--;
    }
    const h=top-y,r=Math.min(rx,rz),reach=Math.min(0.65*r,h);
    // Break equal scores by the uploaded world position. Camera sorting
    // must not shuffle columns in and out of the last available slot.
    const score=Math.fround(reach*(rx+rz));
    const px=Math.fround(x),py=Math.fround(y),pz=Math.fround(z);
    let i=0;
    for(;i<supportCount;i++){
      const j=i*16;
      const order=footprints[j+15]-score || px-footprints[j] || pz-footprints[j+2] || py-footprints[j+1];
      if(order<0)break;
    }
    if(i===BOX_LIMIT)return;
    supportCount=Math.min(BOX_LIMIT,supportCount+1);
    const at=16*i;
    footprints.copyWithin(at+16,at,(supportCount-1)*16);
    const u=1/(sx*(rx+reach)),v=1/(sz*(rz+reach));
    footprints[at]=px;
    footprints[at+1]=py;
    footprints[at+2]=pz;
    footprints[at+3]=-reach;
    footprints[at+4]=m[0]*u;footprints[at+6]=m[2]*u;
    footprints[at+7]=s.flat?(r/(r+reach))**2:0;
    footprints[at+8]=m[8]*v;footprints[at+10]=m[10]*v;
    footprints[at+11]=s.flat?h:0;
    footprints[at+12]=disk?rx:0;
    footprints[at+15]=score;
  }
  function collect(cmd,o,g,world,rgba,instances){
    if(!instances){
      if(ids.has(o)){
        if(waterLevel!=null && ids.get(o)+1===optics[0] && cmd.count)waterDrawn=true;
        return;
      }
      if(singlePlane && o?.material?.colorWrite===false)return;
      if(!water && !singlePlane && previous[3]>0)support(cmd,o,g,world);
      if(!mirror)return;
      let under=waterLevel!=null;
      const s=under && o?.geometry?.boundingSphere;
      if(s && world){
        const c=s.center;
        const y=world[1]*c.x+world[5]*c.y+world[9]*c.z+world[13];
        under=!(y-s.radius*Math.hypot(world[1],world[5],world[9])>=waterLevel);
      }
      const accepted=mirror.collect(cmd,o,g,world,rgba,under);
      // Never hide a draw for which the capture has no matching surface.
      if(under && cmd.count){
        if(!accepted || o.material.map || o.material.vertexColors)boxes[1]=1;
        else boxes[2]++;
      }
      return;
    }
    if(waterLevel!=null && cmd.instanceCount>0)boxes[1]=1;
    const n=cmd.instanceCount, m=o?.material;
    if(!hasEmission || !(n>0 && n+boxes[0]<=BOX_LIMIT) || cmd.count!==36 || cmd.first!==0 ||
       !m || Array.isArray(m) || m.transparent || m.transmission || m.wireframe || m.alphaTest || m.displacementMap ||
       m.colorWrite===false || m.clippingPlanes?.length || cmd.record?.blended || cmd.record?.alphaTest ||
       !boxShape(g,positions))return;
    const poses=matrices[n]??=new Float32Array(16*n);
    if(!instances.copyPrimaryFloats?.(poses))return;
    for(let i=0;i<n;i++)if(packBox(boxes,4+16*boxes[0],world,poses,i*16,positions))boxes[0]++;
  }
  const contacts=new Map();
  let wakeCount=0, waterSource=null, stepId=0;
  // Record only contacts close enough to throw water over the coping.
  // A weak splash cannot erase an earlier, stronger one. Calm frames need
  // no history upload, even after the four travelling wakes have expired.
  function splash(at,u,v,radius,speed,t){
    const reach=radius*(1.15+0.7*Math.min(speed,3));
    if(!(reach>0))return;
    for(let side=0;side<4;side++){
      const along=side<2?v:u,across=side<2?u:v;
      const half=next[at+(side<2?11:7)];
      const gap=next[at+(side<2?7:11)]-(side%2?across:-across);
      if(gap>=reach)continue;
      for(let j=0;j<=RIM_BINS;j++){
        const d=(2*j/RIM_BINS-1)*half-along;
        const weight=1-(gap*gap+d*d)/(reach*reach);
        if(weight<=0)continue;
        const i=2*(side*(RIM_BINS+1)+j);
        rimWater[i]=Math.max(rimWater[i],t+weight*SKIN_DRY);
        rimWater[i+1]=Math.max(rimWater[i+1],t+weight*PORE_DRY);
        rimDirty=true;
      }
    }
  }
  function disturb(meshes,at,size){
    const scale=5/size, t=optics[1];
    stepId++;
    let remaining=32;
    for(const o of meshes){
      if(ids.has(o) || !standardMesh(o) || o.material.transparent)continue;
      if(!remaining--)break;
      const sphere=o.geometry.boundingSphere;
      if(!sphere)continue;
      const e=o.matrixWorld.elements, c=sphere.center;
      const y=e[1]*c.x+e[5]*c.y+e[9]*c.z+e[13]-next[at+1];
      const r=sphere.radius*Math.max(Math.hypot(e[0],e[1],e[2]),Math.hypot(e[4],e[5],e[6]),Math.hypot(e[8],e[9],e[10]));
      if(!(r>0 && r<size*0.5 && Math.abs(y)<r))continue;
      const dx=e[0]*c.x+e[4]*c.y+e[8]*c.z+e[12]-next[at];
      const dz=e[2]*c.x+e[6]*c.y+e[10]*c.z+e[14]-next[at+2];
      const u=dx*next[at+4]+dz*next[at+6], v=dx*next[at+8]+dz*next[at+10];
      if(!(Math.abs(u)<=next[at+7] && Math.abs(v)<=next[at+11]))continue;
      // A queued private view and its live source share the same immutable
      // Object3D id. A preparation retry must not emit a second impulse.
      const key=o.id??o;
      const last=contacts.get(key);
      if(last && t>=last.observed && t-last.t<0.5){
        last.seen=stepId;
        // Sample less often than we observe. A paused pose edit between
        // samples resets the anchor, while a repeated view does nothing.
        const paused=t===last.observed;
        if(paused && last.x===u && last.z===v && last.height===y)continue;
        last.observed=t; last.x=u; last.z=v; last.height=y;
        const step=Math.hypot(u-last.u,v-last.v,y-last.y);
        if(!paused && step<size*0.3){
          if(t-last.t<0.12 || step<Math.max(0.08*r,0.01*size))continue;
          const radius=Math.sqrt(Math.max(0,r*r-y*y))*scale;
          const slot=wakeCount++%WAKES;
          const rate=scale/(t-last.t);
          splash(at,u,v,radius/scale,step*rate,t);
          optics.set([u*scale,v*scale,t,radius],4+4*slot);
          optics[4+4*WAKES+2*slot]=(u-last.u)*rate;
          optics[5+4*WAKES+2*slot]=(v-last.v)*rate;
        }
      }
      contacts.set(key,{u,v,y,t,seen:stepId,observed:t,x:u,z:v,height:y});
    }
    for(const [key,c] of contacts)if(c.seen!==stepId)contacts.delete(key);
  }
  let flux,skyFlux,inlineFocus,sharedFocus,waveGrid,waterFrames=0;
  let wavesDirty=true,sunFocusDirty=true,windowFocusDirty=true;
  let sunPipeline,sunGroup,sunUpdates=0;
  let buffer, pipeline, group, module, beamPipeline, beamGroup, areaPipeline, areaGroup;
  let linkPipeline,linkGroup,pairPipeline,pairGroup;
  const resolves=Object.create(null);
  let samples=0, dirty=true, lampDirty=false, frames=0, uploads=0, beamUpdates=0;
  let gainDirty=false,sunGainDirty=false,columnsDirty=true;
  // Compare with the power at the last bake, never the last frame.
  // A source crossing zero, changing tint or leaving the supported
  // numerical range gets a fresh response.
  const sunBase=new Float64Array(4),lampBase=new Float64Array(4);
  function gain(base,light){
    if(!light || !base[3])return 0;
    for(let i=0;i<3;i++)if(light.color[i]!==base[i])return 0;
    const ratio=light.intensity/base[3];
    return ratio>=1e-4 && ratio<=1e4?Math.fround(ratio):0;
  }
  function anchor(base,light){
    if(light)base.set(light.color);
    base[3]=light?.intensity??0;
  }
  let poolBaked=false;
  let count=0, previous=new Float32Array(WORDS), next=new Float32Array(WORDS);
  const panelBase=new Float32Array(WORDS);
  let panelDirty=false;
  // An independent beam never enters the progressive sum. Sun, sky or a
  // second panel can occupy the other field, but never two of them together.
  // Keep intensity ratios relative to the actual bake across long fades.
  function panelGains(split){
    let common=0,second=1,first=0,neutral=true,tinted=false;
    for(let i=32;i<32+32*count;i+=32){
      if(next[i+27] || sizes[(i-32)/8+3] || next[i+16]!==next[i+17] || next[i+16]!==next[i+18])neutral=false;
      if(next[i+23]<2)continue;
      if(panelBase[i+23]<2)return false;
      const k=i+20;
      const other=split>0 && i>=split*32;
      let ratio=0;
      let uniform=true;
      for(let j=k;j<k+3;j++){
        if(!panelBase[j] && !next[j])continue;
        const r=next[j]/panelBase[j];
        if(!(r>=1e-4 && r<=1e4))return false;
        if(!ratio)ratio=r;
        if(Math.abs(r-ratio)>ratio*2e-7)uniform=false;
      }
      if(other){
        if(!uniform || !ratio)return false;
        second=ratio;
      }else if(!first){
        first=k;
        common=ratio;
        tinted=!uniform;
      }else if(tinted || !uniform || Math.abs(common-ratio)>common*2e-7)return false;
    }
    if(!first || !common)return false;
    if(!tinted)chartData.fill(common,28,32);
    else{
      // A single emitter through neutral, unmapped surfaces has a fixed
      // spectrum along every path. Its directional moment scales by Y.
      if(!neutral)return false;
      const y=a=>.2126*a[first]+.7152*a[first+1]+.0722*a[first+2];
      for(let j=0;j<3;j++)chartData[28+j]=panelBase[first+j]?next[first+j]/panelBase[first+j]:1;
      chartData[31]=y(next)/y(panelBase);
    }
    if(split>0)chartData[11]=second;
    return true;
  }
  const ids=new Map(), cache=new WeakMap();
  const uvHistory=new WeakMap(), slots=[], pending=new Set();
  let used=0,emissionEnd=0;
  const mappedFaces=[],uvRows=new Float32Array(8);
  function mapSlot(record){
    if(!record)return 0;
    let slot=0;
    while(slot<used && slots[slot]!==record)slot++;
    if(slot===used){
      if(used>=mapCapacity)return 0;
      if(slots[slot]!==record){slots[slot]=record;pending.add(slot);dirty=true;}
      used++;
    }
    return slot+1;
  }
  function emissionField(id,tex,uv,p,slot,mode){
    const flag=4*id+3;
    const record=slot && slots[slot-1];
    if(slot)chartUV(tex,uv,p.corners,uvRows,0,record.hdr?-slot:slot,uvHistory,record,mode);
    if(!slot || !uvRows.every(Number.isFinite)){
      if(sizes[flag]){sizes[flag]=0;dirty=true;}
      return null;
    }
    const start=emissionStart+id*EMISSION_WORDS;
    emissionEnd=start+EMISSION_WORDS;
    if(!sizes[flag] || mappedFaces[id]?.record!==record || !uvRows.every((v,i)=>chartData[start+i]===v)){
      chartData.set(uvRows,start);
      const tiles=chartData.subarray(start+8,emissionEnd);
      const mean=emissionTiles(record.pixels,uvRows,tiles);
      mappedFaces[id]={record,mean};
      // Equal patch radiance admits the ordinary rectangle integral.
      // Keep the texture for visible reflections and localized glints.
      sizes[flag]=tiles.every((v,k)=>v===tiles[k&3])?2:1;
      dirty=true;
    }
    return mappedFaces[id].mean;
  }
  let budget=0,beamOnly=false,hasEmission=false,panelExposure=false;
  const patches=new Float32Array(48);
  let patchCount=0;
  function groupFor(o,source,m) {
    const points=panelRects(o.geometry,shapes);
    if(!points)return null;
    const e=o.matrixWorld.elements;
    let rec=cache.get(source);
    if(rec?.points!==points){
      rec={points};
      cache.set(source,rec);
    }
    const back=m.side===1;
    if(!rec.e || rec.back!==back || !rec.e.every((x,i)=>e[i]===x)){
      const world=points.map(p=>panel(p,e));
      // BackSide boxes are common room shells. Sample the visible
      // hemisphere and select the receiving wall with the same normal.
      if(back)for(const face of world)if(face)face.n=face.n.map(x=>-x);
      rec.back=back;
      rec.e=e.slice();
      rec.group=world.every(Boolean)?panelGroup(world):null;
    }
    return rec.group;
  }
  function waterPlane(o,m=o.material){
    if(!water || !standardMesh(o,m) || !waterMaterial(o,m))return false;
    const faces=groupFor(o,o,m)?.faces;
    return faces?.length===1 && faces[0].n[1]>0.9999;
  }
  // The panorama is shared by the diffuse solver, water and reflected props.
  // Rotating it or changing exposure only uploads the transform. Retain the
  // last published pixels across camera cuts and texture switches.
  // The optional showroom reflector uses its own fixed low-resolution copy.
  if(singlePlane)skies=new WeakMap();
  let skyRecord=null,skyUpload=false,transformUpload=false;
  function updateExterior(background,matrix,environment,acceptedSky,webgl) {
    const tex=background?.background;
    const map=environment?.map;
    const shared=!!tex && (map?.source===tex || map?.autoIblSource==='scene.background');
    const authored=map && !map.autoIblSource || background?.environment;
    let record=null;
    // A separately authored IBL remains in charge of a dry room. When
    // both use the same sky, its lighting controls may differ from the
    // visible backdrop (e.g. a dim backdrop behind a bright window).
    if(!authored || shared || water){
      record=acceptedSky===undefined?captureRoomSky(skies,tex,skyWidth,Infinity,webgl):acceptedSky;
    }
    if(!record?.pixels)record=null;
    if(record!==skyRecord){
      skyRecord=record;
      skyUpload=!!record;
      transformUpload=true;
      exterior[3]=record?.hdr?2:Number(!!record);
    }
    const replace=Number(!!record && (shared || !!map?.autoIblSource));
    if(exterior[11]!==replace){exterior[11]=replace;transformUpload=true;}
    if(record){
      const rot=background.backgroundRotation;
      const e=shared?environment.rotation:(rot?.isEuler?matrix.makeRotationFromEuler(rot):matrix.identity()).elements;
      const intensity=shared?environment.intensity:background.backgroundIntensity;
      let gain=Number.isFinite(intensity)&&intensity>=0?intensity:1;
      // Soft knee on inferred LDR illumination. A boosted background
      // otherwise turns a snowfield into an area light brighter than the
      // key. Leave HDR sources and separately authored IBL controls alone.
      if(!record.hdr && !authored){
        const m=record.mean;
        const average=gain*(0.2126*m[0]+0.7152*m[1]+0.0722*m[2]);
        if(average>0.65)gain*=(0.65+0.38*(1-Math.exp(-(average-0.65)/0.38)))/average;
      }
      gain=Math.fround(gain);
      if(exterior[7]!==gain){exterior[7]=gain;transformUpload=true;}
      for(let i=0;i<11;i++){
        if(i===3 || i===7)continue;
        const value=Math.fround(shared?e[3*(i%4)+(i>>2)]:e[i]);
        if(value!==exterior[i]){exterior[i]=value;transformUpload=true;}
      }
    }
    if(transformUpload){
      for(let c=0;c<2;c++){
        const cap=record?.caps?.[c],base=12+4*c;
        exterior[20+c]=cap?.[4]??0;
        if(!cap || !(exterior[7]>0)){exterior.fill(0,base,base+4);continue;}
        // The panorama lookup maps world to sky. Apply its transpose
        // to rotate the proposal back to the same direction in the room.
        for(let i=0;i<3;i++)exterior[base+i]=cap[0]*exterior[i]+cap[1]*exterior[i+4]+cap[2]*exterior[i+8];
        exterior[base+3]=cap[3];
      }
      dirty=true;
    }
  }
  // Admit whole groups, never individual faces of a box. Keep the water
  // interface and rank the rest by area per chart, weighted by radiance.
  // Restore source order so crossing the budget doesn't reshuffle the
  // retained charts (and their sampling seeds) as small props change.
  function receivers(meshes,roomPanels,materialFor){
    const candidates=[];
    let total=0,planes=0,shell=false;
    for(const source of meshes){
      const o=roomPanels?.get(source)??source;
      const m=materialFor && o===source?materialFor(o):o.material;
      if(!standardMesh(o,m))continue;
      const group=groupFor(o,source,m);
      if(!group)continue;
      const trans=m.transmission || (m.transparent?1-m.opacity:0);
      if(trans>=1 && m.transparent && m.opacity===0)continue;
      const cost=group.faces.length;
      if(cost===1)planes++;
      else if(m.side===1)shell=true;
      candidates.push({source,o,m,group,trans,cost,order:candidates.length});
      total+=cost;
    }
    if(total<=capacity)return candidates;
    if(singlePlane || (!large && !water && !shell && planes<2))return [];
    for(const c of candidates){
      const m=c.m, faces=c.group.faces;
      c.pool=c.cost===1 && faces[0].n[1]>0.9999 && waterMaterial(c.o,m);
      const power=areaSource(m)?Math.max(m.emissive.r,m.emissive.g,m.emissive.b)*m.emissiveIntensity:basicPower(m);
      let area=0;
      for(const p of faces)area+=p.w*p.h;
      c.weight=area*(1+Math.sqrt(Math.max(0,power)))/c.cost;
    }
    const picked=[];
    let left=capacity;
    for(const c of candidates.sort((a,b)=>Number(b.pool)-Number(a.pool)||b.weight-a.weight)){
      if(c.cost>left)continue;
      picked.push(c);
      left-=c.cost;
      if(!left)break;
    }
    return picked.sort((a,b)=>a.order-b.order);
  }
  const reflectors=[];
  function update(meshes,lights,eye,point,time,roomPanels,background,matrix,environment,useRanges=true,materialFor,masks,acceptedSky,samplersFor) {
    reflectors.length=0;
    poolBaked=false;
    if(water || panorama)updateExterior(background,matrix,environment,acceptedSky,useRanges);
    waterDrawn=false;
    boxes[0]=boxes[1]=boxes[2]=0;
    supportCount=0;
    remaining=240000;
    next.fill(0);
    ids.clear();
    count=0;
    panelExposure=false;
    const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
    used=emissionEnd=0;
    let glass=0, mirrorId=-1, largest=0, waterId=-1, waterArea=0, surface=null, pool=null, medium=null;
    let emitted=0,authoredPower=0,independentSky=false,otherEmission=false,lastPanel=0,areaCount=0;
    const panels=receivers(meshes,roomPanels,materialFor);
    // A later WebGL clone may update storage sampled by the first panel.
    // Resolve changes before reading any chart. Queued bindings already
    // selected their immutable records at admission.
    if(useRanges && maps.shared && !singlePlane)for(const {m} of panels){
      const a=m.map,b=m.emissiveMap;
      if(a?.version>0 && !masks?.has(a) && maps.version(a)!==a.version && roomColorMap(a,m))roomMap(maps,a,true);
      if(b?.version>0 && !masks?.has(b) && maps.version(b)!==b.version && m.emissiveIntensity &&
         (m.emissive.r || m.emissive.g || m.emissive.b))roomMap(maps,b,true);
    }
    for(const {source,o,m,group,trans} of panels){
      const {faces}=group;
      const g=o.geometry;
      ids.set(source,count);
      if(glossy && eye && faces.length===1 && m.roughness<0.4 && !m.transparent && !trans &&
         (!singlePlane || polishedPlane(m))){
        const p=faces[0], area=p.w*p.h;
        if(dot(sub(eye,p.center),p.n)>0.0001){
          reflectors[count]=p;
          if(area>largest){mirrorId=count;largest=area;}
        }
      }
      if(trans>0)glass+=faces.length;
      if(water && faces.length===1 && waterMaterial(o,m) && faces[0].n[1]>0.9999){
        const area=faces[0].w*faces[0].h;
        if(area>waterArea){waterId=count;waterArea=area;surface=o.id??o;pool=o;medium=m;}
      }
      const tex=singlePlane?null:m.map,base=masks?.get(tex),map=base??tex;
      const channel=map?.channel,uv=tex && g.attributes[channel?'uv'+channel:'uv'];
      const record=uv && roomColorMap(map,m) && (base?base.record:
        (!m.isMeshBasicMaterial || tex.version>0) && roomMap(maps,tex,useRanges));
      const basicLight=basicPower(m,record)>0;
      // An unlit card has zero diffuse albedo. Bind its image exactly
      // once, as the emission mask when the area integral owns the light.
      const slot=basicLight?0:mapSlot(record);
      const albedo=color(m.color,trans>0?1:m.isMeshBasicMaterial?0:1-(m.metalness??0));
      const em=m.isMeshBasicMaterial?color(m.color):color(m.emissive,m.emissiveIntensity);
      if(m.isMeshBasicMaterial && tex && !slot && !basicLight)em.fill(0);
      const captured=masks?.get(m.emissiveMap);
      const mask=basicLight?map:captured??m.emissiveMap;
      const coords=mask && g.attributes[mask.channel?'uv'+mask.channel:'uv'];
      let emissionSlot=0;
      if(mask && (basicLight || !m.isMeshBasicMaterial) && em.some(v=>v!==0)){
        const field=basicLight?record:coords && (captured?captured.record:mask.version>0 && roomMap(maps,mask,useRanges));
        if(field && field.constant===undefined)field.constant=constantEmission(field.pixels,field.mode%18>=9);
        if(field?.constant){
          for(let c=0;c<3;c++)em[c]*=field.constant[c];
        }else{
          emissionSlot=mapSlot(field);
          // An unreadable mask must not become a solid light. The authored
          // surface shader still samples its own full-resolution binding.
          if(!emissionSlot)em.fill(0);
        }
      }
      const samplers=(slot||emissionSlot)?samplersFor?.(source):null;
      const mode=slot&&roomMode(slots[slot-1],map,source,m,useRanges,samplers?.map);
      const emissionMode=emissionSlot&&roomMode(slots[emissionSlot-1],mask,source,m,useRanges,
        basicLight?samplers?.map:samplers?.emissiveMap);
      const area=basicLight || areaSource(m);
      const head=32+32*count;
      let emitting=false;
      for(const p of faces){
        const mean=emissionField(count,mask,coords,p,emissionSlot,emissionMode);
        const rgb=emissionSlot && !mean?[0,0,0]:em;
        const radiance=area && Math.max(...rgb)>0;
        if(radiance){
          emitting=true;
          const strength=mean?Math.max(0,rgb[0]*mean[0],rgb[1]*mean[1],rgb[2]*mean[2]):Math.max(...rgb);
          emitted+=p.w*p.h*strength;
          if(!basicLight)authoredPower+=p.w*p.h*strength;
        }else if(rgb.some(v=>v!==0))otherEmission=true;
        const at=32+32*count++;
        next.set([...p.center,faces.length,...p.u,p.w,...p.v,p.h,...p.n,
          Number(Math.abs(map?.repeat?.x??1)>1 || Math.abs(map?.repeat?.y??1)>1),
          ...albedo,trans,...rgb,radiance?(m.side===2?3:2):m.isMeshBasicMaterial?1:m.metalness>0.6?-1:0],at);
        if(singlePlane && mirrorId===count-1){
          // No texture chart or box bounds for this one face. Store F90
          // in tex_u.x, F0 and squared roughness in tex_v. The existing
          // panel comparison then sees tint edits even for pure metals.
          const metal=m.metalness??0;
          const physical=m.isMeshPhysicalMaterial;
          const ior=physical?m.ior:1.5;
          const strength=physical?m.specularIntensity:1;
          const dielectric=((ior-1)/(ior+1))**2;
          next[at+24]=metal+(1-metal)*strength;
          for(let i=0;i<3;i++){
            const key='rgb'[i];
            const f0=Math.min(1,dielectric*(physical?m.specularColor[key]:1))*strength;
            next[at+28+i]=metal*m.color[key]+(1-metal)*f0;
          }
          next[at+31]=m.roughness*m.roughness;
        }else if(slot){
          const record=slots[slot-1];
          chartUV(map,uv,p.corners,next,at+24,record.hdr?-slot:slot,uvHistory,record,mode);
          // Many authored planes bake their repeats into vertex UVs and
          // leave Texture.repeat at (1,1). Inspect the composed transform.
          if(next[at+15]===0 && (Math.hypot(next[at+24],next[at+25])>1.001 ||
            Math.hypot(next[at+28],next[at+29])>1.001))next[at+15]=1;
          // Relief needs both authored repeats and a repeating sampler.
          // A wrap edit can precede the next upload or program change.
          if(next[at+15] && mode%9===4 && map.wrapS===1000 && map.wrapT===1000 && record.grid)next[at+15]=record.grid;
        }
      }
      if(emitting){areaCount++;lastPanel=ids.get(source)+1;}
      if(emitting || otherEmission)independentSky=true;
      if(!tex && group.sphere){
        next[head+3]=-faces.length;
        next.set(group.sphere,head+28);
      }
      for(let i=0;i<3;i++){
        lo[i]=Math.min(lo[i],group.lo[i]);
        hi[i]=Math.max(hi[i],group.hi[i]);
      }
    }
    if(singlePlane ? ids.size!==1 || mirrorId<0 : ids.size<2){ids.clear();count=0;}
    if(!count){waterId=-1;medium=null;}
    const authored=medium?.transmission>0 && medium.attenuationColor && medium.attenuationDistance>0 &&
      (medium.thickness>0 || Number.isFinite(medium.attenuationDistance));
    if(chartData[35]!==Number(!!authored)){
      dirty=true;
      chartData[35]=Number(!!authored);
      if(!authored)chartData.fill(0,32,35);
    }
    const waveTime=waterId<0?0:Math.fround(time??performance.now()*0.001);
    // Contact positions and velocities belong to the original surface frame.
    // Repositioning or resizing the pool must not propel a stationary prop.
    let moved=false;
    if(waterId>=0){
      const at=32+32*waterId;
      for(let j=at;j<at+12;j++)if(previous[j]!==next[j]){moved=true;break;}
    }
    if(moved || waterSource!==surface || optics[0]!==waterId+1 || waveTime<optics[1]){
      optics.fill(0);
      if(water){rimWater.fill(-1e30);rimDirty=true;}
      contacts.clear();
      waterSource=surface;
    }
    optics.fill(0,0,4);
    if(waterId>=0){
      const at=32+32*waterId;
      const level=next[at+1];
      const size=Math.max(next[at+7],next[at+11]);
      // Use the nearest horizontal receiver below the water centre.
      let depth=Infinity;
      for(let i=32;i<32+32*count;i+=32){
        const h=level-next[i+1];
        if(!(h>0) || next[i+19] || Math.abs(next[i+13])<0.9999)continue;
        const dx=next[at]-next[i],dz=next[at+2]-next[i+2];
        if(Math.abs(dx*next[i+4]+dz*next[i+6])>next[i+7] ||
           Math.abs(dx*next[i+8]+dz*next[i+10])>next[i+11])continue;
        depth=Math.min(depth,h);
      }
      next[at+15]=-Math.min(depth,size*2);
      if(authored){
        // A vertical crossing of the measured basin represents the
        // material's full thickness. Partial and oblique paths use their
        // actual distance in that medium. Compute logarithms only on CPU.
        const e=pool.matrixWorld.elements;
        const scale=Math.hypot(e[1],e[5],e[9])*medium.thickness/(-next[at+15]*medium.attenuationDistance);
        const tint=medium.attenuationColor;
        for(let i=0;i<3;i++){
          const c=tint['rgb'[i]];
          const loss=!(scale>0) || c>=1?0:c>0?Math.fround(Math.min(1e30,-Math.log(c)*scale)):-1;
          if(chartData[32+i]!==loss)dirty=true;
          chartData[32+i]=loss;
        }
      }
      glass--;
      if(eye && Math.abs(eye[1]-level)>size*1e-5)mirrorId=waterId;
      optics[0]=waterId+1;
      optics[1]=waveTime;
      optics[3]=Math.min(depth,size*0.55);
      disturb(meshes,at,size);
    }
    let sun=null, lamp=null, hasHemisphere=false;
    for(const l of lights){
      if(!(l.intensity>0))continue;
      if(l.type==='directional' && (!sun || sun.intensity<l.intensity))sun=l;
      if(l.type==='spot' || l.type==='point'){
        if(!lamp || (l.type==='spot' && lamp.type!=='spot') ||
           (l.type===lamp.type && l.intensity>lamp.intensity))lamp=l;
      }
      if(l.type==='hemisphere' && !skyRecord){
        independentSky=true;
        if(!hasHemisphere){hemisphere.fill(0);hasHemisphere=true;}
        // Sum the three affine color functions once. Match the direct
        // light packet even for directions outside the f32 range.
        const [x,y,z]=l.direction??[0,1,0],scale=Math.max(Math.abs(x),Math.abs(y),Math.abs(z));
        if(!scale)continue;
        const length=Math.hypot(x/scale,y/scale,z/scale);
        for(let i=0;i<3;i++){
          const sky=l.color[i],ground=l.groundColor?.[i]??0;
          const slope=(sky-ground)*l.intensity/(2*Math.PI*length);
          hemisphere[4*i]+=x/scale*slope;
          hemisphere[4*i+1]+=y/scale*slope;
          hemisphere[4*i+2]+=z/scale*slope;
          hemisphere[4*i+3]+=(sky+ground)*l.intensity/(2*Math.PI);
        }
      }else if(l.type==='ambient'||l.type==='hemisphere'){
        independentSky=true;
        for(let i=0;i<3;i++)next[12+i]+=l.color[i]*l.intensity/Math.PI;
      }
    }
    if(hasHemisphere){
      for(let i=0;i<3;i++)next[12+i]+=hemisphere[4*i+3];
      if(!exterior[22] || hemisphere.some((v,i)=>v!==exterior[24+i])){
        exterior.set(hemisphere,24);
        exterior[22]=1;
        transformUpload=dirty=true;
      }
    }else if(exterior[22]){
      exterior[22]=0;
      transformUpload=dirty=true;
    }
    const fill=!!skyRecord || !!(next[12] || next[13] || next[14]);
    if(count){
      const extent=Math.max(...sub(hi,lo));
      for(let i=0;i<3;i++){
        if(mixedDaylight && chartData[24+i]!==next[12+i])dirty=true;
        chartData[24+i]=next[12+i];
      }
      // Compare total emitting power with a middle-grey wall spanning
      // the room. A tiny status LED must not disable the unlit fallback.
      const threshold=0.18*extent*extent;
      const panelWeight=extent>0?Math.min(1,4*emitted/threshold):0;
      // Lighting from an unlit display must not switch its camera view
      // to the HDR interior curve and wash out the authored colors.
      panelExposure=extent>0 && 4*authoredPower>=threshold;
      next.set([count,0,Math.max(1e-5,extent*0.00005),lights.length||skyRecord?1:panelWeight],0);
      next.set([...lo.map((v,i)=>(v+hi[i]-extent)*0.5),extent*0.25],28);
      if(sun && Math.hypot(...sun.direction)>0){
        next.set(unit(sun.direction).map(x=>-x),4);
        next.set([...sun.color.map(x=>x*sun.intensity),glazing && sun.color.some(x=>x>0)?glass:0],8);
      }
      for(let i=0;i<3;i++)next[12+i]+=skyRecord?skyRecord.mean[i]*exterior[7]:next[8+i]*[0.085,0.15,0.31][i];
      // Approximate the forward Studio fill in the virtual view when
      // there is no source illumination to capture.
      if(singlePlane && !lights.length && !skyRecord)next.set([0.85,0.92,1.0],12);
      if(lamp){
        next[7]=lamp.decay??2;
        next.set([...lamp.position,lamp.range||1e8],16);
        const spot=lamp.type==='spot'&&Math.hypot(...lamp.direction)>0;
        // Match the forward light packet. -2 remains reserved for point lights.
        const narrow=spot && lamp.outerConeAngle>0 && lamp.outerConeAngle<=.125;
        const edge=angle=>narrow?-4*Math.sin(angle/2)**2:Math.cos(angle);
        next.set([...lamp.color.map(x=>x*lamp.intensity),edge(lamp.innerConeAngle??0)],20);
        next.set(spot?[...unit(lamp.direction),edge(lamp.outerConeAngle)]:[0,0,0,-2],24);
      }
      if(!next.every(Number.isFinite)){next.fill(0);optics.fill(0);count=0;ids.clear();}
    }
    hasEmission=!singlePlane && count>0 && emitted>0;
    const dry=count && !singlePlane && !water;
    // Point and spot light transfer uses the separate beam footprint.
    // A dry room with no sky, sun or emitting surface has no other
    // incident radiance to sample. Keep the initial bake for geometry.
    const wasBeamOnly=beamOnly;
    beamOnly=!!(dry && next[3] && !fill && !sun && !areaCount && !otherEmission);
    if(beamOnly!==wasBeamOnly)dirty=true;
    const sunSource=dry && (mixedDaylight || (!independentSky && !skyRecord)) && sun && Math.hypot(...sun.direction)>0 ? sun:null;
    const beamSource=dry?lamp:null;
    const daylight=gain(sunBase,sunSource),beam=gain(lampBase,beamSource);
    const split=mixedDaylight && !sun && hasEmission && !otherEmission?
      (fill?-1:areaCount===2?lastPanel:0):0;
    if(chartData[27]!==split)dirty=true;
    chartData[27]=split;
    const scalable=dry && hasEmission && !otherEmission && (!fill || split<0) && (!sun || mixedDaylight);
    columnsDirty ||= dirty;
    for(let i=0;i<WORDS;i++){
      if(i===1 || i===15 || previous[i]===next[i])continue;
      if((i>=8 && i<=10 || i>=12 && i<=14) && daylight){sunGainDirty=gainDirty=true;continue;}
      if(i>=20 && i<=22 && beam){gainDirty=true;continue;}
      if(scalable && i>=32 && i%32>=20 && i%32<=22 && next[i-i%32+23]>=2){
        panelDirty=gainDirty=true;continue;
      }
      if(scalable && i===3 && next[i]>0 && previous[i]>0){gainDirty=true;continue;}
      if(i===7 || (i>=16&&i<28))lampDirty=true;
      else{
        dirty=true;
        if(i<8 || i===11 || i>=28)columnsDirty=true;
      }
    }
    if(Boolean(sunBase[3])!==Boolean(sunSource) || (sunSource && !daylight))dirty=true;
    if(Boolean(lampBase[3])!==Boolean(beamSource) || (beamSource && !beam))lampDirty=true;
    if(!dirty && panelDirty && !panelGains(split))dirty=true;
    if(dirty){
      panelBase.set(next);
      chartData.fill(1,28,32);
    }
    if(dirty)anchor(sunBase,sunSource);
    if(dirty || lampDirty)anchor(lampBase,beamSource);
    if(dirty || split<=0)chartData[11]=dirty?1:daylight||1;
    chartData[19]=dirty||lampDirty?1:beam||1;
    if(dirty){
      samples=0;
      layoutCharts(lo,hi);
      chartData[23]=0;
      directTexels=dry && hasEmission && !otherEmission && !fill && !hasHemisphere && !sun && !glass?directOnly():0;
      if(!singlePlane && skyRecord?.caps)skyChances(next,count,exterior,skyRecord.caps,chances);
      const oldWindow=chartData[7],oldSubmerged=chartData[10],oldShelter=boxes[3];
      chartData[10]=0;
      if(waterId>=0 && hasEmission){
        const y=next[33+32*waterId];
        for(let i=32;i<32+32*count;i+=32){
          if(next[i+23]>=2 && next[i+1]<y){chartData[10]=1;break;}
        }
      }
      chartData[7]=Number(chartData[10] || (waterId>=0 && glass>0 && (!!skyRecord || next[11]>0)));
      boxes[3]=count && waterId>=0?poolShelter(next,32+32*waterId,count):0;
      // focusShader projects unit flux. The receiving shader applies the
      // room's colors and light intensities after looking up the pattern.
      if(waterId>=0){
        const n=32+32*waterId+12;
        wavesDirty ||= moved || oldShelter!==boxes[3] || next[n]!==previous[n] ||
          next[n+1]!==previous[n+1] || next[n+2]!==previous[n+2];
        sunFocusDirty ||= next[4]!==previous[4] || next[5]!==previous[5] || next[6]!==previous[6];
        windowFocusDirty ||= oldWindow!==chartData[7] || oldSubmerged!==chartData[10];
      }
    }
    // Each path can test every chart on every bounce. Bound the total
    // intersections instead of guessing GPU speed from a texture limit.
    budget=singlePlane || !next[3] || beamOnly?0:count<=10?768:count<=16?384:128;
    patchCount=point && !singlePlane?pointPatches(next,count,point,patches):0;
    waterLevel=count && waterId>=0 && waterId===mirrorId && eye?.[1]>next[33+32*waterId]?next[33+32*waterId]:null;
    mirror?.begin(count?eye:null,mirrorId,Boolean(next[8] || next[9] || next[10]),reflectors,next);
    [previous,next]=[next,previous];
  }

  // A convex region free of panels needs no ray queries. For each rectangle
  // separate its world AABB from the central box on just one axis, choosing
  // the cut that retains most of the box. Include glass and moving panels.
  function fixtureClearance(){
    const span=previous[31]*2;
    const half=[span,span,span];
    // Large world offsets or skew can exceed the margin below. In those
    // cases always use the actual panel coordinates in the shader.
    if(Math.max(Math.abs(previous[28]),Math.abs(previous[29]),Math.abs(previous[30]))*1e-6>previous[2]*0.25)
      return [0,0,0];
    for(let at=32;at<32+count*32;at+=32){
      if(Math.abs(previous[at+4]*previous[at+8]+previous[at+5]*previous[at+9]+previous[at+6]*previous[at+10])>1e-6)
        return [0,0,0];
      let ratio=0,axis=0;
      for(let k=0;k<3;k++){
        const center=previous[28+k]+span;
        const r=Math.abs(previous[at+4+k])*previous[at+7]+Math.abs(previous[at+8+k])*previous[at+11];
        const gap=Math.abs(previous[at+k]-center)-r-previous[2]*0.25;
        if(gap>ratio*half[k]){ratio=gap/half[k];axis=k;}
      }
      if(!(ratio>0))return [0,0,0];
      half[axis]*=Math.min(1,ratio);
    }
    return half;
  }

  // A transparent surface leaves the original, straight-view depth in
  // place. Project camera rays into the finite water rectangle so the
  // output pass can reject contacts behind it without writing app depth.
  function contactWater(camera){
    if(!waterDrawn || boxes[1] || !camera.isPerspectiveCamera)return null;
    const m=camera.matrixWorld.elements, h=waterLevel-m[13];
    const at=32*optics[0], near=camera.near*camera.far/(camera.far-camera.near);
    if(!(h<0 && Number.isFinite(near)))return null;
    const matrix=new Float32Array(12);
    for(let i=0;i<12;i+=4){
      const w=m[i+1]/h;
      const dx=m[i]+(m[12]-previous[at])*w, dz=m[i+2]+(m[14]-previous[at+2])*w;
      matrix[i]=(dx*previous[at+4]+dz*previous[at+6])/previous[at+7];
      matrix[i+1]=(dx*previous[at+8]+dz*previous[at+10])/previous[at+11];
      matrix[i+2]=w;
      matrix[i+3]=w*near;
    }
    return matrix;
  }
  function causticPipeline(shared){
    const shader=device.createShaderModule({label:'F3D refracted sunlight',code:layoutCode+focusShader(shared)});
    const add={operation:'add',srcFactor:'one',dstFactor:'one'};
    const focus=device.createRenderPipeline({layout:'auto',primitive:{topology:'triangle-strip'},vertex:{module:shader,entryPoint:'focus'},
      fragment:{module:shader,entryPoint:'energy',targets:[{format:'rgba16float',blend:{color:add,alpha:add}}]}});
    const build=shared && device.createComputePipeline({layout:'auto',compute:{module:shader,entryPoint:'wave_grid'}});
    return {focus,build};
  }
  function dropWaves(){
    waveGrid?.destroy();
    waveGrid=null;
    if(sharedFocus)sharedFocus.focusGroup=sharedFocus.buildGroup=null;
  }
  function encodeViews(encoder,relight,projection,spareBytes){
    const view=water && waterLevel==null?null:projection;
    if(waveGrid && (spareBytes<WAVE_BYTES || !optics[0]))dropWaves();
    const available=spareBytes-(waveGrid?WAVE_BYTES:0);
    optics[2]=mirror?.encode(encoder,buffer,relight||gainDirty,dirty,boxes[1]===0,view,available,sunGainDirty,chartData)?1:0;
    // A replacement pool can clear wakes at the same clock reading. Only
    // the shadow residency flag (z) is independent of the wave projection.
    const changed=!optics.every((v,i)=>i===2 || v===uploaded[i]);
    if(changed || optics[2]!==uploaded[2]){
      device.queue.writeBuffer(buffer,BYTES,optics);
      uploaded.set(optics);
    }
    wavesDirty ||= changed;
    if(rimDirty){
      device.queue.writeBuffer(buffer,rimOffset,rimWater);
      rimDirty=false;
    }
    const projectSun=previous[5]>0 && (wavesDirty || sunFocusDirty);
    const projectWindow=chartData[7] && (wavesDirty || windowFocusDirty);
    if(!optics[0] || !(projectSun || projectWindow))return;
    // Reuse the slope across strip turns, depths and light sources. Keep
    // normalization and ray bends together in the vertex stage.
    // Float contraction across the stage boundary can move a caustic edge.
    const shared=spareBytes-(mirror?.cacheBytes??0)>=WAVE_BYTES;
    // An inline update must not leave an older grid available when the
    // mirror later returns the space and only the sun has moved.
    if(!shared && waveGrid)dropWaves();
    const buildGrid=shared && (!waveGrid || wavesDirty || (projectWindow && windowFocusDirty));
    const state=shared?(sharedFocus??=causticPipeline(true)):(inlineFocus??=causticPipeline(false));
    if(!state.focusGroup){
      const entries=[{binding:0,resource:{buffer}}];
      if(shared){
        waveGrid=device.createBuffer({label:'F3D caustic slopes',size:WAVE_BYTES,usage:128});
        const resource={buffer:waveGrid};
        state.buildGroup=device.createBindGroup({layout:state.build.getBindGroupLayout(0),entries:[...entries,{binding:1,resource}]});
        entries.push({binding:2,resource});
      }
      state.focusGroup=device.createBindGroup({layout:state.focus.getBindGroupLayout(0),entries});
    }
    if(buildGrid){
      const pass=encoder.beginComputePass({label:'F3D caustic slopes'});
      pass.setPipeline(state.build);pass.setBindGroup(0,state.buildGroup);
      pass.dispatchWorkgroups(Math.ceil(WAVE_POINTS/64));pass.end();
    }
    const {focus,focusGroup}=state;
    if(projectSun){
      const pass=encoder.beginRenderPass({label:'F3D water caustics',colorAttachments:[
        {view:flux,loadOp:'clear',clearValue:[0,0,0,0],storeOp:'store'}]});
      pass.setPipeline(focus);
      pass.setBindGroup(0,focusGroup);
      pass.draw(STRIP*WATER_GRID,4);
      pass.end();
    }
    if(projectWindow){
      const sky=encoder.beginRenderPass({label:'F3D window caustics',colorAttachments:[
        {view:skyFlux,loadOp:'clear',clearValue:[0,0,0,0],storeOp:'store'}]});
      sky.setPipeline(focus);
      sky.setBindGroup(0,focusGroup);
      sky.draw(STRIP*WATER_GRID,chartData[10]?4:3,0,4);
      sky.end();
    }
    wavesDirty=sunFocusDirty=windowFocusDirty=false;
    waterFrames++;
  }

  function encode(encoder,projection,spareBytes=0) {
    // Visibility and instance poses can change after illumination settles.
    // Only publish the active prefix, including a transition to zero.
    const take=Math.min(BOX_LIMIT-boxes[0],supportCount);
    if(take){
      boxes.set(footprints.subarray(0,take*16),4+boxes[0]*16);
      boxes[0]+=take;
    }
    const length=4+boxes[0]*16;
    for(let i=0;i<length;i++)if(boxes[i]!==lastBoxes[i]){
      device.queue.writeBuffer(buffer,boxOffset,boxes,0,length);
      lastBoxes.set(boxes);
      boxUploads++;
      break;
    }
    // A second encode (e.g. transparency) sees the same candidates.
    boxes[0]-=take;
    const relight=dirty||lampDirty;
    // Opaque and transparent submissions share a scene update. Refracted
    // tiles must see the very same lighting as the exposed ones. Keep
    // collecting and publishing per-pass geometry and camera changes.
    if(!relight && !gainDirty && (poolBaked || samples>=budget || !count)){encodeViews(encoder,false,projection,spareBytes);return;}
    const accumulate=samples<budget;
    // Always start at the normal density. Split subsequent eight-ray
    // batches under pressure, then finish the current cube on recovery.
    // The exact same samples reach the final resolve in the same order.
    const rays=beamOnly?0:batch===RAYS && samples>0 && (framePressure || samples%RAYS!==0)?4:batch;
    const batchChanged=chartData[9]!==rays;
    chartData[9]=rays;
    previous[1]=accumulate || (dirty && beamOnly)?samples:-1;
    previous[15]=Number(relight)+(hasEmission?2:0);
    if(transformUpload)device.queue.writeBuffer(buffer,skyOffset,exterior);
    if(skyUpload)device.queue.writeBuffer(buffer,skyOffset+exterior.byteLength,skyRecord.pixels);
    transformUpload=skyUpload=false;
    for(const i of pending)device.queue.writeBuffer(buffer,IMAGE_OFFSET+i*MAP_BYTES,slots[i].pixels);
    pending.clear();
    // Continuation only changes the sample cursor and the lamp flag.
    device.queue.writeBuffer(buffer,0,previous,0,dirty||panelDirty?32+count*32:lampDirty||gainDirty?28:16);
    if(dirty && (activeTexels || singlePlane))device.queue.writeBuffer(buffer,chartOffset,chartData,0,
      emissionEnd || ownerStart+activeTexels/64);
    else if(gainDirty || lampDirty || batchChanged)device.queue.writeBuffer(buffer,chartOffset,chartData,0,chartHeader);
    uploads++;
    if((budget || beamOnly) && (relight || accumulate)){
      if(!pipeline){
        module=device.createShaderModule({label:'F3D room transport',code:layoutCode+bake(filteredProbes)+(hdrPreview?hdrResolve:'')});
        pipeline=device.createComputePipeline({label:'F3D diffuse surface transport',layout:'auto',
          compute:{module,entryPoint:'bake_main'}});
        group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer}},
          ...(filteredProbes?[{binding:1,resource:probeView}]:[])]});
      }
      const pass=encoder.beginComputePass({label:'F3D surface light bake'});
      if(columnsDirty && (previous[11]>0 || (optics[0]>0 && previous[5]>0))){
        if(!sunPipeline){
          sunPipeline=device.createComputePipeline({label:'F3D window illumination',layout:'auto',compute:{module,entryPoint:'sun_main'}});
          sunGroup=device.createBindGroup({layout:sunPipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer}}]});
        }
        pass.setPipeline(sunPipeline);
        pass.setBindGroup(0,sunGroup);
        pass.dispatchWorkgroups(SUN_GRID/8,SUN_GRID/8);
        sunUpdates++;
      }
      if(relight && previous[19]>0){
        if(!beamPipeline){
          beamPipeline=device.createComputePipeline({label:'F3D beam footprint',layout:'auto',compute:{module,entryPoint:'beam_main'}});
          beamGroup=device.createBindGroup({layout:beamPipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer}}]});
        }
        pass.setPipeline(beamPipeline);
        pass.setBindGroup(0,beamGroup);
        pass.dispatchWorkgroups(1);
        beamUpdates++;
      }
      if(dirty && hasEmission){
        // With one emitter and one receiver there is no third face to
        // block the link or exchange diffuse light. Ignore old pair data.
        if(count>2 && !linkPipeline){
          linkPipeline=device.createComputePipeline({label:'F3D panel visibility',layout:'auto',compute:{module,entryPoint:'link_main'}});
          linkGroup=device.createBindGroup({layout:linkPipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer}}]});
          pairPipeline=device.createComputePipeline({label:'F3D diffuse pairs',layout:'auto',compute:{module,entryPoint:'pair_main'}});
          pairGroup=device.createBindGroup({layout:pairPipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer}}]});
        }
        if(!areaPipeline){
          areaPipeline=device.createComputePipeline({label:'F3D panel lighting',layout:'auto',compute:{module,entryPoint:'area_main'}});
          areaGroup=device.createBindGroup({layout:areaPipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer}}]});
        }
        if(count>2){
          pass.setPipeline(linkPipeline);
          pass.setBindGroup(0,linkGroup);
          pass.dispatchWorkgroups(Math.ceil(count/8),Math.ceil(count/8));
        }
        pass.setPipeline(areaPipeline);
        pass.setBindGroup(0,areaGroup);
        pass.dispatchWorkgroups((activeTexels+probes)/64,chartData[27]>0?2:1);
        if(count>2){
          pass.setPipeline(pairPipeline);
          pass.setBindGroup(0,pairGroup);
          pass.dispatchWorkgroups(count);
        }
      }
      pass.setPipeline(pipeline);
      pass.setBindGroup(0,group);
      // Initialize every chart and refresh every point/spot footprint.
      // Only a continuation can omit the unchanged zero indirect sum.
      const traceTexels=relight?activeTexels:activeTexels-directTexels;
      pass.dispatchWorkgroups((traceTexels+probes)/64);
      // A lone analytical panel and receiver keep their final-only resolve.
      // Even the smallest bake reaches 128 samples. Keep its settled kernel
      // and its smaller tile independent of the HDR preview.
      if(traceTexels && accumulate && (skyRecord || hasEmission && (count>2 || samples+rays===budget))){
        const preview=hdrPreview && skyRecord?.hdr && samples+rays<HDR_PREVIEW_SAMPLES;
        const entryPoint=preview?'resolve_hdr':'resolve_main';
        if(!resolves[entryPoint]){
          const pipeline=device.createComputePipeline({label:'F3D diffuse resolve',layout:'auto',compute:{module,entryPoint}});
          const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer}}]});
          resolves[entryPoint]={pipeline,group};
        }
        pass.setPipeline(resolves[entryPoint].pipeline);
        pass.setBindGroup(0,resolves[entryPoint].group);
        pass.dispatchWorkgroups(traceTexels/64);
      }
      pass.end();
      if(accumulate)samples+=rays;
      poolBaked=optics[0]>0;
      frames++;
    }
    encodeViews(encoder,relight,projection,spareBytes);
    columnsDirty=sunGainDirty=panelDirty=gainDirty=dirty=lampDirty=false;
  }
  return {
    update, encode, glazing, water, singlePlane, filteredContacts, fixtureClearance, waterPlane:water?waterPlane:null, contactWater,
    captureMapRows(tex){roomMap(maps,tex,true);},
    setFramePressure(value){framePressure=value;},
    // Keep the shader route stable as roughness changes. The chart ID
    // and the virtual view control whether this frame receives a hit.
    planeReceiver:singlePlane?o=>isRoomPanel(o,shapes):null,
    planeRoughness:singlePlane?mirror.planeRoughness:null,
    get panelLighting(){return hasEmission && panelExposure;},
    tiled:o=>ids.has(o) && previous[32+32*ids.get(o)+15]>=2,
    tileGrid:o=>ids.has(o)?previous[32+32*ids.get(o)+15]:0,
    fitsSky(texture){
      if(singlePlane)return true;
      const image=panoramaSource(texture);
      return !image || (water || panorama) && (publishedSky(skies,texture)?.width??skyResolution(image))===skyWidth;
    },
    fragment:(group,horizon=false)=>layoutCode+fragment(group,profile,horizon), chart:object=>ids.get(object)??-1,
    acceptsHidden:mirror?o=>count>0 && !ids.has(o) && isRoomProp(o) && (!singlePlane || o.material.colorWrite!==false):null,
    get patches(){return patchCount?patches:null;},
    collect,
    layouts:[{binding:12,visibility:2,buffer:{type:'read-only-storage',minBindingSize:bufferBytes}},
      ...(glossy?[{binding:13,visibility:2,texture:{}}]:[]),
      ...(glossy||volume||filteredContacts||filteredProbes?[{binding:14,visibility:2,sampler:{}}]:[]),
      ...(filteredProbes?[{binding:21,visibility:2,texture:{viewDimension:'3d'}}]:[]),
      ...(filteredContacts?[{binding:20,visibility:2,texture:{viewDimension:'2d-array'}}]:[]),
      ...(volume?[{binding:water?19:16,visibility:2,texture:{viewDimension:'3d'}}]:[]),
      ...(propShadows?[{binding:15,visibility:2,texture:{sampleType:'depth'}},
        {binding:17,visibility:2,sampler:{type:'comparison'}}]:[]),
      ...(water?[{binding:16,visibility:2,texture:{viewDimension:'2d-array'}},{binding:18,visibility:2,texture:{}}]:[])],
    bytes:bufferBytes+(mirror?.bytes??0)+(water?ATLAS*ATLAS*16:0)+probeBytes,
    get cacheBytes(){return (mirror?.cacheBytes??0)+(waveGrid?WAVE_BYTES:0);},
    dropCache(){mirror?.dropCache();dropWaves();},
    allocate(remember) {
      buffer=remember(device.createBuffer({label:'F3D room lightmaps',size:bufferBytes,usage:128|8|4}),bufferBytes);
      let atlas;
      if(water){
        atlas=remember(device.createTexture({label:'F3D pool light',format:'rgba16float',
          size:[ATLAS,ATLAS,2],usage:16|4|1}),ATLAS*ATLAS*16);
        flux=atlas.createView({dimension:'2d',arrayLayerCount:1});
        skyFlux=atlas.createView({dimension:'2d',baseArrayLayer:1,arrayLayerCount:1});
      }
      const entries=[{binding:12,resource:{buffer}},...(mirror?.allocate(remember)??[]),...(water?[{binding:16,resource:atlas.createView()}]:[])];
      if(filteredProbes){
        probeView=remember(device.createTexture({label:'F3D filtered lobes',dimension:'3d',format:'rgba16float',
          size:[NX*probeFields,NY,6*NZ],usage:4|8}),probeBytes).createView();
        entries.push({binding:21,resource:probeView});
        if(!glossy && !volume && !filteredContacts)
          entries.push({binding:14,resource:device.createSampler({minFilter:'linear',magFilter:'linear'})});
      }
      return entries;
    },
    get diagnostics(){return {charts:count,samples,budget:buffer?budget:0,frames,uploads,boxCount:boxes[0],boxUploads,supportCount,supportScans,bytes:buffer?this.bytes+this.cacheBytes:0,
      texels:activeTexels,probes:buffer&&count&&!singlePlane?probes:0,reflectionLobes:samples?6*probes:0,pointPatches:patchCount,beamUpdates,sunUpdates,waterFrames,wakeCount,mirror:mirror?.stats??null};},
    chartSize(id){return activeTexels && id>=0 && id<count?[sizes[4*id],sizes[4*id+1]]:null;},
  };
}
