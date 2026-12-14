// World-space diffuse transport for the forward path. The geometry cache uses
// rectangular charts, with a coarse volume for objects without a chart. All
// lighting is linear. Only the fragment pass evaluates view-dependent gloss.
const LIMIT = 32, TILE = 16, RAYS = 8, GRID = 4;
const WORDS = 8 * 4 + LIMIT * 32;
const CELL_COUNT = LIMIT * TILE * TILE + GRID ** 3;
const BASE_BYTES = WORDS * 4 + CELL_COUNT * 48 + GRID ** 3 * 16;
const IMAGE_OFFSET = BASE_BYTES + (4+32*20)*4;
const BYTES = IMAGE_OFFSET + 128*128*4;
const common = /* wgsl */ `
struct Panel {
  center: vec4f, // w = number of faces belonging to the object
  u: vec4f, v: vec4f, // unit tangent, half extent
  n: vec4f, // w = repeated surface detail
  color: vec4f, // w = transmission
  emission: vec4f,
  tex_u: vec4f, tex_v: vec4f,
}
struct LightCell { sky: vec4f, bounce: vec4f, lamp: vec4f }
struct Prop { world:mat4x4f, color:vec4f }
struct Room {
  state: vec4f, // chart count, previous samples, ray bias, bounce gain
  sun: vec4f, sunlight: vec4f, sky: vec4f,
  lamp: vec4f, lampColor: vec4f, cone: vec4f, bounds: vec4f,
  panels: array<Panel, ${LIMIT}>,
  cells: array<LightCell, ${CELL_COUNT}>,
  moment: array<vec4f, 64>,
  eye: vec4f, prop: array<Prop, 32>,
  glass: array<u32,16384>,
}
struct RoomHit { t: f32, id: i32, uv: vec2f }
fn panel_uv(p: Panel, x: vec3f) -> vec2f {
  let q = x - p.center.xyz;
  return vec2f(dot(q,p.u.xyz)/p.u.w, dot(q,p.v.xyz)/p.v.w);
}
fn room_hit(x: vec3f, d: vec3f, limit: f32) -> RoomHit {
  var h = RoomHit(limit,-1,vec2f(0));
  for(var i=0; i<i32(room.state.x); i++) {
    let p = room.panels[i];
    let cosine = dot(d,p.n.xyz);
    if(abs(cosine)<0.00001){continue;}
    let t = dot(p.center.xyz-x,p.n.xyz)/cosine;
    if(t<=room.state.z || t>=h.t){continue;}
    let uv = panel_uv(p,x+d*t);
    if(all(abs(uv)<=vec2f(1.0))){ h=RoomHit(t,i,uv); }
  }
  return h;
}
fn pane_color(p:Panel, uv:vec2f) -> vec3f {
  if(p.tex_u.w==0.0){return p.color.rgb;}
  let q=vec3f(0.5+0.5*uv,1);
  let t=clamp(vec2f(dot(p.tex_u.xyz,q),dot(p.tex_v.xyz,q)),vec2f(0),vec2f(0.999999));
  let texel=clamp(t*128.0-0.5,vec2f(0),vec2f(126.99999));
  let i=u32(texel.y)*128u+u32(texel.x);
  let f=fract(texel);
  let pixel=mix(mix(unpack4x8unorm(room.glass[i]),unpack4x8unorm(room.glass[i+1u]),f.x),
    mix(unpack4x8unorm(room.glass[i+128u]),unpack4x8unorm(room.glass[i+129u]),f.x),f.y);
  var c=pixel.rgb;
  if(p.tex_v.w>0.0){c=select(pow((c+0.055)/1.055,vec3f(2.4)),c/12.92,c<vec3f(0.04045));}
  return mix(vec3f(1),p.color.rgb*c,pixel.a);
}
// A colored pane filters the ray, but never hides an opaque wall behind it.
fn room_visibility(x: vec3f,d: vec3f,limit: f32) -> vec3f {
  var filterColor = vec3f(1);
  for(var i=0; i<i32(room.state.x); i++) {
    let p=room.panels[i];
    let denom=dot(d,p.n.xyz);
    if(abs(denom)<0.00001){continue;}
    let t=dot(p.center.xyz-x,p.n.xyz)/denom;
    if(t<=room.state.z || t>=limit){continue;}
    let uv=panel_uv(p,x+d*t);
    if(all(abs(uv)<=vec2f(1.0))){
      if(p.color.w==0.0){return vec3f(0);}
      filterColor*=pane_color(p,uv)*p.color.w;
    }
  }
  return filterColor;
}
fn direct_sun(x: vec3f, n: vec3f) -> vec3f {
  let nl=max(dot(n,room.sun.xyz),0.0);
  if(nl<=0.0){return vec3f(0);}
  return room.sunlight.rgb*nl*room_visibility(x,room.sun.xyz,1e8);
}
fn lamp_cone(d: vec3f) -> f32 {
  if(room.cone.w < -1.0){return 1.0;}
  return smoothstep(room.cone.w, max(room.lampColor.w,room.cone.w+0.0001),dot(d,room.cone.xyz));
}
fn lamp_flux(x: vec3f,n: vec3f) -> vec3f {
  let delta=room.lamp.xyz-x;
  let dist=max(length(delta),room.state.z);
  let l=delta/dist;
  let range=dist/max(room.lamp.w,room.state.z);
  let gate=max(0.0,1.0-range*range*range*range);
  let gain=max(dot(n,l),0.0)*lamp_cone(-l)*gate*gate;
  if(gain<=0.0){return vec3f(0);}
  return room.lampColor.rgb * gain / max(0.01,pow(dist,room.sun.w)) * room_visibility(x,l,dist);
}
`;

const bake = /* wgsl */ `
@group(0) @binding(0) var<storage,read_write> room: Room;
${common}
fn scramble(seed:u32) -> f32 {
  var v=seed*747796405u+2891336453u;
  v=((v>>((v>>28u)+4u))^v)*277803737u;
  return f32((v>>22u)^v)*2.3283064e-10;
}
fn cosine_ray(n:vec3f, seed:u32, probe:bool) -> vec3f {
  let r=scramble(seed);
  let a=scramble(seed+3217u)*6.2831853;
  let z=select(sqrt(1.0-r),2.0*r-1.0,probe);
  let axis=select(vec3f(0,0,1),vec3f(0,1,0),abs(n.z)>0.9);
  let u=normalize(cross(n,axis));
  return n*z+sqrt(max(0.0,1.0-z*z))*(u*cos(a)+cross(n,u)*sin(a));
}
@compute @workgroup_size(64)
fn bake_main(@builtin(global_invocation_id) gid: vec3u) {
  let idx=gid.x;
  let end=u32(room.state.x)*256u;
  if(idx>=end+64u){return;}
  let probe=idx>=end;
  var x:vec3f;
  var n=vec3f(0,1,0);
  if(probe){
    let k=idx-end;
    let ijk=vec3f(f32(k%4u),f32((k/4u)%4u),f32(k/16u));
    x=room.bounds.xyz+(ijk+0.5)*room.bounds.w;
  }else{
    let p=room.panels[idx/256u];
    let uv=(vec2f(f32(idx%16u),f32((idx/16u)%16u))+0.5)*0.125-1.0;
    n=p.n.xyz;
    x=p.center.xyz+p.u.xyz*uv.x*p.u.w+p.v.xyz*uv.y*p.v.w+n*room.state.z;
  }
  let prior=room.state.y;
  if(prior>=0.0){
    var sky=vec3f(0);
    var indirect=vec3f(0);
    var moment=vec4f(0);
    for(var j=0u;j<${RAYS}u;j++){
      let seed=idx*15731u+(u32(prior)+j)*19260817u;
      var origin=x;
      var d=cosine_ray(n,seed,probe);
      let initial=d;
      let before=sky+indirect;
      var throughGlass=true;
      var throughput=vec3f(1);
      for(var b=0u;b<5u;b++){
        let h=room_hit(origin,d,1e8);
        if(h.id<0){
          let incoming=room.sky.rgb*(0.38+0.62*max(d.y,0.0))*throughput;
          if(throughGlass){sky+=incoming;}else{indirect+=incoming;}
          break;
        }
        let p=room.panels[h.id];
        origin+=h.t*d;
        if(p.color.w>0.0){
          throughput*=pane_color(p,h.uv)*p.color.w;
          origin+=d*room.state.z;
          continue;
        }
        let normal=faceForward(p.n.xyz,d,p.n.xyz);
        throughGlass=false;
        origin+=room.state.z*normal;
        indirect+=throughput*p.emission.rgb;
        throughput*=min(p.color.rgb,vec3f(0.88));
        indirect+=throughput*direct_sun(origin,normal)*0.31830989;
        if(max(throughput.x,max(throughput.y,throughput.z))<0.015){break;}
        d=cosine_ray(normal,seed+1471u*(b+1u),false);
      }
      if(probe){
        moment+=vec4f(initial,1.0)*dot(sky+indirect-before,vec3f(0.2126,0.7152,0.0722));
      }
    }
    let denom=1.0/(prior+${RAYS}.0);
    room.cells[idx].sky=vec4f((room.cells[idx].sky.rgb*prior+sky)*denom,1.0);
    room.cells[idx].bounce=vec4f((room.cells[idx].bounce.rgb*prior+indirect)*denom,1.0);
    if(probe){room.moment[idx-end]=(room.moment[idx-end]*prior+moment)*denom;}
  }
  // Approximate the moving beam's footprint by a disk on its first hit.
  // Test the segment to each receiver, including blockers outside the view.
  var lamp=vec3f(0);
  if(room.cone.w>=-1.0 && room.lamp.w>0.0){
    let h=room_hit(room.lamp.xyz,room.cone.xyz,room.lamp.w);
    if(h.id>=0){
      let p=room.panels[h.id];
      let normal=faceForward(p.n.xyz,room.cone.xyz,p.n.xyz);
      let hit=room.lamp.xyz+room.cone.xyz*h.t+normal*room.state.z;
      let delta=hit-x;
      let dist=max(length(delta),room.state.z);
      let l=delta/dist;
      let r2=min(p.u.w*p.v.w,h.t*h.t*(1.0-room.cone.w*room.cone.w));
      let f=max(dot(normal,-l),0.0)*select(max(dot(n,l),0.0),0.25,probe)*r2/max(dist*dist+r2,1e-6);
      if(f>0.0){
        lamp=lamp_flux(hit,normal)*p.color.rgb*0.31830989*f*room_visibility(x,l,dist-room.state.z);
      }
    }
  }
  room.cells[idx].lamp=vec4f(lamp,0.0);
}
`;

function fragment(group,mirror) {
  return /* wgsl */ `
@group(${group}) @binding(12) var<storage,read> room: Room;
${mirror?`@group(${group}) @binding(13) var mirror_map:texture_2d<f32>;
@group(${group}) @binding(14) var mirror_sampler:sampler;`:""}
${common}
fn cached_light(i:u32) -> vec3f {
  return room.cells[i].sky.rgb+room.cells[i].bounce.rgb*room.state.w+room.cells[i].lamp.rgb;
}
fn bilerp_light(i:u32,step:u32,f:vec2f) -> vec3f {
  return mix(mix(cached_light(i),cached_light(i+1u),f.x),
    mix(cached_light(i+step),cached_light(i+step+1u),f.x),f.y);
}
fn chart_light(id:u32,uv:vec2f) -> vec3f {
  let t=clamp((uv+1.0)*8.0-0.5,vec2f(0),vec2f(14.9999));
  return bilerp_light(256u*id+u32(t.x)+16u*u32(t.y),16u,fract(t));
}
// The first angular moment gives the cosine convolution its directional
// response on uncharted geometry. Interpolate flux before normalizing.
fn probe_moment(i:u32,f:vec2f) -> vec4f {
  return mix(mix(room.moment[i],room.moment[i+1u],f.x),
    mix(room.moment[i+4u],room.moment[i+5u],f.x),f.y);
}
fn grid_light(x:vec3f,n:vec3f) -> vec3f {
  let t=clamp((x-room.bounds.xyz)/room.bounds.w-0.5,vec3f(0),vec3f(2.9999));
  let k=u32(t.x)+4u*u32(t.y)+16u*u32(t.z);
  let i=u32(room.state.x)*256u+k;
  let a=mix(probe_moment(k,fract(t.xy)),probe_moment(k+16u,fract(t.xy)),fract(t.z));
  let flux=mix(bilerp_light(i,4u,fract(t.xy)),bilerp_light(i+16u,4u,fract(t.xy)),fract(t.z));
  return flux*clamp(1.0+2.0*dot(a.xyz,n)/max(a.w,1e-6),0.08,3.0);
}
// Integrate along the visible view segment. Reject occluded samples even
// when the wall between the light and the camera is outside the frustum.
fn beam(x:vec3f,v:vec3f,depth:f32) -> vec3f {
  if(room.cone.w<0.0 || room.lamp.w<=0.0 || depth<=0.0){return vec3f(0);}
  let stepLen=depth/8.0;
  var haze=vec3f(0);
  for(var j=0;j<8;j++){
    let q=x+v*((f32(j)+0.5)*stepLen);
    let delta=q-room.lamp.xyz;
    let dist=max(length(delta),room.state.z);
    let d=delta/dist;
    let weight=lamp_cone(d);
    if(weight>0.0 && dist<room.lamp.w){
      haze+=weight*room_visibility(room.lamp.xyz,d,dist)/max(0.25,dist*dist);
    }
  }
  return haze*room.lampColor.rgb*(0.002*stepLen);
}
fn surface_light(id:i32,x:vec3f,n:vec3f,v:vec3f,base:vec3f,metal:f32,rough:f32,f0:vec3f,lit:vec3f,depth:f32) -> vec3f {
  let origin=x+n*room.state.z;
  var indirect:vec3f;
  var finish=rough;
  var planar=vec4f(0);
  var tint=vec3f(1);
  var contact=1.0;
  if(id<0){
    indirect=grid_light(origin,n);
  }else{
    var face=id;
    var best=-1.0;
    for(var j=id;j<id+i32(room.panels[id].center.w);j++){
      let score=dot(room.panels[j].n.xyz,n);
      if(score>best){face=j;best=score;}
    }
    let p=room.panels[face];
    let uv=panel_uv(p,x);
    indirect=chart_light(u32(face),uv);
    if(p.color.w>0.0){
      // The source base already contains the full-resolution pane texture.
      let back=max(-dot(n,room.sun.xyz),0.0);
      indirect+=p.color.w*(room.sky.rgb+room.sunlight.rgb*back*0.31830989);
    }
    // Vary finish in surface space. Keep photographic color in its own map.
    if(p.n.w>0.0){
      let xy=uv*vec2f(p.u.w,p.v.w);
      let mottling=sin(dot(xy,vec2f(2.7,1.35))+sin(xy.y*4.2))*sin(xy.y*3.73+xy.x);
      finish=clamp(rough+0.09*mottling,0.02,1.0);
      tint*=1.0+0.055*mottling;
    }
    ${mirror?`if(f32(face+1)==room.eye.w && finish<0.52){
      let center=uv*0.5+0.5;
      let r=finish*finish*0.052;
      let a=vec2f(r,0.0);
      let b=vec2f(0.0,r);
      planar=0.25*(textureSampleLevel(mirror_map,mirror_sampler,center+a,0.0)
        +textureSampleLevel(mirror_map,mirror_sampler,center-a,0.0)
        +textureSampleLevel(mirror_map,mirror_sampler,center+b,0.0)
        +textureSampleLevel(mirror_map,mirror_sampler,center-b,0.0));
      // Upper half of alpha encodes proximity to this plane. Only a
      // reflected point touching the receiver contributes to contact.
      contact=1.0-0.76*smoothstep(0.5,1.0,planar.a);
      planar.a=min(1.0,planar.a*2.0);
    }`:""}
  }
  var rgb=tint*(lit+base*(1.0-metal)*indirect);
  let reflectivity=1.0-smoothstep(0.08,0.52,finish);
  if(reflectivity>0.0){
    // Intersect the reflected view ray with the same world-space surfaces
    // used by the baker. The reflected point can be behind the camera.
    let d=reflect(-v,n);
    let h=room_hit(origin,d,1e8);
    var incoming=room.sky.rgb*(0.38+0.62*max(0.0,d.y));
    if(h.id>=0){
      let p=room.panels[h.id];
      let hn=faceForward(p.n.xyz,d,p.n.xyz);
      let q=origin+h.t*d+hn*room.state.z;
      let radiance=p.emission.rgb+p.color.rgb*(chart_light(u32(h.id),h.uv)
        +(direct_sun(q,hn)+lamp_flux(q,hn))*0.31830989);
      incoming=mix(radiance,incoming*pane_color(p,h.uv)*3.14159265,p.color.w);
    }
    let grazing=1.0-clamp(dot(v,n),0.0,1.0);
    let F=mix(f0,vec3f(1.0),grazing*grazing*grazing*grazing*grazing);
    rgb+=reflectivity*F*(incoming*(1.0-planar.w)+planar.rgb);
  }
  return rgb*contact+beam(x,v,depth);
}
`;
}

// Project directly onto the selected chart from the eye reflected across it.
// Homogeneous w is the sum of the two signed heights; z clips geometry
// beneath the surface. Only the color of props is needed, since the shader
// already has exact rays for room panels extending behind the real camera.
const reflectionShader = /* wgsl */ `
@group(0) @binding(0) var<storage,read> room: Room;
${common}
struct Vertex { @builtin(position) clip:vec4f, @location(0) x:vec3f, @location(1) color:vec3f }
@vertex fn vs(@location(0) pos:vec3f,@builtin(instance_index) i:u32) -> Vertex {
  let panel=room.panels[u32(room.eye.w)-1u];
  let obj=room.prop[i];
  let x=(obj.world*vec4f(pos,1)).xyz;
  let h=dot(x-panel.center.xyz,panel.n.xyz);
  let eyeH=dot(room.eye.xyz-panel.center.xyz,panel.n.xyz);
  let q=panel_uv(panel,x)*eyeH+panel_uv(panel,room.eye.xyz)*h;
  return Vertex(vec4f(q.x,-q.y,h,h+eyeH),x,obj.color.rgb);
}
@fragment fn fs(in:Vertex) -> @location(0) vec4f {
  let normal=normalize(cross(dpdx(in.x),dpdy(in.x)));
  let p=room.panels[u32(room.eye.w)-1u];
  let eye=room.eye.xyz-2.0*dot(room.eye.xyz-p.center.xyz,p.n.xyz)*p.n.xyz;
  let n=faceForward(normal,in.x-eye,normal);
  let direct=direct_sun(in.x,n)+lamp_flux(in.x,n);
  let flux=room.sky.rgb*(0.21+0.16*n.y)+direct*0.31830989;
  let height=abs(dot(in.x-p.center.xyz,p.n.xyz));
  let proximity=exp(-height/max(room.state.z,room.bounds.w*0.04));
  return vec4f(in.color*flux,0.5+0.5*proximity);
}
`;

function createMirror(device) {
  const size=512, slots=32, pipelines=new Map();
  let texture,depth,shader;
  const words=new Float32Array(4+slots*20), prev=words.slice(), rows=[];
  let lastCount=0, draws=0, frames=0, vertices=0, changed=true;
  function allocate(remember) {
    const make=(format,bpp,usage)=>remember(device.createTexture({size:[size,size],format,usage}),size*size*bpp).createView();
    texture=make('rgba16float',8,16|4);
    depth=make('depth24plus',4,16);
    return [{binding:13,resource:texture},{binding:14,resource:device.createSampler({magFilter:'linear',minFilter:'linear'})}];
  }
  function begin(eye,index) {
    words.set(eye??[0,0,0]);
    words[3]=eye?index+1:0;
    draws=vertices=0;
  }
  function collect(cmd,object,geometry,world,rgba) {
    if(!words[3] || draws>=slots || !cmd.count || cmd.count+vertices>240000 || !object ||
        !standardMesh(object) || object.material.transparent || object.material.transmission ||
        cmd.instanceCount!=null || !geometry || object.geometry.isInstancedBufferGeometry)return;
    const index=geometry.layouts.findIndex(l=>l.attributes.some(a=>a.shaderLocation===0 && a.format==='float32x3'));
    if(index<0)return;
    const layout=geometry.layouts[index],offset=layout.attributes.find(a=>a.shaderLocation===0).offset;
    const row=rows[draws]??={};
    const g=object.geometry;
    const vertex=cmd.vertexBuffers[index], indices=cmd.indexBuffer;
    const key=layout.arrayStride+':'+offset;
    const av=g.attributes.position.version, iv=g.index?.version;
    if(row.vertex!==vertex || row.indices!==indices || row.key!==key || row.first!==cmd.first ||
       row.count!==cmd.count || row.av!==av || row.iv!==iv || row.format!==cmd.indexFormat)changed=true;
    Object.assign(row,{vertex,indices,key,offset,stride:layout.arrayStride,first:cmd.first,count:cmd.count,
      format:cmd.indexFormat,av,iv});
    words.set(world,4+draws*20);
    words.set(rgba,20+draws*20);
    draws++;
    vertices+=cmd.count;
  }
  function encode(encoder,buffer,relight) {
    if(!draws)words[3]=0;
    const end=words[3]?4+draws*20:4;
    if(prev[3]===0 && !words[3]){rows.length=0;return;}
    if(!changed && !relight && lastCount===draws && words.every((v,i)=>i>=end || v===prev[i]))return;
    device.queue.writeBuffer(buffer,BASE_BYTES,words,0,end);
    prev.set(words);
    changed=false;
    lastCount=draws;
    rows.length=draws;
    if(!words[3])return;
    shader??=device.createShaderModule({label:'F3D mirrored view',code:reflectionShader});
    const pass=encoder.beginRenderPass({label:'F3D mirrored props',colorAttachments:[{
      view:texture,loadOp:'clear',clearValue:[0,0,0,0],storeOp:'store'}],
      depthStencilAttachment:{view:depth,depthLoadOp:'clear',depthClearValue:1,depthStoreOp:'discard'}});
    for(let i=0;i<draws;i++){
      const r=rows[i];
      if(!pipelines.has(r.key)){
        const pipe=device.createRenderPipeline({label:'F3D reflected mesh',layout:'auto',
          vertex:{module:shader,entryPoint:'vs',buffers:[{arrayStride:r.stride,attributes:[
            {shaderLocation:0,offset:r.offset,format:'float32x3'}]}]},
          fragment:{module:shader,entryPoint:'fs',targets:[{format:'rgba16float'}]},
          depthStencil:{format:'depth24plus',depthCompare:'less',depthWriteEnabled:true}});
        const group=device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer}}]});
        pipelines.set(r.key,[pipe,group]);
      }
      const [pipeline,bg]=pipelines.get(r.key);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0,bg);
      pass.setVertexBuffer(0,r.vertex);
      if(r.indices){
        pass.setIndexBuffer(r.indices,r.format);
        pass.drawIndexed(r.count,1,r.first,0,i);
      }else pass.draw(r.count,1,r.first,i);
    }
    pass.end();
    frames++;
  }
  return {begin,collect,encode,allocate,bytes:size*size*12,
    get stats(){return {frames,draws,vertices,size};}};
}

// Derive the actual triangles' orientation and extents. Never turn an
// arbitrary model's bounding box into an opaque wall.
function rects(g) {
  const a=g?.attributes?.position, ix=g?.index;
  const size=ix?.count??a?.count;
  if(!a || a.isInterleavedBufferAttribute || g.drawRange?.start ||
     g.drawRange?.count<size || (size!==6 && !(g.type==='BoxGeometry' && size===36)))return null;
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
  const n=unit(cross(sub(b,a),sub(c,a)));
  const sides=[b,c,d].map((q,i)=>({delta:sub(q,a),id:points[i+1][3]}));
  sides.sort((x,y)=>dot(x.delta,x.delta)-dot(y.delta,y.delta));
  const [u,v,diag]=sides.map(s=>s.delta), w=Math.hypot(...u), h=Math.hypot(...v);
  if(!(w>1e-5 && h>1e-5) || Math.abs(dot(u,v))>1e-4*w*h ||
     Math.hypot(...sub(sub(diag,u),v))>w*1e-4)return null;
  return {center:a.map((x,i)=>x+diag[i]/2),u:unit(u,w),v:unit(v,h),n,w:w/2,h:h/2,
    corners:[points[0][3],sides[0].id,sides[1].id]};
}

// Retain one shared glass image in the transport buffer. Read it only at
// a published texture version. Video and unreadable images use pane tint.
function glassPixels(texture) {
  const image=texture.image, w=image?.width, h=image?.height;
  if(!w || !h || texture.isVideoTexture || texture.isCompressedTexture)return null;
  let data=image.data;
  if(data){
    if(!(data instanceof Uint8Array || data instanceof Uint8ClampedArray) || data.length!==4*w*h)return null;
  }else{
    if(typeof OffscreenCanvas==='undefined')return null;
    try{
      const ctx=new OffscreenCanvas(128,128).getContext('2d');
      ctx.drawImage(image,0,0,128,128);
      data=ctx.getImageData(0,0,128,128).data;
    }catch{return null;}
  }
  const width=image.data?w:128,height=image.data?h:128;
  const out=new Uint8Array(128*128*4);
  for(let y=0;y<128;y++)for(let x=0;x<128;x++){
    const j=Math.floor((texture.flipY?127.5-y:y+0.5)*height/128);
    const src=(j*width+Math.floor((x+0.5)*width/128))*4;
    const dst=(y*128+x)*4;
    for(let i=0;i<4;i++)out[dst+i]=data[src+i];
  }
  return out;
}


function standardMesh(obj) {
  const m=obj.material;
  return obj.isMesh && !obj.isInstancedMesh && !obj.isSkinnedMesh && !obj.isBatchedMesh &&
    !obj.morphTargetInfluences?.length && m?.visible && !m.wireframe && !m.alphaTest &&
    !m.displacementMap && !m.clippingPlanes?.length &&
    (m.isMeshStandardMaterial || m.isMeshLambertMaterial || m.isMeshPhongMaterial || m.isMeshBasicMaterial);
}

export function roomCandidate(root) {
  let count=0, glossy=false, faces=0;
  root.traverseVisible?.(obj=>{
    if(faces>LIMIT || !standardMesh(obj))return;
    const charts=rects(obj.geometry);
    if(!charts)return;
    count++;
    faces+=charts.length;
    if(charts.length===1 && !obj.material.transparent && obj.material.roughness<0.4)glossy=true;
  });
  return count>=2 && faces<=LIMIT ? {glossy} : null;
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
    let blocked=false;
    for(let j=32;j<32+count*32;j+=32){
      if(j===at || words[j+19])continue;
      const normal=words.subarray(j+12,j+15),denom=dot(ray,normal);
      if(Math.abs(denom)<1e-6)continue;
      const q=sub(point,words.subarray(j,j+3)),t=-dot(q,normal)/denom;
      if(t<=0.0001 || t>=0.9999)continue;
      for(let c=0;c<3;c++)q[c]+=t*ray[c];
      if(Math.abs(dot(q,words.subarray(j+4,j+7)))<=words[j+7] &&
         Math.abs(dot(q,words.subarray(j+8,j+11)))<=words[j+11]){blocked=true;break;}
    }
    if(blocked)continue;
    const rgb=light.color.map((v,k)=>v*words[at+16+k]*flux);
    if(!rgb.some(v=>v>0))continue;
    out.set([...point,r2,...n,0,...rgb,0],used*12);
    if(++used===4)break;
  }
  return used;
}

// One resident buffer per participating scene. A settled, camera-only frame
// neither dispatches the baker nor uploads the lightmaps.
export function createSurfaceLight(device,{glossy=false}={}) {
  const mirror=glossy?createMirror(device):null;
  let buffer, pipeline, group, samples=0, dirty=true, lampDirty=false, frames=0, uploads=0;
  let count=0, previous=new Float32Array(WORDS), next=new Float32Array(WORDS);
  const ids=new Map(), cache=new WeakMap();
  let pane=null, pixels=null, version=-1, imageDirty=false;
  let budget=0;
  const patches=new Float32Array(48);
  let patchCount=0;
  function update(meshes,lights,eye,point) {
    next.fill(0);
    ids.clear();
    count=0;
    const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
    let glass=0, mirrorId=-1, largest=0, image=null;
    for(const o of meshes){
      if(!standardMesh(o))continue;
      const g=o.geometry, a=g.attributes.position, ix=g.index, e=o.matrixWorld.elements;
      if(!a || (ix?.count??a.count)>36)continue;
      let rec=cache.get(o);
      if(!rec || rec.a!==a || rec.ix!==ix || rec.av!==a.version || rec.iv!==ix?.version ||
        rec.start!==g.drawRange?.start || rec.count!==g.drawRange?.count){
        rec={a,ix,av:a.version,iv:ix?.version,points:rects(g),start:g.drawRange?.start,count:g.drawRange?.count};
        cache.set(o,rec);
      }
      if(!rec.points)continue;
      if(!rec.e || !rec.e.every((x,i)=>e[i]===x)){
        const world=rec.points.map(p=>panel(p,e));
        rec.e=e.slice();
        rec.faces=world.every(Boolean)?world:null;
      }
      const faces=rec.faces;
      if(!faces)continue;
      const m=o.material;
      const trans=m.transmission || (m.transparent?1-m.opacity:0);
      if(trans>=1 && m.transparent && m.opacity===0)continue;
      if(count+faces.length>LIMIT){ids.clear();break;}
      ids.set(o,count);
      if(mirror && eye && faces.length===1 && m.roughness<0.4 && !m.transparent && !trans){
        const p=faces[0], area=p.w*p.h;
        if(area>largest && dot(sub(eye,p.center),p.n)>0.0001){mirrorId=count;largest=area;}
      }
      if(trans>0)glass++;
      const tex=trans>0 && g.attributes.uv && m.map;
      if(tex && !image && !tex.channel){
        if(pane!==tex || version!==tex.version){
          pixels=glassPixels(tex);
          pane=tex;
          version=tex.version;
          if(pixels)dirty=imageDirty=true;
        }
        if(pixels)image=tex;
      }
      const albedo=color(m.color,trans>0?1:m.isMeshBasicMaterial?0:1-(m.metalness??0));
      const em=m.isMeshBasicMaterial?color(m.color):color(m.emissive,m.emissiveIntensity);
      for(const p of faces){
        const at=32+32*count++;
        next.set([...p.center,faces.length,...p.u,p.w,...p.v,p.h,...p.n,
          Number(Math.abs(m.map?.repeat?.x??1)>1 || Math.abs(m.map?.repeat?.y??1)>1),
          ...albedo,trans,...em,0],at);
        if(tex && tex===image){
          const uv=g.attributes.uv, [a,b,c]=p.corners;
          next.set([uv.getX(b)-uv.getX(a),uv.getX(c)-uv.getX(a),uv.getX(a),1,
            uv.getY(b)-uv.getY(a),uv.getY(c)-uv.getY(a),uv.getY(a),Number(tex.colorSpace==='srgb')],at+24);
        }
        for(let i=0;i<3;i++){
          const r=Math.abs(p.u[i])*p.w+Math.abs(p.v[i])*p.h;
          lo[i]=Math.min(lo[i],p.center[i]-r);
          hi[i]=Math.max(hi[i],p.center[i]+r);
        }
      }
    }
    if(ids.size<2){ids.clear();count=0;}
    let sun=null, lamp=null;
    for(const l of lights){
      if(!(l.intensity>0))continue;
      if(l.type==='directional' && (!sun || sun.intensity<l.intensity))sun=l;
      if(l.type==='spot' || l.type==='point' && !lamp)lamp=l;
      if(l.type==='ambient'||l.type==='hemisphere')
        for(let i=0;i<3;i++)next[12+i]+=l.color[i]*l.intensity/Math.PI;
    }
    if(count){
      const extent=Math.max(...sub(hi,lo));
      next.set([count,0,Math.max(1e-5,extent*0.00005),1],0);
      next.set([...lo.map((v,i)=>(v+hi[i]-extent)*0.5),extent/GRID],28);
      if(sun && Math.hypot(...sun.direction)>0){
        next.set(unit(sun.direction).map(x=>-x),4);
        next.set([...sun.color.map(x=>x*sun.intensity),glass],8);
        for(let i=0;i<3;i++)next[12+i]+=next[8+i]*[0.085,0.15,0.31][i];
      }
      if(lamp){
        next[7]=lamp.decay??2;
        next.set([...lamp.position,lamp.range||1e8],16);
        next.set([...lamp.color.map(x=>x*lamp.intensity),Math.cos(lamp.innerConeAngle??0)],20);
        const spot=lamp.type==='spot'&&Math.hypot(...lamp.direction)>0;
        next.set(spot?[...unit(lamp.direction),Math.cos(lamp.outerConeAngle)]:[0,0,0,-2],24);
      }
      if(!next.every(Number.isFinite)){next.fill(0);count=0;ids.clear();}
    }
    for(let i=0;i<WORDS;i++){
      if(i===1 || previous[i]===next[i])continue;
      if(i===7 || (i>=16&&i<28))lampDirty=true;
      else dirty=true;
    }
    if(dirty)samples=0;
    // Each path can test every chart on every bounce. Bound the total
    // intersections instead of guessing GPU speed from a texture limit.
    budget=count===0?0:count<=10?768:count<=16?384:128;
    patchCount=point?pointPatches(next,count,point,patches):0;
    mirror?.begin(eye,count?mirrorId:-1);
    [previous,next]=[next,previous];
  }

  function encode(encoder) {
    const relight=dirty||lampDirty;
    if(!relight && (samples>=budget || !count)){mirror?.encode(encoder,buffer,false);return;}
    const accumulate=samples<budget;
    previous[1]=accumulate?samples:-1;
    if(imageDirty && pixels){device.queue.writeBuffer(buffer,IMAGE_OFFSET,pixels);imageDirty=false;}
    device.queue.writeBuffer(buffer,0,previous);
    uploads++;
    if(count){
      if(!pipeline){
        pipeline=device.createComputePipeline({label:'F3D diffuse surface transport',layout:'auto',
          compute:{module:device.createShaderModule({label:'F3D room transport',code:bake}),entryPoint:'bake_main'}});
        group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer}}]});
      }
      const pass=encoder.beginComputePass({label:'F3D surface light bake'});
      pass.setPipeline(pipeline);
      pass.setBindGroup(0,group);
      pass.dispatchWorkgroups(count*4+1);
      pass.end();
      if(accumulate)samples+=RAYS;
      frames++;
    }
    mirror?.encode(encoder,buffer,relight);
    dirty=lampDirty=false;
  }
  return {
    update, encode, fragment:group=>fragment(group,mirror), chart:object=>ids.get(object)??-1,
    get patches(){return patchCount?patches:null;},
    collect:mirror?(cmd,o,g,world,rgba)=>{if(!ids.has(o))mirror.collect(cmd,o,g,world,rgba);}:null,
    layouts:[{binding:12,visibility:2,buffer:{type:'read-only-storage',minBindingSize:BYTES}},
      ...(mirror?[{binding:13,visibility:2,texture:{}},{binding:14,visibility:2,sampler:{}}]:[])],
    bytes:BYTES+(mirror?.bytes??0),
    allocate(remember) {
      buffer=remember(device.createBuffer({label:'F3D room lightmaps',size:BYTES,usage:128|8|4}),BYTES);
      return [{binding:12,resource:{buffer}},...(mirror?.allocate(remember)??[])];
    },
    get diagnostics(){return {charts:count,samples,budget:buffer?budget:0,frames,uploads,bytes:buffer?this.bytes:0,
      probes:buffer&&count?64:0,pointPatches:patchCount,mirror:mirror?.stats??null};},
  };
}
